"""Coarse/fine supply-limit assessment with fresh AC checks and honest evidence types."""
from __future__ import annotations

import argparse
import html
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.interface.storage_pq import facility_tangent, pcc_from_ports


OLD = ROOT / "outputs/ieee33_representative_conditions_v1"
MODES = ("no_storage", "ess_max", "tes_max", "joint_max")
LABELS = ("No storage", "ESS rated-max*", "TES rated-max*", "Joint rated-max*")
COLORS = ("#8d99a3", "#2563a6", "#df872f", "#007e87")


def classify_metrics(rows, limit, dt=1/12):
    """All-interval classification; nonconvergence must never count as feasible."""
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Positive finite supply limit required")
    if not rows or any(not r.get("converged") or r.get("failure") for r in rows):
        raise ValueError("Unresolved power flow")
    head = np.array([r["head_s_mva"] for r in rows])
    overloaded = head > limit + 1e-7
    other = np.array([bool(r["under_voltage_buses"] or r["over_voltage_buses"] or
                           r["overloaded_branches"]) for r in rows])
    flag = overloaded | other
    return dict(intervals=len(rows), violation_intervals=int(flag.sum()),
                violation_h=float(flag.sum()*dt), head_overload_intervals=int(overloaded.sum()),
                non_head_violation_intervals=int(other.sum()),
                max_head_s_mva=float(head.max()),
                max_head_exceedance_mva=float(np.maximum(head-limit, 0).max()),
                min_voltage_pu=min(r["min_voltage_pu"] for r in rows),
                max_line_loading_percent=max(r["max_line_loading_percent"] for r in rows))


def audit_witness(sol, base, candidate, legacy, storage, bounds, integration, pf, tes_present):
    """Recheck stored schedule equations; do not interpret solver status as an audit."""
    if not sol["feasible"] or sol["status"] not in ("optimal", "feasible_time_limit"):
        raise ValueError("Witness has no feasible schedule")
    if not all(sol["checks"].values()):
        raise ValueError("Stored witness failed its own checks")
    schedule = sol["schedule"]
    caps = np.array(schedule["pcc_upper_mw"])
    if tes_present:
        audit, p, q, _ = integration.independent_schedule_audit(
            base, caps, sol, candidate["tes"], legacy, storage, bounds, pf)
        if not audit["passed"]:
            raise ValueError(audit)
    else:
        ec = storage["ess"]
        c, d = [np.array(schedule[k]) for k in ("ess_charge_mw", "ess_discharge_mw")]
        e = np.array(schedule["ess_energy_mwh"])
        p0 = np.array([b["no_storage_pcc_mw"] for b in bounds])
        p, q = pcc_from_ports(p0, c, d, pf)
        reconstructed = np.r_[storage["initial_soc"]*ec["energy_capacity_mwh"],
            storage["initial_soc"]*ec["energy_capacity_mwh"] +
            np.cumsum((c*ec["charge_efficiency"]-d/ec["discharge_efficiency"])*storage["step_s"]/3600)]
        checks = dict(state=np.allclose(e,reconstructed,atol=1e-8,rtol=0),
            ports=bool(np.min(c)>=-1e-8 and np.min(d)>=-1e-8 and
                       np.max(c)<=ec["charge_limit_mw"]+1e-8 and
                       np.max(d)<=ec["discharge_limit_mw"]+1e-8 and np.max(c*d)<1e-8),
            soc=bool(e.min()>=ec["min_soc"]*ec["energy_capacity_mwh"]-1e-8 and
                     e.max()<=ec["max_soc"]*ec["energy_capacity_mwh"]+1e-8),
            terminal=bool(abs(e[-1]-storage["terminal_soc"]*ec["energy_capacity_mwh"])<1e-8),
            no_tes=all(np.max(np.abs(schedule[k]))<1e-8 for k in
                       ("tes_charge_mw_th","tes_discharge_mw_th")),
            cap=bool(np.max(p-caps)<1e-7))
        audit=dict(passed=all(checks.values()),checks=checks)
        if not audit["passed"]:
            raise ValueError(audit)
    np.testing.assert_allclose(p, schedule["pcc_mw"], atol=1e-8, rtol=0)
    return audit, p, q


def render(out, cfg, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
        "axes.spines.top":False,"axes.spines.right":False,
        "savefig.facecolor":"white","svg.fonttype":"none"})
    for name, heads in (("coarse",cfg["coarse_limits_mva"]),("fine",cfg["fine_limits_mva"])):
        fig,axes=plt.subplots(2,1,figsize=(12.4,7.5),sharex=True)
        fig.subplots_adjust(left=.085,right=.98,top=.80,bottom=.14,hspace=.30)
        fig.suptitle(("Coarse comparison: 2.5 MVA steps" if name=="coarse" else
                      "Fine comparison: 1 MVA steps"),x=.085,y=.975,ha="left",
                     fontsize=17,fontweight="bold",color="#193c4d")
        fig.text(.085,.928,"Unchanged AIDC, background load and storage ratings | 1,438 five-minute intervals",
                 fontsize=11,color="#52646e")
        x=np.arange(len(heads));width=.19
        for j,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS)):
            ys=[[result["cases"][f"{h:g}"]["screen"][mode][key] for h in heads]
                for key in ("violation_h","max_head_exceedance_mva")]
            for ax,y in zip(axes,ys):
                bars=ax.bar(x+(j-1.5)*width,y,width,color=color,label=label)
                ax.bar_label(bars,labels=[f"{v:.2f}" if v else "0" for v in y],
                             fontsize=8.5,padding=3)
        axes[0].set(ylabel="Residual violation duration (h)")
        axes[0].set_title("(a) Remaining supply-limit violation duration",loc="left",fontsize=12,pad=10)
        axes[1].set(ylabel="Maximum exceedance (MVA)",
                    xlabel="Assumed upstream supply limit (MVA)")
        axes[1].set_title("(b) Largest remaining upstream exceedance",loc="left",fontsize=12,pad=10)
        axes[1].set_xticks(x,[f"{h:g}" for h in heads])
        for ax in axes:
            ax.grid(axis="y",color="#e4e9ec",lw=.7);ax.set_axisbelow(True)
            ax.set_ylim(0,ax.get_ylim()[1]*1.15)
            ax.spines[["bottom","left"]].set_color("#a1adb5")
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.08,.897),
                   ncol=4,frameon=False,fontsize=10)
        fig.text(.085,.057,"*Rated-max discharge ignores SOC, recharge and duration. These are optimistic power screens, not schedules.",
                 fontsize=9,color="#52646e")
        fig.text(.085,.026,"Feasible operation is established separately by audited schedules; any remaining overload indicates a power limitation.",
                 fontsize=9,color="#52646e")
        for ext in ("png","svg","pdf"):
            fig.savefig(out/f"{name}_supply_limit_comparison.{ext}",dpi=250)
        plt.close(fig)

    def table(heads):
        rows=[]
        for h in heads:
            c=result["cases"][f"{h:g}"];s=c["screen"]
            cells=[f"{h:g}"]+[f'{s[k]["violation_h"]:.2f}' for k in MODES]+[c["interpretation_ko"]]
            rows.append("<tr>"+"".join(f"<td>{html.escape(v)}</td>" for v in cells)+"</tr>")
        return ("<table><thead><tr><th>공급한도 (MVA)</th><th>미사용 (h)</th><th>ESS 최대 방전* (h)</th>"
                "<th>TES 최대 방전* (h)</th><th>공동 최대 방전* (h)</th><th>판단</th></tr></thead><tbody>"+
                "".join(rows)+"</tbody></table>")
    evidence=[]
    for h in cfg["coarse_limits_mva"]+cfg["fine_limits_mva"]+[29.5]:
        if h in [r[0] for r in evidence]:continue
        c=result["cases"][f"{h:g}"]
        evidence.append((h,c))
    erows="".join("<tr><td>"+f"{h:g}"+"</td>"+"".join(
        "<td>"+html.escape(c["evidence"][k]["status"])+"</td>" for k in
        ("no_storage","ess_only","tes_only","joint"))+"</tr>" for h,c in evidence)
    report=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>공급한도 단계별 비교</title>
<style>body{{font-family:Malgun Gothic,Arial,sans-serif;max-width:1250px;margin:35px auto;padding:0 24px;line-height:1.8;color:#243e4b}}
h1,h2{{color:#173e4d}}h2{{border-bottom:1px solid #d4dfe4;margin-top:36px}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:10px;border-bottom:1px solid #dce4e8;text-align:left}}th{{background:#edf4f6}}img{{width:100%;height:auto}}.note{{background:#f1f6f8;padding:18px}}code{{font-size:13px}}</style>
<h1>상위 공급한도: 전체 비교와 경계 구간 분석</h1>
<p>기준 계통 40 MVA는 유지하고, 배경부하 최대 3.715 MW와 동일한 AIDC를 사용한 공급한도 민감도 분석이다.
ESS 1 MW / 4 MWh, TES 3 MWth / 10 MWhth, COP 5, 충·방전 효율 0.9, ESS Q=0 조건을 유지했다.</p>
<h2>1. 계산 방법과 해석 범위</h2>
<p>미사용·ESS 최대 방전·TES 최대 방전·공동 최대 방전의 1,438개 AC 조류계산을 다시 수행했다.
공급한도만 변경하면 동일한 P/Q의 조류계산 결과는 바뀌지 않으므로, 각 공급한도에 대해 위반 여부를 재판정했다.
최대 방전이 SOC·지속시간·재충전을 무시한다는 점을 명시하며, 위반이 0이어도 그것만으로 실행 가능한 운전계획이라고 판정하지 않는다.</p>
<p>30 MVA ESS 단독·공동운전, 29.5 MVA 공동운전, 40 MVA에서의 TES 대기손실 보충 운전은 기존 계획의
상태방정식과 최종 SOC를 독립 검사하고 실제 P/Q로 AC 재검증했다. 이번에 모든 한도의 최적화를 새로 푼 것은 아니다.
허용한도가 더 높은 경우 같은 계획이 통과하면 실행 가능성을 입증하는 운전 예로 사용하며 최적성은 주장하지 않는다.</p>
<p class="note">표의 시간은 실제 상위 공급한도 초과 시간이다. 보수적 PCC 스칼라 상한 초과 시간이나
최적 운전 후 위반 시간과 혼용하지 않는다. 최대 방전 후에도 남는 위반은 현재 모델의 출력 한계를 보여준다.</p>
<h2>2. 전체 비교: 35, 32.5, 30, 27.5, 25 MVA</h2>
<img src="coarse_supply_limit_comparison.png" alt="공급한도 전체 비교">{table(cfg['coarse_limits_mva'])}
<h2>3. 세부 비교: 30, 29, 28, 27, 26, 25 MVA</h2>
<img src="fine_supply_limit_comparison.png" alt="1 MVA 간격 세부 비교">{table(cfg['fine_limits_mva'])}
<h2>4. 실행 가능성 근거</h2><p>verified_*는 실제 운전계획 또는 미사용 운전의 AC 검증 통과,
rated_power_screen_failure는 SOC를 무시한 최대 방전으로도 위반이 남음,
screen_pass_only는 실행 가능한 운전계획을 아직 입증하지 못한 경우를 뜻한다.</p>
<table><thead><tr><th>MVA</th><th>미사용</th><th>ESS 단독</th><th>TES 단독</th><th>공동</th></tr></thead><tbody>{erows}</tbody></table>
<h2>5. 1 MVA 간격이 놓치는 구간</h2>
<p>30 MVA는 ESS 단독 대응 가능, 29 MVA는 공동 최대 방전에서도 위반이 남는다.
따라서 1 MVA 간격만으로 공동운전의 유효 구간이 없다고 결론 내릴 수 없다.
기존 29.5 MVA 공동운전은 이번에도 AC 검증을 통과했다. 이는 정수 간격 분석과 분리된 추가 참고 사례다.</p>
<p>이번 29.5 MVA 결과: {html.escape(result['cases']['29.5']['interpretation_ko'])}.</p>
<h2>6. 검증과 재현성</h2><p>새로 계산한 고유 AC 상태 {result['unique_ac_states']}개.
원본 입력·코드·기존 결과 SHA-256 보존 확인, 기존 AC 결과와 수치 비교, 중요 시점 Newton–Raphson 교차검증을 수행했다.
전체 입력과 해시, 수치 결과는 <a href="results.json">results.json</a>, 검증 항목은 <a href="verification.json">verification.json</a>에 저장했다.</p>
<p>미래부하를 알고 계획한 기존 오프라인 실험이다. 예측오차·경제성·DFL·동적 안정도·실제 기기 정격 검증은 포함하지 않는다.
최대 방전 진단은 기존 고정 계통과 active-only 저장장치 운전 분기에 한정되며, 재구성·무효전력 제어·부하 감축 등까지 포함한 전역 불가능성 증명이 아니다.</p></html>'''
    (out/"report_ko.html").write_text(report,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/ieee33_supply_limit_sweep_v2.json")
    parser.add_argument("--render-only",action="store_true",help="Rerender verified results without rerunning AC calculations")
    args=parser.parse_args();cfg=read(args.config)
    out=(ROOT/cfg["outputs"]).resolve()
    if not out.is_relative_to(ROOT/"outputs"):raise ValueError("Output outside study outputs")
    if args.render_only:
        result=read(out/"results.json");verification=read(out/"verification.json")
        if not result["verified"] or not verification["passed"]:raise ValueError("Unverified results")
        render(out,cfg,result)
        import xml.etree.ElementTree as ET
        suites=[s for filename in ("unit_tests.xml","regression_tests.xml")
                for s in ET.parse(out/filename).getroot().iter("testsuite")]
        tests={key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ("tests","failures","errors","skipped")}
        if tests["failures"] or tests["errors"]:raise ValueError(tests)
        verification["tests"]=tests
        dump(out/"verification.json",verification)
        manifest=read(out/"manifest.json")
        manifest["render_script_sha256"]=sha(Path(__file__))
        manifest["generated_files"]={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="manifest.json"}
        dump(out/"manifest.json",manifest)
        print(json.dumps(dict(rendered=True,tests=tests,output=str(out)),indent=2))
        return
    if not out.is_relative_to(ROOT/"outputs") or out.exists():raise ValueError("Output must be a new study directory")
    out.mkdir(parents=True)
    oldcfg=read(ROOT/cfg["base_study_config"])
    helper=load_experiment_module("run_ieee33_representative_conditions_v1")
    bc,integration,ref,storage,candidate,legacy,base,bg,bounds=helper.load_case(oldcfg)
    protected=integration.protected_files(bc,storage,candidate)
    for folder in (OLD,ROOT/"outputs/ieee33_storage_coordination_v1"):
        for p in folder.rglob("*"):
            if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    for folder in (ROOT/"src/aidc/grid",ROOT/"src/aidc/coordination"):
        for p in folder.rglob("*.py"):protected[p.relative_to(ROOT).as_posix()]=sha(p)
    dump(out/"protected_files_before.json",protected);dump(out/"config_snapshot.json",cfg)
    alpha=bg[bc["background_scenario"]+"_scale"].to_numpy();n=len(alpha)
    assert n==1438 and np.isclose(alpha.max()*3.715,3.715)
    p0=np.array([b["no_storage_pcc_mw"] for b in bounds]);q0=p0*facility_tangent(bc["facility_lagging_pf"])
    ptes=np.array([b["facility_p_min_mw"] for b in bounds]);qtes=np.array([b["q_min_mvar"] for b in bounds])
    pjoint=np.array([b["p_min_mw"] for b in bounds])
    ev=helper.make_evaluator(ref,40.);cache={};traces={};start=time.perf_counter()
    def replay(name,p,q):
        rows=[]
        for k,(a,pk,qk) in enumerate(zip(alpha,p,q)):
            key=(float(a),float(pk),float(qk))
            if key not in cache:cache[key]=ev(*key)
            rows.append(dict(interval=k,time_h=k/12,**cache[key]))
            if k%480==0 or k==n-1:
                print(f"{name}: {k+1}/{n}; unique AC={len(cache)}; elapsed={time.perf_counter()-start:.1f}s",flush=True)
        classify_metrics(rows,40.)
        dump(out/f"{name}_ac.json",rows)
        return rows
    inputs={"no_storage":(p0,q0),"ess_max":(p0-storage["ess"]["discharge_limit_mw"],q0),
            "tes_max":(ptes,qtes),"joint_max":(pjoint,qtes)}
    original={"no_storage":"bg_1.00_no_storage_ac.json","ess_max":"ess_only_max_discharge_ac.json",
              "tes_max":"tes_only_max_discharge_ac.json","joint_max":"bg_1.00_optimistic_discharge_ac.json"}
    repeat_errors={}
    for mode,(p,q) in inputs.items():
        traces[mode]=replay(mode,p,q)
        prev=read(OLD/original[mode]);assert len(prev)==n
        errors={key:max(abs(a[key]-b[key]) for a,b in zip(traces[mode],prev))
                for key in ("pcc_p_mw","pcc_q_mvar","head_s_mva","min_voltage_pu","max_line_loading_percent")}
        if max(errors.values())>1e-5:raise ValueError((mode,errors))
        repeat_errors[mode]=errors
    witness_specs={
        "ess_30":(OLD/"head_30_bg_1.00/device_specific_ess_only/dispatch_ess_only.json","ess_only",False),
        "tes_idle_40":(ROOT/"outputs/ieee33_storage_coordination_v1/dispatch_solution.json","tes_only",True),
        "joint_30":(OLD/"head_30_bg_1.00/dispatch_joint.json","joint",True),
        "joint_29_5":(OLD/"head_29.5_bg_1.00/dispatch_joint.json","joint",True)}
    witnesses={};audits={}
    for name,(path,strategy,tes_present) in witness_specs.items():
        sol=read(path)
        if name=="tes_idle_40":
            assert all(np.max(np.abs(sol["schedule"][k]))<1e-8 for k in ("ess_charge_mw","ess_discharge_mw"))
        audit,p,q=audit_witness(sol,base,candidate,legacy,storage,bounds,integration,bc["facility_lagging_pf"],tes_present)
        traces[name]=replay(name,p,q)
        witnesses[name]=dict(strategy=strategy,source=path.relative_to(ROOT).as_posix(),source_sha256=sha(path),
            method="Stored dispatch independently audited and AC-recomputed; not reoptimized for each new limit")
        audits[name]=audit
    # Independently cross-check extremes of every trace using Newton-Raphson.
    cross=[]
    from aidc.grid import core
    for name,rows in traces.items():
        selected={0,n-1,int(np.argmax([r["head_s_mva"] for r in rows])),
                  int(np.argmin([r["min_voltage_pu"] for r in rows]))}
        for k in sorted(selected):
            r=rows[k];ev(float(alpha[k]),r["pcc_p_mw"],r["pcc_q_mvar"])
            nr=core.solve(ev.net,head_limit_mva=40.,bus_label=2)
            errors={key:abs(nr[key]-r[key]) for key in
                    ("head_s_mva","min_voltage_pu","max_line_loading_percent")}
            passed=nr.get("converged",False) and max(errors.values())<1e-4
            cross.append(dict(trace=name,interval=k,errors=errors,passed=bool(passed)))
            if not passed:raise ValueError(cross[-1])
    dump(out/"solver_crosschecks.json",cross)
    cases={}
    heads=sorted(set(cfg["coarse_limits_mva"]+cfg["fine_limits_mva"]+[29.5]),reverse=True)
    for h in heads:
        screen={m:classify_metrics(traces[m],h) for m in MODES}
        evidence={"no_storage":dict(status="verified_no_storage" if not screen["no_storage"]["violation_intervals"]
                                     else "violates_without_storage",trace="no_storage")}
        for strategy,optimistic in (("ess_only","ess_max"),("tes_only","tes_max"),("joint","joint_max")):
            viable=[name for name,w in witnesses.items() if w["strategy"]==strategy
                    and classify_metrics(traces[name],h)["violation_intervals"]==0]
            if viable:
                chosen=viable[0]
                evidence[strategy]=dict(status="verified_schedule",witness=chosen,
                    grid=classify_metrics(traces[chosen],h))
            elif screen[optimistic]["violation_intervals"]:
                evidence[strategy]=dict(status="rated_power_screen_failure",trace=optimistic,
                    scope="Active-only rated devices and tested AC branch; not global reconfiguration/control infeasibility")
            else:evidence[strategy]=dict(status="screen_pass_only",trace=optimistic)
        if evidence["no_storage"]["status"]=="verified_no_storage":meaning="저장장치 없이 준수 가능"
        elif evidence["ess_only"]["status"]=="verified_schedule":meaning="ESS 단독 준수 가능"
        elif evidence["joint"]["status"]=="verified_schedule":meaning="ESS–TES 공동운전으로 준수 가능; 단독 출력 부족"
        elif evidence["joint"]["status"]=="rated_power_screen_failure":meaning="공동 최대 방전에서도 위반 잔존"
        else:meaning="추가 운전계획 검증 필요"
        cases[f"{h:g}"]=dict(head_limit_mva=h,screen=screen,evidence=evidence,interpretation_ko=meaning)
    unchanged=all(sha(ROOT/p)==v for p,v in protected.items())
    checks=dict(original_files_unchanged=unchanged,
        all_powerflows_resolved=all(r["converged"] and not r.get("failure") for rows in traces.values() for r in rows),
        power_balance=all(abs(r["active_power_balance_error_mw"])<1e-6 and abs(r["reactive_power_balance_error_mvar"])<1e-6
                          for rows in traces.values() for r in rows),
        independent_schedule_audits=all(a["passed"] for a in audits.values()),
        nr_crosschecks=all(c["passed"] for c in cross),
        all_requested_cases_resolved=all(c["evidence"]["joint"]["status"]!="screen_pass_only" for c in cases.values()),
        monotone_exceedance=all(all(cases[f"{b:g}"]["screen"][m]["violation_intervals"]>=cases[f"{a:g}"]["screen"][m]["violation_intervals"]
                                  for a,b in zip(heads,heads[1:])) for m in MODES))
    verification=dict(passed=all(checks.values()),checks=checks,repeat_errors=repeat_errors,
                      witness_audits=audits,nr_crosscheck_count=len(cross))
    dump(out/"verification.json",verification)
    if not verification["passed"]:raise ValueError(verification)
    result=dict(version=cfg["version"],intervals=n,duration_h=n/12,cases=cases,witnesses=witnesses,
        unique_ac_states=len(cache),runtime_s=time.perf_counter()-start,verified=True,
        method=cfg["method"],limitations=cfg["limitations"])
    dump(out/"results.json",result)
    render(out,cfg,result)
    dump(out/"manifest.json",dict(config_sha256=sha(args.config),script_sha256=sha(Path(__file__)),
        versions={p:importlib.metadata.version(p) for p in ("numpy","scipy","matplotlib","pandapower")},
        generated_files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="manifest.json"}))
    print(json.dumps({"passed":verification["passed"],"unique_ac_states":len(cache),
                     "output":str(out),"runtime_s":result["runtime_s"]},indent=2),flush=True)


if __name__=="__main__":main()
