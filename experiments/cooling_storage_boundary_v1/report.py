"""Assemble classifications only from completed AC, scheduling, and impossibility evidence.

Run after caps.py, schedule.py and physical_screen.py; no new dispatch or network
solution is implied by generating the report. The two plots use identical peak windows.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cooling_storage_boundary_v1"
OLD = ROOT / "outputs/cooling_pcc_limits_v1"
HEADS = (40., 32.5, 32., 31.5, 31., 30.5, 30.)
POLICIES = ("ess_only", "tes_only", "joint")
LABELS = {"pass": "준수", "physically_impossible": "출력 부족",
          "not_needed_not_run": "미실행", "unresolved": "미확인"}
TOL = 1e-7


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def capdir(h):
    return (OLD if h in (40., 32.5, 30.) else OUT/"caps")/f"head_{h:g}"


def hmin(n):
    mins = int(n)*5
    return "0분" if not mins else ((f"{mins//60}시간 " if mins >= 60 else "")+
                                     (f"{mins%60}분" if mins%60 else "")).strip()


def collect():
    evidence = OUT/"physical_screen/summary.json"
    screen = read(evidence)
    if screen["interval_count"]!=1438:
        raise ValueError("Unexpected number of physical screen intervals")
    inputs = [evidence]
    rows, cases = [], {}
    for head in HEADS:
        key = f"{head:g}"
        p = capdir(head)/"summary.json"
        inputs.append(p)
        cap = read(p)
        assert cap["passed"] and cap["head_limit_mva"]==head and cap["intervals"]==1438
        n0 = cap["no_storage"]
        assert n0["unresolved_intervals"]==0
        entry = dict(head_mva=head, baseline_violation_bins=n0["violation_intervals"],
                     baseline_violation_min=5*n0["violation_intervals"])
        if head==40:
            entry.update({s:"not_needed_not_run" for s in POLICIES})
        else:
            d = OUT/f"dispatch/head_{key}"
            p = d/"summary.json"
            inputs.append(p)
            entity = read(p)
            assert entity["passed"] and entity["head_limit_mva"]==head and entity["intervals"]==1438
            assert entity["no_storage"]==n0
            for item, sha in read(d/"output_manifest.json").items():
                if digest(d/item)!=sha:
                    raise ValueError(f"Changed schedule artifact: {d/item}")
            for s in POLICIES:
                z = entity["strategies"][s]
                proof = screen["scenarios"][key][s]["certified_impossible_intervals"]>0
                if z["actual_grid_verified"]:
                    assert z["feasible"] and z["grid"]["violation_intervals"]==0
                    assert z["independent_audit"]["passed"] and not proof
                    p = d/s/"schedule_and_ac_5min.csv"
                    tab = pd.read_csv(p)
                    assert len(tab)==1438 and np.allclose(np.diff(tab.time_h),1/12)
                    assert (tab.max_line_loading_percent<=100+TOL).all()
                    assert (tab.min_voltage_pu>=.95-TOL).all() and (tab.max_voltage_pu<=1.05+TOL).all()
                    assert (tab.head_s_mva<=head+TOL).all() and (tab.pcc_mw<=tab.pcc_upper_mw+TOL).all()
                    assert (tab.ess_q_mvar==0).all()
                    for name, active in (("ess", s!="tes_only"), ("tes", s!="ess_only")):
                        if active:
                            assert abs(tab[name+"_soc_start"].iloc[0]-.5)<TOL
                            assert abs(tab[name+"_soc_end"].iloc[-1]-.5)<TOL
                    cases[head,s] = tab
                    entry[s] = "pass"
                else:
                    assert z["status"]=="infeasible"
                    entry[s] = "physically_impossible" if proof else "unresolved"
        if n0["violation_intervals"]==0:
            kind = "저장장치 불필요"
        elif "pass" in (entry["ess_only"],entry["tes_only"]):
            kind = "단독 운전 가능"
        elif entry["joint"]=="pass" and entry["ess_only"]==entry["tes_only"]=="physically_impossible":
            kind = "공동운전 필요"
        elif entry["joint"]=="physically_impossible":
            kind = "공동운전도 출력 부족"
        else:
            kind = "분류 보류"
        entry["classification_ko"] = kind
        rows.append(entry)
    return rows, cases, screen, inputs


def plot(cases,screen):
    plt.rcParams.update({"font.family":"Malgun Gothic","font.size":10.5,"axes.unicode_minus":False,
                         "svg.fonttype":"path","axes.spines.top":False,"axes.spines.right":False})
    i = screen["strategies"]["no_storage"]["peak_interval"]
    orig = read(capdir(32.5)/"no_storage_ac.json")
    baseline = np.array([r["head_s_mva"] for r in orig])
    t = cases[32.,"joint"].time_h.to_numpy()
    mask = np.abs(t-t[i])<=2.02
    window = (t[mask][0], t[mask][-1])
    fig, ax = plt.subplots(3,1,figsize=(10.7,7.8),sharex=True,gridspec_kw={"height_ratios":[1,1,.94]})
    fig.subplots_adjust(left=.11,right=.975,top=.86,bottom=.13,hspace=.55)
    fig.text(.107,.962,"공급한도가 32.5에서 32.0 MVA로 낮아질 때 필요한 운전",size=20,weight="bold",color="#173d4b")
    fig.text(.108,.918,"가장 혼잡한 시점 전후 4시간 확대  ·  각 선은 5분 구간 평균  ·  같은 부하와 설비로 비교",color="#4f6372",size=11)
    for a,head,s,title,col in [(ax[0],32.5,"ess_only","(a) 32.5 MVA: 배터리 단독 운전","#1768a1"),
                                (ax[1],32.,"joint","(b) 32.0 MVA: 배터리와 냉수 저장장치 공동운전","#007a72")]:
        series = cases[head,s]
        a.step(t[mask],baseline[mask],where="post",lw=1.5,label="저장장치 미사용",color="#88939e")
        a.step(t[mask],series.head_s_mva[mask],where="post",lw=1.9,label="저장장치 운전 후",color=col)
        a.axhline(head,ls="--",color="#a54532",lw=1.15,label="상위계통 공급한도")
        a.set_title(title,loc="left",fontweight="bold",color="#173d4b",fontsize=12,pad=5)
        a.set_ylabel("상위계통 수전량\n(MVA)")
        a.legend(loc="lower left",fontsize=8.5,ncol=3,framealpha=.93,edgecolor="none",borderpad=.3)
    lo = min(baseline[mask].min(),cases[32.5,"ess_only"].head_s_mva[mask].min(),cases[32.,"joint"].head_s_mva[mask].min())
    for a in ax[:2]:
        a.set_ylim(lo-.65,baseline[mask].max()+.28)
    s = cases[32.,"joint"]
    es = s.ess_discharge_mw-s.ess_charge_mw
    ts = s.no_storage_pcc_mw-s.facility_p_mw
    np.testing.assert_allclose(es+ts,s.no_storage_pcc_mw-s.pcc_mw,atol=1e-8,rtol=0)
    ax[2].axhline(0,color="#80909b",lw=.7)
    ax[2].step(t[mask],es[mask],where="post",color="#1768a1",label="ESS 전력 기여",lw=1.7)
    ax[2].step(t[mask],ts[mask],where="post",color="#ce752a",label="TES 냉각전력 기여",lw=1.7)
    ax[2].set_title("(c) 32.0 MVA: 저장장치별 PCC 수전전력 감축 기여",loc="left",fontweight="bold",color="#173d4b",fontsize=12)
    ax[2].set_ylabel("PCC 감축량\n(MW)")
    ax[2].legend(loc="upper left",ncol=2,edgecolor="none",framealpha=.92,fontsize=8.5)
    ax[2].set_xlabel("경과 시간 (h)")
    for a in ax:
        a.set_xlim(*window)
        a.grid(axis="y",color="#dfe7eb",lw=.65)
        a.set_axisbelow(True)
        for spine in a.spines.values(): spine.set_color("#9dabb4")
        a.tick_params(length=3,color="#81909b")
        a.yaxis.set_major_locator(MaxNLocator(5))
    fig.text(.108,.032,"실행 가능한 스케줄의 AC 조류계산 결과. (c) 양수는 수전 감축, 음수는 충전. TES 값은 열출력(MWth)이 아닙니다.",size=9,color="#506775")
    for ext in ("png","svg"):
        fig.savefig(OUT/f"representative_dispatch.{ext}",dpi=185,facecolor="white")
    plt.close(fig)


def build():
    rows,cases,screen,inputs = collect()
    with (OUT/"scenario_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    plot(cases,screen)
    i = screen["strategies"]["no_storage"]["peak_interval"]
    s = cases[32.,"joint"].iloc[i]
    es = s.ess_discharge_mw-s.ess_charge_mw
    ts = s.no_storage_pcc_mw-s.facility_p_mw
    table = "".join("<tr>"+"".join(f"<td>{html.escape(str(val))}</td>" for val in
        (f"{r['head_mva']:g}",hmin(r["baseline_violation_bins"]),*[LABELS[r[x]] for x in POLICIES],r["classification_ko"]))+"</tr>" for r in rows)
    links = " · ".join(f'<a href="dispatch/head_{r["head_mva"]:g}/summary.json">{r["head_mva"]:g} MVA</a>'
                       for r in rows if r["head_mva"]!=40)
    rep = []
    for head,st,name in [(32.5,"ess_only","32.5 MVA · ESS 단독"),(32.,"joint","32 MVA · 공동운전")]:
        k = cases[head,st]
        ess_soc = f"{k.ess_soc_end.iloc[-1]:.0%}"
        tes_soc = f"{k.tes_soc_end.iloc[-1]:.0%}" if st=="joint" else "미사용"
        rep.append(f"<tr><td>{name}</td><td>{k.head_s_mva.max():.4f}</td><td>{k.min_voltage_pu.min():.4f}</td><td>{k.max_line_loading_percent.max():.2f}</td><td>{ess_soc} / {tes_soc}</td></tr>")
    text = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>공급한도별 저장장치 운전 검증</title>
<style>body{{max-width:1020px;margin:3rem auto;padding:0 1.5rem 3rem;font:16px/1.7 'Malgun Gothic',sans-serif;color:#223944}}h1,h2{{line-height:1.3;color:#133c4a}}h2{{margin-top:2.2rem}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;border-bottom:1px solid #dce5e9;padding:.45rem}}th{{background:#eff5f6}}img{{width:100%;height:auto}}a{{color:#086a83}}small{{color:#48606a}}</style>
<h1>상위계통 공급한도별 저장장치 운전 검증</h1>
<p>문헌 기반 냉각모델과 동일한 IT 부하에서 공급한도만 바꾸었다. 무저장 기준, ESS 단독, TES 단독, 공동운전을 비교했다. 5분 평균 1,438개 구간(119시간 50분)에 대한 결과다.</p>
<table><tr><th>상위한도 (MVA)</th><th>무저장 시 위반 시간</th><th>ESS 단독</th><th>TES 단독</th><th>공동운전</th><th>분류</th></tr>{table}</table>
<p><small>준수: SOC 복구 및 설비·PCC 제약 검증 후, 실제 운전 P·Q로 모든 구간에서 AC 조류계산 통과. 출력 부족: 보수적인 PCC 상한을 푼 결과뿐 아니라 AC 물리 하한으로도 적어도 한 구간에서 준수 불가. 40 MVA는 앞 단계의 무저장 검증을 재사용했고 장치 운전을 새로 최적화하지 않았다.</small></p>
<h2>대표 운전계획</h2>
<table><tr><th>시나리오</th><th>최대 상위 수전량 (MVA)</th><th>최저 모선전압 (p.u.)</th><th>최대 선로 부하율 (%)</th><th>종료 SOC (ESS / TES)</th></tr>{''.join(rep)}</table>
<img src="representative_dispatch.png" alt="두 대표 조건의 상위계통 수전량과 32 MVA 공동운전의 ESS 및 TES 감축 기여">
<p>{s.time_h:.2f}시간 시점, 32 MVA 공동 스케줄: ESS 순감축 {es:.3f} MW, TES에 의한 냉각설비 수전 감축 {ts:.3f} MW. PCC에서 {s.no_storage_pcc_mw:.3f} → {s.pcc_mw:.3f} MW, 계통 입구 수전량은 {s.head_s_mva:.3f} MVA. 두 지점과 단위가 다르다.</p>
<h2>어떤 조건으로 판정했나</h2><ul><li>Modified IEEE 33-bus, 12.66 kV, 2번 모선 AIDC. 배경부하 피크 3.715 MW, 전압 0.95–1.05 p.u., 선로 정격 유지. 공급한도는 비교 시나리오이며 실제 변압기 명판값이 아니다.</li>
<li>ESS 1 MW / 4 MWh, TES 3 MWth / 10 MWhth. 각 충·방전 효율 90%, 활성 장치 초기·종료 SOC 50%. ESS는 무효전력을 조정하지 않으며 냉각 조정 후 시설 전력에 지상 역률 0.98을 적용했다.</li>
<li>5분 PCC 상한 및 충·방전 상호 배타, SOC 범위·재충전·종료 복구를 지켰다. TES 충·방전은 해당 5분 안의 10초 냉동부하 최솟값·최댓값을 반영했다. 전압·선로·상위한도는 5분 평균 운전점 기준이며 순간 과도현상 검증은 아니다.</li>
<li>무저장·단독 방식이 불가능한지와 공동 방식에서 해를 찾았는지를 별도로 확인했다. 정격방전 시험은 SOC를 무시한 낙관적 순간 시험이지 운전 가능한 스케줄이 아니다. AC 물리 하한을 따로 계산해 보수적인 PCC 상한 때문에 단독운전이 탈락한 것인지도 구분했다.</li>
<li>수요를 미리 안다고 두고 총 수전 에너지를 최소화했다. 요금·열화·보상·DFL은 미포함이다. 선택한 등급들은 이 부하 기록에 대한 대표 조건이지 보편적인 계통용량 경계는 아니다.</li></ul>
<p>자료: <a href="scenario_comparison.csv">시나리오 비교표</a> · <a href="physical_screen/summary.json">순간 출력 한계 및 물리 하한</a> · <a href="dispatch/head_32/joint/schedule_and_ac_5min.csv">32 MVA 공동운전 시계열</a>. 개별 운전 결과: {links}.</p></html>"""
    (OUT/"report_ko.html").write_text(text,encoding="utf-8")
    (OUT/"report_manifest.json").write_text(json.dumps(
        {"inputs":{p.relative_to(ROOT).as_posix():digest(p) for p in inputs},
         "outputs":{p:digest(OUT/p) for p in ("scenario_comparison.csv","representative_dispatch.png","representative_dispatch.svg","report_ko.html")}},
        ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    build()
