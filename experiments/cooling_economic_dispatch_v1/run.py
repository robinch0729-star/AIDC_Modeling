"""Economic MILP: reprice an energy reference, run joint dispatch, replay 5-min AC.

Run in the installed grid environment: python experiments/cooling_economic_dispatch_v1/run.py
"""
import argparse
import importlib.util
import importlib.metadata
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read, sha, dump
from aidc.coordination.aidc.bounded_ess_tes_scheduler import solve_joint_schedule
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from tariff import tariff_frame

HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs"/HERE.name
def module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def run(head,cases,include_adders=False,*,wear_scenario=None):
    exp=read(HERE/"config.json")
    if head not in exp["heads_mva"]: raise ValueError("Unknown scenario")
    hist=module(ROOT/"experiments/cooling_storage_boundary_v1/schedule.py","_dispatch_audit")
    cfg=read(hist.STUDY/"config.json")
    caplib=hist.cap_module()
    frame, model, storage, tc, ref, bg, alpha, joint=caplib.load_inputs(cfg)
    _,study=caplib.load_helpers()
    capdir=ROOT/("outputs/cooling_storage_boundary_v1/caps" if head==32 else "outputs/cooling_pcc_limits_v1")/f"head_{head:g}"
    capcsv=capdir/"joint_upper_q/limits_5min.csv"
    caps=read(capdir/"summary.json")
    assert caps["passed"] and caps["head_limit_mva"]==head
    if (capdir/"output_manifest.json").exists():
        manifest=read(capdir/"output_manifest.json")
        assert manifest["joint_upper_q/limits_5min.csv"]==sha(capcsv) and manifest["summary.json"]==sha(capdir/"summary.json")
    tab=hist.aligned_table(capcsv,frame,bg,alpha,joint)
    assert len(tab)==cfg["expected_intervals"] and len(tab)==1438
    base=frame[list(caplib.FIELDS)].to_dict("records")
    tariff=tariff_frame(tab.timestamp_utc).reset_index(drop=True)
    adders=read(HERE/"adders.json") if include_adders else {}
    per_kwh_extra=sum(adders.get("rates_krw_per_kwh",{}).values())
    prices=tariff.price_krw_per_kwh.to_numpy()+per_kwh_extra
    dt=storage["step_s"]/3600
    w=exp["wear"]
    if wear_scenario is None:
        wear_basis="pack_cost_over_lifetime_ac_discharge"
        nominal=w["pack_usd_per_dc_kwh"]*w["krw_per_usd"]/(w["lifetime_dc_discharge_efc"]*storage["ess"]["discharge_efficiency"])
    else:
        wear_parameter=read(wear_scenario)
        wear_basis=wear_parameter["basis"]
        if wear_basis!="linear_cost_per_ac_discharged_kwh":
            raise ValueError(f"Unsupported cost basis: {wear_basis}")
        usd=wear_parameter["usd_per_discharged_kwh"]
        if not np.isfinite(usd) or usd < 0: raise ValueError("Invalid discharge cost")
        nominal=usd*w["krw_per_usd"]
    args=(base,tab.pcc_upper_mw.to_list(),tc,model,storage["ess"])
    kwargs=dict(dt_h=dt,initial_ess_soc=storage["initial_soc"],terminal_ess_soc=storage["terminal_soc"],
                initial_tes_soc=storage["initial_soc"],terminal_tes_soc=storage["terminal_soc"],
                use_ess=True,use_tes=True,cop=storage["cop"],time_limit_s=exp["solver_time_limit_seconds"],
                tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
    for case in cases:
        dst=(OUT/"with_per_kwh_adders" if include_adders else OUT)/f"head_{head:g}"/case
        dst.mkdir(parents=True,exist_ok=True)
        deg=0. if case=="no_wear" else nominal
        old=ROOT/"outputs/cooling_storage_boundary_v1/dispatch"/f"head_{head:g}"
        files=[HERE/"config.json",HERE/"tariff.py",HERE/"run.py",Path(hist.__file__),capcsv,capdir/"summary.json",hist.STUDY/"config.json",
               ROOT/cfg["network_reference"],ROOT/cfg["background_profiles"],ROOT/cfg["baseline_dir"]/"baseline_5min.csv",
               ROOT/cfg["baseline_dir"]/"model_config_snapshot.json",ROOT/cfg["baseline_dir"]/"storage_config_snapshot.json",ROOT/cfg["baseline_dir"]/"tes_config_snapshot.json",
               ROOT/"src/aidc/coordination/aidc/economic_ess_tes_scheduler.py",ROOT/"src/aidc/coordination/aidc/bounded_ess_tes_scheduler.py"]
        if include_adders: files.append(HERE/"adders.json")
        if wear_scenario is not None: files.append(wear_scenario)
        print(f"{head:g} {case} (adder={per_kwh_extra}): solving or retrieving verified energy-minimum reference",flush=True)
        if case=="energy_reference" and (old/"joint/summary.json").is_file():
            man=read(old/"output_manifest.json")
            for item in ("joint/summary.json","joint/schedule_and_ac_5min.csv","joint/independent_schedule_audit.json"):
                assert sha(old/item)==man[item]
                files.append(old/item)
            summary=read(old/"joint/summary.json")
            assert summary["actual_grid_verified"] and summary["optimal"] and summary["cap_policy"]=="joint_upper_q"
            rows=pd.read_csv(old/"joint/schedule_and_ac_5min.csv")
            np.testing.assert_array_equal(pd.to_datetime(rows.timestamp_utc,utc=True),pd.to_datetime(tab.timestamp_utc,utc=True))
            np.testing.assert_allclose(rows.pcc_upper_mw,tab.pcc_upper_mw,atol=1e-8,rtol=0)
            np.testing.assert_allclose(rows.no_storage_pcc_mw,tab.no_storage_pcc_mw,atol=1e-8,rtol=0)
            solver=summary["solver"]; grid=summary["grid"]; status=summary["status"]; optimal=summary["optimal"]
            audit=read(old/"joint/independent_schedule_audit.json"); assert audit["passed"]
            source="Archived joint, minimum-import-energy schedule and its audited AC results"
        else:
            if case=="energy_reference":
                sol=solve_joint_schedule(*args,objective=storage["objective"],**kwargs)
            else:
                sol=solve_economic_schedule(*args,objective="cost",prices_krw_per_kwh=prices,degradation_krw_per_kwh=deg,**kwargs)
            dump(dst/"solver_result.json",{k:v for k,v in sol.items() if k not in ("rows","schedule")})
            if not sol["feasible"] or not all(sol["checks"].values()): raise RuntimeError(str(sol["status"]))
            audit,rows=hist.audit(frame,tab,sol,tc,model,storage,cfg["facility_lagging_pf"],True,True)
            if not audit["passed"]: raise RuntimeError(str(audit))
            evaluate=study.make_evaluator(ref,head)
            print(f"{head:g} {case}: {sol['status']}; replaying {len(rows)} AC operating points",flush=True)
            ac=[evaluate(float(a),float(p),float(q)) for a,p,q in zip(alpha,rows.pcc_reconstructed_mw,rows.pcc_q_mvar)]
            grid=study.summarize(ac,head)
            for key in ("min_voltage_pu","max_voltage_pu","max_line_loading_percent","head_s_mva"):
                rows[key]=[r[key] for r in ac]
            solver=sol["solver"];status=sol["status"];optimal=sol["optimal"]
            source="New joint minimum-import-energy reference" if case=="energy_reference" else "New joint minimum-cost schedule"
        assert grid["intervals"]==len(tab) and grid["unresolved_intervals"]==0 and grid["violation_intervals"]==0
        for name in ("tariff_timestamp_kst","tou_period","price_krw_per_kwh"):
            rows[name]=tariff[name].to_numpy()
        rows["tou_energy_rate_krw_per_kwh"]=rows.price_krw_per_kwh
        rows["flat_adders_krw_per_kwh"]=per_kwh_extra
        rows["price_krw_per_kwh"]=prices
        rows["cost_purchase_krw"]=1000*dt*rows.pcc_reconstructed_mw*prices
        rows["cost_ess_cycling_krw"]=1000*dt*rows.ess_discharge_mw*deg
        bill=float(rows.cost_purchase_krw.sum()); wear=float(rows.cost_ess_cycling_krw.sum())
        if case!="energy_reference":
            assert abs(sol["metrics"]["total_cost_krw"]-(bill+wear))<0.02
        rec=dict(head_mva=head,case=case,source=source,status=status,optimal=optimal,solver=solver,
                 grid=grid,krw_per_usd=w["krw_per_usd"],fx_policy=w["fx_policy"],wear_basis=wear_basis,
                 nominal_wear_krw_per_kwh=nominal,applied_wear_krw_per_kwh=deg,flat_adders_krw_per_kwh=per_kwh_extra,
                 energy_bill_krw=bill,wear_krw=wear,total_krw=bill+wear,
                 ess_discharge_mwh=float(dt*rows.ess_discharge_mw.sum()),tes_discharge_mwh_th=float(dt*rows.tes_discharge_mw_th.sum()),
                 import_mwh=float(dt*rows.pcc_reconstructed_mw.sum()),cap_violation_mw=audit["errors"]["cap_violation_mw"],
                 initial_ess_soc=float(rows.ess_soc_start.iloc[0]),terminal_ess_soc=float(rows.ess_soc_end.iloc[-1]),
                 initial_tes_soc=float(rows.tes_soc_start.iloc[0]),terminal_tes_soc=float(rows.tes_soc_end.iloc[-1]),
                 no_storage_violation_intervals=caps["no_storage"]["violation_intervals"],
                 no_storage_energy_bill_krw=float(1000*dt*np.dot(prices,tab.no_storage_pcc_mw)),
                 tariff_period_counts={str(k):int(v) for k,v in tariff.tou_period.value_counts().items()},
                 first_tariff_bin=str(tariff.tariff_timestamp_kst.iloc[0]),last_tariff_bin=str(tariff.tariff_timestamp_kst.iloc[-1]))
        rows.to_csv(dst/"schedule_and_ac_5min.csv",index=False,encoding="utf-8-sig")
        dump(dst/"independent_schedule_audit.json",audit)
        dump(dst/"run_manifest.json",dict(inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},runtime={k:importlib.metadata.version(k) for k in ("pandapower","numpy","scipy","pandas")},python=sys.version))
        dump(dst/"summary.json",rec)
        print(f"{head:g} {case}: done, total={bill+wear:.0f} KRW",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads",nargs="+",type=float,default=[40,32.5,32])
    p.add_argument("--cases",nargs="+",choices=("nominal","energy_reference","no_wear"),default=["nominal","energy_reference","no_wear"])
    p.add_argument("--include-adders",action="store_true",help="Supplement: add actual May variable riders, no demand charge or taxes")
    a=p.parse_args()
    for head in a.heads: run(head,a.cases,a.include_adders)
