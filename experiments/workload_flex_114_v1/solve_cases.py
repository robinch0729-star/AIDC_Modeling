"""One 32 MVA economic baseline per fixed workload; six independent 114 KRW/kWh offers.

Uses the billing, firm-commitment, notice and physical replay kernels of the
published S0 run. The selected economic schedule is frozen, not reselected
separately for each participation result. An infeasible baseline has no bid.
"""
import argparse
import importlib.util
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / HERE.name
OLD = ROOT / "outputs/cooling_flex_voluntary_heatmap_114_v1"
EXP = ROOT / "experiments/cooling_flex_voluntary_heatmap_114_v1"
CFG = read(EXP / "config.json")
HOURS = tuple(CFG["start_hours"])
DT = 1/12
PI = 114.
TARGET = "schedule_and_ac_5min.csv"
PORTS = ("ess_charge_mw","ess_discharge_mw","tes_charge_mw_th","tes_discharge_mw_th")
STATES = ("ess_energy_start_mwh","ess_energy_end_mwh","tes_energy_start_mwh_th","tes_energy_end_mwh_th")
TARIFF = ("tariff_timestamp_kst","tou_period","price_krw_per_kwh","tou_energy_rate_krw_per_kwh","flat_adders_krw_per_kwh")

def module(path):
    path = ROOT / path
    spec = importlib.util.spec_from_file_location("_workload_"+path.parent.name+path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def close(a,b,tol=1e-7):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)

def event_socs(row,raw,sel,j):
    for dev in ("ess","tes"):
        for name,frame in (("baseline",raw),("selected",sel)):
            row[f"{name}_{dev}_soc_start"] = float(frame[f"{dev}_soc_start"].iloc[j])

def verified_copy(src, key, dest, manifest, parent):
    p=src/key
    assert sha(p)==manifest[p.relative_to(parent).as_posix()], p
    shutil.copyfile(p,dest/key)

def archive_baseline(out):
    src=ROOT/CFG["baseline_dir"]
    assert read(OLD/"setup.json")["config"]==CFG
    parent=src.parent
    manifest=read(parent/"output_manifest.json")
    old_manifest=read(OLD/"output_manifest.json")
    bs=read(src/"summary.json")
    assert sha(src/"summary.json")==manifest[(src/"summary.json").relative_to(parent).as_posix()]
    assert bs["all_passed"] and bs["head_mva"]==32 and bs["grid"]["violation_intervals"]==0
    assert read(OLD/"summary.json")["all_cases_ac_passed"]
    dst=out/"baseline"
    dst.mkdir(parents=True,exist_ok=True)
    verified_copy(src,TARGET,dst,manifest,parent)
    bs.update(status="optimal",source=src.relative_to(ROOT).as_posix(),scenario="S0")
    dump(dst/"summary.json",bs)
    raw=pd.read_csv(src/TARGET)
    for h in HOURS:
        src_h=OLD/f"h{h}_p114"
        dst=out/f"h{h}"
        dst.mkdir(exist_ok=True)
        for nm in (TARGET,"event_12_bins.csv"):
            verified_copy(src_h,nm,dst,old_manifest,OLD)
        assert sha(src_h/"summary.json")==old_manifest[(src_h/"summary.json").relative_to(OLD).as_posix()]
        ss=read(src_h/"summary.json")
        assert ss["all_passed"] and ss["comparison"]["reward_krw_per_kwh"]==PI
        j=ss["event"]["start_index"]
        event_socs(ss["comparison"],raw,pd.read_csv(src_h/TARGET),j)
        ss.update(scenario="S0",source=src_h.relative_to(ROOT).as_posix(),status=ss["comparison"]["status"])
        dump(dst/"summary.json",ss)
    print("S0: reproduced from matching, hash-verified archive",flush=True)

def verify_saved(scenario):
    """Recompute settlement and delivery from selected schedules, not MILP outputs."""
    out=OUT/scenario
    baseline=read(out/"baseline/summary.json")
    if baseline["status"]=="infeasible":
        z=baseline["certificate"]
        if "ac_witness" in z:
            assert z["violation_bins"]>0 and z["maximum_gap_mw"]>1e-7
            close(z["minimum_pcc_mw"]-z["cap_mw"],z["maximum_gap_mw"])
        for h in HOURS:
            r=read(out/f"h{h}/summary.json")["comparison"]
            assert r["status"]=="baseline_infeasible"
            assert r["accepted_mw"] is None and r["additional_net_profit_krw"] is None
        return
    billing=module("experiments/cooling_billing_peak_wear21_v1/run.py")
    raw=pd.read_csv(out/"baseline"/TARGET)
    blocks,quarters,_=billing.billing_intervals(raw)
    def total(frame):
        s=billing.statistics(frame,blocks,quarters)
        return s["variable_krw"]+9810*1000*s["meter_peak_mw"]
    c0=total(raw)
    close(c0,baseline["statistics"]["total_cost_krw_conditional"],.002)
    times=pd.DatetimeIndex(pd.to_datetime(raw.tariff_timestamp_kst,utc=True)).tz_convert("Asia/Seoul")
    ni=int(times.get_loc(pd.Timestamp(CFG["notice_timestamp_kst"])))
    for h in HOURS:
        dst=out/f"h{h}"
        r=read(dst/"summary.json")["comparison"]
        rows=pd.read_csv(dst/TARGET)
        e=(times.date==pd.Timestamp(CFG["request_date_kst"]).date()) & (times.hour==h)
        assert e.sum()==12
        assert len(rows)==len(raw)==1438 and max(rows.head_s_mva)<=32+1e-7
        assert min(rows.min_voltage_pu)>=.95-1e-7 and max(rows.max_voltage_pu)<=1.05+1e-7
        assert max(rows.max_line_loading_percent)<=100+1e-7
        for port in PORTS+STATES: close(rows[port].iloc[:ni],raw[port].iloc[:ni])
        for d in ("ess","tes"):
            close(rows[f"{d}_soc_start"].iloc[ni],raw[f"{d}_soc_start"].iloc[ni])
            close(rows[f"{d}_soc_end"].iloc[-1],.5)
        q=r["accepted_mw"]
        assert -.0000001<=q<=1.0000001
        delta=(raw.pcc_reconstructed_mw-rows.pcc_reconstructed_mw)[e]
        assert delta.min()>=q-1e-7
        close(delta.sum()*1000*DT,r["actual_reduction_kwh"],.0002)
        close(delta.sum()*1000*DT,r["ess_incremental_contribution_kwh"]+r["tes_incremental_contribution_kwh_at_pcc"],.0002)
        cost=total(rows)-c0
        close(cost,r["additional_total_krw"],.002)
        close(q*1000,r["credited_kwh"])
        close(q*1000*PI,r["revenue_krw"],.001)
        close(q*1000*PI-cost,r["additional_net_profit_krw"],.002)
        assert r["ac_violation_intervals"]==r["ac_unresolved_intervals"]==0

def run(scenario):
    out=OUT/scenario
    if any((out/k/"summary.json").exists() for k in ("baseline",*(f"h{h}" for h in HOURS))):
        raise FileExistsError(f"Existing simulation evidence for {scenario}; use --verify-only")
    if scenario=="S0":
        archive_baseline(out)
        return
    from prepare_physics import load_case
    frame,model,st,tc,net,bg,alpha,bounds,capfile=load_case(scenario)
    hist=module("experiments/cooling_storage_boundary_v1/schedule.py")
    lib=hist.cap_module()
    billing=module("experiments/cooling_billing_peak_wear21_v1/run.py")
    peak=module("experiments/cooling_billing_peak_wear21_v1/peak_solver.py")
    firm=module(EXP/"firm_solver.py")
    notice=module("experiments/cooling_flex_heatmap_14_20_v1/notice.py")
    pf=read(hist.STUDY/"config.json")["facility_lagging_pf"]
    tab=hist.aligned_table(capfile,frame,bg,alpha,bounds)
    tariff=module("experiments/cooling_economic_dispatch_wallclock_v1/tariff.py").tariff_frame(tab.timestamp_utc)
    # Nominal S0 tariff excludes flat per-kWh adders, including in the objective.
    tariff["tou_energy_rate_krw_per_kwh"]=tariff.price_krw_per_kwh
    tariff["flat_adders_krw_per_kwh"]=0.
    blocks,all_blocks,_=billing.billing_intervals(tariff)
    assert len(tab)==len(frame)==1438 and len(blocks)==224 and len(all_blocks)==478
    times=pd.DatetimeIndex(pd.to_datetime(tariff.tariff_timestamp_kst,utc=True)).tz_convert("Asia/Seoul")
    ni=int(times.get_loc(pd.Timestamp(CFG["notice_timestamp_kst"])))
    assert ni==1025 and st["step_s"]==300
    caps=tab.pcc_upper_mw.to_numpy()
    prices=tariff.price_krw_per_kwh.to_numpy()
    charge=tab.tes_max_charge_mw_th.to_numpy()
    discharge=tab.tes_max_discharge_mw_th.to_numpy()
    coeff=marginal_pcc_coefficients(model,st["cop"],tc["pump_mw_per_mw_th"])
    low=tab.no_storage_pcc_mw.to_numpy()-st["ess"]["discharge_limit_mw"]-coeff["reduction_mwe_per_mwth"]*discharge
    floor,rate,wear=(CFG[k] for k in ("effective_external_billing_floor_mw","demand_rate_krw_per_kw_month","discharge_wear_krw_per_kwh"))
    assert (floor,rate,wear)==(0,9810,21) and CFG["maximum_service_mw"]==CFG["duration_hours"]==1
    _,gridlib=lib.load_helpers()
    evaluator=lru_cache(maxsize=None)(gridlib.make_evaluator(net,32))
    raw_inputs=frame[list(lib.FIELDS)].to_dict("records")
    base_dir=out/"baseline"
    base_dir.mkdir(parents=True,exist_ok=True)
    def infeasible(details):
        summary=dict(scenario=scenario,status="infeasible",statistics=None,head_mva=32,certificate=details,all_passed=None)
        dump(base_dir/"summary.json",summary)
        for hour in HOURS:
            dst=out/f"h{hour}"
            dst.mkdir(exist_ok=True)
            row=dict(case=f"h{hour}_p114",start_hour=hour,reward_krw_per_kwh=PI,status="baseline_infeasible")
            for k in ("accepted_mw","credited_kwh","revenue_krw","additional_total_krw","additional_net_profit_krw",
                      "ac_violation_intervals","ac_unresolved_intervals","minimum_reduction_mw",
                      "ess_incremental_contribution_kwh","tes_incremental_contribution_kwh_at_pcc",
                      "baseline_ess_soc_start","baseline_tes_soc_start","selected_ess_soc_start","selected_tes_soc_start"):
                row[k]=None
            dump(dst/"summary.json",dict(scenario=scenario,status=row["status"],comparison=row,grid=None,all_passed=None))
        print(f"{scenario}: baseline infeasible, six events N/A; {details}",flush=True)
    if np.any(low>caps+1e-7):
        i=int(np.argmax(low-caps))
        witness=hist.strongest_discharge_example(frame,tab,model,tc,st,True,True,net,evaluator)
        infeasible(dict(method="Instantaneous minimum PCC exceeds conservative PCC limit even at both discharge limits, neglecting SOC",
            worst_timestamp_kst=times[i].isoformat(),interval=i,minimum_pcc_mw=float(low[i]),cap_mw=float(caps[i]),
            maximum_gap_mw=float(low[i]-caps[i]),violation_bins=int((low>caps+1e-7).sum()),ac_witness=witness))
        return
    def solve():
        return solve_economic_schedule(raw_inputs,caps,tc,model,st["ess"],dt_h=DT,cop=st["cop"],time_limit_s=CFG["time_limit_s"],
            initial_ess_soc=st["initial_soc"],terminal_ess_soc=st["terminal_soc"],initial_tes_soc=st["initial_soc"],
            terminal_tes_soc=st["terminal_soc"],use_ess=True,use_tes=True,prices_krw_per_kwh=prices,
            degradation_krw_per_kwh=wear,tes_charge_upper_mw_th=charge,tes_discharge_upper_mw_th=discharge)
    def audit(sol,cert):
        assert sol["optimal"] and all(sol["checks"].values()) and cert["absolute_gap_krw"]<=.02
        checks,rows=hist.audit(frame,tab,sol,tc,model,st,pf,True,True)
        assert checks["passed"],checks
        for key in TARIFF: rows[key]=tariff[key].to_numpy()
        stats=billing.statistics(rows,blocks,all_blocks)
        stats["basic_charge_krw_conditional"]=rate*1000*max(floor,stats["meter_peak_mw"])
        stats["total_cost_krw_conditional"]=stats["variable_krw"]+stats["basic_charge_krw_conditional"]
        stats["pcc_energy_mwh"]=float(rows.pcc_reconstructed_mw.sum()*DT)
        close(stats["meter_peak_mw"],cert["meter_peak_mw"])
        close(stats["variable_krw"],sol["metrics"]["total_cost_krw"],.005)
        close([rows.ess_soc_start.iloc[0],rows.ess_soc_end.iloc[-1],rows.tes_soc_start.iloc[0],rows.tes_soc_end.iloc[-1]],[.5]*4)
        rows["cost_purchase_krw"]=rows.pcc_reconstructed_mw*DT*1000*prices
        rows["cost_ess_cycling_krw"]=rows.ess_discharge_mw*DT*1000*wear
        return rows,stats,checks
    def replay(rows):
        ac=[evaluator(float(a),float(p),float(q)) for a,p,q in zip(alpha,rows.pcc_reconstructed_mw,rows.pcc_q_mvar)]
        g=gridlib.summarize(ac,32)
        assert g["intervals"]==len(rows) and g["violation_intervals"]==g["unresolved_intervals"]==0,g
        for col in ("min_voltage_pu","max_voltage_pu","max_line_loading_percent","head_s_mva"):
            rows[col]=[v[col] for v in ac]
        return g
    print(f"{scenario}: economic baseline solve",flush=True)
    try:
        with peak.billing_peak(blocks,floor,rate) as cert:
            sol=solve()
    except RuntimeError as ex:
        if "Demand LP relaxation failed" not in str(ex) or "infeasible" not in str(ex).lower(): raise
        infeasible(dict(method="HiGHS infeasibility of the LP relaxation of the full baseline",solver_message=str(ex)))
        return
    raw,prev,checks=audit(sol,cert)
    print(f"{scenario}: baseline optimal; AC replay",flush=True)
    gbase=replay(raw)
    raw.to_csv(base_dir/TARGET,index=False,encoding="utf-8-sig")
    dump(base_dir/"summary.json",dict(scenario=scenario,status="optimal",head_mva=32,statistics=prev,certificate=cert,grid=gbase,physical_audit=checks,all_passed=True))
    base=raw.pcc_reconstructed_mw.to_numpy()
    for hour in HOURS:
        start=pd.Timestamp(f"{CFG['request_date_kst']}T{hour:02d}:00:00+09:00")
        j=int(times.get_loc(start)); k=j+12
        assert j>ni and times[k]==start+pd.Timedelta(hours=1)
        dst=out/f"h{hour}"
        dst.mkdir(exist_ok=True)
        print(f"{scenario}: hour {hour}, solve",flush=True)
        with firm.billing_firm_service(blocks,floor,rate,base,caps,j,k,0.,1.,PI,DT) as cert:
            with notice.frozen_prefix(raw,ni) as nt:
                sol=solve()
        sel,stats,checks=audit(sol,cert)
        for c in PORTS+STATES: close(sel[c].iloc[:ni],raw[c].iloc[:ni])
        for d in ("ess","tes"): close(sel[f"{d}_soc_start"].iloc[ni],raw[f"{d}_soc_start"].iloc[ni])
        q=float(cert["accepted_mw"]); rev=q*1000*PI
        delta=stats["total_cost_krw_conditional"]-prev["total_cost_krw_conditional"]; profit=rev-delta
        assert delta>=-.02
        close(rev,cert["revenue_krw"],.001)
        decline=profit<=CFG["nonparticipation_tolerance_krw"]
        if decline:
            sel,stats=raw.copy(),prev.copy()
            q=rev=profit=delta=0.
            grid=gbase
        else: grid=replay(sel)
        red=base-sel.pcc_reconstructed_mw.to_numpy()
        ed=sel.ess_discharge_mw.to_numpy()-raw.ess_discharge_mw.to_numpy()
        ec=raw.ess_charge_mw.to_numpy()-sel.ess_charge_mw.to_numpy()
        td=coeff["reduction_mwe_per_mwth"]*(sel.tes_discharge_mw_th.to_numpy()-raw.tes_discharge_mw_th.to_numpy())
        tq=coeff["increase_mwe_per_mwth"]*(raw.tes_charge_mw_th.to_numpy()-sel.tes_charge_mw_th.to_numpy())
        close(red,ed+ec+td+tq)
        assert red[j:k].min()>=q-1e-7
        def energy(a): return float(np.sum(a[j:k])*DT*1000)
        row=dict(case=f"h{hour}_p114",start_hour=hour,reward_krw_per_kwh=PI,status="nonparticipation" if decline else "participation",
            accepted_mw=q,credited_kwh=q*1000,revenue_krw=rev,additional_total_krw=delta,additional_net_profit_krw=profit,
            actual_reduction_kwh=energy(red),minimum_reduction_mw=float(red[j:k].min()),
            additional_purchase_krw=stats["purchase_krw"]-prev["purchase_krw"],additional_wear_krw=stats["wear_krw"]-prev["wear_krw"],
            additional_basic_krw=stats["basic_charge_krw_conditional"]-prev["basic_charge_krw_conditional"],
            ess_incremental_contribution_kwh=energy(ed+ec),tes_incremental_contribution_kwh_at_pcc=energy(td+tq),
            ess_additional_discharge_kwh=energy(ed),ess_avoided_charge_kwh=energy(ec),tes_additional_discharge_kwh_at_pcc=energy(td),
            tes_avoided_charge_kwh_at_pcc=energy(tq),optimistic_firm_output_ceiling_mw=float((base-low)[j:k].min()),meter_peak_mw=stats["meter_peak_mw"],
            absolute_gap_krw=cert["absolute_gap_krw"],ac_violation_intervals=grid["violation_intervals"],ac_unresolved_intervals=grid["unresolved_intervals"])
        event_socs(row,raw,sel,j)
        sel["baseline_pcc_mw"]=base; sel["additional_reduction_mw"]=red
        sel["additional_ess_contribution_mw"]=ed+ec;sel["additional_tes_contribution_mw_at_pcc"]=td+tq
        sel["in_event"]=(np.arange(len(sel))>=j)&(np.arange(len(sel))<k)
        sel["before_notice"]=np.arange(len(sel))<ni
        sel["credited_service_mw"]=np.where(sel.in_event,q,0.);sel["service_revenue_krw"]=sel.credited_service_mw*1000*DT*PI
        for c in PORTS: sel[f"baseline_{c}"]=raw[c]
        sel.to_csv(dst/TARGET,index=False,encoding="utf-8-sig")
        sel.iloc[j:k].to_csv(dst/"event_12_bins.csv",index=False,encoding="utf-8-sig")
        dump(dst/"summary.json",dict(scenario=scenario,status=row["status"],comparison=row,statistics=stats,grid=grid,all_passed=True,
            certificate=cert,candidate_physical_audit=checks,notification=nt,
            event=dict(start_index=j,end_index_exclusive=k,start_kst=start.isoformat(),bins=12,notice_kst=CFG["notice_timestamp_kst"])))
        print(f"{scenario}: h{hour} validated; {q:.6f} MW, {profit:.2f} KRW",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenario",choices=[f"S{i}" for i in range(5)])
    ap.add_argument("--verify-only",action="store_true")
    args=ap.parse_args()
    if not args.verify_only: run(args.scenario)
    verify_saved(args.scenario)
    print(f"{args.scenario}: saved evidence independently checked",flush=True)
