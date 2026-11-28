"""Cost one firm PCC-load-reduction event against the frozen 32 MVA economic baseline.

Usage: .venv-grid/Scripts/python experiments/cooling_flex_service_v1/run.py
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read, sha, dump
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.coordination.aidc.economic_inputs import require_current_baseline_fx
from aidc.facility.tes_flexibility import marginal_pcc_coefficients
from event import select_window, settle_delivery
from capacity import maximum_uniform_reduction

HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs"/HERE.name
def load(path, name):
    sp=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod

def run():
    cfg=read(HERE/"config.json")
    bd=ROOT/cfg["baseline"]; cd=ROOT/cfg["cap_dir"]
    b=read(bd/"summary.json")
    require_current_baseline_fx(b)
    raw=pd.read_csv(bd/"schedule_and_ac_5min.csv")
    hist=load(ROOT/"experiments/cooling_storage_boundary_v1/schedule.py","_hist_event_audit")
    tariff=load(ROOT/"experiments/cooling_economic_dispatch_v1/tariff.py","_event_tariff")
    caplib=hist.cap_module(); cc=read(hist.STUDY/"config.json")
    frame,model,storage,tc,ref,bg,alpha,bounds=caplib.load_inputs(cc)
    head=float(cfg["head_limit_mva"]); n=len(raw); dt=storage["step_s"]/3600
    tab=hist.aligned_table(cd/"joint_upper_q/limits_5min.csv",frame,bg,alpha,bounds)
    assert head==b["head_mva"]==32 and b["optimal"] and b["case"]=="nominal" and b["flat_adders_krw_per_kwh"]==0
    assert read(bd/"independent_schedule_audit.json")["passed"]
    assert n==b["grid"]["intervals"]==len(tab)==1438 and b["grid"]["violation_intervals"]==b["grid"]["unresolved_intervals"]==0
    inputs=read(bd/"run_manifest.json")["inputs"].copy()
    for p in ([HERE/f for f in ("config.json","run.py","event.py","capacity.py")]+
              [bd/f for f in ("summary.json","run_manifest.json","independent_schedule_audit.json","schedule_and_ac_5min.csv")]):
        inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    if any(sha(ROOT/p)!=d for p,d in inputs.items()):
        raise ValueError("Frozen experiment inputs do not match current files")
    eq=lambda a,b: np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
    eq(raw.time_h,tab.time_h); eq(raw.pcc_upper_mw,tab.pcc_upper_mw);eq(raw.pcc_reconstructed_mw,raw.pcc_mw)
    eq(raw.no_storage_pcc_mw,tab.no_storage_pcc_mw); eq(raw.head_s_mva.max(),b["grid"]["max_head_s_mva"])
    np.testing.assert_array_equal(pd.to_datetime(raw.timestamp_utc,utc=True),pd.to_datetime(tab.timestamp_utc,utc=True))
    rates=tariff.tariff_frame(tab.timestamp_utc)
    np.testing.assert_array_equal(pd.to_datetime(raw.tariff_timestamp_kst,utc=True),
                                  pd.to_datetime(rates.tariff_timestamp_kst,utc=True))
    eq(raw.price_krw_per_kwh,rates.price_krw_per_kwh)
    refp=raw.pcc_reconstructed_mw.to_numpy(); prices=raw.price_krw_per_kwh.to_numpy()
    sec=storage["ess"]; deg=b["applied_wear_krw_per_kwh"]
    def totals(p,dis):
        return 1000*dt*np.dot(prices,p), 1000*dt*deg*np.sum(dis)
    base_purchase,base_wear=totals(refp,raw.ess_discharge_mw)
    np.testing.assert_allclose((base_purchase,base_wear,base_purchase+base_wear),
                               (b["energy_bill_krw"],b["wear_krw"],cfg["baseline_expected_krw"]),atol=.01,rtol=0)
    bins=cfg["event_bins"]; j,means=select_window(raw.head_s_mva.to_numpy(),head,bins)
    idx=np.arange(j,j+bins); mark=np.zeros(n,dtype=bool);mark[idx]=True
    zt=rates.tariff_timestamp_kst; utc=pd.to_datetime(tab.timestamp_utc,utc=True)
    event=dict(start_index=j,end_index_exclusive=j+bins,bins=bins,windows_examined=len(means),
               start_kst=zt.iloc[j].isoformat(),end_kst=(zt.iloc[j+bins-1]+pd.Timedelta(hours=dt)).isoformat(),
               start_source_utc=utc.iloc[j].isoformat(),end_source_utc=(utc.iloc[j+bins-1]+pd.Timedelta(hours=dt)).isoformat(),
               mean_headroom_mva=float(means[j]),tariff_periods=raw.tou_period.iloc[idx].unique().tolist())
    OUT.mkdir(parents=True,exist_ok=True)
    windows=pd.DataFrame(dict(start_index=np.arange(len(means)),start_kst=zt.iloc[:len(means)].to_numpy(),mean_headroom_mva=means))
    windows.to_csv(OUT/"baseline_window_ranking.csv",index=False,encoding="utf-8-sig")
    print(f"Selected {j}..{j+bins-1}, mean margin {means[j]:.8f} MVA",flush=True)
    orig=tab.pcc_upper_mw.to_numpy()
    base=frame[list(caplib.FIELDS)].to_dict("records")
    qa=tab.tes_max_charge_mw_th.to_numpy(); qd=tab.tes_max_discharge_mw_th.to_numpy()
    coeff=marginal_pcc_coefficients(model,storage["cop"],tc["pump_mw_per_mw_th"])
    def caps_for(mw):
        caps=orig.copy()
        caps[idx]=np.minimum(caps[idx],refp[idx]-mw)
        return caps
    def solve(mw):
        return solve_economic_schedule(base,caps_for(mw),tc,model,sec,
              dt_h=dt,initial_ess_soc=storage["initial_soc"],terminal_ess_soc=storage["terminal_soc"],
              initial_tes_soc=storage["initial_soc"],terminal_tes_soc=storage["terminal_soc"],
              use_ess=True,use_tes=True,cop=storage["cop"],time_limit_s=180,
              tes_charge_upper_mw_th=qa,tes_discharge_upper_mw_th=qd,
              prices_krw_per_kwh=prices,degradation_krw_per_kwh=deg)
    request=cfg["request_mw"];sol=solve(request)
    feasible=sol["feasible"];target=request;cert=None
    dump(OUT/"requested_solver.json",{k:v for k,v in sol.items() if k not in ("rows","schedule")})
    if not feasible:
        if sol["status"]!="infeasible": raise RuntimeError("Solver did not establish request feasibility: "+sol["status"])
        cert,sol=maximum_uniform_reduction(refp,tab.no_storage_pcc_mw.to_numpy(),idx,
              sec["discharge_limit_mw"],qd,coeff["reduction_mwe_per_mwth"],solve,known_solutions={request:sol})
        target=cert["feasible_lower_mw"]
    if not sol["optimal"] or not all(sol["checks"].values()): raise RuntimeError("Uncertified cost schedule")
    audit,rows=hist.audit(frame,tab,sol,tc,model,storage,cc["facility_lagging_pf"],True,True)
    if not audit["passed"]:raise RuntimeError(str(audit))
    actual=rows.pcc_reconstructed_mw.to_numpy()
    met=settle_delivery(refp,actual,j,bins,target,dt)
    if not met["passed"]:raise RuntimeError("Firm product failed per-bin delivery")
    if np.any(actual>caps_for(target)+1e-7):raise RuntimeError("PCC envelope/firm-request violation")
    _,study=caplib.load_helpers()
    evaluate=study.make_evaluator(ref,head)
    print(f"Replaying actual P/Q for {n} intervals, request feasible={feasible}",flush=True)
    ac=[evaluate(float(a),float(p),float(q)) for a,p,q in zip(alpha,actual,rows.pcc_q_mvar)]
    grid=study.summarize(ac,head)
    if grid["intervals"]!=n or grid["violation_intervals"] or grid["unresolved_intervals"]:raise RuntimeError(str(grid))
    purchase,wear=totals(actual,rows.ess_discharge_mw)
    total=float(purchase+wear); change=total-b["total_krw"]
    if abs(total-sol["metrics"]["total_cost_krw"])>.01 or change<-.02:raise ValueError("Inconsistent objective replay")
    a=coeff["increase_mwe_per_mwth"]; d=coeff["reduction_mwe_per_mwth"]
    result=rows.copy()
    result["tariff_timestamp_kst"]=zt.to_numpy();result["price_krw_per_kwh"]=prices
    result["event_flag"]=mark;result["physical_pcc_cap_mw"]=orig
    result["enforced_pcc_cap_mw"]=caps_for(target)
    result["requested_service_pcc_cap_mw"]=np.where(mark,refp-request,np.nan)
    result["baseline_pcc_mw"]=refp;result["service_pcc_mw"]=actual
    result["pcc_reduction_mw"]=refp-actual
    result["credited_kwh"]=np.where(mark,np.clip(refp-actual,0,target)*dt*1000,0)
    result["baseline_head_s_mva"]=raw.head_s_mva
    result["service_head_s_mva"]=[v["head_s_mva"] for v in ac]
    for field in ("min_voltage_pu","max_voltage_pu","max_line_loading_percent"):
        result["service_"+field]=[v[field] for v in ac]
    for p,df in (("baseline_",raw),("service_",rows)):
        result[p+"ess_net_mw"]=df.ess_discharge_mw-df.ess_charge_mw
        result[p+"tes_relief_mw"]=d*df.tes_discharge_mw_th-a*df.tes_charge_mw_th
        result[p+"ess_soc"]=df.ess_soc_start;result[p+"tes_soc"]=df.tes_soc_start
    result["delta_purchase_krw"]=(actual-refp)*prices*1000*dt
    result["delta_wear_krw"]=(rows.ess_discharge_mw-raw.ess_discharge_mw)*deg*1000*dt
    eq(result.pcc_reduction_mw,(result.service_ess_net_mw-result.baseline_ess_net_mw)+
                               (result.service_tes_relief_mw-result.baseline_tes_relief_mw))
    sums={}; split={"before":np.arange(n)<j,"during":mark,"after":np.arange(n)>=j+bins}
    for name,m in split.items():
        sums[name]=dict(import_change_kwh=float((actual[m]-refp[m]).sum()*1000*dt),
              delta_purchase_krw=float(result.delta_purchase_krw[m].sum()),
              delta_wear_krw=float(result.delta_wear_krw[m].sum()),
              delta_ess_net_reduction_kwh=float((result.service_ess_net_mw[m]-result.baseline_ess_net_mw[m]).sum()*dt*1000),
              delta_tes_net_reduction_kwh=float((result.service_tes_relief_mw[m]-result.baseline_tes_relief_mw[m]).sum()*dt*1000))
    if abs(sum(s["delta_purchase_krw"]+s["delta_wear_krw"] for s in sums.values())-change)>.01:raise ValueError("Period cost mismatch")
    service=dict(status=sol["status"],optimal=sol["optimal"],solver=sol["solver"],energy_bill_krw=float(purchase),
          wear_krw=float(wear),total_cost_krw=total,additional_cost_krw=change,delta_purchase_krw=float(purchase-base_purchase),
          delta_wear_krw=float(wear-base_wear),**met,
          break_even_krw_per_kwh=max(0.,change)/met["credited_kwh"] if met["credited_kwh"]>1e-7 else None,
          grid=grid,initial_ess_soc=float(rows.ess_soc_start.iloc[0]),terminal_ess_soc=float(rows.ess_soc_end.iloc[-1]),
          initial_tes_soc=float(rows.tes_soc_start.iloc[0]),terminal_tes_soc=float(rows.tes_soc_end.iloc[-1]),
          baseline_event_mean_upstream_mva=float(raw.head_s_mva.iloc[idx].mean()),
          event_mean_upstream_mva=float(result.service_head_s_mva.iloc[idx].mean()),period_accounting=sums)
    summary=dict(head_limit_mva=head,dt_h=dt,intervals=n,baseline_cost_krw=b["total_krw"],
                 baseline_energy_bill_krw=b["energy_bill_krw"],baseline_wear_krw=b["wear_krw"],
                 requested_mw=request,request_feasible=bool(feasible),studied_mw=target,event=event,service=service,
                 capacity_certificate=cert,scope=cfg["scope"])
    result.to_csv(OUT/"schedule_5min.csv",index=False,encoding="utf-8-sig")
    result.loc[mark].to_csv(OUT/"event_12_bins.csv",index=False,encoding="utf-8-sig")
    dump(OUT/"independent_audit.json",audit)
    if any(sha(ROOT/p)!=v for p,v in inputs.items()): raise RuntimeError("Source changed during experiment")
    dump(OUT/"input_hashes.json",inputs)
    dump(OUT/"summary.json",summary)
    print(f"Costs: {b['total_krw']:.4f} -> {total:.4f}; credit {met['credited_kwh']:.8f} kWh; threshold {service['break_even_krw_per_kwh']}",flush=True)
    return summary

if __name__=="__main__":run()
