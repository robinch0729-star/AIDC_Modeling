"""Firm wall-clock service on verified economic schedules; retains audited matrix-v1 physics and settlement."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.coordination.aidc.economic_inputs import require_current_baseline_fx
from aidc.facility.tes_flexibility import marginal_pcc_coefficients


HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / f"{HERE.name}.json"
CFG = read(CONFIG)
OUT = ROOT / "outputs" / HERE.name / "cases"


def load(rel, name):
    spec = spec_from_file_location(name, ROOT / rel)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(head, request):
    if [head, request] not in CFG["cases"] or not np.isfinite(request) or request <= 0:
        raise ValueError("Unknown study head limit or invalid activation size.")
    out = OUT / f"head_{head:g}_req_{request:g}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite case: {out}")
    baseline = ROOT / CFG["baselines"] / f"head_{head:g}/nominal"
    b = read(baseline/"summary.json")
    require_current_baseline_fx(b)
    frozen = OUT.parent / "event.json"
    frozen_event = read(frozen)
    window = frozen_event["event"]
    if sha(ROOT/CFG["baselines"]/f"head_{CFG['event_head_mva']:g}"/"nominal"/"schedule_and_ac_5min.csv") != frozen_event["reference_schedule_sha256"]:
        raise ValueError("Frozen 32 MVA economic reference changed after hour selection.")
    j, k = window["start_index"], window["end_index_exclusive"]
    if not (0 <= j < k <= 1438 and k-j == window["bins"] == CFG["event_bins"]):
        raise ValueError("The preselected reference window changed.")
    manifest = read(baseline/"run_manifest.json")
    inputs = dict(manifest["inputs"])
    cap_rel, = [p for p in inputs if p.endswith("/joint_upper_q/limits_5min.csv")]
    hist_rel = "experiments/cooling_storage_boundary_v1/schedule.py"
    event_rel = "experiments/cooling_flex_service_v1/event.py"
    tariff_rel = CFG["tariff_module"]
    for path in [frozen, CONFIG, HERE/"run.py", Path(__file__), ROOT/tariff_rel, ROOT/event_rel, ROOT/"experiments/cooling_pcc_limits_v1/run.py",
                 ROOT/"experiments/ieee33_representative_conditions_v1/study.py",
                 ROOT/"src/aidc/facility/tes_flexibility.py", ROOT/"src/aidc/coordination/interface/storage_pq.py",
                 *[baseline/f for f in ("schedule_and_ac_5min.csv","summary.json","independent_schedule_audit.json","run_manifest.json")]]:
        inputs[path.resolve().relative_to(ROOT.resolve()).as_posix()] = sha(path)
    def check_inputs():
        if any(sha(ROOT/p) != h for p,h in inputs.items()):
            raise RuntimeError("Frozen inputs differ from recorded hashes.")
    check_inputs()
    if not (b["optimal"] and b["case"]=="nominal" and b["head_mva"]==head and b["flat_adders_krw_per_kwh"]==0
            and read(baseline/"independent_schedule_audit.json")["passed"]
            and b["grid"]["violation_intervals"]==b["grid"]["unresolved_intervals"]==0):
        raise ValueError("Invalid baseline for this scenario.")
    hist = load(hist_rel, "_matrix_history")
    event_lib = load(event_rel, "_matrix_events")
    tariff = load(tariff_rel, "_matrix_tariffs")
    caps = hist.cap_module()
    c = read(hist.STUDY/"config.json")
    frame, model, st, tc, network, bg, alpha, bounds = caps.load_inputs(c)
    tab = hist.aligned_table(ROOT/cap_rel,frame,bg,alpha,bounds)
    raw = pd.read_csv(baseline/"schedule_and_ac_5min.csv")
    dt = st["step_s"]/3600
    n = len(tab)
    if n!=len(raw) or n!=b["grid"]["intervals"] or n!=1438 or not np.isclose(dt,1/12):
        raise ValueError("Invalid time horizon.")
    eq = lambda a,b,tol=1e-8: np.testing.assert_allclose(a,b,atol=tol,rtol=0)
    eq(tab.time_h, raw.time_h); eq(tab.pcc_upper_mw, raw.pcc_upper_mw)
    eq(tab.no_storage_pcc_mw,raw.no_storage_pcc_mw); eq(raw.pcc_mw,raw.pcc_reconstructed_mw)
    times = pd.to_datetime(raw.timestamp_utc,utc=True)
    np.testing.assert_array_equal(times,pd.to_datetime(tab.timestamp_utc,utc=True))
    rates = tariff.tariff_frame(tab.timestamp_utc)
    expected_kst = (times.dt.tz_localize(None) + pd.Timedelta(weeks=104)).dt.tz_localize("Asia/Seoul")
    np.testing.assert_array_equal(pd.to_datetime(rates.tariff_timestamp_kst,utc=True), expected_kst.dt.tz_convert("UTC"))
    tariff_times = pd.to_datetime(raw.tariff_timestamp_kst,utc=True)
    np.testing.assert_array_equal(tariff_times,pd.to_datetime(rates.tariff_timestamp_kst,utc=True))
    step = pd.Timedelta(minutes=5)
    if not (times.iloc[j] == pd.Timestamp(window["start_source_utc"]) and
            times.iloc[k-1]+step == pd.Timestamp(window["end_source_utc"]) and
            tariff_times.iloc[j] == pd.Timestamp(window["start_kst"]) and
            tariff_times.iloc[k-1]+step == pd.Timestamp(window["end_kst"])):
        raise ValueError("Event clocks differ from the frozen reference.")
    prices = raw.price_krw_per_kwh.to_numpy(); eq(prices,rates.price_krw_per_kwh)
    wear = b["applied_wear_krw_per_kwh"]
    margin = head-raw.head_s_mva.iloc[j:k].mean()
    key = np.arange(n)
    mark = (key>=j)&(key<k)
    base = raw.pcc_reconstructed_mw.to_numpy()
    eq(np.dot(prices,base)*dt*1000,b["energy_bill_krw"],.01)
    eq(raw.ess_discharge_mw.sum()*wear*dt*1000,b["wear_krw"],.01)
    env = tab.pcc_upper_mw.to_numpy().copy()
    env[mark] = np.minimum(env[mark],base[mark]-request)
    print(f"{head:g} MVA, {request:g} MW: solving",flush=True)
    sol = solve_economic_schedule(frame[list(caps.FIELDS)].to_dict("records"),env,tc,model,st["ess"],
            dt_h=dt, initial_ess_soc=st["initial_soc"], terminal_ess_soc=st["terminal_soc"],
            initial_tes_soc=st["initial_soc"], terminal_tes_soc=st["terminal_soc"],
            use_ess=True,use_tes=True,cop=st["cop"],time_limit_s=CFG["time_limit_s"],
            tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
            tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy(),
            prices_krw_per_kwh=prices,degradation_krw_per_kwh=wear)
    assert sol["status"] in ("optimal","infeasible"), f"Unresolved solver outcome {sol['status']}"
    summary = dict(supply_mva=head, request_mw=request, feasible=sol["feasible"], status=sol["status"],
                   solver=sol["solver"],event_start_index=j,event_end_index_exclusive=k,
                   window_start=window["start_kst"],window_end=window["end_kst"],baseline_cost_krw=b["total_krw"],
                   baseline_event_mean_headroom_mva=float(margin),intervals=n,dt_h=dt,
                   event_bins=int(mark.sum()),source_utc_start=window["start_source_utc"],
                   source_utc_end=window["end_source_utc"],baseline_dir=baseline.relative_to(ROOT).as_posix(),
                   baseline_ess_wear_krw_per_kwh=wear,baseline_electricity_krw=b["energy_bill_krw"],
                   baseline_wear_krw=b["wear_krw"],cap_path=cap_rel)
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"input_hashes.json",inputs)
    if not sol["feasible"]:
        assert sol["solver"]["status_code"]==2
        summary.update(dict.fromkeys(("credited_kwh","additional_cost_krw","break_even_krw_per_kwh",
              "event_ess_delta_kwh","event_tes_delta_kwh","ac_pass","terminal_pass","electricity_delta_krw",
              "wear_delta_krw","passed_bins","event_cost_krw","min_reduction_mw","max_reduction_mw")))
        check_inputs()
        dump(out/"summary.json",summary)
        print(f"{head:g}/{request:g}: proven infeasible",flush=True)
        return summary
    if not (sol["optimal"] and all(sol["checks"].values())):
        raise RuntimeError("Failed solver-side checks")
    audit, rows = hist.audit(frame,tab,sol,tc,model,st,c["facility_lagging_pf"],True,True)
    if not audit["passed"]:
        raise RuntimeError(str(audit))
    p = rows.pcc_reconstructed_mw.to_numpy()
    if np.max(p-env)>1e-7:
        raise RuntimeError("Exceedance of tightened service envelope.")
    met = event_lib.settle_delivery(base,p,j,k-j,request,dt)
    if not met["passed"]:
        raise RuntimeError("Requested service failed independent per-bin check.")
    _, gridlib = caps.load_helpers()
    evaluate = gridlib.make_evaluator(network,head)
    print(f"{head:g}/{request:g}: AC replay ({n} bins)",flush=True)
    ac = [evaluate(float(a),float(v),float(q)) for a,v,q in zip(alpha,p,rows.pcc_q_mvar)]
    grid = gridlib.summarize(ac,head)
    if not (grid["intervals"]==n and grid["violation_intervals"]==grid["unresolved_intervals"]==0):
        raise RuntimeError(str(grid))
    coef = marginal_pcc_coefficients(model,st["cop"],tc["pump_mw_per_mw_th"])
    rows["interval"]=key; rows["event_flag"]=mark; rows["tariff_timestamp_kst"]=raw.tariff_timestamp_kst
    rows["price_krw_per_kwh"]=prices; rows["baseline_pcc_mw"]=base; rows["service_pcc_mw"]=p
    rows["physical_pcc_cap_mw"]=tab.pcc_upper_mw;rows["enforced_pcc_cap_mw"]=env
    rows["pcc_reduction_mw"]=base-p
    rows["credited_kwh"]=np.where(mark,np.clip(base-p,0,request)*dt*1000,0)
    rows["baseline_head_s_mva"]=raw.head_s_mva
    for f in ("head_s_mva","min_voltage_pu","max_voltage_pu","max_line_loading_percent"):
        rows["service_"+f]=[v[f] for v in ac]
    for tag,source in (("baseline_",raw),("service_",rows)):
        rows[tag+"ess_net_mw"]=source.ess_discharge_mw-source.ess_charge_mw
        rows[tag+"tes_relief_mw"]=(source.tes_discharge_mw_th*coef["reduction_mwe_per_mwth"]-
                                   source.tes_charge_mw_th*coef["increase_mwe_per_mwth"])
    ess=rows.service_ess_net_mw-rows.baseline_ess_net_mw
    tes=rows.service_tes_relief_mw-rows.baseline_tes_relief_mw
    eq(ess+tes,base-p)
    rows["delta_purchase_krw"]=(p-base)*dt*1000*prices
    rows["delta_wear_krw"]=(rows.ess_discharge_mw-raw.ess_discharge_mw)*dt*1000*wear
    electricity,deg = np.dot(p,prices)*dt*1000, rows.ess_discharge_mw.sum()*dt*1000*wear
    total = float(electricity+deg)
    delta = total-b["total_krw"]
    eq(total,sol["metrics"]["total_cost_krw"],.01)
    eq(delta,rows.delta_purchase_krw.sum()+rows.delta_wear_krw.sum(),.01)
    if delta < -.02:
        raise RuntimeError("Requested constrained optimum beat the unconstrained optimum.")
    summary.update(ac_pass=True, terminal_pass=True,grid=grid,optimal=True, passed_bins=met["passed_bins"],
        requested_product_kwh=(k-j)*request*1000*dt, actual_reduction_kwh=met["actual_reduction_kwh"],
        min_reduction_mw=met["min_reduction_mw"],max_reduction_mw=met["max_reduction_mw"],
        credited_kwh=met["credited_kwh"], additional_cost_krw=delta,
        break_even_krw_per_kwh=max(0.,delta)/met["credited_kwh"],
        event_ess_delta_kwh=float(ess[mark].sum()*dt*1000),event_tes_delta_kwh=float(tes[mark].sum()*dt*1000),
        electricity_delta_krw=float(electricity-b["energy_bill_krw"]),
        wear_delta_krw=float(deg-b["wear_krw"]),event_cost_krw=total,
        service_electricity_krw=float(electricity),service_wear_krw=float(deg),
        initial_ess_soc=float(rows.ess_soc_start.iloc[0]),terminal_ess_soc=float(rows.ess_soc_end.iloc[-1]),
        initial_tes_soc=float(rows.tes_soc_start.iloc[0]),terminal_tes_soc=float(rows.tes_soc_end.iloc[-1]),
        per_period_additional_cost_krw={tag:float((rows.delta_purchase_krw[m]+rows.delta_wear_krw[m]).sum())
                                      for tag,m in (("before",key<j),("during",mark),("after",key>=k))})
    eq([summary["initial_ess_soc"],summary["initial_tes_soc"]],st["initial_soc"])
    eq([summary["terminal_ess_soc"],summary["terminal_tes_soc"]],st["terminal_soc"])
    check_inputs()
    rows.to_csv(out/"schedule_5min.csv",index=False,encoding="utf-8-sig")
    rows.loc[mark].to_csv(out/"event_12_bins.csv",index=False,encoding="utf-8-sig")
    dump(out/"independent_audit.json",audit)
    dump(out/"summary.json",summary)
    print(f"{head:g}/{request:g}: {delta:.2f} KRW; {summary['break_even_krw_per_kwh']:.4f} KRW/kWh",flush=True)
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head",type=float)
    parser.add_argument("request",type=float)
    args=parser.parse_args()
    run(args.head,args.request)
