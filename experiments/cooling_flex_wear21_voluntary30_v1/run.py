"""Reprice the frozen 32-MVA event: no service, or a freely chosen firm MW block."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients
from firm_solver import firm_block

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / HERE.name
PRIOR = ROOT / "outputs/cooling_flex_wear21_v1"
FORCED = PRIOR / "cases/head_32_req_0.5"
PRICE, MAX_MW = 30., .5


def require_close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def main():
    event_record = read(PRIOR / "event.json")
    event = event_record["event"]
    base = ROOT / event_record["reference_dir"]
    report = read(base / "summary.json")
    forced = read(FORCED / "summary.json")
    hashes = read(FORCED / "input_hashes.json")
    if (sha(base / "schedule_and_ac_5min.csv") != event_record["reference_schedule_sha256"] or
            any(sha(ROOT / path) != val for path, val in hashes.items())):
        raise ValueError("Frozen inputs differ from the 21 KRW experiment.")
    assert report["optimal"] and forced["optimal"] and forced["ac_pass"]
    assert report["applied_wear_krw_per_kwh"] == 21 and report["head_mva"] == 32
    raw = pd.read_csv(base / "schedule_and_ac_5min.csv")
    j, k = event["start_index"], event["end_index_exclusive"]
    assert k-j == 12 and len(raw) == 1438
    path = ROOT / "experiments/cooling_storage_boundary_v1/schedule.py"
    spec = importlib.util.spec_from_file_location("audited_study", path)
    hist = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hist)
    caplib = hist.cap_module()
    cfg = read(hist.STUDY / "config.json")
    frame, model, st, tc, network, bg, alpha, bounds = caplib.load_inputs(cfg)
    tab = hist.aligned_table(ROOT / forced["cap_path"], frame, bg, alpha, bounds)
    dt = st["step_s"] / 3600.
    require_close((k-j)*dt, 1.)
    rates = raw.price_krw_per_kwh.to_numpy()
    baseline = raw.pcc_reconstructed_mw.to_numpy()
    caps = tab.pcc_upper_mw.to_numpy()
    require_close(caps, raw.pcc_upper_mw)
    require_close(raw.time_h, tab.time_h)
    require_close(raw.pcc_mw, baseline)
    require_close(baseline @ rates * 1000*dt + raw.ess_discharge_mw.sum()*1000*dt*21,
                  report["total_krw"], .01)
    print("Solving free firm volume 0..0.5 MW; 30 KRW/kWh; full 1438 intervals", flush=True)
    with firm_block(baseline, caps, j, k, MAX_MW, PRICE, dt) as ev:
        sol = solve_economic_schedule(
            frame[list(caplib.FIELDS)].to_dict("records"), caps, tc, model, st["ess"],
            dt_h=dt, cop=st["cop"], time_limit_s=180, prices_krw_per_kwh=rates,
            degradation_krw_per_kwh=21, initial_ess_soc=st["initial_soc"], terminal_ess_soc=st["terminal_soc"],
            initial_tes_soc=st["initial_soc"], terminal_tes_soc=st["terminal_soc"],
            tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
            tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
    if not sol["optimal"] or not all(sol["checks"].values()):
        raise RuntimeError(f"Physical replay failed: {sol['status']} {sol.get('verification_error')} {sol['checks']}")
    audit, schedule = hist.audit(frame, tab, sol, tc, model, st, cfg["facility_lagging_pf"], True, True)
    if not audit["passed"]:
        raise RuntimeError("Independent facility/port/SOC audit failed.")
    q = ev["accepted_mw"]
    p = schedule.pcc_reconstructed_mw.to_numpy()
    red = baseline - p
    ekwh = 1000 * dt
    if q < -1e-8 or q > MAX_MW+1e-8 or np.min(red[j:k]) < q-1e-7:
        raise RuntimeError("Per-bin service delivery or contract bound not met.")
    credited = float(q*(k-j)*ekwh)
    revenue = PRICE * credited
    purchase, wear = float(np.dot(p,rates)*ekwh), float(schedule.ess_discharge_mw.sum()*ekwh*21)
    operating = purchase + wear
    uplift = report["total_krw"] - (operating-revenue)
    lower = sol["solver"]["objective_constant_krw"] + ev["net_dual_increment_krw"]
    require_close(operating, sol["metrics"]["total_cost_krw"], .01)
    require_close(operating-revenue, sol["solver"]["objective_constant_krw"] + ev["net_primal_increment_krw"], .01)
    require_close(operating-revenue, lower, .01)
    # Refusal can keep the verified unaltered baseline. Full delivery is also a known feasible candidate.
    full_profit = PRICE*forced["credited_kwh"] - forced["additional_cost_krw"]
    if uplift + .01 < max(0., full_profit):
        raise RuntimeError("Optimum worse than a verified feasible alternative.")
    assert full_profit > .01  # pre-existing strictly profitable option in this specific experiment
    print(f"Selected {q:.6f} MW; auditing all 1438 AC flows", flush=True)
    _, study = caplib.load_helpers()
    evaluate = study.make_evaluator(network, 32)
    ac = [evaluate(float(a),float(x),float(y)) for a,x,y in zip(alpha,p,schedule.pcc_q_mvar)]
    grid = study.summarize(ac,32)
    if grid["intervals"] != len(raw) or grid["unresolved_intervals"] or grid["violation_intervals"]:
        raise RuntimeError(f"AC grid check failed: {grid}")
    sl = slice(j,k)
    coeff = marginal_pcc_coefficients(model, st["cop"], tc["pump_mw_per_mw_th"])
    ess_relief = ((schedule.ess_discharge_mw-raw.ess_discharge_mw)
                  - (schedule.ess_charge_mw-raw.ess_charge_mw))
    tes_relief = ((schedule.tes_discharge_mw_th-raw.tes_discharge_mw_th)*coeff["reduction_mwe_per_mwth"]
                  - (schedule.tes_charge_mw_th-raw.tes_charge_mw_th)*coeff["increase_mwe_per_mwth"])
    require_close(ess_relief+tes_relief, red)
    eb = float(ess_relief.iloc[sl].sum()*ekwh)
    tb = float(tes_relief.iloc[sl].sum()*ekwh)
    delta_kwh = (p-baseline)*ekwh
    by_price = {str(price):float(delta_kwh[rates==price].sum()) for price in np.unique(rates)}
    require_close(sum(float(price)*val for price,val in by_price.items()),purchase-report["energy_bill_krw"], .01)
    for key in ("ess","tes"):
        require_close(schedule[f"{key}_soc_end"].iloc[-1], .5)
    schedule["tariff_timestamp_kst"] = raw.tariff_timestamp_kst
    schedule["price_krw_per_kwh"] = rates
    schedule["baseline_pcc_mw"] = baseline
    schedule["additional_reduction_mw"] = red
    schedule["additional_ess_contribution_mw"] = ess_relief
    schedule["additional_tes_contribution_mw_at_pcc"] = tes_relief
    schedule["committed_and_credited_mw"] = np.where((np.arange(len(raw))>=j)&(np.arange(len(raw))<k),q,0.)
    for col in ("head_s_mva","min_voltage_pu","max_voltage_pu","max_line_loading_percent"):
        schedule[col] = [v[col] for v in ac]
    result = dict(head_limit_mva=32, request_cap_mw=MAX_MW, reward_krw_per_credited_kwh=PRICE,
            product="One optional firm MW amount common to all 12 bins; overdelivery earns no extra revenue.",
            event_start_kst=event["start_kst"], event_end_kst=event["end_kst"], accepted_mw=q,
            credited_kwh=credited, actual_event_reduction_kwh=float(red[sl].sum()*ekwh),
            min_max_delivery_mw=[float(red[sl].min()),float(red[sl].max())],
            event_mean_pcc_before_after_mw=[float(baseline[sl].mean()),float(p[sl].mean())],
            ess_additional_kwh_at_pcc=eb, tes_additional_kwh_at_pcc=tb,
            ess_baseline_and_new_total_discharge_mwh=[float(x.ess_discharge_mw.sum()*dt) for x in (raw,schedule)],
            baseline_cost_krw=report["total_krw"], operating_cost_before_reward_krw=operating,
            additional_purchase_krw=purchase-report["energy_bill_krw"], additional_wear_krw=wear-report["wear_krw"],
            additional_operating_krw=operating-report["total_krw"], gross_reward_krw=revenue,
            cost_after_reward_krw=operating-revenue, net_gain_vs_refusal_krw=uplift,
            refusal_gain_krw=0., archived_full_delivery_gain_if_paid_krw=full_profit,
            delta_purchased_kwh_by_price=by_price, global_net_lower_bound_including_refusal_krw=min(lower,report["total_krw"]),
            net_objective_certificate=ev, terminal_soc={s:float(schedule[f"{s}_soc_end"].iloc[-1]) for s in ("ess","tes")},
            grid=grid, physical_audit=audit)
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT/"summary.json",result)
    hashes.update({p.relative_to(ROOT).as_posix():sha(p) for p in
        (Path(__file__).resolve(), HERE/"firm_solver.py", FORCED/"summary.json",FORCED/"input_hashes.json")})
    dump(OUT/"input_hashes.json",hashes)
    schedule.to_csv(OUT/"schedule_5min.csv",index=False,encoding="utf-8-sig")
    schedule.iloc[sl].to_csv(OUT/"event_12_bins.csv",index=False,encoding="utf-8-sig")
    print(f"Verified. {credited:.3f} kWh; net gain {uplift:,.2f} KRW. {OUT}",flush=True)


if __name__ == "__main__":
    main()
