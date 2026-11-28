"""33 MVA / S3: issue one forecast, freeze a nomination and two independent bids, then unblind.

Run with the project's grid Python. No future workload is a planning input:
the post-notice DSO background and calendar are treated as announced. The executed
prefix is inherited from the archived simulation, not a historical operator record.
Actual no-service dispatch is used to compare costs and incremental storage action;
it is NOT the nominated contractual settlement baseline.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import sha
from aidc.common.paths import PROJECT_ROOT as ROOT

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / HERE.name
REF = ROOT / "outputs/workload_flex_33mva_v1/S3"
NOTICE = pd.Timestamp("2026-05-13 13:30", tz="Asia/Seoul")
DATE = "2026-05-14"
HOURS = (16, 19)
RATE, WEAR, DEMAND_RATE = 114., 21., 9810.
KWH = 1000 / 12
TOL_MW = 1e-7
PORTS = ("ess_charge_mw","ess_discharge_mw","tes_charge_mw_th","tes_discharge_mw_th")


def mod(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save_json(p, obj):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, (pd.Timestamp, Path)):
            return str(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=convert, allow_nan=False), encoding="utf-8")


def save(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def source_map(times, ni):
    # The latest *completed* bin with the same clock time, available at a single issue time.
    ticks = times.hour * 60 + times.minute
    most_recent = {int(v): i for i, v in enumerate(ticks[:ni])}
    src = np.arange(len(times))
    src[ni:] = [most_recent[int(v)] for v in ticks[ni:]]
    assert np.all(src[ni:] < ni) and np.all(ticks[src] == ticks)
    return src


def settle(q, nomination, metered):
    raw = np.asarray(nomination, float) - np.asarray(metered, float)
    earned = np.clip(raw, 0., q) if q > 0 else np.zeros_like(raw)
    short = np.maximum(q-earned, 0)
    return raw, earned, short, raw >= q-TOL_MW


def run(out):
    from physics import load_context, forecast_view, replay_actual
    from planner import plan
    saved = REF / "baseline/schedule_and_ac_5min.csv"
    # Only derive timestamps from the known study start and length, not future demand.
    utc0 = pd.Timestamp(pd.read_csv(saved, usecols=["timestamp_utc"], nrows=1).iat[0, 0])
    utc = pd.date_range(utc0, periods=1438, freq="5min")
    tariff = mod("experiments/cooling_economic_dispatch_wallclock_v1/tariff.py", "_pf_tariff").tariff_frame(utc)
    tariff["tou_energy_rate_krw_per_kwh"] = tariff.price_krw_per_kwh
    tariff["flat_adders_krw_per_kwh"] = 0.
    times = pd.DatetimeIndex(tariff.tariff_timestamp_kst)
    ni = int(times.get_loc(NOTICE))
    prefix = pd.read_csv(saved, nrows=ni)
    assert ni == 1025 and pd.Timestamp(prefix.tariff_timestamp_kst.iloc[-1])+pd.Timedelta(minutes=5)==NOTICE
    periods = {h: (int(times.get_loc(pd.Timestamp(f"{DATE} {h}:00",tz=times.tz))), int(times.get_loc(pd.Timestamp(f"{DATE} {h+1}:00",tz=times.tz)))) for h in HOURS}
    src = source_map(times, ni)
    ctx = load_context("S3")
    from aidc.facility.tes_flexibility import marginal_pcc_coefficients
    from diagnose import bounds_diagnostic
    coeff = marginal_pcc_coefficients(ctx.model, ctx.st["cop"], ctx.tc["pump_mw_per_mw_th"])
    def feasibility_note(frame, table, ex):
        low = table.no_storage_pcc_mw - ctx.st["ess"]["discharge_limit_mw"] - coeff["reduction_mwe_per_mwth"]*table.tes_max_discharge_mw_th
        gaps = (low - table.pcc_upper_mw).to_numpy()
        i = ni+int(np.argmax(gaps[ni:]))
        return dict(solver_error=str(ex), baseline_available=False, q_mw=None, cost_krw=None, no_event_settled=True,
                    physical_witness=bounds_diagnostic(frame, table, ctx, ni, times),
                    post_notice_bins_even_full_discharge_over_scalar_cap=int((gaps[ni:]>1e-7).sum()),worst_index=i,
                    worst_time=str(times[i]), historical_source=str(times[src[i]]), forecast_it_mw=float(frame.it_mw.iat[i]),
                    forecast_nostore_mw=float(frame.pcc_mw.iat[i]), minimum_possible_pcc_mw_ignoring_soc=float(low.iat[i]),
                    forecast_cap_mw=float(table.pcc_upper_mw.iat[i]), deficit_mw=max(0,float(gaps[i])))
    print("Building as-of-notice workload, TES bounds, and AC-derived forecast caps...", flush=True)
    fv, ft, evidence = forecast_view(ctx, src, ni)
    print("Optimizing forecast baseline and two independent bids...", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    src2 = None
    all_history = False
    rule = "latest completed same-clock bin"
    try:
        plans = plan(fv, ft, ctx.tc, ctx.model, ctx.st, prefix, ni, tariff, periods)
    except RuntimeError as ex:
        if "Demand LP relaxation failed" not in str(ex) or "infeasible" not in str(ex).lower():
            raise
        save_json(out/"primary_infeasible.json",feasibility_note(fv,ft,ex))
        save(pd.DataFrame(dict(timestamp_kst=times,source_i=src,forecast_it_mw=fv.it_mw,forecast_no_storage_mw=fv.pcc_mw,
                               forecast_cap_mw=ft.pcc_upper_mw,maximum_tes_discharge_mw_th=ft.tes_max_discharge_mw_th)),out/"primary_forecast.csv")
        # Same tests, no change to equipment, grid, price, clock or constraint. Secondary
        # model chosen to test the pipeline, not tuned using the revealed May 14 workload.
        rule="mean of two most recent completed same-clock bins"
        src2=src.copy()
        src2[ni:]=src[ni:]-288
        assert min(src2[ni:])>=0 and max(src2[ni:])<ni
        print("Primary baseline infeasible. Trying explicitly separate two-history same-clock mean, grid unchanged...", flush=True)
        fv,ft,evidence=forecast_view(ctx,src,ni,source_indices2=src2)
        try:
            plans=plan(fv,ft,ctx.tc,ctx.model,ctx.st,prefix,ni,tariff,periods)
        except RuntimeError as ex2:
            if "Demand LP relaxation failed" not in str(ex2) or "infeasible" not in str(ex2).lower():
                raise
            save_json(out/"secondary_infeasible.json",feasibility_note(fv,ft,ex2))
            # A second *type* of baseline: empirical clock climatology using every
            # available day, not tuned K, no perfect-information plan/realized outputs.
            print("Two-history mean also infeasible. Testing all-available clock climatology as end-to-end diagnostic.", flush=True)
            src2=None
            all_history=True
            rule="all_completed_same_clock"
            fv,ft,evidence=forecast_view(ctx,src,ni,history_mean_all=True)
            plans=plan(fv,ft,ctx.tc,ctx.model,ctx.st,prefix,ni,tariff,periods)
    selections = {"baseline": plans["baseline"], **{f"h{h}":plans["events"][h] for h in HOURS}}
    hashes = {}
    for key, s in selections.items():
        path = out/f"plan_{key}.csv"
        save(s["rows"], path)
        hashes[key] = sha(path)
    save_json(out/"notice_decisions.json", dict(notice=str(NOTICE), scenario="S3", source_map_rule=rule, known_background_assumption=True,
             archived_prefix="Frozen controls/states from first 1025 bins of the S3 oracle experiment; conditional initial state, not observed field performance.",
             contract="The no-offer forecast nomination is frozen before the two independent bids; q is bounded by 1 MW and promised in each of 12 bins. No instruction after notice, no IT curtailment.",
             execution="Day-ahead ESS and TES schedules held fixed; after unblinding both schedules are replayed on the same realized synthetic demand, without a hindsight re-solve. No intraday correction.",
             settlement="Two research sensitivities, not a real contract: all-or-nothing for 12/12 and interval-metered payment clipped to [0,q]. No explicit non-delivery penalty. Accounting is diagnostic if AC/plant feasibility fails.",
             billing="5-day energy + conditional monthly demand charge with external floor F=0 + ESS discharge wear; not an actual month invoice.",
             forecast_physics=evidence, cases={k: {a:b for a,b in s.items() if a!="rows"} for k,s in selections.items()}, schedule_sha256=hashes))
    # No post-notice truth for awards / re-optimisation. Reapply exactly these fixed ports to the actual series.
    print("Bids locked. Replaying S3 actual loads for no service and both fixed schedules...", flush=True)
    bill = mod("experiments/cooling_billing_peak_wear21_v1/run.py", "_pf_bill")
    quarters, all_quarters, _ = bill.billing_intervals(tariff)
    acts, metrics, grids = {}, {}, {}
    for key, s in selections.items():
        actual, grid = replay_actual(ctx, s["rows"][list(PORTS)])
        for col in ("tariff_timestamp_kst","tou_period","price_krw_per_kwh"):
            actual[col] = tariff[col].to_numpy()
        b = bill.statistics(actual, quarters, all_quarters)
        b["basic_krw"] = DEMAND_RATE*1000*b["meter_peak_mw"]  # F=0
        b["operating_cost_krw"] = b["variable_krw"] + b["basic_krw"]
        for p in PORTS: np.testing.assert_allclose(actual[p], s["rows"][p], rtol=0, atol=1e-7)
        metrics[key], grids[key], acts[key] = b, grid, actual
        save(actual, out/f"actual_{key}.csv")
    inputs = pd.DataFrame(dict(i=np.arange(len(times)),timestamp_kst=times,source_i=src,source_timestamp_kst=times[src],
            forecast_it_mw=np.asarray(fv.it_mw),actual_it_mw=np.asarray(ctx.frame.it_mw),
            forecast_no_storage_mw=np.asarray(fv.pcc_mw),actual_no_storage_mw=np.asarray(ctx.frame.pcc_mw),
            forecast_cap_mw=np.asarray(ft.pcc_upper_mw)))
    if src2 is not None:
        inputs["source_i2"]=src2
        inputs["source_timestamp2_kst"]=times[src2]
    if all_history:
        inputs["history_mode"]=rule
        inputs["source_count"]=np.where(np.arange(len(src))>=ni,1+src//288,1)
    save(inputs, out/"forecast_inputs.csv")
    before = metrics["baseline"]
    summaries = []
    for h in HOURS:
        name = f"h{h}"; j,k = periods[h]; sl=slice(j,k)
        q = float(selections[name]["q"])
        nominee = np.asarray(selections["baseline"]["rows"].pcc_reconstructed_mw)[sl]
        noact = np.asarray(acts["baseline"].pcc_reconstructed_mw)[sl]
        metered = np.asarray(acts[name].pcc_reconstructed_mw)[sl]
        raw, credit, short, met = settle(q,nominee,metered)
        paid = float(credit.sum()*KWH)
        missing = float(short.sum()*KWH)
        np.testing.assert_allclose(paid+missing,1000*q,atol=1e-6,rtol=0)
        strict = RATE*1000*q if np.all(met) else 0.
        expense = metrics[name]["operating_cost_krw"]-before["operating_cost_krw"]
        ess = (acts[name].ess_discharge_mw-acts[name].ess_charge_mw-acts["baseline"].ess_discharge_mw+acts["baseline"].ess_charge_mw).to_numpy()[sl]
        event = pd.DataFrame(dict(i=np.arange(j,k),timestamp_kst=times[sl],q_mw=q,
                    nominated_baseline_mw=nominee,forecast_service_mw=selections[name]["rows"].pcc_reconstructed_mw.to_numpy()[sl],
                    actual_service_mw=metered,actual_no_service_mw=noact,
                    raw_reduction_mw=raw,recognized_mw=credit,shortfall_mw=short,met=met,
                    storage_caused_reduction_mw=noact-metered,ess_caused_reduction_mw=ess,
                    tes_caused_reduction_mw=noact-metered-ess,load_only_baseline_error_mw=nominee-noact))
        save(event, out/f"event_{name}.csv")
        op = metrics[name]
        def executable(g):
            return not any(g[key] for key in ("violation_intervals","unresolved_intervals","thermal_violation_intervals",
                                               "storage_violation_intervals","scalar_cap_violation_intervals")) and g["terminal_soc_ok"]
        both_executable = executable(grids[name]) and executable(grids["baseline"])
        row = dict(hour=h, q_mw=q,contract_kwh=1000*q, credited_kwh=paid,shortfall_kwh=missing,
                   met_bins=int(met.sum()), minimum_raw_reduction_mw=float(raw.min()),
                   net_signed_metered_reduction_kwh=float(raw.sum()*KWH),
                   storage_incremental_kwh=float(np.sum(noact-metered)*KWH),
                   ess_incremental_kwh=float(np.sum(ess)*KWH),tes_incremental_kwh=float(np.sum(noact-metered-ess)*KWH),
                   forecast_net_profit_krw=selections[name]["forecast_profit_krw"],
                   strict_revenue_krw=strict,prorata_revenue_krw=paid*RATE,delta_cost_krw=expense,
                   delta_purchase_krw=op["purchase_krw"]-before["purchase_krw"],delta_basic_krw=op["basic_krw"]-before["basic_krw"],
                   delta_wear_krw=op["wear_krw"]-before["wear_krw"],strict_profit_krw=strict-expense,prorata_profit_krw=paid*RATE-expense,
                   actual_case_entire_horizon_ac_violation_bins=grids[name]["violation_intervals"],
                   actual_no_service_entire_horizon_ac_violation_bins=grids["baseline"]["violation_intervals"],
                   actual_case_event_ac_violation_bins=int(acts[name].ac_violation.iloc[sl].sum()),
                   mean_nominated_baseline_mw=float(nominee.mean()),mean_actual_no_service_mw=float(noact.mean()),
                   mean_actual_service_mw=float(metered.mean()),
                   accounting_only_not_executable_comparison=not both_executable,
                   admissible_strict_net_profit_krw=strict-expense if both_executable else None,
                   admissible_prorata_net_profit_krw=paid*RATE-expense if both_executable else None,
                   actual_it_mae_mw=float(np.abs(inputs.forecast_it_mw-inputs.actual_it_mw).iloc[sl].mean()),
                   oracle_q_mw=json.loads((REF/name/"summary.json").read_text(encoding="utf-8"))["comparison"]["accepted_mw"])
        summaries.append(row)
    save(pd.DataFrame(summaries),out/"comparison.csv")
    save_json(out/"replay_checks.json",dict(metrics=metrics, actual_physical_replay=grids,
              committed_schedule_hashes_after_replay={k:sha(out/f"plan_{k}.csv") for k in selections}))
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print("Physical diagnostics:",json.dumps(grids,default=str), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
