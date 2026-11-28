"""Freeze a new reference hour, then solve the original service designs against new baselines."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.coordination.aidc.economic_inputs import require_current_baseline_fx
from solve_case import CFG, CONFIG, OUT as CASEDIR, ROOT, load, run

OUT = CASEDIR.parent
EVENT = OUT / "event.json"
BASE = ROOT / CFG["baselines"]


def freeze_event(*, new_study=True):
    base = BASE / f"head_{CFG['event_head_mva']:g}" / "nominal"
    path = base / "schedule_and_ac_5min.csv"
    if not (base / "wallclock_checks.json").is_file():
        raise ValueError(f"Wall-clock checks not ready: {base}")
    summary = read(base / "summary.json")
    if new_study:
        require_current_baseline_fx(summary)
    audit = read(base / "independent_schedule_audit.json")
    if not (summary["optimal"] and audit["passed"] and summary["grid"]["violation_intervals"] == 0
            and summary["grid"]["unresolved_intervals"] == 0):
        raise ValueError("Reference schedule did not pass solver and grid verification")
    rows = pd.read_csv(path)
    event_lib = load("experiments/cooling_flex_service_v1/event.py", "_wallclock_events")
    head, bins = CFG["event_head_mva"], CFG["event_bins"]
    j, means = event_lib.select_window(rows.head_s_mva, head, bins)
    k = j + bins
    t = pd.to_datetime(rows.timestamp_utc, utc=True)
    local = pd.to_datetime(rows.tariff_timestamp_kst, utc=True).dt.tz_convert("Asia/Seoul")
    expected = (t.dt.tz_localize(None) + pd.Timedelta(weeks=104)).dt.tz_localize("Asia/Seoul")
    np.testing.assert_array_equal(local, expected)
    step = pd.Timedelta(minutes=5)
    assert len(t) == len(local) == summary["grid"]["intervals"] == 1438
    assert (t.diff().iloc[1:] == step).all() and (local.diff().iloc[1:] == step).all()
    entry = dict(start_index=j, end_index_exclusive=k, bins=bins, windows_examined=len(means),
                 start_kst=local.iloc[j].isoformat(), end_kst=(local.iloc[k-1]+step).isoformat(),
                 start_source_utc=t.iloc[j].isoformat(), end_source_utc=(t.iloc[k-1]+step).isoformat(),
                 mean_headroom_mva=float(means[j]), tariff_periods=list(rows.tou_period.iloc[j:k].unique()))
    pinned = dict(head_limit_mva=head, intervals=len(t), dt_h=step.total_seconds()/3600,
                  event=entry, reference_dir=base.relative_to(ROOT).as_posix(),
                  reference_schedule_sha256=sha(path), config_sha256=sha(CONFIG))
    OUT.mkdir(parents=True, exist_ok=True)
    if EVENT.exists() and read(EVENT) != pinned:
        raise ValueError("Refusing to overwrite an event frozen from a different reference")
    dump(EVENT, pinned)
    pd.DataFrame(dict(start_index=np.arange(len(means)), start_kst=local.iloc[:len(means)].astype(str),
                      mean_headroom_mva=means)).to_csv(OUT/"baseline_window_ranking.csv", index=False)
    print(f"New event: {entry}", flush=True)
    return pinned


def verify_case(r, where, event):
    """Independent arithmetic replay on saved files; never assign a price to failed firm delivery."""
    eq = lambda x,y,tol: np.testing.assert_allclose(x,y,rtol=0,atol=tol)
    head, request = r["supply_mva"], r["request_mw"]
    base = BASE / f"head_{head:g}/nominal"
    b = read(base/"summary.json")
    raw = pd.read_csv(base/"schedule_and_ac_5min.csv")
    j, k = event["start_index"], event["end_index_exclusive"]
    eq(r["baseline_cost_krw"], b["total_krw"], .01)
    eq(r["baseline_event_mean_headroom_mva"], head-raw.head_s_mva.iloc[j:k].mean(), 1e-7)
    assert (r["window_start"], r["window_end"], r["event_start_index"], r["event_end_index_exclusive"]) == (
        event["start_kst"], event["end_kst"], j, k)
    if not r["feasible"]:
        assert r["status"] == "infeasible" and r["solver"]["status_code"] == 2
        assert r["credited_kwh"] is None and r["break_even_krw_per_kwh"] is None
        return
    df = pd.read_csv(where/"schedule_5min.csv")
    assert len(df) == len(raw) == 1438 and r["ac_pass"] and r["terminal_pass"]
    eq(df.baseline_pcc_mw,raw.pcc_reconstructed_mw,1e-8)
    np.testing.assert_array_equal(raw.timestamp_utc,df.timestamp_utc)
    np.testing.assert_array_equal(raw.tariff_timestamp_kst,df.tariff_timestamp_kst)
    np.testing.assert_array_equal(np.flatnonzero(df.event_flag), np.arange(j,k))
    reduction = raw.pcc_reconstructed_mw - df.service_pcc_mw
    dt = r["dt_h"]
    assert reduction.iloc[j:k].min() >= request-1e-7
    credit = reduction.iloc[j:k].clip(0, request).sum()*dt*1000
    purchase = -np.dot(reduction,raw.price_krw_per_kwh)*dt*1000
    wear = (df.ess_discharge_mw-raw.ess_discharge_mw).sum()*dt*1000*b["applied_wear_krw_per_kwh"]
    eq([r["electricity_delta_krw"],r["wear_delta_krw"],r["additional_cost_krw"]],
       [purchase,wear,purchase+wear],.01)
    eq(r["credited_kwh"],credit,1e-5)
    eq(r["break_even_krw_per_kwh"],max(purchase+wear,0)/credit,1e-5)
    eq(r["event_ess_delta_kwh"]+r["event_tes_delta_kwh"],r["actual_reduction_kwh"],1e-5)
    assert r["passed_bins"] == k-j and r["solver"]["status_code"] == 0
    eq([df.ess_soc_start.iloc[0],df.tes_soc_start.iloc[0],df.ess_soc_end.iloc[-1],df.tes_soc_end.iloc[-1]], .5, 1e-7)
    assert (df.service_head_s_mva.max() <= head+1e-6 and df.service_min_voltage_pu.min() >= .95-1e-6
            and df.service_max_voltage_pu.max() <= 1.05+1e-6 and df.service_max_line_loading_percent.max() <= 100+1e-5)


def collect(pinned):
    event = pinned["event"]
    rows, checked = [], {}
    columns = ("supply_mva request_mw feasible baseline_event_mean_headroom_mva baseline_cost_krw event_cost_krw "
               "additional_cost_krw electricity_delta_krw wear_delta_krw credited_kwh break_even_krw_per_kwh "
               "event_ess_delta_kwh event_tes_delta_kwh passed_bins ac_pass terminal_pass").split()
    for head, req in CFG["cases"]:
        folder = CASEDIR / f"head_{head:g}_req_{req:g}"
        for rel,h in read(folder/"input_hashes.json").items():
            if sha(ROOT/rel) != h:
                raise RuntimeError(f"Input changed after solving: {rel}")
        path = folder/"summary.json"
        r = read(path)
        assert (r["supply_mva"],r["request_mw"]) == (head,req)
        verify_case(r,folder,event)
        rows.append({k:r[k] for k in columns})
        checked[path.relative_to(ROOT).as_posix()] = sha(path)
    rows.sort(key=lambda r: (-r["supply_mva"], r["request_mw"]))
    last_cost, last_energy, blocked = 0., 0., False
    for r in (r for r in rows if r["supply_mva"] == CFG["event_head_mva"]):
        if not r["feasible"]:
            blocked = True
            continue
        assert not blocked and r["additional_cost_krw"] >= last_cost-.02
        r["block_increment_krw_per_kwh"] = (r["additional_cost_krw"]-last_cost)/(r["credited_kwh"]-last_energy)
        last_cost, last_energy = r["additional_cost_krw"], r["credited_kwh"]
    metadata = dict(window_start=event["start_kst"],window_end=event["end_kst"],
                    source_utc_start=event["start_source_utc"],source_utc_end=event["end_source_utc"],
                    event_bins=event["bins"], interval_count=pinned["intervals"], clock_policy=CFG["clock_policy"],
                    methodology=CFG["selection"]+" "+CFG["settlement"])
    dump(OUT/"comparison.json", dict(metadata=metadata, rows=rows, verified_case_files=checked))
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False,encoding="utf-8-sig")
    report = load("experiments/cooling_flex_service_matrix_v1/report.py", "_wallclock_report")
    report.write_report(OUT, rows, metadata)
    print(pd.DataFrame(rows)[["supply_mva","request_mw","feasible","credited_kwh","additional_cost_krw","break_even_krw_per_kwh"]].to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-only",action="store_true")
    parser.add_argument("--collect-only",action="store_true")
    parser.add_argument("--case",nargs=2,type=float,help="Run one (supply MVA, request MW) pair, then exit")
    args = parser.parse_args()
    pinned = freeze_event(new_study=not args.collect_only or args.event_only)
    if args.event_only:
        raise SystemExit
    if not args.collect_only:
        for head,req in ([args.case] if args.case else CFG["cases"]):
            if not (BASE / f"head_{head:g}/nominal/wallclock_checks.json").is_file():
                raise ValueError(f"Wall-clock checks not ready for {head} MVA nominal")
            if not (CASEDIR / f"head_{head:g}_req_{req:g}/summary.json").exists():
                run(head,req)
    if not args.case:
        collect(pinned)
