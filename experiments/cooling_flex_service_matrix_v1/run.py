"""Run and cross-check the fixed-hour supply-limit and firm-request comparisons.

From the project root:
  .venv-grid/Scripts/python experiments/cooling_flex_service_matrix_v1/run.py
  .venv-grid/Scripts/python experiments/cooling_flex_service_matrix_v1/run.py --collect-only
"""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT
from report import write_report

HERE = Path(__file__).resolve().parent
OUT = PROJECT_ROOT / "outputs" / HERE.name
OLD = PROJECT_ROOT / "outputs" / "cooling_flex_service_v1"
BASE = PROJECT_ROOT / "outputs" / "cooling_economic_dispatch_v1"
CASES = ((40., .5), (32.5, .5), (32., .5), (32., .25), (32., .75))
COLUMNS = (
    "supply_mva", "request_mw", "feasible", "baseline_event_mean_headroom_mva",
    "baseline_cost_krw", "event_cost_krw", "additional_cost_krw",
    "electricity_delta_krw", "wear_delta_krw", "credited_kwh", "break_even_krw_per_kwh",
    "event_ess_delta_kwh", "event_tes_delta_kwh", "passed_bins", "ac_pass", "terminal_pass",
)


def same(a, b, tol):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def validate_case(row, where, old):
    """Replay costs and quantities from the two frozen 5-min schedules, not solver summaries."""
    h, mw = row["supply_mva"], row["request_mw"]
    bd = BASE / f"head_{h:g}" / "nominal"
    b = read(bd / "summary.json")
    ref = pd.read_csv(bd / "schedule_and_ac_5min.csv")
    j, k = old["event"]["start_index"], old["event"]["end_index_exclusive"]
    idx = slice(j,k)
    n = old["intervals"]
    dh = old["dt_h"]
    same(row["baseline_cost_krw"], b["total_krw"], .01)
    same(row["baseline_event_mean_headroom_mva"], h - ref.head_s_mva.iloc[idx].mean(), 1e-7)
    if row["feasible"] is False:
        if (row.get("status") != "infeasible" or row["solver"]["status_code"] != 2
                or row.get("break_even_krw_per_kwh") is not None):
            raise ValueError("Missing infeasibility certificate or price on an undelivered firm request.")
        return
    if row["feasible"] is not True:
        raise ValueError(f"Unresolved solver status for {h}/{mw}")
    df = pd.read_csv(where / "schedule_5min.csv")
    if (len(df) != n or len(ref) != n or not row["ac_pass"] or not row["terminal_pass"]
            or not row["optimal"] or row["solver"]["status_code"] != 0):
        raise ValueError("Incomplete horizon or failed grid/SOC check")
    np.testing.assert_array_equal(pd.to_datetime(df.timestamp_utc,utc=True), pd.to_datetime(ref.timestamp_utc,utc=True))
    ts = pd.to_datetime(df.tariff_timestamp_kst, utc=True)
    np.testing.assert_array_equal(ts, pd.to_datetime(ref.tariff_timestamp_kst,utc=True))
    assert ts.iloc[j] == pd.Timestamp(old["event"]["start_kst"]) and ts.iloc[k] == pd.Timestamp(old["event"]["end_kst"])
    np.testing.assert_array_equal(np.flatnonzero(df.event_flag.to_numpy(dtype=bool)), np.arange(j,k))
    same(df.baseline_pcc_mw, ref.pcc_reconstructed_mw, 1e-8)
    same(df.service_pcc_mw, df.pcc_reconstructed_mw, 1e-8)
    same(df.price_krw_per_kwh, ref.price_krw_per_kwh, 1e-9)
    delta = ref.pcc_reconstructed_mw - df.pcc_reconstructed_mw
    if delta.iloc[idx].min() < mw-1e-7 or row["passed_bins"] != k-j:
        raise ValueError("Incomplete firm delivery")
    if ((df.pcc_reconstructed_mw > ref.pcc_upper_mw + 1e-7).any()
            or (df.pcc_reconstructed_mw < -1e-7).any()):
        raise ValueError("PCC envelope violation")
    same(df.ess_q_mvar, 0., 1e-8)
    same([df.ess_soc_start.iloc[0],df.tes_soc_start.iloc[0],df.ess_soc_end.iloc[-1],df.tes_soc_end.iloc[-1]], .5, 1e-7)
    ac = df[["service_head_s_mva","service_min_voltage_pu","service_max_voltage_pu","service_max_line_loading_percent"]]
    if (not np.isfinite(ac.to_numpy()).all() or ac.iloc[:,0].max()>h+1e-6
            or ac.iloc[:,1].min()<.95-1e-6 or ac.iloc[:,2].max()>1.05+1e-6 or ac.iloc[:,3].max()>100+1e-5):
        raise ValueError("AC validation failed")
    purchase = -float(np.dot(delta, ref.price_krw_per_kwh))*1000*dh
    wear = float((df.ess_discharge_mw-ref.ess_discharge_mw).sum())*b["applied_wear_krw_per_kwh"]*1000*dh
    extra = purchase+wear
    credit = float(delta.iloc[idx].clip(0,mw).sum())*1000*dh
    ess = ((df.ess_discharge_mw-df.ess_charge_mw)-(ref.ess_discharge_mw-ref.ess_charge_mw))
    tes = ref.thermal_pcc_mw-df.thermal_pcc_mw
    same(ess+tes,delta,1e-7)
    same([purchase,wear,extra,b["total_krw"]+extra],
         [row["electricity_delta_krw"],row["wear_delta_krw"],row["additional_cost_krw"],row["event_cost_krw"]],.01)
    same(credit,row["credited_kwh"],1e-5)
    same(credit,1000*dh*(k-j)*mw,1e-4)
    same(max(0.,extra)/credit,row["break_even_krw_per_kwh"],1e-5)
    same([ess.iloc[idx].sum()*1000*dh,tes.iloc[idx].sum()*1000*dh],
         [row["event_ess_delta_kwh"],row["event_tes_delta_kwh"]],1e-5)


def collect():
    old = read(OLD / "summary.json")
    if (old["head_limit_mva"],old["requested_mw"],old["event"]["bins"],old["intervals"]) != (32.,.5,12,1438):
        raise ValueError("Unexpected reference experiment")
    rows, files = [], {}
    for h, mw in CASES:
        folder = OUT / "cases" / f"head_{h:g}_req_{mw:g}"
        src = folder / "summary.json"
        r = read(src)
        same([r["supply_mva"],r["request_mw"]],[h,mw],1e-12)
        for name, expected in read(folder/"input_hashes.json").items():
            if sha(PROJECT_ROOT/name) != expected:
                raise ValueError(f"Input no longer matches the archived scenario: {name}")
        validate_case(r,folder,old)
        rows.append({key:r.get(key) for key in COLUMNS})
        files[str(src.relative_to(PROJECT_ROOT))] = sha(src)
    anchor = rows[2]
    if not anchor["feasible"]:
        raise ValueError("Previously feasible reference case could not be reproduced.")
    for field in ("additional_cost_krw", "credited_kwh", "break_even_krw_per_kwh"):
        same(anchor[field], old["service"][field], .01 if field.endswith("_krw") else 1e-5)
    slices = sorted((r for r in rows if r["supply_mva"]==32.),key=lambda r:r["request_mw"])
    prev_price, prev_energy = 0., 0.
    blocked = False
    for r in slices:
        if not r["feasible"]:
            blocked = True
            continue
        if blocked or r["additional_cost_krw"]+.02<prev_price:
            raise ValueError("Nested firm requests yielded inconsistent costs or feasibility.")
        r["block_increment_krw_per_kwh"] = (r["additional_cost_krw"]-prev_price)/(r["credited_kwh"]-prev_energy)
        prev_price,prev_energy = r["additional_cost_krw"],r["credited_kwh"]
    evt = old["event"]
    metadata = dict(window_start=evt["start_kst"],window_end=evt["end_kst"],source_utc_start=evt["start_source_utc"],
                    source_utc_end=evt["end_source_utc"],event_bins=evt["bins"],interval_count=old["intervals"],
                    methodology="Frozen event and individual frozen economic baselines, advance notice, energy-only tariff plus ESS discharge wear. No payment or sale in objective; per-interval capped delivery.")
    dump(OUT/"comparison.json",dict(metadata=metadata,rows=rows,verified_case_files=files))
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False,encoding="utf-8-sig")
    write_report(OUT,rows,metadata)
    print(pd.DataFrame(rows)[["supply_mva","request_mw","feasible","additional_cost_krw","credited_kwh","break_even_krw_per_kwh","event_ess_delta_kwh","event_tes_delta_kwh"]].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-only",action="store_true",help="Audit already solved cases and regenerate comparison outputs")
    args = parser.parse_args()
    if not args.collect_only:
        for h, mw in CASES:
            completed = OUT/"cases"/f"head_{h:g}_req_{mw:g}"/"summary.json"
            if not completed.is_file():
                subprocess.run([sys.executable,str(HERE/"solve_case.py"),f"{h:g}",f"{mw:g}"],check=True)
    collect()
