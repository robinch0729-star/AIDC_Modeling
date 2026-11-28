"""Audit six archived 5-min schedules and write the 21 KRW/AC-discharge-kWh comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs" / "cooling_economic_dispatch_wear21_v1"
HEADS, N, DT, WEAR, FX = (40, 32.5, 32), 1438, 5 / 60, 21., 1400.


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def equal(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=False)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(directory, head, case):
    s = read(directory / "summary.json")
    check((s["head_mva"], s["case"]) == (head, case), f"Unexpected case: {directory}")
    check(s["optimal"] and s["solver"]["status_code"] == 0, f"Not a certified optimum: {directory}")
    equal([s["krw_per_usd"], s["nominal_wear_krw_per_kwh"], s["applied_wear_krw_per_kwh"], s["flat_adders_krw_per_kwh"]], [FX, WEAR, WEAR, 0])
    check(read(directory / "independent_schedule_audit.json")["passed"], f"Failed schedule audit: {directory}")
    f = pd.read_csv(directory / "schedule_and_ac_5min.csv")
    src = pd.DatetimeIndex(pd.to_datetime(f.timestamp_utc, utc=True))
    local = pd.DatetimeIndex(pd.to_datetime(f.tariff_timestamp_kst, utc=True)).tz_convert("Asia/Seoul")
    check(len(f) == N and (np.diff(src.asi8) == pd.Timedelta(minutes=5).value).all(), f"Bad 5-minute timeline: {directory}")
    check((local.tz_localize(None) == src.tz_localize(None) + pd.Timedelta(days=728)).all(), "Not the domestic wall-clock scenario")
    equal(f.price_krw_per_kwh, f.tou_period.map({"off_peak":86.4, "mid_peak":108.5, "peak":132.2}))
    p = f.pcc_reconstructed_mw
    equal(p, f.thermal_pcc_mw + f.ess_charge_mw - f.ess_discharge_mw)
    equal(f.ess_q_mvar, 0.)
    check((p >= -1e-7).all(), "Unscheduled power export")
    equal(f.cost_purchase_krw, 1000 * DT * p * f.price_krw_per_kwh, .001)
    equal(f.cost_ess_cycling_krw, 1000 * DT * WEAR * f.ess_discharge_mw, .001)
    bill, wear = float(f.cost_purchase_krw.sum()), float(f.cost_ess_cycling_krw.sum())
    equal([bill, wear, bill + wear], [s["energy_bill_krw"], s["wear_krw"], s["total_krw"]], .02)
    stats = dict(purchase_krw=bill, wear_krw=wear, total_krw=bill+wear)
    for device, suffix, rating, capacity in [("ess", "", 1., 4.), ("tes", "_th", 3., 10.)]:
        charge = f[device+"_charge_mw"+suffix]
        discharge = f[device+"_discharge_mw"+suffix]
        check(charge.between(-1e-7,rating+1e-7).all() and discharge.between(-1e-7,rating+1e-7).all(), "Storage power bounds")
        check((np.minimum(charge,discharge) <= 1e-7).all(), "Simultaneous charge/discharge")
        cs, es = f[device+"_soc_start"], f[device+"_soc_end"]
        equal(cs.iloc[1:],es.iloc[:-1])
        equal([cs.iloc[0], es.iloc[-1], s["initial_"+device+"_soc"], s["terminal_"+device+"_soc"]], .5)
        equal((es-cs)*capacity, DT*(.9*charge-discharge/.9 - (.004 if device=="tes" else 0.)))
        for series in (cs, es):
            check(series.between(.1-1e-7,(.9 if device=="ess" else 1.)+1e-7).all(),"Storage SOC bounds")
        stats[device+"_charge_mwh"+suffix] = float(charge.sum()*DT)
        stats[device+"_discharge_mwh"+suffix] = float(discharge.sum()*DT)
        equal(s[device+"_discharge_mwh"+suffix],stats[device+"_discharge_mwh"+suffix])
        stats[device+"_terminal_soc_pct"] = 100 * float(es.iloc[-1])
    physical = f[["pcc_upper_mw","head_s_mva","min_voltage_pu","max_voltage_pu","max_line_loading_percent"]]
    check(np.isfinite(physical.to_numpy()).all(),"Missing grid data")
    violations = (f.head_s_mva > head+1e-6) | (f.min_voltage_pu < .95-1e-6) | (f.max_voltage_pu > 1.05+1e-6) | (f.max_line_loading_percent > 100+1e-5)
    equal([int(violations.sum()),s["grid"]["violation_intervals"],s["grid"]["unresolved_intervals"],s["grid"]["intervals"]],[0,0,0,N])
    check((p <= f.pcc_upper_mw+1e-7).all(),"PCC operating cap exceeded")
    stats.update(head_min_margin_mva=float((head-f.head_s_mva).min()),pcc_min_margin_mw=float((f.pcc_upper_mw-p).min()),ac_violations=int(violations.sum()))
    return f, stats


def collect(out):
    rows=[]
    for head in HEADS:
        directory=out/f"head_{head:g}"
        base,b=audit(directory/"energy_reference",head,"energy_reference")
        econ,e=audit(directory/"nominal",head,"nominal")
        equal(base[["pcc_upper_mw","no_storage_pcc_mw","price_krw_per_kwh"]],econ[["pcc_upper_mw","no_storage_pcc_mw","price_krw_per_kwh"]])
        for col in ("timestamp_utc","tariff_timestamp_kst"):
            check(base[col].equals(econ[col]),f"Mismatched scenario: {col}")
        row=dict(supply_limit_mva=head, intervals=N, krw_per_usd=FX, wear_krw_per_discharged_ac_kwh=WEAR,
                 reference_krw=b["total_krw"],economic_krw=e["total_krw"],saving_krw=b["total_krw"]-e["total_krw"],
                 purchase_saving_krw=b["purchase_krw"]-e["purchase_krw"],additional_wear_krw=e["wear_krw"]-b["wear_krw"])
        equal(row["saving_krw"],row["purchase_saving_krw"]-row["additional_wear_krw"],.02)
        check(row["saving_krw"] >= -.02,"Worse optimum than its feasible reference")
        row.update({"reference_"+k:v for k,v in b.items() if k!="total_krw"})
        row.update({"economic_"+k:v for k,v in e.items() if k!="total_krw"})
        rows.append(row)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_OUT)
    out=p.parse_args().root
    rows=collect(out)
    dest=out/"cost_comparison.csv"
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(dest)
