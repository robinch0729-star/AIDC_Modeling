"""Re-meter the three nominal controls and 18 demand schedules without importing a dispatcher.

The 32-MVA result remains in its frozen original directory. For AC, inspect the
recorded full AC replay for every five-minute row; this verifier does not claim
to perform a second, independent power-flow solve.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / Path(__file__).resolve().parent.name
ARCHIVE = ROOT / "outputs/cooling_billing_peak_wear21_v1"
CONTROLS = ROOT / "outputs/cooling_economic_dispatch_wear21_v1"
FLOORS = (26., 27.5, 28., 28.5, 28.7, 29.)
HEADS = (32., 32.5, 40.)
SCHEDULE = "schedule_and_ac_5min.csv"
PORTS = ["ess_charge_mw", "ess_discharge_mw", "tes_charge_mw_th", "tes_discharge_mw_th", "pcc_mw"]
DT, RATE, WEAR = 1/12, 9810., 21.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, label, tol=2e-7):
    aa, bb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    np.testing.assert_allclose(aa, bb, atol=tol, rtol=0, equal_nan=False, err_msg=label)


def bounds(x, lo, hi, label, tol=2e-7):
    a = np.asarray(x, dtype=float)
    require(np.all(np.isfinite(a)) and np.all(a >= lo-tol) and np.all(a <= hi+tol), label)


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metering(d, frozen, cap, head):
    require(len(d) == len(frozen) == len(cap) == 1438, "five-minute sample count")
    require(np.isfinite(d.select_dtypes(include="number").to_numpy()).all(), "non-finite schedule data")
    stamp = pd.DatetimeIndex(pd.to_datetime(d.tariff_timestamp_kst))
    expected = pd.date_range("2026-05-10 00:05", "2026-05-14 23:50", freq="5min", tz="Asia/Seoul")
    require(stamp.equals(expected) or np.array_equal(stamp.astype("int64"), expected.astype("int64")), "tariff calendar")
    require(all(x.utcoffset().total_seconds() == 32400 for x in stamp), "tariff clock offset")
    for other in (cap, frozen):
        require(np.array_equal(pd.to_datetime(d.timestamp_utc, utc=True), pd.to_datetime(other.timestamp_utc, utc=True)), "source clock")
    require(np.array_equal(d.tou_period, frozen.tou_period), "TOU period")
    price = d.tou_period.map({"off_peak":86.4, "mid_peak":108.5, "peak":132.2})
    for col in ("price_krw_per_kwh", "tou_energy_rate_krw_per_kwh"):
        close(d[col], price, col)
    close(d.flat_adders_krw_per_kwh, 0, "flat adder")
    close(d.source_index, cap.interval, "source index")
    close(d.time_h, cap.time_h, "elapsed time")
    close(d.base_chiller_mw_th, frozen.base_chiller_mw_th, "base thermal load")
    close(d.pcc_upper_mw, cap.pcc_upper_mw, "case PCC upper bound")
    close(d.no_storage_pcc_mw, cap.no_storage_pcc_mw, "no-storage electrical load")

    ec, ed, tc, td, p = (d[k].to_numpy() for k in PORTS)
    for key, charge, discharge, cap_e, lo, hi, qmax, dmax, loss, suffix in (
        ("ess", ec, ed, 4., .1, .9, 1., 1., 0., ""),
        ("tes", tc, td, 10., .1, 1., np.minimum(3.,cap.tes_max_charge_mw_th),
         np.minimum(3.,cap.tes_max_discharge_mw_th), .004, "_th")):
        bounds(charge, 0., qmax, key+" charging power")
        bounds(discharge, 0., dmax, key+" discharging power")
        close(np.minimum(charge, discharge), 0, key+" simultaneous ports")
        state = np.r_[.5*cap_e, .5*cap_e + np.cumsum(DT*(.9*charge-discharge/.9-loss))]
        for when, seq in (("start", state[:-1]), ("end", state[1:])):
            close(d[f"{key}_soc_{when}"], seq/cap_e, key+" SOC replay")
            close(d[f"{key}_energy_{when}_mwh{suffix}"], seq, key+" energy replay")
        bounds(state/cap_e, lo, hi, key+" SOC bounds")
        close(state[-1]/cap_e, .5, key+" terminal SOC")
    pump = .01*(tc+td)
    offset = tc-td+pump
    close(d.tes_pump_mw, pump, "TES pump")
    close(d.chiller_mw_th, d.base_chiller_mw_th+offset, "chiller heat")
    for boundary in ("min", "max"):
        x = cap[f"chiller_{boundary}_10s_mw_th"]+offset
        close(d[f"{boundary}_chiller_10s_mw_th"], x, "10s thermal extrema")
        bounds(x, 0., 26., "10s chiller rating")
    # Frozen envelopes encode the affine TES-to-electric response at full
    # charge/discharge. Interpolate by actual power, handling disabled ports.
    def fraction(actual, allowed):
        limit = allowed.to_numpy()
        return np.divide(actual, limit, out=np.zeros_like(actual), where=limit > 0)
    p0 = cap.no_storage_pcc_mw
    facility = (p0 + (cap.facility_p_max_mw-p0)*fraction(tc, cap.tes_max_charge_mw_th)
                - (p0-cap.facility_p_min_mw)*fraction(td, cap.tes_max_discharge_mw_th))
    close(d.facility_p_mw, facility, "independent TES-to-electric port with frozen equipment envelope")
    close(p, d.pcc_reconstructed_mw, "recorded reconstructed meter")
    close(p, d.facility_p_mw+ec-ed, "AC electrical ports")
    close(d.ess_q_mvar, 0., "ESS reactive power")
    close(d.pcc_q_mvar, d.facility_p_mw*math.tan(math.acos(.98)), "facility reactive power")
    bounds(d.pcc_q_mvar, cap.q_min_mvar, cap.q_max_mvar, "reactive envelope")
    bounds(p, 0., cap.pcc_upper_mw, "PCC cap/export")
    bounds(d.min_voltage_pu, .95, d.max_voltage_pu, "AC minimum voltage")
    bounds(d.max_voltage_pu, d.min_voltage_pu, 1.05, "AC maximum voltage")
    bounds(d.max_line_loading_percent, 0., 100., "AC line loading")
    bounds(d.head_s_mva, 0., head, "case-specific upstream MVA limit")

    # Clock group membership is reconstructed from timestamp rather than
    # consuming the optimizer's integer groups. Incomplete edges are off-peak.
    groups = pd.DataFrame({"p":p, "tou":d.tou_period.to_numpy()}, index=stamp).groupby(stamp.floor("15min"))
    count, names, unique = groups.size(), groups.tou.first(), groups.tou.nunique()
    require((unique == 1).all() and sorted(count[count != 3]) == [2,2], "quarter-hour boundaries")
    require((names[count != 3] == "off_peak").all(), "incomplete billable quarter")
    full = groups.p.mean()[count == 3]
    elig = full[names.loc[full.index].isin(["mid_peak", "peak"])]
    require((len(full), len(elig)) == (478,224), "quarter-hour counts")
    purchase, wear = DT*1000*p*price.to_numpy(), DT*1000*WEAR*ed
    close(d.cost_purchase_krw, purchase, "row purchase cost", .0001)
    close(d.cost_ess_cycling_krw, wear, "row wear cost", .0001)
    return dict(eligible_peak_mw=float(elig.max()), all_hours_peak_mw=float(full.max()),
                full_quarters=len(full), eligible_quarters=len(elig), interval_count=len(d),
                purchase_krw=math.fsum(purchase), wear_krw=math.fsum(wear),
                no_storage_purchase_krw=math.fsum(1000*DT*cap.no_storage_pcc_mw*price),
                ess_discharge_mwh=math.fsum(ed)*DT, tes_discharge_mwh_th=math.fsum(td)*DT,
                min_voltage_pu=float(d.min_voltage_pu.min()), max_voltage_pu=float(d.max_voltage_pu.max()),
                max_line_loading_percent=float(d.max_line_loading_percent.max()), max_head_s_mva=float(d.head_s_mva.max()))


def settle(f, old, new):
    a, b = max(f, old["eligible_peak_mw"]), max(f, new["eligible_peak_mw"])
    basic = (a-b)*1000*RATE
    dp = new["purchase_krw"]-old["purchase_krw"]
    dw = new["wear_krw"]-old["wear_krw"]
    bill, net = basic-dp, basic-dp-dw
    require(dp+dw >= -.02 and net >= -.02 and a >= b-2e-7, "dominance relative to same-head nominal optimum")
    return dict(baseline_meter_peak_mw=old["eligible_peak_mw"], optimized_meter_peak_mw=new["eligible_peak_mw"],
                observed_peak_reduction_kw=1000*(old["eligible_peak_mw"]-new["eligible_peak_mw"]),
                baseline_billable_peak_mw=a, optimized_billable_peak_mw=b, billable_reduction_kw=(a-b)*1000,
                baseline_basic_krw=a*1000*RATE, optimized_basic_krw=b*1000*RATE, basic_saving_krw=basic,
                basic_saving_pct=100*(a-b)/a, delta_purchase_krw=dp, delta_wear_krw=dw, delta_variable_krw=dp+dw,
                bill_saving_excl_wear_krw=bill, net_saving_krw=net,
                net_saving_pct_compared_components=100*net/(a*1000*RATE+old["purchase_krw"]+old["wear_krw"]),
                bill_saving_pct_compared_components_excl_wear=100*bill/(a*1000*RATE+old["purchase_krw"]),
                optimized_purchase_krw=new["purchase_krw"], optimized_wear_krw=new["wear_krw"],
                optimized_ess_discharge_mwh=new["ess_discharge_mwh"], optimized_tes_discharge_mwh_th=new["tes_discharge_mwh_th"])


def check_replay(summary, measured):
    grid = summary["grid"]
    require(grid["intervals"] == 1438 and grid["unresolved_intervals"] == grid["violation_intervals"] == 0, "AC replay flags")
    for key in ("max_head_s_mva", "max_line_loading_percent", "min_voltage_pu"):
        close(grid[key], measured[key], key)


def case(head, directory):
    tag = f"head_{head:g}"
    base = CONTROLS / tag / "nominal"
    archived = doc(base / "summary.json")
    require(archived["head_mva"] == head and archived["case"] == "nominal" and archived["optimal"]
            and archived["applied_wear_krw_per_kwh"] == WEAR and doc(base/"independent_schedule_audit.json")["passed"], "economic control")
    hashes = doc(base/"run_manifest.json")["inputs"]
    cap_path, = (k for k in hashes if k.endswith(f"/{tag}/joint_upper_q/limits_5min.csv"))
    require(hashlib.sha256((ROOT/cap_path).read_bytes()).hexdigest() == hashes[cap_path], "physical limits input hash")
    cap, frozen = pd.read_csv(ROOT/cap_path), pd.read_csv(base/SCHEDULE)
    old = metering(frozen, frozen, cap, head)
    close(old["purchase_krw"], archived["energy_bill_krw"], "nominal meter purchase", .01)
    close(old["wear_krw"], archived["wear_krw"], "nominal wear", .01)
    close(old["purchase_krw"]+old["wear_krw"], archived["solver"]["total_dual_bound_krw"], "nominal optimum", .02)
    check_replay(archived, old)
    meta, published = doc(directory/"summary.json"), pd.read_csv(directory/"comparison.csv").set_index("floor_mw")
    require(meta["all_passed"] and meta["supply_limit_mva"] == head and meta["demand_fee_krw_per_kw_month"] == RATE
            and meta["wear_krw_per_kwh"] == WEAR and sorted(published.index) == list(FLOORS)
            and meta["baseline_archived_dir"] == base.relative_to(ROOT).as_posix(), "case binding/floor grid")
    cases, certified = [], {}
    for f in FLOORS:
        folder = directory/f"floor_{f:g}"
        d = pd.read_csv(folder/SCHEDULE)
        s, cert = doc(folder/"summary.json"), doc(folder/"certificate.json")
        require(s["physical_audit"]["passed"], "source physical audit")
        m = metering(d, frozen, cap, head)
        check_replay(s, m)
        sums = settle(f, old, m)
        for k, val in sums.items():
            tol = .01 if k.endswith("_krw") else 1e-6
            close(val, published.loc[f,k], f"{tag}/{f} comparison: {k}", tol)
            close(val, s["result"][k], f"{tag}/{f} summary: {k}", tol)
        for key in ("ac_violation_intervals", "ac_unresolved_intervals"):
            require(published.loc[f,key] == s["result"][key] == 0, key)
        method = published.loc[f,"method"]
        if "absolute_gap_krw" in cert:
            require(method == "new demand-charge optimization" and cert["eligible_quarters"] == m["eligible_quarters"], "solve certificate type")
            close(cert["prior_peak_mw"], f, "certificate floor")
            close(cert["demand_rate_krw_per_kw"], RATE, "certificate rate")
            close(cert["meter_peak_mw"], m["eligible_peak_mw"], "certificate meter peak")
            close(cert["billed_peak_mw"], sums["optimized_billable_peak_mw"], "certificate billable peak")
            inc = (sums["optimized_billable_peak_mw"]-f)*1000*RATE
            close(cert["incremental_demand_charge_krw"], inc, "certificate incremental charge", .01)
            prim = m["purchase_krw"]+m["wear_krw"]-m["no_storage_purchase_krw"]+inc
            gap = abs(prim-cert["global_lower_bound_without_constant_krw"])
            close(prim, cert["objective_without_constant_krw"], "independent combined objective", .001)
            close(gap, cert["absolute_gap_krw"], "independent bound gap", .001)
            require(0 <= cert["absolute_gap_krw"] <= .02 and gap <= .02 and
                    0 <= cert["maximum_linear_or_bound_violation"] <= 1e-8, "combined objective certificate rejected")
        elif "source_floor_mw" in cert:
            src = cert["source_floor_mw"]
            require(method == "certified optimum from lower floor reused" and src in certified and src < f
                    and f <= certified[src][0]+1e-9, "lower-floor certificate not applicable")
            close(d[PORTS], certified[src][1], "lower-floor witness reuse", 1e-9)
            gap = certified[src][2]
            close(cert["source_absolute_gap_krw"], gap, "reused objective gap", .001)
        else:
            require(method == "existing economic optimum reused" and "proof" in cert and f >= old["eligible_peak_mw"]-1e-9, "nominal certificate not applicable")
            close(d[PORTS], frozen[PORTS], "economic optimum reuse", 1e-9)
            gap = abs(old["purchase_krw"]+old["wear_krw"]-archived["solver"]["total_dual_bound_krw"])
        certified[f] = (m["eligible_peak_mw"], d[PORTS], gap)
        cases.append(dict(floor_mw=f, method=method, checked_global_gap_krw=float(gap), **sums, metering=m))
    return dict(head_mva=head, baseline=old, scenarios=cases, passed=True)


def main(out):
    results = {f"head_{h:g}":case(h, ARCHIVE if h == 32 else out/f"head_{h:g}") for h in HEADS}
    record = dict(all_passed=True, upstream_limits_mva=HEADS, scenario_count=sum(len(x["scenarios"]) for x in results.values()),
                  ac_check="Every recorded AC row rechecked against case-specific supply/voltage/line limits, matched to replay summary; no second independent AC solve.",
                  cases=results)
    (out/"independent_recheck.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Passed: 3 economic controls, 18 floor scenarios, independent re-metering, certificates, SOC and AC bounds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out.resolve())
