"""Independent standard-library replay of the three completed potential cases.

API: verify(out=DEFAULT) -> report. CLI: python verify.py [--out DIRECTORY].
Reconstructs physics/accounting from CSV commands and frozen source snapshots.
Checks stored AC values, but does not run a second power flow. Solver bounds
are reconciled with independent primal accounting, not independently proved.
Only the top-level independent_recheck.json is written; inputs stay untouched.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT = ROOT / "outputs/cooling_peak_potential_flex_v1/validated"
CASES = ("technical_minimax", "economic_no_external_floor", "forced_0p5")
DT, TOL, MONEY_TOL = 1 / 12, 1e-7, .005


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def close(actual, expected, label, tolerance=TOL):
    require(all(math.isfinite(float(v)) for v in (actual, expected)), f"nonfinite {label}")
    require(abs(actual-expected) <= tolerance, f"{label}: {actual!r} != {expected!r}")


def tariff(stamp):
    """Frozen synthetic May calendar, implemented without importing the runner."""
    require((stamp.year, stamp.month) == (2026, 5), "unsupported tariff month")
    holiday = stamp.weekday() == 6 or stamp.day in (1, 5, 24, 25)
    if holiday or stamp.hour < 8 or stamp.hour >= 22:
        return "off_peak", 86.4
    if stamp.weekday() < 5 and (stamp.hour == 11 or 13 <= stamp.hour < 18):
        return "peak", 132.2
    return "mid_peak", 108.5


def meter_layout(rows):
    groups = defaultdict(list)
    previous = None
    for i, row in enumerate(rows):
        stamp = datetime.fromisoformat(row["tariff_timestamp_kst"])
        original = datetime.fromisoformat(row["timestamp_utc"])
        require(stamp.utcoffset() == timedelta(hours=9), "KST offset")
        require(original.utcoffset() == timedelta(0), "source UTC offset")
        require(stamp.minute % 5 == stamp.second == stamp.microsecond == 0, "five-minute alignment")
        if previous is not None:
            require(stamp-previous == timedelta(minutes=5), "continuous chronology")
        previous = stamp
        mapped = (original.astimezone(timezone.utc).replace(tzinfo=None)
                  + timedelta(weeks=104)).replace(tzinfo=timezone(timedelta(hours=9)))
        require(stamp == mapped, "synthetic wall-clock mapping")
        period, price = tariff(stamp)
        require(row["tou_period"] == period, "TOU classifier")
        close(float(row["price_krw_per_kwh"]), price, "TOU price")
        close(float(row["tou_energy_rate_krw_per_kwh"]), price, "energy-only price")
        close(float(row["flat_adders_krw_per_kwh"]), 0., "flat adders")
        start = stamp.replace(minute=(stamp.minute//15)*15, second=0, microsecond=0)
        groups[start].append(i)
    complete, eligible, edges, incomplete = [], [], [], []
    for start, indices in groups.items():
        periods = {rows[i]["tou_period"] for i in indices}
        require(len(periods) == 1, "mixed tariff quarter")
        if len(indices) != 3:
            require(periods == {"off_peak"}, "incomplete billing-eligible quarter")
            edges.extend(indices)
            incomplete.append(start.isoformat())
            continue
        require([datetime.fromisoformat(rows[i]["tariff_timestamp_kst"]) for i in indices]
                == [start+timedelta(minutes=5*k) for k in range(3)], "civil quarter alignment")
        complete.append(indices)
        if periods != {"off_peak"}:
            eligible.append(indices)
    require((len(rows), len(complete), len(eligible), len(incomplete)) == (1438, 478, 224, 2),
            "frozen meter coverage")
    require(edges == [0, 1, 1436, 1437], "incomplete edge bins")
    return dict(complete=complete, eligible=eligible, edges=edges, incomplete=incomplete)


def statistics(rows, cfg, layout, no_storage=False):
    p = [float(r["no_storage_pcc_mw"] if no_storage else r["pcc_reconstructed_mw"]) for r in rows]
    require(all(math.isfinite(v) and v >= -TOL for v in p), "finite nonnegative PCC")
    full = [math.fsum(p[i] for i in block)/3 for block in layout["complete"]]
    eligible = [math.fsum(p[i] for i in block)/3 for block in layout["eligible"]]
    purchase = math.fsum(v*float(r["price_krw_per_kwh"])*DT*1000 for v, r in zip(p, rows))
    ess = 0. if no_storage else math.fsum(float(r["ess_discharge_mw"])*DT for r in rows)
    tes = 0. if no_storage else math.fsum(float(r["tes_discharge_mw_th"])*DT for r in rows)
    wear = ess*1000*cfg["discharge_wear_krw_per_kwh"]
    basic = max(cfg["effective_external_billing_floor_mw"], max(eligible))*1000*cfg["demand_rate_krw_per_kw_month"]
    result = dict(meter_peak_mw=max(eligible), all_clock_15min_peak_mw=max(full),
                  purchase_krw=purchase, wear_krw=wear, variable_krw=purchase+wear,
                  basic_charge_krw_conditional=basic, total_cost_krw_conditional=purchase+wear+basic,
                  ess_discharge_mwh=ess, tes_discharge_mwh_th=tes,
                  five_minute_peak_mw=max(p), incomplete_edge_bin_max_mw=max(p[i] for i in layout["edges"]))
    return result


def check_statistics(actual, published, rows, layout):
    require(set(actual).issubset(published), "published statistics inventory")
    for key, value in actual.items():
        close(value, published[key], "statistics "+key, MONEY_TOL if "krw" in key else TOL)
    # Equal maxima are numerically degenerate: validate the named maximum
    # quarter, rather than reproducing a library-specific first-tie selection.
    stamp = datetime.fromisoformat(published["peak_first_max_block_start_kst"])
    matches = [block for block in layout["eligible"]
               if datetime.fromisoformat(rows[block[0]]["tariff_timestamp_kst"]) == stamp]
    require(len(matches) == 1, "reported maximum is an eligible civil quarter")
    close(math.fsum(float(rows[i]["pcc_reconstructed_mw"]) for i in matches[0])/3,
          actual["meter_peak_mw"], "reported maximum quarter value")


def analyze(rows, frozen, caps, frame, model, storage, tes, pf, cfg, head):
    """Replay ESS/TES states and all electrical powers from physical inputs."""
    require(len(rows) == len(frozen) == len(caps) == len(frame) == 1438, "row count")
    ec, plant, elec = storage["ess"], model["plant"], model["electrical"]
    require(ec["hourly_retention_fraction"] == tes["hourly_retention_fraction"] == 1,
            "frozen retention required")
    close(storage["step_s"]/3600, DT, "physical step")
    close(storage["initial_soc"], .5, "initial SOC policy")
    close(storage["terminal_soc"], .5, "terminal SOC policy")
    es, ts = .5*ec["energy_capacity_mwh"], .5*tes["energy_capacity_mwh_th"]
    loss = tes["capacity_loss_fraction_per_hour"]*tes["energy_capacity_mwh_th"]
    errors, ac = defaultdict(float), defaultdict(list)

    def error(key, value):
        require(math.isfinite(value), "nonfinite physical residual "+key)
        errors[key] = max(errors[key], value, 0.)

    for i, (r, old, cap, source) in enumerate(zip(rows, frozen, caps, frame)):
        v = lambda key: float(r[key])
        for key in ("timestamp_utc", "tariff_timestamp_kst"):
            require(datetime.fromisoformat(r[key]) == datetime.fromisoformat(old[key]), "frozen "+key)
        require(datetime.fromisoformat(r["timestamp_utc"]) == datetime.fromisoformat(cap["timestamp_utc"]), "cap chronology")
        close(v("source_index"), i, "source index")
        close(v("time_h"), i*DT, "elapsed time")
        for key in ("pcc_upper_mw", "no_storage_pcc_mw", "base_chiller_mw_th"):
            error("frozen_"+key, abs(v(key)-float(old[key])))
        error("cap_reference", abs(v("pcc_upper_mw")-float(cap["pcc_upper_mw"])))
        error("source_heat", abs(v("base_chiller_mw_th")-float(source["chiller_mw_th"])))
        pc, pd, qc, qd = (v(key) for key in ("ess_charge_mw", "ess_discharge_mw", "tes_charge_mw_th", "tes_discharge_mw_th"))
        error("port_nonnegative", max(-pc, -pd, -qc, -qd))
        error("port_rating", max(pc-ec["charge_limit_mw"], pd-ec["discharge_limit_mw"],
                                 qc-tes["charge_limit_mw_th"], qd-tes["discharge_limit_mw_th"]))
        error("held_TES_caps", max(qc-float(cap["tes_max_charge_mw_th"]), qd-float(cap["tes_max_discharge_mw_th"])))
        require(max(abs(pc*pd), abs(qc*qd)) <= 1e-10, f"non-simultaneous ports bin {i}")
        for prefix, energy, capacity in (("ess", es, ec["energy_capacity_mwh"]), ("tes", ts, tes["energy_capacity_mwh_th"])):
            unit = "mwh" if prefix == "ess" else "mwh_th"
            error(prefix+"_start_energy", abs(v(prefix+"_energy_start_"+unit)-energy))
            error(prefix+"_start_soc", abs(v(prefix+"_soc_start")-energy/capacity))
        es += DT*(ec["charge_efficiency"]*pc-pd/ec["discharge_efficiency"])
        ts += DT*(tes["charge_efficiency"]*qc-qd/tes["discharge_efficiency"]-loss)
        for prefix, energy, params, capacity, charge, discharge in (
                ("ess", es, ec, ec["energy_capacity_mwh"], pc, pd),
                ("tes", ts, tes, tes["energy_capacity_mwh_th"], qc, qd)):
            unit = "mwh" if prefix == "ess" else "mwh_th"
            error(prefix+"_end_energy", abs(v(prefix+"_energy_end_"+unit)-energy))
            error(prefix+"_end_soc", abs(v(prefix+"_soc_end")-energy/capacity))
            error(prefix+"_SOC_bounds", max(params["min_soc"]*capacity-energy, energy-params["max_soc"]*capacity))
            error(prefix+"_charge_loss", abs(v(prefix+"_charge_conversion_loss_"+unit)-DT*charge*(1-params["charge_efficiency"])))
            error(prefix+"_discharge_loss", abs(v(prefix+"_discharge_conversion_loss_"+unit)-DT*discharge*(1/params["discharge_efficiency"]-1)))
            error(prefix+"_balance", abs(v(prefix+"_energy_balance_error_"+unit)))
        error("TES_standby", abs(v("tes_standby_loss_mwh_th")-DT*loss))
        error("ESS_standby", abs(v("ess_standby_loss_mwh")))
        error("no_thermal_curtailment", abs(v("tes_curtailed_mw_th")))

        def facility(heat, pump=0.):
            chiller = heat/storage["cop"]
            condenser = plant["condenser_pump_mw_per_mw_heat"]*(heat+chiller)
            tower = plant["tower_fan_mw_per_mw_heat"]*(heat+chiller+condenser)
            cooling = float(source["fan_mw"])+float(source["water_pump_mw"])+pump+chiller+condenser+tower
            return (float(source["it_mw"])/elec["ups_efficiency"]+elec["auxiliary_mw"]+cooling)/elec["transformer_efficiency"]

        pump = tes["pump_mw_per_mw_th"]*(qc+qd)
        offset = pump+qc-qd
        heat = float(source["chiller_mw_th"])+offset
        fac = facility(heat, pump)
        no_storage = facility(float(source["chiller_mw_th"]))
        pcc, q = fac+pc-pd, fac*math.tan(math.acos(pf))
        for key, expected in (("tes_pump_mw", pump), ("chiller_mw_th", heat), ("facility_p_mw", fac),
                              ("thermal_pcc_mw", fac), ("pcc_mw", pcc), ("pcc_reconstructed_mw", pcc),
                              ("pcc_q_mvar", q), ("ess_q_mvar", 0.), ("no_storage_pcc_mw", no_storage),
                              ("delta_pcc_mw", pcc-no_storage)):
            error(key, abs(v(key)-expected))
        error("source_no_storage", abs(no_storage-float(source["pcc_mw"])))
        error("cap_no_storage", abs(no_storage-float(cap["no_storage_pcc_mw"])))
        low, high = (float(source[key])+offset for key in ("chiller_min_mw_th", "chiller_max_mw_th"))
        error("held_chiller_low", abs(v("min_chiller_10s_mw_th")-low))
        error("held_chiller_high", abs(v("max_chiller_10s_mw_th")-high))
        error("held_chiller_rating", max(-low, high-plant["chiller_capacity_mw_th"]))
        error("PCC_caps_and_no_export", max(pcc-float(cap["pcc_upper_mw"]), -pcc))
        error("Q_envelope", max(float(cap["q_min_mvar"])-q, q-float(cap["q_max_mvar"])))
        for key in ("min_voltage_pu", "max_voltage_pu", "max_line_loading_percent", "head_s_mva"):
            require(math.isfinite(v(key)), "finite AC "+key)
            ac[key].append(v(key))
        error("recorded_AC_voltage", max(.95-v("min_voltage_pu"), v("max_voltage_pu")-1.05,
                                          v("min_voltage_pu")-v("max_voltage_pu")))
        error("recorded_AC_loading", max(v("max_line_loading_percent")-100., -v("max_line_loading_percent")))
        error("recorded_AC_head", max(v("head_s_mva")-head, -v("head_s_mva")))
        close(v("cost_purchase_krw"), pcc*float(r["price_krw_per_kwh"])*DT*1000, "bin purchase", MONEY_TOL)
        close(v("cost_ess_cycling_krw"), pd*DT*1000*cfg["discharge_wear_krw_per_kwh"], "bin wear", MONEY_TOL)
    error("ESS_terminal_50pct", abs(es-.5*ec["energy_capacity_mwh"]))
    error("TES_terminal_50pct", abs(ts-.5*tes["energy_capacity_mwh_th"]))
    require(not {key: value for key, value in errors.items() if value > TOL}, f"physical residuals: {dict(errors)}")
    layout = meter_layout(rows)
    return dict(statistics=statistics(rows, cfg, layout), physical_residuals=dict(errors),
                maximum_physical_residual=max(errors.values()),
                min_voltage_pu=min(ac["min_voltage_pu"]), max_voltage_pu=max(ac["max_voltage_pu"]),
                max_line_loading_percent=max(ac["max_line_loading_percent"]), max_head_s_mva=max(ac["head_s_mva"])), layout


def verify_grid(result, grid):
    require(grid["intervals"] == 1438 and grid["unresolved_intervals"] == grid["violation_intervals"] == 0,
            "AC summary counts")
    for key in ("min_voltage_pu", "max_line_loading_percent", "max_head_s_mva"):
        close(result[key], grid[key], "stored AC aggregate "+key)


def verify_certificate(name, result, published, replay, constant, cfg, layout):
    st, cert = result["statistics"], published["certificate"]
    require(replay["optimal"] and replay["feasible"] and all(replay["checks"].values()), "kernel replay flags")
    close(replay["solver"]["objective_constant_krw"], constant, "kernel no-storage constant", MONEY_TOL)
    close(replay["metrics"]["total_cost_krw"], st["variable_krw"], "kernel physical objective", MONEY_TOL)
    if name == "technical_minimax":
        primary, secondary = cert["stage1_peak"], cert["stage2_cost"]
        require(cert["complete_quarters"] == 478 and cert["intervals"] == 1438, "minimax coverage")
        require(cert["edge_bins_excluded_from_peak"] == layout["edges"], "minimax excluded edges")
        require(cert["billing_floor_used"] is False and cert["tariff_eligibility_filter_used"] is False,
                "physical peak is not billing eligible-only")
        require(cert["continuous_time_physical_maximum_claimed"] is False, "discrete physical scope")
        gap = primary["upper_witness_mw"]-primary["lower_bound_mw"]
        close(gap, primary["signed_gap_mw"], "primary signed gap", 1e-10)
        close(abs(gap), primary["absolute_gap_mw"], "primary absolute gap", 1e-10)
        require(abs(gap) <= primary["absolute_gap_tolerance_mw"] <= 1e-7, "primary peak certified gap")
        close(cert["lexicographic_peak_tolerance_mw"], cfg["peak_tolerance_mw"], "lexicographic tolerance", 1e-12)
        peak_cap = primary["upper_witness_mw"]+cfg["peak_tolerance_mw"]
        close(secondary["conditional_peak_cap_mw"], peak_cap, "secondary peak cap", 1e-10)
        peak = st["all_clock_15min_peak_mw"]
        close(peak, cert["achieved_peak_mw"], "final primary objective")
        require(primary["lower_bound_mw"]-TOL <= peak <= peak_cap+1e-8, "final peak vs primary certificate")
        increment = st["variable_krw"]-constant
        close(increment, secondary["objective_increment_krw"], "secondary objective", MONEY_TOL)
        gap = secondary["objective_increment_krw"]-secondary["lower_bound_increment_krw"]
        close(gap, secondary["signed_gap_krw"], "secondary signed gap", 1e-6)
        close(abs(gap), secondary["absolute_gap_krw"], "secondary absolute gap", 1e-6)
        require(abs(gap) <= secondary["absolute_gap_tolerance_krw"] <= .02, "secondary certified gap")
        close(max(0., peak-peak_cap), secondary["peak_cap_violation_mw"], "secondary peak residual", 1e-8)
        for item in (cert, primary, secondary):
            require(item["maximum_linear_or_bound_violation"] <= 1e-8, "minimax certificate residual")
        return dict(stage1_gap_mw=primary["absolute_gap_mw"], stage2_gap_krw=secondary["absolute_gap_krw"],
                    primary_lower_bound_mw=primary["lower_bound_mw"], primary_upper_witness_mw=primary["upper_witness_mw"])
    close(cert["meter_peak_mw"], st["meter_peak_mw"], "billing meter peak")
    close(cert["billed_peak_mw"], max(cfg["effective_external_billing_floor_mw"], st["meter_peak_mw"]), "billed peak")
    close(cert["demand_charge_krw"], st["basic_charge_krw_conditional"], "basic charge", MONEY_TOL)
    floor_charge = cfg["effective_external_billing_floor_mw"]*cfg["demand_rate_krw_per_kw_month"]*1000
    close(cert["incremental_demand_charge_krw"], st["basic_charge_krw_conditional"]-floor_charge, "incremental basic", MONEY_TOL)
    if name == "economic_no_external_floor":
        close(cert["prior_peak_mw"], cfg["effective_external_billing_floor_mw"], "external floor")
        close(cert["demand_rate_krw_per_kw"], cfg["demand_rate_krw_per_kw_month"], "basic charge rate")
        require(cert["eligible_quarters"] == 224, "billing coverage")
        objective = cert["objective_without_constant_krw"]
        lower = cert["global_lower_bound_without_constant_krw"]
        residual = cert["maximum_linear_or_bound_violation"]
        close(objective-lower, cert["signed_gap_krw"], "economic signed gap", 1e-6)
    else:
        close(cert["floor_mw"], cfg["effective_external_billing_floor_mw"], "service external floor")
        for key in ("accepted_mw", "minimum_service_mw", "maximum_service_mw"):
            close(cert[key], .5, "fixed service "+key)
        close(cert["credited_kwh"], 500., "fixed service credit")
        close(cert["event_hours"], 1., "event duration")
        close(cert["reward_krw_per_kwh"], 0., "forced reward rate")
        close(cert["revenue_krw"], 0., "forced revenue")
        require(cert["fixed_binary_count"] == 2876, "service binary witness count")
        objective = cert["net_objective_excluding_constants_krw"]
        lower = cert["global_lower_bound_excluding_constants_krw"]
        residual = cert["maximum_constraint_violation"]
    close(st["total_cost_krw_conditional"], constant+floor_charge+objective, "combined total objective", MONEY_TOL)
    close(abs(objective-lower), cert["absolute_gap_krw"], "combined global gap", 1e-6)
    require(abs(objective-lower) <= cert["absolute_gap_tolerance_krw"] <= .02, "combined certified gap")
    require(residual <= 1e-8, "combined linear residual")
    return dict(absolute_gap_krw=cert["absolute_gap_krw"], total_global_lower_bound_krw=constant+floor_charge+lower)


def verify_service(rows, baseline, result, baseline_result, published, event, model, storage, tes):
    j, k = event["start_index"], event["end_index_exclusive"]
    service = published["service"]
    require(service["event"] == event, "service frozen event")
    close(service["requested_mw"], .5, "forced request")
    close(service["credited_kwh"], .5*(k-j)*DT*1000, "firm credit")
    plant = model["plant"]
    cop = storage["cop"]
    heat_coef = 1/cop+(plant["condenser_pump_mw_per_mw_heat"]
                +plant["tower_fan_mw_per_mw_heat"]*(1+plant["condenser_pump_mw_per_mw_heat"]))*(1+1/cop)
    pump, eff = tes["pump_mw_per_mw_th"], model["electrical"]["transformer_efficiency"]
    increase, decrease = ((1+pump)*heat_coef+pump)/eff, ((1-pump)*heat_coef-pump)/eff
    actual, terms, price_energy = [], defaultdict(list), defaultdict(list)
    for i, (row, old) in enumerate(zip(rows, baseline)):
        v, b = lambda key: float(row[key]), lambda key: float(old[key])
        reduction = b("pcc_reconstructed_mw")-v("pcc_reconstructed_mw")
        price_energy[str(v("price_krw_per_kwh"))].append(-reduction*DT*1000)
        ed, ec = v("ess_discharge_mw")-b("ess_discharge_mw"), b("ess_charge_mw")-v("ess_charge_mw")
        td, tc = decrease*(v("tes_discharge_mw_th")-b("tes_discharge_mw_th")), increase*(b("tes_charge_mw_th")-v("tes_charge_mw_th"))
        close(ed+ec+td+tc, reduction, "ESS/TES incremental identity")
        for key, value in (("baseline_pcc_mw", b("pcc_reconstructed_mw")), ("additional_reduction_mw", reduction),
                           ("additional_ess_contribution_mw", ed+ec), ("additional_tes_contribution_mw_at_pcc", td+tc)):
            close(v(key), value, "service CSV "+key)
        inside = j <= i < k
        require(row["in_event"] == str(inside), "event marker")
        if inside:
            require(reduction >= .5-TOL, "firm per-bin delivery")
            actual.append(reduction)
            for key, value in (("ess_additional_discharge_kwh", ed), ("ess_avoided_charge_kwh", ec),
                               ("tes_additional_discharge_kwh_at_pcc", td), ("tes_avoided_charge_kwh_at_pcc", tc),
                               ("ess_incremental_contribution_kwh", ed+ec), ("tes_incremental_contribution_kwh_at_pcc", td+tc)):
                terms[key].append(value*DT*1000)
    check = {key: math.fsum(value) for key, value in terms.items()}
    check.update(actual_reduction_kwh=math.fsum(actual)*DT*1000, minimum_reduction_mw=min(actual))
    for key, value in check.items():
        close(value, service[key], "service result "+key, 1e-6)
    close(min(actual), published["certificate"]["minimum_actual_delivery_mw"], "certified actual delivery")
    current, old = result["statistics"], baseline_result["statistics"]
    for key, field in (("purchase", "purchase_krw"), ("wear", "wear_krw"),
                       ("basic", "basic_charge_krw_conditional"), ("total", "total_cost_krw_conditional")):
        check["additional_"+key+"_krw"] = current[field]-old[field]
        close(check["additional_"+key+"_krw"], service["additional_"+key+"_krw"], "service incremental "+key, MONEY_TOL)
    close(math.fsum(check["additional_"+key+"_krw"] for key in ("purchase", "wear", "basic")),
          check["additional_total_krw"], "service component sum", MONEY_TOL)
    require(check["additional_total_krw"] >= -.02, "global baseline incremental-cost sanity")
    close(check["additional_total_krw"]/500, service["break_even_krw_per_kwh"], "service break-even")
    check["delta_purchased_kwh_by_price"] = {price: math.fsum(values) for price, values in price_energy.items()}
    close(math.fsum(float(price)*value for price, value in check["delta_purchased_kwh_by_price"].items()),
          check["additional_purchase_krw"], "independent price-bucket purchase delta", MONEY_TOL)
    check["full_horizon_delta_purchase_kwh"] = math.fsum(check["delta_purchased_kwh_by_price"].values())
    check["full_horizon_delta_ess_discharge_kwh"] = math.fsum(
        (float(r["ess_discharge_mw"])-float(b["ess_discharge_mw"]))*DT*1000 for r, b in zip(rows, baseline))
    for device in ("ess", "tes"):
        close(service["baseline_start_soc"][device], float(baseline[j][device+"_soc_start"]), "baseline event SOC")
        close(service["request_start_soc"][device], float(rows[j][device+"_soc_start"]), "service event SOC")
    close(service["baseline_event_mean_headroom_mva"],
          math.fsum(published["head_mva"]-float(r["head_s_mva"]) for r in baseline[j:k])/(k-j), "event baseline headroom")
    return check


def verify(out=DEFAULT):
    out = Path(out).resolve()
    cfg = read(HERE/"config.json")
    require(cfg["upstream_limits_mva"] == [40, 32.5, 32], "study head inventory")
    for key, expected in (("effective_external_billing_floor_mw", 0.), ("demand_rate_krw_per_kw_month", 9810.),
                          ("discharge_wear_krw_per_kwh", 21.), ("request_mw", .5), ("peak_tolerance_mw", 1e-7)):
        close(cfg[key], expected, "frozen policy "+key, 1e-12)
    physcfg = read(ROOT/"experiments/cooling_pcc_limits_v1/config.json")
    physdir = ROOT/physcfg["baseline_dir"]
    frame = csv_rows(physdir/"baseline_5min.csv")
    model, storage, tes = [read(physdir/name) for name in
                          ("model_config_snapshot.json", "storage_config_snapshot.json", "tes_config_snapshot.json")]
    event_record = read(ROOT/cfg["event_source"])
    event = event_record["event"]
    j, k = event["start_index"], event["end_index_exclusive"]
    require((j, k, k-j) == (1373, 1385, 12), "frozen historical hour indices")
    require(datetime.fromisoformat(event["start_kst"]) == datetime.fromisoformat("2026-05-14T18:30:00+09:00")
            and datetime.fromisoformat(event["end_kst"]) == datetime.fromisoformat("2026-05-14T19:30:00+09:00"), "frozen historical hour")
    require(sha(ROOT/event_record["reference_dir"]/"schedule_and_ac_5min.csv") == event_record["reference_schedule_sha256"],
            "original event reference hash")
    results, cap_sets = {}, {}
    for head in cfg["upstream_limits_mva"]:
        key, folder = f"head_{head:g}", out/f"head_{head:g}"
        require((folder/"summary.json").is_file(), "incomplete run: "+key)
        summary, setup = read(folder/"summary.json"), read(folder/"setup.json")
        require(summary["config"] == setup["config"] == cfg, "configuration snapshot")
        close(summary["head_mva"], head, "summary head")
        close(setup["head_mva"], head, "setup head")
        require(setup["event"] == event and setup["eligible_quarters"] == 224 and setup["complete_quarters"] == 478, "setup coverage/event")
        olddir = ROOT/f"outputs/cooling_economic_dispatch_wear21_v1/{key}/nominal"
        require(setup["economic_archive"] == olddir.relative_to(ROOT).as_posix(), "matching-head archive")
        frozen = csv_rows(olddir/"schedule_and_ac_5min.csv")
        archive_inputs = read(olddir/"run_manifest.json")["inputs"]
        cap_candidates = [rel for rel in archive_inputs if rel.endswith("/joint_upper_q/limits_5min.csv")]
        require(len(cap_candidates) == 1 and setup["physical_cap_csv"] == cap_candidates[0], "archived cap binding")
        capfile = ROOT/setup["physical_cap_csv"]
        caps = csv_rows(capfile)
        cap_sets[key] = [float(r["pcc_upper_mw"]) for r in caps]
        hashes, manifest = read(folder/"input_hashes.json"), read(folder/"output_manifest.json")
        required = [HERE/"run.py", HERE/"minimax_solver.py", HERE/"config.json", capfile,
                    ROOT/cfg["event_source"], olddir/"schedule_and_ac_5min.csv", olddir/"summary.json",
                    olddir/"run_manifest.json", olddir/"independent_schedule_audit.json",
                    ROOT/"experiments/cooling_pcc_limits_v1/config.json"]
        required += [physdir/name for name in ("baseline_5min.csv", "model_config_snapshot.json", "storage_config_snapshot.json", "tes_config_snapshot.json")]
        for path in required:
            require(path.relative_to(ROOT).as_posix() in hashes, "missing required input pin: "+str(path))
        for rel, digest in archive_inputs.items():
            require(hashes.get(rel) == digest, "archive input pin changed: "+rel)
        for rel, digest in hashes.items():
            require(sha(ROOT/rel) == digest, "input signature mismatch: "+rel)
        expected_outputs = {"summary.json", "setup.json", "input_hashes.json"}
        expected_outputs.update(f"{case}/{name}" for case in CASES for name in
                                ("schedule_and_ac_5min.csv", "summary.json", "solver_physical_replay.json"))
        expected_outputs.add("forced_0p5/event_12_bins.csv")
        require(expected_outputs.issubset(manifest), "missing output manifest entries")
        for rel, digest in manifest.items():
            require(sha(folder/rel) == digest, "output signature mismatch: "+key+"/"+rel)
        old_result, layout = analyze(frozen, frozen, caps, frame, model, storage, tes, physcfg["facility_lagging_pf"], cfg, head)
        check_statistics(old_result["statistics"], summary["previous_energy_wear_economic"], frozen, layout)
        require([datetime.fromisoformat(s).isoformat() for s in setup["dropped_offpeak_blocks"]] == layout["incomplete"], "incomplete quarters recorded")
        oldsummary = read(olddir/"summary.json")
        for field, oldfield in (("purchase_krw", "energy_bill_krw"), ("wear_krw", "wear_krw"), ("variable_krw", "total_krw")):
            close(old_result["statistics"][field], oldsummary[oldfield], "archived economic "+field, MONEY_TOL)
        verify_grid(old_result, oldsummary["grid"])
        no_stats = statistics(frozen, cfg, layout, no_storage=True)
        no_rows = [dict(r, pcc_reconstructed_mw=r["no_storage_pcc_mw"]) for r in frozen]
        check_statistics(no_stats, summary["no_storage"], no_rows, layout)
        require(summary["no_storage"]["scalar_cap_exceedance_bins"] ==
                sum(float(r["no_storage_pcc_mw"]) > float(c["pcc_upper_mw"])+TOL for r, c in zip(frozen, caps)), "no-storage cap exceedances")
        constant = no_stats["purchase_krw"]
        require(set(summary["results"]) == set(CASES), "case inventory")
        head_results, schedules = {}, {}
        for name in CASES:
            case = folder/name
            published = read(case/"summary.json")
            require(published == summary["results"][name], "case summary consistency")
            require(published["case"] == name and published["head_mva"] == head, "case identity")
            rows = csv_rows(case/"schedule_and_ac_5min.csv")
            result, case_layout = analyze(rows, frozen, caps, frame, model, storage, tes, physcfg["facility_lagging_pf"], cfg, head)
            require(case_layout == layout, "unchanged meter layout")
            check_statistics(result["statistics"], published["statistics"], rows, layout)
            require(result["statistics"]["incomplete_edge_bin_max_mw"] <= result["statistics"]["all_clock_15min_peak_mw"]+TOL, "edge-bin safeguard")
            verify_grid(result, published["grid"])
            replay = read(case/"solver_physical_replay.json")
            result["certificate_reconciliation"] = verify_certificate(name, result, published, replay, constant, cfg, layout)
            require(published["physical_audit"]["passed"] and all(published["physical_audit"]["checks"].values()), "runner physical audit flags")
            if name == "forced_0p5":
                require(csv_rows(case/"event_12_bins.csv") == rows[j:k], "exact event slice")
                require(datetime.fromisoformat(rows[j]["tariff_timestamp_kst"]) == datetime.fromisoformat(event["start_kst"]), "event start")
                require(datetime.fromisoformat(rows[k-1]["tariff_timestamp_kst"])+timedelta(minutes=5) == datetime.fromisoformat(event["end_kst"]), "event end")
                result["service"] = verify_service(rows, schedules["economic_no_external_floor"], result,
                                                  head_results["economic_no_external_floor"], published, event, model, storage, tes)
            require(result["statistics"]["variable_krw"] >= old_result["statistics"]["variable_krw"]-.02,
                    "new variable cost below old energy/wear optimum")
            require(published["all_passed"], "runner case completion flag")
            head_results[name], schedules[name] = result, rows
        tech, econ = (head_results[name]["statistics"] for name in CASES[:2])
        require(tech["all_clock_15min_peak_mw"] <= min(econ["all_clock_15min_peak_mw"], old_result["statistics"]["all_clock_15min_peak_mw"])+2e-7,
                "minimax no worse than available candidates")
        require(econ["total_cost_krw_conditional"] <= min(tech["total_cost_krw_conditional"], old_result["statistics"]["total_cost_krw_conditional"])+.02,
                "economic optimum no worse than available candidates")
        require(summary["all_passed"], "runner head completion flag")
        results[key] = dict(head_mva=head, checked_input_hashes=len(hashes), checked_output_hashes=len(manifest),
                            previous_energy_wear_economic=old_result, no_storage=no_stats, cases=head_results)
    nesting = []
    for loose, tight in zip(cfg["upstream_limits_mva"], cfg["upstream_limits_mva"][1:]):
        a, b = f"head_{loose:g}", f"head_{tight:g}"
        margins = [x-y for x, y in zip(cap_sets[a], cap_sets[b])]
        require(len(margins) == 1438 and min(margins) >= -TOL, "pointwise cap nesting")
        loose_tech, tight_tech = (results[key]["cases"]["technical_minimax"] for key in (a, b))
        loose_peak, tight_peak = (r["certificate_reconciliation"]["primary_upper_witness_mw"] for r in (loose_tech, tight_tech))
        require(loose_peak <= tight_peak+2e-7, "nested primary-peak monotonicity")
        loose_cost, tight_cost = (results[key]["cases"]["economic_no_external_floor"]["statistics"]["total_cost_krw_conditional"] for key in (a, b))
        require(loose_cost <= tight_cost+.04, "nested economic-cost monotonicity")
        nesting.append(dict(looser_head_mva=loose, tighter_head_mva=tight, minimum_cap_margin_mw=min(margins),
                            primary_peak_change_mw=tight_peak-loose_peak, economic_cost_change_krw=tight_cost-loose_cost))
    report = dict(all_passed=True, verifier_sha256=sha(__file__), config=cfg, event=event, heads=results,
                  nested_feasible_set_checks=nesting,
                  physical_scope="Independent command/state/component reconstruction with frozen 5-minute controls and 10-second thermal extrema.",
                  ac_scope="Stored AC values and aggregates checked against limits; no independent power-flow rerun.",
                  optimality_scope="Archived solver bounds and witnesses reconciled with independent primal accounting; solver lower bounds not independently re-proved. Stage-1 witness schedule is not separately archived.",
                  monetary_scope="Hypothetical zero external floor, five-day energy and wear plus one monthly basic charge; not an actual invoice.",
                  service_scope="Fixed historical hour, 0.5 MW in all 12 bins, 500 credited kWh, full-horizon perfect-foresight preparation and recovery.")
    (out/"independent_recheck.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    report = verify(parser.parse_args().out)
    print(json.dumps(dict(all_passed=report["all_passed"], heads={key: {
        "technical_peak_mw": value["cases"]["technical_minimax"]["statistics"]["all_clock_15min_peak_mw"],
        "economic_total_krw": value["cases"]["economic_no_external_floor"]["statistics"]["total_cost_krw_conditional"],
        "service_additional_krw": value["cases"]["forced_0p5"]["service"]["additional_total_krw"]}
        for key, value in report["heads"].items()}), indent=2))
