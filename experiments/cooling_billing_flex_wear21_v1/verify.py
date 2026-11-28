"""Independent CSV accounting/physics verification; no dispatch or AC solve.

Uses only the Python standard library. AC values are checked against limits and
their published summary; this is not a second power-flow calculation. Global
optimality is checked for consistency with the archived solver certificate,
not independently proved by another optimization.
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
DEFAULT = ROOT / "outputs/cooling_billing_flex_wear21_v1"
DT = 1 / 12
TOL = 1e-7
MONEY_TOL = .005
CASES = ("zero_service_control", "forced_0p5", "voluntary_30")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, label, tolerance=TOL):
    if not all(math.isfinite(float(v)) for v in (actual, expected)):
        raise AssertionError(f"{label}: nonfinite value")
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def tariff(stamp):
    """Independent implementation of the frozen May 2026 scenario calendar."""
    require((stamp.year, stamp.month) == (2026, 5), "unsupported tariff month")
    holiday = stamp.weekday() == 6 or stamp.day in (1, 5, 24, 25)
    if holiday or stamp.hour < 8 or stamp.hour >= 22:
        return "off_peak", 86.4
    if stamp.weekday() < 5 and (stamp.hour == 11 or 13 <= stamp.hour < 18):
        return "peak", 132.2
    return "mid_peak", 108.5


def analyze(rows, frozen, caps, frame, model, storage, tes, pf, cfg):
    """Reconstruct states, equipment powers, TOU billing and recorded AC bounds."""
    require(len(rows) == len(frozen) == len(caps) == len(frame) == 1438, "row count")
    ec, plant, elec = storage["ess"], model["plant"], model["electrical"]
    require(ec["hourly_retention_fraction"] == tes["hourly_retention_fraction"] == 1,
            "recurrence requires frozen retention=1")
    close(storage["step_s"] / 3600, DT, "time step")
    es, ts = storage["initial_soc"] * ec["energy_capacity_mwh"], storage["initial_soc"] * tes["energy_capacity_mwh_th"]
    loss = tes["capacity_loss_fraction_per_hour"] * tes["energy_capacity_mwh_th"]
    groups, errors = defaultdict(list), defaultdict(float)
    totals, ac = defaultdict(list), defaultdict(list)
    previous = None

    def error(label, value):
        require(math.isfinite(value), f"nonfinite {label}")
        errors[label] = max(errors[label], value, 0.)

    for i, (r, b, cap, source) in enumerate(zip(rows, frozen, caps, frame)):
        v = lambda key: float(r[key])
        stamp = datetime.fromisoformat(r["tariff_timestamp_kst"])
        original = datetime.fromisoformat(r["timestamp_utc"])
        require(stamp.utcoffset() == timedelta(hours=9), "KST offset")
        require(original.utcoffset() == timedelta(0), "source UTC offset")
        require(stamp.minute % 5 == stamp.second == stamp.microsecond == 0, "5-minute alignment")
        if previous is not None:
            require(stamp - previous == timedelta(minutes=5), "continuous chronology")
        previous = stamp
        mapped = (original.astimezone(timezone.utc).replace(tzinfo=None) + timedelta(weeks=104)).replace(tzinfo=timezone(timedelta(hours=9)))
        require(stamp == mapped, "synthetic wall-clock mapping")
        for key in ("timestamp_utc", "tariff_timestamp_kst"):
            require(datetime.fromisoformat(r[key]) == datetime.fromisoformat(b[key]), f"frozen {key}")
        require(original == datetime.fromisoformat(cap["timestamp_utc"]), "cap timestamp")
        period, price = tariff(stamp)
        require(r["tou_period"] == b["tou_period"] == period, "TOU classifier")
        close(v("price_krw_per_kwh"), price, "price")
        close(v("tou_energy_rate_krw_per_kwh"), price, "energy-only rate")
        close(v("flat_adders_krw_per_kwh"), 0., "no flat adders")
        for key in ("pcc_upper_mw", "no_storage_pcc_mw", "base_chiller_mw_th", "time_h"):
            error("frozen_" + key, abs(v(key) - float(b[key])))
        error("physical_cap", abs(v("pcc_upper_mw") - float(cap["pcc_upper_mw"])))
        error("source_chiller", abs(v("base_chiller_mw_th") - float(source["chiller_mw_th"])))
        close(v("source_index"), i, "source row")
        pc, pd, qc, qd = (v(k) for k in ("ess_charge_mw", "ess_discharge_mw", "tes_charge_mw_th", "tes_discharge_mw_th"))
        error("ports_nonnegative", max(-pc, -pd, -qc, -qd))
        error("port_ratings", max(pc-ec["charge_limit_mw"], pd-ec["discharge_limit_mw"], qc-tes["charge_limit_mw_th"], qd-tes["discharge_limit_mw_th"]))
        error("held_TES_caps", max(qc-float(cap["tes_max_charge_mw_th"]), qd-float(cap["tes_max_discharge_mw_th"])))
        require(max(pc*pd, qc*qd) <= 1e-10, f"exclusive charge/discharge at {i}")
        for prefix, energy, capacity in (("ess", es, ec["energy_capacity_mwh"]), ("tes", ts, tes["energy_capacity_mwh_th"])):
            unit = "mwh" if prefix == "ess" else "mwh_th"
            error(prefix + "_start_energy", abs(v(prefix+"_energy_start_"+unit)-energy))
            error(prefix + "_start_soc", abs(v(prefix+"_soc_start")-energy/capacity))
        es += DT*(ec["charge_efficiency"]*pc-pd/ec["discharge_efficiency"])
        ts += DT*(tes["charge_efficiency"]*qc-qd/tes["discharge_efficiency"]-loss)
        for prefix, energy, params, capacity in (("ess", es, ec, ec["energy_capacity_mwh"]), ("tes", ts, tes, tes["energy_capacity_mwh_th"])):
            unit = "mwh" if prefix == "ess" else "mwh_th"
            error(prefix + "_end_energy", abs(v(prefix+"_energy_end_"+unit)-energy))
            error(prefix + "_end_soc", abs(v(prefix+"_soc_end")-energy/capacity))
            error(prefix + "_soc_bounds", max(params["min_soc"]*capacity-energy, energy-params["max_soc"]*capacity))
        error("TES_standby_loss", abs(v("tes_standby_loss_mwh_th")-DT*loss))
        error("ESS_standby_loss", abs(v("ess_standby_loss_mwh")))
        pump = tes["pump_mw_per_mw_th"]*(qc+qd)
        offset = pump+qc-qd
        heat = float(source["chiller_mw_th"])+offset
        chill = heat/storage["cop"]
        condenser = plant["condenser_pump_mw_per_mw_heat"]*(heat+chill)
        tower = plant["tower_fan_mw_per_mw_heat"]*(heat+chill+condenser)
        cooling = float(source["fan_mw"])+float(source["water_pump_mw"])+pump+chill+condenser+tower
        facility = (float(source["it_mw"])/elec["ups_efficiency"]+elec["auxiliary_mw"]+cooling)/elec["transformer_efficiency"]
        pcc, reactive = facility+pc-pd, facility*math.tan(math.acos(pf))
        for key, expected in (("tes_pump_mw", pump), ("chiller_mw_th", heat), ("facility_p_mw", facility), ("thermal_pcc_mw", facility), ("pcc_mw", pcc), ("pcc_reconstructed_mw", pcc), ("pcc_q_mvar", reactive), ("ess_q_mvar", 0.)):
            error(key, abs(v(key)-expected))
        low_heat = float(source["chiller_min_mw_th"])+offset
        high_heat = float(source["chiller_max_mw_th"])+offset
        error("held_chiller_low", abs(v("min_chiller_10s_mw_th")-low_heat))
        error("held_chiller_high", abs(v("max_chiller_10s_mw_th")-high_heat))
        error("held_chiller_rating", max(-low_heat, high_heat-plant["chiller_capacity_mw_th"]))
        error("PCC_cap_and_no_export", max(pcc-float(cap["pcc_upper_mw"]), -pcc))
        error("Q_envelope", max(float(cap["q_min_mvar"])-reactive, reactive-float(cap["q_max_mvar"])))
        for key in ("min_voltage_pu", "max_voltage_pu", "max_line_loading_percent", "head_s_mva"):
            require(math.isfinite(v(key)), "finite AC record")
            ac[key].append(v(key))
        error("recorded_AC_voltage", max(.95-v("min_voltage_pu"), v("max_voltage_pu")-1.05))
        error("recorded_AC_loading", v("max_line_loading_percent")-100.)
        error("recorded_AC_head", v("head_s_mva")-cfg["upstream_limit_mva"])
        bucket = stamp.replace(minute=(stamp.minute//15)*15, second=0, microsecond=0)
        groups[bucket].append((i, pcc, period, stamp))
        totals["purchase_krw"].append(pcc*price*1000*DT)
        totals["wear_krw"].append(pd*cfg["discharge_wear_krw_per_kwh"]*1000*DT)
        totals["no_storage_energy_krw"].append(v("no_storage_pcc_mw")*price*1000*DT)
        for device, charge, discharge in (("ess", pc, pd), ("tes", qc, qd)):
            totals[device+"_charge"].append(charge*DT)
            totals[device+"_discharge"].append(discharge*DT)
        if "cost_purchase_krw" in r:
            close(v("cost_purchase_krw"), totals["purchase_krw"][-1], "bin energy cost", MONEY_TOL)
            close(v("cost_ess_cycling_krw"), totals["wear_krw"][-1], "bin wear", MONEY_TOL)

    error("ESS_terminal", abs(es-storage["terminal_soc"]*ec["energy_capacity_mwh"]))
    error("TES_terminal", abs(ts-storage["terminal_soc"]*tes["energy_capacity_mwh_th"]))
    require(not {key: value for key, value in errors.items() if value > TOL}, f"physical residuals: {dict(errors)}")
    eligible, complete, incomplete = {}, {}, []
    for start, entries in groups.items():
        periods = {item[2] for item in entries}
        require(len(periods) == 1, "mixed tariff quarter")
        if len(entries) != 3:
            require(periods == {"off_peak"}, "incomplete eligible quarter")
            incomplete.append(start.isoformat())
            continue
        require([item[3] for item in entries] == [start+timedelta(minutes=5*k) for k in range(3)], "civil-clock quarter alignment")
        complete[start] = math.fsum(item[1] for item in entries)/3
        if periods != {"off_peak"}:
            eligible[start] = complete[start]
    require((len(complete), len(eligible), len(incomplete)) == (478, 224, 2), "meter quarter counts")
    result = {key: math.fsum(value) for key, value in totals.items()}
    result.update(meter_peak_mw=max(eligible.values()), all_clock_peak_mw=max(complete.values()),
                  complete_quarters=len(complete), eligible_quarters=len(eligible), incomplete_offpeak=incomplete,
                  physical_max_residual=max(errors.values()), physical_residuals=dict(errors),
                  min_voltage_pu=min(ac["min_voltage_pu"]), max_voltage_pu=max(ac["max_voltage_pu"]),
                  max_line_loading_percent=max(ac["max_line_loading_percent"]), max_head_s_mva=max(ac["head_s_mva"]))
    result["billable_peak_mw"] = max(cfg["effective_external_billing_floor_mw"], result["meter_peak_mw"])
    result["demand_charge_krw"] = result["billable_peak_mw"]*cfg["demand_rate_krw_per_kw_month"]*1000
    result["operating_cost_krw"] = result["purchase_krw"]+result["wear_krw"]+result["demand_charge_krw"]
    return result


def verify(out):
    require((out/"summary.json").is_file(), "run is incomplete: summary.json missing")
    summary, setup = read(out/"summary.json"), read(out/"setup.json")
    cfg = read(Path(__file__).with_name("config.json"))
    require(summary["config"] == setup["config"] == cfg, "frozen configuration")
    for field, expected in (("upstream_limit_mva", 32.), ("effective_external_billing_floor_mw", 28.),
                            ("demand_rate_krw_per_kw_month", 9810.), ("discharge_wear_krw_per_kwh", 21.),
                            ("request_mw", .5), ("voluntary_reward_krw_per_kwh", 30.)):
        close(cfg[field], expected, "study policy "+field)
    require(cfg["baseline_dir"] == "outputs/cooling_billing_peak_wear21_v1/floor_28", "billing-aware baseline")
    hashes = read(out/"input_hashes.json")
    for rel, digest in hashes.items():
        require(sha(ROOT/rel) == digest, f"input hash changed: {rel}")
    for rel, digest in read(ROOT/cfg["billing_source_dir"]/"input_hashes.json").items():
        require(hashes.get(rel) == digest, f"original billing input not pinned: {rel}")
    manifest = read(out/"output_manifest.json")
    for rel, digest in manifest.items():
        require(sha(out/rel) == digest, f"output hash changed: {rel}")
    event_record = read(ROOT/cfg["event_source"])
    event = event_record["event"]
    require(summary["event"] == setup["event"] == event, "frozen event")
    require(sha(ROOT/event_record["reference_dir"]/"schedule_and_ac_5min.csv") == event_record["reference_schedule_sha256"], "original event reference hash")
    j, k = event["start_index"], event["end_index_exclusive"]
    require((j, k, k-j) == (1373, 1385, 12), "historical event indices")
    close((k-j)*DT, 1., "event hours")
    base = ROOT/cfg["baseline_dir"]
    frozen = csv_rows(base/"schedule_and_ac_5min.csv")
    caps = csv_rows(ROOT/cfg["physical_cap_csv"])
    physics_cfg = read(ROOT/"experiments/cooling_pcc_limits_v1/config.json")
    physics = ROOT/physics_cfg["baseline_dir"]
    frame = csv_rows(physics/"baseline_5min.csv")
    model, storage, tes = [read(physics/name) for name in ("model_config_snapshot.json", "storage_config_snapshot.json", "tes_config_snapshot.json")]
    args = (frozen, caps, frame, model, storage, tes, physics_cfg["facility_lagging_pf"], cfg)
    old = analyze(frozen, *args)
    archived = read(base/"summary.json")
    close(old["purchase_krw"], archived["optimized"]["purchase_krw"], "baseline purchase", MONEY_TOL)
    close(old["wear_krw"], archived["optimized"]["wear_krw"], "baseline wear", MONEY_TOL)
    close(old["operating_cost_krw"], summary["baseline_total_krw"], "baseline total", MONEY_TOL)
    close(old["operating_cost_krw"], setup["baseline_total_krw"], "setup total", MONEY_TOL)
    baseline_cert = read(base/"certificate.json")
    require(baseline_cert["absolute_gap_krw"] <= .02, "baseline global gap")
    floor_charge = cfg["effective_external_billing_floor_mw"]*cfg["demand_rate_krw_per_kw_month"]*1000
    close(old["operating_cost_krw"], old["no_storage_energy_krw"]+floor_charge+baseline_cert["objective_without_constant_krw"], "baseline objective constants", .02)
    coef_c = (1/storage["cop"]+(model["plant"]["condenser_pump_mw_per_mw_heat"]+model["plant"]["tower_fan_mw_per_mw_heat"]*(1+model["plant"]["condenser_pump_mw_per_mw_heat"]))*(1+1/storage["cop"]))
    increase = ((1+tes["pump_mw_per_mw_th"])*coef_c+tes["pump_mw_per_mw_th"])/model["electrical"]["transformer_efficiency"]
    reduction_coeff = ((1-tes["pump_mw_per_mw_th"])*coef_c-tes["pump_mw_per_mw_th"])/model["electrical"]["transformer_efficiency"]
    comparison = {row["case"]: row for row in csv_rows(out/"comparison.csv")}
    require(set(summary["results"]) == set(comparison) == set(CASES), "case inventory")
    results = {}
    for name in CASES:
        folder = out/name
        published = read(folder/"summary.json")
        require(published == summary["results"][name], "case summary consistency")
        rows = csv_rows(folder/"schedule_and_ac_5min.csv")
        require(csv_rows(folder/"event_12_bins.csv") == rows[j:k], "event CSV slice")
        require(datetime.fromisoformat(rows[j]["tariff_timestamp_kst"]) == datetime.fromisoformat(event["start_kst"]), "event start")
        require(datetime.fromisoformat(rows[k-1]["tariff_timestamp_kst"])+timedelta(minutes=5) == datetime.fromisoformat(event["end_kst"]), "event end")
        result = analyze(rows, *args)
        q = published["accepted_mw"]
        require(-TOL <= q <= cfg["request_mw"]+TOL, "firm quantity range")
        if name != "voluntary_30":
            close(q, cfg["request_mw"] if name == "forced_0p5" else 0., "fixed firm quantity")
        reward_rate = cfg["voluntary_reward_krw_per_kwh"] if name == "voluntary_30" else 0.
        contributions, by_price = defaultdict(list), defaultdict(list)
        actual, credits = [], []
        for i, (r, b) in enumerate(zip(rows, frozen)):
            v, bv = lambda key: float(r[key]), lambda key: float(b[key])
            delivered = bv("pcc_reconstructed_mw")-v("pcc_reconstructed_mw")
            ed, ec = v("ess_discharge_mw")-bv("ess_discharge_mw"), bv("ess_charge_mw")-v("ess_charge_mw")
            td = (v("tes_discharge_mw_th")-bv("tes_discharge_mw_th"))*reduction_coeff
            tc = (bv("tes_charge_mw_th")-v("tes_charge_mw_th"))*increase
            close(ed+ec+td+tc, delivered, "independent ESS+TES delivery")
            for field, expected in (("baseline_pcc_mw", bv("pcc_reconstructed_mw")), ("additional_reduction_mw", delivered), ("additional_ess_contribution_mw", ed+ec), ("additional_tes_contribution_mw_at_pcc", td+tc)):
                close(v(field), expected, field)
            inside = j <= i < k
            require(r["in_event"] == str(inside), "event marker")
            close(v("credited_service_mw"), q if inside else 0., "firm-only credit")
            credits.append(v("credited_service_mw")*DT*1000)
            price = v("price_krw_per_kwh")
            by_price[str(price)].append(-delivered*DT*1000)
            close(v("delta_purchase_krw"), -delivered*DT*1000*price, "bin energy delta", MONEY_TOL)
            if inside:
                require(delivered >= q-TOL, "per-bin firm service")
                actual.append(delivered)
                for field, value in (("ess_additional_discharge_event_kwh", ed), ("ess_avoided_charge_event_kwh", ec), ("tes_additional_discharge_event_kwh_at_pcc", td), ("tes_avoided_charge_event_kwh_at_pcc", tc), ("ess_additional_event_kwh_at_pcc", ed+ec), ("tes_additional_event_kwh_at_pcc", td+tc)):
                    contributions[field].append(value*DT*1000)
        result.update(accepted_mw=q, credited_kwh=math.fsum(credits), reward_rate_krw_per_kwh=reward_rate,
                      actual_event_reduction_kwh=math.fsum(actual)*DT*1000,
                      minimum_actual_reduction_mw=min(actual), maximum_actual_reduction_mw=max(actual))
        close(result["credited_kwh"], q*(k-j)*DT*1000, "contract energy")
        result["reward_krw"] = reward_rate*result["credited_kwh"]
        result["net_cost_after_reward_krw"] = result["operating_cost_krw"]-result["reward_krw"]
        result["net_gain_vs_baseline_krw"] = old["operating_cost_krw"]-result["net_cost_after_reward_krw"]
        for field in ("purchase", "wear", "demand"):
            key = "demand_charge_krw" if field == "demand" else field+"_krw"
            result["additional_"+field+"_krw"] = result[key]-old[key]
        result["additional_operating_krw"] = math.fsum(result["additional_"+field+"_krw"] for field in ("purchase", "wear", "demand"))
        close(result["additional_operating_krw"], result["operating_cost_krw"]-old["operating_cost_krw"], "component deltas", MONEY_TOL)
        require(result["additional_operating_krw"] >= -.02, "baseline global optimality sanity")
        for key, values in contributions.items():
            result[key] = math.fsum(values)
        for key in ("purchase_krw", "wear_krw", "demand_charge_krw", "operating_cost_krw", "credited_kwh", "reward_rate_krw_per_kwh", "reward_krw", "net_cost_after_reward_krw", "net_gain_vs_baseline_krw", "additional_purchase_krw", "additional_wear_krw", "additional_demand_krw", "additional_operating_krw", "actual_event_reduction_kwh", "minimum_actual_reduction_mw", "maximum_actual_reduction_mw", "meter_peak_mw", "billable_peak_mw", *contributions):
            close(result[key], published[key], "published "+key, MONEY_TOL if key.endswith("krw") else 1e-6)
        if result["credited_kwh"] > 1e-7:
            close(published["break_even_krw_per_kwh"], result["additional_operating_krw"]/result["credited_kwh"], "break-even")
        else:
            require(published["break_even_krw_per_kwh"] is None, "zero-service break-even undefined")
        for price, values in by_price.items():
            close(math.fsum(values), published["delta_purchased_kwh_by_price"][price], "price-bucket energy")
        for device in ("ess", "tes"):
            for port in ("charge", "discharge"):
                close(result[device+"_"+port], published["full_horizon_energy"][device][port], "horizon energy")
            close(published["terminal_soc"][device], storage["terminal_soc"], "published terminal SOC")
            close(published["service_event_start_soc"][device], float(rows[j][device+"_soc_start"]), "event start SOC")
            close(published["baseline_event_start_soc"][device], float(frozen[j][device+"_soc_start"]), "baseline event SOC")
        cert = published["certificate"]
        close(cert["minimum_service_mw"], .5 if name == "forced_0p5" else 0., "contract minimum")
        close(cert["maximum_service_mw"], 0. if name == "zero_service_control" else .5, "contract maximum")
        for field, expected in (("accepted_mw", q), ("credited_kwh", result["credited_kwh"]), ("revenue_krw", result["reward_krw"]), ("event_hours", 1.), ("reward_krw_per_kwh", reward_rate), ("meter_peak_mw", result["meter_peak_mw"]), ("billed_peak_mw", result["billable_peak_mw"]), ("floor_mw", cfg["effective_external_billing_floor_mw"]), ("demand_charge_krw", result["demand_charge_krw"]), ("incremental_demand_charge_krw", result["demand_charge_krw"]-floor_charge), ("minimum_actual_delivery_mw", min(actual))):
            close(cert[field], expected, "certificate "+field, MONEY_TOL if field.endswith("krw") else TOL)
        constant = result["no_storage_energy_krw"]+floor_charge
        close(result["net_cost_after_reward_krw"], constant+cert["net_objective_excluding_constants_krw"], "combined primal objective", .02)
        lower = constant+cert["global_lower_bound_excluding_constants_krw"]
        close(published["combined_global_lower_bound_krw"], lower, "combined lower bound", .02)
        gap = cert["net_objective_excluding_constants_krw"]-cert["global_lower_bound_excluding_constants_krw"]
        close(abs(gap), cert["absolute_gap_krw"], "global gap", 1e-6)
        require(abs(gap) <= cert["absolute_gap_tolerance_krw"] <= .02, "certified global gap tolerance")
        require(cert["maximum_constraint_violation"] <= 1e-8 and cert["fixed_binary_count"] == 2876, "certificate physical witness")
        close(result["net_cost_after_reward_krw"], lower, "full-cost certified gap", .02)
        result["certificate_gap_krw"] = gap
        replay = read(folder/"solver_physical_replay.json")
        require(replay["optimal"] and replay["feasible"] and all(replay["checks"].values()), "kernel physical replay")
        close(replay["metrics"]["total_cost_krw"], result["purchase_krw"]+result["wear_krw"], "physical objective excludes demand/reward", MONEY_TOL)
        close(replay["solver"]["objective_constant_krw"], result["no_storage_energy_krw"], "objective energy constant", MONEY_TOL)
        grid = published["grid"]
        require(grid["intervals"] == 1438 and grid["unresolved_intervals"] == grid["violation_intervals"] == 0, "AC summary counts")
        for field in ("min_voltage_pu", "max_line_loading_percent", "max_head_s_mva"):
            close(result[field], grid[field], "recorded AC "+field)
        require(published["physical_audit"]["passed"] and all(published["physical_audit"]["checks"].values()), "published physical audit")
        for key, value in comparison[name].items():
            if key == "case" or value == "":
                continue
            close(float(value), published[key], "comparison table "+key, MONEY_TOL)
        results[name] = result
    close(results["zero_service_control"]["operating_cost_krw"], old["operating_cost_krw"], "zero-service objective", .02)
    voluntary = results["voluntary_30"]["net_cost_after_reward_krw"]
    forced_paid = results["forced_0p5"]["operating_cost_krw"]-cfg["voluntary_reward_krw_per_kwh"]*cfg["request_mw"]*1000
    require(voluntary <= min(old["operating_cost_krw"], forced_paid)+.02, "voluntary dominates refusal and paid full-service")
    require(summary["all_passed"], "summary success")
    report = dict(all_passed=True, checked_input_hashes=len(hashes), checked_output_hashes=len(manifest),
                  verifier_sha256=sha(Path(__file__)), baseline=old, cases=results,
                  ac_verification_scope="Recorded AC values and aggregate summaries checked; no independent power-flow rerun.",
                  optimality_verification_scope="Archived combined global bound and feasible objective reconciled; no independent optimization rerun.",
                  accounting_scope="Five-day energy and wear plus one monthly demand charge; reward only on firm accepted kWh.",
                  attribution_note="Zero-service control may change ESS/TES attribution at equal cost: device contributions are not unique causal requirements.")
    (out/"independent_recheck.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"all_passed": True, "cases": {name: {key: result[key] for key in ("accepted_mw", "additional_operating_krw", "reward_krw", "net_gain_vs_baseline_krw", "certificate_gap_krw")} for name, result in results.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    verify(parser.parse_args().out.resolve())
