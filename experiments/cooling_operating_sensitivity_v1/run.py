"""Cooling operating-input sensitivity with fixed IT and storage equipment.

This experiment does not change the baseline, run an optimizer, or claim grid
feasibility. CSV files are analysis intermediates; the reader-facing report is
generated separately. No empirical fitting or TUD coefficient transfer occurs.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

from aidc.common.io import read, dump as _json_dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.facility.cooling_literature import derive_parameters, validate_literature_plant
from aidc.facility.pcc_cooling_tes import simulate, aggregate, summarize
from aidc.facility.tes_flexibility import pcc_from_thermal, marginal_pcc_coefficients
from aidc.facility.tes_operating import energy_step, target_charge_request, validate_tes


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_OUT = ROOT / "outputs/cooling_operating_sensitivity_v1"
ALLOWED_PATHS = {
    "plant.cop",
    *{f"plant.literature.{c}.{p}" for c in ("chw_pump", "condenser_pump")
      for p in ("delta_t_k", "head_m", "hydraulic_efficiency", "motor_efficiency")},
}
TOL = 1e-8


def dump(path, value):
    """Normalize NumPy scalars, without allowing NaN or changing source helper."""
    def native(x):
        if isinstance(x, dict):
            return {k: native(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [native(v) for v in x]
        return x.item() if isinstance(x, np.generic) else x
    _json_dump(path, native(value))


def flatten(mapping, prefix=""):
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from flatten(value, path)
        else:
            yield path, value


def make_case(base, case):
    """Apply only declared cooling operating inputs; regenerate cached factors."""
    cfg = copy.deepcopy(base)
    changes = []
    for path, value in flatten(case.get("overrides", {})):
        if path not in ALLOWED_PATHS:
            raise ValueError(f"Outside this fixed-equipment sensitivity: {path}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Finite numeric override required: {path}")
        target = cfg
        parts = path.split(".")
        for key in parts[:-1]:
            target = target[key]
        old = target[parts[-1]]
        target[parts[-1]] = float(value)
        changes.append({"parameter": path, "base_value": old, "case_value": value})
    derived = derive_parameters(cfg["plant"])
    cfg["plant"].update(fan_variable_mw=derived["fan_reference_mw"],
                        water_pump_mw_per_mw_heat=derived["water_pump_mw_per_mw_heat"],
                        condenser_pump_mw_per_mw_heat=derived["condenser_pump_mw_per_mw_heat"])
    validate_literature_plant(cfg["plant"])
    if not math.isfinite(cfg["plant"]["cop"]) or cfg["plant"]["cop"] <= 0:
        raise ValueError("COP must be finite and positive")
    cfg["sensitivity_case"] = copy.deepcopy(case)
    cfg["sensitivity_changes"] = changes
    return cfg, derived, changes


def five_minute(frame, cfg):
    five = aggregate(frame, cfg)
    n = cfg["report_step_s"] // cfg["internal_step_s"]
    groups = np.arange(len(frame)) // n
    five["time_h"] = np.arange(len(five)) * cfg["report_step_s"] / 3600
    five["chiller_max_mw_th"] = frame.groupby(groups).chiller_mw_th.max()
    five["chiller_min_mw_th"] = frame.groupby(groups).chiller_mw_th.min()
    # Independent aggregation rather than accepting only the common helper.
    for column in ("pcc_mw", "it_mw", "cooling_mw", "chiller_mw_th"):
        np.testing.assert_allclose(five[column], frame[column].to_numpy().reshape(-1, n).mean(axis=1),
                                   rtol=0, atol=1e-10)
    return five


def instantaneous_diagnostics(five, cfg, tes):
    """Power-only diagnostics; no SOC, duration, grid cap or recharge promise."""
    tes = validate_tes(tes)
    k, cop = tes["pump_mw_per_mw_th"], cfg["plant"]["cop"]
    cap = cfg["plant"]["chiller_capacity_mw_th"]
    qmax, qmin = five.chiller_max_mw_th.to_numpy(), five.chiller_min_mw_th.to_numpy()
    charge = np.minimum(tes["charge_limit_mw_th"], np.maximum(0., (cap-qmax)/(1+k)))
    discharge = np.minimum(tes["discharge_limit_mw_th"], np.maximum(0., qmin/(1-k)))
    rows, coefficients = [], marginal_pcc_coefficients(cfg, cop, k)
    max_reconstruction = max_finite_difference = 0.
    for j, base in enumerate(five.to_dict("records")):
        p0 = pcc_from_thermal(base, 0., 0., cfg, cop, k)["pcc_mw"]
        pc = pcc_from_thermal(base, float(charge[j]), 0., cfg, cop, k)["pcc_mw"]
        pd_ = pcc_from_thermal(base, 0., float(discharge[j]), cfg, cop, k)["pcc_mw"]
        max_reconstruction = max(max_reconstruction, abs(p0-base["pcc_mw"]))
        max_finite_difference = max(max_finite_difference,
            abs((pc-p0)-coefficients["increase_mwe_per_mwth"]*charge[j]),
            abs((p0-pd_)-coefficients["reduction_mwe_per_mwth"]*discharge[j]))
        rows.append({"time_h": base["time_h"], "chiller_min_mw_th": qmin[j],
                     "chiller_max_mw_th": qmax[j], "charge_headroom_mw_th": charge[j],
                     "discharge_available_mw_th": discharge[j],
                     "pcc_charge_increase_mw": pc-p0, "pcc_discharge_reduction_mw": p0-pd_,
                     "can_hold_rated_charge_5min": bool(charge[j] >= tes["charge_limit_mw_th"]-TOL),
                     "can_hold_rated_discharge_5min": bool(discharge[j] >= tes["discharge_limit_mw_th"]-TOL)})
    frame = pd.DataFrame(rows)
    return frame, {
        "scope": "Instantaneous power screen at held five-minute commands; excludes SOC, duration, recovery and grid constraints.",
        "marginal_coefficients": coefficients,
        "rated_discharge_mw_th": tes["discharge_limit_mw_th"],
        "rated_discharge_pcc_relief_mw": coefficients["reduction_mwe_per_mwth"]*tes["discharge_limit_mw_th"],
        "rated_charge_pcc_increase_mw": coefficients["increase_mwe_per_mwth"]*tes["charge_limit_mw_th"],
        "minimum_charge_headroom_mw_th": float(charge.min()),
        "mean_charge_headroom_mw_th": float(charge.mean()),
        "rated_charge_available_intervals": int(frame.can_hold_rated_charge_5min.sum()),
        "rated_discharge_available_intervals": int(frame.can_hold_rated_discharge_5min.sum()),
        "minimum_discharge_available_mw_th": float(discharge.min()),
        "baseline_pcc_reconstruction_error_mw": max_reconstruction,
        "finite_difference_error_mw": max_finite_difference,
    }


def conservative_episode(five, cfg, tes, *, start_index, duration_h=1., initial_soc=.5):
    """Rated discharge followed by paid recovery, with 10-second held-port bounds.

    The start index is fixed across all cases by the base-case PCC peak. The
    idle-storage counterfactual has the same initial/final energy and horizon.
    This is a facility-only episode, not an optimized or grid-feasible schedule.
    """
    tes = validate_tes(tes)
    if tes["hourly_retention_fraction"] != 1:
        raise ValueError("Independent cycle audit requires capacity-based standby loss only")
    dt = cfg["report_step_s"]/3600
    steps = int(round(duration_h/dt))
    if steps < 1 or abs(steps*dt-duration_h) > 1e-10:
        raise ValueError("Discharge duration must contain full dispatch intervals")
    if not isinstance(start_index, int) or not 0 <= start_index < len(five):
        raise ValueError("Episode start outside trace")
    capacity = cfg["plant"]["chiller_capacity_mw_th"]
    k, cop = tes["pump_mw_per_mw_th"], cfg["plant"]["cop"]
    e0 = initial_soc*tes["energy_capacity_mwh_th"]
    low = tes["min_soc"]*tes["energy_capacity_mwh_th"]
    high = tes["max_soc"]*tes["energy_capacity_mwh_th"]
    if not low <= e0 <= high:
        raise ValueError("Episode initial SOC outside storage bounds")
    loss = tes["capacity_loss_fraction_per_hour"]*tes["energy_capacity_mwh_th"]
    energy, records, status = e0, [], "trace_exhausted"
    for offset, index in enumerate(range(start_index, len(five))):
        phase = "discharge" if offset < steps else "recovery"
        if phase == "recovery" and abs(energy-e0) < 1e-9:
            status = "complete"
            break
        base = five.iloc[index].to_dict()
        request = tes["discharge_limit_mw_th"] if phase == "discharge" else target_charge_request(energy, e0, dt, tes)
        guard = base["chiller_min_mw_th"] if request >= 0 else base["chiller_max_mw_th"]
        if guard < -TOL or guard > capacity+TOL:
            status = "baseline_thermal_infeasible"
            break
        st = energy_step(energy, request, dt, min(capacity, max(0., guard)), capacity, tes)
        power = pcc_from_thermal(base, st["charge_mw_th"], st["discharge_mw_th"], cfg, cop, k)
        records.append(dict(st, source_index=index, elapsed_h=offset*dt, time_h=base["time_h"],
                            phase=phase, pcc_mw=power["pcc_mw"],
                            chiller_mean_mw_th=power["chiller_mw_th"],
                            chiller_held_min_mw_th=base["chiller_min_mw_th"]+st["pump_mw"]+st["charge_mw_th"]-st["discharge_mw_th"],
                            chiller_held_max_mw_th=base["chiller_max_mw_th"]+st["pump_mw"]+st["charge_mw_th"]-st["discharge_mw_th"]))
        energy = st["energy_end_mwh_th"]
        if st["state_violation"] or st["physical_energy_violation"]:
            status = "storage_infeasible"
            break
        if phase == "recovery" and abs(energy-e0) < 1e-9:
            status = "complete"
            break
    if not records:
        return pd.DataFrame(), {"status": status, "facility_feasible": False,
            "start_index": start_index, "requested_duration_h": duration_h,
            "scope": "Facility-only episode; no grid, tariff or optimization claim."}
    baseline_energy = e0
    for j, row in enumerate(records):
        base = five.iloc[row["source_index"]].to_dict()
        target = e0 if j == len(records)-1 else low
        req = target_charge_request(baseline_energy, target, dt, tes)
        st = energy_step(baseline_energy, req, dt, min(capacity, max(0., base["chiller_max_mw_th"])), capacity, tes)
        baseline_energy = st["energy_end_mwh_th"]
        power = pcc_from_thermal(base, st["charge_mw_th"], st["discharge_mw_th"], cfg, cop, k)
        row.update({"baseline_"+key: value for key, value in st.items()})
        row.update(baseline_pcc_mw=power["pcc_mw"], delta_pcc_mw=row["pcc_mw"]-power["pcc_mw"],
                   baseline_chiller_held_min_mw_th=base["chiller_min_mw_th"]+st["pump_mw"]+st["charge_mw_th"]-st["discharge_mw_th"],
                   baseline_chiller_held_max_mw_th=base["chiller_max_mw_th"]+st["pump_mw"]+st["charge_mw_th"]-st["discharge_mw_th"])
    frame = pd.DataFrame(records)
    residual, continuity, port_residual = [], [], []
    for prefix in ("", "baseline_"):
        for j, row in enumerate(records):
            qc, qd = row[prefix+"charge_mw_th"], row[prefix+"discharge_mw_th"]
            residual.append(abs(row[prefix+"energy_end_mwh_th"]-row[prefix+"energy_start_mwh_th"]-
                                dt*(tes["charge_efficiency"]*qc-qd/tes["discharge_efficiency"]-loss)))
            if j:
                continuity.append(abs(row[prefix+"energy_start_mwh_th"]-records[j-1][prefix+"energy_end_mwh_th"]))
            base = five.iloc[row["source_index"]]
            q = base.chiller_mw_th+k*(qc+qd)+qc-qd
            pch = q/cop
            pcond = cfg["plant"]["condenser_pump_mw_per_mw_heat"]*(q+pch)
            tower = cfg["plant"]["tower_fan_mw_per_mw_heat"]*(q+pch+pcond)
            pcalc = (base.it_mw/cfg["electrical"]["ups_efficiency"]+cfg["electrical"]["auxiliary_mw"]+
                     base.fan_mw+base.water_pump_mw+k*(qc+qd)+pch+pcond+tower)/cfg["electrical"]["transformer_efficiency"]
            port_residual.append(abs(pcalc-row[prefix+"pcc_mw"]))
    dr, rr = frame[frame.phase == "discharge"], frame[frame.phase == "recovery"]
    shortfall = float((tes["discharge_limit_mw_th"]-dr.discharge_mw_th).clip(lower=0).sum()*dt)
    shortfall += max(0, steps-len(dr))*tes["discharge_limit_mw_th"]*dt
    checks = {
        "cycle_completed": status == "complete",
        "both_terminal_states_restored": abs(energy-e0)<TOL and abs(baseline_energy-e0)<TOL,
        "full_requested_discharge": shortfall < TOL,
        "energy_balance": max(residual) < TOL,
        "state_continuity": max(continuity, default=0.) < TOL,
        "pcc_reconstruction": max(port_residual) < TOL,
        "soc_and_power_limits": all(
            low-TOL <= row[p+"energy_end_mwh_th"] <= high+TOL and
            -TOL <= row[p+"charge_mw_th"] <= tes["charge_limit_mw_th"]+TOL and
            -TOL <= row[p+"discharge_mw_th"] <= tes["discharge_limit_mw_th"]+TOL and
            row[p+"charge_mw_th"]*row[p+"discharge_mw_th"] < 1e-12
            for row in records for p in ("", "baseline_")),
        "held_port_thermal_bounds_10s": all(
            row[p+"chiller_held_min_mw_th"] >= -TOL and
            row[p+"chiller_held_max_mw_th"] <= capacity+TOL
            for row in records for p in ("", "baseline_")),
    }
    return frame, {
        "status": status, "facility_feasible": all(checks.values()), "checks": checks,
        "scope": "Fixed-start rated TES discharge then recovery; facility/SOC test only, no grid, cost or optimality claim.",
        "start_index": start_index, "start_h": float(five.iloc[start_index].time_h),
        "requested_duration_h": duration_h, "actual_episode_duration_h": len(frame)*dt,
        "recovery_duration_h": len(rr)*dt, "initial_energy_mwh_th": e0,
        "final_energy_mwh_th": energy, "baseline_final_energy_mwh_th": baseline_energy,
        "discharge_shortfall_mwh_th": shortfall,
        "discharge_energy_mwh_th": float(dr.discharge_mw_th.sum()*dt),
        "recovery_charge_mwh_th": float(rr.charge_mw_th.sum()*dt),
        "mean_discharge_pcc_relief_mw": float(-dr.delta_pcc_mw.mean()) if len(dr) else None,
        "maximum_recovery_pcc_increase_mw": float(rr.delta_pcc_mw.max()) if len(rr) else None,
        "net_extra_electricity_mwh": float(frame.delta_pcc_mw.sum()*dt),
        "energy_balance_residual_mwh_th": max(residual),
        "pcc_reconstruction_residual_mw": max(port_residual),
    }


def source_files(study, base):
    paths = {ROOT/base["it_input"], ROOT/study["base_config"], Path(__file__),
             ROOT/study.get("storage_config", "configs/ess_tes_pcc_scheduling_v3_eta90.json"),
             ROOT/study.get("tes_config", "configs/pcc_tes_operating_candidate_v1.json")}
    for folder in (ROOT/"configs", ROOT/"src", ROOT/"outputs/cooling_literature_v1",
                   ROOT/"outputs/tud_pump_assumption_audit_v1"):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths.update(Path(p) if Path(p).is_absolute() else ROOT/p for p in study.get("source_files", []))
    paths.update(Path(r["path"]) for r in study.get("references", []) if r.get("path"))
    prior_tud = study.get("tud_follow_up", {}).get("prior_audit")
    if prior_tud:
        paths.add(ROOT/prior_tud)
    return sorted(paths)


def run(config_path=DEFAULT_CONFIG):
    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    study = read(config_path)
    base = read(ROOT/study["base_config"])
    out = (ROOT/study.get("output_dir", str(DEFAULT_OUT))).resolve()
    if out != DEFAULT_OUT.resolve():
        raise ValueError("This version writes only its own declared output directory")
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError("Completed sensitivity study exists; use a new version rather than overwriting")
    before = {str(p): sha(p) for p in source_files(study, base)}
    signature = {"config_sha256": sha(config_path), "protected_inputs": before}
    dump(out/"input_manifest.json", signature)
    dump(out/"study_config_snapshot.json", study)
    cases = study["cases"]
    ids = [case["id"] for case in cases]
    baseline_id = study.get("baseline_case_id", "baseline")
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in ids):
        raise ValueError("Case IDs must be unique safe identifiers")
    baseline_case = next(c for c in cases if c["id"] == baseline_id)
    if baseline_case.get("overrides"):
        raise ValueError("Baseline case must not alter inputs")
    storage = read(ROOT/study.get("storage_config", "configs/ess_tes_pcc_scheduling_v3_eta90.json"))
    tes = read(ROOT/study.get("tes_config", "configs/pcc_tes_operating_candidate_v1.json"))["tes"]
    assert storage["ess"]["energy_capacity_mwh"] == 4 and storage["ess"]["discharge_limit_mw"] == 1
    assert tes["energy_capacity_mwh_th"] == 10 and tes["discharge_limit_mw_th"] == 3
    with np.load(ROOT/base["it_input"]) as bundle:
        raw = bundle["it_power_mw"][base["it_seed_index"]].copy()
    if raw.ndim != 1 or len(raw) != study.get("expected_intervals", 1438)*base["report_step_s"]:
        raise ValueError("Input is not the complete fixed five-day 1-second trace")
    it = raw.reshape(-1, base["internal_step_s"]).mean(axis=1)
    frozen = pd.read_csv(ROOT/"outputs/cooling_literature_v1/baseline_5min.csv")
    start_index = int(np.argmax(frozen.pcc_mw.to_numpy()))
    output_cases, rows = {}, []
    for case in sorted(cases, key=lambda c: c["id"] != baseline_id):
        case_start = time.perf_counter()
        ident = case["id"]
        cfg, derived, changes = make_case(base, case)
        frame = simulate(it, cfg, False)
        five = five_minute(frame, cfg)
        np.testing.assert_array_equal(frame.it_mw.to_numpy(), it)
        np.testing.assert_allclose(five.time_h, np.arange(len(five))/12, rtol=0, atol=1e-10)
        np.testing.assert_allclose(five.it_mw, frozen.it_mw, rtol=0, atol=1e-10)
        if ident == baseline_id:
            np.testing.assert_allclose(five[frozen.columns].to_numpy(), frozen.to_numpy(), rtol=0, atol=1e-10)
            old_columns = read(ROOT/"outputs/cooling_literature_v1/baseline_columns.json")
            with np.load(ROOT/"outputs/cooling_literature_v1/baseline_10s.npz") as data:
                np.testing.assert_allclose(frame[old_columns].to_numpy(), data["data"], rtol=0, atol=1e-10)
        summary = summarize(frame, cfg, False)
        summary.update(cooling_mean_mw=float(frame.cooling_mw.mean()),
                       cooling_5min_peak_mw=float(five.cooling_mw.max()),
                       chiller_peak_10s_mw_th=float(frame.chiller_mw_th.max()),
                       peak_time_h=float(five.iloc[int(np.argmax(five.pcc_mw))].time_h),
                       max_fan_flow_fraction=float(frame.coil_mw_th.max()/cfg["plant"]["design_cooling_mw_th"]))
        diagnostics_frame, diagnostics = instantaneous_diagnostics(five, cfg, tes)
        checks = {
            "it_and_time_unchanged": True,
            "finite_results": bool(np.isfinite(frame.to_numpy()).all()),
            "heat_electric_balances": max(summary["max_abs_balances"].values()) < TOL,
            "pcc_zero_port_reconstruction": diagnostics["baseline_pcc_reconstruction_error_mw"] < TOL,
            "tes_finite_difference": diagnostics["finite_difference_error_mw"] < TOL,
        }
        if ident == baseline_id:
            checks["baseline_reproduced"] = True
        physical = {
            "facility_declared_constraints": summary["feasible_within_declared_checks"],
            "no_thermal_shortfall": summary["thermal_control_shortfall_mwh_th"] < 1e-6,
            "fan_within_reference_flow": summary["max_fan_flow_fraction"] <= 1+TOL,
        }
        if not all(checks.values()):
            raise RuntimeError(f"Numerical/consistency audit failed for {ident}: {checks}")
        target = out/ident
        target.mkdir(parents=True, exist_ok=True)
        five.to_csv(target/"baseline_5min.csv", index=False, encoding="utf-8-sig")
        diagnostics_frame.to_csv(target/"tes_power_screen_5min.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(target/"baseline_10s.npz", data=frame.to_numpy())
        dump(target/"columns.json", list(frame.columns))
        dump(target/"model_config_snapshot.json", cfg)
        synchronized_storage = copy.deepcopy(storage)
        synchronized_storage["cop"] = cfg["plant"]["cop"]
        dump(target/"storage_config_snapshot.json", synchronized_storage)
        dump(target/"tes_config_snapshot.json", tes)
        episode, episode_summary = pd.DataFrame(), {"status": "not_run_invalid_baseline", "facility_feasible": False}
        if all(physical.values()):
            ec = study.get("episode", {})
            episode, episode_summary = conservative_episode(five, cfg, tes, start_index=start_index,
                duration_h=ec.get("duration_h", 1.), initial_soc=ec.get("initial_soc", .5))
            episode.to_csv(target/"tes_episode_5min.csv", index=False, encoding="utf-8-sig")
        result = {"id": ident, "label": case.get("label", ident), "metadata": case,
                  "changes": changes, "derived": derived, "facility": summary,
                  "diagnostics": diagnostics, "episode": episode_summary,
                  "checks": checks, "physical_checks": physical,
                  "baseline_usable": all(physical.values()),
                  "audit_passed": all(checks.values()),
                  "runtime_s": time.perf_counter()-case_start}
        dump(target/"summary.json", result)
        output_cases[ident] = result
        rows.append({"case": ident, "label": result["label"], "cop": cfg["plant"]["cop"],
                     "chw_delta_t_k": cfg["plant"]["literature"]["chw_pump"]["delta_t_k"],
                     "cw_delta_t_k": cfg["plant"]["literature"]["condenser_pump"]["delta_t_k"],
                     "pcc_mean_mw": summary["pcc_mean_mw"], "pcc_peak_mw": summary["pcc_5min_peak_mw"],
                     "cooling_mean_mw": summary["cooling_mean_mw"], "cooling_peak_mw": summary["cooling_5min_peak_mw"],
                     "chiller_peak_10s_mw_th": summary["chiller_peak_10s_mw_th"],
                     "rated_tes_pcc_relief_mw": diagnostics["rated_discharge_pcc_relief_mw"],
                     "minimum_tes_charge_headroom_mw_th": diagnostics["minimum_charge_headroom_mw_th"],
                     "rated_charge_intervals": diagnostics["rated_charge_available_intervals"],
                     "baseline_usable": result["baseline_usable"],
                     "episode_facility_feasible": episode_summary["facility_feasible"],
                     "episode_recovery_h": episode_summary.get("recovery_duration_h"),
                     "episode_extra_electricity_mwh": episode_summary.get("net_extra_electricity_mwh")})
        print(f"{ident}: PCC mean {summary['pcc_mean_mw']:.4f}, peak {summary['pcc_5min_peak_mw']:.4f} MW; physical={result['baseline_usable']}", flush=True)
    unchanged = all(Path(p).exists() and sha(Path(p)) == digest for p, digest in before.items())
    table = pd.DataFrame(rows)
    base_row = table[table.case == baseline_id].iloc[0]
    for field in ("pcc_mean_mw", "pcc_peak_mw", "cooling_mean_mw", "rated_tes_pcc_relief_mw"):
        table["delta_"+field] = table[field]-base_row[field]
    table.to_csv(out/"summary_table.csv", index=False, encoding="utf-8-sig")
    result = {"version": study["version"], "baseline_case_id": baseline_id,
        "intervals": len(frozen), "duration_h": len(frozen)/12, "fixed_episode_start_index": start_index,
        "cases": output_cases, "protected_files_unchanged": unchanged,
        "protected_file_count": len(before), "passed": unchanged and all(c["audit_passed"] for c in output_cases.values()),
        "runtime_s": time.perf_counter()-started,
        "environment": {"executable": sys.executable, "versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas")}},
        "scope": "Fixed IT/storage/clock. Cooling operating-input sensitivity, no TUD fit, no grid or optimized schedule. Invalid physical cases retained and flagged, not repaired."}
    dump(out/"summary.json", result)
    manifest = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file() and p.name != "output_manifest.json"}
    dump(out/"output_manifest.json", manifest)
    if not result["passed"]:
        raise RuntimeError("Protected-file or numerical audit failed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run(parser.parse_args().config)
