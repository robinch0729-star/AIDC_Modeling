"""Revalidate literature-based cooling with unchanged network/storage ratings.

The new facility baseline is an input, never back-scaled to reproduce a previous
grid result. ESS-only uses fixed facility Q; joint operation uses the existing
conservative upper-Q import envelope. Feasible schedules require independent
energy/port reconstruction and all-interval pandapower AC replay.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from aidc.common.experiment_runner import load_experiment_module
from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT, dataset_root
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.interface.storage_pq import (
    facility_tangent, instantaneous_bounds, pcc_from_ports,
)

OUT = ROOT / "outputs" / "cooling_literature_v1" / "grid"
BASELINE = ROOT / "outputs" / "cooling_literature_v1" / "baseline_5min.csv"
MODEL = ROOT / "configs" / "pcc_cooling_literature_v1.json"
FIELDS = ("it_mw", "fan_mw", "water_pump_mw", "chiller_mw_th")


def fast_helpers():
    """Reuse the audited frozen-network solver without adding sys.path entries."""
    path = ROOT / "experiments/tud_pump_sensitivity_v1/grid_compare.py"
    spec = importlib.util.spec_from_file_location("_cooling_fixed_pq_helpers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fixed_q_bounds(bounds, ess, pf):
    """TES absent: Q stays fixed although the battery changes PCC active power."""
    result = copy.deepcopy(bounds)
    tangent = facility_tangent(pf)
    for row in result:
        p = row["no_storage_pcc_mw"]
        row.update(q_min_mvar=p*tangent, q_max_mvar=p*tangent,
                   facility_p_min_mw=p, facility_p_max_mw=p,
                   p_min_mw=max(0., p-ess["discharge_limit_mw"]),
                   p_max_mw=p+ess["charge_limit_mw"],
                   tes_max_charge_mw_th=0., tes_max_discharge_mw_th=0.)
    return result


def independent_audit(base, frame, caps, solution, tc, model, storage, bounds, pf, strategy):
    """Recompute equations, disabled-device states, ratings and closure independently."""
    schedule = solution["schedule"]
    ec, plant, elec = storage["ess"], model["plant"], model["electrical"]
    dt = storage["step_s"]/3600
    use_tes = strategy == "joint"
    qc, qd, pc, pd_ = [np.asarray(schedule[k], float) for k in (
        "tes_charge_mw_th", "tes_discharge_mw_th", "ess_charge_mw", "ess_discharge_mw")]
    pump = tc["pump_mw_per_mw_th"]*(qc+qd)
    base_heat = np.array([r["chiller_mw_th"] for r in base])
    heat = base_heat + pump + qc - qd
    chiller = heat/storage["cop"]
    condenser = plant["condenser_pump_mw_per_mw_heat"]*(heat+chiller)
    tower = plant["tower_fan_mw_per_mw_heat"]*(heat+chiller+condenser)
    cooling = np.array([r["fan_mw"]+r["water_pump_mw"] for r in base])+pump+chiller+condenser+tower
    facility = (np.array([r["it_mw"] for r in base])/elec["ups_efficiency"]+
                elec["auxiliary_mw"]+cooling)/elec["transformer_efficiency"]
    pcc, q = pcc_from_ports(facility, pc, pd_, pf)
    if ec["hourly_retention_fraction"] != 1 or tc["hourly_retention_fraction"] != 1:
        raise ValueError("Independent replay requires frozen retention=1 storage")
    ee0 = storage["initial_soc"]*ec["energy_capacity_mwh"]
    te0 = storage["initial_soc"]*tc["energy_capacity_mwh_th"] if use_tes else 0.
    loss = tc["capacity_loss_fraction_per_hour"]*tc["energy_capacity_mwh_th"] if use_tes else 0.
    ee = np.r_[ee0, ee0+np.cumsum(dt*(ec["charge_efficiency"]*pc-pd_/ec["discharge_efficiency"]))]
    te = np.r_[te0, te0+np.cumsum(dt*(tc["charge_efficiency"]*qc-qd/tc["discharge_efficiency"]-loss))]
    errors = {
        "pcc_reconstruction_mw": float(np.max(abs(pcc-schedule["pcc_mw"]))),
        "ess_state_reconstruction_mwh": float(np.max(abs(ee-schedule["ess_energy_mwh"]))),
        "tes_state_reconstruction_mwh_th": float(np.max(abs(te-schedule["tes_energy_mwh_th"]))),
        "cap_violation_mw": float(np.maximum(pcc-caps, 0).max()),
        "ess_terminal_error_mwh": float(abs(ee[-1]-ee0)),
        "tes_terminal_error_mwh_th": float(abs(te[-1]-te0)),
    }
    tol = 1e-7
    checks = {k: v <= tol for k, v in errors.items()}
    checks.update(
        nonnegative_ports=bool(min(x.min() for x in (qc, qd, pc, pd_)) >= -tol),
        exclusive_ports=bool(np.max(pc*pd_) <= 1e-10 and np.max(qc*qd) <= 1e-10),
        ess_power=bool(pc.max() <= ec["charge_limit_mw"]+tol and pd_.max() <= ec["discharge_limit_mw"]+tol),
        tes_power=bool(qc.max() <= (tc["charge_limit_mw_th"] if use_tes else 0)+tol and
                       qd.max() <= (tc["discharge_limit_mw_th"] if use_tes else 0)+tol),
        ess_soc=bool(ee.min() >= ec["min_soc"]*ec["energy_capacity_mwh"]-tol and
                      ee.max() <= ec["max_soc"]*ec["energy_capacity_mwh"]+tol),
        tes_soc=bool(te.min() >= (tc["min_soc"]*tc["energy_capacity_mwh_th"] if use_tes else 0)-tol and
                      te.max() <= (tc["max_soc"]*tc["energy_capacity_mwh_th"] if use_tes else 0)+tol),
        chiller_capacity_5min=bool(heat.min() >= -tol and heat.max() <= plant["chiller_capacity_mw_th"]+tol),
        q_inside_envelope=bool(np.all(q >= np.array([r["q_min_mvar"] for r in bounds])-tol) and
                               np.all(q <= np.array([r["q_max_mvar"] for r in bounds])+tol)),
    )
    if "chiller_max_mw_th" in frame:
        max_heat = frame.chiller_max_mw_th.to_numpy(float)+pump+qc-qd
        checks["chiller_capacity_held_commands_10sec"] = bool(max_heat.max() <= plant["chiller_capacity_mw_th"]+tol)
        errors["10sec_chiller_exceedance_mw_th"] = float(max(0., max_heat.max()-plant["chiller_capacity_mw_th"]))
    if "chiller_min_mw_th" in frame:
        min_heat = frame.chiller_min_mw_th.to_numpy(float)+pump+qc-qd
        checks["chiller_nonnegative_held_commands_10sec"] = bool(min_heat.min() >= -tol)
        errors["10sec_chiller_negative_mw_th"] = float(max(0., -min_heat.min()))
    return {"passed": all(checks.values()), "checks": checks, "errors": errors}, pcc, q, facility


def dispatch_worker(path):
    from aidc.coordination.aidc.experiment_adapter import solve
    path = Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise ValueError("Dispatch job outside study")
    job = read(path)
    target = path.parent/"dispatch_solution.json"
    if target.exists():
        old = read(target)
        if old.get("integration", {}).get("job_sha256") != sha(path):
            raise ValueError("Stale dispatch solution")
        return
    strategy = job["strategy"]
    solution = solve(job["base_rows"], job["pcc_upper_mw"], job["tes_config"],
                     job["model_config"], job["storage_config"],
                     {"use_ess": True, "use_tes": strategy == "joint"})
    solution["integration"] = {
        "job_sha256": sha(path), "executable": sys.executable,
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "scipy")},
        "ess_q_mvar": 0.,
    }
    dump(target, solution)
    print(f"{path.parent.name}: {solution['status']}", flush=True)
    if solution["status"] not in ("optimal", "feasible_time_limit", "infeasible"):
        raise RuntimeError(f"Unresolved dispatch result: {solution['status']}")


def run_head(head):
    started = time.perf_counter()
    helper = load_experiment_module("run_ieee33_representative_conditions_v1")
    cfg, _, ref, storage, candidate, old_model, oldbase, bg, _ = helper.load_case(
        read(ROOT/"configs/ieee33_representative_conditions_v1.json"))
    model = read(MODEL)
    frame = pd.read_csv(BASELINE)
    if len(frame) != cfg["expected_intervals"] or not set(FIELDS).issubset(frame):
        raise ValueError("Invalid cooling baseline")
    base = frame[list(FIELDS)].to_dict("records")
    if not np.isfinite(frame[list(FIELDS)]).all().all() or (frame[list(FIELDS)] < 0).any().any():
        raise ValueError("Invalid facility input values")
    np.testing.assert_allclose(frame.time_h, np.arange(len(frame))/12, atol=1e-10, rtol=0)
    np.testing.assert_allclose(frame.it_mw, [r["it_mw"] for r in oldbase], atol=1e-10, rtol=0)
    if storage["cop"] != model["plant"]["cop"]:
        raise ValueError("COP mismatch between baseline and scheduling")
    alpha = bg[cfg["background_scenario"]+"_scale"].to_numpy(float)
    np.testing.assert_allclose(alpha.max()*3.715, 3.715, atol=1e-10)
    bounds = instantaneous_bounds(base, candidate["tes"], model, storage["ess"], storage["cop"], cfg["facility_lagging_pf"])
    p0 = np.array([r["no_storage_pcc_mw"] for r in bounds])
    if "pcc_mw" in frame:
        np.testing.assert_allclose(p0, frame.pcc_mw, atol=1e-8, rtol=0)
    q0 = p0*facility_tangent(cfg["facility_lagging_pf"])
    out = (OUT/f"head_{head:g}").resolve()
    if not out.is_relative_to(OUT.resolve()) or out == OUT.resolve():
        raise ValueError("Unsafe output path")
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [BASELINE, MODEL, Path(__file__), ROOT/"configs/ess_tes_pcc_scheduling_v3_eta90.json",
                    ROOT/"configs/pcc_tes_operating_candidate_v1.json", ROOT/cfg["network_reference"],
                    ROOT/cfg["background_profiles"], ROOT/"experiments/tud_pump_sensitivity_v1/grid_compare.py",
                    ROOT/"src/aidc/coordination/aidc/ess_tes_scheduler.py",
                    ROOT/"src/aidc/facility/tes_flexibility.py"]
    signature = {"head_limit_mva": head, "sources": {str(p.relative_to(ROOT)): sha(p) for p in source_paths}}
    if (out/"signature.json").exists() and read(out/"signature.json") != signature:
        raise RuntimeError("Changed inputs/code: use a new study output instead of stale resume")
    dump(out/"signature.json", signature)
    if (out/"summary.json").exists() and read(out/"summary.json")["passed"]:
        print(f"Already verified head {head:g}", flush=True)
        return read(out/"summary.json")
    dump(out/"input_snapshot.json", {"model": model, "storage": storage, "tes": candidate["tes"], "network": ref})
    shared = fast_helpers()
    trusted = helper.make_evaluator(ref, head)
    fast = shared.FixedPQNetwork(trusted)
    preflight = [shared.compare_points(fast, trusted, a, p, q)[0]
                 for a in (float(alpha.min()), float(alpha.max())) for p in (0., 25., 50.) for q in (0., 8.)]
    dump(out/"fast_solver_preflight.json", preflight)
    if not all(r["passed"] for r in preflight):
        raise RuntimeError("AC solver preflight failed")
    no_storage = []
    qa = []
    optimistic = {"ess_only": [], "joint": []}
    for k, (a, p, q, bound) in enumerate(zip(alpha, p0, q0, bounds)):
        comparison, ac = shared.compare_points(fast, trusted, a, p, q)
        qa.append(dict(interval=k, point="no_storage", **comparison))
        no_storage.append(dict(interval=k, **ac))
        for strategy, pk, qk in (
            ("ess_only", max(0., p-storage["ess"]["discharge_limit_mw"]), q),
            ("joint", bound["p_min_mw"], bound["q_min_mvar"]),
        ):
            optimistic[strategy].append(dict(interval=k, **fast(float(a), float(pk), float(qk))))
        if k % 480 == 0:
            print(f"Head {head:g}: no-storage AC {k+1}/{len(base)}", flush=True)
    dump(out/"no_storage_ac.json", no_storage)
    dump(out/"optimistic_rated_discharge_ac.json", optimistic)
    if not all(r["passed"] for r in qa):
        raise RuntimeError("No-storage all-interval solver comparison failed")
    results = {}
    for strategy in ("ess_only", "joint"):
        target = out/strategy
        target.mkdir(exist_ok=True)
        sbounds = fixed_q_bounds(bounds, storage["ess"], cfg["facility_lagging_pf"]) if strategy == "ess_only" else bounds
        boundary_path = target/"boundary_audit.json.gz"
        if boundary_path.exists():
            with gzip.open(boundary_path, "rt", encoding="utf-8") as handle:
                bundle = json.load(handle)
        else:
            def progress(done, total, row):
                if done == 1 or done % 240 == 1 or done == total:
                    print(f"Head {head:g} {strategy}: caps {done}/{total}", flush=True)
            bundle = calculate_storage_limits(fast, alpha, bg.aidc_timestamp_utc.tolist(), sbounds,
                search=cfg["search"], step_s=cfg["step_s"], numerical_margin_mw=cfg["numerical_margin_mw"],
                q_fractions=cfg["q_fractions"], progress=progress)
            with gzip.open(boundary_path, "wt", encoding="utf-8") as handle:
                json.dump(bundle, handle, ensure_ascii=False, allow_nan=False)
        caps = np.array([r["pcc_upper_mw"] for r in bundle["rows"]])
        cap_qa = []
        for k, (a, c, b) in enumerate(zip(alpha, caps, sbounds)):
            check, _ = shared.compare_points(fast, trusted, a, c, b["q_max_mvar"])
            cap_qa.append(dict(interval=k, point="cap_qmax", **check))
        dump(target/"cap_solver_comparison.json", cap_qa)
        if not all(r["passed"] for r in cap_qa):
            raise RuntimeError("All-interval cap solver comparison failed")
        limits = pd.DataFrame(sbounds)
        limits["time_h"], limits["background_scale"], limits["pcc_upper_mw"] = bg.time_h, alpha, caps
        limits.to_csv(target/"limits_5min.csv", index=False, encoding="utf-8-sig")
        job = {"base_rows": base, "pcc_upper_mw": caps.tolist(), "tes_config": candidate["tes"],
               "model_config": model, "storage_config": storage, "strategy": strategy}
        dump(target/"dispatch_job.json", job)
        python = dataset_root("nlr")/".venv/Scripts/python.exe"
        subprocess.run([str(python), "-B", str(Path(__file__).resolve()), "--dispatch-job", str(target/"dispatch_job.json")],
                       cwd=ROOT, check=True)
        solution = read(target/"dispatch_solution.json")
        optimistic_summary = helper.summarize(optimistic[strategy], head)
        entry = {"status": solution["status"], "feasible": solution["feasible"], "optimal": solution["optimal"],
                 "solver": solution["solver"], "metrics": solution["metrics"],
                 "cap_min_mw": float(caps.min()), "cap_max_mw": float(caps.max()),
                 "minimum_no_storage_headroom_mw": float((caps-p0).min()),
                 "optimistic_rated_discharge_screen": optimistic_summary,
                 "screen_scope": "Ignores SOC, duration, recharge and terminal restoration. Not a dispatch schedule.",
                 "cap_method": "fixed_facility_q" if strategy == "ess_only" else "conservative_upper_tes_facility_q",
                 "all_cap_pandapower_checks_passed": all(r["passed"] for r in cap_qa),
                 "all_pq_mesh_checks_passed": all(r["pq_mesh_passed"] for r in bundle["rows"])}
        if solution["feasible"]:
            audit, p, q, facility = independent_audit(base, frame, caps, solution, candidate["tes"], model,
                                                     storage, sbounds, cfg["facility_lagging_pf"], strategy)
            dump(target/"independent_schedule_audit.json", audit)
            if not audit["passed"]:
                raise RuntimeError(f"{head:g} {strategy}: independent physical audit failed: {audit}")
            ac = [dict(interval=k, **trusted(float(a), float(pk), float(qk)))
                  for k, (a, pk, qk) in enumerate(zip(alpha, p, q))]
            dump(target/"actual_dispatch_ac.json", ac)
            entry["grid"] = helper.summarize(ac, head)
            entry["independent_audit"] = audit
            entry["scheduler_checks"] = solution["checks"]
            trace = pd.DataFrame(solution["rows"])
            trace["facility_p_mw"], trace["pcc_q_mvar"], trace["ess_q_mvar"] = facility, q, 0.
            for key in ("min_voltage_pu", "max_line_loading_percent", "head_s_mva"):
                trace[key] = [r[key] for r in ac]
            trace.to_csv(target/"schedule_and_ac_5min.csv", index=False, encoding="utf-8-sig")
            if not all(solution["checks"].values()) or entry["grid"]["violation_intervals"] or entry["grid"]["unresolved_intervals"]:
                raise RuntimeError(f"{head:g} {strategy}: actual schedule failed AC checks")
            entry["interpretation"] = "Feasible schedule verified by all-interval actual-P/Q AC replay."
        elif optimistic_summary["violation_intervals"]:
            entry["interpretation"] = "MILP infeasible; rated-max instantaneous discharge also leaves AC violations. Output-power limitation indicated in this model."
        else:
            entry["interpretation"] = "MILP infeasible under the exported cap. Rated-power screen alone does not rule out operation; storage duration/recovery and envelope conservatism require distinction."
        dump(target/"summary.json", entry)
        results[strategy] = entry
        print(f"Head {head:g} {strategy}: {entry['status']}; optimistic residual {optimistic_summary['violation_h']:.3f} h", flush=True)
    dump(out/"no_storage_solver_comparison.json", qa)
    checks = {
        "input_files_unchanged": all(sha(ROOT/path) == digest for path, digest in signature["sources"].items()),
        "no_storage_solver_comparison": all(r["passed"] for r in qa),
        "all_strategies_resolved": all(r["status"] in ("optimal", "feasible_time_limit", "infeasible") for r in results.values()),
        "feasible_strategies_ac_verified": all(not r["feasible"] or r["grid"]["violation_intervals"] == 0 for r in results.values()),
    }
    summary = {"head_limit_mva": head, "intervals": len(base), "duration_h": len(base)/12,
        "no_storage": helper.summarize(no_storage, head), "strategies": results,
        "checks": checks, "passed": all(checks.values()), "runtime_s": time.perf_counter()-started,
        "scope": "Revised cooling only; same IT, 3.715 MW peak background, bus2, 12.66 kV reinforcement, facility PF0.98, ESSQ0 and storage ratings. Perfect foresight, energy objective; no tariff/DFL or new physical plant validation.",
        "grid_environment": {"executable": sys.executable, "versions": {
            p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandapower")}}}
    dump(out/"summary.json", summary)
    if not summary["passed"]:
        raise RuntimeError("Grid study audit failed")
    print(f"COMPLETE head {head:g}: baseline violations {summary['no_storage']['violation_h']:.3f} h", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", nargs="+", type=float, default=[40., 30., 29.5])
    parser.add_argument("--dispatch-job", type=Path)
    args = parser.parse_args()
    if args.dispatch_job:
        dispatch_worker(args.dispatch_job)
        return
    if any(x not in (40., 35., 32.5, 30., 29.5) for x in args.heads):
        raise ValueError("Only declared supply scenarios permitted")
    results = [run_head(head) for head in args.heads]
    dump(OUT/"summary.json", {"cases": results, "passed": all(r["passed"] for r in results)})


if __name__ == "__main__":
    main()
