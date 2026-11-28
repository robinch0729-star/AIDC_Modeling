"""Recalculate conditional PCC caps for the literature cooling baseline.

No scheduling, sizing, calibration or economics is performed. Fixed-facility-Q
and conservative upper-TES-Q caps are separate slices of the AC feasible set.
The finite P/Q mesh does not prove a continuous operating envelope.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
import importlib.metadata
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.interface.storage_pq import instantaneous_bounds, facility_tangent
from aidc.facility.tes_flexibility import marginal_pcc_coefficients

HERE = Path(__file__).resolve().parent
POLICIES = ("ess_fixed_q", "joint_upper_q")
FIELDS = ("it_mw", "fan_mw", "water_pump_mw", "chiller_mw_th")


def validate_config(cfg):
    if cfg["expected_intervals"] != 1438 or cfg["step_s"] != 300:
        raise ValueError("This study freezes 1438 five-minute intervals")
    if cfg["facility_lagging_pf"] != .98 or cfg["ess_reactive_power_mvar"] != 0:
        raise ValueError("This study preserves facility PF0.98 and Q=0 ESS")
    heads = cfg["head_limits_mva"]
    if not heads or len(set(heads)) != len(heads) or any(
            not math.isfinite(x) or x not in (40., 32.5, 30., 29.5) for x in heads):
        raise ValueError("Use only the declared, pre-existing supply scenarios")
    out = (ROOT / cfg["output_dir"]).resolve()
    if out != (ROOT / "outputs/cooling_pcc_limits_v1").resolve():
        raise ValueError("Unsafe or non-versioned output directory")
    if cfg["background_scenario"] != "peak_preserved":
        raise ValueError("Background must retain its original 3.715 MW peak")
    search = cfg["search"]
    if not 0 < search["tolerance_mw"] < search["coarse_step_mw"] < search["upper_mw"]:
        raise ValueError("Invalid import boundary search settings")
    if not math.isfinite(cfg["numerical_margin_mw"]) or cfg["numerical_margin_mw"] < 0:
        raise ValueError("Invalid numerical margin")
    f = cfg["q_fractions"]
    if not f or min(f) != 0 or max(f) != 1 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in f):
        raise ValueError("Q mesh must cover both endpoints")
    return out


def held_port_bounds(frame, model, storage, tes, pf=.98):
    """Thermal ports held for five minutes must respect all inner 10s loads.

    Energy/SOC are intentionally omitted: these are instantaneous outer bounds,
    not available multi-period storage offers or a claim of executable dispatch.
    """
    cols = [*FIELDS, "chiller_min_mw_th", "chiller_max_mw_th", "pcc_mw"]
    if not set(cols).issubset(frame):
        raise ValueError("Thermal inner-interval extrema are required")
    if not np.isfinite(frame[cols].to_numpy(float)).all() or (frame[cols] < -1e-10).any().any():
        raise ValueError("Invalid facility series")
    avg = frame.chiller_mw_th.to_numpy(float)
    low = frame.chiller_min_mw_th.to_numpy(float)
    high = frame.chiller_max_mw_th.to_numpy(float)
    capacity = model["plant"]["chiller_capacity_mw_th"]
    if np.any(low > avg+1e-9) or np.any(avg > high+1e-9) or high.max() > capacity+1e-9:
        raise ValueError("Invalid thermal extrema or baseline capacity violation")
    if not np.isclose(model["plant"]["cop"], storage["cop"], atol=0, rtol=0):
        raise ValueError("Facility and planning COP mismatch")
    rows = instantaneous_bounds(frame[list(FIELDS)].to_dict("records"), tes, model,
                                storage["ess"], storage["cop"], pf)
    coeff = marginal_pcc_coefficients(model, storage["cop"], tes["pump_mw_per_mw_th"])
    a, b = coeff["increase_mwe_per_mwth"], coeff["reduction_mwe_per_mwth"]
    k, tangent = tes["pump_mw_per_mw_th"], facility_tangent(pf)
    for i, row in enumerate(rows):
        p0 = row["no_storage_pcc_mw"]
        if abs(p0-float(frame.iloc[i].pcc_mw)) > 1e-8:
            raise ValueError("Facility electricity reconstruction mismatch")
        qc = min(tes["charge_limit_mw_th"], max(0., (capacity-high[i])/(1+k)))
        qd = min(tes["discharge_limit_mw_th"], max(0., low[i]/(1-k)))
        flo, fhi = p0-b*qd, p0+a*qc
        row.update(tes_max_charge_mw_th=float(qc), tes_max_discharge_mw_th=float(qd),
                   facility_p_min_mw=float(flo), facility_p_max_mw=float(fhi),
                   q_min_mvar=float(flo*tangent), q_max_mvar=float(fhi*tangent),
                   p_min_mw=float(max(0., flo-storage["ess"]["discharge_limit_mw"])),
                   p_max_mw=float(fhi+storage["ess"]["charge_limit_mw"]),
                   chiller_min_10s_mw_th=float(low[i]), chiller_max_10s_mw_th=float(high[i]))
    return rows


def fixed_q_bounds(joint, ess, pf=.98):
    result = copy.deepcopy(joint)
    tangent = facility_tangent(pf)
    for row in result:
        p = row["no_storage_pcc_mw"]
        row.update(q_min_mvar=p*tangent, q_max_mvar=p*tangent,
                   facility_p_min_mw=p, facility_p_max_mw=p,
                   p_min_mw=max(0., p-ess["discharge_limit_mw"]),
                   p_max_mw=p+ess["charge_limit_mw"],
                   tes_max_charge_mw_th=0., tes_max_discharge_mw_th=0.)
    return result


def cap_summary(rows, baseline, step_s=300):
    caps = np.array([r["pcc_upper_mw"] for r in rows], float)
    p = np.asarray(baseline, float)
    if len(p) != len(caps) or not np.isfinite(p).all() or not np.isfinite(caps).all():
        raise ValueError("Finite aligned baseline and caps required")
    gap = caps-p
    counts = Counter(x for r in rows for x in r["limiting_constraints"])
    return dict(cap_min_mw=float(caps.min()), cap_mean_mw=float(caps.mean()), cap_max_mw=float(caps.max()),
                minimum_baseline_headroom_mw=float(gap.min()),
                baseline_cap_exceedance_intervals=int(np.sum(gap < -1e-7)),
                baseline_cap_exceedance_h=float(np.sum(gap < -1e-7)*step_s/3600),
                largest_baseline_cap_exceedance_mw=float(np.maximum(-gap, 0).max()),
                q_min_mvar=min(r["q_min_mvar"] for r in rows), q_max_mvar=max(r["q_max_mvar"] for r in rows),
                upper_q_min_mvar=min(r["q_max_mvar"] for r in rows), upper_q_max_mvar=max(r["q_max_mvar"] for r in rows),
                limiting_constraints=dict(counts), all_pq_mesh_checks_passed=all(r["pq_mesh_passed"] for r in rows))


def load_helpers():
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, ROOT/path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    return (load("_cooling_caps_ac", "experiments/tud_pump_sensitivity_v1/grid_compare.py"),
            load("_cooling_caps_study", "experiments/ieee33_representative_conditions_v1/study.py"))


def load_inputs(cfg):
    base = ROOT/cfg["baseline_dir"]
    frame = pd.read_csv(base/"baseline_5min.csv")
    model, storage, tes = [read(base/name) for name in (
        "model_config_snapshot.json", "storage_config_snapshot.json", "tes_config_snapshot.json")]
    ref, bg = read(ROOT/cfg["network_reference"]), pd.read_csv(ROOT/cfg["background_profiles"])
    if len(frame) != cfg["expected_intervals"] or len(bg) != len(frame):
        raise ValueError("Input length mismatch")
    np.testing.assert_allclose(frame.time_h, np.arange(len(frame))*cfg["step_s"]/3600, rtol=0, atol=1e-10)
    np.testing.assert_allclose(frame.time_h, bg.time_h, rtol=0, atol=1e-10)
    it_profile=pd.read_csv((ROOT/model["it_input"]).parent/"it_profiles_5min.csv")
    if len(it_profile)!=len(frame):
        raise ValueError("IT chronology length mismatch")
    source_times=pd.to_datetime(it_profile.interval_start_utc,utc=True)
    bg_times=pd.to_datetime(bg.aidc_timestamp_utc,utc=True)
    if not source_times.equals(bg_times) or not np.all(np.diff(bg_times.astype("int64"))==cfg["step_s"]*10**9):
        raise ValueError("AIDC and background timestamp alignment mismatch")
    it_columns=[c for c in it_profile if c.startswith("it_power_seed_") and c.endswith("_mw")]
    np.testing.assert_allclose(frame.it_mw,it_profile[it_columns[model["it_seed_index"]]],rtol=0,atol=1e-10)
    if ref["fixed"]["facility_lagging_pf"] != cfg["facility_lagging_pf"] or ref["fixed"]["ess_q_mvar"] != 0:
        raise ValueError("Network and facility P/Q policy mismatch")
    alpha = bg[cfg["background_scenario"]+"_scale"].to_numpy(float)
    if not np.isfinite(alpha).all() or alpha.min() < 0:
        raise ValueError("Invalid background profile")
    np.testing.assert_allclose(alpha.max()*ref["fixed"]["nominal_background_p_mw"], 3.715, rtol=0, atol=1e-10)
    # The current sensitivity baseline must be the unchanged literature reference.
    original = pd.read_csv(ROOT/"outputs/cooling_literature_v1/baseline_5min.csv")
    np.testing.assert_allclose(frame[list(FIELDS)+["pcc_mw"]], original[list(FIELDS)+["pcc_mw"]], rtol=0, atol=1e-10)
    bounds = held_port_bounds(frame, model, storage, tes, cfg["facility_lagging_pf"])
    screen=pd.read_csv(base/"tes_power_screen_5min.csv")
    if len(screen)!=len(frame):
        raise ValueError("Independent TES screen length mismatch")
    np.testing.assert_allclose(screen.time_h,frame.time_h,rtol=0,atol=1e-10)
    np.testing.assert_allclose([r["tes_max_charge_mw_th"] for r in bounds],screen.charge_headroom_mw_th,rtol=0,atol=1e-10)
    np.testing.assert_allclose([r["tes_max_discharge_mw_th"] for r in bounds],screen.discharge_available_mw_th,rtol=0,atol=1e-10)
    return frame, model, storage, tes, ref, bg, alpha, bounds


def protected_files(cfg, config_path):
    base = ROOT/cfg["baseline_dir"]
    paths = [Path(__file__), config_path, base/"baseline_5min.csv", base/"model_config_snapshot.json",
             base/"storage_config_snapshot.json", base/"tes_config_snapshot.json",
             ROOT/cfg["background_profiles"], ROOT/"outputs/cooling_literature_v1/baseline_5min.csv",
             ROOT/"experiments/tud_pump_sensitivity_v1/grid_compare.py",
             ROOT/"experiments/ieee33_representative_conditions_v1/study.py"]
    paths += list((ROOT/"src/aidc").rglob("*.py")) + list((ROOT/"configs").glob("*.json"))
    paths += [p for p in base.rglob("*") if p.is_file()]
    paths += [p for p in (ROOT/cfg.get("prior_grid_results","outputs/cooling_literature_v1/grid")).rglob("*") if p.is_file()]
    model=read(base/"model_config_snapshot.json")
    paths.append((ROOT/model["it_input"]).parent/"it_profiles_5min.csv")
    return {p.resolve().relative_to(ROOT.resolve()).as_posix(): sha(p) for p in sorted(set(paths))}


def run_head(cfg, config_path, head):
    started = time.perf_counter()
    outroot = validate_config(cfg)
    if head not in cfg["head_limits_mva"]:
        raise ValueError("Undeclared head limit")
    out = outroot/f"head_{head:g}"
    protected = protected_files(cfg, config_path)
    environment=dict(executable=sys.executable,versions={p:importlib.metadata.version(p) for p in ("numpy","pandas","scipy","pandapower")})
    signature = dict(head_limit_mva=head, input_and_source_hashes=protected,environment=environment)
    if out.exists() and any(out.iterdir()):
        if not (out/"signature.json").is_file() or read(out/"signature.json") != signature:
            raise RuntimeError("Stale/unknown outputs: do not overwrite or resume")
        if (out/"summary.json").is_file():
            old = read(out/"summary.json")
            if old["passed"]:
                print(f"Already verified head {head:g}", flush=True)
                return old
    out.mkdir(parents=True, exist_ok=True)
    dump(out/"signature.json", signature)
    dump(out/"config_snapshot.json", cfg)
    frame, model, storage, tes, ref, bg, alpha, joint = load_inputs(cfg)
    shared, study = load_helpers()
    trusted = study.make_evaluator(ref, head)
    fast = shared.FixedPQNetwork(trusted)
    p0 = frame.pcc_mw.to_numpy(float)
    q0 = p0*facility_tangent(cfg["facility_lagging_pf"])
    preflight = [shared.compare_points(fast, trusted, a, p, q)[0]
                 for a in (float(alpha.min()), float(alpha.max())) for p in (0.,25.,50.) for q in (0.,8.)]
    dump(out/"preflight.json", preflight)
    if not all(x["passed"] for x in preflight):
        raise RuntimeError("Independent AC solver preflight failed")
    no_storage, qa = [], []
    for k, (a,p,q) in enumerate(zip(alpha,p0,q0)):
        check, ac = shared.compare_points(fast,trusted,a,p,q)
        qa.append(dict(interval=k, **check)); no_storage.append(dict(interval=k, **ac))
        if k % 360 == 0:
            print(f"Head {head:g}: baseline AC {k+1}/{len(p0)}", flush=True)
    dump(out/"no_storage_ac.json", no_storage)
    dump(out/"no_storage_solver_comparison.json", qa)
    if not all(x["passed"] for x in qa):
        raise RuntimeError("Independent no-storage AC comparison failed")
    policies = {}
    for policy in POLICIES:
        target = out/policy
        target.mkdir(exist_ok=True)
        bounds = fixed_q_bounds(joint, storage["ess"], cfg["facility_lagging_pf"]) if policy == "ess_fixed_q" else joint
        audit_path = target/"boundary_audit.json.gz"
        if audit_path.exists():
            with gzip.open(audit_path,"rt",encoding="utf-8") as f:
                import json
                bundle = json.load(f)
        else:
            def progress(done,total,row):
                if done == 1 or done % 240 == 1 or done == total:
                    print(f"Head {head:g} {policy}: caps {done}/{total}",flush=True)
            bundle = calculate_storage_limits(fast, alpha, bg.aidc_timestamp_utc.tolist(), bounds,
                search=cfg["search"], step_s=cfg["step_s"], numerical_margin_mw=cfg["numerical_margin_mw"],
                q_fractions=cfg["q_fractions"], progress=progress)
            with gzip.open(audit_path,"wt",encoding="utf-8") as f:
                import json
                json.dump(bundle,f,ensure_ascii=False,allow_nan=False)
        rows, checks = bundle["rows"], []
        for k,(a,r) in enumerate(zip(alpha,rows)):
            for label,p,q,expected in (
                ("exported_cap_qmax",r["pcc_upper_mw"],r["q_max_mvar"],True),
                ("first_infeasible_qmax",r["first_infeasible_mw"],r["q_max_mvar"],False)):
                check, ac = shared.compare_points(fast,trusted,a,p,q)
                check["expected_feasibility_passed"] = ac.get("converged") and not ac.get("failure") and ac["feasible"] == expected
                checks.append(dict(interval=k,point=label,p_mw=p,q_mvar=q,**check))
            if k % 120 == 0 or k == len(rows)-1:
                for p in (0.,r["pcc_upper_mw"]):
                    check, ac = shared.compare_points(fast,trusted,a,p,r["q_min_mvar"])
                    check["expected_feasibility_passed"] = ac.get("converged") and not ac.get("failure") and ac["feasible"]
                    checks.append(dict(interval=k,point="mesh_qmin",p_mw=p,q_mvar=r["q_min_mvar"],**check))
            if k % 360 == 0:
                print(f"Head {head:g} {policy}: independent boundary AC {k+1}/{len(rows)}",flush=True)
        dump(target/"independent_ac_boundary_checks.json",checks)
        passed = all(x["passed"] and x["expected_feasibility_passed"] for x in checks)
        if not passed:
            raise RuntimeError("Independent boundary or sampled mesh AC validation failed")
        table = pd.DataFrame(bounds)
        table["timestamp_utc"], table["time_h"], table["background_scale"] = bg.aidc_timestamp_utc, frame.time_h, alpha
        table["background_p_mw"] = alpha*ref["fixed"]["nominal_background_p_mw"]
        table["baseline_q_mvar"] = q0
        table["pcc_upper_mw"] = [r["pcc_upper_mw"] for r in rows]
        table["raw_upper_q_boundary_mw"] = [r["raw_upper_q_boundary_mw"] for r in rows]
        table["first_infeasible_mw"] = [r["first_infeasible_mw"] for r in rows]
        table["baseline_headroom_mw"] = table.pcc_upper_mw-p0
        table["limiting_constraints"] = [";".join(r["limiting_constraints"]) for r in rows]
        table.to_csv(target/"limits_5min.csv",index=False,encoding="utf-8-sig")
        summary = cap_summary(rows,p0,cfg["step_s"])
        summary.update(policy=policy,independent_ac_checks=len(checks),independent_ac_checks_passed=passed,
                       policy_scope="Fixed facility Q, ESS changes P only" if policy == "ess_fixed_q" else
                       "Upper TES-adjusted facility Q; conservative candidate cap; no SOC or duration",
                       scheduling_performed=False, requires_actual_dispatch_ac_replay=True,
                       continuous_pq_envelope_proven=False)
        oldpath=ROOT/f"outputs/cooling_literature_v1/grid/head_{head:g}"/("ess_only" if policy=="ess_fixed_q" else "joint")/"limits_5min.csv"
        if oldpath.is_file():
            old=pd.read_csv(oldpath)
            if len(old)==len(table):
                delta=table.pcc_upper_mw.to_numpy()-old.pcc_upper_mw.to_numpy()
                summary["previous_literature_cap_comparison"] = dict(source=str(oldpath.relative_to(ROOT)),
                    max_absolute_delta_mw=float(np.max(abs(delta))),minimum_delta_mw=float(delta.min()),maximum_delta_mw=float(delta.max()),
                    note="Old joint bounds used five-minute average thermal headroom; this study uses inner 10s extrema. No historical file changed.")
        dump(target/"summary.json",summary)
        policies[policy]=summary
    checks=dict(inputs_and_sources_unchanged=all(sha(ROOT/p)==h for p,h in protected.items()),
                all_no_storage_ac_comparisons_passed=all(x["passed"] for x in qa),
                all_boundary_checks_passed=all(x["independent_ac_checks_passed"] for x in policies.values()),
                all_pq_mesh_checks_passed=all(x["all_pq_mesh_checks_passed"] for x in policies.values()))
    result=dict(head_limit_mva=head,intervals=len(frame),duration_h=len(frame)*cfg["step_s"]/3600,
        baseline_p_min_mw=float(p0.min()),baseline_p_mean_mw=float(p0.mean()),baseline_p_peak_mw=float(p0.max()),
        baseline_q_min_mvar=float(q0.min()),baseline_q_max_mvar=float(q0.max()),
        no_storage=study.summarize(no_storage,head,cfg["step_s"]/3600),policies=policies,checks=checks,
        passed=all(checks.values()),runtime_s=time.perf_counter()-started,
        environment=environment,
        scope="Conditional caps only; no new schedule or storage feasibility conclusion. Baseline P/Q are actual no-storage operating points; joint cap exceedance need not equal actual baseline AC violation.")
    dump(out/"summary.json",result)
    manifest={p.relative_to(out).as_posix():sha(p) for p in out.rglob("*") if p.is_file() and p.name!="output_manifest.json"}
    dump(out/"output_manifest.json",manifest)
    if not result["passed"]:
        raise RuntimeError("Final audit failed")
    print(f"COMPLETE head {head:g}; no-storage violations {result['no_storage']['violation_h']:.4f} h",flush=True)
    return result


def aggregate(cfg):
    out=validate_config(cfg)
    cases=[read(out/f"head_{head:g}/summary.json") for head in cfg["head_limits_mva"]]
    if not all(x["passed"] for x in cases):
        raise RuntimeError("Cannot aggregate failed cases")
    rows=[]
    for c in cases:
        for policy,p in c["policies"].items():
            rows.append(dict(head_limit_mva=c["head_limit_mva"],policy=policy,
                actual_no_storage_violation_h=c["no_storage"]["violation_h"],
                **{k:p[k] for k in ("cap_min_mw","cap_mean_mw","cap_max_mw","minimum_baseline_headroom_mw",
                    "baseline_cap_exceedance_h","largest_baseline_cap_exceedance_mw","q_min_mvar","q_max_mvar")}))
    pd.DataFrame(rows).to_csv(out/"summary_table.csv",index=False,encoding="utf-8-sig")
    result=dict(version=cfg["version"],cases=cases,passed=True,scheduling_performed=False,
                scope="Baseline literature cooling only; prior operating-input sensitivity alternatives not promoted to default.")
    dump(out/"summary.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--heads",nargs="+",type=float)
    parser.add_argument("--aggregate",action="store_true")
    args=parser.parse_args(); cfg=read(args.config)
    validate_config(cfg)
    if args.aggregate:
        aggregate(cfg)
    else:
        for head in (args.heads or cfg["head_limits_mva"]):
            run_head(cfg,args.config,head)


if __name__=="__main__":
    main()
