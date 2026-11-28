"""Extend the frozen cooling-P/Q experiment to explicit intermediate ratings.

Only the assumed upstream MVA rating is changed. The physical bounds, AC
boundary search, numerical margin, P/Q mesh, and independent BFSW checks
are the same as in cooling_pcc_limits_v1. No presumed feasible dispatch.
Run with the grid environment: python caps.py 32 [31.5 ...].
"""
from __future__ import annotations

import argparse
import gzip
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time

import pandas as pd
from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.interface.storage_pq import facility_tangent

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs/cooling_storage_boundary_v1/caps"
PREV = ROOT / "experiments/cooling_pcc_limits_v1"
ALLOWED = (32.25, 32., 31.75, 31.5, 31., 30.5)
spec = importlib.util.spec_from_file_location("_storage_boundary_cooling_caps", PREV/"run.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def source_hashes(cfg, model):
    files = {Path(__file__).resolve(), PREV/"config.json", PREV/"run.py",
             ROOT/cfg["network_reference"], ROOT/cfg["background_profiles"],
             ROOT/"experiments/tud_pump_sensitivity_v1/grid_compare.py",
             ROOT/"experiments/ieee33_representative_conditions_v1/study.py",
             ROOT/"outputs/cooling_literature_v1/baseline_5min.csv",
             (ROOT/model["it_input"]).parent/"it_profiles_5min.csv",
             ROOT/"src/aidc/facility/tes_flexibility.py",
             ROOT/"src/aidc/facility/cooling_literature.py",
             ROOT/"src/aidc/coordination/dso/storage_limits.py",
             ROOT/"src/aidc/coordination/interface/storage_pq.py"}
    files.update((ROOT/"src/aidc/grid").glob("*.py"))
    files.update((ROOT/"src/aidc/common").glob("*.py"))
    files.update((ROOT/"configs").glob("*.json"))
    files.update(p for p in (ROOT/cfg["baseline_dir"]).rglob("*") if p.is_file())
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def run(head):
    if head not in ALLOWED:
        raise ValueError(f"not a declared intermediate test rating: {head}")
    start = time.monotonic()
    cfg = read(PREV/"config.json")
    base.validate_config(cfg)
    frame, model, storage, _, ref, bg, scales, joint = base.load_inputs(cfg)
    shared, study = base.load_helpers()
    trusted = study.make_evaluator(ref, head)
    fast = shared.FixedPQNetwork(trusted)
    out = OUT/f"head_{head:g}"
    p0 = frame.pcc_mw.to_numpy(float)
    q0 = p0*facility_tangent(cfg["facility_lagging_pf"])
    signature = dict(head_limit_mva=head, source_input_sha256=source_hashes(cfg, model),
                     versions={p: importlib.metadata.version(p) for p in ("numpy","pandapower","scipy","pandas")},
                     executable=sys.executable)
    if out.exists():
        if not (out/"signature.json").exists() or read(out/"signature.json") != signature:
            raise RuntimeError("Stale or unknown artifacts; refusing to overwrite")
        if (out/"output_manifest.json").exists():
            if not all(sha(out/key)==h for key,h in read(out/"output_manifest.json").items()):
                raise RuntimeError("Output hash mismatch")
            return read(out/"summary.json")
    out.mkdir(parents=True, exist_ok=True)
    dump(out/"signature.json", signature)
    dump(out/"config_snapshot.json", dict(parent=cfg, head_limit_mva=head, output_dir=str(out.relative_to(ROOT))))
    preflight = [shared.compare_points(fast,trusted,a,p,q)[0] for a in (min(scales),max(scales))
                 for p in (0.,25.,50.) for q in (0.,8.)]
    dump(out/"preflight.json",preflight)
    if not all(check["passed"] for check in preflight):
        raise RuntimeError("AC preflight failure")
    no_storage = []
    base_checks = []
    for i,(alpha,p,q) in enumerate(zip(scales,p0,q0)):
        ck,ac = shared.compare_points(fast,trusted,alpha,p,q)
        if not ck["passed"]:
            raise RuntimeError(f"No-storage AC mismatch {i}")
        no_storage.append(dict(interval=i, **ac))
        base_checks.append(dict(interval=i, **ck))
    dump(out/"no_storage_ac.json",no_storage)
    dump(out/"no_storage_solver_comparison.json",base_checks)
    policies = {}
    for policy in base.POLICIES:
        bounds = base.fixed_q_bounds(joint,storage["ess"],cfg["facility_lagging_pf"]) if policy=="ess_fixed_q" else joint
        target = out/policy
        target.mkdir(exist_ok=True)
        print(f"{head:g} MVA {policy}: boundary search",flush=True)
        bundle = calculate_storage_limits(fast, scales, bg.aidc_timestamp_utc.tolist(), bounds, search=cfg["search"],
            step_s=cfg["step_s"], numerical_margin_mw=cfg["numerical_margin_mw"],q_fractions=cfg["q_fractions"])
        rows = bundle["rows"]
        with gzip.open(target/"boundary_audit.json.gz","wt",encoding="utf-8",compresslevel=3) as f:
            json.dump(bundle,f,ensure_ascii=False,allow_nan=False)
        checks = []
        for i,(alpha,r) in enumerate(zip(scales,rows)):
            checks_at_point = [(r["pcc_upper_mw"],r["q_max_mvar"],True,"exported_cap_qmax"),
                               (r["first_infeasible_mw"],r["q_max_mvar"],False,"first_infeasible_qmax")]
            if i % 120 == 0 or i == len(rows)-1:
                checks_at_point += [(p,r["q_min_mvar"],True,"mesh_qmin") for p in (0.,r["pcc_upper_mw"])]
            for p,q,expected,label in checks_at_point:
                ck,ac = shared.compare_points(fast,trusted,alpha,p,q)
                checks.append(dict(interval=i,point=label,p_mw=p,q_mvar=q,**ck,
                    expected_feasibility_passed=bool(ac.get("converged") and not ac.get("failure") and ac["feasible"]==expected)))
        if not all(c["passed"] and c["expected_feasibility_passed"] for c in checks):
            raise RuntimeError("AC boundary validation failure")
        dump(target/"independent_ac_boundary_checks.json",checks)
        tab = pd.DataFrame(bounds).assign(timestamp_utc=bg.aidc_timestamp_utc,time_h=frame.time_h,
            background_scale=scales,background_p_mw=scales*ref["fixed"]["nominal_background_p_mw"],baseline_q_mvar=q0)
        for key in ("pcc_upper_mw","raw_upper_q_boundary_mw","first_infeasible_mw"):
            tab[key] = [r[key] for r in rows]
        tab["baseline_headroom_mw"] = tab.pcc_upper_mw-p0
        tab["limiting_constraints"] = [";".join(r["limiting_constraints"]) for r in rows]
        tab.to_csv(target/"limits_5min.csv",index=False,encoding="utf-8-sig")
        policies[policy] = dict(base.cap_summary(rows,p0,cfg["step_s"]),policy=policy,
            independent_ac_checks=len(checks),independent_ac_checks_passed=True,requires_actual_dispatch_ac_replay=True,
            continuous_pq_envelope_proven=False,scheduling_performed=False)
        dump(target/"summary.json",policies[policy])
    if source_hashes(cfg,model) != signature["source_input_sha256"]:
        raise RuntimeError("Frozen sources/inputs changed during run")
    summary = dict(head_limit_mva=head,intervals=len(frame),duration_h=len(frame)*cfg["step_s"]/3600,
        no_storage=study.summarize(no_storage,head,cfg["step_s"]/3600),policies=policies,passed=True,
        base_config=str((PREV/"config.json").relative_to(ROOT)),runtime_s=time.monotonic()-start)
    dump(out/"summary.json",summary)
    dump(out/"output_manifest.json",{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*"))
        if p.is_file() and p.name!="output_manifest.json"})
    print(f"{head:g} MVA: validated {len(frame)} bins and both policies in {summary['runtime_s']:.1f}s",flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heads",type=float,nargs="+",choices=ALLOWED)
    for head in parser.parse_args().heads:
        run(head)
