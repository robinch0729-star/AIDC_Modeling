"""Dispatch on previously exported PCC caps and replay the actual metered P/Q.

ESS only uses its fixed-facility-Q slice; TES only and joint use the same
conservative upper-facility-Q slice. Thermal ports are held for 300 seconds.
The grid is checked on the five-minute means, not at a 10-second timescale.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, sha, dump
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.bounded_ess_tes_scheduler import solve_joint_schedule
from aidc.coordination.interface.storage_pq import pcc_from_ports, facility_tangent
from aidc.facility.tes_flexibility import marginal_pcc_coefficients


STUDY = ROOT / "experiments/cooling_pcc_limits_v1"
POLICIES = dict(ess_only=("ess_fixed_q", True, False), tes_only=("joint_upper_q", False, True),
                joint=("joint_upper_q", True, True))


def cap_module():
    spec = importlib.util.spec_from_file_location("_validated_thermal_caps", STUDY/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aligned_table(path, frame, bg, alpha, bounds):
    tab = pd.read_csv(path)
    np.testing.assert_array_equal(tab.interval, np.arange(len(frame)))
    np.testing.assert_allclose(tab.time_h, frame.time_h, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(pd.to_datetime(tab.timestamp_utc, utc=True),
                                  pd.to_datetime(bg.aidc_timestamp_utc, utc=True))
    np.testing.assert_allclose(tab.background_scale, alpha, rtol=0, atol=1e-10)
    for name in ("tes_max_charge_mw_th", "tes_max_discharge_mw_th", "no_storage_pcc_mw",
                 "q_min_mvar", "q_max_mvar", "chiller_min_10s_mw_th", "chiller_max_10s_mw_th"):
        np.testing.assert_allclose(tab[name], [b[name] for b in bounds], rtol=0, atol=1e-8)
    if (not np.isfinite(tab.pcc_upper_mw).all() or (tab.pcc_upper_mw < 0).any()):
        raise ValueError("Invalid PCC limits")
    return tab


def audit(frame, tab, solution, tc, model, storage, pf, use_ess, use_tes):
    """Independent component/port/SOC reconstruction, including inner-interval extrema."""
    rows = pd.DataFrame(solution["rows"])
    ec, plant, elec = storage["ess"], model["plant"], model["electrical"]
    qc, qd, pc, pd_ = [rows[k].to_numpy(float) for k in (
        "tes_charge_mw_th", "tes_discharge_mw_th", "ess_charge_mw", "ess_discharge_mw")]
    pump = tc["pump_mw_per_mw_th"]*(qc+qd)
    offset = pump+qc-qd
    heat = frame.chiller_mw_th.to_numpy()+offset
    chiller = heat/storage["cop"]
    condenser = plant["condenser_pump_mw_per_mw_heat"]*(heat+chiller)
    tower = plant["tower_fan_mw_per_mw_heat"]*(heat+chiller+condenser)
    cooling = frame.fan_mw.to_numpy()+frame.water_pump_mw.to_numpy()+pump+chiller+condenser+tower
    facility = (frame.it_mw.to_numpy()/elec["ups_efficiency"]+elec["auxiliary_mw"]+cooling)/elec["transformer_efficiency"]
    pcc, q = pcc_from_ports(facility, pc, pd_, pf)
    dt = storage["step_s"]/3600
    if ec["hourly_retention_fraction"] != 1 or tc["hourly_retention_fraction"] != 1:
        raise ValueError("Independent replay restricted to this study's retention=1")
    ee0 = storage["initial_soc"]*ec["energy_capacity_mwh"] if use_ess else 0.
    te0 = storage["initial_soc"]*tc["energy_capacity_mwh_th"] if use_tes else 0.
    loss = tc["capacity_loss_fraction_per_hour"]*tc["energy_capacity_mwh_th"] if use_tes else 0.
    ee = np.r_[ee0, ee0+np.cumsum(dt*(ec["charge_efficiency"]*pc-pd_/ec["discharge_efficiency"]))]
    te = np.r_[te0, te0+np.cumsum(dt*(tc["charge_efficiency"]*qc-qd/tc["discharge_efficiency"]-loss))]
    tol = 1e-7
    inputs = (qc,qd,pc,pd_,pcc,q,ee,te)
    held_low = frame.chiller_min_mw_th.to_numpy()+offset
    held_high = frame.chiller_max_mw_th.to_numpy()+offset
    errors = dict(
        ess_state_reconstruction_mwh=float(np.max(abs(ee-solution["schedule"]["ess_energy_mwh"]))),
        tes_state_reconstruction_mwh_th=float(np.max(abs(te-solution["schedule"]["tes_energy_mwh_th"]))),
        ess_terminal_error_mwh=float(abs(ee[-1]-(ec["energy_capacity_mwh"]*storage["terminal_soc"] if use_ess else 0))),
        tes_terminal_error_mwh_th=float(abs(te[-1]-(tc["energy_capacity_mwh_th"]*storage["terminal_soc"] if use_tes else 0))),
        pcc_reconstruction_mw=float(np.max(abs(pcc-rows.pcc_mw))),
        cap_violation_mw=float(np.maximum(pcc-tab.pcc_upper_mw,0).max()),
        export_mw=float(np.maximum(-pcc,0).max()),
        held_tes_charge_limit_violation_mw_th=float(np.maximum(qc-tab.tes_max_charge_mw_th,0).max()),
        held_tes_discharge_limit_violation_mw_th=float(np.maximum(qd-tab.tes_max_discharge_mw_th,0).max()),
        held_chiller_negative_mw_th=float(max(0.,-held_low.min())),
        held_chiller_overload_mw_th=float(max(0.,held_high.max()-plant["chiller_capacity_mw_th"])))
    checks = {k: v<=tol for k,v in errors.items()}
    checks.update(finite=all(np.isfinite(a).all() for a in inputs),
                  exclusive_and_nonnegative=bool(min(x.min() for x in (qc,qd,pc,pd_))>=-tol and
                                    max(np.max(qc*qd), np.max(pc*pd_))<=1e-10),
                  disabled_ess_absent=bool(use_ess or np.max(np.abs(np.r_[pc,pd_,ee]))<=tol),
                  disabled_tes_absent=bool(use_tes or np.max(np.abs(np.r_[qc,qd,te]))<=tol),
                  ess_rating=bool(pc.max()<=ec["charge_limit_mw"]+tol and pd_.max()<=ec["discharge_limit_mw"]+tol),
                  ess_soc=bool(not use_ess or (ee.min()>=ec["min_soc"]*ec["energy_capacity_mwh"]-tol and
                                          ee.max()<=ec["max_soc"]*ec["energy_capacity_mwh"]+tol)),
                  tes_soc=bool(not use_tes or (te.min()>=tc["min_soc"]*tc["energy_capacity_mwh_th"]-tol and
                                          te.max()<=tc["max_soc"]*tc["energy_capacity_mwh_th"]+tol)),
                  within_electrical_q_envelope=bool((q>=tab.q_min_mvar-tol).all() and (q<=tab.q_max_mvar+tol).all()))
    checks = {k:bool(v) for k,v in checks.items()}
    rows["timestamp_utc"], rows["facility_p_mw"], rows["pcc_q_mvar"] = tab.timestamp_utc, facility, q
    rows["ess_q_mvar"], rows["pcc_reconstructed_mw"] = 0., pcc
    rows["min_chiller_10s_mw_th"], rows["max_chiller_10s_mw_th"] = held_low, held_high
    return dict(passed=all(checks.values()), checks=checks, errors=errors), rows


def strongest_discharge_example(frame, tab, model, tc, storage, use_ess, use_tes, ref, evaluator):
    """Actual AC at max possible discharge for a critical interval; SOC ignored."""
    coeff = marginal_pcc_coefficients(model, storage["cop"], tc["pump_mw_per_mw_th"])
    qd = tab.tes_max_discharge_mw_th.to_numpy() if use_tes else np.zeros(len(tab))
    ep = storage["ess"]["discharge_limit_mw"] if use_ess else 0.
    f = frame.pcc_mw.to_numpy()-coeff["reduction_mwe_per_mwth"]*qd
    p = f-ep
    k = int(np.argmax(p-tab.pcc_upper_mw.to_numpy()))
    q = f[k]*facility_tangent(ref["fixed"]["facility_lagging_pf"])
    ac = evaluator(float(tab.background_scale.iloc[k]),float(p[k]),float(q))
    if not ac.get("converged") or ac.get("failure"):
        raise RuntimeError("Critical interval AC did not resolve")
    return dict(interval=k, time_h=float(tab.time_h.iloc[k]), pcc_mw=float(p[k]),
                pcc_q_mvar=float(q), cap_gap_mw=float(p[k]-tab.pcc_upper_mw.iloc[k]),
                upstream_s_mva=ac["head_s_mva"], feasible=ac["feasible"],
                ess_discharge_mw=ep, tes_discharge_mw_th=float(qd[k]),
                scope="Strongest discharge in selected interval (ignoring SOC), not a schedule.")


def run(cap_root, head, out):
    out, capdir = Path(out).resolve(), (Path(cap_root)/f"head_{head:g}").resolve()
    if not out.is_relative_to((ROOT/"outputs/cooling_storage_boundary_v1").resolve()) or out == capdir:
        raise ValueError("Use a separate versioned outputs/cooling_storage_boundary_v1 directory")
    inp = read(capdir/"summary.json")
    if not inp["passed"] or inp["head_limit_mva"]!=head:
        raise ValueError("Requires verified caps under requested upstream limit")
    cfg = read(STUDY/"config.json")
    caplib = cap_module()
    frame, model, storage, tc, ref, bg, alpha, joint = caplib.load_inputs(cfg)
    fixed = caplib.fixed_q_bounds(joint, storage["ess"], cfg["facility_lagging_pf"])
    tables = {}
    source = [capdir/"summary.json", STUDY/"config.json", STUDY/"run.py", Path(__file__),
              ROOT/"src/aidc/coordination/aidc/ess_tes_scheduler.py",
              ROOT/"src/aidc/coordination/aidc/bounded_ess_tes_scheduler.py", ROOT/cfg["network_reference"],
              ROOT/cfg["background_profiles"], ROOT/"experiments/ieee33_representative_conditions_v1/study.py"]
    source.extend([ROOT/cfg["baseline_dir"]/s for s in ("baseline_5min.csv", "model_config_snapshot.json",
                                                        "storage_config_snapshot.json", "tes_config_snapshot.json")])
    manifest = read(capdir/"output_manifest.json") if (capdir/"output_manifest.json").is_file() else {}
    for pol, bounds in (("ess_fixed_q",fixed), ("joint_upper_q",joint)):
        csv = capdir/pol/"limits_5min.csv"
        source.append(csv)
        if manifest and manifest[f"{pol}/limits_5min.csv"]!=sha(csv):
            raise ValueError("Cap CSV hash mismatch")
        tables[pol] = aligned_table(csv,frame,bg,alpha,bounds)
    if manifest and manifest["summary.json"]!=sha(capdir/"summary.json"):
        raise ValueError("Cap summary hash mismatch")
    source.extend([ROOT/"src/aidc/facility/tes_flexibility.py", ROOT/"src/aidc/facility/tes_operating.py",
                   ROOT/"src/aidc/coordination/aidc/tes_scheduler.py",ROOT/"src/aidc/coordination/interface/storage_pq.py"])
    signature=dict(head_limit_mva=head, files={p.resolve().relative_to(ROOT.resolve()).as_posix():sha(p) for p in source},
                   runtime={k:importlib.metadata.version(k) for k in ("numpy","scipy","pandas","pandapower")}, executable=sys.executable)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()) and (not (out/"signature.json").is_file() or signature!=read(out/"signature.json")):
        raise ValueError("Refusing stale output directory; use a new version")
    dump(out/"signature.json",signature)
    _, study = caplib.load_helpers()
    evaluator = study.make_evaluator(ref,head)
    results={}
    base=frame[list(caplib.FIELDS)].to_dict("records")
    for strategy,(policy,use_ess,use_tes) in POLICIES.items():
        dst=out/strategy
        dst.mkdir(exist_ok=True)
        tab=tables[policy]
        maximum=strongest_discharge_example(frame,tab,model,tc,storage,use_ess,use_tes,ref,evaluator)
        print(f"{head:g} {strategy}: solving {len(tab)} bins",flush=True)
        sol=solve_joint_schedule(base,tab.pcc_upper_mw.to_list(),tc,model,storage["ess"],
                dt_h=storage["step_s"]/3600,initial_tes_soc=storage["initial_soc"],terminal_tes_soc=storage["terminal_soc"],
                initial_ess_soc=storage["initial_soc"],terminal_ess_soc=storage["terminal_soc"],cop=storage["cop"],
                use_tes=use_tes,use_ess=use_ess,objective=storage["objective"],time_limit_s=storage["time_limit_s"],
                tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
                tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
        dump(dst/"solver_result.json",{k:v for k,v in sol.items() if k not in ("rows","schedule")})
        res=dict(cap_policy=policy,status=sol["status"],feasible=sol["feasible"],optimal=sol["optimal"],
                 solver=sol["solver"],metrics=sol["metrics"], actual_grid_verified=False,
                 critical_full_discharge_ac=maximum)
        if sol["feasible"]:
            verified,rows=audit(frame,tab,sol,tc,model,storage,cfg["facility_lagging_pf"],use_ess,use_tes)
            dump(dst/"independent_schedule_audit.json",verified)
            if not verified["passed"] or not all(sol["checks"].values()):
                raise RuntimeError(f"Independent dispatch checks failed: {verified}")
            print(f"{head:g} {strategy}: {sol['status']}, replaying all AC intervals",flush=True)
            ac=[dict(interval=k,**evaluator(float(a),float(p),float(q))) for k,(a,p,q) in
                enumerate(zip(alpha,rows.pcc_reconstructed_mw,rows.pcc_q_mvar))]
            dump(dst/"actual_dispatch_ac.json",ac)
            grid=study.summarize(ac,head)
            if grid["unresolved_intervals"] or grid["violation_intervals"] or grid["intervals"]!=len(frame):
                raise RuntimeError(f"Dispatch did not pass full actual-P/Q AC replay: {grid}")
            for col in ("min_voltage_pu","max_voltage_pu","max_line_loading_percent","head_s_mva"):
                rows[col]=[r[col] for r in ac]
            rows.to_csv(dst/"schedule_and_ac_5min.csv",index=False,encoding="utf-8-sig")
            res.update(actual_grid_verified=True, grid=grid, independent_audit=verified)
        elif sol["status"]!="infeasible":
            raise RuntimeError(f"Unresolved solver state: {sol['status']}")
        dump(dst/"summary.json",res)
        results[strategy]=res
        print(f"{head:g} {strategy}: {sol['status']}, actual verified={res['actual_grid_verified']}",flush=True)
    if any(sha(ROOT/p)!=digest for p,digest in signature["files"].items()):
        raise RuntimeError("Inputs changed during execution")
    summary=dict(head_limit_mva=head,intervals=len(frame),no_storage=inp["no_storage"],strategies=results,
                 passed=all(r["status"]=="infeasible" or r["actual_grid_verified"] for r in results.values()),
                 scope="Infeasible means no solution under supplied policy's fixed scalar caps, not automatically unrestricted AC impossibility. Actual grid checks use five-minute mean operating points.")
    dump(out/"summary.json",summary)
    dump(out/"output_manifest.json",{p.relative_to(out).as_posix():sha(p) for p in out.rglob("*") if p.is_file() and p.name!="output_manifest.json"})
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-root",required=True,type=Path)
    parser.add_argument("--head",required=True,type=float)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    run(args.cap_root,args.head,args.out)
