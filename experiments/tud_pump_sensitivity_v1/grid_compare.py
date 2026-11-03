"""Isolated TUD-informed pump sensitivity: unchanged network/storage models.

The fast boundary solver is a constant-PQ fixed-point nodal AC solver for the
unchanged single-voltage radial network. It retains line pi capacitance and is
checked against the existing pandapower BFSW evaluator at every no-storage and
candidate-cap point. Executable schedules are replayed with pandapower.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT, dataset_root
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.interface.storage_pq import instantaneous_bounds, facility_tangent, pcc_from_ports


HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / HERE.name
FIELDS = ("it_mw", "fan_mw", "water_pump_mw", "chiller_mw_th")


class FixedPQNetwork:
    """Precomputed nodal solver, restricted and validated for this frozen network."""

    def __init__(self, evaluator):
        self.head_limit_mva = float(evaluator.head_limit_mva)
        net = evaluator.net
        self.n = len(net.bus)
        if list(net.bus.index) != list(range(self.n)) or not net.bus.in_service.all():
            raise ValueError("Contiguous active buses required")
        if any(len(net[k]) for k in ("trafo", "switch", "sgen", "gen", "shunt", "impedance")):
            raise ValueError("This acceleration does not support non-line network elements")
        if len(net.ext_grid) != 1 or not net.ext_grid.in_service.all():
            raise ValueError("Single active external grid required")
        if not np.allclose(net.bus.vn_kv, net.bus.vn_kv.iloc[0]):
            raise ValueError("Uniform nominal voltage required")
        zipcols = [c for c in net.load if c.startswith("const_")]
        if not np.allclose(net.load[zipcols].to_numpy(float), 0):
            raise ValueError("Only constant-PQ loads are supported")
        self.sbase = float(net.sn_mva)
        self.kv = float(net.bus.vn_kv.iloc[0])
        self.abase = self.sbase / (np.sqrt(3.) * self.kv)
        self.slack = int(net.ext_grid.bus.iloc[0])
        self.vs = complex(net.ext_grid.vm_pu.iloc[0]) * np.exp(1j*np.deg2rad(net.ext_grid.va_degree.iloc[0]))
        self.non_slack = np.array([i for i in range(self.n) if i != self.slack])
        lines = net.line.loc[net.line.in_service].copy()
        if len(lines) != self.n-1:
            raise ValueError("Frozen network must be radial")
        self.f = lines.from_bus.to_numpy(int)
        self.t = lines.to_bus.to_numpy(int)
        self.names = lines.name.astype(str).tolist()
        zbase = self.kv**2/self.sbase
        z = (lines.r_ohm_per_km.to_numpy()+1j*lines.x_ohm_per_km.to_numpy()) * lines.length_km.to_numpy()/lines.parallel.to_numpy()/zbase
        self.ys = 1/z
        self.ysh = (lines.g_us_per_km.to_numpy()*1e-6 + 1j*2*np.pi*float(net.f_hz)*lines.c_nf_per_km.to_numpy()*1e-9) * lines.length_km.to_numpy()*lines.parallel.to_numpy()*zbase
        self.allowed_ka = (lines.max_i_ka * lines.df * lines.parallel).to_numpy(float)
        self.vmin, self.vmax = net.bus.min_vm_pu.to_numpy(float),net.bus.max_vm_pu.to_numpy(float)
        self.y = np.zeros((self.n,self.n),complex)
        for f,t,ys,ysh in zip(self.f,self.t,self.ys,self.ysh):
            self.y[f,f] += ys+ysh/2
            self.y[t,t] += ys+ysh/2
            self.y[f,t] -= ys
            self.y[t,f] -= ys
        self.zll = np.linalg.inv(self.y[np.ix_(self.non_slack,self.non_slack)])
        self.free = -self.zll @ self.y[self.non_slack,self.slack]*self.vs
        self.background_s = np.zeros(self.n,complex)
        for idx in evaluator.background_indices:
            row = net.load.loc[idx]
            if row.in_service:
                self.background_s[int(row.bus)] += (row.p_mw+1j*row.q_mvar)*evaluator.original_scaling.loc[idx]/self.sbase
        self.aidc_bus = int(net.load.at[evaluator.aidc_index,"bus"])

    def __call__(self, alpha, p_mw, q_mvar):
        if not np.isfinite([alpha,p_mw,q_mvar]).all() or alpha < 0 or p_mw < 0:
            raise ValueError("Invalid AC inputs")
        s = self.background_s*alpha
        s[self.aidc_bus] += (p_mw+1j*q_mvar)/self.sbase
        v = np.full(self.n,self.vs,complex)
        for _ in range(200):
            w = self.free - self.zll @ np.conj(s[self.non_slack]/v[self.non_slack])
            err = np.max(np.abs(w-v[self.non_slack]))
            v[self.non_slack] = w
            if err < 1e-12:
                break
        else:
            return {"converged":False,"feasible":False,"failure":"Nodal fixed-point nonconvergence"}
        vf,vt = v[self.f],v[self.t]
        i_from = (vf-vt)*self.ys + vf*self.ysh/2
        i_to = (vt-vf)*self.ys + vt*self.ysh/2
        current = np.maximum(np.abs(i_from),np.abs(i_to))*self.abase
        loading = current/self.allowed_ka*100
        loss = np.sum(vf*np.conj(i_from)+vt*np.conj(i_to))*self.sbase
        head = self.vs*np.conj(self.y[self.slack]@v)*self.sbase+s[self.slack]*self.sbase
        mag = np.abs(v)
        lo,hi = np.flatnonzero(mag<self.vmin-1e-7),np.flatnonzero(mag>self.vmax+1e-7)
        over = np.flatnonzero(loading>100+1e-7)
        overload = abs(head)>self.head_limit_mva+1e-7
        return dict(converged=True,feasible=bool(not len(lo) and not len(hi) and not len(over) and not overload),
            min_voltage_pu=float(mag.min()),min_voltage_bus=int(mag.argmin())+1,max_voltage_pu=float(mag.max()),
            pcc_voltage_pu=float(mag[self.aidc_bus]),under_voltage_buses=(lo+1).tolist(),over_voltage_buses=(hi+1).tolist(),
            overloaded_branches=[self.names[i] for i in over],max_line_current_ka=float(current.max()),
            max_line_loading_percent=float(loading.max()),root_loading_percent=float(loading[0]),
            head_p_mw=float(head.real),head_q_mvar=float(head.imag),head_s_mva=float(abs(head)),head_overloaded=bool(overload),
            network_losses_mw=float(loss.real),active_power_balance_error_mw=float(head.real-s.real.sum()*self.sbase-loss.real),
            reactive_power_balance_error_mvar=float(head.imag-s.imag.sum()*self.sbase-loss.imag),
            pcc_p_mw=float(p_mw),pcc_q_mvar=float(q_mvar),background_scale=float(alpha))


def compare_points(fast, trusted, alpha, p, q):
    a,b = fast(float(alpha),float(p),float(q)), trusted(float(alpha),float(p),float(q))
    keys = {"min_voltage_pu":1e-7,"max_voltage_pu":1e-7,"head_p_mw":1e-6,
            "head_q_mvar":1e-6,"head_s_mva":1e-6,"max_line_loading_percent":1e-5,
            "network_losses_mw":1e-6}
    converged = a.get("converged") and b.get("converged") and not a.get("failure") and not b.get("failure")
    errors = {k:abs(a[k]-b[k]) for k in keys} if converged else {}
    ok = converged and all(errors[k]<=tol for k,tol in keys.items()) and a["feasible"]==b["feasible"]
    return dict(passed=bool(ok),errors=errors,fast_feasible=a["feasible"],pandapower_feasible=b["feasible"]),b


def load_baseline(scenario, cfg):
    if not scenario or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in scenario):
        raise ValueError("Invalid scenario name")
    path=OUT/f"baseline_{scenario}.csv"
    frame=pd.read_csv(path)
    if len(frame)!=cfg["expected_intervals"] or not set(FIELDS).issubset(frame.columns):
        raise ValueError("Expected 1438 baseline rows with the four frozen-facility columns")
    if not np.isfinite(frame[list(FIELDS)].to_numpy()).all() or (frame[list(FIELDS)]<0).any().any():
        raise ValueError("Nonfinite/negative baseline")
    if "time_h" in frame:
        np.testing.assert_allclose(frame.time_h,np.arange(len(frame))/12,atol=1e-10,rtol=0)
    return path,frame[list(FIELDS)].to_dict("records")


def dispatch_worker(job_path):
    from aidc.coordination.aidc.experiment_adapter import solve
    path=Path(job_path).resolve()
    if not path.is_relative_to((OUT/"grid").resolve()):
        raise ValueError("Dispatch job outside this study")
    job=read(path)
    for strategy in job["strategies"]:
        target=path.parent/f"dispatch_{strategy}.json"
        if target.exists():
            old=read(target)
            if old.get("integration",{}).get("job_sha256") != sha(path):
                raise ValueError("Stale dispatch output")
            continue
        result=solve(job["base_rows"],job["pcc_upper_mw"],job["tes_config"],job["legacy_config"],job["storage_config"],
                     dict(use_ess=True,use_tes=strategy=="joint"))
        result["integration"]=dict(job_sha256=sha(path),executable=sys.executable,
            versions={p:importlib.metadata.version(p) for p in ("numpy","scipy")},ess_q_mvar=0.)
        dump(target,result)
        print(f"{path.parent}: {strategy}: {result['status']}",flush=True)
        if result["status"] not in ("optimal","feasible_time_limit","infeasible"):
            raise RuntimeError(f"Unresolved scheduler outcome {result['status']}")


def run_case(scenario, head):
    helper=load_experiment_module("run_ieee33_representative_conditions_v1")
    config=read(ROOT/"configs/ieee33_representative_conditions_v1.json")
    cfg,integration,ref,storage,candidate,legacy,oldbase,bg,_=helper.load_case(config)
    baseline_path,base=load_baseline(scenario,cfg)
    np.testing.assert_allclose([r["it_mw"] for r in base],[r["it_mw"] for r in oldbase],atol=1e-10,rtol=0)
    if scenario=="baseline":
        np.testing.assert_allclose(pd.DataFrame(base)[list(FIELDS)],pd.DataFrame(oldbase)[list(FIELDS)],atol=1e-10,rtol=0)
    out=OUT/"grid"/scenario/f"head_{head:g}"
    out.mkdir(parents=True,exist_ok=True)
    input_hash=sha(baseline_path)
    signature=dict(baseline_sha256=input_hash,runner_sha256=sha(__file__),head_limit_mva=head,
        config_hashes={p:sha(ROOT/p) for p in ("configs/ieee33_storage_coordination_v1.json",cfg["network_reference"],cfg["storage_config"],storage["candidate_config"],candidate["legacy_config"])})
    if (out/"signature.json").exists() and read(out/"signature.json")!=signature:
        raise RuntimeError("Input/code changed: use a new output study instead of stale resume")
    dump(out/"signature.json",signature)
    if (out/"summary.json").exists():
        existing=read(out/"summary.json")
        if existing["passed"]:
            print(f"Already complete {scenario} {head}",flush=True)
            return existing
    protected=integration.protected_files(cfg,storage,candidate)
    dump(out/"protected_files_before.json",protected)
    alpha=bg[cfg["background_scenario"]+"_scale"].to_numpy(float)
    np.testing.assert_allclose(alpha.max()*3.715,3.715,atol=1e-10)
    bounds=instantaneous_bounds(base,candidate["tes"],legacy,storage["ess"],storage["cop"],cfg["facility_lagging_pf"])
    p0=np.array([b["no_storage_pcc_mw"] for b in bounds])
    q0=p0*facility_tangent(cfg["facility_lagging_pf"])
    trusted=helper.make_evaluator(ref,head)
    fast=FixedPQNetwork(trusted)
    started=time.perf_counter()
    preflight=[]
    for a in (float(alpha.min()),float(alpha.max())):
        for p in (0.,25.,50.):
            for q in (0.,8.):
                result,_=compare_points(fast,trusted,a,p,q)
                preflight.append(result)
    if not all(r["passed"] for r in preflight):
        raise RuntimeError("Fast AC solver failed initial pandapower comparisons")
    dump(out/"fast_solver_preflight.json",preflight)
    boundary=out/"boundary_audit.json.gz"
    if boundary.exists():
        with gzip.open(boundary,"rt",encoding="utf-8") as f: bundle=json.load(f)
    else:
        def progress(done,total,row):
            if done==1 or done%120==1 or done==total:
                print(f"{scenario} {head:g} fast limits {done}/{total} ({time.perf_counter()-started:.1f}s)",flush=True)
            dump(out/"run_status.json",dict(stage="limits",completed_intervals=done,total_intervals=total,complete=False))
        bundle=calculate_storage_limits(fast,alpha,bg.aidc_timestamp_utc.tolist(),bounds,
            search=cfg["search"],step_s=cfg["step_s"],numerical_margin_mw=cfg["numerical_margin_mw"],
            q_fractions=cfg["q_fractions"],progress=progress)
        with gzip.open(boundary,"wt",encoding="utf-8") as f: json.dump(bundle,f,ensure_ascii=False,allow_nan=False)
    caps=np.array([r["pcc_upper_mw"] for r in bundle["rows"]])
    frame=pd.DataFrame(bounds)
    frame["time_h"]=bg.time_h
    frame["timestamp_utc"]=bg.aidc_timestamp_utc
    frame["background_scale"]=alpha
    frame["pcc_upper_mw"]=caps
    frame.to_csv(out/"limits_5min.csv",index=False,encoding="utf-8-sig")
    # Every no-storage and candidate-cap point is independently checked, not
    # just a handful of samples or a single peak interval.
    qa=[]; no_storage=[]
    for k,(a,p,q) in enumerate(zip(alpha,p0,q0)):
        r,pp=compare_points(fast,trusted,a,p,q)
        qa.append(dict(interval=k,point="no_storage",**r)); no_storage.append(dict(interval=k,**pp))
        r,_=compare_points(fast,trusted,a,caps[k],bounds[k]["q_max_mvar"])
        qa.append(dict(interval=k,point="cap_qmax",**r))
        if k%360==0: print(f"{scenario} {head:g} independent AC {k+1}/{len(base)}",flush=True)
    dump(out/"fast_solver_full_comparison.json",qa)
    dump(out/"no_storage_actual_ac.json",no_storage)
    if not all(r["passed"] for r in qa): raise RuntimeError("Full-interval solver comparison failed")
    strategies=["joint"]+(["ess_only"] if head<=30 else [])
    job=dict(base_rows=base,pcc_upper_mw=caps.tolist(),tes_config=candidate["tes"],legacy_config=legacy,
             storage_config=storage,strategies=strategies)
    dump(out/"dispatch_job.json",job)
    python=dataset_root("nlr")/".venv/Scripts/python.exe"
    subprocess.run([str(python),"-B",str(Path(__file__).resolve()),"--dispatch-job",str(out/"dispatch_job.json")],cwd=ROOT,check=True)
    results={}
    for strategy in strategies:
        solution=read(out/f"dispatch_{strategy}.json")
        entry=dict(status=solution["status"],solver=solution["solver"],feasible=solution["feasible"],metrics=solution["metrics"])
        if solution["feasible"]:
            s=solution["schedule"]
            facility=np.array([r["thermal_pcc_mw"] for r in solution["rows"]])
            p,q=pcc_from_ports(facility,np.array(s["ess_charge_mw"]),np.array(s["ess_discharge_mw"]),cfg["facility_lagging_pf"])
            np.testing.assert_allclose(p,s["pcc_mw"],atol=1e-8,rtol=0)
            if strategy=="joint":
                audit,*_=integration.independent_schedule_audit(base,caps,solution,candidate["tes"],legacy,storage,bounds,cfg["facility_lagging_pf"])
                if not audit["passed"]: raise RuntimeError("Independent joint audit failed")
                entry["independent_audit"]=audit
            ac=[]
            for k,(a,pk,qk) in enumerate(zip(alpha,p,q)):
                ac.append(dict(interval=k,**trusted(float(a),float(pk),float(qk))))
                if k%720==0: print(f"{scenario} {head:g} {strategy} actual AC {k+1}/{len(base)}",flush=True)
            dump(out/f"{strategy}_actual_ac.json",ac)
            entry["grid"]=helper.summarize(ac,head)
            entry["scheduler_checks"]=solution["checks"]
            trace=pd.DataFrame(solution["rows"])
            trace["timestamp_utc"]=bg.aidc_timestamp_utc
            trace["pcc_q_mvar"]=q
            for key in ("min_voltage_pu","max_line_loading_percent","head_s_mva"):
                trace[key]=[r[key] for r in ac]
            trace.to_csv(out/f"{strategy}_schedule_ac_5min.csv",index=False,encoding="utf-8-sig")
            if not all(solution["checks"].values()) or entry["grid"]["violation_intervals"] or entry["grid"]["unresolved_intervals"]:
                raise RuntimeError(f"{strategy} failed physical AC validation")
        results[strategy]=entry
    checks=dict(protected_unchanged=all(sha(ROOT/p)==h for p,h in protected.items()),
        baseline_unchanged=sha(baseline_path)==input_hash,full_interval_solver_comparison=all(r["passed"] for r in qa),
        pq_mesh_passed=all(r["pq_mesh_passed"] for r in bundle["rows"]),
        solver_outcomes_resolved=all(r["status"] in ("optimal","feasible_time_limit","infeasible") for r in results.values()))
    summary=dict(scenario=scenario,head_limit_mva=head,intervals=len(base),duration_h=len(base)/12,
        no_storage=helper.summarize(no_storage,head),
        caps=dict(min_mw=float(caps.min()),max_mw=float(caps.max()),mean_mw=float(caps.mean()),
                  minimum_no_storage_headroom_mw=float((caps-p0).min())),strategies=results,
        fast_solver_max_errors={k:max(r["errors"][k] for r in qa) for k in qa[0]["errors"]},
        checks=checks,passed=all(checks.values()),runtime_s=time.perf_counter()-started,
        limits="Finite P/Q mesh is not a continuous feasibility proof; all feasible dispatch points use pandapower AC replay. Fixed-point solver only accelerates the same frozen AC network and is checked at every baseline/cap point.",
        study_scope="TUD-informed pump sensitivity, not calibrated AIDC or thermal-state validation. Same 1438 intervals, background peak3.715MW, ESSQ0, facilityPF0.98, energy objective, perfect foresight, original storage and SOC limits.")
    dump(out/"summary.json",summary)
    dump(out/"run_status.json",dict(stage="complete",complete=summary["passed"]))
    print(f"COMPLETE {scenario} {head:g}: no-storage {summary['no_storage']['violation_h']:.4f}h; "+", ".join(f"{k}={v['status']}" for k,v in results.items()),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario")
    parser.add_argument("--heads",nargs="+",type=float,default=[40.,30.,29.5])
    parser.add_argument("--dispatch-job",type=Path)
    args=parser.parse_args()
    if args.dispatch_job:
        dispatch_worker(args.dispatch_job)
        return
    if not args.scenario: parser.error("--scenario required")
    if any(h not in (40.,30.,29.5) for h in args.heads): raise ValueError("Predeclared head scenarios only")
    for head in args.heads: run_case(args.scenario,head)


if __name__=="__main__": main()
