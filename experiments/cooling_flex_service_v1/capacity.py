"""Bracket a sustainable, uniform PCC reduction using the *existing* physical MILP.

This does not solve twelve independent five-minute dispatches. Each candidate
calls the caller's entire-horizon scheduler (same initial/terminal states,
P/Q-derived caps, chiller, ports and binary modes). Physical upper bounds are
instantaneous relaxations only. Lower bounds always require a verified schedule;
actual-P/Q grid replay must additionally be performed by the caller.
"""
import numpy as np


def maximum_uniform_reduction(reference_import_mw, no_storage_import_mw, event_indices,
                              ess_discharge_limit_mw, tes_discharge_limit_mw_th,
                              tes_reduction_mwe_per_mwth, solve_for_target, *,
                              tolerance_mw=0.0001, verified_zero_solution=None, known_solutions=None):
    """Return (JSON certificate, solution achieving the reported lower bound).

    Callback solves with caps min(original_cap, reference_import - target)
    in the specified event, keeping original caps elsewhere. Only proven
    infeasibility (HiGHS status 2) may be used to tighten the upper bound;
    a verified time-limit incumbent can prove feasibility, not optimal cost.
    """
    ref=np.asarray(reference_import_mw,dtype=float)
    base=np.asarray(no_storage_import_mw,dtype=float)
    idx=np.asarray(event_indices)
    numerical=1e-7
    if ref.ndim!=1 or not len(ref) or ref.shape!=base.shape or np.any(~np.isfinite(ref)) or np.any(~np.isfinite(base)):
        raise ValueError("Reference and baseline must be aligned finite one-dimensional arrays")
    if (idx.ndim!=1 or idx.dtype.kind not in "iu" or not len(idx) or idx[0]<0
            or idx[-1]>=len(ref) or np.any(np.diff(idx.astype(np.int64))!=1)):
        raise ValueError("Event must be a single consecutive set of integer row indices")
    def ports(value):
        quantity=np.broadcast_to(np.asarray(value,dtype=float),ref.shape)
        if np.any(~np.isfinite(quantity)) or np.any(quantity<0):
            raise ValueError("Discharge port limit must be finite and nonnegative")
        return quantity
    coef=float(tes_reduction_mwe_per_mwth)
    if not np.isfinite(coef) or coef<0 or not np.isfinite(tolerance_mw) or tolerance_mw<10*numerical:
        raise ValueError("Invalid PCC coefficient or precision finer than independent dispatch tolerance")
    # Minimum import without considering SOC or charging restrictions, allowing
    # each device its maximum discharge afresh every interval. Non-export also binds.
    p_relaxed=np.maximum(0.,base[idx]-ports(ess_discharge_limit_mw)[idx]-coef*ports(tes_discharge_limit_mw_th)[idx])
    potential=ref[idx]-p_relaxed
    j=int(np.argmin(potential))
    if potential[j] < -numerical:
        raise ValueError("Reference is below even the optimistic full-discharge floor")
    instantaneous=max(0.,float(potential[j]))
    hi=instantaneous
    lo=None; best=None; trace=[]
    known={} if known_solutions is None else dict(known_solutions)
    if verified_zero_solution is not None: known[0.]=verified_zero_solution
    def classify(d,solution):
        nonlocal lo,hi,best
        status=solution.get("status"); code=solution.get("solver",{}).get("status_code")
        if status=="infeasible" and code==2 and not solution.get("feasible"):
            if lo is not None and d<=lo: raise ValueError("Inconsistent feasible and infeasible results")
            hi=min(hi,d); trace.append({"target_mw":d,"status":"proven_infeasible"})
            return False
        if not solution.get("feasible") or status not in ("optimal","feasible_time_limit"):
            raise RuntimeError(f"Indeterminate target {d} MW ({status}, solver {code}); no infeasibility claim")
        if not solution.get("checks") or not all(solution["checks"].values()):
            raise ValueError("Shop-floor constraints were not verified by the dispatch kernel")
        p=np.asarray(solution["schedule"]["pcc_mw"],dtype=float)
        if p.shape!=ref.shape or not np.all(np.isfinite(p)) or np.any(ref[idx]-p[idx]<d-numerical):
            raise ValueError("Returned schedule does not meet every requested PCC reduction")
        if d>hi+numerical: raise ValueError("Returned dispatch conflicts with a certified upper bound")
        trace.append({"target_mw":d,"status":"verified_feasible","minimum_realized_mw":float(np.min(ref[idx]-p[idx]))})
        if lo is None or d>lo:
            lo=d; best=solution
        return True
    for target in sorted(known):
        d=float(target)
        if not np.isfinite(d) or d<0: raise ValueError("Invalid previously solved target")
        classify(d,known[target])
    if lo is None:
        if not classify(0.,solve_for_target(0.)): raise RuntimeError("Even zero additional response is infeasible")
    if hi-lo>tolerance_mw and hi==instantaneous and hi not in known:
        classify(hi,solve_for_target(hi))
    while hi-lo>tolerance_mw:
        mid=(lo+hi)/2
        classify(mid,solve_for_target(mid))
    return dict(feasible_lower_mw=lo,upper_mw=hi,bracket_width_mw=max(0.,hi-lo),
                tolerance_mw=tolerance_mw,instantaneous_relaxed_upper_mw=instantaneous,
                instantaneous_binding_index=int(idx[j]),primal_replay_tolerance_mw=numerical,
                method="Instantaneous no-export/port upper bound plus full-horizon feasible or proven-infeasible MILPs",
                trials=trace),best
