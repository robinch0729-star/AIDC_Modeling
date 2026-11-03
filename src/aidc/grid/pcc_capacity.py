"""Conditional single-PCC AC import boundaries, not a full operating envelope.

Search a sampled feasible prefix and refine its first physical boundary. An
unresolved load flow is never reported as physical infeasibility or zero MW.
"""
from __future__ import annotations

import math


def reactive_power(p_mw, policy):
    """Return Q for an explicitly declared slice through the P-Q feasible set."""
    if not math.isfinite(p_mw) or p_mw < 0:
        raise ValueError("Import must be finite and nonnegative")
    if policy["mode"] == "fixed_facility_pf":
        pf = float(policy["pf"])
        if not math.isfinite(pf) or not 0 < pf <= 1:
            raise ValueError("Invalid lagging power factor")
        return p_mw * math.tan(math.acos(pf))
    if policy["mode"] == "fixed_q":
        q = float(policy["q_mvar"])
        if not math.isfinite(q):
            raise ValueError("Invalid fixed Q")
        return q
    raise ValueError("Unknown reactive-power policy")


def limiting_constraints(point):
    result = []
    if point.get("under_voltage_buses"):
        result.append("voltage_lower")
    if point.get("over_voltage_buses"):
        result.append("voltage_upper")
    if point.get("overloaded_branches"):
        result.append("line_current")
    if point.get("head_overloaded"):
        result.append("head_apparent_power")
    return result


def find_import_limit(evaluate, *, upper_mw=50.0, coarse_step_mw=5.0,
                      tolerance_mw=0.001):
    """Bracket a boundary using evaluate(P) -> converged/feasible diagnostics.

    The result is conditional on the evaluator's Q rule and operating branch.
    Coarse prefix checks are evidence, not a global monotonicity proof. A search
    ceiling is right censoring, not the network's maximum import capacity.
    """
    values = (upper_mw, coarse_step_mw, tolerance_mw)
    if not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("Search parameters must be finite and positive")
    if tolerance_mw >= coarse_step_mw:
        raise ValueError("Tolerance must be smaller than coarse step")
    cache = {}

    def point(p):
        if p not in cache:
            cache[p] = dict(evaluate(float(p)), tested_p_mw=float(p))
        return cache[p]

    def state(r):
        if not r.get("converged") or r.get("failure"):
            return "unresolved"
        return "feasible" if r["feasible"] else "infeasible"

    base = dict(pcc_upper_mw=None, first_infeasible_mw=None,
                verified_lower_bound_mw=None, limiting_constraints=[],
                tolerance_mw=tolerance_mw, search_upper_mw=upper_mw)
    origin = point(0.0)
    if state(origin) != "feasible":
        return dict(base, status="origin_" + state(origin), origin=origin,
                    evaluations=len(cache), coarse_scan=[origin])
    count = math.ceil(upper_mw / coarse_step_mw)
    scan = [point(min(j * coarse_step_mw, upper_mw)) for j in range(count + 1)]
    states = [state(r) for r in scan]
    base.update(origin=origin, coarse_scan=scan)
    # Do not refine across an observed re-entry into feasibility.
    seen_nonfeasible = False
    for s in states:
        if seen_nonfeasible and s == "feasible":
            return dict(base, status="nonprefix_or_unresolved_scan", evaluations=len(cache))
        seen_nonfeasible |= s != "feasible"
    if all(s == "feasible" for s in states):
        return dict(base, status="search_upper_reached", verified_lower_bound_mw=upper_mw,
                    last_feasible=scan[-1], evaluations=len(cache))
    j = next(j for j, s in enumerate(states) if s != "feasible")
    lo, hi = scan[j-1]["tested_p_mw"], scan[j]["tested_p_mw"]
    if states[j] == "unresolved":
        return dict(base, status="unresolved_boundary", verified_lower_bound_mw=lo,
                    last_feasible=point(lo), unresolved_point=point(hi), evaluations=len(cache))
    while hi - lo > tolerance_mw:
        mid = (lo + hi) / 2
        s = state(point(mid))
        if s == "unresolved":
            return dict(base, status="unresolved_boundary", verified_lower_bound_mw=lo,
                        last_feasible=point(lo), unresolved_point=point(mid), evaluations=len(cache))
        if s == "feasible":
            lo = mid
        else:
            hi = mid
    return dict(base, status="bounded", pcc_upper_mw=lo,
                first_infeasible_mw=hi, verified_lower_bound_mw=lo,
                last_feasible=point(lo), first_infeasible=point(hi),
                limiting_constraints=limiting_constraints(point(hi)),
                evaluations=len(cache), bracket_width_mw=hi-lo)


class ACOperatingPoint:
    """Evaluate a frozen network while varying background scale and PCC P/Q."""

    def __init__(self, net, background_indices, aidc_index, head_limit_mva):
        self.net = net
        self.background_indices = list(background_indices)
        self.aidc_index = aidc_index
        self.head_limit_mva = head_limit_mva
        if aidc_index in self.background_indices:
            raise ValueError("AIDC must not belong to background loads")
        self.original_scaling = net.load.loc[self.background_indices, "scaling"].copy()

    def __call__(self, alpha, p_mw, q_mvar):
        from aidc.grid.time_varying import solve_fast
        if not all(math.isfinite(x) for x in (alpha, p_mw, q_mvar)) or alpha < 0 or p_mw < 0:
            raise ValueError("Invalid operating point")
        n = self.net
        n.load.loc[self.background_indices, "scaling"] = self.original_scaling * alpha
        n.load.at[self.aidc_index, "p_mw"] = p_mw
        n.load.at[self.aidc_index, "q_mvar"] = q_mvar
        n.load.at[self.aidc_index, "scaling"] = 1.0
        return dict(pcc_p_mw=float(p_mw), pcc_q_mvar=float(q_mvar),
                    background_scale=float(alpha), **solve_fast(n, self.head_limit_mva))
