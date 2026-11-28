"""Add a monthly billed-demand epigraph to the archived ESS/TES economic MILP.

Use the original scheduler inside the context; its thermal, AC-port, SOC and
economic-accounting checks still run unchanged. The kernel's monetary report
is the dispatch-cost component (energy + wear) only. The evidence dict from
this module is the authority for the combined, demand-inclusive solve.
"""
from contextlib import contextmanager
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import csc_matrix, csr_matrix, hstack, vstack

import aidc.coordination.aidc.economic_ess_tes_scheduler as kernel


@contextmanager
def billing_peak(blocks, prior_peak_mw, demand_rate_krw_per_kw=9810.):
    """Augment one solve. blocks: eligible, civil-clock-aligned 15-min triplets.

    Prior peak is the external effective billing floor, not necessarily last
    month's peak. Caller must separately account for incomplete windows and
    months not simulated. The objective is in thousands of KRW, so rate in
    KRW/kW/month multiplies an epigraph variable in MW directly. The constant
    monthly charge for the prior peak is omitted only during the optimization.
    """
    groups = np.asarray(blocks)
    if (groups.ndim != 2 or groups.shape[1] != 3 or not groups.shape[0]
            or not np.issubdtype(groups.dtype, np.integer)
            or np.min(groups) < 0 or np.any(np.diff(groups, axis=1) != 1)
            or np.unique(groups).size != groups.size):
        raise ValueError('Expected non-overlapping integer triplets of 5-min intervals')
    prev, rate = float(prior_peak_mw), float(demand_rate_krw_per_kw)
    if not np.isfinite([prev, rate]).all() or min(prev, rate) < 0 or rate == 0:
        raise ValueError('Invalid billing floor or monthly demand rate')
    ev = {}

    def optimize(c, *, integrality, bounds, constraints, options):
        if ev:
            raise RuntimeError('One dispatch per billing_peak context')
        n, rem = divmod(len(c)-2, 8)
        if rem or groups.max() >= n or constraints.A.shape != (8*n, 8*n+2):
            raise RuntimeError('Invalid meter blocks or changed economic-kernel layout')
        idx = 8*np.arange(n)+7
        ports = csc_matrix(constraints.A[idx, :])
        p0 = -constraints.lb[idx]
        # Column meanings and units are unmodified from the archived model.
        for start, coeff in ((0, None), (n, None), (4*n+1, 1.), (5*n+1, -1.)):
            d = ports[:, start:start+n].diagonal()
            if coeff is not None and not np.all(d == coeff):
                raise RuntimeError('Unexpected ESS/PCC signs')
            if coeff is None and not (np.all(d>0) if start==0 else np.all(d<0)):
                raise RuntimeError('Unexpected TES/PCC signs')
        m = len(groups)
        w = csr_matrix((np.full(3*m, 1/3.), (np.repeat(np.arange(m), 3), groups.ravel())),
                       shape=(m, n))
        # PCC15 = W (P0 + A_pcc*x), z >= PCC15 - prev, z >= 0.
        block = w @ ports
        rhs = prev - w @ p0
        a = vstack((hstack((constraints.A, csc_matrix((8*n, 1)))),
                    hstack((block, csc_matrix(-np.ones((m, 1)))))), format='csc')
        con = LinearConstraint(a, np.r_[constraints.lb, np.full(m, -np.inf)],
                               np.r_[constraints.ub, rhs])
        coef = np.r_[c, rate]
        lo, hi = np.r_[bounds.lb, 0.], np.r_[bounds.ub, np.inf]
        ints = np.r_[integrality, 0].astype(np.uint8)
        bm = ints.astype(bool)
        if bm.sum()!=2*n:
            raise RuntimeError('Changed number of charge/discharge modes')
        modes_def = ((3*n+1, 0, n), (7*n+2, 4*n+1, 5*n+1))
        lp_options = {'presolve':True, 'primal_feasibility_tolerance':1e-10,
                      'dual_feasibility_tolerance':1e-10, 'ipm_optimality_tolerance':1e-10}
        def lp(lower, upper):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
                return milp(coef, bounds=Bounds(lower, upper), constraints=con, options=lp_options)

        # A relaxation is a global lower bound for the original integer model.
        # Recover a physically valid integer candidate. Accept it only after
        # cent-of-won bound check and original kernel's independent replay;
        # if there is a material relaxation gap solve the actual MILP instead.
        relaxation = lp(lo, hi)
        if not relaxation.success or relaxation.status != 0:
            raise RuntimeError(f'Demand LP relaxation failed: {relaxation.message}')
        dual = float(relaxation.fun)
        tol_krw = .02
        path = 'LP global lower bound + integral mode witness'
        x = relaxation.x.copy()
        def assign_modes(x, use_binary=False):
            low, high = lo.copy(), hi.copy()
            for mode, charge, discharge in modes_def:
                if not np.all(bm[mode:mode+n]):
                    raise RuntimeError('Changed kernel mode layout')
                charging = (np.rint(x[mode:mode+n]).astype(bool) if use_binary else
                            (x[charge:charge+n] > x[discharge:discharge+n]))
                charging &= hi[mode:mode+n] > .5
                x[mode:mode+n] = charging
                low[mode:mode+n] = high[mode:mode+n] = charging
                high[charge:charge+n][~charging] = 0.
                high[discharge:discharge+n][charging] = 0.
            return low, high
        cutlo, cuthi = assign_modes(x)
        def violation(x):
            ax = a @ x
            return max(0.,float(np.max(con.lb-ax)),float(np.max(ax-con.ub)),
                       float(np.max(lo-x)),float(np.max(x-hi)))
        if violation(x) > 1e-9 or np.any(x>cuthi+1e-11):
            fixed = lp(cutlo, cuthi)
            x = fixed.x if fixed.status==0 and fixed.success else None
            path = 'LP global lower bound + fixed-mode LP'
        valid = x is not None and abs((coef@x-dual)*1000.) <= tol_krw
        nodes = 0
        if not valid:
            mip_options = {**options, 'mip_rel_gap':1e-12, 'mip_abs_gap':1e-7}
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
                exact = milp(coef, integrality=ints, bounds=Bounds(lo,hi),
                             constraints=con, options=mip_options)
            if exact.x is None or not np.isfinite(getattr(exact,'mip_dual_bound',np.nan)):
                raise RuntimeError(f'Demand MILP lacking a certified solution: {exact.message}')
            dual = max(dual, float(exact.mip_dual_bound))
            nodes = int(exact.mip_node_count or 0)
            cutlo, cuthi = assign_modes(exact.x.copy(), use_binary=True)
            fixed = lp(cutlo, cuthi)
            if not fixed.success:
                raise RuntimeError('Fixed-MILP-modes solution failed')
            x = fixed.x
            path = 'global MILP bound + fixed-mode LP'
        physical_cost = float(c @ x[:-1])
        meter = float(np.max(w @ (p0 + ports @ x[:-1])))
        billed = max(prev, meter)
        inc = rate * (billed-prev)
        prim = physical_cost + inc
        gap = (prim-dual)*1000.
        if (not np.isfinite(gap) or abs(gap)>tol_krw or violation(x)>1e-8
                or abs(x[-1]-(billed-prev))>1e-8):
            raise RuntimeError(f'Demand dispatch not certified: gap={gap} KRW, residual={violation(x)}')
        ev.update(meter_peak_mw=meter, billed_peak_mw=billed, prior_peak_mw=prev,
                  demand_rate_krw_per_kw=rate, demand_charge_krw=rate*billed*1000.,
                  incremental_demand_charge_krw=inc*1000., eligible_quarters=m,
                  absolute_gap_krw=abs(gap), signed_gap_krw=gap,
                  absolute_gap_tolerance_krw=tol_krw, certificate_method=path,
                  objective_without_constant_krw=prim*1000.,
                  global_lower_bound_without_constant_krw=dual*1000.,
                  maximum_linear_or_bound_violation=violation(x),
                  omitted_objective_constants='no-storage electricity + demand charge on prior floor')
        # Inner kernel audits component energy/wear and the physical schedule.
        # Its shifted bound is conditional on the achieved demand charge; for
        # global comparisons use the combined optimization certificate above.
        return OptimizeResult(x=x[:-1], fun=physical_cost, success=True, status=0,
            message=path, mip_node_count=nodes,
            mip_dual_bound=dual-inc, mip_gap=max(0.,gap/1000.)/max(abs(physical_cost),1e-9))

    with patch.object(kernel, 'milp', optimize):
        yield ev
