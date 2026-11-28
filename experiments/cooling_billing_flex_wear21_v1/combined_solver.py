"""Demand-charge + optional firm service extension of the frozen dispatch MILP.

Both added variables are continuous: z is billed MW above the external floor,
q is one constant service MW commitment in every event bin. Physical ESS/TES
binary modes, efficiency, port limits and SOC constraints remain unchanged.
All objective coefficients use thousand KRW, as in the archived kernel.
"""
from contextlib import contextmanager
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import csc_matrix, csr_matrix, hstack, vstack

import aidc.coordination.aidc.economic_ess_tes_scheduler as kernel


@contextmanager
def billing_firm_service(blocks, floor_mw, demand_rate, baseline_mw, caps_mw,
                         start, stop, min_service_mw, max_service_mw,
                         reward_krw_per_kwh, dt_h):
    """Compose both additions once; do not nest prior monkeypatch wrappers.

The participation branch has P_event <= baseline-q even at q=0. The caller
also compares with unrestricted refusal (the frozen global baseline optimum).
Overdelivery is allowed but never rewarded beyond q * event duration.
"""
    base, caps = np.asarray(baseline_mw, float), np.asarray(caps_mw, float)
    groups = np.asarray(blocks)
    n = len(base)
    values = [floor_mw, demand_rate, min_service_mw, max_service_mw,
              reward_krw_per_kwh, dt_h]
    if (base.shape != (n,) or caps.shape != (n,) or not np.isfinite(base).all()
            or not np.isfinite(caps).all() or not np.isfinite(values).all()
            or floor_mw < 0 or demand_rate <= 0 or dt_h <= 0
            or reward_krw_per_kwh < 0 or not 0 <= min_service_mw <= max_service_mw
            or not 0 <= start < stop <= n):
        raise ValueError('Invalid billing/service input')
    if (groups.ndim != 2 or groups.shape[1] != 3 or not len(groups)
            or not np.issubdtype(groups.dtype, np.integer)
            or groups.min() < 0 or groups.max() >= n
            or np.any(np.diff(groups, axis=1) != 1)
            or np.unique(groups).size != groups.size):
        raise ValueError('Billing blocks must be non-overlapping 5-minute triplets')
    if abs(dt_h-1/12) > 1e-12:
        raise ValueError('This experiment uses five-minute intervals')
    event_hours = (stop-start)*dt_h
    evidence = {}

    def optimize(c, *, integrality, bounds, constraints, options):
        if evidence or len(c) != 8*n+2 or constraints.A.shape != (8*n, 8*n+2):
            raise RuntimeError('Unexpected/repeated economic kernel layout')
        ix = 8*np.arange(n)+7
        ports = csc_matrix(constraints.A[ix, :])
        p0 = -constraints.lb[ix]
        np.testing.assert_allclose(constraints.ub[ix]-constraints.lb[ix], caps, atol=1e-8, rtol=0)
        csr = ports.tocsr()
        for k in range(n):
            cols = csr.indices[csr.indptr[k]:csr.indptr[k+1]]
            vals = csr.data[csr.indptr[k]:csr.indptr[k+1]]
            np.testing.assert_array_equal(cols, [k, n+k, 4*n+1+k, 5*n+1+k])
            if not (vals[0] > 0 > vals[1] and vals[2] == 1 and vals[3] == -1):
                raise RuntimeError('Unexpected PCC signs')
        m, e = len(groups), stop-start
        w = csr_matrix((np.full(3*m, 1/3), (np.repeat(np.arange(m), 3), groups.ravel())), shape=(m,n))
        # Columns appended in order: z (above-floor billed MW), q (firm MW).
        physical_rows = hstack([constraints.A, csc_matrix((8*n,2))])
        billing_rows = hstack([w@ports, csc_matrix(-np.ones((m,1))), csc_matrix((m,1))])
        service_rows = hstack([ports[start:stop], csc_matrix((e,1)), csc_matrix(np.ones((e,1)))])
        a = vstack([physical_rows,billing_rows,service_rows],format='csc')
        con = LinearConstraint(a,
            np.r_[constraints.lb, np.full(m+e,-np.inf)],
            np.r_[constraints.ub, floor_mw-w@p0, base[start:stop]-p0[start:stop]])
        coef = np.r_[c, demand_rate, -reward_krw_per_kwh*event_hours]
        lo = np.r_[bounds.lb, 0., min_service_mw]
        hi = np.r_[bounds.ub, np.inf, max_service_mw]
        ints = np.r_[integrality, 0, 0].astype(np.uint8)
        modes = ints.astype(bool)
        if modes.sum() != 2*n:
            raise RuntimeError('Unexpected storage mode count')
        lp_options = dict(presolve=True, primal_feasibility_tolerance=1e-10,
                          dual_feasibility_tolerance=1e-10, ipm_optimality_tolerance=1e-10)
        def lp(low, high):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
                return milp(coef, bounds=Bounds(low,high), constraints=con, options=lp_options)
        relaxation = lp(lo,hi)
        if not relaxation.success or relaxation.status != 0:
            raise RuntimeError(f'Combined relaxation failed: {relaxation.message}')
        lower_bound = float(relaxation.fun)

        def fix_modes(x, round_binary=False):
            low, high = lo.copy(),hi.copy()
            for mode, charge, discharge in ((3*n+1,0,n),(7*n+2,4*n+1,5*n+1)):
                if not np.all(modes[mode:mode+n]):
                    raise RuntimeError('Unexpected mode columns')
                charging = (np.rint(x[mode:mode+n]).astype(bool) if round_binary
                            else x[charge:charge+n] > x[discharge:discharge+n])
                charging &= hi[mode:mode+n] > .5
                low[mode:mode+n] = high[mode:mode+n] = charging
                high[charge:charge+n][~charging] = 0.
                high[discharge:discharge+n][charging] = 0.
            return low,high

        fixed = lp(*fix_modes(relaxation.x))
        path, nodes = 'LP global lower bound + fixed-mode feasible witness', 0
        tolerance = .02  # absolute KRW, not a relative tolerance on a large bill
        if (not fixed.success or fixed.x is None
                or abs((fixed.fun-lower_bound)*1000) > tolerance):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
                exact = milp(coef, integrality=ints, bounds=Bounds(lo,hi), constraints=con,
                    options={**options,'mip_rel_gap':1e-12,'mip_abs_gap':1e-7})
            if exact.x is None or not np.isfinite(getattr(exact,'mip_dual_bound',np.nan)):
                raise RuntimeError(f'Combined MILP failed: {exact.message}')
            lower_bound = max(lower_bound,float(exact.mip_dual_bound))
            nodes = int(exact.mip_node_count or 0)
            fixed = lp(*fix_modes(exact.x,True))
            path = 'MILP global lower bound + fixed-mode feasible witness'
        if not fixed.success:
            raise RuntimeError('Fixed-mode solve failed')
        x = fixed.x
        gap = float((coef@x-lower_bound)*1000)
        violation = max(0.,float(np.max(con.lb-a@x)),float(np.max(a@x-con.ub)),
                        float(np.max(lo-x)),float(np.max(x-hi)),
                        float(np.max(np.abs(x[modes]-np.rint(x[modes])))))
        if abs(gap) > tolerance or violation > 1e-8:
            raise RuntimeError(f'Combined optimum not certified: {gap=} {violation=}')
        q = float(x[-1])
        pcc = p0+ports@x[:-2]
        meter = float(np.max(w@pcc))
        billed = max(floor_mw,meter)
        increment = demand_rate*(billed-floor_mw)
        revenue = reward_krw_per_kwh*q*event_hours
        physical = float(c@x[:-2])
        np.testing.assert_allclose(physical+increment-revenue,coef@x,rtol=0,atol=1e-8)
        evidence.update(accepted_mw=q,credited_kwh=q*event_hours*1000,
            revenue_krw=revenue*1000,event_hours=event_hours,
            reward_krw_per_kwh=reward_krw_per_kwh,minimum_service_mw=min_service_mw,
            maximum_service_mw=max_service_mw,minimum_actual_delivery_mw=float(np.min(base[start:stop]-pcc[start:stop])),
            meter_peak_mw=meter,billed_peak_mw=billed,floor_mw=floor_mw,
            demand_charge_krw=billed*demand_rate*1000,
            incremental_demand_charge_krw=increment*1000,
            net_objective_excluding_constants_krw=float(coef@x*1000),
            global_lower_bound_excluding_constants_krw=lower_bound*1000,
            omitted_constants='no-storage energy purchase + demand charge on external floor',
            absolute_gap_krw=abs(gap),absolute_gap_tolerance_krw=tolerance,
            maximum_constraint_violation=violation,certificate_method=path,
            solver='HiGHS via scipy.optimize.milp',fixed_binary_count=int(modes.sum()),
            refusal_scope='Compare participation optimum with frozen unrestricted no-service optimum')
        # Kernel replays purchase+wear only. Authoritative joint bound above.
        conditional_physical_bound = lower_bound-increment+revenue
        return OptimizeResult(x=x[:-2],fun=physical,status=0,success=True,message=path,
            mip_node_count=nodes,mip_dual_bound=conditional_physical_bound,
            mip_gap=max(0.,gap/1000)/max(abs(physical),1e-9))

    with patch.object(kernel,'milp',optimize):
        yield evidence
