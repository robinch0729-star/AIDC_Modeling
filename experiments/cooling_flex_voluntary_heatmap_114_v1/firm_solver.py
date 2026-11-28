"""Continuous voluntary firm-service quantity with full billing objective.

The unchanged physical kernel is extended by billed peak z and ONE constant
service commitment q (MW) over the event. No discretization of q is applied.
This context is outermost; ``frozen_prefix`` must be nested inside it. The
caller retains the frozen no-service baseline whenever net gain is nonpositive
within its stated monetary tolerance. Only committed q times duration is paid.

Primary objective: purchase + ESS wear + conditional demand charge - reward.
Secondary objective: smallest q within 0.001 KRW of the primary optimum. Both
objectives use global relaxation/MIP bounds plus binary-feasible witnesses.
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
                         reward_krw_per_kwh, dt_h, *,
                         profit_tie_tolerance_krw=.001,
                         quantity_tolerance_mw=1e-7):
    """Drop-in combined-solver API, restricted to voluntary ``min_service=0``.

    All objective coefficients are thousand KRW. The returned evidence is the
    authoritative net-cost certificate; the physical kernel replays only its
    original purchase+wear portion. Baseline is feasible at q=0 and requires no
    relaxed network constraint, but the caller still explicitly keeps the
    frozen baseline if the profit is zero within numerical tolerance.
    """
    base, caps = np.asarray(baseline_mw, float), np.asarray(caps_mw, float)
    groups = np.asarray(blocks)
    n = len(base)
    values = [floor_mw, demand_rate, min_service_mw, max_service_mw,
              reward_krw_per_kwh, dt_h, profit_tie_tolerance_krw,
              quantity_tolerance_mw]
    if (base.shape != (n,) or caps.shape != (n,) or not np.isfinite(base).all()
            or not np.isfinite(caps).all() or not np.isfinite(values).all()
            or floor_mw < 0 or demand_rate <= 0 or dt_h <= 0
            or reward_krw_per_kwh < 0 or min_service_mw != 0
            or max_service_mw <= 0 or not 0 <= start < stop <= n
            or not 0 <= profit_tie_tolerance_krw <= .005
            or not 0 < quantity_tolerance_mw <= 1e-6):
        raise ValueError('Invalid voluntary billing/service input')
    if (groups.ndim != 2 or groups.shape[1] != 3 or not len(groups)
            or not np.issubdtype(groups.dtype, np.integer)
            or groups.min() < 0 or groups.max() >= n
            or np.any(np.diff(groups, axis=1) != 1)
            or np.unique(groups).size != groups.size):
        raise ValueError('Billing blocks must be non-overlapping five-minute triplets')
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
        physical_rows = hstack([constraints.A, csc_matrix((8*n,2))])
        billing_rows = hstack([w@ports, csc_matrix(-np.ones((m,1))), csc_matrix((m,1))])
        service_rows = hstack([ports[start:stop], csc_matrix((e,1)), csc_matrix(np.ones((e,1)))])
        a = vstack([physical_rows, billing_rows, service_rows], format='csc')
        con = LinearConstraint(a,
            np.r_[constraints.lb, np.full(m+e, -np.inf)],
            np.r_[constraints.ub, floor_mw-w@p0, base[start:stop]-p0[start:stop]])
        coef = np.r_[c, demand_rate, -reward_krw_per_kwh*event_hours]
        lo = np.r_[bounds.lb, 0., 0.]
        hi = np.r_[bounds.ub, np.inf, max_service_mw]
        ints = np.r_[integrality, 0, 0].astype(np.uint8)
        modes = ints.astype(bool)
        if modes.sum() != 2*n:
            raise RuntimeError('Unexpected storage mode count')
        lp_options = dict(presolve=True, primal_feasibility_tolerance=1e-10,
                          dual_feasibility_tolerance=1e-10, ipm_optimality_tolerance=1e-10)

        def lp(objective, constraint, low, high):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
                return milp(objective, bounds=Bounds(low, high), constraints=constraint, options=lp_options)

        def fix_modes(x, round_binary=False):
            low, high = lo.copy(), hi.copy()
            for mode, charge, discharge in ((3*n+1, 0, n), (7*n+2, 4*n+1, 5*n+1)):
                if not np.all(modes[mode:mode+n]):
                    raise RuntimeError('Unexpected mode columns')
                charging = (np.rint(x[mode:mode+n]).astype(bool) if round_binary
                            else x[charge:charge+n] > x[discharge:discharge+n])
                charging &= hi[mode:mode+n] > .5
                low[mode:mode+n] = high[mode:mode+n] = charging
                high[charge:charge+n][~charging] = 0.
                high[discharge:discharge+n][charging] = 0.
            return low, high

        def certified(objective, constraint, tolerance, label):
            relaxation = lp(objective, constraint, lo, hi)
            if not relaxation.success or relaxation.status != 0:
                raise RuntimeError(f'{label} relaxation failed: {relaxation.message}')
            lower = float(relaxation.fun)
            fixed = lp(objective, constraint, *fix_modes(relaxation.x))
            path, nodes = 'LP global lower bound + fixed-mode feasible witness', 0
            if (not fixed.success or fixed.x is None
                    or abs(float(objective@fixed.x)-lower) > tolerance):
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
                    exact = milp(objective, integrality=ints, bounds=Bounds(lo, hi), constraints=constraint,
                        options={**options, 'mip_rel_gap': 1e-12,
                                 'mip_abs_gap': min(tolerance/10, 1e-9)})
                if exact.x is None or not np.isfinite(getattr(exact, 'mip_dual_bound', np.nan)):
                    raise RuntimeError(f'{label} MILP failed: {exact.message}')
                lower = max(lower, float(exact.mip_dual_bound))
                nodes = int(exact.mip_node_count or 0)
                fixed = lp(objective, constraint, *fix_modes(exact.x, True))
                path = 'MILP global lower bound + fixed-mode feasible witness'
            if not fixed.success or fixed.x is None:
                raise RuntimeError(f'{label} fixed-mode solve failed')
            gap = float(objective@fixed.x)-lower
            if abs(gap) > tolerance:
                raise RuntimeError(f'{label} optimum not certified: {gap=} {tolerance=}')
            return fixed.x, lower, gap, path, nodes

        # Minimize net bill first, with a 0.01 KRW absolute global certificate.
        primary, lower_bound, primary_gap, path, nodes = certified(coef, con, .01/1000, 'Primary net cost')
        primary_primal = float(coef@primary)
        tie_ceiling = primary_primal + profit_tie_tolerance_krw/1000
        tie_con = LinearConstraint(vstack([a, csc_matrix(coef.reshape(1, -1))], format='csc'),
                                   np.r_[con.lb, -np.inf], np.r_[con.ub, tie_ceiling])
        tie_coef = np.zeros_like(coef)
        tie_coef[-1] = 1.
        x, qlower, qgap, tie_path, tie_nodes = certified(tie_coef, tie_con, quantity_tolerance_mw,
                                                       'Minimum-quantity tie-break')
        gap = float((coef@x-lower_bound)*1000)
        violation = max(0., float(np.max(con.lb-a@x)), float(np.max(a@x-con.ub)),
                        float(np.max(lo-x)), float(np.max(x-hi)),
                        float(np.max(np.abs(x[modes]-np.rint(x[modes])))),
                        float(coef@x-tie_ceiling))
        if abs(gap) > .02 or violation > 1e-8:
            raise RuntimeError(f'Voluntary optimum not certified: {gap=} {violation=}')
        q = float(x[-1])
        if q < -1e-9 or q > max_service_mw+1e-9:
            raise RuntimeError(f'Invalid optimized voluntary quantity {q}')
        pcc = p0+ports@x[:-2]
        meter = float(np.max(w@pcc))
        billed = max(floor_mw, meter)
        increment = demand_rate*(billed-floor_mw)
        revenue = reward_krw_per_kwh*q*event_hours
        physical = float(c@x[:-2])
        np.testing.assert_allclose(physical+increment-revenue, coef@x, rtol=0, atol=1e-8)
        evidence.update(accepted_mw=q, credited_kwh=q*event_hours*1000,
            revenue_krw=revenue*1000, event_hours=event_hours,
            reward_krw_per_kwh=reward_krw_per_kwh, minimum_service_mw=0.,
            maximum_service_mw=max_service_mw,
            minimum_actual_delivery_mw=float(np.min(base[start:stop]-pcc[start:stop])),
            meter_peak_mw=meter, billed_peak_mw=billed, floor_mw=floor_mw,
            demand_charge_krw=billed*demand_rate*1000,
            incremental_demand_charge_krw=increment*1000,
            net_objective_excluding_constants_krw=float(coef@x*1000),
            global_lower_bound_excluding_constants_krw=lower_bound*1000,
            omitted_constants='no-storage energy purchase + demand charge on external floor',
            absolute_gap_krw=abs(gap), absolute_gap_tolerance_krw=.02,
            primary_absolute_gap_krw=abs(primary_gap)*1000,
            primary_optimal_quantity_mw=float(primary[-1]),
            primary_net_objective_excluding_constants_krw=primary_primal*1000,
            profit_tie_tolerance_krw=profit_tie_tolerance_krw,
            tie_quantity_global_lower_bound_mw=qlower,
            tie_quantity_absolute_gap_mw=abs(qgap),
            tie_quantity_tolerance_mw=quantity_tolerance_mw,
            tie_certificate_method=tie_path,
            tie_policy='Minimum continuous commitment within stated absolute KRW tolerance of primary optimum',
            maximum_constraint_violation=violation, certificate_method=path,
            solver='HiGHS via scipy.optimize.milp', fixed_binary_count=int(modes.sum()),
            continuous_quantity=True, quantity_grid=None,
            refusal_scope='Caller keeps frozen baseline for net gain <= numerical monetary tolerance')
        conditional_physical_bound = lower_bound-increment+revenue
        return OptimizeResult(x=x[:-2], fun=physical, status=0, success=True, message=path,
            mip_node_count=nodes+tie_nodes, mip_dual_bound=conditional_physical_bound,
            mip_gap=max(0., gap/1000)/max(abs(physical), 1e-9))

    with patch.object(kernel, 'milp', optimize):
        yield evidence
