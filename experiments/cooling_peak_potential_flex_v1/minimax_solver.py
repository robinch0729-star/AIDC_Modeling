"""Certified lexicographic peak / energy-plus-wear dispatch for the frozen kernel.

The primary objective is the largest of ALL supplied complete civil-clock
15-minute PCC averages, without a billing floor or tariff eligibility filter.
The certificate concerns the existing discrete five-minute-command model, not
an unconstrained physical or continuous-time maximum flexibility potential.
The secondary objective is the original kernel's electricity plus ESS wear
cost, conditional on the certified primary witness plus a small peak tolerance.
No physics or independent replay code in the economic kernel is replaced.
"""
from contextlib import contextmanager
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import csc_matrix, csr_matrix, hstack, vstack

import aidc.coordination.aidc.economic_ess_tes_scheduler as kernel


@contextmanager
def minimax_peak(blocks, *, peak_tolerance_mw=1e-7,
                 peak_gap_tolerance_mw=1e-7, cost_gap_tolerance_krw=.02):
    """Replace one kernel solve with two certified lexicographic stages.

    ``blocks`` must cover every complete quarter in a contiguous five-minute
    horizon. Only up to two bins at either edge may be omitted. The caller must
    verify civil-clock alignment from timestamps. These checks intentionally
    reject a tariff-eligible-only subset. The yielded dictionary is populated
    when optimization finishes; acceptance additionally requires the calling
    kernel's independent replay to pass.
    """
    groups = np.asarray(blocks)
    if (groups.ndim != 2 or groups.shape[1] != 3 or not groups.shape[0]
            or not np.issubdtype(groups.dtype, np.integer)
            or np.min(groups) < 0 or np.any(np.diff(groups, axis=1) != 1)
            or groups[0, 0] > 2
            or np.any(np.diff(groups[:, 0]) != 3)):
        raise ValueError('Expected ALL complete consecutive integer 5-minute triplets')
    peak_tol, gap_tol, cost_tol = map(float, (
        peak_tolerance_mw, peak_gap_tolerance_mw, cost_gap_tolerance_krw))
    if not np.isfinite([peak_tol, gap_tol, cost_tol]).all() or min(peak_tol, gap_tol, cost_tol) <= 0:
        raise ValueError('Certificate tolerances must be positive and finite')
    ev = {}

    def optimize(c, *, integrality, bounds, constraints, options):
        if ev:
            raise RuntimeError('One dispatch per minimax_peak context')
        n, rem = divmod(len(c)-2, 8)
        if (rem or groups.max() >= n or n-1-groups[-1, -1] > 2
                or constraints.A.shape != (8*n, 8*n+2)):
            raise RuntimeError('Incomplete meter coverage or changed economic-kernel layout')
        c = np.asarray(c, dtype=float)
        idx = 8*np.arange(n)+7
        ports = csc_matrix(constraints.A[idx, :])
        p0 = -np.asarray(constraints.lb)[idx]
        for start, coeff in ((0, None), (n, None), (4*n+1, 1.), (5*n+1, -1.)):
            diagonal = ports[:, start:start+n].diagonal()
            if coeff is not None and not np.all(diagonal == coeff):
                raise RuntimeError('Unexpected ESS/PCC signs')
            if coeff is None and not (np.all(diagonal > 0) if start == 0 else np.all(diagonal < 0)):
                raise RuntimeError('Unexpected TES/PCC signs')
        m = len(groups)
        w = csr_matrix((np.full(3*m, 1/3.),
                        (np.repeat(np.arange(m), 3), groups.ravel())), shape=(m, n))
        # PCC15 = W(P0 + A_pcc*x); the epigraph is absolute PCC, not a
        # billed increment. Its zero lower bound follows from no-export physics.
        a = vstack((hstack((constraints.A, csc_matrix((8*n, 1)))),
                    hstack((w @ ports, csc_matrix(-np.ones((m, 1)))))), format='csc')
        con = LinearConstraint(a, np.r_[constraints.lb, np.full(m, -np.inf)],
                               np.r_[constraints.ub, -w @ p0])
        lo, hi = np.r_[bounds.lb, 0.], np.r_[bounds.ub, np.inf]
        ints = np.r_[integrality, 0].astype(np.uint8)
        binary = ints.astype(bool)
        modes = ((3*n+1, 0, n), (7*n+2, 4*n+1, 5*n+1))
        if binary.sum() != 2*n or any(not np.all(binary[start:start+n]) for start, _, _ in modes):
            raise RuntimeError('Changed charge/discharge mode layout')
        peak_coef, cost_coef = np.zeros(len(c)+1), np.r_[c, 0.]
        peak_coef[-1] = 1.
        residual_tol = 1e-8
        lp_options = {'presolve': True, 'primal_feasibility_tolerance': 1e-10,
                      'dual_feasibility_tolerance': 1e-10, 'ipm_optimality_tolerance': 1e-10}

        def solve_lp(coef, lower, upper):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning,
                                        message='Unrecognized options detected.*')
                return milp(coef, bounds=Bounds(lower, upper), constraints=con, options=lp_options)

        def violation(x, lower, upper):
            if x is None or not np.isfinite(x).all():
                return float('inf')
            ax = a @ x
            return max(0., float(np.max(con.lb-ax)), float(np.max(ax-con.ub)),
                       float(np.max(lower-x)), float(np.max(x-upper)))

        def meter(x):
            return float(np.max(w @ (p0 + ports @ x[:-1])))

        def fixed_mode_witness(source, coef, lower, upper, *, use_binary=False):
            """Reoptimize every mode; never accept tiny simultaneous LP flows."""
            lower, upper = lower.copy(), upper.copy()
            chosen = []
            for mode, charge, discharge in modes:
                charging = (np.rint(source[mode:mode+n]).astype(bool) if use_binary else
                            source[charge:charge+n] > source[discharge:discharge+n])
                charging &= upper[mode:mode+n] > .5
                lower[mode:mode+n] = upper[mode:mode+n] = charging
                upper[charge:charge+n][~charging] = 0.
                upper[discharge:discharge+n][charging] = 0.
                chosen.append(charging)
            fixed = solve_lp(coef, lower, upper)
            if not fixed.success or fixed.status != 0 or fixed.x is None:
                return None
            x = fixed.x.copy()
            for (mode, charge, discharge), charging in zip(modes, chosen):
                x[mode:mode+n] = charging
                # Opposite ports are exactly zero, even if HiGHS emits a
                # feasibility-tolerance-sized value. Recheck every constraint.
                x[charge:charge+n][~charging] = 0.
                x[discharge:discharge+n][charging] = 0.
                for start in (charge, discharge):
                    flow = x[start:start+n]
                    flow[np.abs(flow) < 1e-10] = 0.
            x[-1] = meter(x)
            if violation(x, lower, upper) > residual_tol:
                return None
            return x

        def certify(coef, lower, upper, tolerance, label, *, tie_break=False):
            relaxation = solve_lp(coef, lower, upper)
            if not relaxation.success or relaxation.status != 0 or relaxation.x is None:
                raise RuntimeError(f'{label} LP relaxation failed: {relaxation.message}')
            dual = float(relaxation.fun)
            source = relaxation.x
            x = fixed_mode_witness(source, coef, lower, upper)
            method = 'LP global lower bound + fixed-mode LP witness'
            nodes = 0

            def certified(candidate):
                if candidate is None:
                    return False
                gap = float(coef @ candidate)-dual
                return (np.isfinite(gap) and abs(gap) <= tolerance
                        and violation(candidate, lower, upper) <= residual_tol)

            # A peak-only relaxation can choose arbitrary lossy simultaneous
            # cycling. Economical tie-breaking often gives an integral-mode
            # witness without weakening the primary LP lower bound.
            if tie_break and not certified(x):
                hint_hi = upper.copy()
                hint_hi[-1] = min(hint_hi[-1], dual + min(peak_tol, gap_tol)*.25)
                hint = solve_lp(cost_coef, lower, hint_hi)
                if hint.success and hint.x is not None:
                    candidate = fixed_mode_witness(hint.x, coef, lower, upper)
                    if candidate is not None and (x is None or coef @ candidate < coef @ x):
                        x = candidate
                        method = 'LP global lower bound + cost-guided fixed-mode LP witness'

            if not certified(x):
                mip_options = {**options, 'mip_rel_gap': 1e-12,
                               'mip_abs_gap': min(tolerance*.1, 1e-9),
                               'mip_feasibility_tolerance': 1e-9}
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', category=RuntimeWarning,
                                            message='Unrecognized options detected.*')
                    exact = milp(coef, integrality=ints, bounds=Bounds(lower, upper),
                                 constraints=con, options=mip_options)
                bound = getattr(exact, 'mip_dual_bound', np.nan)
                if exact.x is None or bound is None or not np.isfinite(bound):
                    raise RuntimeError(f'{label} MILP lacks a certified incumbent: {exact.message}')
                dual = max(dual, float(bound))
                nodes = int(getattr(exact, 'mip_node_count', 0) or 0)
                candidate = fixed_mode_witness(exact.x, coef, lower, upper, use_binary=True)
                if candidate is not None and (x is None or coef @ candidate < coef @ x):
                    x = candidate
                method = 'LP/MILP global lower bound + fixed-mode LP witness'
            if not certified(x):
                gap = None if x is None else float(coef @ x)-dual
                raise RuntimeError(f'{label} not certified: gap={gap}, residual={violation(x, lower, upper)}')
            value = float(coef @ x)
            return x, dict(lower_bound=dual, upper_witness=value,
                           signed_gap=value-dual, absolute_gap=abs(value-dual),
                           maximum_linear_or_bound_violation=violation(x, lower, upper),
                           certificate_method=method, mip_node_count=nodes)

        first, primary = certify(peak_coef, lo, hi, gap_tol, 'Primary peak', tie_break=True)
        peak_cap = primary['upper_witness'] + peak_tol
        second_hi = hi.copy()
        second_hi[-1] = peak_cap
        final, secondary = certify(cost_coef, lo, second_hi, cost_tol/1000., 'Secondary cost')
        achieved = meter(final)
        peak_error = max(0., achieved-peak_cap)
        if peak_error > residual_tol:
            raise RuntimeError(f'Secondary solve violates its primary peak cap by {peak_error} MW')
        physical_cost = float(c @ final[:-1])
        ev.update(
            certificate_scope='discrete_5min_controls_all_complete_civil_15min_PCC_averages',
            continuous_time_physical_maximum_claimed=False,
            billing_floor_used=False, tariff_eligibility_filter_used=False,
            complete_quarters=m, intervals=n,
            edge_bins_excluded_from_peak=[*range(int(groups[0, 0])),
                                          *range(int(groups[-1, -1])+1, n)],
            achieved_peak_mw=achieved, lexicographic_peak_tolerance_mw=peak_tol,
            maximum_linear_or_bound_violation=violation(final, lo, second_hi),
            stage1_peak=dict(
                lower_bound_mw=primary['lower_bound'], upper_witness_mw=primary['upper_witness'],
                signed_gap_mw=primary['signed_gap'], absolute_gap_mw=primary['absolute_gap'],
                absolute_gap_tolerance_mw=gap_tol,
                maximum_linear_or_bound_violation=primary['maximum_linear_or_bound_violation'],
                certificate_method=primary['certificate_method'], mip_node_count=primary['mip_node_count']),
            stage2_cost=dict(
                objective_increment_krw=physical_cost*1000.,
                lower_bound_increment_krw=secondary['lower_bound']*1000.,
                signed_gap_krw=secondary['signed_gap']*1000.,
                absolute_gap_krw=secondary['absolute_gap']*1000.,
                absolute_gap_tolerance_krw=cost_tol, conditional_peak_cap_mw=peak_cap,
                peak_cap_violation_mw=peak_error,
                maximum_linear_or_bound_violation=secondary['maximum_linear_or_bound_violation'],
                certificate_method=secondary['certificate_method'], mip_node_count=secondary['mip_node_count'],
                objective='original_energy_purchase_plus_ESS_AC_discharge_wear',
                omitted_objective_constant='no-storage electricity purchase',
                certificate_scope='global cost bound conditional on the stated primary peak cap'),
            requires_independent_kernel_replay=True)
        # The kernel's monetary bound is genuinely the secondary cost bound
        # under the stated cap, not a shifted primary peak bound.
        return OptimizeResult(
            x=final[:-1], fun=physical_cost, success=True, status=0,
            message='Certified lexicographic discrete peak then conditional energy-plus-wear cost',
            mip_node_count=primary['mip_node_count']+secondary['mip_node_count'],
            mip_dual_bound=secondary['lower_bound'],
            mip_gap=max(0., secondary['signed_gap'])/max(abs(physical_cost), 1e-9))

    with patch.object(kernel, 'milp', optimize):
        yield ev
