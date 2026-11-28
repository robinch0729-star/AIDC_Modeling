"""Add a divisible, one-hour firm flexibility bid to the unchanged dispatch MILP.

The inner solve is the participation branch. At q=0 its baseline ceilings can
still restrict the schedule. The caller explicitly compares with the frozen
unrestricted no-service optimum as the other (decline) branch. Only the net
bound in the returned evidence certifies the rewarded optimization.
"""
from contextlib import contextmanager
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, hstack, vstack

import aidc.coordination.aidc.economic_ess_tes_scheduler as kernel


@contextmanager
def firm_block(base_mw, cap_mw, start, stop, max_mw, reward_krw_per_kwh, dt_h):
    """Yield solve evidence; use original *physical* caps in the enclosed kernel call.

    q is MW delivered in every accepted interval. The objective expressed in
    thousand KRW is original dispatch cost minus rate * event_hours * q.
    Baseline electricity cost independent of dispatch is excluded from both
    objectives, so reported net bounds are variable increments, not total bills.
    """
    base, cap = (np.asarray(x, dtype=float) for x in (base_mw, cap_mw))
    n = len(base)
    if (base.shape != (n,) or cap.shape != (n,) or not np.isfinite(base).all()
            or not np.isfinite(cap).all() or not 0 <= start < stop <= n
            or not all(np.isfinite([max_mw, reward_krw_per_kwh, dt_h]))
            or max_mw <= 0 or reward_krw_per_kwh < 0 or dt_h <= 0):
        raise ValueError('Invalid firm-block inputs')
    m = stop - start
    hours = dt_h * m
    evidence = {}

    def optimize(c, *, integrality, bounds, constraints, options):
        if evidence:
            raise RuntimeError('A firm_block context is limited to one optimization')
        if len(c) != 8*n+2 or constraints.A.shape != (8*n, len(c)):
            raise RuntimeError('Economic kernel layout changed; review PCC row mapping')
        # Row 7 in each eight-row bin is -P0 <= A·x <= physical_cap - P0.
        # Check both this identity and the exact storage port columns affected.
        pcc_idx = 8*np.arange(n)+7
        np.testing.assert_allclose(constraints.ub[pcc_idx]-constraints.lb[pcc_idx],
                                   cap, atol=1e-8, rtol=0)
        block = csc_matrix(constraints.A[pcc_idx[start:stop], :])
        csr = block.tocsr()
        for j, k in enumerate(range(start, stop)):
            cols = csr.indices[csr.indptr[j]:csr.indptr[j+1]]
            vals = csr.data[csr.indptr[j]:csr.indptr[j+1]]
            np.testing.assert_array_equal(cols, [k, n+k, 4*n+1+k, 5*n+1+k])
            if not (vals[0] > 0 > vals[1] and vals[2] == 1 and vals[3] == -1):
                raise RuntimeError('Original kernel PCC sign convention changed')
        # In every requested interval P0 + A*x + q <= frozen_baseline.
        a = vstack((hstack((constraints.A, csc_matrix((8*n, 1)))),
                    hstack((block, csc_matrix(np.ones((m, 1)))))), format='csc')
        con = LinearConstraint(a,
            np.r_[constraints.lb, np.full(m, -np.inf)],
            np.r_[constraints.ub, base[start:stop] + constraints.lb[pcc_idx[start:stop]]])
        coef = np.r_[c, -reward_krw_per_kwh * hours]
        lo, hi = np.r_[bounds.lb, 0.], np.r_[bounds.ub, max_mw]
        ints = np.r_[integrality, 0].astype(np.uint8)
        raw = milp(coef, integrality=ints, bounds=Bounds(lo, hi),
                   constraints=con, options=dict(options))
        if raw.status != 0 or raw.x is None or not np.isfinite(raw.mip_dual_bound):
            raise RuntimeError(f'Firm-block MILP has no certified optimum: {raw.message}')
        # Remove tolerance-level integer/port leakage exactly as in the archive,
        # but leave q FREE during the fixed-mode LP. Check against original MIP
        # dual, rather than claiming LP optimality alone certifies the contract.
        net_dual = float(raw.mip_dual_bound)
        raw_inc = float(raw.fun)
        modes = ints.astype(bool)
        if modes.sum() != 2*n:
            raise RuntimeError('Unexpected number of binary modes')
        lo[modes] = hi[modes] = np.rint(raw.x[modes])
        for mode, charge, discharge in ((3*n+1, 0, n), (7*n+2, 4*n+1, 5*n+1)):
            if not np.all(modes[mode:mode+n]):
                raise RuntimeError('Kernel storage mode layout changed')
            charging = hi[mode:mode+n].astype(bool)
            hi[charge:charge+n][~charging] = 0.
            hi[discharge:discharge+n][charging] = 0.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning, message='Unrecognized options detected.*')
            fixed = milp(coef, bounds=Bounds(lo, hi), constraints=con,
                         options={'primal_feasibility_tolerance': 1e-10,
                                  'dual_feasibility_tolerance': 1e-10, 'presolve': True})
        if fixed.status != 0 or fixed.x is None:
            raise RuntimeError('Fixed-mode, continuous-q physical polish failed')
        q = float(fixed.x[-1]); x = fixed.x[:-1]
        pr = float(fixed.fun)
        gap = (pr-net_dual)*1000.
        if not np.isfinite(gap) or abs(gap) > .01 or not -1e-9 <= q <= max_mw+1e-9:
            raise RuntimeError(f'Firm-block dual or quantity sanity failed: gap={gap} KRW, q={q} MW')
        rel = base[start:stop] + constraints.lb[pcc_idx[start:stop]] - block @ x
        if np.min(rel) < q-1e-8:
            raise RuntimeError('Physical event delivery is below accepted block')
        revenue = q * hours * reward_krw_per_kwh # thousand KRW
        cost = float(np.dot(c, x))
        np.testing.assert_allclose(cost - revenue, pr, atol=1e-8, rtol=0)
        evidence.update(accepted_mw=q, event_hours=float(hours), credited_kwh=q*hours*1000.,
            revenue_krw=revenue*1000., reward_krw_per_kwh=float(reward_krw_per_kwh),
            net_dual_increment_krw=net_dual*1000., net_primal_increment_krw=pr*1000.,
            raw_net_incumbent_increment_krw=raw_inc*1000., absolute_gap_krw=abs(gap),
            signed_net_primal_minus_global_dual_krw=gap, global_mip_status=int(raw.status),
            minimum_actual_reduction_mw=float(np.min(rel)), fixed_binaries=int(modes.sum()),
            physical_objective_increment_krw=cost*1000., accepted_gap_tolerance_krw=.01,
            scope='participation branch; compare with unrestricted no-service baseline to permit refusal',
            stripped_kernel_bound_basis='net dual plus accepted-block reward; conditional on accepted q')
        # The original kernel verifies only electricity + wear. For that replay
        # return physical objective and its fixed-q lower bound (NOT globally
        # unconditional physical bound). Preserve the true net dual above.
        raw.x, raw.fun = x, cost
        raw.mip_dual_bound = net_dual + revenue
        raw.mip_gap = max(0., gap/1000.)/max(abs(cost), 1e-12)
        return raw

    with patch.object(kernel, 'milp', optimize):
        yield evidence
