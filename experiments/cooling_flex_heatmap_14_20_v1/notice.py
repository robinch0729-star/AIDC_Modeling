"""Freeze executed dispatch before notice without changing the archived kernel.

Use this context *inside* ``billing_firm_service``. The intercepted call still
has the physical kernel's original column layout; the captured billing wrapper
then appends its demand-charge and firm-service variables. Bounds are tightened
only. No historical control, energy state, or original bound is relaxed.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds

import aidc.coordination.aidc.economic_ess_tes_scheduler as kernel


@contextmanager
def frozen_prefix(rows, notice_index):
    """Fix bins ``[0, notice_index)`` and boundary states ``[0, notice_index]``.

    ``rows`` is the immutable baseline DataFrame, with power and stored-energy
    columns emitted by the independently replayed physical schedule. The bin
    starting exactly at notice remains adjustable. End-of-period restoration,
    network caps and demand-charge constraints continue to apply unchanged.
    """
    n = len(rows)
    if (n < 1 or isinstance(notice_index, (bool, np.bool_))
            or not isinstance(notice_index, (int, np.integer))
            or not 0 <= notice_index <= n):
        raise ValueError('notice_index must be an integer boundary in [0, n]')
    k = int(notice_index)
    columns = ('tes_charge_mw_th', 'tes_discharge_mw_th',
               'ess_charge_mw', 'ess_discharge_mw',
               'tes_energy_start_mwh_th', 'tes_energy_end_mwh_th',
               'ess_energy_start_mwh', 'ess_energy_end_mwh')
    data = {name: np.asarray(rows[name], dtype=float).copy() for name in columns}
    if any(x.shape != (n,) or not np.isfinite(x).all() for x in data.values()):
        raise ValueError('Baseline power and state columns must be finite n-vectors')
    for name in columns[:4]:
        if np.any(data[name] < 0):
            raise ValueError(f'Negative baseline control: {name}')
    for a, b in (columns[:2], columns[2:4]):
        if np.any(data[a] * data[b] > 1e-12):
            raise ValueError('Baseline has simultaneous charging and discharging')
    states = {}
    for name, start, end in (
            ('tes', 'tes_energy_start_mwh_th', 'tes_energy_end_mwh_th'),
            ('ess', 'ess_energy_start_mwh', 'ess_energy_end_mwh')):
        if not np.allclose(data[start][1:], data[end][:-1], rtol=0, atol=1e-8):
            raise ValueError(f'Discontinuous baseline {name} energy states')
        states[name] = np.r_[data[start][0], data[end]]
    fixed = (
        (0, data['tes_charge_mw_th'][:k]),
        (n, data['tes_discharge_mw_th'][:k]),
        (4*n+1, data['ess_charge_mw'][:k]),
        (5*n+1, data['ess_discharge_mw'][:k]),
        (2*n, states['tes'][:k+1]),
        (6*n+1, states['ess'][:k+1]),
    )
    evidence = dict(
        notice_index=k, pre_notice_intervals=k,
        fixed_control_values=4*k, fixed_energy_values=2*(k+1),
        tes_energy_at_notice_mwh_th=float(states['tes'][k]),
        ess_energy_at_notice_mwh=float(states['ess'][k]),
        notice_bin_is_adjustable=k < n,
        controls_fixed_before_notice=True,
        states_fixed_through_notice_boundary=True,
        solver_calls=0, maximum_bound_roundoff_clipping=0.,
    )
    captured = kernel.milp

    def optimize(c, *, integrality, bounds, constraints, options):
        nv = 8*n+2
        if (len(c) != nv or np.asarray(integrality).shape != (nv,)
                or np.asarray(bounds.lb).shape != (nv,)
                or np.asarray(bounds.ub).shape != (nv,)
                or constraints.A.shape != (8*n, nv)):
            raise RuntimeError('Unexpected kernel layout before billing extension')
        low = np.asarray(bounds.lb, dtype=float).copy()
        high = np.asarray(bounds.ub, dtype=float).copy()
        if np.any(low > high):
            raise ValueError('Invalid original bounds')
        clipped_max = 0.
        for offset, values in fixed:
            sl = slice(offset, offset+len(values))
            # A tiny CSV/physical-replay roundoff may cross an exact endpoint.
            # Clipping is inward only: no original bound can ever be relaxed.
            if (np.any(values < low[sl]-1e-9)
                    or np.any(values > high[sl]+1e-9)):
                raise ValueError('Frozen baseline conflicts with original physical bounds')
            fixed_values = np.clip(values, low[sl], high[sl])
            if len(values):
                clipped_max = max(clipped_max, float(np.max(np.abs(fixed_values-values))))
            low[sl] = high[sl] = fixed_values
        evidence['solver_calls'] += 1
        evidence['maximum_bound_roundoff_clipping'] = clipped_max
        return captured(c, integrality=integrality,
                        bounds=Bounds(low, high), constraints=constraints,
                        options=options)

    with patch.object(kernel, 'milp', optimize):
        yield evidence
