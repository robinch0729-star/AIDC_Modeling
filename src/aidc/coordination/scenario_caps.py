"""Synthetic experiment caps, NOT network-derived DSO operating envelopes.

Two entry points preserve historical v1 and v2/v3 behaviors exactly. The v1
helper inherits numpy's fill-value dtype; the v2/v3 helper normalizes cap values
to float before assigning noninteger energy-stress values. These are scenario
providers, not an implemented DSO/OPF algorithm.
"""

import numpy as np


def make_cap_legacy(s, p0, hour, coeff):
    """Historical v1 cap construction, including fill-value dtype behavior."""
    if s['type'] == 'constant':
        return np.full(len(p0), s['cap_mw'])
    cap = np.full(len(p0), s['outside_cap_mw'])
    mask = (hour >= s['start_h']) & (hour < s['end_h'])
    if s['type'] == 'time_window':
        cap[mask] = s['inside_cap_mw']
    elif s['type'] == 'energy_stress':
        cap[mask] = p0[mask]-s['thermal_discharge_required_mw_th']*coeff['reduction_mwe_per_mwth']
    else:
        raise ValueError('Unknown cap scenario')
    return cap


def make_cap(case, p0, hours, coefficients):
    """Historical v2/v3 cap construction with floating-point cap arrays."""
    spec = dict(case)
    for key in ('cap_mw', 'outside_cap_mw', 'inside_cap_mw'):
        if key in spec:
            spec[key] = float(spec[key])
    return make_cap_legacy(spec, p0, hours, coefficients)
