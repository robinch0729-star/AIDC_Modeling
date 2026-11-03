"""Shared PCC-cap metrics with the existing 1e-7 MW excess threshold."""

import numpy as np


def cap_metrics(power, cap, dt):
    power, cap = np.asarray(power), np.asarray(cap)
    excess = np.maximum(power-cap, 0.)
    return {'pcc_peak_mw': float(power.max()), 'pcc_energy_mwh': float(power.sum()*dt),
            'cap_excess_max_mw': float(excess.max()),
            'cap_excess_duration_h': float(np.count_nonzero(excess > 1e-7)*dt),
            'cap_excess_integral_mwh': float(excess.sum()*dt)}
