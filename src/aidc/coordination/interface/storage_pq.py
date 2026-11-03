"""PCC accounting with unity-power-factor ESS and a lagging facility.

The 0.98 assumption belongs to the facility excluding ESS, including changes
in cooling electricity caused by TES. Q is electrical Mvar, not thermal MW.
Instantaneous bounds ignore SOC and therefore overbound feasible schedules.
"""
from __future__ import annotations

import math
import numpy as np

from aidc.facility.tes_flexibility import pcc_from_thermal, marginal_pcc_coefficients
from aidc.facility.tes_operating import validate_tes
from aidc.coordination.aidc.ess_tes_scheduler import validate_ess


def facility_tangent(pf):
    pf = float(pf)
    if not math.isfinite(pf) or not 0 < pf <= 1:
        raise ValueError('Facility lagging PF must be in (0, 1]')
    return math.tan(math.acos(pf))


def pcc_from_ports(facility_p_mw, ess_charge_mw, ess_discharge_mw, pf=.98):
    """Return import-positive P and Q; no ESS reactive-power service."""
    f, c, d = [np.asarray(x, dtype=float) for x in
               (facility_p_mw, ess_charge_mw, ess_discharge_mw)]
    if f.shape != c.shape or f.shape != d.shape:
        raise ValueError('PCC port arrays must have the same shape')
    if any(not np.isfinite(x).all() or np.any(x < -1e-9) for x in (f, c, d)):
        raise ValueError('Nonfinite or negative power port')
    if np.any(c*d > 1e-10):
        raise ValueError('Simultaneous ESS charge/discharge')
    p = f+c-d
    if np.any(p < -1e-9):
        raise ValueError('This study excludes PCC export')
    return p, f*facility_tangent(pf)


def instantaneous_bounds(base_rows, tes_config, legacy, ess_config, cop=5., pf=.98):
    """Facility Q bounds include TES rated ports and chiller headroom.

    These are not SOC-feasible multi-period flexibility offers. The rectangular
    P/Q bounds also contain unattainable combinations, intentionally.
    """
    tc, ec = validate_tes(tes_config), validate_ess(ess_config)
    tangent = facility_tangent(pf)
    pump = tc['pump_mw_per_mw_th']
    if not 0 <= pump < 1:
        raise ValueError('This bound requires 0 <= thermal pump coefficient < 1')
    capacity = float(legacy['plant']['chiller_capacity_mw_th'])
    coeff = marginal_pcc_coefficients(legacy, cop, pump)
    a, b = coeff['increase_mwe_per_mwth'], coeff['reduction_mwe_per_mwth']
    if a < 0 or b < 0:
        raise ValueError('Expected positive TES electric charge/reduction coefficients')
    bounds = []
    for k, row in enumerate(base_rows):
        heat = float(row['chiller_mw_th'])
        if not math.isfinite(heat) or not 0 <= heat <= capacity:
            raise ValueError('Baseline heat outside chiller rating')
        charge = min(tc['charge_limit_mw_th'], (capacity-heat)/(1+pump))
        discharge = min(tc['discharge_limit_mw_th'], heat/(1-pump))
        p0 = pcc_from_thermal(row, 0., 0., legacy, cop, pump)['pcc_mw']
        flo, fhi = p0-b*discharge, p0+a*charge
        bounds.append(dict(interval=k, no_storage_pcc_mw=p0,
            tes_max_charge_mw_th=charge, tes_max_discharge_mw_th=discharge,
            facility_p_min_mw=flo, facility_p_max_mw=fhi,
            q_min_mvar=flo*tangent, q_max_mvar=fhi*tangent,
            p_min_mw=max(0., flo-ec['discharge_limit_mw']),
            p_max_mw=fhi+ec['charge_limit_mw']))
    if not bounds:
        raise ValueError('Nonempty baseline required')
    return bounds
