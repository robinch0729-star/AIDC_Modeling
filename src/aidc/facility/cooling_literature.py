"""Literature-based aggregate fan and hydraulic pump scenario.

The equations are physical/engineering reductions; the reference inputs are
from DC Pro v3.0 Appendix D (2014), not measurements of our hypothetical AIDC.
Fan cubic scaling assumes variable flow at fixed air temperature difference.
Pump linear scaling assumes fixed water temperature difference, pressure head,
and efficiencies. These control assumptions are explicit, not universal laws
for a complete plant. Cooling-tower power remains a separately declared proxy.

All public power functions use MW thermal/electric. Hydraulic calculations use
SI units internally. Cached coefficients are validated against their source
inputs so the forward facility model and affine scheduling model agree.
"""
from __future__ import annotations

import math


CFM_PER_M3_S = 2118.880003


def _positive(name, value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def hydraulic_coefficient(*, water_cp_j_kg_k, delta_t_k, head_m,
                          hydraulic_efficiency, motor_efficiency,
                          gravity_m_s2=9.81):
    """Return MW_e/MW_th from mdot=Q/(cp*deltaT), P=mdot*g*H/eta.

    Fluid density cancels when the heat balance is written in mass flow. The
    equivalent volumetric expression is P=Vdot*delta_p/(eta_h*eta_m).
    """
    cp = _positive('water_cp_j_kg_k', water_cp_j_kg_k)
    dt = _positive('delta_t_k', delta_t_k)
    head = _positive('head_m', head_m)
    eta_h = _positive('hydraulic_efficiency', hydraulic_efficiency)
    eta_m = _positive('motor_efficiency', motor_efficiency)
    gravity = _positive('gravity_m_s2', gravity_m_s2)
    if eta_h > 1 or eta_m > 1:
        raise ValueError('Pump efficiencies cannot exceed one')
    return gravity * head / (cp * dt * eta_h * eta_m)


def derive_parameters(plant):
    """Calculate the fan reference point and both water-pump coefficients."""
    c = plant['literature']
    qref = _positive('design_cooling_mw_th', plant['design_cooling_mw_th'])
    rho = _positive('air_density_kg_m3', c['air_density_kg_m3'])
    cp_air = _positive('air_cp_j_kg_k', c['air_cp_j_kg_k'])
    dt_air = _positive('air_delta_t_k', c['air_delta_t_k'])
    sfp_inverse = _positive('fan_cfm_per_kw', c['fan_cfm_per_kw'])
    airflow = qref * 1e6 / (rho * cp_air * dt_air)
    pref = airflow * CFM_PER_M3_S / sfp_inverse / 1000
    pumps = {}
    for name in ('chw_pump', 'condenser_pump'):
        p = c[name]
        pumps[name] = hydraulic_coefficient(
            water_cp_j_kg_k=c['water_cp_j_kg_k'],
            delta_t_k=p['delta_t_k'], head_m=p['head_m'],
            hydraulic_efficiency=p['hydraulic_efficiency'],
            motor_efficiency=p['motor_efficiency'],
            gravity_m_s2=c['gravity_m_s2'])
    return {
        'airflow_reference_m3_s': airflow,
        'fan_reference_mw': pref,
        'water_pump_mw_per_mw_heat': pumps['chw_pump'],
        'condenser_pump_mw_per_mw_heat': pumps['condenser_pump'],
    }


def validate_literature_plant(plant):
    if plant.get('equipment_model') != 'literature_v1':
        raise ValueError('Expected equipment_model=literature_v1')
    derived = derive_parameters(plant)
    pairs = {
        'fan_variable_mw': 'fan_reference_mw',
        'water_pump_mw_per_mw_heat': 'water_pump_mw_per_mw_heat',
        'condenser_pump_mw_per_mw_heat': 'condenser_pump_mw_per_mw_heat',
    }
    for cached, calculated in pairs.items():
        if not math.isclose(float(plant[cached]), derived[calculated],
                            rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f'{cached} is inconsistent with literature inputs; regenerate derived values')
    if plant['fan_base_mw'] != 0:
        raise ValueError('literature_v1 fan is a zero-offset cubic model')
    if plant['water_pump_base_mw'] != 0 or plant['water_pump_variable_mw'] != 0:
        raise ValueError('Disable old water-pump cubic terms in literature_v1')
    # The existing thermal/scheduling kernel assigns all pump input to water.
    # Other heat fractions need an explicit accounting change, not a silent edit.
    if plant['literature']['pump_electric_heat_to_water_fraction'] != 1:
        raise ValueError('Current water balance requires explicit pump heat fraction=1')
    _positive('water_density_kg_m3', plant['literature']['water_density_kg_m3'])
    return derived


def equipment_aux(qcoil_mw_th, plant):
    """CRAH fan and chilled-water loop pump powers for the delivered heat load."""
    q = float(qcoil_mw_th)
    if not math.isfinite(q) or q < 0:
        raise ValueError('Cooling heat must be finite and nonnegative')
    ratio = q / plant['design_cooling_mw_th']
    return (plant['fan_variable_mw'] * ratio ** 3,
            plant['water_pump_mw_per_mw_heat'] * q)


def water_flow_m3_s(heat_mw_th, plant, circuit='chw_pump'):
    """Diagnostic aggregate flow; no claim of measured pipe/coil feasibility."""
    q = float(heat_mw_th)
    if not math.isfinite(q) or q < 0:
        raise ValueError('Heat must be finite and nonnegative')
    c = plant['literature']
    return q * 1e6 / (c['water_density_kg_m3'] * c['water_cp_j_kg_k']
                     * c[circuit]['delta_t_k'])
