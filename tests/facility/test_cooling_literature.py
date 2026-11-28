"""Unit and accounting tests for the opt-in literature cooling scenario."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from aidc.common.paths import PROJECT_ROOT
from aidc.facility import cooling_literature as literature
from aidc.facility.pcc_cooling_tes import equipment_aux, simulate, summarize, validate
from aidc.facility.tes_flexibility import pcc_from_thermal, marginal_pcc_coefficients


def config(new=True):
    filename = 'pcc_cooling_literature_v1.json' if new else 'pcc_cooling_tes_candidate_v1.json'
    return json.loads((PROJECT_ROOT / 'configs' / filename).read_text(encoding='utf-8'))


def test_declared_config_validates_and_derivation_is_not_an_empirical_fit():
    c = config()
    validate(c)
    d = literature.derive_parameters(c['plant'])
    assert d['airflow_reference_m3_s'] == pytest.approx(1865.6716417910447)
    assert d['fan_reference_mw'] == pytest.approx(2.635422889303483)
    assert d['water_pump_mw_per_mw_heat'] == pytest.approx(0.015077437141356927)
    assert d['condenser_pump_mw_per_mw_heat'] == pytest.approx(0.014292963671128107)
    assert c['status'] == 'literature_grounded_scenario_not_site_validated'


def test_hydraulic_mass_and_volumetric_forms_agree():
    p = config()['plant']
    q = 25.0
    flow = literature.water_flow_m3_s(q, p)
    c = p['literature']
    w = c['chw_pump']
    pressure = c['water_density_kg_m3'] * c['gravity_m_s2'] * w['head_m']
    electric = flow * pressure / (w['hydraulic_efficiency'] * w['motor_efficiency']) / 1e6
    assert electric == pytest.approx(q * p['water_pump_mw_per_mw_heat'])
    assert electric == pytest.approx(0.37693592853392316)


def test_zero_power_and_cubic_fan_linear_pump():
    p = config()['plant']
    assert equipment_aux(0, p) == (0, 0)
    f1, w1 = equipment_aux(10, p)
    f2, w2 = equipment_aux(20, p)
    assert f2 == pytest.approx(8 * f1)
    assert w2 == pytest.approx(2 * w1)
    reference_fan, _ = equipment_aux(p['design_cooling_mw_th'], p)
    assert reference_fan == pytest.approx(p['fan_variable_mw'])


def test_reference_coefficient_changes_require_regeneration():
    c = config()
    c['plant']['literature']['chw_pump']['head_m'] += 1
    with pytest.raises(ValueError, match='inconsistent'):
        validate(c)


@pytest.mark.parametrize('key,value', [('delta_t_k', 0), ('head_m', -1),
                                      ('hydraulic_efficiency', 1.1), ('motor_efficiency', float('nan'))])
def test_invalid_hydraulic_inputs(key, value):
    args = dict(water_cp_j_kg_k=4184, delta_t_k=5, head_m=20,
                hydraulic_efficiency=.7, motor_efficiency=.9)
    args[key] = value
    with pytest.raises(ValueError):
        literature.hydraulic_coefficient(**args)


def test_legacy_path_is_unmodified_and_ambient_default_preserves_shape():
    c = config(False)
    q = 12.3
    p = c['plant']
    assert equipment_aux(q, p) == (p['fan_base_mw'] + p['fan_variable_mw'] * (q / 25) ** 3,
                                   p['water_pump_base_mw'] + p['water_pump_variable_mw'] * (q / 25) ** 3)
    it = np.linspace(16, 19, 60)
    old = simulate(it, c)
    explicit = copy.deepcopy(c)
    explicit['plant']['equipment_model'] = 'legacy_cubic'
    pd.testing.assert_frame_equal(old, simulate(it, explicit), check_exact=True)
    assert 'ambient_c' not in old
    ambient = simulate(it, c, ambient_c=30)
    pd.testing.assert_frame_equal(old, ambient.drop(columns='ambient_c'), check_exact=True)


def test_forward_model_matches_unchanged_scheduler_boundary():
    c = config()
    frame = simulate(np.linspace(16, 20, 60), c)
    gains = marginal_pcc_coefficients(c, c['plant']['cop'], .01)
    for _, row in frame.iloc[::15].iterrows():
        base = row.to_dict()
        idle = pcc_from_thermal(base, 0, 0, c, c['plant']['cop'], .01)
        assert idle['pcc_mw'] == pytest.approx(row.pcc_mw, abs=1e-10)
        for rate in (.5, 1.5, 3.0):
            discharge = pcc_from_thermal(base, 0, rate, c, c['plant']['cop'], .01)
            charge = pcc_from_thermal(base, rate, 0, c, c['plant']['cop'], .01)
            assert idle['pcc_mw'] - discharge['pcc_mw'] == pytest.approx(rate * gains['reduction_mwe_per_mwth'])
            assert charge['pcc_mw'] - idle['pcc_mw'] == pytest.approx(rate * gains['increase_mwe_per_mwth'])


def test_all_baseline_balances_and_thermal_limits():
    c = config()
    frame = simulate(np.linspace(16, 20, 360), c)
    summary = summarize(frame, c, False)
    assert summary['feasible_within_declared_checks']
    assert max(summary['max_abs_balances'].values()) < 1e-9
    assert frame.chiller_mw_th.max() < 26
    assert frame.thermal_control_shortfall_mw_th.max() < 1e-10
    assert set(frame.ambient_c) == {30.0}


def test_array_ambient_is_input_not_cop_or_tower_fit():
    c = config()
    it = np.full(60, 18.)
    constant = simulate(it, c)
    repeated = simulate(it, c, ambient_c=np.full(60, 30.))
    pd.testing.assert_frame_equal(constant, repeated, check_exact=True)
    cold = simulate(it, c, ambient_c=np.linspace(-3, 10, 60))
    assert cold.pcc_mw.mean() < constant.pcc_mw.mean()
    np.testing.assert_allclose(cold.chiller_mw_th / cold.chiller_mw, 5, atol=1e-10)
    np.testing.assert_allclose(cold.tower_fan_mw / cold.heat_rejection_mw_th, .015, atol=1e-10)
    assert cold.water_balance_mw_th.abs().max() < 1e-9
    assert cold.room_balance_mwh_th.abs().max() < 1e-9


@pytest.mark.parametrize('ambient', [[1, 2], float('nan'), np.ones((60, 1))])
def test_bad_ambient_inputs_rejected(ambient):
    with pytest.raises(ValueError, match='Ambient'):
        simulate(np.full(60, 18.), config(), ambient_c=ambient)


def test_unknown_equipment_mode_rejected():
    c = config()
    c['plant']['equipment_model'] = 'unknown'
    with pytest.raises(ValueError, match='Unknown'):
        validate(c)


def test_pump_heat_fraction_cannot_silently_change():
    c = config()
    c['plant']['literature']['pump_electric_heat_to_water_fraction'] = .9
    with pytest.raises(ValueError, match='heat fraction'):
        validate(c)
