"""Physics regression + monetary-accounting checks for economic dispatch v1."""
import ast
import inspect

import numpy as np
import pytest

from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.bounded_ess_tes_scheduler import solve_joint_schedule
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import pcc_from_thermal


def problem(n=2):
    model = read(ROOT / 'configs/pcc_cooling_literature_v1.json')
    storage = read(ROOT / 'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    tes = read(ROOT / 'configs/pcc_tes_operating_candidate_v1.json')['tes']
    rows = [dict(it_mw=17., fan_mw=.5, water_pump_mw=.15, chiller_mw_th=18.) for _ in range(n)]
    return dict(base_rows=rows, pcc_upper_mw=50., tes_config=tes, legacy=model,
                ess_config=dict(storage['ess'], hourly_retention_fraction=1.), dt_h=1.,
                cop=5., use_ess=True, use_tes=False)


def test_flat_price_no_need_to_cycle():
    result = solve_economic_schedule(**problem(), prices_krw_per_kwh=150., degradation_krw_per_kwh=20.)
    s, m = result['solver'], result['metrics']
    assert result['optimal'] and all(result['checks'].values())
    assert m['ess_discharge_energy_mwh'] == m['ess_charge_energy_mwh'] == 0
    assert m['total_cost_krw'] == pytest.approx(150_000 * m['no_storage_pcc_energy_mwh'])
    assert s['objective_increment_krw'] == pytest.approx(0)
    assert s['total_dual_bound_krw'] == pytest.approx(m['total_cost_krw'])
    assert s['mip_gap_total'] == pytest.approx(0)


def test_two_price_battery_arbitrage_matches_closed_form_settlement():
    p = problem()
    result = solve_economic_schedule(**p, prices_krw_per_kwh=[80, 300], degradation_krw_per_kwh=20)
    m, s, dispatch = result['metrics'], result['solver'], result['schedule']
    assert result['optimal'] and all(result['checks'].values())
    np.testing.assert_allclose(dispatch['ess_charge_mw'], [1, 0], atol=1e-8)
    np.testing.assert_allclose(dispatch['ess_discharge_mw'], [0, .81], atol=1e-8)
    gross_bill = np.dot(dispatch['pcc_mw'], [80_000., 300_000.])
    deg_bill = .81 * 1000 * 20
    difference = 1000 * (80 - .81 * 300) + deg_bill
    assert m['electricity_purchase_cost_krw'] == pytest.approx(gross_bill)
    assert m['ess_degradation_cost_krw'] == pytest.approx(deg_bill)
    assert m['total_cost_krw'] == pytest.approx(gross_bill + deg_bill)
    assert s['objective_increment_krw'] == pytest.approx(difference)
    assert s['total_objective_krw'] == pytest.approx(s['objective_constant_krw'] + difference)
    assert s['total_dual_bound_krw'] == pytest.approx(s['total_objective_krw'])
    assert np.allclose(dispatch['ess_energy_mwh'][0], dispatch['ess_energy_mwh'][-1])


def test_degradation_can_cancel_arbitrage():
    result = solve_economic_schedule(**problem(), prices_krw_per_kwh=[80, 300], degradation_krw_per_kwh=250)
    assert result['optimal'] and result['metrics']['ess_discharge_energy_mwh'] == 0


def test_timevarying_thermal_bounds_and_uniform_cost_reproduce_old_energy_optimum():
    p = problem(6)
    p.update(use_ess=False, use_tes=True, dt_h=1/12, tes_charge_upper_mw_th=[3]*6)
    p0 = pcc_from_thermal(p['base_rows'][0], 0, 0, p['legacy'], p['cop'],
                          p['tes_config']['pump_mw_per_mw_th'])['pcc_mw']
    p['pcc_upper_mw'] = [p0-.15] + [p0+1] * 5
    args = dict(prices_krw_per_kwh=123., degradation_krw_per_kwh=0.)
    old = solve_joint_schedule(**p)
    new = solve_economic_schedule(**p, **args)
    assert old['optimal'] and new['optimal']
    assert new['metrics']['pcc_energy_mwh'] == pytest.approx(old['metrics']['pcc_energy_mwh'])
    assert new['metrics']['total_cost_krw'] == pytest.approx(123000 * old['metrics']['pcc_energy_mwh'])
    impossible = solve_economic_schedule(**p, **args, tes_discharge_upper_mw_th=[0, 3, 3, 3, 3, 3])
    assert impossible['status'] == 'infeasible' and impossible['schedule'] is None


@pytest.mark.parametrize('rates,deg', [([-1, 100], 0), ([12], 0), ([1, np.nan], 0),
                                        ([[10, 20]], 0), (100, -1), (100, np.inf)])
def test_input_validation(rates, deg):
    with pytest.raises(ValueError):
        solve_economic_schedule(**problem(), prices_krw_per_kwh=rates, degradation_krw_per_kwh=deg)


def test_physically_relevant_blocks_unchanged_from_previous_bounded_kernel():
    # Protect the actual optimization constraints, decisions, independent replay
    # and audit against future inadvertent divergence. Deliberately ignore
    # economic validation, objective, monetary output and new monetary checks.
    def code(function, start, stop):
        source = inspect.getsource(function)
        block = source[source.index(start):source.index(stop, source.index(start))]
        return ast.dump(ast.parse('def physics():\n' + block))
    for start, end in [
        ('    tcap, ecap =', '    objective_coeff ='),
        ('    ri, ci, values, lb, ub', '    status_names ='),
        ('    if result.status not in', '    checks = {'),
    ]:
        assert code(solve_economic_schedule, start, end) == code(solve_joint_schedule, start, end)
