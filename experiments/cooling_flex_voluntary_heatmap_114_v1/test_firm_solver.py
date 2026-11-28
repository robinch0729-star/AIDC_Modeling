"""Small physical problems exercise continuous quantity and voluntary refusal."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import pcc_from_thermal

SPEC = importlib.util.spec_from_file_location('voluntary_solver_tested', Path(__file__).with_name('firm_solver.py'))
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def problem():
    n = 24
    model = read(ROOT / 'configs/pcc_cooling_literature_v1.json')
    storage = read(ROOT / 'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    tes = read(ROOT / 'configs/pcc_tes_operating_candidate_v1.json')['tes']
    rows = [dict(it_mw=17., fan_mw=.5, water_pump_mw=.15, chiller_mw_th=18.) for _ in range(n)]
    ec = dict(storage['ess'], hourly_retention_fraction=1., charge_efficiency=1., discharge_efficiency=1.,
              charge_limit_mw=.37, discharge_limit_mw=.37)
    args = dict(base_rows=rows, pcc_upper_mw=np.full(n, 50.), tes_config=tes, legacy=model,
                ess_config=ec, dt_h=1/12, cop=5., use_ess=True, use_tes=False,
                prices_krw_per_kwh=np.full(n, 100.), degradation_krw_per_kwh=10.)
    p0 = pcc_from_thermal(rows[0], 0., 0., model, 5., tes['pump_mw_per_mw_th'])['pcc_mw']
    return args, np.full(n, p0), np.arange(n).reshape(-1, 3)


def solve(price, **updates):
    args, baseline, blocks = problem()
    args.update(updates)
    # A floor above any physical peak makes demand charges constant here.
    with MOD.billing_firm_service(blocks, 50., 9810., baseline, args['pcc_upper_mw'],
                                 12, 24, 0., 1., price, 1/12) as cert:
        sol = solve_economic_schedule(**args)
    assert sol['optimal'] and all(sol['checks'].values())
    assert cert['absolute_gap_krw'] <= .02
    assert cert['tie_quantity_absolute_gap_mw'] <= 1e-7
    return sol, cert, baseline


def test_profitable_continuous_quantity_not_quarter_mw_grid():
    sol, cert, baseline = solve(30.)
    assert cert['accepted_mw'] == pytest.approx(.37, abs=1e-7)
    assert cert['credited_kwh'] == pytest.approx(370., abs=1e-4)
    assert cert['revenue_krw'] == pytest.approx(11100., abs=.01)
    assert cert['continuous_quantity'] and cert['quantity_grid'] is None
    delivered = baseline[12:]-np.asarray(sol['schedule']['pcc_mw'][12:])
    assert delivered.min() >= cert['accepted_mw']-1e-8


@pytest.mark.parametrize('reward', [0., 5., 10.])
def test_decline_when_not_profitable_including_exact_tie(reward):
    sol, cert, _ = solve(reward)
    assert cert['accepted_mw'] == pytest.approx(0., abs=1e-7)
    assert cert['revenue_krw'] == pytest.approx(0., abs=.01)


def test_disabled_devices_yield_zero_quantity_not_infeasibility():
    sol, cert, _ = solve(150., use_ess=False)
    assert cert['accepted_mw'] == pytest.approx(0., abs=1e-9)
    assert cert['maximum_constraint_violation'] <= 1e-8


def test_reward_only_counts_firm_quantity_not_overdelivery():
    sol, cert, baseline = solve(75.)
    actual = (baseline[12:]-np.asarray(sol['schedule']['pcc_mw'][12:])).sum()/12*1000
    assert actual >= cert['credited_kwh']-1e-6
    assert cert['revenue_krw'] == pytest.approx(75.*cert['credited_kwh'])


def test_invalid_mandatory_minimum_is_rejected():
    args, baseline, blocks = problem()
    with pytest.raises(ValueError, match='voluntary'):
        with MOD.billing_firm_service(blocks, 50., 9810., baseline, args['pcc_upper_mw'],
                                     12, 24, .25, 1., 30., 1/12):
            pass


def test_every_event_bin_has_same_firm_obligation():
    args, baseline, blocks = problem()
    # Forced no-storage operation in one event bin destroys a positive firm
    # product even though all other event bins could discharge.
    args['pcc_upper_mw'] = np.full(24, 50.)
    baseline[17] -= .37
    with MOD.billing_firm_service(blocks, 50., 9810., baseline, args['pcc_upper_mw'],
                                 12, 24, 0., 1., 150., 1/12) as cert:
        sol = solve_economic_schedule(**args)
    assert sol['optimal']
    assert cert['accepted_mw'] == pytest.approx(0., abs=1e-8)
