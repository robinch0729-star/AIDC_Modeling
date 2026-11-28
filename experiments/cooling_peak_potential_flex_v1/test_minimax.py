"""Tiny-horizon tests only; no archived cases or full simulation are modified."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import pcc_from_thermal


_spec = importlib.util.spec_from_file_location('potential_minimax_test_solver',
                                            Path(__file__).with_name('minimax_solver.py'))
solver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solver)


def problem(n=6):
    model = read(ROOT / 'configs/pcc_cooling_literature_v1.json')
    storage = read(ROOT / 'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    tes = read(ROOT / 'configs/pcc_tes_operating_candidate_v1.json')['tes']
    rows = [dict(it_mw=17. if i < 3 else 16., fan_mw=.5,
                 water_pump_mw=.15, chiller_mw_th=18.) for i in range(n)]
    return dict(base_rows=rows, pcc_upper_mw=50., tes_config=tes, legacy=model,
                ess_config=dict(storage['ess'], hourly_retention_fraction=1.), dt_h=1/12,
                cop=5., use_ess=True, use_tes=False,
                prices_krw_per_kwh=[40.]*3+[300.]*(n-3), degradation_krw_per_kwh=21.)


def solve(p=None, blocks=None):
    p = problem() if p is None else p
    blocks = np.arange(len(p['base_rows'])).reshape(-1, 3) if blocks is None else blocks
    with solver.minimax_peak(blocks) as cert:
        result = solve_economic_schedule(**p)
    assert result['optimal'], result
    assert all(result['checks'].values())
    return result, cert


def test_primary_peak_matches_two_quarter_closed_form_even_when_cost_opposes_it():
    p = problem()
    base = [pcc_from_thermal(row, 0., 0., p['legacy'], p['cop'],
                            p['tes_config']['pump_mw_per_mw_th'])['pcc_mw']
            for row in p['base_rows']]
    eta = p['ess_config']['charge_efficiency']*p['ess_config']['discharge_efficiency']
    optimum = (base[0]+eta*base[3])/(1+eta)
    result, cert = solve(p)
    primary, secondary = cert['stage1_peak'], cert['stage2_cost']
    assert primary['lower_bound_mw'] == pytest.approx(optimum, abs=1e-8)
    assert primary['upper_witness_mw'] == pytest.approx(optimum, abs=1e-8)
    actual = np.array(result['schedule']['pcc_mw']).reshape(-1, 3).mean(axis=1).max()
    assert cert['achieved_peak_mw'] == pytest.approx(actual, abs=1e-9)
    assert actual <= optimum+1.1e-7
    assert secondary['absolute_gap_krw'] <= .02
    assert secondary['objective_increment_krw'] == pytest.approx(result['solver']['objective_increment_krw'])
    assert secondary['lower_bound_increment_krw'] == pytest.approx(result['solver']['dual_bound_increment_krw'])
    # The energy price is low in the high-load quarter: minimax must still
    # discharge there, in the opposite direction to unconstrained arbitrage.
    assert sum(result['schedule']['ess_discharge_mw'][:3]) > 0
    assert sum(result['schedule']['ess_charge_mw'][3:]) > 0
    assert not cert['billing_floor_used']
    assert not cert['continuous_time_physical_maximum_claimed']


def test_disabled_storage_is_baseline_and_every_complete_block_is_included():
    p = problem()
    p.update(use_ess=False, use_tes=False)
    result, cert = solve(p)
    assert cert['complete_quarters'] == 2
    assert cert['stage1_peak']['upper_witness_mw'] == pytest.approx(
        np.array(result['schedule']['no_storage_pcc_mw']).reshape(-1, 3).mean(axis=1).max())
    assert cert['stage2_cost']['objective_increment_krw'] == pytest.approx(0.)


def test_edge_partial_quarters_excluded_without_disabling_their_physics():
    p = problem(8)
    result, cert = solve(p, np.array([[1, 2, 3], [4, 5, 6]]))
    assert cert['edge_bins_excluded_from_peak'] == [0, 7]
    assert len(result['schedule']['pcc_mw']) == 8
    assert cert['achieved_peak_mw'] == pytest.approx(
        np.array(result['schedule']['pcc_mw'])[[[1, 2, 3], [4, 5, 6]]].mean(axis=1).max())


@pytest.mark.parametrize('blocks', [
    [[0, 1, 2], [6, 7, 8]], [[3, 4, 5]], [[0., 1., 2.]],
    [[0, 2, 3]], [[0, 1, 2], [2, 3, 4]], [],
])
def test_reject_invalid_or_tariff_filtered_blocks(blocks):
    with pytest.raises(ValueError):
        with solver.minimax_peak(blocks):
            pass


def test_reject_missing_complete_tail_quarter():
    with pytest.raises(RuntimeError, match='Incomplete meter coverage'):
        with solver.minimax_peak([[0, 1, 2]]):
            solve_economic_schedule(**problem())


def test_global_milp_bound_fallback_when_lp_witness_gap_is_material():
    original = solver.milp
    calls = []

    def loosen_first_bound(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append('integrality' in kwargs)
        if len(calls) == 1:
            result = OptimizeResult(result)
            result.fun -= .1  # still a valid, deliberately loose lower bound
        return result

    with patch.object(solver, 'milp', loosen_first_bound):
        _, cert = solve()
    assert any(calls)
    assert 'MILP global lower bound' in cert['stage1_peak']['certificate_method']
    assert cert['stage1_peak']['absolute_gap_mw'] <= 1e-7


def test_near_simultaneous_relaxation_ports_are_recovered_as_exactly_exclusive():
    original = solver.milp
    calls = 0

    def add_near_simultaneous_ports(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 1:
            result = OptimizeResult(result)
            result.x = result.x.copy()
            n = 6
            # Mode recovery must re-solve rather than return this relaxation
            # with a product that exceeds the kernel's 1e-12 port check.
            result.x[4*n+1] = max(result.x[4*n+1], 1e-8)
            result.x[5*n+1] = max(result.x[5*n+1], 1e-8)
        return result

    with patch.object(solver, 'milp', add_near_simultaneous_ports):
        result, _ = solve()
    assert np.all(np.array(result['schedule']['ess_charge_mw'])
                  *np.array(result['schedule']['ess_discharge_mw']) == 0.)


def test_context_does_not_modify_kernel_milp_after_exit():
    before = solver.kernel.milp
    solve()
    assert solver.kernel.milp is before
