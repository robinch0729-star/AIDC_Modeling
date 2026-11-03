import math
import pytest

from aidc.grid.pcc_capacity import find_import_limit, reactive_power, ACOperatingPoint


def fake(p, boundary=12.345):
    ok = p <= boundary
    return dict(converged=True, feasible=ok, under_voltage_buses=[] if ok else [18])


def test_bounded_bracket_and_reason():
    r = find_import_limit(fake)
    assert r['status'] == 'bounded'
    assert r['pcc_upper_mw'] <= 12.345 < r['first_infeasible_mw']
    assert r['bracket_width_mw'] <= .001
    assert r['limiting_constraints'] == ['voltage_lower']


def test_baseline_failure_not_zero_capacity():
    r = find_import_limit(lambda p: fake(p, -1))
    assert r['status'] == 'origin_infeasible' and r['pcc_upper_mw'] is None


def test_origin_nonconvergence_not_physical_failure():
    r = find_import_limit(lambda p: dict(converged=False, feasible=False))
    assert r['status'] == 'origin_unresolved' and r['pcc_upper_mw'] is None


def test_search_ceiling_not_capacity():
    r = find_import_limit(lambda p: fake(p, 100))
    assert r['status'] == 'search_upper_reached'
    assert r['pcc_upper_mw'] is None and r['verified_lower_bound_mw'] == 50


def test_nonprefix_refused():
    r = find_import_limit(lambda p: dict(converged=True, feasible=p < 10 or p > 20))
    assert r['status'] == 'nonprefix_or_unresolved_scan' and r['pcc_upper_mw'] is None


def test_unresolved_midpoint_not_infeasible():
    def evaluate(p):
        return dict(converged=False, feasible=False) if p == 12.5 else fake(p)
    r = find_import_limit(evaluate)
    assert r['status'] == 'unresolved_boundary' and r['pcc_upper_mw'] is None


@pytest.mark.parametrize('kwargs', [dict(upper_mw=-1), dict(tolerance_mw=5), dict(coarse_step_mw=0)])
def test_bad_search(kwargs):
    with pytest.raises(ValueError): find_import_limit(fake, **kwargs)


def test_reactive_policies():
    assert reactive_power(20, dict(mode='fixed_facility_pf', pf=.98)) == pytest.approx(20*math.tan(math.acos(.98)))
    assert reactive_power(0, dict(mode='fixed_q', q_mvar=4)) == 4
    with pytest.raises(ValueError): reactive_power(1, dict(mode='fixed_facility_pf', pf=0))
    with pytest.raises(ValueError): reactive_power(1, dict(mode='unknown'))


def test_real_network_boundary_and_scaling():
    from aidc.grid import time_varying as tv
    _, ref = tv.read_config()
    net = tv.build_network(ref, 'reference')
    bg = net.load.index.copy()
    idx = tv.previous.core.add_aidc(net, 2, 0, .98)
    ev = ACOperatingPoint(net, bg, idx, 40)
    r = find_import_limit(lambda p: ev(1., p, reactive_power(p, dict(mode='fixed_facility_pf', pf=.98))))
    assert r['status'] == 'bounded' and r['pcc_upper_mw'] > 26.55
    assert r['last_feasible']['feasible'] and not r['first_infeasible']['feasible']
    ev(.5, 20, 4)
    ev(.5, 20, 4)
    assert (net.load.loc[bg, 'scaling'] == .5).all()
    assert net.load.at[idx, 'scaling'] == 1 and net.load.at[idx, 'p_mw'] == 20
    with pytest.raises(ValueError): ACOperatingPoint(net, [*bg, idx], idx, 40)
