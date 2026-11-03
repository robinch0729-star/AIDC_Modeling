import pytest

from aidc.coordination.dso.pcc_limits import calculate_pcc_limits

POLICY = dict(mode='fixed_facility_pf', pf=.98)
SEARCH = dict(upper_mw=50, coarse_step_mw=5, tolerance_mw=.001)
STAMPS = ['2024-05-12T00:05:00+00:00', '2024-05-12T00:10:00+00:00']


def evaluate(alpha, p, q):
    return dict(converged=True, feasible=p <= 30-alpha, head_overloaded=p > 30-alpha)


def test_aligned_conditional_time_series_and_exact_cache():
    r = calculate_pcc_limits(evaluate, [1., 1.], STAMPS, reactive_policy=POLICY, search=SEARCH)
    assert r['unique_background_points'] == 1 and len(r['rows']) == 2
    assert not r['scheduler_ready']
    assert r['rows'][1]['time_h'] == pytest.approx(1/12)
    assert r['rows'][0]['pcc_upper_mw'] == r['rows'][1]['pcc_upper_mw']
    assert 29-.001 <= r['rows'][0]['pcc_upper_mw'] <= 29


@pytest.mark.parametrize('scales,stamps', [([],[]), ([1],STAMPS), ([1,-1],STAMPS),
    ([1,1], [STAMPS[0],STAMPS[0]]), ([1], ['2024-05-12T00:05:00'])])
def test_invalid_input(scales, stamps):
    with pytest.raises(ValueError):
        calculate_pcc_limits(evaluate, scales, stamps, reactive_policy=POLICY, search=SEARCH)
