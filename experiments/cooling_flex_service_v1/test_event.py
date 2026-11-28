"""Checks for ex-ante event selection and non-duplicative kWh attribution."""
import numpy as np
import pytest

from event import select_window, settle_delivery


def test_selection_earliest_tie_and_no_midnight_or_array_wrap():
    # If windows could wrap, the last+first pair would incorrectly win.
    start, means = select_window([31, 25, 25, 31], head_mva=32., bins=2)
    np.testing.assert_allclose(means, [4., 7., 4.], atol=1e-13)
    assert start == 0
    tiny_later_advantage = 5e-11
    start, _ = select_window([31., 31.+tiny_later_advantage], head_mva=32., bins=1)
    assert start == 0
    start, _ = select_window([31., 31.+1e-8], head_mva=32., bins=1)
    assert start == 1


@pytest.mark.parametrize("power,head,bins", [
    ([], 32., 1), ([30., float("nan")], 32., 1),
    ([30., 31.], float("inf"), 1), ([30., 31.], 32., 3),
    ([30., 31.], 32., 0)])
def test_invalid_windows(power, head, bins):
    with pytest.raises((ValueError, TypeError)):
        select_window(power, head_mva=head, bins=bins)


def test_one_hour_credit_rejects_failed_bins_not_covered_by_oversupply():
    # 0.75 MW first half-hour and 0.25 second average 0.5 MW, but contract
    # promises 0.5 MW in each of 12 bins. Credit caps each individually.
    base = np.full(14, 25.)
    power = np.r_[20., np.full(6, 24.25), np.full(6, 24.75), 20.]
    x = settle_delivery(base, power, 1, 12, .5, 1/12)
    assert x["actual_reduction_kwh"] == pytest.approx(500.)
    assert x["credited_kwh"] == pytest.approx(375.)
    assert x["min_reduction_mw"] == pytest.approx(.25)
    assert x["passed_bins"] == 6
    assert not x["passed"]


def test_overdelivery_is_not_overpaid_and_ignores_nonevent_bins():
    base = [25.]*4
    power = [25.4,24.4,24.5,26.0]
    x = settle_delivery(base, power, 1, 2, .5, 1/12)
    assert x["actual_reduction_kwh"] == pytest.approx(1000*(.6+.5)/12)
    assert x["credited_kwh"] == pytest.approx(1000/12)
    assert x["min_reduction_mw"] == pytest.approx(.5)
    assert x["passed_bins"] == 2
    assert x["passed"]
