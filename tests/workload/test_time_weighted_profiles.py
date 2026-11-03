"""Exact conservation, temporal semantics, and compatibility with v1."""
from fractions import Fraction

import numpy as np
import pytest

from aidc.common.experiment_runner import load_experiment_module
from aidc.common.paths import PROJECT_ROOT
from aidc.workload.facility_arrivals import aggregate_counts
from aidc.workload.fixed_deployment import FixedDeployment
from aidc.workload.profile_checks import compare_profile_shape
from aidc.workload.request_scenarios import make_request_scenario, make_time_weighted_scenario
from aidc.workload.time_weighting import build_time_weights, normalize_weighted_totals


@pytest.mark.parametrize("weight", [1.0, .37, 4.0])
def test_any_uniform_weight_returns_original_counts(weight):
    base = np.array([0, 1, 7, 120, 9])
    output, effective, actual, audit = normalize_weighted_totals(base, np.full(5, weight))
    np.testing.assert_array_equal(output, base)
    np.testing.assert_allclose(effective, 1)
    assert np.isnan(actual[0]) and np.all(actual[1:] == 1)
    assert audit["total_difference_requests"] == 0


def test_exact_total_and_prefix_rounding_in_random_cases():
    rng = np.random.default_rng(27)
    for _ in range(40):
        base = rng.integers(0, 50, 30)
        weights = rng.uniform(.01, 3, len(base))
        result, _, _, audit = normalize_weighted_totals(base, weights)
        assert result.sum() == base.sum()
        assert np.all(result >= 0)
        assert np.all(result[base == 0] == 0)
        assert audit["max_prefix_rounding_error_requests"] <= .5
        weighted = [int(n) * Fraction(str(float(w))) for n, w in zip(base, weights)]
        scale = Fraction(int(base.sum())) / sum(weighted)
        prefix = Fraction(0)
        for rounded, value in zip(np.cumsum(result), weighted):
            prefix += scale * value
            assert abs(Fraction(int(rounded)) - prefix) <= Fraction(1, 2)


def test_total_above_float_exact_integer_range_and_overflow():
    base = np.array([2**53 + 1, 7], dtype=np.int64)
    output, _, _, audit = normalize_weighted_totals(base, [.7, 1.8])
    assert sum(int(x) for x in output) == 2**53 + 8
    assert audit["max_prefix_rounding_error_requests"] <= .5
    with pytest.raises(OverflowError):
        normalize_weighted_totals(np.array([np.iinfo(np.int64).max, 1]), [1, 1])
    with pytest.raises(ValueError):
        normalize_weighted_totals(np.array([2**63], dtype=np.uint64), [1])


@pytest.mark.parametrize("weights", [[1], [-1, 1], [np.nan, 1], [np.inf, 1], [0, 0]])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        normalize_weighted_totals(np.array([1, 2]), weights)


def test_zero_service_and_zero_supported_mass():
    result, _, _, audit = normalize_weighted_totals(np.zeros(3, dtype=int), [0, 1, 2])
    np.testing.assert_array_equal(result, [0, 0, 0])
    assert audit["total_preserved_exactly"]
    with pytest.raises(ValueError, match="erase"):
        normalize_weighted_totals(np.array([0, 3]), [1, 0])


def test_daily_interpolation_uses_utc_and_wraps_continuously():
    settings = {"kind": "daily_piecewise_linear", "points": [[0, 1], [12, 2], [24, 1]]}
    # 08:59+09 is 23:59 UTC on the preceding day.
    w = build_time_weights(3, "2024-05-13T08:59:00+09:00", settings)
    np.testing.assert_allclose(w, [1 + 1/720, 1, 1 + 1/720])


def test_elapsed_interpolation_and_reference():
    w = build_time_weights(121, "2024-05-12T00:05:00Z",
        {"kind": "elapsed_piecewise_linear", "points": [[0, 1], [1, 2], [2, 1]]})
    np.testing.assert_allclose(w[[0, 30, 60, 90, 120]], [1, 1.5, 2, 1.5, 1])
    np.testing.assert_array_equal(build_time_weights(4, "2024-05-12T00:05:00Z", {"kind": "constant"}), np.ones(4))


@pytest.mark.parametrize("settings", [
    {"kind": "bad"}, {"kind": "constant", "value": -1},
    {"kind": "daily_piecewise_linear", "points": [[0, 1], [24, 2]]},
    {"kind": "daily_piecewise_linear", "points": [[0, 1], [0, 2]]},
    {"kind": "elapsed_piecewise_linear", "points": [[0, 1], [.1, 2]]},
    {"kind": "elapsed_piecewise_linear", "points": [[0, 1], [2, -1]]},
])
def test_invalid_control_points(settings):
    with pytest.raises(ValueError):
        build_time_weights(120, "2024-05-12T00:05:00Z", settings)


@pytest.mark.parametrize("start", ["2024-05-12", "2024-05-12T00:05:01Z"])
def test_bad_time_origin(start):
    with pytest.raises(ValueError):
        build_time_weights(2, start, {"kind": "constant"})


def fixture_source():
    return {"code": np.repeat(np.arange(1, 11), 60),
            "conversation": np.repeat(np.arange(11, 1, -1), 60)}


def test_unit_weight_reproduces_v1_second_by_second():
    source, deployment = fixture_source(), FixedDeployment(4, 3, 1232)
    new, audit, _ = make_time_weighted_scenario(source, deployment, np.ones(10), 7)
    old, _ = make_request_scenario(source, deployment, 1, 7)
    for s in source:
        np.testing.assert_array_equal(new[s], old[s])
    assert audit["service_totals_preserved_exactly"]


def test_two_services_share_total_mix_not_instantaneous_mix_and_are_reproducible():
    source, deployment = fixture_source(), FixedDeployment(4, 3, 2)
    weights = np.linspace(.5, 2, 10)
    new, audit, minute = make_time_weighted_scenario(source, deployment, weights, 7)
    again, _, _ = make_time_weighted_scenario(source, deployment, weights, 7)
    for s in source:
        assert new[s].sum() == source[s].sum() * 2
        np.testing.assert_array_equal(new[s], again[s])
        np.testing.assert_array_equal(aggregate_counts(new[s], 60), minute[f"{s}_weighted_requests"])
    original_fraction = source["code"].sum() / sum(x.sum() for x in source.values())
    assert audit["code_request_fraction"] == original_fraction
    assert audit["services"]["code"]["normalization_factor"] != audit["services"]["conversation"]["normalization_factor"]
    assert not audit["instantaneous_service_ratio_preserved"]


def test_shape_metric_distinguishes_magnitude_from_shape():
    original = np.array([1, 3, 2, 4])
    assert compare_profile_shape(2 * original, original)["mean_normalized_rmse"] == 0
    assert compare_profile_shape(original[::-1], original)["mean_normalized_rmse"] > 0
    with pytest.raises(ValueError):
        compare_profile_shape([0, 0], [1, 2])


def test_runner_registry_and_output_guards():
    runner = load_experiment_module("run_time_weighted_profiles_v1")
    ref = {"name": "baseline", "is_reference": True, "weights": {"kind": "constant", "value": 1}}
    runner.validate_scenarios([ref])
    for bad in ([], [ref, ref], [{**ref, "name": "../bad"}], [{**ref, "is_reference": False}]):
        with pytest.raises(ValueError):
            runner.validate_scenarios(bad)
    cfg = PROJECT_ROOT / "configs/time_weighted_profiles_v1.json"
    with pytest.raises(FileExistsError):
        runner.run(cfg, PROJECT_ROOT / "outputs/fixed_instance_profiles_v1")
    with pytest.raises(ValueError, match="under project outputs"):
        runner.run(cfg, PROJECT_ROOT / "tests/not_an_output")
