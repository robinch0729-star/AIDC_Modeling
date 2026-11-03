"""Small deterministic tests; no full historical result generation on import."""
from dataclasses import FrozenInstanceError
from fractions import Fraction
import json

import numpy as np
import pandas as pd
import pytest

from aidc.common.io import sha
from aidc.common.paths import PROJECT_ROOT
from aidc.common.experiment_runner import load_experiment_module
from aidc.workload.facility_arrivals import aggregate_counts, scale_arrivals
from aidc.workload.fixed_deployment import FixedDeployment, load_fixed_deployment
from aidc.workload.it_operating_baseline import DATASETS, PARAM_COLUMNS, m3
from aidc.workload.profile_checks import compare_arrays, energy_check, rate_diagnostics
from aidc.workload.profile_generator import generate_it_profile
from aidc.workload.request_scenarios import make_request_scenario, rounded_scaled_totals


def fixture_library():
    rows = []
    for dataset in DATASETS.values():
        for rate in range(1, 9):
            row = dict.fromkeys(PARAM_COLUMNS, .01)
            row.update(prompt_dataset=dataset, request_rate=rate, phi=.7, jump_evidence=.1)
            for role, mean in (("negative", -.02), ("background", 0), ("positive", .02)):
                row.update({f"{role}_weight": 1/3, f"{role}_mean_kw": mean, f"{role}_std_kw": .01})
            rows.append(row)
    return pd.DataFrame(rows)


def source_fixture():
    return {"code": np.tile(np.arange(60) % 3, 10), "conversation": np.tile(np.arange(60) % 4, 10)}


def test_fixed_deployment_immutable_and_counts_copy():
    deployment = FixedDeployment(4, 3, 2)
    with pytest.raises(FrozenInstanceError):
        deployment.code_instances = 5
    copy = deployment.instance_counts
    copy["code"] = 99
    assert deployment.instance_counts["code"] == 4


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_bad_deployment_rejected(bad):
    with pytest.raises(ValueError):
        FixedDeployment(bad, 3, 2)


def test_load_checks_hash_and_historical_counts(tmp_path):
    path = tmp_path / "design.json"
    path.write_text(json.dumps({"instance_counts": {"code": 4, "conversation": 3}, "request_multiplier": 2}))
    cfg = {"deployment": {"design_source": "design.json", "design_sha256": sha(path),
                          "instance_counts": {"code": 4, "conversation": 3}, "request_multiplier": 2}}
    assert load_fixed_deployment(cfg, tmp_path) == FixedDeployment(4, 3, 2)
    cfg["deployment"]["instance_counts"]["code"] = 5
    with pytest.raises(ValueError, match="differs"):
        load_fixed_deployment(cfg, tmp_path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        load_fixed_deployment(cfg, tmp_path)


@pytest.mark.parametrize("alpha", [.8, 1, 1.2, .001, Fraction(3, 7)])
def test_fractional_totals_conserve_to_half_request(alpha):
    counts = np.array([0, 1, 3, 0, 7, 11, 101])
    out, audit = rounded_scaled_totals(counts, alpha)
    exact = np.cumsum(counts).astype(float) * float(alpha)
    assert np.max(np.abs(np.cumsum(out) - exact)) <= .500000001
    assert audit["max_prefix_rounding_error_requests"] <= .5
    assert abs(audit["total_rounding_error_requests"]) <= .5
    assert np.issubdtype(out.dtype, np.integer) and np.all(out >= 0)


def test_large_fractional_total_does_not_use_float_rounding():
    counts = np.array([2**53 + 1], dtype=np.int64)
    out, _ = rounded_scaled_totals(counts, Fraction(4, 5))
    assert int(out[0]) == (2 * int(counts[0]) * 4 + 5) // 10
    with pytest.raises(OverflowError):
        rounded_scaled_totals(np.array([np.iinfo(np.int64).max]), 2)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, True])
def test_bad_scenario_multiplier(bad):
    with pytest.raises(ValueError):
        make_request_scenario(source_fixture(), FixedDeployment(4, 3, 2), bad)


def test_baseline_request_stream_exactly_matches_old_implementation():
    source = source_fixture()
    deployment = FixedDeployment(4, 3, 1232)
    actual, audit = make_request_scenario(source, deployment, 1, 20261006)
    for i, service in enumerate(DATASETS):
        expected = scale_arrivals(source[service], 1232, "conditional_60s", 20261006 + i)
        np.testing.assert_array_equal(actual[service], expected)
        assert audit["services"][service]["total_rounding_error_requests"] == 0


def test_scenario_reproducible_and_same_deployment():
    deployment = FixedDeployment(4, 3, 2)
    source = source_fixture()
    for alpha in (.8, 1, 1.2):
        a, audit = make_request_scenario(source, deployment, alpha, 7)
        b, _ = make_request_scenario(source, deployment, alpha, 7)
        for service in DATASETS:
            np.testing.assert_array_equal(a[service], b[service])
            assert abs(a[service].sum() - source[service].sum() * 2 * alpha) <= .5
        assert audit["same_factor_for_both_services"]
        assert deployment.instance_counts == {"code": 4, "conversation": 3}


def test_reject_misaligned_and_fractional_counts():
    with pytest.raises(ValueError, match="Aligned"):
        make_request_scenario({"code": np.ones(600, int), "conversation": np.ones(300, int)}, FixedDeployment(4, 3, 2), 1)
    with pytest.raises(ValueError):
        make_request_scenario({"code": np.ones(600), "conversation": np.ones(600)}, FixedDeployment(4, 3, 2), 1)


def test_domain_flags_not_slo_capacity_and_no_clipping():
    diagnostics = rate_diagnostics([0, .5, 1, 30, 31, 81, 100])
    assert diagnostics["below_1_rps_seconds"] == 2
    assert diagnostics["above_30_rps_seconds"] == 3
    assert not diagnostics["thirty_rps_is_capacity"]
    assert not diagnostics["throughput_and_latency_validated"]
    with pytest.raises(ValueError, match="no clipping"):
        rate_diagnostics([100.01])


def test_power_generation_reproducible_energy_and_frozen_formula():
    deployment = FixedDeployment(4, 3, 2)
    requests, _ = make_request_scenario(source_fixture(), deployment, 1)
    parameters = {s: {"p0_kw": 2., "delta_p_kw": 1., "k": 2., "x0": 2.} for s in DATASETS}
    kwargs = dict(start_utc="2024-05-12T00:05:00+00:00", residual_seed=19, burn_seconds=2)
    frame, native, result = generate_it_profile(requests, deployment, parameters, fixture_library(), **kwargs)
    again, native2, _ = generate_it_profile(requests, deployment, parameters, fixture_library(), **kwargs)
    pd.testing.assert_frame_equal(frame, again)
    np.testing.assert_array_equal(native["it_power_mw"], native2["it_power_mw"])
    expected = sum(deployment.instance_counts[s] * m3(requests[s] / deployment.instance_counts[s], parameters[s]) / 1000 for s in DATASETS)
    np.testing.assert_array_equal(native["steady_mw"], expected)
    assert result["energy_check"]["passed"]
    assert result["no_refit_no_resizing_no_posthoc_power_scaling"]
    assert len(frame) == 2 and result["native_power_conservative_lower_bound_mw"] > 0
    assert np.isclose(frame.it_energy_mwh.sum(), native["it_power_mw"].sum() / 3600)


def test_generation_preflights_upper_domain_before_simulation():
    with pytest.raises(ValueError, match="100 rps"):
        generate_it_profile({s: np.full(300, 101, int) for s in DATASETS}, FixedDeployment(1, 1, 1),
            {s: {} for s in DATASETS}, pd.DataFrame(), start_utc="2024-01-01T00:00:00Z")


def test_metrics_reject_bad_aggregation_and_shape():
    assert energy_check(np.ones(600), np.ones(2))["passed"]
    assert not energy_check(np.ones(600), np.ones(2) * 2)["passed"]
    with pytest.raises(ValueError):
        energy_check(np.ones(599), np.ones(2))
    assert compare_arrays([1., 2.], [1., 2.])["bitwise_equal_values"]
    assert not compare_arrays([1], [1, 2])["passed"]
    assert not compare_arrays([np.nan], [np.nan])["passed"]


def test_runner_registry_validation_and_no_overwrite():
    runner = load_experiment_module("run_fixed_instance_profiles_v1")
    runner.validate_scenarios([{"name": "baseline", "demand_multiplier": 1}])
    for scenarios in ([{"name": "../bad", "demand_multiplier": 1}],
                      [{"name": "low", "demand_multiplier": .8}],
                      [{"name": "baseline", "demand_multiplier": 1}] * 2):
        with pytest.raises(ValueError):
            runner.validate_scenarios(scenarios)
    # Existing outputs parent is never a valid destination. No artifact is written.
    with pytest.raises(FileExistsError):
        runner.run(PROJECT_ROOT / "configs/fixed_instance_profiles_v1.json", PROJECT_ROOT / "outputs")
    with pytest.raises(ValueError, match="under project outputs"):
        runner.run(PROJECT_ROOT / "configs/fixed_instance_profiles_v1.json", PROJECT_ROOT / "tests/not_an_output")
