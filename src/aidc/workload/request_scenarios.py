"""Traffic-level and total-preserving temporal scenarios; never rescale power.

The same factor is used for both services. Minute totals are integerized by
cumulative half-up rounding, with prefix error <= 0.5 request per service.
Within each minute, uniform multinomial redistribution matches the existing
conditional_60s assumption. These are synthetic variants, not new observations.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from aidc.workload.facility_arrivals import aggregate_counts, validate_counts
from aidc.workload.fixed_deployment import FixedDeployment

SERVICES = ("code", "conversation")


def rounded_scaled_totals(totals, multiplier) -> tuple[np.ndarray, dict]:
    totals = validate_counts(totals)
    if isinstance(multiplier, bool) or not math.isfinite(float(multiplier)) or float(multiplier) <= 0:
        raise ValueError("Request multiplier must be finite and positive")
    factor = Fraction(str(multiplier))
    num, den = factor.numerator, factor.denominator
    cumulative = previous = 0
    rounded = []
    max_error = 0.0
    for value in totals:
        cumulative += int(value)
        current = (2 * cumulative * num + den) // (2 * den)
        if current > np.iinfo(np.int64).max:
            raise OverflowError("Request total exceeds int64")
        rounded.append(current - previous)
        max_error = max(max_error, abs(float(Fraction(current) - cumulative * factor)))
        previous = current
    return np.asarray(rounded, dtype=np.int64), {
        "effective_multiplier": float(factor),
        "expected_total_requests": float(cumulative * factor),
        "generated_total_requests": previous,
        "total_rounding_error_requests": float(Fraction(previous) - cumulative * factor),
        "max_prefix_rounding_error_requests": max_error,
    }


def make_request_scenario(source_counts: dict, deployment: FixedDeployment,
                          demand_multiplier: float, arrival_seed: int = 20261006):
    if (isinstance(demand_multiplier, bool) or not math.isfinite(float(demand_multiplier))
            or demand_multiplier <= 0):
        raise ValueError("Demand multiplier must be finite and positive")
    if set(source_counts) != set(SERVICES):
        raise ValueError("Exactly code and conversation source counts are required")
    source = {s: validate_counts(source_counts[s]) for s in SERVICES}
    lengths = {len(x) for x in source.values()}
    if len(lengths) != 1 or next(iter(lengths)) % 300:
        raise ValueError("Aligned complete five-minute source intervals required")
    # Fraction avoids integer K being rounded before a noninteger demand factor.
    factor = Fraction(str(demand_multiplier)) * deployment.request_multiplier
    result, audits = {}, {}
    for i, service in enumerate(SERVICES):
        totals, audit = rounded_scaled_totals(aggregate_counts(source[service], 60), factor)
        rng = np.random.default_rng(arrival_seed + i)
        result[service] = np.concatenate([rng.multinomial(int(n), np.full(60, 1 / 60)) for n in totals])
        np.testing.assert_array_equal(aggregate_counts(result[service], 60), totals)
        audits[service] = audit
    total = sum(int(x.sum()) for x in result.values())
    return result, {
        "demand_multiplier": float(demand_multiplier), "arrival_seed": int(arrival_seed),
        "method": "conditional_60s; cumulative half-up rounding of minute totals",
        "services": audits,
        "code_request_fraction": float(result["code"].sum() / total) if total else None,
        "same_factor_for_both_services": True,
        "independent_observed_trace": False,
    }


def make_time_weighted_scenario(source_counts: dict, deployment: FixedDeployment,
                               weights, arrival_seed: int = 20261006):
    """Apply a shared envelope, normalize EACH service to its baseline total.

    Overall service shares are preserved, but instantaneous shares generally
    change because the two normalization factors need not match. Existing
    within-minute conditional_60s redistribution and seed handling are retained.
    """
    from aidc.workload.time_weighting import normalize_weighted_totals

    if set(source_counts) != set(SERVICES):
        raise ValueError("Exactly code and conversation source counts are required")
    source = {s: validate_counts(source_counts[s]) for s in SERVICES}
    lengths = {len(x) for x in source.values()}
    if len(lengths) != 1 or next(iter(lengths)) % 300:
        raise ValueError("Aligned complete five-minute source intervals required")
    result, audits, minute_data = {}, {}, {}
    for i, service in enumerate(SERVICES):
        baseline, _ = rounded_scaled_totals(aggregate_counts(source[service], 60), deployment.request_multiplier)
        totals, effective, actual, audit = normalize_weighted_totals(baseline, weights)
        rng = np.random.default_rng(arrival_seed + i)
        result[service] = np.concatenate([rng.multinomial(int(n), np.full(60, 1 / 60)) for n in totals])
        np.testing.assert_array_equal(aggregate_counts(result[service], 60), totals)
        audits[service] = audit
        minute_data.update({
            f"{service}_baseline_requests": baseline,
            f"{service}_weighted_requests": totals,
            f"{service}_effective_multiplier": effective,
            f"{service}_realized_multiplier": actual,
        })
    total = sum(a["generated_total_requests"] for a in audits.values())
    return result, {
        "arrival_seed": int(arrival_seed), "services": audits,
        "method": "shared minute weights; service-total normalization; exact integerization; conditional_60s",
        "code_request_fraction": audits["code"]["generated_total_requests"] / total if total else None,
        "shared_raw_weight": True, "service_totals_preserved_exactly": True,
        "instantaneous_service_ratio_preserved": False,
        "independent_observed_trace": False, "online_workload_control": False,
        "normalization_uses_entire_source_window": True,
    }, minute_data
