"""Fixed-deployment, time-varying M3+R3 generation using the frozen baseline.

No sizing, re-fitting, clipping, finite-window demeaning, or post-hoc scaling.
Requests are offered intensity, not measured completed throughput. This module
does not simulate scheduling, queue carryover, SLOs, cooling, or the network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aidc.workload.facility_arrivals import validate_counts
from aidc.workload.fixed_deployment import FixedDeployment
from aidc.workload.it_operating_baseline import (
    DATASETS, block_mean, locked_coefficients, m3, sum_residual_seconds,
)
from aidc.workload.profile_checks import energy_check, power_metrics, rate_diagnostics


def generate_it_profile(requests: dict, deployment: FixedDeployment, parameters: dict,
                        residual_library: pd.DataFrame, *, start_utc: str,
                        residual_seed: int = 20261006, burn_seconds: int = 120,
                        progress=None):
    if set(requests) != set(DATASETS) or set(parameters) != set(DATASETS):
        raise ValueError("Both service request streams and M3 parameters are required")
    counts = {s: validate_counts(requests[s]) for s in DATASETS}
    lengths = {len(x) for x in counts.values()}
    if len(lengths) != 1 or next(iter(lengths)) % 300:
        raise ValueError("Aligned complete five-minute intervals required")
    if isinstance(burn_seconds, bool) or not isinstance(burn_seconds, int) or burn_seconds < 0:
        raise ValueError("Burn-in must be a nonnegative integer number of seconds")
    start = pd.Timestamp(start_utc)
    if start.tzinfo is None or pd.isna(start):
        raise ValueError("Timezone-aware start time required")
    nodes = deployment.instance_counts
    rates = {s: x / nodes[s] for s, x in counts.items()}
    rate_checks = {s: rate_diagnostics(r) for s, r in rates.items()}
    steady_parts = {s: nodes[s] * m3(rates[s], parameters[s]) / 1000 for s in DATASETS}
    steady = sum(steady_parts.values())
    residual = np.zeros(len(steady))
    audits = {}
    for i, service in enumerate(DATASETS):
        coefficients = locked_coefficients(residual_library, DATASETS[service], rates[service])
        path, audit = sum_residual_seconds(coefficients, nodes[service],
            np.random.SeedSequence([residual_seed, i]), burn_seconds)
        residual += path / 1000
        audits[service] = audit
        if progress:
            progress(service)
    lower_bound = float(steady.min() - sum(a["summed_native_residual_max_abs_kw"] for a in audits.values()) / 1000)
    if lower_bound <= 0:
        raise ValueError("Native-step nonnegative power cannot be certified; no clipping applied")
    power = steady + residual
    frame = pd.DataFrame({
        "interval_start_utc": pd.date_range(start.tz_convert("UTC"), periods=len(power) // 300, freq="300s").astype(str),
        "interval_s": 300,
    })
    native = {"steady_mw": steady, "residual_mw": residual, "it_power_mw": power}
    for service in DATASETS:
        frame[f"{service}_offered_requests"] = counts[service].reshape(-1, 300).sum(axis=1)
        frame[f"{service}_rate_per_instance_rps"] = block_mean(rates[service])
        frame[f"{service}_steady_mw"] = block_mean(steady_parts[service])
        native[f"offered_{service}_requests"] = counts[service]
        native[f"{service}_rate_per_instance_rps"] = rates[service]
    frame["m3_steady_mw"] = block_mean(steady)
    frame["residual_mw"] = block_mean(residual)
    frame["it_power_mw"] = block_mean(power)
    frame["it_energy_mwh"] = frame.it_power_mw / 12
    check = energy_check(power, frame.it_power_mw.to_numpy())
    if not check["passed"]:
        raise RuntimeError("One-second to five-minute energy conservation failed")
    low_alternative = sum(nodes[s] * m3(np.maximum(rates[s], 1), parameters[s]) / 1000 for s in DATASETS)
    extension_delta = block_mean(low_alternative - steady)
    return frame, native, {
        **power_metrics(frame.it_power_mw), "deployment": deployment.as_dict(),
        "residual_seed": int(residual_seed), "rates": rate_checks,
        "energy_check": check, "residual_audits": audits,
        "native_power_conservative_lower_bound_mw": lower_bound,
        "low_rate_extension_sensitivity": {
            "comparison": "M3 at max(rate,1) minus M3 at offered rate; diagnostic only, not a confidence bound",
            "max_5min_difference_mw": float(extension_delta.max()),
            "added_energy_mwh": float(extension_delta.sum() / 12),
        },
        "no_refit_no_resizing_no_posthoc_power_scaling": True,
        "native_residual_interval_s": .1, "internal_power_interval_s": 1, "output_interval_s": 300,
        "physical_facility_and_slo_validated": False,
    }
