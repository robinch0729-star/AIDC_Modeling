"""Offline temporal scenario weights and exact service-total preservation.

Weights change exogenous offered demand, not online workload scheduling.
Normalization uses the whole specified source window: never expose its future
total to a forecasting model or augment across a train/test split boundary.
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pandas as pd

from aidc.workload.facility_arrivals import validate_counts


def build_time_weights(n_minutes: int, start_utc: str, settings: dict) -> np.ndarray:
    """Evaluate nonnegative weights at minute STARTS, using UTC or elapsed hours.

    Piecewise linear interpolation changes the envelope smoothly, not the
    original minute-scale trace. Daily endpoints must match across midnight.
    """
    if isinstance(n_minutes, bool) or not isinstance(n_minutes, int) or n_minutes < 1:
        raise ValueError("Positive integer number of minutes required")
    start = pd.Timestamp(start_utc)
    if pd.isna(start) or start.tzinfo is None or start.value % (60 * 10**9):
        raise ValueError("Timezone-aware, minute-aligned start required")
    start = start.tz_convert("UTC")
    kind = settings["kind"]
    if kind == "constant":
        value = settings.get("value", 1.0)
        if isinstance(value, bool) or not math.isfinite(float(value)) or value < 0:
            raise ValueError("Finite nonnegative weight required")
        return np.full(n_minutes, float(value))
    if kind not in ("daily_piecewise_linear", "elapsed_piecewise_linear"):
        raise ValueError(f"Unknown weight kind: {kind}")
    points = np.asarray(settings["points"], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)
            or np.any(points[:, 1] < 0)):
        raise ValueError("Sorted unique hours and finite nonnegative weights required")
    elapsed = np.arange(n_minutes, dtype=float) / 60
    if kind == "daily_piecewise_linear":
        if points[0, 0] != 0 or points[-1, 0] != 24 or points[0, 1] != points[-1, 1]:
            raise ValueError("Daily points must span 0..24 hours with matching endpoint weights")
        hours = (start.hour + start.minute / 60 + elapsed) % 24
    else:
        hours = elapsed
        if points[0, 0] > 0 or points[-1, 0] < elapsed[-1]:
            raise ValueError("Elapsed control points must cover the entire source window")
    return np.interp(hours, points[:, 0], points[:, 1])


def normalize_weighted_totals(baseline_totals, weights):
    """Return integer minute totals with EXACTLY the original service total.

    Ideal totals: N * w[t] * n[t] / sum(w*n). Decimal representations of input
    floats are converted to Fractions so cumulative half-up integerization
    preserves N exactly and every prefix error is <= 0.5 request, even above
    float64's exact-integer range. Zero-count source bins remain zero.
    """
    original = np.asarray(baseline_totals)
    if (original.ndim != 1 or not original.size
            or not np.issubdtype(original.dtype, np.integer)
            or np.any(original < 0)
            or any(int(n) > np.iinfo(np.int64).max for n in original)):
        raise ValueError("Nonnegative int64-compatible baseline totals required")
    baseline = validate_counts(original)
    w = np.asarray(weights, dtype=float)
    if w.shape != baseline.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Aligned finite nonnegative time weights required")
    total = sum(int(n) for n in baseline)
    if total > np.iinfo(np.int64).max:
        raise OverflowError("Service total exceeds int64")
    weighted = [int(n) * Fraction(str(float(v))) for n, v in zip(baseline, w)]
    denominator = sum(weighted, Fraction(0))
    if total and not denominator:
        raise ValueError("Weights erase all supported demand; cannot preserve service total")
    scale = Fraction(total) / denominator if total else Fraction(1)
    cumulative = Fraction(0)
    previous = 0
    output = []
    max_error = 0.0
    for value in weighted:
        cumulative += value * scale
        rounded = (2 * cumulative.numerator + cumulative.denominator) // (2 * cumulative.denominator)
        output.append(rounded - previous)
        max_error = max(max_error, abs(float(Fraction(rounded) - cumulative)))
        previous = rounded
    result = np.asarray(output, dtype=np.int64)
    if previous != total or np.any(result < 0) or np.any(result[baseline == 0] != 0):
        raise RuntimeError("Exact request conservation/zero-support invariant failed")
    effective = w * float(scale)
    actual = np.divide(result, baseline, out=np.full(w.shape, np.nan), where=baseline != 0)
    return result, effective, actual, {
        "baseline_total_requests": total,
        "generated_total_requests": previous,
        "total_difference_requests": previous - total,
        "total_preserved_exactly": previous == total,
        "normalization_factor": float(scale),
        "normalization_factor_exact": str(scale),
        "max_prefix_rounding_error_requests": max_error,
        "zero_source_bins_preserved": True,
        "effective_multiplier_min": float(effective.min()),
        "effective_multiplier_max": float(effective.max()),
        "integerization": "exact rational cumulative half-up; <=0.5 request prefix error",
    }
