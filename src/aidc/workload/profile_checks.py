"""Numerical and model-domain checks, not throughput or facility validation."""
from __future__ import annotations

import numpy as np


def rate_diagnostics(rate):
    x = np.asarray(rate, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Finite nonnegative one-dimensional offered rates required")
    if np.any(x > 100):
        raise ValueError(f"Offered rate {x.max():.6g} rps exceeds frozen model support (100 rps); no clipping")
    return {
        "min_rps": float(x.min()), "mean_rps": float(x.mean()), "max_rps": float(x.max()),
        "below_1_rps_seconds": int((x < 1).sum()),
        "below_1_rps_fraction": float((x < 1).mean()),
        "above_30_rps_seconds": int((x > 30).sum()),
        "above_80_rps_seconds": int((x > 80).sum()),
        "above_100_rps_seconds": 0,
        "thirty_rps_is_capacity": False,
        "throughput_and_latency_validated": False,
    }


def energy_check(one_second_mw, five_minute_mw, atol_mwh=1e-8):
    fine, coarse = np.asarray(one_second_mw), np.asarray(five_minute_mw)
    if (fine.ndim != 1 or coarse.ndim != 1 or not len(fine)
            or len(fine) != 300 * len(coarse)
            or not np.isfinite(fine).all() or not np.isfinite(coarse).all()
            or np.any(fine < 0) or np.any(coarse < 0)):
        raise ValueError("Finite nonnegative complete one-second/five-minute power required")
    original, aggregated = float(fine.sum() / 3600), float(coarse.sum() / 12)
    error = abs(original - aggregated)
    return {"passed": error <= atol_mwh, "one_second_energy_mwh": original,
            "five_minute_energy_mwh": aggregated, "absolute_error_mwh": error,
            "tolerance_mwh": atol_mwh}


def compare_arrays(actual, expected, *, atol=1e-9):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"passed": False, "same_shape": a.shape == b.shape, "max_abs_error": None}
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    return {"passed": bool(np.allclose(a, b, rtol=0, atol=atol)),
            "same_shape": True, "bitwise_equal_values": bool(np.array_equal(a, b)),
            "max_abs_error": error, "absolute_tolerance": atol}


def power_metrics(power_5min):
    x = np.asarray(power_5min, dtype=float)
    return {"five_minute_bins": len(x), "duration_h": len(x) / 12,
            "mean_mw": float(x.mean()), "min_mw": float(x.min()), "peak_mw": float(x.max()),
            "energy_mwh": float(x.sum() / 12),
            "p95_abs_5min_change_mw": float(np.quantile(np.abs(np.diff(x)), .95)) if len(x) > 1 else 0.0}


def compare_profile_shape(candidate, baseline):
    """Shape diagnostics invariant to an overall positive magnitude multiplier."""
    x, b = np.asarray(candidate, float), np.asarray(baseline, float)
    if (x.ndim != 1 or x.shape != b.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(b).all()
            or np.any(x < 0) or np.any(b < 0) or x.mean() <= 0 or b.mean() <= 0):
        raise ValueError("Aligned finite nonnegative profiles with positive means required")
    normalized_delta = x / x.mean() - b / b.mean()
    return {
        "mean_normalized_rmse": float(np.sqrt(np.mean(normalized_delta**2))),
        "peak_to_mean": float(x.max() / x.mean()),
        "baseline_peak_to_mean": float(b.max() / b.mean()),
        "correlation": float(np.corrcoef(x, b)[0, 1]) if x.std() > 0 and b.std() > 0 else None,
        "max_absolute_difference": float(np.abs(x - b).max()),
    }
