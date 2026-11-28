"""One preselected block, firm per-bin delivery, and no credit for overdelivery."""
import numpy as np


def _bins(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("bins must be a positive integer")
    return int(value)


def select_window(head_s_mva, head_mva=32., bins=12):
    s = np.asarray(head_s_mva, dtype=float)
    bins = _bins(bins)
    if (s.ndim != 1 or s.size < bins or not np.isfinite(s).all() or np.any(s < 0)
            or not np.isfinite(head_mva) or head_mva <= 0):
        raise ValueError("invalid upstream trace, supply rating or window")
    means = np.lib.stride_tricks.sliding_window_view(head_mva - s, bins).mean(axis=1)
    return int(np.flatnonzero(means <= means.min()+1e-10)[0]), means


def settle_delivery(reference_mw, actual_mw, start, bins, target_mw, dt_h):
    ref, actual = map(lambda a: np.asarray(a,dtype=float), (reference_mw,actual_mw))
    bins = _bins(bins)
    if (ref.ndim != 1 or actual.shape!=ref.shape or not np.isfinite(ref).all()
            or not np.isfinite(actual).all() or not np.isfinite(dt_h) or dt_h<=0
            or not np.isfinite(target_mw) or target_mw<0 or isinstance(start,(bool,np.bool_))
            or not isinstance(start,(int,np.integer)) or start<0 or start+bins>ref.size):
        raise ValueError("invalid service settlement inputs")
    delta = (ref-actual)[start:start+bins]
    good = int((delta>=target_mw-1e-7).sum())
    return dict(credited_kwh=float(1000*dt_h*np.clip(delta,0,target_mw).sum()),
                actual_reduction_kwh=float(1000*dt_h*delta.sum()),min_reduction_mw=float(delta.min()),
                max_reduction_mw=float(delta.max()),passed_bins=good,passed=good==bins)
