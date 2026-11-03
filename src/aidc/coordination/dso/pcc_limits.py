"""Assemble time-indexed network boundaries without storage rescheduling."""
from __future__ import annotations

from datetime import datetime
import math

from aidc.grid.pcc_capacity import find_import_limit, reactive_power


def calculate_pcc_limits(evaluate, background_scales, timestamps, *,
                         reactive_policy, search, step_s=300, progress=None):
    scales, stamps = list(background_scales), list(timestamps)
    if not scales or len(scales) != len(stamps):
        raise ValueError("Background and timestamps must be nonempty and aligned")
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("Invalid step")
    times = [datetime.fromisoformat(str(s)) for s in stamps]
    if any(t.utcoffset() is None for t in times):
        raise ValueError("Timezone-aware interval-start timestamps required")
    if any((b-a).total_seconds() != step_s for a,b in zip(times, times[1:])):
        raise ValueError("Irregular, duplicate or unsorted time axis")
    if any(not math.isfinite(x) or x < 0 for x in scales):
        raise ValueError("Invalid background scale")
    reactive_power(0.0, reactive_policy)  # Validate even before the first solve.
    cache, rows = {}, []
    for k, (alpha, stamp) in enumerate(zip(scales, stamps)):
        alpha = float(alpha)
        if alpha not in cache:
            cache[alpha] = find_import_limit(
                lambda p: evaluate(alpha, p, reactive_power(p, reactive_policy)), **search)
        result = cache[alpha]
        rows.append(dict(result, interval=k, timestamp_utc=str(stamp),
                         time_h=k*step_s/3600, background_scale=alpha))
        if progress and (k % 150 == 0 or k == len(scales)-1):
            progress(k+1, len(scales), len(cache))
    return dict(schema_version=1, step_s=step_s,
                quantity="conditional_pcc_import_upper_mw", import_positive=True,
                reactive_policy=dict(reactive_policy), search=dict(search),
                scope="Single PCC; deterministic balanced AC; sampled high-voltage branch.",
                scheduler_ready=False,
                scheduler_note="Q policy must match dispatch; fixed facility PF is not net PCC PF during ESS operation.",
                unique_background_points=len(cache), rows=rows)
