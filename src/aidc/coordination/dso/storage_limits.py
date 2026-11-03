"""Conservative candidate import caps for fixed-facility, Q=0 ESS dispatch.

Search at the upper facility-Q envelope, audit a P/Q mesh, then require AC
replay of the actual schedule. Mesh evidence is not a proof over a continuous
P/Q rectangle. No equipment, workload, PF or voltage limits are retuned.
"""
from __future__ import annotations

from datetime import datetime
import math
import numpy as np

from aidc.grid.pcc_capacity import find_import_limit


def calculate_storage_limits(evaluate, scales, timestamps, bounds, *, search,
                             step_s=300, numerical_margin_mw=.001,
                             q_fractions=(0., .25, .5, .75, 1.), progress=None):
    scales, stamps, bounds = list(scales), list(timestamps), list(bounds)
    if not scales or len(scales) != len(stamps) or len(scales) != len(bounds):
        raise ValueError('Aligned, nonempty input series required')
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError('Invalid time step')
    times = [datetime.fromisoformat(str(s)) for s in stamps]
    if any(t.utcoffset() is None for t in times) or any(
            (b-a).total_seconds() != step_s for a,b in zip(times,times[1:])):
        raise ValueError('Regular timezone-aware timestamps required')
    if not math.isfinite(numerical_margin_mw) or numerical_margin_mw < 0:
        raise ValueError('Invalid numerical margin')
    fractions = tuple(float(x) for x in q_fractions)
    if not fractions or min(fractions) != 0 or max(fractions) != 1 or any(
            not math.isfinite(x) or not 0 <= x <= 1 for x in fractions):
        raise ValueError('Q mesh must include both endpoints in [0, 1]')
    rows = []
    for k, (alpha, stamp, bound) in enumerate(zip(scales,stamps,bounds)):
        alpha = float(alpha)
        qlo, qhi = float(bound['q_min_mvar']), float(bound['q_max_mvar'])
        plo, phi = float(bound['p_min_mw']), float(bound['p_max_mw'])
        if not all(math.isfinite(x) for x in (alpha,qlo,qhi,plo,phi)) or not (
                alpha >= 0 and 0 <= qlo <= qhi and 0 <= plo <= phi):
            raise ValueError('Invalid background or instantaneous P/Q bounds')
        cache = {}
        def point(p, q):
            key = (float(p), float(q))
            if key not in cache:
                cache[key] = dict(evaluate(alpha,*key))
            return cache[key]
        result = find_import_limit(lambda p: point(p,qhi), **search)
        if result['status'] != 'bounded':
            raise RuntimeError(f'Unresolved/non-bounded cap at interval {k}: {result["status"]}')
        cap = result['pcc_upper_mw']-numerical_margin_mw
        if cap < 0:
            raise RuntimeError('Numerical margin leaves no nonnegative import range')
        # Include the whole candidate import prefix plus physically attainable
        # minimum/mid/maximum. Successful samples do not prove monotonicity.
        ps = sorted({0., cap/2, cap, min(plo,cap), min((plo+phi)/2,cap), min(phi,cap)})
        qs = sorted({qlo+f*(qhi-qlo) for f in fractions})
        mesh = [dict(p_mw=p, q_mvar=q, **point(p,q)) for p in ps for q in qs]
        passed = all(p.get('converged') and not p.get('failure') and p['feasible'] for p in mesh)
        if not passed:
            raise RuntimeError(f'P/Q mesh failed at interval {k}; do not export this cap to scheduling')
        result.update(interval=k, timestamp_utc=str(stamp), time_h=k*step_s/3600,
            background_scale=alpha, **{key:value for key,value in bound.items() if key!='interval'},
            raw_upper_q_boundary_mw=result['pcc_upper_mw'], pcc_upper_mw=cap,
            pq_mesh=mesh, pq_mesh_passed=passed, unique_ac_evaluations=len(cache))
        rows.append(result)
        if progress and (k % 30 == 0 or k == len(bounds)-1):
            progress(k+1,len(bounds),result)
    return dict(schema_version=1, step_s=step_s, import_positive=True,
        ess_q_mvar=0., facility_pf_scope='remaining_facility_including_TES_not_net_PCC',
        method='upper_facility_Q_candidate_cap_with_PQ_mesh_audit_and_required_dispatch_AC_replay',
        numerical_margin_mw=numerical_margin_mw,
        margin_scope='numerical_only_not_forecast_or_engineering_reserve',
        q_fractions=list(fractions), search=dict(search),
        scheduler_input_compatible=True, requires_dispatch_ac_replay=True,
        continuous_pq_envelope_proven=False, rows=rows)
