"""Device-specific ESS-only checks; do not confuse a shared TES-Q cap with reality.

TES is absent and ESS has Q=0, so facility Q is fixed at its no-storage value.
As in the existing representative-conditions study, refine the common cap only
where it binds the no-storage demand. All actual dispatch points require AC
replay. Common-envelope infeasibility remains a separate conservative result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.interface.storage_pq import facility_tangent, pcc_from_ports
from aidc.grid.pcc_capacity import find_import_limit
import grid_compare as shared


def run_case(scenario, head):
    parent = shared.OUT / 'grid' / scenario / f'head_{head:g}'
    if not read(parent / 'summary.json')['passed']:
        raise RuntimeError('Common-envelope case is not complete')
    out = parent / 'device_specific_ess_only'
    out.mkdir(exist_ok=True)
    job = read(parent / 'dispatch_job.json')
    signature = dict(parent_signature=read(parent / 'signature.json'),
                     parent_job_sha256=sha(parent / 'dispatch_job.json'),
                     runner_sha256=sha(__file__), shared_runner_sha256=sha(shared.__file__))
    if (out / 'signature.json').exists() and read(out / 'signature.json') != signature:
        raise RuntimeError('Changed inputs/code; use a separate experiment')
    dump(out / 'signature.json', signature)
    if (out / 'summary.json').exists() and read(out / 'summary.json')['passed']:
        print(f'Already complete device-specific {scenario} {head:g}', flush=True)
        return
    helper = load_experiment_module('run_ieee33_representative_conditions_v1')
    cfg, integration, ref, storage, candidate, legacy, _, bg, _ = helper.load_case(
        read(shared.ROOT / 'configs/ieee33_representative_conditions_v1.json'))
    limits = pd.read_csv(parent / 'limits_5min.csv')
    alpha = limits.background_scale.to_numpy(float)
    p0 = limits.no_storage_pcc_mw.to_numpy(float)
    q0 = p0 * facility_tangent(cfg['facility_lagging_pf'])
    original = limits.pcc_upper_mw.to_numpy(float)
    caps = original.copy()
    trusted = helper.make_evaluator(ref, head)
    fast = shared.FixedPQNetwork(trusted)
    selected = np.flatnonzero(p0 > caps + 1e-7)
    boundary = []
    for k in selected:
        r = find_import_limit(lambda p: fast(float(alpha[k]), p, float(q0[k])), **cfg['search'])
        if r['status'] != 'bounded':
            raise RuntimeError('Unresolved fixed-Q boundary')
        caps[k] = r['pcc_upper_mw'] - cfg['numerical_margin_mw']
        if caps[k] < original[k] - 1e-7:
            raise RuntimeError('Unexpected fixed-Q cap tightening')
        boundary.append(dict(interval=int(k), **r))
    dump(out / 'fixed_q_boundary_audit.json', boundary)
    mesh_passed = all(fast(float(a), float(p), float(q))['feasible']
                      for a, c, q in zip(alpha, caps, q0) for p in (0., c/2, c))
    if not mesh_passed:
        raise RuntimeError('Fixed-Q finite mesh failed')
    qa, optimistic = [], []
    for k, (a, cap, p, q) in enumerate(zip(alpha, caps, p0, q0)):
        r, _ = shared.compare_points(fast, trusted, a, cap, q)
        qa.append(dict(interval=k, point='fixed_q_cap', **r))
        r, ac = shared.compare_points(fast, trusted, a,
                                      max(0., p-storage['ess']['discharge_limit_mw']), q)
        qa.append(dict(interval=k, point='rated_ess_discharge', **r))
        optimistic.append(dict(interval=k, **ac))
        if k % 720 == 0:
            print(f'{scenario} {head:g} ESS-specific AC {k+1}/{len(p0)}', flush=True)
    dump(out / 'solver_comparison.json', qa)
    dump(out / 'rated_ess_discharge_ac.json', optimistic)
    if not all(r['passed'] for r in qa):
        raise RuntimeError('Device-specific AC comparison failed')
    frame = pd.DataFrame(dict(time_h=limits.time_h, background_scale=alpha,
                              no_storage_pcc_mw=p0, facility_q_mvar=q0,
                              common_pcc_upper_mw=original, pcc_upper_mw=caps))
    frame.to_csv(out / 'limits_5min.csv', index=False, encoding='utf-8-sig')
    job.update(pcc_upper_mw=caps.tolist(), strategies=['ess_only'])
    dump(out / 'dispatch_job.json', job)
    shared.dispatch_worker(out / 'dispatch_job.json')
    solution = read(out / 'dispatch_ess_only.json')
    result = dict(scenario=scenario, head_limit_mva=head, status=solution['status'],
                  feasible=solution['feasible'], solver=solution['solver'], metrics=solution['metrics'],
                  method='TES absent; facility Q fixed; refine binding common-cap intervals; actual AC replay required',
                  refined_intervals=len(selected), max_cap_relaxation_mw=float((caps-original).max()),
                  rated_ess_discharge=helper.summarize(optimistic, head),
                  common_envelope_ess_status=read(parent / 'dispatch_ess_only.json')['status'])
    if solution['feasible']:
        s = solution['schedule']
        p, q = pcc_from_ports(p0, np.array(s['ess_charge_mw']), np.array(s['ess_discharge_mw']),
                             cfg['facility_lagging_pf'])
        np.testing.assert_allclose(p, s['pcc_mw'], atol=1e-8, rtol=0)
        np.testing.assert_allclose(q, q0, atol=1e-10, rtol=0)
        ac = [dict(interval=k, **trusted(float(a), float(pk), float(qk)))
              for k, (a, pk, qk) in enumerate(zip(alpha, p, q))]
        dump(out / 'actual_ac.json', ac)
        result['grid'] = helper.summarize(ac, head)
        result['scheduler_checks'] = solution['checks']
        if not all(solution['checks'].values()) or result['grid']['violation_intervals'] or result['grid']['unresolved_intervals']:
            raise RuntimeError('ESS-only physical validation failed')
        trace = pd.DataFrame(solution['rows'])
        trace['timestamp_utc'] = bg.aidc_timestamp_utc
        trace['pcc_q_mvar'] = q
        for key in ('min_voltage_pu', 'max_line_loading_percent', 'head_s_mva'):
            trace[key] = [r[key] for r in ac]
        trace.to_csv(out / 'schedule_ac_5min.csv', index=False, encoding='utf-8-sig')
    protected = read(parent / 'protected_files_before.json')
    result['checks'] = dict(protected_unchanged=all(sha(shared.ROOT/p) == h for p,h in protected.items()),
                           fixed_q_mesh_passed=mesh_passed,
                           full_interval_solver_comparison=all(r['passed'] for r in qa),
                           solver_status_resolved=solution['status'] in ('optimal','feasible_time_limit','infeasible'))
    result['passed'] = all(result['checks'].values())
    dump(out / 'summary.json', result)
    if not result['passed']:
        raise RuntimeError('Device-specific final checks failed')
    print(f'COMPLETE device-specific {scenario} {head:g}: {solution["status"]}; '
          f'rated-power residual {result["rated_ess_discharge"]["violation_h"]:.4f}h', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', default=['baseline','tud_shape_low','tud_shape_central','tud_shape_high'])
    args = parser.parse_args()
    for name in args.scenarios:
        if name not in ('baseline','tud_shape_low','tud_shape_central','tud_shape_high'):
            raise ValueError('Unknown scenario')
        for limit in (30.,29.5):
            run_case(name, limit)
