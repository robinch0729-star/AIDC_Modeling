"""Freeze peak-preserved background, calculate conditional PCC caps, and verify.

No old outputs are overwritten; no ESS/TES optimization or network retuning.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.dso.pcc_limits import calculate_pcc_limits
from aidc.grid.pcc_capacity import ACOperatingPoint, reactive_power
from aidc.grid import time_varying as tv


def protected_hashes():
    files = []
    for name in ('ieee33_time_varying_background_v1', 'ieee33_reinforcement_v1',
                 'ess_tes_pcc_scheduling_v3_eta90'):
        files.extend(p for p in (ROOT/'outputs'/name).rglob('*') if p.is_file())
    files.extend(ROOT/p for p in (
        'configs/ieee33_operating_reference_v1.json',
        'configs/ieee33_time_varying_background_v1.json',
        'configs/ieee33_reinforcement_v1.json', 'configs/pcc_tes_operating_candidate_v1.json',
        'configs/ess_tes_pcc_scheduling_v3_eta90.json',
        'src/aidc/grid/time_varying.py', 'src/aidc/grid/reinforcement.py',
        'src/aidc/grid/native.py', 'src/aidc/coordination/aidc/ess_tes_scheduler.py'))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def safe_name(path):
    return Path(path).resolve()


def operating_summary(rows, step_s):
    good = [r for r in rows if r['converged'] and not r.get('failure')]
    failed = [r for r in good if not r['feasible']]
    return dict(intervals=len(rows), feasible_intervals=sum(r['feasible'] for r in good),
                violation_intervals=len(failed), violation_h=len(failed)*step_s/3600,
                unresolved_intervals=len(rows)-len(good),
                min_voltage_pu=min((r['min_voltage_pu'] for r in good), default=None),
                max_voltage_pu=max((r['max_voltage_pu'] for r in good), default=None),
                max_line_loading_percent=max((r['max_line_loading_percent'] for r in good), default=None),
                max_head_s_mva=max((r['head_s_mva'] for r in good), default=None),
                max_p_balance_error_mw=max((abs(r['active_power_balance_error_mw']) for r in good), default=None),
                max_q_balance_error_mvar=max((abs(r['reactive_power_balance_error_mvar']) for r in good), default=None))


def solver_crosschecks(evaluator, series, p0, alpha, cfg, pf):
    caps = np.array([r['pcc_upper_mw'] if r['pcc_upper_mw'] is not None else np.nan for r in series])
    indices = set(range(0, len(series), cfg['crosscheck_every_intervals']))
    indices.update((len(series)-1, int(np.argmax(alpha)), int(np.argmax(p0))))
    if np.isfinite(caps).any():
        indices.update((int(np.nanargmin(caps)), int(np.nanargmax(caps)), int(np.nanargmin(caps-p0))))
    checks = []
    for k in sorted(indices):
        points = [('no_storage', float(p0[k]), float(p0[k]*math.tan(math.acos(pf))))]
        for label in ('last_feasible', 'first_infeasible'):
            point = series[k].get(label)
            if point:
                points.append((label, point['pcc_p_mw'], point['pcc_q_mvar']))
        for label,p,q in points:
            bfsw = evaluator(float(alpha[k]), p, q)
            vb = evaluator.net.res_bus.vm_pu.to_numpy().copy()
            nr = tv.previous.core.solve(evaluator.net, head_limit_mva=evaluator.head_limit_mva, bus_label=2)
            if not nr.get('converged') or nr.get('failure') or not bfsw.get('converged'):
                checks.append(dict(interval=k, point=label, passed=False, bfsw=bfsw, nr=nr))
                continue
            difference = float(np.max(np.abs(vb-evaluator.net.res_bus.vm_pu.to_numpy())))
            checks.append(dict(interval=k, point=label, pcc_p_mw=p, pcc_q_mvar=q,
                               max_voltage_difference_pu=difference,
                               bfsw_feasible=bfsw['feasible'], nr_feasible=nr['feasible'],
                               passed=difference < 1e-6 and bfsw['feasible'] == nr['feasible']))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/ieee33_pcc_limits_v1.json')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    cfg = read(args.config)
    out = safe_name(args.output_dir or ROOT/cfg['outputs'])
    if not out.is_relative_to((ROOT/'outputs').resolve()):
        raise ValueError('Output must be a new folder inside project outputs')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refuse to overwrite existing experiment: {out}')
    ref = read(ROOT/cfg['network_reference'])
    background_cfg = read(ROOT/cfg['background_source_config'])
    source_audit = read(ROOT/cfg['background_source_audit'])
    frame = pd.read_csv(ROOT/cfg['background_profiles'])
    data, storage = tv.previous.inputs()
    p0 = np.asarray(data['no_storage_pcc_mw'], dtype=float)
    alpha = frame[cfg['background_scenario']+'_scale'].to_numpy()
    stamps = frame.aidc_timestamp_utc.tolist()
    assert cfg['background_scenario'] == 'peak_preserved'
    assert len(p0) == len(frame) == cfg['expected_intervals']
    assert cfg['step_s'] == background_cfg['alignment']['target_step_s'] == 300
    np.testing.assert_allclose(frame.time_h, data['time_h'], atol=1e-10)
    np.testing.assert_allclose(alpha, frame.raw_donor_aggregate_mw/frame.raw_donor_aggregate_mw.max(), atol=1e-12)
    assert abs(alpha.max()-1) < 1e-12
    assert cfg['reactive_policy']['pf'] == ref['fixed']['facility_lagging_pf']
    for item in source_audit['source_files'].values():
        assert sha(item['path']) == item['sha256'], 'Original SimBench source changed'
    frozen = protected_hashes()
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'config_snapshot.json', cfg)
    dump(out/'network_snapshot.json', ref)
    dump(out/'protected_inputs_before.json', frozen)
    input_config = tv.previous.native.read_config()
    provenance_paths = [args.config, ROOT/cfg['network_reference'], ROOT/cfg['background_source_config'],
                        ROOT/cfg['background_profiles'], ROOT/cfg['background_source_audit'],
                        ROOT/input_config['aidc']['profile'], ROOT/input_config['aidc']['summary']]
    provenance = {str(p): sha(p) for p in provenance_paths}
    frame[['interval','time_h','aidc_timestamp_utc']].assign(
        background_scale=alpha, background_p_mw=alpha*3.715, background_q_mvar=alpha*2.3,
        no_storage_pcc_mw=p0).to_csv(out/'inputs_5min.csv', index=False, encoding='utf-8-sig')
    tan = math.tan(math.acos(ref['fixed']['facility_lagging_pf']))
    prefix = 'constant_25_5_joint'
    oldp = data[prefix+'_pcc_mw']
    oldq = tv.previous.native.pcc_q(oldp, data[prefix+'_ess_charge_mw'], data[prefix+'_ess_discharge_mw'],
                                  ref['fixed']['facility_lagging_pf'])
    modes = dict(
        no_storage=(p0,p0*tan),
        existing_25_5_schedule=(oldp,oldq),
        rated_joint_charge=(p0+storage['total_charge_e_mw'], (p0+storage['tes_charge_e_mw'])*tan),
        rated_joint_discharge=(p0-storage['total_discharge_e_mw'], (p0-storage['tes_discharge_e_mw'])*tan))
    assert set(modes) == set(cfg['operating_checks'])
    results = {}
    started = time.perf_counter()
    for role in cfg['network_roles']:
        net = tv.build_network(ref, role)
        bg = net.load.index.copy()
        idx = tv.previous.core.add_aidc(net, ref['fixed']['connection_bus_1based'], 0, cfg['reactive_policy']['pf'])
        evaluator = ACOperatingPoint(net, bg, idx, ref['fixed']['head_limit_mva'])
        print(f'{role}: computing conditional PCC boundaries', flush=True)
        bundle = calculate_pcc_limits(evaluator, alpha, stamps, reactive_policy=cfg['reactive_policy'],
            search=cfg['search'], step_s=cfg['step_s'],
            progress=lambda done,total,unique: print(f'  boundaries {done}/{total}, {unique} unique conditions', flush=True))
        series = bundle['rows']
        # Full coarse-search provenance once per exact background value.
        searches = {str(r['background_scale']): {k:v for k,v in r.items() if k not in ('interval','timestamp_utc','time_h')}
                    for r in series}
        dump(out/f'{role}_search_audit.json', searches)
        compact = [{k:v for k,v in r.items() if k not in ('coarse_scan','origin')} for r in series]
        dump(out/f'{role}_limits.json', dict(bundle, rows=compact))
        caps = np.array([r['pcc_upper_mw'] if r['pcc_upper_mw'] is not None else np.nan for r in series])
        table = pd.DataFrame(dict(interval=np.arange(len(p0)), timestamp_utc=stamps, time_h=data['time_h'],
            background_p_mw=alpha*ref['fixed']['nominal_background_p_mw'],
            pcc_upper_mw=caps, no_storage_pcc_mw=p0, headroom_mw=caps-p0,
            status=[r['status'] for r in series],
            limiting_constraints=[';'.join(r['limiting_constraints']) for r in series],
            boundary_q_mvar=[reactive_power(float(p),cfg['reactive_policy']) if np.isfinite(p) else np.nan for p in caps]))
        table.to_csv(out/f'{role}_limits_5min.csv', index=False, encoding='utf-8-sig')
        operations = {}
        for name,(ps,qs) in modes.items():
            print(f'{role}: AC check {name}', flush=True)
            rows = []
            for k,(a,p,q) in enumerate(zip(alpha,ps,qs)):
                rows.append(dict(interval=k, **evaluator(float(a),float(p),float(q))))
                if k and k % 500 == 0:
                    print(f'  operating points {k}/{len(p0)}', flush=True)
            dump(out/f'{role}_{name}.json', rows)
            operations[name] = operating_summary(rows,cfg['step_s'])
            if name == 'no_storage':
                historical = read(ROOT/'outputs/ieee33_time_varying_background_v1'/f'{role}_peak_preserved_no_storage.json')
                assert len(historical) == len(rows)
                delta = max(abs(a['min_voltage_pu']-b['min_voltage_pu']) for a,b in zip(rows,historical))
                assert delta < 1e-8
                operations[name]['historical_replay_max_voltage_difference_pu'] = delta
        cross = solver_crosschecks(evaluator, series, p0, alpha, cfg, ref['fixed']['facility_lagging_pf'])
        dump(out/f'{role}_solver_crosschecks.json', cross)
        bounded = np.isfinite(caps)
        summary = dict(status_counts=dict(Counter(r['status'] for r in series)),
            limiting_constraint_counts=dict(Counter(c for r in series for c in r['limiting_constraints'])),
            unique_background_points=bundle['unique_background_points'],
            bound_min_mw=float(caps[bounded].min()) if bounded.any() else None,
            bound_mean_mw=float(caps[bounded].mean()) if bounded.any() else None,
            bound_max_mw=float(caps[bounded].max()) if bounded.any() else None,
            min_headroom_mw=float((caps-p0)[bounded].min()) if bounded.any() else None,
            minimum_headroom_interval=int(np.nanargmin(caps-p0)) if bounded.any() else None,
            above_cap_intervals=int(np.count_nonzero((p0-caps)[bounded] > 1e-7)),
            unknown_cap_intervals=int((~bounded).sum()),
            max_bracket_width_mw=max((r.get('bracket_width_mw',0) for r in series)),
            operations=operations, crosscheck_count=len(cross),
            crosschecks_passed=all(r['passed'] for r in cross))
        results[role] = summary
        print(f'{role}: {summary}', flush=True)
    unchanged = {p: sha(ROOT/p) == digest for p,digest in frozen.items()}
    assert all(unchanged.values()), 'Protected source/result changed'
    verification = dict(
        adopted_peak_matches_3_715_mw=abs(float((alpha*3.715).max())-3.715)<1e-12,
        exact_time_axis=True, protected_inputs_unchanged=all(unchanged.values()),
        all_boundaries_resolved=all(r['unknown_cap_intervals']==0 for r in results.values()),
        all_brackets_within_tolerance=all(r['max_bracket_width_mw']<=cfg['search']['tolerance_mw'] for r in results.values()),
        independent_nr_crosschecks_passed=all(r['crosschecks_passed'] for r in results.values()),
        all_operating_points_resolved=all(op['unresolved_intervals']==0 for r in results.values() for op in r['operations'].values()),
        ac_balances_within_1e_6=all(op['max_p_balance_error_mw']<1e-6 and op['max_q_balance_error_mvar']<1e-6
                                 for r in results.values() for op in r['operations'].values()))
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(), config=cfg,
        scope='Conditional fixed-PF AC import boundaries and operating-point comparisons; not storage rescheduling.',
        duration_h=len(p0)*cfg['step_s']/3600,
        background=dict(min_mw=float((alpha*3.715).min()),mean_mw=float((alpha*3.715).mean()),max_mw=float((alpha*3.715).max())),
        aidc=dict(min_mw=float(p0.min()),mean_mw=float(p0.mean()),max_mw=float(p0.max())),
        storage_rated_envelope=storage, results=results, verification=verification,
        protected_inputs_unchanged=unchanged, input_sha256=provenance,
        source_provenance=source_audit,
        software={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','pandapower','simbench')},
        storage_reoptimized=False, network_retuned=False, scheduler_ready=False,
        elapsed_s=time.perf_counter()-started)
    dump(out/'results.json', summary)
    dump(out/'verification.json', verification)
    print(f'Completed: {out}\nVerification: {verification}', flush=True)
    if not all(verification.values()):
        raise RuntimeError('Calculation completed with unresolved validation items; inspect results')


if __name__ == '__main__':
    main()
