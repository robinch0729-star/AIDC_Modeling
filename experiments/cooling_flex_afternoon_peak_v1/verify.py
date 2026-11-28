"""Independent replay of the fixed-hour feasibility experiment.

No optimizer or runner is imported. Reuses the earlier standard-library
physical reconstruction, which is independent of the scheduling kernel.
Checks saved AC results, not a second AC solve. A failed request must have
neither a schedule nor a cost/credit assigned.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT = ROOT / 'outputs' / HERE.name
SPEC = importlib.util.spec_from_file_location(
    '_afternoon_independent_physics',
    ROOT / 'experiments/cooling_peak_potential_flex_v1/verify.py')
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
read, csv_rows, sha, require, close = A.read, A.csv_rows, A.sha, A.require, A.close
DT = 1 / 12


def verify(out=DEFAULT):
    out = Path(out).resolve()
    cfg, setup, summary = read(HERE/'config.json'), read(out/'setup.json'), read(out/'summary.json')
    require(cfg == setup['config'] == summary['config'], 'config snapshots')
    require(summary['experiment_completed'] and summary['requested_service_feasible'] is False,
            'completed infeasible experiment')
    require(set(summary['results']) == {'zero_service_control', 'forced_0p5'}, 'case inventory')
    for key, expected in [('upstream_limit_mva', 32.), ('request_mw', .5),
                          ('effective_external_billing_floor_mw', 0.),
                          ('discharge_wear_krw_per_kwh', 21.),
                          ('demand_rate_krw_per_kw_month', 9810.)]:
        close(cfg[key], expected, 'policy '+key)
    hashes, outputs = read(out/'input_hashes.json'), read(out/'output_manifest.json')
    for rel, digest in hashes.items():
        require(sha(ROOT/rel) == digest, 'frozen input hash '+rel)
    for rel, digest in outputs.items():
        require(sha(out/rel) == digest, 'output hash '+rel)
    base_dir = ROOT/cfg['baseline_dir']
    require(cfg['baseline_dir'] == 'outputs/cooling_peak_potential_flex_v1/validated/head_32/economic_no_external_floor',
            'exact frozen full-cost baseline')
    baseline = csv_rows(base_dir/'schedule_and_ac_5min.csv')
    parent_manifest = read(base_dir.parent/'output_manifest.json')
    for name in ('schedule_and_ac_5min.csv', 'summary.json'):
        rel = (base_dir/name).relative_to(ROOT).as_posix()
        require(rel in hashes, 'baseline is pinned')
        require(sha(base_dir/name) == parent_manifest['economic_no_external_floor/'+name], 'archived baseline hash')
    event = setup['event']
    require(event == summary['event'], 'summary event')
    start, end = [datetime.fromisoformat(cfg[key]) for key in ('event_start_kst', 'event_end_kst')]
    original = read(ROOT/cfg['original_event_source'])['event']
    require(start.date() == datetime.fromisoformat(original['start_kst']).date(), 'original request date')
    require(start == datetime.fromisoformat('2026-05-14T14:00:00+09:00')
            and end-start == timedelta(hours=1), 'fixed afternoon hour')
    indices = [i for i, r in enumerate(baseline)
               if start <= datetime.fromisoformat(r['tariff_timestamp_kst']) < end]
    require(indices == list(range(1319, 1331)), 'event row selection')
    require((event['start_index'], event['end_index_exclusive'], event['bins']) == (1319, 1331, 12),
            'published event indices')
    require([datetime.fromisoformat(baseline[i]['tariff_timestamp_kst']) for i in indices]
            == [start+timedelta(minutes=5*k) for k in range(12)], '12 consecutive event bins')
    require({baseline[i]['tou_period'] for i in indices} == {'peak'}, 'peak tariff event')
    close(event['mean_baseline_headroom_mva'], math.fsum(32-float(baseline[i]['head_s_mva'])
          for i in indices)/12, 'mean event supply headroom')

    physcfg = read(ROOT/'experiments/cooling_pcc_limits_v1/config.json')
    physdir = ROOT/physcfg['baseline_dir']
    frame = csv_rows(physdir/'baseline_5min.csv')
    model, storage, tes = [read(physdir/name) for name in
                          ('model_config_snapshot.json', 'storage_config_snapshot.json', 'tes_config_snapshot.json')]
    require((model, storage, tes) == (setup['model'], setup['storage'], setup['tes']), 'physical snapshots')
    caps = csv_rows(ROOT/setup['physical_cap_csv'])
    base_result, layout = A.analyze(baseline, baseline, caps, frame, model, storage, tes,
                                   physcfg['facility_lagging_pf'], cfg, 32.)
    A.check_statistics(base_result['statistics'], read(base_dir/'summary.json')['statistics'], baseline, layout)

    # Derive the TES coefficient independently from component equations.
    plant, cop = model['plant'], storage['cop']
    heat_coef = 1/cop + (plant['condenser_pump_mw_per_mw_heat']
        + plant['tower_fan_mw_per_mw_heat']*(1+plant['condenser_pump_mw_per_mw_heat']))*(1+1/cop)
    pump, eff = tes['pump_mw_per_mw_th'], model['electrical']['transformer_efficiency']
    b = ((1-pump)*heat_coef-pump)/eff
    a = ((1+pump)*heat_coef+pump)/eff
    proof = read(out/'power_bound_certificate.json')
    close(b, proof['tes_reduction_mwe_per_mwth'], 'derived TES coefficient', 1e-12)
    screen, blocked, headroom = csv_rows(out/'event_power_bound.csv'), [], []
    require(len(screen) == 12, 'screen coverage')
    for i, row in zip(indices, screen):
        require(int(row['interval']) == i, 'screen row index')
        require(datetime.fromisoformat(row['tariff_timestamp_kst']) == datetime.fromisoformat(baseline[i]['tariff_timestamp_kst']),
                'screen timestamp')
        no_storage, base = float(baseline[i]['no_storage_pcc_mw']), float(baseline[i]['pcc_reconstructed_mw'])
        limit = float(caps[i]['tes_max_discharge_mw_th'])
        lower = no_storage-storage['ess']['discharge_limit_mw']-b*limit
        upper, room = base-.5, base-lower
        for key, expected in [('no_storage_pcc_mw', no_storage), ('baseline_pcc_mw', base),
                              ('requested_pcc_upper_mw', upper), ('optimistic_minimum_pcc_mw', lower),
                              ('optimistic_additional_reduction_mw', room),
                              ('shortage_against_request_mw', max(lower-upper, 0.)),
                              ('baseline_ess_discharge_mw', float(baseline[i]['ess_discharge_mw'])),
                              ('baseline_tes_discharge_mw_th', float(baseline[i]['tes_discharge_mw_th'])),
                              ('ess_discharge_limit_mw', storage['ess']['discharge_limit_mw']),
                              ('tes_discharge_limit_mw_th', limit)]:
            close(float(row[key]), expected, 'screen '+key)
        is_blocked = lower > upper+1e-7
        require(row['output_bound_blocks_request'] == str(is_blocked), 'screen blocked flag')
        headroom.append(room)
        if is_blocked:
            blocked.append(i)
            close(float(baseline[i]['ess_discharge_mw']), 1., 'baseline ESS at rating')
            close(float(baseline[i]['tes_discharge_mw_th']), 3., 'baseline TES at rating')
            close(room, 0., 'zero incremental output margin')
    require(blocked == [1325, 1329], 'independent two-bin output impossibility')
    require(proof['blocked_bins'] == 2 and proof['any_output_bound_blocks_request'], 'power proof flags')
    close(proof['optimistic_firm_additional_mw'], min(headroom), 'firm output bound')
    close(proof['optimistic_hourly_additional_energy_kwh'], math.fsum(headroom)*DT*1000,
          'hourly output-only energy bound', 1e-6)

    failed = read(out/'forced_0p5/summary.json')
    require(failed == summary['results']['forced_0p5'] and failed['event'] == event, 'failed case consistency')
    require(failed['status'] == 'infeasible' and failed['feasible'] is False, 'failed status')
    require(len(failed['solver_calls']) == 1, 'one full-model relaxation')
    call = failed['solver_calls'][0]
    require(call['status'] == 2 and call['relaxation'] and not call['has_solution'] and not call['success'],
            'LP relaxation infeasible, so its restricted integer model is infeasible')
    close(failed['service']['requested_mw'], .5, 'requested firm MW')
    close(failed['service']['requested_kwh'], 500., 'requested energy')
    for key in ('credited_kwh', 'actual_reduction_kwh', 'additional_total_krw', 'break_even_krw_per_kwh'):
        require(failed['service'][key] is None, 'no invented value for infeasible '+key)
    require(not (out/'forced_0p5/schedule_and_ac_5min.csv').exists(), 'no fabricated request schedule')
    require([row['interval'] for row in failed['binding_rows']] == blocked, 'published binding bins')

    control = read(out/'zero_service_control/summary.json')
    require(control == summary['results']['zero_service_control'] and control['event'] == event, 'control consistency')
    rows = csv_rows(out/'zero_service_control/schedule_and_ac_5min.csv')
    result, control_layout = A.analyze(rows, baseline, caps, frame, model, storage, tes,
                                      physcfg['facility_lagging_pf'], cfg, 32.)
    require(control_layout == layout, 'common calendar')
    for key, value in result['statistics'].items():
        if key in control['statistics']:
            close(value, control['statistics'][key], 'control stats '+key, .005 if 'krw' in key else 1e-7)
    A.verify_grid(result, control['grid'])
    cost_delta = result['statistics']['total_cost_krw_conditional']-base_result['statistics']['total_cost_krw_conditional']
    close(cost_delta, 0., 'control reproduces baseline optimum', .02)
    close(control['service']['additional_total_krw'], cost_delta, 'control published cost', .005)
    cert, st = control['certificate'], result['statistics']
    for key in ('accepted_mw', 'credited_kwh', 'minimum_service_mw', 'maximum_service_mw', 'reward_krw_per_kwh', 'revenue_krw'):
        close(cert[key], 0., 'zero control '+key)
    close(control['service']['credited_kwh'], 0., 'no credit to zero-obligation control')
    require(control['service']['break_even_krw_per_kwh'] is None, 'no control break-even')
    no_storage_cost = A.statistics(baseline, cfg, layout, no_storage=True)['purchase_krw']
    close(st['total_cost_krw_conditional'], no_storage_cost+cert['net_objective_excluding_constants_krw'], 'joint primal accounting', .005)
    gap = cert['net_objective_excluding_constants_krw']-cert['global_lower_bound_excluding_constants_krw']
    close(abs(gap), cert['absolute_gap_krw'], 'joint objective gap', 1e-6)
    require(abs(gap) <= cert['absolute_gap_tolerance_krw'] <= .02 and cert['maximum_constraint_violation'] <= 1e-8,
            'control certified optimum')
    replay = read(out/'zero_service_control/solver_physical_replay.json')
    require(replay['optimal'] and replay['feasible'] and all(replay['checks'].values()), 'kernel physical replay')
    reductions = []
    for i in indices:
        r, old = rows[i], baseline[i]
        reduction = float(old['pcc_reconstructed_mw'])-float(r['pcc_reconstructed_mw'])
        require(reduction >= -1e-7, 'zero control permits no event increase')
        contribution = (float(r['ess_discharge_mw'])-float(old['ess_discharge_mw'])
            +float(old['ess_charge_mw'])-float(r['ess_charge_mw'])
            +b*(float(r['tes_discharge_mw_th'])-float(old['tes_discharge_mw_th']))
            +a*(float(old['tes_charge_mw_th'])-float(r['tes_charge_mw_th'])))
        close(contribution, reduction, 'incremental decomposition')
        reductions.append(reduction)
    close(math.fsum(reductions)*DT*1000, control['service']['actual_reduction_kwh'], 'control energy', 1e-6)
    close(min(reductions), 0., 'control does not deliver positive firm service')
    report = dict(passed=True, scope='Independent arithmetic/physics replay and saved AC checks; not a second AC solve.',
        input_hashes_checked=len(hashes), output_hashes_checked=len(outputs), event_indices=indices,
        blocked_indices=blocked, tes_pcc_reduction_mwe_per_mwth=b,
        optimistic_firm_additional_mw=min(headroom), requested_service_infeasible=True,
        lp_relaxation_status=call['status'], request_cost_and_break_even_assigned=False,
        control_additional_cost_krw=cost_delta,
        control_uncredited_nonfirm_event_energy_kwh=math.fsum(reductions)*DT*1000,
        control_minimum_extra_mw=min(reductions), control_physics=result,
        verifier_sha256=sha(Path(__file__)))
    (out/'independent_recheck.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = verify(args.out)
    print(json.dumps({key: result[key] for key in ('passed', 'blocked_indices', 'control_additional_cost_krw',
          'control_uncredited_nonfirm_event_energy_kwh', 'control_minimum_extra_mw')}, indent=2))
