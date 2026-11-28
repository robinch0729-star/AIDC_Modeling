"""Independent hourly firm-service cost experiments with causal notification.

Reuses manifest-pinned physics and the existing joint billing/service solver.
Nothing in archived experiments is edited. Every feasible case gets physical,
notification-prefix, billing, service and complete AC power-flow validation.
"""
import argparse
import importlib.metadata
import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients
from notice import frozen_prefix

HERE = Path(__file__).resolve().parent
DT = 1 / 12


def load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(a, b, tolerance=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)


def run(out, resume=False):
    cfg = read(HERE / 'config.json')
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError('Use a fresh output directory or --resume for this exact experiment')
    base_dir = ROOT / cfg['baseline_dir']
    parent = base_dir.parent
    raw = pd.read_csv(base_dir / 'schedule_and_ac_5min.csv')
    bs = read(base_dir / 'summary.json')
    parent_setup = read(parent / 'setup.json')
    manifest = read(parent / 'output_manifest.json')
    for name in ('schedule_and_ac_5min.csv', 'summary.json'):
        p = base_dir / name
        assert sha(p) == manifest[p.relative_to(parent).as_posix()]
    assert bs['all_passed'] and bs['head_mva'] == cfg['upstream_limit_mva'] == 32
    assert bs['certificate']['absolute_gap_krw'] <= .02
    for key in ('effective_external_billing_floor_mw', 'demand_rate_krw_per_kw_month', 'discharge_wear_krw_per_kwh'):
        assert cfg[key] == parent_setup['config'][key]
    assert cfg['duration_hours'] == 1 and cfg['start_hours'] == list(range(14, 20))
    assert cfg['request_levels_mw'] == [.25, .5, .75, 1.]
    prior_event = read(ROOT / cfg['original_event_source'])['event']
    assert pd.Timestamp(prior_event['start_kst']).date().isoformat() == cfg['request_date_kst']
    times = pd.DatetimeIndex(pd.to_datetime(raw.tariff_timestamp_kst, utc=True)).tz_convert('Asia/Seoul')
    notice_time = pd.Timestamp(cfg['notice_timestamp_kst'])
    notice_ix, = np.flatnonzero(times == notice_time)
    notice_ix = int(notice_ix)
    assert notice_ix == 1025 and notice_time.hour == 13 and notice_time.minute == 30
    helper = load('experiments/cooling_flex_afternoon_peak_v1/run.py', '_heatmap_helpers')
    hist = load('experiments/cooling_storage_boundary_v1/schedule.py', '_heatmap_physics')
    billing = load('experiments/cooling_billing_peak_wear21_v1/run.py', '_heatmap_billing')
    flex = load('experiments/cooling_billing_flex_wear21_v1/combined_solver.py', '_heatmap_flex')
    caplib = hist.cap_module()
    settings = read(hist.STUDY / 'config.json')
    frame, model, st, tc, network, bg, alpha, bounds = caplib.load_inputs(settings)
    capfile = ROOT / parent_setup['physical_cap_csv']
    tab = hist.aligned_table(capfile, frame, bg, alpha, bounds)
    assert len(tab) == len(raw) == 1438 and st['step_s'] == 300
    close(raw.pcc_upper_mw, tab.pcc_upper_mw)
    np.testing.assert_array_equal(pd.to_datetime(raw.timestamp_utc, utc=True), pd.to_datetime(tab.timestamp_utc, utc=True))
    tariff = load('experiments/cooling_economic_dispatch_wallclock_v1/tariff.py', '_heatmap_tariff').tariff_frame(tab.timestamp_utc)
    close(raw.price_krw_per_kwh, tariff.price_krw_per_kwh)
    np.testing.assert_array_equal(raw.tou_period, tariff.tou_period)
    np.testing.assert_array_equal(pd.to_datetime(raw.tariff_timestamp_kst, utc=True), pd.to_datetime(tariff.tariff_timestamp_kst, utc=True))
    blocks, all_blocks, dropped = billing.billing_intervals(raw)
    assert len(blocks) == 224 and len(all_blocks) == 478
    rate, floor, wear = (cfg[x] for x in ('demand_rate_krw_per_kw_month', 'effective_external_billing_floor_mw', 'discharge_wear_krw_per_kwh'))
    assert billing.WEAR == wear

    def statistics(rows):
        d = billing.statistics(rows, blocks, all_blocks)
        d['basic_charge_krw_conditional'] = rate * 1000 * max(floor, d['meter_peak_mw'])
        d['total_cost_krw_conditional'] = d['variable_krw'] + d['basic_charge_krw_conditional']
        d['pcc_energy_mwh'] = float(rows.pcc_reconstructed_mw.sum() * DT)
        d['ess_charge_mwh'] = float(rows.ess_charge_mw.sum() * DT)
        d['tes_charge_mwh_th'] = float(rows.tes_charge_mw_th.sum() * DT)
        return d

    previous = statistics(raw)
    for key in ('purchase_krw', 'wear_krw', 'meter_peak_mw', 'total_cost_krw_conditional'):
        close(previous[key], bs['statistics'][key], .001)
    paths = [HERE / n for n in ('config.json', 'run.py', 'notice.py')]
    paths += [base_dir / n for n in ('schedule_and_ac_5min.csv', 'summary.json')]
    paths += [parent / n for n in ('setup.json', 'output_manifest.json', 'input_hashes.json')]
    paths += [ROOT / cfg['original_event_source'], capfile]
    hashes = read(parent / 'input_hashes.json').copy()
    hashes.update({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})

    def check_inputs():
        for p, digest in hashes.items():
            if sha(ROOT / p) != digest:
                raise RuntimeError(f'Frozen input changed: {p}')

    check_inputs()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'input_hashes.json').exists():
        assert read(out / 'input_hashes.json') == hashes, 'Cannot resume changed inputs'
    else:
        dump(out / 'input_hashes.json', hashes)
    coeff = marginal_pcc_coefficients(model, st['cop'], tc['pump_mw_per_mw_th'])
    baseline = raw.pcc_reconstructed_mw.to_numpy()
    caps = tab.pcc_upper_mw.to_numpy()
    prices = raw.price_krw_per_kwh.to_numpy()
    p_min = tab.no_storage_pcc_mw.to_numpy() - st['ess']['discharge_limit_mw'] - coeff['reduction_mwe_per_mwth'] * tab.tes_max_discharge_mw_th.to_numpy()
    dump(out / 'setup.json', dict(config=cfg, baseline_statistics=previous, notice_index=notice_ix,
        notice_source_utc=str(raw.timestamp_utc.iloc[notice_ix]),
        notice_soc={s: float(raw[f'{s}_soc_start'].iloc[notice_ix]) for s in ('ess', 'tes')},
        physical_cap_csv=capfile.relative_to(ROOT).as_posix(), storage=st, tes=tc, model=model,
        marginal_pcc_coefficients=coeff, eligible_quarters=len(blocks), complete_quarters=len(all_blocks),
        dropped_offpeak_blocks=dropped, executable=sys.executable,
        runtime={x: importlib.metadata.version(x) for x in ('numpy', 'scipy', 'pandas', 'pandapower')},
        notice_interpretation='Identical day-before 13:30 notice; preparation lead time varies from 24.5 to 29.5 hours. Old archived afternoon experiments did not freeze pre-notice dispatch.'))
    _, gridlib = caplib.load_helpers()
    evaluator = lru_cache(maxsize=None)(gridlib.make_evaluator(network, cfg['upstream_limit_mva']))
    base_rows = frame[list(caplib.FIELDS)].to_dict('records')
    cases = [('zero_service_control', 14, 0.)]
    cases += [(f'h{h}_r{int(round(r*100)):03d}', h, r) for h in cfg['start_hours'] for r in cfg['request_levels_mw']]
    results, flat = {}, []
    controls = ('ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th')
    state_cols = ('ess_energy_start_mwh', 'ess_energy_end_mwh', 'tes_energy_start_mwh_th', 'tes_energy_end_mwh_th')
    for name, hour, request in cases:
        dst = out / name
        if resume and (dst / 'summary.json').exists():
            result = read(dst / 'summary.json')
            results[name] = result
            if request:
                flat.append(result['comparison'])
            print(f'{name}: reused matching completed case', flush=True)
            continue
        start = pd.Timestamp(f"{cfg['request_date_kst']}T{hour:02d}:00:00+09:00")
        end = start + pd.Timedelta(hours=1)
        assert (start.date() - notice_time.date()).days == 1
        j, k = helper.event_indices(raw, start.isoformat(), end.isoformat())
        event = dict(start_index=j, end_index_exclusive=k, bins=k-j, start_kst=start.isoformat(),
            end_kst=end.isoformat(), start_source_utc=str(raw.timestamp_utc.iloc[j]),
            notice_kst=notice_time.isoformat(), lead_hours=(start-notice_time).total_seconds()/3600,
            tariff_periods=list(raw.tou_period.iloc[j:k].unique()),
            baseline_min_headroom_mva=float((32-raw.head_s_mva.iloc[j:k]).min()))
        screen = pd.DataFrame(dict(interval=np.arange(j,k), tariff_timestamp_kst=raw.tariff_timestamp_kst.iloc[j:k],
            baseline_pcc_mw=baseline[j:k], requested_pcc_upper_mw=baseline[j:k]-request,
            optimistic_minimum_pcc_mw=p_min[j:k], optimistic_additional_reduction_mw=baseline[j:k]-p_min[j:k],
            shortage_against_request_mw=np.maximum(p_min[j:k]-(baseline[j:k]-request),0.),
            baseline_ess_discharge_mw=raw.ess_discharge_mw.iloc[j:k],
            baseline_tes_discharge_mw_th=raw.tes_discharge_mw_th.iloc[j:k]))
        blocked = screen.shortage_against_request_mw.to_numpy() > 1e-7
        dst.mkdir(exist_ok=True)
        screen.to_csv(dst / 'event_power_bound.csv', index=False, encoding='utf-8-sig')
        row = dict(case=name, start_hour=hour, request_mw=request, requested_kwh=request*1000,
            optimistic_firm_additional_mw=float(screen.optimistic_additional_reduction_mw.min()),
            blocked_bins_by_output=int(blocked.sum()), baseline_min_headroom_mva=event['baseline_min_headroom_mva'])
        print(f'{name}: {start:%H:%M}-{end:%H:%M}, {request:g} MW; solving with frozen pre-notice history', flush=True)
        solver_calls = []
        underlying_milp = flex.milp

        def record_solve(*args, **kwargs):
            r = underlying_milp(*args, **kwargs)
            solver_calls.append(dict(status=int(r.status), success=bool(r.success), message=str(r.message),
                has_solution=r.x is not None, relaxation='integrality' not in kwargs))
            return r

        try:
            with patch.object(flex, 'milp', record_solve):
                with flex.billing_firm_service(blocks, floor, rate, baseline, caps, j, k, request, request, 0., DT) as cert:
                    with frozen_prefix(raw, notice_ix) as notice_evidence:
                        sol = solve_economic_schedule(base_rows, caps, tc, model, st['ess'], dt_h=DT, cop=st['cop'],
                            time_limit_s=cfg['time_limit_s'], initial_ess_soc=st['initial_soc'], terminal_ess_soc=st['terminal_soc'],
                            initial_tes_soc=st['initial_soc'], terminal_tes_soc=st['terminal_soc'], use_ess=True, use_tes=True,
                            prices_krw_per_kwh=prices, degradation_krw_per_kwh=wear,
                            tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
                            tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
        except RuntimeError as exc:
            proof = solver_calls[-1] if solver_calls else {}
            if request and proof.get('status') == 2:
                reason = 'output_limit' if blocked.any() else 'time_coupled_constraints'
                row.update(status='infeasible', infeasibility_reason=reason,
                    additional_total_krw=None, break_even_krw_per_kwh=None, credited_kwh=None)
                result = dict(comparison=row, event=event, feasible=False, validation_passed=True,
                    solver_calls=solver_calls, error=str(exc),
                    proof='LP relaxation infeasible, so the MILP is infeasible.' if proof.get('relaxation') else 'MILP solver certified infeasibility.',
                    physical_bound_also_blocks=bool(blocked.any()),
                    scope='Under frozen baseline, prefix, conservative scalar PCC envelope and current storage model. No nonexistent schedule is priced; no partial delivery counted.')
                dump(dst / 'summary.json', result)
                results[name] = result
                flat.append(row)
                pd.DataFrame(flat).to_csv(out / 'comparison.csv', index=False, encoding='utf-8-sig')
                print(f'{name}: INFEASIBLE ({reason}; {blocked.sum()} bins fail optimistic output bound)', flush=True)
                continue
            raise
        if not sol['optimal'] or not all(sol['checks'].values()):
            raise RuntimeError(f'Kernel failed: {sol["status"]}, {sol["checks"]}')
        audit, rows = hist.audit(frame, tab, sol, tc, model, st, settings['facility_lagging_pf'], True, True)
        assert audit['passed'], audit
        for c in controls + state_cols:
            close(rows[c].iloc[:notice_ix], raw[c].iloc[:notice_ix])
        for s in ('ess', 'tes'):
            close(rows[f'{s}_soc_start'].iloc[notice_ix], raw[f'{s}_soc_start'].iloc[notice_ix])
        close(rows.pcc_reconstructed_mw.iloc[:notice_ix], raw.pcc_reconstructed_mw.iloc[:notice_ix])
        for c in ('tariff_timestamp_kst', 'tou_period', 'price_krw_per_kwh', 'tou_energy_rate_krw_per_kwh', 'flat_adders_krw_per_kwh'):
            rows[c] = raw[c]
        stats = statistics(rows)
        close(stats['variable_krw'], sol['metrics']['total_cost_krw'], .005)
        close(stats['meter_peak_mw'], cert['meter_peak_mw'])
        close(stats['basic_charge_krw_conditional'], cert['demand_charge_krw'], .005)
        delta = stats['total_cost_krw_conditional'] - previous['total_cost_krw_conditional']
        if delta < -.02 or (not request and abs(delta) > .02):
            raise RuntimeError(f'Frozen baseline/control mismatch: {delta} KRW')
        print(f'{name}: certified optimum; additional {delta:.6f} KRW; AC replay 1,438 bins', flush=True)
        ac = [evaluator(float(a), float(p), float(q)) for a,p,q in zip(alpha, rows.pcc_reconstructed_mw, rows.pcc_q_mvar)]
        grid = gridlib.summarize(ac, cfg['upstream_limit_mva'])
        assert grid['intervals'] == len(raw) and grid['violation_intervals'] == grid['unresolved_intervals'] == 0, grid
        for c in ('min_voltage_pu', 'max_voltage_pu', 'max_line_loading_percent', 'head_s_mva'):
            rows[c] = [x[c] for x in ac]
        close([rows.ess_soc_start.iloc[0], rows.ess_soc_end.iloc[-1], rows.tes_soc_start.iloc[0], rows.tes_soc_end.iloc[-1]], [.5]*4)
        reduction = baseline - rows.pcc_reconstructed_mw.to_numpy()
        assert reduction[j:k].min() >= request-1e-7
        ed = rows.ess_discharge_mw.to_numpy() - raw.ess_discharge_mw.to_numpy()
        ec = raw.ess_charge_mw.to_numpy() - rows.ess_charge_mw.to_numpy()
        td = coeff['reduction_mwe_per_mwth'] * (rows.tes_discharge_mw_th.to_numpy() - raw.tes_discharge_mw_th.to_numpy())
        tq = coeff['increase_mwe_per_mwth'] * (raw.tes_charge_mw_th.to_numpy() - rows.tes_charge_mw_th.to_numpy())
        close(ed+ec+td+tq, reduction)
        credit = request*1000
        row.update(status='optimal', infeasibility_reason=None, credited_kwh=credit,
            actual_reduction_kwh=float(reduction[j:k].sum()*DT*1000),
            minimum_reduction_mw=float(reduction[j:k].min()), maximum_reduction_mw=float(reduction[j:k].max()),
            additional_purchase_krw=stats['purchase_krw']-previous['purchase_krw'],
            additional_wear_krw=stats['wear_krw']-previous['wear_krw'],
            additional_basic_krw=stats['basic_charge_krw_conditional']-previous['basic_charge_krw_conditional'],
            additional_total_krw=delta, break_even_krw_per_kwh=delta/credit if credit else None,
            ess_incremental_contribution_kwh=float((ed+ec)[j:k].sum()*DT*1000),
            tes_incremental_contribution_kwh_at_pcc=float((td+tq)[j:k].sum()*DT*1000),
            ess_additional_discharge_kwh=float(ed[j:k].sum()*DT*1000),
            ess_avoided_charge_kwh=float(ec[j:k].sum()*DT*1000),
            tes_additional_discharge_kwh_at_pcc=float(td[j:k].sum()*DT*1000),
            tes_avoided_charge_kwh_at_pcc=float(tq[j:k].sum()*DT*1000),
            absolute_gap_krw=cert['absolute_gap_krw'], meter_peak_mw=stats['meter_peak_mw'],
            ac_violation_intervals=grid['violation_intervals'], ac_unresolved_intervals=grid['unresolved_intervals'])
        rows['baseline_pcc_mw'] = baseline
        rows['additional_reduction_mw'] = reduction
        rows['additional_ess_contribution_mw'] = ed+ec
        rows['additional_tes_contribution_mw_at_pcc'] = td+tq
        rows['in_event'] = (np.arange(len(rows)) >= j) & (np.arange(len(rows)) < k)
        rows['before_notice'] = np.arange(len(rows)) < notice_ix
        rows['cost_purchase_krw'] = rows.pcc_reconstructed_mw*DT*1000*prices
        rows['cost_ess_cycling_krw'] = rows.ess_discharge_mw*DT*1000*wear
        for c in controls:
            rows[f'baseline_{c}'] = raw[c]
        result = dict(comparison=row, event=event, feasible=True, all_passed=True, statistics=stats,
            certificate=cert, notification=notice_evidence, physical_audit=audit, grid=grid,
            solver_calls=solver_calls, event_soc={s: dict(baseline_start=float(raw[f'{s}_soc_start'].iloc[j]),
                request_start=float(rows[f'{s}_soc_start'].iloc[j]), baseline_end=float(raw[f'{s}_soc_end'].iloc[k-1]),
                request_end=float(rows[f'{s}_soc_end'].iloc[k-1])) for s in ('ess','tes')},
            allocation_note='One optimal allocation; equal-cost device/time allocations and overdelivery may be nonunique. Only requested energy is credited.')
        rows.to_csv(dst / 'schedule_and_ac_5min.csv', index=False, encoding='utf-8-sig')
        rows.iloc[j:k].to_csv(dst / 'event_12_bins.csv', index=False, encoding='utf-8-sig')
        dump(dst / 'solver_physical_replay.json', {key:value for key,value in sol.items() if key not in ('rows','schedule')})
        dump(dst / 'summary.json', result)
        results[name] = result
        if request:
            flat.append(row)
            pd.DataFrame(flat).to_csv(out / 'comparison.csv', index=False, encoding='utf-8-sig')
        print(f'{name}: PASS; break-even={row["break_even_krw_per_kwh"]}', flush=True)
    check_inputs()
    assert len(flat) == 24 and len(results) == 25
    dump(out / 'summary.json', dict(config=cfg, baseline_statistics=previous, notification_index=notice_ix,
        cases=flat, results_by_case={k:v['comparison'] for k,v in results.items()},
        feasible_cases=sum(r['status']=='optimal' for r in flat), infeasible_cases=sum(r['status']=='infeasible' for r in flat),
        experiment_completed=True, all_inputs_unchanged=True,
        grid_scope='All 1,438 intervals of every feasible schedule replayed using actual P/Q, not just service bins.',
        perfect_foresight_scope='Future load and tariff remain known after notice; no forecast error experiment yet.'))
    dump(out / 'output_manifest.json', {p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'output_manifest.json'})
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / HERE.name)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.out.resolve(), args.resume)
