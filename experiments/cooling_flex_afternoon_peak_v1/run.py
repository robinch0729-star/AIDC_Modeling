"""Reoptimize a fixed afternoon service against an unchanged full-cost baseline.

All previous schedules are read-only. Exports fresh full-period AC validation,
cost decomposition, per-bin delivery and incremental ESS/TES contributions.
"""
import argparse
import importlib.metadata
import importlib.util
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

HERE = Path(__file__).resolve().parent
DT = 1 / 12


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(a, b, tolerance=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)


def event_indices(rows, start, end):
    times = pd.DatetimeIndex(pd.to_datetime(rows.tariff_timestamp_kst, utc=True)).tz_convert('Asia/Seoul')
    if times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError('Invalid schedule timestamps')
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None or end - start != pd.Timedelta(hours=1):
        raise ValueError('Expected one timezone-aware hour')
    ix = np.flatnonzero((times >= start) & (times < end))
    if len(ix) != 12:
        raise ValueError('Event must contain twelve existing five-minute intervals')
    np.testing.assert_array_equal(times[ix], pd.date_range(start, end, freq='5min', inclusive='left'))
    np.testing.assert_array_equal(ix, np.arange(ix[0], ix[0] + 12))
    return int(ix[0]), int(ix[-1] + 1)


def run(out):
    cfg = read(HERE / 'config.json')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a fresh output directory; archived results cannot be overwritten')
    base_dir = ROOT / cfg['baseline_dir']
    parent = base_dir.parent
    raw = pd.read_csv(base_dir / 'schedule_and_ac_5min.csv')
    baseline_summary = read(base_dir / 'summary.json')
    parent_setup = read(parent / 'setup.json')
    assert baseline_summary['all_passed'] and baseline_summary['head_mva'] == cfg['upstream_limit_mva'] == 32
    assert baseline_summary['certificate']['absolute_gap_krw'] <= .02
    assert baseline_summary['grid']['violation_intervals'] == baseline_summary['grid']['unresolved_intervals'] == 0
    for key in ('effective_external_billing_floor_mw', 'demand_rate_krw_per_kw_month', 'discharge_wear_krw_per_kwh'):
        assert cfg[key] == parent_setup['config'][key]
    manifest = read(parent / 'output_manifest.json')
    for name in ('schedule_and_ac_5min.csv', 'summary.json'):
        path = base_dir / name
        assert sha(path) == manifest[path.relative_to(parent).as_posix()]
    original_event = read(ROOT / cfg['original_event_source'])['event']
    assert pd.Timestamp(cfg['event_start_kst']).date() == pd.Timestamp(original_event['start_kst']).date()
    j, k = event_indices(raw, cfg['event_start_kst'], cfg['event_end_kst'])
    event = dict(start_index=j, end_index_exclusive=k, bins=k-j,
        start_kst=cfg['event_start_kst'], end_kst=cfg['event_end_kst'],
        start_source_utc=str(raw.timestamp_utc.iloc[j]),
        end_source_utc=str(pd.Timestamp(raw.timestamp_utc.iloc[k-1]) + pd.Timedelta(minutes=5)),
        selection='User-fixed representative afternoon hour; original event date retained',
        tariff_periods=list(raw.tou_period.iloc[j:k].unique()),
        mean_baseline_headroom_mva=float((32 - raw.head_s_mva.iloc[j:k]).mean()))
    hist = load('experiments/cooling_storage_boundary_v1/schedule.py', '_afternoon_physics')
    billing = load('experiments/cooling_billing_peak_wear21_v1/run.py', '_afternoon_billing')
    flex = load('experiments/cooling_billing_flex_wear21_v1/combined_solver.py', '_afternoon_flex')
    caplib = hist.cap_module()
    settings = read(hist.STUDY / 'config.json')
    frame, model, st, tc, network, bg, alpha, bounds = caplib.load_inputs(settings)
    capfile = ROOT / parent_setup['physical_cap_csv']
    tab = hist.aligned_table(capfile, frame, bg, alpha, bounds)
    assert len(tab) == len(raw) == 1438 and st['step_s'] == 300
    close(raw.pcc_upper_mw, tab.pcc_upper_mw)
    np.testing.assert_array_equal(pd.to_datetime(raw.timestamp_utc, utc=True), pd.to_datetime(tab.timestamp_utc, utc=True))
    tariff = load('experiments/cooling_economic_dispatch_wallclock_v1/tariff.py', '_afternoon_tariff').tariff_frame(tab.timestamp_utc)
    close(raw.price_krw_per_kwh, tariff.price_krw_per_kwh)
    np.testing.assert_array_equal(raw.tou_period, tariff.tou_period)
    np.testing.assert_array_equal(pd.to_datetime(raw.tariff_timestamp_kst, utc=True), pd.to_datetime(tariff.tariff_timestamp_kst, utc=True))
    blocks, all_blocks, dropped = billing.billing_intervals(raw)
    assert len(blocks) == 224 and len(all_blocks) == 478
    rate, floor, wear = (cfg[x] for x in ('demand_rate_krw_per_kw_month', 'effective_external_billing_floor_mw', 'discharge_wear_krw_per_kwh'))
    assert billing.WEAR == wear
    def statistics(rows):
        result = billing.statistics(rows, blocks, all_blocks)
        result['basic_charge_krw_conditional'] = rate * 1000 * max(floor, result['meter_peak_mw'])
        result['total_cost_krw_conditional'] = result['variable_krw'] + result['basic_charge_krw_conditional']
        result['pcc_energy_mwh'] = float(rows.pcc_reconstructed_mw.sum() * DT)
        result['ess_charge_mwh'] = float(rows.ess_charge_mw.sum() * DT)
        result['tes_charge_mwh_th'] = float(rows.tes_charge_mw_th.sum() * DT)
        result['five_minute_peak_mw'] = float(rows.pcc_reconstructed_mw.max())
        return result
    previous = statistics(raw)
    for key in ('purchase_krw', 'wear_krw', 'meter_peak_mw', 'total_cost_krw_conditional'):
        close(previous[key], baseline_summary['statistics'][key], .001)
    paths = [HERE / 'config.json', Path(__file__), base_dir / 'schedule_and_ac_5min.csv',
        base_dir / 'summary.json', parent / 'setup.json', parent / 'output_manifest.json',
        parent / 'input_hashes.json', ROOT / cfg['original_event_source']]
    hashes = read(parent / 'input_hashes.json').copy()
    hashes.update({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
    def check_inputs():
        for p, digest in hashes.items():
            if sha(ROOT / p) != digest:
                raise RuntimeError(f'Frozen input changed: {p}')
    check_inputs()
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'input_hashes.json', hashes)
    coeff = marginal_pcc_coefficients(model, st['cop'], tc['pump_mw_per_mw_th'])
    # This is an optimistic output-only bound: SOC, recharge and duration are
    # deliberately ignored. Failure even here is a strict infeasibility proof.
    p_min = (tab.no_storage_pcc_mw.to_numpy() - st['ess']['discharge_limit_mw']
             - coeff['reduction_mwe_per_mwth'] * tab.tes_max_discharge_mw_th.to_numpy())
    screen = pd.DataFrame(dict(interval=np.arange(len(raw)), tariff_timestamp_kst=raw.tariff_timestamp_kst,
        no_storage_pcc_mw=tab.no_storage_pcc_mw, baseline_pcc_mw=raw.pcc_reconstructed_mw,
        requested_pcc_upper_mw=raw.pcc_reconstructed_mw-cfg['request_mw'],
        optimistic_minimum_pcc_mw=p_min,
        optimistic_additional_reduction_mw=raw.pcc_reconstructed_mw-p_min,
        shortage_against_request_mw=np.maximum(p_min-(raw.pcc_reconstructed_mw-cfg['request_mw']),0.),
        baseline_ess_discharge_mw=raw.ess_discharge_mw,
        baseline_tes_discharge_mw_th=raw.tes_discharge_mw_th,
        ess_discharge_limit_mw=st['ess']['discharge_limit_mw'],
        tes_discharge_limit_mw_th=tab.tes_max_discharge_mw_th)).iloc[j:k].copy()
    screen['output_bound_blocks_request'] = screen.shortage_against_request_mw > 1e-7
    screen.to_csv(out / 'event_power_bound.csv', index=False, encoding='utf-8-sig')
    dump(out / 'power_bound_certificate.json', dict(
        method='No-storage PCC less maximum ESS and TES electrical contributions; ignores energy/SOC coupling',
        tes_reduction_mwe_per_mwth=coeff['reduction_mwe_per_mwth'],
        any_output_bound_blocks_request=bool(screen.output_bound_blocks_request.any()),
        blocked_bins=int(screen.output_bound_blocks_request.sum()),
        optimistic_firm_additional_mw=float(screen.optimistic_additional_reduction_mw.min()),
        optimistic_hourly_additional_energy_kwh=float(screen.optimistic_additional_reduction_mw.sum()*DT*1000),
        scope='Only an upper bound on incremental service against this exact frozen schedule; not an achievable hourly-energy schedule.'))
    dump(out / 'setup.json', dict(config=cfg, event=event, baseline_statistics=previous,
        physical_cap_csv=capfile.relative_to(ROOT).as_posix(), marginal_pcc_coefficients=coeff,
        storage=st, tes=tc, model=model, eligible_quarters=len(blocks), all_complete_quarters=len(all_blocks),
        dropped_offpeak_blocks=dropped,
        runtime={x: importlib.metadata.version(x) for x in ('numpy', 'scipy', 'pandas', 'pandapower')},
        executable=sys.executable))
    _, gridlib = caplib.load_helpers()
    evaluator = lru_cache(maxsize=None)(gridlib.make_evaluator(network, cfg['upstream_limit_mva']))
    baseline = raw.pcc_reconstructed_mw.to_numpy()
    caps = tab.pcc_upper_mw.to_numpy()
    prices = raw.price_krw_per_kwh.to_numpy()
    results = {}
    for name, request in (('zero_service_control', 0.), ('forced_0p5', cfg['request_mw'])):
        print(f'{name}: optimizing against frozen baseline; event {j}:{k}', flush=True)
        solver_calls = []
        underlying_milp = flex.milp
        def record_solve(*args, **kwargs):
            result = underlying_milp(*args, **kwargs)
            solver_calls.append(dict(status=int(result.status), success=bool(result.success),
                message=str(result.message), has_solution=result.x is not None,
                relaxation='integrality' not in kwargs))
            return result
        try:
            with patch.object(flex, 'milp', record_solve):
                with flex.billing_firm_service(blocks, floor, rate, baseline, caps, j, k, request, request, 0., DT) as cert:
                    sol = solve_economic_schedule(frame[list(caplib.FIELDS)].to_dict('records'), caps, tc, model, st['ess'],
                        dt_h=DT, cop=st['cop'], time_limit_s=cfg['time_limit_s'],
                        initial_ess_soc=st['initial_soc'], terminal_ess_soc=st['terminal_soc'],
                        initial_tes_soc=st['initial_soc'], terminal_tes_soc=st['terminal_soc'],
                        use_ess=True, use_tes=True, prices_krw_per_kwh=prices, degradation_krw_per_kwh=wear,
                        tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
                        tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
        except RuntimeError as exc:
            if (name != 'forced_0p5' or len(solver_calls) != 1 or solver_calls[0]['status'] != 2
                    or not solver_calls[0]['relaxation'] or not screen.output_bound_blocks_request.any()):
                raise
            result = dict(case=name, head_mva=cfg['upstream_limit_mva'], event=event,
                status='infeasible', feasible=False, solver_calls=solver_calls, error=str(exc),
                proof='The full model LP relaxation is infeasible, hence its MILP is infeasible. Independent output-only bound also excludes the requested PCC at two bins.',
                service=dict(requested_mw=request, requested_kwh=request*(k-j)*DT*1000,
                    credited_kwh=None, actual_reduction_kwh=None,
                    additional_total_krw=None, break_even_krw_per_kwh=None),
                binding_rows=screen.loc[screen.output_bound_blocks_request].to_dict('records'),
                validation_passed=True,
                scope='No feasible request schedule, no AC replay for nonexistent schedule, no cost/break-even price assigned.')
            case = out / name
            case.mkdir(exist_ok=False)
            dump(case / 'summary.json', result)
            results[name] = result
            print(f'{name}: INFEASIBLE certified by LP relaxation and independent port bound', flush=True)
            continue
        if not sol['optimal'] or not all(sol['checks'].values()):
            raise RuntimeError(f'Kernel failed: {sol["status"]}')
        audit, rows = hist.audit(frame, tab, sol, tc, model, st, settings['facility_lagging_pf'], True, True)
        if not audit['passed']:
            raise RuntimeError(f'Independent physics failed: {audit}')
        for col in ('tariff_timestamp_kst', 'tou_period', 'price_krw_per_kwh', 'tou_energy_rate_krw_per_kwh', 'flat_adders_krw_per_kwh'):
            rows[col] = raw[col]
        stats = statistics(rows)
        close(stats['variable_krw'], sol['metrics']['total_cost_krw'], .005)
        close(stats['meter_peak_mw'], cert['meter_peak_mw'])
        close(stats['basic_charge_krw_conditional'], cert['demand_charge_krw'], .005)
        delta = stats['total_cost_krw_conditional'] - previous['total_cost_krw_conditional']
        if delta < -.02 or (name == 'zero_service_control' and abs(delta) > .02):
            raise RuntimeError(f'Frozen baseline/control mismatch: {delta} KRW')
        print(f'{name}: certified optimum; additional cost={delta:.9f} KRW; AC replay', flush=True)
        ac = []
        for index, (a, p, q) in enumerate(zip(alpha, rows.pcc_reconstructed_mw, rows.pcc_q_mvar)):
            ac.append(evaluator(float(a), float(p), float(q)))
            if (index + 1) % 500 == 0:
                print(f'{name}: AC {index+1}/{len(rows)}', flush=True)
        grid = gridlib.summarize(ac, cfg['upstream_limit_mva'])
        if grid['intervals'] != len(raw) or grid['violation_intervals'] or grid['unresolved_intervals']:
            raise RuntimeError(f'Full-period AC replay failed: {grid}')
        for col in ('min_voltage_pu', 'max_voltage_pu', 'max_line_loading_percent', 'head_s_mva'):
            rows[col] = [x[col] for x in ac]
        close([rows.ess_soc_start.iloc[0], rows.ess_soc_end.iloc[-1], rows.tes_soc_start.iloc[0], rows.tes_soc_end.iloc[-1]], [.5] * 4)
        reduction = baseline - rows.pcc_reconstructed_mw.to_numpy()
        if reduction[j:k].min() < request - 1e-7:
            raise RuntimeError('Firm per-bin delivery failed')
        ed = rows.ess_discharge_mw.to_numpy() - raw.ess_discharge_mw.to_numpy()
        ec = raw.ess_charge_mw.to_numpy() - rows.ess_charge_mw.to_numpy()
        td = coeff['reduction_mwe_per_mwth'] * (rows.tes_discharge_mw_th.to_numpy() - raw.tes_discharge_mw_th.to_numpy())
        tq = coeff['increase_mwe_per_mwth'] * (raw.tes_charge_mw_th.to_numpy() - rows.tes_charge_mw_th.to_numpy())
        close(ed + ec + td + tq, reduction)
        credit = request * (k - j) * DT * 1000
        service = dict(requested_mw=request, credited_kwh=credit,
            actual_reduction_kwh=float(reduction[j:k].sum() * DT * 1000),
            minimum_reduction_mw=float(reduction[j:k].min()), maximum_reduction_mw=float(reduction[j:k].max()),
            additional_purchase_krw=stats['purchase_krw'] - previous['purchase_krw'],
            additional_wear_krw=stats['wear_krw'] - previous['wear_krw'],
            additional_basic_krw=stats['basic_charge_krw_conditional'] - previous['basic_charge_krw_conditional'],
            additional_total_krw=delta, break_even_krw_per_kwh=delta / credit if credit else None,
            ess_incremental_contribution_kwh=float((ed + ec)[j:k].sum() * DT * 1000),
            tes_incremental_contribution_kwh_at_pcc=float((td + tq)[j:k].sum() * DT * 1000),
            ess_additional_discharge_kwh=float(ed[j:k].sum() * DT * 1000),
            ess_avoided_charge_kwh=float(ec[j:k].sum() * DT * 1000),
            tes_additional_discharge_kwh_at_pcc=float(td[j:k].sum() * DT * 1000),
            tes_avoided_charge_kwh_at_pcc=float(tq[j:k].sum() * DT * 1000),
            baseline_start_soc={s: float(raw[f'{s}_soc_start'].iloc[j]) for s in ('ess', 'tes')},
            request_start_soc={s: float(rows[f'{s}_soc_start'].iloc[j]) for s in ('ess', 'tes')},
            baseline_end_soc={s: float(raw[f'{s}_soc_end'].iloc[k-1]) for s in ('ess', 'tes')},
            request_end_soc={s: float(rows[f'{s}_soc_end'].iloc[k-1]) for s in ('ess', 'tes')},
            baseline_event_mean_pcc_mw=float(raw.pcc_reconstructed_mw.iloc[j:k].mean()),
            request_event_mean_pcc_mw=float(rows.pcc_reconstructed_mw.iloc[j:k].mean()),
            realized_split_note='One cost-optimal schedule; equal-cost device/time allocations may be nonunique.')
        rows['cost_purchase_krw'] = rows.pcc_reconstructed_mw * DT * 1000 * prices
        rows['cost_ess_cycling_krw'] = rows.ess_discharge_mw * DT * 1000 * wear
        rows['baseline_pcc_mw'] = baseline
        rows['additional_reduction_mw'] = reduction
        rows['additional_ess_contribution_mw'] = ed + ec
        rows['additional_tes_contribution_mw_at_pcc'] = td + tq
        rows['in_event'] = (np.arange(len(rows)) >= j) & (np.arange(len(rows)) < k)
        for col in ('ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th'):
            rows[f'baseline_{col}'] = raw[col]
        by_tariff = []
        for period in ('off_peak', 'mid_peak', 'peak'):
            ix = rows.tou_period == period
            by_tariff.append(dict(period=period, price_krw_per_kwh=float(prices[ix][0]),
                baseline_pcc_kwh=float(raw.pcc_reconstructed_mw[ix].sum() * DT * 1000),
                request_pcc_kwh=float(rows.pcc_reconstructed_mw[ix].sum() * DT * 1000),
                delta_pcc_kwh=float((rows.pcc_reconstructed_mw[ix] - raw.pcc_reconstructed_mw[ix]).sum() * DT * 1000),
                delta_purchase_krw=float((rows.pcc_reconstructed_mw[ix] - raw.pcc_reconstructed_mw[ix]).sum() * DT * 1000 * prices[ix][0])))
        result = dict(case=name, head_mva=cfg['upstream_limit_mva'], event=event,
            statistics=stats, certificate=cert, physical_audit=audit, grid=grid, service=service,
            changes_by_tariff=by_tariff, all_passed=True)
        case = out / name
        case.mkdir(exist_ok=False)
        rows.to_csv(case / 'schedule_and_ac_5min.csv', index=False, encoding='utf-8-sig')
        rows.iloc[j:k].to_csv(case / 'event_12_bins.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(by_tariff).to_csv(case / 'changes_by_tariff.csv', index=False, encoding='utf-8-sig')
        dump(case / 'summary.json', result)
        dump(case / 'solver_physical_replay.json', {key: value for key, value in sol.items() if key not in ('rows', 'schedule')})
        results[name] = result
        print(f'{name}: completed; delivered={service["actual_reduction_kwh"]:.6f} kWh, cost={delta:.6f} KRW', flush=True)
    check_inputs()
    dump(out / 'summary.json', dict(config=cfg, event=event, baseline_statistics=previous, results=results,
        experiment_completed=True, requested_service_feasible=results['forced_0p5'].get('status') != 'infeasible'))
    dump(out / 'output_manifest.json', {p.relative_to(out).as_posix(): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'output_manifest.json'})
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / HERE.name)
    args = parser.parse_args()
    run(args.out.resolve())
