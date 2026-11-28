"""Peak potential, no-external-floor economic baseline, and forced extra service.

Create each supply-limit result in a fresh subdirectory; archived models/results
are read-only. See config scope before interpreting monetary results.
"""
import argparse
import importlib.metadata
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients
from minimax_solver import minimax_peak

HERE = Path(__file__).resolve().parent
DT = 1 / 12


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(a, b, tolerance=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)


def run(head, out):
    cfg = read(HERE / 'config.json')
    assert head in cfg['upstream_limits_mva']
    dst = out / f'head_{head:g}'
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError('Choose a fresh output directory; never overwrite archived evidence')
    olddir = ROOT / f'outputs/cooling_economic_dispatch_wear21_v1/head_{head:g}/nominal'
    raw = pd.read_csv(olddir / 'schedule_and_ac_5min.csv')
    oldsummary = read(olddir / 'summary.json')
    assert oldsummary['optimal'] and oldsummary['head_mva'] == head
    assert oldsummary['applied_wear_krw_per_kwh'] == cfg['discharge_wear_krw_per_kwh']
    assert read(olddir / 'independent_schedule_audit.json')['passed']
    hashes = read(olddir / 'run_manifest.json')['inputs'].copy()
    hist = load('experiments/cooling_storage_boundary_v1/schedule.py', '_potential_physics')
    billing = load('experiments/cooling_billing_peak_wear21_v1/run.py', '_potential_billing')
    bill_solver = load('experiments/cooling_billing_peak_wear21_v1/peak_solver.py', '_potential_bill_solver')
    flex_solver = load('experiments/cooling_billing_flex_wear21_v1/combined_solver.py', '_potential_flex_solver')
    caplib = hist.cap_module()
    settings = read(hist.STUDY / 'config.json')
    frame, model, st, tc, network, bg, alpha, bounds = caplib.load_inputs(settings)
    cap_relative, = [path for path in hashes if path.endswith('/joint_upper_q/limits_5min.csv')]
    capfile = ROOT / cap_relative
    tab = hist.aligned_table(capfile, frame, bg, alpha, bounds)
    assert len(raw) == len(frame) == 1438 and st['step_s'] == 300
    close(raw.pcc_upper_mw, tab.pcc_upper_mw)
    np.testing.assert_array_equal(pd.to_datetime(raw.timestamp_utc, utc=True), pd.to_datetime(tab.timestamp_utc, utc=True))
    blocks, all_blocks, dropped = billing.billing_intervals(raw)
    assert len(blocks) == 224 and len(all_blocks) == 478
    event = read(ROOT / cfg['event_source'])['event']
    j, k = event['start_index'], event['end_index_exclusive']
    assert k - j == 12 and pd.Timestamp(raw.tariff_timestamp_kst.iloc[j]) == pd.Timestamp(event['start_kst'])
    assert pd.Timestamp(raw.tariff_timestamp_kst.iloc[k-1]) + pd.Timedelta(minutes=5) == pd.Timestamp(event['end_kst'])
    rate, floor, wear = (cfg[x] for x in ('demand_rate_krw_per_kw_month', 'effective_external_billing_floor_mw', 'discharge_wear_krw_per_kwh'))
    prices = raw.price_krw_per_kwh.to_numpy()
    tariff = load('experiments/cooling_economic_dispatch_wallclock_v1/tariff.py', '_potential_tariff').tariff_frame(tab.timestamp_utc)
    close(prices, tariff.price_krw_per_kwh)
    np.testing.assert_array_equal(raw.tou_period, tariff.tou_period)
    _, gridlib = caplib.load_helpers()
    evaluator = lru_cache(maxsize=None)(gridlib.make_evaluator(network, head))
    paths = [HERE/'config.json', Path(__file__), HERE/'minimax_solver.py', capfile,
        ROOT/cfg['event_source'], olddir/'schedule_and_ac_5min.csv', olddir/'summary.json',
        olddir/'run_manifest.json', olddir/'independent_schedule_audit.json',
        ROOT/'experiments/cooling_storage_boundary_v1/schedule.py',
        ROOT/'experiments/cooling_billing_peak_wear21_v1/run.py',
        ROOT/'experiments/cooling_billing_peak_wear21_v1/peak_solver.py',
        ROOT/'experiments/cooling_billing_flex_wear21_v1/combined_solver.py',
        ROOT/'experiments/ieee33_representative_conditions_v1/study.py',
        ROOT/'src/aidc/grid/pcc_capacity.py', ROOT/'src/aidc/grid/time_varying.py']
    hashes.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    def check_inputs():
        for p, digest in hashes.items():
            if sha(ROOT/p) != digest:
                raise RuntimeError(f'Frozen input changed: {p}')
    check_inputs()
    dst.mkdir(parents=True, exist_ok=True)
    dump(dst/'input_hashes.json', hashes)
    dump(dst/'setup.json', dict(config=cfg, head_mva=head, event=event,
        eligible_quarters=len(blocks), complete_quarters=len(all_blocks), dropped_offpeak_blocks=dropped,
        physical_cap_csv=cap_relative,
        economic_archive=olddir.relative_to(ROOT).as_posix(),
        runtime={name:importlib.metadata.version(name) for name in ('numpy','scipy','pandas','pandapower')}, executable=sys.executable))
    caps = tab.pcc_upper_mw.to_numpy()
    kwargs = dict(dt_h=DT, cop=st['cop'], time_limit_s=cfg['time_limit_s'],
        initial_ess_soc=st['initial_soc'], terminal_ess_soc=st['terminal_soc'],
        initial_tes_soc=st['initial_soc'], terminal_tes_soc=st['terminal_soc'],
        use_ess=True, use_tes=True, prices_krw_per_kwh=prices, degradation_krw_per_kwh=wear,
        tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
        tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
    def solve():
        return solve_economic_schedule(frame[list(caplib.FIELDS)].to_dict('records'), caps, tc, model, st['ess'], **kwargs)
    def stats(rows):
        result = billing.statistics(rows, blocks, all_blocks)
        result['basic_charge_krw_conditional'] = rate * 1000 * max(floor, result['meter_peak_mw'])
        result['total_cost_krw_conditional'] = result['variable_krw'] + result['basic_charge_krw_conditional']
        p = rows.pcc_reconstructed_mw.to_numpy()
        result['five_minute_peak_mw'] = float(p.max())
        edges = np.setdiff1d(np.arange(len(rows)), all_blocks.ravel())
        result['incomplete_edge_bin_max_mw'] = float(p[edges].max())
        return result
    oldstats = stats(raw)
    no_storage = raw.copy()
    no_storage['pcc_reconstructed_mw'] = tab.no_storage_pcc_mw.to_numpy()
    no_storage['ess_discharge_mw'] = 0.
    no_storage['tes_discharge_mw_th'] = 0.
    no_stats = stats(no_storage)
    no_stats['scope'] = 'Uncontrolled comparator; not claimed grid-feasible for constrained supply limits.'
    no_stats['scalar_cap_exceedance_bins'] = int(np.sum(tab.no_storage_pcc_mw > caps + 1e-7))
    results, schedules = {}, {}
    for name in ('technical_minimax', 'economic_no_external_floor', 'forced_0p5'):
        print(f'head={head:g} {name}: optimize', flush=True)
        if name == 'technical_minimax':
            context = minimax_peak(all_blocks, peak_tolerance_mw=cfg['peak_tolerance_mw'])
        elif name == 'economic_no_external_floor':
            context = bill_solver.billing_peak(blocks, floor, rate)
        else:
            baseline = schedules['economic_no_external_floor'].pcc_reconstructed_mw.to_numpy()
            context = flex_solver.billing_firm_service(blocks, floor, rate, baseline, caps, j, k,
                cfg['request_mw'], cfg['request_mw'], 0., DT)
        with context as cert:
            sol = solve()
        if not sol['optimal'] or not all(sol['checks'].values()):
            raise RuntimeError(f'{name}: kernel replay failed: {sol["status"]}, {sol.get("verification_error")}')
        audit, rows = hist.audit(frame, tab, sol, tc, model, st, settings['facility_lagging_pf'], True, True)
        if not audit['passed']:
            raise RuntimeError(f'{name}: physical audit failed: {audit}')
        for col in ('tariff_timestamp_kst','tou_period','price_krw_per_kwh','tou_energy_rate_krw_per_kwh','flat_adders_krw_per_kwh'):
            rows[col] = raw[col]
        stx = stats(rows)
        close(stx['variable_krw'], sol['metrics']['total_cost_krw'], .005)
        if stx['incomplete_edge_bin_max_mw'] > stx['all_clock_15min_peak_mw'] + 1e-7:
            raise RuntimeError('Incomplete edge quarter could affect maximum; revise boundary handling')
        if name == 'technical_minimax':
            close(stx['all_clock_15min_peak_mw'], cert['achieved_peak_mw'])
        else:
            close(stx['meter_peak_mw'], cert['meter_peak_mw'])
        print(f'head={head:g} {name}: all-clock15min={stx["all_clock_15min_peak_mw"]:.9f} MW; AC replay', flush=True)
        ac = []
        for index, (a,p,q) in enumerate(zip(alpha, rows.pcc_reconstructed_mw, rows.pcc_q_mvar)):
            ac.append(evaluator(float(a),float(p),float(q)))
            if (index+1)%500 == 0:
                print(f'head={head:g} {name}: AC {index+1}/{len(rows)}',flush=True)
        grid = gridlib.summarize(ac,head)
        if grid['intervals'] != len(raw) or grid['violation_intervals'] or grid['unresolved_intervals']:
            raise RuntimeError(f'{name}: AC verification failed: {grid}')
        for col in ('min_voltage_pu','max_voltage_pu','max_line_loading_percent','head_s_mva'):
            rows[col] = [v[col] for v in ac]
        close([rows.ess_soc_start.iloc[0],rows.ess_soc_end.iloc[-1],rows.tes_soc_start.iloc[0],rows.tes_soc_end.iloc[-1]], [.5]*4)
        rows['cost_purchase_krw'] = rows.pcc_reconstructed_mw * DT * 1000 * prices
        rows['cost_ess_cycling_krw'] = rows.ess_discharge_mw * DT * 1000 * wear
        result = dict(case=name,head_mva=head,statistics=stx,certificate=cert,physical_audit=audit,grid=grid,all_passed=True)
        if name == 'forced_0p5':
            previous = results['economic_no_external_floor']['statistics']
            baseline_rows = schedules['economic_no_external_floor']
            reduction = baseline - rows.pcc_reconstructed_mw.to_numpy()
            if reduction[j:k].min() < cfg['request_mw'] - 1e-7:
                raise RuntimeError('Per-bin delivery failed')
            coeff = marginal_pcc_coefficients(model, st['cop'], tc['pump_mw_per_mw_th'])
            ed = rows.ess_discharge_mw.to_numpy() - baseline_rows.ess_discharge_mw.to_numpy()
            ec = baseline_rows.ess_charge_mw.to_numpy() - rows.ess_charge_mw.to_numpy()
            td = coeff['reduction_mwe_per_mwth'] * (rows.tes_discharge_mw_th.to_numpy()-baseline_rows.tes_discharge_mw_th.to_numpy())
            tq = coeff['increase_mwe_per_mwth'] * (baseline_rows.tes_charge_mw_th.to_numpy()-rows.tes_charge_mw_th.to_numpy())
            close(ed+ec+td+tq,reduction)
            credit = cfg['request_mw']*(k-j)*DT*1000
            delta = stx['total_cost_krw_conditional']-previous['total_cost_krw_conditional']
            if delta < -.02:
                raise RuntimeError('Request improved supposedly globally optimal baseline')
            result['service'] = dict(event=event,requested_mw=cfg['request_mw'],credited_kwh=credit,
                actual_reduction_kwh=float(reduction[j:k].sum()*DT*1000),minimum_reduction_mw=float(reduction[j:k].min()),
                additional_purchase_krw=stx['purchase_krw']-previous['purchase_krw'],
                additional_wear_krw=stx['wear_krw']-previous['wear_krw'],
                additional_basic_krw=stx['basic_charge_krw_conditional']-previous['basic_charge_krw_conditional'],
                additional_total_krw=delta,break_even_krw_per_kwh=delta/credit,
                ess_incremental_contribution_kwh=float((ed+ec)[j:k].sum()*DT*1000),
                tes_incremental_contribution_kwh_at_pcc=float((td+tq)[j:k].sum()*DT*1000),
                ess_additional_discharge_kwh=float(ed[j:k].sum()*DT*1000),ess_avoided_charge_kwh=float(ec[j:k].sum()*DT*1000),
                tes_additional_discharge_kwh_at_pcc=float(td[j:k].sum()*DT*1000),tes_avoided_charge_kwh_at_pcc=float(tq[j:k].sum()*DT*1000),
                baseline_start_soc={s:float(baseline_rows[f'{s}_soc_start'].iloc[j]) for s in ('ess','tes')},
                request_start_soc={s:float(rows[f'{s}_soc_start'].iloc[j]) for s in ('ess','tes')},
                baseline_event_mean_headroom_mva=float(np.mean(head-baseline_rows.head_s_mva.iloc[j:k])),
                realized_split_note='One optimal schedule; device allocation can be nonunique. Not an individual-device causal attribution.')
            rows['baseline_pcc_mw'] = baseline
            rows['additional_reduction_mw'] = reduction
            rows['additional_ess_contribution_mw'] = ed+ec
            rows['additional_tes_contribution_mw_at_pcc'] = td+tq
            rows['in_event'] = (np.arange(len(rows))>=j)&(np.arange(len(rows))<k)
            print(f'head={head:g} service: additional={delta:.6f} KRW, break-even={delta/credit:.6f}',flush=True)
        case = dst/name
        case.mkdir(exist_ok=False)
        rows.to_csv(case/'schedule_and_ac_5min.csv',index=False,encoding='utf-8-sig')
        dump(case/'summary.json',result)
        dump(case/'solver_physical_replay.json',{key:value for key,value in sol.items() if key not in ('rows','schedule')})
        if name == 'forced_0p5':
            rows.iloc[j:k].to_csv(case/'event_12_bins.csv',index=False,encoding='utf-8-sig')
        results[name], schedules[name] = result, rows
    econ = results['economic_no_external_floor']['statistics']
    tech = results['technical_minimax']['statistics']
    if econ['total_cost_krw_conditional'] > tech['total_cost_krw_conditional'] + .02:
        raise RuntimeError('Cost optimum worse than available technical-minimax schedule')
    if tech['all_clock_15min_peak_mw'] > econ['all_clock_15min_peak_mw'] + 2e-7:
        raise RuntimeError('Minimax peak exceeds economic candidate peak')
    check_inputs()
    dump(dst/'summary.json',dict(config=cfg,head_mva=head,no_storage=no_stats,
        previous_energy_wear_economic=oldstats,results=results,all_passed=True))
    dump(dst/'output_manifest.json',{p.relative_to(dst).as_posix():sha(p) for p in dst.rglob('*') if p.is_file() and p.name!='output_manifest.json'})
    print(f'head={head:g}: completed {dst}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--head',type=float,choices=(40.,32.5,32.),required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/HERE.name/'validated')
    args = parser.parse_args()
    run(args.head,args.out.resolve())
