"""Continuous voluntary ESS-TES service bids, with immutable baseline and notice.

Each of 30 cases is optimized independently; no old discrete-choice preview is
used as a solution. Archived source/configuration/results are read-only.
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
from firm_solver import billing_firm_service

HERE = Path(__file__).resolve().parent
DT = 1/12
PORTS = ('ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th')
STATES = ('ess_energy_start_mwh', 'ess_energy_end_mwh', 'tes_energy_start_mwh_th', 'tes_energy_end_mwh_th')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def run(out, resume=False):
    cfg = read(HERE/'config.json')
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError('Use fresh output directory or --resume with identical inputs')
    base_dir = ROOT/cfg['baseline_dir']
    parent = base_dir.parent
    raw = pd.read_csv(base_dir/'schedule_and_ac_5min.csv')
    bs = read(base_dir/'summary.json')
    old_setup = read(parent/'setup.json')
    old_manifest = read(parent/'output_manifest.json')
    ref = read(ROOT/cfg['reference_heatmap_dir']/'setup.json')
    for key in ('baseline_dir', 'upstream_limit_mva', 'request_date_kst', 'notice_timestamp_kst',
                'start_hours', 'duration_hours', 'effective_external_billing_floor_mw',
                'demand_rate_krw_per_kw_month', 'discharge_wear_krw_per_kwh'):
        assert cfg[key] == ref['config'][key], key
    for name in ('schedule_and_ac_5min.csv', 'summary.json'):
        assert sha(base_dir/name) == old_manifest[(base_dir/name).relative_to(parent).as_posix()]
    assert bs['all_passed'] and bs['head_mva'] == cfg['upstream_limit_mva'] == 32
    assert bs['certificate']['absolute_gap_krw'] <= .02
    times = pd.DatetimeIndex(pd.to_datetime(raw.tariff_timestamp_kst, utc=True)).tz_convert('Asia/Seoul')
    notice_time = pd.Timestamp(cfg['notice_timestamp_kst'])
    ni, = np.flatnonzero(times == notice_time)
    ni = int(ni)
    assert ni == ref['notice_index'] == 1025
    notice = load('experiments/cooling_flex_heatmap_14_20_v1/notice.py', '_voluntary_notice')
    helper = load('experiments/cooling_flex_afternoon_peak_v1/run.py', '_voluntary_event')
    hist = load('experiments/cooling_storage_boundary_v1/schedule.py', '_voluntary_physics')
    billing = load('experiments/cooling_billing_peak_wear21_v1/run.py', '_voluntary_billing')
    caplib = hist.cap_module()
    settings = read(hist.STUDY/'config.json')
    frame, model, st, tc, network, bg, alpha, bounds = caplib.load_inputs(settings)
    capfile = ROOT/old_setup['physical_cap_csv']
    tab = hist.aligned_table(capfile, frame, bg, alpha, bounds)
    assert len(raw) == len(tab) == 1438 and st['step_s'] == 300
    close(raw.pcc_upper_mw, tab.pcc_upper_mw)
    np.testing.assert_array_equal(pd.to_datetime(raw.timestamp_utc, utc=True), pd.to_datetime(tab.timestamp_utc, utc=True))
    tariff = load('experiments/cooling_economic_dispatch_wallclock_v1/tariff.py', '_voluntary_tariff').tariff_frame(tab.timestamp_utc)
    close(raw.price_krw_per_kwh, tariff.price_krw_per_kwh)
    np.testing.assert_array_equal(raw.tou_period, tariff.tou_period)
    np.testing.assert_array_equal(pd.to_datetime(raw.tariff_timestamp_kst, utc=True), pd.to_datetime(tariff.tariff_timestamp_kst, utc=True))
    blocks, all_blocks, dropped = billing.billing_intervals(raw)
    assert len(blocks) == 224 and len(all_blocks) == 478
    rate, floor, wear = (cfg[k] for k in ('demand_rate_krw_per_kw_month', 'effective_external_billing_floor_mw', 'discharge_wear_krw_per_kwh'))
    assert wear == billing.WEAR == 21

    def statistics(rows):
        d = billing.statistics(rows, blocks, all_blocks)
        d['basic_charge_krw_conditional'] = rate*1000*max(floor, d['meter_peak_mw'])
        d['total_cost_krw_conditional'] = d['variable_krw'] + d['basic_charge_krw_conditional']
        d['pcc_energy_mwh'] = float(rows.pcc_reconstructed_mw.sum()*DT)
        d['ess_charge_mwh'] = float(rows.ess_charge_mw.sum()*DT)
        d['tes_charge_mwh_th'] = float(rows.tes_charge_mw_th.sum()*DT)
        return d

    previous = statistics(raw)
    for key in ('purchase_krw', 'wear_krw', 'meter_peak_mw', 'total_cost_krw_conditional'):
        close(previous[key], bs['statistics'][key], .001)
        close(previous[key], ref['baseline_statistics'][key], .001)
    paths = [HERE/n for n in ('config.json', 'run.py', 'firm_solver.py')]
    paths += [base_dir/n for n in ('schedule_and_ac_5min.csv', 'summary.json')]
    paths += [parent/n for n in ('setup.json', 'output_manifest.json', 'input_hashes.json')]
    paths += [capfile, ROOT/'experiments/cooling_flex_heatmap_14_20_v1/notice.py',
              ROOT/cfg['reference_heatmap_dir']/'setup.json',
              ROOT/'experiments/cooling_billing_flex_wear21_v1/combined_solver.py']
    hashes = read(parent/'input_hashes.json').copy()
    hashes.update({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})

    def check_inputs():
        for p, digest in hashes.items():
            if sha(ROOT/p) != digest:
                raise RuntimeError(f'Frozen input changed: {p}')

    check_inputs()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'input_hashes.json').exists():
        assert read(out/'input_hashes.json') == hashes, 'Cannot resume changed inputs'
    else:
        dump(out/'input_hashes.json', hashes)
    coeff = marginal_pcc_coefficients(model, st['cop'], tc['pump_mw_per_mw_th'])
    baseline, caps, prices = (raw.pcc_reconstructed_mw.to_numpy(), tab.pcc_upper_mw.to_numpy(), raw.price_krw_per_kwh.to_numpy())
    p_min = tab.no_storage_pcc_mw.to_numpy() - st['ess']['discharge_limit_mw'] - coeff['reduction_mwe_per_mwth']*tab.tes_max_discharge_mw_th.to_numpy()
    dump(out/'setup.json', dict(config=cfg, baseline_statistics=previous, notice_index=ni,
        notice_soc={s:float(raw[f'{s}_soc_start'].iloc[ni]) for s in ('ess','tes')},
        physical_cap_csv=capfile.relative_to(ROOT).as_posix(), storage=st, tes=tc, model=model,
        marginal_pcc_coefficients=coeff, eligible_quarters=len(blocks), complete_quarters=len(all_blocks),
        executable=sys.executable, runtime={x:importlib.metadata.version(x) for x in ('numpy','scipy','pandas','pandapower')},
        decision='Continuous firm q in [0,1] MW; optional no participation; no quarter-MW discretization',
        comparison='Reward minus extra full-horizon cost relative to frozen no-reward economic schedule'))
    _, gridlib = caplib.load_helpers()
    evaluator = lru_cache(maxsize=None)(gridlib.make_evaluator(network, 32))
    base_rows = frame[list(caplib.FIELDS)].to_dict('records')
    flat = []
    for hour in cfg['start_hours']:
        start = pd.Timestamp(f"{cfg['request_date_kst']}T{hour:02d}:00:00+09:00")
        end = start+pd.Timedelta(hours=cfg['duration_hours'])
        j,k = helper.event_indices(raw, start.isoformat(), end.isoformat())
        assert k-j == 12 and j > ni
        event = dict(start_index=j, end_index_exclusive=k, bins=k-j, start_kst=start.isoformat(),
            end_kst=end.isoformat(), notice_kst=notice_time.isoformat(), lead_hours=(start-notice_time).total_seconds()/3600,
            tariff_periods=list(raw.tou_period.iloc[j:k].unique()))
        for reward in cfg['reward_levels_krw_per_kwh']:
            name = f'h{hour}_p{reward:03g}'
            dst = out/name
            if resume and (dst/'summary.json').exists():
                flat.append(read(dst/'summary.json')['comparison'])
                print(f'{name}: reused identical-input completed case', flush=True)
                continue
            dst.mkdir(exist_ok=True)
            print(f'{name}: continuous voluntary solve at {reward} KRW/kWh', flush=True)
            with billing_firm_service(blocks, floor, rate, baseline, caps, j,k,0.,cfg['maximum_service_mw'],reward,DT) as cert:
                with notice.frozen_prefix(raw, ni) as notice_evidence:
                    sol = solve_economic_schedule(base_rows,caps,tc,model,st['ess'],dt_h=DT,cop=st['cop'],
                        time_limit_s=cfg['time_limit_s'],initial_ess_soc=st['initial_soc'],terminal_ess_soc=st['terminal_soc'],
                        initial_tes_soc=st['initial_soc'],terminal_tes_soc=st['terminal_soc'],use_ess=True,use_tes=True,
                        prices_krw_per_kwh=prices,degradation_krw_per_kwh=wear,
                        tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
                        tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
            assert sol['optimal'] and all(sol['checks'].values()), (sol['status'],sol['checks'])
            audit, rows = hist.audit(frame,tab,sol,tc,model,st,settings['facility_lagging_pf'],True,True)
            assert audit['passed'], audit
            for c in PORTS+STATES:
                close(rows[c].iloc[:ni],raw[c].iloc[:ni])
            for s in ('ess','tes'):
                close(rows[f'{s}_soc_start'].iloc[ni],raw[f'{s}_soc_start'].iloc[ni])
            for c in ('tariff_timestamp_kst','tou_period','price_krw_per_kwh','tou_energy_rate_krw_per_kwh','flat_adders_krw_per_kwh'):
                rows[c] = raw[c]
            candidate = statistics(rows)
            close(candidate['variable_krw'],sol['metrics']['total_cost_krw'],.005)
            close(candidate['meter_peak_mw'],cert['meter_peak_mw'])
            close(candidate['basic_charge_krw_conditional'],cert['demand_charge_krw'],.005)
            q = float(cert['accepted_mw'])
            credit = q*1000*cfg['duration_hours']
            revenue = reward*credit
            delta = candidate['total_cost_krw_conditional']-previous['total_cost_krw_conditional']
            profit = revenue-delta
            assert delta >= -.02
            assert cert['absolute_gap_krw'] <= .02
            close(cert['credited_kwh'],credit,.0001)
            close(cert['revenue_krw'],revenue,.001)
            reduction = baseline-rows.pcc_reconstructed_mw.to_numpy()
            assert reduction[j:k].min() >= q-1e-7
            candidate_summary = dict(accepted_mw=q,revenue_krw=revenue,additional_total_krw=delta,additional_net_profit_krw=profit)
            declined = profit <= cfg['nonparticipation_tolerance_krw']
            if declined:
                # Explicit tie rule: do nothing if the optimized offer earns no
                # resolvable positive profit. Never price solver noise as income.
                rows, q, credit, revenue, delta, profit = raw.copy(),0.,0.,0.,0.,0.
                stats = previous.copy()
            else:
                stats = candidate
            print(f'{name}: q={q:.9f} MW, net={profit:.6f} KRW; replaying all AC intervals',flush=True)
            ac = [evaluator(float(a),float(p),float(v)) for a,p,v in zip(alpha,rows.pcc_reconstructed_mw,rows.pcc_q_mvar)]
            grid = gridlib.summarize(ac,32)
            assert grid['intervals']==len(raw) and grid['violation_intervals']==grid['unresolved_intervals']==0,grid
            for c in ('min_voltage_pu','max_voltage_pu','max_line_loading_percent','head_s_mva'):
                rows[c] = [v[c] for v in ac]
            reduction = baseline-rows.pcc_reconstructed_mw.to_numpy()
            ed = rows.ess_discharge_mw.to_numpy()-raw.ess_discharge_mw.to_numpy()
            ec = raw.ess_charge_mw.to_numpy()-rows.ess_charge_mw.to_numpy()
            td = coeff['reduction_mwe_per_mwth']*(rows.tes_discharge_mw_th.to_numpy()-raw.tes_discharge_mw_th.to_numpy())
            tq = coeff['increase_mwe_per_mwth']*(raw.tes_charge_mw_th.to_numpy()-rows.tes_charge_mw_th.to_numpy())
            close(ed+ec+td+tq,reduction)
            assert reduction[j:k].min() >= q-1e-7
            close([rows.ess_soc_start.iloc[0],rows.ess_soc_end.iloc[-1],rows.tes_soc_start.iloc[0],rows.tes_soc_end.iloc[-1]],[.5]*4)
            row = dict(case=name,start_hour=hour,reward_krw_per_kwh=reward,status='nonparticipation' if declined else 'participation',
                accepted_mw=q,credited_kwh=credit,revenue_krw=revenue,additional_total_krw=delta,additional_net_profit_krw=profit,
                actual_reduction_kwh=float(reduction[j:k].sum()*DT*1000),minimum_reduction_mw=float(reduction[j:k].min()),
                additional_purchase_krw=stats['purchase_krw']-previous['purchase_krw'],
                additional_wear_krw=stats['wear_krw']-previous['wear_krw'],
                additional_basic_krw=stats['basic_charge_krw_conditional']-previous['basic_charge_krw_conditional'],
                ess_incremental_contribution_kwh=float((ed+ec)[j:k].sum()*DT*1000),
                tes_incremental_contribution_kwh_at_pcc=float((td+tq)[j:k].sum()*DT*1000),
                ess_additional_discharge_kwh=float(ed[j:k].sum()*DT*1000),ess_avoided_charge_kwh=float(ec[j:k].sum()*DT*1000),
                tes_additional_discharge_kwh_at_pcc=float(td[j:k].sum()*DT*1000),tes_avoided_charge_kwh_at_pcc=float(tq[j:k].sum()*DT*1000),
                optimistic_firm_output_ceiling_mw=float((baseline-p_min)[j:k].min()),
                meter_peak_mw=stats['meter_peak_mw'],absolute_gap_krw=cert['absolute_gap_krw'],
                ac_violation_intervals=grid['violation_intervals'],ac_unresolved_intervals=grid['unresolved_intervals'])
            rows['baseline_pcc_mw'] = baseline
            rows['additional_reduction_mw'] = reduction
            rows['additional_ess_contribution_mw'] = ed+ec
            rows['additional_tes_contribution_mw_at_pcc'] = td+tq
            rows['in_event'] = (np.arange(len(rows))>=j)&(np.arange(len(rows))<k)
            rows['before_notice'] = np.arange(len(rows))<ni
            rows['credited_service_mw'] = np.where(rows.in_event,q,0.)
            rows['service_revenue_krw'] = rows.credited_service_mw*1000*DT*reward
            rows['cost_purchase_krw'] = rows.pcc_reconstructed_mw*DT*1000*prices
            rows['cost_ess_cycling_krw'] = rows.ess_discharge_mw*DT*1000*wear
            for c in PORTS:
                rows[f'baseline_{c}'] = raw[c]
            rows.to_csv(dst/'schedule_and_ac_5min.csv',index=False,encoding='utf-8-sig')
            rows.iloc[j:k].to_csv(dst/'event_12_bins.csv',index=False,encoding='utf-8-sig')
            dump(dst/'summary.json',dict(comparison=row,event=event,all_passed=True,statistics=stats,
                optimized_candidate=candidate_summary,certificate=cert,notification=notice_evidence,
                candidate_physical_audit=audit,selected_is_archived_baseline=declined,grid=grid,
                allocation_note='One optimal device/time allocation. q is a continuous firm contract; excess physical reduction is not rewarded.'))
            flat.append(row)
            pd.DataFrame(flat).to_csv(out/'comparison.csv',index=False,encoding='utf-8-sig')
            print(f'{name}: PASS',flush=True)
    check_inputs()
    assert len(flat)==30
    table = pd.DataFrame(flat)
    for h,g in table.groupby('start_hour'):
        g=g.sort_values('reward_krw_per_kwh')
        assert (np.diff(g.accepted_mw)>=-1e-6).all(),h
        assert (np.diff(g.additional_net_profit_krw)>=-.02).all(),h
    dump(out/'summary.json',dict(config=cfg,baseline_statistics=previous,notice_index=ni,cases=flat,
        experiment_completed=True,all_inputs_unchanged=True,all_cases_ac_passed=True,
        all_continuous_quantities=True,monotone_quantity_and_profit=True,
        participation_cases=int((table.status=='participation').sum()),
        nonparticipation_cases=int((table.status=='nonparticipation').sum()),
        scope='Independent one-hour requests, not one combined six-hour program. Full post-notice foresight, F=0 conditional billing.'))
    dump(out/'output_manifest.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='output_manifest.json'})
    print(f'Completed {out}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/HERE.name)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    run(args.out.resolve(),args.resume)
