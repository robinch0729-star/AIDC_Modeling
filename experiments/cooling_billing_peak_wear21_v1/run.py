"""Scenario billing, not a historical invoice. Fresh version, with frozen control.

Example: .venv-grid/Scripts/python.exe experiments/cooling_billing_peak_wear21_v1/run.py
Refuses to overwrite an archived result; use a different --out to replicate.
"""
import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule

HERE = Path(__file__).resolve().parent
BASE = ROOT / 'outputs/cooling_economic_dispatch_wear21_v1/head_32/nominal'
RATE = 9810.0
HEAD = 32.0
WEAR = 21.0
FLOORS = (26., 27.5, 28., 28.5, 28.7, 29.)
DT = 1/12


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def billing_intervals(rows):
    times = pd.DatetimeIndex(pd.to_datetime(rows.tariff_timestamp_kst, utc=True)).tz_convert('Asia/Seoul')
    if times.has_duplicates or not times.is_monotonic_increasing or not (np.diff(times.asi8) == 300_000_000_000).all():
        raise ValueError('Missing or invalid five-minute intervals')
    groups = pd.Series(np.arange(len(rows)), index=times).groupby(times.floor('15min'))
    year_month = set(zip(times.year, times.month))
    if len(year_month) != 1:
        raise ValueError('Only one billing month is supported')
    blocks, all_complete, dropped = [], [], []
    for start, group in groups:
        ix = group.to_numpy()
        periods = rows.tou_period.iloc[ix].unique()
        if len(periods) != 1 or periods[0] not in ('mid_peak', 'peak', 'off_peak'):
            raise ValueError('Unknown or mixed tariff quarter')
        if len(ix) != 3:
            if periods[0] != 'off_peak':
                raise ValueError('Incomplete eligible billing quarter')
            dropped.append(str(start))
            continue
        np.testing.assert_array_equal(group.index, pd.date_range(start, periods=3, freq='5min'))
        all_complete.append(ix)
        if periods[0] != 'off_peak':
            blocks.append(ix)
    return np.array(blocks), np.array(all_complete), dropped


def statistics(rows, blocks, all_blocks):
    p = rows.pcc_reconstructed_mw.to_numpy()
    def peak(b):
        x = p[b].mean(axis=1)
        k = int(x.argmax())
        return float(x[k]), str(rows.tariff_timestamp_kst.iloc[b[k,0]])
    meter, stamp = peak(blocks)
    full, _ = peak(all_blocks)
    energy = float(1000*DT*np.dot(p, rows.price_krw_per_kwh))
    wear = float(1000*DT*WEAR*rows.ess_discharge_mw.sum())
    return dict(meter_peak_mw=meter, peak_first_max_block_start_kst=stamp, all_clock_15min_peak_mw=full,
                purchase_krw=energy, wear_krw=wear, variable_krw=energy+wear,
                ess_discharge_mwh=float(DT*rows.ess_discharge_mw.sum()),
                tes_discharge_mwh_th=float(DT*rows.tes_discharge_mw_th.sum()))


def comparison(floor, old, new, method):
    a, b = max(old['meter_peak_mw'],floor), max(new['meter_peak_mw'],floor)
    billed_kw = 1000*(a-b)
    gross = billed_kw*RATE
    dp = new['purchase_krw']-old['purchase_krw']
    dw = new['wear_krw']-old['wear_krw']
    net = gross-dp-dw
    base_basic = 1000*a*RATE
    return dict(floor_mw=floor, method=method, baseline_meter_peak_mw=old['meter_peak_mw'],
                optimized_meter_peak_mw=new['meter_peak_mw'], observed_peak_reduction_kw=1000*(old['meter_peak_mw']-new['meter_peak_mw']),
                baseline_billable_peak_mw=a, optimized_billable_peak_mw=b, billable_reduction_kw=billed_kw,
                baseline_basic_krw=base_basic, optimized_basic_krw=1000*b*RATE,
                basic_saving_krw=gross, basic_saving_pct=100*billed_kw/(1000*a),
                delta_purchase_krw=dp, delta_wear_krw=dw, delta_variable_krw=dp+dw,
                bill_saving_excl_wear_krw=gross-dp, net_saving_krw=net,
                net_saving_pct_compared_components=100*net/(base_basic+old['variable_krw']),
                bill_saving_pct_compared_components_excl_wear=100*(gross-dp)/(base_basic+old['purchase_krw']),
                optimized_purchase_krw=new['purchase_krw'],optimized_wear_krw=new['wear_krw'],
                optimized_ess_discharge_mwh=new['ess_discharge_mwh'],optimized_tes_discharge_mwh_th=new['tes_discharge_mwh_th'])


def run(out):
    from peak_solver import billing_peak
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a fresh output directory to reproduce.')
    out.mkdir(parents=True,exist_ok=True)
    files = read(BASE/'run_manifest.json')['inputs'].copy()
    for file in [BASE/n for n in ('schedule_and_ac_5min.csv','run_manifest.json','summary.json','independent_schedule_audit.json')] + [
        Path(__file__).resolve(), HERE/'peak_solver.py', ROOT/'experiments/ieee33_representative_conditions_v1/study.py',
        ROOT/'src/aidc/grid/pcc_capacity.py',ROOT/'src/aidc/grid/time_varying.py']:
        files[file.relative_to(ROOT).as_posix()] = sha(file)
    def verify_inputs():
        for rel, sig in files.items():
            if sha(ROOT/rel) != sig: raise ValueError(f'Changed frozen input: {rel}')
    verify_inputs()
    dump(out/'input_hashes.json',files)
    raw = pd.read_csv(BASE/'schedule_and_ac_5min.csv')
    bs = read(BASE/'summary.json')
    assert bs['optimal'] and bs['head_mva']==HEAD and bs['applied_wear_krw_per_kwh']==WEAR
    assert bs['grid']['unresolved_intervals']==bs['grid']['violation_intervals']==0
    assert read(BASE/'independent_schedule_audit.json')['passed']
    assert bs['flat_adders_krw_per_kwh']==0
    cap_rel, = [p for p in files if p.endswith('/joint_upper_q/limits_5min.csv')]
    hist = load('experiments/cooling_storage_boundary_v1/schedule.py','_billing_prev_network')
    caps = hist.cap_module()
    c = read(hist.STUDY/'config.json')
    frame, model, st, tc, network, bg, alpha, bounds = caps.load_inputs(c)
    tab = hist.aligned_table(ROOT/cap_rel,frame,bg,alpha,bounds)
    assert len(tab)==len(raw)==1438 and st['step_s']==300
    np.testing.assert_allclose(raw.pcc_upper_mw,tab.pcc_upper_mw,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(pd.to_datetime(raw.timestamp_utc,utc=True),pd.to_datetime(tab.timestamp_utc,utc=True))
    prices = raw.price_krw_per_kwh.to_numpy()
    tariff = load('experiments/cooling_economic_dispatch_wallclock_v1/tariff.py', '_billing_tariff').tariff_frame(tab.timestamp_utc)
    np.testing.assert_allclose(prices,tariff.price_krw_per_kwh)
    np.testing.assert_array_equal(raw.tou_period,tariff.tou_period)
    np.testing.assert_array_equal(pd.to_datetime(raw.tariff_timestamp_kst,utc=True),pd.to_datetime(tariff.tariff_timestamp_kst,utc=True))
    blocks, common, drops = billing_intervals(raw)
    old = statistics(raw,blocks,common)
    np.testing.assert_allclose([old['variable_krw'],old['purchase_krw'],old['wear_krw']],
                               [bs['total_krw'],bs['energy_bill_krw'],bs['wear_krw']],rtol=0,atol=.01)
    base_rows=frame[list(caps.FIELDS)].to_dict('records')
    _, gridlib=caps.load_helpers()
    ev=lru_cache(maxsize=None)(gridlib.make_evaluator(network,HEAD))
    meta = dict(supply_limit_mva=HEAD, demand_fee_krw_per_kw_month=RATE, wear_krw_per_kwh=WEAR,
                no_service_payment=True, intervals=len(raw), full_quarters=len(common), eligible_quarters=len(blocks),
                incomplete_offpeak_quarter_starts=drops, simulated_first_kst=str(raw.tariff_timestamp_kst.iloc[0]),
                simulated_last_start_kst=str(raw.tariff_timestamp_kst.iloc[-1]), baseline=old,
                baseline_archived_dir=BASE.relative_to(ROOT).as_posix(), floors_mw=list(FLOORS),
                bill_scope='Past designated-month peaks, current-month dates outside the study, and contractual minimum are represented jointly by fixed effective floor. Energy charges/ESS wear are evaluated for five days, basic charge once for one month. Outside days are held identical. Not whole-month invoice, taxes or historical contract.',
                net_rate_denominator='old five-day purchase + wear + one monthly basic charge at old billable peak')
    dump(out/'setup.json',meta)
    summaries = []
    low_case = None
    for floor in FLOORS:
        dst=out/f'floor_{floor:g}'; dst.mkdir(exist_ok=False)
        if floor>=old['meter_peak_mw']:
            newrows=raw.copy(); cert=dict(proof='Frozen feasible global variable-cost optimum meets the billing floor.')
            method='existing economic optimum reused'; aud=read(BASE/'independent_schedule_audit.json'); grid=bs['grid']
        elif low_case and floor<=low_case[0]:
            _, newrows, aud, grid, ref_cert=low_case
            cert=dict(proof='Increasing floor below initial optimized peak does not change initial solution or its lower bound.',source_floor_mw=FLOORS[0],
                      source_absolute_gap_krw=ref_cert.get('absolute_gap_krw'))
            method='certified optimum from lower floor reused'
        else:
            print(f'F={floor:g}: start optimization',flush=True)
            with billing_peak(blocks, floor, demand_rate_krw_per_kw=RATE) as cert:
                sol=solve_economic_schedule(base_rows,tab.pcc_upper_mw.to_numpy(),tc,model,st['ess'],dt_h=DT,
                    initial_ess_soc=st['initial_soc'],terminal_ess_soc=st['terminal_soc'],initial_tes_soc=st['initial_soc'],terminal_tes_soc=st['terminal_soc'],
                    use_ess=True,use_tes=True,cop=st['cop'],time_limit_s=180,
                    tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy(),
                    prices_krw_per_kwh=prices,degradation_krw_per_kwh=WEAR)
            if not sol['feasible'] or not all(sol['checks'].values()):
                raise ValueError(f'Invalid solve: {sol["status"]} / {sol["checks"]}')
            aud,newrows=hist.audit(frame,tab,sol,tc,model,st,c['facility_lagging_pf'],True,True)
            if not aud['passed']: raise ValueError(str(aud))
            for name in ('tariff_timestamp_kst','tou_period','price_krw_per_kwh','tou_energy_rate_krw_per_kwh','flat_adders_krw_per_kwh'):
                newrows[name]=raw[name]
            d=statistics(newrows,blocks,common)
            np.testing.assert_allclose([d['variable_krw'],d['meter_peak_mw'],max(floor,d['meter_peak_mw'])],
                                       [sol['metrics']['total_cost_krw'],cert['meter_peak_mw'],cert['billed_peak_mw']],rtol=0,atol=.005)
            newrows['cost_purchase_krw']=newrows.pcc_reconstructed_mw*1000*DT*prices
            newrows['cost_ess_cycling_krw']=newrows.ess_discharge_mw*1000*DT*WEAR
            print(f'F={floor:g}: eligible peak={d["meter_peak_mw"]:.8f} MW, variable cost={d["variable_krw"]:.2f} KRW; AC replay',flush=True)
            ac=[ev(float(a),float(p),float(q)) for a,p,q in zip(alpha,newrows.pcc_reconstructed_mw,newrows.pcc_q_mvar)]
            grid=gridlib.summarize(ac,HEAD)
            if grid['intervals']!=len(raw) or grid['violation_intervals'] or grid['unresolved_intervals']:
                raise ValueError(str(grid))
            for name in ('min_voltage_pu','max_voltage_pu','max_line_loading_percent','head_s_mva'):
                newrows[name]=[v[name] for v in ac]
            method='new demand-charge optimization'
            if low_case is None: low_case=(d['meter_peak_mw'],newrows,aud,grid,cert)
        new=statistics(newrows,blocks,common)
        result=comparison(floor,old,new,method)
        result['ac_violation_intervals']=grid['violation_intervals']; result['ac_unresolved_intervals']=grid['unresolved_intervals']
        assert result['delta_variable_krw']>=-.02 and result['net_saving_krw']>=-.02
        np.testing.assert_allclose([newrows.ess_soc_start.iloc[0],newrows.ess_soc_end.iloc[-1],newrows.tes_soc_start.iloc[0],newrows.tes_soc_end.iloc[-1]],[.5]*4,rtol=0,atol=1e-7)
        newrows.to_csv(dst/'schedule_and_ac_5min.csv',index=False,encoding='utf-8-sig')
        dump(dst/'certificate.json',cert); dump(dst/'summary.json',dict(result=result,optimized=new,physical_audit=aud,grid=grid))
        summaries.append(result)
        print(f'F={floor:g}: net={result["net_saving_krw"]:.2f} KRW, AC pass',flush=True)
        pd.DataFrame(summaries).to_csv(out/'comparison.csv',index=False,encoding='utf-8-sig')
    verify_inputs()
    dump(out/'summary.json',dict(**meta,results=summaries,all_passed=True))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=ROOT/'outputs'/HERE.name)
    run(cli.parse_args().out.resolve())
