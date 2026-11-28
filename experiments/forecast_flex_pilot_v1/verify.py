"""Independently verify the S3/33-MVA pilot from serialized evidence only.

No solver, experiment modules or results-writing code are imported. Costs and
delivery are recomputed from PCC-meter records; billing and settlement are
research assumptions, not a claim about a real utility contract.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'outputs/workload_flex_33mva_v1/S3'
OUT = ROOT / 'outputs/forecast_flex_pilot_v1'
NOTICE = pd.Timestamp('2026-05-13 13:30', tz='Asia/Seoul')
DAY = pd.Timestamp('2026-05-14').date()
PORTS = ['ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th']
EPS = 1e-7


def close(a, b, tol=EPS):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)


def kst(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_convert('Asia/Seoul')


def failed_methods(out,times,pre,physical,limits):
    res={}
    for method,donor_count in (('primary',1),('secondary',2)):
        path=out/f'{method}_infeasible.json'
        if not path.exists():
            continue
        d=json.loads(path.read_text(encoding='utf-8-sig'))
        assert d['baseline_available'] is False and d['no_event_settled'] and d['cost_krw'] is None and d['q_mw'] is None
        assert 'infeasible' in d['solver_error'].lower()
        j=int(d['worst_index']);assert times[j]==pd.Timestamp(d['worst_time']) and not pre[j]
        observed=np.flatnonzero(pre & (times.hour==times[j].hour) & (times.minute==times[j].minute))[-donor_count:]
        assert times[observed[-1]]==pd.Timestamp(d['historical_source'])
        close(d['forecast_it_mw'],physical.it_mw.iloc[observed].mean())
        close(d['forecast_nostore_mw'],physical.pcc_mw.iloc[observed].mean())
        close(d['minimum_possible_pcc_mw_ignoring_soc']-d['forecast_cap_mw'],d['deficit_mw'])
        assert d['deficit_mw']>EPS and d['post_notice_bins_even_full_discharge_over_scalar_cap']>0
        physical_worst=d['physical_witness']['worst_pointwise_conflict']
        close(physical_worst['scalar_shortfall_mw'],d['deficit_mw'])
        assert not physical_worst['full_discharge_ac_feasible'] and physical_worst['exact_ac_head_at_full_discharge_mva']>33+EPS
        if method=='primary' and (out/'primary_forecast.csv').exists():
            pf=pd.read_csv(out/'primary_forecast.csv');src=pf.source_i.to_numpy(dtype=int)
            assert kst(pf.timestamp_kst).equals(times)
            # Check that the minimum physically possible import, independent of
            # SOC, is not an artefact of the chosen schedule.
            dif=limits.p_min_mw.to_numpy()[src]-pf.forecast_cap_mw.to_numpy()
            assert j==int(np.argmax(dif)) and np.count_nonzero(dif[~pre]>EPS)==d['post_notice_bins_even_full_discharge_over_scalar_cap']
            close(dif[j],d['deficit_mw'])
        res[method]=dict(tenable_bid=False,forced_scalar_excess_mw=d['deficit_mw'],solver_status='infeasible')
    return res


def bill(rows, times):
    """Five-day energy + ESS discharge wear + one conditional monthly peak fee."""
    p = rows.pcc_reconstructed_mw.to_numpy()
    assert np.isfinite(rows[['pcc_reconstructed_mw', 'price_krw_per_kwh', *PORTS]]).all().all()
    assert np.all(p >= -EPS) and rows[PORTS].min().min() >= -EPS
    for d in ('ess','tes'):
        s = '' if d == 'ess' else '_th'
        assert np.minimum(rows[f'{d}_charge_mw{s}'], rows[f'{d}_discharge_mw{s}']).max() <= EPS
    groups = rows.assign(block=times.floor('15min')).groupby('block').agg(
        n=('pcc_reconstructed_mw', 'size'), mean=('pcc_reconstructed_mw','mean'),
        t=('tou_period','first'), n_tariff=('tou_period','nunique'))
    assert groups.n_tariff.eq(1).all() and groups.t.isin(['mid_peak','peak','off_peak']).all()
    assert groups.loc[groups.n.ne(3),'t'].eq('off_peak').all()
    billed = groups.loc[groups.n.eq(3) & ~groups.t.eq('off_peak')]
    assert len(billed) == 224 and groups.n.eq(3).sum() == 478
    energy = np.dot(p, rows.price_krw_per_kwh) * 1000 / 12
    wear = rows.ess_discharge_mw.sum() * 1000 / 12 * 21
    peak_fee = billed['mean'].max() * 1000 * 9810
    return dict(energy=float(energy), wear=float(wear), peak=float(peak_fee), total=float(energy + wear + peak_fee))


def physics_counts(actual, limits, log):
    """Count adverse outcomes rather than require a forecast to pass the grid."""
    assert np.isfinite(actual[['head_s_mva','min_voltage_pu','max_voltage_pu','max_line_loading_percent']]).all().all()
    close(actual.pcc_upper_mw, limits.pcc_upper_mw)
    excess = np.maximum(actual.pcc_reconstructed_mw-actual.pcc_upper_mw,0)
    close(excess,actual.cap_excess_mw);close(float(excess.max()),log['maximum_scalar_cap_exceedance_mw'])
    count = int((excess>EPS).sum()); close(count,log['scalar_cap_violation_intervals'],0)
    ac=(actual.head_s_mva>33+EPS)|(actual.min_voltage_pu<.95-EPS)|(actual.max_voltage_pu>1.05+EPS)|(actual.max_line_loading_percent>100+EPS)
    np.testing.assert_array_equal(ac,actual.ac_violation);close(int(ac.sum()),log['violation_intervals'],0)
    assert not actual.ac_unresolved.any() and log['unresolved_intervals']==0
    close(actual.head_s_mva.max(),log['max_head_s_mva'])
    return dict(actual_ac_violations=int(ac.sum()), scalar_cap_violations=count, maximum_head_mva=float(actual.head_s_mva.max()),
                thermal_violations=int(actual.thermal_violation.sum()),storage_violations=int(actual.storage_violation.sum()))


def settlement(q, raw):
    if not (0 <= q <= 1+EPS and len(raw) == 12):
        raise ValueError('Expected one voluntary commitment between 0 and 1 MW for twelve intervals')
    rec = np.clip(raw, 0, q)
    shortage = q - rec
    met = np.asarray(raw) >= q - EPS
    kwh = float(np.sum(rec) * 1000 / 12)
    return rec, shortage, met, kwh, float(np.sum(shortage)*1000/12), 114000*q if met.all() else 0., 114*kwh


def verify(out):
    oracle = pd.read_csv(ARCHIVE / 'baseline/schedule_and_ac_5min.csv')
    physical = pd.read_csv(ARCHIVE / 'physics/baseline_5min.csv')
    limits = pd.read_csv(ARCHIVE / 'physics/limits_5min.csv')
    f = pd.read_csv(out / 'forecast_inputs.csv')
    times = kst(oracle.tariff_timestamp_kst)
    pre = np.asarray(times < NOTICE)
    n = len(times)
    assert n == 1438 and pre.sum() == 1025 and not times.has_duplicates
    assert (times[1:] - times[:-1] == pd.Timedelta(minutes=5)).all()
    # All source rows must be the latest *fully observed* matching wall clock.
    # An in-progress row at exactly 13:30 is not observed at 13:30.
    expected = np.arange(n)
    latest = {(times[j].hour, times[j].minute): j for j in np.flatnonzero(pre)}
    expected[~pre] = [latest[(t.hour, t.minute)] for t in times[~pre]]
    ix = f.i.to_numpy(dtype=int)
    assert len(ix) in (n, n-int(pre.sum()))
    np.testing.assert_array_equal(ix, np.arange(n) if len(ix) == n else np.flatnonzero(~pre))
    case_times = times[ix]
    assert kst(f.timestamp_kst).equals(case_times)
    close(f.source_i, expected[ix], 0)
    assert kst(f.source_timestamp_kst).equals(times[expected[ix]])
    past_it = physical.it_mw.to_numpy()
    prediction = past_it[expected[ix]].copy()
    jx = ~pre[ix]
    if 'history_mode' in f and f.loc[jx,'history_mode'].eq('all_completed_same_clock').all():
        phases={(h,m):np.flatnonzero(pre & (times.hour==h) & (times.minute==m)) for h,m in latest}
        sources=[phases[(t.hour,t.minute)] for t in case_times[jx]]
        assert all(len(jj)>=3 and max(jj)<int(pre.sum()) for jj in sources)
        close(f.loc[jx,'source_count'],[len(jj) for jj in sources],0)
        prediction[jx]=[past_it[jj].mean() for jj in sources]
        if 'forecast_no_storage_mw' in f:
            close(f.loc[jx,'forecast_no_storage_mw'],[physical.pcc_mw.to_numpy()[jj].mean() for jj in sources])
    elif 'source_i2' in f.columns and f.loc[~pre[ix],'source_i2'].notna().any():
        # 2-day alternate: derive both source indices from wall-clock history,
        # independently of the planner. Unchanged historical rows need no second source.
        previous = {(h,m): np.flatnonzero(pre & (times.hour==h) & (times.minute==m))[-2]
                    for h,m in latest}
        second = np.array([previous[(t.hour,t.minute)] for t in case_times[jx]])
        close(f.loc[jx,'source_i2'],second,0)
        prediction[jx]=(prediction[jx]+past_it[second])/2
    close(f.forecast_it_mw, prediction)
    close(f.actual_it_mw, physical.it_mw.to_numpy()[ix])
    if 'actual_no_storage_mw' in f:
        close(f.actual_no_storage_mw, physical.pcc_mw.to_numpy()[ix])
    fails=failed_methods(out,times,pre,physical,limits)

    cv = pd.read_csv(out / 'comparison.csv').set_index('hour', verify_integrity=True)
    assert sorted(cv.index.tolist()) == [16,19]
    decisions = json.loads((out/'notice_decisions.json').read_text(encoding='utf-8-sig'))
    phys_log = json.loads((out/'replay_checks.json').read_text(encoding='utf-8-sig'))
    assert pd.Timestamp(decisions['notice'])==NOTICE and decisions['scenario']=='S3'
    schedules, costs = {}, {}
    phys_checks={}
    for label in ('baseline', 'h16', 'h19'):
        for kind in ('plan', 'actual'):
            name = f'{kind}_{label}'
            a = pd.read_csv(out/f'{name}.csv')
            assert kst(a.tariff_timestamp_kst).equals(times)
            np.testing.assert_array_equal(a.tou_period, oracle.tou_period)
            close(a.price_krw_per_kwh, oracle.price_krw_per_kwh)
            close(a.loc[pre, PORTS], oracle.loc[pre, PORTS])
            close(a.loc[pre,'pcc_reconstructed_mw'], oracle.loc[pre,'pcc_reconstructed_mw'])
            schedules[name], costs[name] = a, bill(a,times)
        hexhash=hashlib.sha256((out/f'plan_{label}.csv').read_bytes()).hexdigest()
        assert hexhash==decisions['schedule_sha256'][label]==phys_log['committed_schedule_hashes_after_replay'][label]
        fixed=schedules[f'plan_{label}']; actual=schedules[f'actual_{label}']
        phys_checks[label]=physics_counts(actual,limits,phys_log['actual_physical_replay'][label])
        close(fixed[PORTS],actual[PORTS])
        if 'forecast_no_storage_mw' in f and 'actual_no_storage_mw' in f:
            close(actual.pcc_reconstructed_mw.to_numpy()[ix]-fixed.pcc_reconstructed_mw.to_numpy()[ix],
                  f.actual_no_storage_mw - f.forecast_no_storage_mw)
        for state in ('ess_soc','tes_soc'):
            if not {state+'_start',state+'_end'}.issubset(actual.columns):
                continue
            close(actual[state+'_start'].iloc[1:],actual[state+'_end'].iloc[:-1]);close(actual[state+'_end'].iat[-1],.5)
            close(actual[state+'_start'].iat[int(pre.sum())],oracle[state+'_start'].iat[int(pre.sum())])

    result = {}
    baseline = schedules['plan_baseline'].pcc_reconstructed_mw.to_numpy()
    base_actual = schedules['actual_baseline'].pcc_reconstructed_mw.to_numpy()
    for h in (16,19):
        r = cv.loc[h]; q=float(r.q_mw)
        close(q,decisions['cases'][f'h{h}']['q'])
        oracle_row = json.loads((ARCHIVE/f'h{h}/summary.json').read_text(encoding='utf-8-sig'))['comparison']
        close(r.oracle_q_mw,oracle_row['accepted_mw'])
        e = np.flatnonzero((times.date==DAY) & (times.hour==h))
        event = pd.read_csv(out/f'event_h{h}.csv')
        np.testing.assert_array_equal(event.i, e)
        close(event.q_mw, q)
        planned = schedules[f'plan_h{h}'].pcc_reconstructed_mw.to_numpy()[e]
        assert np.all(baseline[e]-planned >= q-EPS), 'Forecast plan failed its own firm commitment'
        actual = schedules[f'actual_h{h}'].pcc_reconstructed_mw.to_numpy()[e]
        close(event.nominated_baseline_mw, baseline[e]); close(event.actual_service_mw, actual)
        close(event.actual_no_service_mw, base_actual[e])
        raw=baseline[e]-actual; close(event.raw_reduction_mw,raw)
        net_storage=base_actual[e]-actual
        close(event.storage_caused_reduction_mw,net_storage)
        close(event.load_only_baseline_error_mw, baseline[e]-base_actual[e]);close(raw,event.load_only_baseline_error_mw+net_storage)
        case=schedules[f'actual_h{h}']; base=schedules['actual_baseline']
        ess=(case.ess_discharge_mw-case.ess_charge_mw-base.ess_discharge_mw+base.ess_charge_mw).to_numpy()[e]
        close(event.ess_caused_reduction_mw,ess);close(event.tes_caused_reduction_mw,net_storage-ess)
        close([r.ess_incremental_kwh,r.tes_incremental_kwh,r.storage_incremental_kwh],
              [ess.sum()*1000/12,(net_storage-ess).sum()*1000/12,net_storage.sum()*1000/12],.0002)
        rec,short,met,credit,sh_kwh,strict,partial=settlement(q,raw)
        close(event.recognized_mw, rec);close(event.shortfall_mw,short)
        mt=event.met.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
        assert mt.notna().all();np.testing.assert_array_equal(mt.to_numpy(dtype=bool),met)
        close([credit,sh_kwh], [r.credited_kwh,r.shortfall_kwh],.0002)
        close(credit+sh_kwh, q*1000,.0002);close(r.met_bins,met.sum(),0)
        delta=costs[f'actual_h{h}']['total']-costs['actual_baseline']['total']
        for kind, col in [('energy','delta_purchase_krw'),('peak','delta_basic_krw'),('wear','delta_wear_krw')]:
            close(costs[f'actual_h{h}'][kind]-costs['actual_baseline'][kind],r[col],.03)
        close([strict,partial,delta,strict-delta,partial-delta],
              [r.strict_revenue_krw,r.prorata_revenue_krw,r.delta_cost_krw,r.strict_profit_krw,r.prorata_profit_krw],.03)
        it = f.set_index('i'); err = (it.loc[e,'forecast_it_mw']-it.loc[e,'actual_it_mw']).abs().mean()
        close(err,r.actual_it_mae_mw)
        result[h] = dict(it_mae_mw=float(err), commitment_mw=q,
                         contracted_bins=12 if q>EPS else 0,
                         met_contracted_bins=int(met.sum()) if q>EPS else None,
                         credited_kwh=credit, shortfall_kwh=sh_kwh, delta_cost_krw=delta,
                         strict_profit_krw=strict-delta, prorata_profit_krw=partial-delta)
    return dict(passed=True, tests='Source mapping/cutoff, time alignment, frozen 4-port controls, schedule hashes, tariff, firm plan, event meter, interval credit, no-offset shortfall, strict & prorated settlement, realized incremental costs and reproduced grid violation counts.', cases=result,physics=phys_checks,failed_forecasts=fails)


def selftest():
    q=.5; z=np.array([1.,.0]+[q]*10)
    _,_,met,kwh,short,strict,partial=settlement(q,z)
    # Equal net MWh is not compliance: excess in bin 1 cannot buy back bin 2.
    close(z.mean(),q); assert met.sum()==11;close(kwh, 500-500/12);close(short,500/12)
    close(strict,0.);close(partial,kwh*114)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--selftest',action='store_true',help='only run the 12-bin settlement fixture')
    a=p.parse_args();selftest()
    if a.selftest: print('PASS bin-level settlement test')
    else: print(json.dumps(verify(a.out), ensure_ascii=False, indent=2, allow_nan=False))
