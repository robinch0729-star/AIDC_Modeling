"""Recompute exported heatmap accounts without invoking any optimizer."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT

HERE = Path(__file__).resolve().parent
DT = 1/12
PORTS = ('ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th')


def verify(out):
    cfg = read(out/'setup.json')['config']
    summary = read(out/'summary.json')
    raw = pd.read_csv(ROOT/cfg['baseline_dir']/'schedule_and_ac_5min.csv')
    table = pd.read_csv(out/'comparison.csv')
    assert len(table) == 24 and not table.duplicated(['start_hour','request_mw']).any()
    assert set(zip(table.start_hour, table.request_mw)) == {(h,r) for h in range(14,20) for r in (.25,.5,.75,1.)}
    for p, digest in read(out/'input_hashes.json').items():
        assert sha(ROOT/p) == digest, p
    for p, digest in read(out/'output_manifest.json').items():
        assert sha(out/p) == digest, p
    times = pd.DatetimeIndex(pd.to_datetime(raw.tariff_timestamp_kst, utc=True)).tz_convert('Asia/Seoul')
    ni = int(np.flatnonzero(times == pd.Timestamp(cfg['notice_timestamp_kst']))[0])
    groups = pd.Series(np.arange(len(raw)), index=times).groupby(times.floor('15min'))
    blocks = [g.to_numpy() for _,g in groups if len(g)==3 and raw.tou_period.iloc[g.iloc[0]]!='off_peak']
    assert len(blocks) == 224
    blocks = np.asarray(blocks)
    def costs(rows):
        energy = 1000*DT*np.dot(rows.pcc_reconstructed_mw, rows.price_krw_per_kwh)
        wear = 1000*DT*cfg['discharge_wear_krw_per_kwh']*rows.ess_discharge_mw.sum()
        peak = rows.pcc_reconstructed_mw.to_numpy()[blocks].mean(axis=1).max()
        basic = 1000*cfg['demand_rate_krw_per_kw_month']*max(cfg['effective_external_billing_floor_mw'],peak)
        return dict(purchase=energy, wear=wear, basic=basic, total=energy+wear+basic, peak=peak)
    old = costs(raw)
    verified, decomposition = [], []
    cases = ['zero_service_control'] + table['case'].tolist()
    for name in cases:
        s = read(out/name/'summary.json')
        r, event = s['comparison'], s['event']
        j,k = event['start_index'],event['end_index_exclusive']
        assert k-j == 12 and ni<j and event['notice_kst']==cfg['notice_timestamp_kst']
        if r['status'] == 'infeasible':
            calls = s['solver_calls']
            assert calls[-1]['status']==2
            screen = pd.read_csv(out/name/'event_power_bound.csv')
            assert (screen.optimistic_minimum_pcc_mw-screen.requested_pcc_upper_mw>1e-7).any()
            assert r['additional_total_krw'] is None and r['break_even_krw_per_kwh'] is None
            verified.append(dict(case=name, status='infeasible', lp_proof=True, independent_power_proof=True))
            continue
        rows = pd.read_csv(out/name/'schedule_and_ac_5min.csv')
        assert len(rows)==1438 and s['all_passed']
        np.testing.assert_array_equal(rows.timestamp_utc,raw.timestamp_utc)
        for c in PORTS + ('ess_soc_start','ess_soc_end','tes_soc_start','tes_soc_end','pcc_reconstructed_mw'):
            np.testing.assert_allclose(rows[c].iloc[:ni],raw[c].iloc[:ni],atol=1e-7,rtol=0)
        for device in ('ess','tes'):
            np.testing.assert_allclose(rows[f'{device}_soc_start'].iloc[ni],raw[f'{device}_soc_start'].iloc[ni],atol=1e-7,rtol=0)
            np.testing.assert_allclose(rows[f'{device}_soc_end'].iloc[-1],.5,atol=1e-7,rtol=0)
        np.testing.assert_allclose(rows.price_krw_per_kwh,raw.price_krw_per_kwh,atol=0,rtol=0)
        assert rows.head_s_mva.max() <= 32+1e-7
        assert rows.min_voltage_pu.min() >= .95-1e-7
        assert rows.max_voltage_pu.max() <= 1.05+1e-7
        assert rows.max_line_loading_percent.max() <= 100+1e-7
        reduction = raw.pcc_reconstructed_mw-rows.pcc_reconstructed_mw
        assert reduction.iloc[j:k].min() >= r['request_mw']-1e-7
        credit = r['request_mw']*1000
        np.testing.assert_allclose(r['credited_kwh'],credit,atol=1e-6,rtol=0)
        c = costs(rows)
        for part, col in [('purchase','additional_purchase_krw'),('wear','additional_wear_krw'),('basic','additional_basic_krw'),('total','additional_total_krw')]:
            np.testing.assert_allclose(c[part]-old[part],r[col],atol=.001,rtol=0)
        delta = c['total']-old['total']
        assert delta >= -.02 and s['certificate']['absolute_gap_krw'] <= .02
        if credit:
            np.testing.assert_allclose(delta/credit,r['break_even_krw_per_kwh'],atol=.00001,rtol=0)
        else:
            assert abs(delta) <= .02
        for period in ('off_peak','mid_peak','peak'):
            mask = raw.tou_period==period
            diff = rows.pcc_reconstructed_mw-raw.pcc_reconstructed_mw
            record = dict(case=name,period=period,delta_pcc_kwh=float(diff[mask].sum()*DT*1000),
                delta_purchase_krw=float((diff[mask]*rows.price_krw_per_kwh[mask]).sum()*DT*1000))
            for col in PORTS:
                record['delta_'+col+'_energy'] = float((rows[col]-raw[col])[mask].sum()*DT*1000)
            decomposition.append(record)
        verified.append(dict(case=name,status='optimal',full_ac_intervals=1438,delivered_min_mw=float(reduction.iloc[j:k].min()),
            additional_krw=float(delta),gap_krw=s['certificate']['absolute_gap_krw'],prefix_passed=True))
    for hour,g in table.groupby('start_hour'):
        g=g.sort_values('request_mw')
        hit=False
        previous=-.02
        for r in g.itertuples():
            if r.status=='infeasible':
                hit=True
            else:
                assert not hit, f'Nonmonotone feasibility at {hour}'
                assert r.additional_total_krw >= previous-.02
                previous=r.additional_total_krw
    pd.DataFrame(decomposition).to_csv(out/'cost_changes_by_tariff.csv',index=False,encoding='utf-8-sig')
    result=dict(passed=True,service_cases=24,zero_request_control_cases=1,
        feasible_cases=sum(x['status']=='optimal' for x in verified if x['case']!='zero_service_control'),
        infeasible_cases=sum(x['status']=='infeasible' for x in verified),
        all_certified_infeasible_also_have_output_only_proof=True,
        monotone_cost_and_feasibility_checks=True,cases=verified)
    dump(out/'independent_verification.json',result)
    print({k:v for k,v in result.items() if k!='cases'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/HERE.name)
    verify(parser.parse_args().out.resolve())
