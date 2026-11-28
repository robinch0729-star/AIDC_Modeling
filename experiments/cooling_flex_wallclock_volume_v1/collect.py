"""Combine archived + new trials with independent, whole-horizon arithmetic checks."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from aidc.common.io import read, dump, sha
from run import ROOT, OLD, OUT

BASE = ROOT / 'outputs/cooling_economic_dispatch_wallclock_v1/head_32/nominal'
REQS = (.25,.5,.75,1.,1.06,1.07,1.25)


def combine():
    ref = pd.read_csv(BASE/'schedule_and_ac_5min.csv')
    original = read(BASE/'summary.json')
    pin = read(OUT/'event.json')
    assert sha(OUT/'event.json') == sha(OLD/'event.json')
    assert pin['reference_schedule_sha256'] == sha(BASE/'schedule_and_ac_5min.csv')
    j,k = pin['event']['start_index'],pin['event']['end_index_exclusive']
    assert k-j == 12 and len(ref) == 1438
    dt = pin['dt_h']
    recomputed_base = (ref.pcc_reconstructed_mw*ref.price_krw_per_kwh+original['applied_wear_krw_per_kwh']*ref.ess_discharge_mw).sum()*dt*1000
    assert abs(recomputed_base-original['total_krw']) < .01
    inp = {str((BASE/'schedule_and_ac_5min.csv').relative_to(ROOT)):sha(BASE/'schedule_and_ac_5min.csv')}
    records = []
    last_e, last_cost, blocked = 0.,0.,False
    for req in REQS:
        where = (OLD if req <= .75 else OUT)/'cases'/f'head_32_req_{req:g}'
        path = where/'summary.json'
        r = read(path)
        assert all(sha(ROOT/u) == h for u,h in read(where/'input_hashes.json').items())
        assert [r['supply_mva'],r['request_mw'],r['event_start_index'],r['event_end_index_exclusive']] == [32.,req,j,k]
        record = {u:r[u] for u in ('request_mw','status','feasible','credited_kwh','additional_cost_krw','break_even_krw_per_kwh',
                                     'event_ess_delta_kwh','event_tes_delta_kwh','electricity_delta_krw','wear_delta_krw','passed_bins','ac_pass','terminal_pass')}
        record.update(block_increment_krw_per_kwh=None,block_increment_krw=None,block_increment_kwh=None,case_path=path.relative_to(ROOT).as_posix())
        inp[path.relative_to(ROOT).as_posix()] = sha(path)
        if r['feasible']:
            assert not blocked and r['solver']['status_code'] == 0
            df = pd.read_csv(where/'schedule_5min.csv')
            eq = lambda a,b,tol: np.testing.assert_allclose(a,b,atol=tol,rtol=0)
            np.testing.assert_array_equal(ref.timestamp_utc,df.timestamp_utc)
            np.testing.assert_array_equal(ref.tariff_timestamp_kst,df.tariff_timestamp_kst)
            np.testing.assert_array_equal(np.where(df.event_flag)[0],np.arange(j,k))
            eq(df.baseline_pcc_mw,ref.pcc_reconstructed_mw,1e-8)
            eq(df.physical_pcc_cap_mw,ref.pcc_upper_mw,1e-8)
            raw = ref.pcc_reconstructed_mw - df.service_pcc_mw
            assert np.min(raw.iloc[j:k])>=req-1e-7
            credited = raw.iloc[j:k].clip(lower=0,upper=req).sum()*dt*1000
            eq(credited,req*1000,1e-5)
            purchase = float(-np.dot(raw,ref.price_krw_per_kwh)*dt*1000)
            wear = float((df.ess_discharge_mw.sum()-ref.ess_discharge_mw.sum())*original['applied_wear_krw_per_kwh']*dt*1000)
            cost = r['additional_cost_krw']
            eq([purchase,wear,purchase+wear,credited],[r['electricity_delta_krw'],r['wear_delta_krw'],cost,r['credited_kwh']],.01)
            eq(r['break_even_krw_per_kwh'],max(0.,cost)/credited,1e-5)
            eq(df.ess_q_mvar,0,1e-9)
            assert r['ac_pass'] and r['terminal_pass'] and r['grid']['intervals']==1438 and not r['grid']['unresolved_intervals'] and not r['grid']['violation_intervals']
            assert np.all(df.service_min_voltage_pu>=.95-1e-7) and np.all(df.service_max_voltage_pu<=1.05+1e-7)
            assert np.all(df.service_head_s_mva<=32+1e-7) and np.all(df.service_max_line_loading_percent<=100+1e-7)
            assert np.max(df.service_pcc_mw-ref.pcc_upper_mw)<=1e-7
            eq([df.ess_soc_start.iloc[0],df.ess_soc_end.iloc[-1],df.tes_soc_start.iloc[0],df.tes_soc_end.iloc[-1]],.5,1e-7)
            assert cost >= last_cost-.01
            record['block_increment_kwh']=credited-last_e
            record['block_increment_krw']=cost-last_cost
            record['block_increment_krw_per_kwh']=(cost-last_cost)/(credited-last_e)
            last_e,last_cost=credited,cost
        else:
            assert r['solver']['status_code'] == 2 and r['additional_cost_krw'] is None and r['break_even_krw_per_kwh'] is None
            blocked = True
        records.append(record)
    info = dict(event=pin['event'],frozen_baseline_krw=original['total_krw'],head_mva=32,
                horizon_intervals=1438,inputs=inp,verified_case_count=len(records),
                infeasibility='Capped on every event bin relative to frozen economic baseline; HiGHS infeasible status; no price for undelivered requests.',
                average_and_marginal='KRW per credited kWh; adjacent blocks use unrounded total additional costs. Economic costs cover the whole horizon, precharge and terminal restoration included.',
                rows=records)
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig', newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0])); wr.writeheader(); wr.writerows(records)
    dump(OUT/'comparison.json',info)
    print(pd.DataFrame(records)[['request_mw','status','additional_cost_krw','break_even_krw_per_kwh','block_increment_krw_per_kwh']].to_string(index=False))
    return info


if __name__=='__main__':
    combine()
