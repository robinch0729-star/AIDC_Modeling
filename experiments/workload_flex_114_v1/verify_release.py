"""Independent checks on the exported scenario study, including a network lower bound.

Does not import the new optimizer/figure scripts, and does not change the source traces.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/workload_flex_114_v1'
SCENS = tuple(f'S{i}' for i in range(5))
PORTS = ('ess_charge_mw', 'ess_discharge_mw', 'tes_charge_mw_th', 'tes_discharge_mw_th')


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')


def checked(x, y, atol=1e-7):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def head_bound():
    previous = module('workload_bound', 'experiments/cooling_storage_boundary_v1/physical_screen.py')
    cap = module('workload_caps_verify', 'experiments/cooling_pcc_limits_v1/run.py')
    ac, study = cap.load_helpers()
    net = study.make_evaluator(read(ROOT/'configs/ieee33_operating_reference_v1.json'), 32.)
    model = ac.FixedPQNetwork(net)
    lower = previous.RadialHeadLowerBound(model)
    dates = pd.read_csv(OUT/'S0/baseline/schedule_and_ac_5min.csv').tariff_timestamp_kst
    result = {}
    for s in SCENS:
        p = (ROOT/'outputs/cooling_storage_boundary_v1/caps/head_32/joint_upper_q/limits_5min.csv'
             if s == 'S0' else OUT/s/'physics/limits_5min.csv')
        d = pd.read_csv(p)
        assert len(d) == len(dates) == 1438
        checked(d.p_min_mw, d.facility_p_min_mw-1)
        b = lower(d.background_scale.to_numpy(), d.p_min_mw.to_numpy(), d.q_min_mvar.to_numpy())
        i = int(b.argmax())
        pt = d.iloc[i]
        check, witness = ac.compare_points(model,net,float(pt.background_scale),float(pt.p_min_mw),float(pt.q_min_mvar))
        assert check['passed'] and witness['converged'] and b[i] <= witness['head_s_mva']+1e-7
        fail = b > 32+1e-7
        result[s] = dict(network_head_lower_bound_max_mva=float(b[i]), index=i, local_time=dates[i],
            network_proven_infeasible_bins_at_least=int(fail.sum()),
            full_discharge_ac_head_at_bound_peak_mva=float(witness['head_s_mva']),
            scalar_cap_shortfall_bins=int(((d.p_min_mw-d.pcc_upper_mw)>1e-7).sum()),
            scalar_cap_max_shortfall_mw=float(np.maximum(d.p_min_mw-d.pcc_upper_mw,0).max()))
    write('independent_network_bounds.json', dict(method='Optimistic full-port joint P/Q lower bounds, ignoring SOC. Any voltage-compliant network solution must have upstream MVA >= this bound. A positive exceedance proves impossibility; absence alone does not prove feasibility. Counts are 5-minute bins over the whole trace.', scenarios=result))
    print(json.dumps(result, indent=2))


def account(f):
    assert len(f)==1438 and np.all(np.isfinite(f[['head_s_mva','min_voltage_pu','max_voltage_pu','max_line_loading_percent']]))
    assert f.head_s_mva.max() <= 32+1e-6 and f.min_voltage_pu.min() >= .95-1e-6 and f.max_voltage_pu.max() <= 1.05+1e-6 and f.max_line_loading_percent.max()<=100+1e-5
    assert (f.pcc_reconstructed_mw>=-1e-7).all() and (f.pcc_reconstructed_mw-f.pcc_upper_mw).max()<=1e-7
    checked(f[['ess_soc_start','tes_soc_start']].iloc[0], [.5,.5]); checked(f[['ess_soc_end','tes_soc_end']].iloc[-1], [.5,.5]); checked(f.pcc_mw,f.pcc_reconstructed_mw)
    for dev in ('ess','tes'):
        checked(f[f'{dev}_soc_start'].iloc[1:], f[f'{dev}_soc_end'].iloc[:-1])
    ts = pd.to_datetime(f.tariff_timestamp_kst,utc=True).dt.tz_convert('Asia/Seoul')
    assert (ts.diff().iloc[1:]==pd.Timedelta(minutes=5)).all()
    meter=f.assign(block=ts.dt.floor('15min')).groupby('block').agg(n=('pcc_mw','size'),p=('pcc_mw','mean'),period=('tou_period','first'))
    full=meter[meter.n==3]; eligible=full[full.period!='off_peak']; assert len(full)==478 and len(eligible)==224
    peak=float(eligible.p.max())
    total=float((f.pcc_reconstructed_mw*f.price_krw_per_kwh+21*f.ess_discharge_mw).sum()*1000/12 + 9810*1000*peak)
    return ts, total, peak


def check_release():
    checks=[]
    bounds=read(OUT/'independent_network_bounds.json')['scenarios']
    for s in SCENS:
        folder=OUT/s; b=read(folder/'baseline/summary.json'); ok=b['status']=='optimal'
        if not ok:
            assert b['status']=='infeasible'
            assert bounds[s]['network_proven_infeasible_bins_at_least']>0
        else:
            f=pd.read_csv(folder/'baseline/schedule_and_ac_5min.csv'); ts,c0,pk0=account(f)
            checked(c0,b['statistics']['total_cost_krw_conditional'],.02); checked(pk0,b['statistics']['meter_peak_mw'])
        for h in range(14,20):
            r=read(folder/f'h{h}/summary.json')['comparison']; status=r['status']
            if not ok:
                assert status=='baseline_infeasible' and r['accepted_mw'] is None and r['additional_net_profit_krw'] is None
                checks.append(dict(scenario=s,hour=h,status=status)); continue
            a=pd.read_csv(folder/f'h{h}/schedule_and_ac_5min.csv'); ta,c1,pk1=account(a)
            assert ta.equals(ts); q=float(r['accepted_mw']); assert 0<=q<=1+1e-7
            prefix=ts<pd.Timestamp('2026-05-13T13:30:00+09:00'); assert prefix.sum()==1025
            checked(a.loc[prefix,list(PORTS)],f.loc[prefix,list(PORTS)])
            event=(ts.dt.date==pd.Timestamp('2026-05-14').date())&(ts.dt.hour==h); assert event.sum()==12
            delta=f.loc[event,'pcc_reconstructed_mw']-a.loc[event,'pcc_reconstructed_mw']; assert delta.min()>=q-1e-7
            checked(1000/12*delta.sum(), r['actual_reduction_kwh']); checked(q*114000,r['revenue_krw'],.005)
            checked(c1-c0, r['additional_total_krw'], .02); checked(q*114000-c1+c0,r['additional_net_profit_krw'],.02)
            checked(r['ess_incremental_contribution_kwh']+r['tes_incremental_contribution_kwh_at_pcc'],1000/12*delta.sum(),.0001)
            assert r['additional_net_profit_krw']>=-.02 and r['ac_violation_intervals']==r['ac_unresolved_intervals']==0
            checks.append(dict(scenario=s,hour=h,status=status,accepted_mw=q,verified_net_profit_krw=q*114000-c1+c0))
    assert len(checks)==30
    write('independent_verification.json',dict(passed=True,case_count=30,checks=checks,method='Direct recomputation from exported 5-minute schedules, tariff/market clock, event and notice slices, limits and full-duration energy/wear/peak; independent radial lower bounds for infeasible baselines.'))
    print('PASS:',len(checks),'event classifications and all applicable time series')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bounds-only',action='store_true');args=p.parse_args()
    head_bound()
    if not args.bounds_only: check_release()
