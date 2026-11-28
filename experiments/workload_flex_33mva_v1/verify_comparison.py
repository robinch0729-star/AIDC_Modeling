"""Read-only checks of model inputs and saved schedules; export an independent audit.

The scalar limit is enforced at an upper reactive-power envelope. An infeasible
schedule under that rule need not imply a violation of the physical head limit
at the actual reactive power of simultaneous maximum discharge.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/workload_flex_33mva_v1'
OLD=ROOT/'outputs/workload_flex_114_v1'
SCENS=[f'S{i}' for i in range(5)]
PORTS=['ess_charge_mw','ess_discharge_mw','tes_charge_mw_th','tes_discharge_mw_th']


def data(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def equal(x,y,tol=1e-7): np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def network():
    spec=importlib.util.spec_from_file_location('load_reference_grid',ROOT/'experiments/cooling_pcc_limits_v1/run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    lib,study=m.load_helpers()
    reference=study.make_evaluator(data(ROOT/'configs/ieee33_operating_reference_v1.json'),33.)
    return reference, lib.FixedPQNetwork(reference)
def caps32(s):
    return pd.read_csv((ROOT/'outputs/cooling_storage_boundary_v1/caps/head_32/joint_upper_q' if s=='S0' else OLD/s/'physics')/'limits_5min.csv')


def paired_point(frame, idx, reference):
    r=frame.iloc[idx]
    def ac(q):
        z=reference(float(r.background_scale),float(r.p_min_mw),float(q));assert z['converged'] and not z.get('failure')
        return dict(head_mva=z['head_s_mva'],voltage_min_pu=z['min_voltage_pu'],line_max_pct=z['max_line_loading_percent'],feasible=bool(z['feasible']))
    return dict(index=int(idx),source_timestamp=r.timestamp_utc,minimum_pcc_mw=r.p_min_mw,
        min_q_mvar=r.q_min_mvar,max_q_mvar=r.q_max_mvar,actual_full_discharge=ac(r.q_min_mvar),at_conservative_envelope=ac(r.q_max_mvar))


def account(f, cap, fast, check_indices):
    n=len(f); assert n==1438
    cols=['pcc_reconstructed_mw','ess_soc_start','ess_soc_end','tes_soc_start','tes_soc_end','price_krw_per_kwh',
          'pcc_q_mvar','head_s_mva','min_voltage_pu','max_voltage_pu','max_line_loading_percent']+PORTS
    assert np.isfinite(f[cols]).all().all()
    sc=f.pcc_reconstructed_mw
    equal(sc, f.pcc_mw);equal(cap.pcc_upper_mw, f.pcc_upper_mw);equal(cap.no_storage_pcc_mw,f.no_storage_pcc_mw)
    assert (sc-f.pcc_upper_mw).max()<=1e-7 and sc.min()>=-1e-7
    assert f.head_s_mva.max()<=33+1e-7 and f.min_voltage_pu.min()>=.95-1e-7 and f.max_voltage_pu.max()<=1.05+1e-7 and f.max_line_loading_percent.max()<=100+1e-7
    for k in ('ess','tes'):
        equal(f[k+'_soc_start'].iloc[1:],f[k+'_soc_end'].iloc[:-1]);equal([f[k+'_soc_start'].iloc[0],f[k+'_soc_end'].iloc[-1]],[.5,.5])
    ts=pd.to_datetime(f.tariff_timestamp_kst,utc=True).dt.tz_convert('Asia/Seoul'); assert ts.diff().iloc[1:].eq(pd.Timedelta(minutes=5)).all()
    groups=f.assign(block=ts.dt.floor('15min')).groupby('block').agg(n=('pcc_mw','size'), p=('pcc_mw','mean'),period=('tou_period','first'))
    full=groups[groups.n==3];eligible=full[full.period!='off_peak'];assert len(full)==478 and len(eligible)==224
    p=float(eligible.p.max());c=float(1000/12*(sc*f.price_krw_per_kwh+21*f.ess_discharge_mw).sum()+9810*1000*p)
    for i in set(check_indices)|{int(f.head_s_mva.idxmax()),int(f.min_voltage_pu.idxmin())}:
        z=fast(float(cap.background_scale.iloc[i]),float(sc.iloc[i]),float(f.pcc_q_mvar.iloc[i]));assert z['feasible'] and z['converged']; equal(z['head_s_mva'],f.head_s_mva.iloc[i],1e-6)
    return ts,c,p


def main(probe):
    ref,fast=network()
    if probe:
        for s in ['S2','S3']:
            cap=caps32(s);r=paired_point(cap,int((cap.p_min_mw-cap.pcc_upper_mw).idxmax()),ref); print(s,r)
        return
    output={}; template=pd.read_csv(OLD/'S0/baseline/schedule_and_ac_5min.csv')
    for s in SCENS:
        d=OUT/s; b=data(d/'baseline/summary.json');cap=pd.read_csv(d/'physics/limits_5min.csv');old=caps32(s)
        equal(cap[['background_scale','p_min_mw','q_min_mvar','q_max_mvar','no_storage_pcc_mw']],old[['background_scale','p_min_mw','q_min_mvar','q_max_mvar','no_storage_pcc_mw']]);assert (cap.pcc_upper_mw-old.pcc_upper_mw).min()>=-1e-6
        assert b['head_mva']==33 and data(d/'physics/summary.json')['upstream_mva']==33
        result={'baseline_status':b['status'],'events':[]};output[s]=result
        if b['status']=='infeasible':
            gap=cap.p_min_mw-cap.pcc_upper_mw
            if gap.max()>1e-7:
                equal(gap.max(),b['certificate']['maximum_gap_mw']);result['violations_of_scalar_limit']=int((gap>1e-7).sum())
                result['max_scalar_gap_mw']=float(gap.max());result['paired_ac']=paired_point(cap,int(gap.idxmax()),ref)
            else: assert 'infeasible' in b['certificate']['solver_message'].lower()
            for h in range(14,20):
                r=data(d/f'h{h}/summary.json')['comparison'];assert r['status']=='baseline_infeasible' and r['accepted_mw'] is None and r['additional_net_profit_krw'] is None
                result['events'].append({'hour':h,'status':r['status']})
            continue
        assert b['status']=='optimal' and b['all_passed']
        f=pd.read_csv(d/'baseline/schedule_and_ac_5min.csv');ts,total,peak=account(f,cap,fast,[0,759,1025,1437]);equal(total,b['statistics']['total_cost_krw_conditional'],.02)
        equal(peak,b['statistics']['meter_peak_mw']);equal(f.price_krw_per_kwh,template.price_krw_per_kwh)
        old_b=data(OLD/s/'baseline/summary.json');result.update(baseline_peak_mw=peak,baseline_cost_krw=total,baseline_max_head_mva=float(f.head_s_mva.max()))
        if old_b['status']=='optimal':
            old_f=pd.read_csv(OLD/s/'baseline/schedule_and_ac_5min.csv');assert (old_f.pcc_reconstructed_mw-cap.pcc_upper_mw).max()<=1e-7
            assert total<=old_b['statistics']['total_cost_krw_conditional']+.02
            result['old_baseline_feasible_under_new_cap']=True;result['baseline_cost_change_krw']=total-old_b['statistics']['total_cost_krw_conditional']
            # Only the head limit was changed. The wider 33-MVA feasible set
            # must contain the old feasible plan including its AC and SOC trace.
            old_svc=data(OLD/s/'h14/summary.json')['comparison']; a32=pd.read_csv(OLD/s/'h14/schedule_and_ac_5min.csv')
            event=(ts.dt.date==pd.Timestamp('2026-05-14').date()) & ts.dt.hour.eq(14)
            prefix=ts<pd.Timestamp('2026-05-13T13:30:00+09:00')
            equal(a32.loc[prefix,PORTS],old_f.loc[prefix,PORTS]);equal(f.no_storage_pcc_mw,old_f.no_storage_pcc_mw)
            assert (a32.pcc_mw-cap.pcc_upper_mw).max()<=1e-7 and a32.head_s_mva.max()<=33+1e-7
            assert (old_f.pcc_mw-a32.pcc_mw)[event].min()>=old_svc['accepted_mw']-1e-7
            result['old_14h_service_feasible_under_33_when_retaining_32_baseline']=True
            result['old_14h_commitment_mw']=float(old_svc['accepted_mw'])
            result['max_difference_in_14h_baseline_pcc_mw']=float((old_f.pcc_mw-f.pcc_mw)[event].abs().max())
        for h in range(14,20):
            r=data(d/f'h{h}/summary.json')['comparison'];a=pd.read_csv(d/f'h{h}/schedule_and_ac_5min.csv');e=(ts.dt.date==pd.Timestamp('2026-05-14').date())&(ts.dt.hour==h);assert e.sum()==12
            ta,c,p=account(a,cap,fast,list(np.flatnonzero(e)[[0,5,11]]));assert ta.equals(ts);equal(a.price_krw_per_kwh,f.price_krw_per_kwh)
            pre=ts<pd.Timestamp('2026-05-13T13:30:00+09:00');assert pre.sum()==1025;equal(a.loc[pre,PORTS],f.loc[pre,PORTS])
            equal(a.loc[1025,['ess_soc_start','tes_soc_start']].to_numpy(float),f.loc[1025,['ess_soc_start','tes_soc_start']].to_numpy(float))
            q=float(r['accepted_mw']);assert 0<=q<=1+1e-7
            dl=(f.pcc_mw-a.pcc_mw)[e]; assert dl.min()>=q-1e-7; equal(dl.sum()*1000/12,r['actual_reduction_kwh'],.0001)
            revenue=q*114000;profit=revenue-c+total; equal(revenue,r['revenue_krw'],.005); equal(c-total,r['additional_total_krw'],.02); equal(profit,r['additional_net_profit_krw'],.02)
            assert r['ac_violation_intervals']==r['ac_unresolved_intervals']==0 and profit>=-.02
            result['events'].append(dict(hour=h,accepted_mw=q,profit_krw=profit,cap_mw_within_event=float((f.pcc_mw-cap.p_min_mw)[e].min())))
    assert sum(len(x['events']) for x in output.values())==30
    (OUT/'independent_audit.json').write_text(json.dumps({'passed':True,'scenarios':output},ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('PASS: 30 cases and paired boundary diagnostics')


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--probe',action='store_true');main(cli.parse_args().probe)
