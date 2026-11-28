"""Frozen floor-28 economic baseline: forced and voluntary extra 0.5 MW service.

Run with .venv-grid/Scripts/python.exe experiments/cooling_billing_flex_wear21_v1/run.py
This creates a fresh version, never overwriting earlier studies or schedules.
"""
import argparse
import importlib.metadata
import importlib.util
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from aidc.common.io import read,dump,sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import marginal_pcc_coefficients
from combined_solver import billing_firm_service

HERE=Path(__file__).resolve().parent
DT=1/12


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def close(a,b,tol=1e-7):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def run(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a fresh output directory')
    cfg=read(HERE/'config.json')
    base=ROOT/cfg['baseline_dir']; source=ROOT/cfg['billing_source_dir']
    hashes=read(source/'input_hashes.json').copy()
    paths=[HERE/'config.json',HERE/'combined_solver.py',Path(__file__).resolve(),
           base/'schedule_and_ac_5min.csv',base/'summary.json',base/'certificate.json',
           ROOT/cfg['event_source'],ROOT/cfg['physical_cap_csv'],
           ROOT/'experiments/cooling_billing_peak_wear21_v1/run.py',
           ROOT/'experiments/cooling_storage_boundary_v1/schedule.py']
    hashes.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    def check_hashes():
        for path,digest in hashes.items():
            if sha(ROOT/path)!=digest:
                raise RuntimeError(f'Archived input changed: {path}')
    check_hashes()
    raw=pd.read_csv(base/'schedule_and_ac_5min.csv')
    archived=read(base/'summary.json'); proof=read(base/'certificate.json')
    assert archived['physical_audit']['passed'] and proof['absolute_gap_krw']<=.02
    assert archived['grid']['violation_intervals']==archived['grid']['unresolved_intervals']==0
    event_record=read(ROOT/cfg['event_source']); event=event_record['event']
    j,k=event['start_index'],event['end_index_exclusive']
    assert len(raw)==1438 and k-j==12
    close(DT*(k-j),1.)
    assert pd.Timestamp(raw.tariff_timestamp_kst.iloc[j])==pd.Timestamp(event['start_kst'])
    assert pd.Timestamp(raw.tariff_timestamp_kst.iloc[k-1])+pd.Timedelta(minutes=5)==pd.Timestamp(event['end_kst'])
    billing=load('experiments/cooling_billing_peak_wear21_v1/run.py','_billing_source')
    blocks,all_blocks,dropped=billing.billing_intervals(raw)
    old=billing.statistics(raw,blocks,all_blocks)
    floor=cfg['effective_external_billing_floor_mw']; rate=cfg['demand_rate_krw_per_kw_month']
    wear=cfg['discharge_wear_krw_per_kwh']; head=cfg['upstream_limit_mva']
    close([floor,rate,wear,head],[28,9810,21,32])
    baseline_demand=max(floor,old['meter_peak_mw'])*rate*1000
    baseline_cost=old['variable_krw']+baseline_demand
    close([old['purchase_krw'],old['wear_krw']],[archived['optimized']['purchase_krw'],archived['optimized']['wear_krw']],.005)
    hist=load('experiments/cooling_storage_boundary_v1/schedule.py','_service_physics')
    caplib=hist.cap_module(); settings=read(hist.STUDY/'config.json')
    frame,model,st,tc,network,bg,alpha,bounds=caplib.load_inputs(settings)
    tab=hist.aligned_table(ROOT/cfg['physical_cap_csv'],frame,bg,alpha,bounds)
    close(tab.pcc_upper_mw,raw.pcc_upper_mw)
    np.testing.assert_array_equal(pd.to_datetime(tab.timestamp_utc,utc=True),pd.to_datetime(raw.timestamp_utc,utc=True))
    assert st['step_s']==300
    tariff=load('experiments/cooling_economic_dispatch_wallclock_v1/tariff.py','_service_tariff').tariff_frame(tab.timestamp_utc)
    close(tariff.price_krw_per_kwh,raw.price_krw_per_kwh)
    np.testing.assert_array_equal(tariff.tou_period,raw.tou_period)
    _,gridlib=caplib.load_helpers()
    evaluator=lru_cache(maxsize=None)(gridlib.make_evaluator(network,head))
    coeff=marginal_pcc_coefficients(model,st['cop'],tc['pump_mw_per_mw_th'])
    baseline=raw.pcc_reconstructed_mw.to_numpy(); caps=tab.pcc_upper_mw.to_numpy()
    prices=raw.price_krw_per_kwh.to_numpy(); ekwh=DT*1000
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'input_hashes.json',hashes)
    dump(out/'setup.json',dict(config=cfg,event=event,baseline=old,
        baseline_demand_krw=baseline_demand,baseline_total_krw=baseline_cost,
        eligible_quarters=len(blocks),complete_quarters=len(all_blocks),dropped_offpeak_blocks=dropped,
        baseline_event_mean_headroom_mva=float(np.mean(head-raw.head_s_mva.iloc[j:k])),
        note='Historical hour retained for controlled comparison, not asserted to be tightest under new baseline.',
        solver_runtime={name:importlib.metadata.version(name) for name in ('numpy','scipy','pandas','pandapower')},
        executable=sys.executable))
    results={}
    for name,min_q,max_q,reward in [('zero_service_control',0.,0.,0.),
                                  ('forced_0p5',.5,.5,0.),('voluntary_30',0.,.5,30.)]:
        print(f'{name}: solving {len(raw)} bins with demand + energy + wear - reward',flush=True)
        with billing_firm_service(blocks,floor,rate,baseline,caps,j,k,min_q,max_q,reward,DT) as ev:
            sol=solve_economic_schedule(frame[list(caplib.FIELDS)].to_dict('records'),caps,tc,model,st['ess'],
                dt_h=DT,cop=st['cop'],time_limit_s=cfg['time_limit_s'],
                initial_ess_soc=st['initial_soc'],terminal_ess_soc=st['terminal_soc'],
                initial_tes_soc=st['initial_soc'],terminal_tes_soc=st['terminal_soc'],
                prices_krw_per_kwh=prices,degradation_krw_per_kwh=wear,
                tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),
                tes_discharge_upper_mw_th=tab.tes_max_discharge_mw_th.to_numpy())
        if not sol['optimal'] or not all(sol['checks'].values()):
            raise RuntimeError(f'Kernel checks failed: {sol["status"]} {sol.get("verification_error")}')
        audit,rows=hist.audit(frame,tab,sol,tc,model,st,settings['facility_lagging_pf'],True,True)
        if not audit['passed']:
            raise RuntimeError(f'Physical audit failed: {audit}')
        for col in ('tariff_timestamp_kst','tou_period','price_krw_per_kwh','tou_energy_rate_krw_per_kwh','flat_adders_krw_per_kwh'):
            rows[col]=raw[col]
        stats=billing.statistics(rows,blocks,all_blocks)
        demand=max(floor,stats['meter_peak_mw'])*rate*1000
        total=stats['variable_krw']+demand
        q=ev['accepted_mw']; credit=q*(k-j)*ekwh; revenue=reward*credit
        net=total-revenue; additional=total-baseline_cost
        lower=(sol['solver']['objective_constant_krw']+floor*rate*1000
               +ev['global_lower_bound_excluding_constants_krw'])
        close([demand,credit,revenue,stats['variable_krw']],
              [ev['demand_charge_krw'],ev['credited_kwh'],ev['revenue_krw'],sol['metrics']['total_cost_krw']],.005)
        close(net,lower,.02)
        if additional < -.02:
            raise RuntimeError('Service improved supposedly global unrestricted baseline')
        if name=='zero_service_control':
            close(total,baseline_cost,.02)
        if name=='voluntary_30':
            full_paid_cost=results['forced_0p5']['operating_cost_krw']-30*500
            if net>min(baseline_cost,full_paid_cost)+.02:
                raise RuntimeError('Voluntary optimum worse than known refusal/full-service candidate')
        p=rows.pcc_reconstructed_mw.to_numpy(); reduction=baseline-p
        if np.min(reduction[j:k])<q-1e-7:
            raise RuntimeError('Firm per-bin delivery failed')
        ed=rows.ess_discharge_mw.to_numpy()-raw.ess_discharge_mw.to_numpy()
        ec=raw.ess_charge_mw.to_numpy()-rows.ess_charge_mw.to_numpy()
        td=(rows.tes_discharge_mw_th.to_numpy()-raw.tes_discharge_mw_th.to_numpy())*coeff['reduction_mwe_per_mwth']
        tcharge=(raw.tes_charge_mw_th.to_numpy()-rows.tes_charge_mw_th.to_numpy())*coeff['increase_mwe_per_mwth']
        close(ed+ec+td+tcharge,reduction)
        print(f'{name}: q={q:.6f} MW, additional={additional:,.3f} KRW; AC replay',flush=True)
        ac=[]
        for idx,(scale,power,reactive) in enumerate(zip(alpha,p,rows.pcc_q_mvar)):
            ac.append(evaluator(float(scale),float(power),float(reactive)))
            if (idx+1)%500==0:
                print(f'{name}: AC {idx+1}/{len(raw)}',flush=True)
        grid=gridlib.summarize(ac,head)
        if grid['intervals']!=len(raw) or grid['violation_intervals'] or grid['unresolved_intervals']:
            raise RuntimeError(f'AC grid check failed: {grid}')
        for col in ('min_voltage_pu','max_voltage_pu','max_line_loading_percent','head_s_mva'):
            rows[col]=[a[col] for a in ac]
        close([rows.ess_soc_start.iloc[0],rows.ess_soc_end.iloc[-1],rows.tes_soc_start.iloc[0],rows.tes_soc_end.iloc[-1]],[.5]*4)
        delta_kwh=(p-baseline)*ekwh
        price_changes={str(price):float(delta_kwh[prices==price].sum()) for price in np.unique(prices)}
        close(sum(float(price)*value for price,value in price_changes.items()),stats['purchase_krw']-old['purchase_krw'],.005)
        rows['baseline_pcc_mw']=baseline
        rows['additional_reduction_mw']=reduction
        rows['additional_ess_contribution_mw']=ed+ec
        rows['additional_tes_contribution_mw_at_pcc']=td+tcharge
        rows['in_event']=(np.arange(len(rows))>=j)&(np.arange(len(rows))<k)
        rows['credited_service_mw']=np.where(rows.in_event,q,0.)
        rows['delta_purchase_krw']=delta_kwh*prices
        rows['cost_purchase_krw']=p*ekwh*prices
        rows['cost_ess_cycling_krw']=rows.ess_discharge_mw*ekwh*wear
        baseline_states={s:float(raw[f'{s}_soc_start'].iloc[j]) for s in ('ess','tes')}
        result=dict(case=name,upstream_limit_mva=head,effective_floor_mw=floor,event=event,
            accepted_mw=q,credited_kwh=credit,actual_event_reduction_kwh=float(reduction[j:k].sum()*ekwh),
            minimum_actual_reduction_mw=float(reduction[j:k].min()),maximum_actual_reduction_mw=float(reduction[j:k].max()),
            purchase_krw=stats['purchase_krw'],wear_krw=stats['wear_krw'],demand_charge_krw=demand,
            operating_cost_krw=total,baseline_total_krw=baseline_cost,
            additional_purchase_krw=stats['purchase_krw']-old['purchase_krw'],
            additional_wear_krw=stats['wear_krw']-old['wear_krw'],additional_demand_krw=demand-baseline_demand,
            additional_operating_krw=additional,break_even_krw_per_kwh=(additional/credit if credit>1e-7 else None),
            reward_rate_krw_per_kwh=reward,reward_krw=revenue,net_cost_after_reward_krw=net,
            net_gain_vs_baseline_krw=baseline_cost-net,refusal_cost_krw=baseline_cost,
            selected_branch=('participation' if q>1e-7 else 'no committed service'),
            meter_peak_mw=stats['meter_peak_mw'],billable_peak_mw=max(floor,stats['meter_peak_mw']),
            ess_additional_discharge_event_kwh=float(ed[j:k].sum()*ekwh),
            ess_avoided_charge_event_kwh=float(ec[j:k].sum()*ekwh),
            tes_additional_discharge_event_kwh_at_pcc=float(td[j:k].sum()*ekwh),
            tes_avoided_charge_event_kwh_at_pcc=float(tcharge[j:k].sum()*ekwh),
            ess_additional_event_kwh_at_pcc=float((ed+ec)[j:k].sum()*ekwh),
            tes_additional_event_kwh_at_pcc=float((td+tcharge)[j:k].sum()*ekwh),
            full_horizon_energy={s:{'charge':float(DT*rows[f'{s}_charge_{unit}'].sum()),
                                    'discharge':float(DT*rows[f'{s}_discharge_{unit}'].sum())}
                                 for s,unit in (('ess','mw'),('tes','mw_th'))},
            baseline_event_start_soc=baseline_states,
            service_event_start_soc={s:float(rows[f'{s}_soc_start'].iloc[j]) for s in ('ess','tes')},
            terminal_soc={s:float(rows[f'{s}_soc_end'].iloc[-1]) for s in ('ess','tes')},
            delta_purchased_kwh_by_price=price_changes,
            certificate=ev,combined_global_lower_bound_krw=lower,
            physical_audit=audit,grid=grid,all_passed=True)
        dst=out/name; dst.mkdir(exist_ok=False)
        rows.to_csv(dst/'schedule_and_ac_5min.csv',index=False,encoding='utf-8-sig')
        rows.iloc[j:k].to_csv(dst/'event_12_bins.csv',index=False,encoding='utf-8-sig')
        dump(dst/'summary.json',result)
        dump(dst/'solver_physical_replay.json',{key:val for key,val in sol.items() if key not in ('rows','schedule')})
        results[name]=result
        print(f'{name}: all checks passed, net gain={baseline_cost-net:,.3f} KRW',flush=True)
    check_hashes()
    scalar_keys=['case','accepted_mw','credited_kwh','purchase_krw','demand_charge_krw','wear_krw',
                 'operating_cost_krw','additional_purchase_krw','additional_demand_krw','additional_wear_krw',
                 'additional_operating_krw','break_even_krw_per_kwh','reward_rate_krw_per_kwh','reward_krw',
                 'net_gain_vs_baseline_krw','meter_peak_mw','ess_additional_event_kwh_at_pcc','tes_additional_event_kwh_at_pcc']
    pd.DataFrame([{key:r[key] for key in scalar_keys} for r in results.values()]).to_csv(out/'comparison.csv',index=False,encoding='utf-8-sig')
    dump(out/'summary.json',dict(config=cfg,event=event,baseline_total_krw=baseline_cost,
        results=results,all_passed=True,scope=cfg['scope']))
    dump(out/'output_manifest.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='output_manifest.json'})
    print(out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/HERE.name)
    run(parser.parse_args().out.resolve())
