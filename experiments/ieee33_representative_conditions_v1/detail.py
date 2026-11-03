"""Compute complete PCC caps and AC-validate unchanged storage scheduling."""
from __future__ import annotations
import argparse
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from aidc.common.io import read,dump,sha
from aidc.common.paths import PROJECT_ROOT as ROOT,dataset_root
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.interface.storage_pq import pcc_from_ports


def cap_excess(p,caps,dt=1/12):
    excess=np.maximum(np.asarray(p)-np.asarray(caps),0.)
    flag=excess>1e-7
    starts=np.where(flag & ~np.r_[False,flag[:-1]])[0]
    ends=np.where(flag & ~np.r_[flag[1:],False])[0]+1
    return dict(intervals=int(flag.sum()),duration_h=float(flag.sum()*dt),
        maximum_mw=float(excess.max()),energy_mwh=float(excess.sum()*dt),
        longest_window_h=float(max((b-a for a,b in zip(starts,ends)),default=0)*dt),
        windows=[dict(start_interval=int(a),end_interval_exclusive=int(b),duration_h=float((b-a)*dt)) for a,b in zip(starts,ends)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--head-mva',type=float,required=True)
    parser.add_argument('--background-multiplier',type=float,default=1.)
    args=parser.parse_args()
    config=read(ROOT/'configs/ieee33_representative_conditions_v1.json')
    if args.head_mva not in config['head_limits_mva'] or args.background_multiplier not in config['background_multipliers']:
        raise ValueError('Condition not in predeclared screen')
    if args.head_mva != 40. and args.background_multiplier != 1.:
        raise ValueError('One-factor cases only')
    parent=ROOT/config['outputs']
    if not read(parent/'screen_summary.json')['passed']: raise RuntimeError('Screen not complete')
    helper=load_experiment_module('run_ieee33_representative_conditions_v1')
    cfg,integration,ref,storage,candidate,legacy,base,bg,bounds=helper.load_case(config)
    name=f'head_{args.head_mva:g}_bg_{args.background_multiplier:.2f}'
    out=parent/name
    if out.exists(): raise FileExistsError(out)
    out.mkdir()
    condition=dict(head_limit_mva=args.head_mva,background_multiplier=args.background_multiplier,
        only_changes_from_reference=['head supply constraint' if args.head_mva!=40 else 'background P and Q scale'],
        scope='Sensitivity case, not replacement reference or measured equipment rating.')
    dump(out/'condition.json',condition)
    dump(out/'run_status.json',dict(stage='limits',complete=False))
    alpha=bg[cfg['background_scenario']+'_scale'].to_numpy()*args.background_multiplier
    p0=np.array([b['no_storage_pcc_mw'] for b in bounds])
    ev=helper.make_evaluator(ref,args.head_mva)
    started=time.perf_counter()
    def progress(done,total,row):
        print(f'{name}: limits {done}/{total}, cap {row["pcc_upper_mw"]:.4f} MW, elapsed {time.perf_counter()-started:.1f}s',flush=True)
        dump(out/'run_status.json',dict(stage='limits',completed_intervals=done,total_intervals=total,complete=False))
    bundle=calculate_storage_limits(ev,alpha,bg.aidc_timestamp_utc.tolist(),bounds,
        search=cfg['search'],step_s=cfg['step_s'],numerical_margin_mw=cfg['numerical_margin_mw'],
        q_fractions=cfg['q_fractions'],progress=progress)
    dump(out/'boundary_audit.json',bundle)
    caps=np.array([r['pcc_upper_mw'] for r in bundle['rows']])
    frame=pd.DataFrame(bounds)
    frame['time_h']=bg.time_h
    frame['timestamp_utc']=bg.aidc_timestamp_utc
    frame['background_scale']=alpha
    frame['pcc_upper_mw']=caps
    frame['limiting_constraints']=[';'.join(r['limiting_constraints']) for r in bundle['rows']]
    frame.to_csv(out/'limits_5min.csv',index=False,encoding='utf-8-sig')
    dump(out/'dispatch_job.json',dict(base_rows=base,pcc_upper_mw=caps.tolist(),tes_config=candidate['tes'],
        legacy_config=legacy,storage_config=storage))
    dump(out/'run_status.json',dict(stage='dispatch',complete=False))
    subprocess.run([str(dataset_root('nlr')/'.venv/Scripts/python.exe'),'-B',
        str(ROOT/'experiments/ieee33_representative_conditions_v1/dispatch.py'),
        '--job',str(out/'dispatch_job.json')],cwd=ROOT,check=True)
    strategies={}; cross=[]
    for strategy in ('joint','ess_only','tes_only'):
        sol=read(out/f'dispatch_{strategy}.json')
        entry=dict(solver_status=sol['status'],solver=sol['solver'],feasible=sol['feasible'],metrics=sol['metrics'])
        if sol['feasible']:
            s=sol['schedule']
            facility=np.array([r['thermal_pcc_mw'] for r in sol['rows']])
            p,q=pcc_from_ports(facility,np.array(s['ess_charge_mw']),np.array(s['ess_discharge_mw']),cfg['facility_lagging_pf'])
            np.testing.assert_allclose(p,s['pcc_mw'],atol=1e-8,rtol=0)
            if strategy=='joint':
                audit,*_=integration.independent_schedule_audit(base,caps,sol,candidate['tes'],legacy,storage,bounds,cfg['facility_lagging_pf'])
                if not audit['passed']: raise RuntimeError(audit)
                entry['independent_audit']=audit
            ac=[]
            for k,(a,pk,qk) in enumerate(zip(alpha,p,q)):
                ac.append(dict(interval=k,**ev(float(a),float(pk),float(qk))))
                if k%360==0: print(f'{name}: {strategy} actual AC {k+1}/{len(p)}',flush=True)
            dump(out/f'{strategy}_actual_ac.json',ac)
            entry['grid']=helper.summarize(ac,args.head_mva)
            trace=pd.DataFrame(sol['rows'])
            trace['timestamp_utc']=bg.aidc_timestamp_utc
            trace['pcc_q_mvar']=q
            for key in ('min_voltage_pu','max_line_loading_percent','head_s_mva'):
                trace[key]=[r[key] for r in ac]
            trace.to_csv(out/f'{strategy}_schedule_ac_5min.csv',index=False,encoding='utf-8-sig')
            if not all(sol['checks'].values()) or entry['grid']['violation_intervals'] or entry['grid']['unresolved_intervals']:
                raise RuntimeError(f'{strategy} failed physical validation')
            if strategy=='joint':
                cross=integration.solver_crosschecks(ev,bundle,alpha,p0,p,q,cfg['crosscheck_every_intervals'])
                dump(out/'solver_crosschecks.json',cross)
        strategies[strategy]=entry
    protected=read(parent/'protected_files_before.json')
    checks=dict(protected_unchanged=all(sha(ROOT/p)==h for p,h in protected.items()),
        pq_mesh_passed=all(r['pq_mesh_passed'] for r in bundle['rows']),
        nr_crosschecks=all(r['passed'] for r in cross),
        all_solver_outcomes_resolved=all(r['solver_status'] in ('optimal','feasible_time_limit','infeasible') for r in strategies.values()))
    result=dict(condition=condition,intervals=len(caps),duration_h=len(caps)/12,
        caps=dict(min_mw=float(caps.min()),max_mw=float(caps.max()),mean_mw=float(caps.mean()),
            constraints=sorted({c for r in bundle['rows'] for c in r['limiting_constraints']})),
        no_storage_cap_excess=cap_excess(p0,caps),
        instantaneous_lower_corner_cap_excess=cap_excess(np.array([b['p_min_mw'] for b in bounds]),caps),
        strategies=strategies,checks=checks,passed=all(checks.values()),runtime_s=time.perf_counter()-started,
        limitation='Caps are conservative upper-facility-Q scalar slices audited by finite P/Q mesh, not proven continuous envelopes. MILP infeasibility is conditional on those caps, not proof of full coupled AC-dispatch infeasibility. Every feasible schedule is replayed at actual P/Q. No forecast errors, tariff, DFL or control dynamics.')
    dump(out/'summary.json',result)
    dump(out/'manifest.json',dict(executable=sys.executable,
        versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandapower')},
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'experiments/ieee33_representative_conditions_v1/dispatch.py',ROOT/'experiments/ieee33_representative_conditions_v1/study.py',ROOT/'configs/ieee33_representative_conditions_v1.json']},
        result_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ('manifest.json','run_status.json')}))
    dump(out/'run_status.json',dict(stage='complete',complete=result['passed']))
    print(result,flush=True)
    if not result['passed']: raise RuntimeError('Detailed audit failed')


if __name__=='__main__': main()
