"""Recompute fixed-facility/Q=0 ESS caps, dispatch, and replay actual P/Q."""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT, dataset_root
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.interface.storage_pq import instantaneous_bounds, pcc_from_ports
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.grid.pcc_capacity import ACOperatingPoint
from aidc.grid import time_varying as tv


def load_inputs(cfg):
    ref = read(ROOT/cfg['network_reference'])
    storage = read(ROOT/cfg['storage_config'])
    candidate = read(ROOT/storage['candidate_config'])
    legacy = read(ROOT/candidate['legacy_config'])
    columns = read(ROOT/candidate['baseline_columns'])
    with np.load(ROOT/candidate['baseline_profiles']) as data:
        raw = data['no_tes'].copy()
    if cfg['step_s'] != storage['step_s'] or cfg['step_s'] % legacy['internal_step_s']:
        raise ValueError('Mismatched time steps')
    block = cfg['step_s']//legacy['internal_step_s']
    if len(raw) % block:
        raise ValueError('Incomplete baseline bin')
    base = raw.reshape(-1,block,len(columns)).mean(axis=1)
    fields = ('it_mw','fan_mw','water_pump_mw','chiller_mw_th')
    rows = [{key:float(row[columns.index(key)]) for key in fields} for row in base]
    background = pd.read_csv(ROOT/cfg['background_profiles'])
    if not len(rows) == len(background) == cfg['expected_intervals']:
        raise ValueError('Time-series length mismatch')
    np.testing.assert_allclose(background.time_h,np.arange(len(rows))*cfg['step_s']/3600,atol=1e-10)
    if cfg['facility_lagging_pf'] != ref['fixed']['facility_lagging_pf'] or cfg['ess_reactive_power_mvar'] != 0:
        raise ValueError('Reactive policy differs from authorized scope')
    return ref,storage,candidate,legacy,rows,background


def protected_files(cfg, storage, candidate):
    paths = set()
    for folder in ('ieee33_pcc_limits_v1','ieee33_time_varying_background_v1',
                   'ess_tes_pcc_scheduling_v3_eta90'):
        paths.update(p for p in (ROOT/'outputs'/folder).rglob('*') if p.is_file())
    for name in (cfg['network_reference'],cfg['storage_config'],storage['candidate_config'],
                 candidate['legacy_config'],candidate['baseline_columns'],candidate['baseline_profiles'],
                 'src/aidc/coordination/aidc/ess_tes_scheduler.py',
                 'src/aidc/facility/tes_flexibility.py','src/aidc/facility/tes_operating.py',
                 'src/aidc/grid/pcc_capacity.py','src/aidc/grid/time_varying.py',
                 'src/aidc/grid/reinforcement.py','src/aidc/grid/native.py'):
        paths.add(ROOT/name)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def independent_schedule_audit(rows, caps, solution, tc, legacy, cfg, bounds, pf):
    """Reconstruct physical power/state equations without trusting solver flags."""
    s, ec = solution['schedule'], cfg['ess']
    dt = cfg['step_s']/3600
    qc,qd,pc,pd_ = [np.array(s[key],dtype=float) for key in
                   ('tes_charge_mw_th','tes_discharge_mw_th','ess_charge_mw','ess_discharge_mw')]
    e,p = legacy['electrical'],legacy['plant']
    pumps = tc['pump_mw_per_mw_th']*(qc+qd)
    heat = np.array([r['chiller_mw_th'] for r in rows])+pumps+qc-qd
    chiller = heat/cfg['cop']
    condenser = p['condenser_pump_mw_per_mw_heat']*(heat+chiller)
    tower = p['tower_fan_mw_per_mw_heat']*(heat+chiller+condenser)
    cooling = np.array([r['fan_mw']+r['water_pump_mw'] for r in rows])+pumps+chiller+condenser+tower
    facility = (np.array([r['it_mw'] for r in rows])/e['ups_efficiency']+e['auxiliary_mw']+cooling)/e['transformer_efficiency']
    pcc = facility+pc-pd_
    q = facility*np.sqrt(1-pf**2)/pf
    if ec['hourly_retention_fraction'] != 1 or tc['hourly_retention_fraction'] != 1:
        raise ValueError('This independent replay is scoped to the frozen retention=1 configuration')
    ee = np.r_[cfg['initial_soc']*ec['energy_capacity_mwh'],
        cfg['initial_soc']*ec['energy_capacity_mwh']+np.cumsum(dt*(ec['charge_efficiency']*pc-pd_/ec['discharge_efficiency']))]
    loss = tc['capacity_loss_fraction_per_hour']*tc['energy_capacity_mwh_th']
    te = np.r_[cfg['initial_soc']*tc['energy_capacity_mwh_th'],
        cfg['initial_soc']*tc['energy_capacity_mwh_th']+np.cumsum(dt*(tc['charge_efficiency']*qc-qd/tc['discharge_efficiency']-loss))]
    tol=1e-7
    error = dict(pcc_reconstruction_mw=float(np.max(np.abs(pcc-s['pcc_mw']))),
        ess_state_reconstruction_mwh=float(np.max(np.abs(ee-s['ess_energy_mwh']))),
        tes_state_reconstruction_mwh_th=float(np.max(np.abs(te-s['tes_energy_mwh_th']))),
        cap_violation_mw=float(np.maximum(pcc-caps,0).max()),
        ess_terminal_error_mwh=float(abs(ee[-1]-ee[0])),
        tes_terminal_error_mwh_th=float(abs(te[-1]-te[0])))
    checks = {key:value <= tol for key,value in error.items()}
    checks.update(ports_nonnegative=bool(min(x.min() for x in (qc,qd,pc,pd_)) >= -tol),
        exclusive_ports=bool(np.max(pc*pd_)<=1e-10 and np.max(qc*qd)<=1e-10),
        ess_power_bounds=bool(pc.max()<=ec['charge_limit_mw']+tol and pd_.max()<=ec['discharge_limit_mw']+tol),
        tes_power_bounds=bool(qc.max()<=tc['charge_limit_mw_th']+tol and qd.max()<=tc['discharge_limit_mw_th']+tol),
        ess_soc=bool(ee.min()>=ec['min_soc']*ec['energy_capacity_mwh']-tol and ee.max()<=ec['max_soc']*ec['energy_capacity_mwh']+tol),
        tes_soc=bool(te.min()>=tc['min_soc']*tc['energy_capacity_mwh_th']-tol and te.max()<=tc['max_soc']*tc['energy_capacity_mwh_th']+tol),
        chiller_capacity=bool(heat.min()>=-tol and heat.max()<=p['chiller_capacity_mw_th']+tol),
        q_inside_envelope=bool(np.all(q>=np.array([b['q_min_mvar'] for b in bounds])-tol) and
                              np.all(q<=np.array([b['q_max_mvar'] for b in bounds])+tol)))
    return dict(passed=all(checks.values()),checks=checks,errors=error,tolerance=tol),pcc,q,facility


def solver_crosschecks(evaluator, bundle, alpha, p0, actual_p, actual_q, every):
    caps=np.array([r['pcc_upper_mw'] for r in bundle['rows']])
    indices=sorted(set(range(0,len(caps),every))|{len(caps)-1,int(np.argmax(alpha)),
        int(np.argmax(p0)),int(np.argmin(caps)),int(np.argmax(caps)),int(np.argmin(caps-actual_p))})
    results=[]
    for k in indices:
        r=bundle['rows'][k]
        points=[('actual_dispatch',actual_p[k],actual_q[k]),
                ('cap_qmin',caps[k],r['q_min_mvar']),('cap_qmax',caps[k],r['q_max_mvar']),
                ('above_raw_boundary',r['first_infeasible_mw'],r['q_max_mvar'])]
        for label,p,q in points:
            a=evaluator(float(alpha[k]),float(p),float(q))
            voltage=evaluator.net.res_bus.vm_pu.to_numpy().copy()
            b=tv.previous.core.solve(evaluator.net,head_limit_mva=evaluator.head_limit_mva,bus_label=2)
            ok=a.get('converged') and b.get('converged') and not a.get('failure') and not b.get('failure')
            delta=float(np.max(np.abs(voltage-evaluator.net.res_bus.vm_pu.to_numpy()))) if ok else None
            results.append(dict(interval=k,point=label,p_mw=float(p),q_mvar=float(q),
                max_voltage_difference_pu=delta,bfsw_feasible=a['feasible'],nr_feasible=b['feasible'],
                passed=bool(ok and delta<1e-6 and a['feasible']==b['feasible'])))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/ieee33_storage_coordination_v1.json')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    cfg=read(args.config)
    out=(args.output_dir or ROOT/cfg['outputs']).resolve()
    if not out.is_relative_to((ROOT/'outputs').resolve()) or out==(ROOT/'outputs').resolve():
        raise ValueError('Use a new study directory under outputs')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refuse to overwrite: {out}')
    ref,storage,candidate,legacy,base,background=load_inputs(cfg)
    protected=protected_files(cfg,storage,candidate)
    alpha=background[cfg['background_scenario']+'_scale'].to_numpy()
    assert abs(alpha.max()*3.715-3.715)<1e-10
    bounds=instantaneous_bounds(base,candidate['tes'],legacy,storage['ess'],storage['cop'],cfg['facility_lagging_pf'])
    p0=np.array([b['no_storage_pcc_mw'] for b in bounds])
    old_data,_=tv.previous.inputs()
    np.testing.assert_allclose(p0,old_data['no_storage_pcc_mw'],rtol=0,atol=1e-10)
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'config_snapshot.json',cfg)
    dump(out/'network_snapshot.json',ref)
    dump(out/'protected_files_before.json',protected)
    dump(out/'input_model_snapshot.json',dict(storage=storage,tes=candidate['tes'],legacy=legacy,base_rows=base))
    dump(out/'run_status.json',dict(stage='limits',complete=False))
    started=time.perf_counter()
    net=tv.build_network(ref,cfg['network_role'])
    bg=net.load.index.copy()
    idx=tv.previous.core.add_aidc(net,ref['fixed']['connection_bus_1based'],0,cfg['facility_lagging_pf'])
    evaluator=ACOperatingPoint(net,bg,idx,ref['fixed']['head_limit_mva'])
    def progress(done,total,r):
        print(f'AC limits {done}/{total}: cap={r["pcc_upper_mw"]:.4f} MW, Q=[{r["q_min_mvar"]:.3f},{r["q_max_mvar"]:.3f}], elapsed={time.perf_counter()-started:.1f}s',flush=True)
        dump(out/'run_status.json',dict(stage='limits',complete=False,completed_intervals=done,total_intervals=total))
    bundle=calculate_storage_limits(evaluator,alpha,background.aidc_timestamp_utc.tolist(),bounds,
        search=cfg['search'],step_s=cfg['step_s'],numerical_margin_mw=cfg['numerical_margin_mw'],
        q_fractions=cfg['q_fractions'],progress=progress)
    dump(out/'boundary_audit.json',bundle)
    caps=np.array([r['pcc_upper_mw'] for r in bundle['rows']])
    previous=pd.read_csv(ROOT/cfg['historical_limits'])
    oldcaps=previous.pcc_upper_mw.to_numpy()
    if len(previous)!=len(caps): raise ValueError('Historical cap length mismatch')
    frame=pd.DataFrame(bounds)
    frame['timestamp_utc']=background.aidc_timestamp_utc
    frame['time_h']=background.time_h
    frame['background_scale']=alpha
    frame['pcc_upper_mw']=caps
    frame['old_fixed_pf_upper_mw']=oldcaps
    frame['limiting_constraints']=[';'.join(r['limiting_constraints']) for r in bundle['rows']]
    frame.to_csv(out/'limits_5min.csv',index=False,encoding='utf-8-sig')
    job=dict(base_rows=base,pcc_upper_mw=caps.tolist(),tes_config=candidate['tes'],legacy_config=legacy,storage_config=storage)
    dump(out/'dispatch_job.json',job)
    dump(out/'run_status.json',dict(stage='dispatch',complete=False))
    python=dataset_root('nlr')/'.venv/Scripts/python.exe'
    if not python.is_file(): raise FileNotFoundError(python)
    subprocess.run([str(python),'-B',str(ROOT/'scripts/dispatch_ieee33_storage_coordination_v1.py'),
                    '--job',str(out/'dispatch_job.json')],cwd=ROOT,check=True)
    solution=read(out/'dispatch_solution.json')
    audit,actual_p,actual_q,facility_p=independent_schedule_audit(base,caps,solution,candidate['tes'],legacy,storage,bounds,cfg['facility_lagging_pf'])
    if not audit['passed']: raise RuntimeError(f'Independent dispatch audit failed: {audit}')
    imported_p,imported_q=pcc_from_ports(facility_p,np.array(solution['schedule']['ess_charge_mw']),
        np.array(solution['schedule']['ess_discharge_mw']),cfg['facility_lagging_pf'])
    np.testing.assert_allclose(imported_p,actual_p,atol=1e-10,rtol=0)
    np.testing.assert_allclose(imported_q,actual_q,atol=1e-10,rtol=0)
    dump(out/'run_status.json',dict(stage='actual_dispatch_ac_validation',complete=False))
    ac=[]
    for k,(a,p,q) in enumerate(zip(alpha,actual_p,actual_q)):
        ac.append(dict(interval=k,**evaluator(float(a),float(p),float(q))))
        if k%240==0: print(f'Actual dispatch AC {k+1}/{len(caps)}',flush=True)
    dump(out/'actual_dispatch_ac.json',ac)
    summary_helper=load_experiment_module('run_ieee33_pcc_limits_v1').operating_summary
    grid=summary_helper(ac,cfg['step_s'])
    cross=solver_crosschecks(evaluator,bundle,alpha,p0,actual_p,actual_q,cfg['crosscheck_every_intervals'])
    dump(out/'solver_crosschecks.json',cross)
    trace=pd.DataFrame(solution['rows'])
    trace['timestamp_utc']=background.aidc_timestamp_utc
    trace['facility_p_mw']=facility_p
    trace['pcc_q_mvar']=actual_q
    trace['ess_q_mvar']=0.
    trace['min_voltage_pu']=[r['min_voltage_pu'] for r in ac]
    trace['max_line_loading_percent']=[r['max_line_loading_percent'] for r in ac]
    trace['head_s_mva']=[r['head_s_mva'] for r in ac]
    trace.to_csv(out/'schedule_and_ac_5min.csv',index=False,encoding='utf-8-sig')
    unchanged=all((ROOT/p).is_file() and sha(ROOT/p)==h for p,h in protected.items())
    checks=dict(independent_schedule=audit['passed'],scheduler_checks=all(solution['checks'].values()),
        all_pq_mesh_samples_passed=all(r['pq_mesh_passed'] for r in bundle['rows']),
        actual_schedule_ac_feasible=grid['feasible_intervals']==len(caps) and grid['unresolved_intervals']==0,
        independent_nr_crosschecks=all(r['passed'] for r in cross),protected_inputs_unchanged=unchanged,
        grid_energy_balance=grid['max_p_balance_error_mw']<1e-6 and grid['max_q_balance_error_mvar']<1e-6)
    verification=dict(passed=all(checks.values()),checks=checks,independent_dispatch=audit,
        protected_file_count=len(protected),nr_crosscheck_points=len(cross),
        continuous_pq_envelope_proven=False)
    dump(out/'verification.json',verification)
    baseline_ac=read(ROOT/'outputs/ieee33_pcc_limits_v1/reference_no_storage.json')
    metrics=solution['metrics']
    summary=dict(version=cfg['version'],network_role=cfg['network_role'],intervals=len(caps),
        duration_h=len(caps)*cfg['step_s']/3600,solver_status=solution['status'],solver=solution['solver'],
        verified=verification['passed'],limits=dict(min_mw=float(caps.min()),mean_mw=float(caps.mean()),
            max_mw=float(caps.max()),old_min_mw=float(oldcaps.min()),old_max_mw=float(oldcaps.max()),
            minimum_same_time_headroom_before_mw=float(np.min(caps-p0)),
            minimum_same_time_headroom_after_mw=float(np.min(caps-actual_p)),
            max_new_minus_old_mw=float(np.max(caps-oldcaps)),
            all_constraints=sorted({c for r in bundle['rows'] for c in r['limiting_constraints']})),
        operation=metrics,grid=grid,no_storage_grid=summary_helper(baseline_ac,cfg['step_s']),
        maximum_ess_q_mvar=0.,actual_q_min_mvar=float(actual_q.min()),actual_q_max_mvar=float(actual_q.max()),
        bound_q_min_mvar=float(min(b['q_min_mvar'] for b in bounds)),bound_q_max_mvar=float(max(b['q_max_mvar'] for b in bounds)),
        pq_mesh_points=sum(len(r['pq_mesh']) for r in bundle['rows']),
        ac_limit_evaluations=sum(r['unique_ac_evaluations'] for r in bundle['rows']),
        runtime_s=time.perf_counter()-started,scope=cfg['scope'])
    dump(out/'summary.json',summary)
    source_paths=[args.config,Path(__file__),ROOT/'experiments/ieee33_storage_coordination_v1/dispatch.py',
        ROOT/'src/aidc/coordination/interface/storage_pq.py',ROOT/'src/aidc/coordination/dso/storage_limits.py',
        ROOT/'experiments/registry.json']
    dump(out/'manifest.json',dict(grid_executable=sys.executable,
        grid_versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandapower')},
        dispatch_environment=solution['integration'],sources={str(p):sha(p) for p in source_paths},
        result_files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ('run_status.json','manifest.json')}))
    dump(out/'run_status.json',dict(stage='complete' if verification['passed'] else 'validation_failed',complete=verification['passed']))
    print(f'Complete: {summary}',flush=True)
    if not verification['passed']: raise RuntimeError('Integration verification failed; do not report success')


if __name__=='__main__':
    main()
