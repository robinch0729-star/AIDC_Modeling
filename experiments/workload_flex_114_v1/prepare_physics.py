"""Regenerate scenario-specific physics for the frozen 32 MVA workload experiment.

No historic outputs are edited. S0 uses the exact, already verified frozen facility
and cap. Other workbooks are not used as a proxy for scenario-specific network Q.
"""
from __future__ import annotations
import argparse
import importlib.util
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.facility.pcc_cooling_tes import simulate, summarize
from aidc.coordination.interface.storage_pq import facility_tangent
from aidc.coordination.dso.storage_limits import calculate_storage_limits

OUT = ROOT/'outputs/workload_flex_114_v1'
CFG = read(ROOT/'experiments/cooling_pcc_limits_v1/config.json')
REF = ROOT/CFG['baseline_dir']
SOURCES = {k: ROOT/'outputs'/folder/(name+'_1s.npz') for k, folder, name in (
    ('S1','fixed_instance_profiles_v1','low'),('S2','fixed_instance_profiles_v1','high'),
    ('S3','time_weighted_profiles_v1','peak_emphasis'),('S4','time_weighted_profiles_v1','peak_attenuation'))}
BASE_CAP = ROOT/'outputs/cooling_storage_boundary_v1/caps/head_32/joint_upper_q/limits_5min.csv'


def _module(name, rel):
    spec=importlib.util.spec_from_file_location(name,ROOT/rel)
    obj=importlib.util.module_from_spec(spec); sys.modules[name]=obj; spec.loader.exec_module(obj)
    return obj


caps=_module('_workload_caps','experiments/cooling_pcc_limits_v1/run.py')
cool=_module('_workload_aggregator','experiments/cooling_operating_sensitivity_v1/run.py')


def _inputs(s, frame):
    model, st, tc = [read(REF/(k+'_config_snapshot.json')) for k in ('model','storage','tes')]
    model['it_input']=str(SOURCES[s].relative_to(ROOT).as_posix())
    ref=read(ROOT/CFG['network_reference'])
    bg=pd.read_csv(ROOT/CFG['background_profiles'])
    alpha=bg[CFG['background_scenario']+'_scale'].to_numpy(float)
    if len(frame)!=len(bg) or len(bg)!=CFG['expected_intervals']:
        raise ValueError('5-minute series length mismatch')
    np.testing.assert_allclose(frame.time_h,bg.time_h,rtol=0,atol=1e-10)
    manifest=read(SOURCES[s].parent/'summary.json')
    utc=pd.DatetimeIndex(pd.to_datetime(bg.aidc_timestamp_utc,utc=True))
    expected=pd.date_range(manifest['start_utc'],manifest['end_exclusive_utc'],freq='5min',inclusive='left')
    if not np.array_equal(utc.asi8,expected.asi8): raise ValueError('Scenario timestamps differ from background')
    bounds=caps.held_port_bounds(frame,model,st,tc,CFG['facility_lagging_pf'])
    return frame,model,st,tc,ref,bg,alpha,bounds


def load_case(scenario):
    """Match historical caplib.load_inputs, plus Path to scenario-specific limits CSV."""
    if scenario=='S0': return (*caps.load_inputs(CFG),BASE_CAP)
    folder=OUT/scenario/'physics'
    if scenario not in SOURCES or not (folder/'summary.json').is_file():
        raise ValueError(f'Unprepared scenario {scenario}')
    summary=read(folder/'summary.json')
    if sha(folder/'baseline_5min.csv')!=summary['baseline_sha256'] or sha(folder/'limits_5min.csv')!=summary['limits_sha256']:
        raise ValueError('Saved physics input checksum mismatch')
    return (*_inputs(scenario,pd.read_csv(folder/'baseline_5min.csv')),folder/'limits_5min.csv')


def prepare(s):
    folder=OUT/s/'physics'
    path=SOURCES[s]
    if (folder/'summary.json').exists():
        sm=read(folder/'summary.json')
        if sha(path)!=sm['source_sha256']: raise RuntimeError('Archived scenario input has changed')
        load_case(s); return s
    if folder.exists() and any(folder.iterdir()): raise RuntimeError(f'Incomplete existing output {folder}')
    cfg=read(REF/'model_config_snapshot.json')
    cfg['it_input']=path.relative_to(ROOT).as_posix()
    with np.load(path,allow_pickle=False) as source:
        it=np.asarray(source['it_power_mw'],dtype=float)
    if it.shape!=(1438*300,) or not np.isfinite(it).all() or np.min(it)<0: raise ValueError('Unexpected one-second IT shape')
    it10=it.reshape(-1,cfg['internal_step_s']).mean(axis=1)
    native=simulate(it10,cfg,False)
    facility=summarize(native,cfg,False)
    five=cool.five_minute(native,cfg)
    np.testing.assert_allclose(five.it_mw,it.reshape(-1,300).mean(axis=1),rtol=0,atol=1e-10)
    if not facility['feasible_within_declared_checks'] or facility['thermal_control_shortfall_mwh_th']>1e-6 or max(facility['max_abs_balances'].values())>1e-6:
        raise RuntimeError(f'Facility checks failed for {s}: {facility}')
    del native
    _,model,st,tc,ref,bg,alpha,bounds=_inputs(s,five)
    helpers,study=caps.load_helpers()
    trusted=study.make_evaluator(ref,32.)
    fast=helpers.FixedPQNetwork(trusted)
    tbl=pd.DataFrame(bounds)
    tbl['timestamp_utc'],tbl['time_h'],tbl['background_scale']=bg.aidc_timestamp_utc,five.time_h,alpha
    tbl['background_p_mw']=alpha*ref['fixed']['nominal_background_p_mw']
    tbl['baseline_q_mvar']=five.pcc_mw*facility_tangent(CFG['facility_lagging_pf'])
    vals=[]; mesh_count=0; evals=0
    print(f'{s}: facility verified; computing scenario caps',flush=True)
    for start in range(0,len(five),64):
        sl=slice(start,start+64)
        rows=calculate_storage_limits(fast,alpha[sl],bg.aidc_timestamp_utc.iloc[sl],bounds[sl],
            search=CFG['search'],step_s=CFG['step_s'],numerical_margin_mw=CFG['numerical_margin_mw'],
            q_fractions=CFG['q_fractions'])['rows']
        for r in rows:
            if not r['pq_mesh_passed']: raise RuntimeError('P/Q mesh failed')
            mesh_count+=len(r['pq_mesh']); evals+=r['unique_ac_evaluations']
            vals.append((r['pcc_upper_mw'],r['raw_upper_q_boundary_mw'],r['first_infeasible_mw'],';'.join(r['limiting_constraints'])))
        if start%320==0: print(f'{s} cap {min(start+64,len(five))}/{len(five)}',flush=True)
    for i,name in enumerate(('pcc_upper_mw','raw_upper_q_boundary_mw','first_infeasible_mw','limiting_constraints')):
        tbl[name]=[v[i] for v in vals]
    tbl['baseline_headroom_mw']=tbl.pcc_upper_mw-five.pcc_mw
    shortage=tbl.p_min_mw-tbl.pcc_upper_mw
    sample=sorted(set(range(0,len(tbl),120))|{len(tbl)-1,int(shortage.idxmax()),int(tbl.pcc_upper_mw.idxmin()),int(tbl.pcc_upper_mw.idxmax())})
    checks=[]
    for i in sample:
        r=tbl.iloc[i]
        for label,p,expected in [('cap',r.pcc_upper_mw,True),('next_infeasible',r.first_infeasible_mw,False)]:
            result,ac=helpers.compare_points(fast,trusted,float(alpha[i]),float(p),float(r.q_max_mvar))
            if not result['passed'] or not ac['converged'] or ac.get('failure') or bool(ac['feasible'])!=expected:
                raise RuntimeError(f'{s} independent AC boundary disagreement at {i} {label}: {result} {ac}')
            checks.append(dict(interval=i,point=label,passed=True))
    folder.mkdir(parents=True,exist_ok=True)
    five.to_csv(folder/'baseline_5min.csv',index=False,encoding='utf-8-sig')
    tbl.to_csv(folder/'limits_5min.csv',index=False,encoding='utf-8-sig')
    paths=[path,path.parent/'summary.json',*(REF/(x+'_config_snapshot.json') for x in ('model','storage','tes')),
           ROOT/CFG['network_reference'],ROOT/CFG['background_profiles'],ROOT/'experiments/cooling_pcc_limits_v1/config.json']
    sm=dict(scenario=s,source=path.relative_to(ROOT).as_posix(),source_sha256=sha(path),upstream_mva=32.,
        input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        baseline_sha256=sha(folder/'baseline_5min.csv'),limits_sha256=sha(folder/'limits_5min.csv'),
        facility=facility, fast_ac_evaluations=evals,pq_mesh_check_count=mesh_count,independent_sampled_boundary_checks=checks,
        cap_min_mw=float(tbl.pcc_upper_mw.min()),cap_max_mw=float(tbl.pcc_upper_mw.max()),
        physically_unreachable_cap_intervals=int((shortage>1e-7).sum()),max_instantaneous_scalar_cap_shortfall_mw=float(max(0,shortage.max())),
        note='Instantaneous shortfall is against the frozen conservative scalar PCC cap, not proof of physical AC infeasibility.')
    dump(folder/'summary.json',sm)
    print(f'{s}: physics READY, max instantaneous cap shortfall {float(shortage.max()):.4f} MW',flush=True)
    return s


def audit_extreme(s):
    """Check simultaneous maximum discharge without SOC, also at actual (lower) Q.

    The upper-Q outer cap is conservative. Test whether giving credit for the
    lower Q at this physical point removes the instantaneous import overload.
    This is an AC check at a point, not a proof about general nonlinear OPF.
    """
    folder=OUT/s/'physics'
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'port_extreme_checks.json'
    frame,model,st,tc,ref,bg,alpha,bounds,capfile=load_case(s)
    if dest.exists():
        if read(dest)['cap_sha256']!=sha(capfile): raise ValueError('Stale existing audit')
        return s
    tbl=pd.read_csv(capfile)
    helpers,study=caps.load_helpers(); trusted=study.make_evaluator(ref,32.); fast=helpers.FixedPQNetwork(trusted)
    points=[fast(float(a),float(r['p_min_mw']),float(r['q_min_mvar'])) for a,r in zip(alpha,bounds)]
    if any(not r.get('converged') or r.get('failure') for r in points): raise RuntimeError('AC extreme not resolved')
    head=np.array([r['head_s_mva'] for r in points])
    bad=[i for i,r in enumerate(points) if not r['feasible']]
    short=tbl.p_min_mw-tbl.pcc_upper_mw
    idx=sorted(set(bad)|set(np.flatnonzero(short>1e-7))|{int(head.argmax())})
    trusted_records=[]
    for i in idx:
        b=bounds[i]; qa,ac=helpers.compare_points(fast,trusted,alpha[i],b['p_min_mw'],b['q_min_mvar'])
        if not qa['passed']: raise RuntimeError(f'AC disagreement at {i}')
        trusted_records.append(dict(i=int(i),utc=bg.aidc_timestamp_utc.iloc[i],min_p_mw=b['p_min_mw'],
                                  min_q_mvar=b['q_min_mvar'],actual_head_mva=ac['head_s_mva'],feasible=ac['feasible']))
    # Baseline uses original seed-indexed trace; variants store a single one-second realization.
    if s=='S0':
        source=ROOT/model['it_input']
        with np.load(source,allow_pickle=False) as z: it=z['it_power_mw'][model['it_seed_index']]
    else:
        with np.load(SOURCES[s],allow_pickle=False) as z: it=z['it_power_mw']
    native=simulate(np.asarray(it,dtype=float).reshape(-1,model['internal_step_s']).mean(axis=1),model,False)
    fan_frac=float(native.coil_mw_th.max()/model['plant']['design_cooling_mw_th'])
    dump(dest,dict(scenario=s, cap_sha256=sha(capfile), n_intervals=len(tbl),n_scalar_gap=int((short>1e-7).sum()),
                   n_actual_ac_infeasible_at_instant_min_PQ=len(bad), n_actual_head_exceed_at_instant_min_PQ=int((head>32.+1e-7).sum()),
                   max_actual_head_at_instant_min_PQ_mva=float(head.max()),max_fan_flow_fraction_10s=fan_frac,
                   fan_within_reference_flow=fan_frac<=1.+1e-8,independent_pandapower_checks=trusted_records))
    print(f'{s}: minimum-P/Q port ({len(bad)} AC violations, max {head.max():.4f} MVA), max fan fraction {fan_frac:.4f}',flush=True)
    return s


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('cases',nargs='*',default=list(SOURCES)); ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--audit-extreme',action='store_true',help='Additional AC check at true P/Q of full available joint discharge')
    args=ap.parse_args()
    worker=audit_extreme if args.audit_extreme else prepare
    if args.jobs==1:
        for scenario in args.cases: worker(scenario)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool: list(pool.map(worker,args.cases))
