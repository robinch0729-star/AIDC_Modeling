"""Recompute full AC-derived import caps for the 33 MVA experiment.

No thermal, IT, tariff or grid parameter other than the upstream supply limit
is changed. Keep all 32 MVA files and physically verify the new upper boundary.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.dso.storage_limits import calculate_storage_limits

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/HERE.name
HEAD=33.
SCENARIOS=('S0','S1','S2','S3','S4')

spec=importlib.util.spec_from_file_location('_prior_workload_physics33',
    ROOT/'experiments/workload_flex_114_v1/prepare_physics.py')
old=importlib.util.module_from_spec(spec); sys.modules[spec.name]=old; spec.loader.exec_module(old)


def original(s):
    if s not in SCENARIOS: raise ValueError(f'Unknown profile: {s}')
    *case,prior_cap=old.load_case(s)
    path=((old.REF if s=='S0' else old.OUT/s/'physics')/'baseline_5min.csv')
    return case,path,prior_cap


def load_case(s):
    """Return the same eight physical inputs plus the verified new cap file."""
    folder=OUT/s/'physics'; src,path,_=original(s)
    r=read(folder/'summary.json'); cap=folder/'limits_5min.csv'
    if r['upstream_mva']!=HEAD or r['scenario']!=s or r['limits_sha256']!=sha(cap):
        raise ValueError('Saved scenario/33 MVA cap provenance mismatch')
    if not (r['baseline_sha256']==sha(path)==sha(folder/'baseline_5min.csv')):
        raise ValueError('Stored facility input differs from 32 MVA experiment')
    return (*src,cap)


def prepare(s):
    folder=OUT/s/'physics'; dest=folder/'summary.json'
    if dest.exists(): load_case(s); return s
    old_case,baseline_path,old_cap=original(s)
    frame,model,st,tc,ref,bg,alpha,bounds=old_case
    cfg=old.CFG; helpers,study=old.caps.load_helpers()
    trusted=study.make_evaluator(ref,HEAD); fast=helpers.FixedPQNetwork(trusted)
    assert fast.head_limit_mva==trusted.head_limit_mva==HEAD
    orig=pd.read_csv(old_cap); tbl=pd.DataFrame(bounds)
    assert len(orig)==len(frame)==len(tbl)==len(bg)==1438
    np.testing.assert_array_equal(orig.interval, np.arange(len(tbl)))
    for col in tbl:
        np.testing.assert_allclose(tbl[col], orig[col], atol=1e-8,rtol=0)
    for col in ('timestamp_utc','time_h','background_scale','background_p_mw','baseline_q_mvar'):
        tbl[col]=orig[col]
    np.testing.assert_allclose(tbl.background_scale,alpha,rtol=0,atol=1e-10)
    np.testing.assert_allclose(tbl.time_h,frame.time_h,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(tbl.timestamp_utc,bg.aidc_timestamp_utc)
    vals=[]; mesh_count=evals=0; head_cap=[]; no_store=[]; full_relief=[]
    print(f'{s} starting {HEAD:g} MVA upper-Q search',flush=True)
    for start in range(0,len(tbl),64):
        sl=slice(start,start+64)
        rows=calculate_storage_limits(fast,alpha[sl],bg.aidc_timestamp_utc.iloc[sl],bounds[sl],
            search=cfg['search'],step_s=cfg['step_s'],numerical_margin_mw=cfg['numerical_margin_mw'],
            q_fractions=cfg['q_fractions'])['rows']
        for j,r in enumerate(rows,start):
            if not r['pq_mesh_passed']: raise RuntimeError('P/Q mesh failed')
            mesh_count+=len(r['pq_mesh']); evals+=r['unique_ac_evaluations']
            vals.append((r['pcc_upper_mw'],r['raw_upper_q_boundary_mw'],r['first_infeasible_mw'],';'.join(r['limiting_constraints'])))
            b=bounds[j]
            cap_points=[a for a in r['pq_mesh'] if abs(a['q_mvar']-b['q_max_mvar'])<1e-10 and abs(a['p_mw']-r['pcc_upper_mw'])<1e-10]
            if len(cap_points)!=1: raise AssertionError('33 MVA P/Q boundary not audited')
            head_cap.append(cap_points[0]['head_s_mva'])
            no_store.append(fast(alpha[j],b['no_storage_pcc_mw'],tbl.baseline_q_mvar.iat[j]))
            full_relief.append(fast(alpha[j],b['p_min_mw'],b['q_min_mvar']))
        if start%640==0: print(f'{s}: {min(start+64,len(tbl))}/{len(tbl)}',flush=True)
    for i,c in enumerate(('pcc_upper_mw','raw_upper_q_boundary_mw','first_infeasible_mw','limiting_constraints')):
        tbl[c]=[a[i] for a in vals]
    tbl['baseline_headroom_mw']=tbl.pcc_upper_mw-frame.pcc_mw
    shortage=tbl.p_min_mw-tbl.pcc_upper_mw; capchange=tbl.pcc_upper_mw-orig.pcc_upper_mw
    if min(capchange)<-1e-8: raise RuntimeError('33 MVA cap tighter than identical 32 MVA grid')
    if max(head_cap)>HEAD+1e-7 or not all(np.isfinite(head_cap)): raise AssertionError('33 MVA upper-Q grid violations')
    if any(not r['converged'] or r.get('failure') for r in no_store+full_relief): raise RuntimeError('Extreme AC failed')
    sample=sorted(set(range(0,len(tbl),120)) | {len(tbl)-1,int(shortage.idxmax()),int(tbl.pcc_upper_mw.idxmin()),int(tbl.pcc_upper_mw.idxmax())} | set(np.flatnonzero(shortage>1e-7)))
    checks=[]
    for i in sample:
        r=tbl.iloc[i]
        for label,p,q,feasible in [('cap',r.pcc_upper_mw,r.q_max_mvar,True),('next_infeasible',r.first_infeasible_mw,r.q_max_mvar,False),('joint_full_discharge',r.p_min_mw,r.q_min_mvar,full_relief[i]['feasible'])]:
            qa,a=helpers.compare_points(fast,trusted,float(alpha[i]),float(p),float(q))
            if not qa['passed'] or not a['converged'] or a.get('failure') or a['feasible']!=feasible:
                raise RuntimeError(f'{s} failed independent pandapower boundary {label} sample {i}')
            checks.append(dict(interval=int(i),point=label,head_mva=a['head_s_mva'],feasible=bool(feasible),passed=True))
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(baseline_path,folder/'baseline_5min.csv')
    cap_path=folder/'limits_5min.csv'; tbl.to_csv(cap_path,index=False,encoding='utf-8-sig')
    def screen(points):
        head=np.asarray([a['head_s_mva'] for a in points])
        return dict(violating_bins=int(sum(not r['feasible'] for r in points)), max_head_mva=float(head.max()),max_head_interval=int(head.argmax()))
    inputs=[baseline_path,old_cap,ROOT/cfg['network_reference'],ROOT/cfg['background_profiles'],
        ROOT/'experiments/cooling_pcc_limits_v1/config.json',ROOT/'experiments/workload_flex_114_v1/prepare_physics.py',Path(__file__)]
    sm=dict(scenario=s,upstream_mva=HEAD,intervals=len(tbl),input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        baseline_sha256=sha(baseline_path), limits_sha256=sha(cap_path),original_baseline=baseline_path.relative_to(ROOT).as_posix(),
        fast_ac_evaluations=evals,pq_mesh_check_count=mesh_count,independent_sampled_boundary_checks=checks,
        cap_min_mw=float(tbl.pcc_upper_mw.min()),cap_max_mw=float(tbl.pcc_upper_mw.max()),
        upper_q_feasible_head_range_mva=[float(min(head_cap)),float(max(head_cap))],limiting_constraints_counts=dict(Counter(tbl.limiting_constraints)),
        cap_increase_vs_32_mw=[float(capchange.min()),float(capchange.max())],no_storage_ac=screen(no_store),instantaneous_full_discharge_ac=screen(full_relief),
        physically_unreachable_cap_intervals=int((shortage>1e-7).sum()),max_instantaneous_scalar_cap_shortfall_mw=float(np.maximum(shortage,0).max()),
        note='Scalar cap uses conservative Q. Actual joint-discharge point ignores intertemporal SOC. Neither an instantaneous pass nor a lower-Q point is a full-horizon economic schedule.')
    # Publish the completion marker last; external scheduling workers may now open the case.
    dump(folder/'summary.tmp.json',sm); (folder/'summary.tmp.json').replace(dest)
    print(f'{s} OK: cap conflicts {sm["physically_unreachable_cap_intervals"]}, maximum deficit {sm["max_instantaneous_scalar_cap_shortfall_mw"]:.6f} MW; full relief {sm["instantaneous_full_discharge_ac"]}',flush=True)
    return s


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cases',nargs='*',default=list(SCENARIOS))
    parser.add_argument('--jobs',type=int,default=5);args=parser.parse_args()
    if args.jobs==1:
        for s in args.cases: prepare(s)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex: list(ex.map(prepare,args.cases))
