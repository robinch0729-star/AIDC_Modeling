"""Separate true ESS-only need from conservatism of a shared TES-Q envelope.

With TES absent, facility Q is exactly the no-storage Q. Refine only intervals
where the shared cap is below baseline P; retain already-safe shared caps
elsewhere. No new plant/rating tuning. AC replay is required for any solution.
"""
from __future__ import annotations
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from aidc.common.io import read,dump,sha
from aidc.common.paths import PROJECT_ROOT as ROOT,dataset_root
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.interface.storage_pq import facility_tangent,pcc_from_ports
from aidc.grid.pcc_capacity import find_import_limit


def main():
    cfg=read(ROOT/'configs/ieee33_representative_conditions_v1.json'); parent=ROOT/cfg['outputs']
    helper=load_experiment_module('run_ieee33_representative_conditions_v1')
    basecfg,integration,ref,storage,candidate,legacy,base,bg,bounds=helper.load_case(cfg)
    alpha=bg.peak_preserved_scale.to_numpy()
    p0=np.array([b['no_storage_pcc_mw'] for b in bounds]); q0=p0*facility_tangent(.98)
    ev=helper.make_evaluator(ref,40.)
    ess_full=[];tes_full=[]
    for k,a in enumerate(alpha):
        ess_full.append(dict(interval=k,**ev(float(a),float(p0[k]-storage['ess']['discharge_limit_mw']),float(q0[k]))))
        tes_full.append(dict(interval=k,**ev(float(a),bounds[k]['facility_p_min_mw'],bounds[k]['q_min_mvar'])))
    dump(parent/'ess_only_max_discharge_ac.json',ess_full)
    dump(parent/'tes_only_max_discharge_ac.json',tes_full)
    cases={}
    for head in (30.,29.5):
        folder=parent/f'head_{head:g}_bg_1.00'
        out=folder/'device_specific_ess_only'
        if out.exists(): raise FileExistsError(out)
        out.mkdir()
        ev=helper.make_evaluator(ref,head)
        limits=pd.read_csv(folder/'limits_5min.csv'); caps=limits.pcc_upper_mw.to_numpy().copy()
        original=caps.copy(); selected=np.where(p0>caps+1e-7)[0]; audit=[]
        for k in selected:
            r=find_import_limit(lambda p:ev(float(alpha[k]),p,float(q0[k])),**basecfg['search'])
            if r['status']!='bounded': raise RuntimeError(r['status'])
            caps[k]=r['pcc_upper_mw']-basecfg['numerical_margin_mw']
            if caps[k]<original[k]-1e-7: raise RuntimeError('Unexpected fixed-Q cap tightening')
            audit.append(dict(interval=int(k),**r))
        dump(out/'fixed_q_boundary_audit.json',audit)
        dump(out/'dispatch_job.json',dict(base_rows=base,pcc_upper_mw=caps.tolist(),tes_config=candidate['tes'],
            legacy_config=legacy,storage_config=storage,strategies=['ess_only']))
        subprocess.run([str(dataset_root('nlr')/'.venv/Scripts/python.exe'),'-B',
            str(ROOT/'experiments/ieee33_representative_conditions_v1/dispatch.py'),'--job',str(out/'dispatch_job.json')],cwd=ROOT,check=True)
        sol=read(out/'dispatch_ess_only.json')
        result=dict(head_limit_mva=head,method='TES absent: Q fixed to facility baseline; refine binding intervals only; retain conservative safe caps elsewhere',
            refined_intervals=len(selected),max_cap_relaxation_mw=float(np.max(caps-original)),
            solver_status=sol['status'],solver=sol['solver'],metrics=sol['metrics'],feasible=sol['feasible'],
            ess_only_optimistic=helper.summarize(helper.classify_head(ess_full,head),head),
            tes_only_optimistic=helper.summarize(helper.classify_head(tes_full,head),head))
        if sol['feasible']:
            s=sol['schedule'];p,q=pcc_from_ports(p0,np.array(s['ess_charge_mw']),np.array(s['ess_discharge_mw']),.98)
            np.testing.assert_allclose(p,s['pcc_mw'],atol=1e-8,rtol=0)
            ac=[dict(interval=k,**ev(float(a),float(pk),float(qk))) for k,(a,pk,qk) in enumerate(zip(alpha,p,q))]
            dump(out/'actual_ac.json',ac)
            result['grid']=helper.summarize(ac,head)
            if result['grid']['violation_intervals'] or result['grid']['unresolved_intervals']:
                raise RuntimeError('ESS-only physical AC replay failed')
            cross=integration.solver_crosschecks(ev,dict(rows=[dict(pcc_upper_mw=float(caps[k]),q_min_mvar=float(q0[k]),q_max_mvar=float(q0[k]),first_infeasible_mw=float(caps[k]+.002)) for k in range(len(caps))]),
                alpha,p0,p,q,120)
            # The extra point is an audit sample, not asserted to be infeasible.
            result['nr_crosscheck_count']=len(cross)
            result['nr_crosschecks_passed']=all(r['passed'] for r in cross)
            dump(out/'solver_crosschecks.json',cross)
            if not result['nr_crosschecks_passed']: raise RuntimeError('NR mismatch')
        result['passed']=sol['status'] in ('optimal','feasible_time_limit','infeasible')
        dump(out/'summary.json',result)
        cases[str(head)]=result
    protected=read(parent/'protected_files_before.json')
    unchanged=all(sha(ROOT/p)==h for p,h in protected.items())
    dump(parent/'device_specific_diagnostic.json',dict(cases=cases,protected_unchanged=unchanged,
        passed=unchanged and all(r['passed'] for r in cases.values()),
        reason='Avoid interpreting shared conservative TES-Q-envelope MILP infeasibility as physical ESS-only infeasibility.'))
    print(cases,flush=True)


if __name__=='__main__': main()
