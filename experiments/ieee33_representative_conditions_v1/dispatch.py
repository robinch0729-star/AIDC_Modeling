"""Separate NLR-environment worker; infeasibility is a result, not a crash."""
from __future__ import annotations
import argparse
import importlib.metadata
import sys
from pathlib import Path
from aidc.common.io import read,dump,sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.experiment_adapter import solve


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args(); path=args.job.resolve()
    if not path.is_relative_to((ROOT/'outputs/ieee33_representative_conditions_v1').resolve()):
        raise ValueError('Job outside this study')
    job=read(path)
    for name,strategy in [('joint',dict(use_ess=True,use_tes=True)),
                          ('ess_only',dict(use_ess=True,use_tes=False)),
                          ('tes_only',dict(use_ess=False,use_tes=True))]:
        if name not in job.get('strategies',['joint','ess_only','tes_only']): continue
        target=path.parent/f'dispatch_{name}.json'
        if target.exists(): raise FileExistsError(target)
        result=solve(job['base_rows'],job['pcc_upper_mw'],job['tes_config'],job['legacy_config'],job['storage_config'],strategy)
        result['integration']=dict(job_sha256=sha(path),executable=sys.executable,
            versions={p:importlib.metadata.version(p) for p in ('numpy','scipy')},
            limit_source='representative_conditions_network_derived_upper_facility_Q_cap',ess_q_mvar=0.)
        dump(target,result)
        print(f'{name}: {result["status"]}; metrics={result["metrics"]}',flush=True)
        if result['status'] not in ('optimal','feasible_time_limit','infeasible'):
            raise RuntimeError(f'Unresolved scheduler outcome: {result["status"]}')


if __name__=='__main__': main()
