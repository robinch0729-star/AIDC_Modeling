"""Run the unchanged ESS--TES kernel in the existing NLR environment."""
from __future__ import annotations
import argparse
import importlib.metadata
import sys
from pathlib import Path
from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.experiment_adapter import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    jobpath = args.job.resolve()
    if not jobpath.is_relative_to((ROOT/'outputs').resolve()):
        raise ValueError('Job must be within project outputs')
    job = read(jobpath)
    target = jobpath.parent/'dispatch_solution.json'
    if target.exists():
        raise FileExistsError(target)
    cfg = job['storage_config']
    result = solve(job['base_rows'], job['pcc_upper_mw'], job['tes_config'],
                   job['legacy_config'], cfg, dict(use_ess=True,use_tes=True))
    # Preserve the kernel's generic external-input contract; link provenance
    # explicitly at the integration layer rather than relabeling old code.
    result['integration'] = dict(job_sha256=sha(jobpath),
        limit_source='ieee33_storage_coordination_v1_network_derived_candidate',
        ess_q_mvar=0., executable=sys.executable,
        versions={p:importlib.metadata.version(p) for p in ('numpy','scipy')})
    dump(target,result)
    print(f'Scheduler: {result["status"]}; checks={result["checks"]}',flush=True)
    if not result['feasible']:
        raise RuntimeError('No independently verified feasible scheduling incumbent')


if __name__=='__main__':
    main()
