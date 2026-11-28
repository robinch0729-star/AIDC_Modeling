"""Retry a numerically rejected optimum without relaxing replay checks.

Preserve HiGHS' global MILP dual certificate. For the chosen integer modes,
fix idle ports to exactly zero and solve the continuous dispatch again. This
does not loosen a single bound; require the polished primal to agree with
the ORIGINAL global dual to 0.01 KRW before returning it for AC/physics replay.
"""
import argparse
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds, milp

import aidc.coordination.aidc.economic_ess_tes_scheduler as kernel
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read, dump, sha


@contextmanager
def fixed_modes_polish():
    evidence = {}
    def optimize(c, *, integrality, bounds, constraints, options):
        raw = milp(c, integrality=integrality, bounds=bounds, constraints=constraints, options=options)
        if raw.status != 0:
            return raw
        n, rem = divmod(len(c)-2, 8)
        assert n > 0 and rem == 0
        tmode, emode = 3*n+1, 7*n+2
        lo, hi = bounds.lb.copy(), bounds.ub.copy()
        mode_mask = np.asarray(integrality, dtype=bool)
        assert mode_mask.sum()==2*n
        lo[mode_mask] = hi[mode_mask] = np.rint(raw.x[mode_mask])
        for k, ch, dis in [(tmode,0,n),(emode,4*n+1,5*n+1)]:
            assert np.all(mode_mask[k:k+n]); active_charge = hi[k:k+n].astype(bool)
            hi[ch:ch+n][~active_charge] = 0.; hi[dis:dis+n][active_charge] = 0.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=RuntimeWarning,message='Unrecognized options detected.*')
            polished = milp(c, bounds=Bounds(lo,hi), constraints=constraints,
                options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,'presolve':True})
        if polished.status!=0:
            raise RuntimeError('Fixed-mode LP did not independently certify feasible dispatch.')
        gap = (float(polished.fun)-float(raw.mip_dual_bound))*1000.
        if abs(gap)>.01:
            raise RuntimeError(f'Polished solution diverges from global MILP lower bound by {gap} KRW.')
        evidence.update(global_incumbent_variable_krw=float(raw.fun)*1e3, global_dual_variable_krw=float(raw.mip_dual_bound)*1e3,
                       polished_incumbent_variable_krw=float(polished.fun)*1e3, signed_primal_minus_global_dual_krw=gap,
                       fixed_binaries=int(mode_mask.sum()), lp_feasibility_tolerance=1e-10, accepted_global_gap_krw=.01)
        raw.x, raw.fun = polished.x, polished.fun
        raw.mip_gap=max(0.,gap/1000.)/max(abs(raw.fun),1e-12)
        return raw
    with patch.object(kernel, 'milp', optimize):
        yield evidence


if __name__=='__main__':
    import run
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('head', type=float); cli.add_argument('case'); a=cli.parse_args()
    dst=run.OUT/f'head_{a.head:g}'/a.case
    failed=dst/'solver_result.json'; failure=dst/'initial_solver_verification_failure.json'
    if failed.exists() and not failure.exists() and read(failed)['status']=='verification_failed':
        dump(failure,read(failed))
    with fixed_modes_polish() as evidence:
        run.run(a.head,[a.case])
    if not evidence: raise RuntimeError('Refinement was not exercised')
    dump(dst/'numerical_refinement.json',evidence)
    m=read(dst/'run_manifest.json'); src=Path(__file__).resolve(); m['inputs'][src.relative_to(ROOT).as_posix()]=sha(src)
    m['numerical_refinement']=evidence
    dump(dst/'run_manifest.json', m)
