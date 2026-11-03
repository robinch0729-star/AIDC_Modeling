"""Independent NR checks and readback of screened AC traces."""
from __future__ import annotations
import numpy as np
from aidc.common.io import read,dump,sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.experiment_runner import load_experiment_module
from aidc.grid import time_varying as tv


def main():
    cfg=read(ROOT/'configs/ieee33_representative_conditions_v1.json'); out=ROOT/cfg['outputs']
    helper=load_experiment_module('run_ieee33_representative_conditions_v1')
    _,_,ref,_,_,_,_,_,_=helper.load_case(cfg)
    summary=read(out/'screen_summary.json'); cross=[]; readback=[]
    for mult in cfg['background_multipliers']:
        ev=helper.make_evaluator(ref,40.)
        for kind in ('no_storage','optimistic_discharge'):
            rows=read(out/f'bg_{mult:.2f}_{kind}_ac.json')
            expected=summary['cases'][f'bg_{mult:.2f}'][kind]
            readback.append(helper.summarize(rows,40.)==expected)
            selected={0,len(rows)-1}
            selected.update(int(x) for x in np.argsort([r['min_voltage_pu'] for r in rows])[:3])
            selected.add(int(np.argmax([r['head_s_mva'] for r in rows])))
            for k in sorted(selected):
                r=rows[k]
                bfs=ev(r['background_scale'],r['pcc_p_mw'],r['pcc_q_mvar'])
                volt=ev.net.res_bus.vm_pu.to_numpy().copy()
                nr=tv.previous.core.solve(ev.net,head_limit_mva=40.,bus_label=2)
                resolved=nr.get('converged') and not nr.get('failure')
                delta=float(np.max(np.abs(volt-ev.net.res_bus.vm_pu.to_numpy()))) if resolved else None
                cross.append(dict(background_multiplier=mult,mode=kind,interval=k,
                    bfsw_feasible=bfs['feasible'],nr_feasible=nr['feasible'],max_voltage_difference_pu=delta,
                    passed=bool(resolved and delta<1e-6 and bfs['feasible']==nr['feasible'])))
    for head in cfg['head_limits_mva']:
        for kind in ('no_storage','optimistic_discharge'):
            rows=helper.classify_head(read(out/f'bg_1.00_{kind}_ac.json'),head)
            readback.append(helper.summarize(rows,head)==summary['cases'][f'head_{head:g}'][kind])
    protected=read(out/'protected_files_before.json')
    checks=dict(screen_readback=all(readback),nr_crosschecks=all(r['passed'] for r in cross),
        protected_unchanged=all(sha(ROOT/p)==h for p,h in protected.items()))
    result=dict(checks=checks,passed=all(checks.values()),crosschecks=cross,protected_count=len(protected))
    dump(out/'screen_verification.json',result)
    print(dict(checks=checks,crosscheck_count=len(cross)),flush=True)
    if not result['passed']: raise RuntimeError('Screen verification failed')


if __name__=='__main__': main()
