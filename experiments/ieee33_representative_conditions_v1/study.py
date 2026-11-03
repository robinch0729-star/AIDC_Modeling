"""One-factor grid stress screen; preserve all reference files and models."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time

import numpy as np

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.interface.storage_pq import instantaneous_bounds, facility_tangent
from aidc.grid.pcc_capacity import ACOperatingPoint
from aidc.grid import time_varying as tv


def classify_head(rows, limit):
    """A rating changes feasibility, not AC power flow. Never mutate source rows."""
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('Positive apparent-power rating required')
    result = copy.deepcopy(rows)
    for r in result:
        if not r.get('converged') or r.get('failure'):
            continue
        r['head_overloaded'] = r['head_s_mva'] > limit + 1e-7
        r['feasible'] = not (r['under_voltage_buses'] or r['over_voltage_buses'] or
            r['overloaded_branches'] or r['head_overloaded'])
    return result


def summarize(rows, limit, dt=1/12):
    valid = [r for r in rows if r.get('converged') and not r.get('failure')]
    def count(key): return sum(bool(r[key]) for r in valid)
    return dict(intervals=len(rows), unresolved_intervals=len(rows)-len(valid),
        violation_intervals=sum(not r['feasible'] for r in valid),
        violation_h=dt*sum(not r['feasible'] for r in valid),
        low_voltage_intervals=count('under_voltage_buses'),
        high_voltage_intervals=count('over_voltage_buses'),
        line_overload_intervals=count('overloaded_branches'),
        head_overload_intervals=count('head_overloaded'),
        min_voltage_pu=min((r['min_voltage_pu'] for r in valid),default=None),
        max_line_loading_percent=max((r['max_line_loading_percent'] for r in valid),default=None),
        max_head_s_mva=max((r['head_s_mva'] for r in valid),default=None),
        max_head_exceedance_mva=max((max(0,r['head_s_mva']-limit) for r in valid),default=None),
        max_p_balance_error_mw=max((abs(r['active_power_balance_error_mw']) for r in valid),default=None),
        max_q_balance_error_mvar=max((abs(r['reactive_power_balance_error_mvar']) for r in valid),default=None))


def load_case(config):
    cfg = read(ROOT/config['base_integration_config'])
    integration = load_experiment_module('run_ieee33_storage_coordination_v1')
    ref,storage,candidate,legacy,base,bg = integration.load_inputs(cfg)
    bounds=instantaneous_bounds(base,candidate['tes'],legacy,storage['ess'],storage['cop'],cfg['facility_lagging_pf'])
    return cfg, integration, ref,storage,candidate,legacy,base,bg,bounds


def make_evaluator(ref, head):
    net=tv.build_network(ref,'reference')
    background=net.load.index.copy()
    index=tv.previous.core.add_aidc(net,ref['fixed']['connection_bus_1based'],0.,ref['fixed']['facility_lagging_pf'])
    return ACOperatingPoint(net,background,index,head)


def screen(config, out):
    cfg, integration,ref,storage,candidate,legacy,base,bg,bounds=load_case(config)
    protected=integration.protected_files(cfg,storage,candidate)
    for p in (ROOT/config['baseline_output']).rglob('*'):
        if p.is_file(): protected[p.relative_to(ROOT).as_posix()]=sha(p)
    dump(out/'protected_files_before.json',protected)
    dump(out/'config_snapshot.json',config)
    dump(out/'input_model_snapshot.json',dict(ref=ref,storage=storage,tes=candidate['tes'],legacy=legacy))
    alpha=bg[cfg['background_scenario']+'_scale'].to_numpy()
    p0=np.array([b['no_storage_pcc_mw'] for b in bounds]); q0=p0*facility_tangent(cfg['facility_lagging_pf'])
    pmin=np.array([b['p_min_mw'] for b in bounds]); qmin=np.array([b['q_min_mvar'] for b in bounds])
    results={}; traces={}; started=time.perf_counter()
    for mult in config['background_multipliers']:
        ev=make_evaluator(ref,40.)
        normal=[]; optimistic=[]; off=[]
        for k,a in enumerate(alpha*mult):
            normal.append(dict(interval=k,**ev(float(a),float(p0[k]),float(q0[k]))))
            optimistic.append(dict(interval=k,**ev(float(a),float(pmin[k]),float(qmin[k]))))
            if not normal[-1]['feasible']:
                off.append(dict(interval=k,**ev(float(a),0.,0.)))
            if k%240==0 or k==len(alpha)-1:
                print(f'Screen background x{mult:.2f}: {k+1}/{len(alpha)}, elapsed {time.perf_counter()-started:.1f}s',flush=True)
        name=f'bg_{mult:.2f}'
        dump(out/f'{name}_no_storage_ac.json',normal)
        dump(out/f'{name}_optimistic_discharge_ac.json',optimistic)
        dump(out/f'{name}_aidc_off_at_violations.json',off)
        traces[mult]=(normal,optimistic)
        result=dict(background_multiplier=mult,background_peak_mw=float(alpha.max()*mult*3.715),head_limit_mva=40.,
            no_storage=summarize(normal,40.),optimistic_discharge=summarize(optimistic,40.),
            aidc_off_tested_intervals=len(off),aidc_off_violation_intervals=sum(not r['feasible'] for r in off))
        results[name]=result
        dump(out/'screen_partial.json',results)
    for head in config['head_limits_mva']:
        normal,optimistic=[classify_head(r,head) for r in traces[1.]]
        results[f'head_{head:g}']=dict(background_multiplier=1.,background_peak_mw=3.715,head_limit_mva=head,
            no_storage=summarize(normal,head),optimistic_discharge=summarize(optimistic,head))
    unchanged=all(sha(ROOT/p)==h for p,h in protected.items())
    checks=dict(protected_files_unchanged=unchanged,
        all_screen_powerflows_resolved=all(r[k]['unresolved_intervals']==0 for r in results.values() for k in ('no_storage','optimistic_discharge')),
        power_balance=all(r[k]['max_p_balance_error_mw']<1e-6 and r[k]['max_q_balance_error_mvar']<1e-6 for r in results.values() for k in ('no_storage','optimistic_discharge')))
    result=dict(cases=results,checks=checks,passed=all(checks.values()),runtime_s=time.perf_counter()-started,
        method='All 1438 bins; Q=0 ESS; fixed facility PF0.98 including TES cooling changes.',
        optimistic_scope='Instantaneous discharge lower P/Q corner only; ignores SOC, duration, recharge and terminal restoration. Not an executable schedule or full AC optimal-control infeasibility proof.')
    dump(out/'screen_summary.json',result)
    print(result,flush=True)
    if not result['passed']: raise RuntimeError('Screen audit failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/ieee33_representative_conditions_v1.json')
    args=parser.parse_args(); config=read(args.config)
    out=(ROOT/config['outputs']).resolve()
    if not out.is_relative_to((ROOT/'outputs').resolve()) or out==(ROOT/'outputs').resolve(): raise ValueError('Unsafe output')
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True)
    screen(config,out)


if __name__=='__main__': main()
