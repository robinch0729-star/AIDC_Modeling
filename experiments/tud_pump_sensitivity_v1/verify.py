"""Independent arithmetic review of saved TUD sensitivity and AC results.

This does not rerun the optimizer or certify continuous P/Q envelopes. Disabled
TES is absent, so its initial/terminal energy and standby loss must be zero.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/tud_pump_sensitivity_v1'
SCENARIOS = ('baseline', 'tud_shape_low', 'tud_shape_central', 'tud_shape_high')
HEADS = (40., 30., 29.5)
TOL = 1e-7


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def maxabs(x):
    return float(np.max(np.abs(x), initial=0.))


def audit_schedule(job, solution, ac_rows, limits, use_tes, pf=.98, head_limit_mva=None):
    """Rebuild electrical/thermal accounting and both energy recurrences."""
    if not solution['feasible']:
        ok = solution['status'] == 'infeasible' and solution['solver']['status_code']==2 and not solution.get('schedule') and not solution.get('rows')
        return {'passed': bool(ok), 'status': solution['status'], 'checks': {'resolved_infeasible_without_schedule': bool(ok)}}
    base = pd.DataFrame(job['base_rows'])
    s, st, tc, lg = solution['schedule'], job['storage_config'], job['tes_config'], job['legacy_config']
    ec, electrical, plant = st['ess'], lg['electrical'], lg['plant']
    n, dt = len(base), st['step_s']/3600
    a = {k: np.asarray(v, float) for k, v in s.items()}
    qc, qd, pc, pd_ = [a[k] for k in ('tes_charge_mw_th', 'tes_discharge_mw_th', 'ess_charge_mw', 'ess_discharge_mw')]
    if any(len(x) != n for x in (qc, qd, pc, pd_)) or any(not np.isfinite(x).all() for x in a.values()):
        return {'passed': False, 'checks': {'finite_correct_lengths': False}}
    pumps = tc['pump_mw_per_mw_th']*(qc+qd)
    heat = base.chiller_mw_th.to_numpy()+pumps+qc-qd
    chiller = heat/st['cop']
    condenser = plant['condenser_pump_mw_per_mw_heat']*(heat+chiller)
    tower = plant['tower_fan_mw_per_mw_heat']*(heat+chiller+condenser)
    cooling = base.fan_mw.to_numpy()+base.water_pump_mw.to_numpy()+pumps+chiller+condenser+tower
    facility = (base.it_mw.to_numpy()/electrical['ups_efficiency']+electrical['auxiliary_mw']+cooling)/electrical['transformer_efficiency']
    pcc = facility+pc-pd_
    q = facility*math.sqrt(1-pf*pf)/pf  # ESS charge/discharge never contributes Q.
    decay = -math.log(ec['hourly_retention_fraction'])
    retention = math.exp(-decay*dt)
    edelta = -math.expm1(-decay*dt)/decay if decay else dt
    ee = np.empty(n+1); ee[0] = st['initial_soc']*ec['energy_capacity_mwh']
    for i in range(n):
        ee[i+1] = retention*ee[i]+edelta*(ec['charge_efficiency']*pc[i]-pd_[i]/ec['discharge_efficiency'])
    # The frozen TES configuration has a capacity-based loss, not a fractional
    # state decay. Reject a future configuration change rather than ignore it.
    if tc['hourly_retention_fraction'] != 1:
        raise ValueError('TES recurrence audit requires frozen retention=1')
    tloss = tc['capacity_loss_fraction_per_hour']*tc['energy_capacity_mwh_th'] if use_tes else 0.
    t0 = st['initial_soc']*tc['energy_capacity_mwh_th'] if use_tes else 0.
    tn = st['terminal_soc']*tc['energy_capacity_mwh_th'] if use_tes else 0.
    te = np.r_[t0, t0+np.cumsum(dt*(tc['charge_efficiency']*qc-qd/tc['discharge_efficiency']-tloss))]
    ac = pd.DataFrame(ac_rows)
    errors = {
        'pcc_mw': maxabs(pcc-a['pcc_mw']),
        'ess_energy_mwh': maxabs(ee-a['ess_energy_mwh']),
        'tes_energy_mwh_th': maxabs(te-a['tes_energy_mwh_th']),
        'pcc_cap_exceedance_mw': float(np.maximum(pcc-np.asarray(job['pcc_upper_mw']),0.).max()),
        'ess_terminal_mwh': abs(float(ee[-1])-st['terminal_soc']*ec['energy_capacity_mwh']),
        'tes_terminal_mwh_th': abs(float(te[-1])-tn),
        'ac_input_p_mw': maxabs(ac.pcc_p_mw.to_numpy()-pcc),
        'ac_input_q_mvar': maxabs(ac.pcc_q_mvar.to_numpy()-q),
        'pcc_energy_metric_mwh': abs(float(np.sum(pcc)*dt)-solution['metrics']['pcc_energy_mwh']),
        'ess_discharge_metric_mwh': abs(float(np.sum(pd_)*dt)-solution['metrics']['ess_discharge_energy_mwh']),
        'tes_discharge_metric_mwh_th': abs(float(np.sum(qd)*dt)-solution['metrics']['tes_discharge_energy_mwh_th']),
    }
    checks = {k: v <= TOL for k,v in errors.items()}
    qmin = limits.q_min_mvar.to_numpy() if 'q_min_mvar' in limits else limits.facility_q_mvar.to_numpy()
    qmax = limits.q_max_mvar.to_numpy() if 'q_max_mvar' in limits else limits.facility_q_mvar.to_numpy()
    checks.update(
        status_resolved=solution['status'] in ('optimal','feasible_time_limit'),
        solver_status_consistent=solution['solver']['status_code']==(0 if solution['status']=='optimal' else 1),
        finite_correct_lengths=len(ac)==n and len(ee)==n+1 and len(te)==n+1,
        ac_finite=bool(np.isfinite(ac[['pcc_p_mw','pcc_q_mvar','min_voltage_pu','max_voltage_pu','max_line_loading_percent','head_s_mva']].to_numpy()).all()),
        nonnegative_ports=all(x.min()>=-TOL for x in (qc,qd,pc,pd_)),
        exclusive_ports=maxabs(pc*pd_)<=1e-10 and maxabs(qc*qd)<=1e-10,
        ess_power=pc.max()<=ec['charge_limit_mw']+TOL and pd_.max()<=ec['discharge_limit_mw']+TOL,
        tes_power=qc.max()<=(tc['charge_limit_mw_th'] if use_tes else 0)+TOL and qd.max()<=(tc['discharge_limit_mw_th'] if use_tes else 0)+TOL,
        ess_soc=ee.min()>=ec['min_soc']*ec['energy_capacity_mwh']-TOL and ee.max()<=ec['max_soc']*ec['energy_capacity_mwh']+TOL,
        tes_soc=te.min()>=(tc['min_soc']*tc['energy_capacity_mwh_th'] if use_tes else 0)-TOL and te.max()<=(tc['max_soc']*tc['energy_capacity_mwh_th'] if use_tes else 0)+TOL,
        chiller=heat.min()>=-TOL and heat.max()<=plant['chiller_capacity_mw_th']+TOL,
        pcc_nonnegative=pcc.min()>=-TOL,
        actual_ac_feasible=bool(ac.converged.all() and ac.feasible.all()),
        q_envelope=bool((q>=qmin-TOL).all() and (q<=qmax+TOL).all()),
        ac_voltage=bool(ac.min_voltage_pu.min()>=.95-TOL and ac.max_voltage_pu.max()<=1.05+TOL),
        ac_line_loading=bool(ac.max_line_loading_percent.max()<=100+TOL),
        ac_head_limit=head_limit_mva is None or bool(ac.head_s_mva.max()<=head_limit_mva+TOL),
        ac_active_balance=maxabs(ac.active_power_balance_error_mw.to_numpy())<=1e-6,
        ac_reactive_balance=maxabs(ac.reactive_power_balance_error_mvar.to_numpy())<=1e-6,
        returned_checks=all(solution['checks'].values()),
        disabled_tes_absent=use_tes or (maxabs(qc)==0 and maxabs(qd)==0 and maxabs(te)==0 and abs(solution['metrics']['tes_standby_loss_mwh_th'])<=TOL),
    )
    checks = {k:bool(v) for k,v in checks.items()}
    return {'passed': all(checks.values()), 'status':solution['status'], 'checks':checks, 'errors':errors,
            'ess_soc_min':float(ee.min()/ec['energy_capacity_mwh']), 'ess_soc_max':float(ee.max()/ec['energy_capacity_mwh']),
            'tes_soc_min':float(te.min()/tc['energy_capacity_mwh_th']) if use_tes else None,
            'tes_soc_max':float(te.max()/tc['energy_capacity_mwh_th']) if use_tes else None}


def verify_case(case):
    summary, job = read(case/'summary.json'), read(case/'dispatch_job.json')
    signature = read(case/'signature.json')
    limits = pd.read_csv(case/'limits_5min.csv')
    hashes = read(case/'protected_files_before.json')
    no_storage=pd.DataFrame(read(case/'no_storage_actual_ac.json'))
    n=len(limits); dt=job['storage_config']['step_s']/3600
    no_storage_violations=int((~no_storage.feasible).sum())
    comparisons=read(case/'fast_solver_full_comparison.json')
    comparison_tolerances={'min_voltage_pu':1e-7,'max_voltage_pu':1e-7,'head_p_mw':1e-6,
        'head_q_mvar':1e-6,'head_s_mva':1e-6,'max_line_loading_percent':1e-5,'network_losses_mw':1e-6}
    checks = dict(summary_passed=summary['passed'], all_summary_checks=all(summary['checks'].values()),
        protected_current=all((ROOT/p).is_file() and digest(ROOT/p)==h for p,h in hashes.items()),
        original_runner_unchanged=signature['runner_sha256']==digest(ROOT/'experiments/tud_pump_sensitivity_v1/grid_compare.py'),
        baseline_unchanged=signature['baseline_sha256']==digest(OUT/f"baseline_{summary['scenario']}.csv"),
        config_current=all(digest(ROOT/p)==h for p,h in signature['config_hashes'].items()),
        no_storage_complete=bool(len(no_storage)==n==1438 and no_storage.converged.all()),
        no_storage_inputs=maxabs(no_storage.pcc_p_mw.to_numpy()-limits.no_storage_pcc_mw.to_numpy())<=TOL,
        no_storage_count=no_storage_violations==summary['no_storage']['violation_intervals'],
        no_storage_hours=abs(no_storage_violations*dt-summary['no_storage']['violation_h'])<=TOL,
        cap_headroom=abs(float((limits.pcc_upper_mw-limits.no_storage_pcc_mw).min())-summary['caps']['minimum_no_storage_headroom_mw'])<=TOL,
        all_ac_comparisons=len(comparisons)==2*n and all(r['passed'] and all(r['errors'][k]<=tol for k,tol in comparison_tolerances.items()) for r in comparisons))
    strategies={}
    for strategy in job['strategies']:
        solution=read(case/f'dispatch_{strategy}.json')
        checks[f'{strategy}_job_hash']=solution['integration']['job_sha256']==digest(case/'dispatch_job.json')
        ac=read(case/f'{strategy}_actual_ac.json') if solution['feasible'] else []
        strategies[strategy]=audit_schedule(job,solution,ac,limits,use_tes=strategy=='joint',head_limit_mva=summary['head_limit_mva'])
    return {'passed':all(checks.values()) and all(r['passed'] for r in strategies.values()),'checks':checks,'strategies':strategies}


def verify_device_case(case):
    parent=case.parent
    summary,job,solution=read(case/'summary.json'),read(case/'dispatch_job.json'),read(case/'dispatch_ess_only.json')
    signature=read(case/'signature.json')
    limits=pd.read_csv(case/'limits_5min.csv')
    ac=read(case/'actual_ac.json') if solution['feasible'] else []
    arithmetic=audit_schedule(job,solution,ac,limits,use_tes=False,head_limit_mva=summary['head_limit_mva'])
    rated=pd.DataFrame(read(case/'rated_ess_discharge_ac.json'))
    rated_expected=np.maximum(0.,limits.no_storage_pcc_mw.to_numpy()-job['storage_config']['ess']['discharge_limit_mw'])
    rated_violations=int((~rated.feasible).sum())
    checks=dict(summary_passed=summary['passed'],all_summary_checks=all(summary['checks'].values()),
        parent_signature=signature['parent_signature']==read(parent/'signature.json'),
        parent_job_hash=signature['parent_job_sha256']==digest(parent/'dispatch_job.json'),
        runner_current=signature['runner_sha256']==digest(ROOT/'experiments/tud_pump_sensitivity_v1/ess_only_compare.py'),
        shared_runner_current=signature['shared_runner_sha256']==digest(ROOT/'experiments/tud_pump_sensitivity_v1/grid_compare.py'),
        job_hash=solution['integration']['job_sha256']==digest(case/'dispatch_job.json'),
        rated_discharge_inputs=maxabs(rated.pcc_p_mw.to_numpy()-rated_expected)<=TOL and maxabs(rated.pcc_q_mvar.to_numpy()-limits.facility_q_mvar.to_numpy())<=TOL,
        rated_discharge_converged=bool(rated.converged.all() and len(rated)==len(limits)),
        rated_violation_count=rated_violations==summary['rated_ess_discharge']['violation_intervals'],
        rated_violation_hours=abs(rated_violations*job['storage_config']['step_s']/3600-summary['rated_ess_discharge']['violation_h'])<=TOL)
    return {'passed':all(checks.values()) and arithmetic['passed'],'checks':checks,'arithmetic':arithmetic,
            'rated_discharge_residual_intervals':rated_violations,
            'rated_discharge_ignores_soc_and_recovery':True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    cases={}; device_cases={}; missing=[]; rows=[]
    for scenario in SCENARIOS:
        for head in HEADS:
            case=OUT/'grid'/scenario/f'head_{head:g}'
            key=f'{scenario}/head_{head:g}'
            if not (case/'summary.json').exists():
                missing.append(key); continue
            cases[key]=verify_case(case)
            s=read(case/'summary.json'); joint=s['strategies']['joint']
            common_ess=s['strategies'].get('ess_only',{})
            device=None
            if head<=30:
                dc=case/'device_specific_ess_only'
                if (dc/'summary.json').exists():
                    device_cases[key]=verify_device_case(dc)
                    device=read(dc/'summary.json')
                else:
                    missing.append(key+'/device_specific_ess_only')
            rows.append(dict(scenario=scenario,head_limit_mva=head,
                no_storage_violation_h=s['no_storage']['violation_h'],
                min_no_storage_pcc_headroom_mw=s['caps']['minimum_no_storage_headroom_mw'],
                common_envelope_ess_status=common_ess.get('status','not_run'),
                device_specific_ess_status=device['status'] if device else ('not_run' if head>30 else 'pending'),
                device_specific_ess_grid_violation_h=device.get('grid',{}).get('violation_h') if device else None,
                ess_rated_power_residual_h=device['rated_ess_discharge']['violation_h'] if device else None,
                joint_status=joint['status'],joint_grid_violation_h=joint.get('grid',{}).get('violation_h'),
                joint_ess_discharge_mwh=joint['metrics'].get('ess_discharge_energy_mwh'),
                joint_tes_discharge_mwh_th=joint['metrics'].get('tes_discharge_energy_mwh_th'),
                joint_added_pcc_energy_mwh=joint['metrics'].get('pcc_energy_increment_mwh'),
                independent_review_passed=cases[key]['passed'] and (head>30 or bool(device and device_cases[key]['passed']))))
    audit=read(OUT/'audit.json')
    protected=audit['protected_files_sha256_before']
    # Protected paths may be absolute, since source workbooks lie outside repo.
    source_checks={p:Path(p if Path(p).is_absolute() else ROOT/p).exists() and digest(p if Path(p).is_absolute() else ROOT/p)==h for p,h in protected.items()}
    result=dict(expected_cases=12,completed_cases=len(cases),expected_device_cases=8,completed_device_cases=len(device_cases),missing_cases=missing,
        complete=not missing,passed=not missing and len(device_cases)==8 and all(x['passed'] for x in cases.values()) and all(x['passed'] for x in device_cases.values()) and all(source_checks.values()),
        protected_files_current=source_checks,cases=cases,device_specific_ess_cases=device_cases,tolerance=TOL,
        scope='Arithmetic review and saved all-interval pandapower replay. Device-specific ESS-only review is separate from conservative common-envelope diagnostic.')
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    pd.DataFrame(rows).to_csv(OUT/'grid_summary.csv',index=False,encoding='utf-8-sig')
    print(json.dumps({k:result[k] for k in ('expected_cases','completed_cases','missing_cases','complete','passed')},ensure_ascii=False))
    if not all(x['passed'] for x in cases.values()) or not all(x['passed'] for x in device_cases.values()) or not all(source_checks.values()):
        raise SystemExit('Independent checks failed')
    if missing and not args.allow_partial:
        raise SystemExit('Incomplete grid cases')


if __name__=='__main__': main()
