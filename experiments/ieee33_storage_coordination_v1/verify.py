"""Read back saved integration artifacts and fail closed on mismatches."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.experiment_runner import load_experiment_module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/ieee33_storage_coordination_v1')
    args=parser.parse_args(); out=args.output_dir.resolve()
    if not out.is_relative_to((ROOT/'outputs').resolve()): raise ValueError('Output outside project')
    job=read(out/'dispatch_job.json'); sol=read(out/'dispatch_solution.json')
    model=read(out/'input_model_snapshot.json'); cfg=read(out/'config_snapshot.json')
    limits=pd.read_csv(out/'limits_5min.csv'); frame=pd.read_csv(out/'schedule_and_ac_5min.csv')
    ac=read(out/'actual_dispatch_ac.json'); manifest=read(out/'manifest.json')
    saved=read(out/'verification.json'); summary=read(out/'summary.json')
    boundaries=read(out/'boundary_audit.json')
    protected=read(out/'protected_files_before.json')
    study=load_experiment_module('run_ieee33_storage_coordination_v1')
    audit,p,q,facility=study.independent_schedule_audit(model['base_rows'],np.array(job['pcc_upper_mw']),
        sol,model['tes'],model['legacy'],model['storage'],limits.to_dict('records'),cfg['facility_lagging_pf'])
    def close(a,b,tol=1e-9):
        a,b=np.asarray(a),np.asarray(b)
        return a.shape==b.shape and bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.abs(a-b)<=tol))
    checks=dict(
        saved_verification_passed=saved['passed'],
        result_hashes=all(sha(out/name)==h for name,h in manifest['result_files'].items()),
        source_hashes=all(sha(Path(name))==h for name,h in manifest['sources'].items()),
        protected_inputs=all(sha(ROOT/name)==h for name,h in protected.items()),
        dispatch_job_hash=sol['integration']['job_sha256']==sha(out/'dispatch_job.json'),
        same_interval_count=len(ac)==len(frame)==len(limits)==cfg['expected_intervals'],
        same_timestamps=frame.timestamp_utc.tolist()==limits.timestamp_utc.tolist(),
        caps_delivered_unchanged=close(limits.pcc_upper_mw,job['pcc_upper_mw']) and close(limits.pcc_upper_mw,sol['schedule']['pcc_upper_mw']),
        p_replay=close(p,frame.pcc_mw) and close(p,[r['pcc_p_mw'] for r in ac]),
        q_replay=close(q,frame.pcc_q_mvar) and close(q,[r['pcc_q_mvar'] for r in ac]),
        ess_q_zero=bool((frame.ess_q_mvar==0).all()),
        independent_energy_and_power_replay=audit['passed'],
        actual_ac_all_pass=all(r.get('converged') and r['feasible'] and not r.get('failure') for r in ac),
        cap_brackets=all(r['status']=='bounded' and r['last_feasible']['feasible'] and not r['first_infeasible']['feasible']
            and r['first_infeasible_mw']-r['raw_upper_q_boundary_mw']<=cfg['search']['tolerance_mw']+1e-12
            and abs(r['raw_upper_q_boundary_mw']-r['pcc_upper_mw']-cfg['numerical_margin_mw'])<1e-10
            for r in boundaries['rows']),
        pq_mesh_all_pass=all(p['feasible'] and p.get('converged') and not p.get('failure') for r in boundaries['rows'] for p in r['pq_mesh']),
        independent_nr_pass=all(r['passed'] for r in read(out/'solver_crosschecks.json')),
        reported_peak=bool(abs(summary['operation']['pcc_peak_mw']-max(p))<1e-9))
    # With constant positive conversion-loss coefficients and cyclic endpoints,
    # an analytical lower bound is available independently of the MILP solver.
    tc,ec=model['tes'],model['storage']['ess']
    plant,electrical=model['legacy']['plant'],model['legacy']['electrical']
    cop=model['storage']['cop']; pump=tc['pump_mw_per_mw_th']
    a0=plant['condenser_pump_mw_per_mw_heat']; b0=plant['tower_fan_mw_per_mw_heat']
    gain=1/cop+(a0+b0*(1+a0))*(1+1/cop)
    a=(gain*(1+pump)+pump)/electrical['transformer_efficiency']
    b=(gain*(1-pump)-pump)/electrical['transformer_efficiency']
    loss=tc['capacity_loss_fraction_per_hour']*tc['energy_capacity_mwh_th']*len(frame)*cfg['step_s']/3600
    lower_bound=a*loss/tc['charge_efficiency']
    tes_cycle_penalty=a/(tc['charge_efficiency']*tc['discharge_efficiency'])-b
    ess_cycle_penalty=1/(ec['charge_efficiency']*ec['discharge_efficiency'])-1
    increment=summary['operation']['pcc_energy_increment_mwh']
    gap=increment-lower_bound
    analytical=dict(applicable=tc['hourly_retention_fraction']==ec['hourly_retention_fraction']==1
        and tes_cycle_penalty>0 and ess_cycle_penalty>0,
        lower_bound_increment_mwh=lower_bound,actual_increment_mwh=increment,gap_mwh=gap,
        tes_standby_loss_mwh_th=loss,
        tes_cycle_penalty_mwe_per_mwth=tes_cycle_penalty,
        ess_cycle_penalty_mwe_per_mwe=ess_cycle_penalty,
        lower_bound_attained=abs(gap)<1e-6)
    checks['not_below_analytical_energy_bound']=not analytical['applicable'] or gap>=-1e-6
    result=dict(passed=all(checks.values()),checks=checks,independent_replay=audit,
        analytical_energy_check=analytical,verification_source_sha256=sha(Path(__file__)))
    dump(out/'readback_verification.json',result)
    print(result)
    if not result['passed']: raise RuntimeError('Saved artifact verification failed')


if __name__=='__main__':
    main()
