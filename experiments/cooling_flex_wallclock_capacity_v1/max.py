"""Prove the maximum one-hour firm additional reduction on the frozen domestic-clock 32 MVA case.

The min of all twelve instantaneous PCC power bounds bounds ANY schedule, including
one with unlimited stored energy. Meeting that bound in a full-horizon MILP with
terminal restoration and AC replay proves the bound tight (within replay tolerances).
Do not interpret a printed, rounded-up target as a firm offer.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.coordination.aidc.economic_inputs import require_current_baseline_fx
from aidc.facility.tes_flexibility import marginal_pcc_coefficients

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / HERE.name


def load(path):
    spec = spec_from_file_location('_capacity_' + Path(path).stem, ROOT / path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    event_file = ROOT/'outputs/cooling_flex_wallclock_v1/event.json'
    frozen = read(event_file)
    base = ROOT/frozen['reference_dir']
    econ = read(base/'summary.json')
    require_current_baseline_fx(econ)
    event = frozen['event']
    j,k = event['start_index'],event['end_index_exclusive']
    ids = np.arange(j,k)
    assert len(ids) == 12 and frozen['head_limit_mva'] == econ['head_mva'] == 32
    assert econ['optimal'] and econ['grid']['violation_intervals'] == 0
    assert sha(base/'schedule_and_ac_5min.csv') == frozen['reference_schedule_sha256']
    reported = read(base/'run_manifest.json')['inputs']
    assert all(sha(ROOT/p) == h for p,h in reported.items())
    cap_file, = [ROOT/p for p in reported if p.endswith('/joint_upper_q/limits_5min.csv')]
    hist = load('experiments/cooling_storage_boundary_v1/schedule.py')
    api = hist.cap_module(); cfg = read(hist.STUDY/'config.json')
    frame, model, st, tc, ref, bg, alpha, bounds = api.load_inputs(cfg)
    tab = hist.aligned_table(cap_file, frame, bg, alpha, bounds)
    raw = pd.read_csv(base/'schedule_and_ac_5min.csv')
    np.testing.assert_array_equal(raw.timestamp_utc, tab.timestamp_utc)
    np.testing.assert_allclose(raw.no_storage_pcc_mw, tab.no_storage_pcc_mw,rtol=0,atol=1e-9)
    np.testing.assert_allclose(raw.pcc_upper_mw, tab.pcc_upper_mw,rtol=0,atol=1e-9)
    n = len(raw); assert n == frozen['intervals'] == 1438
    t = pd.to_datetime(raw.tariff_timestamp_kst,utc=True)
    assert t.iloc[j] == pd.Timestamp(event['start_kst']) and t.iloc[k] == pd.Timestamp(event['end_kst'])
    baseline = raw.pcc_reconstructed_mw.to_numpy(); p0 = tab.no_storage_pcc_mw.to_numpy()
    ports = tab.tes_max_discharge_mw_th.to_numpy()
    co = marginal_pcc_coefficients(model,st['cop'],tc['pump_mw_per_mw_th'])
    coeff = co['reduction_mwe_per_mwth']; ess = st['ess']['discharge_limit_mw']
    upper_by_bin = baseline[ids] - np.maximum(0,p0[ids]-ess-coeff*ports[ids])
    lim = int(ids[np.argmin(upper_by_bin)])
    print('Optimistic minimum across twelve:',upper_by_bin.min(),'MW. Binding local clock:',raw.tariff_timestamp_kst.iloc[lim],flush=True)
    prices = raw.price_krw_per_kwh.to_numpy(); wear = econ['applied_wear_krw_per_kwh']; dt=st['step_s']/3600
    base_rows = frame[list(api.FIELDS)].to_dict('records')
    polish_traces = []

    def solve(target):
        envelope = tab.pcc_upper_mw.to_numpy().copy()
        envelope[ids] = np.minimum(envelope[ids],baseline[ids] - target)
        def call():
            return solve_economic_schedule(base_rows,envelope,tc,model,st['ess'],dt_h=dt,
                 initial_ess_soc=st['initial_soc'],terminal_ess_soc=st['terminal_soc'],
                 initial_tes_soc=st['initial_soc'],terminal_tes_soc=st['terminal_soc'],
                 use_ess=True,use_tes=True,cop=st['cop'],time_limit_s=180,
                 tes_charge_upper_mw_th=tab.tes_max_charge_mw_th.to_numpy(),tes_discharge_upper_mw_th=ports,
                 prices_krw_per_kwh=prices,degradation_krw_per_kwh=wear)
        sol = call()
        if sol['status']=='verification_failed' and sol['solver']['status_code']==0:
            with load('experiments/cooling_economic_dispatch_wallclock_v1/refined.py').fixed_modes_polish() as trace:
                sol = call()
            polish_traces.append(dict(target_mw=target,certificate=trace))
        print(f'Target {target:.12f}, outcome {sol["status"]}', flush=True)
        return sol

    # Zero is trivially feasible by the previously audited frozen baseline. Marking it
    # via the actual baseline rather than solving another near-3e8 KRW MILP prevents
    # arbitrary changes to an economically indifferent starting trajectory.
    assert read(base/'independent_schedule_audit.json')['passed']
    zero = dict(status=econ['status'],solver=econ['solver'],feasible=True,checks={'audited_frozen_baseline':True},schedule={'pcc_mw':baseline})
    cert, witness = load('experiments/cooling_flex_service_v1/capacity.py').maximum_uniform_reduction(
        baseline,p0,ids,ess,ports,coeff,solve,verified_zero_solution=zero,tolerance_mw=1e-6)
    target = cert['feasible_lower_mw']; assert target >= .75
    audit, r = hist.audit(frame,tab,witness,tc,model,st,cfg['facility_lagging_pf'],True,True)
    assert audit['passed'] and witness['optimal'] and all(witness['checks'].values())
    p = r.pcc_reconstructed_mw.to_numpy()
    reduction = baseline-p
    assert reduction[ids].min() >= target-1e-7
    _, study = api.load_helpers(); ev = study.make_evaluator(ref,32.)
    print('Replaying 1438 AC points.',flush=True)
    ac = [ev(float(a),float(pv),float(q)) for a,pv,q in zip(alpha,p,r.pcc_q_mvar)]
    grid = study.summarize(ac,32.)
    assert grid['intervals']==n and grid['unresolved_intervals']==grid['violation_intervals']==0
    for key in ('head_s_mva','min_voltage_pu','max_voltage_pu','max_line_loading_percent'):
        r[key] = [item[key] for item in ac]
    r['event_flag'] = np.isin(np.arange(n),ids); r['reference_import_mw']=baseline; r['reduction_mw']=reduction
    r['tariff_timestamp_kst'] = raw.tariff_timestamp_kst; r['price_krw_per_kwh']=prices
    ess_delta = (r.ess_discharge_mw-r.ess_charge_mw)-(raw.ess_discharge_mw-raw.ess_charge_mw)
    tes_delta = (r.tes_discharge_mw_th-raw.tes_discharge_mw_th)*coeff-(r.tes_charge_mw_th-raw.tes_charge_mw_th)*co['increase_mwe_per_mwth']
    r['additional_ess_pcc_reduction_mw'] = ess_delta; r['additional_tes_pcc_reduction_mw'] = tes_delta
    np.testing.assert_allclose(ess_delta+tes_delta,reduction,rtol=0,atol=1e-7)
    money = 1000*dt*(p@prices+r.ess_discharge_mw.sum()*wear); add=money-econ['total_krw']
    credited=1000*dt*np.clip(reduction[ids],0,target).sum(); actual=1000*dt*reduction[ids].sum()
    assert abs(money-witness['metrics']['total_cost_krw']) < .01
    r['max_extra_from_full_ports_mw'] = (baseline-np.maximum(0,p0-ess-coeff*ports))
    rc = raw.iloc[lim]; wc = r.iloc[lim]
    cert.update(head_mva=32., event=event, grid=grid, physical_witness_passed=audit['passed'],
        minimum_delivered_mw=float(reduction[ids].min()), actual_kwh=actual,credited_kwh=credited,
        cost_of_max_service_krw=money,baseline_cost_krw=econ['total_krw'],added_cost_krw=add,
        event_ess_delta_kwh=float(1000*dt*ess_delta.iloc[ids].sum()),event_tes_delta_kwh=float(1000*dt*tes_delta.iloc[ids].sum()),
        electricity_delta_krw=float(1000*dt*np.dot(p-baseline,prices)),wear_delta_krw=float(1000*dt*(r.ess_discharge_mw-raw.ess_discharge_mw).sum()*wear),
        break_even_krw_per_kwh=add/credited,solver=witness['solver'],polishing=polish_traces,
        ess_terminal_soc=float(r.ess_soc_end.iloc[-1]),tes_terminal_soc=float(r.tes_soc_end.iloc[-1]),
        limiting_bin=dict(index=lim,start_kst=str(rc.tariff_timestamp_kst),end_kst=str(raw.tariff_timestamp_kst.iloc[lim+1]),
            no_storage_pcc_mw=float(p0[lim]),reference_pcc_mw=float(baseline[lim]),service_pcc_mw=float(p[lim]),
            ess_max_mw=ess,ess_reference_discharge_mw=float(rc.ess_discharge_mw),ess_service_discharge_mw=float(wc.ess_discharge_mw),
            tes_max_mw_th=float(ports[lim]),tes_reference_discharge_mw_th=float(rc.tes_discharge_mw_th),tes_service_discharge_mw_th=float(wc.tes_discharge_mw_th),
            tes_pcc_relief_per_mw_th=coeff,tes_extra_relief_from_reference_mw=float((ports[lim]-rc.tes_discharge_mw_th)*coeff)))
    OUT.mkdir(parents=True,exist_ok=True)
    r.to_csv(OUT/'witness_and_ac_5min.csv',index=False,encoding='utf-8-sig')
    r.iloc[ids].to_csv(OUT/'event_witness.csv',index=False,encoding='utf-8-sig')
    paths=[Path(__file__).resolve(),event_file,base/'run_manifest.json',base/'summary.json',base/'schedule_and_ac_5min.csv',
        ROOT/'experiments/cooling_flex_service_v1/capacity.py',ROOT/'experiments/cooling_economic_dispatch_wallclock_v1/refined.py',cap_file]
    dump(OUT/'source_hashes.json',{p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    dump(OUT/'witness_audit.json',audit);dump(OUT/'certificate.json',cert)
    print(cert['feasible_lower_mw'],cert['upper_mw'],add,add/credited,grid['violation_intervals'],flush=True)


if __name__ == '__main__':
    main()
