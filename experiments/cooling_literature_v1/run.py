"""Versioned cooling revision: unchanged IT; new literature-derived auxiliaries.

Creates an actual regenerated no-storage facility baseline, not a patch of old
PCC arrays. Storage/grid validation is a separate reproducible runner.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read, dump, sha
from aidc.facility.pcc_cooling_tes import simulate, aggregate, summarize
from aidc.facility.tes_flexibility import pcc_from_thermal, marginal_pcc_coefficients

OUT = ROOT/'outputs/cooling_literature_v1'
CONFIG = ROOT/'configs/pcc_cooling_literature_v1.json'


def summarize_frame(frame, cfg):
    result = summarize(frame,cfg,False)
    result['chiller_peak_10s_mw_th'] = float(frame.chiller_mw_th.max())
    result['fan_peak_10s_mw'] = float(frame.fan_mw.max())
    result['pump_to_it_ratio_of_means_pct'] = float(100*frame.water_pump_mw.mean()/frame.it_mw.mean())
    result['max_fan_flow_fraction_of_reference'] = float(frame.coil_mw_th.max()/cfg['plant']['design_cooling_mw_th'])
    return result


def save_frame(name, frame, cfg):
    five = aggregate(frame,cfg)
    block=cfg['report_step_s']//cfg['internal_step_s']
    groups=np.arange(len(frame))//block
    five['chiller_max_mw_th']=frame.groupby(groups).chiller_mw_th.max()
    five['chiller_min_mw_th']=frame.groupby(groups).chiller_mw_th.min()
    five['time_h']=five.time_s/3600
    five.to_csv(OUT/f'{name}_5min.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(OUT/f'{name}_10s.npz',data=frame.to_numpy(float))
    dump(OUT/f'{name}_columns.json',list(frame.columns))
    return five


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-ambient',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'baseline_summary.json').exists():
        raise FileExistsError('Completed baseline exists. Preserve it; use a new study version for changes.')
    start=time.perf_counter()
    cfg=read(CONFIG)
    oldcfg=read(ROOT/'configs/pcc_cooling_tes_candidate_v1.json')
    protected=[ROOT/cfg['it_input'],ROOT/'configs/pcc_cooling_tes_candidate_v1.json',
        ROOT/'outputs/pcc_cooling_tes_candidate_v1/internal_profiles.npz',
        ROOT/'configs/ess_tes_pcc_scheduling_v3_eta90.json',
        ROOT/'configs/ieee33_storage_coordination_v1.json',
        ROOT/'configs/pcc_tes_operating_candidate_v1.json']
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    with np.load(ROOT/cfg['it_input']) as data:
        raw=data['it_power_mw'][cfg['it_seed_index']].copy()
    assert raw.ndim==1 and len(raw)==1438*300
    it=raw.reshape(-1,cfg['internal_step_s']).mean(axis=1)
    old=simulate(it,oldcfg,False)
    old_columns=read(ROOT/'outputs/pcc_cooling_tes_candidate_v1/internal_columns.json')
    with np.load(ROOT/'outputs/pcc_cooling_tes_candidate_v1/internal_profiles.npz') as data:
        frozen=data['no_tes']
    np.testing.assert_allclose(old[old_columns].to_numpy(),frozen,rtol=0,atol=1e-10)
    old5=save_frame('legacy',old,oldcfg)
    print('Legacy calculation reproduced.',flush=True)
    new=simulate(it,cfg,False)
    new5=save_frame('baseline',new,cfg)
    # Existing TES/scheduler kernels use the same now-derived condenser factor.
    recon=np.array([pcc_from_thermal(r,0.,0.,cfg,cfg['plant']['cop'],.01)['pcc_mw']
                    for r in new5.to_dict('records')])
    np.testing.assert_allclose(recon,new5.pcc_mw,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(new.it_mw,old.it_mw)
    old_summary=summarize_frame(old,oldcfg)
    new_summary=summarize_frame(new,cfg)
    for label,result in [('legacy',old_summary),('literature',new_summary)]:
        if not result['feasible_within_declared_checks']:
            raise RuntimeError(f'{label} facility is infeasible; do not schedule a silently capped thermal load')
        if result['thermal_control_shortfall_mwh_th']>1e-6:
            raise RuntimeError(f'{label} unserved thermal control demand')
    checks=dict(legacy_reproduced=True,it_unchanged=True,
        original_inputs_unchanged=all(sha(ROOT/p)==h for p,h in before.items()),
        thermal_and_electrical_balances=max(new_summary['max_abs_balances'].values())<1e-8,
        no_thermal_shortfall=new_summary['thermal_control_shortfall_mwh_th']<1e-6,
        scheduling_baseline_reconstruction=True,
        fan_not_extrapolated_above_reference=new_summary['max_fan_flow_fraction_of_reference']<=1)
    result=dict(version='cooling_literature_v1',intervals=len(new5),duration_h=len(new5)/12,
        old=old_summary,new=new_summary,
        delta=dict(pcc_mean_mw=new_summary['pcc_mean_mw']-old_summary['pcc_mean_mw'],
            pcc_peak_mw=new_summary['pcc_5min_peak_mw']-old_summary['pcc_5min_peak_mw'],
            pcc_peak_pct=100*(new_summary['pcc_5min_peak_mw']/old_summary['pcc_5min_peak_mw']-1)),
        tes_marginal_pcc_coefficients=marginal_pcc_coefficients(cfg,cfg['plant']['cop'],.01),
        checks=checks,passed=all(checks.values()),runtime_s=time.perf_counter()-start)
    dump(OUT/'config_snapshot.json',cfg)
    dump(OUT/'baseline_summary.json',result)
    dump(OUT/'protected_inputs.json',before)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    if not result['passed']: raise RuntimeError('Baseline verification failed')
    if not args.skip_ambient:
        tud=read(OUT/'tud_indirect_source.json')
        observed=pd.read_csv(OUT/'tud_indirect_inputs_1h.csv')
        # Direct chronological mapping by elapsed time, not by mismatched calendar labels.
        selected=observed.ambient_temperature_c.to_numpy(float)[:120]
        ambient=selected[np.arange(len(it))*cfg['internal_step_s']//3600]
        weather=simulate(it,cfg,False,ambient_c=ambient)
        weather5=save_frame('tud_ambient',weather,cfg)
        weather_summary=summarize_frame(weather,cfg)
        indirect=dict(source=tud,facility=weather_summary,
            delta_from_fixed30c=dict(pcc_mean_mw=float((weather5.pcc_mw-new5.pcc_mw).mean()),
                maximum_absolute_pcc_change_mw=float((weather5.pcc_mw-new5.pcc_mw).abs().max())),
            pump_scale_comparison_pct=dict(tud_8_pumps=tud['ratio_of_sample_means_pct'],
                old_aidc=old_summary['pump_to_it_ratio_of_means_pct'],
                literature_aidc=new_summary['pump_to_it_ratio_of_means_pct']),
            no_empirical_fit=True,no_parameter_tuning_to_tud=True,
            ambient_affects='Room envelope UA*(Tout-Troom) only. COP and tower coefficient do not depend on weather.',
            thermal_validation_claim=False,
            grid_revalidation_scope='Fixed 30C revised baseline only. TUD ambient case is a facility-only sensitivity.')
        dump(OUT/'tud_indirect_summary.json',indirect)
        print('TUD indirect scenario complete.',flush=True)
    paths=[CONFIG,Path(__file__),ROOT/'src/aidc/facility/cooling_literature.py',
        ROOT/'src/aidc/facility/pcc_cooling_tes.py',ROOT/'src/aidc/facility/tes_flexibility.py']
    dump(OUT/'baseline_manifest.json',dict(sources={str(p):sha(p) for p in paths},
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='baseline_manifest.json'},
        original_inputs_unchanged=all(sha(ROOT/p)==h for p,h in before.items())))


if __name__=='__main__': main()
