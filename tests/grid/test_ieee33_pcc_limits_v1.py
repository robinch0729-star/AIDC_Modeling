"""Saved-study verification; never regenerate or mutate historical outputs."""
import math

import numpy as np
import pandas as pd
import pytest

from aidc.common.io import read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.grid import time_varying as tv

OUT = ROOT/'outputs/ieee33_pcc_limits_v1'


@pytest.fixture(scope='module')
def result():
    if not (OUT/'results.json').is_file():
        pytest.skip('Run ieee33_pcc_limits_v1 before saved-output checks')
    return read(OUT/'results.json')


def test_peak_adoption_and_unchanged_profile(result):
    registry=read(ROOT/'configs/grid_testbed_registry.json')
    assert registry['background_baseline_scenario'] == 'peak_preserved'
    assert result['background']['max_mw'] == pytest.approx(3.715)
    source=pd.read_csv(ROOT/'outputs/ieee33_time_varying_background_v1/background_profiles_5min.csv')
    assert result['background']['mean_mw'] == pytest.approx(source.peak_preserved_background_p_mw.mean(), abs=1e-10)
    inputs=pd.read_csv(OUT/'inputs_5min.csv')
    data,_=tv.previous.inputs()
    np.testing.assert_allclose(inputs.no_storage_pcc_mw,data['no_storage_pcc_mw'],atol=1e-12)
    assert len(inputs)==1438
    stamps=pd.to_datetime(inputs.aidc_timestamp_utc)
    assert (stamps.diff().dropna().dt.total_seconds()==300).all()


@pytest.mark.parametrize('role',['reference','comparison'])
def test_full_series_bounds_and_brackets(result,role):
    bundle=read(OUT/f'{role}_limits.json')
    assert bundle['reactive_policy']==dict(mode='fixed_facility_pf',pf=.98)
    assert not bundle['scheduler_ready'] and bundle['unique_background_points']==480
    assert len(bundle['rows'])==1438
    for k,r in enumerate(bundle['rows']):
        assert r['interval']==k and r['status']=='bounded'
        assert r['last_feasible']['feasible'] and not r['first_infeasible']['feasible']
        assert r['last_feasible']['converged'] and r['first_infeasible']['converged']
        assert r['first_infeasible_mw']-r['pcc_upper_mw']<=.001
        assert r['last_feasible']['pcc_q_mvar']==pytest.approx(r['pcc_upper_mw']*math.tan(math.acos(.98)))
    assert result['results'][role]['above_cap_intervals']==0


@pytest.mark.parametrize('role',['reference','comparison'])
def test_actual_operating_checks_use_ess_q_zero(result,role):
    inp=pd.read_csv(OUT/'inputs_5min.csv')
    e=result['storage_rated_envelope']
    for name,delta_p,delta_facility in [
        ('no_storage',0,0),
        ('rated_joint_charge',e['total_charge_e_mw'],e['tes_charge_e_mw']),
        ('rated_joint_discharge',-e['total_discharge_e_mw'],-e['tes_discharge_e_mw'])]:
        rows=read(OUT/f'{role}_{name}.json')
        assert all(r['converged'] and r['feasible'] for r in rows)
        np.testing.assert_allclose([r['pcc_p_mw'] for r in rows],inp.no_storage_pcc_mw+delta_p)
        np.testing.assert_allclose([r['pcc_q_mvar'] for r in rows],
            (inp.no_storage_pcc_mw+delta_facility)*math.tan(math.acos(.98)))


@pytest.mark.parametrize('role',['reference','comparison'])
def test_independent_solver_agreement(result,role):
    rows=read(OUT/f'{role}_solver_crosschecks.json')
    assert len(rows)>=40 and all(r['passed'] for r in rows)
    assert max(r['max_voltage_difference_pu'] for r in rows)<1e-6
    assert result['results'][role]['operations']['no_storage']['historical_replay_max_voltage_difference_pu']<1e-8


def test_preservation_and_no_rescheduling(result):
    assert all(result['verification'].values())
    before=read(OUT/'protected_inputs_before.json')
    assert len(before)>50
    assert all(sha(ROOT/path)==digest for path,digest in before.items())
    assert not result['network_retuned'] and not result['storage_reoptimized']
    assert not result['scheduler_ready']
