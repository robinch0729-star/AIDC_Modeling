"""Tests of independent saved-result review, without running optimization."""
import copy
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('tud_verify',Path(__file__).with_name('verify.py'))
v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)


def fixture():
    p=v.OUT/'grid/baseline/head_40'
    return v.read(p/'dispatch_job.json'),v.read(p/'dispatch_joint.json'),v.read(p/'joint_actual_ac.json'),pd.read_csv(p/'limits_5min.csv')


def test_saved_joint_passes_arithmetic_review():
    job,s,ac,limits=fixture()
    assert v.audit_schedule(job,s,ac,limits,True,head_limit_mva=40)['passed']


def test_erroneous_ess_reactive_supply_is_detected():
    job,s,ac,limits=fixture()
    ac=copy.deepcopy(ac); ac[0]['pcc_q_mvar']-=.1
    result=v.audit_schedule(job,s,ac,limits,True,head_limit_mva=40)
    assert not result['passed']
    assert not result['checks']['ac_input_q_mvar']


def test_absent_tes_is_not_required_to_restore_50_percent():
    job,s,ac,limits=fixture(); n=len(job['base_rows'])
    p=v.OUT/'grid/baseline/head_40'
    ac=v.read(p/'no_storage_actual_ac.json')
    s=copy.deepcopy(s)
    p0=np.asarray(s['schedule']['no_storage_pcc_mw'])
    for key in ('tes_charge_mw_th','tes_discharge_mw_th','ess_charge_mw','ess_discharge_mw'):
        s['schedule'][key]=[0.]*n
    s['schedule']['ess_energy_mwh']=[2.]*(n+1)
    s['schedule']['tes_energy_mwh_th']=[0.]*(n+1)
    s['schedule']['pcc_mw']=p0.tolist()
    s['metrics'].update(pcc_energy_mwh=float(p0.sum()/12),ess_discharge_energy_mwh=0.,tes_discharge_energy_mwh_th=0.,tes_standby_loss_mwh_th=0.)
    result=v.audit_schedule(job,s,ac,limits,False,head_limit_mva=40)
    assert result['passed']
    assert result['tes_soc_min'] is None
    s['schedule']['tes_energy_mwh_th'][0]=5.
    assert not v.audit_schedule(job,s,ac,limits,False,head_limit_mva=40)['passed']
