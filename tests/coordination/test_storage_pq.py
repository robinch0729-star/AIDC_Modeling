import copy
import math
import numpy as np
import pytest
from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.interface.storage_pq import pcc_from_ports, instantaneous_bounds
from aidc.coordination.dso.storage_limits import calculate_storage_limits


def fixture():
    candidate=read(ROOT/'configs/pcc_tes_operating_candidate_v1.json')
    legacy=read(ROOT/candidate['legacy_config'])
    cfg=read(ROOT/'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    rows=[dict(it_mw=17.,fan_mw=.5,water_pump_mw=.15,chiller_mw_th=18.)]
    return rows,candidate['tes'],legacy,cfg['ess']


def test_ess_does_not_reduce_facility_q():
    p,q=pcc_from_ports([25.],[0.],[1.],.98)
    assert p[0]==24 and q[0]==pytest.approx(25*math.tan(math.acos(.98)))
    assert q[0] != pytest.approx(24*math.tan(math.acos(.98)))


def test_charging_also_does_not_raise_facility_q():
    p,q=pcc_from_ports([25.],[1.],[0.],.98)
    assert p[0]==26 and q[0]==pytest.approx(25*math.tan(math.acos(.98)))


@pytest.mark.parametrize('args', [([25],[1],[1],.98),([25],[0],[0],0),([25],[0,0],[0],.98),([1],[0],[2],.98)])
def test_invalid_ports(args):
    with pytest.raises(ValueError): pcc_from_ports(*args)


def test_bounds_cover_tes_and_ess_ports():
    from aidc.facility.tes_flexibility import pcc_from_thermal
    rows,tc,l,ec=fixture()
    b=instantaneous_bounds(rows,tc,l,ec)[0]
    for qc,qd in [(0,0),(3,0),(0,3),(1,0),(0,1)]:
        f=pcc_from_thermal(rows[0],qc,qd,l,5,tc['pump_mw_per_mw_th'])['pcc_mw']
        for c,d in [(0,0),(1,0),(0,1)]:
            p,q=pcc_from_ports([f],[c],[d])
            assert b['p_min_mw']-1e-10<=p[0]<=b['p_max_mw']+1e-10
            assert b['q_min_mvar']-1e-10<=q[0]<=b['q_max_mvar']+1e-10


def test_chiller_headroom_restricts_tes_charging():
    rows,tc,l,ec=fixture()
    rows[0]['chiller_mw_th']=25.9
    b=instantaneous_bounds(rows,tc,l,ec)[0]
    assert b['tes_max_charge_mw_th']==pytest.approx(.1/1.01)


def test_low_heat_restricts_discharge():
    rows,tc,l,ec=fixture()
    rows[0]['chiller_mw_th']=.2
    b=instantaneous_bounds(rows,tc,l,ec)[0]
    assert b['tes_max_discharge_mw_th']==pytest.approx(.2/.99)


def test_binding_time_varying_cap_activates_ess_without_q_support():
    """Synthetic plumbing test, not a changed real-network scenario."""
    from aidc.coordination.aidc.ess_tes_scheduler import solve_joint_schedule
    rows,tc,l,ec=fixture()
    rows=rows*24
    bounds=instantaneous_bounds(rows,tc,l,ec)
    p0=np.array([b['no_storage_pcc_mw'] for b in bounds])
    caps=p0+np.r_[np.full(12,-.5),np.full(12,1.)]
    result=solve_joint_schedule(rows,caps,tc,l,ec,use_tes=False,time_limit_s=15)
    assert result['feasible'] and result['optimal']
    s=result['schedule']
    p,q=pcc_from_ports(p0,s['ess_charge_mw'],s['ess_discharge_mw'])
    assert np.max(p-caps)<1e-7
    assert np.sum(s['ess_discharge_mw'])/12 >= .5-1e-7
    np.testing.assert_allclose(q,p0*math.tan(math.acos(.98)),atol=1e-12)
    assert abs(s['ess_energy_mwh'][-1]-s['ess_energy_mwh'][0])<1e-7


STAMP=['2024-05-12T00:05:00+00:00']
BOUND=[dict(q_min_mvar=4.,q_max_mvar=6.,p_min_mw=20.,p_max_mw=27.)]
SEARCH=dict(upper_mw=50.,coarse_step_mw=5.,tolerance_mw=.001)


def test_upper_q_candidate_cap_with_mesh():
    def evaluate(alpha,p,q):
        ok=p+q<=40
        return dict(converged=True,feasible=ok,head_overloaded=not ok)
    r=calculate_storage_limits(evaluate,[1],STAMP,BOUND,search=SEARCH)
    b=r['rows'][0]
    assert 33.998<=b['pcc_upper_mw']<34
    assert b['pq_mesh_passed'] and r['requires_dispatch_ac_replay']
    assert not r['continuous_pq_envelope_proven']


def test_lower_q_overvoltage_is_not_ignored():
    def evaluate(alpha,p,q):
        return dict(converged=True,feasible=p+q<=40 and q>=5,
                    head_overloaded=p+q>40,over_voltage_buses=[1] if q<5 else [])
    with pytest.raises(RuntimeError,match='mesh failed'):
        calculate_storage_limits(evaluate,[1],STAMP,BOUND,search=SEARCH)


def test_nonconvergence_not_exported_as_zero_cap():
    with pytest.raises(RuntimeError,match='Non-bounded|non-bounded'):
        calculate_storage_limits(lambda a,p,q:dict(converged=False,feasible=False),[1],STAMP,BOUND,search=SEARCH)


@pytest.mark.parametrize('kwargs', [dict(scales=[-1]),dict(timestamps=['2024-05-12T00:05:00']),
    dict(q_fractions=[.5,1]),dict(numerical_margin_mw=-1)])
def test_invalid_limit_inputs(kwargs):
    args=dict(evaluate=lambda a,p,q:dict(converged=True,feasible=p<30,head_overloaded=p>=30),
        scales=[1],timestamps=STAMP,bounds=BOUND,search=SEARCH)
    args.update(kwargs)
    with pytest.raises(ValueError): calculate_storage_limits(**args)
