"""Small AC integration and independent-replay regression checks."""
import copy
import numpy as np
from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.experiment_runner import load_experiment_module
from aidc.coordination.interface.storage_pq import instantaneous_bounds
from aidc.coordination.dso.storage_limits import calculate_storage_limits
from aidc.coordination.aidc.experiment_adapter import solve
from aidc.grid.pcc_capacity import ACOperatingPoint
from aidc.grid import time_varying as tv


def models():
    cfg=read(ROOT/'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    candidate=read(ROOT/cfg['candidate_config'])
    legacy=read(ROOT/candidate['legacy_config'])
    rows=[dict(it_mw=17.,fan_mw=.5,water_pump_mw=.15,chiller_mw_th=18.)]*24
    return rows,candidate['tes'],legacy,cfg


def test_real_grid_storage_bound_and_nr_agree():
    rows,tc,legacy,cfg=models()
    _,ref=tv.read_config()
    net=tv.build_network(ref,'reference'); bg=net.load.index.copy()
    idx=tv.previous.core.add_aidc(net,2,0,.98)
    ev=ACOperatingPoint(net,bg,idx,40)
    bounds=instantaneous_bounds(rows[:1],tc,legacy,cfg['ess'])
    result=calculate_storage_limits(ev,[1.],['2024-05-12T00:05:00+00:00'],bounds,
        search=dict(upper_mw=50,coarse_step_mw=5,tolerance_mw=.001),q_fractions=[0,.5,1])
    r=result['rows'][0]
    assert r['pcc_upper_mw']>bounds[0]['p_max_mw']
    bfs=ev(1.,r['pcc_upper_mw'],r['q_max_mvar'])
    v=net.res_bus.vm_pu.to_numpy().copy()
    nr=tv.previous.core.solve(net,head_limit_mva=40,bus_label=2)
    assert bfs['feasible'] and nr['feasible']
    np.testing.assert_allclose(v,net.res_bus.vm_pu.to_numpy(),atol=1e-6,rtol=0)


def test_independent_audit_accepts_schedule_and_detects_tampering():
    rows,tc,legacy,cfg=models()
    bounds=instantaneous_bounds(rows,tc,legacy,cfg['ess'])
    caps=np.array([b['no_storage_pcc_mw']+5 for b in bounds])
    solution=solve(rows,caps,tc,legacy,cfg,dict(use_ess=True,use_tes=True))
    assert solution['feasible']
    study=load_experiment_module('run_ieee33_storage_coordination_v1')
    audit,*_=study.independent_schedule_audit(rows,caps,solution,tc,legacy,cfg,bounds,.98)
    assert audit['passed']
    bad=copy.deepcopy(solution); bad['schedule']['ess_energy_mwh'][3]+=.1
    audit,*_=study.independent_schedule_audit(rows,caps,bad,tc,legacy,cfg,bounds,.98)
    assert not audit['passed']
    bad=copy.deepcopy(solution); bad['schedule']['pcc_mw'][3]+=.1
    audit,*_=study.independent_schedule_audit(rows,caps,bad,tc,legacy,cfg,bounds,.98)
    assert not audit['passed']
