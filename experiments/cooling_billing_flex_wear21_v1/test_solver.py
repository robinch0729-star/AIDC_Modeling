"""Small, independently priced regression checks of joint demand/service terms."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.economic_ess_tes_scheduler import solve_economic_schedule
from aidc.facility.tes_flexibility import pcc_from_thermal

spec=importlib.util.spec_from_file_location('combined_solver_test',Path(__file__).with_name('combined_solver.py'))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


def case(reward,minimum=0.,floor=50.):
    n=12
    model=read(ROOT/'configs/pcc_cooling_literature_v1.json')
    storage=read(ROOT/'configs/ess_tes_pcc_scheduling_v3_eta90.json')
    tes=read(ROOT/'configs/pcc_tes_operating_candidate_v1.json')['tes']
    rows=[dict(it_mw=17.,fan_mw=.5,water_pump_mw=.15,chiller_mw_th=18.) for _ in range(n)]
    p0=np.array([pcc_from_thermal(r,0,0,model,5.,tes['pump_mw_per_mw_th'])['pcc_mw'] for r in rows])
    blocks=np.arange(n).reshape(-1,3)
    with mod.billing_firm_service(blocks,floor,9810.,p0,np.full(n,50.),0,3,minimum,.2,reward,1/12) as ev:
        sol=solve_economic_schedule(rows,np.full(n,50.),tes,model,storage['ess'],use_tes=False,
            dt_h=1/12,cop=5.,prices_krw_per_kwh=100.,degradation_krw_per_kwh=21.)
    assert sol['optimal'] and all(sol['checks'].values())
    p=np.array(sol['schedule']['pcc_mw'])
    q=ev['accepted_mw']
    assert np.min(p0[:3]-p[:3])>=q-1e-8
    assert np.max(abs(np.array(sol['schedule']['ess_charge_mw'])*sol['schedule']['ess_discharge_mw']))<1e-10
    meter=max(p[blocks].mean(axis=1))
    assert ev['demand_charge_krw']==pytest.approx(max(floor,meter)*9810*1000)
    assert ev['revenue_krw']==pytest.approx(q*.25*1000*reward)
    physical=sol['metrics']['total_cost_krw']
    total=physical+ev['demand_charge_krw']-ev['revenue_krw']
    reconstructed=(sol['solver']['objective_constant_krw']+floor*9810*1000
                   +ev['net_objective_excluding_constants_krw'])
    assert total==pytest.approx(reconstructed,abs=.001)
    assert ev['absolute_gap_krw']<=.02
    return q


def test_zero_price_declines_costly_service():
    assert case(0.)==pytest.approx(0.,abs=1e-8)


def test_high_price_accepts_capped_service():
    assert case(1000.)==pytest.approx(.2)


def test_fixed_request_and_binding_demand_accounting():
    assert case(0.,minimum=.2,floor=1.)==pytest.approx(.2)
