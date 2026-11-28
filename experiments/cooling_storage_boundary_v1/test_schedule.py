"""Tests for the explicit 10 s extrema-derived bounds in the 5 min MILP."""
import ast
import numpy as np
import pytest

from aidc.common.io import read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.bounded_ess_tes_scheduler import solve_joint_schedule
from aidc.coordination.aidc.ess_tes_scheduler import solve_joint_schedule as legacy_solve
from aidc.facility.tes_flexibility import pcc_from_thermal


def problem():
    model=read(ROOT/"configs/pcc_cooling_literature_v1.json")
    storage=read(ROOT/"configs/ess_tes_pcc_scheduling_v3_eta90.json")
    tes=read(ROOT/"configs/pcc_tes_operating_candidate_v1.json")["tes"]
    rows=[dict(it_mw=17.,fan_mw=.5,water_pump_mw=.15,chiller_mw_th=18.) for _ in range(6)]
    p=pcc_from_thermal(rows[0],0.,0.,model,storage["cop"],tes["pump_mw_per_mw_th"])["pcc_mw"]
    return dict(base_rows=rows,pcc_upper_mw=[p-.15,p+1,p+1,p+1,p+1,p+1],
                tes_config=tes,legacy=model,ess_config=storage["ess"],use_ess=False)


@pytest.mark.parametrize("ceilings",[[1], [1,1,1,1,1,float("nan")], [-.01]*6, [3.01]*6])
def test_invalid_ceilings(ceilings):
    with pytest.raises(ValueError,match="per-bin"):
        solve_joint_schedule(**problem(),tes_charge_upper_mw_th=ceilings)


def test_discharge_ceiling_is_constraint_not_after_the_fact_check():
    p=problem()
    normal=solve_joint_schedule(**p)
    assert normal["optimal"] and normal["metrics"]["tes_discharge_energy_mwh_th"]>0
    impossible=solve_joint_schedule(**p,tes_discharge_upper_mw_th=[0,3,3,3,3,3])
    assert impossible["status"]=="infeasible" and not impossible["feasible"]


def test_no_recharge_can_make_terminal_state_infeasible():
    p=problem()
    assert solve_joint_schedule(**p,tes_charge_upper_mw_th=[0]*6)["status"]=="infeasible"


def test_full_ratings_preserve_old_problem_and_disabled_device():
    p=problem()
    normal=legacy_solve(**p)
    explicit=solve_joint_schedule(**p,tes_charge_upper_mw_th=[3]*6,tes_discharge_upper_mw_th=[3]*6)
    assert explicit["status"]==normal["status"]=="optimal"
    assert abs(explicit["metrics"]["pcc_energy_mwh"]-normal["metrics"]["pcc_energy_mwh"])<1e-8
    assert explicit["checks"]["disabled_devices_absent"]
    np.testing.assert_array_equal(explicit["schedule"]["ess_energy_mwh"],[0]*7)


def test_frozen_kernel_and_only_intended_solver_changes():
    base=ROOT/"src/aidc/coordination/aidc"
    original_path=base/"ess_tes_scheduler.py"
    assert sha(original_path)=="ecbf987a79e087e9a75eab7d21451ec46d4f22ee1f470c5fa4d942b973c93c8c"
    old=ast.parse(original_path.read_text(encoding="utf-8"))
    new=ast.parse((base/"bounded_ess_tes_scheduler.py").read_text(encoding="utf-8"))
    f=next(n for n in new.body if getattr(n,"name",None)=="solve_joint_schedule")
    g=next(n for n in old.body if getattr(n,"name",None)=="solve_joint_schedule")
    assert [a.arg for a in f.args.kwonlyargs]==["tes_charge_upper_mw_th","tes_discharge_upper_mw_th"]
    assert all(isinstance(n,ast.Constant) and n.value is None for n in f.args.kw_defaults)
    f.args.kwonlyargs.clear()
    f.args.kw_defaults.clear()
    f.body[0]=g.body[0]  # documentation of new options
    changes=[s for s in f.body if isinstance(s,ast.For) and
             any(isinstance(node,ast.Name) and node.id=="tes_charge_upper_mw_th" for node in ast.walk(s.iter))]
    assert len(changes)==1
    f.body.remove(changes[0])
    assert ast.dump(new)==ast.dump(old)
