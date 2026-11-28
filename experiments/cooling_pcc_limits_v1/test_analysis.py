"""Unit tests for isolated PCC-cap refresh; no expensive grid sweep."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("_new_cooling_caps_tests",HERE/"run.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def config():
    return dict(version="test",expected_intervals=1438,step_s=300,facility_lagging_pf=.98,
                ess_reactive_power_mvar=0,head_limits_mva=[40,32.5,30,29.5],
                output_dir="outputs/cooling_pcc_limits_v1",background_scenario="peak_preserved",
                search=dict(upper_mw=50,coarse_step_mw=5,tolerance_mw=.001),
                numerical_margin_mw=.001,q_fractions=[0,.5,1])


def sample():
    base=m.ROOT/"outputs/cooling_operating_sensitivity_v1/baseline"
    frame=pd.read_csv(base/"baseline_5min.csv").iloc[:2].copy()
    model,storage,tes=[m.read(base/n) for n in ("model_config_snapshot.json","storage_config_snapshot.json","tes_config_snapshot.json")]
    return frame,model,storage,tes


def test_valid_config():
    assert m.validate_config(config()).name=="cooling_pcc_limits_v1"


@pytest.mark.parametrize("key,value",[("facility_lagging_pf",.95),("ess_reactive_power_mvar",1),
    ("expected_intervals",100),("step_s",60),("background_scenario","mean_preserved"),
    ("output_dir","outputs"),("head_limits_mva",[25]),("head_limits_mva",[40,40]),("q_fractions",[.5,1])])
def test_invalid_config(key,value):
    c=config();c[key]=value
    with pytest.raises(ValueError):m.validate_config(c)


def test_ten_second_headroom_tightening():
    frame,model,storage,tes=sample()
    frame["chiller_max_mw_th"]=25.5
    rows=m.held_port_bounds(frame,model,storage,tes)
    assert np.isclose(rows[0]["tes_max_charge_mw_th"],.5/1.01)
    assert rows[0]["tes_max_discharge_mw_th"]==3
    assert rows[0]["q_max_mvar"]>rows[0]["q_min_mvar"]
    assert rows[0]["chiller_max_10s_mw_th"]==25.5


def test_discharge_uses_minimum_inner_load():
    frame,model,storage,tes=sample()
    frame["chiller_min_mw_th"]=.99
    rows=m.held_port_bounds(frame,model,storage,tes)
    assert np.isclose(rows[0]["tes_max_discharge_mw_th"],1.)


def test_ess_fixed_q_not_net_pcc_pf():
    frame,model,storage,tes=sample()
    joint=m.held_port_bounds(frame,model,storage,tes)
    frozen=copy.deepcopy(joint)
    fixed=m.fixed_q_bounds(joint,storage["ess"])
    assert joint==frozen
    row=fixed[0];p=row["no_storage_pcc_mw"]
    assert row["q_min_mvar"]==row["q_max_mvar"]==p*m.facility_tangent(.98)
    assert row["p_min_mw"]==p-1
    assert row["q_min_mvar"]!=row["p_min_mw"]*m.facility_tangent(.98)


@pytest.mark.parametrize("bad",["extrema","missing","cop","negative","capacity","reconstruction"])
def test_bad_facility_inputs_rejected(bad):
    frame,model,storage,tes=sample()
    if bad=="extrema":frame["chiller_min_mw_th"]=25.
    if bad=="missing":frame=frame.drop(columns="chiller_min_mw_th")
    if bad=="cop":storage["cop"]=5.55
    if bad=="negative":frame.loc[0,"it_mw"]=-1
    if bad=="capacity":frame["chiller_max_mw_th"]=27.
    if bad=="reconstruction":frame["pcc_mw"]+=.1
    with pytest.raises(ValueError):m.held_port_bounds(frame,model,storage,tes)


def test_cap_gap_distinct_from_physical_ac_violation():
    rows=[dict(pcc_upper_mw=25.,q_min_mvar=4.,q_max_mvar=5.,
               limiting_constraints=["head_apparent_power"],pq_mesh_passed=True),
          dict(pcc_upper_mw=26.,q_min_mvar=4.,q_max_mvar=5.,
               limiting_constraints=["line_current"],pq_mesh_passed=True)]
    s=m.cap_summary(rows,[26.,25.])
    assert s["baseline_cap_exceedance_intervals"]==1
    assert s["baseline_cap_exceedance_h"]==1/12
    assert s["minimum_baseline_headroom_mw"]==-1
    assert "violation_h" not in s
    assert s["limiting_constraints"]=={"head_apparent_power":1,"line_current":1}


def test_cap_summary_alignment_rejected():
    with pytest.raises(ValueError):m.cap_summary([dict(pcc_upper_mw=25.)],[20.,21.])
