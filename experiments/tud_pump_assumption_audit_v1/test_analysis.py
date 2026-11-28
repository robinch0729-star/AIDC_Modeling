"""Invariants for the isolated TUD behavioral audit."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC=importlib.util.spec_from_file_location("tud_assumption_run",Path(__file__).with_name("run.py"))
M=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def synthetic_frame():
    n=24*31
    t=np.arange(n,dtype=float)
    data=pd.DataFrame({"time":pd.date_range("2025-03-01",periods=n,freq="h")})
    cfg=M.config()
    for i,g in enumerate(cfg["groups"]):
        data[f"{g}_it_mw"]=(i+1)*(.5+.2*np.sin(t/20))
        data[f"{g}_pump_kw"]=(i+2)*data[f"{g}_it_mw"]
        for c in cfg["groups"][g]["temperature_columns"]:
            data[c]=35+.2*np.cos(t/15+i)
    data["total_it_mw"]=sum(data[f"{g}_it_mw"] for g in cfg["groups"])
    data["total_pump_kw"]=sum(data[f"{g}_pump_kw"] for g in cfg["groups"])
    data["internal_heat_kw_th"]=100+20*np.sin(t/23)
    return data,cfg


def test_proportional_truth_has_zero_error():
    data,cfg=synthetic_frame()
    result,*_=M.run_fold(data,cfg,cfg["folds"][0])
    p=result.loc[result.model=="proportional"]
    np.testing.assert_allclose(p.observed_kw,p.predicted_kw,atol=1e-12)
    c=result.loc[(result.model=="constant")&(result.group=="capella")]
    assert M.metric(c.observed_kw,c.predicted_kw)["mae_kw"]>0


def test_constant_truth_has_zero_error():
    data,cfg=synthetic_frame()
    for i,g in enumerate(cfg["groups"]):
        data[f"{g}_pump_kw"]=i+2.
    data["total_pump_kw"]=sum(data[f"{g}_pump_kw"] for g in cfg["groups"])
    result,*_=M.run_fold(data,cfg,cfg["folds"][0])
    p=result.loc[result.model=="constant"]
    np.testing.assert_allclose(p.observed_kw,p.predicted_kw,atol=1e-12)


def test_future_targets_do_not_change_predictions_references_or_thresholds():
    data,cfg=synthetic_frame()
    a=M.run_fold(data,cfg,cfg["folds"][0])
    changed=data.copy()
    for g in list(cfg["groups"])+["total"]:
        changed.loc[changed.time>=pd.Timestamp("2025-03-13"),f"{g}_pump_kw"]=-999.
    b=M.run_fold(changed,cfg,cfg["folds"][0])
    np.testing.assert_array_equal(a[0].predicted_kw,b[0].predicted_kw)
    assert a[1]==b[1] and a[2]==b[2] and a[3]==b[3]


def test_future_contexts_change_labels_not_thresholds_or_predictions():
    data,cfg=synthetic_frame()
    a=M.run_fold(data,cfg,cfg["folds"][0])
    changed=data.copy()
    changed.loc[changed.time>=pd.Timestamp("2025-03-13"),["t01_c","t02_c","t03_c","t04_c","internal_heat_kw_th"]]=999.
    b=M.run_fold(changed,cfg,cfg["folds"][0])
    np.testing.assert_array_equal(a[0].predicted_kw,b[0].predicted_kw)
    assert a[2]==b[2] and a[3]==b[3]
    allstrata=pd.DataFrame(b[-1])
    assert (allstrata.loc[allstrata.bin=="low","n"]==0).all()
    assert (allstrata.loc[allstrata.bin=="low","sparse"]).all()


def test_threshold_ties_and_boundaries_are_exhaustive():
    assert M.bands([0,1,1.5,2,3],(1,2)).tolist()==["low","low","middle","middle","high"]
    assert M.bands([0,1,2],(1,1)).tolist()==["low","low","high"]


def test_zero_variance_r2_and_empty_metrics_are_not_zero_error_claims():
    assert M.metric([2,2],[2,2])["r2"] is None
    assert M.metric([],[])["mae_kw"] is None
    assert M.correlation([1,1],[2,3]) is None


def test_aggregate_prediction_preserves_group_assignment():
    data,cfg=synthetic_frame()
    part,*_=M.run_fold(data,cfg,cfg["folds"][0])
    for model in M.MODELS:
        p=part.loc[part.model==model]
        total=p.loc[p.group=="total"].set_index("time").predicted_kw
        groups=p.loc[p.group!="total"].groupby("time").predicted_kw.sum()
        np.testing.assert_allclose(total,groups,atol=1e-12)


def test_group_units_dlr_not_split_and_all_channels_count_once():
    cfg=M.config()
    raw=pd.DataFrame({"time":pd.date_range("2025-03-01",periods=3,freq="h")})
    for group,d in cfg["groups"].items():
        for c in d["it_columns"]:
            raw[c]=1e6
        for c in d["pump_columns"]:
            raw[c]=1.
        for c in d["temperature_columns"].values():
            raw[c]=35.
    raw[cfg["thermal_channel"]]=100.
    data,_=M.aggregate_raw(raw,cfg)
    assert data.dlr_it_mw.tolist()==[1,1,1]
    assert data.dlr_pump_kw.tolist()==[4,4,4]
    assert data.alpha_barnard_it_mw.tolist()==[2,2,2]
    assert data.total_it_mw.tolist()==[4,4,4]
    assert data.total_pump_kw.tolist()==[8,8,8]


def test_missing_channel_reading_is_not_silently_zeroed():
    cfg=M.config()
    raw=pd.DataFrame({"time":pd.date_range("2025-03-01",periods=3,freq="h")})
    for d in cfg["groups"].values():
        for c in d["it_columns"]+d["pump_columns"]+list(d["temperature_columns"].values()):
            raw[c]=1.
    raw[cfg["thermal_channel"]]=1.
    raw.loc[1,cfg["groups"]["capella"]["pump_columns"][0]]=np.nan
    with pytest.raises(ValueError,match="Missing/nonfinite"):
        M.aggregate_raw(raw,cfg)


def test_all_context_strata_and_load_cells_retained():
    data,cfg=synthetic_frame()
    *_,conditional=M.run_fold(data,cfg,cfg["folds"][0])
    c=pd.DataFrame(conditional)
    for keys,part in c.groupby(["fold","model","group","context"]):
        assert len(part)==12
        assert set(part.bin)==set(M.BANDS)
        assert set(part.load_band)=={"all",*M.BANDS}
        assert int(part.loc[part.load_band=="all","n"].sum())==144


def test_three_evaluation_periods_disjoint_and_456_labels():
    data,cfg=synthetic_frame()
    allpred=pd.concat([M.run_fold(data,cfg,f)[0] for f in cfg["folds"]])
    assert allpred.time.nunique()==456
    assert not allpred.duplicated(["time","group","model"]).any()
