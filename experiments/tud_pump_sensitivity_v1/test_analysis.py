"""Independent accounting and data-provenance checks for isolated sensitivity."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('tud_sensitivity_run', HERE/'run.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
ROOT, OUT = analysis.ROOT, analysis.OUT


@pytest.fixture(scope='module')
def inputs():
    cfg=analysis.read(HERE/'config.json')
    legacy=analysis.read(ROOT/cfg['legacy_config'])
    original=pd.DataFrame(np.load(ROOT/cfg['baseline_profiles'])['no_tes'],columns=analysis.read(ROOT/cfg['baseline_columns']))
    return cfg,legacy,original


def test_shape_anchor_and_positive_domain():
    for b in (.592882,.625721,.646189):
        assert analysis.affine_shape([1.],b)[0] == 1.
        assert (analysis.affine_shape([.917,1.168],b)>0).all()
    with pytest.raises(ValueError):
        analysis.affine_shape([0],2)


def test_exact_legacy_reproduction(inputs):
    _,legacy,original=inputs
    rebuilt,_=analysis.rebuild_baseline(original,legacy)
    for c in ('pcc_mw','water_pump_mw','chiller_mw_th','cooling_mw'):
        np.testing.assert_allclose(rebuilt[c],original[c],rtol=0,atol=1e-10)


def test_single_replacement_and_heat_propagation(inputs):
    _,legacy,original=inputs
    rebuilt,_=analysis.rebuild_baseline(original,legacy,.625721)
    delta=rebuilt.water_pump_mw-original.water_pump_mw
    np.testing.assert_allclose(rebuilt.chiller_mw_th-original.chiller_mw_th,delta,rtol=0,atol=1e-13)
    cop=legacy['plant']['cop']; a=legacy['plant']['condenser_pump_mw_per_mw_heat']; b=legacy['plant']['tower_fan_mw_per_mw_heat']
    # Independent derivative includes direct pump electricity and all reject-side effects.
    gain=(1+1/cop+a*(1+1/cop)+b*(1+a)*(1+1/cop))/legacy['electrical']['transformer_efficiency']
    np.testing.assert_allclose(rebuilt.pcc_mw-original.pcc_mw,delta*gain,rtol=0,atol=2e-14)
    for c in ('it_mw','fan_mw','coil_mw_th','room_start_c','room_end_c'):
        np.testing.assert_array_equal(rebuilt[c],original[c])


def test_capacity_guard(inputs):
    _,legacy,original=inputs
    import copy
    bad=copy.deepcopy(legacy); bad['plant']['chiller_capacity_mw_th']=10
    with pytest.raises(ValueError,match='dynamic rerun'):
        analysis.rebuild_baseline(original,bad,.6)


def test_exact_five_minute_aggregation(inputs):
    _,_,original=inputs
    base=pd.read_csv(OUT/'baseline_baseline.csv')
    assert len(base)==1438
    np.testing.assert_allclose(base.it_mw,original.it_mw.to_numpy().reshape(-1,30).mean(1),rtol=0,atol=1e-12)
    np.testing.assert_allclose(base.time_h,np.arange(1438)/12,rtol=0,atol=1e-12)


def test_shape_parameters_all_groups_included():
    data=pd.read_csv(OUT/'group_shape_parameters.csv')
    definitions=analysis.read(OUT/'scenario_definitions.json')
    for s in definitions['scenarios'][1:]:
        g=data[data.fold==s['source_fold']]
        assert set(g.group)=={'dlr','capella','alpha_barnard'}
        expected=(g.slope_kw_per_mw_it*g.it_reference_mw).sum()/g.pump_reference_kw.sum()
        assert abs(s['beta']-expected)<1e-12


def test_existing_diagnostic_models_reproduced():
    new=pd.read_csv(OUT/'thermal_diagnostic_metrics.csv')
    old=pd.read_csv(ROOT/'outputs/tud_loop_pump_model_v1/metrics.csv')
    joined=new.merge(old,on=['fold','model','group'],suffixes=('_new','_old'))
    assert len(joined)==24
    np.testing.assert_allclose(joined.mae_kw_new,joined.mae_kw_old,rtol=0,atol=1e-12)


def test_support_flags_are_not_hidden():
    s=pd.read_csv(OUT/'transfer_support.csv')
    assert (s[s.group=='any_group'].outside_count_10s>0).all()
    assert (s.outside_fraction>=0).all() and (s.outside_fraction<=1).all()


def test_protected_files_still_identical():
    audit=analysis.read(OUT/'audit.json')
    assert audit['protected_files_sha256_before']==audit['protected_files_sha256_after']
    for path,digest in audit['protected_files_sha256_after'].items():
        assert analysis.sha(path)==digest, path
