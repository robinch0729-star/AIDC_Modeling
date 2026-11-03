"""Tests for direct measured-pump comparison; no modifications of source files."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE=Path(__file__).resolve().parent


def load(name):
    spec=importlib.util.spec_from_file_location('tud_direct_'+name,HERE/f'{name}.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run=load('run')
verify=load('verify')


def test_linear_and_cubic_raw_basis():
    x=np.linspace(.2,2.1,50)
    for model,exp in [('linear_fit',1),('cubic_fit',3)]:
        y=2.3+1.8*x**exp
        m=run.fit(x,y,model)
        assert m['coefficient_count']==2
        assert m['x_ref_mw']==pytest.approx(x.mean())
        assert m['a_kw']==pytest.approx(2.3)
        assert m['physical_coefficient_kw_per_mw_power']==pytest.approx(1.8)
        np.testing.assert_allclose(run.predict(x,m),y,atol=1e-12)


def test_frozen_original_is_one_aggregate_pump():
    legacy=run.read(run.ROOT/'configs/pcc_cooling_tes_candidate_v1.json')
    m=run.frozen_model(legacy,1.)
    x=np.array([0.,1.7,20.])
    np.testing.assert_allclose(run.predict(x,m),50+100*(x/25)**3,atol=1e-12)
    assert run.predict([0.],m)[0]==50.
    assert m['coefficient_count']==0 and m['n_fit']==0


def test_metrics_are_nmae_not_mape_and_standard_r2():
    m=run.metrics([10.,20.],[12.,16.])
    assert m['mae_kw']==3.
    assert m['nmae_pct']==20.
    assert m['r2']==pytest.approx(.6)
    # Different mean levels make normalized-MAE and MAPE diverge.
    m=run.metrics([1.,9.],[2.,9.])
    assert m['nmae_pct']==10.
    assert m['nmae_pct']!=50.


def test_pooled_metrics_are_computed_from_rows():
    rows=[]
    for fold,obs,pred in [('a',[1.],[2.]),('b',[9.,9.,9.],[9.,9.,9.])]:
        for y,p in zip(obs,pred):
            rows.append(dict(fold=fold,scope='aggregate',model='constant',group='total',observed_kw=y,predicted_kw=p,outside_training_range=False))
    score=run.score_predictions(pd.DataFrame(rows),pooled=True).iloc[0]
    assert score['n']==4
    assert score.mae_kw==.25
    assert score.nmae_pct==pytest.approx(100/28)
    assert score.mae_improvement_vs_constant_pct==0.


def test_negative_intercept_and_predictions_not_clipped():
    x=np.array([1.,2.,3.,4.])
    m=run.fit(x,2*x-1,'linear_fit')
    assert m['negative_intercept'] and not m['clipped']
    assert run.predict([0.],m)[0]==pytest.approx(-1.)


def test_invalid_or_unidentifiable_inputs_rejected():
    with pytest.raises(ValueError): run.fit([1.,1.],[2.,3.],'cubic_fit')
    with pytest.raises(ValueError): run.fit([-1.,1.],[2.,3.],'linear_fit')
    with pytest.raises(ValueError): run.fit([1.,np.nan],[2.,3.],'linear_fit')
    with pytest.raises(ValueError): run.metrics([0.,0.],[1.,1.])


def test_evaluation_targets_do_not_change_predictions_or_fits():
    cfg=run.read(HERE/'config.json')
    source_cfg=run.read(run.ROOT/cfg['source_config'])
    legacy=run.read(run.ROOT/cfg['legacy_config'])
    data=pd.read_csv(run.OUT/'analysis_data.csv',parse_dates=['time'])
    fold=cfg['folds'][0]
    original,models=run.run_fold(data,cfg,source_cfg,legacy,fold)
    altered=data.copy()
    mask=altered.time>=pd.Timestamp(fold['fit_end_exclusive'])
    for c in altered.columns:
        if c.endswith('_pump_kw'): altered.loc[mask,c]=99999.
    changed,new_models=run.run_fold(altered,cfg,source_cfg,legacy,fold)
    np.testing.assert_array_equal(original.predicted_kw.to_numpy(),changed.predicted_kw.to_numpy())
    assert models==new_models


def test_saved_results_independently_verify():
    pytest.importorskip('openpyxl', reason='Workbook verification requires the optional Excel reader; run verify.py in the bundled analysis runtime.')
    result=verify.verify_all()
    assert result['passed'],result['checks']
    assert result['nonoverlapping_evaluation_records']==456
