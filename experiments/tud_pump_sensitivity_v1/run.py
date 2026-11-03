"""Isolated TUD pump-shape sensitivity; no active model/config overwrites."""
from __future__ import annotations

import importlib.util
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs' / HERE.name


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def affine_shape(relative_load, beta):
    """Not clipped: fail instead of hiding physically negative extrapolation."""
    x = np.asarray(relative_load, float)
    y = 1 + float(beta) * (x - 1)
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'Nonfinite shape')
    require((x >= 0).all() and (y >= 0).all(), 'Negative input/output outside valid shape domain')
    return y


def derive_shapes(data, cfg, prior):
    """All predefined groups retained. No evaluation-score based selection."""
    rows, folds = [], []
    for fold in cfg['folds']:
        training = data[data.time < pd.Timestamp(fold['fit_end_exclusive'])]
        numerator = denominator = 0.
        for group in cfg['groups']:
            feature, target = f'{group}_it_mw', f'{group}_pump_kw'
            model = prior.fit(training, target, [feature])
            xref, yref = float(training[feature].mean()), float(training[target].mean())
            b = model['slopes'][feature]
            beta = b*xref/yref
            numerator += b*xref
            denominator += yref
            rows.append({'fold':fold['id'], 'group':group, 'n_fit':len(training),
                         'it_reference_mw':xref, 'pump_reference_kw':yref,
                         'slope_kw_per_mw_it':b, 'elasticity':beta,
                         'relative_load_min':float(training[feature].min()/xref),
                         'relative_load_max':float(training[feature].max()/xref)})
        folds.append({'fold':fold['id'], 'beta':numerator/denominator,
                      'total_pump_reference_kw':denominator, 'n_fit':len(training)})
    sorted_folds = sorted(folds, key=lambda x:x['beta'])
    require(len(sorted_folds)==3, 'Three predeclared training periods required')
    scenarios = [{'id':'baseline', 'beta':None, 'source_fold':None}]
    for name, f in zip(('low','central','high'), sorted_folds):
        scenarios.append({'id':f'tud_shape_{name}', 'beta':f['beta'], 'source_fold':f['fold']})
    return pd.DataFrame(rows), folds, scenarios


def thermal_diagnostic(data, cfg, prior):
    """Same-time heat transfer is an explanatory input only, never AIDC heat."""
    predrows, models = [], {}
    for fold in cfg['folds']:
        start, end = pd.Timestamp(fold['fit_end_exclusive']), pd.Timestamp(fold['eval_end_exclusive'])
        train, test = data[data.time<start], data[(data.time>=start)&(data.time<end)]
        for kind in ('assigned_it','assigned_it_temperature','assigned_it_temperature_heat'):
            total = np.zeros(len(test))
            outside_total = np.zeros(len(test), dtype=bool)
            for group, info in cfg['groups'].items():
                features = [f'{group}_it_mw']
                if kind != 'assigned_it':
                    features += list(info['temperature_columns'])
                if kind.endswith('_heat'):
                    features += ['internal_heat_kw_th']
                model = prior.fit(train, f'{group}_pump_kw', features)
                models[f"{fold['id']}/{kind}/{group}"] = model
                pred = prior.predict(test, model)
                outside = np.zeros(len(test), dtype=bool)
                for feature in features:
                    outside |= (test[feature].to_numpy()<model['feature_min'][feature]) | (test[feature].to_numpy()>model['feature_max'][feature])
                total += pred
                outside_total |= outside
                for i, (_,row) in enumerate(test.iterrows()):
                    predrows.append({'fold':fold['id'],'model':kind,'group':group,'time':row.time,
                                     'observed_kw':row[f'{group}_pump_kw'],'predicted_kw':pred[i],
                                     'outside_input_support':bool(outside[i]), 'internal_heat_kw_th':row.internal_heat_kw_th})
            for i,(_,row) in enumerate(test.iterrows()):
                predrows.append({'fold':fold['id'],'model':kind,'group':'total','time':row.time,
                                 'observed_kw':row.total_pump_kw,'predicted_kw':total[i],
                                 'outside_input_support':bool(outside_total[i]),'internal_heat_kw_th':row.internal_heat_kw_th})
    predictions = pd.DataFrame(predrows)
    scores = []
    for (fold,kind,group), frame in predictions.groupby(['fold','model','group'],sort=False):
        scores.append({'fold':fold,'model':kind,'group':group,
                       **prior.metrics(frame.observed_kw,frame.predicted_kw),
                       'outside_count':int(frame.outside_input_support.sum())})
    cancellation = []
    for (fold,kind), frame in predictions[predictions.group!='total'].groupby(['fold','model'],sort=False):
        f=frame.copy(); f['error']=f.predicted_kw-f.observed_kw
        p=f.pivot(index='time',columns='group',values='error')
        a=float(p.abs().sum(axis=1).mean()); b=float(p.sum(axis=1).abs().mean())
        cancellation.append({'fold':fold,'model':kind,'sum_group_mae_kw':a,'total_mae_kw':b,'cancellation_fraction':1-b/a})
    return predictions, pd.DataFrame(scores), models, pd.DataFrame(cancellation)


def rebuild_baseline(original, legacy, beta=None):
    """Preserve coil/room if capacity nonbinding; replace water-pump once."""
    p, e = legacy['plant'], legacy['electrical']
    out = original.copy()
    q = original.coil_mw_th.to_numpy()
    qref = float(q.mean())
    pref = p['water_pump_base_mw'] + p['water_pump_variable_mw']*(qref/p['design_cooling_mw_th'])**3
    if beta is not None:
        out['water_pump_mw'] = pref*affine_shape(q/qref,beta)
    out['tes_pump_mw'] = 0.
    out['chiller_mw_th'] = out.coil_mw_th + out.water_pump_mw
    require(out.chiller_mw_th.max() <= p['chiller_capacity_mw_th']+1e-9, 'Chiller binding: frozen-coil reconstruction invalid; dynamic rerun required')
    out['chiller_mw'] = out.chiller_mw_th/p['cop']
    out['condenser_pump_mw'] = p['condenser_pump_mw_per_mw_heat']*(out.chiller_mw_th+out.chiller_mw)
    out['heat_rejection_mw_th'] = out.chiller_mw_th+out.chiller_mw+out.condenser_pump_mw
    out['tower_fan_mw'] = p['tower_fan_mw_per_mw_heat']*out.heat_rejection_mw_th
    out['cooling_mw'] = out.fan_mw+out.water_pump_mw+out.chiller_mw+out.condenser_pump_mw+out.tower_fan_mw
    downstream = out.it_mw/e['ups_efficiency']+e['auxiliary_mw']+out.cooling_mw
    out['transformer_loss_mw'] = downstream*(1/e['transformer_efficiency']-1)
    out['pcc_mw'] = downstream/e['transformer_efficiency']
    out['electrical_balance_mw'] = out.pcc_mw-(out.it_mw+out.ups_loss_mw+out.auxiliary_mw+out.cooling_mw+out.transformer_loss_mw)
    out['water_balance_mw_th'] = out.chiller_mw_th-out.coil_mw_th-out.water_pump_mw
    for column in ('electrical_balance_mw','water_balance_mw_th'):
        require(float(out[column].abs().max())<1e-10, 'Balance failure: '+column)
    if beta is None:
        for column in ('pcc_mw','cooling_mw','chiller_mw_th','water_pump_mw','heat_rejection_mw_th'):
            np.testing.assert_allclose(out[column],original[column],atol=1e-10,rtol=0)
    return out, {'coil_reference_mw_th':qref,'pump_reference_mw':pref,
                 'relative_coil_min':float(q.min()/qref),'relative_coil_max':float(q.max()/qref)}


def protected_files(cfg):
    prior = ROOT/'outputs'/cfg['prior_experiment']
    old = read(prior/'audit.json')['protected_files_sha256_after']
    paths = {Path(p) for p in old}
    for folder in (ROOT/'src/aidc', ROOT/'configs', prior, ROOT/'experiments'/cfg['prior_experiment']):
        paths.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.update(ROOT/cfg[k] for k in ('baseline_profiles','baseline_columns','source_workbook'))
    return {str(p):sha(p) for p in sorted(paths)}


def main():
    cfg=read(HERE/'config.json'); OUT.mkdir(parents=True,exist_ok=True)
    before=protected_files(cfg)
    prior=load_module('tud_prior_analysis',ROOT/'experiments'/cfg['prior_experiment']/'run.py')
    pcfg=read(ROOT/'experiments'/cfg['prior_experiment']/'config.json')
    data,_=prior.load_data(pcfg)
    raw=pd.read_excel(ROOT/cfg['source_workbook'])
    data['internal_heat_kw_th']=pd.to_numeric(raw[cfg['thermal_channel']],errors='raise')
    require(np.isfinite(data.internal_heat_kw_th).all(), 'Invalid heat channel')
    data.to_csv(OUT/'tud_analysis_data.csv',index=False,encoding='utf-8-sig')
    group_shapes,fold_shapes,scenarios=derive_shapes(data,pcfg,prior)
    group_shapes.to_csv(OUT/'group_shape_parameters.csv',index=False,encoding='utf-8-sig')
    predictions,scores,models,cancellation=thermal_diagnostic(data,pcfg,prior)
    predictions.to_csv(OUT/'thermal_diagnostic_predictions.csv',index=False,encoding='utf-8-sig')
    scores.to_csv(OUT/'thermal_diagnostic_metrics.csv',index=False,encoding='utf-8-sig')
    cancellation.to_csv(OUT/'thermal_diagnostic_cancellation.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'thermal_diagnostic_coefficients.json',models)
    cols=read(ROOT/cfg['baseline_columns']); legacy=read(ROOT/cfg['legacy_config'])
    matrix=np.load(ROOT/cfg['baseline_profiles'])['no_tes']
    original=pd.DataFrame(matrix,columns=cols)
    require(len(original)==1438*30, 'Expected 1438 full five-minute bins')
    summary,support=[],[]
    for s in scenarios:
        rebuilt,anchor=rebuild_baseline(original,legacy,s['beta'])
        five=rebuilt.to_numpy().reshape(1438,30,len(cols)).mean(axis=1)
        five=pd.DataFrame(five,columns=cols)
        five['time_h']=np.arange(len(five))/12
        five.to_csv(OUT/f"baseline_{s['id']}.csv",index=False,encoding='utf-8-sig')
        # Keep simulated 10-second baseline separate from hourly TUD measurements.
        np.savez_compressed(OUT/f"internal_{s['id']}.npz",no_tes=rebuilt.to_numpy())
        delta=rebuilt.pcc_mw-original.pcc_mw
        summary.append({'scenario':s['id'],'source_fold':s['source_fold'],'beta':s['beta'],
            'mean_pump_kw':float(five.water_pump_mw.mean()*1000),'peak_pump_kw':float(five.water_pump_mw.max()*1000),
            'mean_cooling_mw':float(five.cooling_mw.mean()),'peak_cooling_mw':float(five.cooling_mw.max()),
            'mean_pcc_mw':float(five.pcc_mw.mean()),'peak_pcc_mw':float(five.pcc_mw.max()),
            'mean_pcc_change_kw':float(delta.mean()*1000),'min_pcc_change_kw':float(delta.min()*1000),
            'max_pcc_change_kw':float(delta.max()*1000),'energy_change_mwh':float(delta.sum()*10/3600),
            'max_chiller_mw_th':float(rebuilt.chiller_mw_th.max()),
            'min_chiller_headroom_mw_th':float(legacy['plant']['chiller_capacity_mw_th']-rebuilt.chiller_mw_th.max()),
            'max_electrical_balance_error_mw':float(rebuilt.electrical_balance_mw.abs().max()),
            'max_water_balance_error_mw_th':float(rebuilt.water_balance_mw_th.abs().max())})
        if s['beta'] is not None:
            x=original.coil_mw_th.to_numpy()/anchor['coil_reference_mw_th']
            anyoutside=np.zeros(len(x),dtype=bool)
            for _,row in group_shapes[group_shapes.fold==s['source_fold']].iterrows():
                outside=(x<row.relative_load_min)|(x>row.relative_load_max)
                anyoutside |= outside
                support.append({'scenario':s['id'],'group':row.group,'support_min':row.relative_load_min,
                                'support_max':row.relative_load_max,'input_min':float(x.min()),'input_max':float(x.max()),
                                'outside_count_10s':int(outside.sum()),'total_count_10s':len(x),'outside_fraction':float(outside.mean())})
            support.append({'scenario':s['id'],'group':'any_group','support_min':None,'support_max':None,
                            'input_min':float(x.min()),'input_max':float(x.max()),'outside_count_10s':int(anyoutside.sum()),
                            'total_count_10s':len(x),'outside_fraction':float(anyoutside.mean())})
    pd.DataFrame(summary).to_csv(OUT/'baseline_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(support).to_csv(OUT/'transfer_support.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'scenario_definitions.json',{'scenarios':scenarios,'fold_shapes':fold_shapes,'anchor':anchor,
          'shape_equation':'P_waterpump = P_reference * [1 + beta * (Q_coil/Q_reference - 1)]',
          'source_of_absolute_scale':'Original hypothetical AIDC pump curve, not TUD kW',
          'not_confidence_interval':True,'no_calibration_claim':True})
    after={p:sha(p) for p in before}; require(before==after,'Protected files changed')
    dump(OUT/'audit.json',{'config':cfg,'source_sha256':sha(ROOT/cfg['source_workbook']),
          'protected_files_sha256_before':before,'protected_files_sha256_after':after,
          'checks':{'protected_files_unchanged':True,'legacy_baseline_reproduced':True,
                    'pump_replaced_once_with_water_heat':True,'nonbinding_chiller_capacity':True,
                    'no_TUD_waveform_resampling':True,'no_active_model_change':True},
          'simulation_intervals':1438,'original_TUD_records':len(data),
          'environment':{'numpy':np.__version__,'pandas':pd.__version__}})
    print(pd.DataFrame(summary).to_string(index=False))
    print(scores[(scores.group=='total')][['fold','model','mae_kw','r2']].to_string(index=False))


if __name__=='__main__':
    main()
