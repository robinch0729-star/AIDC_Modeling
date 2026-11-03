"""Direct measured-pump comparison in TUD; original AIDC remains unchanged."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs' / HERE.name
MODELS = ('constant', 'cubic_fit', 'linear_fit')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_prior():
    path = ROOT / 'experiments/tud_loop_pump_model_v1/run.py'
    spec = importlib.util.spec_from_file_location('tud_previous_loop_analysis', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit(x, y, model):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or len(x) < 2 or not np.isfinite([x, y]).all() or np.any(x < 0):
        raise ValueError('Invalid fit data')
    if model not in MODELS:
        raise ValueError('Unknown fitted model')
    exponent = {'constant': 0, 'linear_fit': 1, 'cubic_fit': 3}[model]
    xref = float(x.mean())
    if xref <= 0:
        raise ValueError('Positive training input mean required')
    z = (x / xref)**exponent
    if exponent:
        # Center only for numerical conditioning; reconstruct the same a+b*z.
        center, scale = float(z.mean()), float(z.std())
        if scale < 1e-12:
            raise ValueError('Unidentifiable varying-load coefficient')
        design = np.column_stack((np.ones(len(x)), (z-center)/scale))
        c, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
        if rank != 2:
            raise ValueError('Rank-deficient fit')
        b = float(c[1]/scale)
        a = float(c[0]-b*center)
        condition = float(singular.max()/singular.min())
    else:
        a, b, rank, condition = float(y.mean()), 0., 1, 1.
    result = dict(model=model, a_kw=a, b_kw=b, x_ref_mw=xref, exponent=exponent,
                  physical_coefficient_kw_per_mw_power=b/xref**exponent,
                  n_fit=len(x), input_min_mw=float(x.min()), input_max_mw=float(x.max()),
                  coefficient_count=int(rank), condition_number=condition,
                  negative_intercept=bool(a<0), negative_slope=bool(b<0), clipped=False)
    result['fit_mae_kw'] = float(np.abs(predict(x, result)-y).mean())
    return result


def predict(x, model):
    x = np.asarray(x, float)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError('Invalid IT input')
    return model['a_kw'] + model['b_kw']*(x/model['x_ref_mw'])**model['exponent']


def frozen_model(legacy, proxy_factor):
    p = legacy['plant']
    return dict(model='original_fixed', a_kw=1000*p['water_pump_base_mw'],
                b_kw=1000*p['water_pump_variable_mw'], x_ref_mw=p['design_cooling_mw_th']/proxy_factor,
                exponent=3, n_fit=0, coefficient_count=0, input_min_mw=None, input_max_mw=None,
                negative_intercept=False, negative_slope=False, clipped=False,
                interpretation='Frozen hypothetical AIDC pump equation with declared IT-to-heat proxy; not calibrated TUD equipment')


def metrics(actual, predicted):
    y, p = np.asarray(actual, float), np.asarray(predicted, float)
    if y.shape != p.shape or len(y)==0 or not np.isfinite([y,p]).all() or y.mean()<=0:
        raise ValueError('Invalid scoring arrays')
    err = p-y
    sst = float(np.sum((y-y.mean())**2))
    mae = float(np.abs(err).mean())
    return dict(n=len(y), observed_mean_kw=float(y.mean()), observed_std_kw=float(y.std()),
                mae_kw=mae, rmse_kw=float(np.sqrt(np.mean(err**2))), bias_kw=float(err.mean()),
                nmae_pct=100*mae/float(y.mean()), r2=1-float(np.sum(err**2))/sst if sst>1e-12 else None,
                underestimate_p95_kw=float(np.quantile(np.maximum(-err,0),.95)),
                underestimate_max_kw=float(np.maximum(-err,0).max()),
                negative_predictions=int((p<0).sum()), prediction_min_kw=float(p.min()))


def run_fold(data, cfg, source_cfg, legacy, fold):
    start, end = pd.Timestamp(fold['fit_end_exclusive']), pd.Timestamp(fold['eval_end_exclusive'])
    train, test = data[data.time<start], data[(data.time>=start)&(data.time<end)]
    if not len(train) or not len(test) or train.time.max()>=test.time.min():
        raise ValueError('Invalid temporal partition')
    records, definitions = [], {}
    groups = list(source_cfg['groups'])
    for scope in ('aggregate','loop_group'):
        for model in (('original_fixed',)+MODELS if scope=='aggregate' else MODELS):
            total, anyoutside = np.zeros(len(test)), np.zeros(len(test), bool)
            for group in (['total'] if scope=='aggregate' else groups):
                xkey, ykey = f'{group}_it_mw', f'{group}_pump_kw'
                definition = frozen_model(legacy,cfg['proxy_mwth_per_mwe']) if model=='original_fixed' else fit(train[xkey],train[ykey],model)
                definition.update(fold=fold['id'], scope=scope, group=group,
                                  fit_start=str(train.time.iloc[0]) if model!='original_fixed' else None,
                                  fit_end=str(train.time.iloc[-1]) if model!='original_fixed' else None,
                                  eval_start=str(test.time.iloc[0]), eval_end=str(test.time.iloc[-1]))
                p = predict(test[xkey], definition)
                outside = np.zeros(len(test),bool) if model in ('constant','original_fixed') else ((test[xkey]<definition['input_min_mw']) | (test[xkey]>definition['input_max_mw'])).to_numpy()
                definition['evaluation_negative_predictions'] = int((p<0).sum())
                definitions[f"{fold['id']}/{scope}/{model}/{group}"] = definition
                for time, obs, pred, ext in zip(test.time, test[ykey], p, outside):
                    records.append(dict(fold=fold['id'],scope=scope,model=model,group=group,time=time,
                                        observed_kw=float(obs),predicted_kw=float(pred),outside_training_range=bool(ext)))
                total += p
                anyoutside |= outside
            if scope=='loop_group':
                for time, obs, pred, ext in zip(test.time,test.total_pump_kw,total,anyoutside):
                    records.append(dict(fold=fold['id'],scope=scope,model=model,group='total',time=time,
                                        observed_kw=float(obs),predicted_kw=float(pred),outside_training_range=bool(ext)))
    return pd.DataFrame(records), definitions


def score_predictions(predictions, pooled=False):
    grouping = ['scope','model','group'] if pooled else ['fold','scope','model','group']
    rows = []
    for key, f in predictions.groupby(grouping,sort=False):
        ids = dict(zip(grouping,key))
        if pooled:
            ids['fold']='pooled'
        rows.append(dict(**ids,**metrics(f.observed_kw,f.predicted_kw),outside_count=int(f.outside_training_range.sum())))
    result = pd.DataFrame(rows)
    for i, row in result.iterrows():
        baseline = result[(result.fold==row.fold)&(result.scope==row.scope)&(result.group==row.group)&(result.model=='constant')]
        if len(baseline)!=1:
            raise ValueError('Missing constant benchmark')
        error = float(baseline.mae_kw.iloc[0])
        result.loc[i,'mae_improvement_vs_constant_pct'] = 100*(1-row.mae_kw/error) if error>0 else np.nan
    return result


def cancellation(predictions):
    rows=[]
    for (fold,model), frame in predictions[(predictions.scope=='loop_group')&(predictions.group!='total')].groupby(['fold','model'],sort=False):
        f=frame.copy()
        f['error']=f.predicted_kw-f.observed_kw
        pivot=f.pivot(index='time',columns='group',values='error')
        sum_mae=float(pivot.abs().sum(axis=1).mean())
        total_mae=float(pivot.sum(axis=1).abs().mean())
        rows.append(dict(fold=fold,model=model,sum_group_mae_kw=sum_mae,total_mae_kw=total_mae,
                         cancellation_fraction=1-total_mae/sum_mae if sum_mae else 0.))
    return pd.DataFrame(rows)


def main():
    cfg = read(HERE/'config.json')
    source_cfg = read(ROOT/cfg['source_config'])
    prior = load_prior()
    old_audit = read(ROOT/'outputs/tud_pump_sensitivity_v1/audit.json')
    protected = {Path(p):h for p,h in old_audit['protected_files_sha256_after'].items()}
    for folder in (ROOT/'experiments/tud_pump_sensitivity_v1',ROOT/'experiments/tud_loop_pump_model_v1'):
        protected.update({p:sha(p) for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    for name in ('metrics.csv','predictions.csv','analysis_data.csv','audit.json'):
        p=ROOT/'outputs/tud_loop_pump_model_v1'/name
        protected[p]=sha(p)
    before={str(p):sha(p) for p in protected}
    if any(before[str(p)]!=h for p,h in protected.items()):
        raise RuntimeError('Existing protected files differ from prior baseline')
    data,quality=prior.load_data(source_cfg)
    if sha(ROOT/source_cfg['source_workbook']) != cfg['source_sha256']:
        raise RuntimeError('Source workbook hash mismatch')
    legacy=read(ROOT/cfg['legacy_config'])
    frames, definitions=[],{}
    for fold in cfg['folds']:
        f,d=run_fold(data,cfg,source_cfg,legacy,fold)
        frames.append(f); definitions.update(d)
    predictions=pd.concat(frames,ignore_index=True)
    key=['scope','model','group','time']
    if predictions.duplicated(key).any():
        raise RuntimeError('Overlapping evaluation rows')
    scores=score_predictions(predictions)
    pooled=score_predictions(predictions,pooled=True)
    # Reproduce previously computed linear/constant baselines exactly.
    old=pd.read_csv(ROOT/'outputs/tud_loop_pump_model_v1/metrics.csv')
    reproduction=[]
    for _,row in scores[scores.model.isin(['constant','linear_fit'])].iterrows():
        old_model = 'constant' if row.model=='constant' else 'total_it' if row.scope=='aggregate' else 'assigned_it'
        match=old[(old.fold==row.fold)&(old.model==old_model)&(old.group==row.group)]
        if len(match)!=1:
            raise RuntimeError('Previous benchmark missing')
        err=abs(row.mae_kw-float(match.mae_kw.iloc[0]))
        if err>1e-10:
            raise RuntimeError('Previous benchmark not reproduced')
        reproduction.append(dict(fold=row.fold,scope=row.scope,model=row.model,group=row.group,max_mae_difference_kw=err))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in [('analysis_data',data),('channel_quality',quality),('predictions',predictions),('metrics',scores),
                       ('pooled_metrics',pooled),('error_cancellation',cancellation(predictions))]:
        frame.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'coefficients.json',definitions)
    after={p:sha(p) for p in before}
    if before!=after:
        raise RuntimeError('Source or prior model changed')
    checks=dict(source_records_744=len(data)==744,eval_records_456=predictions[(predictions.scope=='aggregate')&(predictions.model=='linear_fit')].shape[0]==456,
                nonoverlapping_evaluation=True,previous_models_reproduced=True,protected_files_unchanged=True,
                original_fixed_only_once_in_total_scope=bool((predictions[predictions.model=='original_fixed'].scope=='aggregate').all()),
                no_active_model_change=True,no_clipping_or_resampling=True)
    dump(OUT/'audit.json',dict(config=cfg,source_sha256=cfg['source_sha256'],config_sha256=sha(HERE/'config.json'),
          run_sha256=sha(__file__),protected_files_sha256_before=before,protected_files_sha256_after=after,
          checks=checks,passed=all(checks.values()),reproduction=reproduction,
          environment=dict(numpy=np.__version__,pandas=pd.__version__),
          primary_interpretation='Measured hourly TUD pump error using declared IT proxy. No PCC result is an accuracy metric; no AIDC calibration claim.'))
    summary=dict(primary_results=scores[(scores.scope=='aggregate')&(scores.group=='total')].to_dict('records'),
                 pooled_primary=pooled[(pooled.scope=='aggregate')&(pooled.group=='total')].to_dict('records'),
                 grouped_secondary=scores[(scores.scope=='loop_group')&(scores.group=='total')].to_dict('records'),
                 observed_total_it_mw=dict(min=float(data.total_it_mw.min()),mean=float(data.total_it_mw.mean()),max=float(data.total_it_mw.max())),
                 observed_total_pump_kw=dict(min=float(data.total_pump_kw.min()),mean=float(data.total_pump_kw.mean()),max=float(data.total_pump_kw.max())),
                 negative_fit_intercepts=[key for key,m in definitions.items() if m['negative_intercept']],
                 negative_fit_slopes=[key for key,m in definitions.items() if m['negative_slope']],
                 negative_predictions=int((predictions.predicted_kw<0).sum()),
                 source_records=len(data),evaluation_records=456,unchanged_aidc=True)
    dump(OUT/'summary.json',summary)
    print(scores[(scores.scope=='aggregate')&(scores.group=='total')][['fold','model','mae_kw','nmae_pct','r2','mae_improvement_vs_constant_pct']].to_string(index=False))
    print(pooled[(pooled.scope=='aggregate')&(pooled.group=='total')][['model','mae_kw','nmae_pct','r2']].to_string(index=False))


if __name__=='__main__':
    main()
