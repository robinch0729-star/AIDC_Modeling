"""Independent source, raw-basis OLS, prediction and metric verification."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs' / HERE.name
TOL = 1e-9


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def error_metrics(y, prediction):
    """Independent equations, no imports from the analysis implementation."""
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    e = prediction-y
    sse, sst = float(e@e), float((y-y.mean())@(y-y.mean()))
    return dict(n=len(y), observed_mean_kw=float(np.mean(y)), observed_std_kw=float(np.std(y)),
                mae_kw=float(np.mean(abs(e))), rmse_kw=float(np.sqrt(np.mean(e*e))),
                bias_kw=float(np.mean(e)), nmae_pct=float(100*np.sum(abs(e))/np.sum(y)),
                r2=1-sse/sst if sst>1e-12 else None,
                underestimate_p95_kw=float(np.quantile(np.maximum(-e,0),.95)),
                underestimate_max_kw=float(np.maximum(-e,0).max()),
                negative_predictions=int((prediction<0).sum()), prediction_min_kw=float(prediction.min()))


def verify_all():
    cfg, audit = read(HERE/'config.json'), read(OUT/'audit.json')
    mapping = read(ROOT/cfg['source_config'])
    source = ROOT/mapping['source_workbook']
    raw = pd.read_excel(source)
    data = pd.read_csv(OUT/'analysis_data.csv', parse_dates=['time'])
    predictions = pd.read_csv(OUT/'predictions.csv', parse_dates=['time'])
    metrics = pd.read_csv(OUT/'metrics.csv')
    pooled = pd.read_csv(OUT/'pooled_metrics.csv')
    definitions = read(OUT/'coefficients.json')
    legacy = read(ROOT/cfg['legacy_config'])
    protected = audit['protected_files_sha256_before']
    checks = dict(source_sha256=sha(source)==cfg['source_sha256']==audit['source_sha256'],
                  run_sha256=sha(HERE/'run.py')==audit['run_sha256'],
                  config_sha256=sha(HERE/'config.json')==audit['config_sha256'],
                  protected_before_after=protected==audit['protected_files_sha256_after'],
                  protected_current=all(Path(p).is_file() and sha(p)==h for p,h in protected.items()),
                  source_shape=raw.shape==(744,40), source_rows=len(data)==744,
                  source_times=bool(np.array_equal(data.time.to_numpy(),pd.to_datetime(raw.time).to_numpy())),
                  hourly_times=bool(data.time.is_unique and (data.time.diff().dropna().dt.total_seconds()==3600).all()),
                  no_duplicate_predictions=not predictions.duplicated(['scope','model','group','time']).any(),
                  total_prediction_rows=len(predictions)==456*(4+3*4),
                  original_only_aggregate=bool((predictions.loc[predictions.model=='original_fixed','scope']=='aggregate').all()),
                  original_only_total=bool((predictions.loc[predictions.model=='original_fixed','group']=='total').all()))
    raw_errors = []
    it_cols, pump_cols = [], []
    for group, channels in mapping['groups'].items():
        it_cols += channels['it_columns']; pump_cols += channels['pump_columns']
        expected_it = raw[channels['it_columns']].to_numpy(float).sum(axis=1)/1e6
        expected_pump = raw[channels['pump_columns']].to_numpy(float).sum(axis=1)
        raw_errors += [float(np.max(abs(data[f'{group}_it_mw']-expected_it))),
                       float(np.max(abs(data[f'{group}_pump_kw']-expected_pump)))]
    checks['unique_channel_boundaries'] = len(it_cols)==len(set(it_cols))==4 and len(pump_cols)==len(set(pump_cols))==8
    raw_errors += [float(np.max(abs(data.total_it_mw-raw[it_cols].to_numpy(float).sum(axis=1)/1e6))),
                   float(np.max(abs(data.total_pump_kw-raw[pump_cols].to_numpy(float).sum(axis=1))))]
    checks['independent_source_aggregation'] = max(raw_errors)<TOL
    fold_details, prediction_errors, coefficient_errors = {}, [], []
    metadata_flags = []
    for fold in cfg['folds']:
        start, end = pd.Timestamp(fold['fit_end_exclusive']),pd.Timestamp(fold['eval_end_exclusive'])
        train, test = data[data.time<start], data[(data.time>=start)&(data.time<end)]
        n_train = {'early':288,'middle':432,'late':576}[fold['id']]
        n_test = {'early':144,'middle':144,'late':168}[fold['id']]
        fold_details[fold['id']] = dict(n_train=len(train),n_eval=len(test),
                                      train_end=str(train.time.max()),eval_start=str(test.time.min()))
        checks[f'{fold["id"]}_chronological_split'] = len(train)==n_train and len(test)==n_test and train.time.max()<test.time.min()
        for scope in ('aggregate','loop_group'):
            groups = ['total'] if scope=='aggregate' else list(mapping['groups'])
            models = ['original_fixed','constant','cubic_fit','linear_fit'] if scope=='aggregate' else ['constant','cubic_fit','linear_fit']
            for model in models:
                for group in groups:
                    key = f'{fold["id"]}/{scope}/{model}/{group}'
                    m = definitions[key]
                    x, y = train[f'{group}_it_mw'].to_numpy(),train[f'{group}_pump_kw'].to_numpy()
                    xe = test[f'{group}_it_mw'].to_numpy()
                    if model=='original_fixed':
                        p = legacy['plant']
                        expect = 1000*(p['water_pump_base_mw']+p['water_pump_variable_mw']*(cfg['proxy_mwth_per_mwe']*xe/p['design_cooling_mw_th'])**3)
                        metadata_flags.append(m['n_fit']==0 and m['coefficient_count']==0)
                    else:
                        exponent = {'constant':0,'linear_fit':1,'cubic_fit':3}[model]
                        if exponent:
                            design = np.column_stack((np.ones(len(x)),x**exponent))
                            c = np.linalg.lstsq(design,y,rcond=None)[0]
                            expect = c[0]+c[1]*xe**exponent
                            coefficient_errors += [abs(float(c[0])-m['a_kw']),abs(float(c[1])-m['physical_coefficient_kw_per_mw_power'])]
                        else:
                            expect = np.full(len(xe),float(y.mean()))
                            coefficient_errors.append(abs(float(y.mean())-m['a_kw']))
                        metadata_flags.append(abs(m['x_ref_mw']-x.mean())<TOL and m['n_fit']==len(train)
                                              and m['exponent']==exponent and m['coefficient_count']==(2 if exponent else 1)
                                              and m['fit_start']==str(train.time.min()) and m['fit_end']==str(train.time.max())
                                              and abs(m['input_min_mw']-x.min())<TOL and abs(m['input_max_mw']-x.max())<TOL)
                    rows = predictions[(predictions.fold==fold['id'])&(predictions.scope==scope)&(predictions.model==model)&(predictions.group==group)].sort_values('time')
                    metadata_flags.append(len(rows)==len(test) and np.array_equal(rows.time.to_numpy(),test.time.to_numpy()))
                    prediction_errors.append(float(np.max(abs(rows.predicted_kw.to_numpy()-expect))))
                    prediction_errors.append(float(np.max(abs(rows.observed_kw.to_numpy()-test[f'{group}_pump_kw'].to_numpy()))))
                    expected_ext = np.zeros(len(test),bool) if model in ('constant','original_fixed') else (xe<x.min())|(xe>x.max())
                    metadata_flags.append(np.array_equal(rows.outside_training_range.to_numpy(),expected_ext))
                    metadata_flags.append(m['evaluation_negative_predictions']==int((expect<0).sum()) and not m['clipped']
                                          and m['negative_intercept']==(m['a_kw']<0) and m['negative_slope']==(m['b_kw']<0))
    checks['raw_basis_ols_coefficients'] = max(coefficient_errors)<TOL
    checks['independent_predictions'] = max(prediction_errors)<TOL
    checks['training_only_metadata_and_flags'] = all(metadata_flags)
    checks['evaluation_unique_hours_456'] = predictions.time.nunique()==456 and predictions.time.min()==pd.Timestamp('2025-03-13') and predictions.time.max()==pd.Timestamp('2025-03-31 23:00:00')
    sums, cancellation_errors = [], []
    cancellation = pd.read_csv(OUT/'error_cancellation.csv')
    for (fold,model), part in predictions[predictions.scope=='loop_group'].groupby(['fold','model']):
        separate = part[part.group!='total'].copy()
        total = part[part.group=='total'].set_index('time').sort_index()
        grouped = separate.groupby('time')[['observed_kw','predicted_kw']].sum().sort_index()
        sums.append(float(np.max(abs(grouped.to_numpy()-total[['observed_kw','predicted_kw']].to_numpy()))))
        separate['error'] = separate.predicted_kw-separate.observed_kw
        e = separate.pivot(index='time',columns='group',values='error')
        sum_mae, total_mae = e.abs().sum(axis=1).mean(), e.sum(axis=1).abs().mean()
        row = cancellation[(cancellation.fold==fold)&(cancellation.model==model)].iloc[0]
        cancellation_errors += [abs(row.sum_group_mae_kw-sum_mae),abs(row.total_mae_kw-total_mae),abs(row.cancellation_fraction-(1-total_mae/sum_mae))]
    checks['group_sums'] = max(sums)<TOL
    checks['error_cancellation'] = max(cancellation_errors)<TOL
    score_errors = []
    for is_pooled, scores in ((False,metrics),(True,pooled)):
        for _, row in scores.iterrows():
            mask=(predictions.scope==row.scope)&(predictions.model==row.model)&(predictions.group==row.group)
            if not is_pooled: mask &= predictions.fold==row.fold
            part=predictions[mask]
            actual=error_metrics(part.observed_kw,part.predicted_kw)
            score_errors += [abs(float(row[k])-v) for k,v in actual.items() if v is not None]
            score_errors.append(abs(row.outside_count-int(part.outside_training_range.sum())))
            constant_mask=(predictions.scope==row.scope)&(predictions.model=='constant')&(predictions.group==row.group)
            if not is_pooled: constant_mask &= predictions.fold==row.fold
            c=predictions[constant_mask]
            constant_mae=float(np.mean(abs(c.predicted_kw-c.observed_kw)))
            score_errors.append(abs(row.mae_improvement_vs_constant_pct-100*(1-actual['mae_kw']/constant_mae)))
    checks['independent_metrics_and_benchmarks'] = max(score_errors)<TOL
    previous=pd.read_csv(ROOT/'outputs/tud_loop_pump_model_v1/metrics.csv')
    reproduction_errors=[]
    for _,row in metrics[metrics.model.isin(['constant','linear_fit'])].iterrows():
        old_model='constant' if row.model=='constant' else 'total_it' if row.scope=='aggregate' else 'assigned_it'
        old=previous[(previous.fold==row.fold)&(previous.group==row.group)&(previous.model==old_model)].iloc[0]
        reproduction_errors += [abs(row.mae_kw-old.mae_kw),abs(row.rmse_kw-old.rmse_kw),abs(row.r2-old.r2)]
    checks['previous_baselines_reproduced'] = max(reproduction_errors)<TOL
    return dict(passed=all(checks.values()),checks={k:bool(v) for k,v in checks.items()},
                source_records=744,nonoverlapping_evaluation_records=456,protected_file_count=len(protected),
                fold_details=fold_details,tolerance=TOL,
                maximum_errors=dict(source_aggregation=max(raw_errors),coefficients=max(coefficient_errors),
                                    predictions=max(prediction_errors),metrics=max(score_errors),group_sum=max(sums),
                                    cancellation=max(cancellation_errors),prior_reproduction=max(reproduction_errors)),
                scope='Independent reconstruction of measured TUD explanatory comparison. No AIDC physical calibration claim.')


if __name__=='__main__':
    result=verify_all()
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result['passed']:
        raise SystemExit('Independent verification failed')
