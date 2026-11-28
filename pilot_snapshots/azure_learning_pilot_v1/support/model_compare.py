"""Azure code/chat request generators. Run with numpy and pandas; no training on the held-out date."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / 'aidc-dfl-doe-research' / 'outputs' / 'azure_long_trace_audit_v1'
SERVICES = ('code', 'conversation')
MODELS = ('a', 'b', 'b30', 'b120')
N = 500
SEED = 260514
DAY = 1440
QTR = DAY // 15


def quarter(x):
    """Require all 15 minutes; values are rates in requests/second."""
    return x.reshape(*x.shape[:-1], QTR, 15).sum(axis=-1) / 900


def load():
    by_service = {}
    provenance = {}
    summary = json.loads((SRC / 'audit_summary.json').read_text(encoding='utf-8-sig'))
    for s in SERVICES:
        path = SRC / (s+'_minute_counts.csv')
        t = pd.read_csv(path)
        idx = pd.DatetimeIndex(pd.to_datetime(t.minute_start, utc=True))
        full = t.full_bin_within_observed_span
        assert full.dtype == bool and idx.is_monotonic_increasing and idx.is_unique
        assert len(idx) == 10080 and np.all(np.diff(idx.asi8) == 60 * 1_000_000_000)
        assert full.sum() == 10078 and not full.iat[0] and not full.iat[-1]
        raw = next(item for item in summary['services'] if item['service'] == s)
        assert t.request_count.sum() == raw['rows']
        by_service[s] = {}
        for day, values in pd.Series(t.request_count.where(full).to_numpy(), index=idx).groupby(idx.normalize()):
            assert len(values) == DAY and values.index[0].minute == 0 and values.index[0].hour == 0
            by_service[s][str(day.date())] = values.to_numpy()
        provenance[s] = dict(rows=int(t.request_count.sum()), minute_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             raw_sha256=raw['raw_sha256'], full_minutes=int(full.sum()), dates=list(by_service[s]))
    return by_service, provenance


def fit(train):
    x = np.stack(list(train.values()))
    # MLE of saturated Poisson log-link with 96 clock-quarter levels and equal minute exposure.
    mu = np.repeat(np.nanmean(x.reshape(-1, QTR, 15), axis=(0, 2)), 15)
    # NB2 Var(Y) = mu + alpha*mu^2. Degrees-of-freedom correction for 96 fitted means.
    valid = np.isfinite(x)
    n = int(valid.sum())
    alpha = max(0, n/(n-QTR)*np.nansum((x-mu)**2-mu) / np.sum(np.where(valid,mu**2,0)))
    sigma = np.sqrt(mu + alpha*mu**2)
    threshold = np.nanquantile(quarter(x), 0.90)
    return mu, alpha, sigma, threshold


def independent(rng, params):
    out = []
    for mu,alpha,sigma,threshold in params:
        out.append(rng.negative_binomial(1/alpha, 1/(1+alpha*mu), size=(N,DAY)) if alpha>0
                   else rng.poisson(mu, size=(N,DAY)))
    return np.stack(out,axis=1)


def blocks(rng, eps, params, size):
    mu = np.stack([p[0] for p in params])
    sigma = np.stack([p[2] for p in params])
    out = np.empty((N,2,DAY),dtype=np.int32)
    metadata = []
    for lo in range(0,DAY,size):
        hi = lo+size
        # Each complete contiguous donor block is equally likely. Both services take the exact same indices.
        valid_candidates = [d[:,start:start+size] for d in eps for start in range(lo-30,lo+31,15)
                            if start>=0 and start+size<=DAY and np.isfinite(d[:,start:start+size]).all()]
        assert len(valid_candidates)>0
        pool = np.stack(valid_candidates)
        # Keep the shared target mean independent of composition of the four available donor days.
        # Center across eligible donors per relative minute/channel; no held-out data enter.
        centered = pool - pool.mean(axis=0)
        idx = rng.integers(len(pool),size=N)
        raw = mu[:,lo:hi]+sigma[:,lo:hi]*centered[idx]
        out[:,:,lo:hi]=np.maximum(0,np.rint(raw)).astype(np.int32)
        metadata.append(dict(start_min=lo,candidates=len(pool),negative_before_clip=int((raw<0).sum())))
    return out, metadata


def longest(mask):
    run = np.zeros(mask.shape[:-1],dtype='int16')
    best=run.copy()
    for t in range(mask.shape[-1]):
        run = (run+1)*mask[...,t]
        best = np.maximum(best,run)
    return 15*best


def corr(a,b):
    a = a-a.mean(axis=-1,keepdims=True); b=b-b.mean(axis=-1,keepdims=True)
    return (a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))


def metrics(vals, valid_q, thresholds):
    # valid_q is the fixed common quarter mask; invalid observations break runs.
    high=(vals>=np.array(thresholds)[None,:,None]) & valid_q
    v=vals[:,:,valid_q]
    pk_q = np.flatnonzero(valid_q)[v.argmax(axis=2)]
    d={}
    for i,s in enumerate(SERVICES):
        d[s,'peak_rps'] = v[:,i].max(axis=-1)
        d[s,'high_min'] = 15*high[:,i].sum(axis=-1)
        d[s,'longest_min'] = longest(high[:,i])
        d[s,'lag1_corr'] = corr(v[:,i,:-1],v[:,i,1:])
        d[s,'total_requests_valid'] = np.rint(900*v[:,i].sum(axis=-1))
    both = high.all(axis=1)
    d['joint','high_min'] = 15*both.sum(axis=-1)
    d['joint','longest_min'] = longest(both)
    d['joint','corr'] = corr(v[:,0],v[:,1])
    d['joint','diff_corr'] = corr(np.diff(v[:,0],axis=-1),np.diff(v[:,1],axis=-1))
    return d,pk_q


def proper_score(x,y):
    x=np.sort(x.astype(float)); n=len(x)
    # V-statistic corresponding exactly to empirical CDF.
    return np.abs(x-y).mean() - ((2*np.arange(1,n+1)-n-1)*x).sum()/(n*n)


def hhmm(idx):
    return f'{idx//4:02.0f}:{15*(idx%4):02.0f}'


def is_weekend(dt): return datetime.date.fromisoformat(dt).weekday() >= 5


def main(daytype=False):
    data, provenance = load()
    destination = OUT/('daytype_sensitivity' if daytype else '.')
    destination.mkdir(exist_ok=True)
    common = sorted(set(data[SERVICES[0]]) & set(data[SERVICES[1]]))
    assert len(common)==5
    daily=[]; curves=[]; timing=[]; reps=[]; meta=[]; fits=[]
    for k,day in enumerate(common):
        training=[{dt:x for dt,x in data[s].items() if dt!=day} for s in SERVICES]
        assert all(len(v)==6 and day not in v for v in training)
        group=lambda dt,tr:{d:x for d,x in tr.items() if not daytype or is_weekend(d)==is_weekend(dt)}
        params=[fit(group(day,tr)) for tr in training]
        # Unchanged six-date P90 in the sensitivity; score exactly the same historical events.
        thresholds=[fit(tr)[3] for tr in training]
        donor_dates=sorted(set(training[0])&set(training[1]))
        assert len(donor_dates)==4 and day not in donor_dates
        matching=[dt for dt in donor_dates if not daytype or is_weekend(dt)==is_weekend(day)]
        fallback=not matching
        if matching: donor_dates=matching
        # With no matched paired date (Sunday), transfer standardized weekday residuals only.
        # Each donor is standardized against its own day-type fit, never against the Sunday target mean.
        donor_eps=[]
        for dt in donor_dates:
            donor_params=[fit(group(dt,tr)) for tr in training] if fallback else params
            donor_eps.append([(tr[dt]-p[0])/p[2] for tr,p in zip(training,donor_params)])
        donor_eps=np.array(donor_eps)
        sampled={}; binfo={}
        sg = lambda i: np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,k,i])))
        sampled['a']=independent(sg(1),params)
        for name,b,id_ in [('b',60,2),('b30',30,3),('b120',120,4)]:
            sampled[name],binfo[name]=blocks(sg(id_),donor_eps,params,b)
        orig=np.stack([data[s][day] for s in SERVICES])
        obs=quarter(orig)
        val=np.isfinite(obs).all(axis=0)
        assert val.sum() in [95,96] and np.all(np.diff(np.where(val)[0])==1)
        omet,opk=metrics(obs[None],val,thresholds)
        sims={key:quarter(x) for key,x in sampled.items()}
        smet={}; spk={}
        for key,q in sims.items(): smet[key],spk[key]=metrics(q,val,thresholds)
        for i,(s,(mu,alpha,sigma,_)) in enumerate(zip(SERVICES,params)):
            thr=thresholds[i]
            fits.extend(dict(date=day,service=s,quarter=slot,start_hhmm=hhmm(slot),mean_requests_per_min=mu[slot*15],
                             alpha=alpha,threshold_rps=thr) for slot in range(QTR))
            band={key:np.quantile(sims[key][:,i],[.05,.5,.95],axis=0) for key in ('a','b')}
            for slot in np.flatnonzero(val):
                r=dict(date=day,time=f'{day}T{hhmm(slot)}:00',service=s,observed_rps=obs[i,slot],
                       a_rps=sims['a'][0,i,slot],b_rps=sims['b'][0,i,slot],high_threshold_rps=thr)
                for key,w in band.items():
                    r.update({key+'_p'+p:w[j,slot] for j,p in enumerate(['05','50','95'])})
                curves.append(r)
            r=dict(date=day,service=s,observed_hhmm=hhmm(opk[0,i]))
            for key in MODELS:
                pred=spk[key][:,i]
                dif=np.abs(pred-opk[0,i])
                r[key+'_example_hhmm']=hhmm(pred[0])
                r[key+'_circular_mae_min']=float(15*np.minimum(dif,QTR-dif).mean())
            timing.append(r)
        for (s,m),o in omet.items():
            y=float(o[0]); r=dict(date=day,service=s,metric=m,observed=y)
            for key in MODELS:
                arr=smet[key][s,m]
                p05,p50,p95=np.quantile(arr,[.05,.5,.95])
                r.update({key+'_mean':arr.mean(),key+'_p05':p05,key+'_p50':p50,key+'_p95':p95,
                          key+'_crps':proper_score(arr,y)})
            daily.append(r)
        for mod,ms in smet.items():
            frame=pd.DataFrame({f'{s}_{m}':v for (s,m),v in ms.items()})
            frame['date']=day; frame['model']=mod; frame['replicate']=np.arange(N)
            for i,s in enumerate(SERVICES): frame[s+'_peak_clock_min']=15*spk[mod][:,i]
            reps.append(frame)
        meta.append(dict(excluded_date=day,training_dates={s:sorted(tr) for s,tr in zip(SERVICES,training)},
                         mean_fit_dates={s:sorted(group(day,tr)) for s,tr in zip(SERVICES,training)},
                         donor_dates=donor_dates,cross_daytype_donor_fallback=fallback,observed_quarters=int(val.sum()),stats={
                             s:dict(p90_rps=t,alpha=p[1]) for s,p,t in zip(SERVICES,params,thresholds)}, donor_stats=binfo))
    daily=pd.DataFrame(daily)
    digest=[]
    for (s,m),g in daily.groupby(['service','metric'],sort=False):
        r=dict(service=s,metric=m,observed_mean=g.observed.mean())
        for key in MODELS:
            r.update({key+'_mean':g[key+'_mean'].mean(),key+'_mae':(g[key+'_mean']-g.observed).abs().mean(),
                      key+'_coverage':float(((g.observed>=g[key+'_p05']) & (g.observed<=g[key+'_p95'])).mean()),
                      key+'_crps':g[key+'_crps'].mean()})
        digest.append(r)
    files={'daily_metrics':daily,'summary_metrics':pd.DataFrame(digest),'peak_timing':pd.DataFrame(timing),
           'curves_15min':pd.DataFrame(curves),'train_fits':pd.DataFrame(fits)}
    assert len(curves)==2*478 and all(fr.notna().all().all() for fr in files.values())
    for f,v in files.items(): v.to_csv(destination/(f+'.csv'),index=False,float_format='%.10g',encoding='utf-8-sig')
    pd.concat(reps,ignore_index=True).to_csv(destination/'replicate_metrics.csv.gz',index=False,compression='gzip',float_format='%.10g')
    info=dict(raw_source='https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md',
              provenance=provenance,random_seed=SEED,replicates_per_model_per_date=N,
              seed_formula='PCG64(SeedSequence([root_seed, sorted_fold_index_from_zero, method_id])); A:1,B60:2,B30:3,B120:4. Example paths are replicate index 0.',
              model='A and B share a per-service Poisson log-link saturated 96-level time-of-day mean, pooling remaining six days without weekday interactions; NB2 MoM dispersion pooled per service. A draws independent minute counts. B draws joint standardized minute residual blocks, with starts at clock offsets {-30,-15,0,15,30} minutes. For each target block, empirical residuals are centered across eligible donors by offset within block and channel before scaling to target mean and SD. No time wrapping, partial donors or mixed-day pairs. Round then clip at zero. B60 primary, B30/B120 sensitivities.',
              target='All metrics evaluated for a day held out of both sources. Target is distributional similarity, not forward-only day-ahead forecasting. Dates may train on later dates. No external test claim.',
              metrics='Equal-weight mean over leave-one-date-out folds. high is >= service-specific training P90 of complete 15-minute bins in requests/second. Every evaluation uses the common complete 15-minute mask. Peak is maximum clock-aligned quarter mean. Peak time is earliest winning quarter start; circular error averages shortest 24-hour difference from observed across 500 draws. Daily summaries: empirical means, 5/50/95% quantiles; MAE uses per-day ensemble mean. CRPS proper score of empirical distribution, lower better. Coverage is fraction of 5 held-out days inside empirical 5-95% interval, not a confidence interval.',
              clock='Source UTC clock unchanged, no time-zone conversion; in downstream research reinterpreted as simulated local wall-clock.',
              folds=meta)
    if daytype:
        info['model']=info['model'].replace('pooling remaining six days without weekday interactions',
            'using only remaining dates matching held-out weekday/weekend type for mean and NB2 dispersion. The high threshold still uses all six other dates, same as primary. B donors match target day type if available; for Sunday (no paired weekend donor), borrow weekday residual pairs standardized against the weekday fits. Each channel Sunday mean has just one independent Saturday-trained template')
        info['status']='Post hoc diagnostic sensitivity; do not treat as an independent test or tune on these dates.'
    (destination/'model_metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(files['summary_metrics'][['service','metric','observed_mean','a_mean','b_mean','a_mae','b_mae','a_crps','b_crps']].to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--daytype',action='store_true',help='Exploratory sensitivity; compare with unchanged primary fold P90 and available observed dates.')
    main(ap.parse_args().daytype)
