"""Matched regular / long-high 60h episodes, without fitting the May-14 diagnostic.

Run in the project NLR venv. Native M3+R3 and fleet are unchanged. Dates on
synthetic paths are a calendar template, NOT time-stamped production days.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import sys, json, hashlib, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PROJECT=ROOT/'aidc-dfl-doe-research'
sys.path[:0]=[str(ROOT/'outputs/azure_request_model_v1'),str(PROJECT/'src'),str(ROOT/'Chutes_dataset')]
import model_compare as b60
from generate_it_28d import cached_coefficients
from aidc.workload.fixed_deployment import load_fixed_deployment
from aidc.workload.facility_arrivals import scale_arrivals
from aidc.workload.it_operating_baseline import DATASETS
from aidc.workload.profile_generator import generate_it_profile
import aidc.workload.profile_generator as canonical

EXCLUDE=['2024-05-12','2024-05-13','2024-05-14']
WEEKDAYS=['2024-05-15','2024-05-16']
START='2024-05-12T12:00:00Z'
SEED=20261129
COUNTS={'train':24,'val':6,'test':8}

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(x):
    return hashlib.sha256(x).hexdigest()

def prep():
    data,source=b60.load()
    training={s:{k:x for k,x in data[s].items() if k not in EXCLUDE} for s in b60.SERVICES}
    dlist={};params={};eps={}
    for typ in ['weekend','weekday']:
        ds={s:{k:x for k,x in training[s].items() if b60.is_weekend(k)==(typ=='weekend')} for s in b60.SERVICES}
        assert all(len(x)>0 for x in ds.values())
        dlist[typ]={k:list(v) for k,v in ds.items()}
        params[typ]=[b60.fit(ds[s]) for s in b60.SERVICES]
    donors=sorted(set(training['code'])&set(training['conversation']))
    assert donors==WEEKDAYS
    z=np.stack([np.stack([(training[s][dt]-p[0])/p[2] for s,p in zip(b60.SERVICES,params['weekday'])]) for dt in donors])
    eps=dict(weekday=z,weekend=z)
    cut=np.array([p[3] for p in params['weekday']])
    # Candidate stress magnitudes depend only on TRAINING-source weekday P90s.
    # Only use internally complete observed contiguous blocks with a moderate
    # common gain. Ceil to the next thousandth to retain P90 after rounding.
    candidate=[]
    for dt in donors:
        pair=np.stack([training[s][dt] for s in b60.SERVICES])
        for hours in (2,3,4):
            for t in range(14*60,20*60-hours*60+1,15):
                block=pair[:,t:t+hours*60]
                floor=block.reshape(2,-1,15).mean(axis=-1).min(axis=-1)/60
                gain=np.ceil(1000*max(1.,*(cut+.002)/floor))/1000
                if gain<=1.4: candidate.append(dict(donor=dt,start=t,hours=hours,gain=float(gain)))
    # Hold out the May16 contiguous stress templates from training.
    # Val and test may share raw donor time; disjoint block IDs and base seeds.
    # This is a same-simulator test, not a source-independent external test.
    bank={}
    rng=np.random.default_rng(SEED)
    for h in (2,3,4):
        for dt in donors:
            cand=[x for x in candidate if x['donor']==dt and x['hours']==h]
            cand=[cand[i] for i in rng.permutation(len(cand))]
            if dt==donors[0]:bank['train',h]=cand
            else:
                bank['val',h]=cand[::2];bank['test',h]=cand[1::2]
    rows=[]; req=[]; base=0
    def append(label,d,kind,idx,in_a,in_b,extra=None):
        row=dict(id=label,split=d,kind=kind,pair_id=idx,in_a=bool(in_a),in_b=bool(in_b))
        if extra:row.update(extra)
        rows.append(row)
    for fold,(sp,n) in enumerate(COUNTS.items()):
        days=[]
        for day,typ in enumerate(['weekend','weekday','weekday']):
            ss=np.random.SeedSequence([SEED,fold,day,0])
            with patch.object(b60,'N',n):
                x,_=b60.blocks(np.random.default_rng(ss),eps[typ],params[typ],60)
            days.append(x[:,:,720:] if day==0 else x)
        normals=np.concatenate(days,axis=2); assert normals.shape==(n,2,3600)
        active=0
        for i,a in enumerate(normals):
            hasstress=(i%2==1 or sp!='train')
            ident=f'{sp}_{i:02d}'
            append(ident+'_normal',sp,'normal',base+i,sp=='train',sp=='train' and not hasstress)
            req.append(a)
            if not hasstress:continue
            h=(2,3,4)[active%3];pool=bank[sp,h];ev=pool[(active//3)%len(pool)];active+=1
            minutes=h*60;t=ev['start'];ramp=15
            src=np.stack([training[s][ev['donor']][t-ramp:t+minutes+ramp] for s in b60.SERVICES])
            src=src*ev['gain']
            a2=a.copy();start=2160+t-ramp; end=2160+t+minutes+ramp
            w=np.r_[np.arange(1,ramp+1)/(ramp+1),np.ones(minutes),np.arange(ramp,0,-1)/(ramp+1)]
            a2[:,start:end]=np.rint((1-w)*a[:,start:end]+w*src).astype(a.dtype)
            assert (a2[:,2160+t:2160+t+minutes].reshape(2,-1,15).mean(axis=2)/60 >= cut[:,None]).all()
            assert np.array_equal(a2[:,:1440],a[:,:1440])
            append(ident+'_stress',sp,'stress',base+i,False,sp=='train',ev);req.append(a2)
        base+=n
    orig=np.concatenate([np.stack([data[s][d] for s in b60.SERVICES])[:,720 if j==0 else 0:] for j,d in enumerate(EXCLUDE)],axis=1)
    assert orig.shape==(2,3600) and np.isfinite(orig).all()
    append('original_requests_20240514','diagnostic','original',-1,False,False)
    req.append(orig.astype('int32'))
    req=np.stack(req)
    assert req.dtype==np.int32 and len(rows)==65
    for tag in ('in_a','in_b'): assert sum(r[tag] for r in rows)==24
    assert all(not r['in_a'] and not r['in_b'] for r in rows if r['split']!='train')
    for s in COUNTS:
        ids={r['pair_id'] for r in rows if r['split']==s}
        assert not any(r['pair_id'] in ids for r in rows if r['split']!=s)
    np.save(OUT/'request_paths_1min.npy',req)
    checks=read(ROOT/'outputs/azure_nlr_it_b_v1/engine_metadata.json')['code_provenance']
    for key,chash in checks.items(): assert sha((ROOT/key).read_bytes())==chash,key
    paired_joint_high={}
    for dt in donors:
        q=np.stack([b60.quarter(training[s][dt]) for s in b60.SERVICES])
        flag=(q>=cut[:,None]).all(axis=0)
        paired_joint_high[dt]={'minutes':int(flag.sum()*15),'longest_min':int(b60.longest(flag))}
    return rows,dict(source=source,raw_source_excluded_dates=EXCLUDE,raw_fit_dates=dlist,
        template='Sun noon through Wed midnight, synthetic weekday ramp. 2024-05-13 12:00 origin / May14 delivery; no 9h shift.',
        valid_as='Controlled retrospective simulation; donor dates can follow May14 and no claim to have predicted it prospectively. No cross-platform or independent measured accuracy.',
        raw_boundary='Full raw May12 through May14 excluded from B mean/residual/gain fitting. Prior NLR fleet frozen including historical design; not an external facility or full-pipeline blind split.',
        regular='Existing daytype B60 exactly: synchronous two-service resampling, 60-minute blocks, same phase jitter/NB normalization. Day draws independent conditional on daytype; no measured multi-day persistence inferred. Sunday uses centered weekday residuals because there is no paired weekend donor. Continuous NLR states across midnight.',
        high='Counterfactual only. Take contiguous paired same-date 2,3,4h selection from 14:00 to 20:00 (start at quarter hour); common gain = smallest >=1 that puts BOTH services at/above respective training weekdays P90 in every complete 15min quarter (rounded up to 0.001); cap gain at 1.4; 15-min gradual shoulders outside event. Not observed high-load frequency or validated AIDC peak distribution; no power-space clipping, future test answers or May14 calibration.',
        weekday_p90_service_rps=dict(zip(b60.SERVICES,cut)),paired_donor_observed_joint_high=paired_joint_high,seed=SEED,
        split='Disjoint base-family RNG draws. Normal/stress twins share past 24h and all request bins outside the delivery-day event/shoulders. A:24 normal; B:12 of the same normal + 12 stress twins of remaining same families. Val:6 normal+6 stress. Test:8+8. No inference of test event identity from X. Same-donor regular simulator across splits; contiguous stress-day donor May15 for train / May16 for val & test, disjoint candidate IDs between val/test but raw minutes may overlap. No independent Azure date holdout for synthetic splits.',
        generator='Fixed existing NLR deployment and service allocation; only minute requests changed; 0.1s causal R3+M3 with fixed 20261006 arrival/residual seeds, 120s native burn-in, 5min power aggregation. Original diagnostic is exact archived trace slice, so reference aligned to entire original R3 trajectory.',
        scope='Synthetic weekday delivery conditional on preceding Sunday/Monday. No claim of weekend delivery robustness.',
        frozen_code_sha256=checks)

def init_worker():
    global CFG,DEP,PARAM,LIB,MINS
    CFG=read(PROJECT/'configs/fixed_instance_profiles_v1.json')
    DEP=load_fixed_deployment(CFG,PROJECT)
    pths={k:PROJECT/CFG['inputs'][k] for k in ['m3_parameters','residual_parameters']}
    for k,p in pths.items(): assert sha(p.read_bytes())==CFG['input_sha256'][k]
    fit=pd.read_csv(pths['m3_parameters']).set_index('prompt_dataset')
    PARAM={s:fit.loc[name].to_dict() for s,name in DATASETS.items()}
    LIB=pd.read_csv(pths['residual_parameters']);MINS=np.load(OUT/'request_paths_1min.npy',mmap_mode='r')

def power_worker(ix):
    tar=OUT/'power_cache'/f'episode_{ix:03d}.npz'
    x=MINS[ix]; dg=sha(x.tobytes())
    if tar.exists():
        with np.load(tar) as z:
            if str(z['digest'])==dg:return ix
    inp={}
    for j,s in enumerate(DATASETS):
        packed=np.zeros(x.shape[-1]*60,'int64');packed[::60]=x[j]
        inp[s]=scale_arrivals(packed,DEP.request_multiplier,'conditional_60s',CFG['arrival_seed']+j)
        np.testing.assert_array_equal(inp[s].reshape(-1,60).sum(axis=1),x[j].astype('int64')*DEP.request_multiplier)
    with patch.object(canonical,'locked_coefficients',cached_coefficients):
        fr,_,au=generate_it_profile(inp,DEP,PARAM,LIB,start_utc=START,residual_seed=CFG['residual_seed'],burn_seconds=CFG['residual_burn_in_s'])
    assert au['energy_check']['passed'] and len(fr)==720
    np.savez_compressed(tar,it=fr.it_power_mw.to_numpy(),digest=dg,error=float(au['energy_check']['absolute_error_mwh']))
    return ix

def summary(it,rows):
    # Frozen training-normal power cutoff for all held-out diagnostic summaries.
    day=it[:,432:].reshape(len(rows),96,3).mean(axis=2)
    threshold=float(np.quantile(day[[r['in_a'] and r['in_b'] for r in rows]],.9))
    qq=day>=threshold
    for i,r in enumerate(rows):
        b=qq[i]
        runs=np.diff(np.r_[False,b,False].astype(int));lo=np.flatnonzero(runs==1);hi=np.flatnonzero(runs==-1)
        r.update(delivery_peak15_mw=day[i].max(),delivery_high_total_min=15*b.sum(),delivery_longest_high_min=15*(max(hi-lo) if len(hi) else 0))
    pd.DataFrame(rows).to_csv(OUT/'episode_manifest.csv',index=False,encoding='utf-8-sig',float_format='%.10g')
    return threshold

def run(workers):
    (OUT/'power_cache').mkdir(exist_ok=True); rows,meta=prep()
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as ex:
        for j,_ in enumerate(as_completed([ex.submit(power_worker,i) for i in range(len(rows)-1)]),1):
            if j%8==0: print(f'{j}/{len(rows)-1} exact synthetic NLR profiles',flush=True)
    it=[];errs=[]
    for i in range(len(rows)-1):
        with np.load(OUT/'power_cache'/f'episode_{i:03d}.npz') as z:
            it.append(z['it']);errs.append(float(z['error']))
    with np.load(ROOT/'outputs/azure_nlr_it_b_v1/it_profiles_5min.npz') as old:
        t=pd.to_datetime(old['timestamps'].astype(str),utc=True)
        mask=(t>=pd.Timestamp(START))&(t<pd.Timestamp(START)+pd.Timedelta(hours=60))
        np.testing.assert_array_equal(t[mask].asi8,pd.date_range(START,periods=720,freq='5min').asi8)
        it.append(old['ref_mw'][mask])
    it=np.stack(it)
    assert it.shape==(65,720) and np.isfinite(it).all() and it.min()>0
    hsh={}
    for i,r in enumerate(rows):
        k=r['pair_id']
        if k not in hsh:hsh[k]=it[i,:288]
        else:np.testing.assert_array_equal(hsh[k],it[i,:288])
    meta['train_normal_delivery_p90_mw']=summary(it,rows)
    meta['threshold_source']='Shared 12 training-normal delivery days (24 clock hours per episode; 96 fixed quarter averages) common to both arms.'
    meta['max_energy_roundtrip_error_mwh']=max(errs)
    meta['artifacts']={'request_paths_1min.npy':'[65,2,3600] offered counts/min before common 1232 multiplier. Same order as episode_manifest, code then conversation.',
        'episodes.npz':'it_mw [65,720] native M3+R3 mean MW. X [:,:288] prior 24h; y [:,288:] future 36h. id, split, kind, in_a, in_b, pair_id, synthetic UTC calendar labels timestamp_utc [720].',
        'episode_manifest.csv':'row order identical to arrays, including stress gains/onsets and delivery-day high-duration (common training-only threshold).'}
    mats={k:np.array([r[k] for r in rows]) for k in ['id','split','kind','in_a','in_b','pair_id']}
    mats['timestamp_utc']=np.array(pd.date_range(START,periods=720,freq='5min').strftime('%Y-%m-%dT%H:%M:%SZ'),dtype='U20')
    (OUT/'generation_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    tmp=OUT/'episodes_ready.npz';np.savez_compressed(tmp,it_mw=it,**mats);tmp.replace(OUT/'episodes.npz')
    print('Completed',it.shape,'threshold',meta['train_normal_delivery_p90_mw'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6)
    run(ap.parse_args().workers)
