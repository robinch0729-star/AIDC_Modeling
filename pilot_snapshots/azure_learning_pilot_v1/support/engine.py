"""Transfer existing Azure weekday/weekend B (B60) requests to frozen NLR M3+R3.

Run with: NLR_dataset/.venv/Scripts/python.exe outputs/azure_nlr_it_b_v1/engine.py
Original source minutes, multiplier, fleet, arrival rule, M3, R3, seeds, and
continuous native clock are all held fixed; only the offered minute counts vary.
"""
from pathlib import Path
import os, sys, json, argparse, hashlib, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch

for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PROJ = ROOT/'aidc-dfl-doe-research'
PREV = ROOT/'outputs/azure_request_model_v1'
sys.path[:0] = [str(PREV), str(PROJ/'src'), str(ROOT/'Chutes_dataset')]
import numpy as np
import pandas as pd
import model_compare as prior
from generate_it_28d import cached_coefficients
from aidc.workload.fixed_deployment import load_fixed_deployment
from aidc.workload.it_operating_baseline import DATASETS
from aidc.workload.facility_arrivals import scale_arrivals
from aidc.workload.profile_generator import generate_it_profile
import aidc.workload.profile_generator as canonical

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def source(n):
    data,prov=prior.load()
    services=prior.SERVICES
    common=sorted(set(data[services[0]]) & set(data[services[1]]))
    sets=[]; refs=[]; origstats=pd.read_csv(PREV/'daytype_sensitivity/replicate_metrics.csv.gz').query("model=='b'")
    curves=pd.read_csv(PREV/'daytype_sensitivity/curves_15min.csv')
    for k,day in enumerate(common):
        training=[{dt:x for dt,x in data[s].items() if dt!=day} for s in services]
        group=lambda dt,tr:{d:x for d,x in tr.items() if prior.is_weekend(d)==prior.is_weekend(dt)}
        params=[prior.fit(group(day,tr)) for tr in training]
        donors=sorted(set(training[0]) & set(training[1]))
        matching=[dt for dt in donors if prior.is_weekend(dt)==prior.is_weekend(day)]
        eps=[]
        for dt in (matching or donors):
            pars=params if matching else [prior.fit(group(dt,tr)) for tr in training]
            eps.append([(tr[dt]-p[0])/p[2] for tr,p in zip(training,pars)])
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([prior.SEED,k,2])))
        b,info=prior.blocks(rng,np.asarray(eps),params,60)
        orig=np.stack([data[s][day] for s in services])
        valid=np.all(np.isfinite(prior.quarter(orig)),axis=0)
        q=prior.quarter(b)[:,:,valid]
        for si,svc in enumerate(services):
            expected=origstats.query('date == @day').sort_values('replicate')
            np.testing.assert_allclose(q[:,si,:].max(axis=-1),expected[svc+'_peak_rps'],rtol=1e-8)
            np.testing.assert_array_equal(np.flatnonzero(valid)[q[:,si,:].argmax(axis=-1)]*15,expected[svc+'_peak_clock_min'])
            np.testing.assert_allclose(q[0,si,:],curves.query('date==@day and service==@svc').b_rps,rtol=1e-8)
        sets.append(b[:n]);refs.append(orig)
    observed=np.concatenate(refs,axis=1)[:,5:-5]
    assert np.isfinite(observed).all()
    minute=np.concatenate(sets,axis=2)[:,:,5:-5].copy()
    arr=np.concatenate([observed.astype(np.int32)[None],minute],axis=0)
    np.save(OUT/'engine_minute_counts.npy',arr)
    return common,prov

def setup():
    global CFG,DEP,PARAMS,LIB,MINS
    CFG=read(PROJ/'configs/fixed_instance_profiles_v1.json')
    DEP=load_fixed_deployment(CFG,PROJ)
    paths={k:PROJ/CFG['inputs'][k] for k in ('m3_parameters','residual_parameters','source_counts')}
    assert all(digest(p)==CFG['input_sha256'][k] for k,p in paths.items())
    fit=pd.read_csv(paths['m3_parameters']).set_index('prompt_dataset')
    PARAMS={s:fit.loc[name].to_dict() for s,name in DATASETS.items()}
    LIB=pd.read_csv(paths['residual_parameters'])
    MINS=np.load(OUT/'engine_minute_counts.npy',mmap_mode='r')
    with np.load(paths['source_counts']) as src:
        for i,s in enumerate(DATASETS):
            np.testing.assert_array_equal(MINS[0,i],src[s].reshape(-1,60).sum(axis=1))

def single(ix):
    t=time.monotonic();counts={}
    for i,svc in enumerate(DATASETS):
        mins=MINS[ix,i]
        packed=np.zeros(mins.size*60,np.int64);packed[::60]=mins
        counts[svc]=scale_arrivals(packed,DEP.request_multiplier,'conditional_60s',CFG['arrival_seed']+i)
        np.testing.assert_array_equal(counts[svc].reshape(-1,60).sum(axis=1),mins.astype(np.int64)*DEP.request_multiplier)
    with patch.object(canonical,'locked_coefficients',cached_coefficients):
        frame,native,stats=generate_it_profile(counts,DEP,PARAMS,LIB,start_utc='2024-05-12T00:05:00Z',
            residual_seed=CFG['residual_seed'],burn_seconds=CFG['residual_burn_in_s'])
    assert len(frame)==1438 and stats['energy_check']['passed'] and (frame.it_power_mw>0).all()
    if ix==0:
        orig=pd.read_csv(PROJ/CFG['inputs']['baseline_directory']/'it_profiles_5min.csv')
        np.testing.assert_array_equal(pd.to_datetime(orig.interval_start_utc,utc=True),pd.to_datetime(frame.interval_start_utc,utc=True))
        diff=np.max(np.abs(orig.it_power_seed_20261006_mw-frame.it_power_mw))
        assert diff<=CFG['baseline_power_tolerance_mw'],diff
        print('REPLAY REFERENCE verified; max error',repr(float(diff)),flush=True)
    out=OUT/'engine_runs'/f'path_{ix:03d}.npz'
    np.savez_compressed(out,mw=frame.it_power_mw.to_numpy(),m3=frame.m3_steady_mw.to_numpy(),source_digest=digest_array(ix),
            max_input_per_instance=[max(native[s+'_rate_per_instance_rps']) for s in DATASETS],
            min_native_lower=stats['native_power_conservative_lower_bound_mw'],
            energy_error_mwh=stats['energy_check'].get('absolute_error_mwh',0.))
    return ix,time.monotonic()-t

def digest_array(ix): return hashlib.sha256(MINS[ix].tobytes()).hexdigest()

def run(n,workers):
    dates,provenance=source(n)
    setup()
    run_dir=OUT/'engine_runs';run_dir.mkdir(exist_ok=True)
    done={}
    for ix in range(n+1):
        pp=run_dir/f'path_{ix:03d}.npz'
        if pp.exists():
            with np.load(pp) as a:
                assert str(a['source_digest'])==digest_array(ix)
            done[ix]=True
    print(f'Generating {n} exact native-R3 paths plus original, {workers} workers, {len(done)} matching cached',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=setup) as pool:
        fs=[pool.submit(single,i) for i in range(n+1) if i not in done]
        for f in as_completed(fs):
            i,secs=f.result();print(f'finished index {i} ({secs:.1f}s)',flush=True)
    power=[];steady=[];rr=[];errs=[];lower=[]
    for ix in range(n+1):
        with np.load(run_dir/f'path_{ix:03d}.npz') as a:
            power.append(a['mw']);steady.append(a['m3']);rr.append(a['max_input_per_instance'])
            errs.append(float(a['energy_error_mwh']));lower.append(float(a['min_native_lower']))
    times=pd.date_range('2024-05-12 00:05',freq='5min',periods=1438).strftime('%Y-%m-%dT%H:%M:%S').to_numpy(dtype='U19')
    tmp=OUT/'engine_assembling.npz'
    np.savez_compressed(tmp,timestamps=times,ref_mw=power[0],b_mw=np.stack(power[1:]),
                        ref_m3_mw=steady[0],b_m3_mw=np.stack(steady[1:]),b_replicate_id=np.arange(n))
    tmp.replace(OUT/'it_profiles_5min.npz')
    archived=pd.read_csv(PROJ/CFG['inputs']['baseline_directory']/'it_profiles_5min.csv')
    err=np.abs(archived.it_power_seed_20261006_mw-power[0]).max()
    meta=dict(request_model='Original B60 weekday/weekend from daytype_sensitivity; not paired-day alternative',source_dates=dates,
        n_exact_paths=n,replicate_ids=list(range(n)),request_root_seed=prior.SEED,request_seed_formula='SeedSequence([260514, index of common date, 2]); B60 regenerated using 500 draws then deterministic first n; peak time/size validated against all 500 archived B request draws on all 5 dates.',
        request_archive_location=str(PREV/'daytype_sensitivity'),original_request_provenance=provenance,
        path_semantics='Same-index daily held-out B draws concatenated chronologically for five-day transfer. Not learned interday persistence or 50 independent measured traces. Sunday residual fallback uses standardized weekdays.',
        grid='Azure UTC wall-clock labels unchanged; in scenario same clock simulated locally, no timezone offset. From 2024-05-12 00:05 inclusive through 2024-05-16 23:55 exclusive. Edge bins removed exactly as archived.',
        arrays='timestamps ISO bin starts (naive wall-clock); ref_mw [1438] and b_mw [n,1438] full M3+R3; ref_m3_mw, b_m3_mw for optional sensitivity. Engine minute counts array: path axis first (0=observed; 1+i=B index i), service axis second (code,conversation), minute axis last; original source-scale requests per minute (before multiplier).',
        frozen_config=CFG,common_rng_note='Same arrival/residual RNG seeds and canonical sampling rule for every profile. Count-dependent draws/coefficients can change realized noise; the residual path is not pasted or assumed identical.',
        power_model='1-min observed/B source counts scaled using K, canonical conditional_60s -> 1s per-instance arrivals; frozen M3 + R3 independent summed native 0.1s innovations, averaged to 1s then 5min. No new fit, no calibrating B to actual peak, no scaling of power. No midnight state resets. As in the original generator, below 1 rps M3 continues to zero while R3 uses the 1-rps boundary; rates above 100 rps are rejected instead of clipped. Offered arrivals are not measured throughput; IT-only outputs do not include auxiliary power or networking.',
        code_provenance={str(p.relative_to(ROOT)):digest(p) for p in [PREV/'model_compare.py',PROJ/'configs/fixed_instance_profiles_v1.json',
            PROJ/'src/aidc/workload/profile_generator.py',PROJ/'src/aidc/workload/it_operating_baseline.py',
            PROJ/'src/aidc/workload/facility_arrivals.py',ROOT/'Chutes_dataset/generate_it_28d.py']},
        tests={'archived_raw_replay_max_error_mw':float(err),'n_replayed_bins':1438,'archive_tolerance_mw':CFG['baseline_power_tolerance_mw'],
               'generator_upper_rate_rejection_boundary_rps_per_instance':100,'max_realized_per_instance_rps_by_service':dict(zip(DATASETS,np.max(rr,axis=0).tolist())),
               'one_second_to_five_minute_energy_conservation':'passed for each path','max_1s_to_5min_energy_error_mwh':max(errs),
               'conservative_native_lower_bound_over_all_paths_mw':min(lower),'curve_sample_matches_prior_request_figure':True})
    (OUT/'engine_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=50);p.add_argument('--workers',type=int,default=5)
    a=p.parse_args();assert 1<=a.count<=prior.N and a.workers>=1;run(a.count,a.workers)
