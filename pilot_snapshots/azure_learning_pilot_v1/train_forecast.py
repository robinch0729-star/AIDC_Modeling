"""Matched-data pilot: same direct ridge forecaster for both training sets.

One noon-origin example is a single 60 h path. Fit X -> whole 36 h future using
the 24 h IT measurements ONLY. Neither scenario labels nor future requests, prices,
dispatch or other scenario-conditional helpers are forecast inputs.
"""
from pathlib import Path
import json
import hashlib
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
HISTORY, HORIZON, DELIVERY_START = 288, 432, 144
MODEL_KEYS = ["naive","a","b"]
RIDGE_PENALTY = 1.0
MIN_FEATURE_SD_MW = 0.2


def features(history):
    """13 fixed inputs: 12 successive 2 h means; latest 15 min mean."""
    h = np.asarray(history)
    assert h.ndim == 2 and h.shape[1] == HISTORY
    return np.column_stack([h.reshape(len(h),12,24).mean(axis=-1),h[:,-3:].mean(axis=1)])


def fit(history, future):
    h, y = np.asarray(history), np.asarray(future)
    assert y.shape == (len(h),HORIZON)
    x = features(h)
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0),MIN_FEATURE_SD_MW)
    xn = (x-mu)/sd
    intercept = y.mean(axis=0)
    w = np.linalg.solve(xn.T @ xn + np.eye(x.shape[1])*(RIDGE_PENALTY*len(x)),xn.T @ (y-intercept))
    return dict(mean=mu, scale=sd, intercept=intercept, weights=w,
                floor=np.array(y.min()),ceiling=np.array(y.max()))


def infer(model, history):
    x = (features(history)-model["mean"])/model["scale"]
    raw = model["intercept"] + x @ model["weights"]
    pred = np.clip(raw,model["floor"],model["ceiling"])
    return pred, int(np.count_nonzero(raw!=pred))


def seasonal_naive(history):
    assert history.ndim==2 and history.shape[1]==HISTORY
    return history[:,np.arange(HORIZON)%HISTORY]


def clock(m):
    return f"{int(m)//60:02d}:{int(m)%60:02d}"


def metric(actual, pred, thr):
    assert len(actual)==len(pred)==HORIZON and int(DELIVERY_START)%3==0
    y, p = actual[DELIVERY_START:],pred[DELIVERY_START:]
    ya, pa = y.reshape(-1,3).mean(axis=1),p.reshape(-1,3).mean(axis=1)
    peak, peaky = int(pa.argmax()), int(ya.argmax())
    det, true = pa>=thr, ya>=thr
    return dict(mae36_mw=float(np.mean(np.abs(pred-actual))), mae_day_mw=float(np.mean(np.abs(p-y))),
                mae_event14_20_mw=float(np.mean(np.abs((p-y)[14*12:20*12]))),
                actual_peak_mw=float(ya[peaky]),pred_peak_mw=float(pa[peak]),
                peak_bias_mw=float(pa[peak]-ya[peaky]),peak_abs_error_mw=float(abs(pa[peak]-ya[peaky])),
                actual_peak_start=clock(15*peaky),pred_peak_start=clock(15*peak),
                peak_time_abs_error_min=int(abs(peak-peaky)*15),
                actual_high_min=int(15*true.sum()),pred_high_min=int(15*det.sum()),
                high_bias_min=int(15*(det.sum()-true.sum())),high_abs_error_min=int(15*abs(det.sum()-true.sum())),
                high_missed_min=int(15*(true&~det).sum()),high_false_min=int(15*(det&~true).sum()))


def summarize(df):
    cols = [c for c in df.columns if c.endswith("_mw") or c.endswith("_min")]
    tab = df.groupby(["split","group","model"],sort=True,as_index=False).agg(
            n=("episode_id","size"), **{c:(c,"mean") for c in cols})
    return tab


def main():
    src = OUT / "episodes.npz"
    with np.load(src,allow_pickle=False) as z:
        data = z["it_mw"].astype(float)
        ids,split,kind = (z[k].astype(str) for k in ["id","split","kind"])
        pair_ids = z["pair_id"].copy()
        train_a,train_b = (z[k].astype(bool) for k in ["in_a","in_b"])
    tr = split=="train"
    train_a &= tr;train_b &= tr
    assert data.shape == (len(ids), HISTORY+HORIZON),data.shape
    assert np.isfinite(data).all() and np.all(data>0)
    assert len(set(ids)) == len(ids) and train_a.sum()==train_b.sum()>0
    assert (kind[train_a]=="normal").all() and set(kind[train_b])=={"normal","stress"}
    assert not np.any(np.isin(split,["test","val","diagnostic"]) & (train_a|train_b))
    shared = train_a & train_b & (kind=="normal"); assert shared.any()
    past, future = data[:,:HISTORY],data[:,HISTORY:]
    # Fixed comparison cutoff: target-day complete quarters of ordinary episodes
    # shared by both TRAIN sets; never computed from val/test or May 14.
    thr = float(np.quantile(future[shared,DELIVERY_START:].reshape(-1,3).mean(axis=1),.90))
    models = {k:fit(past[m],future[m]) for k,m in [("a",train_a),("b",train_b)]}
    preds={k:infer(v,past)[0] for k,v in models.items()}
    preds["naive"] = seasonal_naive(past)
    for k, select in [("a",train_a),("b",train_b)]:
        # Reproduces model without access to any other episode; assertion
        # checks predictions remain unchanged if unrelated rows are excluded.
        trimmed=fit(data[select,:HISTORY],data[select,HISTORY:])
        np.testing.assert_allclose(infer(trimmed,past)[0],preds[k],atol=1e-12,rtol=1e-12)
    rows=[]
    groups = np.asarray([{"normal":"normal","stress":"high","original":"may14"}[s] for s in kind])
    mask_test = (split=="test")|(split=="diagnostic")
    mask_scores = mask_test|(split=="val")
    assert (groups=="may14").sum()==1 and mask_test[groups=="may14"].all()
    for i in np.where(mask_scores)[0]:
        for k in MODEL_KEYS:
            rows.append(dict(episode_id=ids[i],split=split[i],group=groups[i],model=k,
                             **metric(future[i],preds[k][i],thr)))
    df = pd.DataFrame(rows); sm=summarize(df)
    # Triangle inequality: p is identical for a normal/stress twin, therefore
    # (|p-y0|+|p-y1|)/2 >= |y1-y0|/2. This is a lower bound in this artificial,
    # balanced test only, not a bound on real-world forecast skill.
    bounds=[]
    for pid in np.unique(pair_ids[split=="test"]):
        ix=np.flatnonzero((pair_ids==pid)&(split=="test"))
        assert len(ix)==2 and set(groups[ix])=={"normal","high"}
        i,j=ix
        np.testing.assert_array_equal(past[i],past[j])
        for m in MODEL_KEYS: np.testing.assert_allclose(preds[m][i],preds[m][j],atol=1e-12,rtol=1e-12)
        ci=metric(future[i],future[i],thr);cj=metric(future[j],future[j],thr)
        bounds.append(dict(pair_id=str(pid),mae36_floor_mw=np.abs(future[j]-future[i]).mean()/2,
            day_peak_abs_err_floor_mw=abs(ci["actual_peak_mw"]-cj["actual_peak_mw"])/2,
            day_high_abs_err_floor_min=abs(ci["actual_high_min"]-cj["actual_high_min"])/2))
    bd=pd.DataFrame(bounds)
    bd.to_csv(OUT/"paired_error_floors.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    # Constant peak/high threshold is metadata, not a feature or target.
    df.to_csv(OUT/"forecast_by_episode.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
    sm.to_csv(OUT/"forecast_summary.csv",index=False,encoding="utf-8-sig",float_format="%.10g")
    np.savez_compressed(OUT/"forecast_predictions.npz",episode_id=ids[mask_test],group=groups[mask_test],
                       actual=future[mask_test],history=past[mask_test],forecast_naive=preds["naive"][mask_test],
                       forecast_a=preds["a"][mask_test],forecast_b=preds["b"][mask_test],
                       delivery_slice=np.array([DELIVERY_START,HORIZON]),high_threshold_mw=thr)
    np.savez_compressed(OUT/"ridge_models.npz",**{k+"_"+name:val for k,mdl in models.items() for name,val in mdl.items()})
    srchash = hashlib.sha256(src.read_bytes()).hexdigest()
    meta=dict(input_file=src.name,input_sha256=srchash,python=sys.version.split()[0],numpy=np.__version__,
              time="24 h historical average IT MW ending just before noon; 36 h future starts noon. Target day = steps [144:432] (midnight through midnight).",
              predictors="thirteen history-only features (twelve chronological 2hour means and immediately preceding 15min mean). Calendar is identical across episodes; no scenario label, stress amplitude, future input, or target-day total is available at inference.",
              model="One deterministic 13-feature multioutput ridge; separate intercept and weight vector per 5min lead. Ordinary squared error plus L2. Standardize using fitted arm only with 0.2MW SD floor. Fixed normalized L2=1 (normal equations use n x 1). Inferences clipped to min/max future load in that arm's training set only.",
              baseline="seasonal-naive: repeat the last observed 24h by clock, recycling that history for leads over 24h. Never takes a future value as lag.",
              comparison="Matched training set sizes, same feature function, penalty and downstream configuration. Validation and test are synthetic replicas; May14 is an explicitly known diagnostic (not an independent outer test). This is conventional prediction-error training in both arms; NOT DFL.",
              threshold_mw=thr,threshold_definition="P90 of target-day clock-aligned 15min mean power from only the general TRAIN episodes shared by both arms; fixed thereafter across cases and models. Not the earlier 19.305 MW reference cutoff.",
              primary_metrics="MAE36, target-day 15min peak absolute error, target-day high duration absolute error. Also peak time error in minutes on the same calendar day; earliest maximizer on exact ties; high is >= threshold. Peak bias and high bias = predicted minus observed. Summary gives same-case arithmetic means, not duration of the mean curve.",
              fit_count={"a":int(train_a.sum()),"b":int(train_b.sum()),"common_for_threshold":int(shared.sum())},
              fit_ids={"a":ids[train_a].tolist(),"b":ids[train_b].tolist()},
              balanced_paired_test_lower_bounds={k:float(v) for k,v in bd.drop(columns="pair_id").mean().items()},
              bound_scope="On the 8 equally weighted synthetic test twin pairs ONLY, twins have exactly identical histories. One deterministic load-only forecast per pair implies mean absolute error at least half the absolute difference of the two outcomes; similarly for peak and high duration. Not an estimate of natural stress probability.",
              heldout_diagnostic_ids=ids[split=="diagnostic"].tolist(),heldout_test_ids=ids[split=="test"].tolist(),
              validation_policy="Hyperparameters and equal-arm workflow predeclared, not selected on val/test. Val reported separately for debugging.",
              model_ranges={k:dict(min_mw=float(m["floor"]),max_mw=float(m["ceiling"]),
                  heldout_clipped_points=infer(m,past[mask_test])[1],heldout_total_points=int(mask_test.sum()*HORIZON)) for k,m in models.items()})
    (OUT/"forecast_report.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{train_a.sum()} / {train_b.sum()} training; {mask_test.sum()} evaluated; cutoff {thr:.4f}MW.")
    print(sm[["split","group","model","n","mae36_mw","peak_abs_error_mw","high_abs_error_min"]].to_string(index=False))


if __name__ == "__main__":
    main()
