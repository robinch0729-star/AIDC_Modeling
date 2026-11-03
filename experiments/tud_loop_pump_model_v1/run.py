"""TUD loop-group explanatory comparison, isolated from the active AIDC model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def features_for(cfg, group, model):
    rule = cfg["models"][model]["feature_rule"]
    if rule == "none":
        return []
    if rule == "total":
        return ["total_it_mw"]
    features = [f"{group}_it_mw"]
    if rule == "assigned_temperature":
        features += list(cfg["groups"][group]["temperature_columns"])
    return features


def fit(frame, target, features):
    x, y = frame[features].to_numpy(float), frame[target].to_numpy(float)
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite fitting values")
    centers, scales = x.mean(axis=0), x.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.)
    design = np.column_stack([np.ones(len(frame)), (x-centers)/scales])
    coef, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
    require(rank == design.shape[1], f"Rank deficiency: {target}, {features}")
    slopes = coef[1:]/scales
    return {"features": features, "center": centers.tolist(), "scale": scales.tolist(),
            "coefficients": coef.tolist(), "intercept_kw": float(coef[0]-np.dot(slopes,centers)),
            "slopes": dict(zip(features, slopes.tolist())), "n_fit": len(frame),
            "fit_start": str(frame.time.iloc[0]), "fit_end": str(frame.time.iloc[-1]),
            "rank": int(rank), "condition_number": float(singular.max()/singular.min()),
            "feature_min": {c:float(frame[c].min()) for c in features},
            "feature_max": {c:float(frame[c].max()) for c in features},
            "output_unit": "kW", "negative_predictions_clipped": False}


def predict(frame, model):
    x = frame[model["features"]].to_numpy(float)
    design = np.column_stack([np.ones(len(frame)), (x-np.array(model["center"]))/np.array(model["scale"])])
    return design @ np.array(model["coefficients"])


def metrics(actual, prediction):
    y, p = np.asarray(actual,float), np.asarray(prediction,float)
    require(y.shape == p.shape and len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all(), "Invalid metrics")
    err = p-y
    ss = ((y-y.mean())**2).sum()
    return {"n":len(y), "observed_mean_kw":float(y.mean()), "observed_std_kw":float(y.std()),
            "mae_kw":float(np.abs(err).mean()), "rmse_kw":float(np.sqrt((err**2).mean())),
            "bias_kw":float(err.mean()), "r2":float(1-(err**2).sum()/ss) if ss>1e-12 else None,
            "underestimate_p95_kw":float(np.quantile(np.maximum(-err,0),.95)),
            "underestimate_max_kw":float(np.maximum(-err,0).max()),
            "negative_predictions":int((p<0).sum()), "prediction_min_kw":float(p.min())}


def load_data(cfg):
    path = ROOT / cfg["source_workbook"]
    require(sha(path) == cfg["source_sha256"], "Source workbook changed")
    raw = pd.read_excel(path)
    require(raw.shape == (744,40), "Unexpected source shape")
    data = pd.DataFrame({"time":pd.to_datetime(raw.time)})
    quality = []
    it_columns, pump_columns = [], []
    for group, d in cfg["groups"].items():
        # IT channels are W, pump channels kW. Sum each only once.
        data[f"{group}_it_mw"] = raw[d["it_columns"]].sum(axis=1,min_count=len(d["it_columns"]))/1e6
        data[f"{group}_pump_kw"] = raw[d["pump_columns"]].sum(axis=1,min_count=len(d["pump_columns"]))
        it_columns += d["it_columns"]
        pump_columns += d["pump_columns"]
        for feature, column in d["temperature_columns"].items():
            data[feature] = pd.to_numeric(raw[column],errors="raise")
        for c in d["it_columns"]+d["pump_columns"]+list(d["temperature_columns"].values()):
            s = pd.to_numeric(raw[c],errors="raise")
            quality.append({"group":group, "channel":c, "unit":"W" if c in d["it_columns"] else "kW" if c in d["pump_columns"] else "degC",
                            "n":len(s), "missing_count":int(s.isna().sum()), "negative_count":int((s<0).sum()),
                            "zero_count":int((s==0).sum()), "mean":float(s.mean()), "min":float(s.min()), "max":float(s.max()),
                            "unique_values":int(s.nunique())})
    require(len(it_columns)==len(set(it_columns))==4, "IT double count or omission")
    require(len(pump_columns)==len(set(pump_columns))==8, "Pump double count or omission")
    data["total_it_mw"] = data[[f"{g}_it_mw" for g in cfg["groups"]]].sum(axis=1)
    data["total_pump_kw"] = data[[f"{g}_pump_kw" for g in cfg["groups"]]].sum(axis=1)
    require(data.time.is_unique and (data.time.diff().dropna().dt.total_seconds()==3600).all(), "Bad timestamps")
    require(np.isfinite(data.select_dtypes(include="number")).all().all(), "Missing/nonfinite observations")
    old = pd.read_csv(ROOT/"outputs"/cfg["prior_experiment"]/"analysis_data.csv")
    np.testing.assert_array_equal(data.time.to_numpy(),pd.to_datetime(old.time).to_numpy())
    np.testing.assert_allclose(data.total_it_mw,old.it_mw,rtol=0,atol=1e-12)
    np.testing.assert_allclose(data.total_pump_kw,old.rack_loop_pumps_kw,rtol=0,atol=1e-10)
    return data, pd.DataFrame(quality)


def run_fold(data, cfg, fold):
    start,end = pd.Timestamp(fold["fit_end_exclusive"]),pd.Timestamp(fold["eval_end_exclusive"])
    training = data.loc[data.time<start]
    evaluation = data.loc[(data.time>=start)&(data.time<end)]
    require(training.time.max()<evaluation.time.min(), "Temporal leakage")
    records, models, support = [], {}, []
    for model in cfg["models"]:
        total = np.zeros(len(evaluation))
        total_outside = np.zeros(len(evaluation),dtype=bool)
        for group in cfg["groups"]:
            target = f"{group}_pump_kw"
            definition = fit(training,target,features_for(cfg,group,model))
            models[f"{model}/{group}"] = definition
            prediction = predict(evaluation,definition)
            outside = np.zeros(len(evaluation),dtype=bool)
            for feature in definition["features"]:
                low,high = definition["feature_min"][feature],definition["feature_max"][feature]
                mask = ((evaluation[feature]<low)|(evaluation[feature]>high)).to_numpy()
                outside |= mask
                support.append({"fold":fold["id"],"model":model,"group":group,"feature":feature,
                    "fit_min":low,"fit_max":high,"eval_min":evaluation[feature].min(),"eval_max":evaluation[feature].max(),
                    "outside_count":int(mask.sum()),"eval_n":len(evaluation)})
            # Inputs, not measured target values, determine evaluation predictions.
            shuffled = evaluation.copy()
            shuffled[target] = -99999.
            np.testing.assert_array_equal(prediction,predict(shuffled,definition))
            for i,(_,r) in enumerate(evaluation.iterrows()):
                records.append({"fold":fold["id"],"model":model,"group":group,"time":r.time,
                    "observed_kw":r[target],"predicted_kw":prediction[i],"outside_training_range":bool(outside[i])})
            total += prediction
            total_outside |= outside
        for i,(_,r) in enumerate(evaluation.iterrows()):
            records.append({"fold":fold["id"],"model":model,"group":"total","time":r.time,
                "observed_kw":r.total_pump_kw,"predicted_kw":total[i],"outside_training_range":bool(total_outside[i])})
        # Group fitting with a shared total-IT regressor must sum to the direct total fit.
        if model in ("constant","total_it"):
            direct = fit(training,"total_pump_kw",[] if model=="constant" else ["total_it_mw"])
            np.testing.assert_allclose(total,predict(evaluation,direct),rtol=0,atol=1e-10)
    return pd.DataFrame(records),models,support


def main():
    cfg = read(HERE/"config.json")
    prior = ROOT/"outputs"/cfg["prior_experiment"]
    previous_audit = read(prior/"audit.json")
    protected = {Path(p):digest for p,digest in previous_audit["protected_files_sha256_after"].items()}
    for folder in (prior, ROOT/"experiments"/cfg["prior_experiment"]):
        for p in folder.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                protected[p] = sha(p)
    for key in ("source","channel_groups_source"):
        p = ROOT/cfg["mapping_evidence"][key]
        protected[p] = sha(p)
    before = {str(p):sha(p) for p in protected}
    require(all(before[str(p)]==v for p,v in protected.items()), "Existing protected baseline differs")
    data,quality = load_data(cfg)
    predictions, allmodels, support = [], {}, []
    for fold in cfg["folds"]:
        pred,models,sup = run_fold(data,cfg,fold)
        predictions.append(pred)
        allmodels[fold["id"]] = models
        support.extend(sup)
    predictions = pd.concat(predictions,ignore_index=True)
    score, daily, range_scores, cancellation = [],[],[],[]
    for (fold,model,group), part in predictions.groupby(["fold","model","group"],sort=False):
        row = {"fold":fold,"model":model,"group":group,**metrics(part.observed_kw,part.predicted_kw)}
        row["outside_count"] = int(part.outside_training_range.sum())
        score.append(row)
        for day,p in part.groupby(part.time.dt.date):
            daily.append({"fold":fold,"model":model,"group":group,"date":str(day),**metrics(p.observed_kw,p.predicted_kw)})
        for label,mask in (("inside",~part.outside_training_range),("outside",part.outside_training_range)):
            p = part.loc[mask]
            if len(p):
                range_scores.append({"fold":fold,"model":model,"group":group,"feature_range":label,**metrics(p.observed_kw,p.predicted_kw)})
    score = pd.DataFrame(score)
    for fold in [f["id"] for f in cfg["folds"]]:
        for group in list(cfg["groups"])+["total"]:
            b = score.loc[(score.fold==fold)&(score.group==group)&(score.model=="total_it"),"mae_kw"].iloc[0]
            mask = (score.fold==fold)&(score.group==group)
            score.loc[mask,"improvement_vs_total_it_pct"] = 100*(1-score.loc[mask,"mae_kw"]/b)
        for model in cfg["models"]:
            p = predictions.loc[(predictions.fold==fold)&(predictions.model==model)&(predictions.group!="total")].copy()
            p["error"] = p.predicted_kw-p.observed_kw
            pivot = p.pivot(index="time",columns="group",values="error")
            row = {"fold":fold,"model":model,"sum_group_mae_kw":float(pivot.abs().sum(axis=1).mean()),
                   "aggregate_mae_kw":float(pivot.sum(axis=1).abs().mean())}
            row["error_cancellation_fraction"] = 1-row["aggregate_mae_kw"]/row["sum_group_mae_kw"]
            cancellation.append(row)
    # Verify v1 total-IT baseline equivalence for middle/late dates.
    v1 = pd.read_csv(prior/"metrics.csv")
    for fold,split in (("middle","validation"),("late","test")):
        a = score.loc[(score.fold==fold)&(score.group=="total")&(score.model=="total_it"),"mae_kw"].iloc[0]
        b = v1.loc[(v1.target=="rack_loop_pumps_kw")&(v1.model=="it_linear")&(v1.split==split),"mae_kw"].iloc[0]
        require(abs(a-b)<1e-10,"Previous baseline not reproduced")
    after = {str(p):sha(p) for p in protected}
    require(before==after,"Existing model/source/output changed")
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in (("analysis_data",data),("channel_quality",quality),("metrics",score),("predictions",predictions),
                       ("daily_errors",pd.DataFrame(daily)),("feature_support",pd.DataFrame(support)),
                       ("range_errors",pd.DataFrame(range_scores)),("error_cancellation",pd.DataFrame(cancellation))):
        frame.to_csv(OUT/f"{name}.csv",index=False,encoding="utf-8-sig")
    dump(OUT/"coefficients.json",allmodels)
    dump(OUT/"audit.json",{"scope":cfg["scope"],"evaluation_status":cfg["evaluation_status"],
        "source_sha256":cfg["source_sha256"],"config_sha256":sha(HERE/"config.json"),"run_sha256":sha(Path(__file__)),
        "n_observations":len(data),"protected_files_sha256_before":before,"protected_files_sha256_after":after,
        "checks":{"eight_unique_pump_channels":True,"four_unique_it_channels":True,"dlr_no_unmeasured_split":True,
            "group_totals_match_previous":True,"time_forward_fit_only":True,"evaluation_targets_not_inputs":True,
            "shared_input_group_sum_matches_direct_fit":True,"previous_baseline_reproduced":True,
            "protected_files_unchanged":True,"no_resampling_clipping_or_target_cleanup":True},
        "no_active_model_change":True,"transfer_approved":False,
        "limitations":["Previously inspected month: exploratory, no fresh holdout", "Simultaneous observed inputs, not future forecast",
            "Temperatures may reflect control/endogeneity; coefficients not causal sensitivities", "Missing flow, return temperature, RPM and measured on/off",
            "Source-model IT/loop mapping, not independent measured heat balance", "DLR group mixes warm-water and side-cooler loops",
            "One month and narrow TUD operating range; no 20MW AIDC scaling validation"],
        "environment":{"numpy":np.__version__,"pandas":pd.__version__}})
    print(score.loc[score.group=="total",["fold","model","mae_kw","r2","negative_predictions","outside_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
