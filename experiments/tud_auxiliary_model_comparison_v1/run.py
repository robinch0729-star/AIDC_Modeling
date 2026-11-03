"""Isolated Step-2 TUD model comparison. No edits to active AIDC models.

The fits describe simultaneous measured IT/ambient/auxiliary relationships.
They are not forecasts or validated 5-minute/AIDC operating models.
"""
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


def fit_model(frame, target, features):
    y = frame[target].to_numpy(dtype=float)
    x = frame[features].to_numpy(dtype=float)
    require(len(y) > len(features) + 1 and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid fitting inputs")
    centers = x.mean(axis=0) if features else np.empty(0)
    scales = x.std(axis=0, ddof=0) if features else np.empty(0)
    scales = np.where(scales > 1e-12, scales, 1.)
    z = (x - centers) / scales
    design = np.column_stack([np.ones(len(frame)), z])
    coeff, _, rank, singular = np.linalg.lstsq(design, y, rcond=None)
    raw_slopes = coeff[1:] / scales
    raw_intercept = coeff[0] - np.dot(raw_slopes, centers)
    require(rank == design.shape[1], "Rank-deficient candidate; do not silently interpret coefficients")
    return {"features":features, "centers":centers.tolist(), "scales":scales.tolist(),
            "standardized_coefficients":coeff.tolist(), "intercept_kw":float(raw_intercept),
            "slopes":{k:float(v) for k,v in zip(features, raw_slopes)},
            "rank":int(rank), "condition_number_standardized":float(singular.max()/singular.min()),
            "n_fit":len(frame), "fit_start":str(frame.time.iloc[0]), "fit_end":str(frame.time.iloc[-1]),
            "feature_units":{"it_mw":"MW_e", "ambient_c":"degC", "hp_power_kw":"kW_e"},
            "output_unit":"kW_e", "clipped":False}


def predict(frame, model):
    x = frame[model["features"]].to_numpy(dtype=float)
    z = (x - np.array(model["centers"])) / np.array(model["scales"])
    return np.column_stack([np.ones(len(frame)), z]) @ np.array(model["standardized_coefficients"])


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    require(len(y) > 0 and y.shape == pred.shape and np.isfinite(y).all() and np.isfinite(pred).all(), "Invalid metric inputs")
    error = pred - y
    under = np.maximum(-error, 0.)
    sst = np.sum((y-y.mean())**2)
    return {"n":len(y), "observed_mean_kw":float(y.mean()), "predicted_mean_kw":float(pred.mean()),
            "mae_kw":float(np.abs(error).mean()), "rmse_kw":float(np.sqrt(np.mean(error**2))),
            "bias_kw":float(error.mean()), "r2":float(1-np.sum(error**2)/sst) if sst > 1e-12 else None,
            "underestimate_p95_kw":float(np.quantile(under,.95)), "underestimate_max_kw":float(under.max()),
            "prediction_negative_count":int((pred<0).sum()), "prediction_min_kw":float(pred.min()),
            "observed_negative_count":int((y<0).sum())}


def select_model(validation_rows, eligible, definitions, tolerance=1e-10):
    rows = [r for r in validation_rows if r["model"] in eligible]
    best = min(r["mae_kw"] for r in rows)
    tied = [r for r in rows if r["mae_kw"] <= best+tolerance]
    return min(tied, key=lambda r: len(definitions[r["model"]]["features"]))


def load_data(cfg):
    mapping = read(ROOT/cfg["boundary_map"])
    source = ROOT/cfg["source_workbook"]
    require(sha(source) == cfg["source_sha256"], "Source workbook differs from audited version")
    raw = pd.read_excel(source)
    defs = [dict(zip(mapping["channel_fields"], row)) for row in mapping["channels"]]
    require(raw.shape == (744,40), "Unexpected source dimensions")
    frame = pd.DataFrame({"time":pd.to_datetime(raw.time)})
    for key in mapping["groups"]:
        g = mapping["groups"][key]
        if g["quantity"] == "temperature":
            continue
        columns = [d for d in defs if d["group"] == key]
        series = [pd.to_numeric(raw[d["channel"]],errors="raise")*(.001 if d["raw_unit"]=="watt" else 1.) for d in columns]
        frame[key] = pd.concat(series,axis=1).sum(axis=1,min_count=len(series))
    frame["ambient_c"] = raw["LZR.H01.HKR02.B20"]
    frame["it_mw"] = frame["it_kw"]/1000
    frame["hp_power_kw"] = frame["heat_pumps_kw"]
    frame["split"] = np.select([frame.time < pd.Timestamp(cfg["train_end_exclusive"]), frame.time < pd.Timestamp(cfg["validation_end_exclusive"])],["train","validation"],default="test")
    rkw = [d for d in defs if d["group"] == "rejection_equipment_kw"]
    frame["flag_any_individual_rkw_negative"] = (raw[[d["channel"] for d in rkw]] < 0).any(axis=1)
    frame["flag_rkw_sum_negative"] = frame.rejection_equipment_kw < 0
    frame["hp_regime_proxy"] = np.where(frame.hp_power_kw > cfg["hp_regime_threshold_kw"], "above_10_kw", "at_or_below_10_kw")
    require(frame.time.is_unique and (frame.time.diff().dropna().dt.total_seconds()==3600).all(), "Invalid time sequence")
    require(frame.groupby("split").size().to_dict() == {"test":168,"train":432,"validation":144}, "Unexpected split sizes")
    require(np.isfinite(frame.select_dtypes(include="number")).all().all(), "Nonfinite input")
    np.testing.assert_allclose(frame.it_kw,raw["Summe Kälte [kW]"],atol=1e-9,rtol=0)
    previous = pd.read_csv(ROOT/cfg["boundary_csv"])
    require(pd.to_datetime(previous.time_as_in_excel).equals(frame.time), "Step1 time mismatch")
    for col in cfg["targets"]+["it_kw","heat_pumps_kw","internal_heat_kw_th"]:
        np.testing.assert_allclose(frame[col],previous[col],atol=1e-9,rtol=0,err_msg=f"Step1 group mismatch: {col}")
    return frame


def main():
    cfg = read(HERE/"config.json")
    prior = read(ROOT/cfg["boundary_audit"])
    protected = [Path(p) for p in prior["protected_files_sha256_after"]]
    protected += [ROOT/cfg[k] for k in ("boundary_map","boundary_csv","boundary_audit")]
    before = {str(p):sha(p) for p in protected}
    for p,digest in prior["protected_files_sha256_after"].items():
        require(sha(p) == digest, f"Baseline file changed since Step1: {p}")
    data = load_data(cfg)
    train = data.loc[data.split=="train"].copy()
    val = data.loc[data.split=="validation"].copy()
    test = data.loc[data.split=="test"].copy()
    development = data.loc[data.split!="test"].copy()
    metric_rows, prediction_rows, models, selected = [], [], {}, {}
    for target in cfg["targets"]:
        models[target] = {}
        val_rows = []
        for name, definition in cfg["models"].items():
            early = fit_model(train,target,definition["features"])
            models[target][name] = {"development_fit":early}
            for split, part in (("train",train),("validation",val)):
                pred = predict(part,early)
                row = {"target":target,"model":name,"split":split,"diagnostic_only":definition["diagnostic_only"],"fit_period":"March 1-18",**metrics(part[target],pred)}
                metric_rows.append(row)
                if split=="validation":
                    val_rows.append(row)
                for i, (_,r) in enumerate(part.iterrows()):
                    prediction_rows.append({"time":r.time,"target":target,"model":name,"split":split,
                        "observed_kw":r[target],"predicted_kw":pred[i],"raw_error_kw":pred[i]-r[target],
                        "hp_power_kw":r.hp_power_kw,"ambient_c":r.ambient_c,"it_mw":r.it_mw})
        choice = select_model(val_rows,cfg["selection"]["eligible_models"],cfg["models"],cfg["selection"]["tie_tolerance_kw"])
        selected[target] = {"model":choice["model"],"validation_mae_kw":choice["mae_kw"],
            "basis":"minimum validation MAE among three primary candidates; ties -> fewer features", "test_used_for_selection":False,
            "aidc_transfer_approved":False}
        for name, definition in cfg["models"].items():
            final = fit_model(development,target,definition["features"])
            models[target][name]["final_fit"] = final
            pred = predict(test,final)
            result = {"target":target,"model":name,"split":"test","diagnostic_only":definition["diagnostic_only"],"fit_period":"March 1-24",**metrics(test[target],pred)}
            metric_rows.append(result)
            for i,(_,r) in enumerate(test.iterrows()):
                prediction_rows.append({"time":r.time,"target":target,"model":name,"split":"test",
                    "observed_kw":r[target],"predicted_kw":pred[i],"raw_error_kw":pred[i]-r[target],
                    "hp_power_kw":r.hp_power_kw,"ambient_c":r.ambient_c,"it_mw":r.it_mw})
    score = pd.DataFrame(metric_rows)
    for target in cfg["targets"]:
        for split in ("train","validation","test"):
            baseline = score.loc[(score.target==target)&(score.split==split)&(score.model=="constant"),"mae_kw"].iloc[0]
            mask = (score.target==target)&(score.split==split)
            score.loc[mask,"mae_improvement_vs_constant_pct"] = 100*(1-score.loc[mask,"mae_kw"]/baseline) if baseline > 1e-12 else np.nan
        choice = selected[target]
        row = score.loc[(score.target==target)&(score.split=="test")&(score.model==choice["model"])].iloc[0]
        choice.update(test_mae_kw=float(row.mae_kw),test_rmse_kw=float(row.rmse_kw),test_bias_kw=float(row.bias_kw),
            test_improvement_vs_constant_pct=float(row.mae_improvement_vs_constant_pct),
            test_negative_prediction_count=int(row.prediction_negative_count))
    predictions = pd.DataFrame(prediction_rows)
    daily_rows,regime_rows = [],[]
    for (target,name,split),part in predictions.groupby(["target","model","split"],sort=False):
        for day, daypart in part.groupby(part.time.dt.date):
            daily_rows.append({"target":target,"model":name,"split":split,"date":str(day), **metrics(daypart.observed_kw,daypart.predicted_kw)})
        for threshold in cfg["hp_regime_threshold_sensitivity_kw"]:
            for label,mask in (("low",part.hp_power_kw<=threshold),("high",part.hp_power_kw>threshold)):
                p = part.loc[mask]
                if len(p):
                    regime_rows.append({"target":target,"model":name,"split":split,"hp_threshold_kw":threshold,"regime_proxy":label, **metrics(p.observed_kw,p.predicted_kw)})
    support_rows = []
    for split, reference, evaluation in (("validation",train,val),("test",development,test)):
        for feature in ("it_mw","ambient_c","hp_power_kw"):
            low, high = reference[feature].min(),reference[feature].max()
            outside = (evaluation[feature]<low)|(evaluation[feature]>high)
            support_rows.append({"split":split,"feature":feature,"fit_min":low,"fit_max":high,
                "evaluation_min":evaluation[feature].min(),"evaluation_max":evaluation[feature].max(),
                "outside_count":int(outside.sum()),"outside_pct":100*float(outside.mean())})
    stats = []
    for split,part in data.groupby("split",sort=False):
        for col in ["it_mw","ambient_c","hp_power_kw"]+cfg["targets"]:
            stats.append({"split":split,"variable":col,"n":len(part),"mean":part[col].mean(),"std":part[col].std(),
                "min":part[col].min(),"max":part[col].max(),"lag1_corr":part[col].autocorr(),
                "hp_above_10_kw_count":int((part.hp_power_kw>10).sum()),"negative_count":int((part[col]<0).sum())})

    # Leakage guard only (not causal validation): test target values cannot affect predictions.
    modified = test.copy()
    modified[cfg["targets"]] = modified[cfg["targets"]] + 10000.
    for target in cfg["targets"]:
        for name in cfg["models"]:
            np.testing.assert_array_equal(predict(test,models[target][name]["final_fit"]),predict(modified,models[target][name]["final_fit"]))
    after = {str(p):sha(p) for p in protected}
    require(before==after,"Protected baseline changed")
    OUT.mkdir(parents=True,exist_ok=True)
    def csv(name,frame):
        frame.to_csv(OUT/name,index=False,encoding="utf-8-sig")
    csv("analysis_data.csv",data)
    csv("metrics.csv",score)
    csv("heldout_predictions.csv",predictions.loc[predictions.split=="test"])
    csv("development_predictions.csv",predictions.loc[predictions.split!="test"])
    csv("daily_errors.csv",pd.DataFrame(daily_rows))
    csv("regime_errors.csv",pd.DataFrame(regime_rows))
    csv("feature_support.csv",pd.DataFrame(support_rows))
    csv("group_descriptive.csv",pd.DataFrame(stats))
    csv("quality_flags.csv",data[["time","split","flag_any_individual_rkw_negative","flag_rkw_sum_negative"]])
    dump(OUT/"coefficients.json",models)
    dump(OUT/"selected_models.json",selected)
    audit = {"scope":cfg["scope"],"source_sha256":cfg["source_sha256"],"config_sha256":sha(HERE/"config.json"),
        "code_sha256":sha(Path(__file__)),"n_total":len(data),"split_counts":data.groupby("split").size().to_dict(),
        "protected_files_sha256_before":before,"protected_files_sha256_after":after,
        "checks":{"source_matches_step1":True,"all_group_values_match_step1":True,"nonoverlapping_temporal_split":True,
            "final_fit_ends_before_test":True,"test_target_not_used_for_fit_or_selection":True,"signed_targets_preserved":True,
            "no_prediction_clipping":True,"no_resampling_or_energy_integration":True,"existing_sources_and_model_unchanged":True},
        "limitations":["One observed month; no annual or causal validation", "Same-time measured explanatory variables; not forecast evaluation",
            "Hourly timestamp semantics and timezone unconfirmed", "HP proxy is not measured on/off state",
            "Few HP-high records in early training; distribution shift", "RKW two-channel partial signed target; missing third unit",
            "Unconstrained statistical predictions may be negative; physical deployment not approved", "No direct transfer of TUD absolute coefficients to AIDC",
            "No change to chiller COP, cold TES, heat-reuse topology, PCC limits or dispatch"],
        "negative_rkw_sum_rows":int(data.flag_rkw_sum_negative.sum()),
        "negative_individual_rkw_rows":int(data.flag_any_individual_rkw_negative.sum()),
        "environment":{"numpy":np.__version__,"pandas":pd.__version__}}
    dump(OUT/"audit.json",audit)
    print(json.dumps({"out":str(OUT),"selected":selected,"validation_and_test_metrics":score.loc[score.split!="train",["target","model","split","mae_kw","rmse_kw","r2","prediction_negative_count"]].to_dict("records")},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
