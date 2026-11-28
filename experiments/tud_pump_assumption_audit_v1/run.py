"""Read-only-source TUD pump assumption audit. No regression or model transfer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
MODELS = ("constant", "proportional")
BANDS = ("low", "middle", "high")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def config():
    cfg = read(HERE / "config.json")
    mapping = read(ROOT / cfg["group_mapping_config"])
    cfg["groups"] = mapping["groups"]
    cfg["mapping_evidence"] = mapping["mapping_evidence"]
    return cfg


def aggregate_raw(raw, cfg):
    """Aggregate disjoint measured channels, preserving DLR's joint-loop boundary."""
    data = pd.DataFrame({"time": pd.to_datetime(raw["time"])})
    quality, its, pumps = [], [], []
    for group, spec in cfg["groups"].items():
        ic, pc = spec["it_columns"], spec["pump_columns"]
        data[f"{group}_it_mw"] = raw[ic].sum(axis=1, min_count=len(ic)) / 1e6
        data[f"{group}_pump_kw"] = raw[pc].sum(axis=1, min_count=len(pc))
        its.extend(ic)
        pumps.extend(pc)
        for label, source in spec["temperature_columns"].items():
            data[label] = pd.to_numeric(raw[source], errors="raise")
        for col in ic + pc + list(spec["temperature_columns"].values()):
            s = pd.to_numeric(raw[col], errors="raise")
            quality.append(dict(group=group, channel=col,
                unit="W" if col in ic else "kW" if col in pc else "degC",
                n=len(s), missing_count=int(s.isna().sum()), negative_count=int((s < 0).sum()),
                zero_count=int((s == 0).sum()), min=float(s.min()), max=float(s.max())))
    require(len(its) == len(set(its)) == 4, "IT omission or duplicate count")
    require(len(pumps) == len(set(pumps)) == 8, "Pump omission or duplicate count")
    data["total_it_mw"] = data[[f"{g}_it_mw" for g in cfg["groups"]]].sum(axis=1, min_count=3)
    data["total_pump_kw"] = data[[f"{g}_pump_kw" for g in cfg["groups"]]].sum(axis=1, min_count=3)
    data["internal_heat_kw_th"] = pd.to_numeric(raw[cfg["thermal_channel"]], errors="raise")
    s = data.internal_heat_kw_th
    quality.append(dict(group="context", channel=cfg["thermal_channel"], unit="kW_th", n=len(s),
                        missing_count=int(s.isna().sum()), negative_count=int((s < 0).sum()),
                        zero_count=int((s == 0).sum()), min=float(s.min()), max=float(s.max())))
    require(np.isfinite(data.select_dtypes(include="number")).all().all(), "Missing/nonfinite observations")
    require((data[[f"{g}_it_mw" for g in cfg["groups"]]] > 0).all().all(), "IT must be positive for relative diagnostics")
    require(data.time.is_unique and (data.time.diff().dropna().dt.total_seconds() == 3600).all(), "Unexpected time axis")
    return data, pd.DataFrame(quality)


def load_data(cfg):
    source = ROOT / cfg["source_workbook"]
    require(sha(source) == cfg["source_sha256"], "Raw workbook SHA mismatch")
    raw = pd.read_excel(source, sheet_name="Sheet1")
    require(raw.shape == (744, 40), "Unexpected workbook dimensions")
    data, quality = aggregate_raw(raw, cfg)
    require(data.time.iloc[0] == pd.Timestamp("2025-03-01") and data.time.iloc[-1] == pd.Timestamp("2025-03-31 23:00"), "Unexpected observation dates")
    for path in (cfg["prior_group_data"], cfg["prior_heat_data"]):
        previous = pd.read_csv(ROOT / path)
        np.testing.assert_array_equal(data.time.to_numpy(), pd.to_datetime(previous.time).to_numpy())
        for col in previous.columns:
            if col != "time":
                np.testing.assert_allclose(data[col], previous[col], rtol=0, atol=1e-10)
    return data, quality


def reference(train, group):
    x, y = train[f"{group}_it_mw"], train[f"{group}_pump_kw"]
    require(len(train) > 0 and float(x.mean()) > 0 and float(y.mean()) > 0, "Invalid reference scale")
    return dict(group=group, n=len(train), start=str(train.time.iloc[0]), end=str(train.time.iloc[-1]),
                it_ref_mw=float(x.mean()), pump_ref_kw=float(y.mean()),
                it_min_mw=float(x.min()), it_max_mw=float(x.max()))


def predict(it, ref, model):
    x = np.asarray(it, float)
    require(np.isfinite(x).all(), "Invalid IT input")
    if model == "constant":
        return np.full_like(x, ref["pump_ref_kw"])
    if model == "proportional":
        return ref["pump_ref_kw"] * x / ref["it_ref_mw"]
    raise ValueError(f"Unrecognized model {model}")


def cuts(values, quantiles):
    x = np.asarray(values, float)
    require(len(x) > 0 and np.isfinite(x).all(), "Invalid threshold inputs")
    return tuple(float(v) for v in np.quantile(x, quantiles))


def bands(values, thresholds):
    lo, hi = thresholds
    require(lo <= hi, "Unordered thresholds")
    x = np.asarray(values, float)
    return np.where(x <= lo, "low", np.where(x <= hi, "middle", "high"))


def metric(actual, predicted):
    y, p = np.asarray(actual, float), np.asarray(predicted, float)
    require(y.shape == p.shape and np.isfinite(y).all() and np.isfinite(p).all(), "Invalid metric input")
    if not len(y):
        return dict(n=0, observed_mean_kw=None, observed_std_kw=None, mae_kw=None, nmae_pct=None,
                    rmse_kw=None, bias_kw=None, r2=None, underestimation_p95_kw=None)
    e = p-y
    ss = float(np.sum((y-y.mean()) ** 2))
    return dict(n=len(y), observed_mean_kw=float(y.mean()), observed_std_kw=float(y.std()),
                mae_kw=float(np.abs(e).mean()), nmae_pct=float(100*np.abs(e).mean()/abs(y.mean())) if abs(y.mean()) > 1e-12 else None,
                rmse_kw=float(np.sqrt(np.mean(e*e))), bias_kw=float(e.mean()),
                r2=float(1-np.sum(e*e)/ss) if ss > 1e-12 else None,
                underestimation_p95_kw=float(np.quantile(np.maximum(-e,0),.95)))


def extra(part):
    if len(part) == 0:
        return dict(n_dates=0, gain_p05=None, gain_median=None, gain_p95=None, it_mean_mw=None,
                    outside_it_support_count=0, normalized_mae_pct=None)
    return dict(n_dates=int(pd.to_datetime(part.time).dt.date.nunique()),
                gain_p05=float(part.gain.quantile(.05)), gain_median=float(part.gain.median()), gain_p95=float(part.gain.quantile(.95)),
                it_mean_mw=float(part.it_mw.mean()), outside_it_support_count=int(part.outside_it_support.sum()),
                normalized_mae_pct=float(100*np.abs(part.predicted_normalized-part.pump_normalized).mean()))


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0,1])


def run_fold(data, cfg, fold):
    split, end = pd.Timestamp(fold["reference_end_exclusive"]), pd.Timestamp(fold["evaluation_end_exclusive"])
    train = data.loc[data.time < split].copy()
    evaluation = data.loc[(data.time >= split) & (data.time < end)].copy()
    require(len(train) and len(evaluation) and train.time.max() < evaluation.time.min(), "Temporal leakage/empty fold")
    groups = list(cfg["groups"])
    refs = {g: reference(train, g) for g in groups + ["total"]}
    all_temperature = list(dict.fromkeys(c for g in groups for c in cfg["groups"][g]["temperature_columns"]))
    records, definitions, support, conditional, load_defs = [], [], [], [], []
    for group in groups + ["total"]:
        ref = refs[group]
        ref["fold"] = fold["id"]
        load_cuts = cuts(train[f"{group}_it_mw"], cfg["it_quantiles"])
        load_defs.append(dict(fold=fold["id"], group=group, feature=f"{group}_it_mw", lower=load_cuts[0], upper=load_cuts[1]))
        contexts = all_temperature if group == "total" else list(cfg["groups"][group]["temperature_columns"])
        contexts += ["internal_heat_kw_th"]
        for model in MODELS:
            x, y = evaluation[f"{group}_it_mw"].to_numpy(), evaluation[f"{group}_pump_kw"].to_numpy()
            # Aggregate predictions preserve the three distinct measured loop boundaries.
            p = sum(predict(evaluation[f"{g}_it_mw"], refs[g], model) for g in groups) if group == "total" else predict(x, ref, model)
            outside = ((x < ref["it_min_mw"]) | (x > ref["it_max_mw"]))
            outside_any_group = np.zeros(len(evaluation), bool)
            if group == "total":
                for g in groups:
                    gx = evaluation[f"{g}_it_mw"].to_numpy()
                    outside_any_group |= (gx < refs[g]["it_min_mw"]) | (gx > refs[g]["it_max_mw"])
            else:
                outside_any_group = outside.copy()
            part = pd.DataFrame(dict(fold=fold["id"], model=model, group=group, time=evaluation.time.to_numpy(),
                    observed_kw=y, predicted_kw=p, it_mw=x, it_ref_mw=ref["it_ref_mw"], pump_ref_kw=ref["pump_ref_kw"],
                    it_normalized=x/ref["it_ref_mw"], pump_normalized=y/ref["pump_ref_kw"], predicted_normalized=p/ref["pump_ref_kw"],
                    gain=(y/ref["pump_ref_kw"])/(x/ref["it_ref_mw"]), outside_it_support=outside,
                    outside_any_group_it_support=outside_any_group, it_band=bands(x, load_cuts)))
            for c in all_temperature + ["internal_heat_kw_th"]:
                part[c] = evaluation[c].to_numpy()
            records.append(part)
            for context in contexts:
                threshold = cuts(train[context], cfg["context_quantiles"])
                labels = bands(part[context], threshold)
                if model == MODELS[0]:
                    definitions.append(dict(fold=fold["id"], group=group, context=context,
                        q25=threshold[0], q75=threshold[1], reference_min=float(train[context].min()), reference_max=float(train[context].max())))
                for level in BANDS:
                    for load_band in ("all",) + BANDS:
                        mask = labels == level
                        if load_band != "all":
                            mask &= part.it_band.to_numpy() == load_band
                        sub = part.loc[mask]
                        row = dict(fold=fold["id"], model=model, group=group, context=context, bin=level, load_band=load_band,
                                   **metric(sub.observed_kw,sub.predicted_kw), **extra(sub))
                        row["sparse_samples"] = row["n"] < cfg["sparse_min_samples"]
                        row["sparse_dates"] = row["n_dates"] < cfg["sparse_min_dates"]
                        row["sparse"] = row["sparse_samples"] or row["sparse_dates"]
                        row["context_outside_reference_count"] = int(((sub[context] < train[context].min()) | (sub[context] > train[context].max())).sum())
                        conditional.append(row)
        for feature in [f"{group}_it_mw"] + contexts:
            lo, hi = float(train[feature].min()), float(train[feature].max())
            support.append(dict(fold=fold["id"], group=group, feature=feature, reference_min=lo, reference_max=hi,
                                evaluation_min=float(evaluation[feature].min()), evaluation_max=float(evaluation[feature].max()),
                                outside_count=int(((evaluation[feature] < lo) | (evaluation[feature] > hi)).sum()), evaluation_n=len(evaluation)))
    return pd.concat(records, ignore_index=True), list(refs.values()), definitions, load_defs, support, conditional


def collect_protected(cfg):
    paths = [ROOT/cfg[k] for k in ("source_workbook", "group_mapping_config", "channel_map", "prior_group_data", "prior_heat_data")]
    for val in cfg["protected_paths"]:
        path = ROOT / val
        require(path.exists(), f"Missing protected path {path}")
        paths += list(path.rglob("*")) if path.is_dir() else [path]
    for key in ("source", "channel_groups_source"):
        paths.append(ROOT / cfg["mapping_evidence"][key])
    return {str(p.resolve()): sha(p) for p in sorted(set(paths)) if p.is_file() and "__pycache__" not in p.parts}


def main():
    cfg = config()
    if (OUT / "audit.json").exists():
        raise FileExistsError("Completed study exists; create a new version for a changed protocol")
    before = collect_protected(cfg)
    data, quality = load_data(cfg)
    predictions, refs, thresholds, load_thresholds, support, conditional = [], [], [], [], [], []
    for fold in cfg["folds"]:
        pred, r, t, lt, s, c = run_fold(data,cfg,fold)
        predictions.append(pred); refs.extend(r); thresholds.extend(t); load_thresholds.extend(lt); support.extend(s); conditional.extend(c)
    pred = pd.concat(predictions, ignore_index=True)
    require(not pred.duplicated(["model", "group", "time"]).any(), "Overlapping evaluation periods")
    metric_rows, daily_rows, cancellation, descriptors, correlations = [], [], [], [], []
    for (fold,model,group), part in pred.groupby(["fold","model","group"],sort=False):
        metric_rows.append(dict(fold=fold,model=model,group=group, **metric(part.observed_kw,part.predicted_kw),**extra(part),
                                outside_any_group_it_support_count=int(part.outside_any_group_it_support.sum())))
        for day, sub in part.groupby(part.time.dt.date):
            daily_rows.append(dict(fold=fold,model=model,group=group,date=str(day), **metric(sub.observed_kw,sub.predicted_kw)))
    for (model,group), part in pred.groupby(["model","group"],sort=False):
        metric_rows.append(dict(fold="pooled",model=model,group=group, **metric(part.observed_kw,part.predicted_kw),**extra(part),
                                outside_any_group_it_support_count=int(part.outside_any_group_it_support.sum())))
    score = pd.DataFrame(metric_rows)
    for fold in [f["id"] for f in cfg["folds"]] + ["pooled"]:
        for group in list(cfg["groups"]) + ["total"]:
            ref_mae = score.loc[(score.fold==fold)&(score.group==group)&(score.model=="constant"),"mae_kw"].iloc[0]
            mask=(score.fold==fold)&(score.group==group)
            score.loc[mask,"mae_improvement_vs_constant_pct"] = 100*(1-score.loc[mask,"mae_kw"]/ref_mae) if ref_mae > 1e-12 else np.nan
        for model in MODELS:
            part = pred.loc[pred.model==model]
            if fold != "pooled":
                part = part.loc[part.fold==fold]
            group_part = part.loc[part.group!="total"].copy()
            group_part["error"] = group_part.predicted_kw-group_part.observed_kw
            pivot = group_part.pivot(index="time",columns="group",values="error")
            total_part = part.loc[part.group=="total"].set_index("time").sort_index()
            np.testing.assert_allclose(pivot.sum(axis=1),total_part.predicted_kw-total_part.observed_kw,rtol=0,atol=1e-12)
            group_mae=float(pivot.abs().sum(axis=1).mean()); aggregate_mae=float(pivot.sum(axis=1).abs().mean())
            cancellation.append(dict(fold=fold,model=model,sum_group_mae_kw=group_mae,aggregate_mae_kw=aggregate_mae,
                                     cancellation_fraction=1-aggregate_mae/group_mae if group_mae>1e-12 else None))
    # Descriptive correlations only: no p-values, causal claims or IID confidence intervals.
    for period in ["all"] + [f["id"] for f in cfg["folds"]]:
        if period=="all":
            frame=data
        else:
            fold=next(f for f in cfg["folds"] if f["id"]==period)
            frame=data.loc[(data.time>=fold["reference_end_exclusive"])&(data.time<fold["evaluation_end_exclusive"])]
        for group in list(cfg["groups"])+["total"]:
            x,y=frame[f"{group}_it_mw"],frame[f"{group}_pump_kw"]
            descriptors.append(dict(period=period,group=group,n=len(frame),n_dates=int(frame.time.dt.date.nunique()),
                it_mean_mw=float(x.mean()),it_min_mw=float(x.min()),it_max_mw=float(x.max()),it_cv_pct=float(100*x.std(ddof=0)/x.mean()),
                pump_mean_kw=float(y.mean()),pump_min_kw=float(y.min()),pump_max_kw=float(y.max()),pump_cv_pct=float(100*y.std(ddof=0)/y.mean())))
            correlations.append(dict(period=period,group=group,n=len(frame),n_pairs_difference=len(frame)-1,
                                     level_correlation=correlation(x,y),first_difference_correlation=correlation(np.diff(x),np.diff(y))))
    after=collect_protected(cfg)
    require(before==after,"Existing inputs, model or outputs changed")
    OUT.mkdir(parents=True,exist_ok=True)
    tables={"analysis_data":data,"channel_quality":quality,"predictions":pred,"metrics":score,
            "daily_metrics":pd.DataFrame(daily_rows),"conditional_metrics":pd.DataFrame(conditional),
            "normalization_refs":pd.DataFrame(refs),"context_thresholds":pd.DataFrame(thresholds),
            "load_thresholds":pd.DataFrame(load_thresholds),"support":pd.DataFrame(support),
            "cancellation":pd.DataFrame(cancellation),"descriptors":pd.DataFrame(descriptors),"correlations":pd.DataFrame(correlations)}
    for name,frame in tables.items():
        frame.to_csv(OUT/f"{name}.csv",index=False,encoding="utf-8-sig")
    dump(OUT/"config_snapshot.json",cfg)
    # DataFrame JSON round-trip represents missing statistical values as null.
    summary=dict(version=cfg["version"],scope=cfg["scope"],source_records=len(data),evaluation_records=int(pred.time.nunique()),
        evaluation_dates=int(pred.time.dt.date.nunique()),models=list(MODELS),
        primary_metrics=json.loads(score.to_json(orient="records")),
        cancellation=cancellation,correlations=correlations,
        evaluation_status=cfg["evaluation_status"],
        no_aidc_parameter_change=True,no_grid_rerun=True,
        interpretation_limits=["IT is not measured cooling heat; normalization does not equate hydraulic boundaries.",
            "A constant prediction performing better does not identify constant-speed operation.",
            "Context associations do not establish control causality or usable flexibility.",
            "Sparse strata and support exceedances are retained, not removed.",
            "NMAE is within-TUD pump prediction error, not AIDC cooling/PCC accuracy.",
            "References are sample means, not measured rated/max equipment powers."])
    dump(OUT/"summary.json",summary)
    dump(OUT/"audit.json",dict(source_sha256=cfg["source_sha256"],config_sha256=sha(HERE/"config.json"),code_sha256=sha(Path(__file__)),
        protected_files_sha256_before=before,protected_files_sha256_after=after,
        checks=dict(original_744_hourly_labels=True,no_it_or_pump_double_count=True,
            grouped_data_reproduced=True,heat_channel_reproduced=True,forward_reference_only=True,
            context_thresholds_reference_inputs_only=True,all_strata_retained=True,
            evaluation_predictions_do_not_use_pump_or_context=True,aggregate_errors_reconcile=True,
            no_regression_or_exponent_selection=True,no_resampling_or_energy_integration=True,protected_files_unchanged=True)))
    print(score.loc[score.fold=="pooled",["group","model","n","mae_kw","nmae_pct","r2"]].to_string(index=False),flush=True)
    print(f"Saved {OUT}",flush=True)


if __name__=="__main__":
    main()
