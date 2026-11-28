"""Drive the frozen project NLR IT generator with 28 days of Chutes text starts.

Run from any directory using the research project's Python.  No old
simulations are replaced.  All durations are relative to the source origin.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent / "aidc-dfl-doe-research"
sys.path[:0] = [str(ROOT / ".deps"), str(PROJECT / "src")]
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from aidc.workload.fixed_deployment import load_fixed_deployment, FixedDeployment
from aidc.workload.facility_arrivals import scale_arrivals
from aidc.workload.it_operating_baseline import DATASETS, m3, locked_coefficients
import aidc.workload.profile_generator as canonical
from aidc.workload.profile_generator import generate_it_profile
from aidc.workload.profile_checks import rate_diagnostics

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

class Lookup:
    """Expand only the time slice requested by the unchanged R3 recurrence."""
    def __init__(self, values, keys):
        self.values, self.keys=values,keys
    def __len__(self):
        return len(self.keys)
    def __getitem__(self, idx):
        return self.values[self.keys[idx]]

def cached_coefficients(library, dataset, rate):
    unique, inverse = np.unique(rate,return_inverse=True)
    inverse = inverse.astype(np.int32).reshape(-1)
    table=locked_coefficients(library,dataset,unique)
    check_idx=np.linspace(0,len(rate)-1,min(1024,len(rate)),dtype=int)
    direct=locked_coefficients(library,dataset,rate[check_idx])
    for name in direct:
        np.testing.assert_array_equal(table[name][inverse[check_idx]],direct[name])
    return {name:Lookup(vals,inverse) for name,vals in table.items()}

def run(out):
    cfg_path = PROJECT / "configs/fixed_instance_profiles_v1.json"
    cfg = read(cfg_path)
    ref = load_fixed_deployment(cfg, PROJECT)
    design_path = PROJECT / cfg["deployment"]["design_source"]
    design = read(design_path)
    nodes, mix = ref.instance_counts, design["source_mix"]
    assert np.isclose(sum(mix.values()), 1)
    paths = {k: PROJECT / cfg["inputs"][k] for k in ("m3_parameters", "residual_parameters")}
    for k, p in paths.items():
        if digest(p) != cfg["input_sha256"][k]:
            raise ValueError(f"Frozen input hash mismatch: {k}")
    pars = pd.read_csv(paths["m3_parameters"]).set_index("prompt_dataset")
    params = {s: pars.loc[name].to_dict() for s, name in DATASETS.items()}
    lib = pd.read_csv(paths["residual_parameters"])
    src = ROOT / "processed/starts_1s.parquet"
    src5 = ROOT / "processed/starts_5min.parquet"
    raw = pq.read_table(src, columns=["sec_idx","text_starts"]).to_pandas()
    x = raw.text_starts.to_numpy()
    assert len(x) == 28*86400 and np.array_equal(raw.sec_idx, np.arange(len(x))) and np.all(x>=0)
    ref5 = pd.read_parquet(src5)
    assert np.array_equal(x.reshape(-1,300).sum(axis=1), ref5.text_starts)
    assert int(x.sum()) == read(ROOT / "processed/manifest.json")["text_starts"]
    mins=x.reshape(-1,60).sum(axis=1)
    cal_minutes = 48*60
    peak0 = float(mins[:cal_minutes].max()/60)
    target = float(design["peak_parent_rate_rps"])
    k = math.floor(min(target * nodes[s] / (mix[s]*peak0) for s in mix))
    if not (0 < k < 100000): raise ValueError("Invalid calibration factor")
    active = FixedDeployment(ref.code_instances, ref.conversation_instances,k)
    # Split the scaled MINUTE totals with bounded cumulative rounding error;
    # service labels are assumed, not inferred from endpoint names.
    facility_min = mins*k
    acc = np.floor(np.cumsum(facility_min, dtype=np.int64)*mix["code"]+0.5).astype(np.int64)
    mcode = np.diff(acc,prepend=0)
    service_min = {"code":mcode,"conversation":facility_min-mcode}
    assert np.all(mcode>=0) and np.all(service_min["conversation"]>=0)
    counts={}
    for i,s in enumerate(DATASETS):
        # scale_arrivals uses ONLY each minute total for conditional_60s.
        # Place that total in its first bin only as an intermediate encoding.
        packed=np.zeros(len(x),dtype=np.int64); packed[::60]=service_min[s]
        counts[s]=scale_arrivals(packed,1,"conditional_60s",cfg["arrival_seed"]+i)
        np.testing.assert_array_equal(counts[s].reshape(-1,60).sum(axis=1),service_min[s])
        rate_diagnostics(counts[s]/nodes[s])  # fail, never clip >100
    print(f"Using fixed K={k}, calibration peak={peak0} starts/s; generating M3+R3",flush=True)
    options=dict(start_utc="1970-01-01T00:00:00Z",residual_seed=cfg["residual_seed"],
                 burn_seconds=cfg["residual_burn_in_s"])
    # Coefficients depend on service and instantaneous rate ONLY. Compute
    # duplicate rates once; do not change precision, native time step, draw
    # order, model or the single continuous state. Scope substitution to call.
    small={s:v[:3600] for s,v in counts.items()}
    audit_ref=generate_it_profile(small,active,params,lib,**options)[1]
    with patch.object(canonical,"locked_coefficients",cached_coefficients):
        match=generate_it_profile(small,active,params,lib,**options)[1]
        for name in audit_ref:
            np.testing.assert_array_equal(audit_ref[name],match[name])
        frame,native,metrics=generate_it_profile(counts,active,params,lib,**options,
            progress=lambda s:print(f"Frozen R3 completed for {s}",flush=True))
    # Internal epoch is required by the library API, NOT a civil timestamp.
    frame.drop(columns="interval_start_utc",inplace=True)
    idx = np.arange(len(frame),dtype=np.int32)
    for col,val in reversed([
            ("bin_idx",idx),("relative_day",idx//288+1),
            ("relative_hhmm",[f"{i//12:02d}:{i%12*5:02d}" for i in idx%288]),
            ("text_starts",ref5.text_starts),("zero_text_bin",ref5.text_starts.eq(0)),
            ("zero_all_api_bin",ref5.starts.eq(0)),("it_mw",frame.it_power_mw),
            ("it_mean_model_mw",frame.m3_steady_mw)]):
        frame.insert(0,col,val)
    np.testing.assert_array_equal(frame.code_offered_requests+frame.conversation_offered_requests, frame.text_starts*k)
    assert frame.it_mw.gt(0).all() and metrics["energy_check"]["passed"]
    out.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(out/"it_5min.parquet",index=False,compression="zstd")
    frame.to_csv(out/"it_5min.csv",index=False,encoding="utf-8-sig")
    pq.write_table(pa.table({"sec_idx":raw.sec_idx,"text_starts":x,
        "code_offered":counts["code"],"conversation_offered":counts["conversation"],
        "it_steady_mw":native["steady_mw"],"residual_mw":native["residual_mw"],
        "it_mw":native["it_power_mw"]}),out/"it_1s.parquet",compression="zstd")
    idle=float(sum(nodes[s]*m3(0.,params[s]) for s in nodes)/1000)
    ceiling=float(sum(nodes[s]*(params[s]["p0_kw"]+params[s]["delta_p_kw"]) for s in nodes)/1000)
    bounds={}
    for s in nodes:
        r=counts[s]/nodes[s]
        p=params[s]
        at95=math.expm1(p["x0"]+math.log(19)/p["k"])
        bounds[s]={"rps_at_95pct_of_logistic_increment":at95,"seconds_at_or_above":int((r>=at95).sum()),
                   "fraction_at_or_above":float((r>=at95).mean())}
    report={"source_series":"Chutes starts on text endpoints; not arrivals, tokens or measured power",
        "clock":"Elapsed trace time (D01 starts at 00:00 by convention; no civil timestamp)",
        "calibration":{"source_days_1based":[1,2],"rule":"floor(min_s(30*N_s/(mix_s*peak_of_first_48h_minute_means)))",
            "peak_starts_per_second_60s_mean":peak0,"target_60s_rps_per_instance":target,
            "chutes_request_multiplier":k,"original_azure_request_multiplier":ref.request_multiplier,
            "no_daywise_scaling":True,"source_mix_assumed":mix,"nodes":nodes,
            "azure_k_transfer_minutes_over_100_on_average":{s:int((mins/60*ref.request_multiplier*mix[s]/nodes[s]>100).sum()) for s in nodes}},
        "method":"Original conditional_60s with service-specific seed; fixed split at minute level (cumulative rounding); M3+R3 from canonical generate_it_profile. One continuous residual path per service for 28 days, no midnight resets.",
        "arrival_seed":cfg["arrival_seed"],"residual_seed":cfg["residual_seed"],"burn_in_s":cfg["residual_burn_in_s"],
        "coefficient_cache_verification":"Unmodified vs cached generator identical for all 1s outputs on initial hour. On full run, 1024 distributed coefficient rows per service matched original bit for bit.",
        "zero_source_policy":"Retain the recorded zero starts and append flags; not a claim of zero actual demand or power.",
        "model_idle_mw":idle,"steady_asymptote_mw":ceiling,"near_saturation_diagnostic":bounds,
        "metrics":metrics, "inputs_and_code_sha256":{str(p.relative_to(ROOT.parent)):digest(p) for p in [
            src,src5,ROOT/"processed/manifest.json",cfg_path,design_path,*paths.values(),Path(__file__).resolve(),
            *[PROJECT/f"src/aidc/workload/{n}.py" for n in ("fixed_deployment","facility_arrivals","it_operating_baseline","profile_generator","profile_checks")]]},
        "versions":{"numpy":np.__version__,"pandas":pd.__version__,"pyarrow":pa.__version__}}
    (out/"generation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Saved {len(frame)} bins, IT mean {frame.it_mw.mean():.6f} MW",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"it_profile_28d")
    run(p.parse_args().out)
