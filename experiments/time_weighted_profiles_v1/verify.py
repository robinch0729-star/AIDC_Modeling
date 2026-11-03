"""Read back generated artifacts and independently check their invariants."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT


def verify(directory: Path):
    directory = directory.resolve()
    if not directory.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Verification results must be under project outputs")
    summary = read(directory / "summary.json")
    protected = read(directory / "protected_hashes.json")
    manifest = read(directory / "source_manifest.json")
    cfg = read(directory / "config_snapshot.json")["frozen_base"]
    frames = pd.read_csv(directory / "profiles_5min.csv")
    minutes = pd.read_csv(directory / "weights_and_requests_1min.csv")
    checks = {
        "complete_run": read(directory / "run_status.json")["status"] == "complete",
        "protected_files_unchanged": all(sha(ROOT / p) == h for p, h in protected.items()),
        "source_manifest_matches": all(sha(ROOT / r["path"]) == r["sha256"] for r in manifest),
    }
    per_scenario = {}
    with np.load(ROOT / cfg["inputs"]["source_counts"], allow_pickle=False) as z:
        target = {s: int(z[s].sum()) * cfg["deployment"]["request_multiplier"] for s in ("code", "conversation")}
    for name in summary["scenarios"]:
        f = frames[frames.scenario == name].reset_index(drop=True)
        m = minutes[minutes.scenario == name].reset_index(drop=True)
        local = {"bins": len(f) == summary["five_minute_bins"] and len(m) == 5 * len(f),
                 "timestamps": bool(np.array_equal(pd.to_datetime(f.interval_start_utc, utc=True),
                                                     pd.to_datetime(m.interval_start_utc.iloc[::5], utc=True)))}
        max_prefix = {}
        with np.load(directory / f"{name}_1s.npz", allow_pickle=False) as z:
            for s in target:
                seconds = z[f"offered_{s}_requests"]
                raw_minute = m[f"{s}_baseline_requests"].to_numpy()
                minute_count = m[f"{s}_weighted_requests"].to_numpy()
                local[f"{s}_exact_total"] = int(seconds.sum()) == int(minute_count.sum()) == int(f[f"{s}_offered_requests"].sum()) == target[s]
                local[f"{s}_minute_counts"] = bool(np.array_equal(seconds.reshape(-1, 60).sum(axis=1), minute_count))
                local[f"{s}_five_minute_counts"] = bool(np.array_equal(seconds.reshape(-1, 300).sum(axis=1), f[f"{s}_offered_requests"]))
                # Independent floating-point reconstruction; integer final equality
                # is checked separately. Allow only tiny accumulation roundoff.
                weighted = raw_minute * m.raw_weight.to_numpy()
                ideal = weighted * target[s] / weighted.sum()
                error = float(np.abs(np.cumsum(minute_count) - np.cumsum(ideal)).max())
                max_prefix[s] = error
                local[f"{s}_rounding_prefix"] = error <= .501
                local[f"{s}_normalization"] = bool(np.allclose(
                    m[f"{s}_effective_multiplier"], m.raw_weight * target[s] / weighted.sum(), rtol=1e-12, atol=1e-12))
                local[f"{s}_zero_support"] = bool(np.all(minute_count[raw_minute == 0] == 0))
            p = z["it_power_mw"]
            local["native_model_sum"] = bool(np.array_equal(p, z["steady_mw"] + z["residual_mw"]))
            local["five_minute_power"] = bool(np.allclose(p.reshape(-1, 300).mean(axis=1), f.it_power_mw, rtol=0, atol=1e-12))
            local["energy"] = abs(float(p.sum() / 3600 - f.it_energy_mwh.sum())) < 1e-8
            local["positive_power"] = bool(np.isfinite(p).all() and np.all(p >= 0))
        per_scenario[name] = {"passed": all(local.values()), "checks": local,
                              "float_reconstruction_max_prefix_error_requests": max_prefix}
    passed = all(checks.values()) and all(x["passed"] for x in per_scenario.values())
    audit = {"passed": passed, "checks": checks, "scenarios": per_scenario,
             "verified_service_totals": target, "verifier_sha256": sha(Path(__file__))}
    dump(directory / "independent_verification.json", audit)
    if not passed:
        raise RuntimeError("Artifact verification failed; inspect independent_verification.json")
    print(f"PASS: {len(per_scenario)} scenarios; exact totals {target}; all protected/manifest hashes match")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/time_weighted_profiles_v1")
    verify(parser.parse_args().output_dir)
