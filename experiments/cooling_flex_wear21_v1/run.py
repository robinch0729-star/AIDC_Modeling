"""Single 32 MVA activation against the frozen 21 KRW/kWh economic schedule.

Run with the project's grid environment. No legacy artifacts are overwritten.
Use --verify-only to independently check the archived inputs, delivery and costs.
"""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from aidc.common.io import dump, read, sha
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.facility.tes_flexibility import marginal_pcc_coefficients

HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / (HERE.name + ".json")
CFG = read(CONFIG)
OUT = ROOT / "outputs" / HERE.name
HIST = ROOT / "experiments/cooling_flex_wallclock_v1"
sys.path.insert(0, str(HIST))
import solve_case as service
sys.path.pop(0)
legacy = service.load("experiments/cooling_flex_wallclock_v1/run.py", "_wear21_event_audit")
polish = service.load("experiments/cooling_economic_dispatch_wallclock_v1/refined.py", "_wear21_polish")


def decompose(base, case, summary):
    """Explain the particular optimal dispatch in electrical kWh at the PCC."""
    raw = pd.read_csv(base / "schedule_and_ac_5min.csv")
    f = pd.read_csv(case / "schedule_5min.csv")
    i, k = summary["event_start_index"], summary["event_end_index_exclusive"]
    op = ROOT / "outputs/cooling_operating_sensitivity_v1/baseline"
    model, tc, st = (read(op / file) for file in
                     ("model_config_snapshot.json", "tes_config_snapshot.json", "storage_config_snapshot.json"))
    coeff = marginal_pcc_coefficients(model, st["cop"], tc["pump_mw_per_mw_th"])
    out = dict()
    for phase, sl in (("before", slice(0, i)), ("event", slice(i, k)), ("after", slice(k, None)),
                      ("full_horizon", slice(None))):
        b, s = raw.iloc[sl], f.iloc[sl]
        factor = summary["dt_h"] * 1000
        def energy(col):
            return [float(t[col].sum() * factor) for t in (b, s)]
        ec, ed = energy("ess_charge_mw"), energy("ess_discharge_mw")
        tc_e, td = energy("tes_charge_mw_th"), energy("tes_discharge_mw_th")
        pieces = dict(ess_deferred_charge_kwh=ec[0]-ec[1], ess_extra_discharge_kwh=ed[1]-ed[0],
                      tes_deferred_charge_pcc_kwh=(tc_e[0]-tc_e[1])*coeff["increase_mwe_per_mwth"],
                      tes_extra_discharge_pcc_kwh=(td[1]-td[0])*coeff["reduction_mwe_per_mwth"])
        actual = float(s.pcc_reduction_mw.sum() * factor)
        np.testing.assert_allclose(sum(pieces.values()), actual, atol=1e-5, rtol=0)
        out[phase] = dict(
            credited_or_raw_note="PCC reduction below is actual, not capped settlement.",
            baseline_and_service_ess_charge_kwh=ec, baseline_and_service_ess_discharge_kwh=ed,
            baseline_and_service_tes_charge_kwh_th=tc_e, baseline_and_service_tes_discharge_kwh_th=td,
            electrical_contributions_kwh=pieces, actual_pcc_reduction_kwh=actual,
            electricity_delta_krw=float(s.delta_purchase_krw.sum()), wear_delta_krw=float(s.delta_wear_krw.sum()))
    return dict(pcc_coefficients=coeff, periods=out)


def main(verify_only):
    base_root = ROOT / CFG["baselines"]
    head, request = CFG["cases"][0]
    base = base_root / f"head_{head}/nominal"
    case_root = OUT / "cases"
    case = case_root / f"head_{head:g}_req_{request:g}"
    b = read(base / "summary.json")
    assert b["wear_basis"] == "linear_cost_per_ac_discharged_kwh"
    assert b["applied_wear_krw_per_kwh"] == CFG["wear_krw_per_ac_discharged_kwh"] == 21
    assert b["krw_per_usd"] == CFG["krw_per_usd"] == 1400
    assert head == 32 and request == 0.5 and CFG["event_bins"] == 12
    manifest = OUT / "experiment_inputs.json"
    paths = [CONFIG, Path(__file__), HIST/"run.py", HIST/"solve_case.py", Path(polish.__file__),
             base/"run_manifest.json", base/"schedule_and_ac_5min.csv", base/"wallclock_checks.json"]
    hashes = {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    with patch.multiple(legacy, OUT=OUT, EVENT=OUT/"event.json", BASE=base_root, CONFIG=CONFIG, CFG=CFG), \
         patch.multiple(service, CONFIG=CONFIG, CFG=CFG, OUT=case_root):
        if verify_only:
            assert read(manifest) == hashes
            pinned = read(OUT/"event.json")
            rows = pd.read_csv(base/"schedule_and_ac_5min.csv")
            means = (head - rows.head_s_mva).rolling(12).mean().dropna().to_numpy()
            assert pinned["event"]["start_index"] == np.flatnonzero(means <= means.min()+1e-10)[0]
        else:
            if case.exists() or manifest.exists():
                raise FileExistsError("This experiment is already archived; use --verify-only.")
            pinned = legacy.freeze_event()
            with polish.fixed_modes_polish() as evidence:
                r = service.run(head, request)
            if r["feasible"]:
                assert evidence and abs(evidence["signed_primal_minus_global_dual_krw"]) <= .01
                dump(case/"numerical_refinement.json", evidence)
            dump(manifest, hashes)
        for rel, digest in read(case/"input_hashes.json").items():
            if sha(ROOT / rel) != digest:
                raise RuntimeError(f"Changed input: {rel}")
        summary = read(case / "summary.json")
        legacy.verify_case(summary, case, pinned["event"])
        if summary["feasible"]:
            split = decompose(base, case, summary)
            if verify_only:
                assert split == read(case/"contributions.json")
            else:
                dump(case / "contributions.json", split)
        print("Verified:", case, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    main(parser.parse_args().verify_only)
