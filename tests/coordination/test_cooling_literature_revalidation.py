"""Audit the new-cooling grid adapter without requiring a full grid study."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.coordination.aidc.experiment_adapter import solve
from aidc.coordination.interface.storage_pq import instantaneous_bounds


def module():
    path = ROOT/"experiments/cooling_literature_v1/grid_revalidate.py"
    spec = importlib.util.spec_from_file_location("cooling_revalidate_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def inputs(model_name="pcc_cooling_literature_v1"):
    model = read(ROOT/f"configs/{model_name}.json")
    storage = read(ROOT/"configs/ess_tes_pcc_scheduling_v3_eta90.json")
    tc = read(ROOT/"configs/pcc_tes_operating_candidate_v1.json")["tes"]
    rows = [dict(it_mw=16., fan_mw=.3, water_pump_mw=.1, chiller_mw_th=17.) for _ in range(4)]
    frame = pd.DataFrame(rows)
    frame["chiller_max_mw_th"] = 17.1
    frame["chiller_min_mw_th"] = 16.9
    bounds = instantaneous_bounds(rows, tc, model, storage["ess"], 5., .98)
    return model, storage, tc, rows, frame, bounds


def test_fixed_q_is_device_specific_and_nonmutating():
    m = module()
    _, cfg, _, _, _, bounds = inputs()
    old_q = [r["q_max_mvar"] for r in bounds]
    changed = m.fixed_q_bounds(bounds, cfg["ess"], .98)
    assert [r["q_max_mvar"] for r in bounds] == old_q
    for row, old in zip(changed, bounds):
        assert row["q_min_mvar"] == row["q_max_mvar"]
        assert row["q_max_mvar"] < old["q_max_mvar"]
        assert row["p_min_mw"] == pytest.approx(row["no_storage_pcc_mw"]-1.)
        assert row["tes_max_charge_mw_th"] == 0


@pytest.mark.parametrize("strategy", ["ess_only", "joint"])
@pytest.mark.parametrize("model_name", ["pcc_cooling_tes_candidate_v1", "pcc_cooling_literature_v1"])
def test_independent_audit_reconstructs_disabled_and_active_devices(strategy, model_name):
    m = module()
    model, cfg, tc, rows, frame, bounds = inputs(model_name)
    if strategy == "ess_only":
        bounds = m.fixed_q_bounds(bounds, cfg["ess"], .98)
    caps = np.full(len(rows), 40.)
    solution = solve(rows, caps, tc, model, cfg, {"use_ess": True, "use_tes": strategy == "joint"})
    assert solution["feasible"]
    audit, _, _, _ = m.independent_audit(rows, frame, caps, solution, tc, model, cfg, bounds, .98, strategy)
    assert audit["passed"], audit
    solution["schedule"]["pcc_mw"][0] += .1
    audit, _, _, _ = m.independent_audit(rows, frame, caps, solution, tc, model, cfg, bounds, .98, strategy)
    assert not audit["passed"]
    assert not audit["checks"]["pcc_reconstruction_mw"]
