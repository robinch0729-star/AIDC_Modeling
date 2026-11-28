"""Focused tests of the experiment; no writes to existing study outputs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read
from aidc.facility.pcc_cooling_tes import simulate
from aidc.facility.tes_flexibility import pcc_from_thermal


spec = importlib.util.spec_from_file_location("cooling_sensitivity_runner", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture
def config():
    return read(ROOT/"configs/pcc_cooling_literature_v1.json")


@pytest.fixture
def tes():
    return read(ROOT/"configs/pcc_tes_operating_candidate_v1.json")["tes"]


def synthetic_five(config, heat=22., bins=100):
    rows = []
    for i in range(bins):
        base = {"it_mw": 17., "fan_mw": .8, "water_pump_mw": .3, "chiller_mw_th": heat,
                "chiller_max_mw_th": heat+.25, "chiller_min_mw_th": heat-.25, "time_h": i/12}
        base["pcc_mw"] = pcc_from_thermal(base, 0, 0, config, config["plant"]["cop"], .01)["pcc_mw"]
        rows.append(base)
    return pd.DataFrame(rows)


def test_case_keeps_base_immutable_and_rederives(config):
    before = config["plant"]["water_pump_mw_per_mw_heat"]
    updated, derived, changes = runner.make_case(config, {"id": "test", "overrides": {
        "plant": {"literature": {"chw_pump": {"delta_t_k": 2*config["plant"]["literature"]["chw_pump"]["delta_t_k"]}}}}})
    assert config["plant"]["water_pump_mw_per_mw_heat"] == before
    assert updated["plant"]["water_pump_mw_per_mw_heat"] == pytest.approx(before/2)
    assert updated["plant"]["fan_variable_mw"] == config["plant"]["fan_variable_mw"]
    assert len(changes) == 1


@pytest.mark.parametrize("override", [
    {"electrical": {"ups_efficiency": .99}},
    {"plant": {"chiller_capacity_mw_th": 30}},
    {"plant": {"literature": {"air_delta_t_k": 8}}},
    {"plant": {"fan_variable_mw": .2}},
    {"plant": {"cop": float("nan")}},
    {"plant": {"cop": True}},
    {"plant": {"cop": 0}},
])
def test_invalid_or_out_of_scope_changes_rejected(config, override):
    with pytest.raises(ValueError):
        runner.make_case(config, {"overrides": override})


def test_aggregation_preserves_energy_and_clock(config):
    it = np.linspace(16, 20, 60)
    frame = simulate(it, config, False)
    five = runner.five_minute(frame, config)
    np.testing.assert_allclose(five.pcc_mw.sum()*300, frame.pcc_mw.sum()*10, atol=1e-9)
    np.testing.assert_allclose(five.time_h, [0, 1/12])
    assert (five.chiller_max_mw_th >= five.chiller_mw_th).all()
    assert (five.chiller_min_mw_th <= five.chiller_mw_th).all()


def test_power_screen_uses_extrema_not_mean(config, tes):
    f = synthetic_five(config, heat=25.)
    f.loc[0, "chiller_max_mw_th"] = 25.9
    f.loc[0, "chiller_min_mw_th"] = .99
    diagnostic, summary = runner.instantaneous_diagnostics(f, config, tes)
    assert diagnostic.iloc[0].charge_headroom_mw_th == pytest.approx(.1/1.01)
    assert diagnostic.iloc[0].discharge_available_mw_th == pytest.approx(1.)
    assert summary["finite_difference_error_mw"] < 1e-10
    assert summary["baseline_pcc_reconstruction_error_mw"] < 1e-10


def test_cop_change_updates_tes_relief(config, tes):
    f = synthetic_five(config)
    _, baseline = runner.instantaneous_diagnostics(f, config, tes)
    updated, _, _ = runner.make_case(config, {"overrides": {"plant": {"cop": 5.55}}})
    f2 = synthetic_five(updated)
    _, changed = runner.instantaneous_diagnostics(f2, updated, tes)
    assert changed["rated_discharge_pcc_relief_mw"] < baseline["rated_discharge_pcc_relief_mw"]


def test_episode_recovers_and_pays_energy_cost(config, tes):
    frame, summary = runner.conservative_episode(synthetic_five(config), config, tes,
                                                 start_index=0, duration_h=1.)
    assert summary["facility_feasible"]
    assert summary["final_energy_mwh_th"] == pytest.approx(5.)
    assert summary["baseline_final_energy_mwh_th"] == pytest.approx(5.)
    assert summary["discharge_energy_mwh_th"] == pytest.approx(3.)
    assert summary["net_extra_electricity_mwh"] > 0
    assert all(summary["checks"].values())
    assert len(frame[frame.phase == "discharge"]) == 12


def test_episode_recovery_respects_within_bin_peak(config, tes):
    f = synthetic_five(config, heat=25.5)
    f["chiller_max_mw_th"] = 25.8
    frame, summary = runner.conservative_episode(f, config, tes, start_index=0, duration_h=1.)
    # Insufficient remaining horizon to recover does not become a success.
    assert not summary["facility_feasible"]
    assert summary["status"] == "trace_exhausted"
    assert frame.chiller_held_max_mw_th.max() <= 26+1e-10
    assert frame.charge_mw_th.max() <= .2/1.01+1e-10


def test_episode_insufficient_soc_not_hidden(config, tes):
    _, summary = runner.conservative_episode(synthetic_five(config), config, tes,
                                              start_index=0, duration_h=1., initial_soc=.2)
    assert not summary["facility_feasible"]
    assert summary["discharge_shortfall_mwh_th"] > 0


def test_episode_rejects_fractional_dispatch_duration(config, tes):
    with pytest.raises(ValueError):
        runner.conservative_episode(synthetic_five(config), config, tes, start_index=0, duration_h=.13)


def test_declared_cases_preserve_facility_and_storage_boundaries(config):
    study = read(Path(__file__).with_name("config.json"))
    for case in study["cases"]:
        updated, _, _ = runner.make_case(config, case)
        for section in ("electrical", "room", "tes", "dispatch"):
            assert updated[section] == config[section]
        assert updated["it_input"] == config["it_input"]
        assert updated["plant"]["chiller_capacity_mw_th"] == 26.


def test_numpy_scalar_outputs_are_strict_json(monkeypatch):
    captured = []
    monkeypatch.setattr(runner, "_json_dump", lambda path, value: captured.append(json.dumps(value, allow_nan=False)))
    runner.dump("unused.json", {"ok": np.bool_(True), "nested": [np.int64(4), np.float64(.5)]})
    assert json.loads(captured[0]) == {"ok": True, "nested": [4, .5]}
    with pytest.raises(ValueError):
        runner.dump("unused.json", {"bad": np.float64(float("nan"))})
