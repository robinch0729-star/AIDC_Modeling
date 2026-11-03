"""Supply-rating changes must only reclassify the same AC operating points."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "experiments/ieee33_supply_limit_sweep_v2/run.py"
SPEC = importlib.util.spec_from_file_location("supply_limit_sweep_v2", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def point(s, **extra):
    return dict(converged=True, head_s_mva=s, under_voltage_buses=[],
                over_voltage_buses=[], overloaded_branches=[],
                min_voltage_pu=.97, max_line_loading_percent=75., **extra)


def test_rating_reclassification_duration_and_source_immutability():
    rows = [point(v) for v in (29, 30, 30.5, 31)]
    saved = deepcopy(rows)
    result = MODULE.classify_metrics(rows, 30)
    assert result["violation_intervals"] == 2
    assert result["violation_h"] == pytest.approx(1/6)
    assert result["max_head_exceedance_mva"] == 1
    assert rows == saved


def test_equality_at_limit_is_not_a_violation():
    assert MODULE.classify_metrics([point(30)], 30)["violation_intervals"] == 0


def test_other_network_constraints_are_not_ignored():
    row = point(20)
    row["under_voltage_buses"] = [18]
    result = MODULE.classify_metrics([row], 40)
    assert result["head_overload_intervals"] == 0
    assert result["violation_intervals"] == 1
    assert result["non_head_violation_intervals"] == 1


@pytest.mark.parametrize("limit", [0, -1, float("inf"), float("nan")])
def test_invalid_limit_rejected(limit):
    with pytest.raises(ValueError):
        MODULE.classify_metrics([point(30)], limit)


def test_unresolved_powerflow_is_not_counted_as_pass():
    row = point(30)
    row["converged"] = False
    with pytest.raises(ValueError):
        MODULE.classify_metrics([row], 40)


def test_reducing_limit_never_decreases_violations():
    rows = [point(v) for v in (23, 25, 27.5, 29.5, 30, 30.96)]
    counts = [MODULE.classify_metrics(rows, h)["violation_intervals"]
              for h in (35, 32.5, 30, 27.5, 25)]
    assert counts == sorted(counts)
