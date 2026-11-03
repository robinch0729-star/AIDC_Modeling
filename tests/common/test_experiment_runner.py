"""Entry-point and discovery checks without running or overwriting a study."""
from pathlib import Path
import subprocess
import sys
import unittest

import pytest

from aidc.common import experiment_runner as runner
from aidc.common.paths import PROJECT_ROOT


def test_registry_paths_and_compatibility_entrypoints_exist():
    entries = runner.experiment_registry()
    assert entries
    for name, entry in entries.items():
        implementation = runner.experiment_path(name)
        assert implementation.is_relative_to(PROJECT_ROOT)
        assert (PROJECT_ROOT / entry["legacy_script"]).is_file()
        assert implementation != (PROJECT_ROOT / entry["legacy_script"]).resolve()


def test_unknown_experiment_is_rejected_before_execution():
    with pytest.raises(ValueError, match="Unknown experiment"):
        runner.experiment_path("not_a_registered_study")
    with pytest.raises(ValueError, match="Unknown experiment"):
        runner.load_experiment_module("not_a_registered_study")


def test_loading_a_study_is_cached_and_preserves_project_root():
    module = runner.load_experiment_module("run_it_operating_baseline")
    assert module is runner.load_experiment_module("run_it_operating_baseline")
    assert module.ROOT == PROJECT_ROOT


@pytest.mark.parametrize("fail", [False, True])
def test_run_preserves_arguments_and_restores_argv(monkeypatch, fail):
    original = sys.argv
    seen = {}

    def fake_run(path, run_name):
        seen.update(path=path, run_name=run_name, argv=list(sys.argv))
        if fail:
            raise RuntimeError("fixture failure")
        return {"executed": True}

    monkeypatch.setattr(runner.runpy, "run_path", fake_run)
    if fail:
        with pytest.raises(RuntimeError, match="fixture failure"):
            runner.run_experiment("run_it_operating_baseline", ["--example", "value"])
    else:
        assert runner.run_experiment("run_it_operating_baseline", ["--example", "value"]) == {"executed": True}
    assert sys.argv is original
    assert seen["run_name"] == "__main__"
    assert seen["argv"] == [str(runner.experiment_path("run_it_operating_baseline")), "--example", "value"]


def test_new_cli_and_legacy_help_match(tmp_path):
    common = [sys.executable, "-B"]
    legacy = subprocess.check_output(
        [*common, str(PROJECT_ROOT / "scripts/run_it_operating_baseline.py"), "--help"],
        cwd=tmp_path, text=True,
    )
    new = subprocess.check_output(
        [*common, "-m", "aidc.common.experiment_runner", "run", "run_it_operating_baseline", "--", "--help"],
        cwd=tmp_path, text=True,
    )
    assert legacy == new
    assert "usage:" in new


def test_existing_unittest_discovery_reaches_moved_tes_tests():
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(PROJECT_ROOT / "tests"),
        pattern="test_*tes*.py",
        top_level_dir=str(PROJECT_ROOT),
    )
    assert not loader.errors
    assert suite.countTestCases() == 91
