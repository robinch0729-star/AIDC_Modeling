"""Structural regression checks; these do not regenerate research results."""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from aidc.common.paths import PROJECT_ROOT, dataset_root, project_root


@pytest.mark.parametrize("legacy,canonical", [
    ("aidc_facility.node_power", "aidc.workload.node_power"),
    ("aidc_facility.pcc_cooling_tes", "aidc.facility.pcc_cooling_tes"),
    ("aidc_facility.tes_operating", "aidc.facility.tes_operating"),
    ("aidc_facility.ess_tes_scheduler", "aidc.coordination.aidc.ess_tes_scheduler"),
    ("nlr_data.final_it_profile_generator", "aidc.workload.nlr.final_it_profile_generator"),
    ("models.steady_state_models", "aidc.workload.models.steady_state_models"),
])
def test_legacy_modules_delegate_to_one_implementation(legacy, canonical):
    assert importlib.import_module(legacy) is importlib.import_module(canonical)


def test_default_data_locations_preserve_existing_layout(monkeypatch):
    monkeypatch.delenv("AIDC_NLR_DATASET_ROOT", raising=False)
    monkeypatch.delenv("AIDC_AZURE_DATASET_ROOT", raising=False)
    assert dataset_root("nlr") == (PROJECT_ROOT.parent / "NLR_dataset").resolve()
    assert dataset_root("azure") == (PROJECT_ROOT / "data/raw/azure_inference_2024_full").resolve()


def test_dataset_environment_override(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDC_NLR_DATASET_ROOT", str(tmp_path))
    assert dataset_root("nlr") == tmp_path.resolve()


def test_root_does_not_depend_on_working_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("AIDC_PROJECT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert project_root() == PROJECT_ROOT
    output = subprocess.check_output(
        [sys.executable, "-c", "from aidc.common.paths import PROJECT_ROOT; print(PROJECT_ROOT)"],
        cwd=tmp_path, text=True,
    )
    assert Path(output.strip()) == PROJECT_ROOT


def test_invalid_project_override_fails_explicitly(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDC_PROJECT_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="configs"):
        project_root()


def test_no_manual_import_path_injection_in_active_python():
    import ast

    for directory in ("src/aidc", "scripts", "experiments"):
        for path in (PROJECT_ROOT / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    assert ast.unparse(node.func) not in {"sys.path.insert", "sys.path.append"}, path
