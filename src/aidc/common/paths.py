"""Resolve repository and dataset paths independently of a runner's location.

Use an editable install in each existing environment. Historical configuration
and result paths remain relative to PROJECT_ROOT; data is never moved here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def project_root() -> Path:
    override = os.environ.get("AIDC_PROJECT_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not (root / "configs").is_dir():
            raise ValueError("AIDC_PROJECT_ROOT must contain the research configs directory")
        return root
    for root in Path(__file__).resolve().parents:
        if (root / "pyproject.toml").is_file() and (root / "configs").is_dir():
            return root
    raise RuntimeError("Research checkout not found; set AIDC_PROJECT_ROOT or use an editable install")


PROJECT_ROOT = project_root()


def dataset_root(name: str = "nlr", *, root: Path | None = None) -> Path:
    """Return a configured dataset location without creating/downloading data."""
    root = Path(root) if root is not None else PROJECT_ROOT
    key = f"AIDC_{name.upper()}_DATASET_ROOT"
    override = os.environ.get(key)
    if override:
        return Path(override).expanduser().resolve()
    with (root / "configs" / "data_paths.json").open(encoding="utf-8") as handle:
        paths = json.load(handle)
    path = Path(paths[name])
    return (path if path.is_absolute() else root / path).resolve()

