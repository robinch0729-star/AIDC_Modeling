"""Discover and execute versioned research studies without changing sys.path.

The registry identifies the sole implementation of each historical runner.
Loading a module does not execute its ``if __name__ == '__main__'`` block.
Running one preserves that block, its CLI arguments, and its output locations.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType

from aidc.common.paths import PROJECT_ROOT

REGISTRY = PROJECT_ROOT / "experiments" / "registry.json"
_MODULES: dict[str, ModuleType] = {}


def experiment_registry() -> dict[str, dict]:
    """Read registry metadata only; no experiments or datasets are loaded."""
    with REGISTRY.open(encoding="utf-8") as handle:
        return json.load(handle)["experiments"]


def experiment_path(name: str) -> Path:
    """Resolve an explicitly registered experiment to its implementation file."""
    registry = experiment_registry()
    if name not in registry:
        raise ValueError(f"Unknown experiment {name!r}; use the 'list' command")
    path = (PROJECT_ROOT / registry[name]["path"]).resolve()
    if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():
        raise ValueError(f"Invalid or missing experiment path: {path}")
    return path


def load_experiment_module(name: str) -> ModuleType:
    """Load a study for report/helper reuse, without a scripts-directory import."""
    if name in _MODULES:
        return _MODULES[name]
    entry = experiment_registry().get(name)
    if entry is None:
        raise ValueError(f"Unknown experiment {name!r}; use the 'list' command")
    if "module" in entry:
        module = importlib.import_module(entry["module"])
    else:
        path = experiment_path(name)
        module_name = f"_aidc_experiment_{name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load experiment: {path}")
        module = importlib.util.module_from_spec(spec)
        # Dataclasses and import-time metadata require registration before exec.
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
    _MODULES[name] = module
    return module


def run_experiment(name: str, args: list[str] | None = None) -> dict:
    """Execute the historical script entry point, preserving argument handling."""
    path = experiment_path(name)
    previous_argv = sys.argv
    sys.argv = [str(path), *(previous_argv[1:] if args is None else args)]
    try:
        return runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = previous_argv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List registered studies without loading data")
    runner = commands.add_parser("run", help="Run a study with its historical options")
    runner.add_argument("experiment")
    runner.add_argument("arguments", nargs=argparse.REMAINDER)
    parsed = parser.parse_args(argv)
    if parsed.command == "list":
        for name, entry in sorted(experiment_registry().items()):
            print(f"{name}\t{entry['study']}\t{entry['path']}")
    else:
        args = parsed.arguments
        if args[:1] == ["--"]:
            args = args[1:]
        run_experiment(parsed.experiment, args)


if __name__ == "__main__":
    main()
