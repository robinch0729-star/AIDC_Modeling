"""Run a fixed-FX, discharge-only wear sensitivity without replacing the original results."""
import argparse
import importlib.util
from pathlib import Path
import sys

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT

HERE = Path(__file__).resolve().parent
CLOCK = HERE.parent / "cooling_economic_dispatch_wallclock_v1"
OUT = ROOT / "outputs" / HERE.name
RATE = HERE / "config.json"
# The historical engine imports the tariff as a sibling module.
sys.path.insert(0, str(CLOCK))

def load(name):
    spec = importlib.util.spec_from_file_location("wallclock_" + name, CLOCK / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def run(head):
    wall, polish = load("run"), load("refined")
    wall.run(head, ["energy_reference"], output_root=OUT, wear_scenario=RATE)
    with polish.fixed_modes_polish() as evidence:
        wall.run(head, ["nominal"], output_root=OUT, wear_scenario=RATE)
    if not evidence:
        raise RuntimeError("The MILP optimality certificate was not obtained.")
    for case in ("energy_reference","nominal"):
        dst = OUT / f"head_{head:g}" / case
        s = read(dst / "summary.json")
        assert s["applied_wear_krw_per_kwh"] == 21 and s["krw_per_usd"] == 1400
        manifest = read(dst / "run_manifest.json")
        for p in (Path(__file__).resolve(), CLOCK / "refined.py"):
            manifest["inputs"][p.relative_to(ROOT).as_posix()] = sha(p)
        if case == "nominal":
            manifest["numerical_refinement"] = evidence
            dump(dst / "numerical_refinement.json", evidence)
        dump(dst / "run_manifest.json", manifest)

if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--heads", nargs="+", type=float, choices=[40.,32.5,32.], default=[40.,32.5,32.])
    for head in cli.parse_args().heads:
        run(head)
