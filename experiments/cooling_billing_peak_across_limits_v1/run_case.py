"""Run one additional upstream limit through the frozen 32-MVA billing study."""
import argparse
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

from aidc.common.io import read, sha, dump

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'experiments' / 'cooling_billing_peak_wear21_v1'
OUTPUT = ROOT / 'outputs' / HERE.name
ARCHIVE = ROOT / 'outputs' / PREVIOUS.name


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


def run(head, out):
    case = f'head_{head:g}'
    original = module(PREVIOUS / 'run.py', '_archived_billing_run')
    solver = module(PREVIOUS / 'peak_solver.py', '_archived_peak_solver')
    # Bind only the scenario-specific data and network limit. Do not change
    # the floor grid, tariff clock, feasible set, settlement or solver.
    original.HEAD = head
    original.BASE = ROOT / 'outputs' / 'cooling_economic_dispatch_wear21_v1' / case / 'nominal'
    old_meta = read(ARCHIVE / 'setup.json')
    assert original.RATE == old_meta['demand_fee_krw_per_kw_month']
    assert original.WEAR == old_meta['wear_krw_per_kwh']
    assert list(original.FLOORS) == old_meta['floors_mw']
    files = read(ARCHIVE / 'input_hashes.json')
    for file in (PREVIOUS / 'run.py', PREVIOUS / 'peak_solver.py'):
        assert sha(file) == files[file.relative_to(ROOT).as_posix()]
    with patch.dict(sys.modules, {'peak_solver': solver}):
        original.run(out / case)
    dump(out / case / 'scenario_binding.json', dict(upstream_mva=head,
         archived_control=original.BASE.relative_to(ROOT).as_posix(),
         runner_sha256=sha(__file__), reference_floors_mw=list(original.FLOORS)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--head', type=float, choices=(40., 32.5), required=True)
    cli.add_argument('--out', type=Path, default=OUTPUT)
    args = cli.parse_args()
    run(args.head, args.out.resolve())
