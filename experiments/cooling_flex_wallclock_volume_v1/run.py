"""Extend the frozen 32 MVA matrix, never mutating an archived case.

Usage: .venv-grid/Scripts/python experiments/cooling_flex_wallclock_volume_v1/run.py 1.00 1.25
All trial sizes are MW; objective, physical and settlement constraints are unchanged.
"""
from argparse import ArgumentParser
import importlib.util
from pathlib import Path
import shutil

from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read, sha, dump

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / HERE.name
ENGINE = ROOT / 'experiments/cooling_flex_wallclock_v1/solve_case.py'
POLISH = ROOT / 'experiments/cooling_economic_dispatch_wallclock_v1/refined.py'
OLD = ROOT / 'outputs/cooling_flex_wallclock_v1'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solve(request):
    engine = load(ENGINE, '_frozen_wallclock_service')
    if not 0 < request <= 10:
        raise ValueError('Only finite positive trial sizes up to 10 MW are allowed')
    original_cfg = engine.CFG.copy()
    event = OLD / 'event.json'
    pinned = read(event)
    assert pinned['config_sha256'] == sha(engine.CONFIG)
    assert pinned['event']['start_index'] == 744 and pinned['event']['end_index_exclusive'] == 756
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT/'event.json').exists():
        shutil.copyfile(event, OUT/'event.json')
    assert sha(event) == sha(OUT/'event.json')
    engine.OUT = OUT / 'cases'
    engine.CFG = dict(original_cfg, cases=[[32., request]])
    case = engine.OUT / f'head_32_req_{request:g}'
    path = case/'summary.json'
    if path.exists():
        r = read(path)
    else:
        # Preserve the global MIP bound and solve a fixed-integer LP to avoid
        # production solver tolerances leaking tiny simultaneous charge/discharge.
        refine = load(POLISH, '_frozen_certified_polish')
        with refine.fixed_modes_polish() as evidence:
            r = engine.run(32., request)
        if r['feasible']:
            assert evidence and abs(evidence['signed_primal_minus_global_dual_krw']) <= .01
            dump(case/'numerical_refinement.json', evidence)
    assert r['request_mw'] == request and r['supply_mva'] == 32.
    inputs = read(case/'input_hashes.json')
    assert all(sha(ROOT/k) == v for k,v in inputs.items())
    local_inputs = {p.relative_to(ROOT).as_posix():sha(p) for p in [ENGINE,POLISH,Path(__file__),event]}
    dump(case/'extension_provenance.json',dict(new_trial_mw=request,base_configuration_overrides=['allowed case list and destination only'],
         event_source_sha256=sha(event),original_scenario_hash=sha(engine.CONFIG),extension_sources=local_inputs,
         source_hash_file=sha(case/'input_hashes.json'),summary_sha256=sha(path)))
    return r


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('requests',nargs='+',type=float)
    for req in parser.parse_args().requests:
        result = solve(req)
        print({k:result[k] for k in ('request_mw','status','additional_cost_krw','break_even_krw_per_kwh')},flush=True)
