"""Versioned no-reward domestic clock experiment; reuse original audited MILP and AC.

.venv-grid/Scripts/python experiments/cooling_economic_dispatch_wallclock_v1/run.py
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT

HERE = Path(__file__).resolve().parent
CFG = ROOT / 'configs' / (HERE.name + '.json')
OUT = ROOT / 'outputs' / HERE.name
BASE = HERE.parent / 'cooling_economic_dispatch_v1'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(head, cases, *, output_root=None, wear_scenario=None):
    cfg = read(CFG)
    assert head in cfg['heads_mva'] and ROOT/cfg['economic_config'] == BASE/'config.json'
    engine = load(BASE / 'run.py', '_unchanged_economic_milp_and_ac_engine')
    scenario = load(HERE / 'tariff.py', '_scenario_tariff_wallclock')
    engine.tariff_frame = scenario.tariff_frame
    if wear_scenario is not None and (output_root is None or output_root.resolve()==OUT.resolve()):
        raise ValueError("Use a separate output directory for the wear sensitivity.")
    engine.OUT = OUT if output_root is None else output_root
    for case in cases:
        engine.run(head, [case], wear_scenario=wear_scenario)
        dst = engine.OUT / f'head_{head:g}' / case
        old = ROOT / 'outputs' / BASE.name / f'head_{head:g}' / case
        schedule = pd.read_csv(dst/'schedule_and_ac_5min.csv')
        previous = pd.read_csv(old/'schedule_and_ac_5min.csv')
        physical_columns = ['time_h', 'pcc_upper_mw', 'no_storage_pcc_mw']
        np.testing.assert_array_equal(schedule.timestamp_utc.to_numpy(), previous.timestamp_utc.to_numpy())
        np.testing.assert_allclose(schedule[physical_columns], previous[physical_columns], atol=1e-10, rtol=0)
        oldtime = pd.to_datetime(previous.tariff_timestamp_kst, utc=True)
        newtime = pd.to_datetime(schedule.tariff_timestamp_kst, utc=True)
        assert (oldtime-newtime == pd.Timedelta(hours=9)).all()
        summary = read(dst/'summary.json')
        assert summary['optimal'] and summary['grid']['violation_intervals'] == summary['grid']['unresolved_intervals'] == 0
        for device in ('ess', 'tes'):
            for end in ('initial', 'terminal'):
                assert abs(summary[f'{end}_{device}_soc']-0.5) < 1e-7
        assert read(dst/'independent_schedule_audit.json')['passed']
        manifest = read(dst/'run_manifest.json')
        provenance = [CFG, HERE/'run.py', HERE/'tariff.py', old/'schedule_and_ac_5min.csv']
        manifest['inputs'].update({p.relative_to(ROOT).as_posix(): sha(p) for p in provenance})
        manifest['clock_policy'] = cfg['clock_policy']
        dump(dst/'run_manifest.json', manifest)
        dump(dst/'wallclock_checks.json', dict(passed=True, rows=len(schedule), source_utc_unchanged=True,
             old_to_new_scenario_clock_hours=-9, input_physics_and_caps_unchanged=True,
             independently_audited_schedule=True, ac_verified=True,
             changed_price_bins=int((previous.price_krw_per_kwh != schedule.price_krw_per_kwh).sum())))
        print(f'Wall-clock checks passed: {head:g} MVA {case}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heads', nargs='+', type=float, default=read(CFG)['heads_mva'])
    p.add_argument('--cases', nargs='+', choices=['energy_reference','nominal','no_wear'], default=read(CFG)['primary_cases'])
    a = p.parse_args()
    for h in a.heads:
        run(h, a.cases)
