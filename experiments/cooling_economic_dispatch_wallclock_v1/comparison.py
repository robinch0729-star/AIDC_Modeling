"""Summarize independently AC-validated, like-for-like repriced references."""
import csv
from pathlib import Path

from aidc.common.io import read
from aidc.common.paths import PROJECT_ROOT as ROOT

HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs'/HERE.name
OLD = ROOT/'outputs'/'cooling_economic_dispatch_v1'


def collect(head):
    folder = f'head_{head:g}'
    rs = {}
    for case in ('nominal','energy_reference'):
        assert read(OUT/folder/case/'wallclock_checks.json')['passed']
        rs[case] = read(OUT/folder/case/'summary.json')
    nom = rs['nominal']
    old_nom = read(OLD/folder/'nominal'/'summary.json')
    old_ref = read(OLD/folder/'energy_reference'/'summary.json')
    ref = rs['energy_reference']
    assert nom['total_krw'] <= ref['total_krw'] + .02
    return dict(supply_limit_mva=head,reference_krw=ref['total_krw'],economic_krw=nom['total_krw'],
                saving_krw=ref['total_krw']-nom['total_krw'],old_saving_krw=old_ref['total_krw']-old_nom['total_krw'],
                purchase_krw=nom['energy_bill_krw'],wear_krw=nom['wear_krw'],
                ess_discharge_mwh=nom['ess_discharge_mwh'],tes_discharge_mwh_th=nom['tes_discharge_mwh_th'],
                source_intervals=nom['grid']['intervals'],ac_violations=nom['grid']['violation_intervals'],
                ac_unresolved=nom['grid']['unresolved_intervals'])


if __name__=='__main__':
    results = [collect(h) for h in (40,32.5,32)]
    with (OUT/'cost_comparison.csv').open('w', encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
    for row in results:
        print(row)
