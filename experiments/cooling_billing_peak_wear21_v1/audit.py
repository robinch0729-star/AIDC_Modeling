"""Independent re-metering and settlement (no optimization or imports of the solver).

Run from any directory: .venv-grid/Scripts/python.exe experiments/cooling_billing_peak_wear21_v1/audit.py
The fixed historical, other-May and contract floors are represented by a single exogenous floor.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cooling_billing_peak_wear21_v1"
BASE = ROOT / "outputs/cooling_economic_dispatch_wear21_v1/head_32/nominal/schedule_and_ac_5min.csv"
DT = 5 / 60
RATE = 9810
WEAR = 21
TOL = 3e-6


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def analyze(rows, frozen):
    assert len(rows) == len(frozen) == 1438
    old_inputs = ("price_krw_per_kwh", "pcc_upper_mw", "no_storage_pcc_mw", "base_chiller_mw_th")
    groups = defaultdict(list)
    energy, wear, ess_out, tes_out = [], [], [], []
    ess, tes = 2.0, 5.0
    previous_time = None
    max_errors = defaultdict(float)
    min_voltage, max_voltage, max_loading, max_mva = math.inf, -math.inf, 0.0, 0.0
    def check(k, value):
        assert math.isfinite(value), k
        max_errors[k] = max(max_errors[k], value, 0.0)
    for i, (r, orig) in enumerate(zip(rows, frozen)):
        v = lambda k: float(r[k])
        stamp = datetime.fromisoformat(r["tariff_timestamp_kst"])
        assert stamp == datetime.fromisoformat(orig["tariff_timestamp_kst"])
        assert r["tou_period"] == orig["tou_period"]
        assert stamp.utcoffset() == timedelta(hours=9) and stamp.minute % 5 == 0
        if previous_time is not None:
            assert stamp == previous_time + timedelta(minutes=5)
        previous_time = stamp
        for k in old_inputs:
            check("frozen_" + k, abs(v(k) - float(orig[k])))
        p = v("pcc_mw")
        ec, ed = v("ess_charge_mw"), v("ess_discharge_mw")
        tc, td = v("tes_charge_mw_th"), v("tes_discharge_mw_th")
        check("ess_soc_start", abs(ess / 4 - v("ess_soc_start")))
        check("tes_soc_start", abs(tes / 10 - v("tes_soc_start")))
        ess += DT * (0.9 * ec - ed / 0.9)
        tes += DT * (0.9 * tc - td / 0.9 - 0.004)
        check("ess_state", abs(ess - v("ess_energy_end_mwh")))
        check("tes_state", abs(tes - v("tes_energy_end_mwh_th")))
        check("ess_soc_bounds", max(.4-ess, ess-3.6))
        check("tes_soc_bounds", max(1.-tes, tes-10.))
        check("charge_discharge_limits", max(-ec, -ed, -tc, -td, ec-1, ed-1, tc-3, td-3))
        check("charge_discharge_exclusive", max(min(ec, ed), min(tc, td)))
        check("pcc_cap", p-v("pcc_upper_mw"))
        check("no_export", -p)
        if "pcc_reconstructed_mw" in r:
            check("pcc_balance", abs(p-v("pcc_reconstructed_mw")))
        check("q_ess", abs(v("ess_q_mvar")))
        check("tes_pump_heat_mw", abs(v("tes_pump_mw")-0.01*(tc+td)))
        check("thermal_balance", abs(v("chiller_mw_th")-v("base_chiller_mw_th")-tc+td-v("tes_pump_mw")))
        check("chiller_rating", max(-v("min_chiller_10s_mw_th"), v("max_chiller_10s_mw_th")-26.0))
        vl, vh = v("min_voltage_pu"), v("max_voltage_pu")
        ld, s = v("max_line_loading_percent"), v("head_s_mva")
        assert all(map(math.isfinite, [vl, vh, ld, s]))
        min_voltage, max_voltage = min(min_voltage, vl), max(max_voltage, vh)
        max_loading, max_mva = max(max_loading, ld), max(max_mva, s)
        check("voltage", max(0.95-vl, vh-1.05))
        check("line_overload_percent", ld-100)
        check("upstream_overload_mva", s-32)
        bucket = stamp.replace(minute=(stamp.minute//15)*15, second=0, microsecond=0)
        groups[bucket].append((p, r["tou_period"], stamp))
        energy.append(p * 1000 * DT * v("price_krw_per_kwh"))
        wear.append(ed * 1000 * DT * WEAR)
        ess_out.append(ed * DT)
        tes_out.append(td * DT)
    full, eligible = {}, {}
    for start, items in groups.items():
        periods = set(x[1] for x in items)
        assert len(periods) == 1
        if len(items) != 3:
            assert periods == {"off_peak"}
            continue
        assert [x[2] for x in items] == [start + timedelta(minutes=5*j) for j in range(3)]
        full[start] = math.fsum(x[0] for x in items) / 3
        if periods in ({"mid_peak"}, {"peak"}):
            eligible[start] = full[start]
    assert (len(full), len(eligible)) == (478, 224)
    check("ess_terminal", abs(ess-2))
    check("tes_terminal", abs(tes-5))
    fail = {k:v for k,v in max_errors.items() if v>TOL}
    assert not fail, fail
    pk = max(eligible, key=eligible.get)
    return {"elig_peak_mw":eligible[pk], "eligible_peak_start":pk.isoformat(), "all_hours_peak_mw":max(full.values()),
            "count":len(rows), "full_quarters":len(full), "eligible_quarters":len(eligible),
            "energy_krw":math.fsum(energy), "wear_krw":math.fsum(wear),
            "ess_discharge_mwh":math.fsum(ess_out), "tes_discharge_mwh_th":math.fsum(tes_out),
            "min_voltage_pu":min_voltage, "max_voltage_pu":max_voltage, "max_line_loading_pct":max_loading,
            "max_upstream_mva":max_mva, "constraint_errors":dict(max_errors)}


def main(out=OUT):
    frozen = read(BASE)
    ref = analyze(frozen, frozen)
    assert abs(ref["elig_peak_mw"]-28.7658751638934)<1e-5
    assert abs(ref["energy_krw"]-300244725.7198026)<.01
    assert abs(ref["wear_krw"]-241920)<.01
    print("baseline", {k:v for k,v in ref.items() if k != "constraint_errors"})
    floors = sorted(out.glob("floor_*/schedule_and_ac_5min.csv"))
    if not floors:
        return
    scenarios = []
    for path in floors:
        floor = float(path.parent.name.removeprefix("floor_"))
        new = analyze(read(path), frozen)
        pk0, pk1 = [max(floor, c["elig_peak_mw"]) for c in (ref, new)]
        gross = (pk0-pk1)*1000*RATE
        dbill = new["energy_krw"]-ref["energy_krw"]
        dwear = new["wear_krw"]-ref["wear_krw"]
        net = gross-dbill-dwear
        assert net >= -.01 and pk1<=pk0 + TOL
        audit = {"floor_mw":floor, "billable_peak_reduction_kw":(pk0-pk1)*1000,
                 "basic_saving_krw":gross, "energy_charge_increase_krw":dbill, "wear_increase_krw":dwear,
                 "electricity_charge_saving_krw":gross-dbill, "net_operating_saving_krw":net,
                 "compared_electricity_cost_saving_percent":100*(gross-dbill)/(ref["energy_krw"]+pk0*1000*RATE),
                 "compared_operating_cost_saving_percent":100*net/(ref["energy_krw"]+ref["wear_krw"]+pk0*1000*RATE),
                 "basic_saving_percent":100*(pk0-pk1)/pk0}
        print(floor, {**audit, "peak_mw":new["elig_peak_mw"]}, flush=True)
        scenarios.append({**audit, "schedule":new})
    if not (out/"summary.json").is_file():
        return  # Solver is still publishing its scenario files; never publish a partial audit.
    published = {float(r["floor_mw"]):r for r in read(out/"comparison.csv")}
    fields = {"basic_saving_krw":"basic_saving_krw","billable_peak_reduction_kw":"billable_reduction_kw",
              "wear_increase_krw":"delta_wear_krw","energy_charge_increase_krw":"delta_purchase_krw",
              "electricity_charge_saving_krw":"bill_saving_excl_wear_krw","net_operating_saving_krw":"net_saving_krw",
              "compared_operating_cost_saving_percent":"net_saving_pct_compared_components",
              "compared_electricity_cost_saving_percent":"bill_saving_pct_compared_components_excl_wear",
              "basic_saving_percent":"basic_saving_pct"}
    assert set(published) == {26.,27.5,28.,28.5,28.7,29.} == {s["floor_mw"] for s in scenarios}
    for scenario in scenarios:
        floor = scenario["floor_mw"]
        for own, counterpart in fields.items():
            tolerance = 0.01 if own.endswith("_krw") else 1e-6
            assert abs(scenario[own]-float(published[floor][counterpart]))<tolerance, (floor, own)
        cert = json.loads((out/f"floor_{floor:g}/certificate.json").read_text(encoding="utf-8-sig"))
        if "absolute_gap_krw" in cert:
            scenario["primal_bound_gap_krw"] = float(cert["absolute_gap_krw"])
            assert 0 <= scenario["primal_bound_gap_krw"] <= 0.1
    (out/"independent_recheck.json").write_text(
        json.dumps({"reference":ref, "scenarios":scenarios}, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    main(cli.parse_args().out.resolve())
