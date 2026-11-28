"""Independent cross-version audit; read archived results without importing any optimizer.

Run .venv-grid/Scripts/python experiments/cooling_wallclock_audit_v1/verify.py
Use --stage inputs or --stage economic for incremental validation. Reads every
source and case, writing only the corresponding audit record in this study.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "outputs"
OLD = O / "cooling_economic_dispatch_v1"
NEW = O / "cooling_economic_dispatch_wallclock_v1"
FLEX = O / "cooling_flex_wallclock_v1"
AUDIT = O / "cooling_wallclock_audit_v1"
HEADS = (40, 32.5, 32)
CASES = ((40, .5), (32.5, .5), (32, .25), (32, .5), (32, .75))
N, DT = 1438, 1 / 12
# Pre-policy v1 archives did not save their FX rate in the output summary.
# Use the historical rate only for those archives, never to price a new case.
ARCHIVED_FX = 1488.396


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=False)


def check(condition, message):
    if not bool(condition):
        raise ValueError(message)


def timeindex(a):
    return pd.DatetimeIndex(pd.to_datetime(a, utc=True))


def prices(local):
    # Independent logic for this specific May 10-15 window (no holidays
    # except Sunday, and no Saturday). Add a guard against use outside scope.
    check(all(t.year == 2026 and t.month == 5 and 10 <= t.day <= 15 and t.weekday() != 5 for t in local), "out of tariff audit scope")
    names = np.array(["off_peak" if t.weekday() == 6 or not (8 <= t.hour < 22)
                      else "peak" if t.hour in (11, 13, 14, 15, 16, 17)
                      else "mid_peak" for t in local])
    rates = np.select([names == "off_peak", names == "peak"], [86.4, 132.2], default=108.5)
    return names, rates


def preflight():
    facpath = O / "cooling_operating_sensitivity_v1/baseline/baseline_5min.csv"
    bgpath = O / "ieee33_time_varying_background_v1/background_profiles_5min.csv"
    fac, bg = pd.read_csv(facpath), pd.read_csv(bgpath)
    it = pd.read_csv(O / "it_5min_operating_baseline_v1/it_profiles_5min.csv")
    source = timeindex(it.interval_start_utc)
    check(len(source) == N and source[0].isoformat() == "2024-05-12T00:05:00+00:00", "wrong study horizon")
    check(source.equals(timeindex(bg.aidc_timestamp_utc)) and (source[1:] - source[:-1] == pd.Timedelta(minutes=5)).all(), "misaligned full chronology")
    close(fac.it_mw, it.it_power_seed_20261006_mw)
    close(fac.time_h, bg.time_h)
    close(bg.peak_preserved_background_p_mw.max(), 3.715)
    local = (source.tz_localize(None) + pd.Timedelta(days=728)).tz_localize("Asia/Seoul")
    oldlocal = (source + pd.Timedelta(days=728)).tz_convert("Asia/Seoul")
    check(np.all(local.weekday == source.weekday) and np.all(local.hour == source.hour) and np.all(local.minute == source.minute), "weekday/time preservation")
    oldnames, oldrates = prices(oldlocal)
    names, rates = prices(local)
    caps = {}
    for h in HEADS:
        cpath = (O / ("cooling_storage_boundary_v1/caps" if h == 32 else "cooling_pcc_limits_v1")
                 / f"head_{h:g}/joint_upper_q/limits_5min.csv")
        c = pd.read_csv(cpath)
        archived = OLD / f"head_{h:g}/nominal"
        physical_hashes = read(archived / "run_manifest.json")["inputs"]
        for p in (facpath, bgpath, cpath):
            check(physical_hashes[p.relative_to(ROOT).as_posix()] == hashlib.sha256(p.read_bytes()).hexdigest(), f"archived physical input changed: {p}")
        old = pd.read_csv(archived / "schedule_and_ac_5min.csv")
        for arr in (old.timestamp_utc, c.timestamp_utc):
            check(source.equals(timeindex(arr)), "old schedule/caps rows misaligned")
        close(c.background_p_mw, bg.peak_preserved_background_p_mw)
        close(c.no_storage_pcc_mw, fac.pcc_mw)
        close(old.pcc_upper_mw, c.pcc_upper_mw)
        close(old.no_storage_pcc_mw, c.no_storage_pcc_mw)
        close(old.price_krw_per_kwh, oldrates)
        check(np.array_equal(old.tou_period, oldnames) and timeindex(old.tariff_timestamp_kst).equals(oldlocal.tz_convert("UTC")), "old TOU mismatch")
        caps[h] = c
    changed = int((oldnames != names).sum())
    check(changed == 971, "changed tariff bins")
    i = int(np.argmax(fac.pcc_mw))
    record = dict(n=N, matched_physical_rows=N, physical_SHA256_matched_previous_archived_manifest=True,
                  peak_interval_index=i, peak_pcc_mw=float(fac.pcc_mw[i]),
                  old_peak_scenario_start=oldlocal[i].isoformat(), new_peak_scenario_start=local[i].isoformat(),
                  old_peak_tariff=oldnames[i],new_peak_tariff=names[i],
                  old_local_start=oldlocal[0].isoformat(),new_local_start=local[0].isoformat(),
                  new_local_end_exclusive=(local[-1]+pd.Timedelta(minutes=5)).isoformat(),
                  old_period_counts={t:int((oldnames==t).sum()) for t in np.unique(oldnames)},
                  new_period_counts={t:int((names==t).sum()) for t in np.unique(names)},
                  changed_tou_bins=changed, changed_tou_fraction=changed/N)
    return (caps, fac, source, local, names, rates), record


def operational(r, cap, head, service=False):
    prefix = "service_" if service else ""
    check(len(r)==N, "incomplete schedule")
    ys = r[[prefix+s for s in ("head_s_mva","min_voltage_pu","max_voltage_pu","max_line_loading_percent")]].to_numpy()
    check(np.isfinite(ys).all() and ys[:,0].max() <= head+1e-6 and ys[:,1].min() >= .95-1e-6
          and ys[:,2].max() <= 1.05+1e-6 and ys[:,3].max() <= 100+1e-5, "AC reported operating point outside limits")
    p = r.pcc_reconstructed_mw
    check(p.min()>=-1e-7 and (p-cap.pcc_upper_mw).max() <= 1e-7, "PCC export or cap violation")
    close(r.no_storage_pcc_mw, cap.no_storage_pcc_mw)
    close(r.ess_q_mvar, 0.)
    close(r.pcc_q_mvar, r.facility_p_mw * np.tan(np.arccos(.98)))
    close(p, r.thermal_pcc_mw + r.ess_charge_mw - r.ess_discharge_mw)
    for a, maxsoc, soccap, pmax, standby in (("ess",.9,4.,1.,0.),("tes",1.,10.,3.,.004)):
        thermal = "_th" if a=="tes" else ""
        ch, dis = [r[a+"_"+k+"_mw"+thermal] for k in ("charge","discharge")]
        s,e = [r[a+"_soc_"+k].to_numpy() for k in ("start","end")]
        check(np.isfinite(s).all() and np.isfinite(e).all(), "nonfinite SOC")
        check(min(s.min(),e.min())>=.1-1e-7 and max(s.max(),e.max())<=maxsoc+1e-7,"SOC bounds")
        check(min(ch.min(),dis.min())>=-1e-7 and max(ch.max(),dis.max())<=pmax+1e-7, "port bounds")
        check(np.minimum(ch,dis).max()<=1e-7,"simultaneous charging and discharging")
        close([s[0],e[-1]], .5)
        close(s[1:],e[:-1])
        close((e-s)*soccap, (.9*ch-dis/.9-standby)*DT)
    close(np.maximum(0, r.tes_charge_mw_th - cap.tes_max_charge_mw_th),0.)
    close(np.maximum(0, r.tes_discharge_mw_th - cap.tes_max_discharge_mw_th),0.)
    return dict(min_hv_headroom_mva=head-float(ys[:,0].max()),min_voltage_pu=float(ys[:,1].min()),
                max_voltage_pu=float(ys[:,2].max()),max_line_loading_pct=float(ys[:,3].max()))


def run_wear(s):
    rate = 70 * s.get("krw_per_usd", ARCHIVED_FX) / (4200 * .9)
    close(rate, s["applied_wear_krw_per_kwh"])
    return rate


def account(r, rates, wear_rate):
    return float(r.pcc_reconstructed_mw @ rates * (1000*DT)), float(r.ess_discharge_mw.sum() * (1000*DT*wear_rate))


def economics(env):
    caps, _, source, local, names, rates = env
    tables, rec = {}, {}
    for h in HEADS:
        results = {}
        for label in ("nominal","energy_reference"):
            dst=NEW/f"head_{h:g}"/label
            r = pd.read_csv(dst/"schedule_and_ac_5min.csv")
            s = read(dst/"summary.json")
            check(r is not None and source.equals(timeindex(r.timestamp_utc)), "source changed")
            check(local.tz_convert("UTC").equals(timeindex(r.tariff_timestamp_kst)) and np.array_equal(r.tou_period, names), "wrong tariff clock")
            close(r.price_krw_per_kwh, rates)
            close(r.pcc_upper_mw,caps[h].pcc_upper_mw)
            check(s["optimal"] and s["solver"]["status_code"]==0,"solver not optimal")
            physical=operational(r,caps[h],h)
            wear_rate=run_wear(s)
            b,w=account(r,rates,wear_rate)
            close([s["energy_bill_krw"], s["wear_krw"], s["total_krw"]], [b,w,b+w], .03)
            old = read(OLD/f"head_{h:g}"/label/"summary.json")
            close(wear_rate, run_wear(old))  # Compare clocks at the same FX.
            results[label]=dict(bill_krw=b,wear_krw=w,total_krw=b+w,delta_vs_old_krw=b+w-old["total_krw"],**physical)
            if label=="nominal":
                tables[h]=r
        results["saving_vs_repriced_energy_reference_krw"]=results["energy_reference"]["total_krw"]-results["nominal"]["total_krw"]
        check(results["saving_vs_repriced_energy_reference_krw"]>=-.03,"negative minimum-cost savings")
        rec[f"{h:g}"]=results
    return tables,rec


def services(env, refs):
    caps, _, source, local, _, rates=env
    meta=read(FLEX/"event.json")
    if "event" in meta:
        meta=meta["event"]
    matrix=read(FLEX/"comparison.json")
    rows=matrix["rows"]
    # Independent rolling sums (avoids sharing the solver's numpy window logic)
    means=(32-refs[32].head_s_mva).rolling(12).mean().dropna().to_numpy()
    j=int(np.nonzero(means<=float(means.min())+1e-10)[0][0])
    k=j+12
    check((meta["start_index"],meta["end_index_exclusive"])==(j,k) and pd.Timestamp(meta["start_kst"])==local[j] and pd.Timestamp(meta["end_kst"])==local[k-1]+pd.Timedelta(minutes=5), "event not based on new 32 MVA baseline minimum headroom")
    check(len(rows)==len(CASES) and {(r["supply_mva"],r["request_mw"]) for r in rows}==set(CASES),"missing/duplicate service case")
    report=dict(window_start=local[j].isoformat(),window_end=meta["end_kst"],first_index=j,
                rolling_windows=len(means),mean_32mva_headroom_mva=float(means[j]),cases={})
    for result in rows:
        h,request=result["supply_mva"],result["request_mw"]
        path=FLEX/"cases"/f"head_{h:g}_req_{request:g}"
        summary=read(path/"summary.json"); ref=refs[h]
        close(result["baseline_event_mean_headroom_mva"],h-ref.head_s_mva.iloc[j:k].mean())
        check((summary["event_start_index"],summary["event_end_index_exclusive"])==(j,k),"inconsistent service hours")
        if not result["feasible"]:
            check(summary["status"]=="infeasible" and summary["solver"]["status_code"]==2 and result["break_even_krw_per_kwh"] is None,"invalid infeasibility accounting")
            report["cases"][f"{h:g}/{request:g}"]={"solver_reported_infeasible":True}
            continue
        d=pd.read_csv(path/"schedule_5min.csv")
        check(summary["solver"]["status_code"]==0 and summary["optimal"],"nonoptimal service")
        check(source.equals(timeindex(d.timestamp_utc)) and local.tz_convert("UTC").equals(timeindex(d.tariff_timestamp_kst)), "service chronology")
        check(np.array_equal(np.flatnonzero(d.event_flag),np.arange(j,k)), "event flags")
        close(d.price_krw_per_kwh, rates)
        close(d.baseline_pcc_mw,ref.pcc_reconstructed_mw)
        delta=ref.pcc_reconstructed_mw-d.pcc_reconstructed_mw
        ess=(d.ess_discharge_mw-d.ess_charge_mw)-(ref.ess_discharge_mw-ref.ess_charge_mw)
        tes=ref.thermal_pcc_mw-d.thermal_pcc_mw
        close(ess+tes,delta)
        ess_kwh,tes_kwh=[float(v.iloc[j:k].sum()*1000*DT) for v in (ess,tes)]
        close([ess_kwh,tes_kwh],[result["event_ess_delta_kwh"],result["event_tes_delta_kwh"]],1e-5)
        y=delta.iloc[j:k].to_numpy()
        check(y.min()>=request-1e-7, "under-delivered")
        paid=np.minimum(np.maximum(y,0),request).sum()*DT*1000
        close(paid,result["credited_kwh"],1e-5)
        wear_rate=run_wear(read(NEW/f"head_{h:g}/nominal/summary.json"))
        basebill,basewear=account(ref,rates,wear_rate); bill,wear=account(d,rates,wear_rate)
        extra=bill+wear-basebill-basewear
        break_even=max(0.,extra)/paid
        close([extra,bill-basebill,wear-basewear,break_even],[result["additional_cost_krw"],result["electricity_delta_krw"],result["wear_delta_krw"],result["break_even_krw_per_kwh"]],.03)
        operational_stats=operational(d,caps[h],h,service=True)
        report["cases"][f"{h:g}/{request:g}"]=dict(credit_kwh=paid,break_even_krw_per_kwh=break_even,additional_krw=extra,
            delta_purchase_krw=bill-basebill,delta_wear_krw=wear-basewear,event_ess_delta_kwh=ess_kwh,event_tes_delta_kwh=tes_kwh,
            minimum_delivered_mw=float(y.min()),**operational_stats)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("inputs","economic","full"),default="full")
    stage=parser.parse_args().stage
    env,inputs=preflight()
    rec={"verification_stage":stage,"inputs":inputs}
    if stage!="inputs":
        refs,rec["economics"]=economics(env)
    if stage=="full":
        rec["services"]=services(env,refs)
    rec["passed"]=True
    rec["scope"]=dict(inputs="Source/forecast-clock rows, old and new clock tariffs, and cross-version physical input hashes.",
        economic="Independent accounting, reported AC operating limit checks, physical rows, and storage balances, in addition to the input audit.",
        full="Adds independent event selection and settlement. Reads AC replay and MILP outputs; does not run a second AC load flow or MILP.")[stage]
    AUDIT.mkdir(exist_ok=True,parents=True)
    dst=AUDIT/(stage+".json")
    dst.write_text(json.dumps(rec,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(dst)


if __name__=="__main__":
    main()
