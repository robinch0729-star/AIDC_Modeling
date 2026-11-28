"""Verify completed evidence, then export comparison tables and scientific figures.

No optimizer or power-flow calculation is run here. All three supply-limit runs
must have their final summary and output manifest before any report is written.
The main peak comparison uses ALL complete civil-clock 15-minute averages,
which are deliberately distinct from tariff-eligible demand-charge peaks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DT_H = 5 / 60
HEADS = (40.0, 32.5, 32.0)
CASES = ("technical_minimax", "economic_no_external_floor", "forced_0p5")
PEAK_CASES = (
    "no_storage", "previous_energy_wear_economic",
    "economic_no_external_floor", "technical_minimax",
)
NAVY, INK, GREY = "#18374E", "#415562", "#8A969E"
BLUE, TEAL, ORANGE, LIGHT_BLUE = "#2465A5", "#218B77", "#CE6627", "#719EC7"
RED, GRID = "#B45043", "#DFE7EB"
DASH = (0, (5, 3))
COLORS = dict(zip(PEAK_CASES, (GREY, LIGHT_BLUE, BLUE, TEAL)))
LABELS = {
    "no_storage": "No storage (uncontrolled comparator)",
    "previous_energy_wear_economic": "Previous: energy + wear",
    "economic_no_external_floor": "Economic: energy + basic charge + wear",
    "technical_minimax": "Technical: all-clock peak minimax",
    "forced_0p5": "Forced 0.5 MW service",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected, atol=1e-7):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def times(rows):
    return pd.DatetimeIndex(pd.to_datetime(rows.tariff_timestamp_kst, utc=True)).tz_convert("Asia/Seoul")


def quarters(rows):
    """Independently form complete civil-clock quarters; keep eligibility explicit."""
    clock = times(rows)
    if clock.has_duplicates or not clock.is_monotonic_increasing:
        raise ValueError("Duplicated or unsorted schedule times")
    close(np.diff(clock.asi8) / 3.6e12, DT_H, 1e-12)
    frame = pd.DataFrame({
        "pcc_mw": rows.pcc_reconstructed_mw.to_numpy(),
        "period": rows.tou_period.to_numpy(),
    }, index=clock)
    records = []
    for start, part in frame.groupby(clock.floor("15min")):
        if len(part) != 3:
            if not (part.period == "off_peak").all():
                raise ValueError("Incomplete tariff-eligible quarter")
            continue
        if part.period.nunique() != 1:
            raise ValueError("Mixed tariff periods within a quarter")
        np.testing.assert_array_equal(part.index, pd.date_range(start, periods=3, freq="5min"))
        records.append({"start_kst": start, "pcc_mw": part.pcc_mw.mean(),
                        "tariff_eligible": part.period.iloc[0] != "off_peak"})
    return pd.DataFrame(records)


def verify_statistics(rows, stats, cfg):
    q = quarters(rows)
    close(q.pcc_mw.max(), stats["all_clock_15min_peak_mw"])
    close(q.loc[q.tariff_eligible, "pcc_mw"].max(), stats["meter_peak_mw"])
    close(rows.pcc_reconstructed_mw.max(), stats["five_minute_peak_mw"])
    purchase = np.dot(rows.pcc_reconstructed_mw, rows.price_krw_per_kwh) * DT_H * 1000
    wear = rows.ess_discharge_mw.sum() * DT_H * 1000 * cfg["discharge_wear_krw_per_kwh"]
    basic = max(cfg["effective_external_billing_floor_mw"], stats["meter_peak_mw"]) * 1000 * cfg["demand_rate_krw_per_kw_month"]
    close([purchase, wear, purchase + wear, basic, purchase + wear + basic],
          [stats[key] for key in ("purchase_krw", "wear_krw", "variable_krw",
                                 "basic_charge_krw_conditional", "total_cost_krw_conditional")], .01)
    return q


def verify_soc(rows):
    for device in ("ess", "tes"):
        start, end = rows[f"{device}_soc_start"], rows[f"{device}_soc_end"]
        close(start.iloc[1:], end.iloc[:-1])
        close([start.iloc[0], end.iloc[-1]], [.5, .5])


def read_completed(source):
    # A summary inside a case is insufficient: run.py writes the head-level
    # manifest only after all cases and final cross-case checks have passed.
    required = [source / f"head_{head:g}" / name for head in HEADS
                for name in ("summary.json", "output_manifest.json", "setup.json")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise RuntimeError("Report requires all completed supply-limit runs; missing:\n" + "\n".join(missing))
    data = {}
    for head in HEADS:
        directory = source / f"head_{head:g}"
        manifest = read_json(directory / "output_manifest.json")
        for relative, expected in manifest.items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory.resolve()) or sha(path) != expected:
                raise RuntimeError(f"Output integrity failed: {path}")
        summary, setup = (read_json(directory / name) for name in ("summary.json", "setup.json"))
        if not summary["all_passed"] or summary["head_mva"] != head or setup["head_mva"] != head:
            raise RuntimeError(f"Incomplete or mismatched final summary: {directory}")
        if summary["config"] != setup["config"]:
            raise RuntimeError(f"Configuration mismatch: {directory}")
        cfg = summary["config"]
        if cfg["effective_external_billing_floor_mw"] != 0 or cfg["request_mw"] != .5:
            raise ValueError("This report is scoped to the floor-zero / 0.5 MW experiment")
        # The archive and model inputs are read-only evidence, not rerun outputs.
        for relative, expected in read_json(directory / "input_hashes.json").items():
            if sha(ROOT / relative) != expected:
                raise RuntimeError(f"Frozen input changed: {relative}")
        olddir = ROOT / setup["economic_archive"]
        oldsummary = read_json(olddir / "summary.json")
        if not oldsummary["optimal"] or not read_json(olddir / "independent_schedule_audit.json")["passed"]:
            raise RuntimeError(f"Unverified previous economic comparator: {olddir}")
        if oldsummary["grid"]["violation_intervals"] or oldsummary["grid"]["unresolved_intervals"]:
            raise RuntimeError(f"Previous economic comparator fails AC replay: {olddir}")
        old = pd.read_csv(olddir / "schedule_and_ac_5min.csv")
        no_storage = old.copy()
        no_storage["pcc_reconstructed_mw"] = old.no_storage_pcc_mw
        no_storage["ess_discharge_mw"] = 0.
        no_storage["tes_discharge_mw_th"] = 0.
        rows = {"no_storage": no_storage, "previous_energy_wear_economic": old}
        stats = {name: summary[name] for name in ("no_storage", "previous_energy_wear_economic")}
        for case in CASES:
            result = summary["results"][case]
            if result != read_json(directory / case / "summary.json"):
                raise RuntimeError(f"Case and aggregate summaries differ: {head:g}/{case}")
            grid = result["grid"]
            if (not result["all_passed"] or not result["physical_audit"]["passed"]
                    or grid["violation_intervals"] or grid["unresolved_intervals"]):
                raise RuntimeError(f"Unverified case: {head:g}/{case}")
            rows[case] = pd.read_csv(directory / case / "schedule_and_ac_5min.csv")
            if len(rows[case]) != grid["intervals"]:
                raise ValueError("AC replay length mismatch")
            np.testing.assert_array_equal(times(rows[case]), times(old))
            verify_soc(rows[case])
            stats[case] = result["statistics"]
        q = {case: verify_statistics(frame, stats[case], cfg) for case, frame in rows.items()}
        if any(len(frame) != setup["complete_quarters"] for frame in q.values()):
            raise ValueError("Complete-quarter count mismatch")
        service = summary["results"]["forced_0p5"]["service"]
        event = setup["event"]
        j, k = event["start_index"], event["end_index_exclusive"]
        baseline, forced = rows["economic_no_external_floor"], rows["forced_0p5"]
        clock = times(forced)
        start, end = pd.Timestamp(event["start_kst"]), pd.Timestamp(event["end_kst"])
        if (clock[j] != start or clock[k] != end or k-j != 12
                or (start.month, start.day, start.hour, start.minute) != (5, 14, 18, 30)
                or end-start != pd.Timedelta(hours=1)):
            raise ValueError("Unexpected fixed comparison event")
        reduction = baseline.pcc_reconstructed_mw - forced.pcc_reconstructed_mw
        close(forced.baseline_pcc_mw, baseline.pcc_reconstructed_mw)
        close(forced.additional_reduction_mw, reduction)
        close(forced.additional_ess_contribution_mw + forced.additional_tes_contribution_mw_at_pcc, reduction)
        if reduction.iloc[j:k].min() < cfg["request_mw"] - 1e-7:
            raise ValueError("Service delivery is below the requested reduction")
        close(reduction.iloc[j:k].min(), service["minimum_reduction_mw"])
        close([reduction.iloc[j:k].sum()*DT_H*1000,
               forced.additional_ess_contribution_mw.iloc[j:k].sum()*DT_H*1000,
               forced.additional_tes_contribution_mw_at_pcc.iloc[j:k].sum()*DT_H*1000],
              [service["actual_reduction_kwh"], service["ess_incremental_contribution_kwh"],
               service["tes_incremental_contribution_kwh_at_pcc"]], 1e-5)
        close(service["additional_total_krw"], sum(service[key] for key in
              ("additional_purchase_krw", "additional_wear_krw", "additional_basic_krw")), .01)
        close(service["break_even_krw_per_kwh"], service["additional_total_krw"] / service["credited_kwh"])
        data[head] = dict(summary=summary, setup=setup, rows=rows, stats=stats, quarters=q)
    if any(item["setup"]["config"] != data[HEADS[0]]["setup"]["config"] for item in data.values()):
        raise ValueError("Supply-limit cases use different configurations")
    return data


def plot_style(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#A7B4BC")
        ax.spines[edge].set_linewidth(.7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=INK)
    ax.set_ylabel(ylabel, fontsize=11, color=INK, labelpad=7)


def save_figure(fig, out, stem):
    for suffix in ("png", "svg"):
        dest = out / f"{stem}.{suffix}"
        fig.savefig(dest, dpi=220, facecolor="white")
        print(dest, flush=True)
    plt.close(fig)


def peak_figure(data, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 7.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.07, right=.97, bottom=.22, top=.73, wspace=.24)
    fig.text(.07, .95, "Peak potential versus cost-driven dispatch", fontsize=22, weight="bold", va="top")
    fig.text(.07, .89, "All-clock complete 15-minute PCC averages | 5-day perfect-foresight study", fontsize=12, color=INK)
    x = np.arange(len(HEADS))
    offsets = np.linspace(-.27, .27, len(PEAK_CASES))
    markers = ("s", "^", "o", "D")
    for case, offset, marker, label_y in zip(PEAK_CASES, offsets, markers, (11, -19, 11, -19)):
        values = np.array([data[h]["stats"][case]["all_clock_15min_peak_mw"] for h in HEADS])
        a.plot(x + offset, values, linestyle="none", marker=marker, markersize=8,
               color=COLORS[case], label=LABELS[case])
        for xx, yy in zip(x + offset, values):
            a.annotate(f"{yy:.3f}", (xx, yy), xytext=(0, label_y), textcoords="offset points",
                       ha="center", fontsize=9, color=COLORS[case])
    a.set_title("(a) Absolute all-clock peak", loc="left", fontsize=13, weight="bold", pad=12)
    plot_style(a, "Maximum 15-minute PCC average (MW)")
    a.set_xticks(x, [f"{head:g}" for head in HEADS])
    a.set_xlabel("Upstream supply limit (MVA)", fontsize=11, labelpad=8)
    a.set_xlim(-.55, len(HEADS)-.45)
    a.margins(y=.20)
    no = np.array([data[h]["stats"]["no_storage"]["all_clock_15min_peak_mw"] for h in HEADS])
    for case, offset in zip(PEAK_CASES[1:], (-.24, 0, .24)):
        values = no - np.array([data[h]["stats"][case]["all_clock_15min_peak_mw"] for h in HEADS])
        bars = b.bar(x + offset, values, width=.21, color=COLORS[case], zorder=3)
        b.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=5, fontsize=9, color=INK)
    b.set_title("(b) Peak reduction from no storage", loc="left", fontsize=13, weight="bold", pad=12)
    plot_style(b, "All-clock peak reduction (MW)")
    b.axhline(0, color=INK, linewidth=.7)
    b.set_xticks(x, [f"{head:g}" for head in HEADS])
    b.set_xlabel("Upstream supply limit (MVA)", fontsize=11, labelpad=8)
    b.margins(y=.20)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.065, .845),
               ncol=2, frameon=False, fontsize=10.3, columnspacing=2.5)
    fig.text(.07, .12, "Peak minimax is certified for the frozen discrete-control / scalar-PCC-cap model; each selected storage schedule passes AC replay.", fontsize=10, color=INK)
    fig.text(.07, .085, "No-storage values are uncontrolled comparators, not claims of network feasibility. Economic floor = 0 MW is a scenario assumption.", fontsize=10, color=INK)
    fig.text(.07, .05, "All-clock peak metric, distinct from the tariff-eligible billing definition. Minimax uses energy + wear only as a secondary tie-break objective.", fontsize=10, color=INK)
    save_figure(fig, out, "peak_comparison_all_clock_15min")


def profile_figure(item, out):
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.6), gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.07, right=.975, bottom=.17, top=.74, hspace=.42)
    fig.text(.07, .96, "32 MVA: peak-shaving profiles", fontsize=22, weight="bold", va="top")
    fig.text(.07, .90, "Complete civil-clock 15-minute averages | technical minimax versus two economic objectives", fontsize=12, color=INK)
    q0 = item["quarters"]["no_storage"]
    center = q0.start_kst.iloc[int(q0.pcc_mw.argmax())]
    left, right = center-pd.Timedelta(hours=4), center+pd.Timedelta(hours=4)
    for case in PEAK_CASES:
        q = item["quarters"][case]
        clock = pd.DatetimeIndex(q.start_kst)
        line_style = ({"previous_energy_wear_economic": (0, (2, 3)),
                       "technical_minimax": (0, (6, 3))}.get(case, "-"))
        label = f"{LABELS[case]}: {q.pcc_mw.max():.3f} MW"
        for ax in axes:
            ax.step(clock, q.pcc_mw, where="post", color=COLORS[case],
                    linewidth=2.1 if case == "economic_no_external_floor" else 1.5,
                    linestyle=line_style, label=label)
        k = int(q.pcc_mw.argmax())
        axes[0].scatter(clock[k], q.pcc_mw.iloc[k], s=32, color=COLORS[case], zorder=5,
                        edgecolor="white", linewidth=.7)
    clock = pd.DatetimeIndex(q0.start_kst)
    axes[0].axvspan(left, right, color="#EAF0F3", alpha=.65, linewidth=0, zorder=0)
    axes[0].set_xlim(clock[0], clock[-1]+pd.Timedelta(minutes=15))
    axes[0].set_title("(a) Full study horizon; dots mark each first maximum", loc="left", fontsize=12, weight="bold", pad=10)
    axes[0].xaxis.set_major_locator(mdates.DayLocator(tz=clock.tz))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("May %d", tz=clock.tz))
    axes[1].set_xlim(left, right)
    axes[1].set_title(f"(b) Window around the no-storage maximum ({center:%B %d})", loc="left", fontsize=12, weight="bold", pad=10)
    window = (clock >= left) & (clock <= right)
    selected = np.concatenate([q.pcc_mw.to_numpy()[window] for q in item["quarters"].values()])
    margin = max(.15, float(np.ptp(selected))*.1)
    axes[1].set_ylim(selected.min()-margin, selected.max()+margin)
    axes[1].xaxis.set_major_locator(mdates.HourLocator(interval=1, tz=clock.tz))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=clock.tz))
    axes[1].set_xlabel("Korea Standard Time (KST)", fontsize=11, labelpad=8)
    for ax in axes:
        plot_style(ax, "PCC 15-minute average (MW)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.065, .855),
               ncol=2, frameon=False, fontsize=10.2, columnspacing=2.4)
    fig.text(.07, .08, "Peak metric includes off-peak tariff hours, unlike the tariff-eligible billing definition. Incomplete edge quarters are excluded.", fontsize=10, color=INK)
    fig.text(.07, .045, "No IT curtailment; initial and terminal ESS/TES SOC = 50%. Technical potential is conditional on the frozen model, not an unrestricted AC optimum.", fontsize=10, color=INK)
    save_figure(fig, out, "pcc_profiles_32MVA_all_clock_15min")


def service_figure(item, out):
    baseline = item["rows"]["economic_no_external_floor"]
    forced = item["rows"]["forced_0p5"]
    service = item["summary"]["results"]["forced_0p5"]["service"]
    event, clock = item["setup"]["event"], times(forced)
    start, end = pd.Timestamp(event["start_kst"]), pd.Timestamp(event["end_kst"])
    j, k = event["start_index"], event["end_index_exclusive"]
    fig = plt.figure(figsize=(16, 10.4))
    gs = fig.add_gridspec(3, 2, left=.065, right=.965, bottom=.155, top=.735,
                          height_ratios=[1.45, 1, 1], width_ratios=[2.4, 1], hspace=.58, wspace=.24)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    c, d = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])
    fig.text(.065, .965, "32 MVA: forced 0.5 MW service from the economic baseline", fontsize=22, weight="bold", va="top")
    fig.text(.065, .91, "May 14, 18:30–19:30 KST | fixed comparison event | no external billing floor | ESS wear: 21 KRW/kWh", fontsize=12, color=INK)
    fig.text(.065, .866, f"Additional conditional cost: {service['additional_total_krw']:,.0f} KRW   |   break-even payment: {service['break_even_krw_per_kwh']:.2f} KRW/credited kWh", fontsize=13, weight="bold", color=TEAL)
    fig.text(.065, .829, f"Delivered minimum: {service['minimum_reduction_mw']:.3f} MW per 5-minute bin   |   actual / credited reduction: {service['actual_reduction_kwh']:.1f} / {service['credited_kwh']:.1f} kWh", fontsize=11, color=INK)
    left, right = start-pd.Timedelta(hours=4.5), end+pd.Timedelta(hours=2.5)
    window = (clock >= left) & (clock <= right)
    a.axvspan(start, end, color="#E2EEE9", linewidth=0, zorder=0)
    a.step(clock[window], baseline.pcc_reconstructed_mw[window], where="post", color=BLUE, linestyle=DASH, linewidth=1.7, label="Economic baseline")
    a.step(clock[window], forced.pcc_reconstructed_mw[window], where="post", color=TEAL, linewidth=1.9, label="Forced service")
    a.step(clock[window], forced.pcc_upper_mw[window], where="post", color=RED, linewidth=1.2, linestyle=(0, (2, 2)), label="Frozen scalar PCC cap")
    target = baseline.pcc_reconstructed_mw.iloc[j:k].to_numpy()-.5
    a.step(clock[j:k+1], np.r_[target, target[-1]], where="post", color=NAVY,
           linewidth=1.5, linestyle=(0, (1, 2)), label="Baseline − 0.5 MW (event)")
    a.set_xlim(left, right)
    a.set_title("(a) PCC import and event target", loc="left", fontsize=12, weight="bold", pad=12)
    plot_style(a, "PCC import (MW)")
    a.xaxis.set_major_locator(mdates.HourLocator(interval=2, tz=clock.tz))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=clock.tz))
    a.set_xlabel("May 14 (KST); shading = fixed 1-hour event", fontsize=10)
    fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.065, .798),
               ncol=4, fontsize=9.5, frameon=False, borderaxespad=0, handlelength=2.8,
               columnspacing=2.0)
    values = np.array([service["ess_incremental_contribution_kwh"],
                       service["tes_incremental_contribution_kwh_at_pcc"], service["actual_reduction_kwh"]])
    b.set_title("(b) Incremental event contribution", loc="left", fontsize=12, weight="bold", pad=12)
    plot_style(b, "PCC-equivalent reduction (kWh)")
    b.axhline(0, color=INK, linewidth=.7)
    bars = b.bar(range(3), values, color=[BLUE, ORANGE, TEAL], width=.6, zorder=3)
    b.bar_label(bars, labels=[f"{v:+.1f}" for v in values], padding=6, fontsize=11, weight="bold")
    b.set_xticks(range(3), ["ESS", "TES", "Total"])
    span = max(float(np.ptp(np.r_[values, 0.])), 1.)
    b.set_ylim(min(0., values.min())-.20*span, max(0., values.max())+.24*span)
    state_clock = clock.append(pd.DatetimeIndex([clock[-1]+pd.Timedelta(minutes=5)]))
    for ax, device, color, letter in ((c, "ess", BLUE, "c"), (d, "tes", ORANGE, "d")):
        ax.axvspan(start, end, color="#E2EEE9", linewidth=0, zorder=0)
        for frame, is_forced in ((baseline, False), (forced, True)):
            state = np.r_[frame[f"{device}_soc_start"].iloc[0], frame[f"{device}_soc_end"]] * 100
            ax.plot(state_clock, state, color=color, linewidth=1.55 if is_forced else 1.1,
                    linestyle="-" if is_forced else DASH, alpha=1 if is_forced else .8,
                    label="Forced service" if is_forced else "Economic baseline")
        ax.set_title(f"({letter}) Full-period {device.upper()} SOC", loc="left", fontsize=12, weight="bold", pad=9)
        plot_style(ax, f"{device.upper()} SOC (%)")
        ax.axhline(50, color=GREY, linewidth=.6, linestyle=(0, (2, 4)))
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(clock[0].floor("D"), state_clock[-1].ceil("D"))
        ax.xaxis.set_major_locator(mdates.DayLocator(tz=clock.tz))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("May %d", tz=clock.tz))
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), borderaxespad=0,
                  frameon=False, ncol=2, fontsize=9.5)
    d.set_xlabel("KST; initial and terminal SOC = 50% for both schedules", fontsize=10)
    fig.text(.065, .093, "Contributions are signed schedule differences at the PCC, including changes in charging; a negative value means less net reduction than baseline.", fontsize=10, color=INK)
    fig.text(.065, .062, "The displayed ESS/TES split is one optimal schedule and can be nonunique. Costs combine five-day energy + wear and one monthly basic charge.", fontsize=10, color=INK)
    fig.text(.065, .031, "Floor zero is a conditional scenario, not a historical contract. Break-even is a modeled payment threshold, not realized profit or a full-month invoice saving.", fontsize=10, color=INK)
    save_figure(fig, out, "forced_service_32MVA_floor0")


def export_tables(data, out):
    comparison, costs, services, certificate, event_rows, quarter_rows, tariff_rows = [], [], [], [], [], [], []
    for head, item in data.items():
        stats, cfg = item["stats"], item["setup"]["config"]
        no_peak = stats["no_storage"]["all_clock_15min_peak_mw"]
        tech_peak = stats["technical_minimax"]["all_clock_15min_peak_mw"]
        for case in (*PEAK_CASES, "forced_0p5"):
            st, q = stats[case], item["quarters"][case]
            comparison.append(dict(head_mva=head, case=case,
                all_clock_15min_peak_mw=st["all_clock_15min_peak_mw"],
                all_clock_peak_first_start_kst=str(q.start_kst.iloc[int(q.pcc_mw.argmax())]),
                reduction_from_no_storage_mw=no_peak-st["all_clock_15min_peak_mw"],
                peak_above_technical_minimax_mw=st["all_clock_15min_peak_mw"]-tech_peak,
                tariff_eligible_billing_peak_mw=st["meter_peak_mw"],
                five_minute_peak_mw=st["five_minute_peak_mw"],
                incomplete_edge_bin_max_mw=st["incomplete_edge_bin_max_mw"],
                complete_quarters=len(q), tariff_eligible_quarters=int(q.tariff_eligible.sum()),
                grid_feasibility_claimed=case != "no_storage",
                no_storage_scalar_cap_exceedance_bins=stats["no_storage"]["scalar_cap_exceedance_bins"] if case == "no_storage" else 0))
            costs.append(dict(head_mva=head, case=case,
                five_day_purchase_krw=st["purchase_krw"], five_day_ess_wear_krw=st["wear_krw"],
                five_day_variable_krw=st["variable_krw"],
                monthly_basic_charge_once_krw_conditional=st["basic_charge_krw_conditional"],
                total_krw_conditional=st["total_cost_krw_conditional"],
                delta_from_previous_energy_wear_total_krw_conditional=st["total_cost_krw_conditional"]-stats["previous_energy_wear_economic"]["total_cost_krw_conditional"],
                delta_from_economic_floor0_total_krw_conditional=st["total_cost_krw_conditional"]-stats["economic_no_external_floor"]["total_cost_krw_conditional"],
                ess_discharge_mwh=st["ess_discharge_mwh"], tes_discharge_mwh_th=st["tes_discharge_mwh_th"],
                external_billing_floor_mw=cfg["effective_external_billing_floor_mw"],
                demand_rate_krw_per_kw_month=cfg["demand_rate_krw_per_kw_month"],
                scope="five-day energy and wear + monthly basic charge once; not a whole-month invoice"))
            quarter_rows.append(q.assign(head_mva=head, case=case))
        s = item["summary"]["results"]["forced_0p5"]["service"]
        service_row = {"head_mva": head, **{key: value for key, value in s.items() if not isinstance(value, dict)}}
        service_row.update({"event_start_kst": s["event"]["start_kst"], "event_end_kst": s["event"]["end_kst"]})
        for name in ("baseline_start_soc", "request_start_soc"):
            service_row.update({f"{name}_{device}": value for device, value in s[name].items()})
        services.append(service_row)
        j, k = s["event"]["start_index"], s["event"]["end_index_exclusive"]
        columns = ["tariff_timestamp_kst", "baseline_pcc_mw", "pcc_reconstructed_mw",
                   "additional_reduction_mw", "additional_ess_contribution_mw",
                   "additional_tes_contribution_mw_at_pcc", "ess_soc_start", "tes_soc_start"]
        event_rows.append(item["rows"]["forced_0p5"].iloc[j:k][columns].assign(head_mva=head))
        baseline, forced = item["rows"]["economic_no_external_floor"], item["rows"]["forced_0p5"]
        delta_energy = (forced.pcc_reconstructed_mw-baseline.pcc_reconstructed_mw)*DT_H*1000
        for price, indices in baseline.groupby("price_krw_per_kwh").groups.items():
            delta = float(delta_energy.loc[indices].sum())
            tariff_rows.append(dict(head_mva=head, price_krw_per_kwh=price,
                full_horizon_import_change_kwh=delta, purchase_cost_change_krw=delta*price))
        cert = item["summary"]["results"]["technical_minimax"]["certificate"]
        certificate.append(dict(head_mva=head, achieved_all_clock_peak_mw=cert["achieved_peak_mw"],
            primary_lower_bound_mw=cert["stage1_peak"]["lower_bound_mw"],
            primary_witness_mw=cert["stage1_peak"]["upper_witness_mw"],
            primary_absolute_gap_mw=cert["stage1_peak"]["absolute_gap_mw"],
            lexicographic_peak_tolerance_mw=cert["lexicographic_peak_tolerance_mw"],
            secondary_absolute_gap_krw=cert["stage2_cost"]["absolute_gap_krw"],
            scope=cert["certificate_scope"]))
    tables = {
        "peak_comparison.csv": pd.DataFrame(comparison),
        "conditional_cost_comparison.csv": pd.DataFrame(costs),
        "service_comparison.csv": pd.DataFrame(services),
        "technical_certificates.csv": pd.DataFrame(certificate),
        "event_5min_comparison.csv": pd.concat(event_rows, ignore_index=True),
        "all_clock_15min_profiles.csv": pd.concat(quarter_rows, ignore_index=True),
        "service_energy_shift_by_tariff.csv": pd.DataFrame(tariff_rows),
    }
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False, encoding="utf-8-sig", float_format="%.12g")


def korean_summary(data):
    lines = ["ESS/TES 피크 잠재력 및 외부 과금 하한 0 MW 조건의 추가 서비스", "",
        "피크 정의: 경부하 시간을 포함한 모든 완전한 시계 15분 구간의 PCC 평균 최대값.",
        "이 값은 중간·최대부하 구간만 포함하는 요금 산정 피크와 다르다.",
        "기술적 최소 피크는 고정된 5분 제어·스칼라 PCC 상한 모델에 대한 최적값이다.",
        "선택된 저장장치 운전은 AC 재검증을 통과하나, 제약 없는 물리적 AC 최적값을 뜻하지 않는다.", ""]
    for head, item in data.items():
        s = item["stats"]
        lines.append(f"상위계통 한도 {head:g} MVA")
        for case in PEAK_CASES:
            lines.append(f"  {LABELS[case]}: 전체 시계 15분 피크 {s[case]['all_clock_15min_peak_mw']:.6f} MW; 요금 산정 피크 {s[case]['meter_peak_mw']:.6f} MW")
        delta = s["no_storage"]["all_clock_15min_peak_mw"]-s["technical_minimax"]["all_clock_15min_peak_mw"]
        lines.append(f"  무저장 대비 기술적 피크 감축: {delta:.6f} MW")
        lines.append(f"  무저장 스칼라 상한 초과 구간: {s['no_storage']['scalar_cap_exceedance_bins']}개 (무제어 비교값이며 계통 실행가능성 주장 없음)")
        econ = s["economic_no_external_floor"]
        lines.append(f"  비용최적 기준선 조건부 총비용: {econ['total_cost_krw_conditional']:,.2f}원")
        service = item["summary"]["results"]["forced_0p5"]["service"]
        lines.append(f"  고정 이벤트 0.5 MW 추가 제공: 최소 {service['minimum_reduction_mw']:.6f} MW, 실제 {service['actual_reduction_kwh']:.6f} kWh, 보상 인정 {service['credited_kwh']:.6f} kWh")
        lines.append(f"  추가 비용: 에너지 {service['additional_purchase_krw']:+,.2f}원 + ESS 열화 {service['additional_wear_krw']:+,.2f}원 + 기본요금 {service['additional_basic_krw']:+,.2f}원 = {service['additional_total_krw']:+,.2f}원")
        lines.append(f"  손익분기 보상 단가: {service['break_even_krw_per_kwh']:.6f}원/보상인정 kWh")
        lines.append(f"  이벤트 PCC 순증 기여: ESS {service['ess_incremental_contribution_kwh']:+.6f} kWh, TES {service['tes_incremental_contribution_kwh_at_pcc']:+.6f} kWh")
        baseline, forced = item["rows"]["economic_no_external_floor"], item["rows"]["forced_0p5"]
        delta_energy = (forced.pcc_reconstructed_mw-baseline.pcc_reconstructed_mw)*DT_H*1000
        shifts = [(float(price), float(delta_energy.loc[indices].sum()))
                  for price, indices in baseline.groupby("price_krw_per_kwh").groups.items()]
        lines.append("  전체기간 수전량의 단가별 이동: " + "; ".join(f"{price:g}원/kWh 구간 {delta:+.6f} kWh" for price, delta in shifts))
        nonzero = [(price, delta) for price, delta in shifts if abs(delta) > 1e-5]
        if len(nonzero) == 2 and abs(sum(delta for _, delta in nonzero)) < 1e-5:
            low, high = sorted(nonzero)
            if low[1] < 0 < high[1] and abs(service["additional_wear_krw"])+abs(service["additional_basic_krw"]) < .01:
                lines.append(f"  이 고정 이벤트의 기회비용: ({high[0]:g} − {low[0]:g})원/kWh × {high[1]:.6f} kWh = {service['additional_purchase_krw']:,.2f}원. 에너지 총량 증가가 아닌 시간대 이동에 따른 비용이다.")
        lines.append("")
    lines.extend(["해석 범위",
        "- 완전예지 5일 연구이며, 5일 에너지·열화비와 월 기본요금 1회를 합산한 조건부 비교다.",
        "- 외부 과금 하한 0 MW는 실제 계약·월 전체 청구서·연간 절감액을 뜻하지 않는다.",
        "- 서비스 이벤트는 기존 비교를 위해 5월 14일 18:30–19:30 KST로 고정했으며 새 기준선의 최악 시간으로 재선정하지 않았다.",
        "- ESS/TES 기여는 기준선과 선택된 서비스 해의 충방전 차이를 PCC 전력으로 환산한 값이다.",
        "- 기기별 분담은 비유일할 수 있으며 개별 장치의 유일한 인과 효과로 해석하지 않는다.",
        "- 기술 피크의 1차 목적은 전체 시계 최대값 최소화, 2차 목적은 피크 허용오차 내 에너지·열화비 최소화다.",
        "- 손익분기 단가는 모델 내 추가비용/인정량이며 실제 확정 수익을 의미하지 않는다."])
    return "\n".join(lines)+"\n"


def main(source, out):
    data = read_completed(source)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path",
                         "axes.unicode_minus": True, "text.color": NAVY,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    export_tables(data, out)
    peak_figure(data, out)
    profile_figure(data[32.0], out)
    service_figure(data[32.0], out)
    (out / "results_ko.txt").write_text(korean_summary(data), encoding="utf-8")
    outputs = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "report_manifest.json"}
    manifest = dict(report_script_sha256=sha(Path(__file__)), source=str(source),
        source_head_manifests={f"head_{head:g}": sha(source/f"head_{head:g}"/"output_manifest.json") for head in HEADS},
        all_source_runs_complete_and_verified=True, outputs=outputs,
        peak_metric="all complete civil-clock 15-minute PCC averages; not tariff-eligible billing peaks")
    (out / "report_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Verified report written: {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"outputs"/HERE.name/"validated")
    parser.add_argument("--out", type=Path, help="Defaults to <source>/report")
    args = parser.parse_args()
    source = args.source.resolve()
    main(source, args.out.resolve() if args.out else source/"report")
