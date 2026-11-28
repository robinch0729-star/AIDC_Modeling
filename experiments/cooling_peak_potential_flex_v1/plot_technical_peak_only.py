"""Plot the validated peak-priority result only; never rerun the optimizer.

Inputs are the completed head-level JSON summaries.  Economic comparisons and
service-event results are deliberately excluded from this presentation figure.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/cooling_peak_potential_flex_v1/validated"
OUT = ROOT / "outputs/cooling_peak_potential_flex_v1/technical_peak_only"
HEADS = (40, 32.5, 32)
NAVY, INK, TEAL, GRID = "#18374E", "#415562", "#218B77", "#DFE7EB"


def main():
    records, hashes = [], {}
    for head in HEADS:
        path = SOURCE / f"head_{head:g}" / "summary.json"
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        case = data["results"]["technical_minimax"]
        assert data["all_passed"] and case["all_passed"]
        grid = case["grid"]
        assert grid["intervals"] == 1438
        assert grid["violation_intervals"] == grid["unresolved_intervals"] == 0
        assert case["physical_audit"]["passed"]
        assert case["physical_audit"]["errors"]["ess_terminal_error_mwh"] < 1e-7
        assert case["physical_audit"]["errors"]["tes_terminal_error_mwh_th"] < 1e-7
        assert case["certificate"]["billing_floor_used"] is False
        base = data["no_storage"]["all_clock_15min_peak_mw"]
        peak = case["statistics"]["all_clock_15min_peak_mw"]
        records.append({
            "upstream_limit_mva": head,
            "uncontrolled_reference_peak_mw": base,
            "minimum_15min_peak_mw": peak,
            "maximum_peak_reduction_mw": base - peak,
            "peak_reduction_percent": 100 * (base - peak) / base,
            "validated_intervals": grid["intervals"],
            "grid_violation_intervals": grid["violation_intervals"],
        })
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "svg.fonttype": "none", "axes.linewidth": .9,
    })
    fig = plt.figure(figsize=(13.4, 7.6), facecolor="white")
    fig.text(.10, .945, "Maximum feasible peak reduction", fontsize=25,
             weight="bold", color=NAVY)
    fig.text(.10, .892, "Peak-priority ESS-TES operation | Five-day, perfect-foresight study",
             fontsize=13)
    fig.text(.10, .828, "All three schedules: 0 grid violations across 1,438 five-minute intervals",
             fontsize=13, weight="bold", color=TEAL)

    ax = fig.add_axes([.10, .285, .85, .48])
    x = np.arange(len(records))
    values = [r["maximum_peak_reduction_mw"] for r in records]
    ax.bar(x, values, width=.48, color=TEAL, zorder=3)
    for i, row in enumerate(records):
        ax.text(i, values[i] + .045, f"{values[i]:.3f} MW", ha="center",
                va="bottom", fontsize=20, weight="bold", color=NAVY)
        ax.text(i, .10, f"{row['peak_reduction_percent']:.2f}%", ha="center",
                va="bottom", fontsize=15, weight="bold", color="white")
    ax.set_ylim(0, 1.65)
    ax.set_xlim(-.65, 2.65)
    ax.set_yticks(np.arange(0, 1.61, .4))
    ax.set_ylabel("Maximum 15-minute peak reduction (MW)", fontsize=13, labelpad=12)
    ax.set_xticks(x, [f"{r['upstream_limit_mva']:g} MVA\nMinimum peak: {r['minimum_15min_peak_mw']:.3f} MW"
                     for r in records], fontsize=12)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_xlabel("Upstream supply limit", labelpad=14, fontsize=13)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#90A0AA")
    fig.text(.10, .117,
             f"Reference peak without storage: {records[0]['uncontrolled_reference_peak_mw']:.3f} MW (comparison only).",
             fontsize=11)
    fig.text(.10, .078,
             "ESS: 1 MW / 4 MWh; TES: 3 MWth / 10 MWhth. Initial and terminal SOC: 50%.",
             fontsize=11)
    fig.text(.10, .039,
             "Maximum within the current five-minute control and PCC-limit model; selected schedules pass AC validation.",
             fontsize=10.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"maximum_feasible_peak_reduction.{extension}", dpi=240,
                    facecolor="white")
    plt.close(fig)
    evidence = {
        "method": "Replot validated technical_minimax schedules; no new optimization or power-flow run.",
        "peak_definition": "Maximum of complete clock-aligned 15-minute PCC averages over the five-day study.",
        "no_storage_scope": "Comparison only; not claimed grid-feasible in every supply-limit scenario.",
        "records": records, "source_sha256": hashes,
    }
    (OUT / "source_summary.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "records": records}, indent=2))


if __name__ == "__main__":
    main()
