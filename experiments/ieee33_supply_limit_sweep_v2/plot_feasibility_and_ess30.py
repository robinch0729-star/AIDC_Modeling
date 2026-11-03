"""Two-panel presentation figure: verified feasibility + actual ESS-only AC trace.

Plot stored, verified data. Never replace diagnostic maximum-discharge traces
with a claim of an executable schedule, and never alter the model or results.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/ieee33_supply_limit_sweep_v2"
STEM = "feasibility_and_ess30"


def main():
    sources = {name: (OUT/name).read_bytes() for name in
               ("results.json", "verification.json", "no_storage_ac.json", "ess_30_ac.json")}
    results = json.loads(sources["results.json"])
    verification = json.loads(sources["verification.json"])
    no_storage = json.loads(sources["no_storage_ac.json"])
    ess = json.loads(sources["ess_30_ac.json"])
    assert results["verified"] and verification["passed"]
    assert len(no_storage) == len(ess) == 1438
    t = np.array([r["time_h"] for r in no_storage])
    before = np.array([r["head_s_mva"] for r in no_storage])
    after = np.array([r["head_s_mva"] for r in ess])
    np.testing.assert_allclose(t, [r["time_h"] for r in ess], rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.diff(t), 1/12, rtol=0, atol=1e-10)
    bad_before, bad_after = before > 30 + 1e-7, after > 30 + 1e-7
    assert bad_before.sum() == 26 and bad_after.sum() == 0
    assert all(r["converged"] and not r.get("failure") and not r["under_voltage_buses"]
               and not r["over_voltage_buses"] and not r["overloaded_branches"] for r in ess)

    heads = [35, 32.5, 30, 27.5, 25]
    strategies = ["no_storage", "ess_only", "tes_only", "joint"]
    names = ["No storage", "ESS only", "TES only", "ESS–TES joint"]
    passed = np.zeros((4, 5), dtype=bool)
    matrix_evidence = []
    for i, strategy in enumerate(strategies):
        for j, h in enumerate(heads):
            evidence = results["cases"][f"{h:g}"]["evidence"][strategy]
            status = evidence["status"]
            assert status in ("verified_no_storage", "verified_schedule",
                              "violates_without_storage", "rated_power_screen_failure")
            passed[i, j] = status.startswith("verified_")
            matrix_evidence.append(dict(head_mva=h, strategy=strategy, **evidence))

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                         "svg.fonttype":"none", "pdf.fonttype":42,
                         "savefig.facecolor":"white"})
    navy, blue, green, red = "#193c4d", "#1765a9", "#267251", "#b94b43"
    fig = plt.figure(figsize=(12.8, 8.7), facecolor="white")
    fig.text(.075, .963, "ESS-only operation is sufficient at 30 MVA",
             fontsize=18, fontweight="bold", color=navy)
    fig.text(.075, .925,
             "Modified IEEE 33-bus | Unchanged AIDC and background load | ESS: 1 MW / 4 MWh | ESS Q = 0",
             fontsize=10.6, color="#5b6972")
    fig.text(.075, .880, "(a) Can each operating strategy meet all grid constraints?",
             fontsize=12.5, fontweight="bold", color=navy)

    ax = fig.add_axes([.25, .590, .69, .285])
    for i in range(4):
        y = 3-i
        for j in range(5):
            ok = passed[i, j]
            ax.add_patch(Rectangle((j+.025, y+.035), .95, .93,
                                  facecolor="#eaf4ee" if ok else "#faeeeb", edgecolor="none"))
            ax.text(j+.5, y+.52, "✓" if ok else "×", ha="center", va="center",
                    fontsize=27, color=green if ok else red, fontweight="bold")
    for j, h in enumerate(heads):
        ax.text(j+.5, 4.30, f"{h:g} MVA", ha="center", va="center", fontsize=12,
                fontweight="bold" if h==30 else "normal", color=blue if h==30 else navy)
    ax.add_patch(Rectangle((2.005, .005), .99, 4.56, facecolor="none",
                          edgecolor=blue, linewidth=2.0, zorder=5))
    ax.set_xlim(-.01, 5.01); ax.set_ylim(-.01, 4.65)
    ax.set_yticks([3.5, 2.5, 1.5, .5], names)
    ax.tick_params(axis="y", length=0, pad=15, labelsize=12)
    ax.set_xticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.get_yticklabels()[1].set_color(blue)

    fig.text(.25, .552, "✓", color=green, fontsize=17, fontweight="bold")
    fig.text(.272, .555, "Verified feasible", color=navy, fontsize=10.5)
    fig.text(.465, .552, "×", color=red, fontsize=17, fontweight="bold")
    fig.text(.487, .555, "Violates / rated power insufficient*", color=navy, fontsize=10.5)

    fig.text(.075, .493, "(b) 30 MVA case: actual ESS-only operation (peak-window detail)",
             fontsize=12.5, fontweight="bold", color=navy)
    plot = fig.add_axes([.11, .143, .83, .31])
    peak = int(np.argmax(before))
    left = max(0., float(np.floor(t[peak])-3))
    right = min(float(t[-1]+1/12), left+6)
    shown = (t >= left) & (t <= right)
    overload = shown & bad_before
    plot.bar(t[overload], before[overload]-30, width=1/12, bottom=30, align="edge",
             color="#e59a8e", alpha=.34, edgecolor="none", zorder=1)
    plot.step(t, before, where="post", color="#9aa6af", lw=1.7, label="No storage", zorder=3)
    plot.axhline(30, color=red, lw=1.4, ls="--", label="Supply limit: 30 MVA", zorder=2)
    plot.step(t, after, where="post", color=blue, lw=1.9, label="Actual ESS-only schedule", zorder=4)
    plot.scatter([t[peak]+1/24], [before[peak]], s=23, color="#788791", zorder=5)
    plot.annotate(f"Without storage: {before[peak]:.2f} MVA",
                  xy=(t[peak]+1/24, before[peak]), xytext=(t[peak]-.65, 31.38),
                  fontsize=10, color="#53636e", ha="left",
                  arrowprops=dict(arrowstyle="-", color="#788791", lw=.8))
    plot.annotate("ESS keeps import below the limit", xy=(t[peak]+1/24, after[peak]),
                  xytext=(t[peak]+.4, 29.20), fontsize=10, color=blue,
                  arrowprops=dict(arrowstyle="->", color=blue, lw=.9))
    plot.set_xlim(left, right)
    plot.set_ylim(float(min(before[shown].min(), after[shown].min())-.15), 31.9)
    plot.set_xticks(np.arange(np.ceil(left), np.floor(right)+1))
    plot.set_yticks(np.arange(27, 32, 1))
    plot.set_ylabel("Upstream apparent power (MVA)", labelpad=9)
    plot.set_xlabel("Elapsed simulation time (h)", labelpad=7)
    plot.grid(color="#e5eaed", lw=.7); plot.set_axisbelow(True)
    plot.spines[["top", "right"]].set_visible(False)
    plot.spines[["left", "bottom"]].set_color("#a2adb5")
    plot.tick_params(colors="#53636e", labelsize=10)
    handles, labels = plot.get_legend_handles_labels()
    plot.legend([handles[i] for i in (0, 2, 1)], [labels[i] for i in (0, 2, 1)],
                frameon=False, ncol=1, fontsize=9.4, loc="upper left")

    fig.text(.11, .073, "Full-period result: violation duration 2 h 10 min → 0  |  All 1,438 intervals compliant with ESS",
             fontsize=11.2, fontweight="bold", color=blue)
    fig.text(.075, .031,
             "*Storage failures remain even at rated-max discharge without SOC restrictions; passes use verified operating plans.",
             fontsize=9.1, color="#5b6972")
    fig.text(.075, .012,
             "The lower panel shows a six-hour detail; feasibility and violation duration refer to the full 119 h 50 min period.",
             fontsize=9.1, color="#5b6972")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT/f"{STEM}.{ext}", dpi=250)
    plt.close(fig)
    assert all((OUT/name).read_bytes() == data for name, data in sources.items())
    evidence = dict(source_sha256={name:hashlib.sha256(data).hexdigest() for name,data in sources.items()},
                    matrix=matrix_evidence, zoom_h=[left,right], peak_time_h=float(t[peak]),
                    no_storage_violation_intervals=int(bad_before.sum()),
                    ess_only_violation_intervals=int(bad_after.sum()),
                    no_storage_peak_mva=float(before.max()), ess_only_peak_mva=float(after.max()),
                    full_period_h=len(t)/12, source_files_unchanged=True)
    (OUT/f"{STEM}_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in evidence.items() if k not in ("source_sha256","matrix")},indent=2))
    print(OUT/f"{STEM}.png")


if __name__ == "__main__": main()
