"""Replot only the adopted peak-preserved scenario from stored power-flow results.

No model parameters or simulation results are changed. The source case has
the AIDC connected and no ESS/TES operation.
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
OUT = ROOT / "outputs" / "ieee33_time_varying_background_v1"
SOURCE = OUT / "reference_peak_preserved_no_storage.json"
STEM = "background_peak_preserved_two_panel"


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    rows = json.loads(source_bytes)
    time = np.array([r["time_h"] for r in rows], dtype=float)
    power = np.array([r["background_p_mw"] for r in rows], dtype=float)
    voltage = np.array([r["min_voltage_pu"] for r in rows], dtype=float)
    assert len(rows) == 1438
    assert all(r["converged"] for r in rows)
    assert np.isfinite(np.column_stack((time, power, voltage))).all()
    assert np.allclose(np.diff(time), 1 / 12)
    assert np.isclose(power.max(), 3.715)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.5), sharex=True)
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.115,
                        top=0.83, hspace=0.36)
    fig.suptitle("Time-varying background load and minimum bus voltage",
                 x=0.095, y=0.975, ha="left", fontsize=15, fontweight="bold",
                 color="#193c4d")
    fig.text(0.095, 0.918,
             "Adopted scenario: peak background load = 3.715 MW",
             fontsize=11, color="#193c4d")
    fig.text(0.095, 0.881,
             "Modified IEEE 33-bus reference network | AIDC connected | No storage operation",
             fontsize=9.5, color="#5c6871")

    color = "#126d80"
    axes[0].set_title("(a) Background load profile", loc="left", fontweight="bold", pad=10)
    axes[0].plot(time, power, color=color, linewidth=1.5, zorder=3)
    axes[0].axhline(3.715, color="#7a8790", linestyle="--", linewidth=1.1)
    axes[0].text(119, 3.78, "Adopted peak: 3.715 MW", ha="right", va="bottom",
                 fontsize=9.5, color="#5c6871")
    axes[0].set_ylabel("Background load (MW)")
    axes[0].set_ylim(0.5, 4.22)
    axes[0].set_yticks([1, 2, 3, 4])

    axes[1].set_title("(b) Minimum bus voltage at each time step", loc="left",
                      fontweight="bold", pad=10)
    axes[1].plot(time, voltage, color=color, linewidth=1.5, zorder=3)
    axes[1].axhline(0.95, color="#c64a4a", linestyle="--", linewidth=1.2)
    axes[1].text(119, 0.9515, "Voltage lower limit: 0.95 p.u.", ha="right",
                 va="bottom", color="#b83e3e", fontsize=9.5,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3})
    axes[1].text(0.015, 0.94, f"Lowest value: {voltage.min():.4f} p.u. | No undervoltage intervals",
                 transform=axes[1].transAxes, ha="left", va="top", fontsize=9.5,
                 color="#193c4d", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
    axes[1].set_ylabel("Minimum voltage (p.u.)")
    axes[1].set_ylim(0.944, 1.031)
    axes[1].set_yticks([0.95, 0.97, 0.99, 1.01, 1.03])
    axes[1].set_xlabel("Elapsed time (h)", labelpad=7)

    for ax in axes:
        ax.set_xlim(0, 120)
        ax.set_xticks([0, 24, 48, 72, 96, 120])
        ax.grid(True, color="#e6eaed", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9ca8b1")
        ax.tick_params(colors="#53616c", length=3)
        ax.set_axisbelow(True)
    fig.text(0.095, 0.025,
             "Stored results: 1,438 five-minute intervals. Background load excludes AIDC demand.",
             fontsize=9, color="#657580")

    for suffix in ("png", "svg", "pdf"):
        target = OUT / f"{STEM}.{suffix}"
        fig.savefig(target, dpi=300)
        print(target)
    plt.close(fig)
    assert SOURCE.read_bytes() == source_bytes, "Source results must remain unchanged."
    print(json.dumps({
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "intervals": len(rows),
        "peak_background_mw": float(power.max()),
        "mean_background_mw": float(power.mean()),
        "minimum_voltage_pu": float(voltage.min()),
        "undervoltage_intervals": int((voltage < 0.95).sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
