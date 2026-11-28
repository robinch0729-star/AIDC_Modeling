"""Render a verified 24-case flexibility heatmap, never impute missing solves.

Run only after comparison.csv is complete.  This module does not optimize,
modify the frozen baseline, or change the service definition.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from aidc.common.paths import PROJECT_ROOT as ROOT


HERE = Path(__file__).resolve().parent
HOURS = tuple(range(14, 20))
LEVELS = (1.0, .75, .5, .25)
PALETTE = {
    "ink": "#183C50", "muted": "#526775", "grid": "#DDE5EA",
    "grey": "#D7DDE1", "grey_text": "#50616E", "white": "#FFFFFF",
}


def load_cases(out: Path) -> pd.DataFrame:
    path = out / "comparison.csv"
    rows = pd.read_csv(path)
    required = {
        "case", "start_hour", "request_mw", "status", "additional_total_krw",
        "break_even_krw_per_kwh", "credited_kwh", "absolute_gap_krw",
    }
    if not required.issubset(rows.columns):
        raise ValueError(f"Missing columns in {path}: {required - set(rows.columns)}")
    if len(rows) != 24 or rows.duplicated(["start_hour", "request_mw"]).any():
        raise ValueError("Require all 24 unique request combinations, not partial results")
    expected = {(h, r) for h in HOURS for r in LEVELS}
    actual = set(zip(rows.start_hour, rows.request_mw))
    if actual != expected:
        raise ValueError(f"Unexpected matrix coordinates: {actual ^ expected}")
    if not set(rows.status).issubset({"optimal", "infeasible", "unresolved"}):
        raise ValueError(f"Unexpected solver status: {set(rows.status)}")
    for row in rows.itertuples(index=False):
        if row.status == "optimal":
            quantities = [row.break_even_krw_per_kwh, row.additional_total_krw,
                          row.credited_kwh, row.absolute_gap_krw]
            if not np.isfinite(quantities).all():
                raise ValueError(f"Optimal case lacks finite metrics: {row.case}")
            if row.additional_total_krw < -.02 or row.absolute_gap_krw > .020001:
                raise ValueError(f"Uncertified/negative cost in {row.case}")
            np.testing.assert_allclose(row.credited_kwh, row.request_mw * 1000,
                                       rtol=0, atol=1e-6)
            np.testing.assert_allclose(
                row.break_even_krw_per_kwh,
                row.additional_total_krw / row.credited_kwh, rtol=0, atol=1e-7)
        elif pd.notna(row.break_even_krw_per_kwh):
            raise ValueError(f"Do not assign a break-even price to {row.status}: {row.case}")
    return rows


def render(out: Path) -> list[Path]:
    rows = load_cases(out)
    cases = {(int(r.start_hour), float(r.request_mw)): r
             for r in rows.itertuples(index=False)}
    feasible = rows[rows.status == "optimal"]
    price = feasible.break_even_krw_per_kwh.to_numpy(float)
    # Values within the certified monetary tolerance may have signed roundoff.
    # Only the display rounds them; all CSV quantities remain unchanged.
    maximum = float(max(0., np.max(price))) if len(price) else 0.
    norm = Normalize(0., maximum if maximum > 0 else 1.)
    cmap = plt.get_cmap("Blues")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelcolor": PALETTE["muted"],
        "xtick.color": PALETTE["muted"], "ytick.color": PALETTE["muted"],
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(13.2, 7.6), facecolor="white")
    ax = fig.add_axes([.10, .27, .72, .49])
    fig.text(.10, .935, "32 MVA: one-hour flexibility provision",
             fontsize=21, color=PALETTE["ink"], weight="bold")
    fig.text(.10, .885,
             "Frozen economic baseline | Day-ahead notice at 13:30 | Pre-notice operation fixed",
             fontsize=11.4, color=PALETTE["muted"])
    fig.text(.10, .837,
             "Cell value: break-even compensation (KRW/kWh) | Firm reduction in every 5-minute interval",
             fontsize=11.4, color=PALETTE["ink"])

    for y, requested in enumerate(LEVELS):
        for x, hour in enumerate(HOURS):
            row = cases[hour, requested]
            if row.status == "optimal":
                value = max(0., float(row.break_even_krw_per_kwh))
                fill = cmap(norm(value))
                # Dark-text or white-text contrast depends on the actual fill.
                luminance = .2126*fill[0] + .7152*fill[1] + .0722*fill[2]
                text_color = PALETTE["white"] if luminance < .52 else PALETTE["ink"]
                label, hatch = f"{value:.2f}", None
            elif row.status == "infeasible":
                fill, text_color, label, hatch = PALETTE["grey"], PALETTE["grey_text"], "×", None
            else:
                fill, text_color, label, hatch = "white", PALETTE["grey_text"], "?", "///"
            rectangle = Rectangle((x-.5, y-.5), 1., 1., facecolor=fill,
                                  edgecolor="white", linewidth=2, hatch=hatch)
            if hatch:
                rectangle.set_edgecolor(PALETTE["grid"])
            ax.add_patch(rectangle)
            ax.text(x, y, label, color=text_color, ha="center", va="center",
                    fontsize=17 if row.status == "optimal" else 24,
                    weight="bold" if row.status == "optimal" else "normal")
    ax.set_xlim(-.5, 5.5)
    ax.set_ylim(3.5, -.5)
    ax.set_xticks(range(6), [f"{h:02d}:00–{h+1:02d}:00" for h in HOURS])
    ax.set_yticks(range(4), [f"{r:.2f}" for r in LEVELS])
    ax.tick_params(length=0, pad=10)
    ax.set_xlabel("Requested delivery window (simulated KST, May 14)", labelpad=15)
    ax.set_ylabel("Additional firm reduction (MW)", labelpad=15)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if len(price):
        cax = fig.add_axes([.855, .27, .021, .49])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        bar.set_label("Break-even compensation (KRW/kWh)", labelpad=12,
                      color=PALETTE["muted"])
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=PALETTE["muted"], length=0, pad=7)
        if maximum == 0:
            bar.set_ticks([0.])
    else:
        fig.text(.855, .515, "No feasible\ncost values", ha="left", va="center",
                 color=PALETTE["muted"])
    items = [Patch(facecolor=PALETTE["grey"], edgecolor="none", label="×  Infeasible")]
    if (rows.status == "unresolved").any():
        items.append(Patch(facecolor="white", edgecolor=PALETTE["grid"], hatch="///",
                           label="?  Unresolved (not proven infeasible)"))
    items.append(Patch(facecolor=cmap(0.), edgecolor="none", label="0.00  Feasible at near-zero extra cost"))
    fig.legend(handles=items, loc="lower left", bbox_to_anchor=(.10, .132),
               ncol=len(items), frameon=False, borderaxespad=0, fontsize=10.5,
               labelcolor=PALETTE["muted"], handlelength=1.7, columnspacing=2.2)
    count = int((rows.status == "optimal").sum())
    blocked = int((rows.status == "infeasible").sum())
    unresolved = int((rows.status == "unresolved").sum())
    fig.text(.10, .102,
             f"24 independent requests: {count} feasible, {blocked} infeasible, {unresolved} unresolved.",
             color=PALETTE["ink"], fontsize=10.5)
    fig.text(.10, .065,
             "Extra cost includes preparation and recovery, energy charges, conditional demand charges and ESS wear (21 KRW/kWh discharged).",
             color=PALETTE["muted"], fontsize=9.2)
    fig.text(.10, .038,
             "External billing floor F = 0; perfect load forecasts after notice. Break-even cost is not a market price or proof of DSO procurement need.",
             color=PALETTE["muted"], fontsize=9.2)
    destination = out / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("png", "svg", "pdf"):
        file = destination / f"flexibility_heatmap_14_20.{extension}"
        fig.savefig(file, dpi=300, facecolor="white")
        paths.append(file)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / HERE.name)
    for result in render(parser.parse_args().out.resolve()):
        print(result)
