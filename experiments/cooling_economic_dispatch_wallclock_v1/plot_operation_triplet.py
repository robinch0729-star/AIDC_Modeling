"""Three slide-ready figures from accepted domestic-clock no-service schedules.

Run as a module from the repo root. This is a plot-only export.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from experiments.cooling_storage_boundary_v1.plot_representative_cases import (
    BLUE, DASH, DT, GREEN, GREY, INK, N, ORANGE, RED,
    duration, legend, panel, plt, shell,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/cooling_economic_dispatch_wallclock_v1"
OUT = ROOT / "outputs/operation_figures_triplet_v1/economic_no_service"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def draw(head):
    raw = SOURCE / f"head_{head:g}" / "nominal"
    path = raw / "schedule_and_ac_5min.csv"
    d = pd.read_csv(path)
    summary = json.loads((raw / "summary.json").read_text(encoding="utf-8-sig"))
    assert summary["optimal"] and summary["grid"]["intervals"] == N
    assert summary["grid"]["violation_intervals"] == 0 and len(d) == N
    np.testing.assert_allclose(d.time_h, np.arange(N) * DT, rtol=0, atol=1e-9)
    assert (d.pcc_mw - d.pcc_upper_mw).max() < 1e-7
    e = d.ess_discharge_mw - d.ess_charge_mw
    t = d.no_storage_pcc_mw - d.thermal_pcc_mw
    np.testing.assert_allclose(e + t, d.no_storage_pcc_mw - d.pcc_mw, rtol=0, atol=1e-7)
    window = d.time_h.between(61.5, 64.5)
    w = d.loc[window]
    assert len(w) == 37
    k, = np.flatnonzero(np.isclose(d.time_h, 63.25))
    f = shell(8.95, f"{head:g} MVA upstream limit: economic ESS–TES operation",
              "No flexibility request or payment. Panels (a, b): 61.5–64.5 h, five-minute means. Panel (c): full period.")

    a = panel(f, .70, .14, "PCC power (MW)", "(a) PCC demand in the common peak window")
    a.plot(w.time_h, w.no_storage_pcc_mw, color=GREY, lw=1.85, label="No storage")
    a.plot(w.time_h, w.pcc_mw, color=GREEN, lw=1.8, label="Economic ESS–TES schedule")
    a.plot(w.time_h, w.pcc_upper_mw, color=RED, lw=1.55, ls=DASH, label="PCC import limit")
    if head == 40:
        a.set_ylim(25, 37.5); a.set_yticks([26, 28, 30, 32, 34, 36])
    else:
        a.set_ylim(25, 29.55); a.set_yticks([25, 26, 27, 28, 29])
    assert min(w.no_storage_pcc_mw.min(), w.pcc_mw.min(), w.pcc_upper_mw.min()) >= a.get_ylim()[0]
    assert max(w.no_storage_pcc_mw.max(), w.pcc_mw.max(), w.pcc_upper_mw.max()) <= a.get_ylim()[1]
    a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    legend(a, 3)
    b = panel(f, .427, .138, "PCC reduction (MW)", "(b) Storage contributions to PCC import reduction")
    b.plot(w.time_h, e.loc[window], color=BLUE, lw=1.7, label="ESS electrical contribution", zorder=3)
    b.plot(w.time_h, t.loc[window], color=ORANGE, ls=DASH, lw=1.5, label="TES contribution at PCC", zorder=4)
    assert min(e.loc[window].min(), t.loc[window].min()) >= -.035
    assert max(e.loc[window].max(), t.loc[window].max()) <= 1.2
    b.set_ylim(-.035, 1.2); b.set_yticks([0, .4, .8, 1.2]); legend(b, 2)
    for ax in (a,b):
        ax.set_xlim(61.5, 64.5); ax.set_xticks(np.arange(61.5, 64.51, .5))
    c = panel(f, .135, .138, "SOC (%)", "(c) Storage states over the full simulation period", True)
    times = np.r_[0., d.time_h.to_numpy() + DT]
    for name, color in (("ess", BLUE), ("tes", ORANGE)):
        start = d[f"{name}_soc_start"].to_numpy()
        end = d[f"{name}_soc_end"].to_numpy()
        np.testing.assert_allclose(start[1:], end[:-1], atol=1e-8, rtol=0)
        np.testing.assert_allclose([start[0], end[-1]], [.5, .5], atol=1e-8, rtol=0)
        c.plot(times, 100 * np.r_[start[0], end], color=color, lw=1.55, label=name.upper()+" SOC", zorder=3)
    c.axhline(50, color="#a8b5be", lw=1.15, ls=(0,(2,3)), label="Initial / terminal SOC = 50%", zorder=2)
    duration(c); c.set_ylim(0,100); c.set_yticks([0,25,50,75,100]); legend(c,3)
    note = (f"At 63.25 h: ESS {e.iloc[k]:.2f} MW and TES {t.iloc[k]:.2f} MW of PCC reduction. "
            "TES is expressed as avoided electrical demand, not thermal output.")
    f.text(.074, .026, note, fontsize=10.3, color=INK)
    stem = f"{head:g}".replace(".", "_") + "MVA_economic_no_service"
    for ext in ("png", "svg"):
        f.savefig(OUT / f"{stem}.{ext}", dpi=230, facecolor="white")
    plt.close(f)
    return dict(source=str(path.relative_to(ROOT).as_posix()), sha256=digest(path),
                head_mva=head, intervals=N, ac_violations=summary["grid"]["violation_intervals"],
                full_period_h=float(times[-1]), pcc_reduction_at_63_25h_mw=dict(ess=float(e.iloc[k]), tes=float(t.iloc[k])),
                outputs=[f"{stem}.png", f"{stem}.svg"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"Arial","svg.fonttype":"path","axes.unicode_minus":False})
    results = [draw(h) for h in (40, 32.5, 32)]
    (OUT/"provenance.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
