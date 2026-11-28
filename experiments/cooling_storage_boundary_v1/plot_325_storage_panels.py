"""Plot both archived 32.5 MVA strategies using the 32 MVA comparison layout."""
from pathlib import Path
import json
import hashlib
import numpy as np
from plot_representative_cases import (
    source, shell, panel, demand, duration, legend, plt, OUT, DT, SOURCES,
    BLUE, GREEN, ORANGE, INK,
)


def draw(strategy, target):
    joint = strategy == "joint"
    d, report = source(32.5, strategy)
    sol = report["strategies"][strategy]
    assert sol["status"] == "optimal"
    w = d.loc[d.time_h.between(61.5, 64.5)]
    assert len(w) == 37
    k = int(np.flatnonzero(np.isclose(d.time_h, 63.25))[0])
    ess = d.ess_discharge_mw - d.ess_charge_mw
    tes = d.no_storage_pcc_mw - d.facility_p_mw
    np.testing.assert_allclose(ess + tes, d.no_storage_pcc_mw-d.pcc_mw, atol=1e-8, rtol=0)
    np.testing.assert_allclose(d.tes_discharge_mw_th, 0., atol=1e-8)
    if not joint:
        assert d.tes_soc_start.isna().all() and d.tes_soc_end.isna().all()
        np.testing.assert_allclose(d.tes_charge_mw_th, 0., atol=1e-8)
        np.testing.assert_allclose(tes, 0., atol=1e-8)
    total_charged = d.tes_charge_mw_th.sum() * DT
    np.testing.assert_allclose(total_charged, sol["metrics"]["tes_charge_energy_mwh_th"], atol=1e-8)
    if joint:
        assert total_charged > 0
        np.testing.assert_allclose(total_charged*.9, sol["metrics"]["tes_standby_loss_mwh_th"], atol=1e-8)

    title = ("ESS and TES both available" if joint else "ESS-only operation")
    f = shell(8.95, f"32.5 MVA upstream limit: {title}",
              "Five-minute means. Panels (a) and (b): 61.5–64.5 h. Panel (c): full period. " +
              ("ESS: 1 MW / 4 MWh; TES: 3 MWth / 10 MWhth." if joint else "ESS: 1 MW / 4 MWh; TES disabled."))
    a = panel(f, .70, .14, "PCC power (MW)", "(a) PCC demand during the congestion window")
    demand(a, w, GREEN if joint else BLUE, "Joint ESS–TES schedule" if joint else "ESS operation")

    b = panel(f, .427, .138, "PCC reduction (MW)", "(b) Storage contributions to PCC import reduction")
    b.plot(w.time_h, ess.loc[w.index], color=BLUE, lw=1.7, label="ESS electrical contribution", zorder=3)
    b.plot(w.time_h, tes.loc[w.index], color=ORANGE, lw=1.45, ls=(0,(5,3)),
           label="TES contribution at PCC" if joint else "TES disabled: 0 MW", zorder=4)
    b.set_xlim(61.5,64.5); b.set_xticks(np.arange(61.5,64.51,.5))
    assert min(tes.loc[w.index].min(), ess.loc[w.index].min()) > -.035
    assert max(tes.loc[w.index].max(), ess.loc[w.index].max()) <= 1.2
    b.set_ylim(-.035,1.2); b.set_yticks([0,.4,.8,1.2]); legend(b,2)

    c = panel(f, .135, .138, "SOC (%)", "(c) Storage states over the full simulation period", True)
    t = np.r_[0., d.time_h.to_numpy()+DT]
    states = {}
    for name, color in ([("ess",BLUE),("tes",ORANGE)] if joint else [("ess",BLUE)]):
        start = d[name+"_soc_start"].to_numpy()
        end = d[name+"_soc_end"].to_numpy()
        np.testing.assert_allclose(start[1:], end[:-1], atol=1e-8, rtol=0)
        np.testing.assert_allclose([start[0],end[-1]], [.5,.5], atol=1e-8, rtol=0)
        v = 100*np.r_[start[0],end]
        c.plot(t,v,color=color,lw=1.55,label=name.upper()+" SOC",zorder=3)
        states[name] = [float(v[0]), float(v.min()), float(v[-1])]
    c.axhline(50,color="#a8b5be",lw=1.15,ls=(0,(2,3)),label="Initial / terminal SOC = 50%",zorder=2)
    if not joint:
        c.text(.018,.115,"TES SOC: not applicable (device disabled)",transform=c.transAxes,color=INK,fontsize=10)
    duration(c); c.set_ylim(0,100); c.set_yticks([0,25,50,75,100]); legend(c,3 if joint else 2)
    note = ("TES did not discharge; it recharged to replace standby losses and restore its initial SOC."
            if joint else "TES was not part of this schedule. Its contribution is zero and its SOC is undefined.")
    f.text(.074,.026,f"At 63.25 h: ESS {ess.iloc[k]:.2f} MW of PCC reduction. {note}",fontsize=10.3,color=INK)
    stem = "32_5MVA_" + ("joint_ESS_TES" if joint else "ESS_only") + "_3panels"
    for ext in ("png","svg"):
        f.savefig(target/(stem+"."+ext),dpi=230,facecolor="white")
    plt.close(f)
    return {"policy":sol["cap_policy"],"intervals":len(d),"shown_window_h":[61.5,64.5],
            "maximum_window_ess_mw":float(ess.loc[w.index].max()),
            "ess_at_63_25_h_mw":float(ess.iloc[k]),"tes_at_63_25_h_mw":float(tes.iloc[k]),
            "tes_charge_mwh_th":float(total_charged),"tes_discharge_mwh_th":float(d.tes_discharge_mw_th.sum()*DT),
            "soc_percent_initial_minimum_terminal":states}


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"Arial","svg.fonttype":"path","axes.unicode_minus":False})
    out = OUT/"32_5MVA_storage_panels"
    out.mkdir(parents=True,exist_ok=True)
    info = {key:draw(key,out) for key in ("ess_only","joint")}
    info["source_sha256"] = SOURCES
    info["output_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*")) if p.suffix in (".png",".svg")}
    (out/"provenance.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
