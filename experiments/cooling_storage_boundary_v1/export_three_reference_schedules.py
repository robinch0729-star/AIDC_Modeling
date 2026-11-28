"""Render three no-request energy-reference dispatches in the archived slide style."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
from plot_representative_cases import (
    BLUE, DASH, DT, GREEN, GREY, INK, N, ORANGE, RED, ROOT, demand, duration,
    legend, panel, plt, shell, source,
)


def draw(head, out):
    case = ROOT / "outputs/cooling_economic_dispatch_wallclock_v1" / f"head_{head:g}" / "energy_reference"
    def read_json(name):
        return json.loads((case / name).read_text(encoding="utf-8-sig"))
    sm = read_json("summary.json")
    assert (sm["case"], sm["status"], sm["head_mva"]) == ("energy_reference", "optimal", head)
    assert read_json("wallclock_checks.json")["ac_verified"] and read_json("independent_schedule_audit.json")["passed"]
    p = case / "schedule_and_ac_5min.csv"
    d = pd.read_csv(p)
    np.testing.assert_allclose(d.time_h, np.arange(N)*DT, atol=1e-9, rtol=0)
    assert np.max(d.pcc_mw - d.pcc_upper_mw) < 1e-7 and np.max(d.head_s_mva - head) < 1e-6
    if head != 40:
        # Use the same curves as the attached grid-constraint plot, not the cost-optimal schedule.
        orig, _ = source(head, "joint")
        for k in ("pcc_mw","pcc_upper_mw","no_storage_pcc_mw","ess_discharge_mw",
                  "tes_soc_end","ess_soc_end","tes_discharge_mw_th","facility_p_mw"):
            np.testing.assert_allclose(d[k],orig[k],atol=1e-8,rtol=0)
    ess = d.ess_discharge_mw - d.ess_charge_mw
    tes = d.no_storage_pcc_mw - d.facility_p_mw
    np.testing.assert_allclose(ess+tes, d.no_storage_pcc_mw-d.pcc_mw,atol=1e-8,rtol=0)
    w = d.loc[d.time_h.between(61.5,64.5)]
    assert len(w) == 37
    i = np.flatnonzero(np.isclose(d.time_h,63.25)).item()
    fig = shell(8.95, f"{head:g} MVA upstream limit: ESS and TES both available",
                "Minimum-import-energy schedule (no service request). Panels (a, b): 61.5–64.5 h; (c): full period. Five-minute mean power.")
    a = panel(fig,.70,.14,"PCC power (MW)","(a) PCC demand during the common peak window")
    demand(a,w,GREEN,"Joint ESS–TES schedule")
    if head==40:
        upper = np.ceil(w.pcc_upper_mw.max())
        a.set_ylim(25,upper+.15)
        a.set_yticks(np.arange(26,upper+0.01,2))
    assert w[["pcc_mw","no_storage_pcc_mw","pcc_upper_mw"]].max().max() <= a.get_ylim()[1]
    assert w[["pcc_mw","no_storage_pcc_mw","pcc_upper_mw"]].min().min() >= a.get_ylim()[0]
    b = panel(fig,.427,.138,"PCC reduction (MW)","(b) Storage contributions to PCC import reduction")
    b.plot(w.time_h, ess.loc[w.index], color=BLUE,lw=1.7,label="ESS electrical contribution",zorder=3)
    b.plot(w.time_h, tes.loc[w.index], color=ORANGE,lw=1.45,ls=DASH,label="TES contribution at PCC",zorder=4)
    b.set_xlim(61.5,64.5); b.set_xticks(np.arange(61.5,64.51,.5))
    lo = min(ess.loc[w.index].min(),tes.loc[w.index].min())
    hi = max(ess.loc[w.index].max(),tes.loc[w.index].max())
    assert hi <= 1.2
    lower = -.035 if lo >= -.035 else min(-.4,.4*math.floor(lo/.4))
    b.set_ylim(lower,1.2); b.set_yticks(np.arange(min(0,.4*math.ceil(lower/.4)),1.21,.4)); legend(b,2)
    c = panel(fig,.135,.138,"SOC (%)","(c) Storage states over the full simulation period",True)
    elapsed = np.r_[0.,d.time_h.to_numpy()+DT]
    for key,color in (("ess",BLUE),("tes",ORANGE)):
        start,end = d[key+"_soc_start"].to_numpy(), d[key+"_soc_end"].to_numpy()
        np.testing.assert_allclose(start[1:],end[:-1],atol=1e-7,rtol=0)
        np.testing.assert_allclose([start[0],end[-1]],[.5,.5],atol=1e-7,rtol=0)
        c.plot(elapsed,100*np.r_[start[0],end],color=color,lw=1.55,label=key.upper()+" SOC",zorder=3)
    c.axhline(50,color="#a8b5be",lw=1.15,ls=(0,(2,3)),label="Initial / terminal SOC = 50%",zorder=2)
    duration(c); c.set_ylim(0,100); c.set_yticks([0,25,50,75,100]); legend(c,3)
    if head==40:
        note="Grid limits are met without storage. Neither store discharged; TES recharged only to offset standby losses."
    elif head==32.5:
        note=f"At 63.25 h: ESS {ess.iloc[i]:.2f} MW of PCC reduction. TES did not discharge; it recharged only to offset standby losses."
    else:
        note=f"At 63.25 h: ESS {ess.iloc[i]:.2f} MW + TES {tes.iloc[i]:.2f} MW of PCC reduction. TES contribution is electrical relief, not thermal output."
    fig.text(.074,.026,note,fontsize=10.3,color=INK)
    stem=f"{head:g}".replace(".","_")+"_MVA_grid_only"
    for ext in ("png","svg"):
        fig.savefig(out/f"{stem}.{ext}",dpi=230,facecolor="white")
    plt.close(fig)
    return {"head_mva":head,"case":sm["source"],"file":p.relative_to(ROOT).as_posix(),
            "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"intervals":len(d),
            "without_storage_violation_intervals":sm["no_storage_violation_intervals"],
            "ess_pcc_reduction_at_63_25h_mw":float(ess.iloc[i]),
            "tes_pcc_reduction_at_63_25h_mw":float(tes.iloc[i]),
            "discharged_ess_mwh":sm["ess_discharge_mwh"],"discharged_tes_mwh_th":sm["tes_discharge_mwh_th"]}


if __name__=="__main__":
    plt.rcParams.update({"font.family":"Arial","svg.fonttype":"path","svg.hashsalt":"reference-triplet","axes.unicode_minus":False})
    out = ROOT / "outputs/operation_figures_triplet_v1/grid_only"
    out.mkdir(exist_ok=True,parents=True)
    cases = [draw(head,out) for head in (40,32.5,32)]
    (out/"provenance.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
