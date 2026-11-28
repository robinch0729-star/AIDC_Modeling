"""Replot three verified cases for slides; no scheduling or power flow is rerun."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[2]
EXPER = ROOT / "outputs/cooling_storage_boundary_v1"
CAP = ROOT / "outputs/cooling_pcc_limits_v1/head_40"
OUT = EXPER / "figures_by_case"
NAVY, INK, GREY = "#18374e", "#415562", "#87959e"
BLUE, GREEN, ORANGE, RED = "#2465a5", "#218b77", "#ce6627", "#bc4c36"
N = 1438
DT = 5 / 60
LEGEND = {"loc":"lower left", "mode":"expand", "frameon":False, "borderaxespad":0,
          "handlelength":2.6, "handletextpad":.45, "fontsize":11, "labelcolor":INK}
DASH = (0, (5, 3))
SOURCES = {}


def checked(directory, relative):
    p = directory / relative
    dig = hashlib.sha256(p.read_bytes()).hexdigest()
    mf = json.loads((directory/"output_manifest.json").read_text(encoding="utf-8-sig"))
    if mf[relative] != dig:
        raise ValueError(f"Input hash mismatch: {p}")
    SOURCES[p.relative_to(ROOT).as_posix()] = dig
    return p


def source(head, strategy):
    directory = EXPER / "dispatch" / f"head_{head:g}"
    sm = json.loads(checked(directory,"summary.json").read_text(encoding="utf-8-sig"))
    state = sm["strategies"][strategy]
    assert state["actual_grid_verified"] and state["grid"]["violation_intervals"] == 0
    d = pd.read_csv(checked(directory, strategy+"/schedule_and_ac_5min.csv"))
    np.testing.assert_allclose(d.time_h, np.arange(N)*DT, atol=1e-9, rtol=0)
    assert max(d.pcc_mw-d.pcc_upper_mw) < 1e-7
    return d, sm


def shell(height, title, subtitle):
    f = plt.figure(figsize=(12.2, height),facecolor="white")
    f.text(.072,1-.16/height,title,size=18,weight="bold",color=NAVY,va="top")
    f.text(.072,1-.51/height,subtitle,size=11.4,color=INK,va="top")
    return f


def panel(f, y, h, unit, header=None, xlab=False):
    a=f.add_axes((.074,y,.899,h))
    a.spines[["top","right"]].set_visible(False)
    for side in ("left","bottom"):
        a.spines[side].set_color("#7d8e9a")
        a.spines[side].set_linewidth(.75)
    a.tick_params(colors=INK,labelsize=10.5,length=0,pad=5)
    a.set_axisbelow(True)
    a.grid(axis="x",color="#e8edf1",lw=.6)
    a.grid(axis="y",color="#dce4e9",lw=.72)
    a.set_ylabel(unit,color=INK,fontsize=10.8,labelpad=9)
    if header:
        f.text(.074,y+h+.57/f.get_figheight(),header,fontsize=12.5,weight="bold",color=NAVY,va="top")
    if xlab:
        a.set_xlabel("Elapsed simulation time (h)",fontsize=11,color=INK,labelpad=5)
    a.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    return a


def legend(a, n):
    a.legend(bbox_to_anchor=(0,1.018,1,.02),ncol=n,**LEGEND)


def duration(a):
    a.set_xlim(0,120);a.set_xticks(np.arange(0,121,24))


def demand(a, w, line, label):
    a.plot(w.time_h,w.no_storage_pcc_mw,color=GREY,lw=1.85,label="No storage")
    a.plot(w.time_h,w.pcc_mw,color=line,lw=1.8,label=label)
    a.plot(w.time_h,w.pcc_upper_mw,color=RED,lw=1.55,ls=DASH,label="PCC import limit")
    a.set_ylim(26,29.55);a.set_yticks([26,27,28,29])
    a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    a.set_xlim(w.time_h.iloc[0],w.time_h.iloc[-1]);a.set_xticks(np.arange(w.time_h.iloc[0],64.51,.5))
    legend(a,3)


def save(f, name):
    for ext in ("png","svg"):
        f.savefig(OUT/f"{name}.{ext}",dpi=230,facecolor="white")
    plt.close(f)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"Arial","svg.fonttype":"path","axes.unicode_minus":False})
    cap = pd.read_csv(checked(CAP,"ess_fixed_q/limits_5min.csv"))
    summary40 = json.loads(checked(CAP,"summary.json").read_text(encoding="utf-8-sig"))
    np.testing.assert_allclose(cap.time_h,np.arange(N)*DT,atol=1e-9,rtol=0)
    gap = cap.pcc_upper_mw-cap.no_storage_pcc_mw
    i = gap.idxmin()
    assert summary40["no_storage"]["violation_intervals"]==0 and gap.min()>0
    np.testing.assert_allclose(gap.min(),summary40["policies"]["ess_fixed_q"]["minimum_baseline_headroom_mw"])
    f=shell(6.7,"40 MVA upstream limit: no storage needed",
            "Five-minute averages over the full study period. The PCC limit is evaluated at the no-storage facility reactive demand.")
    a=panel(f,.608,.19,"Background load (MW)","(a) Other demand on the feeder")
    duration(a);a.set_ylim(0,4);a.set_yticks([0,1,2,3,4])
    a.plot(cap.time_h,cap.background_p_mw,color=GREY,lw=1.45)
    b=panel(f,.17,.27,"PCC power (MW)","(b) Available import capacity and AIDC demand",True)
    b.plot(cap.time_h,cap.no_storage_pcc_mw,color=GREY,lw=1.55,label="No storage")
    b.plot(cap.time_h,cap.pcc_upper_mw,color=RED,lw=1.5,ls=DASH,label="PCC import limit")
    duration(b);b.set_ylim(20,40);b.set_yticks([20,25,30,35,40]);legend(b,2)
    x=cap.time_h.iloc[i];lo=cap.no_storage_pcc_mw.iloc[i];hi=cap.pcc_upper_mw.iloc[i]
    b.annotate("",xy=(x,hi),xytext=(x,lo),arrowprops={"arrowstyle":"<->","color":NAVY,"lw":1.1})
    b.text(x+1.25,(lo+hi)/2,f"{gap.min():.2f} MW",ha="left",va="center",color=NAVY,size=10.6,
           bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
    f.text(.074,.030,"All 1,438 intervals satisfy the grid constraints without storage.",fontsize=10.6,color=INK)
    save(f,"40MVA_no_storage")

    ess, es = source(32.5,"ess_only")
    joint, js = source(32.,"joint")
    np.testing.assert_allclose(cap.no_storage_pcc_mw,ess.no_storage_pcc_mw,rtol=0,atol=1e-8)
    np.testing.assert_allclose(cap.no_storage_pcc_mw,joint.no_storage_pcc_mw,rtol=0,atol=1e-8)
    w=ess.loc[ess.time_h.between(62,64.5)];assert len(w)==31
    f=shell(4.4,"32.5 MVA upstream limit: ESS-only operation",
            "Five-minute PCC demand during the peak window, 62.0–64.5 h. Battery rating: 1 MW / 4 MWh.")
    a=panel(f,.23,.47,"PCC power (MW)",xlab=True);demand(a,w,BLUE,"ESS operation")
    mins=5*es["no_storage"]["violation_intervals"]
    f.text(.074,.033,f"Over all 1,438 intervals, the upstream limit was exceeded for {mins} min without storage and 0 min with the ESS.",fontsize=10.6,color=INK)
    save(f,"32_5MVA_ESS_only")

    w=joint.loc[joint.time_h.between(61.5,64.5)];assert len(w)==37
    ep=joint.ess_discharge_mw-joint.ess_charge_mw
    tp=joint.no_storage_pcc_mw-joint.facility_p_mw
    np.testing.assert_allclose(ep+tp,joint.no_storage_pcc_mw-joint.pcc_mw,atol=1e-8,rtol=0)
    f=shell(8.95,"32 MVA upstream limit: joint ESS–TES operation",
            "ESS: 1 MW / 4 MWh. Chilled-water TES: 3 MWth / 10 MWhth. Panels (a) and (b) show the same three-hour window.")
    a=panel(f,.70,.14,"PCC power (MW)","(a) PCC demand during the congestion window")
    demand(a,w,GREEN,"Joint ESS–TES operation")
    b=panel(f,.427,.138,"PCC reduction (MW)","(b) Storage contributions to PCC import reduction")
    b.plot(w.time_h,ep.loc[w.index],color=BLUE,lw=1.65,label="ESS electrical contribution")
    b.plot(w.time_h,tp.loc[w.index],color=ORANGE,lw=1.65,label="TES contribution at PCC")
    b.set_xlim(61.5,64.5);b.set_xticks(np.arange(61.5,64.51,.5))
    b.set_ylim(-.035,1.2);b.set_yticks([0,.4,.8,1.2]);legend(b,2)
    c=panel(f,.135,.138,"SOC (%)","(c) Storage states over the full simulation period",True)
    t=np.r_[0.,joint.time_h.to_numpy()+DT]
    for name,col in (("ess",BLUE),("tes",ORANGE)):
        start=joint[name+"_soc_start"].to_numpy(); end=joint[name+"_soc_end"].to_numpy()
        np.testing.assert_allclose(start[1:],end[:-1],atol=1e-8,rtol=0)
        np.testing.assert_allclose([start[0],end[-1]],[.5,.5],atol=1e-8,rtol=0)
        c.plot(t,100*np.r_[start[0],end],color=col,lw=1.5,label=name.upper()+" SOC",zorder=3)
    c.axhline(50,color="#a8b5be",lw=1.15,ls=(0,(2,3)),label="Initial / terminal SOC = 50%",zorder=2)
    duration(c);c.set_ylim(0,100);c.set_yticks([0,25,50,75,100]);legend(c,3)
    k=int(np.flatnonzero(np.isclose(joint.time_h,63.25))[0])
    f.text(.074,.026,f"At 63.25 h: ESS {ep.loc[k]:.2f} MW + TES {tp.loc[k]:.2f} MW of PCC reduction. TES contribution is avoided electrical demand, not thermal output.",
           fontsize=10.4,color=INK)
    assert min(tp.loc[w.index])>=-.035 and min(ep.loc[w.index])>=-.035
    save(f,"32MVA_joint_ESS_TES")
    metadata={"source_sha256":SOURCES,"n_five_minute_intervals":N,"data_duration_hours":N*DT,
              "policies":{"40":"fixed facility Q with storage inactive","32.5":"ESS-only fixed facility Q",
                          "32":"joint upper-Q cap; replayed at actual scheduled P/Q"},
              "minimum_headroom_40_mw":float(gap.min()),"time_of_minimum_headroom_40_h":float(x),
              "32.5_without_storage_violation_minutes":int(mins),
              "32_without_storage_violation_minutes":5*js["no_storage"]["violation_intervals"],
              "input_series":"verified model results, straight segments connecting 5-minute mean power; SOC at interval boundaries",
              "output_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.suffix in (".png",".svg")}}
    (OUT/"provenance.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
