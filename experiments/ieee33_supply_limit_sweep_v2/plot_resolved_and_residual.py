"""Attribute baseline supply violations to ESS relief, additional TES, and residual.

This is an ESS-first decomposition of optimistic rated-power diagnostics, not
an economic allocation or SOC-feasible dispatch. Apparent-power quantities are
at the upstream supply point (MVA), not AIDC PCC active power (MW).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/ieee33_supply_limit_sweep_v2"


def decompose(s0, se, sj, head, dt_h=1/12, tolerance=1e-7):
    """Disjoint interval classes and clipped, same-time exceedance reductions."""
    s0, se, sj = [np.asarray(x, dtype=float) for x in (s0, se, sj)]
    if not (s0.shape == se.shape == sj.shape) or s0.ndim != 1 or not len(s0):
        raise ValueError("Matching nonempty one-dimensional traces required")
    if not all(np.isfinite(x).all() for x in (s0,se,sj)):
        raise ValueError("Nonfinite apparent power")
    if not (np.isfinite(head) and head>0 and np.isfinite(dt_h) and dt_h>0):
        raise ValueError("Invalid supply limit or interval duration")
    if np.any(se>s0+tolerance) or np.any(sj>se+tolerance):
        raise ValueError("ESS-first attribution requires nested improvement")
    b0, be, bj = [x>head+tolerance for x in (s0,se,sj)]
    cleared_ess = b0 & ~be
    cleared_tes = b0 & be & ~bj
    unresolved = b0 & bj
    assert np.array_equal(cleared_ess.astype(int)+cleared_tes.astype(int)+unresolved.astype(int), b0.astype(int))
    peak = int(np.argmax(s0))
    e0, ee, ej = [float(max(x[peak]-head,0)) for x in (s0,se,sj)]
    parts = [max(0,e0-ee),max(0,ee-ej),ej]
    assert np.isclose(sum(parts),e0,atol=1e-9,rtol=0)
    return dict(head_mva=float(head),peak_interval=peak,
                baseline_violation_intervals=int(b0.sum()),
                duration_h=dict(ess_cleared=float(cleared_ess.sum()*dt_h),
                                additional_tes_cleared=float(cleared_tes.sum()*dt_h),
                                unresolved=float(unresolved.sum()*dt_h),
                                baseline_total=float(b0.sum()*dt_h)),
                peak_exceedance_mva=dict(ess_relief=parts[0],additional_tes_relief=parts[1],
                                         unresolved=parts[2],baseline_total=e0))


def main(comparison="coarse"):
    if comparison == "coarse":
        heads = [35,32.5,30,27.5,25]
        title = "Coarse comparison: 2.5 MVA steps"
    elif comparison == "fine":
        heads = [30,29,28,27,26,25]
        title = "Fine comparison: 1 MVA steps"
    elif comparison == "boundary":
        heads = [30,29.5,29,28.5,28]
        title = "Fine comparison: 0.5 MVA steps"
    else:
        raise ValueError(f"Unknown comparison: {comparison}")
    stem = f"{comparison}_resolved_vs_residual"
    filenames=("results.json","verification.json","no_storage_ac.json","ess_max_ac.json","joint_max_ac.json")
    raw={name:(OUT/name).read_bytes() for name in filenames}
    results=json.loads(raw["results.json"])
    assert results["verified"] and json.loads(raw["verification.json"])["passed"]
    rows=[json.loads(raw[name]) for name in filenames[2:]]
    assert all(len(r)==1438 for r in rows)
    assert all(r["converged"] and not r.get("failure") and not r["under_voltage_buses"]
               and not r["over_voltage_buses"] and not r["overloaded_branches"]
               for trace in rows for r in trace)
    time=np.array([r["time_h"] for r in rows[0]])
    for trace in rows[1:]:
        np.testing.assert_allclose(time,[r["time_h"] for r in trace],atol=1e-10,rtol=0)
    s0,se,sj=[np.array([r["head_s_mva"] for r in trace]) for trace in rows]
    peak=int(s0.argmax())
    cases=[decompose(s0,se,sj,h) for h in heads]
    newly_aggregated_limits = []
    for case,h in zip(cases,heads):
        existing_case = results["cases"].get(f"{h:g}")
        if existing_case is None:
            # The supply limit is a constraint checked after fixed-input AC
            # power flow; changing it does not alter these rated-max traces.
            screen = {mode: {"violation_h": sum(
                r["head_s_mva"] > h+1e-7 for r in trace)/12}
                for mode,trace in zip(("no_storage","ess_max","joint_max"),rows)}
            newly_aggregated_limits.append(h)
        else:
            screen=existing_case["screen"]
        assert np.isclose(case["duration_h"]["baseline_total"],screen["no_storage"]["violation_h"])
        assert np.isclose(case["duration_h"]["unresolved"],screen["joint_max"]["violation_h"])
        assert np.isclose(case["duration_h"]["ess_cleared"],
                          screen["no_storage"]["violation_h"]-screen["ess_max"]["violation_h"])
        assert np.isclose(case["duration_h"]["additional_tes_cleared"],
                          screen["ess_max"]["violation_h"]-screen["joint_max"]["violation_h"])
    idx30 = heads.index(30)
    assert cases[idx30]["duration_h"]["unresolved"]==0
    assert cases[idx30]["duration_h"]["additional_tes_cleared"]==0
    assert cases[idx30]["peak_exceedance_mva"]["additional_tes_relief"]==0
    assert results["cases"]["30"]["evidence"]["ess_only"]["status"]=="verified_schedule"
    if comparison == "boundary":
        assert results["cases"]["29.5"]["evidence"]["joint"]["status"]=="verified_schedule"
        assert cases[1]["duration_h"]["unresolved"]==0
        assert cases[1]["duration_h"]["additional_tes_cleared"]>0

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
        "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none",
        "pdf.fonttype":42,"savefig.facecolor":"white"})
    blue,orange,gray="#2563a6","#df872f","#8d99a3"
    colors=(blue,orange,gray)
    labels=("Resolved by ESS first*","Additional relief from TES*","Unresolved after ESS–TES")
    fig,axes=plt.subplots(2,1,figsize=(12.4,7.5),sharex=True)
    fig.subplots_adjust(left=.085,right=.98,top=.80,bottom=.15,hspace=.32)
    fig.suptitle(title,x=.085,y=.975,ha="left",
                 fontsize=17,fontweight="bold",color="#193c4d")
    fig.text(.085,.928,"Unchanged AIDC, background load and storage ratings | 1,438 five-minute intervals",
             fontsize=11,color="#52646e")
    x=np.arange(len(heads));width=.53
    parts=[np.array([[c["duration_h"][k] for c in cases] for k in
                     ("ess_cleared","additional_tes_cleared","unresolved")]),
           np.array([[c["peak_exceedance_mva"][k] for c in cases] for k in
                     ("ess_relief","additional_tes_relief","unresolved")])]
    for ax,values in zip(axes,parts):
        total=values.sum(axis=0)
        ymax=max(total.max()*1.17,1.)
        bottom=np.zeros(len(heads))
        last_outside_y = np.full(len(heads), -np.inf)
        for j,(v,color,label) in enumerate(zip(values,colors,labels)):
            ax.bar(x,v,width,bottom=bottom,color=color,label=label,zorder=3)
            for k,height in enumerate(v):
                if height<=1e-8:continue
                if height < (.085 if comparison == "boundary" else .065)*ymax:
                    if comparison != "coarse" and np.count_nonzero(values[:,k]>1e-8)>1:
                        anchor_y = bottom[k]+height/2
                        label_y = max(anchor_y, last_outside_y[k]+.075*ymax)
                        ax.annotate(f"{height:.2f}",xy=(x[k]+width/2,anchor_y),
                                    xytext=(x[k]+width/2+.10,label_y),
                                    ha="left",va="center",fontsize=10,fontweight="bold",color=color,
                                    arrowprops=dict(arrowstyle="-",color=color,lw=.8,
                                                    shrinkA=2,shrinkB=2))
                        last_outside_y[k] = label_y
                    else:
                        ax.text(x[k],bottom[k]+height+.022*ymax,f"{height:.2f}",
                                ha="center",va="bottom",fontsize=11,fontweight="bold",color=color)
                else:
                    ax.text(x[k],bottom[k]+height/2,f"{height:.2f}",ha="center",va="center",
                            fontsize=11,fontweight="bold",color="white" if j==0 else "#193c4d")
            bottom+=v
        for k,v in enumerate(total):
            if v<=1e-8:
                ax.text(x[k],.016*ymax,"0",ha="center",va="bottom",fontsize=11,color="#52646e")
            elif np.count_nonzero(values[:,k]>1e-8)>1:
                ax.text(x[k],v+.025*ymax,f"Total {v:.2f}",ha="center",va="bottom",
                        fontsize=10,color="#52646e")
        ax.set_ylim(0,ymax);ax.grid(axis="y",color="#e4e9ec",lw=.7)
        ax.set_axisbelow(True);ax.spines[["left","bottom"]].set_color("#a1adb5")
        ax.set_xlim(-.6,len(heads)-.4)
    axes[0].set_ylabel("Baseline violation duration (h)")
    axes[0].set_title("(a) Baseline violation hours: resolved vs. unresolved",loc="left",fontsize=12,pad=10)
    axes[1].set_ylabel("Exceedance breakdown (MVA)")
    axes[1].set_title(f"(b) Peak-time exceedance breakdown (t = {time[peak]:.2f} h)",
                      loc="left",fontsize=12,pad=10)
    axes[1].set_xticks(x,[f"{h:g}" for h in heads])
    axes[1].set_xlabel("Assumed upstream supply limit (MVA)")
    if comparison == "boundary":
        axes[0].text(idx30,6.8,"ESS sufficient",ha="center",fontsize=10,color=blue)
        axes[0].text(heads.index(29.5),11.3,"ESS + TES sufficient",ha="center",fontsize=10,color="#193c4d")
    else:
        axes[0].text(idx30,12,"ESS sufficient",ha="center",fontsize=10,color=blue)
    handles,legend_labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc="upper left",bbox_to_anchor=(.08,.897),
               ncol=3,frameon=False,fontsize=10)
    fig.text(.085,.062,
             "*ESS-first attribution: time bins are assigned to the first sufficient strategy, not to device operating hours.",
             fontsize=9,color="#52646e")
    fig.text(.085,.038,
             "Rated-max diagnostic ignores SOC/recharge. Power segments use one common instant; this is not an optimized dispatch split.",
             fontsize=9,color="#52646e")
    fig.text(.085,.014,
             ("SOC-feasible schedules independently verified at 30 MVA (ESS) and 29.5 MVA (ESS–TES). Gray indicates residual violation."
              if comparison == "boundary" else
              "At 30 MVA, a separate SOC-feasible ESS-only schedule has also been verified. Gray indicates remaining supply-limit violation."),
             fontsize=9,color="#52646e")
    for ext in ("png","svg","pdf"):
        fig.savefig(OUT/f"{stem}.{ext}",dpi=250)
    plt.close(fig)
    assert all((OUT/name).read_bytes()==data for name,data in raw.items())
    evidence=dict(comparison=comparison,source_sha256={n:hashlib.sha256(v).hexdigest() for n,v in raw.items()},
        cases=cases,peak_interval=peak,peak_time_h=float(time[peak]),
        newly_aggregated_limits_mva=newly_aggregated_limits,
        aggregation_method="Apply each supply threshold to the existing fixed-input AC traces; no model or dispatch change.",
        unit="upstream apparent power MVA, not PCC MW",
        duration_definition="Mutually exclusive baseline-violation bins: cleared by ESS; cleared only after adding TES; still unresolved.",
        power_definition="At the same baseline peak time, decompose max(S0-H,0) into ESS relief, additional TES relief, and max(Sjoint-H,0).",
        attribution="ESS-first visualization convention, not a unique causal or optimal dispatch allocation",
        source_files_unchanged=True)
    (OUT/f"{stem}_data.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(cases,indent=2))
    print(OUT/f"{stem}.png")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", choices=("coarse", "fine", "boundary"), default="coarse")
    main(parser.parse_args().comparison)
