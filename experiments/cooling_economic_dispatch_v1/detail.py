"""Supplement: common-cost comparison with/without volumetric riders and the 32 MVA timeline."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read

OUT=ROOT/"outputs/cooling_economic_dispatch_v1"
def main():
    data=[]
    for head in (40,32.5,32):
        for adder in (False,True):
            folder=(OUT/"with_per_kwh_adders" if adder else OUT)/f"head_{head:g}"
            econ=read(folder/"nominal/summary.json")
            ref=read(folder/"energy_reference/summary.json")
            assert all(r["optimal"] and r["grid"]["intervals"]==1438 and not r["grid"]["unresolved_intervals"] and not r["grid"]["violation_intervals"] for r in (econ,ref))
            assert econ["flat_adders_krw_per_kwh"]==ref["flat_adders_krw_per_kwh"]==(14 if adder else 0)
            data.append(dict(head_mva=head,per_kwh_adders=14 if adder else 0,reference_krw=ref["total_krw"],
                  economic_krw=econ["total_krw"],saving_krw=ref["total_krw"]-econ["total_krw"],
                  ess_discharge_mwh=econ["ess_discharge_mwh"],tes_discharge_mwh_th=econ["tes_discharge_mwh_th"],
                  grid_violations=econ["grid"]["violation_intervals"],intervals=econ["grid"]["intervals"]))
    pd.DataFrame(data).to_csv(OUT/"variable_charge_check.csv",index=False,encoding="utf-8-sig")
    z=pd.read_csv(OUT/"head_32/nominal/schedule_and_ac_5min.csv")
    t=z.time_h.to_numpy()
    lines=[("#344a5d","No storage"),("#147e72","Economic dispatch"),("#be542b","PCC import limit")]
    fig,ax=plt.subplots(3,1,sharex=True,figsize=(11.5,6.8),gridspec_kw={"height_ratios":[2,1,1.45]})
    fig.subplots_adjust(left=.10,right=.98,top=.84,bottom=.10,hspace=.40)
    fig.text(.10,.95,"Joint economic dispatch under the 32 MVA upstream limit",fontsize=18,weight="bold",color="#173d4c")
    fig.text(.10,.905,"May time-of-use energy charges + battery cycling cost | 5-minute decisions | full horizon",fontsize=10,color="#48606b")
    for col,(c,label),ls in zip(("no_storage_pcc_mw","pcc_reconstructed_mw","pcc_upper_mw"),lines,("-","-","--")):
        ax[0].plot(t,z[col],color=c,label=label,linestyle=ls,linewidth=1.1)
    ax[0].set_ylabel("PCC import (MW)")
    ax[0].legend(ncol=3,loc="lower right",fontsize=8,framealpha=.94)
    ax[1].step(t,z.price_krw_per_kwh,where="post",color="#755091",lw=1.5)
    ax[1].set_ylabel("Energy charge\n(KRW/kWh)")
    ax[1].set_yticks([86.4,108.5,132.2])
    for soc,color,label in (("ess_soc","steelblue","Battery"),("tes_soc","#df802b","Thermal storage")):
        s=np.r_[z[soc+"_start"],z[soc+"_end"].iloc[-1]]
        ax[2].plot(np.r_[t,t[-1]+1/12],100*s,color=color,label=label,lw=1.45)
    ax[2].set_ylabel("State of charge (%)"); ax[2].set_ylim(0,105);ax[2].legend(ncol=2,loc="upper left",fontsize=8,framealpha=.92)
    ax[2].set_xlabel("Elapsed time (h)")
    for a in ax:
        a.set_xlim(0,120);a.set_xticks([0,24,48,72,96,120]);a.spines[["right","top"]].set_visible(False)
        a.grid(color="#dbe3e6",linewidth=.6);a.set_axisbelow(True)
    fig.savefig(OUT/"head_32_economic_timeline.png",dpi=160,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":main()
