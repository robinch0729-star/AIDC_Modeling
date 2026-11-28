"""Plot the TOU split and net savings for the 21 KRW/AC-discharge-kWh cases."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "outputs" / Path(__file__).resolve().parent.name
HEADS = (40., 32.5, 32.)
NAVY, TEAL, BLUE, RUST = "#173C50", "#087A72", "#2467AB", "#A24A22"


def main():
    plt.rcParams.update({"font.family":"Malgun Gothic", "svg.fonttype":"path",
                         "text.color":NAVY, "axes.labelcolor":NAVY, "xtick.color":NAVY, "ytick.color":NAVY})
    shifts, savings = [], []
    for h in HEADS:
        base = OUT / f"head_{h:g}"
        ref, opt = [json.loads((base / c / "summary.json").read_text(encoding="utf-8-sig"))
                    for c in ("energy_reference","nominal")]
        assert all(s["optimal"] and s["applied_wear_krw_per_kwh"]==21 and
                   s["grid"]["violation_intervals"]==s["grid"]["unresolved_intervals"]==0 for s in (ref,opt))
        df = pd.read_csv(base / "nominal/schedule_and_ac_5min.csv")
        g = df.groupby("tou_period")[["ess_charge_mw", "ess_discharge_mw"]].sum()/12
        assert abs(g.loc[["mid_peak","peak"],"ess_charge_mw"].sum())<1e-6 and abs(g.loc["off_peak","ess_discharge_mw"])<1e-6
        shifts.append([g.loc["off_peak","ess_charge_mw"],g.loc["mid_peak","ess_discharge_mw"],g.loc["peak","ess_discharge_mw"]])
        purchase = (ref["energy_bill_krw"]-opt["energy_bill_krw"])/1000
        wear = (opt["wear_krw"]-ref["wear_krw"])/1000
        saving = (ref["total_krw"]-opt["total_krw"])/1000
        assert np.isclose(purchase-wear,saving)
        savings.append((purchase,wear,saving))

    fig = plt.figure(figsize=(13.4,5.2),facecolor="white")
    fig.text(.055,.91,"ESS 열화비 21원/kWh 적용 시 5일간의 운전과 절감액",fontsize=22,fontweight="bold")
    fig.text(.055,.825,"1,438개 5분 구간  |  ESS 1 MW / 4 MWh  |  ESS·TES 공동 경제운전  |  유연성 보상 제외",fontsize=12)
    fig.text(.055,.705,"(a) 요금 시간대별 ESS 충·방전 에너지",fontsize=15,fontweight="bold")
    fig.text(.545,.705,"(b) 전력구매비 감소분 중 실제로 남은 절감액",fontsize=15,fontweight="bold")
    ax=fig.add_axes([.055,.21,.43,.40]); ax.set_xlim(-.98,3); ax.set_ylim(2.7,-.65); ax.axis("off")
    for j,c in enumerate(("경부하 충전","중간부하 방전","최대부하 방전")):
        ax.text(j+.47,-.47,c,ha="center",fontsize=11,color=TEAL if j==0 else BLUE)
    for i,(h,vs) in enumerate(zip(HEADS,shifts)):
        ax.text(-.06,i+.19,f"{h:g} MVA",ha="right",va="center",fontsize=12,fontweight="bold")
        for j,v in enumerate(vs):
            color=("#D4EBE6" if j==0 else ("#DDEAF8" if j==2 else "#F2F5F8"))
            ax.add_patch(Rectangle((j+.015,i-.17),.91,.72,fc=color,ec="none"))
            ax.text(j+.47,i+.19,f"{v:.2f}",ha="center",va="center",fontsize=14,fontweight="bold")
    fig.text(.11,.172,"단위: AC 측 MWh, 기간 누계. 그 외 시간대의 충·방전은 0.",fontsize=10,color="#526773")
    ax=fig.add_axes([.605,.23,.35,.375]); ax.set_xlim(0,430); ax.set_ylim(2.6,-.65)
    for i,(purchase,wear,saving) in enumerate(savings):
        ax.barh(i,saving,.54,color=TEAL)
        ax.barh(i,wear,.54,left=saving,color="#E9B394")
        ax.text(saving/2,i,f"{saving:.1f}",color="white",ha="center",va="center",fontsize=12,fontweight="bold")
        ax.text(saving+wear/2,i,f"{wear:.1f}",color="#4E321F",ha="center",va="center",fontsize=11)
        ax.text(purchase+5,i,f"{purchase:.1f}",va="center",fontsize=10,color=NAVY)
    ax.set_xticks([0,100,200,300,400]); ax.set_yticks(range(3),[f"{h:g} MVA" for h in HEADS])
    ax.set_axisbelow(True); ax.grid(axis="x",linewidth=.6,color="#DDE5E9")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0,pad=3)
    ax.set_xlabel("기간 누계 (천 원)",fontsize=10)
    fig.text(.608,.641,"■ 순절감액",color=TEAL,fontsize=10,fontweight="bold")
    fig.text(.705,.641,"■ 추가 ESS 열화비",color=RUST,fontsize=10,fontweight="bold")
    fig.text(.055,.065,"비교 기준: 같은 공급한도에서 수전 에너지를 최소화한 운전계획을 같은 요금·열화단가로 정산. 막대 전체 = 전력구매비 감소분.",fontsize=10,color="#526773")
    for ext in ("png","svg"):
        dest=OUT/f"dispatch_and_savings.{ext}"
        fig.savefig(dest,dpi=180,facecolor="white")
        print(dest)
    plt.close(fig)


if __name__=="__main__":
    main()
