"""Slide figure from archived verified schedules; no re-optimization or new service."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parents[2] / "outputs/cooling_economic_dispatch_v1"
HEADS = (40, 32.5, 32)
INK, MUTED, RULE = "#173649", "#526975", "#dbe3e6"


def metrics():
    result = []
    for h in HEADS:
        pair = []
        for case in ("energy_reference", "nominal"):
            row = json.loads((OUT / f"head_{h:g}" / case / "summary.json").read_text(encoding="utf8"))
            if not (row["head_mva"] == h and row["case"] == case and row["optimal"]
                    and row["flat_adders_krw_per_kwh"] == 0 and row["grid"]["intervals"] == 1438
                    and row["grid"]["violation_intervals"] == row["grid"]["unresolved_intervals"] == 0
                    and abs(row["total_krw"]-row["energy_bill_krw"]-row["wear_krw"]) < .01):
                raise ValueError(f"Unexpected study case: {h} MVA, {case}")
            pair.append(row)
        ref, econ = pair
        assert ref["applied_wear_krw_per_kwh"] == econ["applied_wear_krw_per_kwh"]
        result.append((ref["total_krw"], econ["total_krw"], ref["total_krw"]-econ["total_krw"],
                       econ["ess_discharge_mwh"], econ["tes_discharge_mwh_th"]))
    return list(zip(*result))


def draw():
    for fam in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
        if any(f.name == fam for f in font_manager.fontManager.ttflist):
            break
    else:
        raise RuntimeError("A Korean font is required for this figure.")
    plt.rcParams.update({"font.family": fam, "font.size": 11.5, "text.color": INK, "axes.unicode_minus": False,
                         "svg.fonttype":"path","figure.facecolor":"white","savefig.facecolor":"white"})
    ref, econ, save, battery, cold = metrics()
    fig = plt.figure(figsize=(12.6, 7.1))
    fig.text(.045,.943,"상위계통 공급한도별 ESS–TES 경제운전 결과",size=23,weight="bold",va="center")
    fig.text(.046,.880,"DSO의 추가 감축 요청·보상 없음   |   약 5일 · 5분 간격 · 1,438개 구간",size=12,color=MUTED)
    def rule(y):
        fig.add_artist(Line2D([.045,.965],[y,y],transform=fig.transFigure,color=RULE,lw=.9))
    rule(.843)
    fig.text(.045,.783,"(a)  기존 운전 대비 절감액",size=15,weight="bold")
    fig.text(.945,.783,"경제운전 비용 (원)",size=11,ha="right",weight="bold")
    fig.text(.752,.783,"기존 운전비 (원)",size=11,ha="right",weight="bold")
    def axes(pos,xmax,ticks,ticklabels,values,color,formatter):
        ax = fig.add_axes(pos)
        y = [2,1,0]
        ax.set_xlim(0,xmax); ax.set_ylim(-.5,2.5)
        ax.set_yticks(y, [f"{h:g} MVA" for h in HEADS])
        ax.set_xticks(ticks,ticklabels)
        ax.tick_params(axis="y",length=0,pad=8,labelsize=11,colors=INK)
        ax.tick_params(axis="x",length=0,pad=6,labelsize=10,colors=MUTED)
        ax.set_axisbelow(True); ax.grid(axis="x",color=RULE,lw=.65)
        for s in ax.spines.values(): s.set_visible(False)
        ax.axvline(0,color="#a3b3bc",lw=.9)
        ax.barh(y,values,height=.37,color=color)
        for yi,v in zip(y,values):
            ax.annotate(formatter(v),(v,yi),xytext=(5,0),textcoords="offset points",va="center",
                        size=11.8,color=INK,weight="bold",annotation_clip=False)
        return ax
    top = [.132,.552,.405,.193]
    axes(top,200_000,[0,50_000,100_000,150_000],["0","5만","10만","15만 원"],
         save,"#117969",lambda x:f"{x:,.0f}원")
    for idx in range(3):
        y=top[1]+top[3]*(2.5-idx)/3
        for x,vals in ((.752,ref),(.945,econ)):
            fig.text(x,y,f"{vals[idx]:,.0f}",size=12.8,ha="right",va="center")
    rule(.474)
    fig.text(.045,.408,"(b)  ESS 누적 방전량",size=15,weight="bold")
    fig.text(.535,.408,"(c)  TES 누적 방냉량",size=15,weight="bold")
    axes([.132,.175,.34,.195],.345,[0,.1,.2,.3],["0","0.1","0.2","0.3 MWh"],
         battery,"#226aa4",lambda x:"0" if abs(x)<1e-9 else f"{x:.3f}")
    axes([.620,.175,.34,.195],49,[0,10,20,30,40],["0","10","20","30","40 MWh$_{\\mathrm{th}}$"],
         cold,"#cb781f",lambda x:f"{x:.2f}")
    rule(.105)
    fig.text(.045,.063,"기존 운전: 구매전력량 최소화   |   경제운전: 시간대별 전력구매비와 ESS 열화비의 합 최소화",size=10.3,color=MUTED)
    fig.text(.045,.024,"절감액은 같은 공급한도에서 두 운전계획의 비용 차이이며, 전력 판매대금이나 서비스 보상금이 아님.",size=10.3,color=MUTED)
    for ext in ("png","svg"):
        fig.savefig(OUT/f"no_flex_service_economic_results_ko.{ext}",dpi=220)
    plt.close(fig)


if __name__=="__main__":
    draw()
