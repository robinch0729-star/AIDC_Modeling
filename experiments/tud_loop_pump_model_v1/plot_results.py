"""Figures for the exploratory TUD cooling-loop pump comparison."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "tud_loop_pump_model_v1"
MODELS = ["constant", "total_it", "assigned_it", "assigned_it_temperature"]
LABEL = {"constant":"일정값", "total_it":"전체 IT 부하", "assigned_it":"담당 IT 부하",
         "assigned_it_temperature":"담당 IT+회로온도"}
COLOR = {"constant":"#9AA8B1", "total_it":"#2B6BA6", "assigned_it":"#27867D",
         "assigned_it_temperature":"#D0803D"}
GROUPS = ["dlr", "capella", "alpha_barnard", "total"]
GROUP_LABEL = {"dlr":"DLR: KKR01+04 펌프", "capella":"Capella: KKR02 펌프",
               "alpha_barnard":"Alpha+Barnard: KKR03 펌프", "total":"IT 냉각회로 펌프 합계"}
NAVY, MUTED, GRID = "#183C4B", "#617886", "#E3E9EE"


def configure():
    for name in ("malgun.ttf", "malgunbd.ttf"):
        font_manager.fontManager.addfont(str(Path("C:/Windows/Fonts")/name))
    plt.rcParams.update({"font.family":"Malgun Gothic", "axes.unicode_minus":False,
        "font.size":10.5, "text.color":NAVY, "axes.labelcolor":MUTED,
        "xtick.color":MUTED, "ytick.color":MUTED, "savefig.facecolor":"white", "svg.fonttype":"path"})


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#A1B0BA")
        ax.spines[side].set_linewidth(.8)
    ax.tick_params(length=3, width=.6)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT/f"{name}.{ext}", dpi=180)
    plt.close(fig)


def comparison(score):
    fig, ax = plt.subplots(figsize=(14.8,7.2), gridspec_kw={"left":.09,"right":.97,"bottom":.27,"top":.72})
    fig.text(.075,.94,"회로별 IT·온도를 반영해도 개선 효과는 기간마다 다름",fontsize=20,weight="bold")
    fig.text(.075,.885,"IT 냉각회로 펌프 8채널 합계  |  시간 순서를 지킨 3개 구간 비교",fontsize=11.5,color=MUTED)
    x=np.arange(3); width=.18
    for i,model in enumerate(MODELS):
        values=[score.loc[(score.fold==fold)&(score.group=="total")&(score.model==model),"mae_kw"].iloc[0]
                for fold in ("early","middle","late")]
        bars=ax.bar(x+(i-1.5)*width,values,width,color=COLOR[model],label=LABEL[model])
        for b,v in zip(bars,values):
            ax.text(b.get_x()+b.get_width()/2,v+.013,f"{v:.3f}",ha="center",fontsize=11)
    ax.set_ylim(0,.82)
    ax.set_xticks(x,["3/13–18\n수식 추정: 3/1–12","3/19–24\n수식 추정: 3/1–18","3/25–31\n수식 추정: 3/1–24"])
    ax.set_ylabel("합계 전력의 평균 절대오차 MAE (kW)")
    style(ax)
    ax.legend(loc="lower left",bbox_to_anchor=(-.01,1.035),ncol=4,frameon=False,fontsize=11)
    fig.text(.075,.16,"주의: 마지막 구간의 담당 IT 모델은 합계 오차가 줄었지만, 회로별 오차 합은 커짐.",fontsize=11.5,weight="bold")
    fig.text(.075,.105,"서로 반대 방향의 오차가 상쇄되므로 합계 성능만으로 회로 모델의 개선을 판단할 수 없음.",fontsize=11,color=MUTED)
    fig.text(.075,.045,"기존에 확인한 3월 자료를 재분석한 탐색 결과. 미래 예측 검증·새로운 미사용 구간 검증·AIDC 적용 결과가 아님.",fontsize=10.5,color=MUTED)
    save(fig,"loop_model_comparison")


def profiles(predictions,score):
    fig,axes=plt.subplots(4,1,figsize=(15,12),sharex=True,
                         gridspec_kw={"left":.09,"right":.97,"bottom":.13,"top":.81,"hspace":.46})
    fig.text(.075,.95,"회로별 전력 비교: 합계에 가려진 오차 확인",fontsize=21,weight="bold")
    fig.text(.075,.91,"2025년 3월 25–31일  |  앞선 24일로 수식 추정  |  원래의 시간 단위 기록 유지",fontsize=11.5,color=MUTED)
    late=predictions.loc[predictions.fold=="late"].copy()
    for ax,group in zip(axes,GROUPS):
        actual=late.loc[(late.group==group)&(late.model=="total_it")].sort_values("time")
        ax.plot(actual.time,actual.observed_kw,color=NAVY,lw=1.6,label="실측")
        for model in MODELS[1:]:
            p=late.loc[(late.group==group)&(late.model==model)].sort_values("time")
            ax.plot(p.time,p.predicted_kw,color=COLOR[model],lw=1.25,label=LABEL[model])
        ax.set_title(GROUP_LABEL[group],loc="left",pad=11,fontsize=12,weight="bold")
        vals=[score.loc[(score.fold=="late")&(score.group==group)&(score.model==m),"mae_kw"].iloc[0] for m in MODELS[1:]]
        ax.text(1,1.035,"MAE: "+" / ".join(f"{v:.3f}" for v in vals)+" kW",transform=ax.transAxes,ha="right",fontsize=10,color=MUTED)
        if group=="alpha_barnard":
            mask=actual.time.isin(late.loc[(late.group==group)&(late.model=="assigned_it")&late.outside_training_range,"time"])
            ax.fill_between(actual.time,0,1,where=mask,transform=ax.get_xaxis_transform(),color="#EBCB99",alpha=.20,zorder=0)
        ax.set_ylabel("전력 (kW)")
        style(ax)
        ax.grid(axis="x",color="#F0F3F5",lw=.6)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax.tick_params(labelbottom=True)
    axes[0].set_xlim(pd.Timestamp("2025-03-25"),pd.Timestamp("2025-04-01"))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.075,.88),ncol=4,frameon=False,fontsize=11.2)
    axes[-1].set_xlabel("기록 시간 (엑셀 시간 기준)",labelpad=10)
    fig.text(.075,.065,"음영: Alpha+Barnard 담당 IT 부하가 수식 추정 범위보다 낮은 141/168개 기록. 해당 회로의 과소추정이 크게 남음.",fontsize=10.6,color=MUTED)
    fig.text(.075,.028,"온도는 같은 시점의 실측 설명변수. 온도 조절의 인과효과나 미래에 알려진 입력으로 해석하지 않음. 기존 AIDC 모델은 유지.",fontsize=10.6,color=MUTED)
    save(fig,"loop_profiles_late")


def main():
    configure()
    score=pd.read_csv(OUT/"metrics.csv")
    pred=pd.read_csv(OUT/"predictions.csv",parse_dates=["time"])
    comparison(score)
    profiles(pred,score)
    print(OUT/"loop_model_comparison.png")
    print(OUT/"loop_profiles_late.png")


if __name__=="__main__":
    main()
