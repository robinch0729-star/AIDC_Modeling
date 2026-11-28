"""Render the verified one-hour flexibility service result, without re-optimizing."""
import argparse
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cooling_flex_service_v1"
INK, MUTED, GRID = "#173b4b", "#4d636c", "#d5e1e5"
ESS, TES, SERVICE, TARGET = "#286aa5", "#d48731", "#0a756a", "#994334"


def read_inputs(root):
    s=json.loads((root/"summary.json").read_text(encoding="utf-8-sig"))
    z=pd.read_csv(root/"schedule_5min.csv")
    a,b=s["event"]["start_index"],s["event"]["end_index_exclusive"]
    if not (len(z)==s["intervals"] and 0<=a<b<=len(z) and np.isclose((b-a)*s["dt_h"],1)):
        raise ValueError("Invalid event interval or chronology")
    flag=z.event_flag.astype(str).str.strip().str.lower().map({"true":True,"false":False,"1":True,"0":False})
    if flag.isna().any() or not np.array_equal(flag.to_numpy(),(np.arange(len(z))>=a)&(np.arange(len(z))<b)):
        raise ValueError("Event flag and index range disagree")
    e=z.iloc[a:b].copy()
    e["delta_pcc"]=e.baseline_pcc_mw-e.service_pcc_mw
    e["delta_ess"]=e.service_ess_net_mw-e.baseline_ess_net_mw
    e["delta_tes"]=e.service_tes_relief_mw-e.baseline_tes_relief_mw
    np.testing.assert_allclose(e.delta_ess+e.delta_tes,e.delta_pcc,atol=1e-6,rtol=0)
    v=s["service"]
    assert v["grid"]["intervals"]==len(z) and v["grid"]["violation_intervals"]==v["grid"]["unresolved_intervals"]==0
    np.testing.assert_allclose(v["min_reduction_mw"],e.delta_pcc.min(),atol=1e-6)
    np.testing.assert_allclose(v["actual_reduction_kwh"],(1000*s["dt_h"])*e.delta_pcc.sum(),atol=0.002,rtol=0)
    np.testing.assert_allclose(v["additional_cost_krw"],v["delta_purchase_krw"]+v["delta_wear_krw"],atol=0.05,rtol=0)
    if not np.isclose(v["additional_cost_krw"]+s["baseline_cost_krw"],v["total_cost_krw"],rtol=0,atol=.05):
        raise ValueError("Unreconciled cost components")
    return s,e


def event_clock(s):
    start=pd.Timestamp(s["event"]["start_kst"])
    end=pd.Timestamp(s["event"]["end_kst"])
    return f"{start:%Y-%m-%d %H:%M} – {end:%m-%d %H:%M} KST"


def chart(s,e,root):
    fam=next((f for f in ("Malgun Gothic","Noto Sans CJK KR","NanumGothic")
              if any(m.name==f for m in font_manager.fontManager.ttflist)),None)
    if fam is None: raise RuntimeError("Korean chart font unavailable")
    plt.rcParams.update({"font.family":fam,"text.color":INK,"axes.labelcolor":INK,"axes.unicode_minus":False,
                         "xtick.color":MUTED,"ytick.color":MUTED,"svg.fonttype":"path","font.size":11})
    n=len(e); edge=np.arange(n+1)*s["dt_h"]*60
    center=(edge[1:]+edge[:-1])/2
    def stairs(ax,series,**kwargs):
        v=np.asarray(series,float)
        return ax.step(edge,np.r_[v,v[-1]],where="post",**kwargs)
    fig,ax=plt.subplots(2,1,sharex=True,figsize=(11,6.6),gridspec_kw={"height_ratios":[1.12,1]})
    fig.subplots_adjust(left=.103,right=.975,bottom=.15,top=.775,hspace=.64)
    qualifier="요청 이행" if s["request_feasible"] else "가능 용량 분석"
    fig.text(.061,.947,f"혼잡 시간대 PCC 추가 감축  |  {qualifier}",size=19,weight="bold")
    fig.text(.061,.89,f"상위계통 공급한도 {s['head_limit_mva']:g} MVA   ·   요금 달력 {event_clock(s)}   ·   목표 {s['studied_mw']:.3g} MW",size=11.3,color=MUTED)
    ax[0].set_title("(a)  보상 없는 기준계획과 서비스 운전의 수전전력",loc="left",pad=12,weight="bold",size=12)
    stairs(ax[0],e.baseline_pcc_mw,color="#536c78",lw=2,label="기준 수전계획")
    stairs(ax[0],e.baseline_pcc_mw-s["studied_mw"],color=TARGET,lw=1.9,ls="--",label="구간별 목표 상한")
    ax[0].plot(center,e.service_pcc_mw,ls="none",marker="o",ms=5.5,mfc="white",mec=SERVICE,mew=1.7,
               label="서비스 운전 (5분 평균)",zorder=4)
    ax[0].set_ylabel("PCC 수전전력 (MW)")
    ax[0].yaxis.set_major_locator(MaxNLocator(nbins=5)); ax[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax[0].margins(y=.16)
    ax[0].legend(loc="upper left",bbox_to_anchor=(0,-.045),ncol=3,frameon=False,fontsize=9,handlelength=2.1,borderpad=0)
    ax[1].set_title("(b)  기준계획보다 수전을 줄인 장치별 기여",loc="left",pad=12,weight="bold",size=12)
    ess=e.delta_ess.to_numpy();tes=e.delta_tes.to_numpy()
    correction=np.where(ess*tes>=0,ess,0)
    ax[1].bar(center,ess,width=3.25,color=ESS,label="ESS 기여")
    ax[1].bar(center,tes,width=3.25,bottom=correction,color=TES,label="TES 기여")
    ax[1].plot(center,e.delta_pcc,ls="none",marker="D",ms=4.8,color=INK,label="순감축량",zorder=5)
    ax[1].axhline(s["studied_mw"],color=TARGET,ls="--",lw=1.25,label="감축 목표",zorder=4)
    ax[1].axhline(0,color="#75828a",lw=.75)
    ax[1].set_ylabel("추가 감축전력 (MW)")
    ax[1].margins(y=.16)
    ymin,ymax=ax[1].get_ylim()
    vals=MaxNLocator(nbins=5).tick_values(ymin,ymax)
    vals=[v for v in vals if ymin<=v<=ymax and abs(v-s["studied_mw"])>.085*(ymax-ymin)]
    ax[1].set_yticks(sorted(vals+[s["studied_mw"]]))
    ax[1].legend(loc="upper left",bbox_to_anchor=(0,-.40),ncol=4,frameon=False,fontsize=9,handlelength=2,borderpad=0)
    ticks=np.arange(0,61,10)
    start=pd.Timestamp(s["event"]["start_kst"])
    ax[1].set_xticks(ticks,[(start+pd.Timedelta(minutes=int(t))).strftime("%H:%M") for t in ticks])
    ax[1].set_xlabel("요금 시각 (한국시간)")
    for a in ax:
        a.set_xlim(0,edge[-1]);a.spines[["right","top"]].set_visible(False);a.spines[["left","bottom"]].set_color("#9baeb6")
        a.grid(axis="y",color=GRID,linewidth=.7);a.set_axisbelow(True);a.tick_params(length=3)
    for fmt in ("png","svg"): fig.savefig(root/f"event_dispatch_ko.{fmt}",dpi=175,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def report(s,e,root):
    v=s["service"];k=v["credited_kwh"];rate=v["break_even_krw_per_kwh"]
    # Do not print an infinite or invented price for zero service.
    rate_txt="산정하지 않음" if rate is None or not k else f"약 {rate:,.4f} 원/kWh"
    integer_offer="" if rate is None or not k else f"정수 원 단위로 적자를 피하는 최저 단가는 {int(np.ceil(rate)):,}원/kWh이다."
    status="이행 가능" if s["request_feasible"] else "이행 불가"
    study=s["studied_mw"];requested=s["requested_mw"]
    block="" if s["request_feasible"] else (f"<p>최초 요청은 이행할 수 없어, 도달 가능한 감축량 "
        f"{study:.6f} MW 수준의 운전을 별도로 평가했다. 아래의 비용·단가는 최초 요청의 가격이 아니다. "
        '<a href="summary.json">최대 용량 계산의 상세 상태와 상·하한 확인</a>.</p>')
    rows=[("기준 운전비",f'{s["baseline_cost_krw"]:,.2f} 원', "DSO 요청 없이 계통 제약을 지키는 기존 최적계획"),
          ("서비스 이행 운전비",f'{v["total_cost_krw"]:,.2f} 원', "동일 요금·계통·설비에서 요청을 추가한 운전계획"),
          ("전력구매비 차이",f'{v["delta_purchase_krw"]:+,.2f} 원',"서비스 운전 − 기준계획"),
          ("ESS 열화비 차이",f'{v["delta_wear_krw"]:+,.2f} 원',"두 계획에 같은 방전 열화 단가 적용"),
          ("추가 운전비",f'{v["additional_cost_krw"]:+,.2f} 원',"전력구매비 차이 + ESS 열화비 차이"),
          ("정산 인정량",f'{k:,.2f} kWh',"요청·인정 한도 내 감축량. 목표를 넘긴 감축은 추가 보상하지 않음"),
          ("손익분기 보상단가",rate_txt,"추가 운전비 ÷ 인정 감축량. 실제 계약의 보상단가는 아님")]
    table="".join("<tr><th>"+escape(a)+"</th><td>"+escape(b)+"</td><td>"+escape(c)+"</td></tr>" for a,b,c in rows)
    check="최적" if v["optimal"] else "실행가능 (최적성 보장 안 됨)"
    ess_kwh=1000*s["dt_h"]*e.delta_ess.sum();tes_kwh=1000*s["dt_h"]*e.delta_tes.sum()
    accounting=v.get("period_accounting",{})
    periods=[(lab,accounting[tag]) for tag,lab in (("before","요청 시간 전"),("during","요청 이행 중"),("after","요청 시간 후")) if tag in accounting]
    period_table="".join(f'<tr><th>{lab}</th><td>{p["import_change_kwh"]:+,.2f} kWh</td><td>{p["delta_purchase_krw"]+p["delta_wear_krw"]:+,.2f} 원</td></tr>' for lab,p in periods)
    if period_table:
        period_table='<h2>시간대별 비용 변화</h2><p>양수는 기준계획 대비 증가, 음수는 감소이다. 요청 이행 시간만 평가하면 사전 충전과 사후 복구 비용을 놓칠 수 있다.</p><section><table><thead><tr><th>구간</th><th>수전량 차이</th><th>운전비 차이</th></tr></thead>'+period_table+'</table></section>'
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>32 MVA · 추가 감축 서비스 검증</title><style>
body{{font:16px/1.65 system-ui,'Malgun Gothic',sans-serif;color:#203c49;max-width:1010px;padding:12px 24px 48px;margin:auto}}
.overline{{color:#376d73;letter-spacing:.04em;font-size:.9rem}} h1,h2{{line-height:1.3}}h1{{font-size:1.9rem}}h2{{font-size:1.2rem;margin:1.8em 0 .5em}}
img{{width:100%;height:auto}}a{{color:#145d77}}section{{overflow-x:auto}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:.5em .6em;border-bottom:1px solid #dce6e8}}td:nth-child(2){{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
td:last-child{{color:#4b616a}}.lead{{font-size:1.13rem}}.sep{{color:#819096}}p{{margin:.5em 0}}</style>
<p class="overline">ESS–TES 협조운영 연구 / 유연성 서비스 시험 01</p>
<h1>{s['head_limit_mva']:g} MVA 공급한도에서 한 시간 동안 추가로 감축할 수 있는가?</h1>
<p class="lead"><b>{requested:g} MW × 1시간 요청: {status}.</b> 평가한 계획의 5분 구간별 최소 감축은
{v['min_reduction_mw']:.4f} MW이며, 인정량은 {k:,.2f} kWh이다.</p>{block}
<h2>기준계획과 감축 요청</h2>
<p>저장장치 미사용 부하가 아니라 <strong>32 MVA의 기존 무보상 경제운전</strong>을 기준으로 고정했다.
기준계획을 교류 조류계산으로 재현한 후, 연속 1시간 구간 {s['event']['windows_examined']:,}개 중 상위계통의
평균 공급여유(32 MVA − 상위계통 피상전력)가 가장 작은 <strong>{escape(event_clock(s))}</strong>를 선택했다.
이는 2024년 부하 기록에 2026년 요일과 시간대를 대응시킨 연구용 요금 달력상의 시각이다.</p>
<p>선정 구간의 기준 평균 공급여유: {s['event']['mean_headroom_mva']:.4f} MVA.
감축 목표는 상위계통의 MVA가 아니라 AIDC 접속점(PCC)의 구매전력 MW로 정한다.
각 5분 구간의 감축량은 같은 구간의 기준 수전전력과 서비스 운전 수전전력의 차이다.</p>
<img src="event_dispatch_ko.svg" alt="12개 감축 구간의 기준 및 이행 수전전력, 기준계획 대비 ESS·TES의 순기여">
<p>서비스 시간의 실제 누적 감축은 {v['actual_reduction_kwh']:,.2f} kWh이다.
기준 대비 ESS의 순기여는 {ess_kwh:,.2f} kWh, TES의 순기여는 {tes_kwh:,.2f} kWh이다.
두 값 모두 <b>PCC 전기 단위</b>이며, 충전을 줄여 생기는 기여도 포함한다. 동일 요금 구간 내 구체적인 장치 운전계획은 유일하지 않을 수 있다.</p>
<h2>약 5일간의 추가 비용과 손익분기 단가</h2><section><table>{table}</table></section>
<p>{integer_offer} 공급여유가 충분한 구간에서의 사전 충전과 사후 복구를 포함한 <b>전체 기간의</b> 비용 차이다.
전력량요금과 ESS 열화비만 반영했으며 수익을 사전에 입력하지 않았다. 실제 시장의 고객기준부하, 기본요금·세금, 불이행 페널티 및 판매수익은 다루지 않는다.</p>
{period_table}
<h2>검증 범위</h2>
<p>MILP 결과: {check}. 독립 AC 검증: {v['grid']['violation_intervals']}건 위반 / {v['grid']['intervals']:,}개 5분 구간,
미수렴 {v['grid']['unresolved_intervals']}건. 감축 시간대 평균 상위계통 피상전력은
{v['baseline_event_mean_upstream_mva']:.3f} → {v['event_mean_upstream_mva']:.3f} MVA이다.
저장률은 ESS {v['initial_ess_soc']:.0%} → {v['terminal_ess_soc']:.0%},
TES {v['initial_tes_soc']:.0%} → {v['terminal_tes_soc']:.0%}로 복구한다.</p>
<p>이 결과는 특정 부하·공급한도·요금·요청 시간과 고정된 기준계획에 대한 완전예측 모의실험이다.
다른 시간대, 다른 감축량 또는 실제 시장 전반의 보상단가를 의미하지 않는다.</p>
<p><a href="event_dispatch_ko.png">고해상도 그림</a> · <a href="event_dispatch_ko.svg">벡터 그림</a> ·
<a href="event_12_bins.csv">감축 요청 12개 구간</a> · <a href="schedule_5min.csv">전체 5분 운전 원자료</a> · <a href="summary.json">검증 요약</a></p></html>"""
    (root/"report_ko.html").write_text(page,encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=OUT)
    root=p.parse_args().root
    s,e=read_inputs(root)
    chart(s,e,root);report(s,e,root)
    print(root/"report_ko.html")


if __name__=="__main__":main()
