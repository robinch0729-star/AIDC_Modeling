"""Reader-facing report for the frozen cooling-input sensitivity outputs.

Plots are scientific renderings of computed results, not generative images.
The computation manifest remains unchanged; presentation hashes are separate.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cooling_operating_sensitivity_v1"
BLUE, TEAL, GRAY, ORANGE, INK = "#2866A4", "#008884", "#8C9BA5", "#DC842A", "#173F4E"
COLORS = [BLUE, "#6F91B5", ORANGE, TEAL, "#7966A4"]
LABELS = ["Reference", "CHW deltaT\n8.89 K", "CW deltaT\n8.33 K", "Both water\ndeltaT changes", "COP 5.55"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(fig, name):
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9BACB7", "axes.labelcolor": "#263F4C",
        "xtick.color": "#607785", "ytick.color": "#607785",
        "grid.color": "#E0E8EE", "axes.titlepad": 12, "svg.fonttype": "none"})


def comparison_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))
    fig.subplots_adjust(left=.08, right=.98, top=.76, bottom=.23, wspace=.28)
    fig.suptitle("Cooling assumptions: PCC demand and TES electrical relief", x=.08, y=.99,
                 ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.text(.08, .90, "Same IT input and energy-storage ratings; 1,438 five-minute intervals", color="#607785")
    x = np.arange(len(table))
    ax = axes[0]
    ax.plot(x, table.pcc_mean_mw, "o-", color=BLUE, lw=1.5, ms=6, label="Mean PCC")
    ax.plot(x, table.pcc_peak_mw, "s-", color=ORANGE, lw=1.5, ms=6, label="Peak PCC (5-min mean)")
    for i, row in table.iterrows():
        ax.annotate(f"{row.pcc_mean_mw:.3f}", (i, row.pcc_mean_mw), xytext=(0, -17),
                    textcoords="offset points", ha="center", color=BLUE, fontsize=9)
        ax.annotate(f"{row.pcc_peak_mw:.3f}", (i, row.pcc_peak_mw), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=ORANGE, fontsize=9)
    ax.set_ylim(table.pcc_mean_mw.min()-.7, table.pcc_peak_mw.max()+.7)
    ax.set_ylabel("PCC power (MW)")
    ax.set_title("(a) Regenerated no-storage demand", loc="left")
    ax.legend(frameon=False, loc="center left", fontsize=9)
    ax.grid(axis="y")
    ax = axes[1]
    bars = ax.bar(x, table.rated_tes_pcc_relief_mw, color=COLORS, width=.6)
    ax.bar_label(bars, fmt="%.3f", padding=5, color=INK, fontsize=10)
    ax.set_ylim(0, max(table.rated_tes_pcc_relief_mw)*1.23)
    ax.set_ylabel("Net PCC reduction (MW)")
    ax.set_title("(b) TES discharge at 3 MWth", loc="left")
    ax.grid(axis="y"); ax.set_axisbelow(True)
    for ax in axes:
        ax.set_xticks(x, LABELS, fontsize=9)
    fig.text(.08, .045, "Source-case substitutions, not a validated operating range for identical installed equipment.\nPanel (b) includes auxiliary electricity and transformer losses; it is not a grid-feasible dispatch guarantee.",
             color="#607785", fontsize=9)
    save(fig, "cooling_pcc_tes_sensitivity")


def component_figure(result, table):
    keys = ["chiller_mw", "fan_mw", "water_pump_mw", "condenser_pump_mw", "tower_fan_mw"]
    names = ["Chiller", "CRAH fan", "CHW pump", "CW pump", "Tower proxy"]
    colors = [BLUE, "#9EC3DA", TEAL, "#76ADA5", ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))
    fig.subplots_adjust(left=.08, right=.98, top=.74, bottom=.23, wspace=.25)
    fig.suptitle("Cooling components and TES charging headroom", x=.08, y=.99, ha="left",
                 color=INK, fontsize=19, fontweight="bold")
    fig.text(.08, .90, "26 MWth chiller and 3 MWth TES charge/discharge ratings remain unchanged", color="#607785")
    x, bottom = np.arange(len(table)), np.zeros(len(table))
    for key, name, color in zip(keys, names, colors):
        values = np.array([result["cases"][i]["facility"]["mean_components_mw"][key] for i in table.case])
        axes[0].bar(x, values, bottom=bottom, label=name, color=color, width=.6)
        bottom += values
    for i, v in enumerate(bottom):
        axes[0].text(i, v+.08, f"{v:.3f}", ha="center", color=INK)
    axes[0].set_ylim(0, max(bottom)*1.18)
    axes[0].set_title("(a) Mean cooling electricity", loc="left")
    axes[0].set_ylabel("Electrical power (MW)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.075,.855),
               ncol=5, frameon=False, fontsize=9)
    ax = axes[1]
    bars = ax.bar(x, table.minimum_tes_charge_headroom_mw_th, color=COLORS, width=.6)
    ax.bar_label(bars, fmt="%.3f", padding=5, color=INK)
    ax.axhline(3, color=ORANGE, ls="--", lw=1.2)
    ax.text(4.45, 3.03, "TES rating: 3 MWth", ha="right", color=ORANGE, fontsize=9)
    ax.set_ylim(0,3.45); ax.set_ylabel("Available charging power (MWth)")
    ax.set_title("(b) Minimum charging headroom", loc="left")
    for ax in axes:
        ax.set_xticks(x,LABELS,fontsize=9); ax.grid(axis="y"); ax.set_axisbelow(True)
    fig.text(.08,.045,"Charging headroom uses the highest 10-second chiller load within each 5-minute interval.\nSOC, grid limits and equipment temperature/flow feasibility are not established by this headroom screen.",
             color="#607785",fontsize=9)
    save(fig,"cooling_components_headroom")


def episode_figure(table):
    fig, axes = plt.subplots(3,1,figsize=(12.6,8.1),sharex=True)
    fig.subplots_adjust(left=.10,right=.98,top=.80,bottom=.12,hspace=.42)
    fig.suptitle("TES discharge and recovery: a conditional facility test",x=.10,y=.98,
                 ha="left",fontsize=18,fontweight="bold",color=INK)
    fig.text(.10,.927,"One-hour discharge at 3 MWth, followed by actual recharge to the initial 50% SOC",color="#607785")
    end=0.
    for i,row in table.iterrows():
        p=pd.read_csv(OUT/row.case/"tes_episode_5min.csv")
        t=p.elapsed_h.to_numpy(); dt=1/12
        end=max(end,t[-1]+dt)
        axes[0].step(np.r_[t,t[-1]+dt],np.r_[p.delta_pcc_mw,p.delta_pcc_mw.iloc[-1]],where="post",
                     color=COLORS[i],lw=1.4,label=row.label)
        axes[1].step(np.r_[t,t[-1]+dt],np.r_[p.discharge_mw_th-p.charge_mw_th,
                     (p.discharge_mw_th-p.charge_mw_th).iloc[-1]],where="post",color=COLORS[i],lw=1.2)
        axes[2].plot(np.r_[0,t+dt],np.r_[50,p.energy_end_mwh_th.to_numpy()*10],color=COLORS[i],lw=1.2)
    axes[0].set_title("(a) Change from idle TES with matched endpoint energy",loc="left",fontsize=11)
    axes[0].set_ylabel("PCC change (MW)")
    axes[1].set_title("(b) Thermal discharge (+) and charge (-)",loc="left",fontsize=11)
    axes[1].set_ylabel("TES power (MWth)")
    axes[2].set_title("(c) Stored cooling energy",loc="left",fontsize=11)
    axes[2].set_ylabel("TES SOC (%)"); axes[2].set_ylim(0,60)
    axes[2].set_xlabel("Elapsed time from the common episode start (h)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.095,.90),ncol=3,
               frameon=False,fontsize=8.5)
    for ax in axes:
        ax.axvline(1,color=GRAY,ls="--",lw=.9);ax.grid(axis="y");ax.set_xlim(0,end)
    axes[0].axhline(0,color=GRAY,lw=.8)
    fig.text(.10,.025,"Storage power and SOC traces largely overlap. All cases use the same start time and unchanged energy-model ratings.\nNo grid-cap, tariff or optimized-schedule claim; tank temperatures and hydraulic hardware are not newly validated.",
             color="#607785",fontsize=8.8)
    save(fig,"tes_discharge_recovery_sensitivity")


def htable(frame):
    return frame.to_html(index=False,border=0,float_format=lambda x:f"{x:.3f}",escape=True)


def main():
    style()
    result=read(OUT/"summary.json")
    config=read(OUT/"study_config_snapshot.json")
    if not result["passed"]:
        raise RuntimeError("Do not present failed computation audit")
    table=pd.read_csv(OUT/"summary_table.csv")
    ids=[x["id"] for x in config["cases"]]
    table=table.set_index("case").loc[ids].reset_index()
    # Independently check headline summaries against full profiles and episode traces.
    for _,row in table.iterrows():
        frame=pd.read_csv(OUT/row.case/"baseline_5min.csv")
        np.testing.assert_allclose([row.pcc_mean_mw,row.pcc_peak_mw,row.cooling_mean_mw],
                                   [frame.pcc_mw.mean(),frame.pcc_mw.max(),frame.cooling_mw.mean()],atol=1e-10,rtol=0)
        ep=pd.read_csv(OUT/row.case/"tes_episode_5min.csv")
        np.testing.assert_allclose(row.episode_extra_electricity_mwh,ep.delta_pcc_mw.sum()/12,atol=1e-10,rtol=0)
    comparison_figure(table);component_figure(result,table);episode_figure(table)
    ko={c["id"]:c.get("label_ko",c["label"]) for c in config["cases"]}
    shown=table.copy();shown["case"]=shown.case.map(ko)
    cols={"case":"조건","cooling_mean_mw":"평균 냉각전력 (MW)","pcc_mean_mw":"평균 PCC (MW)",
          "pcc_peak_mw":"최대 5분 PCC (MW)","rated_tes_pcc_relief_mw":"3 MWth 방냉 순감축 (MW)",
          "minimum_tes_charge_headroom_mw_th":"최소 충전여유 (MWth)"}
    results_table=htable(shown[list(cols)].rename(columns=cols))
    sc=shown[["case","chw_delta_t_k","cw_delta_t_k","cop"]].rename(columns={"case":"조건",
         "chw_delta_t_k":"냉수 온도차 (K)","cw_delta_t_k":"냉각수 온도차 (K)","cop":"COP"})
    episodecols={"case":"조건","episode_recovery_h":"재충전 시간 (h)",
        "episode_extra_electricity_mwh":"전체 사이클 추가 전력소비 (MWh)","episode_facility_feasible":"시설·SOC 검사 통과"}
    episode_table=htable(shown[list(episodecols)].rename(columns=episodecols))
    b=table.iloc[0];peak_delta=float((table.pcc_peak_mw-b.pcc_peak_mw).abs().max())
    mean_delta=float((table.pcc_mean_mw-b.pcc_mean_mw).abs().max())
    sources=[]
    for ref in config["references"]:
        relative=os.path.relpath(ref["path"],OUT).replace("\\","/")
        link=f'<a href="{html.escape(relative,quote=True)}">[{ref["number"]}] {html.escape(ref["title"])}</a>'
        pages=", ".join(map(str,ref["pages_pdf"]))
        sources.append(f'<tr><td>{link}</td><td>PDF {pages}쪽</td><td>{html.escape(ref["used"])}</td></tr>')
    start_h=result["cases"]["baseline"]["episode"]["start_h"]
    content=f'''<!doctype html><html lang="ko"><meta charset="utf-8">
<title>냉각모델 입력조건 민감도 분석</title>
<style>body{{font-family:Arial,"Malgun Gothic",sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#253d49;line-height:1.75}}h1,h2{{color:#173f4e}}h1{{font-size:30px}}h2{{margin-top:38px;font-size:22px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px 12px;border-bottom:1px solid #dce4e9;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef3f6}}img{{width:100%;margin:16px 0}}a{{color:#2466a0}}.note{{background:#f3f6f8;border-left:4px solid #8b9ca7;padding:12px 18px}}.math{{font-family:Georgia,serif;background:#f8fafb;padding:12px 18px}}small{{color:#617985}}details{{margin:18px 0}}code{{font-size:13px}}</style>
<h1>냉각모델 입력조건 민감도 분석</h1>
<p>문헌 기반 냉각수식을 유지하고, 출처가 확인된 온도차·COP 사례값을 대입해 PCC 전력과 TES 전력 조정량이 얼마나 달라지는지 확인했다. 1,438개 5분 구간, 총 {result['duration_h']:.2f}시간을 사용했다.</p>
<div class="note"><b>연구상 판단:</b> 기존 기준조건을 변경할 실측 근거는 없으므로 기준모델을 유지한다. 대안 조건은 입력 가정에 대한 비교 시나리오로 보존한다. 이번 비교에서 최대 PCC 차이는 {peak_delta:.3f} MW, 평균 PCC 차이는 {mean_delta:.3f} MW였다. 이 차이를 계통 상한·ESS 필요성에 연결하려면 실제 P·Q 조건으로 별도 재검증해야 한다.</div>
<h2>1. 비교 조건과 출처</h2>
{htable(sc)}
<p>CHW는 서버 냉각측 냉수회로, CW는 냉동기 응축기–냉각탑측 냉각수회로를 뜻한다. 온도차의 1 K는 온도차 1℃와 같다. 10℉, 16℉, 15℉의 온도차를 각각 5.556 K, 8.889 K, 8.333 K로 변환했다.</p>
<ul><li>기준 COP 5는 [13]의 사례값을 유지했다. COP 5.55는 [46]의 역사적 수냉식 냉동기 사례값이며, 현 26 MWth 설비의 제작사 성능을 뜻하지 않는다.</li>
<li>온도차 대안은 [48]의 저유량 <b>설계 예시</b>에서 가져왔다. 원문은 출구온도와 설비 크기도 함께 바꾸지만, 이번에는 온도차의 영향을 분리하기 위해 양정·효율·COP 등은 고정했다. 따라서 원문의 전체 시스템 절감률을 재현한 것이 아니다.</li>
<li>실제 동일 코일·펌프가 이 조건에서 충분히 냉각할 수 있는지, 설비의 허용 운전범위인지는 확인하지 않았다. 이 값들은 확률적 불확실성 범위나 최적 설계값이 아니다.</li></ul>
<h2>2. 고정한 것과 계산 방법</h2>
<p>NLR–Azure IT 입력, 시설 규모, 냉동기 26 MWth, 팬 기준점과 세제곱 관계, 펌프 양정·효율, 냉각탑 대리식, UPS·변압기 손실을 유지했다. ESS는 1 MW/4 MWh, 에너지형 TES는 3 MWth/10 MWhth를 유지했다. ESS 운전 최적화는 수행하지 않았다.</p>
<p>각 조건에서 1초 IT 원자료를 같은 방식으로 10초 평균화한 뒤 시설모델을 재실행하고, 5분 평균으로 집계했다. 기준조건은 기존 문헌모델의 10초·5분 결과를 재현했다. 파생 펌프 계수는 아래 수식으로 다시 계산했고 수식 변경이나 TUD 회귀식을 추가하지 않았다.</p>
<div class="math">ṁ = Q/(c<sub>p</sub> ΔT), &nbsp; P<sub>pump</sub> = ṁgH/(η<sub>hyd</sub>η<sub>motor</sub>), &nbsp; P<sub>chiller</sub> = Q<sub>chiller</sub>/COP</div>
<p>낮은 PCC 값이 열공급 부족 때문에 생긴 결과인지도 함께 검사했다. 이번 5개 조건은 모델에 선언된 실내온도·냉동기 용량·열수지 검사를 모두 통과했다. 이는 실제 배관·코일·온도제어를 검증했다는 뜻은 아니다.</p>
<h2>3. 냉각·PCC 결과와 TES 순감축</h2>
{results_table}
<img src="cooling_pcc_tes_sensitivity.png" alt="냉각 입력조건별 PCC와 TES 순감축">
<p><b>온도차 증가:</b> 같은 열을 운반할 때 필요한 유량이 줄어, 고정 양정·효율 가정에서 펌프 전력이 감소한다. 냉수펌프 전력 감소는 냉동기가 제거해야 하는 펌프 발열도 줄인다.</p>
<p><b>COP 증가:</b> 기준 전력소비는 감소하지만 같은 냉열 3 MWth를 TES로 대체했을 때 줄일 수 있는 전력도 감소한다. 효율이 좋은 냉동기는 원래 적은 전력으로 같은 냉각량을 생산하기 때문이다. 이를 TES 자체의 효율 저하라고 해석하면 안 된다.</p>
<p><b>현 TES 모델의 구조:</b> 방냉해도 서버측 팬·냉수 순환펌프는 계속 운전한다고 둔다. 따라서 냉수펌프 조건은 기준 PCC와 충전 여유를 바꾸지만, TES의 MWth당 순감축계수를 직접 바꾸지는 않는다. 응축수펌프 조건과 COP는 감축계수도 바꾼다.</p>
<h2>4. 충전 여유와 1시간 방냉·복구</h2>
<img src="cooling_components_headroom.png" alt="구성요소 전력과 TES 충전 여유">
<p>5분 내 냉동기 열부하의 10초 최대값으로 충전 여유를 계산했다. 저장장치 정격 3 MWth가 있어도 냉동기 잔여 용량이 작으면 그 순간 3 MWth 전량 충전은 불가능하다. 아래 출력 여유에는 SOC·계통 제약이 포함되지 않는다.</p>
<div class="math">Q<sub>charge,max,t</sub> = min[3, max(0, (26 − Q<sub>base,max10s,t</sub>)/1.01)]</div>
<p>기준 PCC 피크 시점인 경과 {start_h:.2f}시간을 모든 조건의 공통 시작점으로 정했다. SOC 50%에서 3 MWth로 1시간 방냉한 다음, 5분 명령을 유지했을 때의 10초 열부하 극값과 냉동기 여유를 지키며 실제 재충전했다. 비교 대상인 유휴 TES도 동일한 초기·종료 SOC와 기간을 적용해 대기손실 복구를 반영했다.</p>
{episode_table}
<img src="tes_discharge_recovery_sensitivity.png" alt="1시간 TES 방냉 후 재충전 시험">
<p>사이클의 추가 전력소비는 충·방전 손실과 펌프 보조전력을 포함한다. 이것은 비용이 아니며, 요금이나 보상수익은 계산하지 않았다. 초기 SOC는 주어진 시험조건으로서 그 이전의 충전 이력은 시험 범위 밖이다. 회복까지 포함해 같은 초기 상태로 비교했다.</p>
<h2>5. TUD 데이터를 어떻게 이어서 활용했는가?</h2>
<table><tr><th>단계</th><th>실제 사용</th><th>하지 않은 주장</th></tr>
<tr><td>앞선 TUD 실측 점검</td><td>IT–펌프 관계를 회로·기간·온도·내부 전달열 상황별로 비교하여 단순 비례 가정의 한계를 확인</td><td>전체 냉각모델 검증 완료, 수리학 파라미터 식별</td></tr>
<tr><td>이번 문헌 입력 민감도</td><td>앞선 한계 때문에 운전 입력 가정의 영향을 별도로 점검. 수치 대안은 문헌 예시에서 선택</td><td>TUD 오차율로 임의의 계수 범위를 만들거나 TUD 측정치를 새 AIDC 입력으로 직접 대체</td></tr>
<tr><td>남은 한계</td><td>시설 구성·계측 경계·유량·양정·코일 운전정보 차이를 유지해 기록</td><td>같은 물리 탱크·열교환기가 모든 온도차에서 동일 TES 정격을 보장한다는 주장</td></tr></table>
<p>이번 계산에는 새로운 TUD 원자료 대입이나 경험식 피팅이 없다. <a href="../tud_pump_assumption_audit_v1/report_ko.html">앞선 TUD 실측 분석</a>을 <b>모델 가정의 한계와 민감도 검토의 필요성을 보여주는 간접 근거</b>로 사용했다. TUD를 모델에 수치적으로 보정했다는 설명은 하지 않는다.</p>
<h2>6. 보류한 항목과 다음 판단</h2>
<ul><li>팬 공기 온도차를 현 코드에서 바꾸면 기준풍량·기준전력이 함께 바뀌므로, 동일 팬의 운전점만 바꾸는 실험이 아니다. 기준점과 실제 풍량을 분리하기 전에는 변경하지 않았다.</li>
<li>검토 문헌의 양정·효율·팬 소비전력 기준은 단일 사례값이다. 지원되는 범위 없이 임의의 ±20% 등을 추가하지 않았다.</li>
<li>냉동기 온도·부분부하 성능맵, 냉각탑 성능곡선, 실제 TES 온도·유량 제약은 여전히 추가 근거가 필요하다.</li>
<li>기준 냉각조건은 그대로 유지한다. 대안은 선택한 가정에 대한 비교자료로 사용한다. 모든 가능한 냉각 불확실성을 검토한 것으로 일반화하지 않는다.</li>
<li>다음 계통 단계에서는 각 채택 시나리오의 새로운 수요·P/Q·TES 전력계수를 함께 넘겨 PCC 상한과 운전 결과를 검증해야 한다. 기존 경계 공급한도 값을 그대로 적용하거나 재현하도록 모델을 조정하지 않는다.</li></ul>
<h2>7. 원문 근거 및 재현 기록</h2>
<table><tr><th>자료</th><th>위치</th><th>사용한 내용</th></tr>{''.join(sources)}</table>
<p>분석 과정은 별도 실험으로 보존했다. 보호한 기존 파일 {result['protected_file_count']}개는 내용 해시가 동일하며, 기존 기준모델과 계통 결과는 덮어쓰지 않았다.</p>
<p><a href="summary.json">수치·검사 결과</a> · <a href="summary_table.csv">비교표 데이터</a> · <a href="study_config_snapshot.json">시나리오·출처 기록</a> · <a href="input_manifest.json">입력 해시</a> · <a href="../../experiments/cooling_operating_sensitivity_v1/run.py">재현 코드</a></p>
<small>새 AC 조류계산·DSO 상한·최적운전·경제성·DFL 분석은 이번 단계에서 수행하지 않았다. 저장장치 정격 유지와 실제 하드웨어 동일성 검증은 구분한다.</small>
</html>'''
    (OUT/"report_ko.html").write_text(content,encoding="utf-8")
    names=["report_ko.html","cooling_pcc_tes_sensitivity.png","cooling_components_headroom.png","tes_discharge_recovery_sensitivity.png"]
    manifest={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in names}
    (OUT/"report_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(OUT/"report_ko.html")


if __name__=="__main__":
    main()
