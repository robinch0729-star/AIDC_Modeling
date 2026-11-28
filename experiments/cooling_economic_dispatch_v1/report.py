"""Summarize the nine verified reference/economic dispatch cases (no reruns)."""
import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from aidc.common.paths import PROJECT_ROOT


DEFAULT_ROOT = PROJECT_ROOT / "outputs/cooling_economic_dispatch_v1"
HEADS = (40, 32.5, 32)
CASES = ("energy_reference", "nominal", "no_wear")
NAMES = {"energy_reference": "기존 기준운전", "nominal": "경제성 운전", "no_wear": "열화비 0 민감도"}


def collect(root):
    entries = {}
    for head in HEADS:
        for case in CASES:
            path = root / f"head_{head:g}" / case / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8-sig"))
            if float(row["head_mva"]) != head or row["case"] != case:
                raise ValueError(f"Case key mismatch: {path}")
            if not np.isclose(row["energy_bill_krw"] + row["wear_krw"], row["total_krw"], rtol=1e-9, atol=.05):
                raise ValueError(f"Cost components do not equal total: {path}")
            grid = row["grid"]
            if grid.get("unresolved_intervals") != 0 or grid.get("violation_intervals") != 0 or not grid.get("intervals", 0):
                raise ValueError(f"Missing or failed AC replay: {path}")
            row["ac_intervals"] = grid["intervals"]
            row["ac_violations"] = grid["violation_intervals"]
            entries[head, case] = row
    result = []
    for head in HEADS:
        ref = entries[head, "energy_reference"]
        nominal_rate = entries[head, "nominal"]["nominal_wear_krw_per_kwh"]
        for case in CASES:
            row = entries[head, case]
            scored = row["energy_bill_krw"] + 1_000 * nominal_rate * row["ess_discharge_mwh"]
            if case != "no_wear" and not np.isclose(row["total_krw"], scored, atol=.05, rtol=1e-9):
                raise ValueError(f"Unexpected reference degradation settlement: {head:g} {case}")
            row["total_at_common_wear_krw"] = scored
            row["savings_vs_reference_common_wear_krw"] = ref["total_krw"] - scored
            row["savings_vs_reference_common_wear_percent"] = 100*(ref["total_krw"]-scored)/ref["total_krw"]
            result.append(row)
    return result


def draw(rows, root):
    lookup = {(r["head_mva"], r["case"]): r for r in rows}
    ref = [lookup[h, "energy_reference"] for h in HEADS]
    econ = [lookup[h, "nominal"] for h in HEADS]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor":"#354955", "axes.edgecolor":"#82939b",
                         "xtick.color":"#354955", "ytick.color":"#354955", "svg.fonttype":"none"}):
        fig, axes = plt.subplots(1, 3, figsize=(13.1, 5.1))
        fig.subplots_adjust(left=.066, right=.988, top=.69, bottom=.23, wspace=.38)
        fig.text(.066,.931,"What changes when the AIDC minimizes cost?", fontsize=20, weight="bold", color="#123b49")
        fig.text(.066,.86,"Same cooling model, storage ratings and upstream limit within each pair; full-horizon totals.",
                 fontsize=11,color="#465d67")
        labels = [f"{h:g}" for h in HEADS]
        x = np.arange(len(labels))
        savings = [r["savings_vs_reference_common_wear_krw"]/1000. for r in econ]
        bars = axes[0].bar(x, savings, .58, color=["#097d79" if s>=0 else "#bd5829" for s in savings])
        axes[0].bar_label(bars, labels=[f"{v:,.1f}" for v in savings], padding=3, fontsize=9)
        axes[0].set_ylabel("Savings (thousand KRW)")
        axes[0].set_title("(a) Cost savings vs. reference", fontsize=11,loc="left",fontweight="bold")
        axes[0].axhline(0,color="#73828a",linewidth=.8)
        for j,(key, title, unit) in enumerate([
                ("ess_discharge_mwh","(b) Battery discharge","AC energy (MWh)"),
                ("tes_discharge_mwh_th","(c) Thermal storage discharge","Cooling delivered (MWhth)")], start=1):
            ax = axes[j]
            for off, data, color, lbl in [(-.19,ref,"#9aaab1","Reference"),(.19,econ,"#1d65a8","Economic dispatch")]:
                v = [r[key] for r in data]
                bars = ax.bar(x+off,v,.36,color=color,label=lbl)
                ax.bar_label(bars,labels=[f"{n:.1f}" if n >= .1 else f"{n:.2f}" for n in v],padding=2,fontsize=8)
            ax.set_ylabel(unit)
            ax.set_title(title,fontsize=11,loc="left",fontweight="bold")
        for idx, ax in enumerate(axes):
            ax.set_axisbelow(True)
            ax.grid(axis="y",alpha=.45,color="#c2d1da")
            ax.set_xticks(x,labels)
            ax.set_xlabel("Upstream supply limit (MVA)", labelpad=6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}" if idx==0 else "{x:g}"))
            lower,upper = ax.get_ylim()
            delta=max(upper-lower,.05)
            ax.set_ylim(lower-.10*delta if lower<0 else 0,upper+.2*delta)
        h,l = axes[1].get_legend_handles_labels()
        fig.legend(h,l,loc="center left",bbox_to_anchor=(.358,.779),ncol=2,frameon=False,fontsize=10)
        fig.text(.066,.065,"Savings compare net energy charges plus the same battery wear rate; positive values favor economic dispatch. "
                 "Panels (b) and (c) have different units.",fontsize=9,color="#536972")
        for suffix in ("svg","png"):
            fig.savefig(root/f"economic_dispatch_comparison.{suffix}",dpi=175,bbox_inches="tight",pad_inches=.12)
        plt.close(fig)


def num(value, digits=0):
    return "—" if value is None else f"{value:,.{digits}f}"


def html_report(rows, root):
    nominal = rows[1]["nominal_wear_krw_per_kwh"]
    run_fx = {row.get("krw_per_usd") for row in rows}
    if len(run_fx) != 1:
        raise ValueError("Results use different exchange-rate assumptions; regenerate all cases consistently.")
    fx = run_fx.pop()
    fx_note = (f"모든 시나리오에 고정환율 {fx:,.0f}원/달러를 적용했다. 부하 관측일과 요금 기준월에 따라 바꾸지 않는다."
               if fx is not None else "기존 결과는 당시 환율(2026년 5월 평균 1,488.396원/달러)로 산정한 값이다.")
    model = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8-sig"))
    source_labels = {"tariff_table": "전력량요금표: 인천광역시교육청 예산편성 자료에 수록된 일반용전력(을) 요금표",
                     "general_tariff_reform_from_june": "대한민국 정책브리핑: 일반용 요금 시간대 개편 시점",
                     "pack": "BloombergNEF: 정치형 저장용 배터리 팩 가격",
                     "life_table_4_2": "미국 에너지부/PNNL: 2022 저장비용 평가 Table 4.2 (LFP 수명)"}
    sources = "".join(f'<li><a href="{escape(model["references"][k], quote=True)}">{escape(v)}</a></li>'
                      for k,v in source_labels.items())
    traces = " · ".join(f'<a href="head_{head:g}/nominal/schedule_and_ac_5min.csv">{head:g} MVA 시계열 CSV</a>'
                        for head in HEADS)
    first, last = rows[1]["first_tariff_bin"], rows[1]["last_tariff_bin"]
    periods = rows[1]["tariff_period_counts"]
    supplements = ""
    if (root/"variable_charge_check.csv").is_file():
        supplements += """<h2>민감도: 전력량 비례 부가요금</h2>
<p>위 기본 비교표는 시간대별 전력량요금과 ESS 열화비만 반영한다. 별도 민감도에서는 모든 시간대의 수전량에 기후환경요금과 연료비조정액 합계 <b>+14원/kWh</b>를 적용하고 경제운전을 다시 최적화했다. 같은 공급한도의 기존 수전량 최소화 운전안도 이 단가로 다시 평가했다. 기본·최대수요요금, 세금과 기금 등을 합산한 월 청구액은 어느 경우에도 아니다.</p>
<p><a href="variable_charge_check.csv">부가요금 0원·14원 시나리오 비용 및 운전량 비교 CSV</a></p>"""
    if (root/"head_32_economic_timeline.png").is_file():
        supplements += """<h2>32 MVA 사례: 약 5일간의 시간대별 요금과 운전</h2>
<p>기본 요금 시나리오의 PCC 수전전력·상한, 시간대별 전력량요금, ESS와 TES 저장상태(SOC) 변화를 함께 제시한다.
<a href="head_32_economic_timeline.png">5일 운전 그래프 원본 PNG</a></p>
<img src="head_32_economic_timeline.png" alt="32 MVA 기본 요금 시나리오 5일간의 PCC 수전량, 시간대별 요금 및 두 저장장치의 SOC">"""
    tbl = []
    for r in rows:
        measured = str(r["status"])
        solver_text = ("최적" if r["optimal"] else "실행가능해") if r["case"] != "energy_reference" else "기존 계획"
        if "time_limit" in measured and not r["optimal"]:
            solver_text = "제한시간 내 실행가능해"
        fields = [f"{r['head_mva']:g}", NAMES[r["case"]], num(r["energy_bill_krw"]), num(r["wear_krw"]),
                  num(r["total_krw"]), num(r["total_at_common_wear_krw"]), num(r["savings_vs_reference_common_wear_krw"]),
                  num(r["ess_discharge_mwh"],2),num(r["tes_discharge_mwh_th"],2),
                  f"{num(r['ac_violations'])} / {num(r['ac_intervals'])}", solver_text]
        tbl.append("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in fields)+"</tr>")
    summaries = []
    for r in rows:
        if r["case"]=="nominal":
            d=r["savings_vs_reference_common_wear_krw"]
            summaries.append(f"<li><b>{r['head_mva']:g} MVA:</b> 기준운전 대비 비용 {num(abs(d))}원 "
                             f"{'감소' if d>=0 else '증가'} ({num(abs(r['savings_vs_reference_common_wear_percent']),3)}%). "
                             f"ESS 방전 {num(r['ess_discharge_mwh'],2)} MWh, TES 방전 {num(r['tes_discharge_mwh_th'],2)} MWhth.</li>")
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AIDC 경제성 운전 비교</title><style>
body{{font:16px/1.65 system-ui,'Malgun Gothic',sans-serif;color:#213943;max-width:1500px;margin:2rem auto;padding:0 1.2rem}}
h1,h2{{color:#134654}}p{{max-width:90ch}}img{{width:min(100%,1250px)}}table{{border-collapse:collapse;white-space:nowrap;font-size:.91em}}td,th{{padding:.45rem .60rem;text-align:right;border-bottom:1px solid #d6e0e4}}th{{background:#edf4f5}}td:nth-child(2){{text-align:left}}.scroll{{overflow-x:auto}}li{{margin:.3em 0}}
</style><h1>공급한도별 AIDC 경제성 운전 결과</h1>
<p>같은 계통 한도와 부하에서 기존 기준운전 계획을 그대로 평가한 경우와,
시간대별 전력구매비 및 ESS 열화비를 최소화한 경우를 비교하였다. 절감액은 동일 공급한도 안에서만 계산하며 모든 요금은 원 단위이다.</p>
<ul>{''.join(summaries)}</ul><img src="economic_dispatch_comparison.svg" alt="공급한도별 비용 절감액, ESS 및 TES 방전량 비교">
<h2>전체 결과</h2><div class="scroll"><table><thead><tr>{''.join('<th>'+s+'</th>' for s in ['공급한도(MVA)','운전안','전력구매비(원)','적용 열화비(원)','적용 합계(원)','동일 단가 재평가(원)','기준 대비 절감(원)','ESS(MWh)','TES(MWhth)','AC 위반 / 전체 구간','해 상태'])}</tr></thead>
<tbody>{''.join(tbl)}</tbody></table></div>
<h2>비교 기준</h2><ul>
<li>기준운전과 경제성 운전 모두 ESS와 TES를 사용할 수 있다. 기준운전은 총 수전량(MWh)을 최소화한 계획이고, 경제성 운전은 운전비(원)를 최소화한 계획이다. 40 MVA에서 계통 준수에 저장장치가 필요 없다는 것과, 이 비교에서 저장장치를 제거했다는 것은 다르다. 무저장 요금은 CSV에 별도로 기록했다.</li>
<li>가격은 한국전력의 2026년 5월 일반용전력(을)·고압A·선택Ⅲ 전력량요금 시나리오다. 경부하 86.4, 중간부하 108.5, 최대부하 132.2원/kWh를 적용하였다. 실제 연구시설의 계약이나 청구서를 재현한 것이 아니다.</li>
<li>2024년 원본 부하의 UTC 시각은 변경하지 않았다. 별도의 가상 요금 달력에서 104주 이동해 한국 현지시각과 요일을 대응시켰다. 구간 시작 시각은 {escape(first)}~{escape(last)} (KST), 경·중간·최대부하 구간은 각각 {periods['off_peak']:,}·{periods['mid_peak']:,}·{periods['peak']:,}개다. 일요일·공휴일은 경부하, 토요일의 최대부하는 중간부하로 계산한다. 2026년 6월부터의 일반용 시간대 개편은 적용하지 않는다.</li>
<li>열화비는 <b>ESS의 PCC 기준 방전 1 kWh당 {nominal:.4f}원</b>이다. ‘열화비 0’ 운전은 그 비용을 제외하고 최적화한다. 동일 단가 재평가 열은 모든 운전안에 같은 단가를 적용해 비교하며, 이는 해당 운전안을 다시 최적화한 값이 아니다.</li>
<li>{fx_note} 열화비 단가는 배터리 팩 가격(70 USD/kWh) × 환율 ÷ (4,200회 × 방전효율 0.90)로 계산한다. 국내 실측 열화 단가나 제조사 보증값이 아니며 달력열화·교체공사 등은 포함하지 않는다.</li>
<li>ESS는 전기 방전량, TES는 냉열 방출량이므로 표나 그림의 두 양을 직접 합산할 수 없다. AC 위반은 실제 운전 P·Q를 사용한 계통 검증이다.</li>
<li>전력구매비에는 시간대별 전력량요금만 포함한다. 기본·최대수요요금, 기후환경요금, 연료비조정액, 부가가치세, 전력산업기반기금, 유연성 제공 수익은 제외했다. 완전예측을 가정한 비용 비교이지 실제 요금청구나 DFL 학습 성과가 아니다.</li>
</ul><h2>5분별 운전·계통검증 결과</h2><p>{traces}. 각 표에서 요금, PCC 수전량, ESS·TES 충방전 및 SOC, 계통 전압과 선로 부하율을 확인할 수 있다.</p>
{supplements}<h2>가격·열화비 산정 출처</h2><ul>{sources}</ul><p><a href="cost_comparison.csv">전체 결과 CSV</a> · <a href="economic_dispatch_comparison.png">PNG</a> · <a href="economic_dispatch_comparison.svg">SVG</a></p></html>"""
    (root/"report_ko.html").write_text(html, encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root","--output-root",type=Path,default=DEFAULT_ROOT)
    root=parser.parse_args().root
    rows=collect(root)
    fields=("head_mva","case","status","optimal","applied_wear_krw_per_kwh","nominal_wear_krw_per_kwh",
            "energy_bill_krw","wear_krw","total_krw","total_at_common_wear_krw",
            "savings_vs_reference_common_wear_krw","savings_vs_reference_common_wear_percent",
            "import_mwh","ess_discharge_mwh","tes_discharge_mwh_th","ac_intervals","ac_violations",
            "cap_violation_mw","initial_ess_soc","terminal_ess_soc","initial_tes_soc","terminal_tes_soc",
            "no_storage_violation_intervals","no_storage_energy_bill_krw")
    with (root/"cost_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows,root)
    html_report(rows,root)
    print(root/"report_ko.html")


if __name__=="__main__":
    main()
