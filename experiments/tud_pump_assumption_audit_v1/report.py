"""Readable interpretation and static scientific figures for the isolated TUD audit."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
GROUPS = ["dlr", "capella", "alpha_barnard", "total"]
LABELS = {"dlr": "DLR (KKR01 + 04)", "capella": "Capella (KKR02)",
          "alpha_barnard": "Alpha + Barnard (KKR03)", "total": "All measured IT-loop pumps"}
SHORT = {"dlr": "DLR", "capella": "Capella", "alpha_barnard": "Alpha + Barnard", "total": "Total"}
FOLDS = ["early", "middle", "late"]
DATES = {"early": "Mar 13–18", "middle": "Mar 19–24", "late": "Mar 25–31"}
BLUE, GRAY, ORANGE, INK = "#2866A4", "#8D9AA4", "#DC842A", "#183E4F"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8-sig"))


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9AAAB5", "axes.labelcolor": "#263E4B",
        "xtick.color": "#5F7482", "ytick.color": "#5F7482",
        "grid.color": "#DFE7ED", "grid.linewidth": .7,
        "savefig.facecolor": "white", "svg.fonttype": "none"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=210, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def pooled_scores(pred):
    rows = []
    for g in GROUPS:
        for model in ("constant", "proportional"):
            p = pred[(pred.group == g) & (pred.model == model)]
            err = p.predicted_kw - p.observed_kw
            rows.append({"group": g, "model": model, "n": len(p),
                "observed_mean_kw": float(p.observed_kw.mean()),
                "mae_kw": float(err.abs().mean()),
                "nmae_pct": float(100 * err.abs().mean() / p.observed_kw.mean()),
                "bias_kw": float(err.mean())})
    return pd.DataFrame(rows)


def comparison_figure(pred, metrics, pooled):
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.0), gridspec_kw={"height_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.12, right=.97, top=.84, bottom=.10, hspace=.52)
    fig.suptitle("TUD pump response: testing the proportional-load assumption", x=.07, y=.98,
                 ha="left", color=INK, fontsize=19, fontweight="bold")
    fig.text(.07, .927, "744 hourly records | 456 later-period evaluation records | no fitted slope or exponent",
             color="#607785", fontsize=10.5)
    ax = axes[0]
    x = np.arange(4)
    for shift, model, color, label in ((-.18, "constant", GRAY, "Constant pump power"),
                                      (.18, "proportional", BLUE, "IT-proportional pump power")):
        y = [pooled.loc[(pooled.group == g) & (pooled.model == model), "nmae_pct"].iloc[0] for g in GROUPS]
        bars = ax.bar(x + shift, y, .36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(x, [SHORT[g] for g in GROUPS])
    ax.set_ylabel("MAE / observed mean (%)")
    ax.set_title("(a) Pooled evaluation errors: individual groups and their sum", loc="left", pad=13)
    ax.set_ylim(0, max(pooled.nmae_pct) * 1.33)
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    ax = axes[1]
    a = np.array([[metrics.loc[(metrics.group == g) & (metrics.model == "proportional") &
                       (metrics.fold == f), "nmae_pct"].iloc[0] for f in FOLDS] for g in GROUPS])
    ax.imshow(a, cmap="Blues", vmin=0, vmax=max(18, a.max()), aspect="auto")
    ax.set_xticks(range(3), [DATES[f] for f in FOLDS])
    ax.set_yticks(range(4), [SHORT[g] for g in GROUPS])
    ax.set_title("(b) Proportional-assumption error by evaluation period (%)", loc="left", pad=13)
    for (i, j), v in np.ndenumerate(a):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                color="white" if v > 9 else INK, fontweight="bold")
    fig.text(.07, .025, "Reference levels use preceding dates only. This previously inspected month is exploratory evidence, not a new validation set.\nIT is a proxy for cooling demand; these errors do not validate the AIDC hydraulic parameters or its total cooling model.",
             fontsize=9, color="#607785")
    save(fig, "pump_assumption_comparison")


def timeseries_figure(pred):
    fig, axes = plt.subplots(4, 1, figsize=(13, 9.2), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, top=.85, bottom=.11, hspace=.44)
    fig.suptitle("Measured and assumed pump power in later periods", x=.09, y=.98,
                 ha="left", color=INK, fontsize=19, fontweight="bold")
    fig.text(.09, .932, "Reference means are updated only at the three predefined chronological boundaries", color="#607785")
    for ax, g in zip(axes, GROUPS):
        p = pred[(pred.group == g) & (pred.model == "proportional")].sort_values("time")
        c = pred[(pred.group == g) & (pred.model == "constant")].sort_values("time")
        ax.plot(p.time, p.observed_kw, color="#293F4C", lw=1.25, label="Measured")
        ax.plot(p.time, p.predicted_kw, color=BLUE, lw=1.05, label="Proportional")
        ax.plot(c.time, c.predicted_kw, color=ORANGE, ls="--", lw=1.1, label="Constant")
        for date in ("2025-03-19", "2025-03-25"):
            ax.axvline(pd.Timestamp(date), color="#AFBAC2", ls=":", lw=1)
        ax.set_title(LABELS[g], loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("Pump (kW)"); ax.grid(axis="y")
        ax.margins(x=.01, y=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.085, .912), ncol=3, frameon=False)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[-1].set_xlabel("Original hourly labels, March 2025")
    fig.text(.09, .025, "No resampling to five minutes, removal of difficult periods, or coefficient transfer to the AIDC model.\nThe summed profile can hide opposite errors in individual pump groups.", fontsize=9, color="#607785")
    save(fig, "pump_response_timeseries")


def normalization_figure(pred):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    fig.subplots_adjust(left=.075, right=.98, top=.77, bottom=.22, wspace=.27)
    fig.suptitle("Normalized IT and pump response: group differences", x=.075, y=.99,
                 ha="left", color=INK, fontsize=18, fontweight="bold")
    colors = {"early": "#2866A4", "middle": "#008A87", "late": "#D38132"}
    for ax, g in zip(axes, GROUPS[:3]):
        p = pred[(pred.group == g) & (pred.model == "proportional")]
        for f in FOLDS:
            part = p[p.fold == f]
            ax.scatter(part.it_normalized, part.pump_normalized, s=9, alpha=.55, color=colors[f], label=DATES[f])
        low = min(p.it_normalized.min(), p.pump_normalized.min(), .95) - .04
        high = max(p.it_normalized.max(), p.pump_normalized.max(), 1.05) + .04
        ax.plot([low, high], [low, high], color=BLUE, lw=1.4)
        ax.axhline(1, color=GRAY, lw=1.2, ls="--")
        ax.set(xlim=(low, high), ylim=(low, high), xlabel="IT / reference IT", title=SHORT[g])
        ax.grid(alpha=.6)
    axes[0].set_ylabel("Pump / reference pump")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.07, .90), ncol=3, frameon=False)
    fig.text(.075, .05, "Blue line: proportional response. Dashed line: constant response. Each fold uses its own preceding-period reference.\nNormalization compares behavior only; it does not establish hydraulic or equipment equivalence.", fontsize=9, color="#607785")
    save(fig, "pump_normalized_response")


def context_figure(condition, kind):
    specs = [(g, "internal_heat_kw_th", SHORT[g]) for g in GROUPS[:3]] if kind == "heat" else [
        ("dlr", "t01_c", "DLR: T01"), ("dlr", "t04_c", "DLR: T04"),
        ("capella", "t02_c", "Capella: T02"), ("alpha_barnard", "t03_c", "Alpha + Barnard: T03")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4)) if kind == "heat" else plt.subplots(2, 2, figsize=(12, 7.7))
    fig.subplots_adjust(left=.08, right=.98, top=.74 if kind == "heat" else .83, bottom=.23 if kind == "heat" else .14,
                        wspace=.27, hspace=.5)
    title = "Pump response by heat-recovery context" if kind == "heat" else "Pump response by loop-temperature context"
    fig.suptitle(title, x=.08, y=.98, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.text(.08, .90 if kind == "heat" else .935,
             "Median and 5th–95th sample percentiles; not confidence intervals", color="#607785", fontsize=10)
    for ax, (g, context, label) in zip(np.ravel(axes), specs):
        for j, (fold, color) in enumerate(zip(FOLDS, (BLUE, "#008A87", ORANGE))):
            p = condition[(condition.model == "proportional") & (condition.group == g) &
                          (condition.context == context) & (condition.fold == fold) & (condition.load_band == "all")]
            for i, band in enumerate(("low", "middle", "high")):
                r = p.loc[p.bin == band].iloc[0]
                if r["n"] == 0:
                    continue
                x = i + (j-1)*.20
                y = r.gain_median
                sparse = bool(r["sparse"])
                ax.errorbar(x, y, yerr=[[y-r.gain_p05], [r.gain_p95-y]], fmt="o", ms=4.8,
                            color=color, mfc="white" if sparse else color, capsize=2, lw=1.0)
        ax.axhline(1, color="#83949E", ls="--", lw=1)
        ax.set_xticks([0,1,2], ["Low", "Middle", "High"])
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("Normalized pump / IT ratio")
        ax.grid(axis="y"); ax.margins(y=.13)
    handles = [plt.Line2D([0],[0], marker="o", color=c, ls="", label=DATES[f])
               for f,c in zip(FOLDS, (BLUE,"#008A87",ORANGE))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.075,.85 if kind == "heat" else .91), ncol=3, frameon=False)
    fig.text(.08,.035,"Bins use each preceding period's 25th/75th percentiles. Hollow markers: fewer than 24 records or 3 dates.\nIT levels are not matched here. Associations are descriptive, not causal; all IT-stratified counts remain in the tables.",
             fontsize=9,color="#607785")
    save(fig, "pump_heat_context" if kind == "heat" else "pump_temperature_context")


def frame_table(frame, columns=None):
    f = frame.copy() if columns is None else frame.loc[:, [c for c in columns if c in frame.columns]].copy()
    for c in f.select_dtypes(include="number"):
        f[c] = f[c].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}" if not float(v).is_integer() else str(int(v)))
    return f.to_html(index=False, border=0, escape=True)


def main():
    pred = pd.read_csv(OUT / "predictions.csv", parse_dates=["time"])
    metrics = pd.read_csv(OUT / "metrics.csv")
    condition = pd.read_csv(OUT / "conditional_metrics.csv")
    cancel = pd.read_csv(OUT / "cancellation.csv")
    support = pd.read_csv(OUT / "support.csv")
    setup_style()
    pooled = pooled_scores(pred)
    pooled.to_csv(OUT / "pooled_report_metrics.csv", index=False, encoding="utf-8-sig")
    comparison_figure(pred, metrics, pooled)
    timeseries_figure(pred)
    normalization_figure(pred)
    context_figure(condition, "heat")
    context_figure(condition, "temperature")
    rows = []
    for f in FOLDS:
        for g in GROUPS:
            c = metrics[(metrics.fold == f) & (metrics.group == g) & (metrics.model == "constant")].iloc[0]
            p = metrics[(metrics.fold == f) & (metrics.group == g) & (metrics.model == "proportional")].iloc[0]
            rows.append({"평가 기간": DATES[f], "회로군": SHORT[g], "평가 표본": int(p["n"]),
                         "일정값 NMAE (%)": c.nmae_pct, "비례 NMAE (%)": p.nmae_pct,
                         "비례식 평균 편향 (kW)": p.bias_kw,
                         "비례식 R²": p.r2})
    context_cols = ["fold", "group", "context", "bin", "load_band", "n", "n_dates", "sparse",
                    "nmae_pct", "bias_kw", "gain_median", "gain_p05", "gain_p95", "outside_it_support_count"]
    cshow = condition[(condition.model == "proportional") & (condition.load_band == "all") & (condition.group != "total")]
    cells = condition[(condition.model == "proportional") & (condition.group != "total") & (condition.load_band != "all")]
    usable_cells = int((~cells["sparse"]).sum())
    body = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>TUD 펌프 운전 가정 점검</title>
<style>body{{font-family:Arial,'Malgun Gothic',sans-serif;color:#233c49;max-width:1120px;margin:40px auto;padding:0 24px;line-height:1.7}}h1,h2{{color:#173e50}}h1{{border-bottom:3px solid #173e50;padding-bottom:14px}}h2{{margin-top:38px}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}}td,th{{border-bottom:1px solid #dce5eb;padding:9px;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#eef3f6}}img{{max-width:100%;height:auto;margin:16px 0}}.note{{border-left:4px solid #b78632;padding:10px 18px;background:#faf6ed}}.formula{{padding:14px;background:#f2f6f8;font-family:Consolas,monospace}}.scroll{{overflow-x:auto}}summary{{cursor:pointer;font-weight:bold}}a{{color:#2465a2}}small{{color:#607785}}</style>
<h1>TUD 실측자료를 이용한 펌프 운전 가정 점검</h1>
<p>문헌 기반 AIDC 냉각모델의 수식·계수와 기존 계통 결과를 변경하지 않고, TUD 내부에서 <b>IT 부하에 비례하는 펌프 전력 가정</b>의 설명 범위를 확인한 탐색적 분석이다.</p>
<div class="note"><b>검증 대상의 한계:</b> TUD의 실제 회로 냉각열량·유량·양정·효율·공급/환수 온도차를 모두 알 수 없다. 따라서 물리적 수리학식 자체를 검증한 것이 아니라, <b>IT 전력을 냉각부하의 대리변수로 사용한 단순화 가정</b>을 점검했다. 이 결과는 우리 AIDC의 실제 펌프 전력 오차나 냉각계통 전체의 정확도가 아니다.</div>
<h2>1. 직접 대체가 어려웠던 이유와 이번 활용</h2>
<ul><li>TUD는 약 35°C의 HPC 냉각회로와 열회수 경로를 포함한다. 우리 냉수식 냉각·TES 모델과 동일한 설비나 계측 경계가 아니다.</li><li>열회수 전달열은 전체 IT 발열이나 냉동기 처리열량이 아니다. 열회수량을 냉각부하 또는 전력 절감량으로 대입하지 않았다.</li><li>팬·냉동기·열방출설비의 완전한 계측과 유량·대응 환수온도가 부족하다. 펌프 양정, 효율, COP, TES 사양을 TUD에서 확정하지 않았다.</li><li>이번에는 같은 TUD 시설 안에서 IT·펌프 계측을 비교하고, 온도·열회수 상황으로 결과를 구분했다. 원본 1시간 간격을 유지했다.</li></ul>
<h2>2. 자료와 비교 방법</h2>
<p>원본 <code>zih-example-data.xlsx</code>, Sheet1 A1:AN745의 2025년 3월 744개 시간 라벨을 사용했다. IT 4채널(W→MW), IT 냉각회로 펌프 8채널(kW), 회로 온도 4채널(°C), 내부 열회수 전달열 1채널(kWth)을 구분했다. 시간대·순간값/구간평균 정의는 미확인 상태이므로 에너지 적분이나 5분 실측으로의 변환은 하지 않았다.</p>
<p>DLR는 KKR01+04를 합쳐 비교했고, 임의의 IT 분할을 하지 않았다. Capella는 KKR02, Alpha+Barnard는 KKR03으로 대응했다. 이 대응은 제공된 소스 모델의 연결 관계에 근거하며, 회로별 실측 열수지를 입증하지 않는다.</p>
<div class="formula">I₀ = 기준기간 IT 전력의 산술평균<br>P₀ = 기준기간 펌프 전력의 산술평균<br>일정값 가정: P̂ = P₀<br>비례 가정: P̂ = P₀ × (P_IT / I₀)</div>
<p>기울기·절편·지수는 회귀로 최적화하지 않았다. 다만 실측 평균으로 기준 크기를 정규화했으므로 ‘실측값을 전혀 사용하지 않은 무보정 물리모델 검증’은 아니다. I₀·P₀는 정격값이 아니다.</p>
<ul><li>3월 1–12일 기준점 → 13–18일 평가</li><li>3월 1–18일 기준점 → 19–24일 평가</li><li>3월 1–24일 기준점 → 25–31일 평가</li></ul>
<p>평가 구간은 겹치지 않는 총 456개 라벨이다. 전체 3월 자료는 이전 연구에서 이미 확인했으므로 독립적인 신규 검증자료가 아니라 <b>시간 순서를 지킨 탐색적 후속 점검</b>이다.</p>
<h2>3. 회로별·기간별 결과</h2>
<p>NMAE = 평균절대오차(MAE) / 해당 평가구간 실측 펌프 평균 × 100. 편향은 추정값−실측값이다. 작은 NMAE만으로 파형 변동을 잘 추적했다고 판단하지 않으며, 일정값 후보와 회로별 결과를 함께 비교한다.</p>
<p><b>전체 합산 NMAE는 일정값 5.61%에서 비례 가정 4.13%로 낮아졌다.</b> 그러나 비례 가정의 전체 R²는 −0.571이다. 이는 비교 대상인 앞선 기간의 일정값보다는 MAE가 낮아도, 평가기간 자체의 평균을 사용하는 사후 기준보다 제곱오차가 크다는 뜻이다. 평균 대비 오차 4.13%를 ‘95.87% 정확도’나 좋은 변동 추적 성능으로 해석하면 안 된다.</p>
{frame_table(pd.DataFrame(rows))}
<img src="pump_assumption_comparison.png" alt="회로별 및 기간별 가정 비교 오차">
<img src="pump_response_timeseries.png" alt="실측과 일정값 및 비례 가정의 시계열">
<img src="pump_normalized_response.png" alt="기준점으로 정규화한 부하 반응">
<h2>4. 합계 오차 상쇄와 관측범위</h2>
<p>합계는 각 회로의 예측을 합산했다. 회로별 양·음 오차가 서로 상쇄될 수 있으므로, 합계 오차만으로 개별 회로의 비례 가정을 승인할 수 없다. 기준기간 IT 범위를 벗어난 평가 표본도 삭제하지 않고 기록했다.</p>
<p>비례 가정의 합계 오차 상쇄율은 전체 31.83%, 후반 42.75%였다. 후반 Alpha+Barnard에서는 NMAE가 16.42%였고, 168개 중 141개 IT 관측값이 앞선 기준기간 범위 밖이었다. 따라서 해당 오차를 온도나 열회수 영향만으로 설명할 수 없다.</p>
<div class="scroll">{frame_table(cancel)}</div>
<details><summary>입력 관측범위 상세</summary><div class="scroll">{frame_table(support)}</div></details>
<h2>5. 온도·열회수 상황별 확인</h2>
<p>기준기간의 온도·내부 전달열 25%/75% 분위수로 낮음/중간/높음 구간을 고정했다. IT 부하 구간도 기준기간에서 정했다. 펌프 실측값이나 잔차를 보고 유리한 구간을 고르지 않았다. 24개 미만 표본 또는 3개 미만 관측 날짜는 소표본으로 표시하며, 이를 만족해도 시간 자기상관 때문에 독립 표본으로 간주하지 않는다.</p>
<p>온도와 전달열은 같은 시각의 <b>진단용 상황 변수</b>이다. 예측 입력·제어 명령·실제 ON/OFF 상태로 사용하지 않았다. 전달열은 공통 계통 변수이며, 개별 펌프 회로의 냉각열량이 아니다. DLR T01과 T04는 별도로 다뤘다.</p>
<p><b>이번 자료에서 온도·열회수량에 대한 안정적인 공통 보정관계는 확인하지 못했다.</b> 비례 후보의 개별 회로 결과를 IT 부하 구간까지 나눈 {len(cells)}개 비교 셀 중, 관측 수·날짜 수 기준을 충족한 셀은 {usable_cells}개였다. 이 기준은 소표본 경고를 위한 분석 기준이며, 통계적 유의성을 보장하지 않는다.</p>
<ul><li>중반 평가기간에는 열회수 전달열의 낮음 구간 0개, 중간 20개, 높음 124개로 자료가 한쪽에 치우쳤다. 높은 구간에는 앞선 전달열 관측범위 밖 자료도 포함된다.</li><li>후반 DLR에서 높은 전달열 구간은 높은 IT 부하와, 중간 전달열 구간은 낮은 IT 부하와 주로 겹쳤다. 오차 차이를 열회수의 독립적인 영향으로 분리하기 어렵다.</li><li>후반 Alpha+Barnard의 낮은 IT 구간에서는 온도 분류를 바꾸어도 NMAE가 대략 16–17% 수준이었다. 온도로 구분하는 것만으로 단순 비례 가정의 오차가 해소되지 않았다.</li></ul>
<p>개별 회로의 정규화 비율 <code>gain = (P측정/P₀)/(P_IT/I₀)</code>가 1에 가까우면 해당 기준점의 비례 후보와 일치한다. gain의 변화는 경험적 편차이며 펌프 효율, 인과효과 또는 제어 가능한 유연성이 아니다. 합계 예측은 회로별 비례식의 합이므로, CSV에 포함된 총 IT 기준 gain은 기술통계일 뿐 합계 후보의 일치 여부를 뜻하지 않는다. 아래 표와 상황별 그림에서는 개별 회로만 표시했다.</p>
<img src="pump_heat_context.png" alt="열회수 상황별 회로 정규화 반응">
<img src="pump_temperature_context.png" alt="온도 상황별 회로 정규화 반응">
<details open><summary>상황별 비례 가정 결과 (전체 IT 범위)</summary><div class="scroll">{frame_table(cshow, context_cols)}</div></details>
<p>IT 구간까지 함께 분리한 전체 결과와 소표본 표시는 <a href="conditional_metrics.csv">conditional_metrics.csv</a>에 포함했다. 같은 넓은 IT 구간 안에서도 부하·날짜 분포가 다를 수 있으므로 인과적 온도/열회수 효과로 해석하지 않는다.</p>
<h2>6. 연구에 반영할 판단</h2>
<ul><li><b>문헌 수리학식은 유지:</b> 이 분석은 그 물리식을 반증하거나 TUD의 양정·효율을 식별하는 실험이 아니다.</li><li><b>단일 부하 비례 가정의 실측 검증 완료를 주장하지 않음:</b> 회로·기간별 차이와 합계 오차 상쇄를 함께 기록한다.</li><li><b>현 AIDC의 문헌 기반 비례 모델은 명시적 운전 가정:</b> TUD로 계수를 보정하거나 ‘검증된 실제 AIDC 모델’로 승격하지 않는다.</li><li><b>민감도 조건을 별도로 검토:</b> 최소 순환·양정·온도차·효율 변화 등 후보를 문헌에서 정하되, 현재 자료로 특정 운전 방식이나 수치를 확정하지 않는다.</li><li><b>이번 단계에서 변경하지 않은 것:</b> AIDC IT 입력, 냉각 수식·계수, ESS–TES 정격, 계통 공급한도, PCC 상한, 기존 스케줄링 결과. 기존 계통 시나리오 재계산은 하지 않았다.</li></ul>
<h2>7. TUD 활용 이력과 주장 범위</h2>
<table><tr><th>단계</th><th>실제 수행한 활용</th><th>주장하지 않는 내용</th></tr>
<tr><td>계측 경계 검토</td><td>공통 펌프 항목과 대응하지 않는 열회수 경로 분리</td><td>전체 냉각/PCC 계측이 확보됨</td></tr>
<tr><td>이전 경험식 비교</td><td>TUD 내부 IT–펌프 관계와 기간별 차이 분석</td><td>동일 계수를 AIDC에 그대로 적용 가능</td></tr>
<tr><td>이전 이전가정 민감도</td><td>AIDC 기준점에 TUD 상대 반응을 적용한 대안 분석</td><td>실측으로 AIDC 펌프가 검증됨</td></tr>
<tr><td>문헌 기반 새 모델</td><td>펌프 소비전력 비율 비교 및 별도 외기온도 시나리오</td><td>TUD로 새 모델을 보정함</td></tr>
<tr><td>이번 단계</td><td>기울기 회귀 없이 일정값/비례 가정을 비교하고 온도·전달열 상황별 진단</td><td>온도/열회수의 인과효과, 펌프 유연성 또는 전체 냉각 정확도</td></tr></table>
<blockquote>문헌 기반 냉각모델을 유지하면서, TUD 실측자료를 이용해 비교 가능한 펌프 계통의 부하 반응과 운전 가정의 적용 범위를 점검하였다. 전체 합계뿐 아니라 회로별·기간별 오차와 운전 상황을 확인하였으며, 계측 경계의 차이와 유압 계측의 부재로 인해 AIDC 모델 계수를 직접 보정하지 않았다.</blockquote>
<h2>8. 출처와 재현</h2>
<p>수리학식·열량–유량 변환의 출처는 기존 문헌 기반 모델의 [4], [46], [48], [50] 기록을 따른다. 고정 양정·효율·온도차와 IT를 냉각부하 대리변수로 사용하는 조건은 별도 가정이다. 새로운 문헌이나 제조사 사양을 추가로 채택하지 않았다.</p>
<ul><li><a href="../../../outputs/ACS_HPC_dataset/zih-example-data.xlsx">TUD 원본 워크북</a></li><li><a href="../../experiments/tud_measurement_boundary_v1/channel_map.json">계측 경계·단위·누락 항목</a></li><li><a href="../../configs/pcc_cooling_literature_v1.json">현재 냉각모델의 문헌·가정 구분</a></li><li><a href="audit.json">입출력·원본 및 기준모델 보존 검증</a></li><li><a href="summary.json">분석 요약</a> / <a href="metrics.csv">회로·기간별 수치</a> / <a href="normalization_refs.csv">기준점</a> / <a href="context_thresholds.csv">상황 구간 경계</a> / <a href="load_thresholds.csv">IT 구간 경계</a></li></ul>
<small>단계 1의 독립된 진단 결과. 원본 자료와 기존 모델을 수정하지 않음. Git 업로드를 수행하지 않음.</small>
</html>"""
    (OUT / "report_ko.html").write_text(body, encoding="utf-8")
    artifacts = ["report_ko.html", "pump_assumption_comparison.png", "pump_response_timeseries.png", "pump_normalized_response.png",
                 "pump_heat_context.png", "pump_temperature_context.png"]
    manifest = {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in artifacts}
    (OUT / "report_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(OUT / "report_ko.html")


if __name__ == "__main__":
    main()
