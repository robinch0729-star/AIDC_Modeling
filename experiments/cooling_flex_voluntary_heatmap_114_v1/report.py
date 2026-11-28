"""Render actual continuous-quantity voluntary-service optimizations.

No simulation is performed here.  Require all 30 unique completed combinations;
never fill missing cells with the former discrete-quantity preview.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import dump, sha


HERE = Path(__file__).resolve().parent
HOURS = tuple(range(14, 20))
PRICES = (150, 114, 30, 20, 0)
INK = "#183C50"
MUTED = "#526775"


def load_cases(out: Path) -> pd.DataFrame:
    rows = pd.read_csv(out / "comparison.csv")
    needed = {"case", "start_hour", "reward_krw_per_kwh", "accepted_mw",
              "credited_kwh", "revenue_krw", "additional_total_krw",
              "additional_net_profit_krw", "status"}
    if not needed.issubset(rows.columns):
        raise ValueError(f"Missing comparison columns: {needed - set(rows.columns)}")
    coordinates = set(zip(rows.start_hour, rows.reward_krw_per_kwh))
    expected = {(h, p) for h in HOURS for p in PRICES}
    if (len(rows) != 30 or coordinates != expected
            or rows.duplicated(["start_hour", "reward_krw_per_kwh"]).any()):
        raise ValueError("All 30 unique, actually optimized cells are required")
    numeric = ["accepted_mw", "credited_kwh", "revenue_krw",
               "additional_total_krw", "additional_net_profit_krw"]
    if not np.isfinite(rows[numeric].to_numpy(float)).all():
        raise ValueError("Do not plot unresolved or nonfinite optimizations as zeros")
    if not rows.accepted_mw.between(-1e-7, 1 + 1e-7).all():
        raise ValueError("Selected power outside the 0–1 MW service range")
    np.testing.assert_allclose(rows.credited_kwh, rows.accepted_mw * 1000,
                               atol=1e-4, rtol=0)
    np.testing.assert_allclose(rows.revenue_krw,
                               rows.credited_kwh * rows.reward_krw_per_kwh,
                               atol=.02, rtol=0)
    np.testing.assert_allclose(rows.additional_net_profit_krw,
                               rows.revenue_krw - rows.additional_total_krw,
                               atol=.02, rtol=0)
    if (rows.additional_net_profit_krw < -.02).any():
        raise ValueError("Voluntary outcome is worse than its refusal option")
    return rows


def _panel(ax, rows: pd.DataFrame, field: str, title: str):
    lookup = {(int(r.start_hour), float(r.reward_krw_per_kwh)): getattr(r, field)
              for r in rows.itertuples(index=False)}
    power = field == "accepted_mw"
    maximum = 1. if power else max(1., float(rows[field].max()))
    norm = Normalize(vmin=0, vmax=maximum)
    cmap = plt.get_cmap("Blues" if power else "Greens")
    for y, price in enumerate(PRICES):
        for x, hour in enumerate(HOURS):
            value = float(lookup[hour, price])
            shown = max(0., value)
            fill = cmap(norm(shown))
            ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=fill,
                                   edgecolor="white", linewidth=2))
            luminance = .2126*fill[0] + .7152*fill[1] + .0722*fill[2]
            label = f"{shown:.3f}" if power else f"{shown:,.0f}"
            ax.text(x, y, label, ha="center", va="center", fontsize=13,
                    color="white" if luminance < .5 else INK, weight="bold")
    ax.set_xlim(-.5, 5.5)
    ax.set_ylim(4.5, -.5)
    ax.set_title(title, loc="left", fontsize=16, weight="bold", color=INK, pad=17)
    ax.set_xticks(range(6), [f"{h:02d}–{h+1:02d}" for h in HOURS])
    ax.set_yticks(range(5), [str(p) for p in PRICES])
    reference_row = PRICES.index(114)
    ax.add_patch(Rectangle((-.5, reference_row-.5), 6, 1, facecolor="none",
                           edgecolor=INK, linewidth=1.8, zorder=4, clip_on=False))
    ax.get_yticklabels()[reference_row].set_weight("bold")
    ax.set_xlabel("Delivery window (simulated KST, May 14)", labelpad=13)
    ax.set_ylabel("Offered compensation (KRW/kWh)", labelpad=12)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ScalarMappable(norm=norm, cmap=cmap)


def _save(fig, destination: Path, name: str) -> list[Path]:
    paths = []
    for extension in ("png", "svg"):
        path = destination / f"{name}.{extension}"
        fig.savefig(path, dpi=240, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def _table(rows: pd.DataFrame, field: str, decimals: int) -> str:
    lookup = {(int(r.start_hour), float(r.reward_krw_per_kwh)): getattr(r, field)
              for r in rows.itertuples(index=False)}
    lines = ["| 보상단가 (원/kWh) | " + " | ".join(f"{h}–{h+1}시" for h in HOURS) + " |",
             "|---:" + "|---:"*6 + "|"]
    for p in PRICES:
        values = [f"{max(0., lookup[h, p]):,.{decimals}f}" for h in HOURS]
        lines.append(f"| {p} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def _write_report(out: Path, rows: pd.DataFrame) -> Path:
    setup = json.loads((out / "setup.json").read_text(encoding="utf-8"))
    cfg = setup.get("config", {})
    baseline = cfg.get("baseline_dir", "See setup.json")
    notice = cfg.get("notice_timestamp_kst", "2026-05-13T13:30:00+09:00")
    sample = rows[(rows.start_hour == 18) & (rows.reward_krw_per_kwh == 114)].iloc[0]
    reference = rows[rows.reward_krw_per_kwh == 114].sort_values("start_hour")
    reference_table = [
        "| 요청 시간 | 선택 감축량 (MW) | 보상금 (원) | 추가 운전비 (원) | 추가 순이익 (원) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in reference.itertuples(index=False):
        reference_table.append(
            f"| {int(r.start_hour)}–{int(r.start_hour)+1}시 | {r.accepted_mw:.3f} | "
            f"{max(0., r.revenue_krw):,.0f} | {max(0., r.additional_total_krw):,.0f} | "
            f"{max(0., r.additional_net_profit_krw):,.0f} |")
    plateau = rows[rows.reward_krw_per_kwh == 150].set_index("start_hour")
    lines = [
        "# 7. 보상단가에 따라 참여 여부와 감축량을 선택하도록 최적화",
        "",
        "## 모델 구성",
        "",
        r"\[\min\left(C_{\mathrm{energy}}+C_{\mathrm{demand}}+C_{\mathrm{deg}}-R_{\mathrm{flex}}\right)\]",
        "",
        r"\[R_{\mathrm{flex}}=\pi\,q\,1000\,T,\qquad 0\le q\le1\ \mathrm{MW}\]",
        "",
        "- C_energy: 전력량요금, C_demand: 조건부 기본요금, C_deg: ESS 방전 열화비, R_flex: 유연성 보상수익.",
        "- π: 보상단가(원/kWh), q: 선택 감축량(MW), T: 제공시간(현재 1시간).",
        "",
        "- 14–20시의 6개 1시간 구간과 0·20·30·114·150원/kWh를 조합한 30개 독립 최적화.",
        "- 제공량은 이전의 0.25 MW 간격 후보 중 선택하지 않고, 0–1 MW의 연속 변수로 결정.",
        "- 선택된 제공량은 해당 1시간의 모든 5분 구간에서 유지하는 약정 감축전력. 요청보다 더 줄인 부분은 추가 보상하지 않음.",
        "- AIDC는 미참여(0 MW)할 수 있으며, 보상금을 뺀 총비용이 가장 작아지는 운전계획을 선택.",
        "- 추가 순이익 = 보상금 − (서비스 운전비 − 고정된 무보상 기준 운전비). 준비 충전·사후 복구까지 전체 기간 비용으로 비교.",
        "- 이익이 동일한 경우 적게 제공하는 선택 규칙을 사용하고, 이익이 없는 경우 미참여.",
        "- 기준 보상단가를 기존 75원/kWh에서 114원/kWh로 변경. UKPN Willesden Grid의 £60/MWh에 고정 환산계수 1,900원/£를 적용한 연구 입력값이며, 국내 정산단가를 뜻하지 않음.",
        "- 가격 참고 계약은 Long-Term Utilisation이며, 유지한 전일 13:30 통지는 별도의 실험 조건. 같은 상품의 운영규칙이라고 주장하지 않음.",
        "",
        "## 유지한 조건",
        "",
        f"- 기준계획: [기존 무보상 경제운전]({(ROOT / baseline / 'schedule_and_ac_5min.csv').as_posix()}).",
        f"- 통지: `{notice}`. 통지 이전의 ESS·TES 운전과 저장상태는 기준계획 그대로 고정.",
        "- 전력량요금 + 조건부 기본요금 + ESS 방전 열화비 21원/kWh − 유연성 보상금.",
        "- 외부 청구 하한 F=0은 5일 자료의 조건부 피크평가 가정이며 실제 수용가 청구서가 아님.",
        "- IT 부하·계통·저장장치 사양·PCC 상한과 종료 SOC 조건을 유지. 통지 이후 부하·요금은 정확히 안다고 가정.",
        "",
        "## 기준 보상단가 114원/kWh 결과",
        "",
        "\n".join(reference_table),
        "",
        "- 표의 추가 운전비는 해당 1시간만의 비용이 아니라, 사전 준비와 사후 복구를 포함한 약 5일 전체 운전비의 증가분.",
        "- 추가 순이익은 무보상 경제운전 대비 서비스 요청 한 건으로 늘어난 이익. 기존 자체 경제운전 절감액과는 별개.",
        "",
        "## 선택 감축량 (MW)",
        "",
        _table(rows, "accepted_mw", 3),
        "",
        "## 추가 순이익 (원)",
        "",
        _table(rows, "additional_net_profit_krw", 0),
        "",
        "## 이번 결과의 의미",
        "",
        "- 14–15시는 보상단가를 높여도 선택량이 0 MW. 저장장치의 낙관적인 출력만 보아도 해당 시간 안에 추가 감축여유가 0인 5분 구간이 있어, 1시간 내내 일정량을 추가 감축하는 상품을 제공할 수 없음.",
        "- 15–16시와 16–17시는 20원/kWh 이상에서 1 MW를 선택. 같은 요금 시간대 안에서 기존 방전 시점을 재배치하면서 전체 운전비를 거의 늘리지 않을 수 있었기 때문이며, 기존 계획에 이미 있던 감축을 중복 보상한 것이 아님.",
        f"- 17–18시는 최대 약 {plateau.loc[17, 'accepted_mw']:.3f} MW, 18–19시는 약 {plateau.loc[18, 'accepted_mw']:.3f} MW, 19–20시는 약 {plateau.loc[19, 'accepted_mw']:.3f} MW에서 선택량이 포화. 보상단가가 증가해도 설비의 순간 출력 여유가 더 커지지는 않음.",
        "- 18–20시는 20원/kWh에서 미참여하지만 30원/kWh부터 참여. 제공에 필요한 약 23.70원/kWh의 추가 비용보다 보상이 커지면 선택이 달라짐.",
        f"- 예: 18–19시, 114원/kWh에서는 {sample.accepted_mw:.3f} MW를 약정하고, 보상금 {sample.revenue_krw:,.0f}원에서 추가 운전비 {sample.additional_total_krw:,.0f}원을 뺀 약 {sample.additional_net_profit_krw:,.0f}원이 남음.",
        "- 114원/kWh는 이번 조건의 제공 비용보다 충분히 높지만, 더 높은 보상이 반드시 더 큰 감축량을 만들지는 않음. 시간대별 출력·저장상태·복구 조건이 선택량에 함께 작용함.",
        "",
        "## 해석 시 주의할 점",
        "",
        "- 셀 하나는 독립된 서비스 요청 1건의 결과. 여러 셀의 제공량·수익을 합산하면 안 됨.",
        "- 0 MW는 선택한 결과가 미참여라는 뜻. 그것만으로 물리적으로 감축 불가능한지, 보상이 부족한지 구분할 수 없음.",
        "- 기존 히트맵의 ×는 시험한 특정 제공량이 불가능했다는 뜻. 그보다 작은 연속 감축량까지 모두 불가능했다는 뜻이 아님.",
        "- 보상단가는 외부에서 제시한 연구 시나리오. 시장가격이나 DSO의 지불의향을 추정한 결과가 아님.",
        "- 기본요금은 한 번의 조건부 월 기본요금 효과를 포함하므로 5일 결과를 단순히 월·연 수익으로 환산하지 않음.",
        "- 금액과 MW 표시는 반올림했으며 원본 수치는 comparison.csv와 각 사례 파일에 보존.",
        "",
        "## Figure",
        "",
        f"![보상단가별 선택 감축량 및 추가 순이익]({(out / 'figures' / 'voluntary_flexibility_heatmaps.png').as_posix()})",
        "",
    ]
    target = out / "report.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def render(out: Path) -> list[Path]:
    rows = load_cases(out)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "svg.fonttype": "none",
                         "pdf.fonttype": 42})
    destination = out / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    fig = plt.figure(figsize=(16, 8.3), facecolor="white")
    fig.text(.075, .94, "32 MVA: voluntary flexibility response", fontsize=23,
             weight="bold", color=INK)
    fig.text(.075, .895,
             "Continuous choice: 0–1 MW | One-hour firm delivery | 30 independent price–time optimizations",
             fontsize=12, color=MUTED)
    fig.text(.075, .85,
             "Same baseline and day-ahead 13:30 notice | Outlined row: reference price 114 KRW/kWh",
             fontsize=12, color=MUTED)
    specs = [("accepted_mw", "(a) Selected reduction (MW)", "Blues"),
             ("additional_net_profit_krw", "(b) Additional net profit (KRW)", "Greens")]
    for i, (field, title, _) in enumerate(specs):
        ax = fig.add_axes([.075 + i*.485, .30, .385, .45])
        mappable = _panel(ax, rows, field, title)
        cax = fig.add_axes([.075 + i*.485, .19, .385, .012])
        cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(length=0, pad=5, labelsize=10)
        if field == "accepted_mw":
            cbar.set_ticks([0, .25, .5, .75, 1])
        else:
            cbar.ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    fig.text(.075, .105,
             "Net profit = compensation minus additional full-period cost. Zero selected MW means nonparticipation.",
             fontsize=11, color=INK)
    fig.text(.075, .065,
             "Each cell is a separate event, not a cumulative schedule. Equal-profit ties prefer less service; zero profit prefers refusal.",
             fontsize=10.2, color=MUTED)
    fig.text(.075, .03,
             "F = 0 is a conditional billing assumption; post-notice forecasts are perfect. Prices are scenario inputs, not market estimates.",
             fontsize=10.2, color=MUTED)
    paths += _save(fig, destination, "voluntary_flexibility_heatmaps")
    for field, title, _ in specs:
        fig = plt.figure(figsize=(11.8, 7.6), facecolor="white")
        fig.text(.12, .94, "32 MVA: voluntary flexibility response", fontsize=21,
                 weight="bold", color=INK)
        fig.text(.12, .885,
                 "0–1 MW continuous choice | One-hour firm delivery | Same baseline and notice",
                 fontsize=11.3, color=MUTED)
        ax = fig.add_axes([.12, .275, .70, .49])
        mappable = _panel(ax, rows, field, title)
        cax = fig.add_axes([.855, .275, .022, .49])
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(length=0, pad=6)
        cbar.set_label("MW" if field == "accepted_mw" else "KRW", labelpad=10)
        cbar.ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.2f}" if field == "accepted_mw" else "{x:,.0f}"))
        fig.text(.12, .13, "0 MW = nonparticipation. Every cell is an independent event; do not sum cells.",
                 fontsize=11, color=INK)
        fig.text(.12, .085,
                 "Net profit = compensation minus full-period additional energy, conditional demand and ESS wear costs.",
                 fontsize=10, color=MUTED)
        fig.text(.12, .045,
                 "F = 0 conditional billing floor; perfect post-notice forecasts. No forced service; maximum commitment 1 MW.",
                 fontsize=10, color=MUTED)
        name = "voluntary_selected_reduction" if field == "accepted_mw" else "voluntary_additional_net_profit"
        paths += _save(fig, destination, name)
    paths.append(_write_report(out, rows))
    dump(out / "output_manifest.json", {
        p.relative_to(out).as_posix(): sha(p)
        for p in out.rglob("*") if p.is_file() and p.name != "output_manifest.json"
    })
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / HERE.name)
    for path in render(parser.parse_args().out.resolve()):
        print(path)
