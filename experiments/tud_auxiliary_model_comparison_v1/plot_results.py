"""Plot the TUD hourly auxiliary-power comparison without modifying inputs.

Run after the comparison runner has written metrics.csv,
heldout_predictions.csv, selected_models.json, and analysis_data.csv.
"""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import dates as mdates
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "tud_auxiliary_model_comparison_v1"
TARGETS = [
    ("rack_loop_pumps_kw", "IT 냉각회로 펌프 · 8채널"),
    ("rejection_loop_pumps_kw", "공통 열방출계통 펌프 · 6채널"),
    ("rejection_equipment_kw", "제공된 열방출설비(RKW) · 2채널"),
]
MODELS = ["constant", "it_linear", "it_ambient", "diagnostic_hp"]
LABELS = {
    "constant": "일정값",
    "it_linear": "IT 부하",
    "it_ambient": "IT·외기",
    "diagnostic_hp": "열회수 정보 추가 (진단)",
}
COLORS = {"constant": "#2B6BA6", "it_linear": "#29867C",
          "it_ambient": "#D07B37", "diagnostic_hp": "#88729A"}
NAVY, MUTED, GRID = "#183C4B", "#627887", "#E3E9EE"
START = pd.Timestamp("2025-03-01")
VALID = pd.Timestamp("2025-03-19")
TEST = pd.Timestamp("2025-03-25")
END = pd.Timestamp("2025-04-01")


def configure():
    for name in ("malgun.ttf", "malgunbd.ttf"):
        font_manager.fontManager.addfont(str(Path("C:/Windows/Fonts") / name))
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False,
        "font.size": 10.5, "axes.labelcolor": MUTED, "text.color": NAVY,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "svg.fonttype": "path", "savefig.facecolor": "white",
    })


def datetime_column(frame):
    frame = frame.copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_localize(None)
    return frame


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.grid(axis="x", color="#F0F3F5", linewidth=.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#A1B0BA")
        ax.spines[side].set_linewidth(.8)
    ax.tick_params(length=3, width=.6)


def heading(fig, title, subtitle):
    fig.text(.07, .959, title, fontsize=21, fontweight="bold", color=NAVY)
    fig.text(.07, .922, subtitle, fontsize=11.6, color=MUTED)


def footers(fig, first, second):
    fig.text(.07, .052, first, fontsize=10.5, color=MUTED)
    fig.text(.07, .026, second, fontsize=10.5, color=MUTED)


def save(fig, name):
    for ext in ("png", "svg"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, dpi=180)
        print(path)
    plt.close(fig)


def comparison(metrics):
    fig, axes = plt.subplots(3, 2, figsize=(15.0, 10.5),
                             gridspec_kw={"left": .235, "right": .955,
                                          "bottom": .13, "top": .805,
                                          "hspace": .60, "wspace": .20})
    heading(fig, "TUD 부대전력 모델 비교: 시간 구간을 나눈 평가",
            "검증: 3월 19–24일 (학습 1–18일)  |  최종 평가: 3월 25–31일 (1–24일로 재적합)")
    fig.text(.235, .853, "검증 구간", fontsize=15, fontweight="bold")
    fig.text(.63, .853, "최종 평가 구간", fontsize=15, fontweight="bold")
    for row, (target, title) in enumerate(TARGETS):
        subset = metrics.loc[metrics.target.eq(target)]
        xmax = max(float(subset.mae_kw.max()) * 1.20, .01)
        for col, split in enumerate(("validation", "test")):
            ax = axes[row, col]
            style(ax)
            data = subset.loc[subset.split.eq(split)].set_index("model")
            missing = set(MODELS) - set(data.index)
            if missing:
                raise ValueError(f"Missing {target}/{split} models: {missing}")
            y = np.arange(4)
            values = [float(data.loc[m, "mae_kw"]) for m in MODELS]
            bars = ax.barh(y, values, height=.61,
                           color=[COLORS[m] for m in MODELS], edgecolor="none")
            bars[-1].set_hatch("///")
            bars[-1].set_edgecolor("#635374")
            bars[-1].set_linewidth(.7)
            ax.axhline(2.5, color="#C8D1D8", linewidth=.8, linestyle="--")
            for yi, value in zip(y, values):
                ax.text(value + xmax * .018, yi, f"{value:.3f}",
                        va="center", fontsize=10, color=NAVY)
            ax.set_yticks(y, [LABELS[m] for m in MODELS] if col == 0 else [])
            ax.invert_yaxis()
            ax.set_xlim(0, xmax)
            ax.set_xlabel("평균 절대오차 MAE (kW) · 낮을수록 좋음", fontsize=10)
            ax.set_title(title if col == 0 else "동일한 설비 전력 경계", loc="left",
                         fontsize=12, fontweight="bold", pad=10)
    footers(fig,
            "줄무늬 막대: 동시점 히트펌프 전력을 추가한 진단모델. 미래 예측 성능이나 제어 가능한 유연성의 증거가 아님.",
            "RKW는 일부 설비만 계측한 2채널 합이며 원자료의 부호를 유지함. 현장 간 계수 이전·기존 AIDC 모델 변경은 수행하지 않음.")
    save(fig, "model_comparison")


def profiles(predictions):
    fig, axes = plt.subplots(3, 1, figsize=(15.0, 10.5),
                             gridspec_kw={"left": .09, "right": .965,
                                          "bottom": .14, "top": .795,
                                          "hspace": .55})
    heading(fig, "최종 평가 구간: 관측 부대전력과 설명모델의 비교",
            "2025년 3월 25–31일 · 모델은 3월 1–24일 자료로 재적합 · 시간 단위 기록")
    data = predictions.loc[(predictions.time >= TEST) & (predictions.time < END)]
    handles = []
    for row, (target, title) in enumerate(TARGETS):
        ax = axes[row]
        style(ax)
        subset = data.loc[data.target.eq(target)]
        obs = subset[["time", "observed_kw"]].drop_duplicates().sort_values("time")
        if obs.time.duplicated().any():
            raise ValueError(f"Inconsistent observations at repeated timestamps: {target}")
        h, = ax.plot(obs.time, obs.observed_kw, color="#263E4D", lw=1.65,
                     label="관측값", zorder=4)
        if row == 0:
            handles.append(h)
        for model in MODELS:
            fit = subset.loc[subset.model.eq(model)].sort_values("time")
            if fit.empty:
                raise ValueError(f"Missing heldout predictions: {target}/{model}")
            h, = ax.plot(fit.time, fit.predicted_kw, color=COLORS[model],
                         lw=1.05 if model != "diagnostic_hp" else 1.15,
                         ls="--" if model == "diagnostic_hp" else "-",
                         alpha=.92, label=LABELS[model])
            if row == 0:
                handles.append(h)
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=11)
        if target == "rejection_equipment_kw":
            ax.text(1.0, 1.075, "음수 예측 구간 포함 · 물리적 타당성 미확인",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=10.5, color="#95683D")
        ax.set_ylabel("전력 (kW)", fontsize=11)
        ax.set_xlim(TEST, END)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        if row == 2:
            ax.set_xlabel("기록 시각 (엑셀 시각 기준)")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.085, .884),
               ncol=5, frameon=False, fontsize=10.5, handlelength=2.4,
               columnspacing=1.7)
    footers(fig,
            "이 그림은 관측 IT·외기 등으로 같은 시점의 부대전력을 설명한 결과이며, 미래 입력을 예측한 시계열 예측 검증은 아님.",
            "RKW는 부분 계측·원부호 유지. 열회수 정보를 추가한 점선은 진단용이며, 현재 AIDC 시설로의 직접 계수 이전을 의미하지 않음.")
    save(fig, "heldout_profiles")


def regimes(data):
    fig, axes = plt.subplots(3, 1, figsize=(15.0, 10.5),
                             gridspec_kw={"left": .09, "right": .965,
                                          "bottom": .14, "top": .795,
                                          "hspace": .55})
    heading(fig, "TUD 관측 기간과 운전 조건의 변화",
            "2025년 3월 · 744개 시간 기록 · 시간대와 평균/순간 표본의 정의는 미확정")
    spans = [(START, VALID, "#EAF2FA", "학습 · 3/1–18"),
             (VALID, TEST, "#EDF3EC", "검증 · 3/19–24"),
             (TEST, END, "#FCF0E2", "최종 평가 · 3/25–31")]
    series = [("it_mw", "IT 랙·클러스터 전력 합", "전력 (MW)", "#2B6BA6"),
              ("ambient_c", "외기온도", "온도 (°C)", "#29867C"),
              ("hp_power_kw", "열회수 히트펌프 전력 합", "전력 (kW)", "#AD6A36")]
    data = data.sort_values("time")
    for ax, (column, title, unit, color) in zip(axes, series):
        for start, end, shade, label in spans:
            ax.axvspan(start, end, facecolor=shade, edgecolor="none", zorder=0)
        style(ax)
        ax.plot(data.time, data[column], color=color, lw=1.25)
        ax.axvline(VALID, color="#8495A1", linestyle="--", linewidth=.85)
        ax.axvline(TEST, color="#8495A1", linestyle="--", linewidth=.85)
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=11)
        ax.set_ylabel(unit)
        ax.set_xlim(START, END)
        ax.set_xticks([pd.Timestamp(f"2025-03-{d:02d}") for d in [1, 7, 13, 19, 25, 31]])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    axes[-1].set_xlabel("기록 시각 (엑셀 시각 기준)")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#C9D3DA", label=label)
                        for _, _, c, label in spans],
               loc="upper left", bbox_to_anchor=(.085, .884), ncol=3,
               frameon=False, fontsize=11.5, columnspacing=3.4)
    footers(fig,
            "시간 순서대로 분할해 운전 조건 변화에 대한 일반화 가능성을 확인함. 최종 평가 모델은 3/1–24 자료로 재적합.",
            "히트펌프 전력은 관측된 열회수 운전의 진단 정보이며, 제어 명령·검증된 on/off 상태·5분 동특성을 뜻하지 않음.")
    save(fig, "data_regimes")


def main():
    configure()
    required = ["metrics.csv", "heldout_predictions.csv", "selected_models.json", "analysis_data.csv"]
    for name in required:
        if not (OUT / name).is_file():
            raise FileNotFoundError(f"Run the comparison first: {OUT / name}")
    metrics = pd.read_csv(OUT / "metrics.csv")
    predictions = datetime_column(pd.read_csv(OUT / "heldout_predictions.csv"))
    data = datetime_column(pd.read_csv(OUT / "analysis_data.csv"))
    selections = json.loads((OUT / "selected_models.json").read_text(encoding="utf-8"))
    assert selections, "Expected selected-model metadata"
    comparison(metrics)
    profiles(predictions)
    regimes(data)


if __name__ == "__main__":
    main()
