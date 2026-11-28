"""Slide-ready figure of the audited 28 MW-floor voluntary-service schedule.

Plot only: no scheduling, AC replay, or input files are changed. Contributions
are signed differences from the frozen no-service schedule, not gross output.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/cooling_billing_flex_wear21_v1"
OUT = SOURCE / "figures"
NAVY, INK, GREY = "#18374E", "#415562", "#87959E"
BLUE, GREEN, ORANGE, RED, PURPLE = "#2465A5", "#218B77", "#CE6627", "#BC4C36", "#88549C"
DASH = (0, (6, 3))
DT = 5 / 60


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def style(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#A7B4BC")
        ax.spines[edge].set_linewidth(.7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7EB", linewidth=.7)
    ax.tick_params(length=0, pad=5, labelsize=11, colors=INK)
    ax.set_ylabel(ylabel, fontsize=11, color=INK, labelpad=8)


def main():
    setup = read_json(SOURCE / "setup.json")
    summary = read_json(SOURCE / "voluntary_30/summary.json")
    service = pd.read_csv(SOURCE / "voluntary_30/schedule_and_ac_5min.csv")
    baseline = pd.read_csv(ROOT / setup["config"]["baseline_dir"] / "schedule_and_ac_5min.csv")
    event = setup["event"]
    j, k = event["start_index"], event["end_index_exclusive"]
    time = pd.DatetimeIndex(pd.to_datetime(service.tariff_timestamp_kst))
    start, end = pd.Timestamp(event["start_kst"]), pd.Timestamp(event["end_kst"])
    assert summary["all_passed"] and summary["selected_branch"] == "participation"
    assert summary["grid"]["violation_intervals"] == summary["grid"]["unresolved_intervals"] == 0
    assert len(service) == len(baseline) == summary["grid"]["intervals"]
    assert np.array_equal(service.tariff_timestamp_kst, baseline.tariff_timestamp_kst)
    assert time[j] == start and time[k] == end and k - j == 12
    np.testing.assert_allclose(np.diff(time.asi8) / 3.6e12, DT, atol=1e-10)
    np.testing.assert_allclose(service.baseline_pcc_mw, baseline.pcc_reconstructed_mw, atol=1e-8)
    np.testing.assert_allclose(service.pcc_upper_mw, baseline.pcc_upper_mw, atol=1e-8)
    reduction = baseline.pcc_reconstructed_mw - service.pcc_reconstructed_mw
    ess = service.additional_ess_contribution_mw
    tes = service.additional_tes_contribution_mw_at_pcc
    np.testing.assert_allclose(ess + tes, reduction, atol=1e-8)
    np.testing.assert_allclose(reduction.iloc[j:k], summary["accepted_mw"], atol=1e-8)
    contributions = np.array([ess.iloc[j:k].sum(), tes.iloc[j:k].sum(), reduction.iloc[j:k].sum()]) * DT * 1000
    np.testing.assert_allclose(contributions, [summary["ess_additional_event_kwh_at_pcc"],
                               summary["tes_additional_event_kwh_at_pcc"],
                               summary["actual_event_reduction_kwh"]], atol=1e-6)
    assert contributions[0] < 0 < contributions[1]
    assert abs(summary["additional_demand_krw"]) < 1e-6

    plt.rcParams.update({"font.family": "Malgun Gothic", "svg.fonttype": "path",
                         "axes.unicode_minus": False, "text.color": NAVY,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(.057, .953, "기본요금 반영 기준선 대비 0.5 MW 유연성 제공", fontsize=24, weight="bold", va="top")
    fig.text(.057, .902, "상위계통 한도 32 MVA  |  외부 과금 하한 28 MW  |  보상 30원/kWh  |  ESS 방전 열화비 21원/kWh", fontsize=13, color=INK)
    fig.text(.057, .858, "5/14 18:30–19:30 KST · 12개 구간 모두 0.5 MW 감축", fontsize=13, weight="bold", color=GREEN)
    fig.text(.575, .858, "추가 운영비 11,850원 → 보상 15,000원 → 순이득 3,150원", fontsize=12, weight="bold")

    fig.text(.057, .808, "(a) PCC 수전전력: 기준선 · 서비스 · 물리적 상한", fontsize=14, weight="bold")
    a = fig.add_axes([.065, .498, .577, .239])
    style(a, "PCC 수전전력 (MW)")
    left = pd.Timestamp("2026-05-14 14:00:00+09:00")
    right = pd.Timestamp("2026-05-14 22:00:00+09:00")
    window = (time >= left) & (time <= right)
    a.axvspan(start, end, color="#E5EEE7", alpha=.85, linewidth=0, zorder=0)
    a.step(time[window], baseline.pcc_reconstructed_mw[window], where="post", color=NAVY,
           linewidth=1.65, linestyle=DASH, label="고정 기준선 (서비스 없음)")
    a.step(time[window], service.pcc_reconstructed_mw[window], where="post", color=GREEN,
           linewidth=2.0, label="자발적 서비스 운전")
    a.step(time[window], service.pcc_upper_mw[window], where="post", color=RED,
           linewidth=1.55, linestyle=(0, (3, 2)), label="PCC 물리적 수전 상한")
    target = baseline.pcc_reconstructed_mw.iloc[j:k].to_numpy() - summary["accepted_mw"]
    a.step(time[j:k + 1], np.r_[target, target[-1]], where="post", color=PURPLE,
           linewidth=2.25, linestyle=(0, (1, 1.7)), label="기준선 - 0.5 MW (이벤트 중)")
    a.set_xlim(left, right)
    a.set_ylim(24, 29.85)
    a.set_yticks([24, 25, 26, 27, 28, 29])
    a.xaxis.set_major_locator(mdates.HourLocator(interval=2, tz=time.tz))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=time.tz))
    a.set_xlabel("2026년 5월 14일 (KST) · 음영: 18:30–19:30 이벤트", fontsize=11, labelpad=7)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.025, 1, .10), ncol=2, frameon=False,
             fontsize=10.2, mode="expand", borderaxespad=0, handlelength=2.9, columnspacing=.8)

    fig.text(.716, .808, "(b) 이벤트 순증 감축량", fontsize=14, weight="bold")
    fig.text(.716, .771, "PCC 전력환산 · 1시간 누계", fontsize=11, color=INK)
    b = fig.add_axes([.732, .498, .222, .239])
    style(b, "기준선 대비 (kWh)")
    b.axhline(0, color=INK, linewidth=.9)
    b.bar(np.arange(3), contributions, width=.62, color=[BLUE, ORANGE, GREEN], zorder=3)
    b.set_xticks(np.arange(3), ["ESS", "TES", "합계"])
    b.set_ylim(-165, 715)
    b.set_yticks([0, 200, 400, 600])
    for idx, value in enumerate(contributions):
        b.text(idx, value + (18 if value >= 0 else -18), f"{value:+.1f}" if idx < 2 else f"{value:.1f}",
               ha="center", va="bottom" if value >= 0 else "top", fontsize=13, weight="bold")
    b.text(2, 260, "0.5 MW\n× 1 h", ha="center", va="center", color="white", fontsize=12, weight="bold")
    fig.text(.716, .447, "ESS 음수 = 기준선보다 방전 감소", fontsize=10.6, color=INK)

    fig.text(.057, .400, "(c) 5일 전체 SOC: 사전 준비와 이벤트 후 복구를 포함", fontsize=14, weight="bold")
    c = fig.add_axes([.065, .156, .889, .179])
    style(c, "SOC (%)")
    state_time = time.append(pd.DatetimeIndex([time[-1] + pd.Timedelta(minutes=5)]))
    c.axvspan(start, end, color="#DCE9DE", linewidth=0, zorder=0)
    for storage, color in (("ess", BLUE), ("tes", ORANGE)):
        for data, service_case in ((service, True), (baseline, False)):
            state_start = data[f"{storage}_soc_start"].to_numpy()
            state_end = data[f"{storage}_soc_end"].to_numpy()
            np.testing.assert_allclose(state_start[1:], state_end[:-1], atol=1e-7)
            np.testing.assert_allclose([state_start[0], state_end[-1]], [.5, .5], atol=1e-7)
            c.plot(state_time, 100 * np.r_[state_start[0], state_end], color=color,
                   linewidth=1.65 if service_case else 1.2, linestyle="-" if service_case else DASH,
                   alpha=1 if service_case else .8, zorder=3 if service_case else 4)
    c.axhline(50, color=GREY, linewidth=.65, linestyle=(0, (2, 4)), zorder=1)
    c.set_xlim(pd.Timestamp("2026-05-10 00:00:00+09:00"), pd.Timestamp("2026-05-15 00:00:00+09:00"))
    c.set_ylim(0, 100)
    c.set_yticks([0, 25, 50, 75, 100])
    c.xaxis.set_major_locator(mdates.DayLocator(tz=time.tz))
    c.xaxis.set_major_formatter(mdates.DateFormatter("5/%d", tz=time.tz))
    c.set_xlabel("2026년 5월 (KST) · 초기/종료 SOC = 50%", fontsize=11, labelpad=5)
    handles = [Line2D([0], [0], color=BLUE, lw=2, label="ESS 서비스"),
               Line2D([0], [0], color=BLUE, lw=1.6, ls=DASH, label="ESS 기준선"),
               Line2D([0], [0], color=ORANGE, lw=2, label="TES 서비스"),
               Line2D([0], [0], color=ORANGE, lw=1.6, ls=DASH, label="TES 기준선")]
    c.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.025, .70, .08),
             ncol=4, mode="expand", frameon=False, fontsize=11, borderaxespad=0, handlelength=3)
    fig.text(.773, .354, "실선: 서비스  /  파선: 기준선", fontsize=10.5, color=INK)
    fig.text(.057, .064, "완전예지 · 과거의 단일 이벤트 고정 · 표시된 ESS/TES 분담은 선택된 최적해이며 유일하지 않음.", fontsize=10.5, color=INK)
    fig.text(.057, .036, "월 기본요금 불변: 과금 피크 28 MW, 추가 기본요금 0원. 5일 에너지·열화비 + 월 기본요금 1회 정산이며, 월 전체 절감액이 아님.", fontsize=10.5, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        dest = OUT / f"billing_flex_32MVA_floor28_reward30.{extension}"
        fig.savefig(dest, dpi=220, facecolor="white")
        print(dest)
    plt.close(fig)


if __name__ == "__main__":
    main()
