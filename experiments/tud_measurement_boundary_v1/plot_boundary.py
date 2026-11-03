"""Render the Step-1 TUD/current-AIDC measurement-boundary comparison.

This diagram documents functional correspondences only; it neither fits model
parameters nor changes any simulation or measured input.
"""

from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "tud_measurement_boundary_v1"


def main():
    mapping = json.loads((HERE / "channel_map.json").read_text(encoding="utf-8"))
    counts = Counter(row[2] for row in mapping["channels"])
    expected = {
        "it_kw": 4,
        "rack_loop_pumps_kw": 8,
        "rejection_loop_pumps_kw": 6,
        "reuse_heating_pumps_kw": 2,
        "rejection_equipment_kw": 2,
        "heat_pumps_kw": 3,
    }
    assert all(counts[k] == n for k, n in expected.items())
    assert len(mapping["channels"]) == 37

    for name in ("malgun.ttf", "malgunbd.ttf"):
        font_manager.fontManager.addfont(str(Path("C:/Windows/Fonts") / name))
    plt.rcParams.update({
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    })

    navy = "#183C4B"
    body = "#334D5C"
    muted = "#667C88"
    blue = "#2C6B9B"
    line = "#C9D6DF"
    orange = "#A76637"
    fig = plt.figure(figsize=(16, 10.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def text(x, y, s, size=13, color=body, weight="normal", **kw):
        return ax.text(x, y, s, fontsize=size, color=color,
                       fontweight=weight, va="center", **kw)

    def box(x, y, w, h, title, detail, tone="blue"):
        ec = line if tone != "orange" else "#DECEBF"
        fc = "#F6F9FB" if tone != "orange" else "#FCF8F3"
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                   boxstyle="round,pad=0.008,rounding_size=0.006",
                                   edgecolor=ec, facecolor=fc, linewidth=1.1))
        text(x + .017, y + h - .029, title, 15.5, navy, "bold")
        text(x + .017, y + .032, detail, 12.2, muted, linespacing=1.5)

    text(.04, .958, "TUD 계측자료와 현재 AIDC 모델의 경계 비교", 25, navy, "bold")
    text(.04, .913, "기능 비교이며 설비·계측범위가 동일하다는 뜻은 아님", 14.2, muted)
    ax.plot([.04, .96], [.883, .883], color=line, lw=1)
    text(.04, .848, "TU Dresden: 제공된 계측 채널", 17, navy, "bold")
    text(.62, .848, "현재 AIDC: 모델의 계산 항목", 17, navy, "bold")

    rows = [
        (.703, "IT 랙·클러스터 전력 | 4채널",
         "HPC 시설의 집합 IT 전력",
         "NLR + Azure 기반 IT 전력",
         "AI 요청 패턴에서 생성한 합성 부하",
         "물리량 비교 가능\n작업·계측범위는 다름", "blue"),
        (.560, "IT 냉각회로 펌프 | 8채널",
         "KKR01~04의 순환펌프 전력",
         "냉수 순환펌프 전력",
         "IT 열부하를 처리하는 냉각계통",
         "기능상 비교 후보\n계수 이식은 아님", "blue"),
        (.417, "공통 열방출계통 | 펌프 6 + RKW 2채널",
         "계측이 일부 누락된 열방출설비 전력",
         "응축수 펌프·냉각탑 등",
         "냉수펌프와의 경계도 추가 확인 필요",
         "조건부 비교 후보\n대체 항목 미확정", "blue"),
        (.274, "열회수계통 | 펌프 2 + 히트펌프 3채널",
         "난방·열망 공급을 위한 설비 전력",
         "현재 모델에 열회수 경로 없음",
         "냉동기·TES 전력으로 직접 대체 금지",
         "직접 대응 없음\n별도 항목으로 보존", "orange"),
    ]
    for y, left_title, left_detail, right_title, right_detail, label, tone in rows:
        box(.04, y, .34, .112, left_title, left_detail, tone)
        box(.62, y, .34, .112, right_title, right_detail, tone)
        c = blue if tone == "blue" else orange
        center = y + .035
        ax.add_patch(FancyArrowPatch((.397, center), (.603, center),
                                   arrowstyle="<->" if tone == "blue" else "-",
                                   mutation_scale=11, linewidth=1.1,
                                   linestyle="--", color=c))
        text(.50, y + .082, label, 11.6, c, ha="center", linespacing=1.5)
        if tone == "orange":
            text(.50, center, "×", 17, c, "bold", ha="center",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    text(.04, .223, "열출력 6채널·온도 6채널은 별도 보존: 내부 전달열과 최종 공급열을 중복 합산하지 않음", 12.2, muted)

    ax.add_patch(FancyBboxPatch((.04, .100), .92, .088,
                               boxstyle="round,pad=0.008,rounding_size=0.005",
                               facecolor="#F2F5F7", edgecolor=line, linewidth=1))
    text(.058, .160, "현재 자료만으로 직접 검증할 수 없는 항목", 13.6, navy, "bold")
    text(.058, .125, "냉동기 COP·전체 냉각전력  /  TES 용량·효율·충방전  /  전체 PCC 전력·UPS 손실", 12.8, body)
    text(.04, .053, "1단계: 경계 정리만 수행 · 기존 모델 미변경", 13.8, navy, "bold")
    text(.96, .053, "채널 수는 계측 항목 수이며 실제 설비 대수와 다를 수 있음", 11.2, muted, ha="right")

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        target = OUT / f"boundary_map.{suffix}"
        fig.savefig(target, dpi=180)
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()
