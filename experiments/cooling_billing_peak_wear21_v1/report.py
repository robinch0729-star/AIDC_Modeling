"""Generate the Korean result table and explain the change during the old peak."""
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs" / Path(__file__).resolve().parent.name


def loadcsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def average_at(rows, start):
    vals = [row for row in rows if start <= datetime.fromisoformat(row["tariff_timestamp_kst"])
            < start + timedelta(minutes=15)]
    assert len(vals) == 3
    def avg(key):
        return mean(float(v[key]) for v in vals)
    p0 = avg("no_storage_pcc_mw")
    net_ess = avg("ess_discharge_mw") - avg("ess_charge_mw")
    net_tes = p0 - avg("thermal_pcc_mw")
    pcc = avg("pcc_reconstructed_mw")
    assert abs(p0 - net_ess - net_tes - pcc) < 1e-6
    return pcc, net_ess, net_tes


def report(out):
    s = json.loads((out / "summary.json").read_text(encoding="utf-8-sig"))
    assert s["all_passed"]
    b = s["baseline"]
    old = loadcsv(ROOT / s["baseline_archived_dir"] / "schedule_and_ac_5min.csv")
    start = datetime.fromisoformat(b["peak_first_max_block_start_kst"])
    end = start + timedelta(minutes=15)
    lines = [
        "# 32 MVA · 무보상 경제운전: 기본요금을 넣으면 얼마나 절감되는가?",
        "",
        "기준: 동일한 ESS–TES로 시간대별 전력량요금과 ESS 방전 열화비(21원/kWh)를 이미 최소화한 운전. "
        "기본요금만 추가해 운전을 다시 최적화하고, 두 계획 모두 같은 요금표로 정산했다.",
        "",
        f"기존 운전의 기본요금 대상 15분 피크: **{b['meter_peak_mw']:.6f} MW** "
        f"({start:%m월 %d일 %H:%M}–{end:%H:%M}, 모의 KST). "
        f"5일 전력량요금 {b['purchase_krw']:,.0f}원, 열화비 {b['wear_krw']:,.0f}원.",
        "",
        "| 기존 청구 하한 (MW) | 새 15분 피크 (MW) | 청구피크 저감 (kW) | 월 기본요금 절감 (원) | 기본요금 절감률 | "
        "전기요금 절감¹ (원) | 순절감² (원) | 비교비용 대비 순절감률³ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s["results"]:
        assert r["ac_violation_intervals"] == r["ac_unresolved_intervals"] == 0
        lines.append(f"| {r['floor_mw']:g} | {r['optimized_meter_peak_mw']:.6f} | "
                     f"{r['billable_reduction_kw']:,.2f} | {r['basic_saving_krw']:,.0f} | "
                     f"{r['basic_saving_pct']:.3f}% | {r['bill_saving_excl_wear_krw']:,.0f} | "
                     f"{r['net_saving_krw']:,.0f} | {r['net_saving_pct_compared_components']:.3f}% |")
    lines += [
        "",
        "¹ 기본요금 감소액에서 5일 간 전력량요금 증가분을 뺀 금액. 부가세·기금·요금조정항목 제외.",
        "",
        "² 전기요금 절감에서 ESS 열화비 증가분까지 차감한 AIDC 관점의 순절감. 열화비는 한전에 내는 요금이 아니다.",
        "",
        "³ 분모는 기존 경제운전의 **월 기본요금 1회 + 모의 5일간 전력량요금과 열화비**이다. "
        "실제 한 달 총 청구액 대비 비율이 아니다. 다른 날의 에너지비용은 양측이 동일하다고 가정한다.",
        "",
        "기존 청구 하한은 과거 지정 월의 피크, 이번 검침월 중 분석하지 않은 날짜의 피크, "
        "계약전력의 30% 중 가장 큰 값이다. 실측 계약자료가 아니라 시나리오 입력이다. "
        "모든 시나리오는 1,438개 5분 구간의 AC 계통 제약을 통과했으며, ESS·TES의 종료 SOC는 50%이다.",
        "",
        "## 대표 사례: 기존 피크가 발생했던 같은 15분에 무엇이 달라졌나?",
        "",
        f"기존 피크 구간({start:%m/%d %H:%M}–{end:%H:%M})에서의 15분 평균이다. "
        "기여량은 정격이나 열출력이 아니라 저장장치 미사용 대비 PCC 수전전력 저감(MW)이다.",
        "",
        "| 운전 | PCC 수전 (MW) | ESS 순기여 (MW) | TES 순기여 (MW) |",
        "|---|---:|---:|---:|",
    ]
    for title, rows in [
            ("기존 경제운전", old),
            ("기본요금 반영·28 MW 하한", loadcsv(out / "floor_28/schedule_and_ac_5min.csv")),
            ("기본요금 반영·26 MW 하한", loadcsv(out / "floor_26/schedule_and_ac_5min.csv")),
    ]:
        p, ess, tes = average_at(rows, start)
        lines.append(f"| {title} | {p:.4f} | {ess:.4f} | {tes:.4f} |")
    lines += ["", "[상세 수치](comparison.csv) · [실험 가정 및 계산식](../../experiments/cooling_billing_peak_wear21_v1/README.md)"]
    (out / "results_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
