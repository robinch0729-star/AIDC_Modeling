"""Create presentation tables from validated three-term economic dispatch.

Both the earlier energy+wear schedule and the three-term schedule are accounted
with the same energy, demand-charge and wear terms. No optimizer is run here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/cooling_peak_potential_flex_v1/validated"
OUT = ROOT / "outputs/cooling_peak_potential_flex_v1/unrewarded_cost_summary"
NAVY, INK = "#18374E", "#415562"
TEAL, ORANGE, LINE, HEADER = "#218B77", "#B65E2E", "#CAD8DF", "#E7F0F3"


def currency(value):
    return f"{value:,.0f}원"


def read_records():
    records, hashes = [], {}
    for head in (40, 32.5, 32):
        path = SOURCE / f"head_{head:g}" / "summary.json"
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        result = data["results"]["economic_no_external_floor"]
        old, new = data["previous_energy_wear_economic"], result["statistics"]
        assert data["all_passed"] and result["all_passed"]
        assert data["config"]["effective_external_billing_floor_mw"] == 0
        assert result["grid"]["intervals"] == 1438
        assert result["grid"]["violation_intervals"] == 0
        assert result["grid"]["unresolved_intervals"] == 0
        assert result["physical_audit"]["passed"]
        for stats in (old, new):
            assert abs(stats["total_cost_krw_conditional"] - sum(stats[k] for k in (
                "purchase_krw", "wear_krw", "basic_charge_krw_conditional"))) < .01
        savings = old["total_cost_krw_conditional"] - new["total_cost_krw_conditional"]
        demand_reduction = old["basic_charge_krw_conditional"] - new["basic_charge_krw_conditional"]
        energy_increase = new["purchase_krw"] - old["purchase_krw"]
        wear_increase = new["wear_krw"] - old["wear_krw"]
        assert abs(savings - (demand_reduction - energy_increase - wear_increase)) < .01
        records.append({
            "upstream_limit_mva": head,
            "reference_costs_krw": {"energy": old["purchase_krw"],
                "demand_conditional": old["basic_charge_krw_conditional"], "wear": old["wear_krw"],
                "total_conditional": old["total_cost_krw_conditional"]},
            "three_term_costs_krw": {"energy": new["purchase_krw"],
                "demand_conditional": new["basic_charge_krw_conditional"], "wear": new["wear_krw"],
                "total_conditional": new["total_cost_krw_conditional"]},
            "demand_charge_reduction_krw": demand_reduction,
            "energy_charge_increase_krw": energy_increase,
            "wear_increase_krw": wear_increase,
            "net_saving_krw": savings,
            "saving_percent": 100 * savings / old["total_cost_krw_conditional"],
            "grid_violation_intervals": 0,
        })
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    cfg = json.loads((ROOT / "experiments/cooling_flex_voluntary_heatmap_v1/config.json").read_text(encoding="utf-8-sig"))
    assert (ROOT / cfg["baseline_dir"]).resolve() == (SOURCE / "head_32/economic_no_external_floor").resolve()
    return records, hashes


def table(fig, bbox, columns, rows, widths, highlight_columns=()):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    tbl = ax.table(cellText=rows, colLabels=columns, cellLoc="center",
                   colWidths=widths, bbox=bbox)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(14)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(LINE)
        cell.set_linewidth(.7)
        cell.PAD = .05
        if r == 0:
            cell.set_facecolor(HEADER)
            cell.get_text().set_color(NAVY)
            cell.get_text().set_weight("bold")
            cell.get_text().set_fontsize(13.5)
        else:
            cell.set_facecolor("white")
            cell.get_text().set_color(INK)
            if c in highlight_columns:
                cell.get_text().set_color(TEAL)
                cell.get_text().set_weight("bold")
    return tbl


def main():
    font = Path("C:/Windows/Fonts/malgun.ttf")
    if not font.exists():
        raise RuntimeError("Korean font unavailable; supply a verified Korean font before rendering.")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "axes.unicode_minus": False, "svg.fonttype": "path"})
    records, hashes = read_records()
    fig = plt.figure(figsize=(15.2, 9), facecolor="white")
    fig.text(.04, .942, "유연성 보상 없는 경제운전: 비용 절감 결과", fontsize=25,
             weight="bold", color=NAVY)
    fig.text(.04, .887, r"$\min\;(C_{\mathrm{energy}} + C_{\mathrm{demand}} + C_{\mathrm{deg}})$",
             fontsize=22, color=NAVY)
    fig.text(.96, .887, "외부 청구 하한 F = 0 | 유연성 보상수익 제외", ha="right",
             fontsize=13, color=INK)
    fig.text(.04, .817, "① 기존 운전계획과 3항 경제운전의 총비용 비교", fontsize=16,
             weight="bold", color=NAVY)
    first = [[f"{r['upstream_limit_mva']:g} MVA",
              currency(r["reference_costs_krw"]["total_conditional"]),
              currency(r["three_term_costs_krw"]["total_conditional"]),
              currency(r["net_saving_krw"]), f"{r['saving_percent']:.3f}%"] for r in records]
    table(fig, [.04, .575, .92, .21],
          ["상위계통 공급한도", "기존 계획 총비용¹", "3항 경제운전 총비용", "순절감액", "절감률²"],
          first, [.16, .245, .245, .22, .13], (3, 4))
    fig.text(.04, .512, "② 비용 절감의 구성", fontsize=16, weight="bold", color=NAVY)
    second = [[f"{r['upstream_limit_mva']:g} MVA", currency(r["demand_charge_reduction_krw"]),
               currency(r["energy_charge_increase_krw"]), currency(r["wear_increase_krw"]),
               currency(r["net_saving_krw"])] for r in records]
    tbl = table(fig, [.04, .27, .92, .21],
                ["상위계통 공급한도", "기본요금 감소", "전력량요금 증가", "열화비 증가", "순절감액"],
                second, [.16, .245, .245, .13, .22], (1, 4))
    for row in range(1, 4):
        for col in (2, 3):
            tbl[row, col].get_text().set_color(ORANGE)
    fig.text(.04, .212, "기본요금 감소가 전력량요금·열화비 증가를 상회하여, 조건부 총비용이 약 2.27–2.29% 감소함.",
             fontsize=14, weight="bold", color=TEAL)
    fig.text(.04, .153, "¹ 기존 계획은 전력량요금·열화비를 최소화한 운전. 두 계획 모두 동일한 요금조건으로 기본요금까지 포함해 정산함.",
             fontsize=11.5, color=INK)
    fig.text(.04, .111, "² 5일 전력량요금·열화비 + 조건부 월 기본요금 1회 기준. 실제 월 청구액 또는 5일 현금 절감액이 아님.",
             fontsize=11.5, color=INK)
    fig.text(.04, .069, "전체 1,438구간 계통 제약 준수 · 종료 SOC 50% 유지. 이후 히트맵은 위 32 MVA 무보상 경제운전을 기준으로 사용함.",
             fontsize=11.5, color=INK)
    fig.text(.04, .027, "기존 검증 결과를 재정리한 표이며, 새 최적화는 수행하지 않음. 절감액은 반올림 전 비용으로 계산함.",
             fontsize=10.5, color=INK)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"unrewarded_three_term_costs.{ext}", dpi=220, facecolor="white")
    plt.close(fig)
    evidence = {"reference": "Energy + wear optimized schedule; all three terms evaluated for comparison.",
                "new": "Energy + conditional monthly demand charge + wear optimized schedule; no flexibility reward.",
                "billing_floor_mw": 0,
                "period_scope": "Five-day energy and wear plus one conditional monthly demand charge; not an actual full-month bill.",
                "records": records, "source_sha256": hashes}
    (OUT / "source_summary.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "records": records}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
