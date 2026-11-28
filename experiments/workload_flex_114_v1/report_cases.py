"""Reconcile independent scenario/event outputs and render their static research figures."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import fontManager
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
CASES = {
    "S0": ("기준", "fixed_instance_profiles_v1", "baseline"),
    "S1": ("요청량 감소", "fixed_instance_profiles_v1", "low"),
    "S2": ("요청량 증가", "fixed_instance_profiles_v1", "high"),
    "S3": ("오후 집중", "time_weighted_profiles_v1", "peak_emphasis"),
    "S4": ("오후 완화", "time_weighted_profiles_v1", "peak_attenuation"),
}
HOURS = range(14, 20)
SERVED = {"participation", "nonparticipation"}
DAY = "2026-05-14"
SOURCE_DAY = "2024-05-16"  # same clock on day 5; no +9 h shift
PRICE = 114


def readjson(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def readcsv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export_csv(p, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def equal(x, y, tol=0.05):
    return math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0)


def guard(ok, context):
    if not ok:
        raise ValueError(context)


def profile_data(output_root):
    sources = {name: readcsv(output_root / name / "profiles_5min.csv")
               for name in {s[1] for s in CASES.values()}}
    profiles = {}
    for case, (_, src, sub) in CASES.items():
        data = [(r["interval_start_utc"], float(r["it_power_mw"])) for r in sources[src]
                if r["scenario"] == sub and int(r["interval_s"]) == 300]
        guard(len(data) == 1438 and len(set(t for t, p in data)) == 1438,
              f"{case}: expected 1438 unique complete five-minute blocks")
        profiles[case] = data
    threshold = float(np.percentile([p for _, p in profiles["S0"]], 90))
    summaries, windows = {}, {}
    for case, data in profiles.items():
        day = [(datetime.fromisoformat(ts).hour, p) for ts, p in data if ts[:10] == SOURCE_DAY]
        ev = [p for h, p in day if h in HOURS]
        guard(len(ev) == 72, f"{case}: target day 14–20 must have 72 blocks")
        flags = [v > threshold for v in ev]
        longest = current = 0
        for high in flags:
            current = current + 1 if high else 0
            longest = max(longest, current)
        summaries[case] = dict(mean_it_5min_mw=float(np.mean([p for _, p in data])),
                               event_high_load_min=5*sum(flags),
                               event_longest_high_load_min=5*longest,
                               event_mean_it_mw=float(np.mean(ev)), s0_p90_mw=threshold)
        for h in HOURS:
            it = [p for hh, p in day if hh == h]
            windows[case, h] = dict(window_mean_it_mw=float(np.mean(it)),
                                    window_high_load_min=5*sum(p > threshold for p in it))
    return summaries, windows


def collect(root, profile_root):
    ps, ws = profile_data(profile_root)
    net = readjson(root/"independent_network_bounds.json")["scenarios"]
    baselines, events = [], []
    for case, (label, _, _) in CASES.items():
        base = readjson(root / case / "baseline" / "summary.json")
        stats = base.get("statistics") or {}
        bstatus = base["status"]
        btotal = stats.get("total_cost_krw_conditional")
        record = dict(case=case, label=label, baseline_status=bstatus,
                      baseline_peak_mw=stats.get("meter_peak_mw"),
                      baseline_total_cost_krw=btotal, **ps[case])
        cert = base.get("certificate") or {}
        witness = cert.get("ac_witness") or {}
        record.update(max_discharge_still_violates_bins=cert.get("violation_bins"),
                      worst_interval=cert.get("worst_timestamp_kst"),
                      minimum_pcc_worst_mw=cert.get("minimum_pcc_mw"),
                      pcc_cap_worst_mw=cert.get("cap_mw"),
                      pcc_shortfall_worst_mw=cert.get("maximum_gap_mw"),
                      ac_upstream_worst_mva=witness.get("upstream_s_mva"),
                      network_proven_infeasible_bins_at_least=net[case]["network_proven_infeasible_bins_at_least"],
                      network_head_lower_bound_max_mva=net[case]["network_head_lower_bound_max_mva"])
        if witness:
            guard(net[case]["scalar_cap_shortfall_bins"] == record["max_discharge_still_violates_bins"]
                  and equal(net[case]["full_discharge_ac_head_at_bound_peak_mva"],record["ac_upstream_worst_mva"],.0001),
                  f"{case}: network and dispatch diagnostic sources disagree")
        base_index = {}
        if bstatus == "optimal":
            guard(btotal is not None, f"{case}: baseline missing cost")
            guard(base.get("all_passed") and base["grid"]["violation_intervals"] == 0
                  and base["grid"]["unresolved_intervals"] == 0,
                  f"{case}: baseline verification failed")
            br = readcsv(root / case / "baseline" / "schedule_and_ac_5min.csv")
            guard(len(br) == 1438, f"{case}: wrong baseline duration")
            base_index = {datetime.fromisoformat(r["tariff_timestamp_kst"]).hour: r
                          for r in br if r["tariff_timestamp_kst"][:10] == DAY
                          and datetime.fromisoformat(r["tariff_timestamp_kst"]).minute == 0}
        baselines.append(record)
        for h in HOURS:
            folder = root / case / f"h{h}"
            dat = readjson(folder / "summary.json")
            d = dat.get("comparison") or dat
            status = d.get("status", "unresolved")
            event = dict(case=case, label=label, start_hour=h, status=status,
                         baseline_total_cost_krw=btotal, **ws[case, h])
            for k in ("accepted_mw", "credited_kwh", "revenue_krw", "additional_total_krw",
                      "additional_net_profit_krw", "actual_reduction_kwh", "minimum_reduction_mw",
                      "additional_purchase_krw", "additional_basic_krw", "additional_wear_krw",
                      "ess_incremental_contribution_kwh", "tes_incremental_contribution_kwh_at_pcc",
                      "baseline_ess_soc_start", "baseline_tes_soc_start", "selected_ess_soc_start",
                      "selected_tes_soc_start", "ac_violation_intervals", "ac_unresolved_intervals"):
                event[k] = d.get(k)
            if status in SERVED:
                q = d["accepted_mw"]
                ctx = f"{case} {h:02d}:"
                guard(bstatus == "optimal", ctx + " result without valid baseline")
                guard(dat.get("all_passed") is True and d["ac_violation_intervals"] == 0
                      and d["ac_unresolved_intervals"] == 0, ctx + " validation not passed")
                guard(-1e-7 <= q <= 1.0000001 and equal(d["credited_kwh"], 1000*q)
                      and equal(d["revenue_krw"], PRICE*d["credited_kwh"])
                      and equal(d["additional_total_krw"], sum(d[k] for k in
                           ("additional_purchase_krw", "additional_basic_krw", "additional_wear_krw")))
                      and equal(d["additional_net_profit_krw"], d["revenue_krw"]-d["additional_total_krw"])
                      and d["additional_net_profit_krw"] >= -0.05, ctx+" settlement mismatch")
                guard((q > 1e-7) == (status == "participation"), ctx+" status/quantity mismatch")
                guard(d["minimum_reduction_mw"]+2e-6 >= q and
                      equal(d["actual_reduction_kwh"], d["ess_incremental_contribution_kwh"]+
                            d["tes_incremental_contribution_kwh_at_pcc"]),
                      ctx+" actual delivery not reconciled to both storage contributions")
                for dev in ["ess", "tes"]:
                    k = f"baseline_{dev}_soc_start"
                    actual = float(base_index[h][f"{dev}_soc_start"])
                    if event[k] is not None:
                        guard(equal(event[k], actual, 1e-6), ctx+" baseline SOC mismatch")
                    event[k] = actual
                new_total = (dat.get("statistics") or {}).get("total_cost_krw_conditional")
                if new_total is not None:
                    guard(equal(new_total-btotal, d["additional_total_krw"]), ctx+" selected cost mismatch")
                event["selected_cost_net_of_reward_krw"] = btotal-d["additional_net_profit_krw"]
            elif status == "baseline_infeasible":
                guard(bstatus == "infeasible" and event["accepted_mw"] is None,
                      f"{case}/{h}: infeasibility cannot be encoded as refusal")
            elif event["accepted_mw"] is not None or event["additional_net_profit_krw"] is not None:
                raise ValueError(f"{case}/{h}: unresolved result must not report an optimum")
            events.append(event)
    return baselines, events


def display(r, field):
    if r["status"] not in SERVED:
        return "기준 불가" if r["status"] == "baseline_infeasible" else "미확정"
    v = r[field]
    if field == "accepted_mw":
        return f"{v:.3f}" if v > 0 else "0"
    return f"{v:,.0f}" if abs(v) >= .5 else "0"


def render(events, out):
    for font in ["Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR", "NanumGothic"]:
        if any(f.name == font for f in fontManager.ttflist):
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"svg.fonttype": "path", "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 1, figsize=(11.35, 8.6))
    fig.subplots_adjust(left=.18, right=.973, top=.826, bottom=.13, hspace=.57)
    fig.text(.045, .961, "AIDC 부하 패턴별 자발적 감축", color="#103747",
             fontsize=23, weight="bold", va="top")
    fig.text(.046, .904, "32 MVA    |    보상 114원/kWh    |    5월 14일, 시간대별 독립 요청",
             fontsize=12, color="#3c5666", va="top")
    rows = {(r["case"], r["start_hour"]): r for r in events}
    for ax, field, title, colors, vmax in zip(axes,
            ["accepted_mw", "additional_net_profit_krw"],
            ["(a)  한 시간 동안 유지하기로 선택한 감축량 (MW)",
             "(b)  해당 요청 1건의 추가 순이익 (원)"],
            [("#f4f9fc", "#bfddeb", "#478dbc", "#155080"),
             ("#f2f9f6", "#bbdfd1", "#419c82", "#11604e")], [1, 114000]):
        cmap = LinearSegmentedColormap.from_list("case_scale", list(colors))
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=9, color="#163747")
        for y, case in enumerate(CASES):
            for x, h in enumerate(HOURS):
                r = rows[case,h]
                if r["status"] in SERVED:
                    fill = cmap(np.clip(r[field]/vmax,0,1))
                else:
                    fill = "#e2e6e9" if r["status"] == "baseline_infeasible" else "#f8e8b6"
                ax.add_patch(plt.Rectangle((x-.5,y-.5),1,1,facecolor=fill,edgecolor="white",lw=2))
                dark = np.dot(to_rgb(fill), [.299, .587, .114]) < .52
                ax.text(x,y,display(r,field),ha="center",va="center",weight="bold",fontsize=12,
                        color="white" if dark else "#183c4a")
        ax.set(xlim=(-.5,5.5),ylim=(4.5,-.5))
        ax.set_xticks(range(6),[f"{h}–{h+1}시" for h in HOURS])
        ax.set_yticks(range(5),[f"{k}  {v[0]}" for k,v in CASES.items()])
        ax.tick_params(axis="both", labelsize=11, length=0, pad=6, colors="#294858")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.047,.063,"0 = 미참여   ·   기준 불가 = 유연성 요청 전부터 무보상 운전계획 불성립   ·   미확정 = 검증된 최적해 없음",
             fontsize=9.7,color="#365364")
    fig.text(.047,.031,"추가 순이익 = 이행 보상금 - 해당 부하의 무보상 운전 대비 추가비용. 서로 다른 시간대의 수익은 합산하지 않습니다.",
             fontsize=9.7,color="#365364")
    for ext in ["svg","png"]:
        fig.savefig(out / f"workload_flex_114_heatmaps.{ext}", dpi=210, facecolor="white")
    plt.close(fig)


def make_report(baselines, events):
    by = {b["case"]: [r for r in events if r["case"] == b["case"]] for b in baselines}
    cnt = Counter(r["status"] for r in events)
    feasible_cases = [b["case"] for b in baselines if b["baseline_status"] == "optimal"]
    infeasible_cases = [b["case"] for b in baselines if b["baseline_status"] == "infeasible"]
    text = [
        "# 부하 패턴별 자발적 유연성 제공 결과",
        "",
        "32 MVA 계통과 기존 ESS(1 MW / 4 MWh)·TES(3 MWₜₕ / 10 MWhₜₕ)는 그대로 두고, AI 요청의 양 또는 시간 분포만 바꿨다. "
        "감축은 IT 작업을 줄이는 것이 아니라 저장장치와 냉동기의 운전 시점을 조절해 **같은 부하 시나리오의 무보상 계획보다 PCC 수전전력을 낮추는 것**이다.",
        "",
        f"- 무보상 기준운전 성립: {', '.join(feasible_cases) or '없음'}. 기준운전 불가: {', '.join(infeasible_cases) or '없음'}.",
        f"- 5개 부하 × 6개 시간대 = 30개 조합. 참여 {cnt['participation']}건, 미참여 {cnt['nonparticipation']}건, "
        f"기준계획 불가로 비교 대상이 아닌 조합 {cnt['baseline_infeasible']}건, 그 밖의 미확정 {30-sum(cnt[k] for k in SERVED | {'baseline_infeasible'})}건.",
        "", "![선택 감축량과 요청당 추가 순이익](workload_flex_114_heatmaps.png)",
        "", "## 무보상 기준계획과 고부하 노출", "",
        "| 부하 시나리오 | 요청일 14–20시 평균 IT 전력 | 고부하 누적 / 최장 연속 | 기준운전 청구대상 피크 | 기준운전 총비용¹ |",
        "|---|---:|---:|---:|---:|"]
    for b in baselines:
        p = b["baseline_peak_mw"]
        c = b["baseline_total_cost_krw"]
        label = "기준 불가" if b["baseline_status"] == "infeasible" else "미확정"
        text.append(f"| {b['case']} {b['label']} | {b['event_mean_it_mw']:.3f} MW | {b['event_high_load_min']}분 / {b['event_longest_high_load_min']}분 | "
                    + (f"{p:.3f} MW" if p is not None else label) + " | "
                    + (f"{c:,.0f}원" if c is not None else "—") + " |")
    text += ["",f"고부하 기준은 S0 전체 5일의 5분 평균 IT 전력 상위 10% 경계({baselines[0]['s0_p90_mw']:.3f} MW)를 초과하는 것이다. 이는 IT 전력의 비교 기준이지 계통 제약·DSO 요청 기준은 아니다.",
             "", "¹ 전력량요금과 ESS 방전 열화비(21원/kWh)는 약 5일 합계이고, 기본요금은 다른 기간의 청구 피크가 없다고 가정(F=0)한 월 단위 조건부 금액이다. 실제 청구월의 확정 요금이 아니다."]
    unavailable = [b for b in baselines if b["baseline_status"]=="infeasible" and b["ac_upstream_worst_mva"] is not None]
    if unavailable:
        text += ["", "### 기준운전이 불가능한 이유", "",
                 "아래는 SOC 부족을 무시하고 ESS·TES가 모두 최대 출력으로 방전할 수 있다고 가정한 낙관적 검산이다. 이 조건에서도 PCC 수전전력이 허용상한을 넘는 구간이 있다. 가장 불리한 구간은 교류 조류계산으로도 32 MVA 초과를 확인했다.",
                 "", "| 부하 | PCC 상한 부족 구간(5일) | 최대 부족 시각(모의 KST) | 최저 가능 PCC 수전 / 허용상한 | 상위계통 피상전력 |",
                 "|---|---:|---|---:|---:|"]
        for b in unavailable:
            text.append(f"| {b['case']} | {b['max_discharge_still_violates_bins']}개 × 5분 | {b['worst_interval'][:16].replace('T',' ')} | "
                        f"{b['minimum_pcc_worst_mw']:.3f} / {b['pcc_cap_worst_mw']:.3f} MW | {b['ac_upstream_worst_mva']:.3f} MVA |")
        parts = [f"{b['case']}는 적어도 {b['network_proven_infeasible_bins_at_least']}개 구간(최악 시각의 하한 {b['network_head_lower_bound_max_mva']:.3f} MVA)" for b in unavailable]
        text += ["", "독립 검산에서는 저장량이 충분하고 허용 범위 안에서 전압을 유리하게 선택해도 필요한 상위계통 피상전력의 **하한**을 구했다. "
                 +", ".join(parts)+"에서 32 MVA 초과가 증명된다. 이 개수는 충분조건으로 확인한 최소 개수이므로 표의 보수적 PCC 상한 초과 개수와 구분한다.",
                 "", "이는 요청일 5월 14일의 개별 한 시간이 모두 불가능하다는 의미가 아니다. 요청일 전을 포함한 5일 전체 기준운전을 먼저 만족해야 하므로, 해당 시나리오의 유연성 정산을 진행할 수 없다는 뜻이다."]
    text += ["", "## 시간대별 결과", ""]
    for field, desc in [("accepted_mw","선택 감축량 (MW)"), ("additional_net_profit_krw","요청당 추가 순이익 (원)")]:
        text.extend([f"**{desc}**", "", "| 부하 | "+" | ".join(f"{h}–{h+1}시" for h in HOURS)+" |",
                     "|---|"+"---:|"*6])
        for b in baselines:
            rr=by[b["case"]]
            text.append(f"| {b['case']} {b['label']} | "+" | ".join(display(r,field) for r in rr)+" |")
        text.append("")
    text += ["## 결과를 읽는 방법", "",
             "- **0과 기준 불가는 다르다.** 0 MW는 계통·저장장치 제약을 만족하는 무보상 계획이 있고, 그 계획에서 추가 계약을 하지 않았다는 뜻이다. 기준 불가는 해당 부하 자체를 주어진 32 MVA와 저장장치로 운영하는 기준해가 없어 추가 감축과 순이익을 정의할 수 없다는 뜻이다.",
             "- **보상 지급과 실측 감축을 구별한다.** 1시간 동안 12개의 5분 구간에서 모두 보장할 수 있는 약정량만 유상이다. 1 MW를 택해도 최대 보상은 한 건당 114,000원이다. 약정 이상의 순간 감축이나 다른 시간의 충전 조정에 별도 보상을 지급하지 않는다.",
             "- **순이익은 기준 대비 금액이다.** 이행 보상에서 사전 충전·사후 복구를 포함한 전력량요금·조건부 기본요금·ESS 열화비의 변화를 뺐다. 6개 열은 같은 날의 대안 실험이므로 하나의 매출로 합산할 수 없다."]
    if "S0" in feasible_cases:
        marginal = {r["start_hour"]:r for r in by["S0"] if r["status"] in SERVED}
        if 17 in marginal and 18 in marginal:
            a,b=marginal[17],marginal[18]
            text.append(f"- **같은 양을 제공해도 이익은 다를 수 있다.** S0에서 17–18시와 18–19시 약정은 각각 {a['accepted_mw']:.3f} MW와 {b['accepted_mw']:.3f} MW다. "
                        f"그러나 무보상 운전 대비 비용은 각각 {a['additional_total_krw']:,.0f}원과 {b['additional_total_krw']:,.0f}원 증가해 "
                        f"추가 순이익이 {a['additional_net_profit_krw']:,.0f}원과 {b['additional_net_profit_krw']:,.0f}원으로 달라진다.")
        for case in [c for c in feasible_cases if c!="S0"]:
            pairs = [(a,b) for a,b in zip(by["S0"],by[case]) if a["status"] in SERVED and b["status"] in SERVED]
            if not pairs: continue
            a,b = max(pairs,key=lambda ab: abs(ab[1]["accepted_mw"]-ab[0]["accepted_mw"]))
            h = b["start_hour"]
            text.append(f"- **{case} / S0 비교:** 감축량 차이가 가장 큰 {h}–{h+1}시의 선택량은 S0 {a['accepted_mw']:.3f} MW, {case} {b['accepted_mw']:.3f} MW다. "
                        f"무보상 계획에서 요청 시작 직전 ESS/TES 잔량은 각각 {100*a['baseline_ess_soc_start']:.0f}%/{100*a['baseline_tes_soc_start']:.0f}%와 "
                        f"{100*b['baseline_ess_soc_start']:.0f}%/{100*b['baseline_tes_soc_start']:.0f}%다. 잔량만으로 선택량을 결정할 수는 없으며 요청 구간의 출력 여유와 회복 가능성도 영향을 준다.")
    text += ["", "## 실험 범위와 다음 단계", "",
             "- S0는 원래 AI 요청 기록, S1/S2는 서비스별 요청 수를 ×0.8/×1.2로 바꾼 경우다. S3/S4는 분석기간 서비스별 총요청 수를 유지하면서 오후의 요청 비중을 키우거나 줄였다. MW 전력 자체에 배수를 곱한 것이 아니다.",
             "- 각 부하별 무보상 경제운전을 고정하고 5월 13일 13:30 통지 이전의 운전은 변경하지 않았다. 다음 날 각 시간대의 0–1 MW 약정을 독립적으로 최적화했다. S0는 기존 114원 실험 결과를 대조·재사용했다.",
             "- 동일한 원본 5일의 민감도 시험이다. 5개의 독립 관측 기간도, 국내 DSO의 실거래도 아니다. 통지 이후 부하를 미리 안다는 조건의 결과이므로 실제 수익이나 예측 모델의 성능은 아직 입증되지 않았다.",
             "- 다음 비교에서는 무보상 기준과 정산 방식은 유지하되, 통지 시점 정보로만 운전·약정량을 정하고 실제 부하로 이행량·미달량·비용을 채점한다. 같은 원본 날짜에서 변형한 시나리오는 모두 같은 훈련/시험 그룹에 둬야 정보 누출을 방지할 수 있다.",
             "", "## 원자료", "",
             "- [시간대별 정산·ESS/TES 분담·요청 시작 SOC](comparison.csv)",
             "- [부하별 무보상 기준운전과 고부하 지표](baseline_comparison.csv)",
             "- [상위계통 필요 피상전력 하한 독립 검산](../independent_network_bounds.json)",
             "- [확대 가능한 벡터 히트맵](workload_flex_114_heatmaps.svg)",
             "", "CSV의 SOC는 0–1 비율이다. 금액·감축량은 CSV에서 반올림하기 전의 값을 유지했다. 비교 불가·미확정은 0으로 채우지 않고 빈값으로 남겼다."]
    return "\n".join(text)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT/"outputs/workload_flex_114_v1")
    p.add_argument("--profile-root", type=Path, default=PROJECT/"outputs")
    p.add_argument("--out", type=Path, help="default: <root>/report")
    args=p.parse_args()
    baselines, events = collect(args.root,args.profile_root)
    out=args.out or args.root/"report"
    out.mkdir(parents=True,exist_ok=True)
    export_csv(out/"baseline_comparison.csv",baselines)
    export_csv(out/"comparison.csv",events)
    render(events,out)
    (out/"report_ko.md").write_text(make_report(baselines,events),encoding="utf-8")
    print(out, dict(Counter(r['status'] for r in events)))


if __name__=="__main__":
    main()
