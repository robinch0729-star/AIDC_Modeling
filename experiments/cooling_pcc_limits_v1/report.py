"""Render audited PCC-boundary results; never recompute or alter grid outputs."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/cooling_pcc_limits_v1"
BLUE, TEAL, RED, GRAY, INK = "#2866A4", "#008884", "#C74635", "#81929F", "#173F4E"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT/f"{name}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def load():
    result = read(OUT/"summary.json")
    if not result["passed"] or result["scheduling_performed"]:
        raise ValueError("Expected successful cap-only study")
    frames = {}
    for case in result["cases"]:
        head = case["head_limit_mva"]
        frames[head] = {}
        for policy, summary in case["policies"].items():
            df = pd.read_csv(OUT/f"head_{head:g}"/policy/"limits_5min.csv")
            if len(df) != 1438 or not summary["independent_ac_checks_passed"]:
                raise ValueError("Incomplete series or AC validation")
            np.testing.assert_allclose([df.pcc_upper_mw.min(), df.pcc_upper_mw.max(), df.baseline_headroom_mw.min()],
                [summary["cap_min_mw"], summary["cap_max_mw"], summary["minimum_baseline_headroom_mw"]], atol=1e-9, rtol=0)
            frames[head][policy] = df
        ac = read(OUT/f"head_{head:g}/no_storage_ac.json")
        if sum(not row["feasible"] for row in ac) != case["no_storage"]["violation_intervals"]:
            raise ValueError("No-storage physical violation count mismatch")
    return result, frames


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9BACB7", "axes.labelcolor": "#263F4C",
        "xtick.color": "#607785", "ytick.color": "#607785", "grid.color": "#E0E8EE",
        "svg.fonttype": "none", "axes.titlepad": 12})


def overview(result, frames):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.76, bottom=.17, hspace=.45, wspace=.18)
    fig.suptitle("Updated PCC import limits with literature-based cooling", x=.075, y=.985,
        ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.text(.075, .91, "Same IT, modified IEEE 33-bus and 3.715 MW peak background. Facility PF = 0.98; ESS Q = 0.", color="#607785")
    handles = None
    for ax, case in zip(axes.flat, result["cases"]):
        head = case["head_limit_mva"]
        fixed, joint = frames[head]["ess_fixed_q"], frames[head]["joint_upper_q"]
        t = fixed.time_h.to_numpy()
        a, = ax.plot(t, fixed.no_storage_pcc_mw, color=BLUE, lw=1.35, label="No-storage AIDC demand")
        b, = ax.plot(t, fixed.pcc_upper_mw, color=TEAL, lw=1.1, ls="--", label="Fixed facility-Q cap (ESS only)")
        c, = ax.plot(t, joint.pcc_upper_mw, color=RED, lw=1.0, ls=":", label="Upper facility-Q cap (joint operation)")
        handles = [a, b, c]
        ax.set_title(f"Upstream supply limit: {head:g} MVA", loc="left", fontweight="bold", color=INK)
        ax.text(.015, .70 if head == 40 else .96, f"Actual no-storage AC violations: {case['no_storage']['violation_h']:.2f} h",
                transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.grid(axis="y")
        ax.set_xlim(0,120); ax.set_ylim(20,40); ax.set_xticks(np.arange(0,121,24))
    for ax in axes[:,0]: ax.set_ylabel("PCC active power (MW)")
    for ax in axes[1,:]: ax.set_xlabel("Elapsed simulation time (h)")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.07,.865), ncol=3, frameon=False, fontsize=10)
    fig.text(.075, .065, "The two cap curves nearly overlap; their difference is shown in the detailed figure.\nCaps are conditional network boundaries, not executable storage schedules. Supply limits are research assumptions.", color="#607785", fontsize=9)
    save(fig, "pcc_caps_by_supply_limit")


def detail(frames):
    fixed, joint = frames[32.5]["ess_fixed_q"], frames[32.5]["joint_upper_q"]
    k = int(np.argmin(joint.baseline_headroom_mw.to_numpy()))
    centre = float(joint.time_h.iloc[k]); lo, hi = max(0., centre-2), min(120.,centre+2)
    sel = (joint.time_h>=lo)&(joint.time_h<=hi)
    f,j = fixed.loc[sel], joint.loc[sel]
    fig, axes = plt.subplots(3,1,figsize=(12,8),sharex=True)
    fig.subplots_adjust(left=.10,right=.97,top=.78,bottom=.16,hspace=.47)
    fig.suptitle("Why the PCC cap depends on the facility Q assumption", x=.10,y=.985,
                ha="left",fontsize=17,fontweight="bold",color=INK)
    fig.text(.10,.925,"32.5 MVA supply case. Zoom around the largest no-storage demand-to-joint-cap gap.",color="#607785")
    ax=axes[0]
    ax.plot(f.time_h,f.no_storage_pcc_mw,color=BLUE,lw=1.4,label="No-storage demand")
    ax.plot(f.time_h,f.pcc_upper_mw,color=TEAL,ls="--",lw=1.2,label="Fixed-Q cap")
    ax.plot(j.time_h,j.pcc_upper_mw,color=RED,ls=":",lw=1.4,label="Upper-Q cap")
    ax.set_title("(a) AIDC active power and conditional import caps",loc="left")
    ax.set_ylabel("Power (MW)")
    ax.legend(frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(-.01,1.25),fontsize=9)
    ax=axes[1]
    ax.fill_between(j.time_h,j.q_min_mvar,j.q_max_mvar,color=GRAY,alpha=.2,label="TES-adjusted facility Q range")
    ax.plot(f.time_h,f.baseline_q_mvar,color=BLUE,lw=1.2,label="No-storage facility Q")
    ax.plot(j.time_h,j.q_max_mvar,color=RED,ls=":",lw=1.3,label="Q used for joint cap")
    ax.set_title("(b) Facility reactive power; ESS reactive power remains zero",loc="left")
    ax.set_ylabel("Q (MVAr)")
    ax.set_ylim(top=float(j.q_max_mvar.max())+.23)
    ax.legend(frameon=False,ncol=3,fontsize=8,loc="upper right")
    ax=axes[2]
    ax.plot(j.time_h,1000*(f.pcc_upper_mw.to_numpy()-j.pcc_upper_mw.to_numpy()),color=RED,lw=1.3)
    ax.set_title("(c) Reduction in cap when allowing the higher facility Q",loc="left")
    ax.set_ylabel("Cap difference (kW)"); ax.set_xlabel("Elapsed simulation time (h)"); ax.set_ylim(bottom=0)
    for ax in axes:
        ax.grid(axis="y"); ax.set_xlim(lo,hi)
    fig.text(.10,.055,"Q varies with TES-related cooling electricity under the assumed constant facility PF.\nThe joint cap is conservative; actual storage schedules still require thermal/SOC checks and AC replay.",fontsize=9,color="#607785")
    save(fig,"pcc_cap_pq_detail")


def report(result, frames):
    table=[]; details=[]; prior=[]
    for c in result["cases"]:
        h=c["head_limit_mva"]; e=c["policies"]["ess_fixed_q"]; j=c["policies"]["joint_upper_q"]
        table.append(f"<tr><td>{h:g}</td><td>{e['cap_min_mw']:.3f}–{e['cap_max_mw']:.3f}</td><td>{j['cap_min_mw']:.3f}–{j['cap_max_mw']:.3f}</td><td>{j['minimum_baseline_headroom_mw']:+.3f}</td><td>{c['no_storage']['violation_h']:.3f}</td></tr>")
        for key,p in c['policies'].items():
            name="ESS 단독 대비" if key=="ess_fixed_q" else "ESS–TES 공동운전 대비"
            details.append(f"<tr><td>{h:g}</td><td>{name}</td><td>{p['baseline_cap_exceedance_h']:.3f}</td><td>{p['largest_baseline_cap_exceedance_mw']:.3f}</td><td>{html.escape(str(p['limiting_constraints']))}</td><td>{p['independent_ac_checks']:,}</td></tr>")
            d=p.get('previous_literature_cap_comparison',{}).get('max_absolute_delta_mw')
            prior.append(f"<tr><td>{h:g}</td><td>{name}</td><td>{1000*d:.3f}</td></tr>" if d is not None else "")
    c=result['cases'][0]; fixed=frames[40.]['ess_fixed_q']; joint=frames[40.]['joint_upper_q']
    count=sum(p['independent_ac_checks'] for x in result['cases'] for p in x['policies'].values())
    text=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>새 냉각모델의 PCC 상한 재산정</title>
<style>body{{max-width:1120px;margin:40px auto;padding:0 25px;font:16px/1.7 'Malgun Gothic',sans-serif;color:#22343f}}h1,h2{{color:#173f4e;line-height:1.3}}h2{{margin-top:42px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px 12px;border-bottom:1px solid #dce4e8;text-align:right}}th{{background:#f0f5f7}}th:first-child,td:first-child{{text-align:left}}img{{width:100%;height:auto;margin:20px 0}}.note{{border-left:3px solid #81929f;padding:8px 16px;background:#f5f8fa}}a{{color:#2168a8}}code,pre{{background:#f1f5f7}}pre{{padding:18px;white-space:pre-wrap}}small{{color:#5f737f}}</style>
<h1>새 냉각모델의 PCC 수전 상한 재산정</h1>
<p>문헌 기반 냉각모델의 기준 소비전력과 무효전력 가정을 사용해 1,438개 5분 구간의 상한을 다시 산정했다. 이번 결과는 <b>상한 산정과 계통 검증</b>이며, ESS–TES 운전 최적화는 실행하지 않았다.</p>
<h2>1. 유지한 조건과 이번 보완점</h2>
<ul><li>Modified IEEE 33-bus, 12.66 kV, AIDC 2번 모선 접속, 전원 1.04 pu, 전압범위 0.95–1.05 pu 및 기존 선로 보강조건 유지.</li>
<li>배경부하 최대 3.715 MW, 기존 시간 패턴과 P/Q 비율 유지. 공급한도 40·32.5·30·29.5 MVA는 기존 비교조건이며 실제 변압기 정격을 확인한 값이 아니다.</li>
<li>앞선 냉각 민감도 중 기준모델만 사용. 다른 온도차·COP 대안을 기본값으로 채택하지 않았다.</li>
<li>새 냉각모델의 계통 계산은 이전에도 수행했다. 이번에는 상한 결과를 독립된 실험으로 분리하고, TES의 충·방냉 가능 범위를 각 5분 안의 <b>10초 냉동기 열부하 최댓값·최솟값</b>으로 제한했다.</li></ul>
<h2>2. P·Q 계산과 두 종류의 상한</h2>
<pre>P_PCC = P_facility(TES) + P_ESS,charge − P_ESS,discharge
Q_PCC = P_facility(TES) × tan(acos(0.98)); Q_ESS = 0</pre>
<p>역률 0.98은 ESS를 제외한 시설에 적용하는 연구 가정이며 NLR·TUD 실측 역률이 아니다. 냉각 열출력 Q [MWth]와 계통 무효전력 Q [MVAr]를 구분한다. 무저장 기준 시설 P는 평균 {c['baseline_p_mean_mw']:.3f}, 최대 {c['baseline_p_peak_mw']:.3f} MW이며 Q는 {c['baseline_q_min_mvar']:.3f}–{c['baseline_q_max_mvar']:.3f} MVAr이다.</p>
<ul><li><b>ESS 단독 대비 상한:</b> 각 시점의 시설 Q는 고정하고, 계통 제약을 만족하는 PCC 유효전력의 경계를 탐색한다. ESS가 바꿀 수 있는 P 범위와 계통 허용 상한은 별개이다.</li>
<li><b>공동운전 대비 상한:</b> TES 충전에 따른 냉각 전력 증가까지 고려한 시설 Q 범위의 상단에서 경계를 계산한다. 따라서 ESS 단독 대비 상한보다 소폭 낮은 보수적 값이 나온다. 이것은 TES가 도움이 되지 않는다는 뜻이 아니다.</li></ul>
<h2>3. 시간대별 PCC 상한 결과</h2>
<table><tr><th>상위 공급한도<br>MVA</th><th>ESS 단독 대비 상한<br>MW</th><th>공동운전 대비 상한<br>MW</th><th>공동운전 상한−무저장 수요<br>최소값 MW</th><th>무저장 실제 AC 위반<br>h</th></tr>{''.join(table)}</table>
<p class="note">상한 범위는 시간대별 최솟값–최댓값이다. 최소 여유는 각 시점에서 상한과 수요를 뺀 뒤 그 최솟값을 취했다. 서로 다른 시점의 최소 상한과 최대 수요를 단순히 빼지 않았다. 음수 여유는 해당 상한을 만족하려면 감축이 필요함을 뜻하며, 저장장치로 실제 이행 가능한지는 아직 판정하지 않았다.</p>
<img src="pcc_caps_by_supply_limit.png" alt="공급한도별 AIDC 수요와 PCC 상한">
<p>40 MVA에서는 무저장 수요가 계통 제약을 만족했다. 무저장 기준 최소전압은 {c['no_storage']['min_voltage_pu']:.6f} pu, 최대 선로부하율은 {c['no_storage']['max_line_loading_percent']:.3f}%, 상위계통 최대 공급량은 {c['no_storage']['max_head_s_mva']:.3f} MVA이다. 공급한도를 낮추면 수요곡선은 그대로지만 허용 상한이 낮아진다. 기존 단순 냉각모델에서 얻은 ‘30 MVA ESS 단독, 29.5 MVA 공동운전 가능’ 분류는 이번 모델에 그대로 적용하지 않는다.</p>
<h2>4. 실제 계통 위반과 보수적 상한 초과는 다르다</h2>
<table><tr><th>MVA</th><th>상한 종류</th><th>무저장 수요의 상한 초과 h</th><th>최대 초과 MW</th><th>경계 결정 제약</th><th>독립 AC 점검 수</th></tr>{''.join(details)}</table>
<p>실제 무저장 AC 위반은 해당 시점의 실제 기준 P·Q를 사용했다. 공동운전 상한은 TES 충전까지 허용하는 더 높은 Q에서 계산했으므로, 무저장 수요가 이 보수적 상한을 넘는 시간을 실제 위반시간으로 부르면 안 된다. ESS 단독 상한도 경계 탐색 오차와 0.001 MW 차감 때문에 실제 AC 위반보다 한 구간 더 초과하는 경우가 있다. <code>head_apparent_power</code>는 상위계통 피상전력 공급한도를 뜻한다.</p>
<img src="pcc_cap_pq_detail.png" alt="시설 무효전력 조건과 상한 차이">
<h2>5. 10초 열부하 확인 및 검증 범위</h2>
<pre>TES 최대 충냉 = min(3, max(0, (26 − 5분 내 10초 최대 냉동기 열부하) / 1.01))
TES 최대 방냉 = min(3, max(0, 5분 내 10초 최소 냉동기 열부하 / 0.99))
단위: MWth. TES 보조펌프 전력의 냉수 루프 발열을 포함.</pre>
<p>기준 모델에서 TES 충냉 한계의 최솟값은 {joint.tes_max_charge_mw_th.min():.3f} MWth이다. SOC·지속시간을 반영한 가용에너지는 아직 포함하지 않는다. 앞선 문헌 냉각모델의 상한과 비교한 최대 차이는 아래와 같다.</p>
<table><tr><th>MVA</th><th>상한 종류</th><th>이전 문헌모델 상한 대비 최대 차이 kW</th></tr>{''.join(prior)}</table>
<p>10초 최대 열부하를 고려하면 일부 구간의 TES 충전 한계가 줄어든다. 그만큼 가정하는 최대 시설 Q도 낮아져, 공동운전용 PCC 상한은 이전보다 수 kW 높아질 수 있다. 계통 자체의 용량이 증가한 것은 아니다. ESS 단독 상한은 이 열적 보완의 영향을 받지 않는다.</p>
<ul><li>무저장 운전점 전체, 상한점 전체와 그 직후 첫 위반 경계를 pandapower AC 조류계산으로 교차검증했다. 상한 관련 독립 비교는 총 {count:,}개이다.</li><li>유한 P/Q 격자 점검을 통과했지만 연속 P/Q 영역 전체의 수학적 보장은 아니다.</li><li>탐색 오차 0.001 MW와 상한 차감 0.001 MW는 수치계산 설정이다. 예측오차·설비 고장 대비 예비력은 아니다.</li><li>계통 계산은 5분 평균 준정상상태이다. 10초 열제약 점검이 10초 전압·주파수 또는 과도안정도 검증을 뜻하지 않는다.</li></ul>
<h2>6. TUD의 위치와 다음 단계</h2>
<p>TUD는 냉각 입력 가정을 점검할 필요성을 확인한 간접 근거로 남는다. 이번 계산에는 TUD 실측값이나 추정계수를 새로 투입하지 않았고, TUD로 전체 냉각모델을 실측 검증했다고 주장하지 않는다.</p>
<p>다음에는 이번 PCC 상한과 <b>10초 기반 TES 충·방냉 한계</b>를 함께 ESS–TES 스케줄러에 전달해야 한다. SOC·초기/종료 저장량 복구·열제약을 만족하는 운전계획을 구한 뒤, 실제 운전 P·Q로 AC 조류계산을 재검증한다. 상한 파일만 연결해서는 열적 제약까지 자동으로 적용되지 않는다.</p>
<h2>결과 파일</h2><ul><li><a href="summary_table.csv">전체 상한 요약표</a></li><li><a href="summary.json">검증 결과와 지표</a></li><li><a href="../../experiments/cooling_pcc_limits_v1/config.json">실험 조건</a></li></ul>
<p><small>기존 모델·설정·과거 결과는 덮어쓰지 않았다. 수치 결과의 생성 환경과 입력/코드 해시는 각 공급한도 폴더에 기록했다. 그림은 계산 결과에서 생성했으며 실제 운전 스케줄을 나타내지 않는다.</small></p></html>'''
    (OUT/"report_ko.html").write_text(text,encoding="utf-8")


if __name__=="__main__":
    style(); result,frames=load(); overview(result,frames); detail(frames); report(result,frames)
    names=["report_ko.html","pcc_caps_by_supply_limit.png","pcc_caps_by_supply_limit.svg","pcc_cap_pq_detail.png","pcc_cap_pq_detail.svg"]
    manifest={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in names}
    (OUT/"report_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(OUT/"report_ko.html")
