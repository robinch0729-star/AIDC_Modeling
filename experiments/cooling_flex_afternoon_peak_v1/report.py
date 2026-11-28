"""Plot the fixed-baseline output bottleneck, not a fictitious request schedule."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aidc.common.paths import PROJECT_ROOT as ROOT

OUT = ROOT / 'outputs/cooling_flex_afternoon_peak_v1'


def main():
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    case = summary['results']['forced_0p5']
    assert case['status'] == 'infeasible' and not summary['requested_service_feasible']
    data = pd.read_csv(OUT / 'event_power_bound.csv')
    setup = json.loads((OUT / 'setup.json').read_text(encoding='utf-8'))
    baseline = pd.read_csv(ROOT / setup['config']['baseline_dir'] / 'schedule_and_ac_5min.csv')
    j, k = summary['event']['start_index'], summary['event']['end_index_exclusive']
    e = baseline.iloc[j:k]
    report = OUT / 'report'
    report.mkdir(exist_ok=True)
    colors = dict(ink='#183C50', muted='#526775', grid='#DFE7EC', blue='#2166AC',
                  orange='#DD7C27', red='#BE4635', grey='#84949F')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.labelcolor': colors['muted'], 'xtick.color': colors['muted'],
        'ytick.color': colors['muted'], 'axes.titlecolor': colors['ink'],
        'axes.spines.top': False, 'axes.spines.right': False,
        'svg.fonttype': 'none'})
    fig, ax = plt.subplots(2, 1, figsize=(12, 8.2), gridspec_kw={'height_ratios': [1.1, 1]})
    fig.subplots_adjust(left=.09, right=.98, bottom=.14, top=.75, hspace=.70)
    fig.text(.09, .955, '32 MVA | Fixed 14:00–15:00 reduction request', fontsize=19,
             color=colors['ink'], weight='bold')
    fig.text(.09, .914, 'May 14, 2026 (simulated KST) | Additional 0.5 MW in every 5-minute interval',
             color=colors['muted'], fontsize=11)
    fig.text(.09, .877, 'Result: infeasible against the frozen economic baseline',
             color=colors['red'], weight='bold', fontsize=13)
    t = np.arange(12) * 5
    edges = np.arange(13) * 5
    ax[0].set_title('(a) Requested import is below the output-only physical lower bound', loc='left', pad=40, weight='bold', fontsize=12)
    for col, label, color, style in [
        ('baseline_pcc_mw', 'Frozen economic baseline', colors['grey'], '-'),
        ('requested_pcc_upper_mw', 'Requested baseline − 0.5 MW', colors['red'], '--'),
        ('optimistic_minimum_pcc_mw', 'Minimum with both devices at full output*', colors['blue'], '-')]:
        ax[0].stairs(data[col].to_numpy(), edges, label=label, color=color, linestyle=style,
                     linewidth=1.9, baseline=None)
    ax[0].legend(loc='lower left', bbox_to_anchor=(0, 1.02, 1, .2), mode='expand',
                 ncol=3, frameon=False, borderaxespad=0, fontsize=9)
    ax[0].set_ylabel('PCC power (MW)')
    for index in np.flatnonzero(data.output_bound_blocks_request):
        ax[0].axvspan(t[index], t[index] + 5, color=colors['red'], alpha=.12)
    coeff = setup['marginal_pcc_coefficients']
    ess_margin = 1 - e.ess_discharge_mw.to_numpy() + e.ess_charge_mw.to_numpy()
    tes_margin = (coeff['reduction_mwe_per_mwth'] *
        (data.tes_discharge_limit_mw_th.to_numpy() - e.tes_discharge_mw_th.to_numpy())
        + coeff['increase_mwe_per_mwth'] * e.tes_charge_mw_th.to_numpy())
    np.testing.assert_allclose(ess_margin + tes_margin, data.optimistic_additional_reduction_mw, atol=1e-7, rtol=0)
    ax[1].set_title('(b) Extra discharge power available above the frozen baseline*',
                    loc='left', pad=39, weight='bold', fontsize=12)
    ax[1].bar(t+2.5, ess_margin, width=4, color=colors['blue'], label='ESS extra output margin')
    ax[1].bar(t+2.5, tes_margin, width=4, bottom=ess_margin, color=colors['orange'], label='TES extra PCC reduction margin')
    ax[1].axhline(.5, color=colors['red'], linestyle='--', label='Required: 0.5 MW', linewidth=1.6)
    ax[1].legend(loc='lower left', bbox_to_anchor=(0, 1.02, 1, .2), mode='expand', ncol=3,
                 frameon=False, borderaxespad=0, fontsize=9)
    for index in np.flatnonzero(data.output_bound_blocks_request):
        ax[1].text(t[index]+2.5, .06, '0', ha='center', color=colors['red'], weight='bold', fontsize=12)
    ax[1].set_ylabel('Additional PCC reduction (MW)')
    ax[1].set_ylim(0, 1.85)
    for a in ax:
        a.set_xlim(0, 60)
        a.set_xticks([0, 10, 20, 30, 40, 50, 60], ['14:00', '14:10', '14:20', '14:30', '14:40', '14:50', '15:00'])
        a.grid(axis='y', color=colors['grid'])
        a.set_axisbelow(True)
        a.spines['left'].set_color(colors['grey'])
        a.spines['bottom'].set_color(colors['grey'])
    ax[1].set_xlabel('Simulated KST on May 14')
    fig.text(.09, .059, '*Output-only bound: ignores SOC and recharge. It is not an achievable service schedule.', color=colors['muted'], fontsize=10)
    fig.text(.09, .029, '14:30–14:35 and 14:50–14:55: baseline already uses ESS 1 MW + TES 3 MWth. Extra firm capacity = 0 MW.', color=colors['muted'], fontsize=10)
    for extension in ('png', 'svg'):
        fig.savefig(report / f'afternoon_infeasibility.{extension}', dpi=180, facecolor='white')
    plt.close(fig)
    baseline_totals = dict(ess_event_discharge_kwh=float(e.ess_discharge_mw.sum()/12*1000),
        tes_event_discharge_kwh_th=float(e.tes_discharge_mw_th.sum()/12*1000),
        ess_event_charge_kwh=float(e.ess_charge_mw.sum()/12*1000),
        tes_event_charge_kwh_th=float(e.tes_charge_mw_th.sum()/12*1000))
    (report / 'baseline_event_totals.json').write_text(json.dumps(baseline_totals, indent=2), encoding='utf-8')
    text = '''32 MVA, 기존 요청일 2026-05-14 14:00–15:00 추가 감축 실험

결론: 고정된 최신 경제운전 계획보다 모든 5분 구간에서 0.5 MW씩 추가 감축하는 요청은 이행 불가능하다.
이는 계통 제약을 지키는 기본 운전이 불가능하다는 뜻이 아니라, 그 기본 운전보다 더 줄이는 추가 서비스가 불가능하다는 뜻이다.

비교 기준: 전력량요금 + 기본요금 + 방전 열화비 21원/kWh, 외부 청구 하한 0 MW인 조건부 경제운전 결과를 그대로 고정.
이전 요청일은 유지하고 18:30–19:30을 14:00–15:00으로만 변경. 이번 시간은 연구자가 지정한 대표 시간이지 계통 최혼잡 시간 선정 결과가 아니다.

검증: 무요청 대조 계산은 동일한 목적함수 값을 재현했고, 1,438개 5분 구간의 AC 조류계산을 통과했다.
요청 계산은 전체 MILP의 LP 완화 단계에서 infeasible 판정(HiGHS status 2)을 얻었다.
LP 완화에도 해가 없으므로 정수 제약이 있는 원래 MILP 역시 해가 없다. 시간 초과나 미수렴으로 판단한 것이 아니다.

원인: 14:30–14:35와 14:50–14:55에는 기존 계획이 이미 ESS 1 MW, TES 3 MWth를 동시에 최대 방전/방냉한다.
TES 3 MWth의 PCC 감축 기여는 약 0.676 MW이며, ESS와 합쳐 약 1.676 MW이다.
두 구간에서 추가 0.5 MW 요청은 이 출력 한계를 초과한다. SOC나 충전시간을 무시해도 불가능하다.

추가 운전비: 산정 불가. 손익분기 보상단가: 산정 불가. 0원이라는 뜻이 아니다.
신규 요청 대응 스케줄이 존재하지 않으므로 ESS/TES 신규 대응량이나 보상수익을 계산하지 않았다.

해석 범위: 이 고정 기준계획에 대한 매 구간 일정출력 서비스의 제한이다. 다른 시간대/다른 기준계획/시간별로 변하는 감축 상품까지 불가능하다는 뜻은 아니다.
같은 비용의 경제운전 계획이 여러 개 존재할 수 있으나, 기준계획을 사후에 바꿔 서비스 여유를 만드는 것은 이번 비교조건을 변경하는 것이므로 하지 않았다.
무요청 대조의 동률 해에서 나타난 시간당 수전 감소는 일정 0.5 MW 이행이 아니며 보상 대상 서비스로 간주하지 않았다.
한 시간 총 500 kWh만 줄이고 구간별 감축량을 바꾸는 방식은 별개의 서비스 정의다. 이번에 임의로 변경하거나 최적화하지 않았다.
'''
    (report / 'results_ko.txt').write_text(text, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
