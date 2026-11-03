"""Readable Korean report and scientific figures from verified output files."""
from __future__ import annotations
import argparse
import html
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT


def figures(out, summary, frame, limits, solution):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    t=frame.time_h.to_numpy()
    s=solution['schedule']
    fig,axs=plt.subplots(3,1,figsize=(12,9.5),sharex=True,layout='constrained')
    ax=axs[0]
    ax.plot(t,limits.old_fixed_pf_upper_mw,color='#8f9ba5',lw=1.1,ls=':',label='Previous fixed-PF boundary')
    ax.plot(t,limits.pcc_upper_mw,color='#b64835',lw=1.4,label='Recomputed grid import cap')
    ax.plot(t,frame.no_storage_pcc_mw,color='#b1bdc3',lw=2.4,label='No storage')
    ax.plot(t,frame.pcc_mw,color='#007c83',lw=1.,label='ESS-TES schedule')
    ax.set(ylabel='PCC power (MW)',title='(a) Grid import cap and scheduled demand')
    ax.legend(frameon=False,ncols=2,loc='center left',fontsize=9)
    contribution_ess=frame.ess_discharge_mw-frame.ess_charge_mw
    contribution_tes=frame.no_storage_pcc_mw-frame.thermal_pcc_mw
    axs[1].plot(t,contribution_ess,color='#2469ad',lw=1.3,label='ESS contribution')
    axs[1].plot(t,contribution_tes,color='#d67b21',lw=1.1,label='TES contribution at PCC')
    axs[1].axhline(0,color='#999999',lw=.7)
    axs[1].set(ylabel='PCC reduction (MW)',title='(b) Positive = lower import; negative = charging / higher import')
    axs[1].legend(frameon=False,ncols=2,loc='lower left')
    edges=np.r_[t,t[-1]+1/12]
    axs[2].plot(edges,np.asarray(s['ess_energy_mwh'])/4*100,color='#2469ad',lw=1.4,label='ESS SOC')
    axs[2].plot(edges,np.asarray(s['tes_energy_mwh_th'])/10*100,color='#d67b21',lw=1.3,label='TES SOC')
    axs[2].axhline(50,color='#999999',ls=':',lw=1,label='Initial / final 50%')
    axs[2].set(ylabel='SOC (%)',xlabel='Elapsed simulation time (h)',ylim=(0,100),title='(c) Storage states including terminal restoration')
    axs[2].legend(frameon=False,ncols=3,loc='lower left')
    for a in axs:
        a.grid(alpha=.18)
        a.set_xlim(0,120)
        a.set_xticks(np.arange(0,121,24))
    fig.suptitle('Grid-derived PCC limits with unity-power-factor ESS\nModified IEEE 33-bus | 5-minute means | ESS Q = 0 | Energy-minimizing offline schedule',fontsize=14,color='#173e4d')
    for ext in ('png','svg'): fig.savefig(out/f'grid_linked_dispatch.{ext}',dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True,layout='constrained')
    axs[0].plot(t,frame.min_voltage_pu,color='#007c83',lw=1.2,label='Minimum bus voltage')
    axs[0].axhline(.95,color='#b64835',ls='--',label='Lower voltage limit')
    axs[0].set(ylabel='Voltage (p.u.)',ylim=(.945,1.045))
    axs[1].plot(t,frame.max_line_loading_percent,color='#2469ad',lw=1.2,label='Maximum line loading')
    axs[1].axhline(100,color='#b64835',ls='--',label='Line loading limit')
    axs[1].set(ylabel='Line loading (%)',ylim=(0,105))
    axs[2].plot(t,frame.head_s_mva,color='#d67b21',lw=1.2,label='Upstream apparent power')
    axs[2].axhline(40,color='#b64835',ls='--',label='Assumed upstream limit: 40 MVA')
    axs[2].set(ylabel='Apparent power (MVA)',xlabel='Elapsed simulation time (h)',ylim=(0,43))
    for a in axs:
        a.grid(alpha=.18); a.legend(frameon=False,ncols=2,loc='lower left')
        a.set_xlim(0,120); a.set_xticks(np.arange(0,121,24))
    fig.suptitle('AC validation of the actual ESS-TES schedule\nFacility Q follows cooling demand; ESS changes P only',fontsize=14,color='#173e4d')
    for ext in ('png','svg'): fig.savefig(out/f'actual_dispatch_grid_validation.{ext}',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/ieee33_storage_coordination_v1')
    args=parser.parse_args()
    out=args.output_dir.resolve()
    if not out.is_relative_to((ROOT/'outputs').resolve()): raise ValueError('Report directory outside outputs')
    summary=read(out/'summary.json'); verification=read(out/'verification.json')
    solution=read(out/'dispatch_solution.json')
    frame=pd.read_csv(out/'schedule_and_ac_5min.csv'); limits=pd.read_csv(out/'limits_5min.csv')
    figures(out,summary,frame,limits,solution)
    l,m,g=summary['limits'],summary['operation'],summary['grid']
    test_files=[ROOT/'outputs/ieee33_storage_coordination_v1_tests_nlr.xml',
                ROOT/'outputs/ieee33_storage_coordination_v1_tests_grid.xml']
    suites=[s for path in test_files if path.is_file() for s in ET.parse(path).getroot().iter('testsuite')]
    test_count=sum(int(s.get('tests',0)) for s in suites)
    test_failures=sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)
    readback=read(out/'readback_verification.json') if (out/'readback_verification.json').is_file() else None
    energy_note=''
    if readback and readback['analytical_energy_check']['lower_bound_attained']:
        analytical=readback['analytical_energy_check']
        energy_note=f'<p>별도 수식으로 구한 추가 수전전력량 하한 {analytical["lower_bound_increment_mwh"]:.6f} MWh와 실제 결과가 일치했다. 현재 조건에서는 불필요한 방전 없이 TES 대기손실만 보충하는 운전이 에너지 최소화 목적에 부합한다.</p>'
    comparison=[('PCC 수전 상한 범위 (MW)',f"{l['old_min_mw']:.3f}–{l['old_max_mw']:.3f}",f"{l['min_mw']:.3f}–{l['max_mw']:.3f}"),
        ('Q 가정','PCC의 P 증가에 비례하여 Q 증가','현재 시설·TES의 Q 범위; ESS Q=0'),
        ('새 상한으로 ESS–TES 재최적화','미실행',summary['solver_status']),
        ('운전계획 AC 검증','기존 25.5 MW 운전계획 재생',f"{g['feasible_intervals']}/{summary['intervals']} 구간 통과")]
    body=''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in row)+'</tr>' for row in comparison)
    checks=''.join(f'<li>{html.escape(k)}: {v}</li>' for k,v in verification['checks'].items())
    note=('ESS와 TES의 피크 저감 방전이 필요하지 않았다.' if m['ess_discharge_energy_mwh']<1e-6 and m['tes_discharge_energy_mwh_th']<1e-6 else
          '저장장치 운전량은 아래 결과를 확인한다.')
    document=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ESS Q=0 계통 상한–운전계획 연결 검증</title>
<style>body{{max-width:1150px;margin:35px auto;padding:0 24px;font-family:Malgun Gothic,Arial,sans-serif;line-height:1.8;color:#203c48}}h1,h2{{color:#123c51}}h2{{border-bottom:1px solid #d7e1e5;margin-top:32px}}table{{width:100%;border-collapse:collapse}}th,td{{padding:12px;border-bottom:1px solid #d7e1e5;text-align:left}}th{{background:#eef5f7}}.note,.eq{{padding:18px;background:#edf6f5;border-left:4px solid #087e83}}.warn{{background:#fff4e7;border-left:4px solid #bc7e28;padding:18px}}img{{width:100%;height:auto}}a{{color:#087e83}}</style>
<h1>ESS Q=0 조건의 PCC 수전 상한 → ESS–TES 운전계획 → AC 계통 검증</h1>
<p class="note">검증 통과: <b>{verification['passed']}</b>. 기존 기준 계통과 5일 프로파일의 <b>{summary['intervals']}개 5분 구간</b>을 대상으로 수행했다. {note} 상한 준수를 위해 부하·계통·저장장치 사양을 바꾸지 않았다.</p>
<h2>1. 무엇을 연결했는가?</h2><p>기존 고정 25.5 MW 시험 상한 대신, 현재 계통과 배경부하에서 계산한 시간별 상한을 기존 ESS–TES 스케줄러에 입력했다. 전력수입량 최소화, 완전예측, ESS 1 MW/4 MWh, TES 3 MWth/10 MWhth, 각 충·방전 효율 0.9, 초기·종료 SOC 50% 조건은 유지했다.</p>
<table><tr><th>항목</th><th>이전 조건부 상한</th><th>이번 연결 실험</th></tr>{body}</table>
<h2>2. P·Q 계산 규칙</h2><div class="eq">P_facility(t) = P_no-storage(t) + a·TES_charge(t) − b·TES_discharge(t)<br>P_PCC(t) = P_facility(t) + ESS_charge(t) − ESS_discharge(t)<br>Q_PCC(t) = P_facility(t) × tan(acos(0.98)); Q_ESS(t) = 0</div>
<p>ESS는 유효전력만 조절한다. TES는 냉동기·펌프 등 시설 전력소비를 바꾸므로 해당 변화에 시설 역률 가정을 적용한다. TES의 열출력 MWth와 계통 무효전력 Mvar는 다른 양이다. 이 시설 Q 모델은 기존 등가 역률 가정이며 개별 UPS·모터의 측정된 Q 모델이 아니다.</p>
<p>각 구간의 TES 정격과 냉동기 여유용량으로 가능한 시설 Q 범위를 계산하고, 상단 Q에서 P 상한을 탐색했다. 상한은 수치 여유 0.001 MW를 차감했고, 구간별 P/Q 표본 격자 {summary['pq_mesh_points']:,}개를 추가 검사했다. 이 범위는 SOC를 무시한 보수적 외곽 범위이며 연속시간 제공 가능한 유연성 용량이 아니다.</p>
<p class="warn">상한 변화는 계통 보강 효과가 아니라 <b>Q 계산 조건의 차이</b>다. 새 상한은 현재 시설의 Q 범위에 조건부인 운전용 한도이며, AIDC 규모를 그 MW까지 늘려도 된다는 신규 접속용량 인증이 아니다. 유한한 P/Q 격자 검사는 연속 영역 전체에 대한 수학적 보증이 아니다. 따라서 최종 운전계획의 모든 실제 P·Q를 AC 조류계산으로 다시 검증했다.</p>
<h2>3. 운전 결과를 쉽게 해석하면</h2><ul><li>저장장치 미사용 최대 수요: <b>{m['no_storage_pcc_peak_mw']:.3f} MW</b>; 운전 후 최대: <b>{m['pcc_peak_mw']:.3f} MW</b>.</li>
<li>같은 시각의 상한−운전 후 수요 최소 여유: <b>{l['minimum_same_time_headroom_after_mw']:.3f} MW</b>.</li>
<li>ESS 충전/방전: {m['ess_charge_energy_mwh']:.6f}/{m['ess_discharge_energy_mwh']:.6f} MWh.</li>
<li>TES 축냉/방냉: {m['tes_charge_energy_mwh_th']:.6f}/{m['tes_discharge_energy_mwh_th']:.6f} MWhth.</li>
<li>미사용 대비 추가 수전전력량: {m['pcc_energy_increment_mwh']:.6f} MWh. 설치된 TES의 대기손실은 {m['tes_standby_loss_mwh_th']:.6f} MWhth이며, 종료 SOC 복원을 위한 축냉이 필요하다.</li></ul>
<p>현재 목적함수는 요금 절감이 아니라 수전 전력량 최소화다. 손실이 있는 저장장치의 불필요한 순환운전을 유도하지 않는다. 일정 COP·요금 미포함 조건에서는 같은 전력량을 만드는 여러 충전 시점이 동등할 수 있으므로, 특정 충전 시각 자체를 경제적 최적 시각으로 해석하지 않는다.</p>
<img src="grid_linked_dispatch.png" alt="계통 상한과 저장장치 운전 결과">
{energy_note}
<h2>4. 실제 운전점의 계통 검증</h2><ul><li>전압·전류·상위 공급한도 모두 준수: {g['feasible_intervals']}/{summary['intervals']} 구간; 위반 {g['violation_intervals']}개, 미해결 {g['unresolved_intervals']}개.</li>
<li>최저/최고 전압: {g['min_voltage_pu']:.6f}/{g['max_voltage_pu']:.6f} p.u. (허용 0.95–1.05).</li>
<li>최대 선로 부하율: {g['max_line_loading_percent']:.3f}% (허용 100%).</li>
<li>최대 상위 공급 피상전력: {g['max_head_s_mva']:.3f} MVA (연구 가정 40 MVA).</li>
<li>독립 Newton–Raphson 교차검사: {verification['nr_crosscheck_points']}점. 보호된 기존 파일 {verification['protected_file_count']}개 변경 없음.</li></ul>
<img src="actual_dispatch_grid_validation.png" alt="운전점 계통검증">
<h2>5. 검증 기록 및 적용 한계</h2><p>관련 단위·회귀·소규모 AC 연결 시험 {test_count}개, 실패·오류 {test_failures}개. 저장 파일 재검증: {readback['passed'] if readback else '아직 실행하지 않음'}.</p><ul>{checks}</ul>
<p>이는 원래 프로파일과 확정 기준 계통의 오프라인 연결 검증이다. 최소 보강 비교안과 새로 만든 3개 부하 프로파일은 이번에 재실행하지 않았다. 전기요금, 예측오차, 다수 고객 OPF 배분, DFL, HIL은 미포함이다. 5분 평균 조류계산은 순간 파형·보호·전력품질·새 열동역학을 검증하지 않는다. 다음 단계에서는 정당화된 혼잡 시나리오 또는 요금 목적을 별도로 설정해 협조운영 효과를 평가할 수 있다.</p>
<h2>6. 파일</h2><p><a href="summary.json">결과 요약</a> · <a href="verification.json">독립 검증</a> · <a href="limits_5min.csv">시간별 상한</a> · <a href="schedule_and_ac_5min.csv">운전·계통 결과</a> · <a href="dispatch_solution.json">최적화 결과</a></p></html>'''
    (out/'report_ko.html').write_text(document,encoding='utf-8')
    dump(out/'report_manifest.json',dict(source_sha256=sha(Path(__file__)),
        outputs={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.png','.svg','.html')}))
    print(out/'report_ko.html')


if __name__=='__main__':
    main()
