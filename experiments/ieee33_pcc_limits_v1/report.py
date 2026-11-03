"""Render figures and a Korean report from the saved PCC-boundary experiment."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aidc.common.io import read, dump, sha
from aidc.common.paths import PROJECT_ROOT as ROOT


def table(headers, rows):
    return '<table><thead><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT/'outputs/ieee33_pcc_limits_v1')
    args = parser.parse_args()
    out = args.input_dir.resolve()
    s = read(out/'results.json')
    if not all(s['verification'].values()):
        raise ValueError('Resolve calculation validation failures before rendering the completed report')
    ref = pd.read_csv(out/'reference_limits_5min.csv')
    comp = pd.read_csv(out/'comparison_limits_5min.csv')
    t = ref.time_h.to_numpy()
    p0 = ref.no_storage_pcc_mw.to_numpy()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':'#243746','text.color':'#243746',
                         'xtick.color':'#536574','ytick.color':'#536574','axes.edgecolor':'#A9B5BE'})
    fig, ax = plt.subplots(3,1,figsize=(12.8,8.8),sharex=True,gridspec_kw={'height_ratios':[1,1.65,1]})
    fig.subplots_adjust(top=.88,bottom=.10,left=.085,right=.98,hspace=.30)
    fig.suptitle('Network-derived PCC import limits vs. AIDC demand',x=.085,y=.975,ha='left',fontsize=18,fontweight='bold')
    fig.text(.085,.935,'Modified IEEE 33-bus | 12.66 kV | AIDC at bus 2 | Background peak = 3.715 MW',fontsize=11)
    fig.text(.085,.907,'Conditional fixed-facility-PF boundary (0.98 lagging); deterministic 5-minute operating points',fontsize=10,color='#60717F')
    ax[0].plot(t,ref.background_p_mw,color='#798C9B',lw=1.4)
    ax[0].axhline(3.715,color='#798C9B',lw=1,ls='--')
    ax[0].set(ylabel='Background load (MW)',ylim=(0,4.3))
    ax[0].set_title('(a) Peak-preserved background demand',loc='left',fontweight='bold',fontsize=11)
    ax[1].plot(t,ref.pcc_upper_mw,color='#087F8C',lw=1.8,label='Reference network limit')
    ax[1].plot(t,comp.pcc_upper_mw,color='#97754B',lw=1.5,ls='--',label='Minimum-reinforcement limit')
    ax[1].plot(t,p0,color='#185EB0',lw=1.3,label='AIDC demand, no storage')
    ax[1].plot(t,p0+s['storage_rated_envelope']['total_charge_e_mw'],color='#70A2CF',lw=.9,ls=':',label='Rated joint charging point*')
    ax[1].set(ylabel='PCC power (MW)')
    ax[1].set_title('(b) Conditional grid limits and unchanged facility demand',loc='left',fontweight='bold',fontsize=11)
    ax[1].legend(loc='upper center',bbox_to_anchor=(.5,1.015),ncol=2,fontsize=9,frameon=True,facecolor='white',framealpha=.92)
    ax[1].set_ylim(min(p0)-1,max(ref.pcc_upper_mw.max(),comp.pcc_upper_mw.max())+5)
    ax[2].plot(t,ref.headroom_mw,color='#087F8C',lw=1.4,label='Reference')
    ax[2].plot(t,comp.headroom_mw,color='#97754B',lw=1.1,ls='--',label='Minimum reinforcement')
    ax[2].axhline(0,color='#BF4444',lw=1,ls='--')
    ax[2].set(ylabel='Headroom (MW)',xlabel='Elapsed time (h)',xlim=(0,120),
              ylim=(-.8,max(ref.headroom_mw.max(),comp.headroom_mw.max())+4))
    ax[2].set_title('(c) Grid limit minus no-storage demand (same time interval)',loc='left',fontweight='bold',fontsize=11)
    ax[2].legend(loc='upper right',ncol=2,fontsize=9,frameon=False)
    for a in ax:
        a.grid(alpha=.15)
        a.set_xticks(np.arange(0,121,24))
    minimum=s['results']['reference']['min_headroom_mw']
    fig.text(.085,.042,f'Reference minimum headroom: {minimum:.3f} MW | No-storage AC violations: {s["results"]["reference"]["operations"]["no_storage"]["violation_intervals"]}',fontweight='bold',fontsize=10)
    fig.text(.085,.018,'*Instantaneous rated charging check, not a feasible multi-period schedule. ESS has Q = 0; separate P/Q AC checks are recorded.',fontsize=8.5,color='#60717F')
    fig.savefig(out/'pcc_limits_comparison.png',dpi=180,facecolor='white')
    fig.savefig(out/'pcc_limits_comparison.svg',facecolor='white')
    plt.close(fig)

    fig, ax=plt.subplots(3,1,figsize=(12.8,8),sharex=True)
    fig.subplots_adjust(top=.88,bottom=.09,left=.085,right=.98,hspace=.30)
    fig.suptitle('AC verification of actual P/Q operating points',x=.085,y=.97,ha='left',fontsize=18,fontweight='bold')
    fig.text(.085,.92,'Reference network | No storage vs. rated joint charging | No network retuning or new dispatch optimization',fontsize=10)
    for name,label,color in [('no_storage','No storage','#185EB0'),('rated_joint_charge','Rated joint charging','#B56C38')]:
        rows=read(out/f'reference_{name}.json')
        ax[0].plot(t,[r['min_voltage_pu'] for r in rows],label=label,color=color,lw=1.3)
        ax[1].plot(t,[r['max_line_loading_percent'] for r in rows],label=label,color=color,lw=1.3)
        ax[2].plot(t,[r['head_s_mva'] for r in rows],label=label,color=color,lw=1.3)
    ax[0].axhline(.95,color='#BF4444',ls='--',lw=1,label='Lower voltage limit')
    ax[0].set(ylabel='Minimum voltage (p.u.)',ylim=(.947,1.035))
    ax[0].legend(ncol=3,fontsize=9,loc='upper right')
    ax[1].axhline(100,color='#BF4444',ls='--',lw=1)
    ax[1].set(ylabel='Max. line loading (%)',ylim=(0,108))
    ax[2].axhline(40,color='#BF4444',ls='--',lw=1)
    ax[2].set(ylabel='Supply apparent power (MVA)',xlabel='Elapsed time (h)',xlim=(0,120),ylim=(15,43))
    for a in ax:
        a.grid(alpha=.15)
        a.set_xticks(np.arange(0,121,24))
    fig.savefig(out/'ac_operating_checks.png',dpi=180,facecolor='white')
    plt.close(fig)

    labels={'reference':'기준 계통(여유 보강)','comparison':'비교 계통(최소 보강)'}
    metrics=[]
    for role,r in s['results'].items():
        metrics.append([labels[role],f"{r['bound_min_mw']:.3f}–{r['bound_max_mw']:.3f}",f"{r['min_headroom_mw']:.3f}",
                        r['above_cap_intervals'],r['operations']['no_storage']['violation_intervals']])
    mode_labels={'no_storage':'저장장치 미사용','existing_25_5_schedule':'기존 25.5 MW 스케줄 재생',
                 'rated_joint_charge':'ESS+TES 정격 최대 충전점','rated_joint_discharge':'ESS+TES 정격 최대 방전점'}
    ops=[]
    for role,r in s['results'].items():
        for mode,o in r['operations'].items():
            ops.append([labels[role],mode_labels[mode],f"{o['min_voltage_pu']:.5f}",f"{o['max_line_loading_percent']:.2f}",
                        f"{o['max_head_s_mva']:.3f}",o['violation_intervals'],o['unresolved_intervals']])
    reasons={'voltage_lower':'전압 하한','voltage_upper':'전압 상한','line_current':'선로 허용전류','head_apparent_power':'상위 공급한도'}
    reasons_text='; '.join(labels[role]+': '+', '.join(f'{reasons.get(k,k)} {v}구간' for k,v in r['limiting_constraint_counts'].items())
                          for role,r in s['results'].items())
    k=s['results']['reference']['minimum_headroom_interval']
    close=ref.iloc[k]
    verification=table(['확인 항목','결과'],[[k,'PASS' if v else 'CHECK'] for k,v in s['verification'].items()])
    tests_note=''
    if (out/'final_tests.xml').exists():
        suites=ET.parse(out/'final_tests.xml').getroot().iter('testsuite')
        counts={key:0 for key in ('tests','failures','errors','skipped')}
        for suite in suites:
            for key in counts:
                counts[key]+=int(suite.get(key,0))
        tests_note=f'<p>자동 테스트: {counts["tests"]}개, 실패 {counts["failures"]}, 오류 {counts["errors"]}, 건너뜀 {counts["skipped"]}.</p>'
    implementation=[
        'src/aidc/grid/pcc_capacity.py','src/aidc/coordination/dso/pcc_limits.py',
        'experiments/ieee33_pcc_limits_v1/run.py','experiments/ieee33_pcc_limits_v1/report.py',
        'tests/grid/test_pcc_capacity.py','tests/coordination/test_pcc_limits.py',
        'tests/grid/test_ieee33_pcc_limits_v1.py','configs/ieee33_pcc_limits_v1.json']
    dump(out/'implementation_manifest.json', {p:sha(ROOT/p) for p in implementation})
    no_storage_ok=s['results']['reference']['operations']['no_storage']['violation_intervals']==0
    conclusion=('최대부하 3.715 MW 기준에서 현재 AIDC는 저장장치 없이도 기준 계통의 제약을 만족한다.'
                if no_storage_ok else '현재 AIDC 수요에서 계통 제약 위반이 관측되었다. 아래 위반 횟수와 조건을 확인해야 한다.')
    html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>5분 PCC 허용 상한 산정</title>
    <style>body{{font:16px/1.65 "Malgun Gothic",sans-serif;color:#243746;max-width:1180px;margin:40px auto;padding:0 24px}}
    h1,h2{{line-height:1.3}}h2{{margin-top:36px;border-bottom:1px solid #cbd5dd;padding-bottom:8px}}
    table{{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}}td,th{{padding:9px;border:1px solid #d6dfe5;text-align:left}}
    th{{background:#eef4f7}}img{{width:100%;height:auto}}.note{{background:#eef6f5;padding:18px;border-left:4px solid #087F8C}}
    code{{background:#eff2f4;padding:2px 4px}}a{{color:#185EB0}}</style>
    <h1>Modified IEEE 33-bus: 5분 단위 PCC 허용 상한</h1>
    <p>실험: <code>ieee33_pcc_limits_v1</code> · 계산 시각 UTC {escape(s['created_utc'])}</p>
    <div class="note"><b>결론:</b> {conclusion}
    기준 계통의 고정 역률 조건부 상한은 {s['results']['reference']['bound_min_mw']:.3f}–{s['results']['reference']['bound_max_mw']:.3f} MW,
    실제 수요 대비 같은 시점의 최소 여유는 {minimum:.3f} MW이다. 이는 협조운영이 불필요하다는 일반 결론이 아니라 현재 기준 시나리오에 혼잡이 없다는 결과이다.</div>
    <h2>1. 유지·선정한 조건</h2>
    <ul><li>12.66 kV, AIDC Bus 2, 전원 1.04 pu, 전압범위 0.95–1.05 pu. 기존 보강 조건·시설 수요·ESS/TES 사양 유지.</li>
    <li>SimBench에서 차용한 기존 시간 형태 유지. 선택한 5일의 배경부하 최대 합계를 3.715 MW로 설정. 연간 최대부하나 실제 동시 계측값을 뜻하지 않는다.</li>
    <li>배경부하 최소/평균/최대: {s['background']['min_mw']:.3f}/{s['background']['mean_mw']:.3f}/{s['background']['max_mw']:.3f} MW.</li>
    <li>AIDC 무저장 PCC 수요 최소/평균/최대: {s['aidc']['min_mw']:.3f}/{s['aidc']['mean_mw']:.3f}/{s['aidc']['max_mw']:.3f} MW.</li>
    <li>1,438개 5분 평균 구간, 총 {s['duration_h']:.3f} h. 15분 원본 유지값 변환이며 새로운 실측 5분 변동을 생성한 것이 아니다.</li>
    <li>상위 공급한도 40 MVA와 기타 선로 600 A는 기존 연구 가정이다. 40 MVA를 실제 모델링된 변압기의 정격으로 해석하지 않는다.</li></ul>
    <h2>2. 계산 방법과 적용 경계</h2>
    <p>각 시점 배경부하를 고정하고, AIDC 수요가 시설 역률 0.98을 유지하며 증가하는 조건
    <code>Q = P × tan(acos(0.98))</code>에서 AC 조류계산을 반복했다. 0–50 MW를 5 MW 간격으로 검사한 뒤
    첫 물리 제약 경계를 0.001 MW 이내로 좁혔다. 50 MW는 탐색 범위일 뿐 장비 정격이 아니다.</p>
    <p>상한은 수치적으로 확인된 고전압 해의 조건부 경계이며 전역 최적성·모든 P/Q 조합·예측오차까지 보장하지 않는다.
    원점 부적합, 수치 미수렴, 비단조 표본, 탐색 범위 도달은 별도 상태로 구분하고 0 MW 또는 물리 최대용량으로 오해하지 않도록 했다.</p>
    <h2>3. 결과</h2>
    {table(['계통','조건부 상한 범위 (MW)','최소 동시간 여유 (MW)','상한 초과 구간','무저장 AC 위반 구간'],metrics)}
    <p>제한 원인(경계 바로 바깥에서 확인): {escape(reasons_text)}.</p>
    <p>기준 계통에서 가장 여유가 작은 시점: {escape(str(close.timestamp_utc))} (경과 {close.time_h:.2f} h).
    해당 시점 수요 {close.no_storage_pcc_mw:.3f} MW, 상한 {close.pcc_upper_mw:.3f} MW.</p>
    <img src="pcc_limits_comparison.png" alt="Background load, grid limits, AIDC demand and headroom">
    <h2>4. 저장장치의 실제 P/Q 조건 별도 확인</h2>
    <p>기존 모델에서 ESS는 Q=0이다. 따라서 ESS 충·방전 후의 순수전전력 전체에 역률 0.98을 다시 적용하면 안 된다.
    기존 스케줄과 정격 충·방전점에서는 <code>Q = (P_PCC − P_ESS,ch + P_ESS,dis) × tan(acos(0.98))</code>로 검사했다.</p>
    {table(['계통','운전점','최저전압 (pu)','최대 선로부하 (%)','최대 공급 (MVA)','위반 구간','미해결 구간'],ops)}
    <p>정격 충·방전점은 SOC·지속시간·충전복원·냉동기 여유를 무시한 순간 출력 점검이다. 실행 가능한 운전계획이나 전체 P/Q 영역의 증명이 아니다.
    기존 25.5 MW 스케줄도 재생했을 뿐 새 상한으로 다시 최적화하지 않았다.</p>
    <img src="ac_operating_checks.png" alt="Actual-PQ AC verification">
    <h2>5. 검증</h2>{verification}{tests_note}
    <p>독립 Newton–Raphson 대조: 기준 계통 {s['results']['reference']['crosscheck_count']}점,
    비교 계통 {s['results']['comparison']['crosscheck_count']}점. 극값·최소 여유·규칙적 표본에서 상한 양쪽과 실제 수요를 대조했다.</p>
    <h2>6. 해석 및 다음 단계</h2>
    <ul><li>기존 25.5 MW는 인위적으로 부여한 실험 상한이었다. 이번 상한은 선택한 계통·배경부하·역률 조건에서 계산한 값이다.</li>
    <li>현재 기준 시나리오에서는 제약 준수를 위한 피크 감축이 필요하지 않다. 경제적 운전이나 향후 혼잡 대응의 가치까지 없다는 뜻은 아니다.</li>
    <li>협조운영 효과를 검토하려면 기준 시나리오를 보존하고, 근거와 범위를 명시한 혼잡 조건을 별도 설계해야 한다. 결과를 맞추기 위한 계통 재조정은 하지 않는다.</li>
    <li>다음 연결 작업에서는 ESS–TES 운전에 따른 Q 조건을 반영한 상한/제약 형식을 확정하고, 기존 스케줄러에 연결하여 운전계획과 AC 조류를 함께 검증해야 한다.</li></ul>
    <h2>7. 파일·자료 출처</h2><p>상한 CSV: <a href="reference_limits_5min.csv">기준 계통</a> · <a href="comparison_limits_5min.csv">비교 계통</a>.
    <a href="results.json">전체 결과·출처·hash</a> · <a href="config_snapshot.json">실험 조건</a>.</p>
    <p>SimBench 데이터 라이선스 ODbL/DbCL. 원본·차용 방법은 이전 실험의 profile_audit와 config를 참조하며 새 결과에 함께 기록했다.
    <a href="https://simbench.de/en/download/datasets/">SimBench dataset</a> ·
    <a href="https://simbench.readthedocs.io/en/stable/profiles.html">Profile interface</a>.</p>
    <p>다수 고객 OPF 배분, 불확실성 강건성, 동적 전압·보호·N−1, 설비 증설 최적화, DFL, HILS는 이번 범위에 포함하지 않는다.</p></html>'''
    (out/'report_ko.html').write_text(html,encoding='utf-8')
    print(out/'report_ko.html')


if __name__ == '__main__':
    main()
