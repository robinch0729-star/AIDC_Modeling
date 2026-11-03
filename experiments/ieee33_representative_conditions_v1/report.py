"""Generate a Korean research report and readable scientific figures."""
from __future__ import annotations
import html
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from aidc.common.io import read,dump,sha
from aidc.common.paths import PROJECT_ROOT as ROOT


def make_figures(out,cfg,screen,details):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.facecolor':'white'})
    blue,orange,teal,red='#2563a6','#df872f','#007e87','#ba4336'
    fig,axs=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
    heads=cfg['head_limits_mva']; x=np.arange(len(heads))
    for delta,key,label,color in [(-.18,'no_storage','No storage',blue),(.18,'optimistic_discharge','Maximum discharge (optimistic)',orange)]:
        y=[screen['cases'][f'head_{h:g}'][key]['violation_h'] for h in heads]
        bars=axs[0].bar(x+delta,y,width=.36,color=color,label=label)
        axs[0].bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    axs[0].set_xticks(x,[f'{v:g}' for v in heads])
    axs[0].set(xlabel='Assumed upstream supply limit (MVA)',ylabel='Violation duration (h)',
        title='(a) Supply-limit sensitivity | original background',ylim=(0,32))
    axs[0].legend(frameon=False,fontsize=8)
    bg=cfg['background_multipliers']
    for key,label,color in [('no_storage','No storage',blue),('optimistic_discharge','Maximum discharge (optimistic)',orange)]:
        y=[screen['cases'][f'bg_{m:.2f}'][key]['min_voltage_pu'] for m in bg]
        axs[1].plot(np.array(bg)*100,y,marker='o',color=color,label=label)
    axs[1].axhline(.95,color=red,ls='--',label='Voltage lower limit')
    axs[1].set(xlabel='Background P and Q (% of baseline)',ylabel='Minimum voltage (p.u.)',
        title='(b) Background-load sensitivity | 40 MVA limit')
    axs[1].set_xticks(np.array(bg)*100)
    axs[1].legend(frameon=False,fontsize=8,loc='lower left')
    for a in axs: a.grid(axis='y',alpha=.2)
    fig.suptitle('Representative-condition screening | unchanged network and AIDC\nOptimistic maximum discharge ignores SOC, recharge and duration constraints',fontsize=13)
    for ext in ('png','svg'): fig.savefig(out/f'condition_screening.{ext}',dpi=180)
    plt.close(fig)

    viable=[(folder,s) for folder,s in details if s['strategies']['joint']['feasible']]
    if not viable: return
    fig,axs=plt.subplots(2,len(viable),figsize=(7*len(viable),7.3),layout='constrained',squeeze=False)
    base=read(out/'bg_1.00_no_storage_ac.json')
    for j,(folder,s) in enumerate(viable):
        trace=pd.read_csv(folder/'joint_schedule_ac_5min.csv'); t=trace.time_h.to_numpy()
        limits=pd.read_csv(folder/'limits_5min.csv'); head=s['condition']['head_limit_mva']
        axs[0,j].plot(t,trace.no_storage_pcc_mw,color='#a8b4bd',lw=1.5,label='No storage')
        axs[0,j].plot(t,limits.pcc_upper_mw,color=red,lw=1.3,ls='--',label='Grid-derived PCC cap')
        axs[0,j].plot(t,trace.pcc_mw,color=teal,lw=1.,label='Joint ESS-TES schedule')
        axs[0,j].set(ylabel='PCC power (MW)',title=f'Upstream limit: {head:g} MVA')
        axs[0,j].legend(frameon=False,fontsize=8,ncols=1)
        axs[1,j].plot(t,[r['head_s_mva'] for r in base],color='#a8b4bd',lw=1.5,label='No storage')
        axs[1,j].plot(t,trace.head_s_mva,color=teal,lw=1.,label='After scheduling')
        axs[1,j].axhline(head,color=red,ls='--',label='Upstream limit')
        axs[1,j].set(ylabel='Upstream apparent power (MVA)',xlabel='Elapsed time (h)')
        axs[1,j].legend(frameon=False,fontsize=8)
        for a in axs[:,j]:
            a.grid(alpha=.18);a.set_xlim(0,120);a.set_xticks(np.arange(0,121,24))
    fig.suptitle('Storage scheduling and actual-P/Q AC validation\nAll 1,438 five-minute intervals; ESS Q = 0; identical storage specifications',fontsize=13)
    for ext in ('png','svg'): fig.savefig(out/f'joint_dispatch_comparison.{ext}',dpi=180)
    plt.close(fig)
    for folder,s in viable:
        trace=pd.read_csv(folder/'joint_schedule_ac_5min.csv'); t=trace.time_h.to_numpy()
        sol=read(folder/'dispatch_joint.json')['schedule']
        fig,axs=plt.subplots(3,1,figsize=(11,8.4),sharex=True,layout='constrained')
        axs[0].plot(t,trace.no_storage_pcc_mw,color='#a8b4bd',lw=1.5,label='No storage')
        axs[0].plot(t,trace.pcc_upper_mw,color=red,ls='--',lw=1.2,label='PCC cap')
        axs[0].plot(t,trace.pcc_mw,color=teal,lw=1,label='Joint ESS-TES')
        axs[0].set(ylabel='PCC power (MW)')
        axs[1].plot(t,trace.ess_discharge_mw-trace.ess_charge_mw,color=blue,label='ESS')
        axs[1].plot(t,trace.no_storage_pcc_mw-trace.thermal_pcc_mw,color=orange,label='TES at PCC')
        axs[1].axhline(0,color='#999',lw=.6)
        axs[1].set(ylabel='PCC reduction (MW)',title='Positive: reduce import | Negative: charge')
        edges=np.r_[t,t[-1]+1/12]
        axs[2].plot(edges,np.array(sol['ess_energy_mwh'])/4*100,color=blue,label='ESS SOC')
        axs[2].plot(edges,np.array(sol['tes_energy_mwh_th'])/10*100,color=orange,label='TES SOC')
        axs[2].axhline(50,color='#999',ls=':',label='Initial / final SOC')
        axs[2].set(ylabel='SOC (%)',xlabel='Elapsed time (h)',ylim=(0,105))
        for a in axs:
            a.grid(alpha=.18); a.set_xlim(0,120); a.set_xticks(np.arange(0,121,24)); a.legend(frameon=False,ncols=3,fontsize=9)
        fig.suptitle(f'ESS-TES operation | {s["condition"]["head_limit_mva"]:g} MVA supply-limit scenario\nESS 1 MW / 4 MWh | TES 3 MWth / 10 MWhth | Energy-minimizing offline schedule',fontsize=13)
        for ext in ('png','svg'): fig.savefig(folder/f'storage_operation.{ext}',dpi=180)
        plt.close(fig)


def main():
    cfg=read(ROOT/'configs/ieee33_representative_conditions_v1.json'); out=ROOT/cfg['outputs']
    screen=read(out/'screen_summary.json'); screencheck=read(out/'screen_verification.json')
    if not screen['passed'] or not screencheck['passed']: raise RuntimeError('Screen not verified')
    diagnostic=read(out/'device_specific_diagnostic.json')
    if not diagnostic['passed']: raise RuntimeError('Device-specific diagnostic not verified')
    details=[]
    for folder in sorted(out.glob('head_*_bg_*'),reverse=True):
        if not (folder/'summary.json').is_file(): raise RuntimeError(f'Unfinished detail case: {folder.name}')
        result=read(folder/'summary.json')
        if not result['passed']: raise RuntimeError('Unverified detail')
        details.append((folder,result))
    protected=read(out/'protected_files_before.json')
    if not all(sha(ROOT/p)==h for p,h in protected.items()): raise RuntimeError('Protected file changed')
    tests={}
    for env in ('grid','nlr'):
        tree=ET.parse(out/f'tests_{env}.xml')
        suites=list(tree.getroot().iter('testsuite'))
        tests[env]={key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ('tests','failures','errors','skipped')}
        if tests[env]['failures'] or tests[env]['errors']: raise RuntimeError('Tests failed')
    readback=[]
    for folder,s in details:
        limit=pd.read_csv(folder/'limits_5min.csv').pcc_upper_mw.to_numpy()
        for mode,r in s['strategies'].items():
            solution=read(folder/f'dispatch_{mode}.json')
            if not r['feasible']: continue
            f=pd.read_csv(folder/f'{mode}_schedule_ac_5min.csv')
            ac=read(folder/f'{mode}_actual_ac.json')
            good=(len(f)==len(ac)==len(limit)==1438 and all(a['feasible'] and a['converged'] and not a.get('failure') for a in ac))
            good &= np.allclose(f.pcc_mw,solution['schedule']['pcc_mw'],atol=1e-9,rtol=0)
            good &= bool(np.max(f.pcc_mw-limit)<1e-7)
            good &= abs(f.pcc_mw.sum()/12-solution['metrics']['pcc_energy_mwh'])<1e-8
            good &= np.allclose(f.head_s_mva,[a['head_s_mva'] for a in ac],atol=1e-9,rtol=0)
            readback.append(bool(good))
    if not all(readback): raise RuntimeError('Saved result readback failed')
    selection=dict(status='research_scenario_recommendation_not_reference_change',reference=dict(head_limit_mva=40.,background_multiplier=1.),
        supply_cases=[dict(**s['condition'],joint_status=s['strategies']['joint']['solver_status'],
            ess_only_status=s['strategies']['ess_only']['solver_status'],tes_only_status=s['strategies']['tes_only']['solver_status']) for _,s in details],
        lower_supply_limit_diagnostic=dict(head_limit_mva=29.,note='Even optimistic simultaneous maximum discharge leaves violations. No feasible dispatch claimed.'),
        background_diagnostic=dict(multiplier=1.10,note='Remote undervoltage remains even with optimistic maximum discharge. Not selected as a storage-solvable case.'),
        rationale='Retain full screen including failures. Detailed cases are below the observed 30.9575 MVA peak yet above the optimistic 29.3184 MVA peak; test duration and SOC with unchanged scheduling.')
    selection['device_specific_results']=diagnostic['cases']
    selection['suggested_roles']={'40 MVA':'Unchanged uncongested reference',
        '30 MVA':'Mild supply constraint; ESS-only feasible after removing TES-specific Q conservatism',
        '29.5 MVA':'Joint-flexibility test: joint feasible; ESS-only and TES-only rated discharge each insufficient',
        '29 MVA':'Beyond current instantaneous combined power capability in some intervals',
        'background 110%':'Remote undervoltage limitation, not a storage-solvable supply-cap case'}
    dump(out/'representative_selection.json',selection)
    dump(out/'overall_verification.json',dict(passed=True,screen=screencheck['passed'],
        all_details_passed=all(s['passed'] for _,s in details),saved_feasible_schedule_readback=all(readback),
        feasible_schedules_replayed=len(readback),device_specific_diagnostic_passed=diagnostic['passed'],
        additional_ess_only_ac_intervals=diagnostic['cases']['30.0']['grid']['intervals'],
        protected_count=len(protected),protected_unchanged=True,tests=tests))
    make_figures(out,cfg,screen,details)
    rows=''
    for name,r in screen['cases'].items():
        if name=='bg_1.00': continue
        a,b=r['no_storage'],r['optimistic_discharge']
        label=f'공급한도 {r["head_limit_mva"]:g} MVA' if name.startswith('head') else f'배경부하 +{(r["background_multiplier"]-1)*100:.0f}%'
        rows+=f'<tr><td>{label}</td><td>{a["violation_intervals"]}개 / {a["violation_h"]:.2f} h</td><td>{b["violation_intervals"]}개 / {b["violation_h"]:.2f} h</td><td>{a["min_voltage_pu"]:.6f}</td><td>{a["max_head_s_mva"]:.3f}</td></tr>'
    detailhtml=''
    for folder,s in details:
        body=''
        for label,r in s['strategies'].items():
            m=r['metrics'] or {}; g=r.get('grid',{})
            vals=[f'{m[k]:.4f}' if k in m else '—' for k in ('ess_discharge_energy_mwh','tes_discharge_energy_mwh_th','pcc_energy_increment_mwh')]
            body+=f'<tr><td>{label}</td><td>{r["solver_status"]}</td><td>{g.get("violation_intervals","—")}</td><td>{vals[0]}</td><td>{vals[1]}</td><td>{vals[2]}</td></tr>'
        cap=s['caps']; excess=s['no_storage_cap_excess']
        detailhtml+=f'<h3>{s["condition"]["head_limit_mva"]:g} MVA 상세 운전 검증</h3><p>PCC 상한 {cap["min_mw"]:.3f}–{cap["max_mw"]:.3f} MW. 보수적 PCC 상한 기준 미조정 초과 {excess["intervals"]}개 ({excess["duration_h"]:.2f} h), 최대 {excess["maximum_mw"]:.3f} MW, 초과 에너지 {excess["energy_mwh"]:.3f} MWh. 이는 실제 무저장 AC 위반 시간과 다른 지표입니다.</p><table><tr><th>운영방식</th><th>최적화 상태</th><th>실제 AC 위반 구간</th><th>ESS 방전 (MWh)</th><th>TES 방전 (MWhth)</th><th>추가 수전량 (MWh)</th></tr>{body}</table>'
        if s['strategies']['joint']['feasible']:
            g=s['strategies']['joint']['grid']; m=s['strategies']['joint']['metrics']
            detailhtml+=f'<p>공동운전 후 최소 전압 {g["min_voltage_pu"]:.6f} pu, 최대 선로 부하율 {g["max_line_loading_percent"]:.3f}%, 최대 상위 수전량 {g["max_head_s_mva"]:.6f} MVA. ESS/TES 최종 에너지 {m["ess_terminal_energy_mwh"]:.4f} MWh / {m["tes_terminal_energy_mwh_th"]:.4f} MWhth로 초기 50% SOC 복원.</p><img src="{folder.name}/storage_operation.png">'
    refs=''.join(f'<li><a href="{html.escape(r["url"])}">{html.escape(r["title"])}</a> — {html.escape(r["journal"])}. {html.escape(r["used"])}</li>' for r in cfg['references'])
    diagnostic_rows=''
    for head,r in diagnostic['cases'].items():
        diagnostic_rows+=f'<tr><td>{float(head):g} MVA</td><td>{r["solver_status"]}</td><td>{r.get("grid",{}).get("violation_intervals","—")}</td><td>{r["ess_only_optimistic"]["violation_intervals"]}</td><td>{r["tes_only_optimistic"]["violation_intervals"]}</td></tr>'
    diagnostic_html=f'''<h2>4. 중요: 공통 보수적 상한과 실제 단독 운전 가능성 구분</h2><p>위 표의 단독운전 불가능은 <b>TES 충전까지 포함한 공통 Q 상한</b>을 적용했을 때의 결과입니다. TES가 없는 ESS 단독에서는 시설 Q가 원래 수요에 고정되므로, 실제 Q로 제한 구간의 상한을 다시 계산했습니다.</p><table><tr><th>조건</th><th>ESS 전용 Q로 재계산한 운전</th><th>실제 운전 AC 위반</th><th>ESS 최대 방전 가정 후 위반</th><th>TES 최대 방냉 가정 후 위반</th></tr>{diagnostic_rows}</table><p><b>30 MVA는 ESS 단독으로 해결 가능합니다.</b> 공동 상한을 사용할 때 생겼던 약 0.019 MW의 TES 기여를 물리적 필수량으로 해석하면 안 됩니다. <b>29.5 MVA는 ESS 또는 TES 단독 최대 출력으로도 위반이 남지만, 공동운전은 모든 구간을 통과했습니다.</b> 따라서 후자가 공동운전 검증용 대표 조건으로 더 적절합니다.</p><p>권장 구분: 40 MVA 기존 기준 유지 / 30 MVA 경미한 공급제약 / 29.5 MVA 공동운전 검증 / 29 MVA 대응 한계 / 배경부하 +10% 원거리 저전압 한계. 이는 실험 역할 제안이지 기준 계통을 변경한 결정이 아닙니다.</p>'''
    content=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>대표 계통 조건 검토</title><style>body{{font-family:"Malgun Gothic",sans-serif;max-width:1180px;margin:36px auto;padding:0 24px;color:#213344;line-height:1.65}}h1,h2{{color:#124e63}}table{{border-collapse:collapse;width:100%;margin:20px 0}}th,td{{padding:9px;border-bottom:1px solid #ccd6df;text-align:left}}th{{background:#eaf2f5}}img{{width:100%;margin:20px 0}}.note{{padding:18px;background:#eef7f6;border-left:4px solid #007e87}}code{{background:#f1f3f5;padding:2px 5px}}</style>
    <h1>Modified IEEE 33-bus 대표 운전 조건 검토</h1><p>원래 기준 계통 유지 · 1,438개 5분 구간 · ESS Q=0 · ESS–TES 사양 고정</p>
    <div class="note">현재 40 MVA 기준을 변경하지 않았습니다. 이 보고서는 별도의 민감도 실험이며, 변경한 MVA 값은 실제 변압기 정격으로 확인한 값이 아닙니다. 30 MVA는 AIDC에 직접 부여한 30 MW 상한이 아니라, 배경부하·AIDC·손실을 포함한 계통 전체 상위 수전 피상전력 한도입니다.</div>
    <h2>1. 조건 선정 근거</h2><p>무저장 계통 전체 최대 수전량 30.9575 MVA를 중심으로, 위쪽 31/32 MVA와 아래쪽 30/29.5/29/28 MVA를 비교했습니다. 성공한 조건만 남기지 않고 모든 탐색 결과를 기록했습니다. 배경부하는 원래 최대 3.715 MW 패턴을 유지한 채 P와 Q를 함께 5/10/20% 증가시켰습니다. 각 조건에서는 한 가지 요인만 변경했습니다.</p>
    <p>기존 문헌은 명시한 계통 제약 아래에서 유연성 유무를 비교하거나 배경부하·접속 위치의 민감도를 평가합니다. 이는 실험 설계의 근거이며, 본 연구의 30/29.5 MVA나 증가율 자체를 문헌에서 가져온 것은 아닙니다.</p>
    <h2>2. 1차 AC 검사</h2><table><tr><th>조건</th><th>무저장 위반</th><th>최대 방전 가정 후 위반</th><th>무저장 최소 전압 (pu)</th><th>무저장 최대 상위 수전량 (MVA)</th></tr>{rows}</table>
    <p>최대 방전 가정은 ESS 1 MW와 TES 3 MWth를 매 구간 사용할 수 있다고 가정한 낙관적 검사입니다. SOC·에너지·재충전·종료 상태를 무시하므로 실행 가능한 운전계획이 아닙니다. 실제 방전 능력의 PCC 환산 효과는 냉각 보조전력과 손실을 포함하며, MW와 MWth를 직접 더하지 않습니다.</p><img src="condition_screening.png">
    <h2>3. 30 / 29.5 MVA 상세 검증</h2><p>각 시점의 시설 무효전력 상한으로 보수적 PCC 수전 상한을 재계산하고, 기존 MILP에 그대로 전달했습니다. ESS 단독·TES 단독·공동운전을 비교했습니다. 사용하지 않는 장치는 기존 스케줄러 정의대로 부재 처리되며, 동일 투자비 비교가 아닙니다. 모든 실행 가능한 해는 실제 P·Q로 1,438개 구간의 비선형 AC 조류계산을 다시 수행했습니다.</p>{detailhtml}
    {diagnostic_html}<h2>5. 해석과 적용 범위</h2><ul><li>공급한도 감소는 AIDC의 유효전력 조정으로 대응할 수 있는 총 수전량 제약을 만듭니다.</li><li>배경부하 증가에서는 원거리 모선의 저전압이 주된 문제입니다. 2번 모선에서 ESS–TES를 최대로 방전해도 효과가 작으므로, 동일한 저장장치로 모든 계통 제약을 해결할 수 있다고 해석하면 안 됩니다.</li><li>배경부하 +5%는 전압 경계에 매우 가까운 민감한 조건입니다. +10% 이상과 함께 보고 판단해야 합니다.</li><li>추가 수전량은 저장 손실 등을 포함합니다. 이번 목적함수는 에너지 최소화이므로 비용 절감 또는 DFL 성능 향상을 검증한 결과가 아닙니다.</li><li>P/Q 유한 격자 검사는 연속 영역 전체의 수학적 보장이 아닙니다. 보수적 상한 아래 최적화가 불가능하더라도 완전한 AC 연계 문제의 불가능성을 자동으로 뜻하지 않습니다.</li><li>5일 표본과 완전예측 조건의 결과입니다. 연중 보장, 예측오차, 실시간 제어, 설비 선정·보강 최적화는 포함하지 않았습니다.</li></ul>
    <h2>6. 검증 및 코드 위치</h2><p>기존 {len(protected)}개 보호 파일의 SHA-256 불변 확인. 다른 조류해법(NR)으로 1차 검사 {len(screencheck["crosschecks"])}개 지점 교차 검증. 상세 운전은 상태·전력·에너지수지와 최종 SOC를 검증했습니다. 계통 환경 {tests["grid"]["tests"]}개, 기존 NLR 환경 {tests["nlr"]["tests"]}개 시험 통과(환경 간 중복 포함).</p><ul><li><code>configs/ieee33_representative_conditions_v1.json</code>: 실험 조건과 선정 근거</li><li><code>experiments/ieee33_representative_conditions_v1/study.py</code>: 조건별 무저장/최대 방전 검사</li><li><code>detail.py</code>: PCC 상한 계산, 운전 최적화 연결, 실제 AC 검증</li><li><code>dispatch.py</code>: 기존 NLR 환경에서 기존 스케줄러 실행</li><li><code>ess_only_diagnostic.py</code>: TES 없는 ESS 단독의 실제 Q 조건 재검증</li><li><code>verify_screen.py</code>, <code>report.py</code>: 결과 재검증 및 시각화</li></ul>
    <h2>참고 문헌</h2><ol>{refs}</ol></html>'''
    (out/'report_ko.html').write_text(content,encoding='utf-8')
    dump(out/'report_manifest.json',dict(protected_unchanged=True,
        final_code_hashes={str(p.relative_to(ROOT)):sha(p) for p in [*Path(__file__).parent.glob('*.py'),ROOT/'configs/ieee33_representative_conditions_v1.json']},
        source_files={p.relative_to(out).as_posix():sha(p) for p in [out/'screen_summary.json',out/'screen_verification.json',out/'device_specific_diagnostic.json',*[folder/'summary.json' for folder,_ in details]]},
        report_files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.suffix in ('.png','.svg','.html')}))
    print(out/'report_ko.html')


if __name__=='__main__': main()
