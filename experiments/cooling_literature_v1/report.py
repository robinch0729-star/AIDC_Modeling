"""Create figures and a Korean interpretation from completed revision outputs."""
from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from aidc.common.paths import PROJECT_ROOT as ROOT
from aidc.common.io import read, dump, sha

OUT=ROOT/'outputs/cooling_literature_v1'
BLUE='#2768A5'
TEAL='#008787'
GRAY='#8D9AA4'
ORANGE='#E48727'


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#9AAAB5','axes.labelcolor':'#243B48',
        'xtick.color':'#617583','ytick.color':'#617583',
        'grid.color':'#E1E8ED','grid.linewidth':.7,'savefig.facecolor':'white'})


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=220,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight')
    plt.close(fig)


def figures(summary,tud,old,new,ambient):
    style()
    fig,axs=plt.subplots(2,1,figsize=(12.8,8.5),gridspec_kw={'height_ratios':[1.25,1]})
    fig.subplots_adjust(hspace=.48,top=.86,bottom=.10,left=.08,right=.98)
    fig.suptitle('Cooling-model revision: unchanged IT input',x=.08,y=.98,ha='left',
        color='#163F50',fontsize=20,fontweight='bold')
    fig.text(.08,.922,'Literature-based fan and hydraulic pump equations; 1,438 five-minute intervals',color='#617583')
    ax=axs[0]
    ax.plot(new.time_h,new.it_mw,color=TEAL,lw=1.1,label='IT input (unchanged)')
    ax.plot(old.time_h,old.pcc_mw,color=GRAY,lw=1.35,label='Previous PCC demand')
    ax.plot(new.time_h,new.pcc_mw,color=BLUE,lw=1.5,label='Revised PCC demand')
    ax.set(title='(a) No-storage facility power',ylabel='Electrical power (MW)',xlabel='Elapsed time (h)',xlim=(0,120),ylim=(15.3,30.7))
    ax.set_xticks(np.arange(0,121,24));ax.grid(axis='y');ax.legend(loc='upper left',ncol=3,frameon=False,fontsize=10)
    fields=['fan_mw','water_pump_mw','condenser_pump_mw','chiller_mw','tower_fan_mw']
    labels=['CRAH fan','Chilled-water\npump','Condenser-water\npump','Chiller','Cooling-tower\nproxy']
    x=np.arange(len(fields));a=[summary['old']['mean_components_mw'][k] for k in fields]
    b=[summary['new']['mean_components_mw'][k] for k in fields]
    ax=axs[1]
    one=ax.bar(x-.18,a,.36,color=GRAY,label='Previous')
    two=ax.bar(x+.18,b,.36,color=BLUE,label='Revised')
    for bars in (one,two): ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks(x,labels);ax.set(ylabel='Mean electrical power (MW)',title='(b) Cooling components',ylim=(0,4.55))
    ax.grid(axis='y');ax.set_axisbelow(True);ax.legend(frameon=False,loc='upper left')
    fig.text(.08,.015,'Engineering scenario, not site calibration. Tower coefficient, COP, thermal boundary and equipment ratings retain stated assumptions.',fontsize=9,color='#617583')
    save(fig,'cooling_revision_comparison')

    fig,axs=plt.subplots(2,1,figsize=(12.8,7.6))
    fig.subplots_adjust(hspace=.55,top=.86,bottom=.13,left=.08,right=.98)
    fig.suptitle('TUD data: indirect use, no empirical fitting',x=.08,y=.98,ha='left',color='#163F50',fontsize=20,fontweight='bold')
    fig.text(.08,.925,'Different facilities and pump boundaries: comparisons are not prediction errors.',color='#617583')
    ratios=tud['pump_scale_comparison_pct'];vals=[ratios['tud_8_pumps'],ratios['old_aidc'],ratios['literature_aidc']]
    ax=axs[0];bars=ax.barh(np.arange(3),vals,color=[TEAL,GRAY,BLUE],height=.55)
    ax.set_yticks(np.arange(3),['TUD: 8 measured\nIT-loop pump channels','Previous AIDC\nchilled-water pump','Revised AIDC\nchilled-water pump'])
    ax.invert_yaxis();ax.bar_label(bars,fmt='%.3f%%',padding=5)
    ax.set(xlabel='Mean pump power / mean IT power (%)',xlim=(0,2.05),title='(a) Relative pump consumption — not equivalent measurement boundaries')
    ax.grid(axis='x');ax.set_axisbelow(True)
    ax=axs[1]
    ax.plot(new.time_h,new.pcc_mw,color=BLUE,lw=1.2,label='Revised model: fixed 30°C ambient')
    ax.plot(ambient.time_h,ambient.pcc_mw,color=ORANGE,lw=1.1,label='Revised model: TUD ambient scenario')
    ax.set(title='(b) First 120 hourly TUD labels applied by elapsed time',xlabel='Elapsed time (h)',ylabel='PCC power (MW)',xlim=(0,120),ylim=(21.3,30.6))
    ax.set_xticks(np.arange(0,121,24));ax.grid(axis='y');ax.legend(frameon=False,ncol=2,fontsize=10)
    fig.text(.08,.02,'TUD 1–5 March 2025 ambient held hourly; not synchronous with Azure workload and not 5-minute measurements.\nWeather affects the room-envelope term only; constant COP and the tower proxy remain unchanged.',fontsize=9,color='#617583')
    save(fig,'tud_indirect_use')


def table(rows,columns):
    return pd.DataFrame(rows,columns=columns).to_html(index=False,border=0,escape=True)


def main():
    s=read(OUT/'baseline_summary.json');t=read(OUT/'tud_indirect_summary.json')
    cfg=read(ROOT/'configs/pcc_cooling_literature_v1.json')
    old=pd.read_csv(OUT/'legacy_5min.csv');new=pd.read_csv(OUT/'baseline_5min.csv');a=pd.read_csv(OUT/'tud_ambient_5min.csv')
    figures(s,t,old,new,a)
    rows=[['평균 IT 전력 (MW)',f"{s['old']['it_mean_mw']:.4f}",f"{s['new']['it_mean_mw']:.4f}"],
        ['평균 냉각전력 (MW)',f"{s['old']['cooling_energy_mwh']/s['duration_h']:.4f}",f"{s['new']['cooling_energy_mwh']/s['duration_h']:.4f}"],
        ['평균 PCC 전력 (MW)',f"{s['old']['pcc_mean_mw']:.4f}",f"{s['new']['pcc_mean_mw']:.4f}"],
        ['5분 평균 PCC 최대값 (MW)',f"{s['old']['pcc_5min_peak_mw']:.4f}",f"{s['new']['pcc_5min_peak_mw']:.4f}"],
        ['에너지 비율 PUE',f"{s['old']['pue_energy_ratio']:.4f}",f"{s['new']['pue_energy_ratio']:.4f}"],
        ['10초 냉동부하 최대값 (MWth)',f"{s['old']['chiller_peak_10s_mw_th']:.4f}",f"{s['new']['chiller_peak_10s_mw_th']:.4f}"]]
    pd.DataFrame(rows,columns=['metric','previous','revised']).to_csv(OUT/'comparison_table.csv',index=False,encoding='utf-8-sig')
    equations=[
        ['CRAH 팬','0.15 + 0.55 (Qcoil / 25)³','V̇ = Qcoil /(ρair cp,air ΔTair); Pfan = Pref (V̇ / V̇ref)³','[14] Eq.20의 유량비 세제곱 관계를 단위 일관되게 적용. 기준 전력은 [46]의 1500 cfm/kW에서 산출.'],
        ['냉수펌프','0.05 + 0.10 (Qcoil / 25)³','ṁ = Qcoil /(cp,w ΔTw); Ppump = ṁ gH /(ηhyd ηmotor)','[4] Eq.8, [48] PDF 30쪽, [50]. 일정 ΔT·양정·효율은 연구 운전조건.'],
        ['응축수펌프','0.005 (Qch + Pch)','같은 유량–양정식, Q = Qch + Pch','[46] PDF 87쪽의 별도 응축수펌프 양정·효율 채택.'],
        ['냉동기','Pch = Qch / 5','Pch = Qch / COP, COP = 5 유지','[14] Eq.22 / [13] 사례값. 온도·부분부하 성능맵은 미구현.'],
        ['냉각탑 팬','0.015 Qreject','동일 식 유지','문헌으로 완전 검증된 교체식이 아님. 남아 있는 연구용 대리식.'],
        ['TES 전용 펌프','0.01 (Qcharge + Qdischarge)','동일 식 유지','에너지 운전모델의 부대전력 가정. 상세 수력 설계 아님.']]
    parameters=[['팬 기준 냉각열량','25 MWth','기존 시설의 설계 기준점 가정. 실제 팬 최대 정격을 검증한 값 아님.'],
        ['공기 온도차','11.111 K (=20°F 차이)','[46] PDF85쪽의 시나리오 범위에서 선택'],
        ['팬 소비전력/풍량','1500 cfm/kW','[46] PDF86쪽, 역사적 DC Pro 기준모델'],
        ['파생 팬 기준전력','2.635423 MW','위 열수지·SFP로 계산. 기존 결과를 맞추기 위한 적합 없음.'],
        ['냉수 온도차 / 기준 공급온도','5.556 K / 7.222°C','[46] PDF87쪽. 실제 출구온도 검증 아님.'],
        ['냉수펌프 양정 / 효율','22.86 m / 0.68 × 0.941','[46] PDF87쪽'],
        ['응축수펌프 양정 / 효율','19.812 m / 0.65 × 0.90','[46] PDF87쪽. 원문에도 효율 가정·양정 계산값임을 명시.'],
        ['냉동기 / ESS / TES 용량','26 MWth / 1 MW·4 MWh / 3 MWth·10 MWhth','기존 연구 후보 유지. 이번에 최적 용량을 새로 결정한 것이 아님.'],
        ['펌프 전력의 물 측 열유입','100%','기존 등가 열수지 가정 유지. 실측값 아님.'],
        ['실내 열모델·UPS·변압기','기존 설정 유지','C, UA, 온도 제한, 효율, 최소유량·장치 단수제어 생략 등은 잔여 가정.']]
    gridfile=OUT/'grid/summary.json'
    grid_html='<p>계통 재검증 결과 집계 대기. 아래 시설 결과만 완료됨.</p>'
    grid_rows=[]
    if gridfile.exists():
        gs=read(gridfile)
        for case in gs['cases']:
            row=[f"{case['head_limit_mva']:g}",f"{case['no_storage']['violation_h']:.3f}"]
            for strategy in ('ess_only','joint'):
                entry=case['strategies'][strategy]
                if entry['feasible']:
                    label=f"가능 ({entry['status']}, AC 위반 {entry['grid']['violation_h']:.3f} h)"
                else:
                    label=f"불가 ({entry['status']})"
                row.append(label)
            grid_rows.append(row)
        grid_html=table(grid_rows,['상위 공급한도 (MVA)','저장장치 미사용 위반 (h)','ESS 단독','ESS–TES 공동'])
        pd.DataFrame(grid_rows,columns=['head_mva','no_storage_violation_h','ess_only','joint']).to_csv(OUT/'grid_comparison_table.csv',index=False,encoding='utf-8-sig')
        grid_html+='<p>가능 판정은 SOC·종료상태·충방전·냉동기 제약 감사와 실제 P·Q를 사용한 1,438구간 AC 조류계산 통과 기준이다. 불가능 판정은 출력 최대 감축 가정에서도 위반이 남는지와 MILP 상태를 함께 보았다. 정격출력 검사는 SOC·충전·지속시간을 무시하므로 그 자체로 운전 가능성을 증명하지 않는다.</p>'
    manifest=read(ROOT.parent/'outputs/cooling_reference_additions_20261104/reference_manifest.json')
    # Display the saved provenance manifest without guessing its internal schema.
    refs='<p><a href="'+(ROOT.parent/'outputs/cooling_reference_additions_20261104/reference_manifest.json').as_uri()+'">원문 URL·파일·SHA256·페이지수 목록</a></p>'
    refs+='<ul><li>[46] DC Pro v3.0 Calculation Reference Manual (2014): 팬·펌프 설계 입력값.</li><li>[47] Best Practices Guide for Energy-Efficient Data Center Design (2024): 운전 개선 및 적용 한계.</li><li>[48] Trane, Chilled-Water Systems (2021): 냉수 열수지·유량·온도차. 로컬 참고용.</li><li>[49] CoolTools Chilled Water Plant Design Guide (2009): 저온도차 문제와 부분부하 운전의 한계.</li><li>[50] EnergyPlus 25.2 Group Pumps: 양정·효율·펌프 모델 정의 (HTML, Big Ladder 미러).</li><li>[51] EnergyPlus 25.2 Air System Fans: 팬 전력·열유입 경계 (HTML, Big Ladder 미러).</li></ul>'
    report=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>문헌 기반 냉각모델 개정 결과</title>
<style>body{{font:16px/1.75 "Malgun Gothic",Arial,sans-serif;background:#f2f5f7;color:#203641;margin:0}}main{{max-width:1160px;margin:28px auto;padding:32px 44px;background:white}}h1,h2{{color:#163F50}}h2{{margin-top:38px;border-bottom:1px solid #ccd9df}}table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.65}}th,td{{padding:10px;border-bottom:1px solid #d9e2e7;text-align:left;vertical-align:top}}th{{background:#edf3f6}}img{{max-width:100%}}.note{{padding:14px 18px;background:#eef6f6;border-left:4px solid #008787}}.warning{{padding:14px 18px;background:#fff4e8;border-left:4px solid #e48727}}code{{font-family:Consolas,monospace}}a{{color:#2768A5}}@media print{{main{{margin:0;padding:12px}}}}</style><main>
<h1>문헌 기반 냉각모델 개정 및 재검증</h1><p>2026-11-04 · cooling_literature_v1 · NLR–Azure IT 입력 유지</p>
<div class="note">기존 수치를 재현하도록 계수를 맞추지 않았다. 팬과 두 물 순환펌프의 근거를 명확히 하고, 새 냉각전력과 PCC 전력을 다시 계산했다. 과거 결과는 비교·재현용으로 보존했다.</div>
<h2>1. 무엇이 바뀌었나</h2>{table(equations,['설비','기존식 (MW 단위)','새 식','출처·해석'])}
<p>팬의 전력은 다시 서버실 열부하에 포함하고, 냉수펌프·TES 펌프 전력은 냉동기 열부하에, 응축수펌프 전력은 냉각탑 방출열에 포함한다. 열전력(MWth)을 PCC 전력(MW)에서 직접 빼지 않는다. 전력식의 SI 계산은 W로 수행 후 MW로 변환한다.</p>
<h2>2. 입력조건은 어떻게 정했나</h2>{table(parameters,['항목','채택값','근거·상태'])}
<p class="warning">문헌에 출처가 있다는 것과 해당 AIDC에서 실제로 측정·검증됐다는 것은 다르다. [46]은 2014년 기준모델이며 최신 AIDC의 보편적 사양이 아니다. 따라서 새 모델은 <strong>출처를 추적할 수 있는 공학적 기준 시나리오</strong>이지, 실측 예측 정확도가 더 높다고 입증된 모델은 아니다. 냉각탑 팬·TES 펌프·실내 열용량 등 잔여 가정도 남아 있다.</p>
<h2>3. 같은 IT 입력으로 다시 계산한 결과</h2>{table(rows,['지표','기존','개정'])}
<img src="cooling_revision_comparison.png" alt="기존 및 개정 냉각전력과 PCC 전력 비교">
<p>PCC 최대값은 {s['delta']['pcc_peak_mw']:.3f} MW ({s['delta']['pcc_peak_pct']:.2f}%) 증가했다. 주원인은 CRAH 팬 기준 전력 및 물 순환펌프 입력조건의 변경이다. 팬이 소비한 전력도 열이 되어 냉동기 부하에 반영되므로 팬 자체 소비 증가보다 영향이 커진다.</p>
<p>냉동부하 최대값은 {s['new']['chiller_peak_10s_mw_th']:.3f} MWth로 기존 26 MWth 용량 이내다. 열수지·전력수지·설정 실내온도 제한을 통과했지만, 이는 모델 내부 일관성 검사이다. 냉수 출구온도·실제 장치 제어·국소 과열을 실측 검증한 것은 아니다.</p>
<h2>4. TUD는 실제로 어디에 활용했나</h2>
<ol><li><strong>실측 펌프 소비수준 참고 비교:</strong> 4개 IT 채널과 IT 냉각회로 펌프 8채널을 중복 없이 합산했다. 평균 펌프/평균 IT는 {t['source']['ratio_of_sample_means_pct']:.3f}%이다. 개정 AIDC의 냉수펌프는 {s['new']['pump_to_it_ratio_of_means_pct']:.3f}%로 더 높다. 설비 규모·약 35°C의 TUD 회로·냉수 회로·압력손실이 다르므로 이 차이를 예측 오차로 계산하거나 TUD 값에 계수를 강제 보정하지 않았다.</li>
<li><strong>실측 외기 입력 보조 시나리오:</strong> TUD 2025년 3월 1–5일의 첫 120개 시간별 외기값을 먼저 선택하고, 각 값을 한 시간 유지해 같은 IT 입력에 적용했다. 평균 PCC는 {t['facility']['pcc_mean_mw']:.3f} MW, 최대값은 {t['facility']['pcc_5min_peak_mw']:.3f} MW였다. 기준 30°C 대비 평균 변화는 {t['delta_from_fixed30c']['pcc_mean_mw']:.3f} MW이다.</li></ol>
<img src="tud_indirect_use.png" alt="TUD 펌프 비교 및 외기 입력 시나리오">
<p class="warning">TUD와 Azure는 서로 다른 날짜·시설이다. 이 조합은 합성 시나리오이며 5분 실측자료가 아니다. 외기는 현재 실내 외피의 UA 항에만 작용한다. COP와 냉각탑 성능의 기상 의존성을 검증한 것이 아니며, TUD에서 새 회귀식이나 유량·양정·효율을 추정하지 않았다. TUD 외기 시나리오의 계통 검증은 이번 범위에 포함하지 않았다.</p>
<h2>5. 저장장치·계통 재검증</h2>{grid_html}
<p>12.66 kV Modified IEEE 33-bus, 2번 모선, 배경부하 최대 3.715 MW와 기존 보강조건 유지. ESS는 1 MW / 4 MWh, TES는 3 MWth / 10 MWhth, 각 충·방전효율 0.9를 유지했다. 비-ESS 시설 역률 0.98, ESS 무효전력 0이며 ESS 단독과 공동운전 상한은 각각의 Q 조건에 맞게 계산했다. 32.5 MVA는 증가한 부하의 중간 공급조건을 살펴보는 추가 비교이며, 결과를 맞추려고 모델을 재보정한 것이 아니다.</p>
<h2>6. 파일과 재현</h2><p>새 설정: <code>configs/pcc_cooling_literature_v1.json</code><br>수식 모듈: <code>src/aidc/facility/cooling_literature.py</code><br>실험: <code>experiments/cooling_literature_v1/</code><br>결과: <code>outputs/cooling_literature_v1/</code></p>
<p>순서: bundled Python으로 extract_tud.py → NLR 환경으로 run.py → grid 환경으로 grid_revalidate.py --heads 40 32.5 30 29.5 → NLR 환경으로 report.py. 원본 데이터·기존 설정과 결과를 변경하지 않고 SHA256로 확인했다. 이전 혼합탱크의 3,000 m³ 기하 모델은 이번 에너지 TES와 연결해 검증한 것이 아니며, 설정의 해당 필드는 호환용 비활성 항목이다.</p>
<h2>7. 추가 참고자료</h2>{refs}
<p>현재 남은 확인사항은 냉각탑 팬의 장치·기상 기반 성능식, 팬·펌프 최소유량과 운전방식, 실제 설계 양정, 온도에 따른 COP 및 냉각·TES 전달온도 조건이다. 다음 경제성·DFL 실험에는 이번 개정 baseline과 새 계통 결과를 사용하고, 기존 가능/불가능 경계값을 그대로 인용하지 않아야 한다.</p>
</main></html>'''
    (OUT/'report_ko.html').write_text(report,encoding='utf-8')
    dump(OUT/'report_manifest.json',{'sources':{str(p):sha(p) for p in [Path(__file__),OUT/'baseline_summary.json',OUT/'tud_indirect_summary.json']},
        'grid_included':gridfile.exists(),'outputs':[p.name for p in OUT.glob('*.png')]})
    print(OUT/'report_ko.html')


if __name__=='__main__':main()
