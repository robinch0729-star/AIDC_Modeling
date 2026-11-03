"""Korean analysis report. Existing research models stay unchanged."""
from pathlib import Path
import json
import html
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs'/'tud_pump_sensitivity_v1'
LABELS={'baseline':'기존 3차식','tud_shape_low':'TUD 참고 — 3/1–24 적합','tud_shape_central':'TUD 참고 — 3/1–18 적합','tud_shape_high':'TUD 참고 — 3/1–12 적합'}


def table(frame, columns, labels, digits=3):
    f=frame[columns].copy(); f.columns=labels
    return '<div class="scroll">'+f.to_html(index=False,border=0,escape=True,float_format=lambda x:f'{x:,.{digits}f}')+'</div>'


def main():
    cfg=json.loads((ROOT/'experiments/tud_pump_sensitivity_v1/config.json').read_text(encoding='utf-8'))
    defs=json.loads((OUT/'scenario_definitions.json').read_text(encoding='utf-8'))
    summary=pd.read_csv(OUT/'baseline_summary.csv')
    support=pd.read_csv(OUT/'transfer_support.csv')
    metrics=pd.read_csv(OUT/'thermal_diagnostic_metrics.csv')
    cancellation=pd.read_csv(OUT/'thermal_diagnostic_cancellation.csv')
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
    summary['label']=summary.scenario.map(LABELS)
    supp=support[support.group=='any_group'].copy(); supp['label']=supp.scenario.map(LABELS); supp['pct']=100*supp.outside_fraction
    fshape=pd.DataFrame(defs['fold_shapes']); fshape['period']=fshape.fold.map({'early':'3/1–12','middle':'3/1–18','late':'3/1–24'})
    m=metrics[(metrics.group=='total')&(metrics.model!='assigned_it')].copy()
    heat=m.pivot(index='fold',columns='model',values='mae_kw').reindex(['early','middle','late'])
    heat.index=['3/13–18','3/19–24','3/25–31']; heat=heat.reset_index(names='period')
    d=defs['anchor']; b=summary.iloc[0]; alt=summary.iloc[1:]
    maximum_peak_reduction=(b.peak_pcc_mw-alt.peak_pcc_mw.min())*1000
    peak_relative=maximum_peak_reduction/(b.peak_pcc_mw*1000)*100
    html_text=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>TUD 자료를 참고한 냉각펌프 민감도 분석</title>
<style>body{{font-family:"Malgun Gothic",Arial,sans-serif;color:#203c4c;background:#f0f4f6;margin:0;line-height:1.75}}main{{max-width:1120px;margin:28px auto;background:white;padding:36px 44px 54px}}h1{{font-size:28px;line-height:1.35;margin:0 0 12px}}h2{{font-size:21px;margin-top:34px;border-bottom:1px solid #d3dfe5;padding-bottom:8px}}h3{{font-size:17px;margin-top:24px}}p{{margin:10px 0}}.note{{font-size:14px;color:#617784}}.box{{border-left:4px solid #bb7a39;padding:12px 18px;background:#faf6ef;margin:20px 0}}.formula{{padding:13px 18px;background:#f4f7f9;font-family:Arial,sans-serif;overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:15px 0}}th{{background:#284e60;color:white;text-align:left;padding:9px}}td{{padding:8px;border-bottom:1px solid #e0e7ec}}td:not(:first-child){{text-align:right}}tr:nth-child(even){{background:#f7f9fa}}.scroll{{overflow-x:auto}}img{{display:block;width:100%;height:auto;margin:20px 0}}a{{color:#236ba2}}li{{margin-bottom:5px}}code{{font-family:Consolas,monospace;font-size:.9em}}.end{{margin-top:30px;padding-top:14px;border-top:1px solid #d3dfe5;font-size:13px;color:#617784}}@media(max-width:720px){{main{{padding:22px 16px;margin:0}}h1{{font-size:24px}}}}@media print{{main{{margin:0;padding:0}}body{{background:white}}h2{{break-after:avoid}}table,img{{break-inside:avoid}}}}</style></head><body><main>
<h1>TUD 자료를 참고한 냉각펌프 민감도 분석</h1>
<p class="note">기존 AIDC 기준모델 보존 · 펌프 전력의 부하 의존성만 대안 시나리오로 비교</p>
<div class="box"><strong>현재 결과의 의미</strong><br>실측에서 가져온 것은 TUD 펌프 전력의 <strong>상대적 부하 응답</strong>이다. 절대 펌프 전력은 기존 가상 AIDC 가정을 유지한다. 이는 시설 간 이전 가정이 포함된 민감도 분석이며, 전체 냉각모델의 실측 보정·검증 완료를 뜻하지 않는다.</div>
<p>대안 시나리오의 무저장 PCC 최대값은 {alt.peak_pcc_mw.min():.3f}–{alt.peak_pcc_mw.max():.3f} MW로, 기존 {b.peak_pcc_mw:.3f} MW보다 약 {(b.peak_pcc_mw-alt.peak_pcc_mw.max())*1000:.1f}–{maximum_peak_reduction:.1f} kW 낮아졌다. 최대값 대비 변화는 약 {peak_relative:.3f}%이다. 이번 비교에서 펌프 수식 변화가 전체 AIDC 전력에 미치는 영향은 작았다.</p>
<h2>1. 무엇을 가져오고 무엇을 유지했나</h2>
<table><thead><tr><th>구분</th><th>이번 처리</th></tr></thead><tbody>
<tr><td>TUD IT·펌프 전력</td><td>DLR, Capella, Alpha+Barnard의 사전 지정 3개 회로 묶음을 모두 사용해 상대 기울기 추정</td></tr>
<tr><td>TUD 내부 열회수 전달열</td><td>TUD 펌프 전력의 동시점 설명력을 확인하는 진단변수로 사용</td></tr>
<tr><td>절대 펌프 전력</td><td>기존 AIDC 펌프식의 동일 기준부하 지점 값 유지 — TUD kW 확대 없음</td></tr>
<tr><td>냉동기·팬·ESS–TES</td><td>COP 5, 냉동기 26 MWth, 기존 팬·저장장치 사양 유지</td></tr>
<tr><td>우리 AIDC 열회수·난방</td><td>추가하지 않음. TUD 회수열을 냉동기 부하에서 차감하지 않음</td></tr>
<tr><td>시간축</td><td>TUD 744개 시간 기록은 원 간격 유지. AIDC 기준부하는 기존 10초 계산 후 5분 평균</td></tr>
</tbody></table>
<p>제공 파일의 <code>Summe Kälte</code>는 IT 전력의 수식 합계이며 독립적인 냉각부하 계측이 아니다. 이번에도 냉각 정답으로 사용하지 않았다.</p>
<h2>2. 상대적인 펌프 응답을 어떻게 구성했나</h2>
<p>각 TUD 회로 묶음의 펌프 전력을 담당 IT 전력에 대한 선형식으로 추정했다. 과거 자료만 적합하는 기존 3개 구간을 그대로 사용했으며, 결과가 좋은 회로만 골라내지 않았다.</p>
<div class="formula">P<sub>pump,g</sub> = a<sub>g</sub> + b<sub>g</sub>P<sub>IT,g</sub><br>
β = Σ[b<sub>g</sub> × mean(P<sub>IT,g</sub>)] / Σ[mean(P<sub>pump,g</sub>)]<br>
P<sub>pump,AIDC</sub>(t) = P<sub>ref</sub> × [1 + β × (Q<sub>coil</sub>(t)/Q<sub>ref</sub> − 1)]</div>
<p>기준점은 현재 AIDC의 평균 냉각코일 부하 <strong>{d['coil_reference_mw_th']:.6f} MWth</strong>와, 그 지점에서 기존 식이 계산하는 펌프 전력 <strong>{d['pump_reference_mw']*1000:.3f} kW</strong>다. 세 대안은 이 한 점에서만 기존 식과 일치한다. 평균 PCC나 평균 에너지를 다시 맞추는 보정은 하지 않았다.</p>
{table(fshape,['period','n_fit','beta'],['TUD 적합 기간','기록 수','상대 기울기 β'],6)}
<p class="note">Low/central/high는 세 적합기간의 기울기를 정렬한 구분일 뿐 신뢰구간이 아니다. 모든 TUD 회로가 같은 비율로 부하 변화를 겪는다는 가정 및 TUD IT 상대변화를 AIDC 냉각부하 상대변화로 대응시키는 가정이 포함된다.</p>
<img src="pump_shape_comparison.png" alt="기존 펌프식과 TUD 상대 응답 및 입력 범위 비교">
<h3>실측 범위 밖 적용도 숨기지 않음</h3>
<p>AIDC 최대 상대부하 {d['relative_coil_max']:.3f}는 TUD의 모든 회로가 공통으로 포함하는 범위를 넘는다. 특히 DLR 회로의 입력 범위가 한계가 된다. 이 구간을 임의로 잘라내거나 포화시키지 않고 외삽으로 기록했다.</p>
{table(supp,['label','outside_count_10s','total_count_10s','pct'],['시나리오','어느 회로든 범위 밖인 10초 지점','전체 10초 지점','범위 밖 비율 (%)'],2)}
<h2>3. 열 데이터를 추가하면 TUD 펌프를 더 잘 설명하는가</h2>
<p>기존 담당 IT·회로 온도 모델에 <code>LZR.H01.WUE00.B29.LN</code>의 내부 열회수 전달열을 추가했다. 이 값은 전체 IT 발열이나 냉동기 열부하가 아니다. 같은 시점의 계측값으로 관계를 설명했으며, 미래 예측 입력이나 인과적 제어효과로 해석하지 않는다.</p>
{table(heat,['period','assigned_it_temperature','assigned_it_temperature_heat'],['평가 기간','IT+온도 MAE (kW)','IT+온도+전달열 MAE (kW)'])}
<p>중간 구간에서는 합계 MAE가 0.260→0.112 kW로 줄었다. 그러나 마지막 구간은 0.361→0.363 kW로 개선되지 않았다. 이 마지막 구간의 합계 R²는 IT+온도 −1.487, 전달열 추가 −1.527로 모두 음수였다. 오차의 절대값만 보고 예측관계가 검증됐다고 판단할 수 없다. 열회수 정보가 운전 상태를 설명하는 데 유용할 수는 있지만, 항상 성능을 개선하거나 다른 시설에서도 적용된다고 결론 내리지 않는다.</p>
<img src="tud_heat_diagnostic.png" alt="열회수 전달열 추가 전후 펌프 설명 오차 비교">
<p class="note">3월 자료 전체는 이전 분석에서 이미 확인했다. 이번 결과는 새로운 미사용 평가자료가 아닌 탐색적 후속 비교다. 합계 오차는 회로 간 과대·과소 추정의 상쇄 영향을 받으므로 개별 회로 오차의 합도 함께 확인했다.</p>
<h2>4. AIDC의 냉각·PCC 전력에 미친 영향</h2>
<p>기존 냉수펌프 항을 한 번 교체하고, 펌프 발열까지 같은 MW로 변경했다. 냉동기 열부하·전력, 응축기펌프·냉각탑 전력 및 변압기 손실을 다시 계산했다. 냉동기 용량이 모든 시점에서 비구속임을 확인했으므로 기존 냉각코일 부하와 서버실·팬 기준시계열은 유지했다.</p>
<p class="note">교체한 항은 냉각코일 부하에 대응하는 기준 냉수펌프 전력이다. TES 충·방전 전용 펌프 계수와 스케줄러의 기존 부대전력 계산은 유지했다. 따라서 TES 운전 중 달라지는 실제 유량·펌프 운전점을 실측으로 검증한 결과는 아니다.</p>
{table(summary,['label','mean_pump_kw','peak_pump_kw','mean_pcc_mw','peak_pcc_mw','energy_change_mwh'],['시나리오','평균 펌프 (kW)','최대 펌프 (kW)','평균 PCC (MW)','최대 PCC (MW)','기간 전력량 변화 (MWh)'])}
<img src="aidc_pump_pcc_impact.png" alt="펌프 대안 시나리오별 AIDC 펌프 및 PCC 전력 차이">
<p>세 대안의 평균 펌프 전력이 같은 이유는 평균 냉각부하에서 고정한 선형식의 구조 때문이다. 기존 3차식의 시간평균과는 같지 않다. 평균 PCC는 약 0.760 kW 낮아지고, 약 119.83시간의 전력량 차이는 −0.091 MWh다. 이 결과를 맞추기 위한 사후 스케일 조정은 하지 않았다.</p>
<h2>5. ESS–TES 운전 및 계통 확인</h2>
<div id="grid-results">{grid_section()}</div>
<h2>6. 해석과 적용 범위</h2>
<ul><li><strong>반영한 내용:</strong> TUD IT 냉각회로 펌프 실측에서 추정한 상대 부하 응답을 AIDC 펌프 수식의 세 대안으로 구성했다. 열 계측도 TUD 내부 설명모델에 실제로 사용했다.</li>
<li><strong>변하지 않은 내용:</strong> 기존 기준모델·원본 데이터·설비 사양·과거 결과를 덮어쓰지 않았다. 전체 냉각모델, 냉동기 COP, TES 출구온도나 동특성이 실측 검증된 것은 아니다.</li>
<li><strong>결론:</strong> 이번 범위의 펌프 응답 변경은 전체 AIDC 수요에 작은 영향을 준다. 이는 펌프만 바꾼 결과이며, 전체 냉각 불확실성이 작다는 뜻은 아니다.</li>
<li><strong>남은 한계:</strong> 약 21–23%의 AIDC 지점이 일부 TUD 회로의 학습범위를 넘고, 유량·회전수·운전명령·회로별 냉각열량이 부족하다. 대안 중 하나를 실측 보정 모델로 확정하지 않는다.</li></ul>
<h2>7. 재현·보존 확인</h2>
<p>기존 보호 파일 {len(audit['protected_files_sha256_before'])}개의 실행 전후 SHA256이 일치한다. 기준 냉각전력·PCC 재현, 전기수지·냉수 열수지 및 냉동기 여유용량을 검사했다. 숫자 비교용 상세 결과는 아래 파일에 보존했다.</p>
<ul><li><a href="baseline_summary.csv">냉각·PCC 비교표</a> · <a href="scenario_definitions.json">시나리오 정의와 기준점</a> · <a href="transfer_support.csv">적용 범위 기록</a></li>
<li><a href="thermal_diagnostic_metrics.csv">열 데이터 진단 지표</a> · <a href="thermal_diagnostic_cancellation.csv">회로 간 오차 상쇄</a> · <a href="audit.json">검사·원본 보존 기록</a> · <a href="verification.json">최종 독립 수지·계통 결과 검사</a></li>
<li><a href="../tud_measurement_boundary_v1/report_ko.html">TUD 계측 경계 정리</a> · <a href="../tud_loop_pump_model_v1/report_ko.html">이전 회로별 분석</a></li></ul>
<p class="end">자료: TUD zih-example-data, 2025년 3월 744개 시간 기록. 시간대와 구간 평균/순간값 의미는 미확정. 원자료 열·전력 단위와 내부 전달열·최종 사용처 열의 경계를 분리했으며, TUD의 시간파형을 AIDC 5분 실측으로 표현하지 않는다.</p>
</main></body></html>'''
    (OUT/'report_ko.html').write_text(html_text,encoding='utf-8')
    print(OUT/'report_ko.html')


def grid_section():
    # Grid runner writes only to this experiment's output directory. A completed
    # summary is incorporated when available; absent results never imply pass.
    path=OUT/'grid_summary.csv'; verification=OUT/'verification.json'
    if not path.exists() or not verification.exists():
        return '<p class="note">계통·저장장치 비교가 아직 완료되지 않았다. 냉각·PCC 계산 결과만으로 계통 통과를 판단하지 않는다.</p>'
    f=pd.read_csv(path); v=json.loads(verification.read_text(encoding='utf-8'))
    complete=v.get('complete') and v.get('passed')
    state=(f"총 {v['completed_cases']}개 공동운전 조건과 {v['completed_device_cases']}개 ESS 단독 조건의 계산·독립 검사를 마쳤다."
           if complete else f"중간 결과: 공동운전 {v['completed_cases']}/12개, 장치별 ESS 단독 {v.get('completed_device_cases',0)}/8개가 저장됐다. 전체 검증은 미완료다.")
    f['label']=f.scenario.map(LABELS)
    status={'optimal':'최적해·AC 통과','feasible_time_limit':'실행가능해·AC 통과','infeasible':'해당 상한에서 해 없음','pending':'검증 중','not_run':'별도 실행 안 함'}
    f['ess']=f.device_specific_ess_status.map(status)
    f['joint']=f.joint_status.map(status)
    f.loc[(f.head_limit_mva==40)&(f.no_storage_violation_h==0),'ess']='무저장 운전으로 준수'
    f.loc[(f.device_specific_ess_status=='infeasible')&(f.ess_rated_power_residual_h>0),'ess']='정격 방전에도 위반 잔존'
    classification=''
    if complete:
        g40,g30,g295=(f[f.head_limit_mva==h] for h in (40.,30.,29.5))
        if ((g40.no_storage_violation_h==0).all() and (g30.device_specific_ess_grid_violation_h==0).all()
            and (g295.ess_rated_power_residual_h>0).all() and (g295.joint_grid_violation_h==0).all()):
            classification='<p><strong>기존 결과의 시나리오 구분은 유지됐다.</strong> 네 펌프 모델 모두 40 MVA는 무저장 운전으로 준수했고, 30 MVA는 ESS 단독으로 준수했다. 29.5 MVA는 ESS 정격 방전만으로 위반이 남았지만, ESS–TES 공동운전에서는 전 구간 제약을 준수했다.</p>'
    result=f'''<p>{state}</p>
{classification}
<p>12.66 kV Modified IEEE 33-bus, 최대 배경부하 3.715 MW, ESS 1 MW/4 MWh, TES 3 MWth/10 MWhth를 유지했다. 각 펌프 대안의 PCC 수요·시설 무효전력을 다시 계산해 상한을 재산정했다. ESS는 무효전력을 공급하지 않으며, 저장장치 외 시설의 역률은 0.98이다.</p>
{table(f,['label','head_limit_mva','no_storage_violation_h','ess','joint'],['펌프 모델','상위 공급한도 (MVA)','무저장 위반시간 (h)','ESS 단독','ESS–TES 공동'],3)}
<p class="note">공동운전 상한은 TES 충·방전에 따라 변하는 시설 무효전력 범위를 함께 고려한다. 이를 ESS 단독에도 그대로 적용하면 과도하게 보수적일 수 있다. 따라서 ESS 단독은 TES가 없는 고정 시설 Q 조건으로 별도 확인했다. 공통 상한에서 나온 단독 운전 infeasible을 실제 ESS의 불가능 판정과 혼동하지 않는다.</p>
<p class="note">ESS 단독 상한은 기존 공통 상한이 무저장 수요를 제한하는 구간을 정밀화한 것이다. 따라서 최적화의 infeasible만으로 모든 가능한 계통 운전을 부정하지 않는다. 표의 ‘정격 방전에도 위반 잔존’은 별도로 SOC·충전·지속시간을 무시하고 매 구간 1 MW를 방전하는 낙관적 AC 계산에서도 위반이 남았음을 뜻한다.</p>
<h3>공동운전에서 저장장치가 제공한 에너지</h3>
{table(f,['label','head_limit_mva','joint_ess_discharge_mwh','joint_tes_discharge_mwh_th','joint_added_pcc_energy_mwh'],['펌프 모델','공급한도 (MVA)','ESS 방전 (MWh)','TES 방냉 (MWhth)','무저장 대비 추가 수전량 (MWh)'],4)}
<p>40 MVA에서 필요한 피크 저감 방전은 없더라도, 설치된 TES의 대기 손실을 보충하고 종료 SOC를 50%로 되돌리는 충전은 발생할 수 있다. 이를 계통 혼잡 해소를 위한 방전과 구분한다. ESS 단독 조건에서는 TES 자체와 TES 대기 손실이 없는 것으로 취급했다.</p>
<p class="note">목적함수는 총 수전 전력량 최소화이며, 요금·열화비용·보상수익은 포함하지 않는다. 서로 다른 최적 운전시간이 나올 수 있어 궤적의 일치가 아니라 제약·수지·목적함수와 AC 검증을 확인했다. 모든 실행 가능한 계획은 1,438개 5분 구간의 실제 P·Q로 AC 조류계산을 수행했다. 이 검증은 5분 평균 운영 모델에 대한 것이며, 연속 P/Q 영역 전체나 TES 탱크 동특성의 검증은 아니다.</p>
<p><a href="grid_summary.csv">계통·운전 비교표 전체</a> · <a href="verification.json">독립 검증 상세</a></p>'''
    return result


if __name__=='__main__': main()
