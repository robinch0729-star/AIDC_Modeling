"""Korean direct-comparison report; all numerical results are read from this study."""
from pathlib import Path
from html import escape
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/tud_pump_direct_comparison_v1'
NAMES = {'original_fixed':'기존 계수 그대로 적용', 'constant':'학습 구간 평균값',
         'cubic_fit':'3제곱식 계수 재추정', 'linear_fit':'선형식 계수 재추정'}
FOLDS = {'early':'1차: 3/13–18', 'middle':'2차: 3/19–24', 'late':'3차: 3/25–31', 'pooled':'평가 456시간 통합'}
GROUPS = {'total':'전체 합계', 'dlr':'DLR · KKR01+04', 'capella':'Capella · KKR02', 'alpha_barnard':'Alpha+Barnard · KKR03'}


def table(headers, rows, cls=''):
    head=''.join(f'<th>{escape(str(x))}</th>' for x in headers)
    body=''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)
    return f'<div class="table-wrap"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def num(value, places=3):
    return '—' if pd.isna(value) else f'{value:,.{places}f}'


def metric_table(frame, group=False, folds=False):
    headers=(['구간'] if folds else [])+(['대상'] if group else [])+['모델','MAE (kW)','NMAE (%)','RMSE (kW)','편향 (kW)','R²','상수 대비 MAE 감소 (%)']
    rows=[]
    for r in frame.itertuples():
        rows.append(([FOLDS[r.fold]] if folds else [])+([GROUPS[r.group]] if group else [])+
                    [NAMES[r.model],num(r.mae_kw),num(r.nmae_pct,2),num(r.rmse_kw),num(r.bias_kw),num(r.r2),num(r.mae_improvement_vs_constant_pct,1)])
    return table(headers,rows)


def main():
    metrics=pd.read_csv(OUT/'metrics.csv')
    pooled=pd.read_csv(OUT/'pooled_metrics.csv')
    coefficients=json.loads((OUT/'coefficients.json').read_text(encoding='utf-8'))
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
    cancellation=pd.read_csv(OUT/'error_cancellation.csv')
    primary=metrics[(metrics.scope=='aggregate')&(metrics.group=='total')]
    primary_pool=pooled[(pooled.scope=='aggregate')&(pooled.group=='total')]
    rows={r.model:r for r in primary_pool.itertuples()}
    cubic,linear,constant,original=(rows[k] for k in ('cubic_fit','linear_fit','constant','original_fixed'))
    secondary=metrics[(metrics.scope=='loop_group')&(metrics.group=='total')]
    secondary_pool=pooled[(pooled.scope=='loop_group')]
    it=summary['observed_total_it_mw']; pump=summary['observed_total_pump_kw']
    negative_coeffs=[(k,c) for k,c in coefficients.items() if c.get('negative_intercept') or c.get('negative_slope')]
    coef_rows=[]; range_rows=[]
    for k,c in coefficients.items():
        if c['model']=='original_fixed':
            continue
        fold,scope,model,group=k.split('/')
        coef_rows.append([FOLDS[fold], '합계 직접' if scope=='aggregate' else '그룹별', GROUPS[group],NAMES[model],
                          num(c['a_kw'],6),num(c['b_kw'],6),int(c['exponent']),num(c['x_ref_mw'],6),
                          f"{c['input_min_mw']:.4f}–{c['input_max_mw']:.4f}"])
        if scope=='aggregate' and model=='cubic_fit':
            r=primary[(primary.fold==fold)&(primary.model==model)].iloc[0]
            range_rows.append([FOLDS[fold],f"{c['input_min_mw']:.4f}–{c['input_max_mw']:.4f}",
                               f"{int(r.outside_count)} / {int(r.n)}",num(r.prediction_min_kw),int(r.negative_predictions)])
    cancel_rows=[]
    for r in cancellation[cancellation.model!='constant'].itertuples():
        cancel_rows.append([FOLDS[r.fold],NAMES[r.model],num(r.sum_group_mae_kw),num(r.total_mae_kw),num(r.cancellation_fraction*100,1)])
    negative_rows=[]
    for key,c in negative_coeffs:
        fold,scope,model,group=key.split('/')
        negative_rows.append([FOLDS[fold],GROUPS[group],NAMES[model],num(c['a_kw']),num(c['b_kw']),c['evaluation_negative_predictions']])
    primary_table=metric_table(primary_pool[primary_pool.model!='original_fixed'])
    period_table=metric_table(primary[primary.model!='original_fixed'],folds=True)
    original_table=metric_table(primary_pool[primary_pool.model=='original_fixed'])
    secondary_table=metric_table(secondary_pool[secondary_pool.group!='total'],group=True)
    group_total_table=metric_table(secondary,folds=True)
    grouped_pool_table=metric_table(secondary_pool[secondary_pool.group=='total'])
    coefficient_table=table(['평가 구간','적합 방식','대상','모델','a (kW)','b (kW)','지수 p','x_ref (MW)','학습 IT 범위 (MW)'],coef_rows)
    checks_table=table(['검증 항목','결과'],[(k,'통과' if v else '실패') for k,v in audit['checks'].items()])
    source=Path('D:/DC_modeling/outputs/ACS_HPC_dataset/zih-example-data.xlsx')
    now='2026-11-04'
    html=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TUD 실측 IT–펌프 직접 비교</title>
<style>
:root{{--ink:#203d4d;--muted:#5e7280;--line:#dbe5e9;--blue:#2369ac;--green:#008978}}
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f7;color:var(--ink);font:16px/1.75 'Malgun Gothic',Arial,sans-serif}}
main{{max-width:1180px;margin:32px auto;background:white;padding:44px 54px;box-shadow:0 2px 18px #183a4d0a}}
h1{{font-size:29px;line-height:1.35;margin:0 0 12px}}h2{{font-size:23px;margin:45px 0 14px;border-top:2px solid var(--line);padding-top:20px}}
h3{{font-size:18px;margin:25px 0 10px}}p{{margin:12px 0}}ul,ol{{padding-left:26px}}li{{margin:7px 0}}a{{color:var(--blue)}}
.eyebrow,.muted,figcaption{{color:var(--muted);font-size:13px}}.eyebrow{{letter-spacing:.05em;font-weight:700}}
.lead{{font-size:18px}}.box{{background:#eef5f8;border-left:4px solid var(--blue);padding:17px 21px;margin:24px 0}}
.warn{{background:#fff7ea;border-color:#b68533}}.good{{background:#eff7f4;border-color:var(--green)}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin:22px 0}}.card{{background:#f4f8fa;padding:17px;border-top:3px solid var(--blue)}}
.card strong{{display:block;font-size:26px;line-height:1.4}}.card span{{display:block;font-size:13px;color:var(--muted)}}
.table-wrap{{overflow-x:auto;margin:15px 0 22px}}table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.55}}th,td{{border-bottom:1px solid var(--line);padding:9px 10px;text-align:right;white-space:nowrap}}
th{{background:#eef3f6;color:#284757}}th:first-child,td:first-child{{text-align:left}}tr:hover td{{background:#fafcfd}}
.equation{{font-family:Consolas,'Malgun Gothic',monospace;white-space:normal;background:#f5f7f8;padding:13px 17px;line-height:1.9;font-size:15px}}
figure{{margin:22px 0}}figure img{{display:block;width:100%;height:auto;border:1px solid #edf1f3}}figcaption{{padding:8px 4px}}
details{{border:1px solid var(--line);padding:12px 16px;margin:18px 0}}summary{{cursor:pointer;font-weight:700}}code{{overflow-wrap:anywhere;font-size:13px}}
footer{{margin-top:36px;border-top:1px solid var(--line);padding-top:15px;font-size:12px;color:var(--muted)}}
@media(max-width:760px){{main{{margin:0;padding:25px 18px}}.cards{{grid-template-columns:1fr}}h1{{font-size:25px}}}}
@media print{{body{{background:white}}main{{padding:0;max-width:none;box-shadow:none}}h2,figure,table{{break-inside:avoid}}details{{display:block}}}}
</style></head><body><main>
<div class="eyebrow">TUD PUMP DIRECT COMPARISON · {now} · 연구용 탐색 분석</div>
<h1>TUD 실측 IT 전력–펌프 전력 관계를<br>기존 수식 및 재추정 수식과 직접 비교</h1>
<p class="lead">이번에는 PCC 변화율이 아니라, <b>같은 TUD 시점의 측정 펌프 전력과 수식의 추정 펌프 전력 차이</b>를 계산했다. 기존 AIDC 모델은 수정하지 않았다.</p>
<div class="cards"><div class="card"><span>평가 구간 통합 · 3제곱식</span><strong>{cubic.nmae_pct:.2f}%</strong><span>NMAE · MAE {cubic.mae_kw:.3f} kW</span></div>
<div class="card"><span>평가 구간 통합 · 선형식</span><strong>{linear.nmae_pct:.2f}%</strong><span>NMAE · MAE {linear.mae_kw:.3f} kW</span></div>
<div class="card"><span>학습 평균값만 사용한 기준</span><strong>{constant.nmae_pct:.2f}%</strong><span>NMAE · MAE {constant.mae_kw:.3f} kW</span></div></div>
<div class="box"><b>핵심 결론</b><br>측정 IT–펌프 관계를 수식으로 비교하는 것은 가능하다. 이번 데이터에서는 기존 <b>3제곱 형태를 유지하고 TUD에 맞춰 계수만 다시 추정</b>해도 선형식보다 합계 MAE가 작았다. 다만 두 식 모두 후반 두 평가 구간의 R²가 음수이므로, <b>IT 전력 하나로 펌프의 모든 시간 변동을 설명했다고 볼 수는 없다.</b></div>

<h2>1. 비교 대상과 계측 경계</h2>
<ul><li>자료: <a href="{source.as_uri()}">zih-example-data.xlsx</a>, 2025년 3월의 <b>{summary['source_records']:,}개 시간 라벨</b>. 날짜는 엑셀 표기 그대로 사용했다. 시간대와 시간평균/순간값 여부는 미확인이다.</li>
<li>입력: IT 전력 4채널을 한 번씩 합산. 전체 자료의 범위는 <b>{it['min']:.3f}–{it['max']:.3f} MW</b>, 평균 {it['mean']:.3f} MW.</li>
<li>정답: 지정된 IT 루프 펌프 8채널의 전력 합계. 전체 자료의 범위는 <b>{pump['min']:.3f}–{pump['max']:.3f} kW</b>, 평균 {pump['mean']:.3f} kW.</li>
<li>냉동기, 열방출 설비, 열회수·난방 펌프, 히트펌프까지 합친 <b>전체 냉각 전력은 비교 대상이 아니다.</b></li></ul>
{table(['고정 그룹','IT 입력','펌프 측정 대상'],[['DLR','DLR IT 1채널','KKR01+04, 총 4채널'],['Capella','Capella IT 1채널','KKR02, 총 2채널'],['Alpha+Barnard','Alpha+Barnard IT 2채널 합계','KKR03, 총 2채널']])}
<p>DLR IT를 KKR01과 KKR04에 임의 비율로 나누지 않았다. 같은 IT 채널을 두 번 더하지 않도록 두 루프를 한 그룹으로 묶었다. TUD 설비 구조와 현재 가상 AIDC의 냉각 구조가 완전히 같다는 가정도 하지 않았다.</p>
<div class="box warn"><b>열 입력에 대한 제한</b><br>기존 펌프 식은 원래 코일 열부하 Q<sub>coil</sub>를 입력으로 받는다. 이에 정확히 대응하는 TUD 실측 열량이 없으므로 이번에는 Q<sub>proxy</sub>[MWth] = 1.0 × P<sub>IT</sub>[MWe]를 명시적인 대리 입력으로 사용했다. 이는 실측 냉각 열량도, 서버실 열수지 계산 결과도 아니다. 엑셀의 ‘Summe Kälte’를 독립적인 실측 냉각 열량으로 간주하지 않았다.</div>

<h2>2. 무엇을 같은 조건에서 비교했나?</h2>
<div class="equation">기존 계수: P̂<sub>pump</sub> [kW] = 50 + 100 × (P<sub>IT</sub> [MW] / 25)<sup>3</sup><br>
재추정 3제곱식: P̂<sub>pump</sub> [kW] = a + b × (P<sub>IT</sub> / x<sub>ref</sub>)<sup>3</sup><br>
재추정 선형식: P̂<sub>pump</sub> [kW] = a + b × (P<sub>IT</sub> / x<sub>ref</sub>)<br>
상수 기준: P̂<sub>pump</sub> = 학습 구간의 측정 펌프 전력 평균</div>
<p>x<sub>ref</sub>는 해당 학습 구간의 IT 전력 평균이다. 두 재추정 식은 모두 <b>a, b 두 개의 계수</b>를 최소제곱법으로 추정하므로, 같은 입력·정답·학습 기간에서 형태를 비교할 수 있다. 3제곱식은 상수항과 x³항만 있는 식이며, x·x²·x³를 모두 쓰는 일반 3차 다항식이 아니다.</p>
<p>음수 계수를 금지하거나 추정값을 0에서 자르는 처리는 하지 않았다. 평가 정답을 이용한 계수 변경, 이상치 제거, 기간별 최적 모델 선택, 평활화도 하지 않았다. 원래 50 kW 기준항은 전체 합계에 <b>한 번만</b> 적용했다.</p>
{table(['분석 구간','학습 데이터','평가 데이터','평가 개수'],[['1차','3/1–12','3/13–18',144],['2차','3/1–18','3/19–24',144],['3차','3/1–24','3/25–31',168],['통합','각 구간의 과거 자료로 별도 추정','겹치지 않는 3개 평가 구간',summary['evaluation_records']]])}
<p class="muted">통합 결과는 세 구간에서 순차 재추정한 예측값 456개를 합쳐 계산했다. 하나의 식을 월 전체에 학습시킨 후 같은 월 전체 오차를 낸 결과가 아니며, 구간별 지표의 단순 평균도 아니다.</p>
<div class="box warn">이 3월 자료는 이전 분석에서 이미 살펴본 자료다. 따라서 이번은 <b>탐색적 시간순 비교</b>이지, 전혀 보지 않은 독립 검증자료에 대한 최종 성능 보증은 아니다. 또한 같은 시점의 측정 IT 전력을 넣으므로 미래 IT 전력 예측 실험도 아니다.</div>

<h2>3. 주 분석: 전체 IT → 전체 펌프 전력</h2>
{primary_table}
<p>전체 평가에서 3제곱식의 MAE는 학습 평균값 기준보다 <b>{cubic.mae_improvement_vs_constant_pct:.1f}% 감소</b>했다. 이번 비교만으로 선형식으로 바꿔야 한다는 근거는 나오지 않았다. 오히려 기존 3제곱 <b>형태</b>도 계수를 시설에 맞추면 비교 가능한 설명력을 보였다.</p>
<figure><img src="measured_pump_error_comparison.png" alt="기존 계수 적용 오차와 재추정 모델의 구간별 NMAE 비교"><figcaption>위 패널은 규모·경계가 다른 기존 계수의 무보정 적용 진단이다. 아래 패널은 TUD에서 같은 조건으로 추정한 모델의 비교다. 두 패널의 세로축 범위가 다르다.</figcaption></figure>
<h3>기간별 오차를 함께 봐야 하는 이유</h3>
{period_table}
<p>세 평가 구간 모두 합계 MAE는 3제곱식이 선형식보다 작았다. 그러나 후반 두 구간에서는 두 식 모두 R²가 0보다 작다. 즉, 각 평가 구간의 <b>실제 평균을 미리 알고 상수로 놓는 사후 기준</b>보다 제곱오차가 크다. 실제 운전 전에 알 수 있는 학습 평균값 기준보다 개선된 것과 모순되지 않는다.</p>
<p>통합 R²는 3제곱식 {cubic.r2:.3f}, 선형식 {linear.r2:.3f}로 양수이지만, 기간 사이 평균 변화가 포함되므로 이를 근거로 모든 기간의 세부 변동을 잘 설명한다고 해석하면 안 된다.</p>
<figure><img src="measured_pump_timeseries.png" alt="세 평가 기간에서 측정 펌프 전력과 예측 전력 시계열"><figcaption>평균 수준은 비슷하게 잡더라도 실제 펌프가 오르내리는 세부 변화와 갑작스러운 측정 변화까지 모두 재현하지는 못한다.</figcaption></figure>
<h3>기존 계수를 그대로 넣으면?</h3>
{original_table}
<p>기존 식의 50 kW 기준항 자체가 TUD 평가 평균 {original.observed_mean_kw:.3f} kW보다 크다. 따라서 무보정 적용의 NMAE {original.nmae_pct:.1f}%는 주로 <b>다른 시설 규모·계측 범위·입력 대리 가정의 불일치</b>를 드러낸다. 이를 ‘기존 AIDC 모델의 실측 오차’라고 부르거나 ‘3제곱식이 틀렸다는 증거’로 사용하지 않는다.</p>

<h2>4. 수식의 적용 범위와 외삽</h2>
<figure><img src="it_pump_relationships.png" alt="학습 및 평가 관측값 위에 표시한 3제곱식과 선형식"><figcaption>회색 영역은 해당 학습 구간의 IT 입력 범위이며, 곡선의 점선 부분은 그 범위를 벗어난 외삽이다. 미래의 평가 정답을 보고 곡선을 선택하지 않았다.</figcaption></figure>
{table(['평가 구간','학습 합계 IT 범위 (MW)','범위 밖 입력 / 평가 개수','3제곱식 최소 추정값 (kW)','음수 추정 개수'],range_rows)}
<p>합계 입력 기준으로 {int(cubic.outside_count)} / {int(cubic.n)}개 시점이 해당 학습 IT 범위를 벗어났다. 두 재추정 식은 같은 입력 범위 정의를 사용한다. 이 표의 음수 없음은 <b>관측된 평가 입력에서의 결과</b>이며, 0 MW 또는 훨씬 큰 IT 부하로 넓혀도 물리적으로 타당하다는 뜻이 아니다.</p>
<p>그룹별 재추정에서 음수 절편 또는 기울기가 나온 식은 {len(negative_coeffs)}개다. 이는 제한된 관측 범위에서 얻은 경험식이라는 경고이며, 0부하 기준전력이나 보편적인 펌프 물리 법칙으로 해석하지 않는다.</p>
{table(['평가 구간','그룹','모델','절편 a (kW)','계수 b (kW)','평가 음수 추정 개수'],negative_rows) if negative_rows else '<p>이번 적합에서 음수 절편·기울기는 없었다.</p>'}
<details><summary>재현을 위한 전체 계수와 입력 범위 보기</summary><p>일반식 a + b × (P_IT / x_ref)^p의 계수다. 합계 방식은 2개, 그룹별 방식은 각 그룹에 2개씩 총 6개 계수를 사용한다.</p>{coefficient_table}</details>

<h2>5. 보조 분석: 세 루프 그룹을 따로 추정한 뒤 합산</h2>
<p>루프별 관계를 따로 살펴보기 위해 DLR·Capella·Alpha+Barnard를 각각 추정했다. 전체 합계 직접 모델보다 입력과 계수가 더 많으므로, 오차가 줄어도 그것을 수식 형태만의 개선으로 설명할 수 없다. <b>그룹별 선형식과 그룹별 3제곱식끼리</b>는 같은 6개 계수 조건으로 비교할 수 있다.</p>
<h3>그룹 합산 후 전체 오차</h3>{grouped_pool_table}
<h3>그룹별 실측 오차 — 평가 456시간 통합</h3>{secondary_table}
<p>그룹에 따라 유리한 형태가 다르고, 같은 형태도 기간에 따라 성능이 달라진다. 합계가 잘 맞는 것만으로 각 펌프 루프가 정확하게 모델링되었다고 판단하지 않는다.</p>
<details><summary>그룹 합산 결과의 기간별 지표</summary>{group_total_table}</details>
<h3>그룹의 과대·과소 추정이 서로 상쇄될 수 있음</h3>
<div class="equation">상쇄 비율 = 1 − MAE(그룹 추정 합계) / Σ MAE(각 그룹)</div>
{table(['평가 구간','모델','각 그룹 MAE 합계 (kW)','합산 후 MAE (kW)','상쇄 비율 (%)'],cancel_rows)}
<p>이 비율은 오차가 합산 과정에서 얼마나 상쇄됐는지 보여주는 진단값이지 정확도 점수가 아니다. 따라서 낮은 전체 오차와 루프별 오차를 함께 제시했다.</p>

<h2>6. 오차 지표의 정확한 의미</h2>
<div class="equation">eₜ = 추정 펌프 전력 − 측정 펌프 전력 [kW]<br>
MAE = mean(|eₜ|) [kW]<br>RMSE = √mean(eₜ²) [kW]<br>편향 = mean(eₜ) [kW] → 양수: 과대 추정, 음수: 과소 추정<br>
NMAE [%] = 100 × MAE / mean(평가 구간 측정 펌프 전력)<br>
R² = 1 − Σeₜ² / Σ(yₜ − 평가 구간 측정 평균)²<br>
상수 대비 MAE 감소율 [%] = 100 × (1 − 모델 MAE / 학습 평균값 기준 MAE)</div>
<p><b>NMAE는 MAPE가 아니다.</b> 시간별 상대오차를 평균한 값이 아니라, 절대오차 평균을 측정 전력 평균으로 나눈 값이다. 따라서 ‘매 시점이 {cubic.nmae_pct:.2f}% 이내로 맞는다’ 또는 ‘정확도 {100-cubic.nmae_pct:.2f}%’라고 표현하지 않는다. 기존에 확인한 PCC 변화율 및 기존 펌프와 후보 펌프의 차이율과도 다른 지표다.</p>

<h2>7. 연구에 반영할 수 있는 결론과 다음 판단</h2>
<div class="box good"><b>발표용으로 사용할 수 있는 문장</b><br>“TUD의 실측 IT 전력과 8개 펌프 전력을 동일 시점에서 비교하고, 과거 구간으로 수식을 추정한 뒤 후속 구간에서 평가하였다. 전체 456시간의 합계 펌프 전력에서 재추정 3제곱식은 MAE {cubic.mae_kw:.3f} kW, NMAE {cubic.nmae_pct:.2f}%를 보였으나, 기간별 변동 설명력에는 한계가 확인되었다.”</div>
<ul><li><b>가능한 활용:</b> 펌프 전력을 상수만으로 두는 대신 IT 부하와 연계한 경험식을 검토할 근거로 사용한다. 기존 3제곱 형태를 유지하는 선택도 비교 대상에 남긴다.</li>
<li><b>아직 불가능한 주장:</b> 가상 AIDC 전체 냉각 모델을 실측 검증했다는 주장, TUD 수식을 16–20 MW IT 시설에 그대로 확대해도 맞는다는 주장.</li>
<li><b>다음 판단:</b> 별도 날짜·운전 상태 데이터가 생기면 재검증하고, 시설 크기 정규화와 루프 경계가 맞는 이전 방법을 따로 정의한다. 현재 결과만으로 활성 AIDC 모델의 수식을 자동 교체하지 않는다.</li>
<li><b>이번에 하지 않은 작업:</b> 냉동기·TES·PCC 재계산, ESS–TES 스케줄 재최적화, 배전계통 조류 재검증. 그 결과와 실측 펌프 적합 오차를 섞지 않았다.</li></ul>

<h2>8. 재현 파일 및 무변경 확인</h2>
{checks_table}
<p><a href="metrics.csv">기간별 지표 CSV</a> · <a href="pooled_metrics.csv">통합 지표 CSV</a> · <a href="predictions.csv">시점별 측정·추정값 CSV</a> · <a href="analysis_data.csv">분석 입력 CSV</a> · <a href="coefficients.json">전체 계수 JSON</a> · <a href="error_cancellation.csv">상쇄 진단 CSV</a> · <a href="audit.json">감사 기록 JSON</a></p>
<p class="muted">원자료 SHA256: <code>67eec79a0a7f880e3940f9b7f82baaab250a15d6560c76b3a324983140335cf1</code></p>
<footer>실험: tud_pump_direct_comparison_v1 · 결과는 이 실험의 CSV/JSON에서 읽어 생성함. 기존 AIDC·계통·저장장치 모델과 이전 분석 출력을 유지함.</footer>
</main></body></html>'''
    (OUT/'report_ko.html').write_text(html,encoding='utf-8')
    print(OUT/'report_ko.html')


if __name__=='__main__':
    main()
