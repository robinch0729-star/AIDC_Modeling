"""Present Step-2 results without changing model choice or active parameters."""
from pathlib import Path
import html
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"outputs"/HERE.name
LABEL = {"rack_loop_pumps_kw":"IT 냉각회로 펌프", "rejection_loop_pumps_kw":"공통 열방출계통 펌프", "rejection_equipment_kw":"열방출설비 2채널(부분 계측)"}
MODELS = {"constant":"일정값", "it_linear":"IT 부하", "it_ambient":"IT·외기", "diagnostic_hp":"IT·외기·히트펌프 전력(진단)"}


def read(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def table(frame):
    return '<div class="table-wrap">'+frame.to_html(index=False,border=0,escape=True,na_rep="—",float_format=lambda x:f"{x:.3f}")+'</div>'


def main():
    m = pd.read_csv(OUT/"metrics.csv")
    selected = read("selected_models.json")
    audit = read("audit.json")
    d = pd.read_csv(OUT/"analysis_data.csv",parse_dates=["time"])
    daily = pd.read_csv(OUT/"daily_errors.csv")
    test = m.loc[m.split=="test"].copy()
    pivot = test.pivot(index="target",columns="model",values="mae_kw").reindex(LABEL)[list(MODELS)]
    pivot.index = pivot.index.map(LABEL)
    pivot.columns = [MODELS[x] for x in pivot.columns]
    pivot.index.name="대상"
    test_table = table(pivot.reset_index())
    choices = []
    for target, obj in selected.items():
        row = test.loc[(test.target==target)&(test.model==obj["model"])].iloc[0]
        base_daily = daily.loc[(daily.target==target)&(daily.split=="test")&(daily.model=="constant")].set_index("date")
        sel_daily = daily.loc[(daily.target==target)&(daily.split=="test")&(daily.model==obj["model"])].set_index("date")
        choices.append({"대상":LABEL[target],"검증으로 고른 후보":MODELS[obj["model"]],"평가 평균 전력(kW)":row.observed_mean_kw,
            "평가 MAE(kW)":row.mae_kw,"평가 RMSE(kW)":row.rmse_kw,"평가 편향(kW)":row.bias_kw,
            "평가 R²":row.r2,"음수 예측 건수":int(row.prediction_negative_count),
            "일정값보다 MAE가 작은 평가일":int((sel_daily.mae_kw<base_daily.mae_kw-1e-12).sum())})
    summary = pd.DataFrame(choices)
    splits=[]
    for split in ("train","validation","test"):
        p=d.loc[d.split==split]
        splits.append({"구간":{"train":"초기 학습 3/1–18","validation":"모델 선택 3/19–24","test":"최종 평가 3/25–31"}[split],
            "기록 수":len(p),"IT 평균(MW)":p.it_mw.mean(),"HP>10kW 기록 수":int((p.hp_power_kw>10).sum()),
            "HP>10kW 비율(%)":100*(p.hp_power_kw>10).mean()})
    features=pd.read_csv(OUT/"feature_support.csv")
    features=features.rename(columns={"split":"평가 구간","feature":"입력변수","fit_min":"적합 최솟값","fit_max":"적합 최댓값","evaluation_min":"평가 최솟값","evaluation_max":"평가 최댓값","outside_count":"범위 밖 기록 수","outside_pct":"범위 밖 비율(%)"})
    coefficients=read("coefficients.json")
    rack=coefficients["rack_loop_pumps_kw"]["it_linear"]["final_fit"]
    hp_low=d.hp_power_kw<=10
    low_heat=float(d.loc[hp_low,"internal_heat_kw_th"].mean())
    regime=pd.read_csv(OUT/"regime_errors.csv")
    k02_high=regime.loc[(regime.split=="test")&(regime.hp_threshold_kw==10)&(regime.target=="rejection_loop_pumps_kw")&(regime.model=="diagnostic_hp")&(regime.regime_proxy=="high")].iloc[0]
    regime=regime.loc[(regime.split=="test")&(regime.hp_threshold_kw==10)&regime.model.isin(["constant","it_ambient","diagnostic_hp"]),["target","model","regime_proxy","n","mae_kw","bias_kw","r2"]].copy()
    regime["target"]=regime.target.map(LABEL)
    regime["model"]=regime.model.map(MODELS)
    regime["regime_proxy"]=regime.regime_proxy.map({"low":"HP≤10kW","high":"HP>10kW"})
    regime=regime.rename(columns={"target":"대상","model":"모델","regime_proxy":"분석상 운전 구분","n":"기록 수","mae_kw":"MAE(kW)","bias_kw":"편향(kW)","r2":"R²"})
    predictions=pd.read_csv(OUT/"heldout_predictions.csv")
    rack_pred=predictions.loc[(predictions.target=="rack_loop_pumps_kw")&(predictions.model=="it_linear")]
    fit_inputs=d.loc[d.split!="test","it_mw"]
    outside=(rack_pred.it_mw<fit_inputs.min())|(rack_pred.it_mw>fit_inputs.max())
    outside_mae=float(rack_pred.loc[outside,"raw_error_kw"].abs().mean())
    inside_mae=float(rack_pred.loc[~outside,"raw_error_kw"].abs().mean())
    links=[("원본 TUD Excel", ROOT.parent/"outputs/ACS_HPC_dataset/zih-example-data.xlsx"),
        ("1단계 계측 경계 보고서",ROOT/"outputs/tud_measurement_boundary_v1/report_ko.html"),
        ("전체 모델·구간별 성능표",OUT/"metrics.csv"),("날짜별 성능표",OUT/"daily_errors.csv"),
        ("열회수 운전 구분별 성능표(5/10/20kW 기준)",OUT/"regime_errors.csv"),
        ("계수·적합기간·단위",OUT/"coefficients.json"),("원본 및 기존 모델 보존 검사",OUT/"audit.json")]
    source_links=''.join(f'<li><a href="{p.as_uri()}">{html.escape(label)}</a></li>' for label,p in links)
    html_text=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>TUD 냉각 부대전력 모델 비교</title>
<style>body{{font:16px/1.75 "Malgun Gothic",Arial,sans-serif;color:#253a46;background:#f3f6f8;margin:0}}main{{max-width:1160px;margin:30px auto;padding:35px 45px;background:white}}h1{{font-size:29px;color:#123e50;margin-bottom:4px}}h2{{font-size:22px;margin-top:38px;border-bottom:1px solid #c7d4dc;padding-bottom:7px}}h3{{font-size:18px}}p{{margin:10px 0}}.muted{{color:#637a89}}.note{{background:#f0f7f8;border-left:4px solid #177e89;padding:13px 18px}}.warn{{background:#fff8ee;border-left:4px solid #cc8b3e;padding:13px 18px}}.table-wrap{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.6}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #dce4e9;vertical-align:top;min-width:65px}}th{{background:#edf2f6}}img{{width:100%;height:auto;margin:12px 0}}pre{{background:#f2f6f9;padding:14px;overflow:auto;font:14px/1.7 Consolas,monospace}}a{{color:#176196}}.small{{font-size:13px}}@media print{{body{{background:white}}main{{margin:0;padding:15px}}table{{font-size:10px}}}}</style></head>
<body><main><h1>TUD 냉각 부대전력 모델 비교</h1><p class="muted">2단계 · 2025년 3월의 1시간 간격 기록 · 기존 AIDC 구조와 파라미터는 유지</p>
<div class="note"><strong>요약:</strong> IT 냉각회로 펌프는 IT 입력을 반영하면 일정값보다 오차가 줄었다. 그러나 시간별 변동까지 충분히 설명하지는 못했다.
공통 열방출계통 펌프는 열회수 운전 정보를 제외하면 설명력이 낮았다. 열방출설비 2채널은 누락 계측·음수값·음수 예측 문제가 있어 현재 식을 이식하기 어렵다.
<strong>이번 결과만으로 현재 AIDC의 냉각 식을 교체하지 않았다.</strong></div>
<h2>1. 무엇을 확인했는가</h2><p>도면과 데이터사전으로 분리한 IT 냉각회로 펌프 8채널, 공통 열방출계통 펌프 6채널, 열방출설비 2채널을 각각 분석했다.
열회수·난방 펌프와 히트펌프 전력을 위 목표에 합치지 않았다. 이는 전체 냉각전력이나 PCC 모델 적합이 아니다.</p>
<p>본 실험은 <strong>동시점 IT·외기 등의 계측값으로 부대전력의 관계를 설명하는 분석</strong>이다. 미래 입력을 예측하는 성능, 인과관계, 제어 가능성, 다른 시설로의 계수 이전을 검증한 것은 아니다.</p>
<h2>2. 시간순 분할과 관측 조건</h2>{table(pd.DataFrame(splits))}
<p>3/1–18로 후보식을 적합하고 3/19–24의 MAE로 기본 후보 하나를 선택했다. 선택 후 동일한 변수 구성으로 3/1–24를 다시 적합하고, 3/25–31을 최종 평가했다.
비교를 위해 다른 후보도 동일한 3/1–24 자료로 다시 적합했지만, 최종 평가 결과를 보고 선택 후보를 바꾸지는 않았다.</p>
<p class="warn">초기 학습에서 HP&gt;10kW 기록은 6개뿐인데 검증에서는 110개로 늘어난다. 단순히 같은 분포를 나눈 시험이 아니라 운전 조건이 달라진 구간을 평가한 것이다.
최종 평가 IT 입력은 21/168개(12.5%)가 재적합 자료의 최솟값보다 낮다. 시간 상관이 강하므로 744개를 독립 실험으로 간주하거나 행을 무작위로 섞지 않았다.</p>
<img src="data_regimes.png" alt="TUD 입력과 열회수 운전 분포 및 학습 검증 평가 구간">
<h2>3. 비교한 모델</h2>
<pre>일정값:                  P_aux = a
IT 부하:                 P_aux = a + b·P_IT
IT·외기:                 P_aux = a + b·P_IT + c·T_ambient
열회수 정보 추가(진단):   P_aux = a + b·P_IT + c·T_ambient + d·P_HP</pre>
<p>모두 절편을 포함한 최소제곱 선형모델이며, 일정값은 적합기간 평균이다. 중심화·표준화와 계수는 적합기간에서만 계산했다.
단위는 출력 kW, IT MW, 외기 ℃, 히트펌프 kW다. 검증 MAE 최소 기준으로 앞의 3개 중 선택하며 진단모델은 선택 대상에서 제외했다.</p>
<p>진단모델은 TUD에 실제 존재하는 열회수 운전의 영향을 살펴보기 위한 것으로, 우리 모델에 히트펌프를 추가하거나 미래에 이 값을 안다고 가정한 것이 아니다.
열공급 실적을 외부 열수요로 바꾸어 사용하지 않았다.</p>
<h2>4. 최종 평가 결과</h2><p>평가기간 3/25–31, 168개 기록. 아래 값은 평균 절대오차 MAE(kW)이며 작을수록 좋다.</p>{test_table}
<img src="model_comparison.png" alt="모델별 검증 및 최종평가 MAE">
<h3>검증 구간에서 선택한 후보의 최종 평가</h3>{table(summary)}
<p class="warn">기본 후보의 최종 R²는 모두 음수다. 이는 평가구간의 실제 평균을 미리 알고 일정하게 맞추는 기준보다 제곱오차가 크다는 뜻이다.
따라서 과거 적합기간 평균을 사용하는 일정값 모델 대비 MAE가 개선돼도, 시간별 파형을 충분히 재현했다고 말할 수는 없다.</p>
<h3>① IT 냉각회로 펌프: IT 입력은 유용한 후보지만 아직 교체 근거는 부족</h3>
<p>선택된 IT 기반 모델의 MAE는 0.700→0.392 kW로 약 44.0% 감소했다. 평가 평균 펌프전력은 약 10.40 kW다.
그러나 R²=-1.80이고 평가 후반에 과소추정이 남는다. IT 입력 범위 밖 21개 기록의 MAE는 {outside_mae:.3f} kW로 범위 안의 {inside_mae:.3f} kW보다 크다.
IT와 펌프 사이의 관계를 보완 후보로 남기되, 회로별 부하 배분·설정값 변화까지 검토해야 한다.</p>
<pre>TUD 3/1–24에 적합한 후보식(계수 이전 금지)
P_KKR-pumps [kW] = {rack['intercept_kw']:.4f} + {rack['slopes']['it_mw']:.4f} × P_IT [MW]</pre>
<p>이 식의 절편·기울기는 TUD 시설에서 얻은 값이다. 이를 우리 약 20 MW급 IT 입력에 그대로 대입하면 관측범위를 크게 벗어난다.
자료가 보여주는 것은 '부하 의존성을 검토할 가치'이지 동일한 펌프 크기·효율·제어방식이 아니다.</p>
<h3>② 공통 열방출계통 펌프: 열회수 운전 영향이 남아 있음</h3>
<p>검증에서는 일정값이 기본 후보 중 가장 작았고, 최종 MAE는 3.455 kW였다. IT·외기 모델은 3.568 kW로 개선되지 않았다.
열회수 정보를 추가한 진단모델은 최종 MAE 0.997 kW, R²=0.789로 개선됐다. 관측 관계가 히트펌프 운전과 강하게 연결될 가능성을 보여주지만 인과효과를 식별한 것은 아니다.</p>
<p>HP&gt;10kW 구간만 보면 이 진단모델의 MAE는 {k02_high.mae_kw:.3f} kW, R²는 {k02_high.r2:.3f}다.
전체 개선에는 서로 다른 운전 구간의 전력 수준을 구분하는 효과가 포함되며, 고출력 구간 내부의 변동까지 잘 설명한다는 뜻은 아니다.</p>
<p>이 진단모델도 초기 검증 MAE는 3.797 kW였다. 고출력 히트펌프 운전이 포함된 3/19–24 자료를 추가 적합한 뒤 최종평가가 개선됐다는 점을 함께 봐야 한다.
열회수를 포함하지 않는 우리 AIDC에 이 계수를 그대로 적용하거나 HP=0만 대입하는 것은 검증되지 않았다.</p>
<h3>③ 열방출설비: 현재 선형식의 물리적 사용은 보류</h3>
<p>기본 후보 중 검증으로 선택된 IT 모델은 최종 MAE 0.675 kW였지만 음수 전력을 38/168개 예측했다.
IT·외기 모델은 최종 MAE가 더 작아도 검증에서 선택되지 않았고 음수 예측이 3개 있다.
도면의 3번째 설비 계측이 없고 원자료 2채널 합 자체도 월간 123개가 음수라, 현재 결과로 전체 열방출설비 모델을 보정하지 않는다.</p>
<img src="heldout_profiles.png" alt="최종평가기간 실측 및 모델별 부대전력">
<h2>5. 열회수 운전 구분과 데이터 품질</h2>
<p>HP≤10kW와 HP&gt;10kW는 전력값으로 만든 <strong>분석용 구분</strong>이며 실제 on/off 명령이 아니다. 5/10/20kW 기준별 성능도 별도 CSV에 남겼다.</p>
{table(regime)}
<p class="warn">HP≤10kW 구간에서도 내부 열회수 전달열의 표본 평균은 {low_heat:.1f} kWth다.
즉, '히트펌프 소비전력이 작음'은 '열회수가 전혀 없음'과 다르다. 해당 구간만 선택해도 우리 무열회수 구조와 동일해지는 것은 아니다.</p>
<ul><li>원본의 작은 음수 RKW 값은 부호를 보존했다. 예측도 0으로 잘라 성능이 좋아 보이게 하지 않았다.</li>
<li>열회수와 무관한 음수 외기온도는 정상적인 온도값으로 유지했다.</li>
<li>표본 평균인지 순간값인지 확인되지 않아 월간 에너지 적분, 5분 리샘플링, 유연성 평가를 수행하지 않았다.</li>
<li>MAE·RMSE·편향·R²·과소추정 95백분위/최댓값 및 날짜별 오차를 기록했다. 0 근처·음수 자료가 있어 MAPE는 사용하지 않았다.</li></ul>
<h2>6. 우리 모델에 대한 판단</h2>
<ul><li><strong>유지:</strong> NLR·Azure IT 생성, 현재 냉수식 냉각·냉수 TES·ESS 구조, COP·저장장치 사양 및 기존 계통검증 결과.</li>
<li><strong>우선 검토 후보:</strong> IT 냉각회로 펌프의 부하 의존성. TUD의 총 IT 대신 회로별 IT 배분과 온도·운전 조건이 관계를 설명하는지 추가 확인.</li>
<li><strong>적용 보류:</strong> K02 펌프와 열방출설비의 절대 계수. 열회수 영향·미계측 범위·운전 조건 차이를 먼저 해소해야 함.</li>
<li><strong>추가하지 않음:</strong> 지역난방, 열회수용 펌프·히트펌프, 온수 저장장치. 이번 진단에 사용한 HP 정보는 TUD를 설명하기 위한 것뿐임.</li></ul>
<p>이번 단계는 '적용 가능한 식이 반드시 나와야 하는 작업'이 아니라, 근거 없이 교체할 항목과 보완 후보를 구분하는 작업이다.
현재 결과는 냉각모델 전체 교체보다 IT 냉각회로 펌프에 분석을 좁히는 방향을 지지한다.</p>
<h2>부록: 입력 범위와 재현 자료</h2>{table(features)}
<p>원본 Excel, Step1 분류·집계 및 기존 AIDC 코드·설정·기준 출력의 SHA256이 분석 전후 동일한 것을 확인했다.
분석은 별도 실험 폴더에서 실행했으며 운영 모델에는 연결하지 않았다.</p><ul>{source_links}</ul>
</main></body></html>'''
    (OUT/"report_ko.html").write_text(html_text,encoding="utf-8")
    summary.to_csv(OUT/"summary_selected.csv",index=False,encoding="utf-8-sig")
    print(OUT/"report_ko.html")


if __name__=="__main__":
    main()
