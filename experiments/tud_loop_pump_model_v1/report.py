"""Korean evidence report for the isolated exploratory loop-pump study."""
from pathlib import Path
import html
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs"/HERE.name


def main():
    cfg=json.loads((HERE/"config.json").read_text(encoding="utf-8-sig"))
    score=pd.read_csv(OUT/"metrics.csv")
    support=pd.read_csv(OUT/"feature_support.csv")
    range_errors=pd.read_csv(OUT/"range_errors.csv")
    cancel=pd.read_csv(OUT/"error_cancellation.csv")
    quality=pd.read_csv(OUT/"channel_quality.csv")
    coeff=json.loads((OUT/"coefficients.json").read_text())
    audit=json.loads((OUT/"audit.json").read_text())
    labels={k:v["label_ko"] for k,v in cfg["models"].items()}
    groups={k:v["label_ko"] for k,v in cfg["groups"].items()}|{"total":"펌프 합계"}
    folds={"early":"3/13–18","middle":"3/19–24","late":"3/25–31"}
    def table(frame):
        return frame.to_html(index=False,border=0,float_format=lambda v:f"{v:.3f}",na_rep="—",escape=True)
    total=score.loc[score.group=="total",["fold","model","mae_kw","rmse_kw","bias_kw","r2","outside_count"]].copy()
    total["fold"]=total.fold.map(folds); total["model"]=total.model.map(labels)
    total.columns=["평가 구간","모델","MAE (kW)","RMSE (kW)","편향 (kW)","R²","입력범위 밖 기록"]
    late=score.loc[(score.fold=="late")&(score.model!="constant"),["group","model","mae_kw","rmse_kw","bias_kw","r2"]].copy()
    late["group"]=late.group.map(groups);late["model"]=late.model.map(labels)
    late.columns=["회로 묶음","모델","MAE (kW)","RMSE (kW)","편향 (kW)","R²"]
    c=cancel.loc[(cancel.fold=="late")&(cancel.model!="constant"),["model","sum_group_mae_kw","aggregate_mae_kw","error_cancellation_fraction"]].copy()
    c["model"]=c.model.map(labels); c["error_cancellation_fraction"]*=100
    c.columns=["모델","회로별 MAE 합 (kW)","합계 전력 MAE (kW)","오차 상쇄 비율 (%)"]
    sp=support.loc[(support.fold=="late")&(support.model=="assigned_it_temperature"),["group","feature","fit_min","fit_max","eval_min","eval_max","outside_count","eval_n"]].copy()
    sp["group"]=sp.group.map(groups)
    sp.columns=["회로 묶음","입력 (IT: MW, 온도: ℃)","추정 최솟값","추정 최댓값","평가 최솟값","평가 최댓값","범위 밖","전체"]
    rows=[]
    for fold,models in coeff.items():
        for key,m in models.items():
            name,group=key.split("/")
            if name not in ("assigned_it","assigned_it_temperature"):
                continue
            for feature,slope in m["slopes"].items():
                rows.append({"평가 구간":folds[fold],"회로 묶음":groups[group],"모델":labels[name],
                    "입력":feature,"기울기":slope,"단위":"kW/MW" if feature.endswith("_mw") else "kW/℃",
                    "표준화 설계행렬 조건수":m["condition_number"]})
    slopes=pd.DataFrame(rows)
    qp=quality.loc[quality.unit=="kW",["group","channel","mean","min","max","zero_count","negative_count","missing_count"]].copy()
    qp["group"]=qp.group.map(groups)
    qp.columns=["회로 묶음","계측 채널","평균 (kW)","최소","최대","0 기록","음수","누락"]
    ab=range_errors.loc[(range_errors.fold=="late")&(range_errors.group=="alpha_barnard")&(range_errors.model=="assigned_it"),["feature_range","n","mae_kw","bias_kw"]].copy()
    ab["feature_range"]=ab.feature_range.map({"inside":"추정 입력범위 안","outside":"추정 입력범위 밖"})
    ab.columns=["Alpha+Barnard 담당 IT 입력","기록 수","MAE (kW)","편향 (kW)"]
    source=(ROOT/cfg["source_workbook"]).resolve()
    model_source=(ROOT/cfg["mapping_evidence"]["source"]).resolve()
    channel_source=(ROOT/cfg["mapping_evidence"]["channel_groups_source"]).resolve()
    protected=len(audit["protected_files_sha256_after"])
    body=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TUD 냉각회로별 펌프 전력 분석</title><style>
body{{font-family:"Malgun Gothic",Arial,sans-serif;color:#183c4b;background:#f2f5f7;margin:0;line-height:1.75}}main{{max-width:1160px;background:white;margin:26px auto;padding:36px 44px 54px}}h1{{font-size:28px;line-height:1.35;margin:0 0 10px}}h2{{font-size:21px;border-bottom:1px solid #cdd8df;padding-bottom:8px;margin-top:34px}}h3{{font-size:17px;margin-top:26px}}p{{margin:10px 0}}.lead{{font-size:18px}}.note{{color:#607683;font-size:14px}}.box{{border-left:4px solid #d0803d;background:#faf7f1;padding:12px 17px;margin:20px 0}}.formula{{background:#f5f8fa;padding:12px 18px;font-family:Arial,sans-serif}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:14px 0}}th{{text-align:left;color:white;background:#254c5c;padding:9px 10px}}td{{padding:7px 10px;border-bottom:1px solid #e1e7eb}}td:not(:first-child){{text-align:right}}td:first-child{{text-align:left}}tbody tr:nth-child(even){{background:#f7f9fa}}.scroll{{overflow-x:auto}}img{{width:100%;height:auto;display:block;margin:18px 0}}a{{color:#236cab}}code{{font-family:Consolas,monospace;font-size:.9em}}ul{{padding-left:22px}}li{{margin-bottom:6px}}details{{margin:16px 0}}summary{{cursor:pointer;font-weight:bold}}.end{{border-top:1px solid #d5dfe4;margin-top:32px;padding-top:14px;color:#617886;font-size:13px}}@media(max-width:700px){{main{{padding:22px 16px;margin:0}}h1{{font-size:23px}}}}@media print{{body{{background:white}}main{{margin:0;padding:0}}h2{{break-after:avoid}}table,img{{break-inside:avoid}}}}
</style></head><body><main>
<h1>TUD 냉각회로별 펌프 전력 분석</h1>
<p class="lead">담당 IT 부하와 회로 온도를 반영해도 개선은 일정하지 않음. 합계 오차의 감소 일부는 회로 사이의 오차 상쇄에서 발생함.</p>
<p class="note">분석 범위: IT 냉각회로 펌프 8채널. 냉동기·공통 열방출계통·열회수 설비·ESS–TES 모델은 변경하지 않음.</p>
<div class="box"><strong>이번 결과의 지위</strong><br>2025년 3월 자료 전체는 앞선 분석에서 이미 확인했다. 이번 비교는 과거로 수식을 추정하고 뒤 날짜를 평가하는 <strong>탐색적 후속 분석</strong>이며, 새로운 미사용 데이터에 대한 검증이 아니다. 같은 시점의 실측 IT·온도로 펌프 전력을 설명하는 실험으로, 미래 부하 예측이나 제어 가능 유연성을 검증한 결과도 아니다.</div>
<h2>1. 펌프를 담당 IT 부하와 연결</h2>
<table><thead><tr><th>분석 묶음</th><th>IT 입력</th><th>펌프 전력 정답</th><th>온도 입력</th></tr></thead><tbody>
<tr><td>DLR</td><td>DLR 전력 1채널</td><td>KKR01+04의 펌프 4채널 합</td><td>KKR01·04 B08</td></tr>
<tr><td>Capella</td><td>Capella 전력 1채널</td><td>KKR02 펌프 2채널 합</td><td>KKR02 B08</td></tr>
<tr><td>Alpha+Barnard</td><td>Alpha+Barnard 전력 합</td><td>KKR03 펌프 2채널 합</td><td>KKR03 B08</td></tr></tbody></table>
<p>공개 TUD 모델의 연결 관계를 사용했다. DLR의 두 회로 사이 부하 배분은 별도 계측이 아니므로, 공개 모델의 0.497/0.503 배분 가정을 도입하지 않고 두 회로를 합쳤다. 이 묶음에는 온수 냉각과 측면 냉각 회로가 함께 포함된다. IT 전력은 W→MW로 변환하고, 펌프 전력은 원자료의 kW를 유지했다.</p>
<h2>2. 비교한 수식과 평가 구간</h2>
<div class="formula">일정값: P̂<sub>pump,g</sub> = a<sub>g</sub><br>
전체 IT 부하: P̂<sub>pump,g</sub> = a<sub>g</sub> + b<sub>g</sub>P<sub>IT,total</sub><br>
담당 IT 부하: P̂<sub>pump,g</sub> = a<sub>g</sub> + b<sub>g</sub>P<sub>IT,g</sub><br>
담당 IT+회로온도: P̂<sub>pump,g</sub> = a<sub>g</sub> + b<sub>g</sub>P<sub>IT,g</sub> + Σ<sub>j</sub>c<sub>g,j</sub>T<sub>g,j</sub><br>
합계 전력: P̂<sub>pump,total</sub> = Σ<sub>g</sub>P̂<sub>pump,g</sub></div>
<p>네 가지 구조를 미리 정하고 절편을 포함한 선형회귀로 비교했다. 입력 표준화와 계수 추정은 각 구간의 앞선 자료만 사용했다. 출력의 음수 절단, 이상값 삭제, 시간 재표본화는 하지 않았다. 전체 IT를 공통 설명변수로 쓰는 회로별 모델의 합은 기존 합계 모델과 일치하는지도 검증했다.</p>
<table><thead><tr><th>구간</th><th>수식 추정</th><th>평가</th><th>평가 기록</th></tr></thead><tbody><tr><td>앞 구간</td><td>3/1–12</td><td>3/13–18</td><td>144개</td></tr><tr><td>중간 구간</td><td>3/1–18</td><td>3/19–24</td><td>144개</td></tr><tr><td>뒤 구간</td><td>3/1–24</td><td>3/25–31</td><td>168개</td></tr></tbody></table>
<h2>3. 전체 펌프 전력 결과</h2>
<img src="loop_model_comparison.png" alt="3개 평가 구간에서 네 모델의 합계 전력 MAE 비교">
<p>담당 IT를 사용하면 합계 MAE는 앞 구간에서 0.177→0.135 kW, 중간 구간에서 0.390→0.388 kW, 뒤 구간에서 0.392→0.336 kW로 바뀌었다. 온도까지 추가하면 각각 0.125, 0.260, 0.361 kW이다. <strong>온도 추가는 중간 구간에서 도움이 됐지만, 마지막 구간의 합계 성능은 담당 IT만 사용한 경우보다 나빠졌다.</strong></p>
<details><summary>전체 합계 지표</summary><div class="scroll">{table(total)}</div></details>
<h2>4. 합계 오차가 작아졌다고 회로별 모델이 좋아진 것은 아님</h2>
<p>마지막 구간에서 담당 IT 모델의 합계 MAE는 약 14% 줄었지만, <strong>회로별 MAE를 합한 값은 0.455→0.692 kW로 증가</strong>했다. DLR·Capella의 과대추정과 Alpha+Barnard의 과소추정이 부분적으로 상쇄됐다. 아래 비율은 이 수치적 상쇄를 보여주는 설명 지표이며, 실제 에너지 상쇄나 제어 효과를 뜻하지 않는다.</p>
<div class="formula">오차 상쇄 비율 = 1 − MAE(Σ<sub>g</sub>e<sub>g</sub>) / Σ<sub>g</sub>MAE(e<sub>g</sub>), &nbsp; e = 계산값 − 실측값</div>
{table(c)}
<p>합계 지표만 보면 개선으로 보이지만, 마지막 구간에서 담당 IT 모델의 상쇄 비율은 51.5%이다. 따라서 <strong>이번 결과로 기존 AIDC 펌프 모델을 교체하지 않는다.</strong></p>
<h3>회로별로 남은 문제</h3>
<img src="loop_profiles_late.png" alt="마지막 7일의 회로별 실측 펌프 전력과 세 모델 비교">
<ul><li><strong>DLR:</strong> 온도를 추가하면 마지막 구간 MAE가 0.199→0.124 kW로 줄었다. 다만 급격한 펌프 전력 변화는 설명하지 못한다. 계측 전력만으로 실제 펌프 전환이나 이상 여부를 확정할 수 없다.</li>
<li><strong>Capella:</strong> 담당 IT를 연결하고 온도를 추가할 때 MAE가 0.065→0.055→0.046 kW로 줄었다. 이 범위에서는 보완 후보로 의미가 있지만, 다른 기간·부하 범위에서도 검증해야 한다.</li>
<li><strong>Alpha+Barnard:</strong> 마지막 구간에서 담당 IT 모델의 MAE는 0.438 kW로 기존 전체 IT 기반 0.194 kW보다 커졌다. 온도를 추가해도 0.438 kW로 거의 같았다. 담당 IT 부하 141/168개가 추정 구간의 최솟값보다 낮아, 입력 범위 밖으로 식을 연장한 문제가 크다.</li></ul>
{table(ab)}
<p class="note">입력범위 안에서도 MAE가 0은 아니다. 범위 밖의 오차 증가가 전부 외삽 때문이라고 인과적으로 단정할 수는 없으며, 같은 시기에 바뀐 설비 운전 조건도 확인할 필요가 있다.</p>
<details><summary>마지막 구간의 회로별 지표</summary><div class="scroll">{table(late)}</div></details>
<h2>5. 입력 범위·계수·데이터 품질 점검</h2>
<p>담당 IT의 회귀 기울기는 세 구간 모두 양수이고, 온도 입력을 포함한 표준화 설계행렬의 조건수는 약 1.06–1.21로 큰 수치적 불안정은 보이지 않았다. 그러나 이는 물리적 정확성이나 다른 시설로의 적용 가능성을 보장하지 않는다. 온도 계수도 모두 양수지만, 온도는 설비 제어와 운전 상태의 결과일 수 있어 <strong>온도를 바꾸면 그 계수만큼 펌프 전력이 변한다는 인과적 의미로 사용하면 안 된다.</strong></p>
<p>모든 평가 모델에서 음수 전력 예측은 없었다. 사용한 IT·펌프·온도 채널에 누락값은 없고, 펌프 채널에 음수값도 없었다. 일부 펌프 채널은 대부분 작은 전력을 보이다가 큰 값이 나타난다. 이를 실제 운전 on/off나 전환 상태로 확정하거나 같은 채널의 전력으로 상태 변수를 만들어 정답을 설명하지 않았다.</p>
<details><summary>마지막 구간의 입력 범위</summary><div class="scroll">{table(sp)}</div></details>
<details><summary>세 구간의 담당 IT·온도 계수</summary><p class="note">출력: kW. IT 입력: MW, 온도: ℃. 절편·정규화 계수는 coefficients.json에 보존. 이 계수는 TUD 관측범위의 설명용이며 AIDC 적용값이 아님.</p><div class="scroll">{table(slopes)}</div></details>
<details><summary>펌프 채널 품질 요약</summary><div class="scroll">{table(qp)}</div></details>
<h2>6. 현재 연구에 반영할 결론</h2>
<ul><li>전체 IT 전력 하나로 모든 펌프를 설명하기보다, 담당 IT와 냉각회로를 연결하는 분석 방식은 유지할 가치가 있다.</li><li>이번 선형식은 회로·기간에 따라 성능이 달라지고, 특히 Alpha+Barnard의 낮은 부하 영역을 충분히 설명하지 못한다. 현 단계에서는 기준 냉각 모델의 교체나 20 MW AIDC로의 계수 확대를 승인하지 않는다.</li><li>유량, 환수온도, 회전수, 운전 명령·검증된 on/off 기록이 없어 물리적 펌프 모델과 제어 상태를 완전히 구분할 수 없다. 추가 계측이나 더 넓은 부하 범위의 데이터 확보가 우선이다.</li><li>추가 자료가 당장 없으면 담당 IT·온도 모델을 제한된 범위의 비교 후보로 보존하고, 기존 AIDC의 펌프 전력 가정을 유지한다. 냉동기 COP·TES·ESS·PCC 상한·계통 결과는 변경하지 않았다.</li></ul>
<h3>근거와 재현 자료</h3>
<ul><li><a href="{source.as_uri()}">TUD 원본 워크북</a>: 2025년 3월, 744개 시간 기록. 시간대와 구간 평균/순간값 의미는 아직 확인되지 않음.</li>
<li><a href="{model_source.as_uri()}">공개 TUD 모델 ZIHsim.jl</a>: 온도 입력 843–846행, IT→회로 연결 848–851행, DLR 배분 가정 893–894행. 이번에는 연결 관계만 참고하고 기존 적합계수·DLR 배분계수는 가져오지 않음.</li>
<li><a href="{channel_source.as_uri()}">인프라 에이전트 출력 채널</a>: 123–135행의 KKR 펌프 묶음.</li>
<li><a href="metrics.csv">평가 지표 CSV</a> · <a href="predictions.csv">시간별 실측·계산값</a> · <a href="feature_support.csv">입력 범위</a> · <a href="error_cancellation.csv">오차 상쇄 지표</a> · <a href="coefficients.json">수식 계수</a> · <a href="audit.json">보존·검증 기록</a></li></ul>
<p class="end">원본 워크북 SHA-256: <code>{html.escape(cfg['source_sha256'])}</code><br>기존 원본·모델·이전 결과 {protected}개 파일의 해시가 분석 전후 일치함. 원본 관측값 보존, 8개 펌프·4개 IT 채널 중복 없음, 합계 및 이전 기준모델 재현 확인.</p>
</main></body></html>'''
    (OUT/"report_ko.html").write_text(body,encoding="utf-8")
    print(OUT/"report_ko.html")


if __name__=="__main__":
    main()
