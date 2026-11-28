# 32 MVA: 기본요금을 고려한 ESS–TES 경제운전

**질문:** 같은 데이터센터·같은 배전망에서, 이미 시간대별 전기요금과 배터리 열화비를 최소화한 운전계획에 한전 기본요금까지 고려하면 절감액이 얼마나 달라지는가?

## 비교 기준과 기간

- 대조군: `outputs/cooling_economic_dispatch_wear21_v1/head_32/nominal/`의 확정 경제운전. 저장장치 미사용 또는 총 수전에너지 최소화 계획과의 비교가 아니다.
- 실험군: 대조군과 같은 IT·냉각 부하, PCC 상한, ESS 1 MW/4 MWh, TES 3 MWth/10 MWhth, 양 장치 초기·종료 SOC 50%. 보상·역송 수익은 없고 배터리 방전 AC 전력량에만 열화비 21원/kWh를 적용한다.
- 한국 요금시각으로 배치한 2026-05-10 00:05부터 05-14 23:50까지, 5분 간격 1,438개. 계량기에 맞춰 매시 00·15·30·45분에 시작하는 15분 단위로 PCC 수전 전력의 평균을 계산한다. 기존 5월 요금 달력에서 중간·최대부하에 해당하는 완전한 224개 블록만 월 기본요금 피크 후보이다. 미완전한 처음·끝 블록은 모두 경부하이며, 경부하를 포함한 모든 구간의 구입비와 계통·설비 제약은 유지한다.
- 32 MVA는 상위계통 피상전력 한도이다. 한전 고객의 계약전력·요금적용전력이 아니다.

## 기본요금과 상호 비교

연구에서 사용한 모의 계약은 일반용전력(을) 고압 A 선택Ⅲ, 기본요금 9,810원/kW·월이다. 새로운 목적함수는 `구매비 + ESS 열화비 + 기본요금`이다. 두 운전계획을 **동일한 요금표·동일한 외부 피크**로 각각 재정산한다.

- `F` (MW): 이번 운전으로 바꿀 수 없는 요금적용전력 하한. 약관에서 참조하는 과거 지정 월 피크, 모의기간 외 해당 검침월의 피크, 계약전력의 30% 중 최댓값을 가정한 것이다. 과거 월의 청구서에 적힌 피크가 언제나 그대로 넘어온다는 뜻이 아니다.
- `P15` (MW): 위 5일의 기본요금 대상 15분 평균 중 최댓값.
- 월 기본요금(원) = `9,810 × 1,000 × max(F, P15)`. 단가는 한 달에 한 번만 적용한다. 증분 목적함수에서는 동일한 상수인 `9,810 × 1,000 × F`를 생략할 수 있다.
- 기본요금 절감 = 기존 월 기본요금 − 새 월 기본요금. 기본요금 절감률의 분모는 **기존 월 기본요금**이다.
- 전기요금 절감 = 기본요금 절감 − 5일 전력량요금 증가. 순비용 절감 = 전기요금 절감 − 5일 ESS 열화비 증가. 열화는 한전에 납부하는 요금이 아닌 AIDC의 내부 비용이며, 수입도 보상금도 아니다.
- 5월 나머지 운전비 및 피크 실적을 측정한 것은 아니다. 각 행은 나머지 기간 운전이 같고 해당 `F`가 유지된다는 **조건부** 비교다. 5일 절감액을 6배 또는 12배 하지 않는다. 실제 월 총 청구액 및 그 대비 절감률은 한 달 전체 계량자료·계약·부가 항목 없이는 확정할 수 없다.

## 근거

- [한전 기본공급약관 제68조: 요금적용전력](https://home.kepco.co.kr/kepco/front/html/CY/D/C/CYDCHP00108.html)
- [일반용(을) 요금표: 인천광역시교육청 2026년도 예산편성 기본지침](https://www.ice.go.kr/upload/people/na/bbs_1656/2025/11/eb415349116a398231afa18b853d3308.pdf)
- [KEPCO: 2026년 시간대 구분 개편·일반용(을) 6월 1일 시행](https://www.kepco.co.kr/KEPCO_FILE/html/2026_08/issue.html). 이 실험은 변경 이후가 아니라 기존 모델의 5월 연구용 요금 시각과 비교한다.

## 재현 및 결과

기존 산출물은 덮어쓰지 않는다. 프로젝트 루트에서 다음 순서로 새 디렉터리에 재현할 수 있다.

```powershell
.venv-grid\Scripts\python.exe experiments/cooling_billing_peak_wear21_v1/run.py --out outputs/peak_billing_replica
.venv-grid\Scripts\python.exe experiments/cooling_billing_peak_wear21_v1/audit.py --out outputs/peak_billing_replica
.venv-grid\Scripts\python.exe experiments/cooling_billing_peak_wear21_v1/report.py outputs/peak_billing_replica
```

이번 계산의 [한글 결과표](../../outputs/cooling_billing_peak_wear21_v1/results_ko.md), [전체 비용 내역](../../outputs/cooling_billing_peak_wear21_v1/comparison.csv), [독립 재계량·검증 결과](../../outputs/cooling_billing_peak_wear21_v1/independent_recheck.json).
