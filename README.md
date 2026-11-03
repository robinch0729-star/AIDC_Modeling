# AIDC DFL–DOE Research

배전계통에 연계된 AI 데이터센터(AIDC)의 부하·불확실성 정보를 추정하고, 이를 DSO의 Dynamic Operating Envelope(DOE) 산정과 ESS–TES 기반 local dispatch에 활용하기 위한 연구 코드 저장소입니다.

## 코드 구조 정리 — 2026-10-22

현재 구현은 `src/aidc` 패키지 한 곳에서 관리합니다. 연구 수식·원본 설정·원본 데이터·기존 결과를 바꾸지 않고 파일 책임과 실행 경로를 정리했습니다. 기준점은 Git tag `pre-restructure-2026-10-22`입니다.

- 상세 구조와 실행법: [repository_structure.md](docs/repository_structure.md)
- 검증 범위와 결과: [refactor_validation.md](docs/refactor_validation.md)
- 실험 목록: `python -m aidc.common.experiment_runner list`
- 기존 `scripts/*.py` 명령과 옛 import 경로는 호환 진입점으로 유지합니다. 새 코드는 `aidc.*`를 사용합니다.
- NLR 분석 환경과 `.venv-grid`는 분리 유지합니다. 각 환경에서 프로젝트를 editable 설치해야 하며, 이번 정리에서는 기존 의존성 버전을 업그레이드하지 않았습니다.
- 다수 고객 OPF 기반 DSO 배분, DFL 학습, HILS는 아직 구현하지 않았습니다. 시나리오 상한 실험 및 단일 PCC의 AC 경계 탐색·저장장치 연결 검증을 이 기능들과 혼동하지 않습니다.

## 고정 instance 부하생성기 — 2026-10-27

- `configs/fixed_instance_profiles_v1.json`에 기존 등가 시설(Code 4,028개, Conversation 3,499개, 기준 요청 확대계수 K=1,232)을 고정합니다. 시나리오마다 `choose_design()`을 호출하거나 전력을 목표 평균으로 다시 정규화하지 않습니다.
- `src/aidc/workload/fixed_deployment.py`, `request_scenarios.py`, `profile_generator.py`, `profile_checks.py`가 설정 고정·요청 시나리오·기존 M3/R3 계산·검사를 분담합니다. 기존 기준 코드·파라미터·출력은 변경하지 않습니다.
- 두 서비스에 같은 요청량 배율 0.8/1.0/1.2를 적용합니다. 서비스별 1분 요청 총량을 누적 반올림(누적 오차 ≤ 0.5건)한 뒤 기존 `conditional_60s` 방식으로 분 내 요청을 재분배합니다. 기준 1.0배는 기존 요청열을 정확히 재현합니다.
- 1,438개 5분 구간의 평균 IT 전력은 각각 **16.833109 / 17.386792 / 17.888707 MW**, 최대 IT 전력은 **19.190682 / 20.119760 / 20.638929 MW**입니다. 사용한 잔차 seed는 20261006입니다.
- 기준 1초 요청·전력 배열은 기존 기준 결과와 값이 정확히 동일합니다. 5분 CSV 차이는 최대 약 3.6e-15 MW입니다. 에너지 보존·기존 파일 해시 보존 및 관련 52개 단위/회귀 테스트를 통과했습니다.
- 1 rps 미만은 기존 M3 수학적 확장/R3 경계값 사용으로 표시합니다. 100 rps 초과는 오류로 거부하며 입력을 자르지 않습니다. 30 rps는 시설 설계용 기준이지 처리용량/SLO 인증이 아닙니다.
- 이 세 프로파일은 같은 관측 기간의 **합성 요청량 수준 시나리오**입니다. 서로 다른 실측 기간도 아니고 DFL 학습·시험 분할도 아닙니다. 미래 DFL 데이터셋은 원본 시간 구간을 먼저 분할한 뒤 같은 구간의 변형을 같은 분할에 묶어야 합니다. 현재 시설 규모 산정은 전체 관측 구간을 사용한 사후 연구 설정입니다.
- 이번 실험에서는 냉각/PCC 재계산, ESS–TES 재최적화, 계통 검증을 실행하지 않았습니다. 기존 계통 역률 조건과 ESS 운전 후 P/Q 처리의 정합성은 별도로 확인해야 합니다.
- 결과: `outputs/fixed_instance_profiles_v1/report_ko.html`, `profiles_5min.csv`, `summary.json`, `request_and_it_profiles.png` 및 SVG. 재실행 시 기존 폴더 덮어쓰기는 거부합니다.

기존 NLR 환경에서 실행(실행 위치는 프로젝트 루트):

```powershell
& D:/DC_modeling/NLR_dataset/.venv/Scripts/python.exe -B -m aidc.common.experiment_runner run run_fixed_instance_profiles_v1 -- --output-dir outputs/fixed_instance_profiles_v1_rerun
```

## 시간가중 요청량 부하생성기 — 2026-10-27

- 기존 고정-instance 생성기의 확장이다. 시설·K·M3/R3는 그대로 두고, Azure 1분 요청 건수에 시간가중치를 적용한다. `configs/time_weighted_profiles_v1.json`은 해시가 고정된 기존 `fixed_instance_profiles_v1.json`을 참조한다.
- `src/aidc/workload/time_weighting.py`: 상수/UTC 일중/경과시간별 선형 가중치 생성, 서비스별 총량 정규화와 정확한 정수화. `request_scenarios.make_time_weighted_scenario()`가 두 서비스에 적용하고 기존 분 내 1초 재분배를 유지한다. `profile_checks.compare_profile_shape()`는 단순 크기 변화와 파형 변화를 구분한다.
- 정규화식은 `n'[s,t] = sum(n[s,:]) * w[t] * n[s,t] / sum(w[:] * n[s,:])`이다. `n`은 기존 K=1,232가 적용된 시설 규모 요청 건수다. 유리수 기반 누적 반올림으로 누적 오차 ≤0.5건, **서비스별 최종 오차 0건**을 유지한다.
- Code **16,424,152,976건**, Conversation **25,507,318,144건**을 네 시나리오 모두 정확히 보존한다. 전체 Code 비율 **39.169036%**는 유지하지만, 서비스별 정규화 계수가 달라 시간대별 원본 구성비까지 같지는 않다. 하루별 총량이 아니라 선택한 전체 약 5일 총량을 보존한다.
- 시나리오: 원본 재현 / 피크 강화(UTC 14–20시 원가중치 1.4) / 피크 완화(동일 시간 0.6) / 특정 구간 강화(경과 76–82시간 1.8). 제어점 사이는 선형 연결한다. 원가중치와 서비스별 실제 적용 배율은 별도로 저장한다.
- 결과 평균 IT 전력은 **17.386792 / 17.395945 / 17.315133 / 17.366212 MW**, 최대는 **20.119760 / 20.718038 / 18.684567 / 19.929359 MW**이다. 동일 요청 건수는 동일 전기에너지를 의미하지 않는다. 사후 전력 정규화는 하지 않았다.
- 이전 기준 1초 요청·M3·R3·전력 배열을 정확히 재현했다. 기존 입력/결과 37개 해시, 요청량/에너지 보존, 관련 77개 단위·회귀 테스트를 확인했다. 원본 데이터와 이전 결과는 덮어쓰지 않았다.
- 결과: `outputs/time_weighted_profiles_v1/report_ko.html`, `request_and_it_shapes.png` 및 SVG, `weights_and_effective_multipliers.png`, `profiles_5min.csv`, `weights_and_requests_1min.csv`, `summary.json`. `experiments/time_weighted_profiles_v1/verify.py`로 저장 파일을 다시 읽어 검사할 수 있다.
- 요청 패턴 변화 실험의 근거: [Hogade et al., IEEE TSUSC 2022, §7.3](https://doi.org/10.1109/TSUSC.2021.3086087). 실측 요청 기록의 시설 규모 조정 근거: [Wang et al., Applied Energy 2019, §6.2](https://doi.org/10.1016/j.apenergy.2019.05.107). 가중치의 시간대/폭과 총량 보존식은 우리 연구의 통제된 비교 조건이며, 두 논문의 알고리즘을 그대로 복제한 것은 아니다.
- 이는 외생 수요의 **오프라인 합성 시나리오**이며, 운영자가 실제 요청을 지연하는 IT 유연성·새 실측 기간·처리량/SLO 검증이 아니다. 원본 0건인 분에는 새 요청을 생성하지 않는다. DFL에는 원본 연속 구간을 먼저 분할한 뒤 구간 내부에서 가중치·정규화를 적용해야 한다. 현재 결과에 냉각/PCC/ESS–TES/계통 재계산은 포함되지 않는다.

프로젝트 루트에서 기존 NLR 환경으로 실행한다. 결과 폴더가 있으면 덮어쓰기를 거부하므로 재실행은 새 출력 경로를 지정한다.

```powershell
& D:/DC_modeling/NLR_dataset/.venv/Scripts/python.exe -B -m aidc.common.experiment_runner run run_time_weighted_profiles_v1 -- --output-dir outputs/time_weighted_profiles_v1_rerun
& D:/DC_modeling/NLR_dataset/.venv/Scripts/python.exe -B -m aidc.common.experiment_runner run verify_time_weighted_profiles_v1
```

## 배전계통 기준 및 시간가변 배경부하

### 대표 운전 조건 민감도 — 2026-10-28

- 기존 40 MVA 기준 계통은 그대로 유지합니다. `configs/ieee33_representative_conditions_v1.json`은 공급한도 40/32/31/30/29.5/29/28 MVA와 배경부하 100/105/110/120%를 **한 요인씩** 비교하는 별도 실험입니다. 원래 AIDC, ESS–TES, 전압·선로 파라미터는 바꾸지 않습니다.
- 공급한도 탐색 범위는 기존 계통 전체 무저장 최대 30.9575 MVA 주변에서 제약이 시작되는 지점을 확인하기 위해 정했습니다. 실제 변압기 정격 또는 문헌의 보편값이 아닙니다. 배경부하 배율은 기존 시계열 P와 Q에 함께 적용하며, 성장 예측이나 새 실측 자료가 아닙니다.
- `experiments/ieee33_representative_conditions_v1/study.py`는 1,438개 구간의 무저장 및 순간 최대 방전 AC 검사를 수행합니다. 최대 방전 검사는 SOC·재충전·지속시간을 무시하므로 실행 가능한 운전계획이 아닙니다.
- `detail.py`는 30/29.5 MVA 조건의 PCC 상한을 계산하고, 기존 NLR 환경의 기존 스케줄러로 ESS 단독·TES 단독·공동운전을 비교한 뒤 실제 P/Q AC 재검증을 수행합니다. 모델 커널과 에너지 최소화 목적함수는 그대로 사용합니다.
- `verify_screen.py`는 저장 결과 재계산과 별도 NR 조류해법 검사를 수행하고, `report.py`는 한국어 해석과 과학 그래프를 생성합니다. 결과는 `outputs/ieee33_representative_conditions_v1/`이며, 기존 실험 결과는 덮어쓰지 않습니다.
- `ess_only_diagnostic.py`는 TES가 없는 ESS 단독에서 Q가 시설 기준값으로 고정됨을 반영해 제한 구간만 재계산합니다. 공통 TES-Q 상한에서의 불가능을 물리적 불가능으로 오해하지 않기 위한 별도 검사입니다. 30 MVA는 ESS 단독 최적해와 1,438구간 AC 통과를 확인했습니다.
- 29.5 MVA에서는 무저장 공급제약 위반 **81구간(6.75 h) → 공동운전 후 0구간**입니다. 최대 PCC 감축 **1.531598 MW = ESS 1 MW + TES 0.531598 MW**이며, 최종 SOC는 모두 50%로 복원했습니다. 실제 최소 전압 0.954302 pu, 최대 선로 부하율 72.426%, 최대 상위 수전량 29.465142 MVA입니다. ESS 단독 또는 TES 단독 최대 출력 검사에서는 각각 7/12개 위반 구간이 남습니다.
- 29 MVA는 두 저장장치의 순간 최대 방전을 가정해도 4개 구간에서 공급제약 위반이 남습니다. 배경부하 +10%는 무저장 저전압 17구간에서 최대 방전 가정 후 15구간으로만 감소합니다. 해결되지 않는 경우도 기록하며, 이를 실제 실행 가능한 운전 결과로 표시하지 않습니다.
- 권장 실험 역할은 **40 MVA 정상 기준 유지 / 30 MVA 경미한 제약 / 29.5 MVA 공동운전 검증 / 29 MVA 대응 한계 / 배경부하 +10% 저전압 한계**입니다. 30/29.5 MVA의 공동운전 해는 최적해(status 0, MIP gap 0)지만, 에너지 손실·대기손실로 수전량은 무저장 대비 증가합니다. 경제적 이익 또는 DFL 성능 개선을 뜻하지 않습니다.
- 보수적 상한 아래 MILP 불가능은 완전한 AC 연계 운전의 불가능성 증명이 아닙니다. 원거리 저전압과 상위 공급 제약을 구분하며, 성공 사례뿐 아니라 해결되지 않는 조건도 보존합니다. 이 실험은 현재 기준 계통 변경, 경제성·DFL 검증 또는 설비 보강 결정이 아닙니다.

처음 실행할 때의 명령입니다. 이미 존재하는 계산 폴더는 안전을 위해 덮어쓰지 않습니다.

```powershell
& .venv-grid/Scripts/python.exe -B scripts/run_ieee33_representative_conditions_v1.py
& .venv-grid/Scripts/python.exe -B scripts/verify_ieee33_representative_conditions_v1.py
& .venv-grid/Scripts/python.exe -B scripts/detail_ieee33_representative_conditions_v1.py --head-mva 30
& .venv-grid/Scripts/python.exe -B scripts/detail_ieee33_representative_conditions_v1.py --head-mva 29.5
& .venv-grid/Scripts/python.exe -B experiments/ieee33_representative_conditions_v1/ess_only_diagnostic.py
& .venv-grid/Scripts/python.exe -B scripts/report_ieee33_representative_conditions_v1.py
```

### ESS Q=0 계통 상한–스케줄러 연결 — 2026-10-27

- 설정: `configs/ieee33_storage_coordination_v1.json`. 확정한 여유 보강 기준 계통과 기존 1,438개 5분 시설 입력만 사용합니다. 최소 보강 비교안과 새 부하생성기 프로파일은 이 실험에서 재실행하지 않습니다.
- `src/aidc/coordination/interface/storage_pq.py`: ESS를 제외한 시설(냉각·TES 전력 변화 포함)에만 역률 0.98을 적용합니다. `P_PCC=P_facility+P_ESS_charge−P_ESS_discharge`, `Q_PCC=P_facility·tan(acos(0.98))`, `Q_ESS=0`입니다.
- `src/aidc/coordination/dso/storage_limits.py`: TES 정격·냉동기 여유용량으로 구한 Q 범위의 상단에서 P 경계를 탐색하고, 수치 여유 0.001 MW를 차감합니다. P/Q 표본 격자를 검사한 후 시간별 상한을 내보냅니다. SOC를 무시한 Q 범위는 순간 외곽 범위이며 다기간 유연성 제공량이 아닙니다.
- 이 방법은 **유한 표본 검사에 근거한 보수적 상한 후보**이지 연속 P/Q 영역 전체의 수학적 증명이나 새로운 AIDC 증설 용량 인증이 아닙니다. 실제 스케줄의 모든 P/Q를 다시 AC 계산한 뒤에만 연결 검증 결과를 인정합니다. 수치 여유를 예측오차·설계 안전여유로 해석하지 않습니다.
- 기존 ESS–TES 커널과 설비 사양·효율·종료 SOC·에너지 최소화 목적함수는 변경하지 않습니다. `experiments/ieee33_storage_coordination_v1/run.py`에서 계통을 계산하고 `dispatch.py`를 기존 NLR 환경으로 실행합니다. `.venv-grid`와 NLR 환경은 합치거나 업그레이드하지 않습니다.
- 결과 경로: `outputs/ieee33_storage_coordination_v1/`. `verification.json` 및 `readback_verification.json`의 `passed`를 확인합니다. 상한, 운전계획, AC 결과, P/Q 표본 검사, 독립 에너지수지 재계산, Newton–Raphson 교차검사, 원본 해시를 보존합니다. 새 출력 폴더가 비어 있지 않으면 실행은 덮어쓰기를 거부합니다.
- 시간별 상한이 부하보다 충분히 높으면 피크 저감을 위한 충·방전이 필요하지 않을 수 있습니다. 설치된 TES의 대기손실 보충은 피크 저감 방냉과 구분합니다. 가격·예측오차·롤링 제어·DFL·HIL·새 열동역학은 이번 연결 검증에 포함되지 않습니다.
- 이번 결과: 상한 **35.096–38.549 MW**, 최대 수요 **26.553 MW**, 같은 시각 상한 대비 최소 여유 **9.128 MW**. 최적해(status 0, MIP gap 0)에서 ESS 충·방전 및 TES 방냉은 0이며, TES 대기손실 0.479333 MWhth 보충을 위한 축냉 0.532593 MWhth만 수행했습니다. 추가 수전전력량 0.127139 MWh는 독립적으로 계산한 에너지 하한과 일치합니다.
- 실제 운전점 **1,438/1,438 구간 AC 검증 통과**: 전압 0.954100–1.040000 p.u., 최대 선로 부하율 76.096%, 최대 상위 공급 30.958 MVA. P/Q 격자 25,884점, NR 교차검사 72점, 관련 시험 63개, 보호 파일 107개 및 저장 결과 재검증을 통과했습니다. 이는 기준 프로파일 연결 검증이며 혼잡 완화 성능이 입증됐다는 의미는 아닙니다.

프로젝트 루트에서 실행합니다. 같은 결과 폴더가 이미 있으면 실행 명령에 `-- --output-dir outputs/새_실험명`을 지정하고, 검증·보고서 명령에도 동일한 경로를 전달합니다.

```powershell
& .venv-grid/Scripts/python.exe -B -m aidc.common.experiment_runner run run_ieee33_storage_coordination_v1
& .venv-grid/Scripts/python.exe -B -m aidc.common.experiment_runner run verify_ieee33_storage_coordination_v1
& .venv-grid/Scripts/python.exe -B -m aidc.common.experiment_runner run report_ieee33_storage_coordination_v1
```

### 이전 시설 역률 고정 조건부 경계 — 2026-10-27

- 선택한 5일의 **배경부하 최대 합계 3.715 MW**를 기본 시나리오로 채택합니다. 기간 평균 유지/위상 이동 실험은 비교 이력으로 남깁니다. 연간 실측 최대부하로 해석하지 않습니다.
- 새 설정: `configs/ieee33_pcc_limits_v1.json`. 기존 계통·시설·저장장치 설정 및 과거 결과는 보존합니다.
- `aidc.grid.pcc_capacity`와 `aidc.coordination.dso.pcc_limits`에서 시점별 AC 허용 경계를 계산합니다. 첫 구현은 시설 역률 0.98 조건부 경계이며, ESS의 Q=0 조건을 반영한 별도 운전점 검증을 수행합니다.
- **전체 P-Q DOE, OPF 배분, 새 ESS–TES 최적화는 아닙니다.** 고정 시설 역률 상한을 ESS 운전 후 순수전전력의 역률 제약으로 오해하지 않도록 `scheduler_ready=false`를 기록합니다.
- 실행: `.venv-grid/Scripts/python.exe -B -m aidc.common.experiment_runner run run_ieee33_pcc_limits_v1`
- 보고서: `.venv-grid/Scripts/python.exe -B -m aidc.common.experiment_runner run report_ieee33_pcc_limits_v1`
- 새 결과: `outputs/ieee33_pcc_limits_v1/report_ko.html`. 재실행 시 기존 결과를 덮어쓰지 않으며 `--output-dir`로 새 경로를 지정합니다.

### 이전 계통 선정·시변 배경부하 비교 기록

- 주 테스트베드 계열은 기존 계획의 **Modified IEEE 33-bus**입니다. SimBench **계통** 검토는 대안 이력으로 보존하며, 이번 단계에서는 SimBench의 **부하 시간 형태만** 별도로 차용합니다.
- 사용자 선택 전압은 **12.66 kV**입니다. 원형 공급선로와 전원 1.0 p.u.에서는 현재 AIDC 규모를 연결할 때 전압·전류 제약을 만족하지 못했습니다. 이전 33 kV 후보는 비교 이력으로만 보존합니다.
- 사용자가 **여유 보강안을 기준 계통, 최소 보강안을 비교 시나리오**로 확정했습니다. 현재 정의는 `configs/ieee33_operating_reference_v1.json`, 상태 구분은 `configs/grid_testbed_registry.json`이 우선합니다. 이전 `selected_candidates.json`의 확정 전 상태는 당시 기록으로 보존합니다. 연구 기준 확정이며 실제 접속설계 승인은 아닙니다.
- Bus 1–2만 변경하고 전원 전압을 1.04 p.u.로 고정합니다. 기준 계통의 등가 R/X는 **0.021333/0.0396 Ω**, C는 **1170 nF**, 허용전류는 **1.785 kA**입니다. 비교 계통은 **0.0215/0.0558 Ω**, **980 nF**, **1.524 kA**입니다. 제조사 자료·1 km 가정·병렬회선의 원래 선정 근거는 이전 보고서에 보존합니다. 기준 계통에 −10% 정격 저감을 몰래 적용하지 않고 별도 민감도로 구분합니다.
- 공칭전압, 나머지 선로 R/X, 기존 시설 PCC 프로파일, ESS–TES 사양·스케줄을 유지합니다. 나머지 선로 600 A 및 상위 공급한계 40 MVA는 연구 가정이며, 40 MVA는 모델링된 변압기 정격이 아닙니다.
- 결과는 `outputs/ieee33_reinforcement_v1/report_ko.html`에 있습니다. AIDC 연결 상태로 후보를 선정하고, 1,438개 5분 운전점·충전 전력 포락선·AIDC 정지 및 경부하를 검사했습니다. 포락선은 지속 가능한 SOC 스케줄이 아닙니다.
- ‘최소’는 변경 구간 수 → 회선 수 → 단면적 → 전원 전압의 사전 선정 규칙에 따른 제한된 후보군 최소입니다. 실제 시공·보호·N−1 설계, 전역 최소비용, DOE 및 새로운 계통 연계 저장장치 최적화 결과를 의미하지 않습니다.
- 시간가변 배경부하는 `configs/ieee33_time_varying_background_v1.json`으로 별도 정의합니다. SimBench **1-MV-urban--0-sw의 수요 형태만** 차용하며 계통은 IEEE33을 유지합니다. 2016년 5월 둘째 일요일부터 5일의 15분 자료를 5분 유지값으로 변환하여 기존 AIDC 1,438구간과 연결합니다. 실제 동시·동일지역 계측이 아닌 합성 결합 시나리오입니다.
- 기존 배경 P/Q의 **기간 평균 유지**, **기간 최대 유지**, **평균 유지 + 6시간 상대 이동**을 사전 정의하여 비교합니다. 모든 기존 모선에 동일 계수를 적용하고 AIDC는 제외합니다. 기존 모선별 비중·역률은 유지하지만 실제 공간적 다양성이나 독립적인 5분 변동은 재현하지 않습니다.
- 결과 및 자료 출처는 `outputs/ieee33_time_varying_background_v1/report_ko.html`에 기록합니다. 시간가변 조건에서의 실패는 그대로 보고하며 전압·정격·저장장치를 자동 재조정하지 않습니다. 기존 25.5 MW 스케줄 재생은 새로운 DOE·운전 최적화가 아닙니다.

재현 명령(기존 NLR 환경과 분리된 `.venv-grid` 사용):

```powershell
& .venv-grid/Scripts/python.exe scripts/assess_ieee33_time_varying_background_v1.py
& .venv-grid/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/grid/test_ieee33_time_varying_background_v1.py --junitxml=outputs/ieee33_time_varying_background_v1/test_results.xml
& .venv-grid/Scripts/python.exe scripts/report_ieee33_time_varying_background_v1.py
```

이전 정적 보강 후보 검토의 재현 명령(확정 전 이력만 재생):

```powershell
& .venv-grid/Scripts/python.exe scripts/screen_ieee33_reinforcement_v1.py
& .venv-grid/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/grid/test_ieee33_reinforcement_v1.py --junitxml=outputs/ieee33_reinforcement_v1/test_results.xml
& .venv-grid/Scripts/python.exe scripts/report_ieee33_reinforcement_v1.py
```

## 연구 프레임워크 (구현 완료 목록이 아닌 목표 구조)

```text
AIDC gray-box 모델 및 NLR workload
→ DFL 기반 부하·불확실성 정보추정
→ AIDC가 추정정보를 DSO에 전달
→ DSO OPF 기반 PCC import DOE 할당
→ Energy Router의 ESS–TES local dispatch
→ OPAL-RT 기반 DOE 지령추종 검증
```

현재까지 **NLR 데이터셋 탐색·특성추출, online-inference 정상상태 수식 비교,
M3 residual·OU innovation 진단, MAD-free R1/R2/R3 validation 비교 및 고율
holdout benchmark**를 완료했습니다. 빠른 ramp와 비정규 변동 재현을 목적으로
R3 Jump-OU를 고정했으며, Train+Validation 재보정 파라미터를 사용하는 최종
M3+R3 IT 부하 프로파일 생성기를 구현했습니다.

## 디렉터리 구조

```text
aidc-dfl-doe-research/
├─ pyproject.toml       # 설치 가능한 단일 Python 패키지
├─ src/aidc/
│  ├─ workload/        # NLR/Azure 처리, 요청·IT 부하 모델
│  ├─ facility/        # 냉각·TES·PCC 물리 계산 및 유연성
│  ├─ grid/            # 배전계통 구성·조류계산·제약 검증
│  ├─ coordination/    # ESS–TES 스케줄러·입출력 규약
│  └─ common/          # 경로·I/O·공용 지표·실험 실행기
├─ experiments/        # 연구 단계별 실행·진단·보고서 코드와 registry
├─ configs/            # 기존 연구 설정 보존 + data_paths.json
├─ tests/              # workload/facility/coordination/grid/common
├─ scripts/            # 기존 명령 호환용 얇은 진입점
├─ notebooks/          # 탐색·시각화 (설치한 패키지 사용)
├─ docs/               # 구조·사용법·검증 기록
├─ data/               # 로컬 자료, 이동하지 않음
├─ outputs/            # 기존 결과, 이동하지 않음; Git 제외
└─ requirements*.txt   # 환경별 의존성 및 기존 환경 snapshot
```

## 데이터셋

NLR 데이터셋은 용량과 원본 이력 보존 문제로 이 저장소에 포함하지 않습니다. 기본 로컬 위치는 다음과 같습니다.

```text
D:\DC_modeling\NLR_dataset
```

코드는 원본 데이터를 수정하지 않고 읽기 전용으로 사용하며, 전처리 데이터와 분석 결과는 별도 출력 폴더에 저장하는 것을 원칙으로 합니다.

기본 데이터 위치는 `configs/data_paths.json`에서 관리합니다. 다른 PC에서는 이 파일 또는 `AIDC_NLR_DATASET_ROOT` / `AIDC_AZURE_DATASET_ROOT` 환경변수로 지정할 수 있습니다. Git clone만으로 데이터와 이미 생성된 모델 산출물이 복구되지는 않습니다.

## Python 환경

Python 3.12 사용을 권장합니다.

```powershell
cd D:\DC_modeling\aidc-dfl-doe-research

py -V:3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

설치 확인:

```powershell
python -c "import numpy, pandas, pyarrow, scipy; print('Environment ready')"
```

## 개발 진행 현황

1. NLR 폴더·파일 메타데이터 인덱싱 — 완료
2. 스키마, 시간축, 단위 및 결측치 점검 — 완료
3. workload 유형별 시계열 정규화와 특성 추출 — 완료
4. condition-aware split과 정상상태 M1–M3 비교 — 완료
5. M3 residual·OU innovation 구조 진단 — 완료
6. MAD-free R1 white noise / R2 OU / R3 Jump-OU validation 비교 — 완료
7. 목적 기반 R3 고정 및 81–100 request/s 고율 benchmark — 완료
8. 재보정된 M3와 고정 R3 기반 node-level IT profile generator — 완료
9. NLR [3] DIPLOEE 흐름 기반 bottom-up facility IT 합산 — 완료
10. 냉각·UPS·보조부하 결합 및 AIDC PCC 운전 모델, 가상 PCC 상한 하 ESS–TES 스케줄링 — 구현; 개별 가정과 적용 범위는 해당 설정·보고서 참조
11. DFL 기반 정보추정과 DSO OPF–DOE 연계 — 예정

신규 residual 진단·선정 절차는
`notebooks/08a_nlr_residual_diagnostics.ipynb`와
`notebooks/08b_nlr_residual_model_selection.ipynb`에 있습니다. 기존
`08_nlr_residual_model_comparison.ipynb`와 `09_nlr_workload_aggregation.ipynb`는
MAD 기반 R3를 사용한 구버전 산출물이므로 최종 결과로 사용하지 않습니다.
현재 집합화 절차는 `notebooks/09_nlr_workload_aggregation_v2.ipynb`에 있으며,
출처가 불명확한 `sqrt(rho)` 식 대신 equivalent workload-group profile의 직접
가중합과 명시적인 독립·부분동기·완전동기 시나리오를 사용합니다.

## 기존 equivalent M3+R3 IT profile generator

다음 예시는 `InstructCoder`, 90 request/s 조건에서 평균 20 MW의 equivalent IT
부하 시나리오 100개를 생성합니다.

```powershell
python scripts\generate_final_it_profiles.py `
  --prompt-dataset InstructCoder `
  --request-rate 90 `
  --scenario-count 100 `
  --duration-s 180 `
  --interval-s 0.1 `
  --seed 42 `
  --target-it-mean-mw 20 `
  --output-dir outputs\final_it_profile_generator\InstructCoder_90rps_20MW
```

출력에는 long/wide CSV, MATLAB/Simulink용 `it_profiles.mat`, 생성 설정,
파라미터 snapshot, 그림 및 방법론 보고서가 포함됩니다. R3는 0.1초 간격에서
보정되었으므로 현재 생성기도 `--interval-s 0.1`만 허용합니다. 20 MW scaling은
냉각·UPS·보조부하가 제외된 equivalent IT 부하이며 PCC 총부하가 아닙니다.
현재 facility 결과에는 이 단순 MW 배율 확대를 사용하지 않습니다.

## NLR [3] 기반 bottom-up facility IT 합산

다음 실행은 평균 PCC 20 MW와 PUE 1.15를 향후 완성 AIDC의 목표로 두고,
그 직전 단계인 평균 약 17.39 MW의 IT 부하를 node 단위로 합산합니다.

```powershell
python scripts\run_nlr_bottom_up_facility.py `
  --target-pcc-mean-mw 20 `
  --pue 1.15 `
  --target-utilization 0.8 `
  --duration-min 15 `
  --output-dir outputs\nlr_bottom_up_facility_17mw_it
```

구조는 `[3]`의 request 분배, model-instance 수 결정, node pool 할당,
incomplete request 및 idle node 집계를 따릅니다. 단, 논문의 empirical
`P(request-rate)` 할당 블록을 본 연구의 M3+R3 node generator로 교체했습니다.
PUE는 평균 IT 목표를 계산할 때만 사용하며 순간 IT 전력에 곱하지 않습니다.

## 현재 배전 테스트베드: IEEE 33-bus, 12.66 kV

사용자 선택에 따라 원형 전압 12.66 kV를 유지합니다. 현재 설정은
`configs/ieee33_1266kv_screen_v1.json`, 전체 경로 등록은
`configs/grid_testbed_registry.json`에 있습니다. 앞선 33 kV 후보와 결과는
비교 이력으로 보존하며 현재 선택 조건으로 사용하지 않습니다.

```powershell
.\.venv-grid\Scripts\python.exe -B scripts\screen_ieee33_1266kv_v1.py
.\.venv-grid\Scripts\python.exe -B -m pytest tests\grid\test_ieee33_1266kv_v1.py -q --junitxml=outputs\ieee33_1266kv_screen_v1\test_results.xml
.\.venv-grid\Scripts\python.exe -B scripts\report_ieee33_1266kv_v1.py
```

기존 AIDC/ESS/TES를 변경하지 않은 1,438개 5분 운전점 검토입니다.
원형 배경부하부터 0.95 p.u. 연구 하한에 미달하고, 20 MW대 AIDC는 기존
합성 선로 한계 600 A를 초과합니다. 기준운전 부적합 시 정적 수용량은
null이며 0 MW나 DOE로 해석하지 않습니다. 기존 공동운전 계획 재생은
계통 기반 재최적화가 아닙니다. 이후 부하 규모·공급 구조·기준 운전 조건의
정합성을 결정해야 합니다. 보고서는 `outputs/ieee33_1266kv_screen_v1/report_ko.html`입니다.

## Git 운용 원칙

- 원본 NLR 데이터, 가상환경, 모델 checkpoint 및 자동 생성 결과는 커밋하지 않습니다.
- 코드, 설정 예시, 작은 검증용 샘플 및 재현 가능한 분석 절차만 버전 관리합니다.
- 기능 단위 브랜치와 명확한 commit message를 사용합니다.

첫 개발 브랜치 예시:

```powershell
git switch -c feature/nlr-feature-extraction
```
