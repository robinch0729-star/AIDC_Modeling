# 연구 코드 구조와 사용법

정리일: 2026-10-22. 구조 정리 전 기준점: `pre-restructure-2026-10-22`.

## 1. 무엇을 바꿨는가

연구 계산을 하나의 설치 가능한 `aidc` 패키지 아래 기능별로 나누었습니다. 실험 실행·보고서 생성은 `experiments`에, 공용 계산은 `src/aidc`에 둡니다. 원본 데이터와 이미 생성된 산출물, 기존 17개 JSON 설정의 수치·내용은 바꾸지 않았습니다.

```text
aidc-dfl-doe-research/
├─ pyproject.toml
├─ src/
│  ├─ aidc/                         ← 실제 구현을 수정하는 위치
│  │  ├─ workload/
│  │  │  ├─ nlr/                  # 원본 처리, 정상상태·잔차 모델, 진단
│  │  │  ├─ models/               # 정상상태 모델 정의
│  │  │  ├─ modeling/             # 요청률별 split
│  │  │  ├─ calibration/          # 보정
│  │  │  ├─ evaluation/           # 보정 결과 평가
│  │  │  └─ *.py                  # Azure 도착열, 배분, IT 합산, carryover
│  │  ├─ facility/                # PCC 경계, 냉각·TES 물리/에너지 계산
│  │  ├─ grid/                    # 계통 구성, AC 조류계산, 제약 평가
│  │  ├─ coordination/
│  │  │  ├─ aidc/                 # ESS–TES planning scheduler
│  │  │  ├─ interface/            # 현재 오프라인 입출력·단위·부호 규약
│  │  │  └─ scenario_caps.py      # 가상 실험 상한; DSO 알고리즘 아님
│  │  └─ common/                  # 경로, I/O, hash, 지표, 실험 실행기
│  └─ 기존 패키지들/                # 호환 alias만 유지; 구현 중복 없음
├─ experiments/
│  ├─ registry.json               # 실행 ID → 실제 파일 위치
│  ├─ it_5min_operating_baseline_v1/
│  ├─ ess_tes_pcc_scheduling_v3_eta90/
│  └─ <study>_vN/                 # 나머지 연구 단계별 실행·진단·보고서
├─ scripts/                        # 기존 실행 명령의 호환 진입점
├─ configs/                        # 기존 실험 설정 유지
│  └─ data_paths.json             # 외부 데이터 위치의 공통 기본값
├─ tests/
│  ├─ workload/
│  ├─ facility/
│  ├─ coordination/
│  ├─ grid/
│  └─ common/
├─ notebooks/                      # 설치한 aidc 패키지를 사용
├─ docs/
├─ data/                           # 로컬 데이터; 이동·변환하지 않음
├─ outputs/                        # 기존 산출물; 이동·재생성하지 않음
└─ requirements*.txt               # 환경별 요구사항과 snapshot
```

실험 폴더의 버전 이름은 실행·이력을 구분하는 이름입니다. 폴더 이름이 모델 재보정이나 새 연구 버전을 뜻하지는 않습니다. 정확한 실행 파일 위치는 `experiments/registry.json`이 기준입니다.

## 2. 모듈별 책임

| 모듈 | 담당 | 담당하지 않는 것 |
|---|---|---|
| `workload` | NLR/Azure 처리, IT 부하·도착열·집합화·관련 검증 | 냉각 저장장치 제어, 계통 제약 계산 |
| `facility` | IT→시설 PCC 계산 경계, 냉각/TES 에너지 계산, 유연성 환산 | DSO 결정, 예측모델 학습 |
| `grid` | 계통 구성·조류계산·전압/선로/공급한계 평가 | 아직 구현하지 않은 온라인 DOE 할당 |
| `coordination/aidc` | 주어진 PCC 상한 하 ESS–TES 운전계획 | 실제 통신, OPAL-RT 지령 전달 |
| `coordination/interface` | 현재 입력·출력·단위·부호·시간축 규약 | 구현되지 않은 메시지 시스템을 가장하는 코드 |
| `common` | 경로·파일 I/O·hash·공용 결과 지표·실험 로딩 | 설비 파라미터나 연구 수식을 임의로 변경 |
| `experiments` | 실험 조합, 시나리오 선택, 일회성 감사, 보고서 생성 | 다른 모듈의 유일한 공용 계산 구현을 숨겨두는 장소 |

냉각과 TES는 같은 `facility` 안에 두었습니다. ESS의 현재 에너지 상태식은 공동 스케줄러에 포함되어 있으며, 이번에 별도의 상세 ESS plant를 새로 만든 것은 아닙니다. DSO OPF, DFL/learning, HILS는 첫 실제 구현 시 하위 패키지를 추가합니다. 빈 폴더로 구현 상태를 과장하지 않습니다.

### 물리 모델과 계획 모델의 경계

- `facility/pcc_cooling_tes.py`의 상세 완전혼합 탱크 계산은 기존 후보 모델입니다.
- 현재 에너지 운전·스케줄링에 쓰이는 `tes_operating.py`, `tes_flexibility.py`, `coordination/aidc/*scheduler.py`의 경계와 식을 그대로 보존했습니다.
- 두 모델을 이번 정리에서 새 plant/planning 검증 루프로 연결하지 않았습니다.
- 기존 실험 config의 COP 등 수치는 그대로 두었습니다. 공통 설비 파라미터 상속 방식은 별도의 검증된 변경으로 도입할 수 있으며, 여기서는 실험 수치의 출처를 바꾸지 않았습니다.
- 현재 `scenario_caps.py`는 가상 PCC 상한 생성기입니다. 계통에서 계산한 DOE가 아닙니다. `coordination/interface/CONTRACT.md`에 현재 범위를 명시했습니다.

## 3. 코드·결과 분류 원칙

| 분류 | 예시/운용 방식 |
|---|---|
| 기준 모델·운전 | 현재 IT 5분 baseline, 4 MWh/eta90 ESS–TES, 확정 계통 설정을 각 config와 결과 manifest로 식별 |
| 현재 민감도·검증 | carryover, 요청 집계폭, 계통 배경부하·보강 비교; 사용 중인 검증 코드를 일괄 폐기하지 않음 |
| 과거 재현용 | 이전 규모·효율·시험계통 등 versioned 실험과 config를 그대로 유지 |
| 폐기 방법론 | MAD 기반 구 R3와 출처 불명 `sqrt(rho)` 집계는 최종 결과에 사용하지 않음; 혼합 파일 전체를 무조건 `legacy`로 이동하지 않음 |

과거 노트북 `08_nlr_residual_model_comparison.ipynb`, `09_nlr_workload_aggregation.ipynb`는 재현·비교용으로만 둡니다. 파일 이동만으로 수식의 유효성이나 현재 채택 상태를 바꾸지 않습니다. 기존 보고서의 옛 source path/hash는 당시 이력이며 덮어쓰지 않았습니다.

## 4. 환경 설치

현재 PC의 두 환경에 editable 패키지 설치를 완료했습니다. 기존 numpy/scipy/matplotlib/pandapower 등의 버전은 유지했습니다.

- NLR 분석: `D:\DC_modeling\NLR_dataset\.venv\Scripts\python.exe`
- 계통 분석: `D:\DC_modeling\aidc-dfl-doe-research\.venv-grid\Scripts\python.exe`
- `requirements-nlr.lock.txt`, `requirements-grid.lock.txt`: 정리 당시 설치된 패키지 snapshot. Windows/Python 3.12.10 환경 기록이며 타 OS의 완전한 재현을 보증하지 않습니다.
- `requirements.txt`, `requirements-grid.txt`: 기존 파일을 보존했습니다.

다른 PC에서 환경을 새로 만드는 예시:

```powershell
Set-Location D:\DC_modeling\aidc-dfl-doe-research
py -3.12 -m venv .venv
& .venv/Scripts/python.exe -m pip install -r requirements-nlr.lock.txt
& .venv/Scripts/python.exe -m pip install -e . --no-deps

py -3.12 -m venv .venv-grid
& .venv-grid/Scripts/python.exe -m pip install -r requirements-grid.lock.txt
& .venv-grid/Scripts/python.exe -m pip install -e . --no-deps
```

패키지 설치의 build backend에는 setuptools가 필요하며, 새 환경에서는 pip의 build isolation이 이를 준비할 수 있습니다. 인터넷이 없는 기존 환경에서는 별도로 준비된 editable wheel을 사용해야 합니다. 두 환경을 합치거나 `pip install -U`로 일괄 업그레이드하지 않습니다. `pyproject.toml`의 optional extras는 편의상 의존성 집합을 나타내며, 기존 환경의 정확한 버전 분리를 대신하지 않습니다.

## 5. 데이터 경로

`configs/data_paths.json`의 기본값:

```json
{
  "nlr": "../NLR_dataset",
  "azure": "data/raw/azure_inference_2024_full"
}
```

상대 경로는 현재 작업 폴더가 아니라 저장소 루트를 기준으로 해석합니다. 경로만 해석하며 디렉터리를 생성하거나 데이터를 내려받지 않습니다. 개별 실험의 명시적 CLI/config 입력은 유지됩니다. 필요하면 `AIDC_NLR_DATASET_ROOT`, `AIDC_AZURE_DATASET_ROOT`로 기본값을 덮어쓸 수 있습니다. 저장소가 표준 editable 위치가 아니면 `AIDC_PROJECT_ROOT`를 지정합니다.

일부 실험은 이전 단계의 `outputs/*.npz`, `*.json` 등을 입력으로 사용합니다. 따라서 Git clone만으로 전체 실험이 바로 실행되는 것은 아닙니다. 원본 자료와 필요한 상위 단계 산출물을 별도로 복구하거나, 각 단계의 재현 절차에 따라 생성해야 합니다.

## 6. 실험 실행

저장소 루트에서 활성화한 환경의 `python`을 사용합니다.

```powershell
# 읽기 전용 목록 조회
python -m aidc.common.experiment_runner list

# 옵션 확인만 수행
python -m aidc.common.experiment_runner run run_it_operating_baseline -- --help

# 기존 명령도 호환 진입점으로 유지
python scripts/run_it_operating_baseline.py --help
```

실제 실행은 동일 ID에 기존 인자를 전달합니다. 기존 runner의 출력 위치·덮어쓰기 정책도 보존했으므로, 과거 결과를 남기려면 각 실험의 출력 경로 옵션과 실행 조건을 확인한 뒤 새 실험 이름으로 실행해야 합니다. 이번 구조 변경 중에는 기존 산출물을 재생성하지 않았습니다.

Python에서 다른 실험의 재현용 reporting helper가 꼭 필요하면 `aidc.common.experiment_runner.load_experiment_module(ID)`로 registry의 경로를 사용합니다. 재사용할 계산 로직은 원칙적으로 `src/aidc`에 둡니다. `scripts` 폴더를 `sys.path`에 추가하지 않습니다.

## 7. 테스트

```powershell
& D:\DC_modeling\NLR_dataset\.venv\Scripts\python.exe -m pytest tests --ignore=tests/grid -q -p no:cacheprovider
& .venv-grid/Scripts/python.exe -m pytest tests/grid -q -p no:cacheprovider
```

계통 환경에서 NLR 전체 테스트를 실행하면 pyarrow 등 분석 전용 패키지가 없어 실패할 수 있습니다. 이는 의도된 환경 분리이므로 무조건 라이브러리를 추가해 합치지 않습니다. 임시파일 권한 문제는 모델 회귀와 구분해야 합니다.

## 8. 새 코드를 추가할 때

1. 수정하려는 역할의 canonical 모듈(`src/aidc/...`)을 편집합니다. 호환 alias 파일에 계산을 추가하지 않습니다.
2. 새 연구 시나리오는 새 config/실험 ID로 만들고, 기존 수치·결과는 유지합니다.
3. 재사용 계산은 src에, 실행·그림·보고서는 해당 실험 폴더에 둡니다.
4. 새 실험 실행 파일을 registry에 등록하고 단위·경계 테스트를 추가합니다.
5. MILP 시간 제한 해는 바이트 단위 hash만 비교하지 않고 목적함수, feasibility, 에너지수지, solver status/gap을 함께 검토합니다.

## 9. Git과 되돌리기

이번 구조 변경의 비교 기준은 `git diff pre-restructure-2026-10-22`입니다. 데이터·산출물은 Git 밖에 있으므로 이 tag는 코드·설정의 기준점이지 전체 데이터 백업이 아닙니다. 원본과 비교하려면 별도 clone/worktree에서 tag를 조회하는 방법을 권장합니다. 현재 작업 폴더에 무조건 `git reset --hard`를 실행하면 이후 변경이 사라질 수 있습니다.

## 10. 후속 기능 추가 — 2026-10-27

- `src/aidc/grid/pcc_capacity.py`: 재사용 가능한 단일 시점 조건부 AC 경계 탐색. 실패·미수렴·탐색 상한 도달을 분리합니다.
- `src/aidc/coordination/dso/pcc_limits.py`: 시간축과 배경부하를 검증하고 각 시점의 조건부 상한을 구성합니다. 첫 실제 DSO 측 오프라인 기능으로 추가했으며 OPF·통신 기능은 아닙니다.
- `experiments/ieee33_pcc_limits_v1/run.py`, `report.py`: 최대부하 유지 조건의 상한 산정, 기존 수요·운전점 비교, 그림·보고서 생성.
- `configs/ieee33_pcc_limits_v1.json`: 기존 설정을 참조하는 새 연구 단계입니다. 기존 평균 유지 실험의 설정이나 결과를 덮어쓰지 않습니다.
- `tests/grid/test_pcc_capacity.py`, `tests/coordination/test_pcc_limits.py`: 경계·상태·단위·시간축 검사.
- 기존 `coordination/aidc/ess_tes_scheduler.py`는 변경하지 않았습니다. 고정 시설 역률 상한은 ESS Q=0 모델의 일반적인 운전상한과 같지 않으며, 해당 연결은 후속 단계입니다.
