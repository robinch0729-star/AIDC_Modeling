# 구조 변경 검증 기록 — 2026-10-22

## 범위와 기준점

- 저장소: `aidc-dfl-doe-research`
- 변경 전 Git tag: `pre-restructure-2026-10-22`
- 변경 전 코드 snapshot: `38a793e30294f8fb4dde792b2c126b36273644ac`
- 원격 초기 이력을 포함한 변경 시작 HEAD: `2cfcea717a6e8e0c668783820b780c927e2727e6`
- 목적: 폴더 책임 분리, 단일 패키지 설치, runner/모델 분리, 경로 의존성 제거.
- 제외: 연구 방정식·물리 사양·효율·SOC·COP·부하 크기·계통 파라미터 변경, 새 DSO/DFL/HILS 구현, 기존 결과 재생성.

## 1. 기존 자료 보존

변경 전 확보한 파일별 SHA256와 파일 크기로 변경 후 다시 비교했습니다.

| 대상 | 기존 파일 수 | 전체 크기 (bytes) | 변경/누락 |
|---|---:|---:|---:|
| outputs | 725 | 444,243,265 | 0 |
| 저장소 내부 data | 15 | 1,828,043,775 | 0 |
| 기존 configs | 17 | 71,716 | 0 |
| 합계 | 757 | 2,272,358,756 | 0 |

새 config는 데이터 위치만 정의하는 `configs/data_paths.json`입니다. 저장소 외부 NLR 원본 데이터는 이동·수정하지 않았으며, 위 757개 전체 해시 집계에는 포함하지 않습니다. 기존 source hash가 들어 있는 결과 manifest도 당시 이력 그대로 보존했습니다.

## 2. 계산 구현 비교

- 기존 workload/facility/coordination 코드의 함수·클래스 정의 424개를 새 위치와 AST로 비교했습니다.
- 421개는 import 구문을 제외한 정의가 동일합니다.
- 나머지 3개(`run_high_rate_benchmark`, `run_fluctuation_validation`, `run_validation`)는 공통 데이터 경로 조회와 소스 provenance 경로만 변경했습니다. 수치 계산식은 변경하지 않았습니다.
- grid로 추출한 함수·클래스 정의 43개도 import를 제외한 AST가 동일합니다.
- 총 467개 정의의 계산 구현을 확인했습니다. 이 검사는 전체 프로그램의 형식적 동등성 증명은 아니므로 아래 회귀시험과 함께 사용했습니다.
- 공용 I/O, cap metrics, reporting table, ESS–TES solve 어댑터, synthetic cap 계산을 추출하면서 기존 구현을 유지했습니다. v1의 원래 dtype 동작과 v2/v3의 float 정규화를 구분해 보존했습니다.
- 이전 호환 경로 48개에서 새 모듈과 동일한 module 객체를 반환하는 것을 확인했습니다. 옛 `aidc_facility.__init__` 공개 API도 유지합니다.

## 3. 회귀시험

| 검증 | 결과 |
|---|---|
| 기준 tag의 핵심 IT/PCC/TES/ESS 시험을 메모리에서 실행 | 101 passed |
| 이동 후 동일 핵심 시험 | 101 passed |
| 최종 NLR 환경: 기존 비계통 274개 + 새 구조 18개 | 292 passed |
| 최종 grid 환경: 기존 계통 시험 | 67 passed |
| 최종 합계 | 359 passed |
| 기존 unittest TES 패턴 검색 | 91개 실행, 통과 |
| 기존 시험 보존 | 43개 파일, 321개 시험 함수 정의 누락 없음 |

pytest의 parameterization으로 시험 함수 정의 수와 실행 case 수는 다릅니다. 위 101개와 91개는 전체 359개에 포함되는 부분집합이므로 별도로 더하지 않습니다.

실행 명령:

```powershell
& D:\DC_modeling\NLR_dataset\.venv\Scripts\python.exe -B -m pytest tests --ignore=tests/grid -q -p no:cacheprovider
& .venv-grid/Scripts/python.exe -B -m pytest tests/grid -q -p no:cacheprovider
& D:\DC_modeling\NLR_dataset\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_*tes*.py' -q
```

`PYTHONPATH`를 주입하지 않고 기존 두 환경에 설치한 editable 패키지를 사용했습니다. 새 패키지를 설치했으나 numpy/scipy/matplotlib/pandapower 등 기존 의존성을 업그레이드하지 않았습니다. 당시 버전은 `requirements-nlr.lock.txt`, `requirements-grid.lock.txt`에 기록했습니다.

계통 시험의 기존 pandas `None/NaN` 비교 FutureWarning 22건은 남아 있으며, 이번 변경의 실패로 처리하지 않았습니다. 처음 sandbox 안에서 발생한 임시폴더 생성 권한 오류는 같은 시험을 임시파일 생성이 가능한 실행 환경에서 다시 실행해 해소했습니다. 연구 결과 파일을 수정해서 시험을 통과시키지 않았습니다.

## 4. 실행 경로 검증과 수정한 회귀

- 55개 실험 구현을 40개 연구별 폴더로 이동하고, 4개 계통 core 진입점을 포함해 registry 59개를 구성했습니다.
- 역할에 맞는 NLR/grid 환경에서 전체 registry 항목 import가 성공했습니다. 연구 본실험의 main은 실행하지 않았습니다.
- 신규 CLI `list`, 신규 `run ... -- --help`, 기존 script `--help` 동작을 확인했습니다. 신·구 help 출력이 같습니다.
- registry 파일 경로 존재성, 잘못된 ID의 거부, 캐시 import, 인수 전달, 예외 시 `sys.argv` 복원, 다른 작업 폴더에서의 import/CLI 동작을 시험했습니다.
- Python 소스와 노트북 code cell을 구문 분석했습니다. src/aidc·scripts·experiments의 수동 `sys.path.insert/append`가 없음을 확인했습니다.
- 테스트를 하위 폴더로 이동한 뒤 기존 `unittest discover`가 0개를 수집하는 회귀를 발견했습니다. 테스트 패키지 marker와 상대 helper import를 추가해 91개가 다시 수집·통과하도록 수정했습니다.
- 과거 manifest의 Windows `scripts\\...` 경로를 `scripts/...` 제외 조건이 인식하지 못하는 기존 검사 문제를 수정했습니다. source wrapper는 과거 구현 hash와 같을 수 없으므로 원래 의도대로 코드 파일을 제외하고, 실제 연구 입력 hash는 엄격히 유지합니다. 옛 코드 hash는 기준 tag에서 확인할 수 있습니다.

## 5. 이 검증이 의미하지 않는 것

- 새 비용함수·용량선정·제어 알고리즘의 성능 향상 결과가 아닙니다.
- 저장장치 최적화 전체 장기 실험을 다시 실행해 매 시각 스케줄이 같음을 확인한 것은 아닙니다. 기존 결과는 보존하고, 작은 독립 accounting/constraint 시험과 함수 구현 비교를 수행했습니다.
- MILP의 time-limit feasible 해는 실행 시간에 따라 달라질 수 있으므로 이후 모델 변경 검증에는 solver status/MIP gap, 목적함수, 제약, 에너지수지를 함께 비교해야 합니다.
- 상세 탱크 모델과 현재 에너지 계획 모델을 새로운 폐루프로 연결하지 않았습니다.
- OPF/DOE·DFL·HILS 기능을 새로 구현했다고 해석하면 안 됩니다.
- 이번 구조 변경의 원격 commit/push는 수행하지 않았습니다. 로컬 변경을 검토 후 별도 버전으로 저장할 수 있습니다.
