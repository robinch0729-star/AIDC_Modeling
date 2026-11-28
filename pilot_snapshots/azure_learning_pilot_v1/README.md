# Azure 학습 파일럿 — 본 학습 전 소스 스냅샷

이 디렉터리는 기존 작업공간에서 실행한 파일럿의 소스 사본이다. 파일럿을 이동하거나 수정한 것이 아니다. 원래 실행 순서와 입력 구분은 [기존 안내서](README_pilot.txt)를 참고한다.

원본은 `aidc-dfl-doe-research/`와 같은 상위 디렉터리(이하 `<workspace>`)를 전제로 `__file__`에서 경로를 계산한다. 아래 파일을 **원래 배치**에서 사용한다. 이 스냅샷 안에서 직접 실행하거나, Git clone만으로 데이터까지 복구할 수 있다고 가정하지 않는다.

| 보관 파일 | 원래 위치 (`<workspace>/` 기준) |
| --- | --- |
| `build_sets.py`, `train_forecast.py`, `dispatch_eval.py`, `package_and_check.py`, `README_pilot.txt` | `outputs/azure_learning_pilot_v1/` |
| `support/model_compare.py` | `outputs/azure_request_model_v1/model_compare.py` |
| `support/engine.py` | `outputs/azure_nlr_it_b_v1/engine.py` |
| `support/generate_it_28d.py` | `Chutes_dataset/generate_it_28d.py` (공유 계수 로더 사용) |

## 로컬 입력 식별값

아래는 후속 학습에서 같은 파일을 사용했는지 검증하기 위한 SHA-256이다. 파일 자체를 Git에 올리지는 않는다.

| `outputs/azure_learning_pilot_v1/` 아래 파일 | SHA-256 |
| --- | --- |
| `episodes.npz` | `8f8e37b3c5d7bb56f1a0a3fe62108c3269cf6c1e1ec2e9ba260ad01c6cb33c8c` |
| `profile_index.csv` | `b922b6dc93b9b5020745ae5b1febad3802f86f25c943f4bca3b0febeb630d3ea` |

원본 요청·측정 데이터, 중간 프로파일, 계수·입력 메타데이터, 계통·냉각 실험 출력, 가상환경 및 가중치는 이 스냅샷에 포함되지 않는다. 처음부터 재생성하려면 해당 자료와 선행 실험 산출물이 필요하다. 특히 `build_sets.py`는 `outputs/azure_nlr_it_b_v1/engine_metadata.json`의 소스 해시를 검증하고, `dispatch_eval.py`는 연구 저장소 안의 선행 계통·냉각 출력도 읽는다.
