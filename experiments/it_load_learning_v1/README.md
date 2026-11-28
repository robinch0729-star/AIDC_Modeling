# AIDC IT 부하 본 학습 (v1)

파일럿과 분리한 본 학습 작업 폴더다. 이 체크포인트에서는 학습 코드를 실행하지 않았으며 신경망 가중치나 성능 결과가 없다.

- 출발점: [Azure 파일럿 소스 스냅샷](../../pilot_snapshots/azure_learning_pilot_v1/README.md). 기존 Ridge 비교 결과와 파일럿 코드는 이 폴더에서 덮어쓰지 않는다.
- 입력: 작업공간의 `outputs/azure_learning_pilot_v1/episodes.npz`와 `profile_index.csv`. 파일 식별값과 복원 경로는 스냅샷 설명서에 있다.
- 입찰 시점은 전날 정오다. 입력은 직전 24시간의 5분 IT 전력(288개), 정답은 앞으로 36시간의 5분 IT 전력(432개)이다. 일반형·고부하형 구분과 미래 실현값은 예측 입력으로 쓰지 않는다.
- 계획: 동일 분할에서 LSTM·TCN·소형 Transformer를 일반 학습한 뒤, 같은 LSTM으로 DFL의 영향을 비교한다. 정산 기준선과 이행 평가 규칙은 비교 전에 고정한다.
- 향후 본 학습 산출물은 연구 저장소의 `outputs/it_load_learning_v1/`에 저장한다. 이 경로는 Git 추적 대상이 아니다.
