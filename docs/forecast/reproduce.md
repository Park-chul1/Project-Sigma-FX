# 오프라인 재현과 데이터 경계

[최종 보고서](final.md) · [실험 규칙](protocol.md) · [전체 점수표](results.md)

저장소에 원시 시세와 공급자별 응답을 포함하지 않는다. 아래 명령은 로컬의 입력 자료가 준비된 경우에만 실행된다. 공개한 [가린 성명 쌍의 분류값](labels.json)에 세 모델의 첫 응답, 반복 응답 및 유효성 표시를 저장했다. API 키나 추가 과금 없이 동일 점수로 계산할 수 있다.

## 전제

[기본 설치](../../README.md#setup), [장기 표본](../krw_kalman.md), [발표문 수집](../krw_fomc_forecast.md)을 먼저 확인한다. 날짜 열 이름은 date다. 연준 [H.10](https://www.federalreserve.gov/releases/h10/)과 [FRED](https://fred.stlouisfed.org/)를 사용했다. 2014~2025년 파일과 2026년 12월 4일까지 포함하는 후속 파일이 필요하다. 중복 날짜는 이전 파일을 유지한다.

| 입력 | 필수 열 또는 범위 |
|---|---|
| h10.csv | DEXKOUS, DEXUSEU, DEXUSUK, DEXCAUS, DEXSZUS, DEXCHUS, DEXTAUS, DEXSIUS |
| us.csv | DGS3, VIXCLS, NASDAQSOX |
| aligned.csv와 manifest.json | 국내 팩터 포함 2014~2025년 입력과 패널 체크섬 |
| external.csv | fed_mid, 금리 변동일과 범위를 포함한 일별 인덱스 |
| 일자별 성명 JSON | 2013년 12월~2026년 12월 106건. 발췌문과 평가 지침의 해시 불일치 시 중단 |

## 실행

저장소 루트에서 가상환경을 활성화하고 실행한다. 매번 새 경로를 쓴다. 부트스트랩과 위약 검정은 시드를 고정했다. 예측 시계열의 불확실성을 나타내며 모델 개발 과정 전체를 재추정한 결과는 아니다.

```bash
export OPENBLAS_NUM_THREADS=1
d=data/fx/decade-2014-25
s=data/fx/fomc-residual/v1/statements
mkdir -p reports/krw
r=$(mktemp -d reports/krw/verify-XXXXXXXX)
python -m pytest -q
python scripts/krw_forecast.py --panel "$d/derived/main" \
  --external "$d/imports/external.csv" --statements "$s" --out "$r/replay"
python scripts/krw_risk.py --data "$r/replay" --out "$r/risk"
python scripts/krw_event_validation.py --data "$r/replay" --out "$r/events"
python scripts/krw_daily_validation.py --old "$d/raw" --new data/fx/raw/20261212 \
  --base "$r/replay" --out "$r/daily"
python scripts/krw_diagnostics.py --root "$r/daily"
python scripts/krw_scorecard.py --root "$r/daily" --out "$r/results.md"
cmp "$r/results.md" docs/forecast/results.md
```

- replay는 실제 평가일, 학습 결과 공개일, 잔차 및 가린 문장 쌍을 담는다. risk에는 제곱오차 순위와 입력별 기여도가 있다.
- events의 quality, agreement, events, placebo에는 일관성, 관계, 모델별 손실, 무작위 대조 결과가 있다. cumulative 파일의 양수는 기준 대비 누적 개선을 뜻한다.
- daily의 history와 check는 각각 2019~25년과 2026년이다. 10·20·40은 재표집 블록 길이다. annual, selected, costs, stress, diagnostics, inputs에는 연간 성적, 연초 선택, 비용 가정, 스트레스 비교, 사후 진단, 입력 해시가 있다.
- 1단계 일정 보정의 과거 분산 자료는 M1을 계산할 수 있는 2015년 1월 말부터 쓴다. 추가 일별 비교는 2014년의 공개 환율부터 EWMA를 구성한다. 초기화 차이로 두 일정 보정의 QLIKE는 8.9348과 8.9343이다.

## 새로 판독할 경우

[기본 배치 도구](../../scripts/krw_openai_batch.py)와 [반복 도구](../../scripts/krw_repeats.py)는 로컬 JSONL 생성 및 응답 검사만 수행한다. 전송은 별도다. 새 폴더에서 두 도구에 각각 `--data "$r/replay" --out <새 경로>`를 주면 Astra와 Sol의 기본 파일 네 개, 두 모델의 반복 파일과 Terra 전체 파일을 만든다. 대시보드에서 같은 모델의 파일끼리만 묶을 수 있다. 저장소의 유료 API 호출 옵션은 재현에 필요하지 않다.

이 실험에서는 Sol은 checks와 study를 각각 제출했고 Astra는 한 파일로 합쳤다. 결과를 기본 도구의 `--provider`, `--split checks|study|both`, `--results`로 읽었다. 각각 sol_checks, sol_study, astra_both에 보관했다. 반복 결과는 반복 도구의 `--provider`, `--results`로 reliability 아래 모델별 폴더에 보관했다. 원문이 필요한 재검사에만 이벤트 도구의 `--export-from`과 별도의 새 `--labels` 경로를 쓴다. 기존 라벨을 덮어쓰지 않는다.

[입력 체크섬](inputs.json)은 이 실험의 파일 바이트 기준이다. 원본 기관의 데이터 정정이나 재수집 과정에서 달라질 수 있다. 2026년은 과거 연구자가 이미 접근할 수 있던 자료로, 실시간 운용 이력과는 구분해야 한다.
