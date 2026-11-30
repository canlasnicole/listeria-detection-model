# 식약처 가상데이터 기반 리스테리아 검출 예측 모델

인공지능모델운영 과제 · 빅데이터학과 2555039 CANLAS NICOLE

식약처 가상 검사데이터(3,000건)와 수거일 이전 100일 기상 데이터로 리스테리아 검출 여부(1/0)를 예측합니다. CRISP-DM 절차를 따랐고, **threefold 시계열 분할**(Training / Validation / Test)로 평가했습니다.

## 검증 방식
| 구분 | 기간 | 역할 |
|---|---|---|
| Training + Validation | 2025-01-01 ~ 2026-06-01 (2,432건, 양성 109) | `TimeSeriesSplit(n_splits=5)` — 과거로 학습(Model fitting), 바로 다음 기간으로 검증(Parameter selection) |
| Test | 2026-06-02 ~ 2026-10-13 (568건, 양성 33) | 모든 선택이 끝난 뒤 한 번만 평가(Evaluation) |

같은 날짜의 시료(같은 로트의 복제본)가 학습·검증에 나뉘지 않도록 날짜 단위로 `TimeSeriesSplit`을 적용하는 `DateBlockTimeSeriesSplit` 클래스를 사용했습니다.

## 주요 결과
- 최종 모델(Validation PR-AUC 기준): 식품 단독 로지스틱 회귀(Optuna) — Validation PR-AUC 0.122, **Test PR-AUC 0.060** (무작위 0.058)
- 기후 결합 최고 Validation PR-AUC 0.074 → 기후 데이터 결합 효과 없음
- 무작위 Stratified K-Fold로 평가하면 0.839까지 나오지만, 이는 로트 복제본 누수 때문 (보고서 4.3절)

## 파일
| 파일 | 내용 |
|---|---|
| `listeria_pipeline.py` | 전체 파이프라인 (사용자 정의 변환기, threefold 분할, 모델, 평가) |
| `listeria_pipeline.ipynb` | 같은 코드의 노트북 버전 |
| `make_figures.py` | 보고서 그림 생성 |
| `results/` | 지표(metrics.json, model_comparison.csv), 테스트 예측, 그림 |
| `report/` | 최종 보고서 PDF |

## 실행
```bash
pip install -r requirements.txt
# 과제 데이터 synthetic_listeria_weather_3x.xlsx 를 이 폴더에 둡니다 (저장소에는 포함하지 않음)
python listeria_pipeline.py --data synthetic_listeria_weather_3x.xlsx --out outputs_ts --trials 30
python make_figures.py --data synthetic_listeria_weather_3x.xlsx --out outputs_ts
```
모든 난수 시드는 42로 고정했습니다.
