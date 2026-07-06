# BDA 학회 수료 여부 예측

BDA(빅데이터분석학회) 지원자의 **신청서 설문 응답**으로 **수료 여부(`completed` ∈ {0,1})** 를 예측하는 이진 분류 프로젝트. 평가지표는 **F1 score**.

이 프로젝트의 핵심은 모델 성능 경쟁이 아니라 **세대(기수) 간 분포 시프트(covariate shift)에 대한 일반화**였다. 학습 데이터(이전 기수)와 테스트 데이터(신규 기수)의 지원자 구성이 크게 달라, 화려한 모델일수록 오히려 신규 기수에서 무너졌다.

---

## 문제 정의

| 항목 | 내용 |
|---|---|
| 태스크 | 이진 분류 (수료=1 / 미수료=0) |
| 평가지표 | F1 score |
| 학습 데이터 | 748행 × 45문항 (학교·전공·희망 직무·자유서술 등) |
| 테스트 데이터 | 814행 |
| 양성률(수료) | ≈ 29.8% (불균형) |

## 핵심 난제 — 세대 간 분포 시프트

**Adversarial validation**(train/test를 구분하는 도메인 분류기)의 AUC가 **1.000** 으로, 두 기수가 사실상 완벽히 구분됐다. `school1`, `generation`, `major1_1` 같은 컬럼이 세대를 강하게 "누설"했기 때문이다.

이 상황에서 여러 반복 실험의 교훈은 명확했다:

> **화려함 ≠ 성능.** HuggingFace 텍스트 임베딩·대형 스태킹(v7)은 학습 세대의 언어/구성 패턴에 과적합해 리더보드에서 **퇴보**했다(LB 0.44 → 0.32). 단순하고 분포에 안정적인 파이프라인이 더 잘 일반화했다.

## 접근 (최종 파이프라인)

[`bda_completion_prediction.ipynb`](bda_completion_prediction.ipynb) 한 파일에 담긴, 그 교훈을 반영한 자기완결 파이프라인:

1. **분포 시프트 진단** — adversarial validation으로 세대를 누설하는 위험 피처를 정량화
2. **시프트 인지 전처리** — 누설 컬럼(`school1`, `major1_*`, `class3/4`, `generation` 등) 제거
3. **안정적 피처 엔지니어링** — 자유서술은 임베딩 대신 길이·키워드 통계로 요약(분포 안정), 자격증/이력/희망직무 카운트, 몰입도 상호작용 피처
4. **Out-of-fold 타깃 인코딩** — 고카디널리티 범주를 누수 없이 수치화
5. **KS 안정성 필터** — train↔test 분포가 다른 피처(KS > 0.15) 자동 제거
6. **Importance weighting** — 도메인 분류기로 테스트와 닮은 학습 샘플에 가중치 부여(covariate shift 보정)
7. **CatBoost + LightGBM** — Stratified 5-fold OOF, 멀티시드, 클래스 균형
8. **임계값 최적화** — 분포 시프트에 강건한 양성률(top-k) 임계값으로 최종 제출

## 결과 (OOF F1)

| 모델 | OOF-F1 |
|---|---|
| CatBoost (base) | 0.4658 |
| CatBoost (+ importance weighting) | 0.4725 |
| **CatBoost (IW, 3-seed)** ← 최종 | **0.4790** |
| LightGBM (IW) | 0.4617 |
| CatBoost + LightGBM 블렌드 | 0.4741 |

- Importance weighting은 일관되게 성능을 끌어올렸다 (0.4658 → 0.4790).
- 상관된 모델을 섞은 블렌드는 시프트 하에서 오히려 손해였고, **잘 정규화된 단일 CatBoost가 최종 승자**였다.
- 리더보드 최고 점수는 반복 실험 전체에서 **약 0.44** 수준. (OOF는 다소 낙관적이다.)

## 저장소 구조

```
.
├── bda_completion_prediction.ipynb   # 최종 파이프라인 (실행하면 submission.csv 생성)
├── experiments/                      # 반복 실험 기록 (v3 → v9b)
│   ├── pipeline_v3.py   # TF-IDF + 파생변수 베이스라인 (LB 0.44)
│   ├── pipeline_v4.py   # Optuna 튜닝, CatBoost 단독 강화
│   ├── pipeline_v5.py   # adversarial validation, pseudo-labeling
│   ├── pipeline_v6.py   # 최대 다양성 앙상블 + 스태킹
│   ├── pipeline_v7.py   # HF 텍스트 임베딩 (실패 — 세대 과적합)
│   ├── pipeline_v8.py   # back-to-basics, KS 안정성 필터
│   ├── pipeline_v9.py   # covariate shift 보정 + pseudo-labeling
│   └── pipeline_v9b.py  # multi-version consensus (최종본의 모태)
├── data/                             # 데이터 위치 (저장소에 포함 안 됨 — 아래 참고)
├── requirements.txt
└── README.md
```

`experiments/`는 최종 파이프라인에 도달하기까지의 실제 시행착오 기록이다. 최종 노트북은 이 여정에서 **검증된 요소만** 남긴 자기완결본이다.

## 실행 방법

원본 데이터는 저장소에 포함되어 있지 않다(아래 참고). `data/` 폴더에 `train.csv`, `test.csv`, `sample_submission.csv` 를 둔 뒤:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace bda_completion_prediction.ipynb
# 또는 Jupyter/VS Code에서 노트북을 열어 위에서 아래로 실행
```

실행이 끝나면 저장소 루트에 `submission.csv` 가 생성된다.

## 데이터 미포함 안내

`train.csv` / `test.csv` 에는 개별 지원자의 학교·전공·희망 직무·자유서술 응답이 들어 있어, **개인정보 보호를 위해 저장소에 포함하지 않았다.** 노트북의 셀 출력 또한 스키마·집계 통계·성능 지표만 담으며 개별 응답 원문은 노출하지 않는다.
