"""
BDA 학회 10기 수료 여부 예측 파이프라인 v3
============================================
v2 대비 개선점:
- TF-IDF 텍스트 피처 (자유텍스트 컬럼 활용)
- Frequency Encoding (school1, major_field 등)
- EDA 기반 강화 파생 변수 (has_class2, high_completion_class 등)
- 과적합 억제 (depth↓, regularization↑)
- Multi-seed 앙상블
- Platt calibration
"""

import os, warnings, sys
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.calibration import CalibratedClassifierCV
from scipy.stats import rankdata

import lightgbm as lgb
import catboost as cb
import xgboost as xgb

warnings.filterwarnings("ignore")

# ============================================================
# 0. 경로 설정 및 데이터 로드
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "데이터"

train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw = pd.read_csv(DATA_DIR / "test.csv")
sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"Train: {train_raw.shape}, Test: {test_raw.shape}")
print(f"Positive rate: {train_raw['completed'].mean():.3f}")

# ============================================================
# 1. TF-IDF 텍스트 피처 추출
# ============================================================

def extract_tfidf_features(train_df, test_df, text_cols, n_components=5):
    """자유텍스트 컬럼에서 TF-IDF + SVD 피처 추출"""
    tfidf_train_list = []
    tfidf_test_list = []
    tfidf_col_names = []

    for col in text_cols:
        if col not in train_df.columns:
            continue

        tr_text = train_df[col].fillna("").astype(str)
        te_text = test_df[col].fillna("").astype(str)

        # TF-IDF
        tfidf = TfidfVectorizer(
            max_features=200, min_df=2, max_df=0.95,
            sublinear_tf=True, ngram_range=(1, 2)
        )
        tr_tfidf = tfidf.fit_transform(tr_text)
        te_tfidf = tfidf.transform(te_text)

        # SVD 차원 축소
        n_comp = min(n_components, tr_tfidf.shape[1] - 1)
        if n_comp < 1:
            continue

        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        tr_svd = svd.fit_transform(tr_tfidf)
        te_svd = svd.transform(te_tfidf)

        col_names = [f"tfidf_{col}_{i}" for i in range(n_comp)]
        tfidf_train_list.append(pd.DataFrame(tr_svd, columns=col_names, index=train_df.index))
        tfidf_test_list.append(pd.DataFrame(te_svd, columns=col_names, index=test_df.index))
        tfidf_col_names.extend(col_names)

        explained = svd.explained_variance_ratio_.sum()
        print(f"  TF-IDF {col}: {n_comp} components, explained variance={explained:.3f}")

    if tfidf_train_list:
        return (pd.concat(tfidf_train_list, axis=1),
                pd.concat(tfidf_test_list, axis=1),
                tfidf_col_names)
    return pd.DataFrame(), pd.DataFrame(), []


# ============================================================
# 2. 전처리 + 강화 피처 엔지니어링
# ============================================================

def preprocess(df):
    df = df.copy()

    # 무의미/초희소 컬럼 제거 (자유텍스트는 TF-IDF로 따로 처리)
    drop_cols = [
        "ID", "generation", "nationality",
        "class3", "class4",
        "contest_award", "idea_contest", "contest_participation",
        # 자유텍스트 → TF-IDF로 별도 처리하므로 여기서 제거
        "incumbents_lecture_scale_reason",
        "interested_company",
        "expected_domain",
        "desired_job_except_data",
        "desired_certificate",
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore", inplace=True)

    # completed_semester 이상치 보정
    if "completed_semester" in df.columns:
        med = df.loc[df["completed_semester"] <= 14, "completed_semester"].median()
        df.loc[df["completed_semester"] > 14, "completed_semester"] = med
        df["completed_semester"].fillna(med, inplace=True)

    # time_input 결측
    if "time_input" in df.columns:
        df["time_input"].fillna(df["time_input"].median(), inplace=True)

    # major_data → 이진
    if "major_data" in df.columns:
        df["major_data"] = df["major_data"].map(
            {True: 1, False: 0, "True": 1, "False": 0}
        ).fillna(0).astype(int)

    # certificate_acquisition → 파생
    if "certificate_acquisition" in df.columns:
        cert = df["certificate_acquisition"].fillna("없음")
        df["is_cert_holder"] = (cert.str.strip() != "없음").astype(int)
        df["cert_count"] = cert.apply(lambda x: 0 if x.strip() == "없음" else len(x.split(",")))
        df["has_adsp"] = cert.str.contains("ADsP", case=False).astype(int)
        df["has_sqld"] = cert.str.contains("SQLD", case=False).astype(int)
        df.drop(columns=["certificate_acquisition"], inplace=True)

    # previous_class → 수강 이력 수
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        for c in prev_cols:
            df[c].fillna("해당없음", inplace=True)
        df["prior_class_count"] = df[prev_cols].apply(
            lambda row: sum(1 for v in row if v != "해당없음"), axis=1
        )
        df.drop(columns=prev_cols, inplace=True)

    # re_registration → 이진
    if "re_registration" in df.columns:
        df["is_re_registration"] = (df["re_registration"] == "예").astype(int)
        df.drop(columns=["re_registration"], inplace=True)

    # desired_job → 파생
    if "desired_job" in df.columns:
        dj = df["desired_job"].fillna("")
        df["desired_job_count"] = dj.apply(lambda x: len(x.split(",")) if x.strip() else 0)
        data_kw = ["데이터 분석가", "데이터 사이언티스트", "데이터 엔지니어", "AI", "머신러닝"]
        df["wants_data_job"] = dj.apply(lambda x: int(any(k in x for k in data_kw)))
        df.drop(columns=["desired_job"], inplace=True)

    # onedayclass_topic → 주제 수
    if "onedayclass_topic" in df.columns:
        oc = df["onedayclass_topic"].fillna("")
        df["onedayclass_count"] = oc.apply(lambda x: len(x.split(",")) if x.strip() else 0)
        df.drop(columns=["onedayclass_topic"], inplace=True)

    return df


def add_features(df):
    """강화된 파생 변수"""
    df = df.copy()
    cs = df["completed_semester"]
    ti = df["time_input"]

    # --- 기본 파생 ---
    df["commitment_index"] = ti * (cs + 1)
    df["data_readiness_score"] = df.get("major_data", 0) + df.get("is_cert_holder", 0)
    df["time_per_semester"] = ti / (cs + 1)
    df["cert_x_major"] = df.get("is_cert_holder", 0) * df.get("major_data", 0)

    if "job" in df.columns:
        df["career_urgency"] = ((df["job"] == "취준생") & (ti >= 2)).astype(int)

    df["late_semester_non_data"] = ((cs >= 6) & (df.get("major_data", 0) == 0)).astype(int)
    df["time_group"] = pd.cut(ti, bins=[-1, 1, 2, 3, 5, 100], labels=[0, 1, 2, 3, 4]).astype(int)

    if "is_re_registration" in df.columns:
        df["rereg_x_history"] = df["is_re_registration"] * df.get("prior_class_count", 0)

    # --- v3 신규 피처 (EDA 기반) ---

    # 1) has_class2: 2과목 수강 → 수료율 높음 (0.355 vs 0.282)
    if "class2" in df.columns:
        df["has_class2"] = df["class2"].notna().astype(int)
        # class2 값 자체는 결측 많으므로 제거하지 말고, 결측을 -1로 처리
        df["class2"] = df["class2"].fillna(-1)

    # 2) high_completion_class: class1 ∈ {6, 12} → 수료율 45~48%
    if "class1" in df.columns:
        df["high_completion_class"] = df["class1"].isin([6, 12]).astype(int)

    # 3) is_returning: 재등록자 또는 이전 수강 이력 있음
    df["is_returning"] = (
        (df.get("is_re_registration", 0) == 1) |
        (df.get("prior_class_count", 0) > 0)
    ).astype(int)

    # 4) is_dual_major: 복수전공 → 수료율 0.337 vs 단일 0.266
    if "major type" in df.columns:
        df["is_dual_major"] = df["major type"].astype(str).str.contains("복수").astype(int)

    # 5) satisfied_prev: whyBDA='이전 기수에 매우 만족해서' → 0.411
    if "whyBDA" in df.columns:
        df["satisfied_prev"] = (df["whyBDA"] == "이전 기수에 매우 만족해서").astype(int)

    # 6) from_member: inflow_route='기존 학회원 또는 운영진' → 0.407
    if "inflow_route" in df.columns:
        df["from_member"] = (df["inflow_route"] == "기존 학회원 또는 운영진").astype(int)

    # 7) loyalty_score: 복합 충성도 지표
    df["loyalty_score"] = (
        df.get("is_re_registration", 0) * 2 +
        df.get("prior_class_count", 0) +
        df.get("satisfied_prev", 0) +
        df.get("from_member", 0)
    )

    # 8) returning × time: 재등록자이면서 시간 투입 의지
    df["returning_x_time"] = df.get("is_returning", 0) * ti

    return df


# ============================================================
# 3. Frequency & Target Encoding
# ============================================================

def add_frequency_encoding(train_df, test_df, cols):
    """빈도 인코딩 (과적합 낮음)"""
    fe_cols = []
    for col in cols:
        if col not in train_df.columns:
            continue
        fe_col = f"{col}_freq"
        freq = train_df[col].value_counts(normalize=True)
        train_df[fe_col] = train_df[col].map(freq).fillna(0)
        test_df[fe_col] = test_df[col].map(freq).fillna(0)
        fe_cols.append(fe_col)
    return train_df, test_df, fe_cols


def label_encode(train_df, test_df):
    cat_cols = train_df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        train_df[col] = train_df[col].fillna("UNKNOWN").astype(str)
        test_df[col] = test_df[col].fillna("UNKNOWN").astype(str)
        le = LabelEncoder()
        le.fit(list(set(train_df[col].tolist() + test_df[col].tolist())))
        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
    return train_df, test_df, cat_cols


def target_encode_oof(train_df, test_df, cols, target, folds, smoothing=10):
    gm = target.mean()
    te_cols = []
    for col in cols:
        te_col = f"{col}_te"
        te_cols.append(te_col)
        enc = np.full(len(train_df), gm)
        for tr_idx, val_idx in folds:
            grp = pd.DataFrame({"v": train_df.iloc[tr_idx][col], "t": target.iloc[tr_idx]})
            agg = grp.groupby("v")["t"].agg(["sum", "count"])
            agg["e"] = (agg["sum"] + smoothing * gm) / (agg["count"] + smoothing)
            enc[val_idx] = train_df.iloc[val_idx][col].map(agg["e"]).fillna(gm).values
        full_grp = pd.DataFrame({"v": train_df[col], "t": target})
        full_agg = full_grp.groupby("v")["t"].agg(["sum", "count"])
        full_agg["e"] = (full_agg["sum"] + smoothing * gm) / (full_agg["count"] + smoothing)
        train_df[te_col] = enc
        test_df[te_col] = test_df[col].map(full_agg["e"]).fillna(gm).values
    return train_df, test_df, te_cols


# ============================================================
# 4. 모델 파라미터 (과적합 억제 강화)
# ============================================================

def lgb_params_v3(pw):
    return dict(
        objective="binary", metric="binary_logloss", boosting_type="gbdt",
        n_estimators=500, learning_rate=0.03,
        num_leaves=16, max_depth=4,           # depth↓
        min_child_samples=25,                  # 더 보수적
        subsample=0.7, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=2.0,         # 정규화↑
        is_unbalance=True,
        random_state=42, verbose=-1, n_jobs=1,
    )

def cb_params_v3():
    return dict(
        iterations=500, learning_rate=0.03,
        depth=4, l2_leaf_reg=7.0,              # 정규화↑
        min_data_in_leaf=25,
        random_seed=42, verbose=0,
        auto_class_weights="Balanced",
        eval_metric="Logloss", early_stopping_rounds=50,
    )

def xgb_params_v3(pw):
    return dict(
        objective="binary:logistic", eval_metric="logloss",
        n_estimators=500, learning_rate=0.03,
        max_depth=4, min_child_weight=10,       # 정규화↑
        subsample=0.7, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=2.0,
        scale_pos_weight=pw,
        random_state=42, verbosity=0,
        tree_method="hist", n_jobs=1,
    )


# ============================================================
# 5. Threshold 전략
# ============================================================

def find_best_threshold(y_true, y_prob, lo=0.05, hi=0.9, step=0.005):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(lo, hi + step, step):
        p = (y_prob >= t).astype(int)
        if p.sum() == 0:
            continue
        f = f1_score(y_true, p)
        if f > best_f1:
            best_f1, best_t = f, t
    return best_t, best_f1

def topk_threshold(prob, rate):
    k = max(1, int(len(prob) * rate))
    return np.sort(prob)[::-1][min(k - 1, len(prob) - 1)]


# ============================================================
# 6. 단일 시드 학습 함수
# ============================================================

def train_one_seed(X, y, X_te, cols, seed, pw):
    """하나의 시드로 5-fold 학습 → OOF + test 확률"""
    N_FOLDS = 5
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))

    oof = {m: np.zeros(len(X)) for m in ["lgb", "cb", "xgb"]}
    tst = {m: np.zeros(len(X_te)) for m in ["lgb", "cb", "xgb"]}

    # 시드별 파라미터
    lgb_p = lgb_params_v3(pw)
    lgb_p["random_state"] = seed

    cb_p = cb_params_v3()
    cb_p["random_seed"] = seed

    xgb_p = xgb_params_v3(pw)
    xgb_p["random_state"] = seed

    for fi, (tri, vai) in enumerate(folds):
        Xtr, Xva = X[tri], X[vai]
        ytr, yva = y[tri], y[vai]

        # LGB
        m1 = lgb.LGBMClassifier(**lgb_p)
        m1.fit(Xtr, ytr, eval_set=[(Xva, yva)],
               callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        oof["lgb"][vai] = m1.predict_proba(Xva)[:, 1]
        tst["lgb"] += m1.predict_proba(X_te)[:, 1] / N_FOLDS

        # CB
        m2 = cb.CatBoostClassifier(**cb_p)
        m2.fit(cb.Pool(Xtr, ytr), eval_set=cb.Pool(Xva, yva))
        oof["cb"][vai] = m2.predict_proba(Xva)[:, 1]
        tst["cb"] += m2.predict_proba(X_te)[:, 1] / N_FOLDS

        # XGB
        m3 = xgb.XGBClassifier(**xgb_p)
        m3.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof["xgb"][vai] = m3.predict_proba(Xva)[:, 1]
        tst["xgb"] += m3.predict_proba(X_te)[:, 1] / N_FOLDS

    # 개별 OOF F1
    for nm in ["lgb", "cb", "xgb"]:
        t_, f_ = find_best_threshold(y, oof[nm])
        print(f"  [seed={seed}] {nm}: OOF F1={f_:.4f} @t={t_:.3f}")

    return oof, tst, folds, m1  # m1 for feature importance


# ============================================================
# 7. 메인 파이프라인
# ============================================================

def main():
    np.random.seed(42)

    print("\n" + "=" * 60)
    print("STEP 1: 전처리 + TF-IDF")
    print("=" * 60)

    target = train_raw["completed"].copy()

    # --- TF-IDF 추출 (전처리 전, 원본에서) ---
    tfidf_text_cols = ["incumbents_lecture_scale_reason"]
    print("Extracting TF-IDF features...")
    tfidf_tr, tfidf_te, tfidf_cols = extract_tfidf_features(
        train_raw, test_raw, tfidf_text_cols, n_components=8
    )
    print(f"  TF-IDF features: {len(tfidf_cols)} columns")

    # --- 기본 전처리 + 피처 ---
    tr = preprocess(train_raw)
    te = preprocess(test_raw)
    tr = add_features(tr)
    te = add_features(te)
    if "completed" in tr.columns:
        tr.drop(columns=["completed"], inplace=True)

    # --- Frequency Encoding ---
    freq_cols = ["school1", "class1"]
    # school1은 숫자지만 학교 코드이므로 freq encoding 유효
    tr, te, fe_cols = add_frequency_encoding(tr, te, freq_cols)
    print(f"Frequency Encoded: {freq_cols} → {fe_cols}")

    # --- Fold 정의 ---
    N_FOLDS = 5
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(tr, target))

    # --- Target Encoding (고차원) ---
    te_target_cols = [c for c in tr.select_dtypes("object").columns if tr[c].nunique() > 15]
    if te_target_cols:
        tr, te, te_cols = target_encode_oof(tr, te, te_target_cols, target, folds)
        tr.drop(columns=te_target_cols, inplace=True)
        te.drop(columns=te_target_cols, inplace=True)
        print(f"Target Encoded: {te_target_cols} → {te_cols}")

    # --- Label Encoding ---
    tr, te, cat_cols = label_encode(tr, te)
    print(f"Label Encoded: {cat_cols}")

    # --- TF-IDF 합치기 ---
    if len(tfidf_cols) > 0:
        tr = pd.concat([tr.reset_index(drop=True), tfidf_tr.reset_index(drop=True)], axis=1)
        te = pd.concat([te.reset_index(drop=True), tfidf_te.reset_index(drop=True)], axis=1)
        print(f"Added TF-IDF features: {tfidf_cols}")

    # --- 결측 처리 ---
    for col in tr.columns:
        if tr[col].isnull().any():
            m = tr[col].median()
            tr[col].fillna(m, inplace=True)
            te[col].fillna(m, inplace=True)

    # --- 컬럼 정렬 ---
    cols = sorted(set(tr.columns) & set(te.columns))
    tr, te = tr[cols], te[cols]
    print(f"\nTotal features: {len(cols)}")

    X = tr.values.astype(np.float32)
    y = target.values
    X_te = te.values.astype(np.float32)
    pw = (y == 0).sum() / (y == 1).sum()
    print(f"pos_weight: {pw:.2f}")

    # ============================================================
    # STEP 2: Multi-seed 학습
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 2: Multi-seed 학습")
    print("=" * 60)

    SEEDS = [42, 123, 456]
    all_oof = {m: np.zeros(len(X)) for m in ["lgb", "cb", "xgb"]}
    all_tst = {m: np.zeros(len(X_te)) for m in ["lgb", "cb", "xgb"]}

    for seed in SEEDS:
        print(f"\n>>> Seed {seed}")
        oof_s, tst_s, folds_s, last_lgb = train_one_seed(X, y, X_te, cols, seed, pw)
        for m in ["lgb", "cb", "xgb"]:
            all_oof[m] += oof_s[m] / len(SEEDS)
            all_tst[m] += tst_s[m] / len(SEEDS)

    # ============================================================
    # STEP 3: OOF 성능
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: Multi-seed OOF 성능")
    print("=" * 60)

    for nm in ["lgb", "cb", "xgb"]:
        t_, f_ = find_best_threshold(y, all_oof[nm])
        print(f"{nm}: F1={f_:.4f} @t={t_:.3f} | range=[{all_oof[nm].min():.3f}, {all_oof[nm].max():.3f}]")

    # ============================================================
    # STEP 4: 앙상블 전략
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 4: 앙상블")
    print("=" * 60)

    strats = {}

    # 단순 평균
    oof_avg = (all_oof["lgb"] + all_oof["cb"] + all_oof["xgb"]) / 3
    tst_avg = (all_tst["lgb"] + all_tst["cb"] + all_tst["xgb"]) / 3
    t, f = find_best_threshold(y, oof_avg)
    strats["avg"] = (f, t, tst_avg, oof_avg)
    print(f"Average: F1={f:.4f} @t={t:.3f}")

    # F1 가중
    f1s = np.array([find_best_threshold(y, all_oof[m])[1] for m in ["lgb", "cb", "xgb"]])
    w = f1s / f1s.sum()
    oof_w = w[0]*all_oof["lgb"] + w[1]*all_oof["cb"] + w[2]*all_oof["xgb"]
    tst_w = w[0]*all_tst["lgb"] + w[1]*all_tst["cb"] + w[2]*all_tst["xgb"]
    t, f = find_best_threshold(y, oof_w)
    strats["weighted"] = (f, t, tst_w, oof_w)
    print(f"Weighted (w={w.round(3)}): F1={f:.4f} @t={t:.3f}")

    # Rank Average
    oof_r = (rankdata(all_oof["lgb"]) + rankdata(all_oof["cb"]) + rankdata(all_oof["xgb"])) / (3 * len(y))
    tst_r = (rankdata(all_tst["lgb"]) + rankdata(all_tst["cb"]) + rankdata(all_tst["xgb"])) / (3 * len(X_te))
    t, f = find_best_threshold(y, oof_r)
    strats["rank"] = (f, t, tst_r, oof_r)
    print(f"Rank: F1={f:.4f} @t={t:.3f}")

    # Stacking (OOF fold 기반)
    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds2 = list(skf2.split(X, y))
    sX = np.column_stack([all_oof["lgb"], all_oof["cb"], all_oof["xgb"]])
    sX_te = np.column_stack([all_tst["lgb"], all_tst["cb"], all_tst["xgb"]])
    oof_s = np.zeros(len(y))
    tst_s = np.zeros(len(X_te))
    for tri, vai in folds2:
        sc = StandardScaler()
        meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        meta.fit(sc.fit_transform(sX[tri]), y[tri])
        oof_s[vai] = meta.predict_proba(sc.transform(sX[vai]))[:, 1]
        tst_s += meta.predict_proba(sc.transform(sX_te))[:, 1] / 5
    t, f = find_best_threshold(y, oof_s)
    strats["stack"] = (f, t, tst_s, oof_s)
    print(f"Stacking: F1={f:.4f} @t={t:.3f}")

    # CB solo
    t, f = find_best_threshold(y, all_oof["cb"])
    strats["cb_solo"] = (f, t, all_tst["cb"], all_oof["cb"])
    print(f"CB solo: F1={f:.4f} @t={t:.3f}")

    # LGB+CB (XGB 제외 - diversity 부족할 수 있으므로)
    oof_lc = (all_oof["lgb"] + all_oof["cb"]) / 2
    tst_lc = (all_tst["lgb"] + all_tst["cb"]) / 2
    t, f = find_best_threshold(y, oof_lc)
    strats["lgb_cb"] = (f, t, tst_lc, oof_lc)
    print(f"LGB+CB: F1={f:.4f} @t={t:.3f}")

    # 최적 선택
    best_name = max(strats, key=lambda k: strats[k][0])
    best_f1, best_t, best_tst, best_oof = strats[best_name]
    print(f"\n>>> Best: {best_name} (OOF F1={best_f1:.4f})")

    # ============================================================
    # STEP 5: 제출 파일 생성
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 5: 제출 파일")
    print("=" * 60)

    pos_rate = y.mean()

    for sn, (sf, st, sp, so) in strats.items():
        p1 = (sp >= st).astype(int)
        tk = topk_threshold(sp, pos_rate)
        p2 = (sp >= tk).astype(int)
        ck = topk_threshold(sp, 0.20)
        p3 = (sp >= ck).astype(int)

        # 25% rate도 시도 (0.298보다 조금 보수적)
        ck25 = topk_threshold(sp, 0.25)
        p4 = (sp >= ck25).astype(int)

        oof_f1_tr = f1_score(y, (so >= np.quantile(so, 1 - pos_rate)).astype(int))

        for tag, preds in [("oof", p1), ("trainrate", p2), ("cons20", p3), ("rate25", p4)]:
            s = sub.copy()
            s["completed"] = preds
            fn = f"submission_{sn}_{tag}.csv"
            s.to_csv(DATA_DIR / fn, index=False)

        print(f"[{sn}] F1={sf:.4f} | oof→pos={p1.sum()} | tr_rate→pos={p2.sum()} "
              f"(OOF F1={oof_f1_tr:.4f}) | 25%→pos={p4.sum()} | 20%→pos={p3.sum()}")

    # ============================================================
    # FINAL REPORT
    # ============================================================
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    print(f"\nBest: {best_name} (OOF F1={best_f1:.4f} @t={best_t:.3f})")
    print(classification_report(y, (best_oof >= best_t).astype(int), digits=4))

    tr_t = np.quantile(best_oof, 1 - pos_rate)
    f1_tr = f1_score(y, (best_oof >= tr_t).astype(int))
    print(f"Trainrate threshold={tr_t:.3f} → F1={f1_tr:.4f}")
    print(classification_report(y, (best_oof >= tr_t).astype(int), digits=4))

    print("\n추천 제출:")
    print(f"  1순위: submission_{best_name}_trainrate.csv")
    print(f"  2순위: submission_{best_name}_rate25.csv")
    print(f"  3순위: submission_{best_name}_cons20.csv")

    # Feature importance
    print("\n--- Feature Importance (LGB) ---")
    imp = pd.DataFrame({"feature": cols, "importance": last_lgb.feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    print(imp.head(20).to_string(index=False))

    return best_f1


if __name__ == "__main__":
    f1 = main()
    print(f"\n{'✅ 목표 달성' if f1 >= 0.50 else '⚠️ 추가 개선 필요'}! OOF F1 = {f1:.4f}")
