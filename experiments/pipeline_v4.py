"""
BDA 학회 10기 수료 예측 파이프라인 v4
=====================================
v3 → v4 개선:
- Optuna CatBoost 하이퍼파라미터 최적화
- Feature importance 기반 피처 선택
- 추가 TF-IDF 텍스트 컬럼 (interested_company 포함)
- 7-Fold CV (748 샘플 → fold 당 ~107)
- 5-seed CatBoost 앙상블 (CB 단독이 최고)
- Platt 보정 기반 threshold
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
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

import lightgbm as lgb
import catboost as cb
import xgboost as xgb

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "데이터"

train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw = pd.read_csv(DATA_DIR / "test.csv")
sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"Train: {train_raw.shape}, Test: {test_raw.shape}")
print(f"Positive rate: {train_raw['completed'].mean():.3f}")

# ============================================================
# 1. TF-IDF
# ============================================================
def extract_tfidf_features(train_df, test_df, text_cols, n_components=8):
    tfidf_train_list, tfidf_test_list, tfidf_col_names = [], [], []
    for col in text_cols:
        if col not in train_df.columns:
            continue
        tr_text = train_df[col].fillna("").astype(str)
        te_text = test_df[col].fillna("").astype(str)
        tfidf = TfidfVectorizer(max_features=300, min_df=2, max_df=0.95,
                                sublinear_tf=True, ngram_range=(1, 2))
        tr_m = tfidf.fit_transform(tr_text)
        te_m = tfidf.transform(te_text)
        n_comp = min(n_components, tr_m.shape[1] - 1)
        if n_comp < 1:
            continue
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        tr_svd = svd.fit_transform(tr_m)
        te_svd = svd.transform(te_m)
        names = [f"tfidf_{col}_{i}" for i in range(n_comp)]
        tfidf_train_list.append(pd.DataFrame(tr_svd, columns=names, index=train_df.index))
        tfidf_test_list.append(pd.DataFrame(te_svd, columns=names, index=test_df.index))
        tfidf_col_names.extend(names)
        print(f"  TF-IDF {col}: {n_comp} comp, EV={svd.explained_variance_ratio_.sum():.3f}")
    if tfidf_train_list:
        return pd.concat(tfidf_train_list, axis=1), pd.concat(tfidf_test_list, axis=1), tfidf_col_names
    return pd.DataFrame(), pd.DataFrame(), []


# ============================================================
# 2. 전처리
# ============================================================
def preprocess(df):
    df = df.copy()
    drop_cols = [
        "ID", "generation", "nationality",
        "class3", "class4",
        "contest_award", "idea_contest", "contest_participation",
        "incumbents_lecture_scale_reason", "interested_company",
        "expected_domain", "desired_job_except_data", "desired_certificate",
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore", inplace=True)

    if "completed_semester" in df.columns:
        med = df.loc[df["completed_semester"] <= 14, "completed_semester"].median()
        df.loc[df["completed_semester"] > 14, "completed_semester"] = med
        df["completed_semester"].fillna(med, inplace=True)

    if "time_input" in df.columns:
        df["time_input"].fillna(df["time_input"].median(), inplace=True)

    if "major_data" in df.columns:
        df["major_data"] = df["major_data"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)

    if "certificate_acquisition" in df.columns:
        cert = df["certificate_acquisition"].fillna("없음")
        df["is_cert_holder"] = (cert.str.strip() != "없음").astype(int)
        df["cert_count"] = cert.apply(lambda x: 0 if x.strip() == "없음" else len(x.split(",")))
        df["has_adsp"] = cert.str.contains("ADsP", case=False).astype(int)
        df["has_sqld"] = cert.str.contains("SQLD", case=False).astype(int)
        df.drop(columns=["certificate_acquisition"], inplace=True)

    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        for c in prev_cols:
            df[c].fillna("해당없음", inplace=True)
        df["prior_class_count"] = df[prev_cols].apply(
            lambda row: sum(1 for v in row if v != "해당없음"), axis=1)
        df.drop(columns=prev_cols, inplace=True)

    if "re_registration" in df.columns:
        df["is_re_registration"] = (df["re_registration"] == "예").astype(int)
        df.drop(columns=["re_registration"], inplace=True)

    if "desired_job" in df.columns:
        dj = df["desired_job"].fillna("")
        df["desired_job_count"] = dj.apply(lambda x: len(x.split(",")) if x.strip() else 0)
        data_kw = ["데이터 분석가", "데이터 사이언티스트", "데이터 엔지니어", "AI", "머신러닝"]
        df["wants_data_job"] = dj.apply(lambda x: int(any(k in x for k in data_kw)))
        df.drop(columns=["desired_job"], inplace=True)

    if "onedayclass_topic" in df.columns:
        oc = df["onedayclass_topic"].fillna("")
        df["onedayclass_count"] = oc.apply(lambda x: len(x.split(",")) if x.strip() else 0)
        df.drop(columns=["onedayclass_topic"], inplace=True)

    return df


def add_features(df):
    df = df.copy()
    cs = df["completed_semester"]
    ti = df["time_input"]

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

    # v3 피처
    if "class2" in df.columns:
        df["has_class2"] = df["class2"].notna().astype(int)
        df["class2"] = df["class2"].fillna(-1)

    if "class1" in df.columns:
        df["high_completion_class"] = df["class1"].isin([6, 12]).astype(int)

    df["is_returning"] = (
        (df.get("is_re_registration", 0) == 1) |
        (df.get("prior_class_count", 0) > 0)
    ).astype(int)

    if "major type" in df.columns:
        df["is_dual_major"] = df["major type"].astype(str).str.contains("복수").astype(int)

    if "whyBDA" in df.columns:
        df["satisfied_prev"] = (df["whyBDA"] == "이전 기수에 매우 만족해서").astype(int)

    if "inflow_route" in df.columns:
        df["from_member"] = (df["inflow_route"] == "기존 학회원 또는 운영진").astype(int)

    df["loyalty_score"] = (
        df.get("is_re_registration", 0) * 2 +
        df.get("prior_class_count", 0) +
        df.get("satisfied_prev", 0) +
        df.get("from_member", 0)
    )

    df["returning_x_time"] = df.get("is_returning", 0) * ti

    # v4 추가 피처
    # time_input 비선형 변환
    df["time_input_sq"] = ti ** 2
    df["time_input_log"] = np.log1p(ti)

    # 학기 그룹 (저학기 vs 고학기)
    df["is_high_semester"] = (cs >= 6).astype(int)

    # commitment per cert
    df["commitment_per_cert"] = df["commitment_index"] / (df.get("cert_count", 0) + 1)

    # interaction: high_completion_class × loyalty
    df["hclass_x_loyalty"] = df.get("high_completion_class", 0) * df.get("loyalty_score", 0)

    return df


# ============================================================
# 3. Encoding
# ============================================================
def add_frequency_encoding(train_df, test_df, cols):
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
# 4. Threshold
# ============================================================
def find_best_threshold(y_true, y_prob, lo=0.05, hi=0.95, step=0.005):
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
# 5. Optuna CatBoost 튜닝
# ============================================================
def optuna_catboost(X, y, n_trials=60):
    """Optuna로 CatBoost 하이퍼파라미터 최적화 (7-fold CV F1)"""
    print(f"\nOptuna CatBoost 튜닝 ({n_trials} trials)...")

    N_FOLDS = 7

    def objective(trial):
        params = dict(
            iterations=trial.suggest_int("iterations", 200, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            depth=trial.suggest_int("depth", 3, 6),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 5, 50),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            random_strength=trial.suggest_float("random_strength", 0.5, 5.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 3.0),
            auto_class_weights="Balanced",
            random_seed=42, verbose=0,
            eval_metric="Logloss", early_stopping_rounds=50,
        )
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        oof = np.zeros(len(y))
        for tri, vai in skf.split(X, y):
            m = cb.CatBoostClassifier(**params)
            m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
            oof[vai] = m.predict_proba(X[vai])[:, 1]

        _, f = find_best_threshold(y, oof)
        return f

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print(f"  Best F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    return study.best_params


# ============================================================
# 6. 본 학습 함수 (CB + LGB + XGB)
# ============================================================
def train_cb_multi_seed(X, y, X_te, best_params, seeds, n_folds=7):
    """최적 파라미터로 CB 멀티 시드 학습"""
    oof_all = np.zeros(len(y))
    tst_all = np.zeros(len(X_te))

    params = dict(
        iterations=best_params.get("iterations", 500),
        learning_rate=best_params.get("learning_rate", 0.03),
        depth=best_params.get("depth", 4),
        l2_leaf_reg=best_params.get("l2_leaf_reg", 7.0),
        min_data_in_leaf=best_params.get("min_data_in_leaf", 25),
        subsample=best_params.get("subsample", 0.8),
        random_strength=best_params.get("random_strength", 1.0),
        bagging_temperature=best_params.get("bagging_temperature", 1.0),
        auto_class_weights="Balanced",
        verbose=0, eval_metric="Logloss", early_stopping_rounds=50,
    )

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        tst = np.zeros(len(X_te))

        params["random_seed"] = seed

        for tri, vai in skf.split(X, y):
            m = cb.CatBoostClassifier(**params)
            m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
            oof[vai] = m.predict_proba(X[vai])[:, 1]
            tst += m.predict_proba(X_te)[:, 1] / n_folds

        t_, f_ = find_best_threshold(y, oof)
        print(f"  CB seed={seed}: OOF F1={f_:.4f} @t={t_:.3f}")
        oof_all += oof / len(seeds)
        tst_all += tst / len(seeds)

    return oof_all, tst_all


def train_lgb_multi_seed(X, y, X_te, seeds, n_folds=7, pw=2.35):
    """LGB 멀티 시드 학습"""
    oof_all = np.zeros(len(y))
    tst_all = np.zeros(len(X_te))

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        tst = np.zeros(len(X_te))

        params = dict(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            n_estimators=500, learning_rate=0.03,
            num_leaves=24, max_depth=5,
            min_child_samples=20, subsample=0.75, colsample_bytree=0.75,
            reg_alpha=0.5, reg_lambda=1.5,
            is_unbalance=True,
            random_state=seed, verbose=-1, n_jobs=1,
        )
        for tri, vai in skf.split(X, y):
            m = lgb.LGBMClassifier(**params)
            m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            oof[vai] = m.predict_proba(X[vai])[:, 1]
            tst += m.predict_proba(X_te)[:, 1] / n_folds

        t_, f_ = find_best_threshold(y, oof)
        print(f"  LGB seed={seed}: OOF F1={f_:.4f} @t={t_:.3f}")
        oof_all += oof / len(seeds)
        tst_all += tst / len(seeds)

    return oof_all, tst_all


def train_xgb_multi_seed(X, y, X_te, seeds, n_folds=7, pw=2.35):
    """XGB 멀티 시드 학습"""
    oof_all = np.zeros(len(y))
    tst_all = np.zeros(len(X_te))

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        tst = np.zeros(len(X_te))

        params = dict(
            objective="binary:logistic", eval_metric="logloss",
            n_estimators=500, learning_rate=0.03,
            max_depth=5, min_child_weight=8,
            subsample=0.75, colsample_bytree=0.75,
            reg_alpha=0.5, reg_lambda=1.5,
            scale_pos_weight=pw,
            random_state=seed, verbosity=0,
            tree_method="hist", n_jobs=1,
        )
        for tri, vai in skf.split(X, y):
            m = xgb.XGBClassifier(**params)
            m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])], verbose=False)
            oof[vai] = m.predict_proba(X[vai])[:, 1]
            tst += m.predict_proba(X_te)[:, 1] / n_folds

        t_, f_ = find_best_threshold(y, oof)
        print(f"  XGB seed={seed}: OOF F1={f_:.4f} @t={t_:.3f}")
        oof_all += oof / len(seeds)
        tst_all += tst / len(seeds)

    return oof_all, tst_all


# ============================================================
# 7. Feature Selection (importance 기반)
# ============================================================
def feature_selection_cb(X, y, cols, n_folds=5, top_k=None):
    """CB feature importance 기반 피처 선택"""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    imp_total = np.zeros(X.shape[1])

    for tri, vai in skf.split(X, y):
        m = cb.CatBoostClassifier(
            iterations=300, learning_rate=0.05, depth=5,
            auto_class_weights="Balanced",
            random_seed=42, verbose=0,
            eval_metric="Logloss", early_stopping_rounds=30,
        )
        m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
        imp_total += m.get_feature_importance()

    imp_df = pd.DataFrame({"feature": cols, "importance": imp_total / n_folds})
    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)

    if top_k is None:
        # 0보다 큰 피처만 선택
        selected = imp_df[imp_df["importance"] > 0]["feature"].tolist()
    else:
        selected = imp_df.head(top_k)["feature"].tolist()

    print(f"\nFeature Selection: {len(selected)}/{len(cols)} features selected")
    print(imp_df.head(20).to_string(index=False))

    return selected, imp_df


# ============================================================
# 8. 메인
# ============================================================
def main():
    np.random.seed(42)

    print("\n" + "=" * 60)
    print("STEP 1: 전처리 + TF-IDF + 피처")
    print("=" * 60)

    target = train_raw["completed"].copy()

    # TF-IDF 추출
    tfidf_text_cols = ["incumbents_lecture_scale_reason", "interested_company"]
    print("TF-IDF 추출...")
    tfidf_tr, tfidf_te, tfidf_cols = extract_tfidf_features(
        train_raw, test_raw, tfidf_text_cols, n_components=8
    )

    # 전처리
    tr = preprocess(train_raw)
    te = preprocess(test_raw)
    tr = add_features(tr)
    te = add_features(te)
    if "completed" in tr.columns:
        tr.drop(columns=["completed"], inplace=True)

    # Frequency Encoding
    tr, te, fe_cols = add_frequency_encoding(tr, te, ["school1", "class1"])

    # CV fold
    N_FOLDS = 7
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(tr, target))

    # Target Encoding
    te_target_cols = [c for c in tr.select_dtypes("object").columns if tr[c].nunique() > 15]
    if te_target_cols:
        tr, te, te_cols_list = target_encode_oof(tr, te, te_target_cols, target, folds)
        tr.drop(columns=te_target_cols, inplace=True)
        te.drop(columns=te_target_cols, inplace=True)
        print(f"Target Encoded: {te_target_cols}")

    # Label Encoding
    tr, te, cat_cols = label_encode(tr, te)

    # TF-IDF 합치기
    if len(tfidf_cols) > 0:
        tr = pd.concat([tr.reset_index(drop=True), tfidf_tr.reset_index(drop=True)], axis=1)
        te = pd.concat([te.reset_index(drop=True), tfidf_te.reset_index(drop=True)], axis=1)

    # 결측 처리
    for col in tr.columns:
        if tr[col].isnull().any():
            m = tr[col].median()
            tr[col].fillna(m, inplace=True)
            te[col].fillna(m, inplace=True)

    # 컬럼 정렬
    cols = sorted(set(tr.columns) & set(te.columns))
    tr, te = tr[cols], te[cols]
    print(f"\nTotal features: {len(cols)}")

    X = tr.values.astype(np.float32)
    y = target.values
    X_te = te.values.astype(np.float32)
    pw = (y == 0).sum() / (y == 1).sum()

    # ============================================================
    # STEP 2: Feature Selection
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 2: Feature Selection")
    print("=" * 60)

    selected_feats, imp_df = feature_selection_cb(X, y, cols)
    sel_idx = [cols.index(f) for f in selected_feats]
    X_sel = X[:, sel_idx]
    X_te_sel = X_te[:, sel_idx]
    print(f"Using {len(selected_feats)} features")

    # ============================================================
    # STEP 3: Optuna CatBoost 튜닝
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: Optuna CatBoost 튜닝")
    print("=" * 60)

    best_cb_params = optuna_catboost(X_sel, y, n_trials=60)

    # ============================================================
    # STEP 4: Multi-seed 학습 (선택된 피처)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 4: Multi-seed 학습")
    print("=" * 60)

    SEEDS = [42, 123, 456, 789, 2024]

    print("\n--- CatBoost (Optuna tuned) ---")
    oof_cb, tst_cb = train_cb_multi_seed(X_sel, y, X_te_sel, best_cb_params, SEEDS, n_folds=N_FOLDS)
    t_cb, f_cb = find_best_threshold(y, oof_cb)
    print(f"  CB multi-seed: OOF F1={f_cb:.4f}")

    print("\n--- LightGBM ---")
    oof_lgb, tst_lgb = train_lgb_multi_seed(X_sel, y, X_te_sel, SEEDS, n_folds=N_FOLDS, pw=pw)
    t_lgb, f_lgb = find_best_threshold(y, oof_lgb)
    print(f"  LGB multi-seed: OOF F1={f_lgb:.4f}")

    print("\n--- XGBoost ---")
    oof_xgb, tst_xgb = train_xgb_multi_seed(X_sel, y, X_te_sel, SEEDS, n_folds=N_FOLDS, pw=pw)
    t_xgb, f_xgb = find_best_threshold(y, oof_xgb)
    print(f"  XGB multi-seed: OOF F1={f_xgb:.4f}")

    # ============================================================
    # STEP 5: 앙상블
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 5: 앙상블")
    print("=" * 60)

    strats = {}

    # CB solo
    strats["cb_solo"] = (f_cb, t_cb, tst_cb, oof_cb)
    print(f"CB solo: F1={f_cb:.4f}")

    # Simple avg
    oof_avg = (oof_cb + oof_lgb + oof_xgb) / 3
    tst_avg = (tst_cb + tst_lgb + tst_xgb) / 3
    t, f = find_best_threshold(y, oof_avg)
    strats["avg3"] = (f, t, tst_avg, oof_avg)
    print(f"Avg3: F1={f:.4f}")

    # F1-weighted
    f1s = np.array([f_lgb, f_cb, f_xgb])
    w = f1s / f1s.sum()
    oof_w = w[0]*oof_lgb + w[1]*oof_cb + w[2]*oof_xgb
    tst_w = w[0]*tst_lgb + w[1]*tst_cb + w[2]*tst_xgb
    t, f = find_best_threshold(y, oof_w)
    strats["f1w"] = (f, t, tst_w, oof_w)
    print(f"F1-weighted ({w.round(3)}): F1={f:.4f}")

    # Rank avg
    oof_r = (rankdata(oof_lgb) + rankdata(oof_cb) + rankdata(oof_xgb)) / (3*len(y))
    tst_r = (rankdata(tst_lgb) + rankdata(tst_cb) + rankdata(tst_xgb)) / (3*len(X_te))
    t, f = find_best_threshold(y, oof_r)
    strats["rank3"] = (f, t, tst_r, oof_r)
    print(f"Rank3: F1={f:.4f}")

    # CB+LGB avg (XGB 제외)
    oof_cl = (oof_cb + oof_lgb) / 2
    tst_cl = (tst_cb + tst_lgb) / 2
    t, f = find_best_threshold(y, oof_cl)
    strats["cb_lgb"] = (f, t, tst_cl, oof_cl)
    print(f"CB+LGB: F1={f:.4f}")

    # Stacking
    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sX = np.column_stack([oof_lgb, oof_cb, oof_xgb])
    sX_te = np.column_stack([tst_lgb, tst_cb, tst_xgb])
    oof_st = np.zeros(len(y))
    tst_st = np.zeros(len(X_te))
    for tri, vai in skf2.split(X, y):
        sc = StandardScaler()
        meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        meta.fit(sc.fit_transform(sX[tri]), y[tri])
        oof_st[vai] = meta.predict_proba(sc.transform(sX[vai]))[:, 1]
        tst_st += meta.predict_proba(sc.transform(sX_te))[:, 1] / 5
    t, f = find_best_threshold(y, oof_st)
    strats["stack"] = (f, t, tst_st, oof_st)
    print(f"Stacking: F1={f:.4f}")

    # CB+XGB avg
    oof_cx = (oof_cb + oof_xgb) / 2
    tst_cx = (tst_cb + tst_xgb) / 2
    t, f = find_best_threshold(y, oof_cx)
    strats["cb_xgb"] = (f, t, tst_cx, oof_cx)
    print(f"CB+XGB: F1={f:.4f}")

    best_name = max(strats, key=lambda k: strats[k][0])
    best_f1, best_t, best_tst, best_oof = strats[best_name]
    print(f"\n>>> Best: {best_name} (OOF F1={best_f1:.4f})")

    # ============================================================
    # STEP 6: 제출 파일
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 6: 제출 파일 생성")
    print("=" * 60)

    pos_rate = y.mean()

    for sn, (sf, st, sp, so) in strats.items():
        p_oof = (sp >= st).astype(int)
        tk = topk_threshold(sp, pos_rate)
        p_tr = (sp >= tk).astype(int)
        tk25 = topk_threshold(sp, 0.25)
        p_25 = (sp >= tk25).astype(int)
        tk20 = topk_threshold(sp, 0.20)
        p_20 = (sp >= tk20).astype(int)

        for tag, preds in [("oof", p_oof), ("trainrate", p_tr), ("rate25", p_25), ("rate20", p_20)]:
            s = sub.copy()
            s["completed"] = preds
            fn = f"submission_v4_{sn}_{tag}.csv"
            s.to_csv(DATA_DIR / fn, index=False)

        print(f"[{sn}] F1={sf:.4f} | oof_pos={p_oof.sum()} | tr_rate_pos={p_tr.sum()} "
              f"| r25_pos={p_25.sum()} | r20_pos={p_20.sum()}")

    # ============================================================
    # FINAL
    # ============================================================
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    print(f"\nBest: {best_name} (OOF F1={best_f1:.4f} @t={best_t:.3f})")
    print(classification_report(y, (best_oof >= best_t).astype(int), digits=4))

    tr_t = np.quantile(best_oof, 1 - pos_rate)
    f1_tr = f1_score(y, (best_oof >= tr_t).astype(int))
    print(f"Trainrate threshold={tr_t:.3f} → F1={f1_tr:.4f}")

    print("\n추천 제출:")
    print(f"  1순위: submission_v4_{best_name}_trainrate.csv")
    print(f"  2순위: submission_v4_{best_name}_rate25.csv")
    print(f"  안전: submission_v4_{best_name}_rate20.csv")

    # Feature importance (top 25)
    print("\n--- Selected Features (Top 25) ---")
    print(imp_df.head(25).to_string(index=False))

    return best_f1


if __name__ == "__main__":
    f1 = main()
    print(f"\n{'✅ 목표 달성!' if f1 >= 0.50 else '⚠️ 추가 개선 필요'} OOF F1 = {f1:.4f}")
