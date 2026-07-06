"""
BDA 학회 10기 수료 예측 파이프라인 v5
=====================================
핵심 개선: Adversarial Validation 기반 도메인 시프트 대응
- Adversarial AUC=1.0 → school1, major1_1/1_2는 9기→10기 완전 시프트
- 시프트 피처 제거 → OOF-LB gap 최소화
- Pseudo-labeling으로 test 분포 적응
- Optuna 재튜닝 (시프트 제거 후)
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
# 2. 전처리 (시프트 피처 제거 강화)
# ============================================================
def preprocess(df):
    df = df.copy()
    # v5: 시프트 피처 적극적 제거
    # school1: adversarial imp=340 (최고)
    # major1_1, major1_2: adversarial imp=60,15
    # generation: imp=200
    # class2: imp=6, 기수별 과목 변경 가능성
    drop_cols = [
        "ID", "generation", "nationality",
        "school1",       # ★ 시프트 최대 요인
        "major1_1",      # ★ 시프트 요인
        "major1_2",      # ★ 시프트 요인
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

    # 기본 파생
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

    # class2 관련 (값 자체 대신 이진만 유지 → 시프트 경감)
    if "class2" in df.columns:
        df["has_class2"] = df["class2"].notna().astype(int)
        df.drop(columns=["class2"], inplace=True)  # v5: class2 값 제거 (시프트)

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
    df["time_input_sq"] = ti ** 2
    df["time_input_log"] = np.log1p(ti)
    df["is_high_semester"] = (cs >= 6).astype(int)
    df["commitment_per_cert"] = df["commitment_index"] / (df.get("cert_count", 0) + 1)
    df["hclass_x_loyalty"] = df.get("high_completion_class", 0) * df.get("loyalty_score", 0)

    return df


# ============================================================
# 3. Encoding
# ============================================================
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
# 5. Optuna CatBoost
# ============================================================
def optuna_catboost(X, y, n_trials=80, n_folds=7):
    print(f"\nOptuna CatBoost ({n_trials} trials, {n_folds}-fold)...")

    def objective(trial):
        params = dict(
            iterations=trial.suggest_int("iterations", 200, 1000),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            depth=trial.suggest_int("depth", 3, 7),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 5, 60),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            random_strength=trial.suggest_float("random_strength", 0.5, 10.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 5.0),
            auto_class_weights="Balanced",
            random_seed=42, verbose=0,
            eval_metric="Logloss", early_stopping_rounds=50,
        )
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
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
    return study.best_params, study.best_value


def optuna_lgb(X, y, n_trials=50, n_folds=7):
    print(f"\nOptuna LGB ({n_trials} trials, {n_folds}-fold)...")

    def objective(trial):
        params = dict(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            n_estimators=trial.suggest_int("n_estimators", 200, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 8, 48),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 50),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.01, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.01, 5.0, log=True),
            is_unbalance=True,
            random_state=42, verbose=-1, n_jobs=1,
        )
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        oof = np.zeros(len(y))
        for tri, vai in skf.split(X, y):
            m = lgb.LGBMClassifier(**params)
            m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            oof[vai] = m.predict_proba(X[vai])[:, 1]
        _, f = find_best_threshold(y, oof)
        return f

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"  Best F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    return study.best_params, study.best_value


def optuna_xgb(X, y, pw, n_trials=50, n_folds=7):
    print(f"\nOptuna XGB ({n_trials} trials, {n_folds}-fold)...")

    def objective(trial):
        params = dict(
            objective="binary:logistic", eval_metric="logloss",
            n_estimators=trial.suggest_int("n_estimators", 200, 800),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            min_child_weight=trial.suggest_int("min_child_weight", 3, 30),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.01, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.01, 5.0, log=True),
            scale_pos_weight=pw,
            random_state=42, verbosity=0,
            tree_method="hist", n_jobs=1,
        )
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        oof = np.zeros(len(y))
        for tri, vai in skf.split(X, y):
            m = xgb.XGBClassifier(**params)
            m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])], verbose=False)
            oof[vai] = m.predict_proba(X[vai])[:, 1]
        _, f = find_best_threshold(y, oof)
        return f

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"  Best F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    return study.best_params, study.best_value


# ============================================================
# 6. 학습 함수
# ============================================================
def train_model_multi_seed(model_type, X, y, X_te, params, seeds, n_folds=7, pw=2.35):
    oof_all = np.zeros(len(y))
    tst_all = np.zeros(len(X_te))

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        tst = np.zeros(len(X_te))

        for tri, vai in skf.split(X, y):
            if model_type == "cb":
                p = {k: v for k, v in params.items()}
                p["random_seed"] = seed
                p["auto_class_weights"] = "Balanced"
                p["verbose"] = 0
                p["eval_metric"] = "Logloss"
                p["early_stopping_rounds"] = 50
                m = cb.CatBoostClassifier(**p)
                m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
            elif model_type == "lgb":
                p = {k: v for k, v in params.items()}
                p["random_state"] = seed
                p["is_unbalance"] = True
                p["verbose"] = -1
                p["n_jobs"] = 1
                p["objective"] = "binary"
                p["metric"] = "binary_logloss"
                p["boosting_type"] = "gbdt"
                m = lgb.LGBMClassifier(**p)
                m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            elif model_type == "xgb":
                p = {k: v for k, v in params.items()}
                p["random_state"] = seed
                p["scale_pos_weight"] = pw
                p["verbosity"] = 0
                p["tree_method"] = "hist"
                p["n_jobs"] = 1
                p["objective"] = "binary:logistic"
                p["eval_metric"] = "logloss"
                m = xgb.XGBClassifier(**p)
                m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])], verbose=False)

            oof[vai] = m.predict_proba(X[vai])[:, 1]
            tst += m.predict_proba(X_te)[:, 1] / n_folds

        t_, f_ = find_best_threshold(y, oof)
        print(f"  {model_type} seed={seed}: OOF F1={f_:.4f}")
        oof_all += oof / len(seeds)
        tst_all += tst / len(seeds)

    t_, f_ = find_best_threshold(y, oof_all)
    print(f"  {model_type} multi-seed: OOF F1={f_:.4f}")
    return oof_all, tst_all


# ============================================================
# 7. Pseudo-labeling
# ============================================================
def pseudo_label_retrain(X, y, X_te, tst_prob, model_type, params, seeds,
                         confidence_high=0.75, confidence_low=0.20, n_folds=7, pw=2.35):
    """
    고신뢰 test 예측을 pseudo-label로 추가하여 재학습
    """
    mask_pos = tst_prob >= confidence_high
    mask_neg = tst_prob <= confidence_low
    mask = mask_pos | mask_neg

    n_pseudo = mask.sum()
    if n_pseudo < 10:
        print(f"  Pseudo-label: too few ({n_pseudo}), skipping")
        return None, None

    X_pseudo = X_te[mask]
    y_pseudo = mask_pos[mask].astype(int)
    print(f"  Pseudo-label: {n_pseudo} samples (pos={y_pseudo.sum()}, neg={(1-y_pseudo).sum()})")

    X_aug = np.vstack([X, X_pseudo])
    y_aug = np.concatenate([y, y_pseudo])

    # 재학습 (pseudo-label 포함, OOF는 원본에서만 측정)
    oof_all = np.zeros(len(y))
    tst_all = np.zeros(len(X_te))

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        tst = np.zeros(len(X_te))

        for tri, vai in skf.split(X, y):
            # train fold + all pseudo labels
            X_fold_train = np.vstack([X[tri], X_pseudo])
            y_fold_train = np.concatenate([y[tri], y_pseudo])

            if model_type == "cb":
                p = {k: v for k, v in params.items()}
                p["random_seed"] = seed
                p["auto_class_weights"] = "Balanced"
                p["verbose"] = 0
                p["eval_metric"] = "Logloss"
                p["early_stopping_rounds"] = 50
                m = cb.CatBoostClassifier(**p)
                m.fit(cb.Pool(X_fold_train, y_fold_train), eval_set=cb.Pool(X[vai], y[vai]))
            elif model_type == "lgb":
                p = {k: v for k, v in params.items()}
                p["random_state"] = seed
                p["is_unbalance"] = True
                p["verbose"] = -1
                p["n_jobs"] = 1
                p["objective"] = "binary"
                p["metric"] = "binary_logloss"
                p["boosting_type"] = "gbdt"
                m = lgb.LGBMClassifier(**p)
                m.fit(X_fold_train, y_fold_train, eval_set=[(X[vai], y[vai])],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            elif model_type == "xgb":
                p = {k: v for k, v in params.items()}
                p["random_state"] = seed
                p["scale_pos_weight"] = pw
                p["verbosity"] = 0
                p["tree_method"] = "hist"
                p["n_jobs"] = 1
                p["objective"] = "binary:logistic"
                p["eval_metric"] = "logloss"
                m = xgb.XGBClassifier(**p)
                m.fit(X_fold_train, y_fold_train, eval_set=[(X[vai], y[vai])], verbose=False)

            oof[vai] = m.predict_proba(X[vai])[:, 1]
            tst += m.predict_proba(X_te)[:, 1] / n_folds

        oof_all += oof / len(seeds)
        tst_all += tst / len(seeds)

    t_, f_ = find_best_threshold(y, oof_all)
    print(f"  Pseudo-label {model_type}: OOF F1={f_:.4f}")
    return oof_all, tst_all


# ============================================================
# 8. 메인
# ============================================================
def main():
    np.random.seed(42)

    print("\n" + "=" * 60)
    print("STEP 1: 전처리 + TF-IDF (시프트 피처 제거)")
    print("=" * 60)

    target = train_raw["completed"].copy()

    # TF-IDF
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

    # CV fold
    N_FOLDS = 7
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(tr, target))

    # Target Encoding: major_field만 (school1 제거했으므로)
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

    cols = sorted(set(tr.columns) & set(te.columns))
    tr, te = tr[cols], te[cols]
    print(f"\nTotal features: {len(cols)} (school1,major1_1/2 removed)")

    X = tr.values.astype(np.float32)
    y = target.values
    X_te = te.values.astype(np.float32)
    pw = (y == 0).sum() / (y == 1).sum()

    # ============================================================
    # STEP 2: Optuna 모든 모델 튜닝
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 2: Optuna 하이퍼파라미터 튜닝")
    print("=" * 60)

    cb_params, cb_best = optuna_catboost(X, y, n_trials=80, n_folds=N_FOLDS)
    lgb_params, lgb_best = optuna_lgb(X, y, n_trials=50, n_folds=N_FOLDS)
    xgb_params, xgb_best = optuna_xgb(X, y, pw, n_trials=50, n_folds=N_FOLDS)

    # ============================================================
    # STEP 3: Multi-seed 학습
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: Multi-seed 학습 (5 seeds)")
    print("=" * 60)

    SEEDS = [42, 123, 456, 789, 2024]

    print("\n--- CatBoost ---")
    oof_cb, tst_cb = train_model_multi_seed("cb", X, y, X_te, cb_params, SEEDS, N_FOLDS)

    print("\n--- LightGBM ---")
    oof_lgb, tst_lgb = train_model_multi_seed("lgb", X, y, X_te, lgb_params, SEEDS, N_FOLDS, pw)

    print("\n--- XGBoost ---")
    oof_xgb, tst_xgb = train_model_multi_seed("xgb", X, y, X_te, xgb_params, SEEDS, N_FOLDS, pw)

    # ============================================================
    # STEP 4: Pseudo-labeling (CB만)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 4: Pseudo-labeling")
    print("=" * 60)

    oof_cb_pl, tst_cb_pl = pseudo_label_retrain(
        X, y, X_te, tst_cb, "cb", cb_params, SEEDS,
        confidence_high=0.70, confidence_low=0.25, n_folds=N_FOLDS, pw=pw
    )

    # ============================================================
    # STEP 5: 앙상블
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 5: 앙상블 전략")
    print("=" * 60)

    strats = {}

    # CB solo
    t, f = find_best_threshold(y, oof_cb)
    strats["cb"] = (f, t, tst_cb, oof_cb)
    print(f"CB: F1={f:.4f}")

    # CB pseudo-labeled
    if oof_cb_pl is not None:
        t, f = find_best_threshold(y, oof_cb_pl)
        strats["cb_pl"] = (f, t, tst_cb_pl, oof_cb_pl)
        print(f"CB+PL: F1={f:.4f}")

    # LGB solo
    t, f = find_best_threshold(y, oof_lgb)
    strats["lgb"] = (f, t, tst_lgb, oof_lgb)
    print(f"LGB: F1={f:.4f}")

    # XGB solo
    t, f = find_best_threshold(y, oof_xgb)
    strats["xgb"] = (f, t, tst_xgb, oof_xgb)
    print(f"XGB: F1={f:.4f}")

    # Avg CB+LGB
    oof_cl = (oof_cb + oof_lgb) / 2
    tst_cl = (tst_cb + tst_lgb) / 2
    t, f = find_best_threshold(y, oof_cl)
    strats["cb_lgb"] = (f, t, tst_cl, oof_cl)
    print(f"CB+LGB: F1={f:.4f}")

    # Avg all 3
    oof_avg = (oof_cb + oof_lgb + oof_xgb) / 3
    tst_avg = (tst_cb + tst_lgb + tst_xgb) / 3
    t, f = find_best_threshold(y, oof_avg)
    strats["avg3"] = (f, t, tst_avg, oof_avg)
    print(f"Avg3: F1={f:.4f}")

    # F1-weighted
    f1s = np.array([find_best_threshold(y, oof_lgb)[1],
                    find_best_threshold(y, oof_cb)[1],
                    find_best_threshold(y, oof_xgb)[1]])
    w = f1s / f1s.sum()
    oof_fw = w[0]*oof_lgb + w[1]*oof_cb + w[2]*oof_xgb
    tst_fw = w[0]*tst_lgb + w[1]*tst_cb + w[2]*tst_xgb
    t, f = find_best_threshold(y, oof_fw)
    strats["f1w"] = (f, t, tst_fw, oof_fw)
    print(f"F1-weighted: F1={f:.4f}")

    # Rank avg
    oof_r = (rankdata(oof_lgb) + rankdata(oof_cb) + rankdata(oof_xgb)) / (3*len(y))
    tst_r = (rankdata(tst_lgb) + rankdata(tst_cb) + rankdata(tst_xgb)) / (3*len(X_te))
    t, f = find_best_threshold(y, oof_r)
    strats["rank3"] = (f, t, tst_r, oof_r)
    print(f"Rank3: F1={f:.4f}")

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

    # CB+PL avg with LGB
    if oof_cb_pl is not None:
        oof_pl_cl = (oof_cb_pl + oof_lgb) / 2
        tst_pl_cl = (tst_cb_pl + tst_lgb) / 2
        t, f = find_best_threshold(y, oof_pl_cl)
        strats["cbpl_lgb"] = (f, t, tst_pl_cl, oof_pl_cl)
        print(f"CB_PL+LGB: F1={f:.4f}")

    best_name = max(strats, key=lambda k: strats[k][0])
    best_f1, best_t, best_tst, best_oof = strats[best_name]
    print(f"\n>>> Best: {best_name} (OOF F1={best_f1:.4f})")

    # ============================================================
    # STEP 6: 제출
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 6: 제출 파일")
    print("=" * 60)

    pos_rate = y.mean()

    for sn, (sf, st, sp, so) in strats.items():
        for rate_name, rate in [("trainrate", pos_rate), ("r30", 0.30), ("r25", 0.25), ("r33", 0.33), ("r20", 0.20)]:
            tk = topk_threshold(sp, rate)
            preds = (sp >= tk).astype(int)
            oof_f1 = f1_score(y, (so >= np.quantile(so, 1 - rate)).astype(int))
            s = sub.copy()
            s["completed"] = preds
            fn = f"submission_v5_{sn}_{rate_name}.csv"
            s.to_csv(DATA_DIR / fn, index=False)

        # OOF optimal threshold 도 생성
        p_oof = (sp >= st).astype(int)
        s = sub.copy()
        s["completed"] = p_oof
        s.to_csv(DATA_DIR / f"submission_v5_{sn}_oofopt.csv", index=False)

        # 요약
        tr_pred = (sp >= topk_threshold(sp, pos_rate)).astype(int)
        oof_f1_tr = f1_score(y, (so >= np.quantile(so, 1 - pos_rate)).astype(int))
        print(f"[{sn}] OOF F1={sf:.4f} | trainrate→pos={tr_pred.sum()} (OOF F1={oof_f1_tr:.4f}) | oofopt→pos={p_oof.sum()}")

    # ============================================================
    # FINAL
    # ============================================================
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)

    print(f"\nBest: {best_name} (OOF F1={best_f1:.4f} @t={best_t:.3f})")
    print(classification_report(y, (best_oof >= best_t).astype(int), digits=4))

    # Trainrate 분석
    tr_t = np.quantile(best_oof, 1 - pos_rate)
    f1_tr = f1_score(y, (best_oof >= tr_t).astype(int))
    print(f"Trainrate threshold={tr_t:.3f} → OOF F1={f1_tr:.4f}")

    # 다양한 rate 분석
    print("\n--- Positive Rate 분석 (best model on test) ---")
    for rate in [0.20, 0.25, 0.30, 0.33, 0.35]:
        tk = topk_threshold(best_tst, rate)
        preds = (best_tst >= tk).astype(int)
        oof_preds = (best_oof >= np.quantile(best_oof, 1 - rate)).astype(int)
        oof_f1 = f1_score(y, oof_preds)
        print(f"  rate={rate:.2f}: test_pos={preds.sum()}, OOF F1={oof_f1:.4f}")

    print("\n추천 제출 (안정성 순):")
    print(f"  1순위 (안전): submission_v5_{best_name}_trainrate.csv")
    print(f"  2순위 (조금 보수적): submission_v5_{best_name}_r25.csv")
    print(f"  3순위 (공격적): submission_v5_{best_name}_r33.csv")

    return best_f1


if __name__ == "__main__":
    f1 = main()
    print(f"\n{'✅ OOF 목표 달성!' if f1 >= 0.50 else '⚠️'} OOF F1 = {f1:.4f}")
