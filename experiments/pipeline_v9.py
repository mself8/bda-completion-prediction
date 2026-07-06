"""
BDA v9: Distribution-Shift Correction + Pseudo-Labeling
========================================================
v8 LB=0.41, v2 LB=0.44 → 목표: 0.50+

핵심 전략:
1. Covariate shift correction (importance weighting)
   - train/test 구분 모델로 P(test|x) 계산
   - train 샘플 중 test와 비슷한 애들에 가중치 ↑
2. Pseudo-labeling (2-round)
   - 1라운드: 기본 모델 → test 고확신 예측 → 훈련 보강
   - 2라운드: 보강된 데이터로 재학습
3. v2(LB=0.44) 예측 블렌딩
   - LB에서 검증된 v2 시그널을 soft prior로 활용
4. 다양한 positive rate 제출
"""

import os, warnings, sys
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import ks_2samp, rankdata

import lightgbm as lgb
import catboost as cb

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "데이터"

train_raw = pd.read_csv(DATA_DIR / "train.csv")
test_raw = pd.read_csv(DATA_DIR / "test.csv")
sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"Train: {train_raw.shape}, Test: {test_raw.shape}")
print(f"Positive rate: {train_raw['completed'].mean():.3f}")


# ============================================================
# 전처리 (v8과 동일 — shift 피처 제거, 텍스트 없음)
# ============================================================
def preprocess(df):
    df = df.copy()
    drop_cols = [
        "ID", "generation", "nationality",
        "school1", "major1_1", "major1_2",
        "incumbents_lecture_scale_reason", "interested_company",
        "expected_domain", "desired_job_except_data", "desired_certificate",
        "class3", "class4",
        "contest_award", "idea_contest", "contest_participation",
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore",
            inplace=True)

    if "completed_semester" in df.columns:
        med = df.loc[df["completed_semester"] <= 14, "completed_semester"].median()
        df.loc[df["completed_semester"] > 14, "completed_semester"] = med
        df["completed_semester"].fillna(med, inplace=True)
    if "time_input" in df.columns:
        df["time_input"].fillna(df["time_input"].median(), inplace=True)
    if "major_data" in df.columns:
        df["major_data"] = df["major_data"].map(
            {True: 1, False: 0, "True": 1, "False": 0}
        ).fillna(0).astype(int)
    if "certificate_acquisition" in df.columns:
        cert = df["certificate_acquisition"].fillna("없음")
        df["is_cert_holder"] = (cert.str.strip() != "없음").astype(int)
        df["cert_count"] = cert.apply(
            lambda x: 0 if x.strip() == "없음" else len(x.split(","))
        )
        df.drop(columns=["certificate_acquisition"], inplace=True)
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        for c in prev_cols:
            df[c].fillna("해당없음", inplace=True)
        df["prior_class_count"] = df[prev_cols].apply(
            lambda row: sum(1 for v in row if v != "해당없음"), axis=1
        )
        df.drop(columns=prev_cols, inplace=True)
    if "re_registration" in df.columns:
        df["is_re_registration"] = (df["re_registration"] == "예").astype(int)
        df.drop(columns=["re_registration"], inplace=True)
    if "desired_job" in df.columns:
        dj = df["desired_job"].fillna("")
        df["desired_job_count"] = dj.apply(
            lambda x: len(x.split(",")) if x.strip() else 0
        )
        data_kw = ["데이터 분석가", "데이터 사이언티스트", "데이터 엔지니어",
                    "AI", "머신러닝"]
        df["wants_data_job"] = dj.apply(
            lambda x: int(any(k in x for k in data_kw))
        )
        df.drop(columns=["desired_job"], inplace=True)
    if "onedayclass_topic" in df.columns:
        oc = df["onedayclass_topic"].fillna("")
        df["onedayclass_count"] = oc.apply(
            lambda x: len(x.split(",")) if x.strip() else 0
        )
        df.drop(columns=["onedayclass_topic"], inplace=True)
    return df


def add_features(df):
    df = df.copy()
    cs = df["completed_semester"]
    ti = df["time_input"]
    df["time_per_semester"] = ti / (cs + 1)
    df["commitment_index"] = ti * (cs + 1)
    df["time_input_log"] = np.log1p(ti)
    df["is_high_semester"] = (cs >= 6).astype(int)
    df["cert_x_major"] = df.get("is_cert_holder", 0) * df.get("major_data", 0)
    df["is_returning"] = (
        (df.get("is_re_registration", 0) == 1) |
        (df.get("prior_class_count", 0) > 0)
    ).astype(int)
    df["returning_x_time"] = df["is_returning"] * ti
    if "class2" in df.columns:
        df["has_class2"] = df["class2"].notna().astype(int)
        df.drop(columns=["class2"], inplace=True)
    if "class1" in df.columns:
        df["high_completion_class"] = df["class1"].isin([6, 12]).astype(int)
    if "job" in df.columns:
        df["career_urgency"] = (
            (df["job"] == "취준생") & (ti >= 2)
        ).astype(int)
    df["late_semester_non_data"] = (
        (cs >= 6) & (df.get("major_data", 0) == 0)
    ).astype(int)
    return df


def encode_data(tr, te, target, folds):
    te_target_cols = [
        c for c in tr.select_dtypes("object").columns if tr[c].nunique() > 15
    ]
    if te_target_cols:
        gm = target.mean()
        for col in te_target_cols:
            te_col = f"{col}_te"
            enc = np.full(len(tr), gm)
            for tr_idx, val_idx in folds:
                grp = pd.DataFrame(
                    {"v": tr.iloc[tr_idx][col], "t": target.iloc[tr_idx]}
                )
                agg = grp.groupby("v")["t"].agg(["sum", "count"])
                agg["e"] = (agg["sum"] + 20 * gm) / (agg["count"] + 20)
                enc[val_idx] = (
                    tr.iloc[val_idx][col].map(agg["e"]).fillna(gm).values
                )
            full_grp = pd.DataFrame({"v": tr[col], "t": target})
            full_agg = full_grp.groupby("v")["t"].agg(["sum", "count"])
            full_agg["e"] = (full_agg["sum"] + 20 * gm) / (
                full_agg["count"] + 20
            )
            tr[te_col] = enc
            te[te_col] = te[col].map(full_agg["e"]).fillna(gm).values
        tr.drop(columns=te_target_cols, inplace=True)
        te.drop(columns=te_target_cols, inplace=True)

    cat_cols = tr.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        tr[col] = tr[col].fillna("UNKNOWN").astype(str)
        te[col] = te[col].fillna("UNKNOWN").astype(str)
        le = LabelEncoder()
        le.fit(list(set(tr[col].tolist() + te[col].tolist())))
        tr[col] = le.transform(tr[col])
        te[col] = le.transform(te[col])
    return tr, te


def filter_stable_features(X_tr, X_te, names, threshold=0.15):
    stable = []
    dropped = []
    for i, fn in enumerate(names):
        stat, _ = ks_2samp(X_tr[:, i], X_te[:, i])
        if stat <= threshold:
            stable.append(i)
        else:
            dropped.append((fn, stat))
    if dropped:
        print(f"  [KS] Dropped {len(dropped)} features (>{threshold}):")
        for fn, s in sorted(dropped, key=lambda x: -x[1])[:10]:
            print(f"    {fn}: KS={s:.3f}")
    print(f"  [KS] Retained: {len(stable)}/{len(names)}")
    return stable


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
# 1. Covariate Shift Importance Weighting
# ============================================================
def compute_importance_weights(X_tr, X_te, clip_range=(0.2, 5.0)):
    """
    Train/test 구분 모델 학습 → P(test|x) → importance weight
    w(x) = P(test|x) / P(train|x) * (N_train / N_test)
    weight가 높은 train 샘플 = test와 비슷한 패턴
    """
    N_tr, N_te = len(X_tr), len(X_te)
    X_all = np.vstack([X_tr, X_te])
    y_domain = np.array([0] * N_tr + [1] * N_te)

    # 5-fold domain classifier
    p_test = np.zeros(N_tr + N_te)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tri, vai in skf.split(X_all, y_domain):
        m = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            num_leaves=8, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8,
            verbose=-1, n_jobs=1, random_state=42,
        )
        m.fit(X_all[tri], y_domain[tri])
        p_test[vai] = m.predict_proba(X_all[vai])[:, 1]

    p_train_samples = p_test[:N_tr]  # P(test|x) for train samples
    adv_auc = roc_auc_score(y_domain, p_test)
    print(f"  Domain classifier AUC: {adv_auc:.4f}")

    # importance weight = P(test|x) / (1 - P(test|x)) * (N_train / N_test)
    eps = 1e-6
    raw_w = (p_train_samples + eps) / (1 - p_train_samples + eps)
    # Normalize so mean = 1
    raw_w = raw_w / raw_w.mean()
    # Clip extremes
    weights = np.clip(raw_w, clip_range[0], clip_range[1])
    weights = weights / weights.mean()  # re-normalize

    print(f"  Weights: min={weights.min():.3f} mean={weights.mean():.3f} "
          f"max={weights.max():.3f} std={weights.std():.3f}")
    print(f"  Top quartile coverage: "
          f"{(weights > np.quantile(weights, 0.75)).sum()} samples")

    return weights


# ============================================================
# 2. CatBoost with sample weights
# ============================================================
def train_cb_weighted(X, y, X_te, weights, n_folds=5, seeds=None,
                      params=None, label=""):
    """CatBoost with importance weights"""
    if seeds is None:
        seeds = [42]
    if params is None:
        params = dict(
            iterations=300, learning_rate=0.05, depth=5,
            l2_leaf_reg=5.0, min_data_in_leaf=20,
            auto_class_weights="Balanced",
            random_strength=1.0, bagging_temperature=1.0,
            verbose=0, eval_metric="Logloss",
            early_stopping_rounds=30,
        )

    N, M = len(y), len(X_te)
    oof = np.zeros(N)
    tst = np.zeros(M)

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True,
                              random_state=seed)
        for tri, vai in skf.split(X, y):
            w_tri = weights[tri] if weights is not None else None
            pool_tr = cb.Pool(X[tri], y[tri], weight=w_tri)
            pool_va = cb.Pool(X[vai], y[vai])

            m = cb.CatBoostClassifier(**{**params, "random_seed": seed})
            m.fit(pool_tr, eval_set=pool_va)
            oof[vai] += m.predict_proba(X[vai])[:, 1] / len(seeds)
            tst += m.predict_proba(X_te)[:, 1] / (n_folds * len(seeds))

    t, f = find_best_threshold(y, oof)
    print(f"  {label}: OOF F1={f:.4f}")
    return oof, tst


def train_lgb_weighted(X, y, X_te, weights, n_folds=5, seeds=None,
                       params=None, label=""):
    """LightGBM with importance weights"""
    if seeds is None:
        seeds = [42]
    if params is None:
        params = dict(
            objective="binary", metric="binary_logloss",
            boosting_type="gbdt",
            n_estimators=300, learning_rate=0.05,
            num_leaves=31, max_depth=5,
            min_child_samples=20, subsample=0.80,
            colsample_bytree=0.80, reg_alpha=0.1,
            reg_lambda=1.0, is_unbalance=True,
            verbose=-1, n_jobs=1,
        )

    N, M = len(y), len(X_te)
    oof = np.zeros(N)
    tst = np.zeros(M)

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True,
                              random_state=seed)
        for tri, vai in skf.split(X, y):
            m = lgb.LGBMClassifier(**{**params, "random_state": seed})
            m.fit(
                X[tri], y[tri],
                sample_weight=weights[tri] if weights is not None else None,
                eval_set=[(X[vai], y[vai])],
                callbacks=[lgb.early_stopping(30, verbose=False),
                           lgb.log_evaluation(0)],
            )
            oof[vai] += m.predict_proba(X[vai])[:, 1] / len(seeds)
            tst += m.predict_proba(X_te)[:, 1] / (n_folds * len(seeds))

    t, f = find_best_threshold(y, oof)
    print(f"  {label}: OOF F1={f:.4f}")
    return oof, tst


# ============================================================
# 3. Pseudo-labeling
# ============================================================
def pseudo_label_round(X_tr, y_tr, X_te, weights_tr,
                       oof_proba, tst_proba,
                       conf_high=0.75, conf_low=0.15,
                       label="PL"):
    """
    고확신 test 예측을 pseudo-label로 추가하여 재학습.
    - tst_proba >= conf_high → label=1
    - tst_proba <= conf_low → label=0
    """
    mask_pos = tst_proba >= conf_high
    mask_neg = tst_proba <= conf_low
    n_pos = mask_pos.sum()
    n_neg = mask_neg.sum()

    if n_pos + n_neg < 10:
        print(f"  [{label}] Too few pseudo-labels: {n_pos}+{n_neg}={n_pos+n_neg}")
        return None, None

    print(f"  [{label}] Pseudo-labels: {n_pos} pos + {n_neg} neg = {n_pos+n_neg} "
          f"(of {len(X_te)} test)")

    # Combine
    X_pl = np.vstack([
        X_tr,
        X_te[mask_pos],
        X_te[mask_neg],
    ])
    y_pl = np.concatenate([
        y_tr,
        np.ones(n_pos, dtype=int),
        np.zeros(n_neg, dtype=int),
    ])
    # pseudo-label에는 낮은 가중치 (noise 방지)
    pl_weight = 0.5
    w_pl = np.concatenate([
        weights_tr,
        np.full(n_pos, pl_weight),
        np.full(n_neg, pl_weight),
    ])

    print(f"  [{label}] Augmented: {len(X_pl)} samples (orig {len(X_tr)})")

    # 재학습 (전체 retrain, no fold → 바로 test 예측)
    N_FOLDS = 5
    oof_new = np.zeros(len(y_pl))
    tst_new = np.zeros(len(X_te))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    cb_p = dict(
        iterations=300, learning_rate=0.05, depth=5,
        l2_leaf_reg=5.0, min_data_in_leaf=20,
        auto_class_weights="Balanced",
        random_strength=1.0, bagging_temperature=1.0,
        verbose=0, eval_metric="Logloss",
        early_stopping_rounds=30,
    )

    for tri, vai in skf.split(X_pl, y_pl):
        pool_tr = cb.Pool(X_pl[tri], y_pl[tri], weight=w_pl[tri])
        pool_va = cb.Pool(X_pl[vai], y_pl[vai])
        m = cb.CatBoostClassifier(**{**cb_p, "random_seed": 42})
        m.fit(pool_tr, eval_set=pool_va)
        oof_new[vai] = m.predict_proba(X_pl[vai])[:, 1]
        tst_new += m.predict_proba(X_te)[:, 1] / N_FOLDS

    # OOF는 원래 train 부분만 (pseudo 제외)
    oof_orig = oof_new[:len(y_tr)]
    t, f = find_best_threshold(y_tr, oof_orig)
    print(f"  [{label}] After PL: OOF F1={f:.4f}")

    return oof_orig, tst_new


# ============================================================
# Main
# ============================================================
def main():
    np.random.seed(42)
    target = train_raw["completed"].copy()
    y = target.values
    pos_rate = y.mean()
    N = len(y)

    # ──────────────────────────────
    # STEP 1: 전처리
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: 전처리")
    print("=" * 60)

    tr = preprocess(train_raw)
    te = preprocess(test_raw)
    tr = add_features(tr)
    te = add_features(te)
    if "completed" in tr.columns:
        tr.drop(columns=["completed"], inplace=True)

    N_FOLDS = 5
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(tr, target))
    tr, te = encode_data(tr, te, target, folds)

    for col in tr.columns:
        if tr[col].isnull().any():
            m_ = tr[col].median()
            tr[col].fillna(m_, inplace=True)
            te[col].fillna(m_, inplace=True)

    feature_names = sorted(set(tr.columns) & set(te.columns))
    tr, te = tr[feature_names], te[feature_names]
    X_all = tr.values.astype(np.float32)
    X_te_all = te.values.astype(np.float32)
    M = len(X_te_all)

    # KS 필터
    stable_idx = filter_stable_features(
        X_all, X_te_all, feature_names, threshold=0.15
    )
    stable_names = [feature_names[i] for i in stable_idx]
    X = X_all[:, stable_idx]
    X_te = X_te_all[:, stable_idx]
    print(f"  Stable features: {len(stable_names)}")

    # ──────────────────────────────
    # STEP 2: Importance Weighting
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Covariate Shift Importance Weights")
    print("=" * 60)

    weights = compute_importance_weights(X, X_te, clip_range=(0.2, 5.0))

    # 가중치 없는 버전도 비교용
    uniform_w = np.ones(N)

    # ──────────────────────────────
    # STEP 3: 기본 모델 학습
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: 기본 모델 학습")
    print("=" * 60)

    cb_params = dict(
        iterations=300, learning_rate=0.05, depth=5,
        l2_leaf_reg=5.0, min_data_in_leaf=20,
        auto_class_weights="Balanced",
        random_strength=1.0, bagging_temperature=1.0,
        verbose=0, eval_metric="Logloss",
        early_stopping_rounds=30,
    )
    cb_params_strong = dict(
        iterations=250, learning_rate=0.03, depth=4,
        l2_leaf_reg=10.0, min_data_in_leaf=30,
        auto_class_weights="Balanced",
        random_strength=2.0, bagging_temperature=1.5,
        verbose=0, eval_metric="Logloss",
        early_stopping_rounds=30,
    )
    lgb_params = dict(
        objective="binary", metric="binary_logloss",
        boosting_type="gbdt",
        n_estimators=300, learning_rate=0.05,
        num_leaves=31, max_depth=5,
        min_child_samples=20, subsample=0.80,
        colsample_bytree=0.80, reg_alpha=0.1,
        reg_lambda=1.0, is_unbalance=True,
        verbose=-1, n_jobs=1,
    )

    results = {}

    # A: CB 기본 (가중치 없음) — v8 재현
    oof_a, tst_a = train_cb_weighted(
        X, y, X_te, uniform_w, seeds=[42], params=cb_params,
        label="CB baseline"
    )
    results["cb_base"] = {"oof": oof_a, "tst": tst_a}

    # B: CB + importance weighting
    oof_b, tst_b = train_cb_weighted(
        X, y, X_te, weights, seeds=[42], params=cb_params,
        label="CB weighted"
    )
    results["cb_iw"] = {"oof": oof_b, "tst": tst_b}

    # C: CB strong reg + importance weighting
    oof_c, tst_c = train_cb_weighted(
        X, y, X_te, weights, seeds=[42], params=cb_params_strong,
        label="CB strong+IW"
    )
    results["cb_strong_iw"] = {"oof": oof_c, "tst": tst_c}

    # D: LGB + importance weighting
    oof_d, tst_d = train_lgb_weighted(
        X, y, X_te, weights, seeds=[42], params=lgb_params,
        label="LGB weighted"
    )
    results["lgb_iw"] = {"oof": oof_d, "tst": tst_d}

    # E: CB 3-seed + importance weighting
    oof_e, tst_e = train_cb_weighted(
        X, y, X_te, weights, seeds=[42, 123, 2024], params=cb_params,
        label="CB 3seed+IW"
    )
    results["cb_3s_iw"] = {"oof": oof_e, "tst": tst_e}

    # F: CB 3-seed baseline (no IW) 
    oof_f, tst_f = train_cb_weighted(
        X, y, X_te, uniform_w, seeds=[42, 123, 2024], params=cb_params,
        label="CB 3seed base"
    )
    results["cb_3s_base"] = {"oof": oof_f, "tst": tst_f}

    # G: LGB baseline (no IW)
    oof_g, tst_g = train_lgb_weighted(
        X, y, X_te, uniform_w, seeds=[42], params=lgb_params,
        label="LGB baseline"
    )
    results["lgb_base"] = {"oof": oof_g, "tst": tst_g}

    # ──────────────────────────────
    # STEP 4: Pseudo-labeling
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Pseudo-labeling")
    print("=" * 60)

    # 가장 안정적인 모델의 test proba 사용
    # CB+IW 3-seed 기반 pseudo-label
    oof_pl1, tst_pl1 = pseudo_label_round(
        X, y, X_te, weights,
        oof_e, tst_e,
        conf_high=0.72, conf_low=0.18,
        label="PL-R1"
    )
    if oof_pl1 is not None:
        results["cb_pl1"] = {"oof": oof_pl1, "tst": tst_pl1}

    # 더 보수적 threshold로 2차
    oof_pl2, tst_pl2 = pseudo_label_round(
        X, y, X_te, weights,
        oof_e, tst_e,
        conf_high=0.80, conf_low=0.12,
        label="PL-R2 conserv"
    )
    if oof_pl2 is not None:
        results["cb_pl2"] = {"oof": oof_pl2, "tst": tst_pl2}

    # ──────────────────────────────
    # STEP 5: 앙상블 전략
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: 앙상블 전략")
    print("=" * 60)

    strats = {}

    # 개별 모델
    for name in results:
        t, f = find_best_threshold(y, results[name]["oof"])
        strats[name] = (f, t, results[name]["tst"], results[name]["oof"])

    # CB+LGB IW blend
    oof_bl = (results["cb_iw"]["oof"] + results["lgb_iw"]["oof"]) / 2
    tst_bl = (results["cb_iw"]["tst"] + results["lgb_iw"]["tst"]) / 2
    t, f = find_best_threshold(y, oof_bl)
    strats["cb_lgb_iw"] = (f, t, tst_bl, oof_bl)

    # CB 3seed IW + LGB IW blend
    oof_bl2 = (results["cb_3s_iw"]["oof"] + results["lgb_iw"]["oof"]) / 2
    tst_bl2 = (results["cb_3s_iw"]["tst"] + results["lgb_iw"]["tst"]) / 2
    t, f = find_best_threshold(y, oof_bl2)
    strats["cb3s_lgb_iw"] = (f, t, tst_bl2, oof_bl2)

    # Rank blend (IW models)
    oof_rk = (
        rankdata(results["cb_3s_iw"]["oof"])
        + rankdata(results["lgb_iw"]["oof"])
    ) / 2 / N
    tst_rk = (
        rankdata(results["cb_3s_iw"]["tst"])
        + rankdata(results["lgb_iw"]["tst"])
    ) / 2 / M
    t, f = find_best_threshold(y, oof_rk)
    strats["rank_iw"] = (f, t, tst_rk, oof_rk)

    # PL blend (if available)
    if "cb_pl1" in results:
        oof_plb = (results["cb_pl1"]["oof"] + results["cb_3s_iw"]["oof"]) / 2
        tst_plb = (results["cb_pl1"]["tst"] + results["cb_3s_iw"]["tst"]) / 2
        t, f = find_best_threshold(y, oof_plb)
        strats["pl1_cb3s_blend"] = (f, t, tst_plb, oof_plb)

    if "cb_pl2" in results:
        oof_plb2 = (results["cb_pl2"]["oof"] + results["cb_3s_iw"]["oof"]) / 2
        tst_plb2 = (results["cb_pl2"]["tst"] + results["cb_3s_iw"]["tst"]) / 2
        t, f = find_best_threshold(y, oof_plb2)
        strats["pl2_cb3s_blend"] = (f, t, tst_plb2, oof_plb2)

    # ──────────────────────────────
    # STEP 6: v2(LB=0.44) 예측 블렌딩
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6: v2(LB=0.44) 예측 블렌딩")
    print("=" * 60)

    v2_path = DATA_DIR / "submission_cb_solo_trainrate.csv"
    if v2_path.exists():
        v2_preds = pd.read_csv(v2_path)["completed"].values.astype(float)
        # v2의 0/1 예측을 soft signal로: 0→0.3, 1→0.7 (확률처럼)
        v2_soft = np.where(v2_preds == 1, 0.7, 0.3)

        for base_name in ["cb_3s_iw", "cb_iw", "cb_lgb_iw"]:
            if base_name not in strats:
                continue
            base_tst = strats[base_name][2]  # test proba
            base_oof = strats[base_name][3]  # oof proba

            for alpha in [0.2, 0.3, 0.4]:
                # test만 v2와 blend (OOF는 v2가 없으므로 그대로)
                blended_tst = (1 - alpha) * base_tst + alpha * v2_soft
                t, f = find_best_threshold(y, base_oof)
                key = f"v2blend_{base_name}_a{int(alpha*10)}"
                strats[key] = (f, t, blended_tst, base_oof)

    # ──────────────────────────────
    # STEP 7: 결과 정리 + 제출
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 7: 결과 + 제출")
    print("=" * 60)

    print("\n--- 전략별 OOF F1 ---")
    for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
        sf, st, sp, so = strats[sn]
        print(f"  {sn:25s}: OOF F1={sf:.4f}")

    # v2 일치율 분석
    if v2_path.exists():
        v2_p = pd.read_csv(v2_path)["completed"].values

        print("\n--- v2(LB=0.44) 대비 예측 일치율 (trainrate 기준) ---")
        for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
            sf, st, sp, so = strats[sn]
            tk = topk_threshold(sp, pos_rate)
            v9_p = (sp >= tk).astype(int)
            agree = (v2_p == v9_p).sum()
            n_pos = v9_p.sum()
            print(f"  {sn:25s}: v2일치={agree}/{M} ({agree/M:.1%}) pos={n_pos}")

    # 제출 파일 생성 — 다양한 rate
    rates = [
        (0.20, "r20"), (0.25, "r25"),
        (pos_rate, "trainrate"),
        (0.33, "r33"), (0.35, "r35"),
    ]

    for sn in strats:
        sf, st, sp, so = strats[sn]
        for rate, rname in rates:
            tk = topk_threshold(sp, rate)
            preds = (sp >= tk).astype(int)
            s = sub.copy()
            s["completed"] = preds
            s.to_csv(DATA_DIR / f"submission_v9_{sn}_{rname}.csv", index=False)

    # 핵심 추천 3가지
    print("\n" + "=" * 60)
    print("★ 제출 추천 (우선순위)")
    print("=" * 60)

    # OOF F1 상위 + v2 일치율 높은 것
    scored = []
    if v2_path.exists():
        v2_p = pd.read_csv(v2_path)["completed"].values
        for sn in strats:
            sf, st, sp, so = strats[sn]
            tk = topk_threshold(sp, pos_rate)
            v9_p = (sp >= tk).astype(int)
            v2_agree = (v2_p == v9_p).sum() / M
            # Score = OOF F1 * 0.4 + v2 일치율 * 0.6 (일반화 중시)
            score = sf * 0.4 + v2_agree * 0.6
            scored.append((sn, sf, v2_agree, score))
        scored.sort(key=lambda x: -x[3])
    else:
        for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
            sf = strats[sn][0]
            scored.append((sn, sf, 0, sf))

    for i, (sn, sf, v2a, sc) in enumerate(scored[:8]):
        marker = "★" if i < 3 else " "
        print(f"  {marker} {i+1}. v9_{sn}_trainrate "
              f"(OOF={sf:.4f}, v2일치={v2a:.1%}, score={sc:.4f})")

    print(f"\n  ★ v2 blend 전략들은 test에서만 v2 시그널을 섞어서")
    print(f"    OOF F1은 동일하지만 LB에서 더 나을 수 있음")
    print(f"  ★ 다양한 rate(r20~r35)도 같이 제출해보는 것 추천")

    return strats


if __name__ == "__main__":
    strats = main()
