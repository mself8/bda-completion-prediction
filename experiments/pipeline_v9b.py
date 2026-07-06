"""
BDA v9b: Multi-Version Consensus + Text Stats + Rate Sweep
===========================================================
핵심 아이디어:
1. 텍스트 임베딩 대신 단순 통계 피처 (길이, 키워드 수 — 분포 안정)
2. v2(LB=0.44) + v8(LB=0.41) + v9 IW 모델 투표 기반 consensus
3. Importance weighting + 강한 정규화
4. Positive rate 세밀 sweep (0.18~0.38)
5. Pseudo-label with relaxed thresholds  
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
# 전처리 + 텍스트 통계 피처
# ============================================================
def preprocess(df):
    df = df.copy()
    drop_cols = [
        "ID", "generation", "nationality",
        "school1", "major1_1", "major1_2",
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


def add_text_stats(df, raw_df):
    """텍스트에서 임베딩이 아닌 단순 통계 피처만 추출 (분포 안정)"""
    df = df.copy()
    text_cols = [
        "incumbents_lecture_scale_reason",
        "interested_company",
    ]
    for col in text_cols:
        if col not in raw_df.columns:
            continue
        t = raw_df[col].fillna("").astype(str)
        prefix = col[:10]
        # 텍스트 길이 (짧은 답변 = 동기 부족?)
        df[f"{prefix}_len"] = t.str.len()
        df[f"{prefix}_loglen"] = np.log1p(t.str.len())
        # 단어 수
        df[f"{prefix}_words"] = t.str.split().str.len().fillna(0)
        # 특수 키워드 존재 여부 (동기 관련)
        df[f"{prefix}_has_want"] = t.str.contains(
            "싶|원|희망|관심", regex=True
        ).astype(int)
        df[f"{prefix}_has_exp"] = t.str.contains(
            "경험|해봤|했|배웠", regex=True
        ).astype(int)
        df[f"{prefix}_has_future"] = t.str.contains(
            "취업|진로|커리어|직무|직업", regex=True
        ).astype(int)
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
    stable, dropped = [], []
    for i, fn in enumerate(names):
        stat, _ = ks_2samp(X_tr[:, i], X_te[:, i])
        if stat <= threshold:
            stable.append(i)
        else:
            dropped.append((fn, stat))
    if dropped:
        print(f"  [KS] Dropped {len(dropped)} (>{threshold}):")
        for fn, s in sorted(dropped, key=lambda x: -x[1])[:8]:
            print(f"    {fn}: KS={s:.3f}")
    print(f"  [KS] Retained: {len(stable)}/{len(names)}")
    return stable


def compute_importance_weights(X_tr, X_te, clip_max=5.0):
    N_tr, N_te = len(X_tr), len(X_te)
    X_all = np.vstack([X_tr, X_te])
    y_dom = np.array([0] * N_tr + [1] * N_te)
    p_test = np.zeros(N_tr + N_te)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tri, vai in skf.split(X_all, y_dom):
        m = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            num_leaves=8, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8,
            verbose=-1, n_jobs=1, random_state=42,
        )
        m.fit(X_all[tri], y_dom[tri])
        p_test[vai] = m.predict_proba(X_all[vai])[:, 1]
    auc = roc_auc_score(y_dom, p_test)
    p_tr = p_test[:N_tr]
    eps = 1e-6
    w = (p_tr + eps) / (1 - p_tr + eps)
    w = w / w.mean()
    w = np.clip(w, 0.2, clip_max)
    w = w / w.mean()
    print(f"  Domain AUC: {auc:.4f}")
    print(f"  Weights: min={w.min():.2f} mean={w.mean():.2f} max={w.max():.2f}")
    return w


def find_best_threshold(y, p, lo=0.05, hi=0.95, step=0.005):
    bt, bf = 0.5, 0.0
    for t in np.arange(lo, hi + step, step):
        pr = (p >= t).astype(int)
        if pr.sum() == 0:
            continue
        f = f1_score(y, pr)
        if f > bf:
            bf, bt = f, t
    return bt, bf


def topk_threshold(prob, rate):
    k = max(1, int(len(prob) * rate))
    return np.sort(prob)[::-1][min(k - 1, len(prob) - 1)]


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
    # STEP 1: 전처리 + 텍스트 통계
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: 전처리 + 텍스트 통계 피처")
    print("=" * 60)

    tr = preprocess(train_raw)
    te = preprocess(test_raw)

    # 텍스트 통계 (임베딩이 아닌 단순 통계 — 분포 안정)
    tr = add_text_stats(tr, train_raw)
    te = add_text_stats(te, test_raw)

    tr = add_features(tr)
    te = add_features(te)

    # 텍스트 원본 드롭
    for col in ["incumbents_lecture_scale_reason", "interested_company",
                "expected_domain", "desired_job_except_data",
                "desired_certificate"]:
        tr.drop(columns=[col], errors="ignore", inplace=True)
        te.drop(columns=[col], errors="ignore", inplace=True)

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

    print(f"  Total features: {len(feature_names)}")

    # KS 필터
    stable_idx = filter_stable_features(X_all, X_te_all, feature_names, 0.15)
    stable_names = [feature_names[i] for i in stable_idx]
    X = X_all[:, stable_idx]
    X_te = X_te_all[:, stable_idx]
    print(f"  Stable features: {len(stable_names)}")

    # ──────────────────────────────
    # STEP 2: Importance Weights
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Importance Weights")
    print("=" * 60)
    weights = compute_importance_weights(X, X_te, clip_max=5.0)
    # 더 완만한 가중치 버전
    weights_soft = compute_importance_weights(X, X_te, clip_max=3.0)

    # ──────────────────────────────
    # STEP 3: 다양한 모델 학습
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: 모델 학습")
    print("=" * 60)

    results = {}

    def train_cb(X_, y_, Xt_, w_, seeds, params, label):
        oof = np.zeros(len(y_))
        tst = np.zeros(len(Xt_))
        for seed in seeds:
            skf_ = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                   random_state=seed)
            for tri, vai in skf_.split(X_, y_):
                pool_tr = cb.Pool(X_[tri], y_[tri],
                                  weight=w_[tri] if w_ is not None else None)
                pool_va = cb.Pool(X_[vai], y_[vai])
                m = cb.CatBoostClassifier(**{**params, "random_seed": seed})
                m.fit(pool_tr, eval_set=pool_va)
                oof[vai] += m.predict_proba(X_[vai])[:, 1] / len(seeds)
                tst += m.predict_proba(Xt_)[:, 1] / (N_FOLDS * len(seeds))
        _, f = find_best_threshold(y_, oof)
        print(f"  {label}: OOF F1={f:.4f}")
        return oof, tst

    def train_lgb(X_, y_, Xt_, w_, seeds, params, label):
        oof = np.zeros(len(y_))
        tst = np.zeros(len(Xt_))
        for seed in seeds:
            skf_ = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                   random_state=seed)
            for tri, vai in skf_.split(X_, y_):
                m = lgb.LGBMClassifier(**{**params, "random_state": seed})
                m.fit(X_[tri], y_[tri],
                      sample_weight=w_[tri] if w_ is not None else None,
                      eval_set=[(X_[vai], y_[vai])],
                      callbacks=[lgb.early_stopping(30, verbose=False),
                                 lgb.log_evaluation(0)])
                oof[vai] += m.predict_proba(X_[vai])[:, 1] / len(seeds)
                tst += m.predict_proba(Xt_)[:, 1] / (N_FOLDS * len(seeds))
        _, f = find_best_threshold(y_, oof)
        print(f"  {label}: OOF F1={f:.4f}")
        return oof, tst

    # CB 파라미터 변형들
    cb_v2 = dict(iterations=300, learning_rate=0.05, depth=5,
                 l2_leaf_reg=5.0, min_data_in_leaf=20,
                 auto_class_weights="Balanced",
                 random_strength=1.0, bagging_temperature=1.0,
                 verbose=0, eval_metric="Logloss",
                 early_stopping_rounds=30)

    cb_strong = dict(iterations=250, learning_rate=0.03, depth=4,
                     l2_leaf_reg=10.0, min_data_in_leaf=30,
                     auto_class_weights="Balanced",
                     random_strength=2.0, bagging_temperature=1.5,
                     verbose=0, eval_metric="Logloss",
                     early_stopping_rounds=30)

    cb_ultra = dict(iterations=200, learning_rate=0.02, depth=3,
                    l2_leaf_reg=15.0, min_data_in_leaf=40,
                    auto_class_weights="Balanced",
                    random_strength=3.0, bagging_temperature=2.0,
                    verbose=0, eval_metric="Logloss",
                    early_stopping_rounds=30)

    lgb_p = dict(objective="binary", metric="binary_logloss",
                 boosting_type="gbdt",
                 n_estimators=300, learning_rate=0.05,
                 num_leaves=31, max_depth=5,
                 min_child_samples=20, subsample=0.80,
                 colsample_bytree=0.80, reg_alpha=0.1,
                 reg_lambda=1.0, is_unbalance=True,
                 verbose=-1, n_jobs=1)

    # A: CB baseline (no weight)
    o, t = train_cb(X, y, X_te, None, [42], cb_v2, "CB base")
    results["cb_base"] = {"oof": o, "tst": t}

    # B: CB + IW (soft clip)
    o, t = train_cb(X, y, X_te, weights_soft, [42], cb_v2, "CB IW-soft")
    results["cb_iw_soft"] = {"oof": o, "tst": t}

    # C: CB + IW (strong clip)
    o, t = train_cb(X, y, X_te, weights, [42], cb_v2, "CB IW")
    results["cb_iw"] = {"oof": o, "tst": t}

    # D: CB strong reg + IW-soft
    o, t = train_cb(X, y, X_te, weights_soft, [42], cb_strong, "CB strong+IW-soft")
    results["cb_strong_iw"] = {"oof": o, "tst": t}

    # E: CB ultra reg + IW-soft
    o, t = train_cb(X, y, X_te, weights_soft, [42], cb_ultra, "CB ultra+IW-soft")
    results["cb_ultra_iw"] = {"oof": o, "tst": t}

    # F: CB 3-seed + IW-soft
    o, t = train_cb(X, y, X_te, weights_soft, [42, 123, 2024], cb_v2, "CB 3s IW-soft")
    results["cb_3s_iw"] = {"oof": o, "tst": t}

    # G: CB 3-seed base
    o, t = train_cb(X, y, X_te, None, [42, 123, 2024], cb_v2, "CB 3s base")
    results["cb_3s_base"] = {"oof": o, "tst": t}

    # H: LGB + IW-soft
    o, t = train_lgb(X, y, X_te, weights_soft, [42], lgb_p, "LGB IW-soft")
    results["lgb_iw"] = {"oof": o, "tst": t}

    # I: LGB base
    o, t = train_lgb(X, y, X_te, None, [42], lgb_p, "LGB base")
    results["lgb_base"] = {"oof": o, "tst": t}

    # ──────────────────────────────
    # STEP 4: Pseudo-labeling (relaxed)
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Pseudo-labeling")
    print("=" * 60)

    # v2 예측을 pseudo-label로 사용 (LB=0.44 검증됨)
    v2_path = DATA_DIR / "submission_cb_solo_trainrate.csv"
    if v2_path.exists():
        v2_preds = pd.read_csv(v2_path)["completed"].values
        v8_path = DATA_DIR / "submission_v8_cb_stable_trainrate.csv"
        v8_preds = pd.read_csv(v8_path)["completed"].values if v8_path.exists() \
            else np.zeros(M)

        # v2와 v8 둘 다 agree하는 것만 pseudo-label (가장 신뢰↑)
        agree_pos = (v2_preds == 1) & (v8_preds == 1)
        agree_neg = (v2_preds == 0) & (v8_preds == 0)
        n_ap = agree_pos.sum()
        n_an = agree_neg.sum()
        print(f"  Consensus: {n_ap} pos + {n_an} neg = {n_ap + n_an} "
              f"(of {M} test)")

        if n_ap + n_an >= 50:
            # Augment train with consensus pseudo-labels (weight 0.3)
            X_aug = np.vstack([X, X_te[agree_pos], X_te[agree_neg]])
            y_aug = np.concatenate([
                y,
                np.ones(n_ap, dtype=int),
                np.zeros(n_an, dtype=int),
            ])
            w_aug = np.concatenate([
                weights_soft,
                np.full(n_ap, 0.4),
                np.full(n_an, 0.4),
            ])

            print(f"  Augmented: {len(X_aug)} ({len(X)}+{n_ap}+{n_an})")

            # CB with augmented data
            oof_pl = np.zeros(len(y_aug))
            tst_pl = np.zeros(M)
            skf_pl = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                     random_state=42)
            for tri, vai in skf_pl.split(X_aug, y_aug):
                pool_tr = cb.Pool(X_aug[tri], y_aug[tri], weight=w_aug[tri])
                pool_va = cb.Pool(X_aug[vai], y_aug[vai])
                m = cb.CatBoostClassifier(**{**cb_v2, "random_seed": 42})
                m.fit(pool_tr, eval_set=pool_va)
                oof_pl[vai] = m.predict_proba(X_aug[vai])[:, 1]
                tst_pl += m.predict_proba(X_te)[:, 1] / N_FOLDS

            # OOF = original train part only
            oof_pl_orig = oof_pl[:N]
            _, f = find_best_threshold(y, oof_pl_orig)
            results["cb_consensus_pl"] = {"oof": oof_pl_orig, "tst": tst_pl}
            print(f"  CB consensus PL: OOF F1={f:.4f}")

            # Also 3-seed version
            oof_pl3 = np.zeros(len(y_aug))
            tst_pl3 = np.zeros(M)
            for seed in [42, 123, 2024]:
                skf_pl3 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                          random_state=seed)
                for tri, vai in skf_pl3.split(X_aug, y_aug):
                    pool_tr = cb.Pool(X_aug[tri], y_aug[tri], weight=w_aug[tri])
                    pool_va = cb.Pool(X_aug[vai], y_aug[vai])
                    m = cb.CatBoostClassifier(**{**cb_v2, "random_seed": seed})
                    m.fit(pool_tr, eval_set=pool_va)
                    oof_pl3[vai] += m.predict_proba(X_aug[vai])[:, 1] / 3
                    tst_pl3 += m.predict_proba(X_te)[:, 1] / (N_FOLDS * 3)

            oof_pl3_orig = oof_pl3[:N]
            _, f = find_best_threshold(y, oof_pl3_orig)
            results["cb_3s_pl"] = {"oof": oof_pl3_orig, "tst": tst_pl3}
            print(f"  CB 3-seed PL: OOF F1={f:.4f}")

    # ──────────────────────────────
    # STEP 5: 앙상블
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: 앙상블 전략")
    print("=" * 60)

    strats = {}

    # 개별 모델
    for name in results:
        t_, f_ = find_best_threshold(y, results[name]["oof"])
        strats[name] = (f_, t_, results[name]["tst"], results[name]["oof"])

    # 블렌드: CB + LGB (IW)
    _oof = (results["cb_iw"]["oof"] + results["lgb_iw"]["oof"]) / 2
    _tst = (results["cb_iw"]["tst"] + results["lgb_iw"]["tst"]) / 2
    _, f_ = find_best_threshold(y, _oof)
    strats["cb_lgb_iw"] = (f_, _, _tst, _oof)

    # 블렌드: CB 3s + LGB (base)
    _oof = (results["cb_3s_base"]["oof"] + results["lgb_base"]["oof"]) / 2
    _tst = (results["cb_3s_base"]["tst"] + results["lgb_base"]["tst"]) / 2
    _, f_ = find_best_threshold(y, _oof)
    strats["cb3s_lgb_base"] = (f_, _, _tst, _oof)

    # 블렌드: CB 3s IW + LGB IW
    _oof = (results["cb_3s_iw"]["oof"] + results["lgb_iw"]["oof"]) / 2
    _tst = (results["cb_3s_iw"]["tst"] + results["lgb_iw"]["tst"]) / 2
    _, f_ = find_best_threshold(y, _oof)
    strats["cb3s_lgb_iw"] = (f_, _, _tst, _oof)

    # Rank avg: CB 3s IW + LGB IW
    _oof = (rankdata(results["cb_3s_iw"]["oof"]) +
            rankdata(results["lgb_iw"]["oof"])) / 2 / N
    _tst = (rankdata(results["cb_3s_iw"]["tst"]) +
            rankdata(results["lgb_iw"]["tst"])) / 2 / M
    _, f_ = find_best_threshold(y, _oof)
    strats["rank_3s_lgb_iw"] = (f_, _, _tst, _oof)

    # PL blend (if available)
    if "cb_3s_pl" in results:
        _oof = (results["cb_3s_pl"]["oof"] + results["cb_3s_iw"]["oof"]) / 2
        _tst = (results["cb_3s_pl"]["tst"] + results["cb_3s_iw"]["tst"]) / 2
        _, f_ = find_best_threshold(y, _oof)
        strats["pl3s_cb3s_blend"] = (f_, _, _tst, _oof)

        # PL 3s + LGB IW
        _oof = (results["cb_3s_pl"]["oof"] + results["lgb_iw"]["oof"]) / 2
        _tst = (results["cb_3s_pl"]["tst"] + results["lgb_iw"]["tst"]) / 2
        _, f_ = find_best_threshold(y, _oof)
        strats["pl3s_lgb_blend"] = (f_, _, _tst, _oof)

    # ──────────────────────────────
    # STEP 6: v2 블렌딩 (정교하게)
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6: v2 Blending")
    print("=" * 60)

    if v2_path.exists():
        v2_hard = pd.read_csv(v2_path)["completed"].values.astype(float)

        # v2 hard predictions를 soft로 변환 (alpha로 강도 조절)
        # 0→0.35, 1→0.65 (약하게)
        v2_soft_weak = np.where(v2_hard == 1, 0.65, 0.35)
        # 0→0.30, 1→0.70 (강하게)
        v2_soft_strong = np.where(v2_hard == 1, 0.70, 0.30)

        for base in ["cb_3s_iw", "cb_strong_iw", "cb_3s_base"]:
            if base not in results:
                continue
            base_tst = results[base]["tst"]
            base_oof = results[base]["oof"]

            # Weak blend: 15% v2
            blended = 0.85 * base_tst + 0.15 * v2_soft_weak
            _, f_ = find_best_threshold(y, base_oof)
            strats[f"v2w15_{base}"] = (f_, _, blended, base_oof)

            # Medium blend: 25% v2
            blended = 0.75 * base_tst + 0.25 * v2_soft_weak
            strats[f"v2w25_{base}"] = (f_, _, blended, base_oof)

            # Strong blend: 15% v2 strong
            blended = 0.85 * base_tst + 0.15 * v2_soft_strong
            strats[f"v2s15_{base}"] = (f_, _, blended, base_oof)

    # ──────────────────────────────
    # STEP 7: 결과 + 제출
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 7: 결과")
    print("=" * 60)

    # OOF 결과
    print("\n--- OOF F1 ---")
    for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
        sf = strats[sn][0]
        print(f"  {sn:25s}: {sf:.4f}")

    # v2 비교
    if v2_path.exists():
        v2_p = pd.read_csv(v2_path)["completed"].values
        print("\n--- v2 일치율 (trainrate) ---")
        for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
            sp = strats[sn][2]
            tk = topk_threshold(sp, pos_rate)
            v9_p = (sp >= tk).astype(int)
            agree = (v2_p == v9_p).sum()
            print(f"  {sn:25s}: {agree}/{M} ({agree/M:.1%})")

    # ──────────────────────────────
    # STEP 8: 광범위 rate sweep + 제출
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 8: Rate Sweep + 제출")
    print("=" * 60)

    # 제출 파일 생성
    rates = [(r, f"r{int(r*100):02d}") for r in
             [0.18, 0.20, 0.22, 0.25, 0.28, pos_rate, 0.32, 0.35, 0.38]]

    # 핵심 전략만 모든 rate로
    core_strats = sorted(strats, key=lambda k: strats[k][0], reverse=True)[:12]

    for sn in core_strats:
        sf, st, sp, so = strats[sn]
        for rate, rname in rates:
            tk = topk_threshold(sp, rate)
            preds = (sp >= tk).astype(int)
            s = sub.copy()
            s["completed"] = preds
            s.to_csv(DATA_DIR / f"submission_v9b_{sn}_{rname}.csv", index=False)

    # Rate sweep 분석 (OOF 기준)
    print("\n--- Rate Sweep (OOF F1) ---")
    for sn in core_strats[:5]:
        sf, st, sp, so = strats[sn]
        print(f"\n  [{sn}]")
        for rate in [0.18, 0.20, 0.22, 0.25, 0.28, pos_rate, 0.32, 0.35]:
            tk_oof = np.quantile(so, 1 - rate)
            oof_p = (so >= tk_oof).astype(int)
            if oof_p.sum() == 0:
                continue
            rf = f1_score(y, oof_p)
            n_pos = int(len(sp) * rate)
            print(f"    rate={rate:.2f}: OOF F1={rf:.4f} (test_pos≈{n_pos})")

    # ──────────────────────────────
    # 최종 추천
    # ──────────────────────────────
    print("\n" + "=" * 60)
    print("★ 최종 제출 추천")
    print("=" * 60)

    # 추천 논리: 
    # - v2 blend는 0.44 재현만 가능 (이미 검증)
    # - IW 모델 + strong reg = 새로운 ranking = 0.44 돌파 가능성
    # - Rate도 중요: trainrate(29.7%)가 정답이 아닐 수 있음
    print("""
  [A그룹: 0.44 돌파 노려볼 것들] — IW 모델 (v2와 다른 예측)
    1. v9b_cb_strong_iw_trainrate  (강한 정규화 + IW)
    2. v9b_cb_3s_iw_trainrate      (3-seed + IW)
    3. v9b_cb_ultra_iw_trainrate   (극강 정규화 + IW)
    4. v9b_cb_3s_pl_trainrate      (pseudo-label로 보강)
    
  [B그룹: 안전하게 0.44 재현] — v2 블렌딩
    5. v9b_v2w15_cb_3s_iw_trainrate (v2 15% 약한 블렌딩)
    6. v9b_v2s15_cb_strong_iw_trainrate
    
  [C그룹: Rate 변경 시도] — 실제 양성률이 다를 경우 대비
    7. v9b_cb_strong_iw_r25        (rate=25%)
    8. v9b_cb_strong_iw_r22        (rate=22%)
    9. v9b_cb_3s_iw_r25            (rate=25%)
    """)

    return strats


if __name__ == "__main__":
    strats = main()
