"""
BDA v7: HuggingFace 텍스트 임베딩 + GBDT 앙상블
=================================================
핵심: TF-IDF → klue/roberta-small HF 임베딩 교체 (훨씬 풍부한 언어 표현)
- HF 임베딩 32-64d (PCA 축소)
- CB+LGB multi-seed (Optuna 파라미터)
- 2 feature set blend (A: shift제거, B: shift포함)
- Positive rate sweep
"""

import os, warnings, sys
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from scipy.stats import rankdata

import torch
from transformers import AutoModel, AutoTokenizer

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
# HuggingFace 텍스트 임베딩
# ============================================================
def get_hf_embeddings(texts, model_name="klue/roberta-small", batch_size=32):
    """텍스트 → HF embedding (mean pooling)"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  HF model: {model_name} on {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_emb = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128,
                        return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc, return_dict=True)
        # Mean pooling over non-padding tokens
        hidden = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        all_emb.append(emb.cpu().numpy())

    return np.vstack(all_emb)


def extract_hf_features(train_df, test_df, text_cols, n_pca=16):
    """여러 텍스트 컬럼 → HF 임베딩 → PCA 축소"""
    tr_list, te_list, names = [], [], []

    for col in text_cols:
        if col not in train_df.columns:
            continue
        print(f"  Processing: {col}")
        tr_texts = train_df[col].fillna("").astype(str).tolist()
        te_texts = test_df[col].fillna("").astype(str).tolist()

        all_texts = tr_texts + te_texts
        all_emb = get_hf_embeddings(all_texts)

        tr_emb = all_emb[:len(tr_texts)]
        te_emb = all_emb[len(tr_texts):]

        # PCA 축소
        pca = PCA(n_components=n_pca, random_state=42)
        tr_pca = pca.fit_transform(tr_emb)
        te_pca = pca.transform(te_emb)
        ev = pca.explained_variance_ratio_.sum()
        print(f"    PCA {n_pca}d, EV={ev:.3f}")

        col_names = [f"hf_{col}_{i}" for i in range(n_pca)]
        tr_list.append(pd.DataFrame(tr_pca, columns=col_names, index=train_df.index))
        te_list.append(pd.DataFrame(te_pca, columns=col_names, index=test_df.index))
        names.extend(col_names)

    if tr_list:
        return pd.concat(tr_list, axis=1), pd.concat(te_list, axis=1), names
    return pd.DataFrame(), pd.DataFrame(), []


def extract_tfidf(train_df, test_df, text_cols, n_components=8):
    tr_list, te_list, names = [], [], []
    for col in text_cols:
        if col not in train_df.columns:
            continue
        tr_t = train_df[col].fillna("").astype(str)
        te_t = test_df[col].fillna("").astype(str)
        tf = TfidfVectorizer(max_features=300, min_df=2, max_df=0.95,
                             sublinear_tf=True, ngram_range=(1, 2))
        tr_m = tf.fit_transform(tr_t)
        te_m = tf.transform(te_t)
        nc = min(n_components, tr_m.shape[1] - 1)
        if nc < 1:
            continue
        svd = TruncatedSVD(n_components=nc, random_state=42)
        tr_s = svd.fit_transform(tr_m)
        te_s = svd.transform(te_m)
        ns = [f"tfidf_{col}_{i}" for i in range(nc)]
        tr_list.append(pd.DataFrame(tr_s, columns=ns, index=train_df.index))
        te_list.append(pd.DataFrame(te_s, columns=ns, index=test_df.index))
        names.extend(ns)
    if tr_list:
        return pd.concat(tr_list, axis=1), pd.concat(te_list, axis=1), names
    return pd.DataFrame(), pd.DataFrame(), []


# ============================================================
# 전처리 (기존과 동일)
# ============================================================
def preprocess(df, drop_shift=True):
    df = df.copy()
    drop_cols = [
        "ID", "generation", "nationality",
        "class3", "class4",
        "contest_award", "idea_contest", "contest_participation",
        "incumbents_lecture_scale_reason", "interested_company",
        "expected_domain", "desired_job_except_data", "desired_certificate",
    ]
    if drop_shift:
        drop_cols += ["school1", "major1_1", "major1_2"]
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
    if "class2" in df.columns:
        df["has_class2"] = df["class2"].notna().astype(int)
        df.drop(columns=["class2"], inplace=True)
    if "class1" in df.columns:
        df["high_completion_class"] = df["class1"].isin([6, 12]).astype(int)
    df["is_returning"] = ((df.get("is_re_registration", 0) == 1) |
                          (df.get("prior_class_count", 0) > 0)).astype(int)
    if "major type" in df.columns:
        df["is_dual_major"] = df["major type"].astype(str).str.contains("복수").astype(int)
    if "whyBDA" in df.columns:
        df["satisfied_prev"] = (df["whyBDA"] == "이전 기수에 매우 만족해서").astype(int)
    if "inflow_route" in df.columns:
        df["from_member"] = (df["inflow_route"] == "기존 학회원 또는 운영진").astype(int)
    df["loyalty_score"] = (df.get("is_re_registration", 0) * 2 +
                           df.get("prior_class_count", 0) +
                           df.get("satisfied_prev", 0) +
                           df.get("from_member", 0))
    df["returning_x_time"] = df.get("is_returning", 0) * ti
    df["time_input_sq"] = ti ** 2
    df["time_input_log"] = np.log1p(ti)
    df["is_high_semester"] = (cs >= 6).astype(int)
    df["commitment_per_cert"] = df["commitment_index"] / (df.get("cert_count", 0) + 1)
    df["hclass_x_loyalty"] = df.get("high_completion_class", 0) * df.get("loyalty_score", 0)
    return df


def encode_data(tr, te, target, folds):
    te_target_cols = [c for c in tr.select_dtypes("object").columns if tr[c].nunique() > 15]
    if te_target_cols:
        gm = target.mean()
        for col in te_target_cols:
            te_col = f"{col}_te"
            enc = np.full(len(tr), gm)
            for tr_idx, val_idx in folds:
                grp = pd.DataFrame({"v": tr.iloc[tr_idx][col], "t": target.iloc[tr_idx]})
                agg = grp.groupby("v")["t"].agg(["sum", "count"])
                agg["e"] = (agg["sum"] + 10 * gm) / (agg["count"] + 10)
                enc[val_idx] = tr.iloc[val_idx][col].map(agg["e"]).fillna(gm).values
            full_grp = pd.DataFrame({"v": tr[col], "t": target})
            full_agg = full_grp.groupby("v")["t"].agg(["sum", "count"])
            full_agg["e"] = (full_agg["sum"] + 10 * gm) / (full_agg["count"] + 10)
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


# ============================================================
# Utils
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

def best_rate_for_oof(y, oof, rates=np.arange(0.15, 0.50, 0.01)):
    best_f1, best_rate = 0, 0.3
    for r in rates:
        tk = np.quantile(oof, 1 - r)
        f = f1_score(y, (oof >= tk).astype(int))
        if f > best_f1:
            best_f1, best_rate = f, r
    return best_rate, best_f1


# ============================================================
# Training
# ============================================================
def train_gbdt_multi_seed(X, y, X_te, seeds, n_folds=7, pw=2.35):
    """CB + LGB + XGB + ExtraTrees, multi-seed"""
    N, M = len(y), len(X_te)

    # CB params
    cb_p = dict(iterations=423, learning_rate=0.065, depth=5,
                l2_leaf_reg=7.4, min_data_in_leaf=47, subsample=0.50,
                random_strength=4.2, bagging_temperature=1.4,
                auto_class_weights="Balanced", verbose=0,
                eval_metric="Logloss", early_stopping_rounds=50)
    # LGB params
    lgb_p = dict(objective="binary", metric="binary_logloss", boosting_type="gbdt",
                 n_estimators=308, learning_rate=0.073,
                 num_leaves=41, max_depth=6, min_child_samples=23,
                 subsample=0.70, colsample_bytree=0.80,
                 reg_alpha=0.011, reg_lambda=1.13,
                 is_unbalance=True, verbose=-1, n_jobs=1)
    # XGB params
    xgb_p = dict(objective="binary:logistic", eval_metric="logloss",
                 n_estimators=501, learning_rate=0.044,
                 max_depth=6, min_child_weight=5,
                 subsample=0.87, colsample_bytree=0.64,
                 reg_alpha=0.27, reg_lambda=0.024,
                 scale_pos_weight=pw, verbosity=0,
                 tree_method="hist", n_jobs=1)

    results = {}
    for model_name in ["cb", "lgb", "xgb", "et"]:
        results[model_name] = {"oof": np.zeros(N), "tst": np.zeros(M)}

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for tri, vai in skf.split(X, y):
            Xtr, Xva, ytr, yva = X[tri], X[vai], y[tri], y[vai]

            # CB
            m = cb.CatBoostClassifier(**{**cb_p, "random_seed": seed})
            m.fit(cb.Pool(Xtr, ytr), eval_set=cb.Pool(Xva, yva))
            results["cb"]["oof"][vai] += m.predict_proba(Xva)[:, 1] / len(seeds)
            results["cb"]["tst"] += m.predict_proba(X_te)[:, 1] / (n_folds * len(seeds))

            # LGB
            m = lgb.LGBMClassifier(**{**lgb_p, "random_state": seed})
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            results["lgb"]["oof"][vai] += m.predict_proba(Xva)[:, 1] / len(seeds)
            results["lgb"]["tst"] += m.predict_proba(X_te)[:, 1] / (n_folds * len(seeds))

            # XGB
            m = xgb.XGBClassifier(**{**xgb_p, "random_state": seed})
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            results["xgb"]["oof"][vai] += m.predict_proba(Xva)[:, 1] / len(seeds)
            results["xgb"]["tst"] += m.predict_proba(X_te)[:, 1] / (n_folds * len(seeds))

            # ET
            m = ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=20,
                                     class_weight="balanced", random_state=seed, n_jobs=1)
            m.fit(Xtr, ytr)
            results["et"]["oof"][vai] += m.predict_proba(Xva)[:, 1] / len(seeds)
            results["et"]["tst"] += m.predict_proba(X_te)[:, 1] / (n_folds * len(seeds))

    for nm in results:
        t_, f_ = find_best_threshold(y, results[nm]["oof"])
        print(f"  {nm}: OOF F1={f_:.4f}")
    return results


# ============================================================
# Main
# ============================================================
def main():
    np.random.seed(42)
    target = train_raw["completed"].copy()
    y = target.values
    pw = (y == 0).sum() / (y == 1).sum()
    pos_rate = y.mean()

    # ============================================================
    # STEP 1: HuggingFace 임베딩 추출
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 1: HuggingFace 텍스트 임베딩")
    print("=" * 60)

    hf_text_cols = ["incumbents_lecture_scale_reason", "interested_company"]
    hf_tr, hf_te, hf_cols = extract_hf_features(
        train_raw, test_raw, hf_text_cols, n_pca=16
    )
    print(f"HF features: {len(hf_cols)}")

    # Also keep TF-IDF (different representation → diversity)
    tfidf_tr, tfidf_te, tfidf_cols = extract_tfidf(
        train_raw, test_raw, hf_text_cols, n_components=8
    )
    print(f"TF-IDF features: {len(tfidf_cols)}")

    # ============================================================
    # STEP 2: Feature Set A (shift 제거 + HF)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 2: Feature Set A (shift 제거 + HF)")
    print("=" * 60)

    tr_a = preprocess(train_raw, drop_shift=True)
    te_a = preprocess(test_raw, drop_shift=True)
    tr_a = add_features(tr_a)
    te_a = add_features(te_a)
    if "completed" in tr_a.columns:
        tr_a.drop(columns=["completed"], inplace=True)

    N_FOLDS = 7
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(tr_a, target))
    tr_a, te_a = encode_data(tr_a, te_a, target, folds)

    # Add HF + TF-IDF
    text_tr = pd.concat([hf_tr.reset_index(drop=True), tfidf_tr.reset_index(drop=True)], axis=1)
    text_te = pd.concat([hf_te.reset_index(drop=True), tfidf_te.reset_index(drop=True)], axis=1)

    tr_a = pd.concat([tr_a.reset_index(drop=True), text_tr], axis=1)
    te_a = pd.concat([te_a.reset_index(drop=True), text_te], axis=1)

    for col in tr_a.columns:
        if tr_a[col].isnull().any():
            m_ = tr_a[col].median()
            tr_a[col].fillna(m_, inplace=True)
            te_a[col].fillna(m_, inplace=True)

    cols_a = sorted(set(tr_a.columns) & set(te_a.columns))
    tr_a, te_a = tr_a[cols_a], te_a[cols_a]
    X_a = tr_a.values.astype(np.float32)
    X_te_a = te_a.values.astype(np.float32)
    print(f"Features A: {len(cols_a)}")

    # ============================================================
    # STEP 3: Feature Set B (shift 포함 + HF)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: Feature Set B (shift 포함 + HF)")
    print("=" * 60)

    tr_b = preprocess(train_raw, drop_shift=False)
    te_b = preprocess(test_raw, drop_shift=False)
    tr_b = add_features(tr_b)
    te_b = add_features(te_b)
    if "completed" in tr_b.columns:
        tr_b.drop(columns=["completed"], inplace=True)

    folds_b = list(skf.split(tr_b, target))
    tr_b, te_b = encode_data(tr_b, te_b, target, folds_b)

    tr_b = pd.concat([tr_b.reset_index(drop=True), text_tr], axis=1)
    te_b = pd.concat([te_b.reset_index(drop=True), text_te], axis=1)

    for col in tr_b.columns:
        if tr_b[col].isnull().any():
            m_ = tr_b[col].median()
            tr_b[col].fillna(m_, inplace=True)
            te_b[col].fillna(m_, inplace=True)

    cols_b = sorted(set(tr_b.columns) & set(te_b.columns))
    tr_b, te_b = tr_b[cols_b], te_b[cols_b]
    X_b = tr_b.values.astype(np.float32)
    X_te_b = te_b.values.astype(np.float32)
    print(f"Features B: {len(cols_b)}")

    # ============================================================
    # STEP 4: Multi-seed 학습
    # ============================================================
    SEEDS = [42, 123, 456, 789, 2024]

    print("\n" + "=" * 60)
    print("STEP 4A: Feature Set A 학습")
    print("=" * 60)
    models_a = train_gbdt_multi_seed(X_a, y, X_te_a, SEEDS, N_FOLDS, pw)

    print("\n" + "=" * 60)
    print("STEP 4B: Feature Set B 학습")
    print("=" * 60)
    models_b = train_gbdt_multi_seed(X_b, y, X_te_b, SEEDS, N_FOLDS, pw)

    # ============================================================
    # STEP 5: 앙상블
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 5: 앙상블")
    print("=" * 60)

    strats = {}

    # CB-A
    t, f = find_best_threshold(y, models_a["cb"]["oof"])
    strats["a_cb"] = (f, t, models_a["cb"]["tst"], models_a["cb"]["oof"])

    # CB-B
    t, f = find_best_threshold(y, models_b["cb"]["oof"])
    strats["b_cb"] = (f, t, models_b["cb"]["tst"], models_b["cb"]["oof"])

    # CB-A + CB-B blend
    oof = (models_a["cb"]["oof"] + models_b["cb"]["oof"]) / 2
    tst = (models_a["cb"]["tst"] + models_b["cb"]["tst"]) / 2
    t, f = find_best_threshold(y, oof)
    strats["cb_ab"] = (f, t, tst, oof)

    # CB+LGB A
    oof = (models_a["cb"]["oof"] + models_a["lgb"]["oof"]) / 2
    tst = (models_a["cb"]["tst"] + models_a["lgb"]["tst"]) / 2
    t, f = find_best_threshold(y, oof)
    strats["a_cb_lgb"] = (f, t, tst, oof)

    # CB+LGB B
    oof = (models_b["cb"]["oof"] + models_b["lgb"]["oof"]) / 2
    tst = (models_b["cb"]["tst"] + models_b["lgb"]["tst"]) / 2
    t, f = find_best_threshold(y, oof)
    strats["b_cb_lgb"] = (f, t, tst, oof)

    # Full avg (CB+LGB+XGB+ET) A
    oof = np.mean([models_a[m]["oof"] for m in ["cb", "lgb", "xgb", "et"]], axis=0)
    tst = np.mean([models_a[m]["tst"] for m in ["cb", "lgb", "xgb", "et"]], axis=0)
    t, f = find_best_threshold(y, oof)
    strats["a_avg4"] = (f, t, tst, oof)

    # Full avg (CB+LGB+XGB+ET) B
    oof = np.mean([models_b[m]["oof"] for m in ["cb", "lgb", "xgb", "et"]], axis=0)
    tst = np.mean([models_b[m]["tst"] for m in ["cb", "lgb", "xgb", "et"]], axis=0)
    t, f = find_best_threshold(y, oof)
    strats["b_avg4"] = (f, t, tst, oof)

    # Cross-set: all 8 models
    all_models = {}
    for nm in ["cb", "lgb", "xgb", "et"]:
        all_models[f"a_{nm}"] = models_a[nm]
        all_models[f"b_{nm}"] = models_b[nm]

    oof = np.mean([all_models[k]["oof"] for k in all_models], axis=0)
    tst = np.mean([all_models[k]["tst"] for k in all_models], axis=0)
    t, f = find_best_threshold(y, oof)
    strats["all8_avg"] = (f, t, tst, oof)

    # Rank average of all 8
    oof = np.mean([rankdata(all_models[k]["oof"]) for k in all_models], axis=0) / len(y)
    tst = np.mean([rankdata(all_models[k]["tst"]) for k in all_models], axis=0) / len(X_te_a)
    t, f = find_best_threshold(y, oof)
    strats["all8_rank"] = (f, t, tst, oof)

    # F1-weighted A+B CB+LGB only
    f1s = np.array([find_best_threshold(y, models_a["cb"]["oof"])[1],
                    find_best_threshold(y, models_b["cb"]["oof"])[1],
                    find_best_threshold(y, models_a["lgb"]["oof"])[1],
                    find_best_threshold(y, models_b["lgb"]["oof"])[1]])
    w = f1s / f1s.sum()
    oof = sum(w[i] * [models_a["cb"]["oof"], models_b["cb"]["oof"],
                       models_a["lgb"]["oof"], models_b["lgb"]["oof"]][i] for i in range(4))
    tst = sum(w[i] * [models_a["cb"]["tst"], models_b["cb"]["tst"],
                       models_a["lgb"]["tst"], models_b["lgb"]["tst"]][i] for i in range(4))
    t, f = find_best_threshold(y, oof)
    strats["f1w_cb_lgb"] = (f, t, tst, oof)

    # Stacking (LogReg)
    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sX = np.column_stack([all_models[k]["oof"] for k in all_models])
    sX_te = np.column_stack([all_models[k]["tst"] for k in all_models])
    oof_st = np.zeros(len(y))
    tst_st = np.zeros(len(X_te_a))
    for tri, vai in skf2.split(sX, y):
        sc = StandardScaler()
        meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        meta.fit(sc.fit_transform(sX[tri]), y[tri])
        oof_st[vai] = meta.predict_proba(sc.transform(sX[vai]))[:, 1]
        tst_st += meta.predict_proba(sc.transform(sX_te))[:, 1] / 5
    t, f = find_best_threshold(y, oof_st)
    strats["stack8"] = (f, t, tst_st, oof_st)

    print("\n--- 전략별 OOF F1 ---")
    for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
        sf, st, sp, so = strats[sn]
        rate_, rf_ = best_rate_for_oof(y, so)
        print(f"  {sn:15s}: OOF F1={sf:.4f} | rate_opt={rate_:.2f}→F1={rf_:.4f}")

    best_name = max(strats, key=lambda k: strats[k][0])
    best_f1, best_t, best_tst, best_oof = strats[best_name]
    print(f"\n>>> Best: {best_name} (OOF F1={best_f1:.4f})")

    # ============================================================
    # STEP 6: 제출
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 6: 제출 파일")
    print("=" * 60)

    top5 = sorted(strats, key=lambda k: strats[k][0], reverse=True)[:5]
    for sn in top5:
        sf, st, sp, so = strats[sn]
        for rate in [0.20, 0.25, pos_rate, 0.33, 0.35, 0.40]:
            rname = f"r{int(rate*100)}"
            tk = topk_threshold(sp, rate)
            preds = (sp >= tk).astype(int)
            s = sub.copy()
            s["completed"] = preds
            s.to_csv(DATA_DIR / f"submission_v7_{sn}_{rname}.csv", index=False)

        p_oof = (sp >= st).astype(int)
        s = sub.copy()
        s["completed"] = p_oof
        s.to_csv(DATA_DIR / f"submission_v7_{sn}_oofopt.csv", index=False)

        tr_f1 = f1_score(y, (so >= np.quantile(so, 1 - pos_rate)).astype(int))
        print(f"[{sn}] OOF F1={sf:.4f} | tr_rate F1={tr_f1:.4f}")

    # Rate sweep
    print("\n--- Positive Rate sweep (best model) ---")
    for r in [0.20, 0.25, pos_rate, 0.30, 0.33, 0.35, 0.38, 0.40]:
        tk_oof = np.quantile(best_oof, 1 - r)
        oof_f1 = f1_score(y, (best_oof >= tk_oof).astype(int))
        n_pos = (best_tst >= topk_threshold(best_tst, r)).astype(int).sum()
        print(f"  rate={r:.2f}: OOF F1={oof_f1:.4f}, test_pos={n_pos}")

    print(f"\n추천 제출:")
    print(f"  1순위: submission_v7_{best_name}_r{int(pos_rate*100)}.csv (trainrate)")
    print(f"  2순위: submission_v7_{best_name}_r33.csv")
    print(f"  3순위: submission_v7_{best_name}_r25.csv")

    return best_f1


if __name__ == "__main__":
    f1 = main()
    print(f"\n{'✅ 목표 달성!' if f1 >= 0.50 else '⚠️'} OOF F1 = {f1:.4f}")
