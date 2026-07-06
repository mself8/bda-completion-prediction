"""
BDA v8: Back-to-Basics — 일반화 최우선
========================================
v7 LB 0.32/0.35 → v2 LB 0.44로 회귀한 원인 분석:
  - HF 임베딩이 세대 특화 텍스트 패턴 학습 → 10기에서 실패
  - Set B의 shift 피처가 분포 이동 악화
  - 8모델 스태킹이 상관된 과적합 증폭
  - Optuna 하이퍼파라미터가 train 특화

v8 전략:
  1. 텍스트 임베딩 완전 제거 (HF, TF-IDF 모두)
  2. Adversarial 기반 피처 안정성 필터 (KS-test)
  3. CatBoost 단독 + LogReg/Ridge 보조 (단순 모델 선호)
  4. v2 수준 보수적 하이퍼파라미터 (depth↓, reg↑)  
  5. 싱글 시드 기본 + 3-seed 검증
  6. trainrate(29.7%) 고정
"""

import os, warnings, sys
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import f1_score, classification_report
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import ExtraTreesClassifier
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
# 전처리 — 최소한의 안전한 피처만 
# ============================================================
def preprocess(df):
    """
    v2 수준 단순 전처리. 
    shift 피처(school1, major1_1, major1_2, generation) 완전 제거.
    텍스트 임베딩 없음.
    """
    df = df.copy()
    
    # 완전 제거: ID, shift 피처, 텍스트(세대 특화), 참여 관련 세부
    drop_cols = [
        "ID", "generation", "nationality",
        # Shift 피처 (adversarial AUC=1.0)
        "school1", "major1_1", "major1_2",
        # 텍스트 (세대마다 다른 주제) 
        "incumbents_lecture_scale_reason", "interested_company",
        "expected_domain", "desired_job_except_data", "desired_certificate",
        # 참여/공모전 관련 (거의 0 or NaN)
        "class3", "class4",
        "contest_award", "idea_contest", "contest_participation",
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore", inplace=True)
    
    # completed_semester 정리
    if "completed_semester" in df.columns:
        med = df.loc[df["completed_semester"] <= 14, "completed_semester"].median()
        df.loc[df["completed_semester"] > 14, "completed_semester"] = med
        df["completed_semester"].fillna(med, inplace=True)
    
    # time_input 정리
    if "time_input" in df.columns:
        df["time_input"].fillna(df["time_input"].median(), inplace=True)
    
    # major_data → 0/1
    if "major_data" in df.columns:
        df["major_data"] = df["major_data"].map(
            {True: 1, False: 0, "True": 1, "False": 0}
        ).fillna(0).astype(int)
    
    # certificate_acquisition → 단순 피처
    if "certificate_acquisition" in df.columns:
        cert = df["certificate_acquisition"].fillna("없음")
        df["is_cert_holder"] = (cert.str.strip() != "없음").astype(int)
        df["cert_count"] = cert.apply(
            lambda x: 0 if x.strip() == "없음" else len(x.split(","))
        )
        df.drop(columns=["certificate_acquisition"], inplace=True)
    
    # previous_class → 참여 이력 수
    prev_cols = [c for c in df.columns if c.startswith("previous_class_")]
    if prev_cols:
        for c in prev_cols:
            df[c].fillna("해당없음", inplace=True)
        df["prior_class_count"] = df[prev_cols].apply(
            lambda row: sum(1 for v in row if v != "해당없음"), axis=1
        )
        df.drop(columns=prev_cols, inplace=True)
    
    # re_registration → 0/1
    if "re_registration" in df.columns:
        df["is_re_registration"] = (df["re_registration"] == "예").astype(int)
        df.drop(columns=["re_registration"], inplace=True)
    
    # desired_job → 단순 count
    if "desired_job" in df.columns:
        dj = df["desired_job"].fillna("")
        df["desired_job_count"] = dj.apply(
            lambda x: len(x.split(",")) if x.strip() else 0
        )
        data_kw = ["데이터 분석가", "데이터 사이언티스트", "데이터 엔지니어", "AI", "머신러닝"]
        df["wants_data_job"] = dj.apply(
            lambda x: int(any(k in x for k in data_kw))
        )
        df.drop(columns=["desired_job"], inplace=True)
    
    # onedayclass_topic → count
    if "onedayclass_topic" in df.columns:
        oc = df["onedayclass_topic"].fillna("")
        df["onedayclass_count"] = oc.apply(
            lambda x: len(x.split(",")) if x.strip() else 0
        )
        df.drop(columns=["onedayclass_topic"], inplace=True)
    
    return df


def add_features(df):
    """v2 수준 + 안전한 파생 변수만 (세대 불변 행동 지표)"""
    df = df.copy()
    cs = df["completed_semester"]
    ti = df["time_input"]
    
    # 핵심 행동 지표 (세대 불변)
    df["time_per_semester"] = ti / (cs + 1)
    df["commitment_index"] = ti * (cs + 1)
    df["time_input_log"] = np.log1p(ti)
    df["is_high_semester"] = (cs >= 6).astype(int)
    
    # 자격증 × 전공 교차
    df["cert_x_major"] = df.get("is_cert_holder", 0) * df.get("major_data", 0)
    
    # 재등록(returning) 관련 — 행동 기반
    df["is_returning"] = (
        (df.get("is_re_registration", 0) == 1) | 
        (df.get("prior_class_count", 0) > 0)
    ).astype(int)
    df["returning_x_time"] = df["is_returning"] * ti
    
    # class 관련 (구조적)
    if "class2" in df.columns:
        df["has_class2"] = df["class2"].notna().astype(int)
        df.drop(columns=["class2"], inplace=True)
    if "class1" in df.columns:
        df["high_completion_class"] = df["class1"].isin([6, 12]).astype(int)
    
    # 취준생 특성 (세대 불변)
    if "job" in df.columns:
        df["career_urgency"] = (
            (df["job"] == "취준생") & (ti >= 2)
        ).astype(int)
    
    # 전공+학기
    df["late_semester_non_data"] = (
        (cs >= 6) & (df.get("major_data", 0) == 0)
    ).astype(int)
    
    return df


def encode_data(tr, te, target, folds):
    """범주형 → target encoding + label encoding"""
    # High-cardinality → target encoding
    te_target_cols = [
        c for c in tr.select_dtypes("object").columns if tr[c].nunique() > 15
    ]
    if te_target_cols:
        gm = target.mean()
        for col in te_target_cols:
            te_col = f"{col}_te"
            enc = np.full(len(tr), gm)
            for tr_idx, val_idx in folds:
                grp = pd.DataFrame({"v": tr.iloc[tr_idx][col], "t": target.iloc[tr_idx]})
                agg = grp.groupby("v")["t"].agg(["sum", "count"])
                # Strong smoothing to prevent overfit
                agg["e"] = (agg["sum"] + 20 * gm) / (agg["count"] + 20)
                enc[val_idx] = tr.iloc[val_idx][col].map(agg["e"]).fillna(gm).values
            full_grp = pd.DataFrame({"v": tr[col], "t": target})
            full_agg = full_grp.groupby("v")["t"].agg(["sum", "count"])
            full_agg["e"] = (full_agg["sum"] + 20 * gm) / (full_agg["count"] + 20)
            tr[te_col] = enc
            te[te_col] = te[col].map(full_agg["e"]).fillna(gm).values
        tr.drop(columns=te_target_cols, inplace=True)
        te.drop(columns=te_target_cols, inplace=True)
    
    # Low-cardinality → label encoding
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
# 피처 안정성 필터 (KS-test)
# ============================================================
def filter_stable_features(X_tr, X_te, feature_names, ks_threshold=0.15):
    """
    Train/test 분포가 비슷한 피처만 선택.
    KS statistic > threshold → 분포 이동이 크므로 제거.
    """
    stable = []
    dropped = []
    for i, fname in enumerate(feature_names):
        stat, pval = ks_2samp(X_tr[:, i], X_te[:, i])
        if stat <= ks_threshold:
            stable.append(i)
        else:
            dropped.append((fname, stat))
    
    if dropped:
        print(f"\n  [KS filter] {len(dropped)} features dropped (KS > {ks_threshold}):")
        for fn, s in sorted(dropped, key=lambda x: -x[1])[:10]:
            print(f"    {fn}: KS={s:.3f}")
        if len(dropped) > 10:
            print(f"    ... and {len(dropped)-10} more")
    
    print(f"  [KS filter] {len(stable)} features retained out of {len(feature_names)}")
    return stable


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


# ============================================================
# Main
# ============================================================
def main():
    np.random.seed(42)
    target = train_raw["completed"].copy()
    y = target.values
    pw = (y == 0).sum() / (y == 1).sum()
    pos_rate = y.mean()
    N = len(y)
    
    # ============================================================
    # STEP 1: 전처리
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 1: 전처리 (텍스트 없음, shift 피처 제거)")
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
    
    # NaN 처리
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
    
    print(f"Features before filter: {len(feature_names)}")
    
    # ============================================================
    # STEP 2: 피처 안정성 필터
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 2: KS-test 피처 안정성 필터")
    print("=" * 60)
    
    stable_idx = filter_stable_features(X_all, X_te_all, feature_names, ks_threshold=0.15)
    stable_names = [feature_names[i] for i in stable_idx]
    X = X_all[:, stable_idx]
    X_te = X_te_all[:, stable_idx]
    print(f"Final features: {len(stable_names)}")
    print(f"Names: {stable_names}")
    
    # Also keep ALL features version for comparison
    X_full = X_all
    X_te_full = X_te_all
    
    # ============================================================
    # STEP 3: 모델 학습 — v2 스타일 보수적 파라미터
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: CatBoost 학습 (v2 보수적 파라미터)")
    print("=" * 60)
    
    results = {}
    
    # ── Model A: CB v2-style (stable features only) ──
    cb_v2 = dict(
        iterations=300, learning_rate=0.05, depth=5,
        l2_leaf_reg=5.0, min_data_in_leaf=20,
        auto_class_weights="Balanced",
        random_strength=1.0, bagging_temperature=1.0,
        verbose=0, eval_metric="Logloss",
        early_stopping_rounds=30,
    )
    
    oof_cb = np.zeros(N)
    tst_cb = np.zeros(M)
    
    for seed in [42]:  # 싱글 시드 (과적합 방지)
        for tri, vai in folds:
            m = cb.CatBoostClassifier(**{**cb_v2, "random_seed": seed})
            m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
            oof_cb[vai] += m.predict_proba(X[vai])[:, 1]
            tst_cb += m.predict_proba(X_te)[:, 1] / N_FOLDS
    
    t, f = find_best_threshold(y, oof_cb)
    results["cb_stable"] = {"oof": oof_cb, "tst": tst_cb}
    print(f"  CB (stable, v2 params): OOF F1={f:.4f}")
    
    # ── Model B: CB v2-style (ALL features — no KS filter) ──
    oof_cb_full = np.zeros(N)
    tst_cb_full = np.zeros(M)
    
    for seed in [42]:
        for tri, vai in folds:
            m = cb.CatBoostClassifier(**{**cb_v2, "random_seed": seed})
            m.fit(cb.Pool(X_full[tri], y[tri]), eval_set=cb.Pool(X_full[vai], y[vai]))
            oof_cb_full[vai] += m.predict_proba(X_full[vai])[:, 1]
            tst_cb_full += m.predict_proba(X_te_full)[:, 1] / N_FOLDS
    
    t, f = find_best_threshold(y, oof_cb_full)
    results["cb_full"] = {"oof": oof_cb_full, "tst": tst_cb_full}
    print(f"  CB (full features): OOF F1={f:.4f}")
    
    # ── Model C: CB ultra-conservative (very strong reg) ──
    cb_ultra = dict(
        iterations=200, learning_rate=0.03, depth=4,
        l2_leaf_reg=10.0, min_data_in_leaf=30,
        auto_class_weights="Balanced",
        random_strength=2.0, bagging_temperature=1.5,
        verbose=0, eval_metric="Logloss",
        early_stopping_rounds=30,
    )
    
    oof_ultra = np.zeros(N)
    tst_ultra = np.zeros(M)
    
    for seed in [42]:
        for tri, vai in folds:
            m = cb.CatBoostClassifier(**{**cb_ultra, "random_seed": seed})
            m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
            oof_ultra[vai] += m.predict_proba(X[vai])[:, 1]
            tst_ultra += m.predict_proba(X_te)[:, 1] / N_FOLDS
    
    t, f = find_best_threshold(y, oof_ultra)
    results["cb_ultra"] = {"oof": oof_ultra, "tst": tst_ultra}
    print(f"  CB (ultra-conservative): OOF F1={f:.4f}")
    
    # ── Model D: LightGBM (v2 보수적) ──
    lgb_p = dict(
        objective="binary", metric="binary_logloss", 
        boosting_type="gbdt",
        n_estimators=300, learning_rate=0.05,
        num_leaves=31, max_depth=5,
        min_child_samples=20, subsample=0.80,
        colsample_bytree=0.80, reg_alpha=0.1,
        reg_lambda=1.0, is_unbalance=True,
        verbose=-1, n_jobs=1,
    )
    
    oof_lgb = np.zeros(N)
    tst_lgb = np.zeros(M)
    
    for seed in [42]:
        for tri, vai in folds:
            m = lgb.LGBMClassifier(**{**lgb_p, "random_state": seed})
            m.fit(X[tri], y[tri], eval_set=[(X[vai], y[vai])],
                  callbacks=[lgb.early_stopping(30, verbose=False),
                             lgb.log_evaluation(0)])
            oof_lgb[vai] += m.predict_proba(X[vai])[:, 1]
            tst_lgb += m.predict_proba(X_te)[:, 1] / N_FOLDS
    
    t, f = find_best_threshold(y, oof_lgb)
    results["lgb_stable"] = {"oof": oof_lgb, "tst": tst_lgb}
    print(f"  LGB (stable features): OOF F1={f:.4f}")
    
    # ── Model E: LogisticRegression (가장 단순, 과적합 위험 최소) ──
    oof_lr = np.zeros(N)
    tst_lr = np.zeros(M)
    
    for tri, vai in folds:
        sc = StandardScaler()
        lr = LogisticRegression(C=1.0, class_weight="balanced", 
                                max_iter=1000, random_state=42)
        lr.fit(sc.fit_transform(X[tri]), y[tri])
        oof_lr[vai] = lr.predict_proba(sc.transform(X[vai]))[:, 1]
        tst_lr += lr.predict_proba(sc.transform(X_te))[:, 1] / N_FOLDS
    
    t, f = find_best_threshold(y, oof_lr)
    results["lr"] = {"oof": oof_lr, "tst": tst_lr}
    print(f"  LogReg: OOF F1={f:.4f}")
    
    # ============================================================
    # STEP 4: 간단 앙상블 (2~3개만)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 4: 앙상블")
    print("=" * 60)
    
    strats = {}
    
    # 전략 1: CB stable solo (v2 재현 목표)
    t, f = find_best_threshold(y, results["cb_stable"]["oof"])
    strats["cb_stable"] = (f, t, results["cb_stable"]["tst"], results["cb_stable"]["oof"])
    
    # 전략 2: CB full solo
    t, f = find_best_threshold(y, results["cb_full"]["oof"])
    strats["cb_full"] = (f, t, results["cb_full"]["tst"], results["cb_full"]["oof"])
    
    # 전략 3: CB ultra-conservative
    t, f = find_best_threshold(y, results["cb_ultra"]["oof"])
    strats["cb_ultra"] = (f, t, results["cb_ultra"]["tst"], results["cb_ultra"]["oof"])
    
    # 전략 4: CB + LGB stable (2-model avg)
    oof2 = (results["cb_stable"]["oof"] + results["lgb_stable"]["oof"]) / 2
    tst2 = (results["cb_stable"]["tst"] + results["lgb_stable"]["tst"]) / 2
    t, f = find_best_threshold(y, oof2)
    strats["cb_lgb"] = (f, t, tst2, oof2)
    
    # 전략 5: CB + LGB + LR (3-model avg)
    oof3 = (results["cb_stable"]["oof"] + results["lgb_stable"]["oof"] + results["lr"]["oof"]) / 3
    tst3 = (results["cb_stable"]["tst"] + results["lgb_stable"]["tst"] + results["lr"]["tst"]) / 3
    t, f = find_best_threshold(y, oof3)
    strats["cb_lgb_lr"] = (f, t, tst3, oof3)
    
    # 전략 6: Rank avg (CB + LGB)
    oof_r = (rankdata(results["cb_stable"]["oof"]) + rankdata(results["lgb_stable"]["oof"])) / 2 / N
    tst_r = (rankdata(results["cb_stable"]["tst"]) + rankdata(results["lgb_stable"]["tst"])) / 2 / M
    t, f = find_best_threshold(y, oof_r)
    strats["rank_cb_lgb"] = (f, t, tst_r, oof_r)
    
    # 전략 7: CB stable 3-seed (seed diversity만 추가, 피처 고정)
    oof_3s = np.zeros(N)
    tst_3s = np.zeros(M)
    for seed in [42, 123, 2024]:
        skf_s = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for tri, vai in skf_s.split(X, y):
            m = cb.CatBoostClassifier(**{**cb_v2, "random_seed": seed})
            m.fit(cb.Pool(X[tri], y[tri]), eval_set=cb.Pool(X[vai], y[vai]))
            oof_3s[vai] += m.predict_proba(X[vai])[:, 1] / 3
            tst_3s += m.predict_proba(X_te)[:, 1] / (N_FOLDS * 3)
    
    t, f = find_best_threshold(y, oof_3s)
    results["cb_3seed"] = {"oof": oof_3s, "tst": tst_3s}
    strats["cb_3seed"] = (f, t, tst_3s, oof_3s)
    
    # 전략 8: multi-seed CB + LGB avg
    oof_ms = (oof_3s + results["lgb_stable"]["oof"]) / 2
    tst_ms = (tst_3s + results["lgb_stable"]["tst"]) / 2
    t, f = find_best_threshold(y, oof_ms)
    strats["cb3s_lgb"] = (f, t, tst_ms, oof_ms)
    
    print("\n--- 전략별 OOF F1 ---")
    for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
        sf, st, sp, so = strats[sn]
        print(f"  {sn:15s}: OOF F1={sf:.4f}")
    
    best_name = max(strats, key=lambda k: strats[k][0])
    best_f1, best_t, best_tst, best_oof = strats[best_name]
    print(f"\n>>> Best OOF: {best_name} ({best_f1:.4f})")
    
    # ============================================================
    # STEP 5: v2 submission과 비교 분석
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 5: v2 (LB 0.44) 대비 예측 비교")
    print("=" * 60)
    
    v2_path = DATA_DIR / "submission_cb_solo_trainrate.csv"
    if v2_path.exists():
        v2_sub = pd.read_csv(v2_path)
        v2_preds = v2_sub["completed"].values
        
        for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
            sf, st, sp, so = strats[sn]
            tk = topk_threshold(sp, pos_rate)
            v8_preds = (sp >= tk).astype(int)
            agree = (v2_preds == v8_preds).sum()
            print(f"  {sn:15s}: v2 일치율={agree}/{M} ({agree/M:.1%}), diff={M-agree}")
    
    # ============================================================
    # STEP 6: 제출 파일 생성
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 6: 제출 파일")
    print("=" * 60)
    
    # 모든 전략 × trainrate + 보수적 rate
    for sn in strats:
        sf, st, sp, so = strats[sn]
        
        for rate, rname in [(pos_rate, "trainrate"), (0.25, "r25"), (0.20, "r20")]:
            tk = topk_threshold(sp, rate)
            preds = (sp >= tk).astype(int)
            s = sub.copy()
            s["completed"] = preds
            fname = f"submission_v8_{sn}_{rname}.csv"
            s.to_csv(DATA_DIR / fname, index=False)
        
        # OOF-optimal threshold
        p_oof = (sp >= st).astype(int)
        s = sub.copy()
        s["completed"] = p_oof
        s.to_csv(DATA_DIR / f"submission_v8_{sn}_oofopt.csv", index=False)
    
    # Summary
    print("\n--- 추천 제출 (trainrate 기준) ---")
    for sn in sorted(strats, key=lambda k: strats[k][0], reverse=True):
        sf, st, sp, so = strats[sn]
        tk_tr = topk_threshold(sp, pos_rate)
        n_pos = (sp >= tk_tr).astype(int).sum()
        
        # v2 일치율
        v2_agree = "N/A"
        if v2_path.exists():
            v2_preds = pd.read_csv(v2_path)["completed"].values
            v8_preds = (sp >= tk_tr).astype(int)
            v2_agree = f"{(v2_preds == v8_preds).sum()/M:.1%}"
        
        tr_f1 = f1_score(y, (so >= np.quantile(so, 1 - pos_rate)).astype(int))
        print(f"  v8_{sn}_trainrate: OOF={sf:.4f} trF1={tr_f1:.4f} pos={n_pos} v2일치={v2_agree}")
    
    print(f"\n  ★ 핵심 전략: v2와 일치율이 가장 높은 모델이 LB에서도 좋을 확률 높음")
    print(f"  ★ OOF F1이 약간 낮아도 일반화가 좋으면 LB에서 더 높음")
    
    return best_f1


if __name__ == "__main__":
    f1 = main()
    print(f"\nOOF F1 = {f1:.4f}")
