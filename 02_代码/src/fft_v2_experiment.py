# -*- coding: utf-8 -*-
"""E7 并行实验：FFT 频段 v2（归一化频率）与主特征 v1 的同折对比。

主特征集保持 data/features.csv（FEATURE_VERSION）不变；本脚本仅在
outputs/experiments/ 下生成 v2 特征与同模型/同分组折的对比表，
并根据回归与质量指标是否确有提升且不破坏解释性给出是否建议切换的结论。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.preprocess import process_one  # noqa: E402
from features import FEATURE_VERSION, FEATURE_VERSION_V2  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402
from models_classic import (SEEDS, clf_metrics, make_clf_models, make_reg_models,  # noqa: E402
                            reg_metrics)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
EXP = OUT / "experiments"


def build_features_v2(ds: pd.DataFrame) -> pd.DataFrame:
    """复用 process_one 的特征管线（仅 FFT 频段走归一化频率 v2），保存并行实验特征表。"""
    rows = []
    for _, row in ds.iterrows():
        raw = read_sensor_csv(DATA / "raw" / f"{row['id']}.csv")
        _, _, _, _, feats, _ = process_one(raw, row, fft_version="v2")
        rows.append({"id": str(row["id"]), **feats})
    EXP.mkdir(parents=True, exist_ok=True)
    feat_v2 = pd.DataFrame(rows)
    feat_v2.to_csv(EXP / "features_v2.csv", index=False, encoding="utf-8-sig")
    meta = {
        "feature_version": FEATURE_VERSION_V2,
        "base_feature_version": FEATURE_VERSION,
        "n_features": len(feat_v2.columns) - 1,
        "columns": [c for c in feat_v2.columns if c != "id"],
        "fft_bands": "按归一化频率 cycles/sample（Nyquist=0.5）切分为 <1/3 Nyquist、1/3–2/3 Nyquist、>=2/3 Nyquist",
        "note": "并行实验分支，未替换主特征集 data/features.csv；是否切换见 e7_fft_v2_decision.json",
    }
    (EXP / "feature_meta_v2.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return feat_v2


def run_comparison() -> pd.DataFrame:
    t0 = time.time()
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feat_v1 = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    feat_v2 = build_features_v2(ds)
    fcols = [c for c in feat_v1.columns if c != "id"]
    assert [c for c in feat_v2.columns if c != "id"] == fcols, "v2 特征列必须与 v1 完全一致"
    df = ds.merge(feat_v1, on="id", how="inner", suffixes=("", "_f"))
    df = df.merge(feat_v2.add_suffix("__v2").rename(columns={"id__v2": "id"}), on="id", how="left")
    y = pd.to_numeric(df["摩擦系数mu"], errors="coerce").astype(float).values
    df["y"] = y
    valid = np.isfinite(y) & (y > 0)
    groups = (df["实验族"].astype(str) + "|" + df["文件名工况码"].astype(str)).values
    q = df["quality_label"].astype(int).values
    idx_valid = np.where(valid)[0]

    sets = {
        "v1_main": (df[fcols].astype(float).values, FEATURE_VERSION),
        "v2_fft_norm": (df[[f"{c}__v2" for c in fcols]].astype(float).values, FEATURE_VERSION_V2),
    }
    reg_by_seed, clf_by_seed = [], []

    # ---------------- 回归：与 E1 完全相同的模型与 StratifiedGroupKFold 折 ----------------
    for seed in SEEDS:
        bins = pd.qcut(df.loc[valid, "y"], q=4, labels=False, duplicates="drop").astype(int).values
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            idx_valid, bins, groups[idx_valid]))
        # 物理先验 Physics-Huber（与 E1 相同）
        ph_cols = ["f_act_q10", "f_act_q25", "f_act_q50"]
        ph_idx = [fcols.index(c) for c in ph_cols]
        for sname, (X, ver) in sets.items():
            oof_ph = np.full(len(df), np.nan)
            for tr_loc, te_loc in splits:
                tr, te = idx_valid[tr_loc], idx_valid[te_loc]
                m = HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=500).fit(X[tr][:, ph_idx], y[tr])
                oof_ph[te] = m.predict(X[te][:, ph_idx])
            pm = reg_metrics(y[idx_valid], oof_ph[idx_valid])
            reg_by_seed.append({"task": "regression", "model": "Physics-Huber", "feature_set": sname,
                                "feature_version": ver, "seed": seed, **pm})
            for name, factory in make_reg_models(seed).items():
                oof = np.full(len(df), np.nan)
                for tr_loc, te_loc in splits:
                    tr, te = idx_valid[tr_loc], idx_valid[te_loc]
                    m = factory()
                    m.fit(X[tr], y[tr])
                    oof[te] = m.predict(X[te])
                pm = reg_metrics(y[idx_valid], oof[idx_valid])
                reg_by_seed.append({"task": "regression", "model": name, "feature_set": sname,
                                    "feature_version": ver, "seed": seed, **pm})
                if name == "GBR-Huber":
                    oof_gbr = oof.copy()
            # 集成权重与部署一致（读取 0.6/0.4 来源；若权重文件存在则按文件值）
            try:
                from core.rules import load_ensemble_weights
                w = load_ensemble_weights()
                w_ph, w_gb = float(w["physics_huber"]), float(w["gbr_huber"])
            except Exception:
                w_ph, w_gb = 0.6, 0.4
            oof_ens = w_ph * oof_ph + w_gb * oof_gbr
            pm = reg_metrics(y[idx_valid], oof_ens[idx_valid])
            reg_by_seed.append({"task": "regression", "model": "Ensemble", "feature_set": sname,
                                "feature_version": ver, "seed": seed, **pm})
            print(f"[E7 reg] seed={seed} {sname:12s} done ({time.time() - t0:.0f}s)")

    # ---------------- 质量分类：与 E5 完全相同的模型与分组折 ----------------
    n_pos = int(q.sum()); pos_weight = (len(q) - n_pos) / max(n_pos, 1)
    for seed in SEEDS:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            np.arange(len(df)), q, groups))
        for sname, (X, ver) in sets.items():
            for name, factory in make_clf_models(seed, pos_weight).items():
                oof_prob = np.full(len(df), np.nan)
                for tr, te in splits:
                    m = factory()
                    if name == "HistGradientBoosting":
                        sw = np.where(q[tr] == 1, pos_weight, 1.0)
                        m.fit(X[tr], q[tr], sample_weight=sw)
                    else:
                        m.fit(X[tr], q[tr])
                    oof_prob[te] = m.predict_proba(X[te])[:, 1]
                cm = clf_metrics(q, oof_prob)
                clf_by_seed.append({"task": "quality", "model": name, "feature_set": sname,
                                    "feature_version": ver, "seed": seed, **cm})
            # 无监督 IsolationForest（与 E5 相同设置）
            oof_score = np.full(len(df), np.nan)
            for tr, te in splits:
                imp = SimpleImputer(strategy="median"); sc = StandardScaler()
                Xtr = sc.fit_transform(imp.fit_transform(X[tr]))
                Xte = sc.transform(imp.transform(X[te]))
                iso = IsolationForest(n_estimators=300, contamination=max(n_pos / len(df), 0.05),
                                      random_state=seed, n_jobs=-1).fit(Xtr)
                oof_score[te] = -iso.decision_function(Xte)
            score_bin = (oof_score >= np.quantile(oof_score, 1 - n_pos / len(df))).astype(int)
            cm = clf_metrics(q, score_bin, thr=0.5)
            clf_by_seed.append({"task": "quality", "model": "IsolationForest(无监督)", "feature_set": sname,
                                "feature_version": ver, "seed": seed, **cm})
            print(f"[E7 quality] seed={seed} {sname:12s} done ({time.time() - t0:.0f}s)")

    reg_df = pd.DataFrame(reg_by_seed)
    clf_df = pd.DataFrame(clf_by_seed)
    reg_df.to_csv(EXP / "e7_fft_v2_regression_by_seed.csv", index=False, encoding="utf-8-sig")
    clf_df.to_csv(EXP / "e7_fft_v2_quality_by_seed.csv", index=False, encoding="utf-8-sig")

    keys = ["task", "model", "feature_set", "feature_version"]
    reg_sum = reg_df.groupby(keys).agg(
        n_seeds=("seed", "nunique"),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
    ).reset_index()
    reg_sum["n_samples"] = int(valid.sum())
    clf_sum = clf_df.groupby(keys).agg(
        n_seeds=("seed", "nunique"),
        Accuracy_mean=("Accuracy", "mean"), Accuracy_std=("Accuracy", "std"),
        F1_pos_mean=("F1_pos", "mean"), F1_pos_std=("F1_pos", "std"),
        F1_macro_mean=("F1_macro", "mean"), F1_macro_std=("F1_macro", "std"),
        ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_std=("ROC_AUC", "std"),
        PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_std=("PR_AUC", "std"),
    ).reset_index()
    clf_sum["n_samples"] = int(len(df))
    out = pd.concat([reg_sum, clf_sum], ignore_index=True)
    out["n_features"] = len(fcols)
    out.to_csv(MET / "e7_fft_v2_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------------- 切换决策：只有确有提升且质量不退化才建议切换 ----------------
    def _get(tbl, task, model, fset, col):
        r = tbl[(tbl["task"] == task) & (tbl["model"] == model) & (tbl["feature_set"] == fset)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    d_mae = _get(reg_sum, "regression", "Ensemble", "v1_main", "MAE_mean") - \
        _get(reg_sum, "regression", "Ensemble", "v2_fft_norm", "MAE_mean")
    d_r2 = _get(reg_sum, "regression", "Ensemble", "v2_fft_norm", "R2_mean") - \
        _get(reg_sum, "regression", "Ensemble", "v1_main", "R2_mean")
    d_rf_auc = _get(clf_sum, "quality", "RandomForest", "v2_fft_norm", "ROC_AUC_mean") - \
        _get(clf_sum, "quality", "RandomForest", "v1_main", "ROC_AUC_mean")
    d_lr_f1 = _get(clf_sum, "quality", "LogisticRegression", "v2_fft_norm", "F1_pos_mean") - \
        _get(clf_sum, "quality", "LogisticRegression", "v1_main", "F1_pos_mean")
    reg_improved = (d_r2 >= 0.005) and (d_mae >= 0.0005)
    quality_ok = (d_rf_auc >= -0.005) and (d_lr_f1 >= -0.01)
    recommend = bool(reg_improved and quality_ok)
    reason = []
    if not reg_improved:
        reason.append(f"回归最优集成未达实质提升（ΔR²={d_r2:+.4f}, ΔMAE={d_mae:+.5f}）")
    if not quality_ok:
        reason.append(f"质量指标未同步改善（ΔRF ROC-AUC={d_rf_auc:+.4f}, ΔLR F1={d_lr_f1:+.4f}）")
    if not reason:
        reason.append("回归与质量指标均有实质提升且频段语义保持可解释")
    decision = {
        "recommend_switch": recommend,
        "decision": "建议切换到 v2" if recommend else "保留主特征集 v1，v2 仅保留为并行实验分支",
        "criteria": {"reg_R2_gain_min": 0.005, "reg_MAE_gain_min": 0.0005,
                     "quality_RF_AUC_drop_max": 0.005, "quality_LR_F1_drop_max": 0.01},
        "deltas_v2_minus_v1": {"ensemble_R2": d_r2, "ensemble_MAE": -d_mae,
                               "rf_quality_ROC_AUC": d_rf_auc, "lr_quality_F1_pos": d_lr_f1},
        "reasons": reason,
        "explainability": "v2 保留同名 6 个频域特征并把 1Hz/3Hz 绝对阈值改为 Nyquist 比例；语义仍可解释但数值尺度变化，需同步更新报告解释。",
        "files": ["outputs/metrics/e7_fft_v2_comparison.csv",
                  "outputs/experiments/features_v2.csv",
                  "outputs/experiments/feature_meta_v2.json"],
        "seeds": SEEDS, "n_regression": int(valid.sum()), "n_quality": int(len(df)),
    }
    (MET / "e7_fft_v2_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    print(f"[done] E7 FFT v2 comparison in {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    run_comparison()
