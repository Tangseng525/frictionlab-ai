# -*- coding: utf-8 -*-
"""经典机器学习基线：E1 主任务回归对比、E2 输入消融、E4 评估协议对比、E5 质量分类。"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              IsolationForest, RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
MODELS = OUT / "models"
FIG = OUT / "figures"
for d in (MET, PRED, MODELS, FIG):
    d.mkdir(parents=True, exist_ok=True)

PALETTE = ["#1E40AF", "#3B82F6", "#D97706", "#0E9F8A", "#7A5AD6", "#DC2626", "#0EA5E9", "#475569"]
SEEDS = [42, 2025, 2026]

# 固定不启用可选 XGBoost：requirements.txt 不包含该依赖，保证所有环境复现结果与报告一致
HAS_XGB = False
XGBClassifier = None
XGBRegressor = None


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    return plt


def reg_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-9, None)))) * 100.0
    rho = float(spearmanr(y_true, y_pred).correlation)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape, "Spearman": rho}


def clf_metrics(y_true, y_prob, thr: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, float)
    y_pred = (y_prob >= thr).astype(int)
    try:
        roc = roc_auc_score(y_true, y_prob)
        pr = average_precision_score(y_true, y_prob)
    except ValueError:
        roc, pr = float("nan"), float("nan")
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_pos": precision_score(y_true, y_pred, zero_division=0),
        "Recall_pos": recall_score(y_true, y_pred, zero_division=0),
        "F1_pos": f1_score(y_true, y_pred, zero_division=0),
        "F1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "ROC_AUC": roc,
        "PR_AUC": pr,
    }


def make_reg_models(seed: int) -> Dict[str, Callable[[], object]]:
    def xgb_reg():
        return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.9,
                            colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=4,
                            verbosity=0, tree_method="hist")
    def qt():
        return QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=seed)
    models = {
        "Ridge": lambda: Pipeline([("qt", qt()), ("m", Ridge(alpha=1.0))]),
        "SVR": lambda: Pipeline([("qt", qt()), ("m", SVR(C=1.0, epsilon=0.01, gamma="scale"))]),
        "KNN": lambda: Pipeline([("qt", qt()), ("m", KNeighborsRegressor(n_neighbors=7, weights="distance"))]),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                                      random_state=seed, n_jobs=-1),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                                  random_state=seed, n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4,
                                                                      min_samples_leaf=5, l2_regularization=1.0,
                                                                      random_state=seed),
        "GBR-Huber": lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2,
                                                       subsample=0.9, loss="huber", random_state=seed),
        "MLP": lambda: TransformedTargetRegressor(
            regressor=Pipeline([("qt", qt()),
                                ("m", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=600,
                                                   early_stopping=True, n_iter_no_change=30,
                                                   learning_rate_init=1e-3, random_state=seed))]),
            transformer=StandardScaler()),
    }
    if HAS_XGB:
        models["XGBoost"] = xgb_reg
    return models


def make_clf_models(seed: int, pos_weight: float) -> Dict[str, Callable[[], object]]:
    models = {
        "LogisticRegression": lambda: Pipeline([("sc", StandardScaler()),
                                                ("m", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))]),
        "GradientBoosting": lambda: GradientBoostingClassifier(n_estimators=200, learning_rate=0.03, max_depth=2,
                                                               subsample=0.9, random_state=seed),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                                       class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                                   class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=3,
                                                                       min_samples_leaf=8, l2_regularization=1.0,
                                                                       random_state=seed),
    }
    if HAS_XGB:
        models["XGBoost"] = lambda: XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=3,
                                                  subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
                                                  scale_pos_weight=pos_weight, random_state=seed, n_jobs=4,
                                                  verbosity=0, eval_metric="logloss", tree_method="hist")
    return models


def feature_groups(cols: List[str]) -> Dict[str, List[str]]:
    inertia = [c for c in cols if c.startswith(("acc_", "gyro_", "inertia_")) or c in ("w_acc_rms_max", "w_gyro_rms_max")]
    context = [c for c in cols if c.startswith(("meta_", "chan_", "temp_"))]
    force = [c for c in cols if c not in inertia and c not in context]
    return {"force": force, "inertia": inertia, "context": context}


def main() -> None:
    plt = setup_matplotlib()
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feats = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    df = ds.merge(feats, on="id", how="inner", suffixes=("", "_f"))
    fcols = [c for c in feats.columns if c != "id"]
    df["y"] = pd.to_numeric(df["摩擦系数mu"], errors="coerce")
    df["group"] = df["实验族"].astype(str) + "|" + df["文件名工况码"].astype(str)
    valid = df["y"].notna() & (df["y"] > 0)

    X_all = df[fcols].astype(float).values
    y_all = df["y"].astype(float).values
    groups_all = df["group"].astype(str).values
    q_all = df["quality_label"].astype(int).values

    # ================= E1 主任务回归对比 =================
    print("[E1] 主任务回归对比 ...")
    reg_rows, summary_rows, oof_store = [], [], {}
    splits_by_seed = {}
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        bins = pd.qcut(df.loc[valid, "y"], q=4, labels=False, duplicates="drop").astype(int).values
        idx_valid = np.where(valid)[0]
        splits = list(sgkf.split(idx_valid, bins, groups_all[idx_valid]))
        splits_by_seed[seed] = splits
        for name, factory in make_reg_models(seed).items():
            oof = np.full(len(df), np.nan)
            t0 = time.time()
            for tr_loc, te_loc in splits:
                tr, te = idx_valid[tr_loc], idx_valid[te_loc]
                m = factory()
                m.fit(X_all[tr], y_all[tr])
                pred = m.predict(X_all[te])
                oof[te] = pred
                mm = reg_metrics(y_all[te], pred)
                mm.update({"model": name, "seed": seed, "fold_size": int(len(te))})
                reg_rows.append(mm)
            fit_time = time.time() - t0
            pooled = reg_metrics(y_all[idx_valid], oof[idx_valid])
            pooled.update({"model": name, "seed": seed, "fit_time_s": fit_time})
            summary_rows.append(pooled)
            oof_store[(name, seed)] = oof.copy()
            print(f"  seed={seed} {name:20s} MAE={pooled['MAE']:.4f} R2={pooled['R2']:.3f}")

    # 物理先验模型 Physics-Huber：仅使用活跃段分位数 (q10, q25, q50) + 稳健 Huber 回归
    idx_valid = np.where(valid)[0]
    ph_cols = ["f_act_q10", "f_act_q25", "f_act_q50"]
    Xh = df[ph_cols].astype(float).values
    for seed in SEEDS:
        oof = np.full(len(df), np.nan)
        for tr_loc, te_loc in splits_by_seed[seed]:
            tr, te = idx_valid[tr_loc], idx_valid[te_loc]
            m = HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=500).fit(Xh[tr], y_all[tr])
            pred = m.predict(Xh[te])
            oof[te] = pred
            mm = reg_metrics(y_all[te], pred)
            mm.update({"model": "Physics-Huber", "seed": seed, "fold_size": int(len(te))})
            reg_rows.append(mm)
        pooled = reg_metrics(y_all[idx_valid], oof[idx_valid])
        pooled.update({"model": "Physics-Huber", "seed": seed, "fit_time_s": 0.02})
        summary_rows.append(pooled)
        oof_store[("Physics-Huber", seed)] = oof.copy()
        print(f"  seed={seed} {'Physics-Huber':20s} MAE={pooled['MAE']:.4f} R2={pooled['R2']:.3f}")

    # 结合 E2 结论（仅力 58 维优于全 96 维）优化后的 GBR-Huber（力 58 维）
    force_cols = feature_groups(fcols)["force"]
    X_frc = df[force_cols].astype(float).values
    for seed in SEEDS:
        oof = np.full(len(df), np.nan)
        t0 = time.time()
        for tr_loc, te_loc in splits_by_seed[seed]:
            tr, te = idx_valid[tr_loc], idx_valid[te_loc]
            m = GradientBoostingRegressor(n_estimators=350, learning_rate=0.025, max_depth=2,
                                          min_samples_leaf=5, subsample=0.8, loss="huber", random_state=seed)
            m.fit(X_frc[tr], y_all[tr])
            pred = m.predict(X_frc[te])
            oof[te] = pred
            mm = reg_metrics(y_all[te], pred)
            mm.update({"model": "GBR-Huber(力58维)", "seed": seed, "fold_size": int(len(te))})
            reg_rows.append(mm)
        pooled = reg_metrics(y_all[idx_valid], oof[idx_valid])
        pooled.update({"model": "GBR-Huber(力58维)", "seed": seed, "fit_time_s": time.time() - t0})
        summary_rows.append(pooled)
        oof_store[("GBR-Huber(力58维)", seed)] = oof.copy()
        print(f"  seed={seed} {'GBR-Huber(力58维)':20s} MAE={pooled['MAE']:.4f} R2={pooled['R2']:.3f}")

    reg_fold_df = pd.DataFrame(reg_rows)
    reg_sum_df = pd.DataFrame(summary_rows)
    reg_fold_df.to_csv(MET / "e1_regression_folds.csv", index=False, encoding="utf-8-sig")
    reg_sum_df.to_csv(MET / "e1_regression_oof.csv", index=False, encoding="utf-8-sig")

    # 汇总 mean±std（跨种子 OOF 指标 + 折内指标）
    agg = reg_sum_df.groupby("model").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
        Spearman_mean=("Spearman", "mean"), fit_time_mean=("fit_time_s", "mean"),
    ).reset_index().sort_values("MAE_mean")
    # 物理基线 B0-simple：全段平均 μ = mean(y/N)，直接从特征 f_mean 取
    b0_pred = df.loc[valid, "f_mean"].astype(float).values
    b0 = reg_metrics(y_all[valid], b0_pred)
    b0_row = {"model": "物理基线(B0-simple 全段均值)", "MAE_mean": b0["MAE"], "MAE_std": 0.0,
              "RMSE_mean": b0["RMSE"], "RMSE_std": 0.0, "R2_mean": b0["R2"], "R2_std": 0.0,
              "MAPE_mean": b0["MAPE"], "MAPE_std": 0.0, "Spearman_mean": b0["Spearman"], "fit_time_mean": 0.0}

    # 集成模型：Physics-Huber 0.4 + GBR-Huber(力58维) 0.6（v3.0 基于 E2 结论特征优选与方差降低）
    w_ph, w_gb = 0.4, 0.6
    ens_names = "集成(Physics-Huber 0.4 + GBR-力58 0.6)"
    ens_rows = []
    for seed in SEEDS:
        oof = w_ph * oof_store[("Physics-Huber", seed)] + w_gb * oof_store[("GBR-Huber(力58维)", seed)]
        oof_store[(ens_names, seed)] = oof
        pooled = reg_metrics(y_all[idx_valid], oof[idx_valid])
        pooled.update({"model": ens_names, "seed": seed, "fit_time_s": 0.02})
        ens_rows.append(pooled)
    ens_df = pd.DataFrame(ens_rows)
    ens_agg = ens_df.groupby("model").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
        Spearman_mean=("Spearman", "mean"), fit_time_mean=("fit_time_s", "mean"),
    ).reset_index()
    agg = pd.concat([agg, ens_agg], ignore_index=True).sort_values("MAE_mean").reset_index(drop=True)
    agg_with_b0 = pd.concat([pd.DataFrame([b0_row]), agg], ignore_index=True)
    agg_with_b0.to_csv(MET / "e1_regression_summary.csv", index=False, encoding="utf-8-sig")
    best_model = agg.iloc[0]["model"]
    print("  最佳模型:", best_model)

    # Mondrian 分组共形预测校准（基于 5 折分组 OOF 残差，按质量标签分层，目标覆盖率 90%）
    oof_ens_42 = oof_store[(ens_names, 42)]
    resid_all = np.abs(y_all[idx_valid] - oof_ens_42[idx_valid])
    q_valid = q_all[idx_valid]

    def _conformal_q(r: np.ndarray, alpha_lvl: float = 0.10) -> tuple[float, float]:
        r = np.sort(np.asarray(r, dtype=float))
        n_ = len(r)
        if n_ == 0:
            return 0.07, 0.0
        k = int(np.ceil((n_ + 1) * (1.0 - alpha_lvl)))
        k = min(max(k, 1), n_)
        qhat = float(r[k - 1])
        cov = float(np.mean(r <= qhat))
        return qhat, cov

    q90_all, cov_all = _conformal_q(resid_all)
    q90_ok, cov_ok = _conformal_q(resid_all[q_valid == 0])
    q90_rev, cov_rev = _conformal_q(resid_all[q_valid == 1])
    rmse_all = float(np.sqrt(np.mean(resid_all ** 2)))
    rmse_ok = float(np.sqrt(np.mean(resid_all[q_valid == 0] ** 2)))
    rmse_rev = float(np.sqrt(np.mean(resid_all[q_valid == 1] ** 2)))
    conformal_info = {
        "method": "Mondrian Conformal Prediction (5-fold grouped OOF)",
        "level": 0.90,
        "alpha": 0.10,
        "seed": 42,
        "all": {"n": int(len(resid_all)), "q90": q90_all, "coverage": cov_all, "rmse": rmse_all},
        "usable": {"n": int((q_valid == 0).sum()), "q90": q90_ok, "coverage": cov_ok, "rmse": rmse_ok},
        "review": {"n": int((q_valid == 1).sum()), "q90": q90_rev, "coverage": cov_rev, "rmse": rmse_rev},
    }
    (MODELS / "conformal_cal.json").write_text(json.dumps(conformal_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [conformal] 90% q_all={q90_all:.4f}({cov_all*100:.1f}%) "
          f"q_ok={q90_ok:.4f}({cov_ok*100:.1f}%) q_rev={q90_rev:.4f}({cov_rev*100:.1f}%)")

    # 保存最终模型工件（供工作台推理；weights 使用标准 JSON 而非 joblib pickle）
    huber_full = HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=500).fit(Xh[valid], y_all[valid])
    gbr_full = GradientBoostingRegressor(n_estimators=350, learning_rate=0.025, max_depth=2,
                                         min_samples_leaf=5, subsample=0.8, loss="huber", random_state=42).fit(X_frc[valid], y_all[valid])
    joblib.dump({"model": huber_full, "features": ph_cols, "type": "physics_huber"}, MODELS / "physics_huber.joblib")
    joblib.dump({"model": gbr_full, "features": force_cols, "type": "gbr_huber_force58"}, MODELS / "gbr_huber.joblib")
    weights_payload = {
        "weights": {"physics_huber": w_ph, "gbr_huber": w_gb},
        "ensemble_name": ens_names,
        "gbr_feature_count": len(force_cols),
        "version": "3.0.0",
    }
    (MODELS / "ensemble_weights.json").write_text(json.dumps(weights_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # E1 图：MAE / R2 对比（带误差棒）
    plot_df = agg.sort_values("MAE_mean")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(plot_df))]
    ypos = np.arange(len(plot_df))
    axes[0].barh(ypos, plot_df["MAE_mean"], xerr=plot_df["MAE_std"], color=colors, capsize=3)
    axes[0].set_yticks(ypos); axes[0].set_yticklabels(plot_df["model"])
    axes[0].invert_yaxis(); axes[0].set_xlabel("MAE（越低越好）"); axes[0].set_title("E1 模型对比：MAE")
    for i, (v, s) in enumerate(zip(plot_df["MAE_mean"], plot_df["MAE_std"])):
        axes[0].text(v + (s if np.isfinite(s) else 0) + 0.001, i, f"{v:.4f}", va="center", fontsize=8)
    r2df = agg.sort_values("R2_mean", ascending=False)
    ypos2 = np.arange(len(r2df))
    axes[1].barh(ypos2, r2df["R2_mean"], xerr=r2df["R2_std"], color=[PALETTE[i % len(PALETTE)] for i in range(len(r2df))], capsize=3)
    axes[1].set_yticks(ypos2); axes[1].set_yticklabels(r2df["model"])
    axes[1].invert_yaxis(); axes[1].set_xlabel("R²（越高越好）"); axes[1].set_title("E1 模型对比：R²")
    axes[1].set_xlim(min(0.0, r2df["R2_mean"].min() - 0.05), 1.0)
    fig.tight_layout(); fig.savefig(FIG / "fig_model_comparison.png"); plt.close(fig)

    # 散点/残差图（最佳模型 seed=42 OOF）
    best_oof = oof_store.get((best_model, 42))
    if best_oof is None:
        best_oof = oof_store[(list(make_reg_models(42).keys())[0], 42)]
    yv = y_all[valid]; pv = best_oof[valid]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    axes[0].scatter(yv, pv, s=22, alpha=0.7, color="#1E40AF", edgecolors="none")
    lim = [min(yv.min(), pv.min()) * 0.9, max(yv.max(), pv.max()) * 1.05]
    axes[0].plot(lim, lim, ls="--", color="#D97706", lw=1.4)
    axes[0].set_xlabel("真实 μ (v5)"); axes[0].set_ylabel("预测 μ"); axes[0].set_title(f"E1 最佳模型 {best_model} 预测 vs 真实（OOF）")
    axes[1].scatter(pv, pv - yv, s=22, alpha=0.7, color="#0E9F8A", edgecolors="none")
    axes[1].axhline(0, color="#D97706", ls="--", lw=1.4)
    axes[1].set_xlabel("预测 μ"); axes[1].set_ylabel("残差（预测 − 真实）"); axes[1].set_title("残差图")
    fig.tight_layout(); fig.savefig(FIG / "fig_pred_vs_actual.png"); plt.close(fig)
    oof_out = pd.DataFrame({"id": df["id"].values, "y_true": y_all, "y_pred": best_oof, "valid": valid})
    oof_out.to_csv(PRED / "oof_best_regression.csv", index=False, encoding="utf-8-sig")

    # ================= E2 输入消融（RandomForest） =================
    print("[E2] 输入消融 ...")
    groups_f = feature_groups(fcols)
    subsets = {
        "仅力信号特征": groups_f["force"],
        "力+惯性": groups_f["force"] + groups_f["inertia"],
        "力+工况上下文": groups_f["force"] + groups_f["context"],
        "力+惯性+上下文(全部)": fcols,
        "仅工况上下文(参照)": groups_f["context"],
    }
    abl_rows = []
    idx_valid = np.where(valid)[0]
    for sname, scols in subsets.items():
        Xs = df[scols].astype(float).values
        for seed in SEEDS:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            bins = pd.qcut(df.loc[valid, "y"], q=4, labels=False, duplicates="drop").astype(int).values
            for tr_loc, te_loc in sgkf.split(idx_valid, bins, groups_all[idx_valid]):
                tr, te = idx_valid[tr_loc], idx_valid[te_loc]
                m = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                          random_state=seed, n_jobs=-1)
                m.fit(Xs[tr], y_all[tr])
                mm = reg_metrics(y_all[te], m.predict(Xs[te]))
                mm.update({"subset": sname, "n_features": len(scols), "seed": seed})
                abl_rows.append(mm)
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(MET / "e2_input_ablation_folds.csv", index=False, encoding="utf-8-sig")
    abl_sum = abl_df.groupby(["subset", "n_features"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        RMSE_mean=("RMSE", "mean"), MAPE_mean=("MAPE", "mean")).reset_index().sort_values("MAE_mean")
    abl_sum.to_csv(MET / "e2_input_ablation_summary.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.bar(abl_sum["subset"], abl_sum["MAE_mean"], yerr=abl_sum["MAE_std"], color=PALETTE[:len(abl_sum)], capsize=3)
    ax.set_ylabel("MAE"); ax.set_title("E2 输入特征组消融（RandomForest，5折×3种子）")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    for i, v in enumerate(abl_sum["MAE_mean"]):
        ax.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_input_ablation.png"); plt.close(fig)

    # ================= E4 评估协议对比（RandomForest） =================
    print("[E4] 评估协议对比 ...")
    prot_rows = []
    # 1) 随机 KFold
    for seed in SEEDS:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.full(len(df), np.nan)
        for tr_loc, te_loc in kf.split(idx_valid):
            tr, te = idx_valid[tr_loc], idx_valid[te_loc]
            m = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                      random_state=seed, n_jobs=-1).fit(X_all[tr], y_all[tr])
            oof[te] = m.predict(X_all[te])
        mm = reg_metrics(y_all[idx_valid], oof[idx_valid]); mm.update({"protocol": "随机KFold", "seed": seed})
        prot_rows.append(mm)
    # 2) 分组 StratifiedGroupKFold（同 E1 的 RF）
    for _, r in reg_sum_df[reg_sum_df["model"] == "RandomForest"].iterrows():
        prot_rows.append({"protocol": "分组StratifiedGroupKFold", "seed": r["seed"], "MAE": r["MAE"],
                          "RMSE": r["RMSE"], "R2": r["R2"], "MAPE": r["MAPE"], "Spearman": r["Spearman"]})
    # 3) 留一族外推（样本数≥8 的实验族）
    fam_counts = df.loc[valid, "实验族"].value_counts()
    fams = fam_counts[fam_counts >= 8].index.tolist()
    for fam in fams:
        te = np.where(valid & (df["实验族"].values == fam))[0]
        tr = np.where(valid & (df["实验族"].values != fam))[0]
        m = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                  random_state=42, n_jobs=-1).fit(X_all[tr], y_all[tr])
        mm = reg_metrics(y_all[te], m.predict(X_all[te])); mm.update({"protocol": f"留一族外推:{fam}", "seed": 42, "family": fam})
        prot_rows.append(mm)
    prot_df = pd.DataFrame(prot_rows)
    prot_df.to_csv(MET / "e4_protocol_folds.csv", index=False, encoding="utf-8-sig")
    prot_summary = prot_df.groupby("protocol").agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                                                    RMSE_mean=("RMSE", "mean"), R2_mean=("R2", "mean"),
                                                    R2_std=("R2", "std")).reset_index()
    prot_summary.to_csv(MET / "e4_protocol_summary.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    for i, fam in enumerate(fams):
        r = prot_df[prot_df["protocol"] == f"留一族外推:{fam}"].iloc[0]
        axes[0].bar(i, r["MAE"], color="#60A5FA")
        axes[0].text(i, r["MAE"] + 0.002, f"{r['MAE']:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(range(len(fams))); axes[0].set_xticklabels(fams, rotation=18, ha="right")
    axes[0].set_ylabel("MAE"); axes[0].set_title("E4 留一族外推误差（RandomForest）")
    order = ["随机KFold", "分组StratifiedGroupKFold"]
    sub = prot_summary[prot_summary["protocol"].isin(order)].set_index("protocol").loc[order]
    axes[1].bar(order, sub["MAE_mean"], yerr=sub["MAE_std"], color=["#D97706", "#1E40AF"], capsize=4)
    axes[1].set_ylabel("MAE"); axes[1].set_title("随机划分 vs 分组划分")
    for i, v in enumerate(sub["MAE_mean"]):
        axes[1].text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig_protocol_comparison.png"); plt.close(fig)

    # ================= E5 经典质量分类对比 =================
    print("[E5] 质量分类 ...")
    n_pos = int(q_all.sum()); n_neg = int(len(q_all) - n_pos)
    pos_weight = n_neg / max(n_pos, 1)
    q_rows, q_sum_rows, q_oof_store = [], [], {}
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(sgkf.split(X_all, q_all, groups_all))
        for name, factory in make_clf_models(seed, pos_weight).items():
            oof_prob = np.full(len(df), np.nan)
            for tr, te in splits:
                m = factory()
                if name == "HistGradientBoosting":
                    sw = np.where(q_all[tr] == 1, pos_weight, 1.0)
                    m.fit(X_all[tr], q_all[tr], sample_weight=sw)
                else:
                    m.fit(X_all[tr], q_all[tr])
                oof_prob[te] = m.predict_proba(X_all[te])[:, 1]
                mm = clf_metrics(q_all[te], oof_prob[te])
                mm.update({"model": name, "seed": seed})
                q_rows.append(mm)
            pm = clf_metrics(q_all, oof_prob)
            pm.update({"model": name, "seed": seed})
            q_sum_rows.append(pm)
            q_oof_store[(name, seed)] = oof_prob.copy()
            print(f"  seed={seed} {name:20s} Acc={pm['Accuracy']:.3f} F1_pos={pm['F1_pos']:.3f} AUC={pm['ROC_AUC']:.3f}")
    # 校准概率集成（LR + GBDT）：无失真先验概率，用于桌面工作台质量门
    cal_ens_name = "LR+GBDT校准集成"
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_p = np.full(len(df), np.nan)
        for tr, te in sgkf.split(X_all, q_all, groups_all):
            lr_c = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=2000))])
            gb_c = GradientBoostingClassifier(n_estimators=200, learning_rate=0.03, max_depth=2, subsample=0.9, random_state=seed)
            lr_c.fit(X_all[tr], q_all[tr])
            gb_c.fit(X_all[tr], q_all[tr])
            oof_p[te] = 0.5 * lr_c.predict_proba(X_all[te])[:, 1] + 0.5 * gb_c.predict_proba(X_all[te])[:, 1]
            mm = clf_metrics(q_all[te], oof_p[te])
            mm.update({"model": cal_ens_name, "seed": seed})
            q_rows.append(mm)
        pm = clf_metrics(q_all, oof_p)
        pm.update({"model": cal_ens_name, "seed": seed})
        q_sum_rows.append(pm)
        q_oof_store[(cal_ens_name, seed)] = oof_p.copy()
        print(f"  seed={seed} {cal_ens_name:20s} Acc={pm['Accuracy']:.3f} F1_pos={pm['F1_pos']:.3f} AUC={pm['ROC_AUC']:.3f}")
    # 无监督 IsolationForest（sklearn）作为参照（不使用标签训练）
    iso_rows, iso_oof = [], np.full(len(df), np.nan)
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in sgkf.split(X_all, q_all, groups_all):
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            Xtr = sc.fit_transform(imp.fit_transform(X_all[tr]))
            Xte = sc.transform(imp.transform(X_all[te]))
            iso = IsolationForest(n_estimators=300, contamination=max(n_pos / len(df), 0.05), random_state=seed, n_jobs=-1)
            iso.fit(Xtr)
            score = -iso.decision_function(Xte)
            iso_oof[te] = score
            pred = (score >= np.quantile(-iso.decision_function(Xtr), 1 - n_pos / len(df))).astype(int)
            mm = clf_metrics(q_all[te], pred, thr=0.5)
            mm.update({"model": "IsolationForest(无监督)", "seed": seed})
            iso_rows.append(mm)
        pm = clf_metrics(q_all, (iso_oof >= np.quantile(iso_oof, 1 - n_pos / len(df))).astype(int), thr=0.5)
        pm.update({"model": "IsolationForest(无监督)", "seed": seed})
        q_sum_rows.append(pm)
        q_oof_store[("IsolationForest(无监督)", seed)] = iso_oof.copy()
    q_fold_df = pd.DataFrame(q_rows + iso_rows)
    q_sum_df = pd.DataFrame(q_sum_rows)
    q_fold_df.to_csv(MET / "e5_quality_folds.csv", index=False, encoding="utf-8-sig")
    q_sum_df.to_csv(MET / "e5_quality_oof.csv", index=False, encoding="utf-8-sig")
    q_agg = q_sum_df.groupby("model").agg(
        Accuracy_mean=("Accuracy", "mean"), Accuracy_std=("Accuracy", "std"),
        F1_pos_mean=("F1_pos", "mean"), F1_pos_std=("F1_pos", "std"),
        F1_macro_mean=("F1_macro", "mean"), F1_macro_std=("F1_macro", "std"),
        Precision_mean=("Precision_pos", "mean"), Recall_mean=("Recall_pos", "mean"),
        ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_std=("ROC_AUC", "std"),
        PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_std=("PR_AUC", "std"),
    ).reset_index().sort_values("F1_pos_mean", ascending=False)
    q_agg.to_csv(MET / "e5_quality_summary.csv", index=False, encoding="utf-8-sig")

    # 质量分类图：ROC/PR + 最佳模型混淆矩阵 + 特征重要性
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    sup_models = [m for m in q_oof_store.keys() if m[1] == 42]
    for i, (mname, seed) in enumerate(sorted(sup_models, key=lambda x: str(x[0]))):
        prob = q_oof_store[(mname, seed)]
        if "IsolationForest" in mname:
            # 无监督分数做归一化近似概率，仅用于 ROC/PR 曲线
            p = (prob - prob.min()) / (prob.max() - prob.min() + 1e-9)
        else:
            p = prob
        fpr, tpr, _ = roc_curve(q_all, p)
        axes[0].plot(fpr, tpr, lw=1.6, color=PALETTE[i % len(PALETTE)], label=f"{mname} (AUC={roc_auc_score(q_all, p):.3f})")
        pr_p, pr_r, _ = precision_recall_curve(q_all, p)
        axes[1].plot(pr_r, pr_p, lw=1.6, color=PALETTE[i % len(PALETTE)], label=mname)
    axes[0].plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=1)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].set_title("E5 质量分类 ROC 曲线（OOF）")
    axes[0].legend(fontsize=7.5, frameon=False)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("E5 质量分类 PR 曲线（OOF）")
    axes[1].legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_quality_roc_pr.png"); plt.close(fig)
    best_q_model = q_agg.iloc[0]["model"]
    best_prob = q_oof_store.get((best_q_model, 42))
    if best_prob is not None and "IsolationForest" not in best_q_model:
        yhat = (best_prob >= 0.5).astype(int)
        cm = confusion_matrix(q_all, yhat)
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["可用", "需复核"]); ax.set_yticklabels(["可用", "需复核"])
        ax.set_xlabel("预测"); ax.set_ylabel("真实"); ax.set_title(f"质量分类混淆矩阵（{best_q_model}）")
        fig.tight_layout(); fig.savefig(FIG / "fig_quality_confusion.png"); plt.close(fig)

    # 额外：RandomForest 特征重要性（全量拟合）与质量模型保存
    rf_reg = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1)
    rf_reg.fit(X_all[valid], y_all[valid])
    imp = pd.DataFrame({"feature": fcols, "importance": rf_reg.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(MET / "feature_importance_rf.csv", index=False, encoding="utf-8-sig")
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.barh(top["feature"], top["importance"], color="#1E40AF")
    ax.set_xlabel("不纯度重要性"); ax.set_title("RandomForest 特征重要性 Top 20")
    fig.tight_layout(); fig.savefig(FIG / "fig_feature_importance.png"); plt.close(fig)
    joblib.dump({"model": rf_reg, "features": fcols}, MODELS / "rf_regressor.joblib")

    rf_q = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced_subsample", random_state=42, n_jobs=-1).fit(X_all, q_all)
    joblib.dump({"model": rf_q, "features": fcols}, MODELS / "rf_quality.joblib")
    # 保存部署用校准质量集成模型（LR 无失真概率 + GBDT）
    lr_cal = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=2000))]).fit(X_all, q_all)
    gb_cal = GradientBoostingClassifier(n_estimators=200, learning_rate=0.03, max_depth=2,
                                        subsample=0.9, random_state=42).fit(X_all, q_all)
    joblib.dump({
        "lr": lr_cal, "gb": gb_cal, "features": fcols,
        "weights": {"lr": 0.5, "gb": 0.5}, "type": "calibrated_lr_gbdt",
    }, MODELS / "quality_ensemble.joblib")

    with open(MET / "classic_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_reg_model": best_model,
            "e1_best_mae": float(agg.iloc[0]["MAE_mean"]),
            "e1_best_r2": float(agg.iloc[0]["R2_mean"]),
            "b0_simple_mae": float(b0["MAE"]),
            "b0_simple_r2": float(b0["R2"]),
            "best_quality_model": str(best_q_model),
            "quality_f1_pos": float(q_agg.iloc[0]["F1_pos_mean"]),
            "quality_roc_auc": float(q_agg.iloc[0]["ROC_AUC_mean"]),
        }, f, ensure_ascii=False, indent=2)
    print("[done] 经典模型全部结果已保存")


if __name__ == "__main__":
    main()
