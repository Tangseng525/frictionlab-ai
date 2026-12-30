# -*- coding: utf-8 -*-
"""重新生成出版级报告/PPT 图表（统一字体、配色、间距，避免重叠与裁切）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
FIG = OUT / "figures"
DATA = ROOT / "data"

PRIMARY = "#1E40AF"
SECONDARY = "#3B82F6"
ACCENT = "#D97706"
GREEN = "#0E9F8A"
VIOLET = "#7A5AD6"
RED = "#DC2626"
SLATE = "#64748B"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.dpi": 200,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 1.0,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "axes.labelcolor": "#1E293B",
    "text.color": "#0F172A",
})


def style_ax(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)
    print("[fig]", name)


def fig_all_models():
    e1 = pd.read_csv(MET / "e1_all_models.csv").sort_values("MAE_mean")
    e1 = e1.reset_index(drop=True)
    # 短名称
    ren = {
        "物理基线(B0-simple 全段均值)": "物理基线 B0-simple",
        "集成(Physics-Huber 0.4 + GBR-力58 0.6)": "集成 (PH 0.4 + GBR-力58 0.6)",
        "集成(Physics-Huber 0.6 + GBR-Huber 0.4)": "集成 (PH 0.6 + GBH 0.4)",
        "GBR-Huber(力58维)": "GBR-Huber (力58维)",
        "Physics-Huber": "Physics-Huber",
        "GBR-Huber": "GBR-Huber",
        "HistGradientBoosting": "HistGradientBoosting",
        "RandomForest": "RandomForest",
        "ExtraTrees": "ExtraTrees",
        "PGAP-Net": "PGAP-Net v3 (本文)",
    }
    names = [ren.get(x, x) for x in e1["model"]]
    vals = e1["MAE_mean"].values
    errs = e1["MAE_std"].fillna(0).values
    colors = [ACCENT if f == "深度时序" else PRIMARY for f in e1["family"]]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    y = np.arange(len(e1))
    ax.barh(y, vals, height=0.68, color=colors, xerr=errs, capsize=2.6,
            error_kw=dict(ecolor="#334155", lw=1.1), zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    xmax = float(np.max(vals + errs))
    ax.set_xlim(0, xmax * 1.20)
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + xmax * 0.015, i, f"{v:.4f}", va="center", ha="left", fontsize=9.2, color="#1E293B")
    ax.set_xlabel("MAE（越低越好）")
    ax.set_title("E1 主任务模型对比（5 折分组交叉验证）", pad=12)
    style_ax(ax, "x")
    ax.legend(handles=[Patch(facecolor=PRIMARY, label="经典 / 物理 / 集成"),
                       Patch(facecolor=ACCENT, label="深度时序")],
              loc="upper right", frameon=False)
    save(fig, "fig_all_models_comparison.png")


def fig_pred_actual():
    oof = pd.read_csv(PRED / "oof_best_regression.csv")
    d = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    d["y_pred"] = oof["y_pred"].values
    d = d[d["y_pred"].notna()].copy()
    yt = d["摩擦系数mu"].astype(float).values
    yp = d["y_pred"].astype(float).values
    mae = np.mean(np.abs(yt - yp)); r2 = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
    q = d["quality_label"].astype(int).values
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    ax = axes[0]
    for qv, col, lab in [(0, PRIMARY, "可用"), (1, RED, "需复核")]:
        ax.scatter(yt[q == qv], yp[q == qv], s=24, alpha=0.72, color=col, edgecolors="none", label=lab)
    lim = [0, max(yt.max(), yp.max()) * 1.06]
    ax.plot(lim, lim, ls="--", color=ACCENT, lw=1.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("真实 μ（v5 标签）"); ax.set_ylabel("预测 μ")
    ax.set_title("集成模型 OOF 预测 vs 真实值")
    ax.text(0.04, 0.95, f"n = {len(d)}\nMAE = {mae:.4f}\n$R^2$ = {r2:.3f}", transform=ax.transAxes, va="top",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1"))
    ax.legend(loc="lower right", frameon=False)
    style_ax(ax, "both")
    ax = axes[1]
    res = yp - yt
    ax.scatter(yp, res, s=24, alpha=0.72, color=GREEN, edgecolors="none")
    ax.axhline(0, ls="--", color=ACCENT, lw=1.5)
    ax.set_xlabel("预测 μ"); ax.set_ylabel("残差（预测 − 真实）")
    ax.set_title("残差分布")
    style_ax(ax, "both")
    save(fig, "fig_pred_vs_actual.png")


def fig_input_ablation():
    e2 = pd.read_csv(MET / "e2_input_ablation_summary.csv").sort_values("MAE_mean")
    fig, ax = plt.subplots(figsize=(8.4, 3.8), constrained_layout=True)
    y = np.arange(len(e2))
    colors = [VIOLET if "参照" in s else PRIMARY for s in e2["subset"]]
    ax.barh(y, e2["MAE_mean"], height=0.62, color=colors, xerr=e2["MAE_std"], capsize=3,
            error_kw=dict(ecolor="#334155", lw=1.1), zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(e2["subset"])
    ax.invert_yaxis()
    xmax = float((e2["MAE_mean"] + e2["MAE_std"]).max())
    ax.set_xlim(0, xmax * 1.30)
    for i, (_, r) in enumerate(e2.iterrows()):
        ax.text(r["MAE_mean"] + r["MAE_std"] + xmax * 0.015, i, f"{r['MAE_mean']:.4f}  ($R^2$={r['R2_mean']:.3f})",
                va="center", fontsize=9.2)
    ax.set_xlabel("MAE（越低越好）")
    ax.set_title("E2 输入特征组消融（RandomForest，5 折 × 3 种子）")
    style_ax(ax, "x")
    save(fig, "fig_input_ablation.png")


def fig_protocol():
    e4 = pd.read_csv(MET / "e4_protocol_summary.csv")
    lofo = e4[e4["protocol"].str.startswith("留一族")].copy()
    lofo["family"] = lofo["protocol"].str.replace("留一族外推:", "", regex=False)
    lofo = lofo.sort_values("MAE_mean")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True, gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    y = np.arange(len(lofo))
    ax.barh(y, lofo["MAE_mean"], height=0.62, color=SECONDARY, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(lofo["family"])
    ax.invert_yaxis()
    ax.set_xlim(0, lofo["MAE_mean"].max() * 1.22)
    for i, v in enumerate(lofo["MAE_mean"]):
        ax.text(v + lofo["MAE_mean"].max() * 0.015, i, f"{v:.3f}", va="center", fontsize=9.2)
    ax.set_xlabel("MAE"); ax.set_title("留一族外推（RandomForest）")
    style_ax(ax, "x")
    ax = axes[1]
    order = ["随机KFold", "分组StratifiedGroupKFold"]
    sub = e4[e4["protocol"].isin(order)].set_index("protocol").loc[order]
    x = np.arange(2)
    ax.bar(x, sub["MAE_mean"], width=0.52, yerr=sub["MAE_std"], capsize=4,
           color=[ACCENT, PRIMARY], error_kw=dict(ecolor="#334155", lw=1.1), zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(["随机 KFold", "分组 GroupKFold"])
    ax.set_ylim(0, sub["MAE_mean"].max() * 1.25)
    for i, v in enumerate(sub["MAE_mean"]):
        ax.text(i, v + sub["MAE_std"].iloc[i] + 0.0008, f"{v:.4f}", ha="center", fontsize=9.6)
    ax.set_ylabel("MAE"); ax.set_title("随机划分 vs 分组划分")
    style_ax(ax, "y")
    save(fig, "fig_protocol_comparison.png")


def fig_attention_examples():
    z = np.load(PRED / "attention_pgap.npz", allow_pickle=True)
    attn = z["attn"].astype(float); steady = z["steady_mask"].astype(bool); ids = z["ids"].astype(str)
    w = np.load(DATA / "windows.npz", allow_pickle=True)
    wids = w["ids"].astype(str); force_all = w["force"].astype(float)
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    iou = pd.read_csv(MET / "e6_attention_iou.csv", dtype={"id": str}).set_index("id")
    dur_map = ds.set_index("id")["duration_s"].astype(float)
    iou = iou[dur_map.reindex(iou.index).values < 120]
    iou = iou.sort_values("iou", ascending=False)
    pick = [iou.index[0], iou.index[len(iou) // 3], iou.index[2 * len(iou) // 3], iou.index[-4]]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.0))
    fig.subplots_adjust(left=0.075, right=0.925, top=0.92, bottom=0.17, hspace=0.42, wspace=0.28)
    for k, (ax, cid) in enumerate(zip(axes.ravel(), pick)):
        di = int(np.where(ds["id"].values == cid)[0][0])
        wi = int(np.where(wids == cid)[0][0])
        force = force_all[wi]; dur = float(ds["duration_s"].iloc[di]); mu = float(ds["摩擦系数mu"].iloc[di])
        iou_v = float(iou.loc[cid, "iou"])
        tx = np.linspace(0, dur, len(force))
        ax2 = ax.twinx()
        sm = steady[wi]
        if sm.sum() > 0:
            ax2.fill_between(tx, 0, 1.1, where=sm, color=ACCENT, alpha=0.16, step="mid")
        ax2.fill_between(tx, 0, attn[wi] / (attn[wi].max() + 1e-9), color=GREEN, alpha=0.28)
        ax2.plot(tx, attn[wi] / (attn[wi].max() + 1e-9), color=GREEN, lw=1.5)
        ax2.set_ylim(0, 1.18)
        ax.plot(tx, force, color=PRIMARY, lw=1.7)
        ax.set_title(f"样本 {cid} ｜ μ={mu:.3f} ｜ IoU={iou_v:.2f}", fontsize=11.5)
        if k >= 2:
            ax.set_xlabel("时间 (s)", fontsize=10)
        if k % 2 == 0:
            ax.set_ylabel("物理归一化力 f=(F−b)/N", color=PRIMARY, fontsize=10)
            ax2.set_ylabel("归一化注意力 α", color=GREEN, fontsize=10)
        else:
            ax2.set_ylabel("")
        ax.tick_params(labelsize=9); ax2.tick_params(labelsize=9)
        ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color("#94A3B8")
        ax.grid(axis="y", color="#E2E8F0", lw=0.7, alpha=0.8)
        ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=PRIMARY, lw=1.8, label="物理归一化力 f=(F−b)/N"),
               plt.Line2D([], [], color=GREEN, lw=1.8, label="PGAP-Net 注意力 α"),
               Patch(facecolor=ACCENT, alpha=0.25, label="v5 稳态区间")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.005))
    save(fig, "fig_attention_examples.png")


def fig_quality():
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feats = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    fcols = [c for c in feats.columns if c != "id"]
    X = feats[fcols].astype(float).values
    q = ds["quality_label"].astype(int).values
    groups = (ds["实验族"].astype(str) + "|" + ds["文件名工况码"].astype(str)).values
    e5 = pd.read_csv(MET / "e5_quality_summary.csv").set_index("model")

    from models_classic import make_clf_models
    from sklearn.model_selection import StratifiedGroupKFold
    n_pos = int(q.sum()); n_neg = len(q) - n_pos
    seeds = [42, 2025, 2026]
    base_names = ["LogisticRegression", "GradientBoosting", "RandomForest", "ExtraTrees", "HistGradientBoosting"]
    probs = {nm: [] for nm in base_names}
    for seed in seeds:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, q, groups))
        models = make_clf_models(seed, n_neg / max(n_pos, 1))
        for nm in base_names:
            if nm not in models:
                continue
            oof = np.full(len(q), np.nan)
            for tr, te in splits:
                m = models[nm]()
                if nm == "HistGradientBoosting":
                    sw = np.where(q[tr] == 1, n_neg / max(n_pos, 1), 1.0)
                    m.fit(X[tr], q[tr], sample_weight=sw)
                else:
                    m.fit(X[tr], q[tr])
                oof[te] = m.predict_proba(X[te])[:, 1]
            probs[nm].append(oof)
    oof_avg = {nm: np.mean(v, axis=0) for nm, v in probs.items() if v}
    if "LogisticRegression" in oof_avg and "GradientBoosting" in oof_avg:
        oof_avg["LR+GBDT校准集成"] = 0.5 * oof_avg["LogisticRegression"] + 0.5 * oof_avg["GradientBoosting"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)
    palette = {
        "LR+GBDT校准集成": "#D97706",
        "GradientBoosting": "#1E40AF",
        "RandomForest": "#3B82F6",
        "LogisticRegression": "#0E9F8A",
        "ExtraTrees": "#7A5AD6",
        "HistGradientBoosting": "#64748B",
    }
    order = [m for m in ["LR+GBDT校准集成", "GradientBoosting", "RandomForest",
                         "LogisticRegression", "ExtraTrees", "HistGradientBoosting"] if m in oof_avg]
    for name in order:
        pv = oof_avg[name]
        auc_txt = f"{float(e5.loc[name, 'ROC_AUC_mean']):.3f}" if name in e5.index else f"{roc_auc_score(q, pv):.3f}"
        lw = 2.4 if name == "LR+GBDT校准集成" else 1.65
        col = palette.get(name, SLATE)
        fpr, tpr, _ = roc_curve(q, pv)
        axes[0].plot(fpr, tpr, lw=lw, color=col, label=f"{name} (AUC={auc_txt})")
        pr_p, pr_r, _ = precision_recall_curve(q, pv)
        axes[1].plot(pr_r, pr_p, lw=lw, color=col, label=name)
    axes[0].plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=1.1)
    axes[0].set_xlabel("假正率 FPR"); axes[0].set_ylabel("真正率 TPR")
    axes[0].set_title("E5 质量分类 ROC 曲线（3 种子平均 AUC）")
    axes[0].legend(loc="lower right", fontsize=8.3, frameon=False)
    axes[1].set_xlabel("召回率 Recall"); axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("E5 质量分类 PR 曲线（3 种子平均 OOF）")
    axes[1].legend(loc="upper right", fontsize=8.3, frameon=False)
    for ax in axes:
        style_ax(ax, "both")
    save(fig, "fig_quality_roc_pr.png")

    best_name = "LR+GBDT校准集成" if "LR+GBDT校准集成" in oof_avg else order[0]
    oof_cm = oof_avg[best_name]
    cm = confusion_matrix(q, (oof_cm >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / max(cm[i].sum(), 1) * 100
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#0F172A")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测可用", "预测需复核"]); ax.set_yticklabels(["真实可用", "真实需复核"])
    ax.set_title(f"{best_name} 混淆矩阵（OOF）")
    ax.grid(False)
    save(fig, "fig_quality_confusion.png")


def fig_error_physics():
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feats = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    df = ds.merge(feats, on="id", how="inner", suffixes=("", "_f"))
    oof = pd.read_csv(PRED / "oof_best_regression.csv")
    df["y_pred"] = oof["y_pred"].values
    df = df[df["y_pred"].notna()].copy()
    df["ae"] = (df["y_pred"] - df["摩擦系数mu"]).abs()
    # error analysis
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True)
    ax = axes[0]
    bp = [df.loc[df["quality_label"] == 0, "ae"].values, df.loc[df["quality_label"] == 1, "ae"].values]
    b = ax.boxplot(bp, tick_labels=["可用 (162)", "需复核 (65)"], patch_artist=True, widths=0.5,
                   boxprops=dict(facecolor="#DBEAFE", edgecolor=PRIMARY),
                   medianprops=dict(color=ACCENT, lw=1.8),
                   whiskerprops=dict(color="#475569"), capprops=dict(color="#475569"),
                   flierprops=dict(marker="o", markersize=3.5, markerfacecolor="white", markeredgecolor="#64748B"))
    ax.set_ylabel("绝对误差 |预测 − 真实|"); ax.set_title("按质量标签的误差分布")
    style_ax(ax, "y")
    ax = axes[1]
    for qv, col, lab in [(0, PRIMARY, "可用"), (1, RED, "需复核")]:
        s = df[df["quality_label"] == qv]
        ax.scatter(s["摩擦系数mu"], s["y_pred"], s=20, alpha=0.72, color=col, edgecolors="none", label=lab)
    lim = [0, max(df["摩擦系数mu"].max(), df["y_pred"].max()) * 1.05]
    ax.plot(lim, lim, ls="--", color=ACCENT, lw=1.4)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("真实 μ"); ax.set_ylabel("预测 μ"); ax.set_title("最佳集成模型 OOF 预测")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax, "both")
    ax = axes[2]
    by_fam = df.groupby("实验族")["ae"].mean().sort_values()
    ax.barh(by_fam.index, by_fam.values, height=0.62, color=SECONDARY, zorder=3)
    ax.set_xlabel("MAE"); ax.set_title("按实验族的 MAE")
    for i, v in enumerate(by_fam.values):
        ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=8.8)
    ax.set_xlim(0, by_fam.max() * 1.22)
    style_ax(ax, "x")
    save(fig, "fig_error_analysis.png")

    # physics dependence
    from scipy.stats import spearmanr
    valid = df["摩擦系数mu"].notna()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), constrained_layout=True)
    ax = axes[0]
    for qv, col, lab in [(0, PRIMARY, "可用"), (1, RED, "需复核")]:
        s = df[valid & (df["quality_label"].values == qv)]
        ax.scatter(s["f_act_q25"], s["摩擦系数mu"], s=20, alpha=0.72, color=col, edgecolors="none", label=lab)
    rho = spearmanr(df.loc[valid, "f_act_q25"], df.loc[valid, "摩擦系数mu"]).correlation
    z = np.polyfit(df.loc[valid, "f_act_q25"], df.loc[valid, "摩擦系数mu"], 1)
    xs = np.linspace(df.loc[valid, "f_act_q25"].min(), df.loc[valid, "f_act_q25"].max(), 60)
    ax.plot(xs, np.polyval(z, xs), color=ACCENT, lw=1.8)
    ax.set_xlabel("活跃段 25% 分位力 $f_{act,q25}$"); ax.set_ylabel("v5 标签 μ")
    ax.set_title(f"核心物理特征与 μ（Spearman ρ={rho:.3f}）")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax, "both")
    ax = axes[1]
    ax.scatter(df["temp_mean"], df["摩擦系数mu"], s=20, alpha=0.7, color=GREEN, edgecolors="none")
    rho_t = spearmanr(df["temp_mean"], df["摩擦系数mu"], nan_policy="omit").correlation
    ax.set_xlabel("平均温度 (°C)"); ax.set_ylabel("μ")
    ax.set_title(f"温度与 μ（Spearman ρ={rho_t:.3f}）")
    style_ax(ax, "both")
    ax = axes[2]
    imp = pd.read_csv(MET / "feature_importance_rf.csv").head(10).iloc[::-1]
    ax.barh(imp["feature"], imp["importance"], height=0.62, color=VIOLET, zorder=3)
    ax.set_title("RandomForest 特征重要性 Top 10")
    ax.tick_params(axis="y", labelsize=9)
    style_ax(ax, "x")
    save(fig, "fig_physics_dependence.png")


def fig_architecture():
    sm = json.loads((MET / "results_summary.json").read_text(encoding="utf-8")) if (MET / "results_summary.json").exists() else {}
    cf_p = OUT / "models" / "conformal_cal.json"
    cf = json.loads(cf_p.read_text(encoding="utf-8")) if cf_p.exists() else {}
    best_mae = float(sm.get("e1_best_mae", 0.0284))
    best_r2 = float(sm.get("e1_best_r2", 0.6341))
    cov90 = float((cf.get("all") or {}).get("coverage", 0.907)) * 100.0
    eq = {int(x["quality_label"]): x for x in (sm.get("error_by_quality") or [])}
    r2_ok = float(eq.get(0, {}).get("R2", 0.703))
    dm = {x["model"]: x for x in (sm.get("deep_models") or [])}
    pg_mae = float(dm.get("PGAP-Net", {}).get("MAE_mean", 0.0309))
    pg_r2 = float(dm.get("PGAP-Net", {}).get("R2_mean", 0.489))
    iou_m = float((sm.get("attention") or {}).get("iou_mean", 0.273))
    q_top = sm.get("e5_quality_top") or []
    q_auc = max((float(x.get("ROC_AUC_mean", 0.0)) for x in q_top), default=0.774)

    fig, ax = plt.subplots(figsize=(13.6, 5.4))
    ax.set_xlim(0, 13.6); ax.set_ylim(0, 5.4); ax.axis("off")

    def card(x, y, w, h, title, lines, fc="#EFF6FF", ec=PRIMARY, tsize=11.5, bsize=9.4, title_color="#1E3A8A"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    linewidth=1.5, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.68, "\n".join(lines), ha="center", va="top", fontsize=bsize,
                color="#334155", linespacing=1.62)

    def arr(x1, y1, x2, y2, c="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, shrinkA=2, shrinkB=2), zorder=1)

    w, gap = 2.42, 0.28
    xs = [0.2 + i * (w + gap) for i in range(5)]
    y0, h = 0.35, 4.65
    card(xs[0], y0, w, h, "① 原始数据", ["408 个 CSV", "力传感器", "三轴加速度", "三轴角速度", "温度 / 时间", "10 个实验族"], fc="#F8FAFC", ec="#64748B")
    card(xs[1], y0, w, h, "② 数据工程", ["SHA256 去重", "→ 229 条独立波形", "μ 有效 227 条", "v5 核心统一标签", "质量标签 162 / 67", "三版本标签审计"], fc="#EFF6FF", ec=PRIMARY)
    card(xs[2], y0, w, h, "③ 时序与特征", ["整记录重采样", "192 点 × 8 通道", "13 维上下文", "96 维特征（5 组）", "核心 f_act_q25", f"与 μ 的 ρ = {float(sm.get('spearman_act_q25_mu', 0.755)):.3f}"], fc="#EFF6FF", ec=PRIMARY)
    x4 = xs[3]
    card(x4, 2.85, w, 2.15, "④A 物理特征与集成", ["Physics-Huber（4 参数）", "GBR-Huber（力58维）", "集成 0.4·PH + 0.6·GBR58", f"MAE {best_mae:.4f} · R² {best_r2:.3f}", f"可用子集 R² = {r2_ok:.3f}"], fc="#EEF2FF", ec=PRIMARY, tsize=10.2, bsize=8.7)
    card(x4, y0, w, 2.15, "④B PGAP-Net v3", ["3 块膨胀残差（89.6k）", "温度缩放聚焦注意力", "端到端物理读数 + 校准", f"MAE {pg_mae:.4f} · R² {pg_r2:.3f}", f"稳态 IoU = {iou_m:.3f}"], fc="#FFF7ED", ec=ACCENT, tsize=10.2, bsize=8.7)
    card(xs[4], y0, w, h, "⑤ 评估与桌面端 v3.0", ["E1–E6 消融与误差分析", f"Mondrian 90% 覆盖 {cov90:.1f}%", f"LR+GBDT AUC {q_auc:.3f}", "60fps 17 帧 Cycles 视口", "ONNX 5 折离线推理", "极地蓝金液态玻璃 UI", "Win 安装包 / CI 可复现"], fc="#ECFDF5", ec=GREEN, tsize=11.0, bsize=8.8)
    for i in range(2):
        arr(xs[i] + w, 2.65, xs[i + 1], 2.65)
    arr(xs[2] + w, 3.55, xs[3], 3.55, PRIMARY)
    arr(xs[2] + w, 1.55, xs[3], 1.55, ACCENT)
    arr(xs[3] + w, 2.65, xs[4], 2.65)
    save(fig, "fig_architecture.png")


def fig_pgap():
    fig, ax = plt.subplots(figsize=(13.2, 4.5))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 4.5); ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1", lw=1.4, ec=ec, fc=fc, zorder=2))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color="#1E3A8A")
        ax.text(x + w / 2, y + h - 0.58, sub, ha="center", va="top", fontsize=9.2, color="#334155", linespacing=1.52)

    def arr(x1, y1, x2, y2, c="#475569", rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.7, shrinkA=2, shrinkB=2,
                                    connectionstyle=f"arc3,rad={rad}"), zorder=1)

    box(0.2, 1.65, 1.95, 1.8, "输入", "8 通道 × 192 点\n+ 13 维上下文\n(掩码/dt/时长/N/fs)", "#F8FAFC", "#64748B")
    box(2.65, 1.55, 2.55, 2.0, "共享 3 块编码器", "Stem Conv1D(8→32)\n+ 3 × Residual Dilated\nConv1D (64; d=1/2/4)\nGroupNorm + GELU", "#EFF6FF", PRIMARY)
    box(5.85, 2.55, 3.1, 1.6, "温度缩放注意力头", "Conv1D(64→1) / τ (τ∈[0.5,3])\n→ Softmax 聚焦权重 α_t\n弱监督：BCE + Dice + 熵正则", "#FFF7ED", ACCENT)
    box(5.85, 0.35, 3.1, 1.75, "校准质量多任务头", "z = Σ α_t h_t, 与上下文拼接\nMLP(77→64→1) → 质量 logit\n折内 Platt 概率校准", "#ECFDF5", GREEN)
    box(9.5, 2.55, 3.4, 1.6, "物理读数层（端到端监督）", "μ_PGAP = Σ_t α_t · ((F_t − b)/N)\n无自由回归参数 · 尺度严格一致\n联合 L_reg(Huber) 反向聚焦 α_t", "#F5F3FF", VIOLET)
    box(9.5, 0.35, 3.4, 1.75, "PGAP-Net v3 联合损失", "L = 20·L_reg + 0.8·L_BCE\n  + 0.5·L_Dice + 0.2·L_q\n  + 0.02·L_ent\n参数量 89,635 · ONNX 5 折推理", "#EEF2FF", PRIMARY)
    arr(2.15, 2.55, 2.65, 2.55); arr(5.2, 2.55, 5.85, 3.05, ACCENT); arr(5.2, 2.25, 5.85, 1.45, GREEN)
    arr(8.95, 3.3, 9.5, 3.3, VIOLET); arr(8.95, 1.25, 9.5, 1.25, PRIMARY)
    arr(7.4, 2.55, 7.4, 2.1, ACCENT)
    save(fig, "fig_pgap_architecture.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_all_models()
    fig_pred_actual()
    fig_input_ablation()
    fig_protocol()
    fig_attention_examples()
    fig_quality()
    fig_error_physics()
    fig_architecture()
    fig_pgap()
    print("[done] all publication figures")


if __name__ == "__main__":
    main()
