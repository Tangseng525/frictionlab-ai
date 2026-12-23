# -*- coding: utf-8 -*-
"""E6：可解释性与误差分析（注意力 IoU、误差结构、物理依赖关系）及结果汇总。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_classic import setup_matplotlib  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
MODEL_DIR = OUT / "models"
FIG = OUT / "figures"
AUDIT = OUT / "audit"


def r2_metric(yt, yp):
    return float(1.0 - np.sum((np.asarray(yt) - np.asarray(yp)) ** 2) / np.sum((np.asarray(yt) - np.mean(yt)) ** 2))


def main() -> None:
    plt = setup_matplotlib()
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feats = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    df = ds.merge(feats, on="id", how="inner", suffixes=("", "_f"))
    y = pd.to_numeric(df["摩擦系数mu"], errors="coerce").astype(float).values
    valid = np.isfinite(y)

    # ---------------- 1. 注意力与稳态区间一致性 ----------------
    attn_npz = np.load(PRED / "attention_pgap.npz", allow_pickle=True)
    attn = attn_npz["attn"].astype(float)
    steady = attn_npz["steady_mask"].astype(bool)
    iou_rows = []
    for i in range(len(df)):
        if not valid[i]:
            continue
        a = attn[i]
        sm = steady[i]
        if sm.sum() == 0 or a.sum() <= 0:
            continue
        pred_mask = a > a.mean()
        inter = np.logical_and(pred_mask, sm).sum()
        union = np.logical_or(pred_mask, sm).sum()
        iou = inter / max(union, 1)
        # 注意力的概率质量落在稳态窗内的比例
        mass_in = a[sm].sum() / a.sum()
        # 注意力加权中心 vs 稳态窗中心（归一化位置）
        pos = np.arange(len(a))
        c_att = float((a * pos).sum() / a.sum()) / len(a)
        c_st = float(pos[sm].mean()) / len(a)
        iou_rows.append({"id": df["id"].iloc[i], "iou": iou, "mass_in_steady": mass_in,
                         "center_att": c_att, "center_steady": c_st, "center_diff": abs(c_att - c_st)})
    iou_df = pd.DataFrame(iou_rows)
    iou_df.to_csv(MET / "e6_attention_iou.csv", index=False, encoding="utf-8-sig")
    iou_summary = {
        "n": int(len(iou_df)),
        "iou_mean": float(iou_df["iou"].mean()), "iou_std": float(iou_df["iou"].std()),
        "mass_in_steady_mean": float(iou_df["mass_in_steady"].mean()),
        "center_diff_mean": float(iou_df["center_diff"].mean()),
    }

    # 注意力示例图（4 个样本）
    cand_ids = iou_df.sort_values("iou", ascending=False)["id"].tolist()
    med_id = iou_df.loc[(iou_df["iou"] - iou_df["iou"].median()).abs().idxmin(), "id"]
    low_id = iou_df.sort_values("iou").iloc[2]["id"]
    sample_ids = []
    for cid in [cand_ids[0], med_id, low_id, cand_ids[min(10, len(cand_ids) - 1)]]:
        if cid not in sample_ids:
            sample_ids.append(cid)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.4))
    for ax, cid in zip(axes.ravel(), sample_ids[:4]):
        idx = int(np.where(df["id"].values == cid)[0][0])
        w = np.load(DATA / "windows.npz", allow_pickle=True)
        ids_w = w["ids"].astype(str)
        wi = int(np.where(ids_w == cid)[0][0])
        force = w["force"][wi]
        dur = float(df["duration_s"].iloc[idx])
        tx = np.linspace(0, dur, len(force))
        ax.plot(tx, force, color="#1E40AF", lw=1.4, label="f=(F−b)/N")
        sm = steady[idx]
        if sm.sum() > 0:
            ax.fill_between(tx, 0, force.max() if force.max() > 0 else 1, where=sm, color="#D97706", alpha=0.18,
                            label="v5 稳态区间")
        ax2 = ax.twinx()
        ax2.fill_between(tx, 0, attn[idx] / (attn[idx].max() + 1e-9), color="#0E9F8A", alpha=0.30)
        ax2.plot(tx, attn[idx] / (attn[idx].max() + 1e-9), color="#0E9F8A", lw=1.2, label="注意力 α_t")
        ax2.set_ylim(0, 1.25)
        ax2.set_ylabel("归一化注意力", color="#0E9F8A", fontsize=8)
        iou_v = iou_df.loc[iou_df["id"] == cid, "iou"]
        ax.set_title(f"样本 {cid}（μ={y[idx]:.3f}，IoU={float(iou_v.iloc[0]) if len(iou_v) else 0:.2f}）", fontsize=9)
        ax.set_xlabel("时间 (s)", fontsize=8); ax.set_ylabel("物理归一化力 / μ", fontsize=8)
        ax.tick_params(labelsize=7.5); ax2.tick_params(labelsize=7.5)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("PGAP-Net 注意力权重与 v5 稳态区间对照示例", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig_attention_examples.png")
    plt.close(fig)

    # ---------------- 2. 误差分析 ----------------
    oof = pd.read_csv(PRED / "oof_best_regression.csv", dtype={"id": str})
    dfp = df[["id", "实验族", "quality_label", "摩擦系数mu"]].merge(oof[["id", "y_pred"]], on="id", how="left")
    dfp = dfp[dfp["y_pred"].notna()].copy()
    dfp["ae"] = (dfp["y_pred"] - dfp["摩擦系数mu"]).abs()
    dfp["se"] = (dfp["y_pred"] - dfp["摩擦系数mu"]) ** 2
    by_q = dfp.groupby("quality_label").apply(
        lambda g: pd.Series({"n": len(g), "MAE": g["ae"].mean(), "RMSE": np.sqrt(g["se"].mean()),
                             "R2": r2_metric(g["摩擦系数mu"], g["y_pred"])}), include_groups=False).reset_index()
    by_q.to_csv(MET / "e6_error_by_quality.csv", index=False, encoding="utf-8-sig")
    by_fam = dfp.groupby("实验族").apply(
        lambda g: pd.Series({"n": len(g), "MAE": g["ae"].mean(), "RMSE": np.sqrt(g["se"].mean()),
                             "R2": r2_metric(g["摩擦系数mu"], g["y_pred"]) if len(g) > 2 else np.nan,
                             "bias": (g["y_pred"] - g["摩擦系数mu"]).mean()}), include_groups=False).reset_index()
    by_fam = by_fam.sort_values("MAE")
    by_fam.to_csv(MET / "e6_error_by_family.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))
    bp = [dfp.loc[dfp["quality_label"] == 0, "ae"], dfp.loc[dfp["quality_label"] == 1, "ae"]]
    axes[0].boxplot(bp, labels=["可用(0)", "需复核(1)"], patch_artist=True,
                    boxprops=dict(facecolor="#DBEAFE", color="#1E40AF"),
                    medianprops=dict(color="#D97706"))
    axes[0].set_ylabel("绝对误差 |预测−真实|"); axes[0].set_title("按质量标签的误差分布")
    for qv, col, lab in [(0, "#1E40AF", "可用"), (1, "#DC2626", "需复核")]:
        s = dfp[dfp["quality_label"] == qv]
        axes[1].scatter(s["摩擦系数mu"], s["y_pred"], s=20, alpha=0.75, color=col, label=lab, edgecolors="none")
    lim = [0, max(dfp["摩擦系数mu"].max(), dfp["y_pred"].max()) * 1.05]
    axes[1].plot(lim, lim, ls="--", color="#D97706", lw=1.3)
    axes[1].set_xlabel("真实 μ"); axes[1].set_ylabel("预测 μ"); axes[1].set_title("最佳集成模型 OOF 预测")
    axes[1].legend(frameon=False, fontsize=8)
    fam_s = by_fam.sort_values("MAE")
    axes[2].barh(fam_s["实验族"], fam_s["MAE"], color="#3B82F6")
    axes[2].set_xlabel("MAE"); axes[2].set_title("按实验族误差")
    axes[2].tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_error_analysis.png")
    plt.close(fig)

    # ---------------- 3. 物理特征依赖与可解释性 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))
    for qv, col, lab in [(0, "#1E40AF", "可用"), (1, "#DC2626", "需复核")]:
        s = df[valid & (df["quality_label"].values == qv)]
        axes[0].scatter(s["f_act_q25"], s["摩擦系数mu"], s=20, alpha=0.75, color=col, label=lab, edgecolors="none")
    s_all = df[valid]
    rho = spearmanr(s_all["f_act_q25"], s_all["摩擦系数mu"]).correlation
    z = np.polyfit(s_all["f_act_q25"], s_all["摩擦系数mu"], 1)
    xs = np.linspace(s_all["f_act_q25"].min(), s_all["f_act_q25"].max(), 50)
    axes[0].plot(xs, np.polyval(z, xs), color="#D97706", lw=1.6)
    axes[0].set_xlabel("活跃段 25% 分位力 f_act_q25"); axes[0].set_ylabel("v5 标签 μ")
    axes[0].set_title(f"核心物理特征与 μ（Spearman ρ={rho:.3f}）"); axes[0].legend(frameon=False, fontsize=8)
    # 温度 vs μ
    axes[1].scatter(df["temp_mean"], df["摩擦系数mu"], s=20, alpha=0.7, color="#0E9F8A", edgecolors="none")
    rho_t = spearmanr(df["temp_mean"], df["摩擦系数mu"], nan_policy="omit").correlation
    axes[1].set_xlabel("平均温度 (°C)"); axes[1].set_ylabel("μ")
    axes[1].set_title(f"温度与 μ（Spearman ρ={rho_t:.3f}）")
    # RF 特征重要性 top 12
    imp = pd.read_csv(MET / "feature_importance_rf.csv").head(12).iloc[::-1]
    axes[2].barh(imp["feature"], imp["importance"], color="#7A5AD6")
    axes[2].set_title("RandomForest 特征重要性 Top 12"); axes[2].tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_physics_dependence.png")
    plt.close(fig)

    # ---------------- 4. 全模型对比汇总（经典+深度） ----------------
    e1 = pd.read_csv(MET / "e1_regression_summary.csv")
    deep_sum = pd.read_csv(MET / "e1_deep_summary.csv") if (MET / "e1_deep_summary.csv").exists() else pd.DataFrame()
    rows = []
    for _, r in e1.iterrows():
        rows.append({"model": r["model"], "MAE_mean": r["MAE_mean"], "MAE_std": r["MAE_std"],
                     "R2_mean": r["R2_mean"], "R2_std": r["R2_std"], "family": "经典/物理/集成"})
    for _, r in deep_sum.iterrows():
        rows.append({"model": r["model"], "MAE_mean": r["MAE_mean"], "MAE_std": r["MAE_std"],
                     "R2_mean": r["R2_mean"], "R2_std": r["R2_std"], "family": "深度时序"})
    all_models = pd.DataFrame(rows).sort_values("MAE_mean")
    all_models.to_csv(MET / "e1_all_models.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    colors = ["#1E40AF" if f == "经典/物理/集成" else "#D97706" for f in all_models["family"]]
    ypos = np.arange(len(all_models))
    ax.barh(ypos, all_models["MAE_mean"], xerr=all_models["MAE_std"], color=colors, capsize=3)
    ax.set_yticks(ypos); ax.set_yticklabels(all_models["model"], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("MAE（越低越好）")
    ax.set_title("E1 全部模型对比（经典/物理/集成=蓝，深度时序=橙）")
    for i, v in enumerate(all_models["MAE_mean"]):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig_all_models_comparison.png"); plt.close(fig)

    # ---------------- 5. 结果汇总 JSON ----------------
    e2 = pd.read_csv(MET / "e2_input_ablation_summary.csv")
    e4 = pd.read_csv(MET / "e4_protocol_summary.csv")
    e5 = pd.read_csv(MET / "e5_quality_summary.csv")
    label_audit = json.load(open(AUDIT / "label_version_audit.json", encoding="utf-8")) if (AUDIT / "label_version_audit.json").exists() else {}
    best_row = e1.sort_values("MAE_mean").iloc[0]
    summary = {
        "data": {"raw_files": 408, "unique_waveforms": int(len(ds)), "mu_valid": int(valid.sum()),
                 "quality_review": int(ds["quality_label"].sum()), "features": int(feats.shape[1] - 1)},
        "label_audit": label_audit,
        "e1_best_model": str(best_row["model"]), "e1_best_mae": float(best_row["MAE_mean"]),
        "e1_best_mae_std": float(best_row["MAE_std"]), "e1_best_r2": float(best_row["R2_mean"]),
        "e1_best_r2_std": float(best_row["R2_std"]),
        "e1_top5": e1.sort_values("MAE_mean").head(6)[["model", "MAE_mean", "R2_mean"]].to_dict(orient="records"),
        "deep_models": deep_sum[["model", "MAE_mean", "R2_mean"]].to_dict(orient="records") if len(deep_sum) else [],
        "e2_input_ablation": e2.to_dict(orient="records"),
        "e4_protocol": e4.to_dict(orient="records"),
        "e5_quality_top": e5.sort_values("F1_pos_mean", ascending=False).head(4)[
            ["model", "Accuracy_mean", "F1_pos_mean", "ROC_AUC_mean", "PR_AUC_mean"]].to_dict(orient="records"),
        "attention": iou_summary,
        "error_by_quality": by_q.to_dict(orient="records"),
        "error_by_family": by_fam.to_dict(orient="records"),
        "spearman_act_q25_mu": float(rho),
    }
    json.dump(summary, open(MET / "results_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # 同步 E3 注意力消融中的学习注意力行为最新 PGAP-Net OOF 指标
    e3_path = MET / "e3_attention_ablation.csv"
    pgap_oof_path = MET / "e1_pgap_oof.csv"
    if e3_path.exists() and pgap_oof_path.exists():
        e3_df = pd.read_csv(e3_path, encoding="utf-8-sig")
        pg_row = pd.read_csv(pgap_oof_path, encoding="utf-8-sig").iloc[0]
        mask = e3_df["attention"].astype(str).str.contains("PGAP", na=False)
        if mask.any():
            e3_df.loc[mask, "MAE"] = float(pg_row["MAE"])
            e3_df.loc[mask, "RMSE"] = float(pg_row["RMSE"])
            e3_df.loc[mask, "R2"] = float(pg_row["R2"])
            e3_df.loc[mask, "corr"] = float(pg_row["Spearman"])
            e3_df.to_csv(e3_path, index=False, encoding="utf-8-sig")
    print(json.dumps({"attention": iou_summary, "best": summary["e1_best_model"], "mae": summary["e1_best_mae"],
                      "r2": summary["e1_best_r2"]}, ensure_ascii=False, indent=2))
    print("[done] interpret")


if __name__ == "__main__":
    main()
