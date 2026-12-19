# -*- coding: utf-8 -*-
"""PGAP-Net：物理引导的稳态注意力池化网络（弱监督稳态定位 + 物理公式读数 + 质量多任务）。

核心思想：
1) 共享 1D 膨胀残差编码器提取逐时刻表示；
2) 稳态定位头输出每个时间点的稳态概率（以 v5 稳态区间作弱监督，相当于对规则管线
   平台定位知识的蒸馏），归一化后得到注意力权重 alpha_t；
3) 物理读数层：mu = sum_t alpha_t * ((F_t - b)/N)，无自由回归参数，量纲和物理意义明确；
4) 质量头：用注意力池化表示 + 上下文预测信号质量 logit（多任务）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep_models import (CH_NAMES, MODELS, build_arrays, build_fold_data,
                         clf_metrics, load_tensors, reg_metrics, set_seed, ResBlock1D)
from models_classic import setup_matplotlib  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
MODEL_DIR = OUT / "models"
FIG = OUT / "figures"
for d in (MET, PRED, MODEL_DIR, FIG):
    d.mkdir(parents=True, exist_ok=True)


class SteadySegNet(nn.Module):
    def __init__(self, in_ch: int = 8, ctx_dim: int = 13, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 32, 5, padding=2), nn.GroupNorm(8, 32), nn.GELU())
        self.b1 = ResBlock1D(32, 64, k=5, dilation=1, dropout=dropout)
        self.b2 = ResBlock1D(64, 64, k=3, dilation=2, dropout=dropout)
        self.b3 = ResBlock1D(64, 64, k=3, dilation=4, dropout=dropout)
        self.seg_head = nn.Conv1d(64, 1, kernel_size=1)
        self.q_head = nn.Sequential(nn.Linear(64 + ctx_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def encode(self, x):
        return self.b3(self.b2(self.b1(self.stem(x))))  # (B,64,T)

    def forward(self, x, ctx):
        h = self.encode(x)
        logits = self.seg_head(h).squeeze(1)            # (B,T)
        prob = torch.sigmoid(logits)
        alpha = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-6)
        z = torch.bmm(alpha.unsqueeze(1), h.transpose(1, 2)).squeeze(1)
        qlogit = self.q_head(torch.cat([z, ctx], dim=1)).squeeze(-1)
        return logits, qlogit, alpha


def train_segnet(model, data, tr, va, cfg, seed, device):
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    x_tr = torch.tensor(data["x"][tr]).to(device)
    fp_tr = torch.tensor(data["fp"][tr]).to(device)
    c_tr = torch.tensor(data["ctx"][tr]).to(device)
    st_tr = torch.tensor(data["steady"][tr]).to(device)
    q_tr = torch.tensor(data["q"][tr], dtype=torch.float32).to(device)
    x_va = torch.tensor(data["x"][va]).to(device)
    fp_va = torch.tensor(data["fp"][va]).to(device)
    c_va = torch.tensor(data["ctx"][va]).to(device)
    st_va = torch.tensor(data["steady"][va]).to(device)
    y_va = data["y"][va]
    pw = torch.tensor(float(data["pos_weight"]), device=device)
    # 稳态点占比约 12%，按结余权重设置分割正类权重（上限 6）
    pos_ratio = float(st_tr.mean().clamp_min(1e-3))
    pw_seg = min(max((1.0 - pos_ratio) / pos_ratio, 1.0), 6.0)
    best_state, best_mae, bad = None, 1e9, 0
    hist = []
    n = len(tr)
    for ep in range(cfg["epochs"]):
        model.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 4:
                continue
            xb = x_tr[idx]
            if cfg.get("augment", True):
                # 复用 deep_models 的轻量增强（注意分割掩码不随时间平移，此处只加噪声/通道丢弃）
                xb = xb + 0.03 * torch.randn_like(xb) * (torch.rand(xb.shape[0], 1, 1, device=device) < 0.5)
            logits, qlogit, _ = model(xb, c_tr[idx])
            tgt = st_tr[idx]
            bce = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=torch.tensor(pw_seg, device=device))
            prob = torch.sigmoid(logits)
            dice = 1.0 - ((2.0 * (prob * tgt).sum(dim=1) + 1.0) / (prob.sum(dim=1) + tgt.sum(dim=1) + 1.0)).mean()
            bce_q = F.binary_cross_entropy_with_logits(qlogit, q_tr[idx], pos_weight=pw)
            loss = bce + 0.5 * dice + 0.2 * bce_q
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            _, _, alpha_va = model(x_va, c_va)
            mu_va = (alpha_va * fp_va).sum(dim=1).cpu().numpy()
        mae = float(np.mean(np.abs(mu_va - y_va)))
        hist.append({"epoch": ep, "loss": tot / max(1, np.ceil(n / cfg["batch_size"])), "val_mae": mae})
        if mae < best_mae - 1e-5:
            best_mae = mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_segnet(model, data, idx, device):
    model.eval()
    x = torch.tensor(data["x"][idx]).to(device)
    fp = torch.tensor(data["fp"][idx]).to(device)
    ctx = torch.tensor(data["ctx"][idx]).to(device)
    logits, qlogit, alpha = model(x, ctx)
    mu = (alpha * fp).sum(dim=1).cpu().numpy()
    qprob = torch.sigmoid(qlogit).cpu().numpy()
    return mu, alpha.cpu().numpy(), qprob


def run(seed: int = 42) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arrs, ds = load_tensors()
    x_raw, fp_raw, ctx_raw, y, q, steady, groups = build_arrays(arrs, ds)
    valid = np.isfinite(y)
    idx_valid = np.where(valid)[0]
    bins = pd.qcut(pd.Series(y[idx_valid]), q=4, labels=False, duplicates="drop").astype(int).values
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx_valid, bins, groups[idx_valid]))
    cfg = {"epochs": 120, "patience": 20, "batch_size": 32, "lr": 1.5e-3, "weight_decay": 1e-4, "augment": True}
    oof = np.full(len(y), np.nan)
    attn = np.zeros((len(y), steady.shape[1]), dtype=np.float32)
    qprob_oof = np.full(len(y), np.nan)
    rows = []
    t0 = time.time()
    for fold, (tr_loc, te_loc) in enumerate(splits):
        tr, te = idx_valid[tr_loc], idx_valid[te_loc]
        inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold)
        tr_bins = pd.qcut(pd.Series(y[tr]), q=3, labels=False, duplicates="drop").astype(int).values
        tr_inner, va_inner = next(inner.split(tr, tr_bins, groups[tr]))
        tr_fit, va_fit = tr[tr_inner], tr[va_inner]
        data, scaler = build_fold_data(x_raw, fp_raw, ctx_raw, y, q, None, tr_fit)
        data["steady"] = steady.astype(np.float32)
        model, hist = train_segnet(SteadySegNet(), data, tr_fit, va_fit, cfg, seed + fold, device)
        mu, alpha, qprob = predict_segnet(model, data, te, device)
        oof[te] = mu; attn[te] = alpha; qprob_oof[te] = qprob
        mm = reg_metrics(y[te], mu); mm.update({"model": "PGAP-Net", "fold": fold, "seed": seed, "n": int(len(te))})
        rows.append(mm)
        # IoU 评估：alpha 的 top 区域 vs 稳态掩码（二值化：alpha > 均值）
        sm = steady[te].astype(bool)
        pred_mask = alpha > alpha.mean(axis=1, keepdims=True)
        ious = []
        for k in range(len(te)):
            if sm[k].sum() > 0:
                inter = np.logical_and(sm[k], pred_mask[k]).sum()
                union = np.logical_or(sm[k], pred_mask[k]).sum()
                ious.append(inter / max(union, 1))
        print(f"  [PGAP-Net] fold{fold} MAE={mm['MAE']:.4f} R2={mm['R2']:.3f} IoU={np.mean(ious) if ious else 0:.3f}")
        torch.save({
            "state_dict": model.state_dict(),
            "x_mean": scaler.x_mean.tolist(), "x_std": scaler.x_std.tolist(),
            "c_mean": scaler.c_mean.tolist(), "c_std": scaler.c_std.tolist(),
            "y_mean": 0.0, "y_std": 1.0, "cfg": {"in_ch": 8, "ctx_dim": 13},
        }, MODEL_DIR / f"pgap_seed42_fold{fold}.pt")
    pooled = reg_metrics(y[idx_valid], oof[idx_valid])
    pooled.update({"model": "PGAP-Net", "seed": seed, "fit_time_s": time.time() - t0})
    print(f"[PGAP-Net] POOLED MAE={pooled['MAE']:.4f} R2={pooled['R2']:.3f}")
    rows.append({**pooled, "fold": -1})
    # 保存结果：更新 e1_deep 汇总与 OOF
    pd.DataFrame([r for r in rows if r["fold"] >= 0]).to_csv(MET / "e1_pgap_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([pooled]).to_csv(MET / "e1_pgap_oof.csv", index=False, encoding="utf-8-sig")

    deep_sum_path = MET / "e1_deep_summary.csv"
    if deep_sum_path.exists():
        ds_sum = pd.read_csv(deep_sum_path)
        ds_sum = ds_sum[ds_sum["model"] != "PGAP-Net"]
    else:
        ds_sum = pd.DataFrame()
    new_row = pd.DataFrame([{
        "model": "PGAP-Net", "MAE_mean": pooled["MAE"], "MAE_std": float(np.std([r["MAE"] for r in rows if r["fold"] >= 0], ddof=1)),
        "RMSE_mean": pooled["RMSE"], "RMSE_std": float(np.std([r["RMSE"] for r in rows if r["fold"] >= 0], ddof=1)),
        "R2_mean": pooled["R2"], "R2_std": float(np.std([r["R2"] for r in rows if r["fold"] >= 0], ddof=1)),
        "MAPE_mean": pooled["MAPE"], "MAPE_std": float(np.std([r["MAPE"] for r in rows if r["fold"] >= 0], ddof=1)),
        "Spearman_mean": pooled["Spearman"],
    }])
    ds_sum = pd.concat([ds_sum, new_row], ignore_index=True).sort_values("MAE_mean")
    ds_sum.to_csv(MET / "e1_deep_summary.csv", index=False, encoding="utf-8-sig")

    # 更新 oof_deep.csv 中的 PGAP 列
    oof_path = PRED / "oof_deep.csv"
    if oof_path.exists():
        od = pd.read_csv(oof_path, dtype={"id": str})
        od["pred_PGAP-Net"] = oof
        od["quality_prob_pgap"] = qprob_oof
        od.to_csv(oof_path, index=False, encoding="utf-8-sig")
    np.savez_compressed(PRED / "attention_pgap.npz", ids=ds["id"].values.astype(str),
                        attn=attn, steady_mask=steady, qprob=qprob_oof)
    json.dump([{"fold": i, "path": str(MODEL_DIR / f"pgap_seed42_fold{i}.pt")} for i in range(5)],
              open(MODEL_DIR / "pgap_checkpoints.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[done] PGAP-Net saved")


if __name__ == "__main__":
    run()
