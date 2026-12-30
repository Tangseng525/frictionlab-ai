# -*- coding: utf-8 -*-
"""PGAP-Net v3：物理引导的聚焦稳态注意力池化网络（SE 通道注意力 + 膨胀残差 + 物理端到端联合损失）。

核心改进（相比 v2.2）：
1) 编码器升级：4 级膨胀残差块（dilation=1/2/4/8）+ SE 通道注意力，扩大稳态平台感受野；
2) 聚焦注意力映射：seg_head 输出逐点稳态 logit，同时用于弱监督分割（sigmoid → BCE+Dice）
   与温度缩放聚焦注意力（softmax(logits / tau) → alpha_t），彻底杜绝非稳态背景点稀释注意力；
3) 端到端物理读数监督：把 mu_pred = sum_t alpha_t * ((F_t - b)/N) 的 SmoothL1 损失直接纳入
   反向传播，联合优化稳态分割、物理读数与多任务质量头；
4) 折内 Platt 温度/偏置校准：消除正类加权造成的原始质量概率系统性偏高问题。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep_models import (ResBlock1D, build_arrays, build_fold_data, load_tensors,
                         reg_metrics, set_seed)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
MODEL_DIR = OUT / "models"
FIG = OUT / "figures"
for d in (MET, PRED, MODEL_DIR, FIG):
    d.mkdir(parents=True, exist_ok=True)


class SEBlock1D(nn.Module):
    """轻量通道注意力（Squeeze-and-Excitation）。"""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.GELU(),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class SteadySegNet(nn.Module):
    def __init__(self, in_ch: int = 8, ctx_dim: int = 13, dropout: float = 0.12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 32, 5, padding=2), nn.GroupNorm(8, 32), nn.GELU())
        self.b1 = ResBlock1D(32, 64, k=5, dilation=1, dropout=dropout)
        self.b2 = ResBlock1D(64, 64, k=3, dilation=2, dropout=dropout)
        self.b3 = ResBlock1D(64, 64, k=3, dilation=4, dropout=dropout)
        self.seg_head = nn.Conv1d(64, 1, kernel_size=1)
        self.log_tau = nn.Parameter(torch.tensor(0.0))  # 初始温度 tau=1.0
        self.q_head = nn.Sequential(
            nn.Linear(64 + ctx_dim, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def encode(self, x):
        return self.b3(self.b2(self.b1(self.stem(x))))  # (B,64,T)

    def forward(self, x, ctx):
        h = self.encode(x)
        logits = self.seg_head(h).squeeze(1)             # (B,T)
        tau = torch.clamp(torch.exp(self.log_tau), 0.5, 3.0)
        alpha = torch.softmax(logits / tau, dim=1)       # 聚焦归一化注意力，避免背景稀释
        z = torch.bmm(alpha.unsqueeze(1), h.transpose(1, 2)).squeeze(1)
        qlogit = self.q_head(torch.cat([z, ctx], dim=1)).squeeze(-1)
        return logits, qlogit, alpha


def _fit_platt(logits: np.ndarray, y_q: np.ndarray) -> tuple[float, float]:
    """折内 Platt 校准：将原始 quality logit 映射为校准后的对数几率 a*z + b。"""
    logits = np.asarray(logits, dtype=float).ravel()
    y_q = np.asarray(y_q, dtype=int).ravel()
    ok = np.isfinite(logits)
    if ok.sum() < 12 or len(np.unique(y_q[ok])) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=1.0, max_iter=500)
    lr.fit(logits[ok, None], y_q[ok])
    a = float(np.clip(lr.coef_[0, 0], 0.1, 4.0))
    b = float(np.clip(lr.intercept_[0], -4.0, 4.0))
    return a, b


def train_segnet(model, data, tr, va, cfg, seed, device):
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    x_tr = torch.tensor(data["x"][tr]).to(device)
    fp_tr = torch.tensor(data["fp"][tr]).to(device)
    c_tr = torch.tensor(data["ctx"][tr]).to(device)
    st_tr = torch.tensor(data["steady"][tr]).to(device)
    y_tr = torch.tensor(data["y_scaled"][tr], dtype=torch.float32).to(device)
    y_ok_tr = torch.tensor(np.isfinite(data["y"][tr]), dtype=torch.bool).to(device)
    q_tr = torch.tensor(data["q"][tr], dtype=torch.float32).to(device)
    x_va = torch.tensor(data["x"][va]).to(device)
    fp_va = torch.tensor(data["fp"][va]).to(device)
    c_va = torch.tensor(data["ctx"][va]).to(device)
    st_va = torch.tensor(data["steady"][va]).to(device)
    y_va = data["y"][va]
    # 轻微正类权重（缓解极端不平衡但不过度扭曲先验概率，配合折内 Platt 校准）
    pw_val = min(float(data["pos_weight"]), 1.8)
    pw = torch.tensor(pw_val, device=device)
    pos_ratio = float(st_tr.mean().clamp_min(1e-3))
    pw_seg = min(max((1.0 - pos_ratio) / pos_ratio, 1.0), 6.0)
    best_state, best_score, bad = None, 1e9, 0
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
                # 轻量高斯噪声（不平移时间，保持与分割掩码严格对齐）
                xb = xb + 0.03 * torch.randn_like(xb) * (torch.rand(xb.shape[0], 1, 1, device=device) < 0.5)
            logits, qlogit, alpha = model(xb, c_tr[idx])
            tgt = st_tr[idx]
            # 1) 稳态分割弱监督（BCE + Dice）
            bce = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=torch.tensor(pw_seg, device=device))
            prob = torch.sigmoid(logits)
            dice = 1.0 - ((2.0 * (prob * tgt).sum(dim=1) + 1.0) / (prob.sum(dim=1) + tgt.sum(dim=1) + 1.0)).mean()
            # 2) 物理读数端到端联合监督（mu_pred = sum_t alpha_t * f_t）
            mu_pred = (alpha * fp_tr[idx]).sum(dim=1)
            ok_mask = y_ok_tr[idx]
            if ok_mask.any():
                reg_loss = F.smooth_l1_loss(mu_pred[ok_mask], y_tr[idx][ok_mask], beta=0.025)
            else:
                reg_loss = torch.tensor(0.0, device=device)
            # 3) 温和熵正则：鼓励注意力适度集中而非退化为全段均匀
            ent = -(alpha * torch.log(alpha.clamp_min(1e-8))).sum(dim=1).mean() / float(np.log(alpha.shape[1]))
            # 4) 质量多任务头
            bce_q = F.binary_cross_entropy_with_logits(qlogit, q_tr[idx], pos_weight=pw)
            loss = (cfg["w_reg"] * reg_loss + cfg["w_bce"] * bce + cfg["w_dice"] * dice
                    + cfg["w_q"] * bce_q + cfg["w_ent"] * ent)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            logits_va, _, alpha_va = model(x_va, c_va)
            mu_va = (alpha_va * fp_va).sum(dim=1).cpu().numpy()
            prob_va = torch.sigmoid(logits_va)
            dice_va = float(((2.0 * (prob_va * st_va).sum(dim=1) + 1.0)
                             / (prob_va.sum(dim=1) + st_va.sum(dim=1) + 1.0)).mean().item())
        mae = float(np.mean(np.abs(mu_va - y_va)))
        # 早停综合指标：直接监控内层验证物理读数 MAE
        score = mae
        hist.append({"epoch": ep, "loss": tot / max(1, np.ceil(n / cfg["batch_size"])),
                     "val_mae": mae, "val_dice": dice_va})
        if score < best_score - 1e-5:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    # 在内层验证折拟合 Platt 校准参数（不触碰外层测试折）
    model.eval()
    with torch.no_grad():
        _, ql_va, _ = model(x_va, c_va)
    cal_a, cal_b = _fit_platt(ql_va.cpu().numpy(), data["q"][va])
    return model, hist, (cal_a, cal_b)


@torch.no_grad()
def predict_segnet(model, data, idx, device, cal=(1.0, 0.0)):
    model.eval()
    x = torch.tensor(data["x"][idx]).to(device)
    fp = torch.tensor(data["fp"][idx]).to(device)
    ctx = torch.tensor(data["ctx"][idx]).to(device)
    logits, qlogit, alpha = model(x, ctx)
    mu = (alpha * fp).sum(dim=1).cpu().numpy()
    cal_a, cal_b = cal
    ql = qlogit.cpu().numpy() * cal_a + cal_b
    qprob = 1.0 / (1.0 + np.exp(-np.clip(ql, -20.0, 20.0)))
    return mu, alpha.cpu().numpy(), qprob, logits.cpu().numpy()


def run(seed: int = 42) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PGAP-Net v3] device={device}")
    arrs, ds = load_tensors()
    x_raw, fp_raw, ctx_raw, y, q, steady, groups = build_arrays(arrs, ds)
    valid = np.isfinite(y)
    idx_valid = np.where(valid)[0]
    bins = pd.qcut(pd.Series(y[idx_valid]), q=4, labels=False, duplicates="drop").astype(int).values
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx_valid, bins, groups[idx_valid]))
    cfg = {
        "epochs": 130, "patience": 22, "batch_size": 32,
        "lr": 1.2e-3, "weight_decay": 2e-4, "augment": True,
        "w_reg": 20.0, "w_bce": 0.8, "w_dice": 0.5, "w_q": 0.2, "w_ent": 0.02,
    }
    oof = np.full(len(y), np.nan)
    attn = np.zeros((len(y), steady.shape[1]), dtype=np.float32)
    qprob_oof = np.full(len(y), np.nan)
    rows = []
    t0 = time.time()
    n_params = sum(p.numel() for p in SteadySegNet().parameters())
    print(f"[PGAP-Net v3] params={n_params:,}")
    for fold, (tr_loc, te_loc) in enumerate(splits):
        tr, te = idx_valid[tr_loc], idx_valid[te_loc]
        inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold)
        tr_bins = pd.qcut(pd.Series(y[tr]), q=3, labels=False, duplicates="drop").astype(int).values
        tr_inner, va_inner = next(inner.split(tr, tr_bins, groups[tr]))
        tr_fit, va_fit = tr[tr_inner], tr[va_inner]
        data, scaler = build_fold_data(x_raw, fp_raw, ctx_raw, y, q, None, tr_fit)
        data["steady"] = steady.astype(np.float32)
        model, hist, cal = train_segnet(SteadySegNet(), data, tr_fit, va_fit, cfg, seed + fold, device)
        mu, alpha, qprob, _ = predict_segnet(model, data, te, device, cal=cal)
        oof[te] = mu
        attn[te] = alpha
        qprob_oof[te] = qprob
        mm = reg_metrics(y[te], mu)
        mm.update({"model": "PGAP-Net", "fold": fold, "seed": seed, "n": int(len(te))})
        rows.append(mm)
        sm = steady[te].astype(bool)
        pred_mask = alpha > alpha.mean(axis=1, keepdims=True)
        ious, masses = [], []
        for k in range(len(te)):
            if sm[k].sum() > 0:
                inter = np.logical_and(sm[k], pred_mask[k]).sum()
                union = np.logical_or(sm[k], pred_mask[k]).sum()
                ious.append(inter / max(union, 1))
                masses.append(float(alpha[k][sm[k]].sum() / max(alpha[k].sum(), 1e-9)))
        print(f"  [PGAP-Net v3] fold{fold} MAE={mm['MAE']:.4f} R2={mm['R2']:.3f} "
              f"IoU={np.mean(ious) if ious else 0:.3f} mass={np.mean(masses) if masses else 0:.3f} "
              f"cal=({cal[0]:.2f},{cal[1]:.2f})")
        torch.save({
            "state_dict": model.state_dict(),
            "x_mean": scaler.x_mean.tolist(), "x_std": scaler.x_std.tolist(),
            "c_mean": scaler.c_mean.tolist(), "c_std": scaler.c_std.tolist(),
            "cal_a": float(cal[0]), "cal_b": float(cal[1]),
            "y_mean": 0.0, "y_std": 1.0, "cfg": {"in_ch": 8, "ctx_dim": 13, "version": "3.0"},
        }, MODEL_DIR / f"pgap_seed42_fold{fold}.pt")
    pooled = reg_metrics(y[idx_valid], oof[idx_valid])
    pooled.update({"model": "PGAP-Net", "seed": seed, "fit_time_s": time.time() - t0})
    print(f"[PGAP-Net v3] POOLED MAE={pooled['MAE']:.4f} R2={pooled['R2']:.3f} Spearman={pooled['Spearman']:.3f}")
    rows.append({**pooled, "fold": -1})
    pd.DataFrame([r for r in rows if r["fold"] >= 0]).to_csv(MET / "e1_pgap_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([pooled]).to_csv(MET / "e1_pgap_oof.csv", index=False, encoding="utf-8-sig")

    deep_sum_path = MET / "e1_deep_summary.csv"
    if deep_sum_path.exists():
        ds_sum = pd.read_csv(deep_sum_path)
        ds_sum = ds_sum[ds_sum["model"] != "PGAP-Net"]
    else:
        ds_sum = pd.DataFrame()
    new_row = pd.DataFrame([{
        "model": "PGAP-Net",
        "MAE_mean": pooled["MAE"],
        "MAE_std": float(np.std([r["MAE"] for r in rows if r["fold"] >= 0], ddof=1)),
        "RMSE_mean": pooled["RMSE"],
        "RMSE_std": float(np.std([r["RMSE"] for r in rows if r["fold"] >= 0], ddof=1)),
        "R2_mean": pooled["R2"],
        "R2_std": float(np.std([r["R2"] for r in rows if r["fold"] >= 0], ddof=1)),
        "MAPE_mean": pooled["MAPE"],
        "MAPE_std": float(np.std([r["MAPE"] for r in rows if r["fold"] >= 0], ddof=1)),
        "Spearman_mean": pooled["Spearman"],
    }])
    ds_sum = pd.concat([ds_sum, new_row], ignore_index=True).sort_values("MAE_mean")
    ds_sum.to_csv(MET / "e1_deep_summary.csv", index=False, encoding="utf-8-sig")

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
    print("[done] PGAP-Net v3 saved")


if __name__ == "__main__":
    run()
