# -*- coding: utf-8 -*-
"""深度时序基线：1D-CNN / BiGRU / CNN-BiGRU 与 QualityCNN。

PGAP-Net 的最终实现位于 pgap_net.py。

用法：
    python src/deep_models.py --stage main
    python src/deep_models.py --stage quality
    python src/deep_models.py --stage all
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_classic import clf_metrics, reg_metrics, setup_matplotlib  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"
MODELS = OUT / "models"
FIG = OUT / "figures"
for d in (MET, PRED, MODELS, FIG):
    d.mkdir(parents=True, exist_ok=True)

CH_NAMES = ["force", "ax", "ay", "az", "gx", "gy", "gz", "temp"]
# 深度模型多随机种子（与经典模型保持一致；E1 回归与 E5 质量均输出跨种子均值±标准差）
SEEDS = [42, 2025, 2026]


def _configure_torch() -> None:
    """CPU 小模型下多线程争用严重，默认单线程更快且结果可复现。"""
    if not torch.cuda.is_available():
        torch.set_num_threads(int(os.environ.get("FRICTION_TORCH_THREADS", "1")))


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------- 模型定义 ---------------------------
class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = F.gelu(self.gn1(self.conv1(x)))
        y = self.drop(y)
        y = self.gn2(self.conv2(y))
        return F.gelu(y + self.skip(x))


class CNN1D(nn.Module):
    def __init__(self, in_ch: int = 8, ctx_dim: int = 13):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU())
        self.block1 = ResBlock1D(32, 64, k=5, dilation=1)
        self.block2 = ResBlock1D(64, 128, k=3, dilation=1)
        self.head = nn.Sequential(nn.Linear(128 + ctx_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, force_phys, ctx):
        h = self.block2(self.block1(self.stem(x)))          # (B,128,T)
        z = h.mean(dim=-1)
        return self.head(torch.cat([z, ctx], dim=1)).squeeze(-1)


class BiGRU(nn.Module):
    def __init__(self, in_ch: int = 8, ctx_dim: int = 13, hidden: int = 48):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden + ctx_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, force_phys, ctx):
        h, _ = self.gru(x.transpose(1, 2))                  # (B,T,2H)
        z = h.mean(dim=1)
        return self.head(torch.cat([z, ctx], dim=1)).squeeze(-1)


class CNNBiGRU(nn.Module):
    def __init__(self, in_ch: int = 8, ctx_dim: int = 13, hidden: int = 48):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU())
        self.block1 = ResBlock1D(32, 64, k=5, dilation=1)
        self.gru = nn.GRU(64, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden + ctx_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, force_phys, ctx):
        h = self.block1(self.stem(x))                       # (B,64,T)
        h, _ = self.gru(h.transpose(1, 2))                  # (B,T,2H)
        z = h.mean(dim=1)
        return self.head(torch.cat([z, ctx], dim=1)).squeeze(-1)


class QualityCNN(nn.Module):
    """独立的深度质量分类器（与 PGAPNet 共享同源编码器结构）。"""

    def __init__(self, in_ch: int = 8, ctx_dim: int = 13):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.GELU())
        self.block1 = ResBlock1D(32, 64, k=5, dilation=1)
        self.block2 = ResBlock1D(64, 128, k=3, dilation=1)
        self.head = nn.Sequential(nn.Linear(128 + ctx_dim, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, x, force_phys, ctx):
        h = self.block2(self.block1(self.stem(x)))
        z = h.mean(dim=-1)
        return self.head(torch.cat([z, ctx], dim=1)).squeeze(-1)


# --------------------------- 数据与训练工具 ---------------------------
def load_tensors() -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    z = np.load(DATA / "windows.npz", allow_pickle=True)
    arrs = {k: z[k] for k in z.files}
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    return arrs, ds


def build_arrays(arrs, ds):
    ids = arrs["ids"].astype(str)
    assert list(ids) == list(ds["id"].astype(str))
    x_raw = np.stack([arrs[k] for k in CH_NAMES], axis=1).astype(np.float32)  # (N,8,T)
    force_phys = arrs["force"].astype(np.float32)
    ctx_parts = [arrs["chan_mask"][:, i].astype(np.float32) for i in range(arrs["chan_mask"].shape[1])]
    ctx_parts += [
        ds["dt"].astype(float).values.astype(np.float32),
        np.log1p(ds["duration_s"].astype(float).values).astype(np.float32),
        ds["正压力N"].astype(float).values.astype(np.float32),
        ds["fs_eff"].astype(float).values.astype(np.float32),
        ds["valid_frac"].astype(float).values.astype(np.float32),
    ]
    ctx_raw = np.stack(ctx_parts, axis=1).astype(np.float32)  # (N,13)
    ctx_raw = np.nan_to_num(ctx_raw, nan=0.0, posinf=0.0, neginf=0.0)
    y = pd.to_numeric(ds["摩擦系数mu"], errors="coerce").astype(float).values
    q = ds["quality_label"].astype(int).values
    steady = arrs["steady_mask"].astype(np.uint8)
    groups = (ds["实验族"].astype(str) + "|" + ds["文件名工况码"].astype(str)).values
    return x_raw, force_phys, ctx_raw, y, q, steady, groups


class Scaler:
    def __init__(self):
        self.x_mean = None; self.x_std = None
        self.c_mean = None; self.c_std = None
        self.y_mean = 0.0; self.y_std = 1.0

    def fit(self, x_tr, ctx_tr, y_tr, chan_mask_tr):
        # 逐通道统计（仅用存在的通道样本）
        T = x_tr.shape[-1]
        N, C, _ = x_tr.shape
        self.x_mean = np.zeros(C, dtype=np.float32)
        self.x_std = np.ones(C, dtype=np.float32)
        for c in range(C):
            if c < chan_mask_tr.shape[1]:
                sel = chan_mask_tr[:, c] > 0.5
            else:
                sel = np.ones(N, dtype=bool)
            vals = x_tr[sel, c, :] if sel.sum() > 0 else x_tr[:, c, :]
            m = float(np.mean(vals)); s = float(np.std(vals))
            self.x_mean[c] = m; self.x_std[c] = s if s > 1e-6 else 1.0
        self.c_mean = ctx_tr.mean(axis=0)
        self.c_std = ctx_tr.std(axis=0)
        self.c_std[self.c_std < 1e-6] = 1.0
        # 回归目标保持物理 μ 量纲（模型直接输出 μ），不做目标标准化
        self.y_mean = 0.0
        self.y_std = 1.0
        return self

    def transform(self, x, ctx):
        xn = (x - self.x_mean[None, :, None]) / self.x_std[None, :, None]
        xn = np.clip(xn, -6.0, 6.0).astype(np.float32)
        cn = (ctx - self.c_mean[None, :]) / self.c_std[None, :]
        cn = np.clip(cn, -6.0, 6.0).astype(np.float32)
        return xn, cn


def augment_batch(xb: torch.Tensor, prob: float = 0.5) -> torch.Tensor:
    """轻量时序增强：随机平移 ±2 点、高斯噪声、惯性通道丢弃、时间掩码。"""
    B, C, T = xb.shape
    out = xb.clone()
    for i in range(B):
        if np.random.rand() < prob:
            shift = int(np.random.randint(-2, 3))
            if shift != 0:
                out[i] = torch.roll(out[i], shifts=shift, dims=-1)
        if np.random.rand() < 0.5:
            out[i] += 0.03 * torch.randn_like(out[i])
        if np.random.rand() < 0.3:
            for c in range(1, 7):
                if np.random.rand() < 0.15:
                    out[i, c] = 0.0
        if np.random.rand() < 0.25:
            L = int(np.random.randint(4, 16))
            s = int(np.random.randint(0, max(1, T - L)))
            out[i, :, s:s + L] = 0.0
    return out


def train_regression(model: nn.Module, data: Dict[str, np.ndarray], tr: np.ndarray, va: np.ndarray,
                     cfg: dict, seed: int, device: str) -> Tuple[nn.Module, List[dict]]:
    """训练回归模型（可选多任务质量头），按验证集 MAE 早停，返回最优模型与训练历史。"""
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    x_tr = torch.tensor(data["x"][tr]).to(device)
    f_tr = torch.tensor(data["fp"][tr]).to(device)
    c_tr = torch.tensor(data["ctx"][tr]).to(device)
    y_tr = torch.tensor(data["y_scaled"][tr], dtype=torch.float32).to(device)
    q_tr = torch.tensor(data["q"][tr], dtype=torch.float32).to(device)
    x_va = torch.tensor(data["x"][va]).to(device)
    f_va = torch.tensor(data["fp"][va]).to(device)
    c_va = torch.tensor(data["ctx"][va]).to(device)
    y_va_orig = data["y"][va]
    y_mean, y_std = data["y_mean"], data["y_std"]
    q_pos_weight = float(data["pos_weight"])
    multitask = bool(cfg.get("multitask", False))
    loss_fn = nn.SmoothL1Loss(beta=0.05) if cfg.get("loss", "smoothl1") == "smoothl1" else nn.MSELoss()

    best_state, best_mae, bad = None, 1e9, 0
    hist = []
    n = len(tr)
    for ep in range(cfg["epochs"]):
        model.train()
        perm = np.random.permutation(n)
        tot_loss = 0.0
        attn_sup = float(cfg.get("attn_supervise", 0.0))
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 4:
                continue
            xb = x_tr[idx]
            if cfg.get("augment", True):
                xb = augment_batch(xb)
            alpha = None
            if attn_sup > 0 and hasattr(model, "attn"):
                out, alpha = model(xb, f_tr[idx], c_tr[idx], return_attn=True)
            else:
                out = model(xb, f_tr[idx], c_tr[idx])
            loss = loss_fn(out, y_tr[idx])
            if attn_sup > 0 and alpha is not None:
                tgt = torch.tensor(data["steady"][idx], dtype=torch.float32, device=device)
                tsum = tgt.sum(dim=1)
                ok = tsum > 0
                if ok.any():
                    tgt_n = tgt[ok] / tsum[ok].unsqueeze(1)
                    ce = -(tgt_n * torch.log(alpha[ok].clamp_min(1e-9))).sum(dim=1).mean()
                    loss = loss + attn_sup * ce
            if multitask:
                logits = model.quality_logit(xb, f_tr[idx], c_tr[idx])
                bce = F.binary_cross_entropy_with_logits(logits, q_tr[idx], pos_weight=torch.tensor(q_pos_weight, device=device))
                loss = loss + cfg.get("lambda_q", 0.3) * bce
            if cfg.get("entropy", 0.0) > 0 and alpha is not None:
                ent = -(alpha * torch.log(alpha.clamp_min(1e-9))).sum(dim=1).mean()
                loss = loss + cfg["entropy"] * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()
        # 验证
        model.eval()
        with torch.no_grad():
            pv = model(x_va, f_va, c_va).cpu().numpy() * y_std + y_mean
        mae = float(np.mean(np.abs(pv - y_va_orig)))
        hist.append({"epoch": ep, "train_loss": tot_loss / max(1, math.ceil(n / cfg["batch_size"])), "val_mae": mae})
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
def predict_regression(model: nn.Module, data: Dict[str, np.ndarray], idx: np.ndarray, device: str,
                       want_alpha: bool = False):
    model.eval()
    xb = torch.tensor(data["x"][idx]).to(device)
    fb = torch.tensor(data["fp"][idx]).to(device)
    cb = torch.tensor(data["ctx"][idx]).to(device)
    out = model(xb, fb, cb)
    pred_orig = out.cpu().numpy() * data["y_std"] + data["y_mean"]
    alpha = None
    if want_alpha and hasattr(model, "attn"):
        _, alpha = model(xb, fb, cb, return_attn=True)
        alpha = alpha.cpu().numpy()
    return pred_orig, alpha


def train_quality_cnn(model: nn.Module, data: Dict[str, np.ndarray], tr: np.ndarray, va: np.ndarray,
                      cfg: dict, seed: int, device: str):
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    x_tr = torch.tensor(data["x"][tr]).to(device); f_tr = torch.tensor(data["fp"][tr]).to(device)
    c_tr = torch.tensor(data["ctx"][tr]).to(device); q_tr = torch.tensor(data["q"][tr], dtype=torch.float32).to(device)
    x_va = torch.tensor(data["x"][va]).to(device); f_va = torch.tensor(data["fp"][va]).to(device)
    c_va = torch.tensor(data["ctx"][va]).to(device); q_va = data["q"][va]
    pw = torch.tensor(float(data["pos_weight"]), device=device)
    best_state, best_score, bad = None, -1e9, 0
    n = len(tr)
    for ep in range(cfg["epochs"]):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 4:
                continue
            xb = x_tr[idx]
            if cfg.get("augment", True):
                xb = augment_batch(xb)
            logits = model(xb, f_tr[idx], c_tr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, q_tr[idx], pos_weight=pw)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(x_va, f_va, c_va)).cpu().numpy()
        try:
            score = roc_auc_score(q_va, prob)
        except ValueError:
            score = 0.5
        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_quality(model: nn.Module, data: Dict[str, np.ndarray], idx: np.ndarray, device: str):
    model.eval()
    xb = torch.tensor(data["x"][idx]).to(device); fb = torch.tensor(data["fp"][idx]).to(device)
    cb = torch.tensor(data["ctx"][idx]).to(device)
    logit = model(xb, fb, cb)
    return torch.sigmoid(logit).cpu().numpy()


def build_fold_data(x_raw, fp_raw, ctx_raw, y, q, scaler: Scaler or None, tr_idx, use_scaler=True):
    """按折构造标准化后的张量字典。"""
    chan_mask_tr = ctx_raw[tr_idx, :8]
    if scaler is None or not use_scaler:
        scaler = Scaler().fit(x_raw[tr_idx], ctx_raw[tr_idx], y[tr_idx], chan_mask_tr)
    xn, cn = scaler.transform(x_raw, ctx_raw)
    y_ok = np.isfinite(y[tr_idx])
    y_clean = y[tr_idx][y_ok]
    q_tr = q[tr_idx]
    pos = max(1, int(q_tr.sum())); neg = max(1, int(len(q_tr) - pos))
    data = {
        "x": xn, "fp": fp_raw, "ctx": cn,
        "y": y, "y_scaled": np.where(np.isfinite(y), y, 0.0).astype(np.float32),
        "q": q, "y_mean": 0.0, "y_std": 1.0,
        "pos_weight": neg / pos,
        "scaler": scaler,
        "steady": np.zeros((len(y), 192), dtype=np.float32),
    }
    return data, scaler


def run_main() -> None:
    _configure_torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    arrs, ds = load_tensors()
    x_raw, fp_raw, ctx_raw, y, q, steady, groups = build_arrays(arrs, ds)
    valid = np.isfinite(y)
    idx_valid = np.where(valid)[0]

    cfg = {"epochs": 110, "patience": 18, "batch_size": 32, "lr": 1e-3, "weight_decay": 1e-4,
           "augment": True, "loss": "smoothl1"}
    model_defs = {
        "1D-CNN": lambda: CNN1D(),
        "BiGRU": lambda: BiGRU(),
        "CNN-BiGRU": lambda: CNNBiGRU(),
    }
    deep_rows, by_seed_rows, seed_oof = [], [], {}
    for seed in SEEDS:
        bins = pd.qcut(pd.Series(y[idx_valid]), q=4, labels=False, duplicates="drop").astype(int).values
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(sgkf.split(idx_valid, bins, groups[idx_valid]))
        fold_arr = np.full(len(y), -1, dtype=int)
        for fi, (_, te_loc) in enumerate(splits):
            fold_arr[idx_valid[te_loc]] = fi
        for name, factory in model_defs.items():
            oof = np.full(len(y), np.nan)
            t0 = time.time()
            for fold, (tr_loc, te_loc) in enumerate(splits):
                tr, te = idx_valid[tr_loc], idx_valid[te_loc]
                # 内层验证：按分组切 15% 用于早停
                inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold)
                tr_bins = pd.qcut(pd.Series(y[tr]), q=3, labels=False, duplicates="drop").astype(int).values
                tr_inner, va_inner = next(inner.split(tr, tr_bins, groups[tr]))
                tr_fit, va_fit = tr[tr_inner], tr[va_inner]
                data, scaler = build_fold_data(x_raw, fp_raw, ctx_raw, y, q, None, tr_fit)
                data["steady"] = steady.astype(np.float32)
                model = factory()
                model_cfg = dict(cfg)
                model, hist = train_regression(model, data, tr_fit, va_fit, model_cfg, seed + fold, device)
                # 保留内层验证选出的早停模型（内层训练集=外折训练集 5/6）直接预测外折测试
                pred, _ = predict_regression(model, data, te, device, want_alpha=False)
                oof[te] = pred
                mm = reg_metrics(y[te], pred)
                mm.update({"model": name, "fold": fold, "seed": seed, "n": int(len(te))})
                deep_rows.append(mm)
                print(f"  seed={seed} [{name}] fold{fold} MAE={mm['MAE']:.4f} R2={mm['R2']:.3f}")
            pooled = reg_metrics(y[idx_valid], oof[idx_valid])
            fit_s = time.time() - t0
            pooled.update({"model": name, "seed": seed, "fit_time_s": fit_s})
            by_seed_rows.append(pooled)
            seed_oof.setdefault(seed, {})[name] = oof.copy()
            print(f"seed={seed} [{name}] POOLED MAE={pooled['MAE']:.4f} R2={pooled['R2']:.3f} time={fit_s:.1f}s")
        # 真实逐样本 OOF（仅 μ 有效的 227 条；每个样本恰在一个外折）
        oof_df = pd.DataFrame({"id": ds["id"].values[valid], "fold": fold_arr[valid].astype(int),
                               "y_true": y[valid]})
        for name in model_defs:
            oof_df[f"pred_{name}"] = seed_oof[seed][name][valid]
        oof_df.to_csv(PRED / f"oof_e1_deep_seed{seed}.csv", index=False, encoding="utf-8-sig")

    fold_df = pd.DataFrame(deep_rows)
    fold_df.to_csv(MET / "e1_deep_folds.csv", index=False, encoding="utf-8-sig")
    by_seed_df = pd.DataFrame(by_seed_rows)
    by_seed_df.to_csv(MET / "e1_deep_by_seed.csv", index=False, encoding="utf-8-sig")
    # 跨种子均值±标准差（与经典模型口径一致）
    summary = by_seed_df.groupby("model").agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std"),
        MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
        Spearman_mean=("Spearman", "mean"), Spearman_std=("Spearman", "std"),
    ).reset_index().sort_values("MAE_mean")
    summary.to_csv(MET / "e1_deep_summary.csv", index=False, encoding="utf-8-sig")

    # 兼容旧文件：seed=42 的宽表（229 行，含无效 μ 行；PGAP 稍后追加列）
    out = pd.DataFrame({"id": ds["id"].values, "y_true": y, "quality_label": q, "valid": valid})
    for name in model_defs:
        out[f"pred_{name}"] = seed_oof[42][name]
    out.to_csv(PRED / "oof_deep.csv", index=False, encoding="utf-8-sig")
    print("[done] main deep models")


def run_quality_deep() -> None:
    """深度质量分类器（QualityCNN）5 折 × 3 种子，输出逐样本 OOF 与跨种子汇总。"""
    _configure_torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arrs, ds = load_tensors()
    x_raw, fp_raw, ctx_raw, y, q, steady, groups = build_arrays(arrs, ds)
    cfg = {"epochs": 100, "patience": 15, "batch_size": 32, "lr": 1e-3, "weight_decay": 1e-4, "augment": True}
    all_rows, pooled_rows = [], []
    for seed in SEEDS:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            np.arange(len(q)), q, groups))
        fold_arr = np.full(len(q), -1, dtype=int)
        for fi, (_, te) in enumerate(splits):
            fold_arr[te] = fi
        oof_prob = np.full(len(q), np.nan)
        rows = []
        for fold, (tr, te) in enumerate(splits):
            # 内层验证早停
            inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold)
            tr_inner, va_inner = next(inner.split(tr, q[tr], groups[tr]))
            data, scaler = build_fold_data(x_raw, fp_raw, ctx_raw, y, q, None, tr[tr_inner])
            model = QualityCNN()
            model = train_quality_cnn(model, data, tr[tr_inner], tr[va_inner], cfg, seed + fold, device)
            prob = predict_quality(model, data, te, device)
            oof_prob[te] = prob
            mm = clf_metrics(q[te], prob); mm.update({"model": "QualityCNN(深度)", "fold": fold, "seed": seed})
            rows.append(mm)
            print(f"  seed={seed} [QualityCNN] fold{fold} AUC={mm['ROC_AUC']:.3f} F1={mm['F1_pos']:.3f}")
        pooled = clf_metrics(q, oof_prob); pooled.update({"model": "QualityCNN(深度)", "fold": -1, "seed": seed})
        rows.append(pooled)
        all_rows.extend(rows)
        pooled_rows.append(pooled)
        # 真实逐样本 OOF 概率（229 条，每样本恰在一个验证折）
        qdf = pd.DataFrame({"id": ds["id"].values, "fold": fold_arr.astype(int), "y_true": q.astype(int),
                            "prob": oof_prob})
        qdf.to_csv(PRED / f"oof_e5_qualitycnn_seed{seed}.csv", index=False, encoding="utf-8-sig")
        if seed == 42:
            np.save(PRED / "oof_quality_cnn.npy", oof_prob)
        print(f"seed={seed} [QualityCNN] POOLED",
              {k: round(float(v), 4) for k, v in pooled.items() if isinstance(v, (int, float))})
    df = pd.DataFrame(all_rows)
    df.to_csv(MET / "e5_deep_quality.csv", index=False, encoding="utf-8-sig")
    pdf = pd.DataFrame(pooled_rows)
    q_summary = pdf.groupby("model").agg(
        Accuracy_mean=("Accuracy", "mean"), Accuracy_std=("Accuracy", "std"),
        F1_pos_mean=("F1_pos", "mean"), F1_pos_std=("F1_pos", "std"),
        F1_macro_mean=("F1_macro", "mean"), F1_macro_std=("F1_macro", "std"),
        Precision_mean=("Precision_pos", "mean"), Precision_std=("Precision_pos", "std"),
        Recall_mean=("Recall_pos", "mean"), Recall_std=("Recall_pos", "std"),
        ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_std=("ROC_AUC", "std"),
        PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_std=("PR_AUC", "std"),
    ).reset_index()
    q_summary.to_csv(MET / "e5_deep_quality_summary.csv", index=False, encoding="utf-8-sig")
    print("[done] deep quality")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "quality", "all"], default="main")
    args = ap.parse_args()
    if args.stage in ("main", "all"):
        run_main()
    if args.stage in ("quality", "all"):
        run_quality_deep()
