# -*- coding: utf-8 -*-
"""推理封装：供 Streamlit 工作台与脚本调用。"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = OUT / "models"
sys.path.insert(0, str(SRC))

from data_build import process_one  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402
from pgap_net import SteadySegNet  # noqa: E402

CH_NAMES = ["force", "ax", "ay", "az", "gx", "gy", "gz", "temp"]


def estimate_baseline(F: np.ndarray, dt: float) -> float:
    """上传新文件时的基线估计：优先起始静息，其次末端静息，否则低方差窗。"""
    n = len(F)
    wn = max(3, int(round(0.6 / max(dt, 1e-6))))
    wn = min(wn, max(3, n // 2))
    wn = min(wn, n)
    sd0 = float(np.std(F[:wn], ddof=1)) if wn > 1 else 0.0
    sd1 = float(np.std(F[-wn:], ddof=1)) if wn > 1 else 0.0
    sds = [float(np.std(F[j:j + wn], ddof=1)) if wn > 1 else 0.0 for j in range(0, n - wn + 1)]
    noise = min(sds)
    quiet_lim = max(3.0 * noise, 0.08)
    if sd0 <= quiet_lim:
        return float(np.median(F[:wn]))
    if sd1 <= quiet_lim:
        return float(np.median(F[-wn:]))
    bi = int(np.argmin(sds))
    return float(np.mean(F[bi:bi + wn]))


class InferenceEngine:
    def __init__(self):
        self.feat_df = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
        self.ds_df = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
        self.feature_cols = [c for c in self.feat_df.columns if c != "id"]
        self.feat_median = self.feat_df[self.feature_cols].astype(float).median()
        self.huber = joblib.load(MODELS / "physics_huber.joblib")
        self.gbr = joblib.load(MODELS / "gbr_huber.joblib")
        self.rf = joblib.load(MODELS / "rf_regressor.joblib")
        self.rf_q = joblib.load(MODELS / "rf_quality.joblib")
        self.pgap_models = []
        for k in range(5):
            p = MODELS / f"pgap_seed42_fold{k}.pt"
            if p.exists():
                ck = torch.load(p, map_location="cpu", weights_only=False)
                model = SteadySegNet()
                model.load_state_dict(ck["state_dict"])
                model.eval()
                self.pgap_models.append((model, ck))
        try:
            imp = pd.read_csv(OUT / "metrics" / "feature_importance_rf.csv")
            self.top_features = imp["feature"].head(10).tolist()
        except Exception:
            self.top_features = []

    def _deploy(self, obj, X):
        model = obj["model"]
        if isinstance(model, torch.nn.Module):
            model.eval()
        return np.asarray(model.predict(X), dtype=float).ravel()

    def predict(self, raw: Dict[str, np.ndarray], known_id: Optional[str] = None,
                known_baseline: Optional[float] = None, normal_force: float = 3.85) -> Dict:
        N = float(normal_force)
        t = raw["t"].astype(float)
        dt = float(np.median(np.diff(t)))
        if known_baseline is not None and np.isfinite(known_baseline):
            b = float(known_baseline)
        else:
            b = estimate_baseline(raw["F"].astype(float), dt)
        label = pd.Series({"基线F_N": b, "正压力N": N, "稳态起点_s": np.nan, "稳态终点_s": np.nan})
        win, chm, val, _, feats, scal = process_one(raw, label)

        if known_id is not None and known_id in set(self.feat_df["id"]):
            frow = self.feat_df.loc[self.feat_df["id"] == known_id, self.feature_cols].iloc[0].astype(float)
            fdict = frow.to_dict()
        else:
            fdict = {c: float(feats.get(c, 0.0)) for c in self.feature_cols}
        Xrow = pd.DataFrame([fdict])[self.feature_cols].astype(float).fillna(0.0)

        p_huber = float(self._deploy(self.huber, Xrow[self.huber["features"]].values)[0])
        p_gbr = float(self._deploy(self.gbr, Xrow[self.gbr["features"]].values)[0])
        p_rf = float(self._deploy(self.rf, Xrow[self.rf["features"]].values)[0])
        p_ens = 0.6 * p_huber + 0.4 * p_gbr
        qprob_rf = float(self.rf_q["model"].predict_proba(Xrow[self.rf_q["features"]].values)[0, 1])

        # 局部置换敏感度（Top 特征在样本中改为训练中位数时集成预测的变化）
        base_pred = p_ens
        contrib = {}
        for f in self.top_features:
            if f not in fdict:
                continue
            Xp = Xrow.copy()
            Xp.loc[:, f] = float(self.feat_median.get(f, 0.0))
            ph = float(self._deploy(self.huber, Xp[self.huber["features"]].values)[0]) if f in self.huber["features"] else p_huber
            pg = float(self._deploy(self.gbr, Xp[self.gbr["features"]].values)[0])
            contrib[f] = base_pred - (0.6 * ph + 0.4 * pg)

        # PGAP-Net 5 折集成推理
        pgap_mu, pgap_alpha, pgap_q = float("nan"), None, float("nan")
        if self.pgap_models:
            x = np.stack([win[k] for k in CH_NAMES], axis=0).astype(np.float32)[None]  # (1,8,T)
            fp = win["force"].astype(np.float32)[None]
            ctx = np.concatenate([
                chm.astype(np.float32), [dt, np.log1p(scal["duration_s"]), N, scal["fs_eff"], scal["valid_frac"]]
            ]).astype(np.float32)[None]
            mus, alphas, qs = [], [], []
            with torch.no_grad():
                for model, ck in self.pgap_models:
                    xm = np.array(ck["x_mean"], dtype=np.float32)[None, :, None]
                    xs = np.array(ck["x_std"], dtype=np.float32)[None, :, None]
                    cm = np.array(ck["c_mean"], dtype=np.float32)[None, :]
                    cs = np.array(ck["c_std"], dtype=np.float32)[None, :]
                    xn = np.clip((x - xm) / xs, -6, 6).astype(np.float32)
                    cn = np.clip((ctx - cm) / cs, -6, 6).astype(np.float32)
                    logits, qlogit, alpha = model(torch.tensor(xn), torch.tensor(cn))
                    # 模型内池化用原始（未标准化）物理力，这里用 force_phys 重算以保持一致
                    mu_i = float((alpha * torch.tensor(fp)).sum(dim=1).item())
                    mus.append(mu_i); alphas.append(alpha.numpy()[0]); qs.append(float(torch.sigmoid(qlogit).item()))
            pgap_mu = float(np.mean(mus))
            pgap_alpha = np.mean(alphas, axis=0)
            pgap_q = float(np.mean(qs))

        out = {
            "baseline": b, "dt": dt, "duration": float(scal["duration_s"]), "n_points": int(scal["n_points"]),
            "window": win, "alpha": pgap_alpha, "force_phys": win["force"],
            "pred_huber": p_huber, "pred_gbr": p_gbr, "pred_rf": p_rf, "pred_ensemble": p_ens,
            "pred_pgap": pgap_mu, "quality_prob_rf": qprob_rf, "quality_prob_pgap": pgap_q,
            "quality_prob": float(0.5 * qprob_rf + 0.5 * (pgap_q if np.isfinite(pgap_q) else qprob_rf)),
            "features": fdict, "contrib": contrib,
        }
        return out
