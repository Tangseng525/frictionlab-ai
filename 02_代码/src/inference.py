# -*- coding: utf-8 -*-
"""推理封装：供 Streamlit 工作台与脚本调用。"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

import joblib
import numpy as np
import pandas as pd

try:
    import torch
    _HAS_TORCH = True
except Exception:  # 无 PyTorch 环境（如轻量打包版）改用 ONNX Runtime
    torch = None
    _HAS_TORCH = False

try:
    import onnxruntime as ort
    _HAS_ORT = True
except Exception:
    ort = None
    _HAS_ORT = False

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.paths import DATA, MODELS, OUT  # noqa: E402
from core.preprocess import estimate_baseline_upload, process_one  # noqa: E402
from core.rules import load_ensemble_weights  # noqa: E402
from features import FEATURE_VERSION  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402
# 动态导入 pgap_net（含 torch）：避免 PyInstaller 在无 PyTorch 打包版中静态分析整条训练依赖链
SteadySegNet = None
if _HAS_TORCH:
    import importlib
    SteadySegNet = importlib.import_module("pgap_net").SteadySegNet

CH_NAMES = ["force", "ax", "ay", "az", "gx", "gy", "gz", "temp"]

# 兼容旧调用名：基线启发式统一来自 core.preprocess
estimate_baseline = estimate_baseline_upload


class InferenceEngine:
    def __init__(self, progress_cb: Optional[Callable[[str], None]] = None, compute_contrib: bool = False):
        def tick(msg: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(msg)
                except Exception:
                    pass

        tick("读取数据集与 96 维特征表…")
        self.feat_df = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
        self.ds_df = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
        self.feature_cols = [c for c in self.feat_df.columns if c != "id"]
        self.feature_meta = self._load_feature_meta()
        self.feature_version = self.feature_meta.get("feature_version", FEATURE_VERSION)
        self._validate_feature_table()
        self.compute_contrib = bool(compute_contrib)
        self.feat_median = self.feat_df[self.feature_cols].astype(float).median() if self.compute_contrib else None
        self.ensemble_weights = load_ensemble_weights()
        tick("加载经典/物理模型（Physics-Huber、GBR-Huber、RandomForest）…")
        self.huber = joblib.load(MODELS / "physics_huber.joblib")
        self.gbr = joblib.load(MODELS / "gbr_huber.joblib")
        self.rf = joblib.load(MODELS / "rf_regressor.joblib")
        self.rf_q = joblib.load(MODELS / "rf_quality.joblib")
        for name, obj in (("physics_huber", self.huber), ("gbr_huber", self.gbr),
                          ("rf_regressor", self.rf), ("rf_quality", self.rf_q)):
            self._validate_model_schema(name, obj)
        tick("加载 PGAP-Net 5 折模型…")
        self._lock = threading.Lock()
        self.pgap_models = []
        self.pgap_onnx = []
        self.pgap_backend = "none"
        if _HAS_TORCH:
            for k in range(5):
                p = MODELS / f"pgap_seed42_fold{k}.pt"
                if p.exists():
                    tick(f"加载 PGAP-Net 第 {k + 1}/5 折…")
                    # 检查点仅包含张量/列表/基础类型，使用 weights_only=True 安全加载
                    ck = torch.load(p, map_location="cpu", weights_only=True)
                    model = SteadySegNet()
                    model.load_state_dict(ck["state_dict"])
                    model.eval()
                    self.pgap_models.append((model, ck))
            if self.pgap_models:
                self.pgap_backend = "torch"
        if not self.pgap_models and _HAS_ORT:
            norm_f = MODELS / "pgap_norm.json"
            if norm_f.exists():
                norms = json.loads(norm_f.read_text(encoding="utf-8"))
                for k in range(5):
                    onx = MODELS / f"pgap_seed42_fold{k}.onnx"
                    if onx.exists() and str(k) in norms:
                        tick(f"加载 PGAP-Net ONNX 第 {k + 1}/5 折…")
                        sess = ort.InferenceSession(str(onx), providers=["CPUExecutionProvider"])
                        self.pgap_onnx.append((sess, norms[str(k)]))
                if self.pgap_onnx:
                    self.pgap_backend = "onnx"
        tick("加载特征重要性与解释配置…")
        self.top_features = []
        if self.compute_contrib:
            try:
                imp = pd.read_csv(OUT / "metrics" / "feature_importance_rf.csv")
                self.top_features = imp["feature"].head(10).tolist()
            except Exception:
                self.top_features = []
        tick("模型与数据加载完成")

    def _load_feature_meta(self) -> Dict:
        """读取特征口径元数据（data/ 优先，退回 outputs/models/）；缺失时返回空字典优雅降级。"""
        for p in (DATA / "feature_meta.json", MODELS / "feature_meta.json"):
            try:
                if p.exists():
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
            except Exception:
                continue
        return {}

    def _validate_feature_table(self) -> None:
        if not self.feature_meta:
            return
        meta_cols = list(self.feature_meta.get("columns", []) or [])
        if meta_cols and meta_cols != self.feature_cols:
            raise ValueError(
                f"features.csv 列与 feature_meta.json 不一致（版本 {self.feature_meta.get('feature_version')}）："
                f"表格 {len(self.feature_cols)} 列 vs 元数据 {len(meta_cols)} 列")
        ver = self.feature_meta.get("feature_version")
        if ver is not None and ver != FEATURE_VERSION:
            raise ValueError(f"特征口径版本不一致：feature_meta={ver} vs 代码 FEATURE_VERSION={FEATURE_VERSION}")

    def _validate_model_schema(self, name: str, obj: Dict) -> None:
        """校验模型工件特征列与 feature_version；旧工件缺少字段时兼容放行。"""
        if not isinstance(obj, dict):
            return
        for key in ("features", "columns"):
            cols = obj.get(key)
            if cols is None:
                continue
            missing = [c for c in cols if c not in self.feature_cols]
            if missing:
                raise ValueError(f"{name} 模型特征列缺失于 features.csv：{missing[:5]}")
            if len(set(cols)) != len(cols):
                raise ValueError(f"{name} 模型特征清单存在重复列")
        ver = obj.get("feature_version")
        if ver is not None and ver != self.feature_version:
            raise ValueError(f"{name} feature_version={ver} 与当前特征版本 {self.feature_version} 不一致")

    def _deploy(self, obj, X):
        model = obj["model"]
        if _HAS_TORCH and isinstance(model, torch.nn.Module):
            model.eval()
        return np.asarray(model.predict(X), dtype=float).ravel()

    def predict(self, raw: Dict[str, np.ndarray], known_id: Optional[str] = None,
                known_baseline: Optional[float] = None, normal_force: float = 3.85) -> Dict:
        # 桌面端在工作线程中调用推理；加锁保证多线程下同一引擎实例的顺序访问
        with self._lock:
            return self._predict_impl(raw, known_id, known_baseline, normal_force)

    def _predict_impl(self, raw: Dict[str, np.ndarray], known_id: Optional[str] = None,
                      known_baseline: Optional[float] = None, normal_force: float = 3.85) -> Dict:
        N = float(normal_force)
        t = raw["t"].astype(float)
        dt = float(np.median(np.diff(t)))
        if known_baseline is not None and np.isfinite(known_baseline):
            b = float(known_baseline)
        else:
            b = estimate_baseline_upload(raw["F"].astype(float), dt)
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
        w_ph = float(self.ensemble_weights["physics_huber"])
        w_gb = float(self.ensemble_weights["gbr_huber"])
        p_ens = w_ph * p_huber + w_gb * p_gbr
        qprob_rf = float(self.rf_q["model"].predict_proba(Xrow[self.rf_q["features"]].values)[0, 1])

        # 局部置换敏感度默认关闭（显式 compute_contrib=True 才计算；每次推理 Top10 置换代价高且界面未消费）
        contrib = {}
        if self.compute_contrib and self.top_features:
            base_pred = p_ens
            median = self.feat_median if self.feat_median is not None else Xrow.iloc[0]
            for f in self.top_features:
                if f not in fdict:
                    continue
                Xp = Xrow.copy()
                Xp.loc[:, f] = float(median.get(f, 0.0))
                ph = float(self._deploy(self.huber, Xp[self.huber["features"]].values)[0]) if f in self.huber["features"] else p_huber
                pg = float(self._deploy(self.gbr, Xp[self.gbr["features"]].values)[0])
                contrib[f] = base_pred - (w_ph * ph + w_gb * pg)

        # PGAP-Net 5 折集成推理
        pgap_mu, pgap_alpha, pgap_q = float("nan"), None, float("nan")
        if self.pgap_models or self.pgap_onnx:
            x = np.stack([win[k] for k in CH_NAMES], axis=0).astype(np.float32)[None]  # (1,8,T)
            fp = win["force"].astype(np.float32)[None]
            ctx = np.concatenate([
                chm.astype(np.float32), [dt, np.log1p(scal["duration_s"]), N, scal["fs_eff"], scal["valid_frac"]]
            ]).astype(np.float32)[None]
            mus, alphas, qs = [], [], []
            if self.pgap_models:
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
            else:
                for sess, nm in self.pgap_onnx:
                    xm = np.array(nm["x_mean"], dtype=np.float32)[None, :, None]
                    xs = np.array(nm["x_std"], dtype=np.float32)[None, :, None]
                    cm = np.array(nm["c_mean"], dtype=np.float32)[None, :]
                    cs = np.array(nm["c_std"], dtype=np.float32)[None, :]
                    xn = np.clip((x - xm) / xs, -6, 6).astype(np.float32)
                    cn = np.clip((ctx - cm) / cs, -6, 6).astype(np.float32)
                    a2, q2 = sess.run(["alpha", "qlogit"], {"x": xn, "ctx": cn})
                    a2 = np.asarray(a2, dtype=np.float32)
                    mu_i = float((a2 * fp).sum())
                    mus.append(mu_i); alphas.append(a2[0])
                    qs.append(float(1.0 / (1.0 + np.exp(-float(np.asarray(q2).ravel()[0])))))
            pgap_mu = float(np.mean(mus))
            pgap_alpha = np.mean(alphas, axis=0)
            pgap_q = float(np.mean(qs))

        out = {
            "baseline": b, "dt": dt, "duration": float(scal["duration_s"]), "n_points": int(scal["n_points"]),
            "window": win, "alpha": pgap_alpha, "force_phys": win["force"],
            "pred_huber": p_huber, "pred_gbr": p_gbr, "pred_rf": p_rf, "pred_ensemble": p_ens,
            "ensemble_weights": dict(self.ensemble_weights),
            "pred_pgap": pgap_mu, "quality_prob_rf": qprob_rf, "quality_prob_pgap": pgap_q,
            "quality_prob": float(0.5 * qprob_rf + 0.5 * (pgap_q if np.isfinite(pgap_q) else qprob_rf)),
            "features": fdict, "contrib": contrib,
        }
        return out
