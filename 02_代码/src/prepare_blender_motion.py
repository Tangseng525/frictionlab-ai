# -*- coding: utf-8 -*-
"""为 Blender 3D 影片准备运动学参数。

读取样例 CSV，调用既有 `motion3d.reconstruct_motion` 的名义位移/微动重建结果，
重采样为动画帧序列并写出 `outputs/blender/motion_<id>.json`，供 `blender_scene.py` 使用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
from io_utils import read_sensor_csv  # noqa: E402
from motion3d import reconstruct_motion  # noqa: E402


def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < 3:
        return x.copy()
    k = max(1, min(k, len(x)))
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")[:len(x)]


def prepare(sample_id: str = "020", n_frames: int = 150, fps: int = 30) -> Path:
    ds = pd.read_csv(ROOT / "data" / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    row = ds.loc[ds["id"] == sample_id].iloc[0]
    raw = read_sensor_csv(ROOT / "data" / "raw" / f"{sample_id}.csv")
    N = float(row["正压力N"]) if "正压力N" in row and np.isfinite(row["正压力N"]) else 3.85
    m = reconstruct_motion(raw, float(row["基线F_N"]), normal_force=N, n_frames=64)

    src_idx = np.arange(len(m["t"]), dtype=float)
    grid = np.linspace(0.0, len(m["t"]) - 1.0, n_frames)

    def itp(key: str) -> np.ndarray:
        return np.interp(grid, src_idx, np.asarray(m[key], dtype=float))

    progress = _smooth(itp("progress"), 9)
    pmin, pmax = float(progress.min()), float(progress.max())
    progress = (progress - pmin) / max(pmax - pmin, 1e-9)
    # 缓入缓出：保留数据推进趋势，同时让首尾更平顺
    ease = 0.65 * progress + 0.35 * (0.5 - 0.5 * np.cos(np.pi * progress))
    lift = _smooth(itp("lift"), 5)
    lateral = _smooth(itp("lateral"), 5)
    force = _smooth(itp("force_norm01"), 5)
    vel = np.gradient(ease) * fps
    vel = vel / max(float(np.max(np.abs(vel))), 1e-9)

    payload = {
        "sample_id": sample_id,
        "n_frames": n_frames,
        "fps": fps,
        "duration_s": float(m["t"][-1] - m["t"][0]),
        "mu_label": float(row["摩擦系数mu"]),
        "normal_force_N": N,
        "peak_force": float(np.max(m["f_norm"])),
        "max_lift": float(np.max(lift)),
        "progress": ease.round(6).tolist(),
        "progress_raw": progress.round(6).tolist(),
        "lift": lift.round(6).tolist(),
        "lateral": lateral.round(6).tolist(),
        "force_norm01": force.round(5).tolist(),
        "velocity": vel.round(5).tolist(),
    }
    out_dir = ROOT / "outputs" / "blender"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"motion_{sample_id}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("[saved]", out, "frames", n_frames, "fps", fps, "duration", round(payload["duration_s"], 2))
    return out


if __name__ == "__main__":
    sid = sys.argv[1] if len(sys.argv) > 1 else "020"
    prepare(sid)
