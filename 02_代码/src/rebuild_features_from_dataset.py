# -*- coding: utf-8 -*-
"""用当前 CSV 解析器从 data/raw 重建 features.csv 与 windows.npz（dataset.csv 标签保持不变）。

用于修复历史表头解析问题（Z 轴被序列号前缀误判）后的特征重算，无需重新运行原始竞赛标签程序：
    python src/rebuild_features_from_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_build import DATA, RAW, WIN_LEN, process_one  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402


def main() -> None:
    df = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    keys = ("force", "ax", "ay", "az", "gx", "gy", "gz", "temp")
    windows = {k: [] for k in keys}
    ch_masks, valids, steadies, feat_rows, scalar_rows = [], [], [], [], []
    for _, row in df.iterrows():
        fn = f"{row['id']}.csv"
        raw = read_sensor_csv(RAW / fn)
        win, chm, val, std, feats, scal = process_one(raw, row)
        for k in keys:
            windows[k].append(win[k])
        ch_masks.append(chm)
        valids.append(val)
        steadies.append(std)
        feat_rows.append(feats)
        scalar_rows.append(scal)
    feat_df = pd.DataFrame(feat_rows)
    feat_df.insert(0, "id", df["id"].values)
    feat_df.to_csv(DATA / "features.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        DATA / "windows.npz",
        ids=df["id"].values.astype(str),
        force=np.stack(windows["force"]).astype(np.float32),
        ax=np.stack(windows["ax"]).astype(np.float32),
        ay=np.stack(windows["ay"]).astype(np.float32),
        az=np.stack(windows["az"]).astype(np.float32),
        gx=np.stack(windows["gx"]).astype(np.float32),
        gy=np.stack(windows["gy"]).astype(np.float32),
        gz=np.stack(windows["gz"]).astype(np.float32),
        temp=np.stack(windows["temp"]).astype(np.float32),
        chan_mask=np.stack(ch_masks).astype(np.float32),
        valid_mask=np.stack(valids).astype(np.float32),
        steady_mask=np.stack(steadies).astype(np.uint8),
    )
    print(f"[rebuild] waveforms={len(df)} features={feat_df.shape[1] - 1} window_len={WIN_LEN}")
    for c in ("acc_az_rms", "gyro_gz_rms", "acc_corr_max", "gyro_rms_max"):
        if c in feat_df.columns:
            v = feat_df[c].astype(float)
            print(f"  {c}: nonzero={(v != 0).sum()}/{len(v)} mean={v.mean():.4f} max={v.max():.4f}")


if __name__ == "__main__":
    main()
