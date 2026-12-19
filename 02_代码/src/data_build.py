# -*- coding: utf-8 -*-
"""数据工程：原始 CSV 去重、v5 标签对齐、重采样事件窗、特征提取与审计产物。

用法：
    python src/data_build.py                 # 若 data/raw 已存在则复用，否则从原始数据目录复制
    python src/data_build.py --recompute-labels
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_features  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]          # 02_代码
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "outputs"
AUDIT = OUT / "audit"
FIG = OUT / "figures"
for d in (DATA, RAW, OUT, AUDIT, FIG):
    d.mkdir(parents=True, exist_ok=True)

DEFAULT_SRC = Path(r"D:\大学生物理创新实验大赛（金属与冰的摩擦系数测量）\03_数据处理程序\03-04_修订版")
WIN_LEN = 192  # 全记录时间归一化重采样点数（典型 20 s 记录 ≈ 10 Hz）
FS = 10.0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_raw(src_valid: Path) -> pd.DataFrame:
    """扫描原始验证数据目录，按 SHA256 去重并复制唯一文件到 data/raw/{id}.csv。"""
    manifest_path = RAW / "raw_manifest.csv"
    if manifest_path.exists():
        m = pd.read_csv(manifest_path, dtype={"id": str})
        if len(m) > 0 and all((RAW / fn).exists() for fn in m["file_name"]):
            print(f"[raw] 复用已有去重清单: {len(m)} 条")
            return m

    files = sorted(src_valid.rglob("*.csv"))
    print(f"[raw] 扫描到 {len(files)} 个 CSV")
    groups: Dict[str, List[Path]] = {}
    for p in files:
        groups.setdefault(sha256_file(p), []).append(p)
    reps = []
    for h, ps in groups.items():
        # 优先选不在“新建文件夹”里的、路径更短的副本作为代表
        ps_sorted = sorted(ps, key=lambda q: (0 if "新建文件夹" not in str(q) else 1, len(str(q)), str(q)))
        reps.append((h, ps_sorted[0], len(ps)))
    reps.sort(key=lambda x: str(x[1]))
    rows = []
    for i, (h, p, cnt) in enumerate(reps):
        fn = f"{i:03d}.csv"
        shutil.copy2(p, RAW / fn)
        rows.append({
            "id": f"{i:03d}",
            "file_name": fn,
            "source_name": p.name,
            "source_rel_path": str(p.relative_to(src_valid)),
            "sha256": h,
            "duplicate_count": cnt,
        })
    m = pd.DataFrame(rows)
    m.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    print(f"[raw] SHA256 去重后 {len(m)} 条唯一波形，已复制到 {RAW}")
    return m


def run_v5_labels(src_root: Path, manifest: pd.DataFrame, recompute: bool = False) -> pd.DataFrame:
    """调用最新 v5 C 核心（friction_plain.exe --list）批量重算标签。"""
    labels_path = DATA / "labels_v5.csv"
    exe = src_root / "bin" / "friction_plain.exe"
    if recompute or not labels_path.exists():
        if not exe.exists():
            raise FileNotFoundError(f"找不到 v5 核心: {exe}；请确认 --src 或保留已有 labels_v5.csv")
        # 注意：v5 核心会从“原始文件名”推断实验族/工况码，必须传入保留原始文件名的源路径
        valid_dir = src_root / "_验证数据"
        listfile = DATA / "_v5_manifest.txt"
        with open(listfile, "w", encoding="utf-8") as f:
            for rel in manifest["source_rel_path"]:
                f.write(str((valid_dir / rel).resolve()) + "\n")
        r = subprocess.run([str(exe), "--list", str(listfile), "--out", str(labels_path)],
                           cwd=str(src_root), capture_output=True)
        if r.returncode != 0 or not labels_path.exists():
            raise RuntimeError(f"v5 核心运行失败 rc={r.returncode}: {r.stderr[:300]!r}")
        print(f"[labels] v5 核心重算完成: {labels_path}")
    lab = pd.read_csv(labels_path, encoding="utf-8-sig")
    if len(lab) != len(manifest):
        raise RuntimeError(f"标签行数 {len(lab)} != 清单行数 {len(manifest)}")
    lab = lab.reset_index(drop=True)
    # 按输出行序与清单对齐，并用原始文件名做校验
    out_names = [Path(str(p)).name for p in lab["相对路径"].astype(str)]
    if out_names != manifest["source_name"].astype(str).tolist():
        # 行序不一致时按文件名+顺序匹配
        lab["_name"] = out_names
        lab["_rank"] = lab.groupby("_name").cumcount()
        manifest2 = manifest.copy()
        manifest2["_rank"] = manifest2.groupby("source_name").cumcount()
        lab = manifest2[["id", "source_name", "_rank"]].merge(
            lab, left_on=["source_name", "_rank"], right_on=["_name", "_rank"], how="left")
    lab["id"] = manifest["id"].values
    lab["file_name_local"] = manifest["file_name"].values
    lab.to_csv(labels_path, index=False, encoding="utf-8-sig")
    return lab


def _robust_baseline(F: np.ndarray, dt: float) -> tuple:
    """在力信号中找最平稳的 0.6 s 窗作为基线，返回 (baseline, noise_sigma)。"""
    n = len(F)
    win = max(3, int(round(0.6 / max(dt, 1e-6))))
    win = min(win, n)
    best_i, best_std = 0, float("inf")
    for i in range(0, n - win + 1):
        seg = F[i:i + win]
        sd = float(np.std(seg, ddof=1)) if win > 1 else 0.0
        if sd < best_std:
            best_std, best_i = sd, i
    seg = F[best_i:best_i + win]
    b = float(np.median(seg))
    mad = float(np.median(np.abs(seg - b)))
    noise = 1.4826 * mad
    if noise <= 1e-9:
        noise = best_std if best_std > 0 else 1e-4
    return b, noise


def _interp_grid(vals: np.ndarray, t: np.ndarray, grid: np.ndarray, edge: str = "zero") -> np.ndarray:
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.zeros_like(grid, dtype=np.float32)
    v = vals[ok]
    tt = t[ok]
    if edge == "nearest":
        return np.interp(grid, tt, v).astype(np.float32)
    return np.interp(grid, tt, v, left=0.0, right=0.0).astype(np.float32)


def process_one(raw: Dict[str, np.ndarray], label: pd.Series) -> tuple:
    """单条记录：基线/符号归一化、全记录时间归一化重采样、稳态掩码、特征。

    采用“整条记录 → 固定长度重采样”而非按起点裁剪：一条记录可能包含多次牵引，
    整记录重采样可覆盖任意位置的稳态平台，避免事件起点误判导致平台落在窗外。
    """
    t = raw["t"].astype(np.float64)
    F = raw["F"].astype(np.float64)
    dt = float(np.median(np.diff(t)))
    N = float(label.get("正压力N", 3.85))
    if not np.isfinite(N) or N <= 0:
        N = 3.85
    b_auto, noise = _robust_baseline(F, dt)
    noise = max(float(noise), 1e-4)  # 噪声下限，避免除零/极端 SNR
    # 优先使用 v5 测量管线给出的基线（仅作信号预处理参数，不使用目标 μ 信息）
    b = float(label.get("基线F_N", b_auto))
    if not np.isfinite(b):
        b = b_auto
    dev = F - b
    peak_idx = int(np.argmax(np.abs(dev)))
    sign = 1.0 if dev[peak_idx] >= 0 else -1.0
    y = sign * dev  # 扣基线并统一为正向拉力，单位 N

    dur = float(t[-1] - t[0])
    grid = t[0] + np.linspace(0.0, dur, WIN_LEN)
    fs_eff = (WIN_LEN - 1) / max(dur, 1e-9)
    valid = np.ones(WIN_LEN, dtype=np.float32)

    window = {
        "force": _interp_grid(y / N, t, grid, edge="zero"),
        "ax": _interp_grid(raw["ax"], t, grid, edge="zero"),
        "ay": _interp_grid(raw["ay"], t, grid, edge="zero"),
        "az": _interp_grid(raw["az"], t, grid, edge="zero"),
        "gx": _interp_grid(raw["gx"], t, grid, edge="zero"),
        "gy": _interp_grid(raw["gy"], t, grid, edge="zero"),
        "gz": _interp_grid(raw["gz"], t, grid, edge="zero"),
        "temp": _interp_grid(raw["T"], t, grid, edge="nearest"),
    }
    ch_mask = np.array([
        float(np.isfinite(raw["F"]).any()),
        float(np.isfinite(raw["ax"]).any()), float(np.isfinite(raw["ay"]).any()), float(np.isfinite(raw["az"]).any()),
        float(np.isfinite(raw["gx"]).any()), float(np.isfinite(raw["gy"]).any()), float(np.isfinite(raw["gz"]).any()),
        float(np.isfinite(raw["T"]).any()),
    ], dtype=np.float32)

    # 仅用于评估的稳态区间掩码（不进入模型输入）
    steady = np.zeros(WIN_LEN, dtype=np.uint8)
    s0, s1 = label.get("稳态起点_s", np.nan), label.get("稳态终点_s", np.nan)
    if np.isfinite(s0) and np.isfinite(s1) and s1 > s0:
        steady[((grid >= s0 - 1e-9) & (grid <= s1 + 1e-9))] = 1

    rec = {"raw": raw, "y": y, "N": N, "baseline": b, "noise": noise, "dt": dt,
           "window": window, "fs_eff": fs_eff}
    feats = extract_features(rec)

    scalars = {
        "dt": dt,
        "n_points": int(len(t)),
        "duration_s": dur,
        "baseline_N": b,
        "noise_N": noise,
        "peak_time_s": float(t[peak_idx]),
        "fs_eff": float(fs_eff),
        "valid_frac": float(valid.mean()),
        "steady_overlap": float(steady.sum() * (dur / max(WIN_LEN - 1, 1)) / max(s1 - s0, 1e-9)) if (np.isfinite(s0) and np.isfinite(s1) and s1 > s0) else 0.0,
        "steady_mask_points": int(steady.sum()),
    }
    return window, ch_mask, valid, steady, feats, scalars


def derive_quality(df: pd.DataFrame, cv_thr: float = 0.30, spike_thr: float = 0.03,
                   n_steady_thr: int = 5) -> pd.DataFrame:
    """基于 v5 测量结果构造“可用/需复核”弱监督标签。"""
    flag = df["质量标记"].fillna("").astype(str)
    defect_keys = ["CV偏高", "尖峰偏多", "稀疏采样", "样本不足", "无稳态段", "超出合理范围", "无效", "失败"]
    defect = flag.apply(lambda s: any(k in s for k in defect_keys))
    mu_valid = pd.to_numeric(df["摩擦系数mu"], errors="coerce").notna()
    in_range = pd.to_numeric(df["mu在范围内"], errors="coerce").fillna(0) == 1
    cv = pd.to_numeric(df["CV原始"], errors="coerce").fillna(0.0)
    spike = pd.to_numeric(df["尖峰比例"], errors="coerce").fillna(0.0)
    nsteady = pd.to_numeric(df["稳态样本数"], errors="coerce").fillna(0)
    relaxed = pd.to_numeric(df["宽松稳态"], errors="coerce").fillna(0) == 1
    reasons = []
    for i in range(len(df)):
        rs = []
        if not mu_valid.iloc[i]:
            rs.append("mu无效")
        if not in_range.iloc[i]:
            rs.append("mu超范围")
        if defect.iloc[i]:
            rs.append("缺陷:" + flag.iloc[i])
        if bool(relaxed.iloc[i]):
            rs.append("宽松稳态")
        if cv.iloc[i] > cv_thr:
            rs.append("CV偏高")
        if spike.iloc[i] > spike_thr:
            rs.append("尖峰偏多")
        if nsteady.iloc[i] < n_steady_thr:
            rs.append("稳态点少")
        reasons.append(";".join(rs))
    df = df.copy()
    df["quality_label"] = (pd.Series(reasons) != "").astype(int)  # 1 = 需复核
    df["quality_reason"] = reasons
    return df


def audit_and_figures(dataset: pd.DataFrame, manifest: pd.DataFrame, src_root: Path) -> None:
    """保存审计 JSON/CSV 与数据概览图（图 2-1/2-2 等）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150

    mu = pd.to_numeric(dataset["摩擦系数mu"], errors="coerce")
    stats = {
        "raw_files_scanned": int(manifest["duplicate_count"].sum()),
        "unique_waveforms_sha256": int(len(manifest)),
        "unique_records_before_hash": 244,
        "mu_valid_count": int(mu.notna().sum()),
        "mu_stats": {k: float(v) for k, v in mu.describe().reindex(["count", "mean", "std", "min", "25%", "50%", "75%", "max"]).items()},
        "quality_label_counts": dataset["quality_label"].value_counts().to_dict(),
        "family_counts": dataset["实验族"].value_counts().to_dict(),
        "dt_counts": {str(round(float(k), 3)): int(v) for k, v in pd.Series(dataset["dt"]).round(3).value_counts().items()},
        "steady_overlap_positive": int((dataset["steady_mask_points"] > 0).sum()),
    }
    json.dump(stats, open(AUDIT / "data_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    dataset.to_csv(AUDIT / "dataset_audit.csv", index=False, encoding="utf-8-sig")

    # 图：数据漏斗
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    labels = ["原始CSV", "结果行去重", "SHA256独立波形", "μ有效", "质量可用"]
    vals = [int(manifest["duplicate_count"].sum()), 244, len(manifest), int(mu.notna().sum()),
            int((dataset["quality_label"] == 0).sum())]
    bars = ax.bar(labels, vals, color=["#1E40AF", "#3B82F6", "#60A5FA", "#D97706", "#0E9F8A"])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 3, str(v), ha="center", fontsize=9)
    ax.set_ylabel("样本数")
    ax.set_title("数据清洗漏斗（408 → 229）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_data_funnel.png")
    plt.close(fig)

    # 图：μ 分布
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(mu.dropna(), bins=24, color="#3B82F6", edgecolor="white")
    ax.axvline(float(mu.median()), color="#D97706", ls="--", lw=1.5, label=f"中位数={mu.median():.3f}")
    ax.set_xlabel("摩擦系数 μ")
    ax.set_ylabel("频数")
    ax.set_title("摩擦系数 μ 分布（v5 标签）")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mu_hist.png")
    plt.close(fig)

    # 图：实验族分布
    fam = dataset["实验族"].fillna("未知").value_counts()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(fam.index[::-1], fam.values[::-1], color="#1E40AF")
    for i, v in enumerate(fam.values[::-1]):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9)
    ax.set_xlabel("样本数")
    ax.set_title("实验族分布（去重后）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_family_counts.png")
    plt.close(fig)

    # 图：质量标签
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    cnt = dataset["quality_label"].value_counts().reindex([0, 1]).fillna(0)
    ax.pie([cnt[0], cnt[1]], labels=["可用", "需复核"], autopct="%1.1f%%",
           colors=["#0E9F8A", "#DC2626"], startangle=90)
    ax.set_title("信号质量弱监督标签分布")
    fig.tight_layout()
    fig.savefig(FIG / "fig_quality_dist.png")
    plt.close(fig)

    # 标签版本审计（若旧表存在）
    try:
        v2p = src_root / "_v2_all.csv"
        appp = src_root.parent / "03-05_摩擦系数APP" / "示例结果_全批.csv"
        if v2p.exists() and appp.exists():
            v2 = pd.read_csv(v2p, encoding="utf-8-sig").drop_duplicates().reset_index(drop=True)
            app = pd.read_csv(appp, encoding="utf-8-sig").drop_duplicates().reset_index(drop=True)
            a = pd.to_numeric(v2["摩擦系数mu"], errors="coerce")
            b = pd.to_numeric(app["摩擦系数mu"], errors="coerce")
            ok = (v2["质量标记"] == "OK") & (pd.to_numeric(app["mu在范围内"], errors="coerce") == 1) & a.notna() & b.notna()
            diff = (a[ok] - b[ok]).astype(float)
            mean = (a[ok].astype(float) + b[ok].astype(float)) / 2
            ver = {
                "v2_unique_rows": int(len(v2)), "v2_OK": int((v2["质量标记"] == "OK").sum()),
                "app_valid": int((pd.to_numeric(app["mu在范围内"], errors="coerce") == 1).sum()),
                "overlap": int(ok.sum()),
                "pearson_r": float(np.corrcoef(a[ok].astype(float), b[ok].astype(float))[0, 1]),
                "mae": float(np.mean(np.abs(diff))), "median_abs_diff": float(np.median(np.abs(diff))),
            }
            json.dump(ver, open(AUDIT / "label_version_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            ax.scatter(mean, diff, s=14, alpha=0.65, color="#3B82F6", edgecolors="none")
            ax.axhline(float(diff.mean()), color="#D97706", ls="--", lw=1.4)
            ax.axhline(float(diff.mean()) + 1.96 * float(diff.std()), color="#DC2626", ls=":", lw=1.1)
            ax.axhline(float(diff.mean()) - 1.96 * float(diff.std()), color="#DC2626", ls=":", lw=1.1)
            ax.set_xlabel("两版本均值 (μ_v2 + μ_app)/2")
            ax.set_ylabel("差值 μ_v2 − μ_app")
            ax.set_title("标签版本一致性 Bland–Altman 图")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(FIG / "fig_label_bland_altman.png")
            plt.close(fig)
    except Exception as e:  # 审计图失败不影响主流程
        print("[warn] 标签版本审计失败:", e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default=os.environ.get("FRICTION_SRC", str(DEFAULT_SRC)))
    ap.add_argument("--recompute-labels", action="store_true")
    ap.add_argument("--cv-thr", type=float, default=0.30)
    ap.add_argument("--spike-thr", type=float, default=0.03)
    ap.add_argument("--n-steady-thr", type=int, default=5)
    args = ap.parse_args()
    src_root = Path(args.src)
    manifest = prepare_raw(src_root / "_验证数据")
    labels = run_v5_labels(src_root, manifest, recompute=args.recompute_labels)

    # 合并清单与标签
    df = labels.copy()
    df["source_name"] = manifest["source_name"].values
    df["source_rel_path"] = manifest["source_rel_path"].values
    df["sha256"] = manifest["sha256"].values

    windows = {k: [] for k in ("force", "ax", "ay", "az", "gx", "gy", "gz", "temp")}
    ch_masks, valids, steadies, feat_rows, scalar_rows = [], [], [], [], []
    for i, row in df.iterrows():
        fn = manifest.loc[manifest["id"] == row["id"], "file_name"].iloc[0]
        try:
            raw = read_sensor_csv(RAW / fn)
            win, chm, val, std, feats, scal = process_one(raw, row)
        except Exception as e:
            print(f"[warn] {fn} 解析失败: {e}")
            raw = None
            win = {k: np.zeros(WIN_LEN, dtype=np.float32) for k in windows}
            chm = np.zeros(8, dtype=np.float32)
            val = np.zeros(WIN_LEN, dtype=np.float32)
            std = np.zeros(WIN_LEN, dtype=np.uint8)
            feats = {}
            scal = {"dt": np.nan, "n_points": 0, "duration_s": np.nan, "baseline_N": np.nan,
                    "noise_N": np.nan, "peak_time_s": np.nan, "fs_eff": np.nan,
                    "valid_frac": 0.0, "steady_overlap": 0.0, "steady_mask_points": 0}
        for k in windows:
            windows[k].append(win[k])
        ch_masks.append(chm)
        valids.append(val)
        steadies.append(std)
        feat_rows.append(feats)
        scalar_rows.append(scal)

    df = derive_quality(df, cv_thr=args.cv_thr, spike_thr=args.spike_thr, n_steady_thr=args.n_steady_thr)
    scal_df = pd.DataFrame(scalar_rows)
    df = pd.concat([df, scal_df], axis=1)
    df.to_csv(DATA / "dataset.csv", index=False, encoding="utf-8-sig")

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
    audit_and_figures(df, manifest, src_root)

    mu = pd.to_numeric(df["摩擦系数mu"], errors="coerce")
    print("=" * 60)
    print(f"唯一波形: {len(df)} | μ有效: {mu.notna().sum()} | 质量需复核: {int(df['quality_label'].sum())} ({df['quality_label'].mean()*100:.1f}%)")
    print(f"μ: mean={mu.mean():.4f} std={mu.std():.4f} min={mu.min():.4f} median={mu.median():.4f} max={mu.max():.4f}")
    print("实验族(唯一波形):"); print(df["实验族"].value_counts().to_string())
    print("质量原因示例:", df.loc[df["quality_label"] == 1, "quality_reason"].head(8).tolist())
    print(f"重采样网格覆盖到 v5 稳态区间: {(df['steady_mask_points'] > 0).sum()}/{len(df)}")
    print(f"特征维度: {feat_df.shape[1] - 1}")
    print("=" * 60)


if __name__ == "__main__":
    main()
