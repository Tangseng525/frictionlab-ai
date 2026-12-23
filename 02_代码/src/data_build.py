# -*- coding: utf-8 -*-
"""数据工程：原始 CSV 去重、v5 标签对齐、重采样事件窗、特征提取与审计产物。

用法：
    python src/data_build.py                 # 复用现有 data/raw 与 labels_v5.csv，生成数据集/特征/审计
    python src/data_build.py --recompute-labels  # 调用 friction_plain.exe 全量重算 v5 标签

注意：以下步骤会改写 ``data/labels_v5.csv``：
- 不带 ``--recompute-labels``：读取现有标签后对齐 ``id`` / ``file_name_local`` 并**重写**该文件（不改变 μ 等规则列口径）；
- 带 ``--recompute-labels``：调用 v5 C 核心**全量重算并覆盖** ``data/labels_v5.csv``（需要原始竞赛程序）。

解析失败的单条 CSV 会在审计 JSON 中显式记录（``parse_failure_count`` / ``parse_failures``），
不再以零填充混入 dataset/features/windows。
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
from core.preprocess import (FS, WIN_LEN, derive_quality, process_one,  # noqa: E402,F401
                             QUALITY_CV_THR, QUALITY_SPIKE_THR, QUALITY_N_STEADY_THR)
from features import FEATURE_VERSION  # noqa: E402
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
FEATURE_META_PATH = DATA / "feature_meta.json"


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
    # 按输出行序与清单对齐，并用原始文件名做校验（v5 相对路径为 Windows 风格，跨平台取基名）
    out_names = [str(p).replace("\\", "/").rsplit("/", 1)[-1] for p in lab["相对路径"].astype(str)]
    if out_names != manifest["source_name"].astype(str).tolist():
        # 行序不一致时按文件名+顺序匹配
        lab["_name"] = out_names
        lab["_rank"] = lab.groupby("_name").cumcount()
        manifest2 = manifest.copy()
        manifest2["_rank"] = manifest2.groupby("source_name").cumcount()
        lab = manifest2[["id", "source_name", "_rank"]].merge(
            lab, left_on=["source_name", "_rank"], right_on=["_name", "_rank"], how="left")
    if len(lab) != len(manifest):
        raise RuntimeError(f"标签合并后行数 {len(lab)} != 清单行数 {len(manifest)}")
    if not manifest["id"].is_unique:
        raise RuntimeError("清单 id 不唯一")
    lab["id"] = manifest["id"].values
    lab["file_name_local"] = manifest["file_name"].values
    if not lab["id"].is_unique:
        raise RuntimeError("标签合并后 id 不唯一")
    lab.to_csv(labels_path, index=False, encoding="utf-8-sig")
    return lab


def audit_and_figures(dataset: pd.DataFrame, manifest: pd.DataFrame, src_root: Path,
                      parse_failures: list | None = None) -> None:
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
        "parse_failure_count": int(len(parse_failures or [])),
        "parse_failures": list(parse_failures or []),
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
    ap = argparse.ArgumentParser(
        description="生成 dataset/features/windows 与审计产物；注意默认会重写 data/labels_v5.csv 的 id/file_name_local 列。")
    ap.add_argument("--src", type=str, default=os.environ.get("FRICTION_SRC", str(DEFAULT_SRC)))
    ap.add_argument("--recompute-labels", action="store_true",
                    help="调用 friction_plain.exe --list 全量重算并覆盖 data/labels_v5.csv")
    ap.add_argument("--cv-thr", type=float, default=QUALITY_CV_THR)
    ap.add_argument("--spike-thr", type=float, default=QUALITY_SPIKE_THR)
    ap.add_argument("--n-steady-thr", type=int, default=QUALITY_N_STEADY_THR)
    args = ap.parse_args()
    src_root = Path(args.src)
    manifest = prepare_raw(src_root / "_验证数据")
    labels = run_v5_labels(src_root, manifest, recompute=args.recompute_labels)

    # 合并清单与标签，并断言行数匹配 / id 唯一
    if not manifest["id"].is_unique:
        raise RuntimeError("raw_manifest 中 id 不唯一")
    df = labels.copy()
    if len(df) != len(manifest):
        raise RuntimeError(f"标签与清单行数不一致: {len(df)} != {len(manifest)}")
    df["source_name"] = manifest["source_name"].values
    df["source_rel_path"] = manifest["source_rel_path"].values
    df["sha256"] = manifest["sha256"].values
    if not df["id"].is_unique:
        raise RuntimeError("标签与清单合并后 id 不唯一")

    windows = {k: [] for k in ("force", "ax", "ay", "az", "gx", "gy", "gz", "temp")}
    ch_masks, valids, steadies, feat_rows, scalar_rows = [], [], [], [], []
    parse_failures = []
    failed_ids = []
    for i, row in df.iterrows():
        fn = manifest.loc[manifest["id"] == row["id"], "file_name"].iloc[0]
        try:
            raw = read_sensor_csv(RAW / fn)
            win, chm, val, std, feats, scal = process_one(raw, row)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            print(f"[warn] {fn} 解析失败，已从训练集中排除: {reason}")
            parse_failures.append({"id": str(row["id"]), "file_name": fn, "reason": reason})
            failed_ids.append(str(row["id"]))
            continue
        for k in windows:
            windows[k].append(win[k])
        ch_masks.append(chm)
        valids.append(val)
        steadies.append(std)
        feat_rows.append(feats)
        scalar_rows.append(scal)

    if failed_ids:
        df = df.loc[~df["id"].astype(str).isin(failed_ids)].reset_index(drop=True)
    if not (len(df) == len(feat_rows) == len(ch_masks) == len(scalar_rows)):
        raise RuntimeError("解析后 dataset 与特征/窗口数量不一致")

    df = derive_quality(df, cv_thr=args.cv_thr, spike_thr=args.spike_thr, n_steady_thr=args.n_steady_thr)
    scal_df = pd.DataFrame(scalar_rows)
    df = pd.concat([df, scal_df], axis=1)
    df.to_csv(DATA / "dataset.csv", index=False, encoding="utf-8-sig")

    feat_df = pd.DataFrame(feat_rows)
    feat_df.insert(0, "id", df["id"].values)
    if not feat_df["id"].is_unique or len(feat_df) != len(df):
        raise RuntimeError("特征表 id 不唯一或行数不匹配")
    feat_df.to_csv(DATA / "features.csv", index=False, encoding="utf-8-sig")
    feature_cols = [c for c in feat_df.columns if c != "id"]
    FEATURE_META_PATH.write_text(json.dumps({
        "feature_version": FEATURE_VERSION,
        "n_features": len(feature_cols),
        "columns": feature_cols,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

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
    audit_and_figures(df, manifest, src_root, parse_failures=parse_failures)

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
