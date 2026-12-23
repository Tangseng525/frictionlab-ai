# -*- coding: utf-8 -*-
"""打包 FrictionLab AI 独立桌面应用（Windows onedir，onnxruntime 推理，无需安装 Python / PyTorch）。

用法：在 02_代码 目录执行 `python packaging/build_exe.py`
输出：dist/FrictionLabAI/FrictionLabAI.exe（含版本信息、图标、数据、模型与素材）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 打包版自检关键文件（相对 02_代码 或 dist/.../_internal/app）
REQUIRED_FILES = [
    "data/dataset.csv",
    "data/features.csv",
    "data/feature_meta.json",
    "data/windows.npz",
    "outputs/models/physics_huber.joblib",
    "outputs/models/gbr_huber.joblib",
    "outputs/models/rf_regressor.joblib",
    "outputs/models/rf_quality.joblib",
    "outputs/models/ensemble_weights.json",
    "outputs/models/pgap_seed42_fold0.onnx",
    "outputs/models/pgap_norm.json",
    "outputs/audit/data_audit.json",
    "outputs/metrics/results_summary.json",
    "outputs/metrics/classic_summary.json",
    "outputs/metrics/e1_all_models.csv",
    "outputs/metrics/e5_quality_summary.csv",
    "outputs/metrics/e3_attention_ablation.csv",
    "assets/ui/chevron_down.png",
    "assets/blender/poster.jpg",
]


def selftest(verbose: bool = True) -> int:
    """验证源码目录（以及已存在的 dist 打包目录）包含关键文件；全部存在返回 0。"""
    targets = [("source", ROOT)]
    for rel in ("dist/FrictionLabAI/_internal/app", "dist/FrictionLabAI/app"):
        cand = ROOT / rel
        if cand.exists():
            targets.append(("bundle", cand))
            break
    all_ok = True
    for label, base in targets:
        missing = [rel for rel in REQUIRED_FILES if not (base / rel).exists()]
        if verbose:
            status = "OK" if not missing else f"缺少 {len(missing)} 个文件"
            print(f"[selftest] {label}: {base} -> {status}")
            for rel in missing:
                print(f"  - {rel}")
        all_ok = all_ok and not missing
    return 0 if all_ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="仅检查关键数据/模型/指标文件是否存在")
    args_cli = ap.parse_args()
    if args_cli.selftest:
        sys.exit(selftest())
    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--windowed", "--onedir", "--name", "FrictionLabAI",
        "--icon", "assets/icons/logo.ico",
        "--version-file", "packaging/version_info.txt",
        "--paths", "src",
        "--exclude-module", "torch", "--exclude-module", "torchvision", "--exclude-module", "torchaudio",
        "--exclude-module", "matplotlib", "--exclude-module", "plotly", "--exclude-module", "seaborn",
        "--exclude-module", "streamlit", "--exclude-module", "shap", "--exclude-module", "numba",
        "--exclude-module", "llvmlite", "--exclude-module", "IPython", "--exclude-module", "tkinter",
        "--exclude-module", "notebook", "--exclude-module", "PIL", "--exclude-module", "pytest",
        "--exclude-module", "boto3", "--exclude-module", "botocore", "--exclude-module", "s3transfer",
        "--exclude-module", "jmespath", "--exclude-module", "babel", "--exclude-module", "docutils",
        "--exclude-module", "sphinx", "--exclude-module", "pyarrow", "--exclude-module", "cv2",
        "--exclude-module", "imageio", "--exclude-module", "fontTools", "--exclude-module", "mypy",
        "--exclude-module", "jupyter", "--exclude-module", "ipykernel", "--exclude-module", "zmq",
        "--exclude-module", "tornado", "--exclude-module", "altair", "--exclude-module", "pydeck",
        "--exclude-module", "streamlit", "--exclude-module", "skimage", "--exclude-module", "sympy",
        "--exclude-module", "networkx", "--exclude-module", "tqdm",
        "--exclude-module", "dask", "--exclude-module", "distributed", "--exclude-module", "fsspec",
        "--exclude-module", "cloudpickle", "--exclude-module", "toolz", "--exclude-module", "xarray",
        "--exclude-module", "bokeh", "--exclude-module", "xyzservices", "--exclude-module", "tables",
        "--exclude-module", "sqlalchemy", "--exclude-module", "cryptography", "--exclude-module", "bcrypt",
        "--exclude-module", "lz4", "--exclude-module", "nacl", "--exclude-module", "pywintypes",
        "--exclude-module", "win32com", "--exclude-module", "pythoncom", "--exclude-module", "openpyxl",
        "--exclude-module", "lxml", "--exclude-module", "jinja2", "--exclude-module", "grpc",
        "--exclude-module", "tensorboard",
        "--collect-all", "onnxruntime",
        # joblib 反序列化经典模型时才动态引用 sklearn 类，静态分析发现不了，需显式收集
        "--collect-all", "sklearn",
        "--hidden-import", "sklearn.linear_model._huber",
        "--hidden-import", "sklearn.ensemble._gb",
        "--hidden-import", "sklearn.ensemble._forest",
        "--add-data", "data;app/data",
        "--add-data", "assets/blender;app/assets/blender",
        "--add-data", "assets/icons;app/assets/icons",
        "--add-data", "assets/ui;app/assets/ui",
        "--add-data", "assets/fonts/static;app/assets/fonts/static",
        "--add-data", "outputs/models;app/outputs/models",
        "--add-data", "outputs/audit;app/outputs/audit",
        "--add-data", "outputs/metrics/feature_importance_rf.csv;app/outputs/metrics",
        "--add-data", "outputs/metrics/results_summary.json;app/outputs/metrics",
        "--add-data", "outputs/metrics/classic_summary.json;app/outputs/metrics",
        "--add-data", "outputs/metrics/e1_all_models.csv;app/outputs/metrics",
        "--add-data", "outputs/metrics/e5_quality_summary.csv;app/outputs/metrics",
        "--add-data", "outputs/metrics/e3_attention_ablation.csv;app/outputs/metrics",
        "src/desktop_app.py",
    ]
    print("[build] pyinstaller ...")
    subprocess.run(args, cwd=str(ROOT), check=True)
    exe = ROOT / "dist" / "FrictionLabAI" / "FrictionLabAI.exe"
    print("[build] done:", exe, exe.exists())


if __name__ == "__main__":
    main()
