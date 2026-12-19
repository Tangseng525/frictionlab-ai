# -*- coding: utf-8 -*-
"""打包 FrictionLab AI 独立桌面应用（Windows onedir，onnxruntime 推理，无需安装 Python / PyTorch）。

用法：在 02_代码 目录执行 `python packaging/build_exe.py`
输出：dist/FrictionLabAI/FrictionLabAI.exe（含版本信息、图标、数据、模型与素材）
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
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
        "--add-data", "outputs/metrics/feature_importance_rf.csv;app/outputs/metrics",
        "src/desktop_app.py",
    ]
    print("[build] pyinstaller ...")
    subprocess.run(args, cwd=str(ROOT), check=True)
    exe = ROOT / "dist" / "FrictionLabAI" / "FrictionLabAI.exe"
    print("[build] done:", exe, exe.exists())


if __name__ == "__main__":
    main()
