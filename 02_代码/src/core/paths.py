# -*- coding: utf-8 -*-
"""统一路径解析：同时支持源码运行与 PyInstaller 冻结打包。

源码布局（02_代码/）：
    src/core/paths.py  ->  ROOT = parents[2] = 02_代码
PyInstaller onedir 布局：
    FrictionLabAI/_internal/app/{data,assets,outputs}/...
    sys._MEIPASS = FrictionLabAI/_internal -> ROOT = _MEIPASS/app
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1]


def app_root() -> Path:
    """返回资源根目录（包含 data/、assets/、outputs/ 与 src/）。"""
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        cand = meipass / "app"
        return cand if cand.exists() else meipass
    return _SRC_DIR.parent


ROOT: Path = app_root()
SRC: Path = _SRC_DIR if not getattr(sys, "frozen", False) else ROOT / "src"
DATA: Path = ROOT / "data"
OUT: Path = ROOT / "outputs"
MODELS: Path = OUT / "models"
ASSETS: Path = ROOT / "assets"
IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
