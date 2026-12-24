# -*- coding: utf-8 -*-
"""构建 Windows 安装包（Inno Setup 6）。

前置条件：
  1. 已执行 `python packaging/build_exe.py` 生成 `dist/FrictionLabAI/`；
  2. 已安装 Inno Setup 6（`winget install JRSoftware.InnoSetup` 或官网安装）。

用法：
  python packaging/build_installer.py

输出：
  dist/installer/FrictionLabAI_Setup_v2.2.0.exe
  dist/installer/SHA256SUMS.txt
  并复制到仓库根目录 `提交/`（本地评分提交目录，已 gitignore）。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

VERSION = "2.2.0"
PKG_DIR = Path(__file__).resolve().parent
APP_DIR = PKG_DIR.parent
DIST_APP = APP_DIR / "dist" / "FrictionLabAI"
ISS = PKG_DIR / "installer.iss"
OUT_DIR = APP_DIR / "dist" / "installer"
OUT_EXE = OUT_DIR / f"FrictionLabAI_Setup_v{VERSION}.exe"


def find_iscc() -> Path:
    candidates = []
    env = os.environ.get("INNO_SETUP_ISCC")
    if env:
        candidates.append(Path(env))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Programs" / "Inno Setup 6" / "ISCC.exe")
    for base in (r"C:\Program Files (x86)", r"C:\Program Files"):
        candidates.append(Path(base) / "Inno Setup 6" / "ISCC.exe")
    for p in candidates:
        if p.exists():
            return p
    raise SystemExit(
        "未找到 Inno Setup 6 (ISCC.exe)。请先安装：winget install JRSoftware.InnoSetup，"
        "或从 https://jrsoftware.org/isdl.php 安装后重试。"
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    exe = DIST_APP / "FrictionLabAI.exe"
    if not exe.exists():
        raise SystemExit(f"未找到打包后的应用：{exe}\n请先运行：python packaging/build_exe.py")
    iscc = find_iscc()
    print(f"[installer] ISCC: {iscc}")
    print(f"[installer] payload: {DIST_APP}")
    r = subprocess.run([str(iscc), str(ISS)], cwd=str(PKG_DIR))
    if r.returncode != 0:
        raise SystemExit(f"[installer] Inno Setup 编译失败（exit {r.returncode}）")
    if not OUT_EXE.exists():
        raise SystemExit(f"[installer] 未生成安装包：{OUT_EXE}")
    digest = sha256(OUT_EXE)
    sums = OUT_DIR / "SHA256SUMS.txt"
    sums.write_text(f"{digest}  {OUT_EXE.name}\n", encoding="utf-8")
    # 复制到本地评分提交目录
    submit = APP_DIR.parent / "提交"
    submit.mkdir(exist_ok=True)
    shutil.copyfile(OUT_EXE, submit / OUT_EXE.name)
    shutil.copyfile(sums, submit / "安装包_SHA256SUMS.txt")
    size_mb = OUT_EXE.stat().st_size / 1024 / 1024
    print(f"[installer] done: {OUT_EXE} ({size_mb:.1f} MB)")
    print(f"[installer] sha256: {digest}")
    print(f"[installer] copied to: {submit / OUT_EXE.name}")


if __name__ == "__main__":
    main()
