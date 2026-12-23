# -*- coding: utf-8 -*-
"""统一生成 06_截图 的四页界面截图（1280×800 标准组 + 高 DPI 2× 组）。

用法：
    python src/make_screenshots.py                 # 生成 1280×800 与 2× 两组
    python src/make_screenshots.py --scales 1      # 只生成标准组
    python src/make_screenshots.py --size 1280x800 --out ../06_截图

说明：不再手工改名。脚本以 offscreen 模式启动 desktop_app.py --shots，
直接将产物保存为 06_截图/01_智能读数.png … 04_模型与说明.png，
高 DPI 组保存到 06_截图/hdpi/*@2x.png。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
CODE_ROOT = SRC.parent
REPO_ROOT = CODE_ROOT.parent
APP = SRC / "desktop_app.py"

CANONICAL = [
    ("desktop_01_predict.png", "01_智能读数.png"),
    ("desktop_02_batch.png", "02_批量分析.png"),
    ("desktop_03_overview.png", "03_数据总览.png"),
    ("desktop_04_model.png", "04_模型与说明.png"),
]


def _pixel_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return (0, 0)


def render(out_dir: Path, size: str, scale: int) -> list[Path]:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QT_SCALE_FACTOR"] = str(scale)
    with tempfile.TemporaryDirectory(prefix=f"fl_shots_{scale}x_") as tmp:
        tmp_dir = Path(tmp)
        proc = subprocess.run([sys.executable, str(APP), "--shots", str(tmp_dir), "--size", size],
                              cwd=str(CODE_ROOT), env=env, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(f"desktop_app --shots 失败（scale={scale}）：\n{proc.stderr[-1200:]}")
        target_dir = out_dir if scale == 1 else out_dir / "hdpi"
        target_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[Path] = []
        for src_name, dst_name in CANONICAL:
            src = tmp_dir / src_name
            if not src.exists():
                raise RuntimeError(f"缺少截图产物 {src_name}")
            dst_name_final = dst_name if scale == 1 else dst_name.replace(".png", f"@{scale}x.png")
            dst = target_dir / dst_name_final
            shutil.copyfile(src, dst)
            outputs.append(dst)
            w, h = _pixel_size(dst)
            print(f"[screenshots] {dst}  {w}x{h}")
        geo = tmp_dir / "shots_geometry.json"
        if scale == 1 and geo.exists():
            shutil.copyfile(geo, out_dir / "geometry.json")
            print(f"[screenshots] {out_dir / 'geometry.json'}")
        return outputs


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 FrictionLab AI 四页界面截图（标准 1280×800 + 高 DPI）")
    ap.add_argument("--out", default=str(REPO_ROOT / "06_截图"), help="输出目录（默认仓库根 06_截图）")
    ap.add_argument("--size", default="1280x800", help="逻辑窗口尺寸，如 1280x800")
    ap.add_argument("--scales", default="1,2", help="缩放倍数列表，如 1,2（2 表示高 DPI）")
    args = ap.parse_args()
    out_dir = Path(args.out).resolve()
    scales = [int(s.strip()) for s in str(args.scales).split(",") if s.strip()]
    for sc in scales:
        render(out_dir, args.size, sc)


if __name__ == "__main__":
    main()
