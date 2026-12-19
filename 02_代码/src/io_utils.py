# -*- coding: utf-8 -*-
"""原始力传感器 CSV 的稳健读取与列名标准化。"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Dict

import numpy as np

COLS = ["F", "ax", "ay", "az", "gx", "gy", "gz", "T", "t"]


def read_text_any(path: str | Path) -> str:
    """依次尝试 GBK/GB18030/UTF-8 等编码读取文本（铝块目录存在非 GBK 文件）。"""
    raw = Path(path).read_bytes()
    for enc in ("gbk", "gb18030", "utf-8-sig", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("gbk", errors="ignore")


def _classify_header(name: str) -> str | None:
    c = name.strip()
    if not c:
        return None
    if "加速度" in c:
        if c.endswith("_X") or "X" in c:
            return "ax"
        if c.endswith("_Y") or "Y" in c:
            return "ay"
        if c.endswith("_Z") or "Z" in c:
            return "az"
    if "角速度" in c:
        if c.endswith("_X") or "X" in c:
            return "gx"
        if c.endswith("_Y") or "Y" in c:
            return "gy"
        if c.endswith("_Z") or "Z" in c:
            return "gz"
    if "温度" in c or c.lower() in ("temp", "temperature"):
        return "T"
    if "力" in c or c.lower() in ("force", "f"):
        return "F"
    if "时间" in c or c.lower() in ("time", "t"):
        return "t"
    return None


def read_sensor_csv(path: str | Path) -> Dict[str, np.ndarray]:
    """读取传感器 CSV，返回标准化列名的 numpy 数组字典。

    缺失的通道用 NaN 填充；仅保留力与时间均有效的行，并按时间排序去重。
    """
    return parse_sensor_csv_text(read_text_any(path), source=str(path))


def read_sensor_csv_bytes(data: bytes, source: str = "upload") -> Dict[str, np.ndarray]:
    """从上传文件的字节内容解析传感器 CSV（自动尝试 GBK/GB18030/UTF-8）。"""
    text = None
    for enc in ("gbk", "gb18030", "utf-8-sig", "utf-8"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = data.decode("gbk", errors="ignore")
    return parse_sensor_csv_text(text, source=source)


def parse_sensor_csv_text(text: str, source: str = "csv") -> Dict[str, np.ndarray]:
    """解析 CSV 文本并标准化列名；供文件读取与批量上传共用。"""
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if len(rows) < 2:
        raise ValueError(f"CSV 行数不足: {source}")
    header = [c.strip() for c in rows[0]]
    colmap: Dict[str, int] = {}
    for i, h in enumerate(header):
        key = _classify_header(h)
        if key and key not in colmap:
            colmap[key] = i

    # 兜底：没有表头关键词时，用最后一列作时间、第一列作力
    ncol = max(len(r) for r in rows[1:])
    if "t" not in colmap:
        colmap["t"] = ncol - 1
    if "F" not in colmap:
        colmap["F"] = 0

    data = [r for r in rows[1:]]
    n = len(data)
    out: Dict[str, np.ndarray] = {}
    for key in COLS:
        if key in colmap:
            arr = np.full(n, np.nan, dtype=np.float64)
            j = colmap[key]
            for i, r in enumerate(data):
                if j < len(r):
                    try:
                        arr[i] = float(str(r[j]).strip())
                    except (ValueError, TypeError):
                        pass
            out[key] = arr
        else:
            out[key] = np.full(n, np.nan, dtype=np.float64)

    ok = np.isfinite(out["t"]) & np.isfinite(out["F"])
    for key in COLS:
        out[key] = out[key][ok]
    order = np.argsort(out["t"], kind="stable")
    for key in COLS:
        out[key] = out[key][order]
        # 同名时间点只保留第一次出现
    if len(out["t"]) > 1:
        keep = np.concatenate(([True], np.diff(out["t"]) > 0))
        for key in COLS:
            out[key] = out[key][keep]
    if len(out["t"]) < 2:
        raise ValueError(f"有效数据不足: {source}")
    return out
