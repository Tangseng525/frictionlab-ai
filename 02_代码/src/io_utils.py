# -*- coding: utf-8 -*-
"""原始力传感器 CSV 的稳健读取与列名标准化。"""
from __future__ import annotations

import csv
import io
import re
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
    """兼容中英文、带单位与下划线的常见传感器表头（如 Force (N) / Time(s) / AccX / 加速度_X）。"""
    raw = name.strip()
    if not raw:
        return None
    c = raw.replace("（", "(").replace("）", ")")
    c = re.sub(r"[\(\[].*?[\)\]]", "", c)  # 去掉括号中的单位
    c = re.sub(r"[\s_\-/]+", "", c).lower()
    if not c:
        return None
    if "加速度" in c or "acc" in c or "accel" in c:
        for axis in ("x", "y", "z"):
            if c.endswith(axis) or (axis + "轴") in c:
                return "a" + axis
        return None
    if "角速度" in c or "gyro" in c or "gyr" in c or c in ("gx", "gy", "gz", "wx", "wy", "wz"):
        for axis in ("x", "y", "z"):
            if c.endswith(axis) or (axis + "轴") in c:
                return "g" + axis
        return None
    if "温度" in c or "temp" in c:
        return "T"
    if "力" in c or "force" in c or c in ("f", "fn", "newton"):
        return "F"
    if "时间" in c or "time" in c or c in ("t", "sec", "s", "ms"):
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

    def _is_num(s: str) -> bool:
        try:
            float(str(s).strip())
            return True
        except (ValueError, TypeError):
            return False

    # 无表头 CSV：第一行本身是数值时不要把首行当表头丢掉
    first = rows[0]
    nonempty = [c for c in first if str(c).strip()]
    numeric_first = sum(1 for c in nonempty if _is_num(c))
    if nonempty and numeric_first >= max(1, (len(nonempty) + 1) // 2):
        header: list[str] = []
        data = rows
    else:
        header = [c.strip() for c in first]
        data = rows[1:]
    colmap: Dict[str, int] = {}
    for i, h in enumerate(header):
        key = _classify_header(h)
        if key and key not in colmap:
            colmap[key] = i

    # 兜底：表头无法识别时，按数值特征判断（单调递增列优先作为时间，其余方差最大列作为力）
    ncol = max(len(r) for r in data)
    n = len(data)
    _cache: Dict[int, np.ndarray] = {}

    def _col_vals(j: int) -> np.ndarray:
        if j not in _cache:
            arr = np.full(n, np.nan, dtype=np.float64)
            for i, r in enumerate(data):
                if j < len(r):
                    try:
                        arr[i] = float(str(r[j]).strip())
                    except (ValueError, TypeError):
                        pass
            _cache[j] = arr
        return _cache[j]

    numeric_cols = [j for j in range(ncol) if int(np.isfinite(_col_vals(j)).sum()) >= max(2, n // 2)]
    if "t" not in colmap:
        used = set(colmap.values())
        cand = [j for j in numeric_cols if j not in used]
        best, best_key = None, None
        for j in cand:
            v = _col_vals(j)
            v = v[np.isfinite(v)]
            if len(v) < 2:
                continue
            dv = np.diff(v)
            frac_inc = float((dv > 0).mean())
            span = float(v[-1] - v[0])
            if frac_inc > 0.90 and span > 0:
                # 单调递增的列中优先选步长最均匀的（时间采样通常比力信号更均匀）
                mean_dv = float(np.mean(dv))
                cv = float(np.std(dv) / max(abs(mean_dv), 1e-12))
                key = (round(frac_inc, 3), -cv)
                if best_key is None or key > best_key:
                    best, best_key = j, key
        if best is None and cand:
            def _span(j: int) -> float:
                v = _col_vals(j)
                v = v[np.isfinite(v)]
                return float(v[-1] - v[0]) if len(v) > 1 else -1.0
            best = max(cand, key=_span)
        colmap["t"] = best if best is not None else ncol - 1
    if "F" not in colmap:
        used = set(colmap.values())
        cand = [j for j in numeric_cols if j not in used]
        if not cand:
            cand = [j for j in range(ncol) if j not in used] or [0]

        def _std(j: int) -> float:
            v = _col_vals(j)
            v = v[np.isfinite(v)]
            return float(np.std(v)) if len(v) > 1 else -1.0

        colmap["F"] = max(cand, key=_std)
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
