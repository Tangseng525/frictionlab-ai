# -*- coding: utf-8 -*-
"""CSV 解析稳健性：中英文表头、带单位表头、无表头列序自动判定。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from io_utils import parse_sensor_csv_text, read_sensor_csv

ROOT = Path(__file__).resolve().parents[1]


def test_english_headers_with_units():
    txt = (
        "Time (s), Force (N), AccX (g), AccY (g), AccZ (g), "
        "GyroX (deg/s), GyroY (deg/s), GyroZ (deg/s), Temp (C)\n"
        "0.0,3.20,0.01,0.02,0.98,1.0,2.0,3.0,25.0\n"
        "0.1,3.25,0.02,0.03,0.99,1.1,2.1,3.1,25.1\n"
        "0.2,4.80,0.05,0.01,1.00,1.2,2.2,3.2,25.2\n"
    )
    raw = parse_sensor_csv_text(txt, source="english.csv")
    assert len(raw["t"]) == 3
    np.testing.assert_allclose(raw["t"], [0.0, 0.1, 0.2])
    np.testing.assert_allclose(raw["F"], [3.20, 3.25, 4.80])
    np.testing.assert_allclose(raw["ax"], [0.01, 0.02, 0.05])
    np.testing.assert_allclose(raw["gz"], [3.0, 3.1, 3.2])
    np.testing.assert_allclose(raw["T"], [25.0, 25.1, 25.2])


def test_headerless_time_first():
    txt = "0.0,3.2\n0.1,3.3\n0.2,4.9\n0.3,5.1\n"
    raw = parse_sensor_csv_text(txt, source="time_first.csv")
    np.testing.assert_allclose(raw["t"], [0.0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(raw["F"], [3.2, 3.3, 4.9, 5.1])


def test_headerless_force_first():
    txt = "3.2,0.0\n3.3,0.1\n4.9,0.2\n5.1,0.3\n"
    raw = parse_sensor_csv_text(txt, source="force_first.csv")
    np.testing.assert_allclose(raw["t"], [0.0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(raw["F"], [3.2, 3.3, 4.9, 5.1])


def test_chinese_headers_with_units():
    txt = "时间(s),力(N),加速度_X,角速度_Z,温度(℃)\n0.0,3.2,0.01,1.0,25.0\n0.1,3.4,0.02,1.1,25.1\n"
    raw = parse_sensor_csv_text(txt, source="cn.csv")
    assert len(raw["t"]) == 2
    np.testing.assert_allclose(raw["F"], [3.2, 3.4])
    np.testing.assert_allclose(raw["ax"], [0.01, 0.02])
    np.testing.assert_allclose(raw["gz"], [1.0, 1.1])
    np.testing.assert_allclose(raw["T"], [25.0, 25.1])


def test_dataset_raw_parsing_regression():
    raw = read_sensor_csv(ROOT / "data" / "raw" / "020.csv")
    assert len(raw["t"]) > 100
    assert np.isfinite(raw["F"]).all()
    assert np.isfinite(raw["t"]).all()
    assert np.all(np.diff(raw["t"]) > 0)
