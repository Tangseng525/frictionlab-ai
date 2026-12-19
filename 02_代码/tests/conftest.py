# -*- coding: utf-8 -*-
"""pytest 共享夹具：把 src 加入 sys.path，并提供会话级推理引擎与数据集。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def engine():
    from inference import InferenceEngine
    return InferenceEngine()


@pytest.fixture(scope="session")
def ds(engine):
    return engine.ds_df
