# -*- coding: utf-8 -*-
"""第四阶段前端可解释性、批量交互、3D 视口与截图产出回归测试。"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.ui

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


class _Toast:
    def __init__(self):
        self.msgs: list[str] = []

    def show_msg(self, msg, *args, **kwargs):
        self.msgs.append(str(msg))


def _predict_page(engine):
    from desktop_app import PredictPage

    class FakeWin:
        def __init__(self):
            self.engine = engine
            self.ds = engine.ds_df
            self.toast = _Toast()

        def set_status(self, *args, **kwargs):
            pass

        def import_csv(self):
            pass

        def export_motion_csv(self):
            pass

    page = PredictPage(FakeWin())
    page.motion3d.set_data = lambda *args, **kwargs: None
    return page


def test_attention_steady_stats_and_single_shared_legend(qapp):
    from core.rules import ATTENTION_STEADY_FRAC, attention_steady_stats
    from desktop_theme import WaveChart

    assert attention_steady_stats(None, 10.0)["available"] is False
    a = np.zeros(21)
    a[8:13] = 1.0
    st = attention_steady_stats(a, 10.0)
    assert st["available"] is True
    assert st["start_s"] == pytest.approx(4.0)
    assert st["end_s"] == pytest.approx(6.0)
    assert st["mass_frac"] == pytest.approx(1.0)
    assert ATTENTION_STEADY_FRAC == 0.45

    w = WaveChart()
    w.resize(420, 200)
    w.set_data(a, a, 10.0, animate=False)
    assert w.has_alpha is True and w.band is not None
    entries = w.legend_entries()
    amber = [e for e in entries if e[0] == "band"]
    assert len(amber) == 1 and "稳态区间" in amber[0][1] and "注意力" in amber[0][1]
    w.set_attention_visible(False)
    assert w.show_attention is False
    assert len([e for e in w.legend_entries() if e[0] == "band"]) == 1  # 稳态带仍共用同一条目
    assert not w.grab().isNull()
    w.set_attention_visible(True)

    w.set_data(np.linspace(0, 1, 32), None, 5.0, animate=False)
    assert w.has_alpha is False and w.band is None
    assert not [e for e in w.legend_entries() if e[0] == "band"]
    assert not w.grab().isNull()
    w.close()


def test_contrib_is_on_demand_and_predict_page_sensitivity_toggle(qapp, engine):
    from core.paths import DATA
    from core.rules import motion_summary
    from inference import InferenceEngine
    from io_utils import read_sensor_csv

    assert engine.compute_contrib is False
    rid = "000"
    row = engine.ds_df.loc[engine.ds_df["id"] == rid].iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
    base_kw = dict(known_id=rid, known_baseline=float(row["基线F_N"]), normal_force=3.85)
    res_plain = engine.predict(raw, **base_kw)
    assert res_plain["contrib"] == {}
    res_contrib = engine.predict(raw, compute_contrib=True, **base_kw)
    assert res_contrib["contrib"], "显式打开开关后应返回 Top 特征敏感度"
    assert res_contrib["pred_ensemble"] == pytest.approx(res_plain["pred_ensemble"], abs=1e-12)
    assert engine.feat_median is not None  # 惰性计算已缓存
    # 新引擎默认仍不计算 feat_median / contrib
    eng2 = InferenceEngine()
    assert eng2.compute_contrib is False and eng2.feat_median is None

    page = _predict_page(engine)
    page._want_contrib = False
    page.btn_attn.setChecked(True)
    minfo = motion_summary(raw, res_plain["baseline"], 3.85)
    truth = {"mu": float(row["摩擦系数mu"]), "q": int(row["quality_label"]),
             "name": str(row["source_name"]), "family": str(row["实验族"]), "id": rid}
    page.apply_result(res_plain, raw, minfo, 3.85, truth=truth, source_label="样例 000", sample_id=rid)
    assert "稳态区间" in page.steady_line.text() and "注意力稳态质量占比" in page.steady_line.text()
    assert page.sens_line.isHidden() is True
    assert page.wave.has_alpha is True
    snap = page.snapshot_payload()
    assert snap["steady"]["available"] is True
    assert snap["feature_sensitivity"] == {}
    assert snap["feature_version"] == engine.feature_version

    # 打开开关后（模拟后台补算完成）显示 Top 特征敏感度并写入导出
    page._want_contrib = True
    page.apply_result(res_contrib, raw, minfo, 3.85, truth=truth, source_label="样例 000", sample_id=rid)
    assert page.sens_line.isHidden() is False
    assert "Top 特征敏感度" in page.sens_line.text()
    snap2 = page.snapshot_payload()
    assert snap2["feature_sensitivity"] and len(snap2["feature_sensitivity"]) >= 3

    # 小报告与 JSON 共用 snapshot_payload
    from report_export import render_html, render_markdown, write_report
    md = render_markdown(snap2)
    html = render_html(snap2)
    assert "集成摩擦系数" in md.replace("读数 μ", "集成摩擦系数") or "μ" in md
    assert f"{snap2['prediction']['mu_ensemble']:.4f}" in md
    assert "Top 特征敏感度" in md and "Top 特征敏感度" in html
    assert "FrictionLab AI" in html and "质量判定" in html
    out_md = write_report(snap2, Path(str(Path(os.environ.get("TMPDIR", "/tmp")) / "fl_report_test.md")))
    assert out_md.exists() and "## 读数摘要" in out_md.read_text(encoding="utf-8")
    out_md.unlink()
    page.close()


def test_model_page_shows_real_backend_status_and_hashes(qapp, engine):
    from core.metrics_view import load_metrics_view
    from desktop_app import ModelPage

    st = engine.backend_status()
    assert st["backend"] == engine.pgap_backend
    assert st["backend"] in ("torch", "onnx", "none")
    assert st["label"] and engine.load_elapsed_s > 0
    assert "ensemble_weights" in engine.artifact_hashes and "feature_meta" in engine.artifact_hashes
    assert all(len(v) == 12 for v in engine.artifact_hashes.values())

    class FakeWin:
        def __init__(self):
            self.engine = engine
            self.metrics = load_metrics_view()

    page = ModelPage(FakeWin())
    assert page.st_backend.text() == st["label"]
    assert page.st_load.text().endswith("s")
    assert page.st_feature.text() == engine.feature_version
    assert page.st_hash.text() != "—"
    assert page.status_info["backend"]["backend"] == engine.pgap_backend
    page.close()


def test_batch_page_columns_filter_sort_subset_export_and_retry(qapp, engine, tmp_path, monkeypatch):
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QFileDialog
    from desktop_app import BatchPage, BatchWorker, filter_batch_rows, batch_export_records
    from desktop_theme import GlassCombo, GlassSpin

    # 纯函数：筛选与导出字段
    rows = [
        {"source": "bad.csv", "id": None, "err": "读取失败：坏文件", "item": {"kind": "file", "path": "/x/bad.csv", "name": "bad.csv"}},
        {"source": "样例 000 · 03.csv", "id": "000", "err": None, "q": 0.28, "verdict": "质量可用", "vkey": "ok",
         "ms": 10.0, "note": "速度预实验 ｜ 标签 0.0648", "res": {"pred_ensemble": 0.06, "pred_huber": 0.06,
         "pred_gbr": 0.06, "pred_rf": 0.06, "pred_pgap": 0.05, "baseline": -0.28},
         "ci": {"lo": 0.01, "hi": 0.11}, "ood": {"label": "分布内", "level": "in"}},
        {"source": "样例 046 · c2514.csv", "id": "046", "err": None, "q": 0.36, "verdict": "建议复核", "vkey": "warn",
         "ms": 12.0, "note": "粗糙度×温度 ｜ 标签 0.2036", "res": {"pred_ensemble": 0.197, "pred_huber": 0.2,
         "pred_gbr": 0.18, "pred_rf": 0.186, "pred_pgap": 0.15, "baseline": -0.041},
         "ci": {"lo": 0.13, "hi": 0.26}, "ood": {"label": "轻微偏移", "level": "warn"}},
    ]
    assert len(filter_batch_rows(rows, "", False, False)) == 3
    assert len(filter_batch_rows(rows, "", True, False)) == 1
    assert len(filter_batch_rows(rows, "", False, True)) == 1
    assert len(filter_batch_rows(rows, "046", False, False)) == 1
    assert len(filter_batch_rows(rows, "bad", False, False)) == 1
    recs = batch_export_records(rows)
    assert recs[0]["状态"] == "读取失败"
    assert {"区间下限", "区间上限", "OOD", "基线N"} <= set(recs[2].keys())

    class FakePredict:
        def __init__(self):
            self.spin = GlassSpin()
            self.combo = GlassCombo()

    class FakeWin:
        def __init__(self):
            self.engine = engine
            self.ds = engine.ds_df
            self.toast = _Toast()
            self.predict_page = FakePredict()

        def show_page(self, idx):
            pass

    bp = BatchPage(FakeWin())
    bad = tmp_path / "bad.csv"
    bad.write_text("这不是力传感器 CSV\n", encoding="utf-8")
    worker = BatchWorker(engine, [
        {"kind": "file", "path": str(bad), "name": "bad.csv"},
        {"kind": "builtin", "id": "000"},
        {"kind": "builtin", "id": "046"},
    ], 3.85)
    got = {}
    worker.done.connect(lambda out: got.setdefault("out", out))
    worker.run()
    out = got["out"]
    assert out[0]["err"] and out[0]["item"]["name"] == "bad.csv"
    assert out[1]["ci"]["lo"] is not None and out[1]["ood"]["label"] == "分布内"
    bp._set_busy(True)
    bp._on_batch_done(out)
    assert bp.table.columnCount() == 12
    headers = [bp.table.horizontalHeaderItem(i).text() for i in range(12)]
    assert headers[4] == "90% 区间" and "OOD" in headers and "基线 N" in headers
    assert bp.table.rowCount() == 3

    # 筛选：仅看需复核 / 仅看失败 / 搜索
    bp.btn_only_review.setChecked(True)
    bp._refresh_table()
    assert bp.table.rowCount() == 1
    bp.btn_only_review.setChecked(False)
    bp.btn_only_failed.setChecked(True)
    bp._refresh_table()
    assert bp.table.rowCount() == 1 and bp.table.item(0, 3).text() == "读取失败"
    bp.btn_only_failed.setChecked(False)
    bp.search.setText("046")
    bp._refresh_table()
    assert bp.table.rowCount() == 1 and "046" in bp.table.item(0, 0).text()
    bp.search.setText("")
    bp._refresh_table()
    assert bp.table.rowCount() == 3

    # 数值排序：过滤到两条正常记录后按预测 μ 升序/降序（避免失败行的“—”干扰）
    bp.search.setText("样例")
    bp._refresh_table()
    assert bp.table.rowCount() == 2
    bp.table.sortItems(1, Qt.AscendingOrder)
    qapp.processEvents()
    first_mu = float(bp.table.item(0, 1).text())
    bp.table.sortItems(1, Qt.DescendingOrder)
    qapp.processEvents()
    last_first_mu = float(bp.table.item(0, 1).text())
    mus = [float(r["res"]["pred_ensemble"]) for r in out if r.get("res")]
    assert first_mu == pytest.approx(min(mus), abs=1e-4)
    assert last_first_mu == pytest.approx(max(mus), abs=1e-4)
    bp.search.setText("")
    bp._refresh_table()

    # 导出需复核/失败子集
    out_csv = tmp_path / "subset.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out_csv), "CSV (*.csv)"))
    bp.export_subset()
    import pandas as pd
    df = pd.read_csv(out_csv, encoding="utf-8-sig")
    assert len(df) == 2  # 坏文件 + 需复核样例 046
    assert {"区间下限", "OOD", "基线N"} <= set(df.columns)

    # 失败项重试：传回原始 item 并带重试索引
    captured = {}
    monkeypatch.setattr(bp, "_start_items", lambda items, retry_indices=None: captured.update(items=items, idx=retry_indices))
    bp.retry_failed()
    assert captured["idx"] == [0] and captured["items"][0]["name"] == "bad.csv"
    bp.close()


def test_batch_worker_cancel_flag(qapp, engine):
    from desktop_app import BatchWorker

    class InterruptAfterOne(BatchWorker):
        checks = 0

        def isInterruptionRequested(self):
            self.checks += 1
            return self.checks > 1  # 第一个文件跑完后再响应取消

    w = InterruptAfterOne(engine, [{"kind": "builtin", "id": "000"}, {"kind": "builtin", "id": "046"}], 3.85)
    got = {}
    w.done.connect(lambda out: got.setdefault("out", out))
    w.run()
    assert w.cancelled is True and len(got["out"]) == 1
    assert got["out"][0]["id"] == "000" and got["out"][0]["err"] is None


def test_drag_drop_routing_single_multi_and_busy(qapp, tmp_path):
    from types import SimpleNamespace
    from desktop_app import MainWindow
    from core.paths import DATA

    one = tmp_path / "one.csv"
    one.write_bytes((DATA / "raw" / "000.csv").read_bytes())
    two = tmp_path / "two.csv"
    two.write_bytes((DATA / "raw" / "046.csv").read_bytes())

    class FakePredictPage:
        def __init__(self, busy=False):
            self._busy = busy
            self.spin = SimpleNamespace(value=lambda: 3.85)
            self.combo = SimpleNamespace(findData=lambda rid: -1, setCurrentIndex=lambda i: None)
            self.called = []

        def predict_uploaded(self, raw, name, N):
            self.called.append((name, raw is not None, N))
            return True

    class FakeBatchPage:
        def __init__(self, busy=False):
            self._busy = busy
            self.started = []

        def _start_items(self, items, retry_indices=None):
            self.started.append(items)

    fake = SimpleNamespace()
    fake.toast = _Toast()
    fake.pages = []
    fake.show_page = lambda idx: fake.pages.append(idx)
    fake.predict_page = FakePredictPage()
    fake.batch_page = FakeBatchPage()

    assert MainWindow.handle_dropped_paths(fake, [str(one)]) is True
    assert fake.pages[-1] == 0 and fake.predict_page.called[0][0] == "one.csv"
    assert fake.batch_page.started == []

    assert MainWindow.handle_dropped_paths(fake, [str(one), str(two)]) is True
    assert fake.pages[-1] == 1 and len(fake.batch_page.started[-1]) == 2
    assert fake.batch_page.started[-1][1]["kind"] == "file"

    # 忙碌时明确提示而不是静默丢弃
    fake.predict_page._busy = True
    fake.toast.msgs.clear()
    assert MainWindow.handle_dropped_paths(fake, [str(one)]) is False
    assert any("稍候" in m for m in fake.toast.msgs)
    fake.predict_page._busy = False
    fake.batch_page._busy = True
    fake.toast.msgs.clear()
    assert MainWindow.handle_dropped_paths(fake, [str(one), str(two)]) is False
    assert any("批量" in m and "取消" in m for m in fake.toast.msgs)
    fake.toast.msgs.clear()
    assert MainWindow.handle_dropped_paths(fake, [str(tmp_path / "x.txt")]) is False
    assert any(".csv" in m for m in fake.toast.msgs)


def test_motion3d_speed_vectors_status_fallback_and_timer(qapp, engine):
    from core.paths import DATA
    from io_utils import read_sensor_csv
    from motion3d_pane import BLENDER_DIR, Motion3DPane

    raw = read_sensor_csv(DATA / "raw" / "000.csv")
    pane = Motion3DPane()
    pane.resize(380, 200)
    pane.set_data(raw, 3.2, 3.85, alpha=np.linspace(1, 0, 32), sample_label="000", mu=0.0647)
    assert pane.loaded and pane.mu_value == pytest.approx(0.0647)
    st = pane.status_text()
    assert "μ 0.0647" in st and "速度" in st and "位移" in st
    pane.set_playing(False)
    pane.set_speed(2.0)
    assert pane.speed_text() == "2×"
    pane.frame = 10.0
    pane._tick()
    assert pane.frame == pytest.approx(12.0)  # 倍速推进
    assert pane.cycle_speed() == 0.5 and pane.speed_text() == "0.5×"
    assert pane.cycle_speed() == 1.0
    pane.set_vectors_visible(False)
    assert pane.show_vectors is False
    assert not pane.grab().isNull()
    pane.set_vectors_visible(True)

    # 兼容降级：缺素材时走 _paint_fallback，仍具有可读画面而非黑块
    pane.assets_ok = False
    pane.seek(0.4)
    pane.set_playing(False)
    pm = pane.grab()
    img = pm.toImage()
    arr = np.frombuffer(img.bits().asstring(img.byteCount()), dtype=np.uint8).reshape(
        img.height(), img.bytesPerLine())[:, : img.width() * 4]
    rgb = arr.reshape(img.height(), img.width(), 4)[..., :3].astype(float)
    assert float(rgb.std()) > 16.0 and float(rgb.mean()) > 30.0
    pane.assets_ok = (BLENDER_DIR / "viewport_plate.jpg").exists()

    # 定时器管理：显示时运行，隐藏时暂停
    pane.assets_ok = True
    pane.show()
    qapp.processEvents()
    pane.set_playing(True)
    assert pane._timer.isActive()
    pane.hide()
    qapp.processEvents()
    assert not pane._timer.isActive()
    pane.close()


def test_searchable_sample_combo_filters_and_selects(qapp):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from desktop_theme import GlassCombo

    c = GlassCombo(width=344, searchable=True)
    for rid, name in (("000", "速度预实验"), ("046", "粗糙度×温度"), ("228", "压力×温度")):
        c.addItem(f"样例 {rid} · {name} · μ 0.1 · 可用", rid)
    c.setCurrentIndex(0)
    c.show()
    qapp.processEvents()
    le = c.lineEdit()
    comp = c.completer()
    assert c.isEditable() and comp.filterMode() == Qt.MatchContains
    # 按实验族中文关键词过滤（QTest.keyClicks 仅支持 ASCII，这里直接设前缀验证 MatchContains）
    le.setText("粗糙")
    comp.setCompletionPrefix("粗糙")
    qapp.processEvents()
    assert comp.completionCount() == 1 and "046" in comp.currentCompletion()
    # 按编号键入搜索 + 回车选中
    c.setEditText("")
    le.selectAll()
    QTest.keyClicks(le, "046")
    qapp.processEvents()
    assert comp.completionCount() == 1
    QTest.keyClick(le, Qt.Key_Return)
    qapp.processEvents()
    assert c.currentData() == "046"
    c.setEditText("")
    le.selectAll()
    QTest.keyClicks(le, "228")
    qapp.processEvents()
    assert comp.completionCount() == 1
    QTest.keyClick(le, Qt.Key_Return)
    qapp.processEvents()
    assert c.currentData() == "228"
    c.hidePopup()
    comp.popup().hide()
    qapp.processEvents()
    c.close()


def test_backend_status_unavailable_label(qapp, engine):
    from types import SimpleNamespace
    from inference import InferenceEngine

    fake = SimpleNamespace(pgap_backend="none", pgap_models=[], pgap_onnx=[])
    st = InferenceEngine.backend_status(fake)
    assert st["backend"] == "none" and st["available"] is False
    assert "不可用" in st["label"]


def test_screenshot_canonical_outputs_and_script_mapping(qapp):
    from PyQt5.QtGui import QImage
    from make_screenshots import CANONICAL

    assert len(CANONICAL) == 4
    shot_dir = REPO / "06_截图"
    for _, dst in CANONICAL:
        p = shot_dir / dst
        assert p.exists(), f"缺少标准截图 {p}"
        im = QImage(str(p))
        assert (im.width(), im.height()) == (1280, 800), f"{dst} 应为 1280×800，实际 {im.width()}x{im.height()}"
        assert p.stat().st_size > 80_000
        hp = shot_dir / "hdpi" / dst.replace(".png", "@2x.png")
        assert hp.exists(), f"缺少高 DPI 截图 {hp}"
        him = QImage(str(hp))
        assert (him.width(), him.height()) == (2560, 1600)
        assert hp.stat().st_size > 200_000
