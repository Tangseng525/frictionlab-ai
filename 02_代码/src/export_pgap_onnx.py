# -*- coding: utf-8 -*-
"""把 PGAP-Net 5 折检查点导出为 ONNX，供无 PyTorch 环境（如独立打包桌面应用）使用。

输出：
  outputs/models/pgap_seed42_fold{k}.onnx   输入 x(1,8,192) / ctx(1,13)，输出 alpha(1,192) / qlogit(1)
  outputs/models/pgap_norm.json             每折标准化统计量（x_mean/x_std/c_mean/c_std）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.paths import MODELS  # noqa: E402
from pgap_net import SteadySegNet  # noqa: E402


class _ExportWrap(torch.nn.Module):
    def __init__(self, model: SteadySegNet):
        super().__init__()
        self.model = model

    def forward(self, x, ctx):
        _logits, qlogit, alpha = self.model(x, ctx)
        return alpha, qlogit


def main() -> None:
    norms = {}
    for k in range(5):
        ck_path = MODELS / f"pgap_seed42_fold{k}.pt"
        if not ck_path.exists():
            print("[skip]", ck_path)
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        model = SteadySegNet()
        model.load_state_dict(ck["state_dict"])
        model.eval()
        wrap = _ExportWrap(model).eval()
        x = torch.zeros(1, 8, 192)
        ctx = torch.zeros(1, 13)
        out_path = MODELS / f"pgap_seed42_fold{k}.onnx"
        torch.onnx.export(wrap, (x, ctx), str(out_path), input_names=["x", "ctx"], output_names=["alpha", "qlogit"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        norms[str(k)] = {
            "x_mean": [float(v) for v in ck["x_mean"]],
            "x_std": [float(v) for v in ck["x_std"]],
            "c_mean": [float(v) for v in ck["c_mean"]],
            "c_std": [float(v) for v in ck["c_std"]],
            "cal_a": float(ck.get("cal_a", 1.0)),
            "cal_b": float(ck.get("cal_b", 0.0)),
        }
        print("[saved]", out_path.name, round(out_path.stat().st_size / 1024, 1), "KB")
    (MODELS / "pgap_norm.json").write_text(json.dumps(norms, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[saved] pgap_norm.json")

    # 数值一致性校验：ONNX Runtime vs PyTorch
    try:
        import onnxruntime as ort
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1, 8, 192)).astype(np.float32)
        ctx = rng.normal(size=(1, 13)).astype(np.float32)
        for k in range(5):
            ck = torch.load(MODELS / f"pgap_seed42_fold{k}.pt", map_location="cpu", weights_only=True)
            model = SteadySegNet(); model.load_state_dict(ck["state_dict"]); model.eval()
            with torch.no_grad():
                _, qlogit, alpha = model(torch.tensor(x), torch.tensor(ctx))
            sess = ort.InferenceSession(str(MODELS / f"pgap_seed42_fold{k}.onnx"), providers=["CPUExecutionProvider"])
            a2, q2 = sess.run(["alpha", "qlogit"], {"x": x, "ctx": ctx})
            da = float(np.max(np.abs(alpha.numpy() - a2)))
            dq = float(np.max(np.abs(qlogit.numpy() - q2)))
            print(f"  fold{k}: max|Δalpha|={da:.2e}  max|Δqlogit|={dq:.2e}")
    except Exception as exc:
        print("[warn] verify skipped:", exc)


if __name__ == "__main__":
    main()
