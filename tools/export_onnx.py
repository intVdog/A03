"""一键导出部署用 ONNX：检测器 + 质量分类器，并写质量模型元数据。

用法:
    python tools/export_onnx.py
    python tools/export_onnx.py --detector weights/signature_yolo_best.pt \
        --quality weights/quality_mobilenetv3s.pt --outdir weights
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="weights/signature_yolo_best.pt")
    ap.add_argument("--quality", default="weights/quality_mobilenetv3s.pt")
    ap.add_argument("--outdir", default="weights")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # ---- 检测器（ultralytics 导出）----
    from ultralytics import YOLO

    det = YOLO(str(Path(args.detector)))
    det_onnx = det.export(format="onnx", imgsz=args.imgsz, opset=12, dynamic=False)
    det_onnx = Path(det_onnx)
    report["detector"] = {
        "source": str(args.detector), "onnx": str(det_onnx),
        "size_mb": round(det_onnx.stat().st_size / 1e6, 2), "imgsz": args.imgsz,
    }

    # ---- 质量分类器（两张量输入：image + handcraft）----
    import torch

    from sigaudit.classifier import build_model

    ckpt = torch.load(args.quality, map_location="cpu", weights_only=False)
    n_feat = len(ckpt.get("feat_mean", [0] * 5))
    model = build_model(n_handcraft=n_feat, dropout=float(ckpt.get("config", {}).get("dropout", 0.2)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    q_onnx = outdir / (Path(args.quality).stem + ".onnx")
    dummy_x = torch.randn(1, 3, 224, 224)
    dummy_h = torch.randn(1, n_feat)
    try:
        torch.onnx.export(model, (dummy_x, dummy_h), str(q_onnx),
                          input_names=["image", "handcraft"],
                          output_names=["clarity", "completeness"],
                          opset_version=12, dynamo=False)
    except TypeError:
        torch.onnx.export(model, (dummy_x, dummy_h), str(q_onnx),
                          input_names=["image", "handcraft"],
                          output_names=["clarity", "completeness"], opset_version=12)
    meta = {
        "thresholds": ckpt.get("thresholds", {}),
        "feat_mean": ckpt.get("feat_mean", [0] * n_feat),
        "feat_std": ckpt.get("feat_std", [1] * n_feat),
        "size": ckpt.get("config", {}).get("size", 224),
        "labels": ckpt.get("config", {}).get("labels"),
    }
    meta_path = q_onnx.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    report["quality"] = {
        "source": str(args.quality), "onnx": str(q_onnx),
        "meta": str(meta_path), "size_mb": round(q_onnx.stat().st_size / 1e6, 2),
    }

    # ---- 一致性检查：PT vs ONNX ----
    import onnxruntime as ort

    sess = ort.InferenceSession(str(q_onnx), providers=["CPUExecutionProvider"])
    out_pt = model(dummy_x, dummy_h)
    out_onnx = sess.run(None, {"image": dummy_x.numpy().astype(np.float32),
                               "handcraft": dummy_h.numpy().astype(np.float32)})
    diff = max(float(np.abs(a.detach().numpy() - b).max()) for a, b in zip(out_pt, out_onnx))
    report["quality"]["max_abs_diff_vs_pt"] = round(diff, 6)

    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
