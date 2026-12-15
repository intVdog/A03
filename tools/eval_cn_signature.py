"""对比：中文手写签名 vs 抽象连笔签名 —— 检测置信度 + 质量分级置信度。"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "src")
from ultralytics import YOLO  # noqa: E402

from sigaudit.calibration import calibrate_score, load_calibrator  # noqa: E402
from sigaudit.classifier import QualityGrader  # noqa: E402
from sigaudit.quality import compute_metrics, crop_roi  # noqa: E402


def read_gt(label_path: Path, w: int, h: int):
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            cx, cy, bw, bh = map(float, p[1:5])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def run(model, grader, images, labels_fn, conf=0.25, calibrator=None):
    tp = fn = fp = 0
    confs_raw, confs = [], []
    probs_c, probs_k = [], []
    cl = {"pass": 0, "fail": 0, "uncertain": 0}
    cm = {"pass": 0, "fail": 0, "uncertain": 0}
    metrics = {"lap_var": [], "fill_ratio": [], "largest_cc_ratio": [], "small_cc_count": []}
    for im_p in images:
        img = cv2.imread(im_p)
        h, w = img.shape[:2]
        gts = labels_fn(im_p, w, h)
        r = model.predict(im_p, conf=conf, imgsz=640, verbose=False)[0]
        preds = [] if r.boxes is None else list(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        for g in gts:
            ms = [float(c) for b, c in preds if iou(g, b) >= 0.5]
            if ms:
                tp += 1
                raw = max(ms)
                confs_raw.append(raw)
                confs.append(calibrate_score(raw, calibrator))
            else:
                fn += 1
        for b, c in preds:
            if not any(iou(b, g) >= 0.5 for g in gts):
                fp += 1
        if gts:
            g = gts[0]
            roi = crop_roi(img, g, 0.10)
            if roi.size:
                m = compute_metrics(roi)
                res = grader.grade_box(img, g)
                cl[res.clarity] = cl.get(res.clarity, 0) + 1
                cm[res.completeness] = cm.get(res.completeness, 0) + 1
                if res.probs:
                    probs_c.append(res.probs.get("clear", 0))
                    probs_k.append(res.probs.get("complete", 0))
                metrics["lap_var"].append(m.lap_var)
                metrics["fill_ratio"].append(m.fill_ratio)
                metrics["largest_cc_ratio"].append(m.largest_cc_ratio)
                metrics["small_cc_count"].append(m.small_cc_count)
    n = tp + fn
    return {
        "n": len(images), "gt": n, "tp": tp, "fn": fn, "fp": fp,
        "box_recall": round(tp / max(1, n), 3),
        "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 3),
        "mean_conf_raw": round(float(np.mean(confs_raw)) if confs_raw else 0.0, 3),
        "conf_p25": round(float(np.percentile(confs, 25)) if confs else 0.0, 3),
        "conf_p25_raw": round(float(np.percentile(confs_raw, 25)) if confs_raw else 0.0, 3),
        "clarity": cl, "completeness": cm,
        "p_clear": round(float(np.mean(probs_c)) if probs_c else 0.0, 3),
        "p_complete": round(float(np.mean(probs_k)) if probs_k else 0.0, 3),
        "metrics": {k: round(float(np.mean(v)), 3) if v else 0.0 for k, v in metrics.items()},
    }


def main() -> int:
    model = YOLO("weights/signature_yolo_best.pt")
    grader = QualityGrader(mode="mobilenet", checkpoint="weights/quality_mobilenetv3s.pt",
                           rule_thresholds={})
    calibrator = load_calibrator("configs/detector_calibration.json")

    cn_imgs = sorted(glob.glob("data/cn_signature/images/*.jpg"))
    cn_res = run(model, grader, cn_imgs,
                 lambda p, w, h: read_gt(Path(p.replace("/images/", "/labels/")).with_suffix(".txt"), w, h),
                 calibrator=calibrator)

    syn_imgs = sorted(glob.glob("data/detection/images/test/syn_*.jpg"))[:80]
    syn_res = run(model, grader, syn_imgs,
                  lambda p, w, h: read_gt(Path(p.replace("/images/", "/labels/")).with_suffix(".txt"), w, h),
                  calibrator=calibrator)

    print("中文手写签名:", json.dumps(cn_res, ensure_ascii=False))
    print("抽象连笔签名:", json.dumps(syn_res, ensure_ascii=False))

    out = {"cn_signature": cn_res, "abstract_stroke": syn_res}
    Path("outputs/eval_cn_signature.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
