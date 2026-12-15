"""按数据来源拆分检测表现（分析脚本，非交付主流程）。

用法: python outputs/_analyze_src.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "src")
from ultralytics import YOLO  # noqa: E402

WEIGHTS = "weights/signature_yolo_best.pt"
NAMES = {
    "syn": "合成回单(中文版式)",
    "ultr": "Ultralytics/Signature(视频帧)",
    "libr": "LibreYOLO(文档扫描)",
}


def load_gt(img_path: str):
    lbl = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    if not lbl.exists() or lbl.stat().st_size == 0:
        return []
    out = []
    for line in lbl.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            cx, cy, bw, bh = map(float, p[1:5])
            out.append((cx, cy, bw, bh))
    return out


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> int:
    model = YOLO(WEIGHTS)
    stats: dict[str, dict] = {}
    for split in ("val", "test"):
        for p in sorted(glob.glob(f"data/detection/images/{split}/*.jpg")):
            src = Path(p).name.split("_")[0]
            st = stats.setdefault(src, dict(n=0, gt_boxes=0, tp=0, fn=0, fp=0, img_ok=0,
                                            pos_conf=[], neg_top=[]))
            r = model.predict(p, conf=0.25, imgsz=512, verbose=False)[0]
            img = cv2.imread(p)
            h, w = img.shape[:2]
            preds = ([] if r.boxes is None else
                     [(b, float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(),
                                                    r.boxes.conf.cpu().numpy())])
            gtxy = [((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                    for cx, cy, bw, bh in load_gt(p)]
            st["n"] += 1
            has_pred = len(preds) > 0
            st["img_ok"] += int(has_pred == (len(gtxy) > 0))
            if has_pred:
                st["neg_top"].append(max(c for _, c in preds))
            for box in gtxy:
                st["gt_boxes"] += 1
                matches = [c for c, pb in [(c, b) for b, c in preds] if iou(box, pb) >= 0.5]
                if matches:
                    st["tp"] += 1
                    st["pos_conf"].append(max(matches))
                else:
                    st["fn"] += 1
            for pb, c in preds:
                if not any(iou(pb, g) >= 0.5 for g in gtxy):
                    st["fp"] += 1

    print(f"{'来源':<30s}{'图片':>6s}{'GT框':>6s}{'命中':>6s}{'漏检':>6s}{'误检':>6s}"
          f"{'框召回':>8s}{'TP均值置信':>11s}{'图片级ACC':>11s}")
    for k, v in stats.items():
        name = NAMES.get(k, k)
        rec = v["tp"] / max(1, v["gt_boxes"])
        mc = float(np.mean(v["pos_conf"])) if v["pos_conf"] else 0.0
        print(f"{name:<30s}{v['n']:6d}{v['gt_boxes']:6d}{v['tp']:6d}{v['fn']:6d}{v['fp']:6d}"
              f"{rec:8.3f}{mc:11.3f}{v['img_ok'] / v['n']:11.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
