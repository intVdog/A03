"""构建阶段3 的质量数据集：ROI 裁剪 + 传统指标 + 标签。

两路数据
--------
1. **合成回单**：有真值质量标签（clear/blur、complete/broken），作为监督训练主数据；
2. **公开签名数据**（Ultralytics/Signature、LibreYOLO）：没有质量标签，用传统指标
   做**预标注**，只保留"高置信"的样本（多为清晰完整），作为域内真实分布的补充。
   这正是方案里"传统指标用于预标注，而非最终判决"的落地方式。

输出
----
    data/quality/rois/*.jpg          裁剪后的 ROI
    data/quality/labels.csv          路径 / 两个标签 / 5 维手工特征 / 来源 / 划分

用法:
    python tools/build_quality_dataset.py
    python tools/build_quality_dataset.py --no-real        # 只用合成数据
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.quality import compute_metrics, crop_roi, prelabel  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_yolo_label(path: Path) -> list[tuple[float, float, float, float]]:
    """YOLO 归一化 (cx, cy, w, h) -> 原图 (x1, y1, x2, y2) 需要图像尺寸。"""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            try:
                out.append(tuple(float(v) for v in parts[1:5]))  # type: ignore[arg-type]
            except ValueError:
                continue
    return out


def yolo_to_xyxy(box, w: int, h: int) -> tuple[float, float, float, float]:
    cx, cy, bw, bh = box
    return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default="data/synthetic")
    ap.add_argument("--extra", nargs="*", default=["data/handwriting"],
                    help="额外带真值质量标签的合成数据目录（images/+labels/+meta.jsonl）")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/quality")
    ap.add_argument("--pad", type=float, default=0.10)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    # 预标注阈值（先给经验初值，标定后由 calibrate_thresholds 更新 config）
    ap.add_argument("--lap-thr", type=float, default=420.0)
    ap.add_argument("--fill-thr", type=float, default=0.055)
    ap.add_argument("--cc-thr", type=float, default=0.48)
    ap.add_argument("--small-cc-thr", type=int, default=14)
    args = ap.parse_args()

    out = Path(args.out)
    roi_dir = out / "rois"
    roi_dir.mkdir(parents=True, exist_ok=True)
    for f in roi_dir.glob("*.jpg"):
        f.unlink()

    rng = random.Random(args.seed)
    rows: list[dict] = []

    def add_row(roi: np.ndarray, clarity: int, completeness: int, source: str, name: str) -> bool:
        if roi is None or roi.size == 0 or min(roi.shape[:2]) < 12:
            return False
        m = compute_metrics(roi)
        fn = f"{source}_{name}.jpg"
        cv2.imwrite(str(roi_dir / fn), roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rows.append({
            "file": fn,
            "source": source,
            "clarity": clarity,          # 1=清晰, 0=模糊
            "completeness": completeness,  # 1=完整, 0=断裂/缺失
            "lap_var": round(m.lap_var, 4),
            "fill_ratio": round(m.fill_ratio, 6),
            "largest_cc_ratio": round(m.largest_cc_ratio, 6),
            "small_cc_count": m.small_cc_count,
            "stroke_width": round(m.stroke_width, 4),
        })
        return True

    # ---------------- 1) 合成数据：真值标签 ----------------
    for prefix, syn_dir in [("syn", Path(args.synthetic))] + [("hwr", Path(x)) for x in args.extra]:
        syn = syn_dir
        if not (syn / "images").is_dir():
            continue
        meta = {}
        if (syn / "meta.jsonl").exists():
            for line in (syn / "meta.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    m = json.loads(line)
                    meta[m["file"]] = m
        n_syn = 0
        for img_path in sorted((syn / "images").glob("*.jpg")):
            m = meta.get(img_path.name)
            if not m or not m.get("has_signature"):
                continue
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            box = m.get("box_px")
            if not box:
                continue
            roi = crop_roi(img, box, args.pad)
            clarity = 0 if m.get("clarity") == "blur" else 1
            complete = 0 if m.get("completeness") == "broken" else 1
            if add_row(roi, clarity, complete, prefix, img_path.stem):
                n_syn += 1
        print(f"{syn} ROI: {n_syn}")

    # ---------------- 2) 真实数据：传统指标预标注 ----------------
    n_real = 0
    if not args.no_real:
        for key in ("ultralytics_signature", "libreyolo_signatures"):
            root = Path(args.raw) / key
            if not root.exists():
                continue
            for img_dir in sorted(root.glob("*/images")):
                lbl_dir = img_dir.parent / "labels"
                for img_path in sorted(img_dir.iterdir()):
                    if img_path.suffix.lower() not in IMG_EXT:
                        continue
                    lbl = lbl_dir / f"{img_path.stem}.txt"
                    if not lbl.exists() and ".rf." in img_path.stem:
                        lbl = lbl_dir / f"{img_path.name.split('.rf.')[0]}.txt"
                    boxes = read_yolo_label(lbl)
                    if not boxes:
                        continue
                    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    for bi, b in enumerate(boxes):
                        roi = crop_roi(img, yolo_to_xyxy(b, w, h), args.pad)
                        if roi.size == 0 or min(roi.shape[:2]) < 24:
                            continue
                        m = compute_metrics(roi)
                        pl = prelabel(m, args.lap_thr, args.fill_thr, args.cc_thr, args.small_cc_thr)
                        # 只保留两侧都"高置信"的样本，不确定的丢掉（不猜）
                        if pl["clarity"] == "uncertain" or pl["completeness"] == "uncertain":
                            continue
                        clarity = 1 if pl["clarity"] == "clear" else 0
                        complete = 1 if pl["completeness"] == "complete" else 0
                        if add_row(roi, clarity, complete, key[:4], f"{img_path.stem}_{bi}"):
                            n_real += 1
        print(f"真实数据预标注 ROI: {n_real}")

    # ---------------- 3) 划分与落盘 ----------------
    rng.shuffle(rows)
    n = len(rows)
    n_val = int(n * args.val_ratio)
    n_test = int(n * args.test_ratio)
    for i, r in enumerate(rows):
        r["split"] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")

    fields = ["file", "source", "split", "clarity", "completeness",
              "lap_var", "fill_ratio", "largest_cc_ratio", "small_cc_count", "stroke_width"]
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})

    print(f"\n总计 {n} 个 ROI -> {out}")
    print("  来源    :", Counter(r["source"] for r in rows))
    print("  划分    :", Counter(r["split"] for r in rows))
    print("  清晰度  :", Counter(r["clarity"] for r in rows))
    print("  完整性  :", Counter(r["completeness"] for r in rows))
    print("  联合分布:", Counter((r["clarity"], r["completeness"]) for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
