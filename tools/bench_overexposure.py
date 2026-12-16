"""过曝增强 A/B 评测：模拟高光溢出/墨迹被冲淡，比较检测召回与置信度。

用法:
    python tools/bench_overexposure.py --n 40 --out outputs/bench_overexposure.json

对 data/detection 测试集，先生成一份"过曝模拟"副本
（整体提亮 + 高光截断，黑色墨迹被抬到浅灰），再分别用
enhance.mode=off 与 enhance.mode=auto 的检测器推理，
按 YOLO 标签算 IoU>=0.5 的召回率、平均置信度与触发增强的图片数。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.detector import SignatureDetector  # noqa: E402
from sigaudit.enhance import EnhanceConfig  # noqa: E402


def load_labels(path: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = (float(x) for x in parts[:5])
        boxes.append(
            (max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h),
             min(w, (cx + bw / 2) * w), min(h, (cy + bh / 2) * h))
        )
    return boxes


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def simulate_overexposed(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """模拟强光/过曝拍照：整体抬亮 + 高光截断，连深色墨迹也被抬成浅灰。"""
    gain = rng.uniform(1.15, 1.35)
    bias = rng.uniform(100.0, 130.0)
    out = img.astype(np.float32) * gain + bias
    # 轻微高光扩散，贴近镜头眩光/过曝光晕
    k = rng.choice([1, 3])
    if k > 1:
        out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (k, k), 0).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def evaluate(detector: SignatureDetector, files: list[Path], labels_dir: Path,
             bright: bool, seed: int = 42) -> dict:
    rng = random.Random(seed)
    n_boxes = hit = 0
    confs: list[float] = []
    image_hit = 0
    n_img = 0
    n_enhanced = 0
    for f in files:
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if bright:
            img = simulate_overexposed(img, rng)
        h, w = img.shape[:2]
        gts = load_labels(labels_dir / f"{f.stem}.txt", w, h)
        if not gts:
            continue
        n_img += 1
        res = detector.detect(img)
        n_enhanced += int(bool(getattr(res, "enhanced", False)))
        preds = list(res.detections)
        img_ok = False
        for gt in gts:
            n_boxes += 1
            best = max((iou(gt, d.box) for d in preds), default=0.0)
            if best >= 0.5:
                hit += 1
                img_ok = True
                confs.append(max(d.score for d in preds if iou(gt, d.box) >= 0.5))
        image_hit += int(img_ok)
    return {
        "n_images": n_img,
        "n_boxes": n_boxes,
        "box_recall": round(hit / n_boxes, 4) if n_boxes else 0.0,
        "image_recall": round(image_hit / n_img, 4) if n_img else 0.0,
        "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
        "enhanced_images": n_enhanced,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "signature_yolo_best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "bench_overexposure.json"))
    args = ap.parse_args()

    img_dir = ROOT / "data" / "detection" / "images" / args.split
    lbl_dir = ROOT / "data" / "detection" / "labels" / args.split
    files = sorted(img_dir.glob("*.jpg"))
    random.Random(7).shuffle(files)
    files = files[: args.n]
    if not files:
        raise SystemExit(f"没有找到测试图: {img_dir}")

    common = dict(
        weights=args.weights, conf=0.25, iou=0.5, device="cpu",
        use_sahi=False, fallback_below=0.0, enhance_below=0.0, calibration=None,
    )
    off = SignatureDetector(enhance=EnhanceConfig(mode="off"), **common)
    auto = SignatureDetector(enhance=EnhanceConfig(mode="auto"), **common)

    report = {
        "n": len(files),
        "normal": {
            "off": evaluate(off, files, lbl_dir, bright=False),
            "auto": evaluate(auto, files, lbl_dir, bright=False),
        },
        "simulated_overexposed": {
            "off": evaluate(off, files, lbl_dir, bright=True),
            "auto": evaluate(auto, files, lbl_dir, bright=True),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"正常光照(无增强)      : {report['normal']['off']}")
    print(f"正常光照(自动增强)    : {report['normal']['auto']}")
    print(f"过曝(无增强)          : {report['simulated_overexposed']['off']}")
    print(f"过曝(自动增强)        : {report['simulated_overexposed']['auto']}")
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()