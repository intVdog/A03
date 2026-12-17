"""低光增强 A/B 评测：模拟暗光/低对比/噪声，比较检测召回与置信度。

用法:
    python tools/bench_lowlight.py --n 40 --out outputs/bench_lowlight.json

对 data/detection 测试集的每张图，先生成一份"低光模拟"副本
（亮度衰减 + gamma + 高斯噪声 + 轻微模糊），再分别用
enhance.mode=off 与 enhance.mode=auto 的检测器推理，
按 YOLO 标签算 IoU>=0.5 的召回率与平均置信度。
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


def simulate_lowlight(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """模拟手机在暗光/弱光下拍回单：压亮度 + 降对比 + 噪声 + 轻微抖动模糊。"""
    factor = rng.uniform(0.26, 0.44)
    out = img.astype(np.float32) * factor
    # 冷色偏 + 提亮暗部，贴近真实手机夜景
    out[:, :, 0] *= rng.uniform(0.90, 1.0)
    out[:, :, 2] *= rng.uniform(1.0, 1.06)
    noise = rng.uniform(3.0, 9.0)
    out += np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    k = rng.choice([1, 3, 3, 5])
    if k > 1:
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def evaluate(detector: SignatureDetector, files: list[Path], labels_dir: Path, dark: bool,
             seed: int = 42) -> dict:
    rng = random.Random(seed)
    n_boxes = hit = 0
    confs: list[float] = []
    image_hit = 0
    n_img = 0
    for f in files:
        img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if dark:
            img = simulate_lowlight(img, rng)
        h, w = img.shape[:2]
        gts = load_labels(labels_dir / f"{f.stem}.txt", w, h)
        if not gts:
            continue
        n_img += 1
        res = detector.detect(img)
        preds = [d for d in res.detections]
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
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "signature_yolo_best.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "bench_lowlight.json"))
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
            "off": evaluate(off, files, lbl_dir, dark=False),
        },
        "simulated_lowlight": {
            "off": evaluate(off, files, lbl_dir, dark=True),
            "auto": evaluate(auto, files, lbl_dir, dark=True),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"正常光照        : {report['normal']['off']}")
    print(f"低光(无增强)    : {report['simulated_lowlight']['off']}")
    print(f"低光(自动增强)  : {report['simulated_lowlight']['auto']}")
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()