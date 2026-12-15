"""在检测验证集上拟合置信度校准（Platt scaling），生成 configs/detector_calibration.json。

原始 YOLO 分数在验证集上偏保守（原始 0.8+ 的框实际几乎全命中），校准后
`检测置信度` 更接近实测命中率；排序不变，所以 mAP 等指标不受影响。

用法:
    python tools/fit_calibration.py
    python tools/fit_calibration.py --config configs/default.yaml --out configs/detector_calibration.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.calibration import calibrate_score  # noqa: E402
from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.detector import box_iou  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402


def _load_split(root: Path, split: str, max_images: int = 0):
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    files = sorted(p for p in img_dir.glob("*.jpg"))
    if max_images:
        files = files[:max_images]
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = []
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                q = line.split()
                if len(q) >= 5:
                    _c, cx, cy, bw, bh = map(float, q[:5])
                    gts.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                                (cx + bw / 2) * w, (cy + bh / 2) * h))
        yield p, img, gts


def _collect(detector, root: Path, split: str, max_images: int = 0) -> list[tuple[float, bool]]:
    rows: list[tuple[float, bool]] = []
    n_img = 0
    for p, img, gts in _load_split(root, split, max_images):
        n_img += 1
        res = detector.detect(img)
        for d in res.detections:
            correct = any(box_iou(d.box, g) >= 0.5 for g in gts)
            rows.append((float(d.score), bool(correct)))
        if n_img % 100 == 0:
            print(f"[fit] {split}: {n_img} images, {len(rows)} boxes", flush=True)
    return rows


def _fit(rows: list[tuple[float, bool]]) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    scores = np.clip(np.array([s for s, _ in rows], dtype=np.float64), 1e-4, 1 - 1e-4)
    z = np.log(scores / (1.0 - scores)).reshape(-1, 1)
    y = np.array([ok for _, ok in rows], dtype=int)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(z, y)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def _brier(rows: list[tuple[float, bool]], calib: dict | None) -> float:
    if not rows:
        return 0.0
    return float(np.mean([(calibrate_score(s, calib) - float(ok)) ** 2 for s, ok in rows]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", default="data/detection/data.yaml")
    ap.add_argument("--out", default="configs/detector_calibration.json")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()

    cfg = PipelineConfig.from_yaml(args.config)
    cfg.detector.calibration = None  # 取原始分数才能拟合
    pipe = SignatureAuditPipeline(cfg)

    data_yaml = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(data_yaml["path"])
    print(f"[fit] weights={cfg.detector.weights} data={root}")
    rows = _collect(pipe.detector, root, "val", args.max_images)
    if not rows:
        raise SystemExit("验证集没有检测结果，无法拟合")
    a, b = _fit(rows)
    calib = {"a": a, "b": b}
    raw_brier = float(np.mean([(s - float(ok)) ** 2 for s, ok in rows]))
    cal_brier = _brier(rows, calib)
    print(f"[fit] val boxes={len(rows)} a={a:.4f} b={b:.4f} "
          f"Brier raw={raw_brier:.4f} -> calibrated={cal_brier:.4f}")
    print("[fit] 映射: " + "  ".join(
        f"{s:.2f}->{calibrate_score(s, calib):.3f}" for s in (0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)))

    report: dict = {
        "method": "platt",
        "a": a,
        "b": b,
        "weights": str(cfg.detector.weights),
        "fitted_on": str(root / "images" / "val"),
        "n_boxes": len(rows),
        "brier_raw": raw_brier,
        "brier_calibrated": cal_brier,
        "enhance_below": cfg.detector.enhance_below,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    if not args.no_test and "test" in data_yaml:
        trows = _collect(pipe.detector, root, "test", args.max_images)
        if trows:
            report["test"] = {
                "n_boxes": len(trows),
                "brier_raw": round(float(np.mean([(s - float(ok)) ** 2 for s, ok in trows])), 6),
                "brier_calibrated": round(_brier(trows, calib), 6),
            }
            print(f"[fit] test boxes={len(trows)} "
                  f"Brier raw={report['test']['brier_raw']:.4f} "
                  f"-> calibrated={report['test']['brier_calibrated']:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fit] 已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
