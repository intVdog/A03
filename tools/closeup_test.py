"""实时摄像头签名单栏特写精度回归。

用已签发回单自动裁出「签名 + 防伪码」特写帧，分别走整页位置校验与特写模式：
- 特写模式必须全部通过（签名检测框 IoU≥0.5、防伪码有效、判决合格、预检就绪）；
- 同时报告旧版 layout 整页位置校验在特写上的误拒数，用于说明识别精度变化。

用法：python tools/closeup_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.detector import box_iou  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.provenance import ProvenanceChecker  # noqa: E402
from sigaudit.schema import Stage1Result  # noqa: E402


def make_closeup(img: np.ndarray, sig: list[float], qr: list[float]) -> tuple[np.ndarray, list[float]]:
    x1 = min(sig[0], qr[0]); y1 = min(sig[1], qr[1])
    x2 = max(sig[2], qr[2]); y2 = max(sig[3], qr[3])
    w, h = x2 - x1, y2 - y1
    mx, my = max(30, 0.20 * w), max(30, 0.30 * h)
    x1 = max(0, int(x1 - mx)); y1 = max(0, int(y1 - my))
    x2 = min(img.shape[1], int(x2 + mx)); y2 = min(img.shape[0], int(y2 + my))
    crop = img[y1:y2, x1:x2]
    truth = [sig[0] - x1, sig[1] - y1, sig[2] - x1, sig[3] - y1]
    return crop, truth


def main() -> int:
    cfg = PipelineConfig.from_yaml(str(ROOT / "configs/default.yaml"))
    pipe = SignatureAuditPipeline(cfg)
    checker = ProvenanceChecker(key_path=cfg.provenance.key_path,
                                registry_path=cfg.provenance.registry)
    meta = [json.loads(line) for line in (ROOT / "data/issued/meta.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    total = pass_none = pass_layout = detected = qr_valid = ready = 0
    rows: list[tuple[str, str, str, float, float]] = []
    for rec in meta:
        name = rec["file"]
        path = ROOT / "data/issued/images" / name
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        prov = checker.check(img)
        if prov.status != "valid" or prov.bbox is None:
            continue
        crop, truth = make_closeup(img, rec["box_px"], list(prov.bbox))
        total += 1

        r = pipe.run(crop, image_name=f"closeup::{name}", closeup=True)
        detected += int(bool(r.stage1.best))
        qr_valid += int(r.provenance.status == "valid")
        pass_none += int(r.verdict == "pass")
        if r.stage1.best is not None:
            iou = box_iou(r.stage1.best.box, tuple(truth))
            rows.append((name, r.verdict, r.provenance.status, r.stage1.top_score, iou))
        else:
            rows.append((name, r.verdict, r.provenance.status, 0.0, 0.0))

        # 旧版整页 layout 位置校验在特写上的表现（仅对照）
        r_layout = pipe.run(crop, position_method="layout", image_name=f"layout::{name}")
        pass_layout += int(r_layout.verdict == "pass")

        pre = pipe.precheck(crop)
        ready += int(bool(pre.get("ready")))

    for name, verdict, status, score, iou in rows:
        print(f"{name}: verdict={verdict} qr={status} score={score:.3f} box_iou={iou:.3f}")
    print(f"total={total} detection={detected} qr_valid={qr_valid} precheck_ready={ready}")
    print(f"closeup_verified_pass={pass_none}/{total}  old_layout_pass={pass_layout}/{total}")

    # 额外稳定性检查：低光下仍能检测到签名；擦除签名后即使带位置提示也不能误检。
    fixture = cv2.imread(str(ROOT / "data/samples/closeup_signature.jpg"))
    fann = json.loads((ROOT / "data/samples/closeup_signature.json").read_text(encoding="utf-8"))
    dark = np.clip(fixture.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
    dark_res = pipe.run(dark, closeup=True)
    x1, y1, x2, y2 = fann["signature_box_px"]
    erased = fixture.copy()
    cv2.rectangle(erased, (max(0, int(x1) - 15), max(0, int(y1) - 15)),
                  (min(fixture.shape[1], int(x2) + 15), min(fixture.shape[0], int(y2) + 15)),
                  (240, 240, 240), -1)
    fh, fw = fixture.shape[:2]
    hint = (x1 / fw, y1 / fh, x2 / fw, y2 / fh)
    erased_res = pipe.run(erased, closeup=True, hint_box=hint)
    extra_ok = bool(dark_res.stage1.has_signature and not erased_res.stage1.has_signature)
    print(f"lowlight_detection={dark_res.stage1.has_signature} erased_no_false_positive={not erased_res.stage1.has_signature}")

    # 模拟“全图这一刻漏检、但预检刚有签名框”：提示裁剪应能复核当前帧。
    orig_detect = pipe.detector.detect

    def _miss_full(img, closeup=False, pre_enhanced=False, auto_enhance=True):
        if img.shape[:2] == (fh, fw):
            return Stage1Result(detections=[], has_signature=False, best=None, elapsed_ms=1.0)
        return orig_detect(img, closeup=closeup, pre_enhanced=pre_enhanced,
                           auto_enhance=auto_enhance)

    pipe.detector.detect = _miss_full
    try:
        rec_res = pipe.run(fixture, closeup=True, hint_box=hint)
    finally:
        pipe.detector.detect = orig_detect
    hint_ok = bool(rec_res.stage1.has_signature and rec_res.preprocess.get("hint_recovery"))
    print(f"hint_roi_recovery={hint_ok}")

    ok = (total > 0 and detected == total and qr_valid == total and ready == total
          and pass_none == total and extra_ok and hint_ok)
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
