"""多帧窗口回归：取最佳帧、不做三帧平均；保留签名多数保护。"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.consensus import combine  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402


def main() -> int:
    cfg = PipelineConfig.from_yaml(str(ROOT / "configs/default.yaml"))
    pipe = SignatureAuditPipeline(cfg)
    good_img = cv2.imread(str(ROOT / "data/samples/closeup_signature.jpg"))
    blank_img = np.full_like(good_img, 255)

    good = pipe.run(good_img, closeup=True, image_name="good")
    other = pipe.run(good_img, closeup=True, image_name="good2")
    blank = pipe.run(blank_img, closeup=True, image_name="blank")
    checks = []

    out = combine([good, other, blank])
    cons = out.consensus or {}
    checks += [
        ("n_frames", cons.get("n_frames") == 3, cons.get("n_frames")),
        ("signature_votes", cons.get("signature_votes") == [True, True, False],
         cons.get("signature_votes")),
        ("signature_majority", cons.get("signature_majority") is True, cons.get("signature_majority")),
        ("per_frame_details", len(cons.get("frame_details") or []) == 3,
         len(cons.get("frame_details") or [])),
        ("best_frame_pass", out.verdict == "pass", out.verdict),
        ("best_frame_keeps_score", out.stage1.top_score > 0.8, out.stage1.top_score),
        ("no_average_fields", "confidence_mean" not in cons and "confidence_scores" not in cons,
         sorted(k for k in cons if "confidence" in k)),
    ]

    # 2 好 + 1 空：仍有签名多数，取有签名的好帧，合格。
    # 1 好 + 2 空：最佳帧仍有签名框，但多数保护把合格降为待人工，而不是丢掉签名。
    one_out = combine([good, blank, blank])
    one_cons = one_out.consensus or {}
    checks += [
        ("one_of_three_keeps_detection", one_out.stage1.has_signature
         and bool(one_out.stage1.detections), f"{one_out.stage1.has_signature}/{len(one_out.stage1.detections)}"),
        ("one_of_three_manual_guard", one_out.verdict == "manual"
         and one_cons.get("signature_majority") is False, one_out.verdict),
        ("one_of_three_reason", "consensus_uncertain" in (one_out.reasons or []), one_out.reasons),
    ]

    ok = True
    for name, passed, value in checks:
        print(f"{'ok' if passed else 'FAIL'}  {name}: {value}")
        ok = ok and passed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
