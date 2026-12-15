"""中英文手写签名回单评测：按文种拆分检测/位置/质量/端到端表现。

用法:
    python tools/eval_handwriting.py --data data/handwriting_eval
    python tools/eval_handwriting.py --data data/handwriting_eval --out outputs/eval_handwriting.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def expected_verdict(m: dict) -> str:
    if not m.get("has_signature"):
        return "reject"
    if m.get("position") == "out_slot":
        return "reject"
    if m.get("clarity") == "blur":
        return "reject"
    if m.get("completeness") == "broken":
        return "reject"
    return "pass"


def new_acc() -> dict:
    return {
        "n": 0, "gt_boxes": 0, "tp": 0, "fn": 0, "fp": 0,
        "conf": [], "raw_conf": [], "presence_ok": 0,
        "pos_ok": 0, "pos_n": 0,
        "cla_ok": 0, "cla_n": 0,
        "cmp_ok": 0, "cmp_n": 0,
        "verdict_ok": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/handwriting_eval")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/eval_handwriting.json")
    ap.add_argument("--quality-ckpt", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--with-provenance", action="store_true",
                    help="把防伪码校验计入端到端判决（默认隔离）")
    args = ap.parse_args()

    root = Path(args.data)
    metas = {}
    for line in (root / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            m = json.loads(line)
            metas[m["file"]] = m

    cfg = PipelineConfig.from_yaml(args.config)
    if args.quality_ckpt:
        cfg.quality.checkpoint = args.quality_ckpt
    if args.weights:
        cfg.detector.weights = args.weights
    if not args.with_provenance:
        cfg.provenance.enabled = False
        cfg.decision.require_provenance = False
    pipe = SignatureAuditPipeline(cfg)

    stats: dict[str, dict] = {}
    for name in sorted(metas):
        m = metas[name]
        script = m.get("script") or "unsigned"
        st = stats.setdefault(script, new_acc())
        img_path = root / "images" / name
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = pipe.run(img, template=m.get("template"), image_name=name)
        st["n"] += 1

        gt_box = m.get("box_px")
        gt_has = bool(m.get("has_signature"))
        st["presence_ok"] += int(res.stage1.has_signature == gt_has)
        preds = res.stage1.detections
        if gt_box and gt_has:
            st["gt_boxes"] += 1
            matches = [d.score for d in preds if box_iou(d.box, gt_box) >= 0.5]
            raw_matches = [
                (d.raw_score if d.raw_score is not None else d.score)
                for d in preds if box_iou(d.box, gt_box) >= 0.5
            ]
            if matches:
                st["tp"] += 1
                st["conf"].append(max(matches))
                st["raw_conf"].append(max(raw_matches))
            else:
                st["fn"] += 1
        if gt_box:
            for d in preds:
                if box_iou(d.box, gt_box) < 0.5:
                    st["fp"] += 1

        if m.get("position") in ("in_slot", "out_slot") and res.stage2.status in ("pass", "fail"):
            st["pos_n"] += 1
            st["pos_ok"] += int(res.stage2.status == ("pass" if m["position"] == "in_slot" else "fail"))
        if m.get("clarity") in ("clear", "blur") and res.stage3.clarity in ("pass", "fail"):
            st["cla_n"] += 1
            st["cla_ok"] += int(res.stage3.clarity == ("pass" if m["clarity"] == "clear" else "fail"))
        if m.get("completeness") in ("complete", "broken") and res.stage3.completeness in ("pass", "fail"):
            st["cmp_n"] += 1
            st["cmp_ok"] += int(res.stage3.completeness == ("pass" if m["completeness"] == "complete" else "fail"))
        st["verdict_ok"] += int(res.verdict == expected_verdict(m))

    report = {}
    for k, v in stats.items():
        report[k] = {
            "n": v["n"],
            "presence_acc": round(v["presence_ok"] / max(1, v["n"]), 3),
            "box_recall": round(v["tp"] / max(1, v["gt_boxes"]), 3),
            "fp": v["fp"],
            "mean_conf": round(float(np.mean(v["conf"])) if v["conf"] else 0.0, 3),
            "mean_conf_raw": round(float(np.mean(v["raw_conf"])) if v["raw_conf"] else 0.0, 3),
            "position_acc": round(v["pos_ok"] / v["pos_n"], 3) if v["pos_n"] else None,
            "clarity_acc": round(v["cla_ok"] / v["cla_n"], 3) if v["cla_n"] else None,
            "completeness_acc": round(v["cmp_ok"] / v["cmp_n"], 3) if v["cmp_n"] else None,
            "verdict_acc": round(v["verdict_ok"] / max(1, v["n"]), 3),
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
