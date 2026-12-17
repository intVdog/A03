"""多方会签评测：按栏位评估检测、缺签/错签、质量和端到端判决。

用法:
    python tools/eval_multisign.py --data data/multisign_eval \
        --out outputs/eval_multisign.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402


def expected_verdict(m: dict) -> str:
    slots = m.get("slots") or []
    if not any(s.get("signed") for s in slots) and not m.get("extra_signatures"):
        return "reject"
    if any(s.get("required") and not s.get("signed") for s in slots):
        return "reject"
    if any(s.get("script") and (s.get("clarity") == "blur" or
                                s.get("completeness") == "broken") for s in slots if s.get("signed")):
        return "reject"
    if m.get("extra_signatures"):
        return "reject"
    return "pass"


def new_slot_stat() -> dict:
    return {"gt_signed": 0, "pred_signed": 0, "tp": 0, "fn": 0, "fp": 0,
            "quality_n": 0, "clarity_ok": 0, "completeness_ok": 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/multisign_eval")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/eval_multisign.json")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--quality-ckpt", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--with-provenance", action="store_true")
    args = ap.parse_args()

    root = Path(args.data)
    metas = []
    for line in (root / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            metas.append(json.loads(line))
    if args.limit:
        metas = metas[: args.limit]

    cfg = PipelineConfig.from_yaml(args.config)
    if args.weights:
        cfg.detector.weights = args.weights
    if args.quality_ckpt:
        cfg.quality.checkpoint = args.quality_ckpt
    if not args.with_provenance:
        cfg.provenance.enabled = False
        cfg.decision.require_provenance = False
    pipe = SignatureAuditPipeline(cfg)

    total = 0
    expected_dist: dict[str, int] = {}
    pred_dist: dict[str, int] = {}
    slot_stats: dict[str, dict] = defaultdict(new_slot_stat)
    script_stats: dict[str, dict] = defaultdict(new_slot_stat)
    extra_stats = {"n_gt_extra": 0, "n_pred_extra": 0, "out_of_slot_hit": 0}
    timings: list[float] = []
    bad_cases: list[dict] = []
    gt_missing_required = 0
    missing_false_pass = 0
    detection_miss = 0
    detection_false_pass = 0
    auto_n = 0
    auto_ok = 0
    auto_pass_n = 0
    auto_pass_ok = 0

    for m in metas:
        img_path = root / "images" / m["file"]
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = pipe.run(img, template=m.get("template"), image_name=m["file"])
        total += 1
        # 第一条推理包含模型懒加载/首次初始化，不纳入稳态延迟统计。
        if total > 1:
            timings.append(res.total_ms)
        exp = expected_verdict(m)
        expected_dist[exp] = expected_dist.get(exp, 0) + 1
        pred_dist[res.verdict] = pred_dist.get(res.verdict, 0) + 1

        # 逐栏位对比
        pred_by_role = {s.role: s for s in res.multisign.slots}
        for gt_slot in m.get("slots") or []:
            role = gt_slot["role"]
            st = slot_stats[role]
            ps = pred_by_role.get(role)
            gt_signed = bool(gt_slot.get("signed"))
            pred_signed = bool(ps and ps.signed)
            st["gt_signed"] += int(gt_signed)
            st["pred_signed"] += int(pred_signed)
            if gt_signed and pred_signed:
                st["tp"] += 1
            elif gt_signed and not pred_signed:
                st["fn"] += 1
            elif not gt_signed and pred_signed:
                st["fp"] += 1

            # 文种检测召回
            if gt_signed and gt_slot.get("script"):
                ss = script_stats[gt_slot["script"]]
                ss["gt_signed"] += 1
                ss["pred_signed"] += int(pred_signed)
                if pred_signed:
                    ss["tp"] += 1
                else:
                    ss["fn"] += 1

            # 质量：只统计模型明确 pass/fail 的已签栏
            if gt_signed and ps and ps.signed and ps.quality.clarity != "uncertain" \
                    and ps.quality.completeness != "uncertain":
                st["quality_n"] += 1
                st["clarity_ok"] += int(
                    ps.quality.clarity == ("pass" if gt_slot.get("clarity") == "clear" else "fail")
                )
                st["completeness_ok"] += int(
                    ps.quality.completeness == (
                        "pass" if gt_slot.get("completeness") == "complete" else "fail"
                    )
                )

            if gt_signed and not pred_signed:
                detection_miss += 1
                if res.verdict == "pass":
                    detection_false_pass += 1
            if gt_slot.get("required") and not gt_signed:
                gt_missing_required += 1
                if res.verdict == "pass":
                    missing_false_pass += 1

        extra_gt = m.get("extra_signatures") or []
        pred_extra = res.multisign.extras
        extra_stats["n_gt_extra"] += int(bool(extra_gt))
        extra_stats["n_pred_extra"] += int(bool(pred_extra))
        if extra_gt and any(e.kind == "out_of_slot" for e in pred_extra):
            extra_stats["out_of_slot_hit"] += 1

        if res.verdict in ("pass", "reject"):
            auto_n += 1
            if res.verdict == exp:
                auto_ok += 1
            if res.verdict == "pass":
                auto_pass_n += 1
                if exp == "pass":
                    auto_pass_ok += 1
        if res.verdict != exp:
            bad_cases.append({
                "file": m["file"], "slot_state": m.get("slot_state"),
                "template": m.get("template"), "expected": exp,
                "verdict": res.verdict, "reasons": res.reasons,
                "pred_slots": [
                    {"role": s.role, "signed": s.signed,
                     "clarity": s.quality.clarity, "completeness": s.quality.completeness}
                    for s in res.multisign.slots
                ],
                "gt_slots": [
                    {"role": s["role"], "signed": s["signed"],
                     "clarity": s.get("clarity"), "completeness": s.get("completeness")}
                    for s in (m.get("slots") or [])
                ],
            })

    def summarize_slot(st: dict) -> dict:
        gt = st["gt_signed"]
        qn = st["quality_n"]
        return {
            **st,
            "recall": round(st["tp"] / gt, 4) if gt else None,
            "clarity_acc": round(st["clarity_ok"] / qn, 4) if qn else None,
            "completeness_acc": round(st["completeness_ok"] / qn, 4) if qn else None,
        }

    timings.sort()
    report = {
        "n": total,
        "verdict_distribution": pred_dist,
        "expected_distribution": expected_dist,
        "slot_metrics": {k: summarize_slot(v) for k, v in slot_stats.items()},
        "script_detection": {k: summarize_slot(v) for k, v in script_stats.items()},
        "gt_missing_required": gt_missing_required,
        "missing_required_false_pass": missing_false_pass,
        "detection_miss": detection_miss,
        "detection_miss_false_pass": detection_false_pass,
        "extra": extra_stats,
        "auto_decision": {
            "n": auto_n, "correct": auto_ok,
            "accuracy": round(auto_ok / auto_n, 4) if auto_n else None,
            "auto_pass_n": auto_pass_n, "auto_pass_correct": auto_pass_ok,
            "auto_pass_precision": round(auto_pass_ok / auto_pass_n, 4) if auto_pass_n else None,
        },
        "manual_rate": round(1.0 - auto_n / total, 4) if total else None,
        "avg_ms": round(sum(timings) / len(timings), 1) if timings else None,
        "p95_ms": round(timings[int(0.95 * (len(timings) - 1))], 1) if timings else None,
        "bad_cases": bad_cases[:50],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
