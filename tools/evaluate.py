"""评测：检测层指标 + 端到端审核指标。

两个子命令
----------
detect : 用 ultralytics 的标准验证流程算 mAP@0.5 / mAP@0.5:0.95 / P / R / F1，
         并额外给出"图像级有无签名"的准确率（业务真正关心的口径）。
audit  : 跑完整级联，对照合成回单的真值标签（清晰度/完整性/位置/有无签名），
         输出每一层的准确率与最终判决混淆矩阵。

用法:
    python tools/evaluate.py detect --weights weights/best.pt --data data/detection/data.yaml
    python tools/evaluate.py audit  --config configs/default.yaml --split test
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ detect
def evaluate_detector(weights: str, data: str, imgsz: int, conf: float, device: str,
                      split: str = "val") -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    metrics = model.val(data=data, split=split, imgsz=imgsz, conf=conf, device=device,
                        verbose=False, plots=False)
    rd = getattr(metrics, "results_dict", {}) or {}
    out = {
        "weights": weights,
        "split": split,
        "precision": float(rd.get("metrics/precision(B)", 0.0)),
        "recall": float(rd.get("metrics/recall(B)", 0.0)),
        "mAP50": float(rd.get("metrics/mAP50(B)", 0.0)),
        "mAP50_95": float(rd.get("metrics/mAP50-95(B)", 0.0)),
    }
    p, r = out["precision"], out["recall"]
    out["f1"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    # 图像级"有无签名"判定准确率（业务口径）
    import yaml

    with open(data, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["path"])
    img_dir = root / cfg[split]
    lbl_dir_name = str(cfg[split]).replace("images", "labels")
    lbl_dir = root / lbl_dir_name
    tp = tn = fp = fn = 0
    for img in sorted(img_dir.glob("*")):
        lbl = lbl_dir / f"{img.stem}.txt"
        has_gt = lbl.exists() and lbl.stat().st_size > 0
        res = model.predict(str(img), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        has_pred = res.boxes is not None and len(res.boxes) > 0
        if has_gt and has_pred:
            tp += 1
        elif has_gt and not has_pred:
            fn += 1
        elif not has_gt and has_pred:
            fp += 1
        else:
            tn += 1
    n = tp + tn + fp + fn
    out.update({
        "image_level": {
            "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round((tp + tn) / n, 4) if n else 0.0,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
            "specificity": round(tn / (tn + fp), 4) if (tn + fp) else 0.0,
        }
    })
    return out


# ------------------------------------------------------------------- audit
def load_synthetic_meta(root: Path) -> dict[str, dict]:
    meta_path = root / "meta.jsonl"
    if not meta_path.exists():
        return {}
    out = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                m = json.loads(line)
                out[m["file"]] = m
    return out


def expected_verdict(meta: dict) -> str:
    """把真值标签折算成"应得结论"（用于端到端准确率）。"""
    if not meta.get("has_signature"):
        return "reject"
    if meta.get("position") == "out_slot":
        return "reject"
    if meta.get("clarity") == "blur":
        return "reject"
    if meta.get("completeness") == "broken":
        return "reject"
    return "pass"


def evaluate_audit(config: str, split: str, data_root: str, limit: int | None,
                   out_json: str, quality_ckpt: str | None = None,
                   with_provenance: bool = False) -> dict:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sigaudit.config import PipelineConfig
    from sigaudit.pipeline import SignatureAuditPipeline

    cfg = PipelineConfig.from_yaml(config) if config else PipelineConfig()
    if quality_ckpt:
        cfg.quality.checkpoint = quality_ckpt
    if not with_provenance:  # 合成测试集没有防伪码，质量评测时隔离该门控
        cfg.provenance.enabled = False
        cfg.decision.require_provenance = False
    pipe = SignatureAuditPipeline(cfg)

    root = Path(data_root)
    meta = load_synthetic_meta(root)
    # 复现 prepare_dataset.py 的划分逻辑（seed=42 洗牌后按 15%/15% 切 test/val），
    # 保证这里评测的正是训练时未见过的测试集，而不是随手截取的前 N 张。
    import random

    all_files = sorted((root / "images").glob("*.jpg"))
    rng = random.Random(42)
    shuffled = list(all_files)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_val = int(n * 0.15)
    n_test = int(n * 0.15)
    if split == "test":
        files = shuffled[:n_test]
    elif split == "val":
        files = shuffled[n_test:n_test + n_val]
    else:
        files = shuffled
    files.sort()
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"{root / 'images'} 下没有图像")

    per_stage = {"clarity": [0, 0], "completeness": [0, 0], "position": [0, 0], "presence": [0, 0]}
    verdict_conf = Counter()
    verdict_ok = 0
    rows = []
    for f in files:
        m = meta.get(f.name, {})
        res = pipe.run(f, template=m.get("template"))
        exp = expected_verdict(m) if m else None
        got = res.verdict
        # 结论级：pass/reject 直接比；manual 视为"未自动定论"
        if exp is not None:
            verdict_conf[(exp, got)] += 1
            if got == exp:
                verdict_ok += 1

        if m.get("has_signature") is not None:
            gt = bool(m["has_signature"])
            per_stage["presence"][1] += 1
            per_stage["presence"][0] += int(res.stage1.has_signature == gt)
        if m.get("clarity") in ("clear", "blur"):
            gt = "pass" if m["clarity"] == "clear" else "fail"
            if res.stage3.clarity in ("pass", "fail"):
                per_stage["clarity"][1] += 1
                per_stage["clarity"][0] += int(res.stage3.clarity == gt)
        if m.get("completeness") in ("complete", "broken"):
            gt = "pass" if m["completeness"] == "complete" else "fail"
            if res.stage3.completeness in ("pass", "fail"):
                per_stage["completeness"][1] += 1
                per_stage["completeness"][0] += int(res.stage3.completeness == gt)
        if m.get("position") in ("in_slot", "out_slot"):
            gt = "pass" if m["position"] == "in_slot" else "fail"
            if res.stage2.status in ("pass", "fail"):
                per_stage["position"][1] += 1
                per_stage["position"][0] += int(res.stage2.status == gt)

        rows.append(res.summary_row())

    n = len(files)
    report = {
        "n": n,
        "verdict_accuracy": round(verdict_ok / n, 4) if n else 0.0,
        "verdict_confusion": {f"{k[0]}->{k[1]}": v for k, v in verdict_conf.items()},
        "stage_accuracy": {
            k: {"correct": v[0], "evaluated": v[1],
                "acc": round(v[0] / v[1], 4) if v[1] else None}
            for k, v in per_stage.items()
        },
        "verdict_counts": dict(Counter(r["verdict"] for r in rows)),
        "category_counts": dict(Counter(r.get("category", "") for r in rows if r.get("category"))),
        "avg_ms": round(float(np.mean([r["total_ms"] for r in rows])), 1) if rows else 0.0,
        "p95_ms": round(float(np.percentile([r["total_ms"] for r in rows], 95)), 1) if rows else 0.0,
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect")
    d.add_argument("--weights", required=True)
    d.add_argument("--data", default="data/detection/data.yaml")
    d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--conf", type=float, default=0.25)
    d.add_argument("--device", default="cpu")
    d.add_argument("--split", default="val")
    d.add_argument("--out", default="outputs/eval_detector.json")

    a = sub.add_parser("audit")
    a.add_argument("--config", default="configs/default.yaml")
    a.add_argument("--split", default="test")
    a.add_argument("--data-root", default="data/synthetic")
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--out", default="outputs/eval_audit.json")
    a.add_argument("--quality-ckpt", default=None)
    a.add_argument("--with-provenance", action="store_true",
                   help="把防伪码校验计入端到端判决（默认隔离，仅评检测/位置/质量）")

    args = ap.parse_args()
    if args.cmd == "detect":
        rep = evaluate_detector(args.weights, args.data, args.imgsz, args.conf, args.device, args.split)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        rep = evaluate_audit(args.config, args.split, args.data_root, args.limit, args.out,
                             getattr(args, "quality_ckpt", None),
                             getattr(args, "with_provenance", False))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
