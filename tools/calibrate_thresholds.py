"""双阈值标定 + 规则阈值分位标定。

为什么需要它
------------
"高于高阈值 -> 判通过 / 低于低阈值 -> 判不通过 / 中间区间 -> 转人工" 的三分决策，
只有在阈值与业务风险匹配时才有意义。本脚本在验证集上按**目标召回**反解阈值：

    hi = 正类分数的分位数，使得 (1 - target_pass_recall) 比例的好样本不会被误拒
    lo = 负类分数的分位数，使得 target_reject_recall 比例的坏样本被明确拒绝

中间区间即"拒识带"，宽度由两个目标值共同决定：想让误判更少，就把
target_pass_recall 调高、target_reject_recall 调低（拒识带变宽，转人工变多）。

同时用分位数法给出传统指标的初始阈值（清晰类分布的 5% 分位），
这正是方案里"用分位数作为模糊预标注初始线"的做法。

用法:
    python tools/calibrate_thresholds.py --data data/quality --ckpt weights/quality_mobilenetv3s.pt
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.classifier import MobileNetGrader  # noqa: E402
from sigaudit.quality import compute_metrics  # noqa: E402

FEATURES = ["lap_var", "fill_ratio", "largest_cc_ratio", "small_cc_count", "stroke_width"]


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """无依赖的 ROC-AUC（Mann-Whitney U）。"""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pick_thresholds(y: np.ndarray, probs: np.ndarray, target_pass_recall: float,
                    target_reject_recall: float, min_gap: float = 0.06) -> tuple[float, float]:
    pos = np.sort(probs[y == 1])
    neg = np.sort(probs[y == 0])
    # 正类要"通过"，所以 hi 取正类低分位
    hi = float(np.quantile(pos, max(0.0, 1.0 - target_pass_recall))) if len(pos) else 0.6
    # 负类要"被拒"，lo 取负类高分位
    lo = float(np.quantile(neg, target_reject_recall)) if len(neg) else 0.4
    if hi <= lo:
        mid = (hi + lo) / 2
        hi, lo = mid + min_gap / 2, mid - min_gap / 2
    hi = float(np.clip(hi, 0.05, 0.995))
    lo = float(np.clip(lo, 0.005, hi - min_gap))
    return hi, lo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/quality")
    ap.add_argument("--ckpt", default="weights/quality_mobilenetv3s.pt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--target-pass-recall", type=float, default=0.95,
                    help="好签名被判通过的目标比例")
    ap.add_argument("--target-reject-recall", type=float, default=0.75,
                    help="坏签名被明确拒绝的目标比例（其余转人工）")
    ap.add_argument("--out", default="outputs/calibration.json")
    ap.add_argument("--write-ckpt", action="store_true", help="把阈值写回权重文件")
    ap.add_argument("--write-config", action="store_true", help="把规则阈值写回 configs/default.yaml")
    args = ap.parse_args()

    data_dir = Path(args.data)
    with open(data_dir / "labels.csv", "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"{args.split} 划分为空")

    grader = MobileNetGrader(args.ckpt)
    p_clear, p_complete = [], []
    y_cla, y_cmp = [], []
    for r in rows:
        img = cv2.imread(str(data_dir / "rois" / r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        m = compute_metrics(img)
        pc, pk = grader._probs(img, m)
        p_clear.append(pc)
        p_complete.append(pk)
        y_cla.append(int(r["clarity"]))
        y_cmp.append(int(r["completeness"]))

    y_cla_a, y_cmp_a = np.array(y_cla), np.array(y_cmp)
    pc_a, pk_a = np.array(p_clear), np.array(p_complete)

    hi_c, lo_c = pick_thresholds(y_cla_a, pc_a, args.target_pass_recall, args.target_reject_recall)
    hi_k, lo_k = pick_thresholds(y_cmp_a, pk_a, args.target_pass_recall, args.target_reject_recall)

    def confusion(y, p, hi, lo) -> dict:
        pred = np.where(p >= hi, 1, np.where(p <= lo, 0, -1))
        decided = pred != -1
        correct = (pred[decided] == y[decided]).sum() if decided.any() else 0
        pos = y == 1
        return {
            "auto_pass": int((pred == 1).sum()),
            "auto_reject": int((pred == 0).sum()),
            "manual": int((pred == -1).sum()),
            "auto_acc": round(float(correct) / max(1, int(decided.sum())), 4),
            "pass_recall": round(float((pred[pos] == 1).sum()) / max(1, int(pos.sum())), 4),
            "reject_recall": round(float((pred[~pos] == 0).sum()) / max(1, int((~pos).sum())), 4),
        }

    # ---- 规则阈值：清晰类分布的 5% 分位 ----
    def feat(r, k):
        return float(r[k])

    clear_rows = [r for r in rows if r["clarity"] == "1"]
    complete_rows = [r for r in rows if r["completeness"] == "1"]
    rule = {
        "lap_var": float(np.quantile([feat(r, "lap_var") for r in clear_rows], 0.05)) if clear_rows else 420.0,
        "fill_ratio": float(np.quantile([feat(r, "fill_ratio") for r in complete_rows], 0.05)) if complete_rows else 0.055,
        "largest_cc_ratio": float(np.quantile([feat(r, "largest_cc_ratio") for r in complete_rows], 0.05))
        if complete_rows else 0.48,
        "small_cc_count": float(np.quantile([feat(r, "small_cc_count") for r in complete_rows], 0.95))
        if complete_rows else 14.0,
        "uncertain_band": 0.15,
    }

    report = {
        "split": args.split,
        "n": len(rows),
        "targets": {"pass_recall": args.target_pass_recall, "reject_recall": args.target_reject_recall},
        "clarity": {
            "auc": round(auc_score(y_cla_a, pc_a), 4),
            "thresholds": {"hi": round(hi_c, 4), "lo": round(lo_c, 4)},
            "confusion": confusion(y_cla_a, pc_a, hi_c, lo_c),
        },
        "completeness": {
            "auc": round(auc_score(y_cmp_a, pk_a), 4),
            "thresholds": {"hi": round(hi_k, 4), "lo": round(lo_k, 4)},
            "confusion": confusion(y_cmp_a, pk_a, hi_k, lo_k),
        },
        "rule_thresholds": {k: round(v, 6) if isinstance(v, float) else v for k, v in rule.items()},
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.write_ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ckpt["thresholds"] = {
            "clarity_hi": round(hi_c, 4), "clarity_lo": round(lo_c, 4),
            "completeness_hi": round(hi_k, 4), "completeness_lo": round(lo_k, 4),
        }
        torch.save(ckpt, args.ckpt)
        print(f"阈值已写回 {args.ckpt}")

    if args.write_config:
        import re

        cfg = Path("configs/default.yaml")
        text = cfg.read_text(encoding="utf-8")
        for k in ("lap_var", "fill_ratio", "largest_cc_ratio", "small_cc_count", "uncertain_band"):
            val = rule[k]
            sval = f"{int(val)}" if k == "small_cc_count" else f"{float(val):.4f}"
            text = re.sub(rf"^(\s*{k}:\s*).*$", rf"\g<1>{sval}", text, flags=re.M)
        cfg.write_text(text, encoding="utf-8")
        print(f"规则阈值已写回 {cfg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
