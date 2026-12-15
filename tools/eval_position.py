"""阶段2 独立验证：用真值检测框隔离检测器噪声，单独评估位置校验。

级联设计的价值在于"每层可独立验证"。位置校验的准确率如果混在端到端指标里，
就无法判断错误来自检测还是来自规则。本脚本用合成回单的**真值签名框**作为输入，
分别评测模板规则与版面分析两条路径：

    真值框 + 模板规则  -> 位置判断准确率
    真值框 + 版面分析  -> 位置判断准确率（无模板可用时的备选）

用法:
    python tools/eval_position.py --n 200
    python tools/eval_position.py --n 200 --method both
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.position import LayoutPositionChecker, PositionValidator  # noqa: E402
from sigaudit.schema import Detection  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--method", default="both", choices=["template", "layout", "both"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="outputs/eval_position.json")
    args = ap.parse_args()

    root = Path(args.data)
    metas = {}
    for line in (root / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            m = json.loads(line)
            metas[m["file"]] = m

    # 与 prepare_dataset 一致的测试集划分
    all_files = sorted(p.name for p in (root / "images").glob("*.jpg"))
    rng = random.Random(42)
    rng.shuffle(all_files)
    n = len(all_files)
    if args.split == "test":
        files = sorted(all_files[: int(n * 0.15)])
    elif args.split == "val":
        files = sorted(all_files[int(n * 0.15): int(n * 0.30)])
    else:
        files = sorted(all_files)
    files = [f for f in files if metas.get(f, {}).get("has_signature")][: args.n]

    tpl = PositionValidator(method="template", template_path="configs/templates.yaml",
                            margin=0.02, min_overlap=0.5, require_center=True)
    layout = LayoutPositionChecker()
    tpl_checker = tpl.template_checker

    results: dict[str, Counter] = {"template": Counter(), "layout": Counter()}
    rows = []
    for f in files:
        m = metas[f]
        img = cv2.imdecode(np.fromfile(str(root / "images" / f), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        box = m.get("box_px")
        if not box:
            continue
        det = Detection(box=tuple(float(v) for v in box), score=1.0)
        gt = "pass" if m["position"] == "in_slot" else "fail"
        row = {"file": f, "gt": gt, "template": m["template"]}

        r_tpl = tpl_checker.check(det, m["template"], (h, w))
        row["template_pred"] = r_tpl.status
        results["template"][(gt, r_tpl.status)] += 1

        if args.method in ("layout", "both"):
            r_lay = layout.check(det, img)
            row["layout_pred"] = r_lay.status
            results["layout"][(gt, r_lay.status)] += 1
        rows.append(row)

    def acc(c: Counter) -> dict:
        total = sum(c.values())
        correct = c[("pass", "pass")] + c[("fail", "fail")]
        return {
            "n": total,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "pass_as_pass": c[("pass", "pass")],
            "pass_as_fail": c[("pass", "fail")],
            "fail_as_fail": c[("fail", "fail")],
            "fail_as_pass": c[("fail", "pass")],
        }

    report = {k: acc(v) for k, v in results.items()}
    report["split"] = args.split
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
