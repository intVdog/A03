"""防伪码校验（批量）：解二维码 -> 验签 -> 查登记表。

用法:
    python tools/verify_provenance.py --input data/issued/images \
        --ledger data/issued/ledger.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.provenance import ProvenanceChecker  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--key", default="configs/anti_counterfeit.key")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-age-days", type=float, default=None)
    args = ap.parse_args()

    checker = ProvenanceChecker(args.key, args.ledger, args.max_age_days)
    src = Path(args.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]

    rows = []
    for p in files:
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        r = checker.check(img)
        rows.append({
            "file": p.name, "status": r.status, "order_id": r.payload.get("id"),
            "reason": r.reason, "n_qr": r.n_qr, "bbox": list(r.bbox) if r.bbox else None,
        })
        print(f"{p.name:42s} {r.status:8s} {str(r.payload.get('id') or ''):16s} {r.reason}")

    summary = dict(Counter(x["status"] for x in rows))
    print("汇总:", summary)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
