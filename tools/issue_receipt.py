"""回单签发：给回单贴带签名的防伪二维码，并写入签发登记表。

用法:
    python tools/issue_receipt.py --input data/handwriting_eval/images --limit 20 \
        --out data/issued --ledger data/issued/ledger.jsonl

产出的登记表既用于审核端查"订单是否存在"，也避免同一防伪码被重复使用。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.provenance import load_or_create_key, make_token, stamp_qr  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(src: Path):
    if src.is_dir():
        yield from sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    elif src.is_file():
        yield src


def read_image(path: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data/issued")
    ap.add_argument("--ledger", default="data/issued/ledger.jsonl")
    ap.add_argument("--key", default="configs/anti_counterfeit.key")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--corner", default="bottom-left")
    ap.add_argument("--ratio", type=float, default=0.12)
    ap.add_argument("--id-prefix", default="YD")
    args = ap.parse_args()

    key = load_or_create_key(args.key)
    out_dir = Path(args.out) / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = Path(args.ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    for i, img_path in enumerate(iter_images(Path(args.input))):
        if args.limit and i >= args.limit:
            break
        img = read_image(img_path)
        if img is None:
            continue
        order_id = f"{args.id_prefix}{hashlib.sha1(img_path.name.encode()).hexdigest()[:10].upper()}"
        token = make_token(order_id, key)
        stamped, box = stamp_qr(img, token, ratio=args.ratio, corner=args.corner)
        name = f"{img_path.stem}_issued.jpg"
        cv2.imwrite(str(out_dir / name), stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rec = {
            "order_id": order_id,
            "issued_at": int(time.time()),
            "token": token,
            "source": img_path.name,
            "image": name,
            "qr_box": [int(v) for v in box],
            "sha256": hashlib.sha256(stamped.tobytes()).hexdigest()[:16],
        }
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
    print(f"签发 {n} 张 -> {out_dir}，登记表 -> {ledger}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
