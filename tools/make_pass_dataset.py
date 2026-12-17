"""给 multisign_eval 打防伪码，生成 data/pass 数据集。"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.order_no import OrderNoRecognizer  # noqa: E402
from sigaudit.provenance import load_or_create_key, make_token, stamp_qr  # noqa: E402


def _read_image(path: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _is_pass(meta: dict) -> bool:
    slots = meta.get("slots") or []
    extras = meta.get("extra_signatures") or []
    if not any(s.get("signed") for s in slots) and not extras:
        return False
    if any(s.get("required") and not s.get("signed") for s in slots):
        return False
    if any(s.get("signed") and (s.get("clarity") == "blur" or s.get("completeness") == "broken")
           for s in slots):
        return False
    return not extras


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/multisign_eval")
    ap.add_argument("--out", default="data/pass")
    ap.add_argument("--registry", default="data/issued/ledger.jsonl")
    ap.add_argument("--key", default="configs/anti_counterfeit.key")
    ap.add_argument("--corner", default="bottom-left")
    ap.add_argument("--ratio", type=float, default=0.12)
    ap.add_argument("--include-fail", action="store_true",
                    help="包含缺签/模糊/断裂/栏外签名的样本（默认只取预期合格样本）")
    args = ap.parse_args()

    source = (ROOT / args.source).resolve()
    out = (ROOT / args.out).resolve()
    image_dir = out / "images"
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    key = load_or_create_key(ROOT / args.key)

    registry = ROOT / args.registry
    registry.parent.mkdir(parents=True, exist_ok=True)
    existing_records: list[dict] = []
    if registry.exists():
        for line in registry.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if str(rec.get("source", "")).startswith("ms_"):
                continue
            existing_records.append(rec)
    existing_ids = {str(r.get("order_id", "")) for r in existing_records}

    pass_metas: list[dict] = []
    ledger_rows: list[dict] = []
    new_registry_rows: list[dict] = []
    date_reader = OrderNoRecognizer()

    for line in (source / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        name = meta.get("file")
        order_no = str(meta.get("order_no") or "").strip()
        if not name or not order_no:
            continue
        if not args.include_fail and not _is_pass(meta):
            continue
        image = _read_image(source / "images" / name)
        if image is None:
            continue
        order_id = order_no
        company = str(meta.get("company") or "").strip()
        date = date_reader.recognize_order_time(image)
        token = make_token(order_id, key,
                           extra={"company": company, "date": date})
        stamped, box = stamp_qr(
            image, token, ratio=args.ratio, corner=args.corner, label="防伪码"
        )
        cv2.imwrite(str(image_dir / name), stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rec = {
            "order_id": order_id,
            "issued_at": int(time.time()),
            "token": token,
            "source": name,
            "image": name,
            "company": company,
            "date": date,
            "qr_box": [int(v) for v in box],
            "sha256": hashlib.sha256(stamped.tobytes()).hexdigest()[:16],
        }
        ledger_rows.append(rec)
        if order_id not in existing_ids:
            new_registry_rows.append(rec)
            existing_ids.add(order_id)
        new_meta = dict(meta)
        new_meta["issued"] = True
        new_meta["order_id"] = order_id
        new_meta["order_time"] = date
        new_meta["qr_box"] = rec["qr_box"]
        pass_metas.append(new_meta)

    (out / "meta.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in pass_metas),
        encoding="utf-8",
    )
    (out / "ledger.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ledger_rows),
        encoding="utf-8",
    )
    if new_registry_rows:
        registry.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n"
                    for r in existing_records + new_registry_rows),
            encoding="utf-8",
        )

    print(f"pass 数据集: {len(pass_metas)} 张 -> {out}")
    print(f"新增登记表记录: {len(new_registry_rows)} 条 -> {registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
