"""把回单数据集导入 MySQL logistics_info 表。

图片里的日期由 OCR 识别；公司、单号、签名姓名优先取 meta.jsonl。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.order_no import OrderNoRecognizer  # noqa: E402

_WORKER: OrderNoRecognizer | None = None


def _ocr_date(image_path: str) -> str:
    global _WORKER
    if _WORKER is None:
        _WORKER = OrderNoRecognizer()
    image = cv2.imread(image_path)
    return _WORKER.recognize_order_time(image) if image is not None else ""


def _names(meta: dict) -> tuple[str, str]:
    slots = meta.get("slots") or []
    if slots:
        customer = driver = ""
        for slot in slots:
            if not slot.get("signed"):
                continue
            text = str(slot.get("text") or "").strip()
            if slot.get("role") == "customer":
                customer = text
            elif slot.get("role") == "driver":
                driver = text
        return customer, driver
    text = str(meta.get("text") or "").strip()
    if text and meta.get("has_signature"):
        return text, ""
    return "", ""


def _collect(root: Path, limit: int | None, names: set[str] | None = None) -> list[dict]:
    meta_path = root / "meta.jsonl"
    if not meta_path.exists():
        return []
    records: list[dict] = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        name = meta.get("file")
        order_no = str(meta.get("order_no") or "").strip()
        company = str(meta.get("company") or "").strip()
        if not name or not order_no or not company:
            continue
        if names and name not in names:
            continue
        image_path = root / "images" / name
        date = str(meta.get("date") or meta.get("order_time") or "")
        customer, driver = _names(meta)
        records.append({
            "company": company,
            "order_no": order_no,
            "order_time": date,
            "driver_name": driver or None,
            "customer_name": customer or None,
            "image_path": str(image_path) if image_path.is_file() else "",
        })
        if limit and len(records) >= limit:
            break
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", nargs="+", default=[
        "data/synthetic", "data/handwriting", "data/handwriting_eval",
        "data/issued", "data/multisign", "data/multisign_eval",
    ])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--names", nargs="*", default=None)
    args = ap.parse_args()

    import pymysql

    cfg = PipelineConfig.from_yaml(args.config).database
    records: list[dict] = []
    for item in args.data:
        root = (ROOT / item).resolve()
        records.extend(_collect(root, args.limit, set(args.names) if args.names else None))
    print(f"[db] 待导入 {len(records)} 条")

    need = [i for i, r in enumerate(records) if not r["order_time"] and r["image_path"]]
    if need:
        paths = [records[i]["image_path"] for i in need]
        workers = max(1, int(args.workers))
        print(f"[db] OCR 日期 {len(paths)} 张，workers={workers}")
        with mp.Pool(workers) as pool:
            for idx, date in zip(need, pool.imap(_ocr_date, paths, chunksize=8)):
                records[idx]["order_time"] = date

    rows = []
    skipped = 0
    for r in records:
        date = str(r["order_time"] or "").strip()
        if not date:
            skipped += 1
            continue
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
            continue
        rows.append((
            r["company"], r["order_no"], f"{date} 00:00:00",
            r["driver_name"], r["customer_name"],
        ))

    table = re.sub(r"[^A-Za-z0-9_]", "", cfg.table)
    connection = pymysql.connect(
        host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
        database=cfg.name, charset="utf8mb4", autocommit=False,
    )
    try:
        with connection.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO `{table}` "
                "(company, order_no, order_time, driver_name, customer_name) "
                "VALUES (%s,%s,%s,%s,%s) "
                "ON DUPLICATE KEY UPDATE "
                "company=VALUES(company), order_time=VALUES(order_time), "
                "driver_name=VALUES(driver_name), customer_name=VALUES(customer_name)",
                rows,
            )
        connection.commit()
    finally:
        connection.close()
    print(f"[db] 导入/更新 {len(rows)} 条，跳过无日期 {skipped} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
