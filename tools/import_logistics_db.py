"""把回单数据集导入物流信息库。

默认按 configs/default.yaml 的 database.backend 写入：
  * mysql：logistics_info 表（当前默认；需要 pymysql 和 MySQL）；
  * local：data/logistics_info.jsonl（无外部依赖的备用后端）。
公司、单号、客户名优先取 meta.jsonl；日期可在元数据里取，缺失时按需 OCR。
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
from sigaudit.logistics import fill_addresses  # noqa: E402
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
        record = {
            "company": company,
            "order_no": order_no,
            "order_time": date,
            "driver_name": driver or None,
            "customer_name": customer or None,
            "sender_address": str(meta.get("sender_address") or "").strip(),
            "receiver_address": str(meta.get("receiver_address") or "").strip(),
            "image_path": str(image_path) if image_path.is_file() else "",
        }
        records.append(fill_addresses(record))
        if limit and len(records) >= limit:
            break
    return records


_REQUIRED_FIELDS = ("company", "order_no", "order_time", "customer_name", "sender_address", "receiver_address")


def _record_complete(row: dict) -> bool:
    return all(str(row.get(k) or "").strip() for k in _REQUIRED_FIELDS)


def _write_local(path: Path, records: list[dict]) -> int:
    """合并写入 JSONL 本地物流库；只保留字段齐全的记录。"""
    existing: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            key = str(rec.get("order_no") or "").strip().upper()
            if key:
                existing[key] = rec
    changed = 0
    skipped = 0
    for r in records:
        key = str(r.get("order_no") or "").strip().upper()
        if not key:
            continue
        old = existing.get(key, {})
        row = {
            "order_no": r.get("order_no") or old.get("order_no") or "",
            "company": r.get("company") or old.get("company") or "",
            "order_time": r.get("order_time") or old.get("order_time") or "",
            "customer_name": r.get("customer_name") or old.get("customer_name") or "",
            "sender_address": r.get("sender_address") or old.get("sender_address") or "",
            "receiver_address": r.get("receiver_address") or old.get("receiver_address") or "",
        }
        row = fill_addresses(row)
        if not _record_complete(row):
            skipped += 1
            continue
        existing[key] = row
        changed += 1
    # 用户要求物流库中每个字段都必须有值：历史缺字段记录也一并补齐/剔除。
    existing = {k: fill_addresses(v) for k, v in existing.items()}
    existing = {k: v for k, v in existing.items() if _record_complete(v)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for key in sorted(existing):
            f.write(json.dumps(existing[key], ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"[db] 本地库写入 {len(existing)} 条（本次更新 {changed} 条，跳过缺字段 {skipped} 条）-> {path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", nargs="+", default=[
        "data/synthetic", "data/handwriting", "data/handwriting_eval",
        "data/issued", "data/multisign", "data/multisign_eval", "data/pass",
    ])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--ocr-dates", action="store_true",
                    help="对元数据缺日期的记录跑 OCR（本模式下可选开启）")
    ap.add_argument("--no-ocr-dates", action="store_true",
                    help="MySQL 模式也跳过日期 OCR")
    args = ap.parse_args()

    cfg = PipelineConfig.from_yaml(args.config).database
    backend = str(cfg.backend or "local").strip().lower()
    records: list[dict] = []
    for item in args.data:
        root = (ROOT / item).resolve()
        records.extend(_collect(root, args.limit, set(args.names) if args.names else None))
    print(f"[db] 待导入 {len(records)} 条")

    do_ocr = bool(args.ocr_dates) or (backend == "mysql" and not args.no_ocr_dates)
    need = [i for i, r in enumerate(records)
            if do_ocr and not r["order_time"] and r["image_path"]]
    if need:
        paths = [records[i]["image_path"] for i in need]
        workers = max(1, int(args.workers))
        print(f"[db] OCR 日期 {len(paths)} 张，workers={workers}")
        with mp.Pool(workers) as pool:
            for idx, date in zip(need, pool.imap(_ocr_date, paths, chunksize=8)):
                records[idx]["order_time"] = date

    if backend == "local":
        return _write_local(Path(cfg.path), records)

    if backend != "mysql":
        raise SystemExit(f"不支持的 database.backend: {cfg.backend}")
    import pymysql

    rows = []
    skipped = 0
    for r in records:
        date = str(r["order_time"] or "").strip()
        if not date:
            skipped += 1
            continue
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
            skipped += 1
            continue
        if not str(r.get("company") or "").strip() or not str(r.get("customer_name") or "").strip():
            skipped += 1
            continue
        row = fill_addresses(r)
        if not _record_complete(row):
            skipped += 1
            continue
        rows.append((
            row["company"], row["order_no"], f"{date} 00:00:00",
            row.get("driver_name"), row["customer_name"],
            row["sender_address"], row["receiver_address"],
        ))

    table = re.sub(r"[^A-Za-z0-9_]", "", cfg.table)
    connection = pymysql.connect(
        host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
        database=cfg.name, charset="utf8mb4", autocommit=False,
    )
    try:
        with connection.cursor() as cursor:
            # 数据集里存在零月日期（如 2024-00-12）；导入时保持原值，
            # 避免 MySQL 严格模式把这一行拒掉。仅影响当前导入连接。
            cursor.execute(
                "SET SESSION sql_mode = "
                "'ONLY_FULL_GROUP_BY,ERROR_FOR_DIVISION_BY_ZERO,NO_ENGINE_SUBSTITUTION'"
            )
            cursor.executemany(
                f"INSERT INTO `{table}` "
                "(company, order_no, order_time, driver_name, customer_name, "
                "sender_address, receiver_address) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s) "
                "ON DUPLICATE KEY UPDATE "
                "company=VALUES(company), order_time=VALUES(order_time), "
                "driver_name=VALUES(driver_name), customer_name=VALUES(customer_name), "
                "sender_address=VALUES(sender_address), "
                "receiver_address=VALUES(receiver_address)",
                rows,
            )
        connection.commit()
    finally:
        connection.close()
    print(f"[db] 导入/更新 {len(rows)} 条，跳过无日期 {skipped} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
