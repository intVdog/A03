#!/usr/bin/env python3
"""容器首次启动时把随镜像打包的业务数据合并进 MySQL 与签发登记表。

物流记录按 order_no 使用 INSERT IGNORE，已有记录和新建订单不会被覆盖。
签发登记表按 order_id 追加缺失条目，已有条目保持不变。
脚本可重复执行。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pymysql

APP_DIR = Path(__file__).resolve().parents[1]
SEED_DIR = APP_DIR / "seed"
LOGISTICS_SEED = SEED_DIR / "logistics_info.jsonl"
LEDGER_SEED = SEED_DIR / "issued_ledger.jsonl"
LEDGER_PATH = Path(os.environ.get("SIGAUDIT_LEDGER_PATH") or (APP_DIR / "data" / "issued" / "ledger.jsonl"))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def seed_logistics() -> int:
    rows = _read_jsonl(LOGISTICS_SEED)
    if not rows:
        print("[seed] 未找到物流种子数据，跳过", flush=True)
        return 0
    conn = pymysql.connect(
        host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYSQL_PORT", "3306")),
        user=os.environ.get("MYSQL_USER", "root"),
        password=os.environ.get("MYSQL_ROOT_PASSWORD", "123456"),
        database=os.environ.get("MYSQL_DATABASE", "logistics"),
        charset="utf8mb4",
        autocommit=False,
    )
    inserted = 0
    try:
        with conn.cursor() as cur:
            for r in rows:
                values = (
                    str(r.get("company") or "").strip(),
                    str(r.get("order_no") or "").strip(),
                    str(r.get("order_time") or "").strip()[:10],
                    str(r.get("customer_name") or "").strip() or None,
                    str(r.get("sender_address") or "").strip(),
                    str(r.get("receiver_address") or "").strip(),
                )
                if not values[0] or not values[1] or not values[2] or not values[4] or not values[5]:
                    continue
                cur.execute(
                    "INSERT IGNORE INTO logistics_info "
                    "(company, order_no, order_time, customer_name, sender_address, receiver_address) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    values,
                )
                inserted += int(cur.rowcount or 0)
        conn.commit()
    finally:
        conn.close()
    print(f"[seed] 物流记录写入 {inserted} 条，种子共 {len(rows)} 条", flush=True)
    return inserted


def seed_ledger() -> int:
    rows = _read_jsonl(LEDGER_SEED)
    if not rows:
        print("[seed] 未找到签发登记种子数据，跳过", flush=True)
        return 0
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_jsonl(LEDGER_PATH)
    known = {str(r.get("order_id") or "") for r in existing}
    appended = 0
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        for r in rows:
            order_id = str(r.get("order_id") or "")
            if not order_id or order_id in known:
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            known.add(order_id)
            appended += 1
    print(f"[seed] 签发登记追加 {appended} 条，当前共 {len(existing) + appended} 条", flush=True)
    return appended


def main() -> int:
    if not LOGISTICS_SEED.is_file() and not LEDGER_SEED.is_file():
        print("[seed] 未提供种子数据，跳过", flush=True)
        return 0
    seed_logistics()
    seed_ledger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
