"""回单识别字段与 MySQL 物流信息库的比对。"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from .config import DatabaseConfig
from .logistics import fill_addresses

FIELD_LABELS = [
    ("company", "公司"),
    ("order_no", "单号"),
    ("order_time", "时间"),
    ("customer_name", "客户名"),
]


def _norm_text(value: Any) -> str:
    return re.sub(r"[\s·.,，。()（）]", "", str(value or "")).strip()


def _norm_name(value: Any) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", str(value or "")).lower()


def _date_part(value: Any) -> str:
    match = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", str(value or ""))
    if not match:
        return ""
    year, month, day = match.groups()
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def _same(key: str, a: Any, b: Any) -> bool:
    if key == "customer_name":
        return _norm_name(a) == _norm_name(b)
    if key == "order_time":
        return _date_part(a) == _date_part(b) and bool(_date_part(a))
    if key == "order_no":
        return _norm_text(a).upper() == _norm_text(b).upper()
    return _norm_text(a) == _norm_text(b)


def _field_row(key: str, label: str, recognized: Any, database: Any) -> dict[str, Any]:
    rec = str(recognized or "").strip()
    db = str(database or "").strip()
    if not db:
        # 库侧没有该字段时，按识别结果区分：
        #   识别也没有 → 未检测到该字段；
        #   识别有内容 → 与库中记录不匹配。
        status = "mismatch" if rec else "ignored"
    elif not rec:
        status = "unverified"
    else:
        status = "match" if _same(key, rec, db) else "mismatch"
    return {
        "key": key,
        "label": label,
        "recognized": rec,
        "database": db,
        "status": status,
    }


_LOCAL_CACHE_LOCK = threading.Lock()
_LOCAL_CACHE: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
_LOCAL_WRITE_LOCK = threading.Lock()


def ensure_local_record(record: dict[str, Any], cfg: DatabaseConfig) -> bool:
    """向本地物流库追加一条新订单；已存在时不覆盖。"""
    if not cfg.enabled or str(cfg.backend or "local").strip().lower() != "local":
        return False
    order_no = str(record.get("order_no") or "").strip()
    if not order_no:
        return False
    # 物流库中每条记录都要求字段齐全；地址缺失时按公司/客户补齐。
    record = fill_addresses(record)
    if not all(str(record.get(k) or "").strip()
               for k in ("company", "order_no", "order_time", "customer_name",
                         "sender_address", "receiver_address")):
        return False
    key = _norm_text(order_no).upper()
    path = Path(cfg.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCAL_WRITE_LOCK:
        existing: set[str] = set()
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                existing.add(_norm_text(rec.get("order_no")).upper())
        if key in existing:
            return False
        row = {
            "order_no": order_no,
            "company": str(record.get("company") or "").strip(),
            "order_time": str(record.get("order_time") or "").strip(),
            "customer_name": str(record.get("customer_name") or "").strip(),
            "sender_address": str(record.get("sender_address") or "").strip(),
            "receiver_address": str(record.get("receiver_address") or "").strip(),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with _LOCAL_CACHE_LOCK:
        _LOCAL_CACHE.pop(str(path), None)
    return True


def _local_record(order_no: str, cfg: DatabaseConfig) -> dict[str, Any] | None:
    path = Path(cfg.path)
    if not path.is_file():
        raise FileNotFoundError(f"本地物流库不存在: {path}")
    mtime = path.stat().st_mtime_ns
    with _LOCAL_CACHE_LOCK:
        cached = _LOCAL_CACHE.get(str(path))
        if cached is not None and cached[0] == mtime:
            records = cached[1]
        else:
            records = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                key = _norm_text(rec.get("order_no")).upper()
                if key:
                    records[key] = rec
            _LOCAL_CACHE[str(path)] = (mtime, records)
    return records.get(_norm_text(order_no).upper())


def _fetch_record(order_no: str, cfg: DatabaseConfig) -> dict[str, Any] | None:
    backend = str(cfg.backend or "local").strip().lower()
    if backend == "local":
        return _local_record(order_no, cfg)
    if backend != "mysql":
        raise ValueError(f"不支持的 database.backend: {cfg.backend}")

    import pymysql

    connection = pymysql.connect(
        host=cfg.host,
        port=int(cfg.port),
        user=cfg.user,
        password=cfg.password,
        database=cfg.name,
        charset="utf8mb4",
        connect_timeout=int(cfg.connect_timeout),
        read_timeout=5,
        write_timeout=5,
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            table = re.sub(r"[^A-Za-z0-9_]", "", cfg.table)
            cursor.execute(
                f"SELECT company, order_no, "
                f"DATE_FORMAT(order_time, '%%Y-%%m-%%d %%H:%%i:%%s') AS order_time, "
                f"customer_name FROM `{table}` WHERE order_no=%s LIMIT 1",
                (order_no,),
            )
            return cursor.fetchone()
    finally:
        connection.close()


def match_info(recognized: dict[str, Any], cfg: DatabaseConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = {
        "enabled": bool(cfg.enabled),
        "backend": str(cfg.backend or "local"),
        "order_no": str(recognized.get("order_no") or ""),
        "record": None,
        "fields": [],
        "mismatched": [],
        "unverified": [],
    }
    if not cfg.enabled:
        return {**base, "status": "disabled", "summary": "信息比对未启用",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    order_no = str(recognized.get("order_no") or "").strip()
    if not order_no:
        return {**base, "status": "no_order_no", "summary": "未识别到单号",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    try:
        record = _fetch_record(order_no, cfg)
    except Exception as exc:  # noqa: BLE001
        return {**base, "status": "db_error", "reason": str(exc),
                "summary": "数据库比对失败",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    if record is None:
        return {**base, "status": "not_found", "summary": "单号无效",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    fields = [
        _field_row(key, label, recognized.get(key), record.get(key))
        for key, label in FIELD_LABELS
    ]
    mismatched = [f["label"] for f in fields if f["status"] == "mismatch"]
    unverified = [f["label"] for f in fields if f["status"] == "unverified"]
    if mismatched:
        status = "mismatch"
        summary = "、".join(mismatched) + "不匹配"
    elif unverified:
        status = "partial"
        summary = "无法比对：" + "、".join(unverified)
    else:
        status = "match"
        summary = "信息一致"
    return {
        **base,
        "status": status,
        "record": record,
        "fields": fields,
        "mismatched": mismatched,
        "unverified": unverified,
        "summary": summary,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def apply_info_match(result: Any, info: dict[str, Any]) -> None:
    """把数据库比对结果并入最终判决和原因。"""
    status = info.get("status")
    if not status or status in ("match", "disabled"):
        return
    reason = {
        "mismatch": "info_mismatch",
        "not_found": "info_not_found",
        "no_order_no": "no_order_no",
        "db_error": "db_error",
        "partial": "info_partial",
    }.get(status, "info_mismatch")

    reasons = list(result.decision.reasons)
    if reason not in reasons:
        reasons.insert(0, reason)
    current = result.verdict
    if status in ("mismatch", "not_found"):
        verdict = "reject"
    elif current == "pass":
        verdict = "manual"
    else:
        verdict = current

    result.decision.verdict = verdict
    result.decision.reasons = reasons
    result.verdict = verdict
    result.reasons = reasons
    from .decision import derive_category

    result.category, result.category_detail = derive_category(
        result.stage1.has_signature, verdict, reasons
    )
