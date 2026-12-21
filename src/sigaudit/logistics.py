"""物流信息库辅助：地址补齐、筛选查询、单号自动生成。

新订单的发货/收货地址由用户在“新建物流订单”页面输入；历史数据没有地址来源，
因此按公司/客户确定性补齐示例地址。相同公司/客户会得到相同地址，方便筛选查询。
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .config import DatabaseConfig

_COMPANY_ADDRESSES = {
    "伟星集团物流有限公司": "浙江省台州市椒江区开发大道588号",
    "恒通仓储物流有限公司": "江苏省苏州市吴中区东方大道168号",
    "华东供应链管理有限公司": "上海市青浦区华新镇华隆路1777号",
    "顺达货运代理有限公司": "广东省深圳市宝安区福永街道广深公路旁物流园A区",
    "捷运国际货运有限公司": "广东省广州市黄埔区开创大道189号",
    "中远物流配送中心": "天津市滨海新区新港二号路35号",
}

_REGIONS = [
    ("上海市", "浦东新区"), ("上海市", "闵行区"), ("北京市", "朝阳区"), ("北京市", "海淀区"),
    ("广东省", "广州市天河区"), ("广东省", "深圳市南山区"), ("江苏省", "南京市鼓楼区"),
    ("江苏省", "苏州市工业园区"), ("浙江省", "杭州市西湖区"), ("浙江省", "宁波市鄞州区"),
    ("山东省", "青岛市市南区"), ("湖北省", "武汉市江汉区"), ("四川省", "成都市武侯区"),
    ("福建省", "厦门市思明区"), ("天津市", "滨海新区"), ("重庆市", "渝北区"),
]
_ROADS = [
    "人民路", "建设路", "解放路", "中山路", "新华路", "长江路", "北京路", "上海路",
    "科技大道", "物流大道", "兴业路", "滨海路", "春晖路", "金桥路", "港口路", "迎宾大道",
]
_BUILDINGS = ["1栋", "2栋", "3栋", "A座", "B座", "C座"]


def _digest(seed: str) -> bytes:
    return hashlib.sha1(seed.encode("utf-8")).digest()


def sender_address_for_company(company: str) -> str:
    company = str(company or "").strip()
    if not company:
        return ""
    fixed = _COMPANY_ADDRESSES.get(company)
    if fixed:
        return fixed
    h = _digest("sender:" + company)
    city, district = _REGIONS[h[0] % len(_REGIONS)]
    road = _ROADS[h[1] % len(_ROADS)]
    number = 1 + int.from_bytes(h[2:4], "big") % 999
    return f"{city}{district}{road}{number}号"


def receiver_address_for_customer(customer_name: str) -> str:
    customer_name = str(customer_name or "").strip()
    if not customer_name:
        return ""
    h = _digest("receiver:" + customer_name)
    city, district = _REGIONS[h[0] % len(_REGIONS)]
    road = _ROADS[h[1] % len(_ROADS)]
    number = 1 + int.from_bytes(h[2:4], "big") % 999
    building = _BUILDINGS[h[4] % len(_BUILDINGS)]
    return f"{city}{district}{road}{number}号{building}"


def fill_addresses(record: dict[str, Any]) -> dict[str, Any]:
    """返回补齐收发货地址后的记录副本；已有地址不覆盖。"""
    row = dict(record or {})
    if not str(row.get("sender_address") or "").strip():
        row["sender_address"] = sender_address_for_company(row.get("company", ""))
    if not str(row.get("receiver_address") or "").strip():
        row["receiver_address"] = receiver_address_for_customer(row.get("customer_name", ""))
    return row


def _date_text(value: str | None) -> str:
    raw = str(value or "").strip()
    if raw:
        try:
            return datetime.strptime(raw[:10], "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            pass
    return datetime.now().strftime("%Y-%m-%d")


def _local_order_numbers(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    result: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        order_no = str(rec.get("order_no") or "").strip()
        if order_no:
            result.add(order_no)
    return result


def _mysql_order_numbers(cfg: "DatabaseConfig") -> set[str]:
    import pymysql

    table = re.sub(r"[^A-Za-z0-9_]", "", str(cfg.table or "logistics_info"))
    connection = pymysql.connect(
        host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
        database=cfg.name, charset="utf8mb4", connect_timeout=int(cfg.connect_timeout),
        read_timeout=5, write_timeout=5,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT order_no FROM `{table}`")
            return {str(row[0]).strip() for row in cursor.fetchall() if row and row[0]}
    finally:
        connection.close()


def next_order_no(cfg: "DatabaseConfig", date_str: str | None = None) -> str:
    """按日期 + 数据库现有同日序号生成 YDYYYYMMDDNNN 单号。"""
    date_text = _date_text(date_str)
    prefix = "YD" + date_text.replace("-", "")
    backend = str(getattr(cfg, "backend", "local") or "local").strip().lower()
    if backend == "local":
        existing = _local_order_numbers(Path(cfg.path))
    elif backend == "mysql":
        existing = _mysql_order_numbers(cfg)
    else:
        existing = set()
    pattern = re.compile("^" + re.escape(prefix) + r"(\d+)$")
    max_seq = 0
    for order_no in existing:
        hit = pattern.match(order_no)
        if hit:
            max_seq = max(max_seq, int(hit.group(1)))
    seq = max_seq + 1
    while True:
        candidate = f"{prefix}{seq:03d}" if seq < 1000 else f"{prefix}{seq}"
        if candidate not in existing:
            return candidate
        seq += 1


def _contains(value: Any, query: str) -> bool:
    return query.lower() in str(value or "").lower()


def _filter_records(records: list[dict[str, Any]], filters: dict[str, Any]) -> list[dict[str, Any]]:
    company = str(filters.get("company") or "").strip()
    customer = str(filters.get("customer_name") or "").strip()
    order_no = str(filters.get("order_no") or "").strip()
    sender = str(filters.get("sender_address") or "").strip()
    receiver = str(filters.get("receiver_address") or "").strip()
    date_from = str(filters.get("date_from") or "").strip()[:10]
    date_to = str(filters.get("date_to") or "").strip()[:10]
    result = []
    for raw in records:
        rec = fill_addresses(raw)
        if company and not _contains(rec.get("company"), company):
            continue
        if customer and not _contains(rec.get("customer_name"), customer):
            continue
        if order_no and not _contains(rec.get("order_no"), order_no):
            continue
        if sender and not _contains(rec.get("sender_address"), sender):
            continue
        if receiver and not _contains(rec.get("receiver_address"), receiver):
            continue
        order_time = str(rec.get("order_time") or "")
        if date_from and order_time[:10] < date_from:
            continue
        if date_to and order_time[:10] > date_to:
            continue
        result.append(rec)
    result.sort(key=lambda r: (str(r.get("order_time") or ""), str(r.get("order_no") or "")), reverse=True)
    return result


def _load_local(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records


def _mysql_search(cfg: "DatabaseConfig", filters: dict[str, Any],
                  where: list[str], params: list[Any],
                  limit: int, offset: int) -> tuple[int, list[dict[str, Any]]]:
    import pymysql

    table = re.sub(r"[^A-Za-z0-9_]", "", str(cfg.table or "logistics_info"))
    connection = pymysql.connect(
        host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
        database=cfg.name, charset="utf8mb4", connect_timeout=int(cfg.connect_timeout),
        read_timeout=5, write_timeout=5, cursorclass=pymysql.cursors.DictCursor,
    )
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    try:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) AS n FROM `{table}`{clause}", params)
            total = int((cursor.fetchone() or {}).get("n") or 0)
            cursor.execute(
                f"SELECT company, order_no, "
                f"DATE_FORMAT(order_time, '%%Y-%%m-%%d %%H:%%i:%%s') AS order_time, "
                f"customer_name, sender_address, receiver_address "
                f"FROM `{table}`{clause} "
                f"ORDER BY order_time DESC, order_no DESC LIMIT %s OFFSET %s",
                params + [limit, offset],
            )
            rows = [fill_addresses(dict(row)) for row in cursor.fetchall()]
            return total, rows
    finally:
        connection.close()


def search_records(cfg: "DatabaseConfig", filters: dict[str, Any] | None = None,
                   limit: int = 200, offset: int = 0) -> dict[str, Any]:
    """按公司/客户/单号/地址/日期范围筛选。字段均做不区分大小写的包含匹配。"""
    filters = dict(filters or {})
    try:
        limit_i = max(1, min(int(limit), 1000))
    except (TypeError, ValueError):
        limit_i = 200
    try:
        offset_i = max(0, int(offset))
    except (TypeError, ValueError):
        offset_i = 0
    backend = str(getattr(cfg, "backend", "local") or "local").strip().lower()
    if backend == "local":
        matches = _filter_records(_load_local(Path(cfg.path)), filters)
        total = len(matches)
        items = matches[offset_i:offset_i + limit_i]
    elif backend == "mysql":
        where: list[str] = []
        params: list[Any] = []
        for field, key in (("company", "company"), ("customer_name", "customer_name"),
                           ("order_no", "order_no"), ("sender_address", "sender_address"),
                           ("receiver_address", "receiver_address")):
            value = str(filters.get(key) or "").strip()
            if value:
                where.append(f"`{field}` LIKE %s")
                params.append(f"%{value}%")
        date_from = str(filters.get("date_from") or "").strip()[:10]
        date_to = str(filters.get("date_to") or "").strip()[:10]
        if date_from:
            where.append("`order_time` >= %s")
            params.append(date_from + " 00:00:00")
        if date_to:
            where.append("`order_time` <= %s")
            params.append(date_to + " 23:59:59")
        total, items = _mysql_search(cfg, filters, where, params, limit_i, offset_i)
    else:
        raise ValueError(f"不支持的 database.backend: {backend}")
    return {
        "ok": True,
        "backend": backend,
        "total": total,
        "offset": offset_i,
        "limit": limit_i,
        "items": items,
    }


def _norm_order_no(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).strip().upper()


def get_record(cfg: "DatabaseConfig", order_no: str) -> dict[str, Any] | None:
    """按单号精确查询一条物流记录。"""
    target = _norm_order_no(order_no)
    if not target:
        return None
    backend = str(getattr(cfg, "backend", "local") or "local").strip().lower()
    if backend == "local":
        for row in _load_local(Path(cfg.path)):
            if _norm_order_no(row.get("order_no")) == target:
                return fill_addresses(row)
        return None
    if backend != "mysql":
        raise ValueError(f"不支持的 database.backend: {backend}")
    import pymysql

    table = re.sub(r"[^A-Za-z0-9_]", "", str(cfg.table or "logistics_info"))
    connection = pymysql.connect(
        host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
        database=cfg.name, charset="utf8mb4", connect_timeout=int(cfg.connect_timeout),
        read_timeout=5, write_timeout=5, cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                f"SELECT company, order_no, "
                f"DATE_FORMAT(order_time, '%%Y-%%m-%%d %%H:%%i:%%s') AS order_time, "
                f"customer_name, sender_address, receiver_address "
                f"FROM `{table}` WHERE UPPER(order_no)=UPPER(%s) LIMIT 1",
                (target,),
            )
            row = cursor.fetchone()
            return fill_addresses(dict(row)) if row else None
    finally:
        connection.close()


def companies(cfg: "DatabaseConfig") -> list[str]:
    """返回库内已出现的公司名，供搜索页输入建议使用。"""
    backend = str(getattr(cfg, "backend", "local") or "local").strip().lower()
    if backend == "local":
        records = _load_local(Path(cfg.path))
    elif backend == "mysql":
        import pymysql

        table = re.sub(r"[^A-Za-z0-9_]", "", str(cfg.table or "logistics_info"))
        connection = pymysql.connect(
            host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
            database=cfg.name, charset="utf8mb4", connect_timeout=int(cfg.connect_timeout),
        )
        try:
            with connection.cursor() as cursor:
                cursor.execute(f"SELECT DISTINCT company FROM `{table}` ORDER BY company")
                return sorted({str(row[0]).strip() for row in cursor.fetchall() if row and row[0]})
        finally:
            connection.close()
    else:
        return []
    return sorted({str(r.get("company") or "").strip() for r in records if r.get("company")})


def save_record(cfg: "DatabaseConfig", record: dict[str, Any]) -> bool:
    """写入一条完整物流记录；local 复用 info_match 的缓存失效逻辑。"""
    row = fill_addresses(record)
    required = ("company", "order_no", "order_time", "customer_name",
                "sender_address", "receiver_address")
    if not all(str(row.get(k) or "").strip() for k in required):
        return False
    backend = str(getattr(cfg, "backend", "local") or "local").strip().lower()
    if backend == "local":
        from .info_match import ensure_local_record

        return ensure_local_record(row, cfg)
    if backend != "mysql":
        raise ValueError(f"不支持的 database.backend: {backend}")
    import pymysql

    table = re.sub(r"[^A-Za-z0-9_]", "", str(cfg.table or "logistics_info"))
    connection = pymysql.connect(
        host=cfg.host, port=int(cfg.port), user=cfg.user, password=cfg.password,
        database=cfg.name, charset="utf8mb4", connect_timeout=int(cfg.connect_timeout),
        autocommit=False,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO `{table}` "
                "(company, order_no, order_time, customer_name, sender_address, receiver_address) "
                "VALUES (%s,%s,%s,%s,%s,%s) "
                "ON DUPLICATE KEY UPDATE company=VALUES(company), "
                "order_time=VALUES(order_time), customer_name=VALUES(customer_name), "
                "sender_address=VALUES(sender_address), receiver_address=VALUES(receiver_address)",
                (row["company"], row["order_no"], row["order_time"] + " 00:00:00",
                 row["customer_name"], row["sender_address"], row["receiver_address"]),
            )
        connection.commit()
    finally:
        connection.close()
    return True
