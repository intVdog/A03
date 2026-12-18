"""回单签名审核 Web 服务（标准库 http.server）。

前端在 `app/static/`（index.html / style.css / app.js），后端负责静态资源、
示例库、推理接口与单号识别。权重启动时加载一次常驻内存，符合批量审核的部署形态。

用法:
    python app/webapp.py --config configs/default.yaml --port 7860
    python app/webapp.py --port 7860 --no-provenance   # 课程演示：关闭防伪码门控
    浏览器打开 http://127.0.0.1:7860

接口:
    GET  /                      前端页面
    GET  /generator             新建物流订单页面（/orders/new 同页）
    GET  /logistics             查询物流信息页面
    GET  /static/<file>         静态资源
    GET  /api/health            模型与流水线状态
    GET  /api/samples           示例回单列表（带真值、单号）
    GET  /sample/<name>         示例回单图片
    POST /api/audit             审核一张图（可带 rectify/source/template/position）
         multipart: file=<图片>           （上传）
         application/json: {"sample": "syn_00010.jpg"}  （示例库）
    POST /api/precheck          摄像头低分辨率预检（边缘/质量/二维码/低置信门控）
    POST /api/camera/frame      摄像头滚动窗口：每提交 1 帧，返回最近连续 3 帧的综合结果
    POST /api/audit_consensus   一次性提交 2~4 帧做综合（批处理/离线补传/调试）
    POST /api/jobs              批量/多页 PDF 异步任务，返回 job_id
    GET  /api/jobs/<id>         轮询任务进度与结果
    GET  /api/logistics/search  按公司/客户/单号/发货地址/收货地址/日期筛选物流记录
    GET  /api/logistics/meta    物流库公司与总条数
    POST /api/logistics/orders  新建物流订单：自动单号 + 回单 PDF + 写入物流库
    POST /api/generate          兼容旧路径，功能同 /api/logistics/orders（可手填单号/日期）

返回 JSON 同时包含扁平字段（兼容旧用法）与分层结构（detections / slot / quality / timings）。
"""
from __future__ import annotations

import argparse
import base64
import cgi
import hashlib
import json
import mimetypes
import queue
import random
import re
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit import auth as auth_store  # noqa: E402
from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.consensus import combine as combine_frames  # noqa: E402
from sigaudit.decision import REASON_TEXT, VERDICT_TEXT  # noqa: E402
from sigaudit.info_match import apply_info_match, match_info  # noqa: E402
from sigaudit.logistics import (companies, fill_addresses, next_order_no,
                                save_record, search_records)  # noqa: E402
from sigaudit.order_no import OrderNoRecognizer  # noqa: E402
from sigaudit.pdf import is_pdf, render_pdf_pages  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.provenance import load_or_create_key  # noqa: E402
from sigaudit.qwen_ocr import QwenOCR  # noqa: E402
from sigaudit.receipt_generator import build_receipt  # noqa: E402
from sigaudit.sign_text import SignatureTextRecognizer  # noqa: E402
from sigaudit.utils import annotate  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
# 示例库：合成回单（中文版式）+ 中英文手写签名回单（均为带真值的评测集）
SAMPLE_DIR = ROOT / "data" / "synthetic" / "images"
META_PATH = ROOT / "data" / "synthetic" / "meta.jsonl"
SAMPLE_ROOTS = [
    (ROOT / "data" / "synthetic", ROOT / "data" / "synthetic" / "images"),
    (ROOT / "data" / "handwriting_eval", ROOT / "data" / "handwriting_eval" / "images"),
    (ROOT / "data" / "issued", ROOT / "data" / "issued" / "images"),
    (ROOT / "data" / "pass", ROOT / "data" / "pass" / "images"),
]
MAX_UPLOAD = 25 * 1024 * 1024
MAX_JOB_UPLOAD = 300 * 1024 * 1024
MAX_FRAME_UPLOAD = 80 * 1024 * 1024
MAX_BATCH_FILES = 100
MAX_PDF_PAGES = 200
JOB_MAX_KEEP = 50
JOB_MAX_PAGES = 250

PIPE: SignatureAuditPipeline | None = None
CFG: PipelineConfig | None = None
SAMPLES: list[dict] = []
META: dict[str, dict] = {}
SAMPLE_PATHS: dict[str, Path] = {}
LOCK = threading.Lock()
ORDER_CACHE_PATH = ROOT / "data" / "order_no_cache.json"
SAMPLE_FIELD_CACHE_PATH = ROOT / "data" / "sample_fields_cache.json"
ORDER_CACHE: dict[str, str] = {}
ORDER_RECOGNIZER: OrderNoRecognizer | None = None
ORDER_LOCK = threading.Lock()
ORDER_CREATE_LOCK = threading.Lock()
GENERATOR_LOCK = threading.Lock()
SIGN_TEXT_RECOGNIZER: SignatureTextRecognizer | None = None
QWEN_OCR: QwenOCR | None = None
RECEIPT_FIELD_CACHE: dict[str, dict] = {}
OCR_AVAILABLE = importlib.util.find_spec("rapidocr_onnxruntime") is not None

# ---------------------------------------------------------------- 批处理任务队列
# 推理模型常驻且非线程安全；用单后台 worker + 队列把 HTTP 请求和重推理解耦，
# 前端轮询进度，不会因为一批回单而阻塞或 HTTP 超时。
@dataclass
class BatchJob:
    id: str
    created: float
    status: str = "queued"          # queued | running | done | error
    total: int = 0
    processed: int = 0
    results: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    error: str = ""
    inputs: list[tuple[str, bytes]] = field(default_factory=list)
    options: dict = field(default_factory=dict)


class BadRequest(Exception):
    pass


class NotFound(Exception):
    pass


class ServiceUnavailable(Exception):
    pass


JOBS: "OrderedDict[str, BatchJob]" = OrderedDict()
JOB_Q: "queue.Queue[str | None]" = queue.Queue()
JOB_LOCK = threading.Lock()
JOB_THREAD: threading.Thread | None = None


def prune_jobs() -> None:
    finished = [jid for jid, j in JOBS.items() if j.status in ("done", "error")]
    while len(JOBS) >= JOB_MAX_KEEP and finished:
        JOBS.pop(finished.pop(0), None)


def submit_job(inputs: list[tuple[str, bytes]], options: dict) -> BatchJob:
    job = BatchJob(id=uuid.uuid4().hex[:12], created=time.time(), inputs=inputs, options=options)
    with JOB_LOCK:
        prune_jobs()
        JOBS[job.id] = job
    JOB_Q.put(job.id)
    return job


def _job_state(job: BatchJob) -> dict:
    with JOB_LOCK:
        data = {
            "job_id": job.id, "status": job.status, "total": job.total,
            "processed": job.processed, "error": job.error,
            "errors": list(job.errors),
        }
        if job.status == "done":
            data["results"] = list(job.results)
        return data


def _run_job(job_id: str) -> None:
    global PIPE
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        job.status = "running"
    try:
        if PIPE is None:
            raise ServiceUnavailable("模型尚未加载")
        items: list[tuple[str, np.ndarray]] = []
        errors: list[dict] = []
        remaining = JOB_MAX_PAGES
        for name, data in job.inputs:
            if is_pdf(name):
                try:
                    pages = render_pdf_pages(data, name=name, dpi=200, max_pages=max(1, remaining))
                except Exception as exc:  # noqa: BLE001
                    errors.append({"name": name, "error": str(exc)})
                    continue
                if len(pages) >= remaining:
                    errors.append({"name": name, "error": f"PDF 超过总页数上限（{JOB_MAX_PAGES} 页）"})
                for pno, img in pages:
                    items.append((f"{name} · 第{pno}页", img))
                    remaining -= 1
                    if remaining <= 0:
                        break
            else:
                img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    errors.append({"name": name, "error": "无法解码图片"})
                else:
                    items.append((name, img))
            if remaining <= 0:
                break
        with JOB_LOCK:
            job.total = len(items) + len(errors)
            job.errors = errors
        opt = job.options
        for name, img in items:
            try:
                header_fields = recognize_receipt_fields(img)
            except Exception:  # noqa: BLE001
                header_fields = {"order_no": "", "company": "", "order_time": ""}
            header_holder = {"fields": dict(header_fields)}
            order_guard = None
            if CFG is not None and CFG.database.enabled:
                order_guard, header_holder = _make_order_guard(header_fields)
            with LOCK:
                res = PIPE.run(img, template=opt.get("template") or None,
                               image_name=name, position_method=opt.get("position"),
                               rectify=bool(opt.get("rectify")),
                               closeup=bool(opt.get("closeup")),
                               enhance_mode=opt.get("enhance"),
                               order_guard=order_guard)
            header_fields = _merge_qr_header(res, header_holder.get("fields", header_fields))
            early_invalid = bool((res.order_check or {}).get("valid") is False)
            sign_text = {"customer": ""}
            if not early_invalid:
                sign_text = recognize_sign_names(img, res)
            if early_invalid:
                info = res.info_match
            elif CFG is not None and CFG.database.enabled:
                info = match_info({
                    "company": header_fields.get("company", ""),
                    "order_no": header_fields.get("order_no", ""),
                    "order_time": header_fields.get("order_time", ""),
                    "customer_name": sign_text.get("customer", ""),
                }, CFG.database)
                header_fields, sign_text, info = _info_match_fallback(
                    img, res, header_fields, sign_text, info)
                apply_info_match(res, info)
            else:
                info = {
                    "enabled": bool(CFG and CFG.database.enabled),
                    "status": "disabled",
                    "summary": "信息比对未启用",
                    "fields": [],
                }
            res.sign_text = sign_text
            res.info_match = info
            payload = build_payload(
                res, img, name=name, with_annotated=bool(opt.get("annotated", True)),
                order_no=header_fields.get("order_no", ""),
                company=header_fields.get("company", ""),
                order_time=header_fields.get("order_time", ""),
            )
            payload["source"] = opt.get("source") or ""
            with JOB_LOCK:
                job.results.append(payload)
                job.processed += 1
        with JOB_LOCK:
            job.processed = job.total
            job.status = "done"
            job.inputs = []  # 释放上传字节
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        with JOB_LOCK:
            job.error = str(exc)
            job.status = "error"
            job.processed = job.total


def _job_worker_loop() -> None:
    while True:
        job_id = JOB_Q.get()
        if job_id is None:
            return
        try:
            _run_job(job_id)
        finally:
            JOB_Q.task_done()


def start_job_worker() -> None:
    global JOB_THREAD
    if JOB_THREAD is not None and JOB_THREAD.is_alive():
        return
    JOB_THREAD = threading.Thread(target=_job_worker_loop, name="sigaudit-batch", daemon=True)
    JOB_THREAD.start()


# ---------------------------------------------------------------- 摄像头滚动窗口
# 每个浏览器会话只保留最近 3 帧的审核结果（不含原图）。上限 50 个会话，
# 按最近使用顺序淘汰，避免长期运行时无限增长。
CAMERA_WINDOW = 3
CAMERA_SESSION_MAX = 50
CAMERA_SESSIONS: "OrderedDict[str, deque]" = OrderedDict()
CAMERA_LOCK = threading.Lock()


def append_camera_frame(sid: str, result: "AuditResult") -> list["AuditResult"]:
    with CAMERA_LOCK:
        frames = CAMERA_SESSIONS.pop(sid, None)
        if frames is None:
            frames = deque(maxlen=CAMERA_WINDOW)
        frames.append(result)
        CAMERA_SESSIONS[sid] = frames
        while len(CAMERA_SESSIONS) > CAMERA_SESSION_MAX:
            CAMERA_SESSIONS.popitem(last=False)
        return list(frames)


# ---------------------------------------------------------------- 元数据 / 真值
def load_meta() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for root, _img_dir in SAMPLE_ROOTS:
        meta_path = root / "meta.jsonl"
        if not meta_path.exists():
            continue
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                out[m["file"]] = m
    return out


def _order_cache_key(path: Path) -> str:
    return f"{path.name}:{path.stat().st_size}"


def load_order_cache() -> None:
    global ORDER_CACHE
    try:
        data = json.loads(ORDER_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            ORDER_CACHE = {str(k): str(v) for k, v in data.items() if v}
    except Exception:  # noqa: BLE001
        ORDER_CACHE = {}


def save_order_cache() -> None:
    try:
        ORDER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        ORDER_CACHE_PATH.write_text(
            json.dumps(ORDER_CACHE, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        pass


def _qwen_ocr() -> QwenOCR | None:
    global QWEN_OCR
    if QWEN_OCR is None and CFG is not None:
        QWEN_OCR = QwenOCR(CFG.ocr)
    return QWEN_OCR


def _order_recognizer() -> OrderNoRecognizer:
    global ORDER_RECOGNIZER
    if ORDER_RECOGNIZER is None:
        ORDER_RECOGNIZER = OrderNoRecognizer()
    return ORDER_RECOGNIZER


def recognize_order_no(image: np.ndarray | None) -> str:
    if image is None or not OCR_AVAILABLE:
        return ""
    try:
        with ORDER_LOCK:
            return _order_recognizer().recognize(image)
    except Exception as exc:  # noqa: BLE001
        print(f"[webapp] 单号识别失败: {exc}", flush=True)
        return ""


_HEADER_FIELDS = ("order_no", "company", "order_time")
# 本地 PP-OCRv4 已经完成识别，但这些比对结果说明识别结果不可信，
# 需要用 Qwen3-VL-Plus 重新识别后再比对。db_error 属于数据库故障，不触发 OCR 回退；
# no_order_no 已在抬头识别阶段触发过 Qwen 回退，不重复处理。
_INFO_FALLBACK_STATUSES = {"not_found", "mismatch", "partial"}


def _header_fields_complete(fields: dict) -> bool:
    return all(str(fields.get(k) or "").strip() for k in _HEADER_FIELDS)


def _merge_header_fallback(local: dict, qwen_fields: dict) -> dict[str, str]:
    merged = {k: str(local.get(k) or "") for k in _HEADER_FIELDS}
    for key in _HEADER_FIELDS:
        value = str(qwen_fields.get(key) or "").strip()
        if value:
            merged[key] = value
    return merged


def recognize_receipt_fields(image: np.ndarray | None, *, allow_qwen: bool = True) -> dict[str, str]:
    """PP-OCRv4 识别抬头；字段缺失/无返回时回退 Qwen3-VL-Plus。"""
    empty = {k: "" for k in _HEADER_FIELDS}
    if image is None:
        return empty

    local = empty
    if OCR_AVAILABLE:
        try:
            with ORDER_LOCK:
                local = _order_recognizer().recognize_fields(image)
        except Exception as exc:  # noqa: BLE001
            print(f"[webapp] 回单抬头本地 OCR 失败: {exc}", flush=True)
    local = {k: str(local.get(k) or "") for k in _HEADER_FIELDS}

    if _header_fields_complete(local) or not allow_qwen:
        return local

    qwen = _qwen_ocr()
    if qwen is None or not qwen.ready:
        return local
    fields = qwen.recognize(image)
    if fields is None:
        return local
    print("[webapp] PP-OCRv4 抬头字段缺失，回退 Qwen3-VL-Plus", flush=True)
    return _merge_header_fallback(local, fields)


def load_sample_field_cache() -> None:
    """加载示例库抬头 OCR 缓存；仅接受图片内容哈希一致的条目。"""
    try:
        data = json.loads(SAMPLE_FIELD_CACHE_PATH.read_text(encoding="utf-8"))
        entries = data.get("fields", {}) if isinstance(data, dict) else {}
        if not isinstance(entries, dict):
            return
        for name, item in entries.items():
            p = SAMPLE_PATHS.get(name)
            if p is None or not isinstance(item, dict):
                continue
            try:
                digest = hashlib.sha1(p.read_bytes()).hexdigest()
            except OSError:
                continue
            if str(item.get("sha1") or "") != digest:
                continue
            fields = {k: str(item.get(k) or "") for k in ("order_no", "company", "order_time")}
            if fields["order_no"]:
                RECEIPT_FIELD_CACHE[name] = fields
    except Exception:  # noqa: BLE001
        pass


def sample_receipt_fields(name: str, image: np.ndarray | None) -> dict[str, str]:
    cached = RECEIPT_FIELD_CACHE.get(name)
    if cached is not None and _header_fields_complete(cached):
        return dict(cached)
    fields = recognize_receipt_fields(image)
    if not fields.get("order_no"):
        fields["order_no"] = sample_order_no(name)
    RECEIPT_FIELD_CACHE[name] = dict(fields)
    return fields


def _sign_text_recognizer() -> SignatureTextRecognizer:
    global SIGN_TEXT_RECOGNIZER
    if SIGN_TEXT_RECOGNIZER is None:
        SIGN_TEXT_RECOGNIZER = SignatureTextRecognizer()
    return SIGN_TEXT_RECOGNIZER


def _apply_sign_names(result, names: dict[str, str]) -> None:
    multisign = getattr(result, "multisign", None)
    if multisign is not None and multisign.enabled:
        for slot in multisign.slots:
            if slot.role in names:
                slot.text = names.get(slot.role, "")


def recognize_sign_names(image: np.ndarray, result, *,
                         allow_qwen: bool = True) -> dict[str, str]:
    """PP-OCRv4 识别签名姓名；识别为空时回退 Qwen3-VL-Plus。"""
    names = {"customer": "", "driver": ""}
    multisign = getattr(result, "multisign", None)
    if OCR_AVAILABLE:
        try:
            recognizer = _sign_text_recognizer()
            if multisign is not None and multisign.enabled:
                for slot in multisign.slots:
                    if not (slot.signed and slot.box):
                        continue
                    text = recognizer.recognize(image, slot.box)
                    slot.text = text
                    if slot.role in names:
                        names[slot.role] = text
            elif result.stage1.best is not None:
                names["customer"] = recognizer.recognize(image, result.stage1.best.box)
        except Exception as exc:  # noqa: BLE001
            print(f"[webapp] 签名文字本地 OCR 失败: {exc}", flush=True)

    if not allow_qwen:
        return names
    needs_qwen = False
    if multisign is not None and multisign.enabled:
        needs_qwen = any(s.signed and not names.get(s.role, "") for s in multisign.slots)
    elif result.stage1.best is not None:
        needs_qwen = not names.get("customer")
    if not needs_qwen:
        return names

    qwen = _qwen_ocr()
    if qwen is None or not qwen.ready:
        return names
    fields = qwen.recognize(image)
    if fields is None:
        return names
    changed = False
    for role, key in (("customer", "customer_name"), ("driver", "driver_name")):
        value = str(fields.get(key) or "").strip()
        if value and not names.get(role):
            names[role] = value
            changed = True
    if changed:
        print("[webapp] PP-OCRv4 签名识别失败，回退 Qwen3-VL-Plus", flush=True)
        _apply_sign_names(result, names)
    return names


def _qr_header_fields(res) -> dict[str, str]:
    """从已验签的二维码读取抬头字段；客户名不采用二维码。"""
    prov = getattr(res, "provenance", None)
    if prov is None or getattr(prov, "status", "") != "valid":
        return {}
    payload = getattr(prov, "payload", None) or {}
    fields: dict[str, str] = {}
    order_no = str(payload.get("id") or payload.get("order_no") or "").strip()
    company = str(payload.get("company") or "").strip()
    date = str(payload.get("date") or payload.get("order_time") or "").strip()
    if order_no:
        fields["order_no"] = order_no
    if company:
        fields["company"] = company
    if date:
        match = re.search(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})", date)
        if match:
            year, month, day = (int(v) for v in match.groups())
            fields["order_time"] = f"{year:04d}-{month:02d}-{day:02d}"
    return fields


def _merge_qr_header(res, header_fields: dict[str, str]) -> dict[str, str]:
    merged = dict(header_fields)
    merged.update(_qr_header_fields(res))
    return merged


def _make_order_guard(header_fields: dict[str, str]):
    """构造单号有效性门禁：先用已识别抬头 + 已验签二维码合并单号，再查物流库。

    返回 (guard, holder)。holder["fields"] 会保存合并后的抬头字段，供后续完整信息比对使用。
    valid=False 表示单号无效（库中不存在或未识别到单号），调用方应跳过签名检测/质量分级。
    valid=None 表示当前无法判断（数据库连接失败等），继续原流程。
    """
    holder = {"fields": dict(header_fields)}

    def guard(res) -> dict:
        started = time.perf_counter()
        fields = _merge_qr_header(res, holder["fields"])
        holder["fields"] = fields
        order_no = str(fields.get("order_no") or "").strip()
        if CFG is None or not CFG.database.enabled:
            return {
                "checked": False, "valid": None, "status": "disabled",
                "order_no": order_no,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }
        info = match_info({
            "company": fields.get("company", ""),
            "order_no": order_no,
            "order_time": fields.get("order_time", ""),
            "customer_name": "",
        }, CFG.database)
        raw = str(info.get("status") or "")
        if raw in ("not_found", "no_order_no"):
            valid = False
            status = raw
            reason = "info_not_found" if raw == "not_found" else "no_order_no"
        elif raw == "db_error":
            valid = None
            status = "db_error"
            reason = "db_error"
        else:
            valid = True
            status = "valid"
            reason = ""
        return {
            "checked": True,
            "valid": valid,
            "status": status,
            "order_no": order_no,
            "reason": reason,
            "info": info if valid is False else None,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }

    return guard, holder


def _qwen_recognition_fallback(image: np.ndarray, res, header_fields: dict[str, str],
                               sign_text: dict[str, str]):
    """PP-OCRv4 结果触发回退时，用 Qwen 整图结果补正抬头和签名。"""
    qwen = _qwen_ocr()
    if qwen is None or not qwen.ready:
        return header_fields, sign_text, False
    fields = qwen.recognize(image)
    if fields is None:
        return header_fields, sign_text, False

    new_header = _merge_header_fallback(header_fields, fields)
    new_header = _merge_qr_header(res, new_header)
    new_sign = dict(sign_text)
    for role, key in (("customer", "customer_name"), ("driver", "driver_name")):
        value = str(fields.get(key) or "").strip()
        if value:
            new_sign[role] = value
    _apply_sign_names(res, new_sign)
    return new_header, new_sign, True


def _info_match_fallback(image: np.ndarray, res, header_fields: dict[str, str],
                         sign_text: dict[str, str], info: dict):
    """信息比对失败时，用 Qwen 重新识别并重新比对一次。"""
    if CFG is None or not CFG.database.enabled:
        return header_fields, sign_text, info
    if info.get("status") not in _INFO_FALLBACK_STATUSES:
        return header_fields, sign_text, info

    header_fields, sign_text, used = _qwen_recognition_fallback(
        image, res, header_fields, sign_text)
    if not used:
        return header_fields, sign_text, info
    print(f"[webapp] 信息比对失败（{info.get('status')}），回退 Qwen3-VL-Plus 重新识别",
          flush=True)
    info = match_info({
        "company": header_fields.get("company", ""),
        "order_no": header_fields.get("order_no", ""),
        "order_time": header_fields.get("order_time", ""),
        "customer_name": sign_text.get("customer", ""),
    }, CFG.database)
    return header_fields, sign_text, info


def sample_order_no(name: str) -> str:
    path = SAMPLE_PATHS.get(name)
    if path is None:
        return ""
    key = _order_cache_key(path)
    if key in ORDER_CACHE:
        return ORDER_CACHE[key]
    value = ""
    if OCR_AVAILABLE:
        try:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            image = None
        value = recognize_order_no(image)
    if not value:
        value = str(META.get(name, {}).get("order_no") or "")
    ORDER_CACHE[key] = value
    return value


def gt_of(m: dict) -> dict:
    """把合成数据的真值折算成"应得结论"（用于前端展示真值 vs 预测）。"""
    script = m.get("script")
    prefix = {"cn": "中文", "en": "英文"}.get(script, "")
    if m.get("issued"):
        prefix = "已签发·" + prefix
    slots = m.get("slots") or []
    if slots:
        # 只审核客户签收；司机栏位和栏外额外签名不参与。
        active_slots = [s for s in slots
                        if str(s.get("role") or "signature") in ("customer", "signature")]
        signed = [s for s in active_slots if s.get("signed")]
        if not signed:
            return {"verdict": "reject", "label": prefix + "未签名", "reasons": ["no_signature"]}
        reasons: list[str] = []
        for slot in active_slots:
            role = str(slot.get("role") or "signature")
            if slot.get("required") and not slot.get("signed"):
                reasons.append(f"missing_signature_{role}")
            if slot.get("signed"):
                if slot.get("clarity") == "blur":
                    reasons.append(f"blur_{role}")
                if slot.get("completeness") == "broken":
                    reasons.append(f"broken_{role}")
        if reasons:
            return {"verdict": "reject", "label": prefix + "不合格", "reasons": reasons}
        return {"verdict": "pass", "label": prefix + "合格", "reasons": []}
    if not m.get("has_signature"):
        return {"verdict": "reject", "label": prefix + "未签名", "reasons": ["no_signature"]}
    if m.get("position") == "out_slot":
        return {"verdict": "reject", "label": prefix + "位置异常", "reasons": ["position"]}
    if m.get("clarity") == "blur":
        return {"verdict": "reject", "label": prefix + "模糊", "reasons": ["blur"]}
    if m.get("completeness") == "broken":
        return {"verdict": "reject", "label": prefix + "断裂", "reasons": ["broken"]}
    return {"verdict": "pass", "label": prefix + "合格", "reasons": []}


def expected_gt(m: dict) -> dict:
    """按当前防伪策略展示示例的"应得结论"：无有效防伪码应判不合格。"""
    gt = gt_of(m)
    try:
        require = bool(CFG.decision.require_provenance)
    except Exception:  # noqa: BLE001
        require = False
    if require and not m.get("issued"):
        label = gt["label"] + "·无防伪码（应拒）"
        reasons = list(gt.get("reasons") or []) + ["no_provenance"]
        return {"verdict": "reject", "label": label, "reasons": reasons}
    return gt


def test_split_files() -> list[str]:
    """复现 prepare_dataset.py 的划分，取测试集（未参与训练）用于示例。"""
    files = sorted(p.name for p in SAMPLE_DIR.glob("*.jpg"))
    if not files:
        return []
    rng = random.Random(42)
    rng.shuffle(files)
    return files[: int(len(files) * 0.15)]


def _curate_other_samples(limit: int = 20) -> list[dict]:
    """按类别配额挑选其他数据集示例（非 pass）。"""
    quota = OrderedDict([("合格", 3), ("模糊", 2), ("断裂", 2), ("位置异常", 2), ("未签名", 2)])
    pool = [f for f in test_split_files() if f in META] or sorted(META)
    picked: list[dict] = []
    counts = {k: 0 for k in quota}
    for f in pool:
        gt = gt_of(META[f])
        label = gt["label"]
        if label in counts and counts[label] < quota[label]:
            counts[label] += 1
            picked.append({"name": f, "url": f"/sample/{f}", "gt": expected_gt(META[f])})
            if len(picked) >= limit:
                break
    if len(picked) < limit:  # 配额没凑满就补任意样本
        have = {p["name"] for p in picked}
        for f in pool:
            if f in have:
                continue
            picked.append({"name": f, "url": f"/sample/{f}", "gt": expected_gt(META[f])})
            if len(picked) >= limit:
                break

    # 已签发（带防伪码）示例
    issued_n = 0
    for f in sorted(META):
        if issued_n >= 2:
            break
        if not f.endswith("_issued.jpg"):
            continue
        gt = gt_of(META[f])
        picked.append({"name": f, "url": f"/sample/{f}", "gt": expected_gt(META[f])})
        issued_n += 1

    # 再补中英文手写签名示例（每个文种 + 清晰/模糊/断裂各取一些）
    hw_quota = OrderedDict([("中文合格", 2), ("中文模糊", 1), ("中文断裂", 1),
                            ("英文合格", 2), ("英文模糊", 1), ("英文断裂", 1)])
    hw_counts = {k: 0 for k in hw_quota}
    for f in sorted(META):
        if not f.startswith("hwr_"):
            continue
        gt = gt_of(META[f])
        label = gt["label"]
        if label in hw_counts and hw_counts[label] < hw_quota[label]:
            hw_counts[label] += 1
            picked.append({"name": f, "url": f"/sample/{f}", "gt": expected_gt(META[f])})
    return picked


def curate_samples(limit: int = 40) -> list[dict]:
    """50% 来自 pass（带防伪码双签集），50% 来自其他数据集。"""
    half = limit // 2
    pass_pool = [
        f for f in sorted(META)
        if f.startswith("ms_") and f in SAMPLE_PATHS
    ]
    rng = random.Random(2026)
    rng.shuffle(pass_pool)
    pass_names = sorted(
        pass_pool[:half],
        key=lambda f: (int(META[f].get("id", 0)), f),
    )
    pass_items = [
        {"name": f, "url": f"/sample/{f}", "gt": expected_gt(META[f])}
        for f in pass_names
    ]
    other_target = limit - half
    other_items = _curate_other_samples(limit=max(0, other_target - 10))[: max(0, other_target)]

    picked: list[dict] = []
    for i in range(max(len(pass_items), len(other_items))):
        if i < len(pass_items):
            picked.append(pass_items[i])
        if i < len(other_items):
            picked.append(other_items[i])
    return picked[:limit]


# ---------------------------------------------------------------- 载荷组装
def _r(v, nd: int = 4) -> float:
    try:
        return round(float(v), nd)
    except (TypeError, ValueError):
        return 0.0


def build_payload(res, img: np.ndarray, *, name: str, image_url: str | None = None,
                  gt: dict | None = None, with_annotated: bool = True,
                  source: str | None = None,
                  order_no: str = "", company: str = "", order_time: str = "") -> dict:
    s1, s2, s3 = res.stage1, res.stage2, res.stage3
    h, w = img.shape[:2]
    m = s3.metrics
    row = res.summary_row()

    annotated = ""
    if with_annotated:
        ok, enc = cv2.imencode(".jpg", annotate(img, res), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        annotated = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode() if ok else ""

    info_state = (getattr(res, "info_match", None) or {}).get("status")
    if info_state == "not_found":
        verdict_text = "单号无效"
    elif info_state == "no_order_no":
        verdict_text = "未识别到单号"
    else:
        verdict_text = VERDICT_TEXT.get(res.verdict, res.verdict)
    payload = {
        # ---- 兼容旧字段
        "verdict": res.verdict,
        "verdict_text": verdict_text,
        "category": res.category,
        "category_detail": res.category_detail,
        "reasons": list(res.reasons),
        "total_ms": _r(res.total_ms, 1),
        "n_boxes": len(s1.detections),
        "det_score": _r(s1.top_score),
        "det_score_raw": _r(s1.raw_top_score),
        "position": s2.status,
        "position_method": s2.method,
        "clarity": s3.clarity,
        "clarity_conf": _r(s3.clarity_conf),
        "completeness": s3.completeness,
        "completeness_conf": _r(s3.completeness_conf),
        "lap_var": _r(m.lap_var, 2),
        "fill_ratio": _r(m.fill_ratio),
        "largest_cc_ratio": _r(m.largest_cc_ratio),
        "small_cc_count": int(m.small_cc_count),
        "grader": s3.grader,
        # ---- 分层结构（前端使用）
        "risk": _r(res.decision.risk),
        "reasons_text": [REASON_TEXT.get(r, r) for r in res.reasons],
        "detections": [
            {"box": [_r(v, 1) for v in d.box], "score": _r(d.score),
             "raw_score": _r(d.raw_score) if d.raw_score is not None else _r(d.score)}
            for d in s1.detections
        ],
        "best_score": _r(s1.top_score),
        "best_score_raw": _r(s1.raw_top_score),
        "slot": {
            "status": s2.status,
            "method": s2.method,
            "template": s2.template,
            "overlap": _r(s2.overlap),
            "reason": s2.reason,
            "rect": [_r(v, 1) for v in s2.slot] if s2.slot else None,
        },
        "quality": {
            "grader": s3.grader,
            "clarity": s3.clarity,
            "clarity_conf": _r(s3.clarity_conf),
            "completeness": s3.completeness,
            "completeness_conf": _r(s3.completeness_conf),
            "probs": {k: _r(v) for k, v in (s3.probs or {}).items()},
            "metrics": {
                "lap_var": _r(m.lap_var, 2),
                "fill_ratio": _r(m.fill_ratio, 5),
                "largest_cc_ratio": _r(m.largest_cc_ratio, 4),
                "small_cc_count": int(m.small_cc_count),
                "stroke_width": _r(m.stroke_width, 3),
                "ink_ratio": _r(m.ink_ratio, 5),
                "contrast": _r(m.contrast, 2),
                "noise": _r(m.noise, 2),
            },
        },
        "multisign": {
            "enabled": res.multisign.enabled,
            "template": res.multisign.template,
            "n_required": res.multisign.n_required,
            "n_signed_required": res.multisign.n_signed_required,
            "missing_roles": list(res.multisign.missing_roles),
            "slot_mismatch_roles": list(res.multisign.slot_mismatch_roles),
            "quality_fail_roles": list(res.multisign.quality_fail_roles),
            "quality_uncertain_roles": list(res.multisign.quality_uncertain_roles),
            "slots": [
                {
                    "index": s.index,
                    "role": s.role,
                    "role_label": s.role_label,
                    "required": s.required,
                    "signed": s.signed,
                    "rect": [_r(v, 1) for v in s.rect] if s.rect else None,
                    "box": [_r(v, 1) for v in s.box] if s.box else None,
                    "det_score": _r(s.det_score),
                    "position_ok": s.position_ok,
                    "overlap": _r(s.overlap),
                    "clarity": s.quality.clarity,
                    "completeness": s.quality.completeness,
                    "clarity_conf": _r(s.quality.clarity_conf),
                    "completeness_conf": _r(s.quality.completeness_conf),
                    "grader": s.quality.grader,
                    "reason": s.reason,
                    "text": s.text,
                    "metrics": {
                        "lap_var": _r(s.quality.metrics.lap_var, 2),
                        "fill_ratio": _r(s.quality.metrics.fill_ratio, 5),
                        "largest_cc_ratio": _r(s.quality.metrics.largest_cc_ratio, 4),
                        "small_cc_count": int(s.quality.metrics.small_cc_count),
                        "stroke_width": _r(s.quality.metrics.stroke_width, 3),
                        "ink_ratio": _r(s.quality.metrics.ink_ratio, 5),
                    },
                }
                for s in res.multisign.slots
            ],
            "extras": [
                {
                    "box": [_r(v, 1) for v in e.box] if e.box else None,
                    "score": _r(e.score),
                    "kind": e.kind,
                    "slot_index": e.slot_index,
                    "reason": e.reason,
                }
                for e in res.multisign.extras
            ],
            "elapsed_ms": _r(res.multisign.elapsed_ms, 1),
        },
        "sign_text": dict(res.sign_text),
        "info_match": res.info_match,
        "order_check": getattr(res, "order_check", {}) or {},
        "timings": {
            "detect": _r(s1.elapsed_ms, 1),
            "position": _r(s2.elapsed_ms, 1),
            "quality": _r(s3.elapsed_ms, 1),
            "total": _r(res.total_ms, 1),
        },
        "model": {
            "detector": Path(CFG.detector.weights).stem if CFG else "",
            "grader": s3.grader,
            "sliced": bool(s1.sliced),
            "enhanced": bool(s1.enhanced),
            "calibrated": bool(s1.best and s1.best.raw_score is not None),
        },
        "image": {"name": name, "width": w, "height": h, "url": image_url},
        "order_no": order_no,
        "company": company,
        "order_time": order_time,
        "enhance": res.preprocess.get("enhance", {}),
        "provenance": {
            "status": res.provenance.status,
            "reason": res.provenance.reason,
            "order_id": str(res.provenance.payload.get("id", "")) if res.provenance.payload else "",
            "n_qr": res.provenance.n_qr,
            "bbox": [_r(v, 1) for v in res.provenance.bbox] if res.provenance.bbox else None,
        },
        "llm": res.llm,
        "preprocess": res.preprocess,
        "consensus": res.consensus,
        "source": source or "",
        "annotated": annotated,
        "gt": gt,
        "summary": row,
    }
    return payload


def _append_issue_record(record: dict) -> Path:
    """把生成回单写入签发登记表，供防伪校验查订单是否存在。"""
    if CFG is not None and CFG.provenance.registry:
        ledger = Path(CFG.provenance.registry)
    else:
        ledger = ROOT / "data" / "issued" / "ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with GENERATOR_LOCK:
        with ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if PIPE is not None:
        try:
            PIPE.provenance.reload_registry()
        except Exception:  # noqa: BLE001
            pass
    return ledger


# ---------------------------------------------------------------- HTTP 处理
class Handler(BaseHTTPRequestHandler):
    server_version = "sigaudit/1.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    # ---------------------------------------------------------- 响应工具
    def _send(self, code: int, body: bytes, ctype: str, cache: bool = False,
              extra_headers: list[tuple[str, str]] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        if not cache:
            self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or []):
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200,
              extra_headers: list[tuple[str, str]] | None = None) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", extra_headers=extra_headers)

    def _err(self, msg: str, code: int = 400) -> None:
        self._json({"error": msg}, code)

    # ---------------------------------------------------------- 登录 / 会话
    def _redirect(self, location: str, code: int = 302) -> None:
        self.send_response(code)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _auth_token(self) -> str:
        raw = self.headers.get("Cookie") or ""
        if not raw:
            return ""
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:  # noqa: BLE001
            return ""
        morsel = jar.get(auth_store.SESSION_COOKIE)
        return str(morsel.value) if morsel is not None else ""

    def _current_user(self):
        # 不要跨请求缓存：同一个 HTTP/1.1 keep-alive 连接上的 Handler 实例会处理多次请求。
        token = self._auth_token()
        if not token or CFG is None:
            return None
        try:
            return auth_store.get_session_user(CFG.database, token)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return None

    def _auth_cookie(self, token: str, clear: bool = False) -> str:
        if clear:
            return (f"{auth_store.SESSION_COOKIE}=; Path=/; Max-Age=0; "
                    "HttpOnly; SameSite=Lax")
        max_age = int(auth_store.SESSION_DAYS) * 86400
        return (f"{auth_store.SESSION_COOKIE}={token}; Path=/; Max-Age={max_age}; "
                "HttpOnly; SameSite=Lax")

    def _auth_gate(self, path: str) -> bool:
        if path.startswith("/static/") or path == "/api/health":
            return True
        if self._current_user() is not None:
            return True
        if path.startswith("/api/"):
            self._err("未登录", 401)
        else:
            self._redirect("/login?next=" + quote(self.path or "/", safe="/"))
        return False

    def _get_auth_me(self) -> None:
        user = self._current_user()
        if user is None:
            self._err("未登录", 401)
            return
        self._json({"ok": True, "user": user})

    def _post_auth_login(self) -> None:
        body = self._read_json()
        if not isinstance(body, dict):
            raise BadRequest("请求体必须是 JSON 对象")
        username = str(body.get("username") or "").strip()
        password = str(body.get("password") or "")
        try:
            user = auth_store.authenticate(CFG.database, username, password)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            raise ServiceUnavailable("账号库不可用") from exc
        if user is None:
            self._err("用户名或密码错误", 401)
            return
        try:
            token = auth_store.create_session(CFG.database, user["id"])
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            raise ServiceUnavailable("账号库不可用") from exc
        self._json({"ok": True, "user": user},
                   extra_headers=[("Set-Cookie", self._auth_cookie(token))])

    def _post_auth_register(self) -> None:
        body = self._read_json()
        if not isinstance(body, dict):
            raise BadRequest("请求体必须是 JSON 对象")
        username = str(body.get("username") or "")
        password = str(body.get("password") or "")
        try:
            user = auth_store.register_user(CFG.database, username, password)
            token = auth_store.create_session(CFG.database, user["id"])
        except auth_store.AuthError as exc:
            self._err(str(exc), exc.code)
            return
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            raise ServiceUnavailable("账号库不可用") from exc
        self._json({"ok": True, "user": user},
                   extra_headers=[("Set-Cookie", self._auth_cookie(token))])

    def _post_auth_logout(self) -> None:
        token = self._auth_token()
        if token and CFG is not None:
            try:
                auth_store.delete_session(CFG.database, token)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        self._json({"ok": True},
                   extra_headers=[("Set-Cookie", self._auth_cookie("", clear=True))])

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ------------------------------------------------------------ 路由
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path in ("/login", "/login.html", "/register", "/register.html"):
                if self._current_user() is not None:
                    self._redirect("/")
                else:
                    self._send_file(STATIC_DIR / "login.html")
                return
            if path == "/api/auth/me":
                self._get_auth_me()
                return
            if not self._auth_gate(path):
                return
            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return
            if path in ("/camera", "/camera.html"):
                # 统一前端：/camera 与首页共用同一份 index.html，由前端切换视图。
                self._send_file(STATIC_DIR / "index.html")
                return
            if path in ("/generator", "/generator.html", "/orders/new", "/new-order"):
                self._send_file(STATIC_DIR / "generator.html")
                return
            if path in ("/logistics", "/logistics/query", "/logistics.html"):
                self._send_file(STATIC_DIR / "logistics.html")
                return
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/"):])
                target = (STATIC_DIR / rel).resolve()
                if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                    self._err("not found", 404)
                    return
                self._send_file(target)
                return
            if path == "/api/logistics/search":
                self._get_logistics_search()
                return
            if path == "/api/logistics/meta":
                self._get_logistics_meta()
                return
            if path == "/api/health":
                self._json({
                    "ok": True,
                    "detector": Path(CFG.detector.weights).stem if CFG else "",
                    "grader": PIPE.grader.backend if PIPE else "",
                    "sahi": str(CFG.detector.use_sahi) if CFG else "",
                    "enhance": CFG.enhance.mode if CFG else "",
                    "samples": len(SAMPLES),
                    "jobs": len(JOBS),
                })
                return
            if path == "/api/samples":
                self._json({"samples": SAMPLES})
                return
            if path == "/api/templates":
                names = ["auto"]
                try:
                    names += sorted(PIPE.position.template_checker.store.templates) if PIPE else []
                except Exception:  # noqa: BLE001
                    pass
                self._json({"templates": names, "default": (CFG.position.template if CFG else None)})
                return
            if path.startswith("/sample/"):
                name = Path(unquote(path[len("/sample/"):])).name
                target = SAMPLE_PATHS.get(name)
                if target is None:
                    self._err("sample not found", 404)
                    return
                self._send_file(target, cache=True)
                return
            if path.startswith("/api/jobs/"):
                job_id = path[len("/api/jobs/"):].strip("/")
                with JOB_LOCK:
                    job = JOBS.get(job_id)
                if job is None:
                    self._err("job not found", 404)
                    return
                self._json(_job_state(job))
                return
            self._err("not found", 404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._err(str(exc), 500)

    # ---------------------------------------------------------- 请求解析
    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > MAX_UPLOAD:
            raise BadRequest("请求过大")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw or b"{}")
        except Exception as exc:  # noqa: BLE001
            raise BadRequest("JSON 解析失败: " + str(exc))

    def _form(self, max_bytes: int):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > max_bytes:
            raise BadRequest(f"上传过大（>{max_bytes // (1024 * 1024)}MB）")
        ctype = self.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/form-data"):
            raise BadRequest("不支持的 Content-Type")
        return cgi.FieldStorage(
            fp=self.rfile, headers=self.headers,
            environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": ctype,
                     "CONTENT_LENGTH": str(length)},
        )

    def _form_files(self, form) -> list[tuple[str, bytes]]:
        files: list[tuple[str, bytes]] = []
        for item in list(getattr(form, "list", None) or []):
            filename = getattr(item, "filename", None)
            if not filename:
                continue
            try:
                data = item.file.read()
            except Exception:  # noqa: BLE001
                continue
            files.append((Path(filename).name, data))
        return files

    @staticmethod
    def _flag(value, default: bool = False) -> bool:
        if value is None:
            return default
        return str(value).lower() not in ("0", "false", "no", "off", "")

    @staticmethod
    def _enhance_mode(value: str | None = None) -> str | None:
        """图像增强模式：auto / always / off；空值表示使用配置默认。"""
        raw = str(value or "").strip().lower()
        raw = {"1": "always", "true": "always", "yes": "always", "on": "always",
               "0": "off", "false": "off", "no": "off"}.get(raw, raw)
        return raw if raw in ("auto", "always", "off") else None

    def _img(self, data: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise BadRequest("无法解码图片")
        return img

    @staticmethod
    def _hint_box(value) -> tuple[float, float, float, float] | None:
        if not value:
            return None
        try:
            vals = [float(v) for v in str(value).split(",")]
        except Exception:  # noqa: BLE001
            return None
        if len(vals) != 4:
            return None
        x1, y1, x2, y2 = vals
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _req_options(form_or_body) -> dict:
        if hasattr(form_or_body, "getvalue"):
            get = lambda k, d=None: form_or_body.getvalue(k, d)
        else:
            get = lambda k, d=None: form_or_body.get(k, d)
        template = get("template")
        position = get("position")
        if position not in ("template", "layout", "none", None, ""):
            raise BadRequest("position 必须是 template/layout/none")
        return {
            "template": None if (not template or template == "auto") else template,
            "position": position or None,
            "rectify": Handler._flag(get("rectify"), False),
            "source": get("source", "") or "",
            "annotated": Handler._flag(get("annotated"), True),
            "closeup": Handler._flag(get("closeup"), False),
            "enhance": Handler._enhance_mode(get("enhance")),
        }

    @staticmethod
    def _form_upload(form, key: str):
        if key not in form:
            return None
        item = form[key]
        if isinstance(item, list):
            item = item[0]
        return Path(getattr(item, "filename", "upload") or "upload").name, item.file.read()

    # ---------------------------------------------------------- 路由
    # ---------------------------------------------------------- 物流查询
    def _get_logistics_search(self) -> None:
        if CFG is None:
            raise ServiceUnavailable("配置尚未加载")
        query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
        keys = ("company", "customer_name", "order_no", "sender_address",
                "receiver_address", "date_from", "date_to")
        filters = {key: (query.get(key) or [""])[0] for key in keys}
        try:
            limit = int((query.get("limit") or ["200"])[0])
        except ValueError:
            limit = 200
        try:
            offset = int((query.get("offset") or ["0"])[0])
        except ValueError:
            offset = 0
        self._json(search_records(CFG.database, filters, limit=limit, offset=offset))

    def _get_logistics_meta(self) -> None:
        if CFG is None:
            raise ServiceUnavailable("配置尚未加载")
        data = search_records(CFG.database, {}, limit=1, offset=0)
        self._json({
            "ok": True,
            "backend": data.get("backend", ""),
            "total": data.get("total", 0),
            "companies": companies(CFG.database),
        })

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/auth/login":
                self._post_auth_login()
                return
            if path == "/api/auth/register":
                self._post_auth_register()
                return
            if path == "/api/auth/logout":
                self._post_auth_logout()
                return
            if self._current_user() is None:
                self._err("未登录", 401)
                return
            if path == "/api/audit":
                self._post_audit()
            elif path == "/api/precheck":
                self._post_precheck()
            elif path == "/api/camera/frame":
                self._post_camera_frame()
            elif path == "/api/audit_consensus":
                self._post_consensus()
            elif path == "/api/jobs":
                self._post_job()
            elif path in ("/api/generate", "/api/logistics/orders"):
                self._post_generate()
            else:
                raise NotFound("not found")
        except (BrokenPipeError, ConnectionResetError):
            return
        except BadRequest as exc:
            self._err(str(exc), 400)
        except NotFound as exc:
            self._err(str(exc), 404)
        except ServiceUnavailable as exc:
            self._err(str(exc), 503)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._err(str(exc), 500)

    def _post_audit(self) -> None:
        ctype = self.headers.get("Content-Type", "")
        image = None
        image_name = "upload"
        sample_name = None
        gt = None
        meta_template = None
        with_order_no = True
        with_names = True
        with_info = True
        opts = {"template": None, "position": None, "rectify": False,
                "source": "", "annotated": True, "closeup": False}
        if ctype.startswith("application/json"):
            body = self._read_json()
            opts.update(self._req_options(body))
            with_order_no = self._flag(body.get("order_no"), True)
            with_names = self._flag(body.get("names"), True)
            with_info = self._flag(body.get("info"), True)
            sample_name = body.get("sample")
            if not sample_name:
                raise BadRequest("请求缺少 file 或 sample 字段")
            if sample_name not in SAMPLE_PATHS:
                raise NotFound("sample 不存在")
            data = SAMPLE_PATHS[sample_name].read_bytes()
            image_name = sample_name
            gt = expected_gt(META[sample_name])
            meta_template = META[sample_name].get("template")
        elif ctype.startswith("multipart/form-data"):
            form = self._form(MAX_UPLOAD)
            opts.update(self._req_options(form))
            with_order_no = self._flag(form.getvalue("order_no"), True)
            with_names = self._flag(form.getvalue("names"), True)
            with_info = self._flag(form.getvalue("info"), True)
            up = self._form_upload(form, "file")
            if up is None:
                raise BadRequest("缺少 file 字段")
            image_name, data = up
            if is_pdf(image_name):
                raise BadRequest("单张接口不支持 PDF；多页 PDF 请用批量入口 /api/jobs")
        elif ctype.startswith("application/x-www-form-urlencoded"):
            length = int(self.headers.get("Content-Length", "0") or 0)
            form = parse_qs(self.rfile.read(length).decode("utf-8", "ignore"))
            flat = {k: v[0] for k, v in form.items() if v}
            opts.update(self._req_options(flat))
            with_order_no = self._flag(flat.get("order_no"), True)
            with_names = self._flag(flat.get("names"), True)
            with_info = self._flag(flat.get("info"), True)
            sample_name = flat.get("sample")
            if not sample_name or sample_name not in SAMPLE_PATHS:
                raise NotFound("sample 不存在")
            data = SAMPLE_PATHS[sample_name].read_bytes()
            image_name = sample_name
            gt = expected_gt(META[sample_name])
            meta_template = META[sample_name].get("template")
        else:
            raise BadRequest("不支持的 Content-Type")

        if image is None:
            image = self._img(data)
        if PIPE is None or CFG is None:
            raise ServiceUnavailable("模型尚未加载")
        template = opts.get("template") or meta_template
        position_method = opts.get("position")
        header_fields = {"order_no": "", "company": "", "order_time": ""}
        # 先识别抬头单号，并先过物流库门禁，再做签名检测/质量分级。
        if with_order_no:
            try:
                header_fields = (
                    sample_receipt_fields(sample_name, image)
                    if sample_name else recognize_receipt_fields(image)
                )
            except Exception:  # noqa: BLE001
                header_fields = {"order_no": "", "company": "", "order_time": ""}
        if not with_order_no and sample_name:
            header_fields["order_no"] = sample_order_no(sample_name)
        header_holder = {"fields": dict(header_fields)}
        order_guard = None
        if with_info and with_order_no and CFG.database.enabled:
            order_guard, header_holder = _make_order_guard(header_fields)
        with LOCK:
            res = PIPE.run(image, template=template, image_name=image_name,
                           position_method=position_method, rectify=opts["rectify"],
                           closeup=bool(opts.get("closeup")),
                           enhance_mode=opts.get("enhance"),
                           order_guard=order_guard)
        header_fields = _merge_qr_header(res, header_holder.get("fields", header_fields))
        early_invalid = bool((res.order_check or {}).get("valid") is False)

        sign_text = {"customer": ""}
        if with_names and not early_invalid:
            sign_text = recognize_sign_names(image, res)

        if early_invalid:
            info = res.info_match
        elif with_info and CFG.database.enabled:
            info = match_info({
                "company": header_fields.get("company", ""),
                "order_no": header_fields.get("order_no", ""),
                "order_time": header_fields.get("order_time", ""),
                "customer_name": sign_text.get("customer", ""),
            }, CFG.database)
            header_fields, sign_text, info = _info_match_fallback(
                image, res, header_fields, sign_text, info)
            apply_info_match(res, info)
        else:
            info = {
                "enabled": bool(CFG.database.enabled),
                "status": "disabled",
                "summary": "信息比对未启用",
                "fields": [],
            }
        res.sign_text = sign_text
        res.info_match = info

        payload = build_payload(
            res, image, name=image_name, gt=gt,
            with_annotated=opts["annotated"], source=opts.get("source"),
            order_no=header_fields.get("order_no", ""),
            company=header_fields.get("company", ""),
            order_time=header_fields.get("order_time", ""),
        )
        self._json(payload)

    def _post_precheck(self) -> None:
        form = self._form(MAX_UPLOAD)
        up = self._form_upload(form, "file")
        if up is None:
            raise BadRequest("缺少 file 字段")
        image_name, data = up
        if is_pdf(image_name):
            raise BadRequest("预检接口不支持 PDF")
        image = self._img(data)
        if PIPE is None:
            raise ServiceUnavailable("模型尚未加载")
        with LOCK:
            payload = PIPE.precheck(image, enhance_mode=Handler._enhance_mode(form.getvalue("enhance")))
        self._json(payload)

    def _post_camera_frame(self) -> None:
        """滚动窗口：每请求一帧，窗口 = 最近连续 3 帧；不足 3 帧返回 sampling。"""
        form = self._form(MAX_UPLOAD)
        up = self._form_upload(form, "file")
        if up is None:
            raise BadRequest("缺少 file 字段")
        image_name, data = up
        if is_pdf(image_name):
            raise BadRequest("摄像头帧接口不支持 PDF")
        image = self._img(data)
        if PIPE is None:
            raise ServiceUnavailable("模型尚未加载")
        sid = str(form.getvalue("session") or "").strip()[:128] or uuid.uuid4().hex
        hint = self._hint_box(form.getvalue("hint"))
        enhance_mode = Handler._enhance_mode(form.getvalue("enhance"))
        with LOCK:
            res = PIPE.run(image, image_name=image_name, closeup=True, hint_box=hint,
                           enhance_mode=enhance_mode)
        frames = append_camera_frame(sid, res)
        if len(frames) < CAMERA_WINDOW:
            self._json({"session_id": sid, "sampling": True,
                        "n_frames": len(frames), "window": CAMERA_WINDOW})
            return
        best = combine_frames(frames)
        order_no = company = order_time = ""
        if self._flag(form.getvalue("info"), False):
            # 主页内嵌实时监测需要右侧识别信息和信息比对：QR 提供时间/公司/单号，
            # 客户名只允许文字识别，不做二维码补位。
            header_fields = _merge_qr_header(best, {"order_no": "", "company": "", "order_time": ""})
            sign_text = recognize_sign_names(image, best)
            best.sign_text = sign_text
            if CFG is not None and CFG.database.enabled:
                info = match_info({
                    "company": header_fields.get("company", ""),
                    "order_no": header_fields.get("order_no", ""),
                    "order_time": header_fields.get("order_time", ""),
                    "customer_name": sign_text.get("customer", ""),
                }, CFG.database)
                apply_info_match(best, info)
            else:
                info = {
                    "enabled": bool(CFG and CFG.database.enabled),
                    "status": "disabled",
                    "summary": "信息比对未启用",
                    "fields": [],
                }
            best.info_match = info
            order_no = header_fields.get("order_no", "")
            company = header_fields.get("company", "")
            order_time = header_fields.get("order_time", "")
        payload = build_payload(best, image, name=image_name,
                                with_annotated=self._flag(form.getvalue("annotated"), True),
                                source=form.getvalue("source") or "",
                                order_no=order_no, company=company, order_time=order_time)
        payload["session_id"] = sid
        payload["window"] = {"size": CAMERA_WINDOW, "filled": len(frames), "rolling": True}
        self._json(payload)

    def _post_consensus(self) -> None:
        form = self._form(MAX_FRAME_UPLOAD)
        files = self._form_files(form)
        if not files:
            raise BadRequest("缺少 frames/file 字段")
        if len(files) > 4:
            raise BadRequest("多帧投票最多支持 4 帧")
        if any(is_pdf(n) for n, _ in files):
            raise BadRequest("多帧接口不支持 PDF，请用 /api/jobs")
        if PIPE is None:
            raise ServiceUnavailable("模型尚未加载")
        opts = self._req_options(form)
        frames = [self._img(data) for _, data in files]
        with LOCK:
            results = [PIPE.run(img, template=opts.get("template"), image_name=name,
                                position_method=opts.get("position"), rectify=opts["rectify"],
                                closeup=bool(opts.get("closeup")),
                                enhance_mode=opts.get("enhance"))
                       for (name, _), img in zip(files, frames)]
        best = combine_frames(results)
        selected_idx = int(best.consensus.get("selected_frame", 0))
        best.consensus["frame_names"] = [n for n, _ in files]
        payload = build_payload(best, frames[selected_idx], name=files[selected_idx][0],
                                with_annotated=opts["annotated"], source=opts.get("source"))
        self._json(payload)

    def _post_generate(self) -> None:
        """新建物流订单：自动单号 + 生成防伪回单 PDF + 写入物流库。"""
        if CFG is None:
            raise ServiceUnavailable("配置尚未加载")
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            # 要求 JSON 会触发浏览器的 CORS 预检，避免第三方页面对本机
            # 新建订单接口做 simple-request CSRF；直接调用 API 仍应只在本机使用。
            raise BadRequest("请求 Content-Type 必须是 application/json")
        body = self._read_json()
        if not isinstance(body, dict):
            raise BadRequest("请求体必须是 JSON 对象")
        customer_name = str(body.get("customer_name") or body.get("customer")
                            or body.get("name") or "").strip()
        company = str(body.get("company") or "").strip() or "伟星集团物流有限公司"
        sender_address = str(body.get("sender_address") or body.get("sender") or "").strip()
        receiver_address = str(body.get("receiver_address") or body.get("receiver") or "").strip()
        order_no = str(body.get("order_no") or body.get("order")
                       or body.get("order_id") or "").strip()
        date = str(body.get("date") or body.get("order_date") or "").strip()
        if not customer_name:
            raise BadRequest("客户名不能为空")
        filled = fill_addresses({
            "company": company,
            "customer_name": customer_name,
            "sender_address": sender_address,
            "receiver_address": receiver_address,
        })
        sender_address = str(filled.get("sender_address") or "").strip()
        receiver_address = str(filled.get("receiver_address") or "").strip()
        if not sender_address or not receiver_address:
            raise BadRequest("请填写发货地址和收货地址")
        if not date:
            date = datetime.now().strftime("%Y-%m-%d")
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError as exc:
            raise BadRequest("日期格式应为 YYYY-MM-DD") from exc
        auto_order_no = not order_no

        with ORDER_CREATE_LOCK:
            if not order_no:
                order_no = next_order_no(CFG.database, date)
            try:
                key = load_or_create_key(CFG.provenance.key_path)
                result = build_receipt(
                    customer_name, order_no, date, key,
                    company=company, sender_address=sender_address,
                    receiver_address=receiver_address)
            except (ValueError, OSError) as exc:
                raise BadRequest(str(exc)) from exc

            record = {
                "company": result["company"],
                "order_no": result["order_no"],
                "order_time": result["date"],
                "customer_name": result["customer_name"],
                "sender_address": result["sender_address"],
                "receiver_address": result["receiver_address"],
            }
            if CFG.database.enabled:
                if not save_record(CFG.database, record):
                    raise BadRequest("订单写入失败：单号已存在或物流库缺少字段")
            issue_record = {
                "order_id": result["order_no"],
                "issued_at": int(time.time()),
                "company": result["company"],
                "customer_name": result["customer_name"],
                "date": result["date"],
                "sender_address": result["sender_address"],
                "receiver_address": result["receiver_address"],
                "code": result["verification_code"],
                "token": result["qr_content"],
                "source": "generator",
                "qr_box": result["qr_box"],
                "pdf_sha256": hashlib.sha256(result["pdf"]).hexdigest()[:16],
            }
            _append_issue_record(issue_record)

        safe_order = "".join(
            ch if (ch.isalnum() or ch in "-_.") else "_" for ch in result["order_no"]
        )[:48] or "receipt"
        payload = {
            "ok": True,
            "filename": f"receipt_{safe_order}_{result['date']}.pdf",
            "company": result["company"],
            "customer_name": result["customer_name"],
            "order_no": result["order_no"],
            "date": result["date"],
            "sender_address": result["sender_address"],
            "receiver_address": result["receiver_address"],
            "auto_order_no": auto_order_no,
            "verification_code": result["verification_code"],
            "qr_content": result["qr_content"],
            "pdf_base64": base64.b64encode(result["pdf"]).decode("ascii"),
            "preview_png_base64": base64.b64encode(result["preview_png"]).decode("ascii"),
            "qr_png_base64": base64.b64encode(result["qr_png"]).decode("ascii"),
        }
        self._json(payload)

    def _post_job(self) -> None:
        form = self._form(MAX_JOB_UPLOAD)
        files = self._form_files(form)
        if not files:
            raise BadRequest("缺少 file/files 字段")
        if len(files) > MAX_BATCH_FILES:
            raise BadRequest(f"单个任务最多 {MAX_BATCH_FILES} 个文件")
        total = sum(len(data) for _, data in files)
        if total > MAX_JOB_UPLOAD:
            raise BadRequest("批量上传过大")
        if PIPE is None:
            raise ServiceUnavailable("模型尚未加载")
        opts = self._req_options(form)
        job = submit_job(files, opts)
        self._json({"job_id": job.id, "status": job.status, "total": len(files)}, 202)

    # -------------------------------------------------------- 文件响应
    def _send_file(self, path: Path, cache: bool = False) -> None:
        if not path.is_file():
            self._err("not found", 404)
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype, cache=cache)


# ---------------------------------------------------------------- 入口
def main() -> int:
    global PIPE, CFG, SAMPLES, META, SAMPLE_PATHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-provenance", action="store_true",
                    help="关闭防伪码校验（仅课程演示/调试；默认开启）")
    args = ap.parse_args()

    CFG = PipelineConfig.from_yaml(args.config)
    if args.no_provenance:
        CFG.provenance.enabled = False
        CFG.decision.require_provenance = False
    try:
        created_admin = auth_store.ensure_schema(CFG.database)
    except Exception as exc:  # noqa: BLE001
        print(f"[webapp] 账号库初始化失败（需先启动 logistics MySQL）: {exc}", flush=True)
        raise
    print(f"[webapp] 账号库: {CFG.database.name}（admin {'已创建' if created_admin else '已存在'}）", flush=True)
    PIPE = SignatureAuditPipeline(CFG)
    _ = PIPE.detector  # 预热：提前加载检测权重
    _ = PIPE.grader    # 预热：提前加载质量分类器
    _ = PIPE.position  # 预热：模板库
    qwen = _qwen_ocr()
    if qwen is not None and qwen.ready:
        print(f"[webapp] 文字识别: PP-OCRv4 为主，失败时回退 Qwen {CFG.ocr.model}", flush=True)
    elif CFG.ocr.provider == "qwen":
        print("[webapp] 文字识别: PP-OCRv4（未配置 ocr.api_key，无 Qwen 保底）", flush=True)
    # 预热两种本地 OCR 配置，避免第一张回单额外承担模型加载时间。
    try:
        from sigaudit.ocr import get_engine, get_fast_engine

        get_engine()
        get_fast_engine()
    except Exception as exc:  # noqa: BLE001
        print(f"[webapp] OCR 预热失败（首次识别时会再尝试）: {exc}", flush=True)
    if not OCR_AVAILABLE and not (qwen is not None and qwen.ready):
        print("[webapp] 未安装 rapidocr_onnxruntime：单号/签名文字识别暂不可用", flush=True)
    start_job_worker()
    META = load_meta()
    load_order_cache()
    SAMPLE_PATHS.clear()
    for root, img_dir in SAMPLE_ROOTS:
        for name in META:
            if (img_dir / name).is_file():
                SAMPLE_PATHS[name] = img_dir / name
    SAMPLES = curate_samples()
    load_sample_field_cache()
    # 示例标签先用缓存/元数据，避免启动时对 40 张图逐张跑 OCR；
    # 抬头 OCR 命中 data/sample_fields_cache.json 时直接复用，未命中再实时识别。
    for sample in SAMPLES:
        p = SAMPLE_PATHS.get(sample["name"])
        key = _order_cache_key(p) if p else ""
        sample["order_no"] = (ORDER_CACHE.get(key)
                              or str(META.get(sample["name"], {}).get("order_no") or ""))
    save_order_cache()
    print(f"[webapp] 模型: {Path(CFG.detector.weights).name} / {PIPE.grader.backend}")
    n_cn = sum(1 for s in SAMPLES if "中文" in s["gt"]["label"])
    n_en = sum(1 for s in SAMPLES if "英文" in s["gt"]["label"])
    print(f"[webapp] 示例: {len(SAMPLES)} 张（带真值；含中文 {n_cn} / 英文 {n_en} 手写签名）")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[webapp] 打开 http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[webapp] 已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
