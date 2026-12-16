"""回单签名审核 Web 服务（标准库 http.server）。

前端在 `app/static/`（index.html / style.css / app.js），后端负责静态资源、
示例库、推理接口与单号识别。权重启动时加载一次常驻内存，符合批量审核的部署形态。

用法:
    python app/webapp.py --config configs/default.yaml --port 7860
    浏览器打开 http://127.0.0.1:7860

接口:
    GET  /                      前端页面
    GET  /static/<file>         静态资源
    GET  /api/health            模型与流水线状态
    GET  /api/samples           示例回单列表（带真值、单号）
    GET  /sample/<name>         示例回单图片
    POST /api/audit             审核一张图
         multipart: file=<图片>           （上传）
         application/json: {"sample": "syn_00010.jpg"}  （示例库）

返回 JSON 同时包含扁平字段（兼容旧用法）与分层结构（detections / slot / quality / timings）。
"""
from __future__ import annotations

import argparse
import base64
import cgi
import json
import mimetypes
import random
import sys
import threading
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.decision import REASON_TEXT, VERDICT_TEXT, explain  # noqa: E402
from sigaudit.info_match import apply_info_match, match_info  # noqa: E402
from sigaudit.order_no import OrderNoRecognizer  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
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

PIPE: SignatureAuditPipeline | None = None
CFG: PipelineConfig | None = None
SAMPLES: list[dict] = []
META: dict[str, dict] = {}
SAMPLE_PATHS: dict[str, Path] = {}
LOCK = threading.Lock()
ORDER_CACHE_PATH = ROOT / "data" / "order_no_cache.json"
ORDER_CACHE: dict[str, str] = {}
ORDER_RECOGNIZER: OrderNoRecognizer | None = None
ORDER_LOCK = threading.Lock()
SIGN_TEXT_RECOGNIZER: SignatureTextRecognizer | None = None
RECEIPT_FIELD_CACHE: dict[str, dict] = {}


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


def _order_recognizer() -> OrderNoRecognizer:
    global ORDER_RECOGNIZER
    if ORDER_RECOGNIZER is None:
        ORDER_RECOGNIZER = OrderNoRecognizer()
    return ORDER_RECOGNIZER


def recognize_order_no(image: np.ndarray | None) -> str:
    if image is None:
        return ""
    try:
        with ORDER_LOCK:
            return _order_recognizer().recognize(image)
    except Exception as exc:  # noqa: BLE001
        print(f"[webapp] 单号识别失败: {exc}", flush=True)
        return ""


def recognize_receipt_fields(image: np.ndarray | None) -> dict[str, str]:
    if image is None:
        return {"order_no": "", "company": "", "order_time": ""}
    try:
        with ORDER_LOCK:
            return _order_recognizer().recognize_fields(image)
    except Exception as exc:  # noqa: BLE001
        print(f"[webapp] 回单抬头识别失败: {exc}", flush=True)
        return {"order_no": "", "company": "", "order_time": ""}


def sample_receipt_fields(name: str, image: np.ndarray | None) -> dict[str, str]:
    cached = RECEIPT_FIELD_CACHE.get(name)
    if cached is not None:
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


def recognize_sign_names(image: np.ndarray, result) -> dict[str, str]:
    names = {"customer": "", "driver": ""}
    try:
        recognizer = _sign_text_recognizer()
        if result.multisign.enabled:
            for slot in result.multisign.slots:
                if slot.signed and slot.box:
                    text = recognizer.recognize(image, slot.box)
                    slot.text = text
                    if slot.role in names:
                        names[slot.role] = text
        elif result.stage1.best is not None:
            names["customer"] = recognizer.recognize(image, result.stage1.best.box)
    except Exception as exc:  # noqa: BLE001
        print(f"[webapp] 签名文字识别失败: {exc}", flush=True)
    return names


def sample_order_no(name: str) -> str:
    path = SAMPLE_PATHS.get(name)
    if path is None:
        return ""
    key = _order_cache_key(path)
    if key in ORDER_CACHE:
        return ORDER_CACHE[key]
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
        signed = [s for s in slots if s.get("signed")]
        extras = m.get("extra_signatures") or []
        if not signed and not extras:
            return {"verdict": "reject", "label": prefix + "未签名", "reasons": ["no_signature"]}
        reasons: list[str] = []
        for slot in slots:
            role = str(slot.get("role") or "signature")
            if slot.get("required") and not slot.get("signed"):
                reasons.append(f"missing_signature_{role}")
            if slot.get("signed"):
                if slot.get("clarity") == "blur":
                    reasons.append(f"blur_{role}")
                if slot.get("completeness") == "broken":
                    reasons.append(f"broken_{role}")
        if extras:
            reasons.append("extra_signature")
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
                  order_no: str = "", company: str = "", order_time: str = "") -> dict:
    s1, s2, s3 = res.stage1, res.stage2, res.stage3
    h, w = img.shape[:2]
    m = s3.metrics
    row = res.summary_row()

    annotated = ""
    if with_annotated:
        ok, enc = cv2.imencode(".jpg", annotate(img, res), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        annotated = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode() if ok else ""

    payload = {
        # ---- 兼容旧字段
        "verdict": res.verdict,
        "verdict_text": VERDICT_TEXT.get(res.verdict, res.verdict),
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
        "provenance": {
            "status": res.provenance.status,
            "reason": res.provenance.reason,
            "order_id": str(res.provenance.payload.get("id", "")) if res.provenance.payload else "",
            "n_qr": res.provenance.n_qr,
            "bbox": [_r(v, 1) for v in res.provenance.bbox] if res.provenance.bbox else None,
        },
        "llm": res.llm,
        "annotated": annotated,
        "gt": gt,
        "summary": row,
    }
    return payload


# ---------------------------------------------------------------- HTTP 处理
class Handler(BaseHTTPRequestHandler):
    server_version = "sigaudit/1.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    # ---------------------------------------------------------- 响应工具
    def _send(self, code: int, body: bytes, ctype: str, cache: bool = False) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if not cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _err(self, msg: str, code: int = 400) -> None:
        self._json({"error": msg}, code)

    # ------------------------------------------------------------ 路由
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return
            if path in ("/camera", "/camera.html"):
                self._send_file(STATIC_DIR / "camera.html")
                return
            if path.startswith("/static/"):
                rel = unquote(path[len("/static/"):])
                target = (STATIC_DIR / rel).resolve()
                if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                    self._err("not found", 404)
                    return
                self._send_file(target)
                return
            if path == "/api/health":
                self._json({
                    "ok": True,
                    "detector": Path(CFG.detector.weights).stem if CFG else "",
                    "grader": PIPE.grader.backend if PIPE else "",
                    "sahi": str(CFG.detector.use_sahi) if CFG else "",
                    "samples": len(SAMPLES),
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
            self._err("not found", 404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._err(str(exc), 500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/audit":
            self._err("not found", 404)
            return
        try:
            ctype = self.headers.get("Content-Type", "")
            image = None
            image_name = "upload"
            sample_name = None
            gt = None
            template_req = None
            meta_template = None
            position_req = None
            with_annotated = True
            with_order_no = True
            with_names = True

            if ctype.startswith("application/json"):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                body = json.loads(raw or b"{}")
                sample_name = body.get("sample")
                template_req = body.get("template")
                position_req = body.get("position")
                if "annotated" in body:
                    with_annotated = bool(body.get("annotated"))
                if "order_no" in body:
                    with_order_no = bool(body.get("order_no"))
                if "names" in body:
                    with_names = bool(body.get("names"))
                if not sample_name:
                    self._err("请求缺少 file 或 sample 字段")
                    return
                if sample_name not in SAMPLE_PATHS:
                    self._err("sample 不存在", 404)
                    return
                data = SAMPLE_PATHS[sample_name].read_bytes()
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                image_name = sample_name
                gt = expected_gt(META[sample_name])
                meta_template = META[sample_name].get("template")
            elif ctype.startswith("multipart/form-data"):
                if int(self.headers.get("Content-Length", "0")) > MAX_UPLOAD:
                    self._err("图片过大（>25MB）", 413)
                    return
                form = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                        environ={"REQUEST_METHOD": "POST",
                                                 "CONTENT_TYPE": ctype,
                                                 "CONTENT_LENGTH": self.headers.get("Content-Length", "0")})
                if "file" not in form:
                    self._err("缺少 file 字段")
                    return
                if "template" in form:
                    template_req = form.getvalue("template")
                if "position" in form:
                    position_req = form.getvalue("position")
                if "annotated" in form:
                    with_annotated = str(form.getvalue("annotated")).lower() not in ("0", "false", "no", "")
                if "order_no" in form:
                    with_order_no = str(form.getvalue("order_no")).lower() not in ("0", "false", "no", "")
                if "names" in form:
                    with_names = str(form.getvalue("names")).lower() not in ("0", "false", "no", "")
                item = form["file"]
                data = item.file.read()
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                image_name = Path(getattr(item, "filename", "upload") or "upload").name
            elif ctype.startswith("application/x-www-form-urlencoded"):
                length = int(self.headers.get("Content-Length", "0"))
                form = parse_qs(self.rfile.read(length).decode("utf-8", "ignore"))
                sample_name = (form.get("sample") or [None])[0]
                if not sample_name or sample_name not in SAMPLE_PATHS:
                    self._err("sample 不存在", 404)
                    return
                data = SAMPLE_PATHS[sample_name].read_bytes()
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                image_name = sample_name
                gt = expected_gt(META[sample_name])
                meta_template = META[sample_name].get("template")
                template_req = (form.get("template") or [None])[0]
                position_req = (form.get("position") or [None])[0]
                with_annotated = (form.get("annotated") or ["1"])[0].lower() not in ("0", "false", "no", "")
                with_order_no = (form.get("order_no") or ["1"])[0].lower() not in ("0", "false", "no", "")
                with_names = (form.get("names") or ["1"])[0].lower() not in ("0", "false", "no", "")
            else:
                self._err("不支持的 Content-Type")
                return

            if image is None:
                self._err("无法解码图片")
                return
            if PIPE is None or CFG is None:
                self._err("模型尚未加载", 503)
                return

            template = None
            if template_req and template_req != "auto":
                template = template_req
            elif meta_template:
                template = meta_template
            position_method = position_req if position_req in ("template", "layout", "none") else None
            with LOCK:
                res = PIPE.run(image, template=template, image_name=image_name,
                               position_method=position_method)

            header_fields = {"order_no": "", "company": "", "order_time": ""}
            if with_order_no:
                header_fields = (
                    sample_receipt_fields(sample_name, image)
                    if sample_name else recognize_receipt_fields(image)
                )
            elif sample_name:
                header_fields["order_no"] = sample_order_no(sample_name)

            sign_text = {"customer": "", "driver": ""}
            if with_names:
                sign_text = recognize_sign_names(image, res)
            res.sign_text = sign_text

            if with_order_no and CFG.database.enabled:
                info = match_info({
                    "company": header_fields.get("company", ""),
                    "order_no": header_fields.get("order_no", ""),
                    "order_time": header_fields.get("order_time", ""),
                    "customer_name": sign_text.get("customer", ""),
                    "driver_name": sign_text.get("driver", ""),
                }, CFG.database)
                apply_info_match(res, info)
            else:
                info = {
                    "enabled": False,
                    "status": "disabled",
                    "summary": "信息比对未启用",
                    "fields": [],
                }
            res.info_match = info

            payload = build_payload(
                res, image, name=image_name, gt=gt,
                with_annotated=with_annotated,
                order_no=header_fields.get("order_no", ""),
                company=header_fields.get("company", ""),
                order_time=header_fields.get("order_time", ""),
            )
            self._json(payload)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._err(str(exc), 500)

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
    args = ap.parse_args()

    CFG = PipelineConfig.from_yaml(args.config)
    PIPE = SignatureAuditPipeline(CFG)
    _ = PIPE.detector  # 预热：提前加载检测权重
    _ = PIPE.grader    # 预热：提前加载质量分类器
    _ = PIPE.position  # 预热：模板库
    META = load_meta()
    load_order_cache()
    SAMPLE_PATHS.clear()
    for root, img_dir in SAMPLE_ROOTS:
        for name in META:
            if (img_dir / name).is_file():
                SAMPLE_PATHS[name] = img_dir / name
    SAMPLES = curate_samples()
    for sample in SAMPLES:
        sample["order_no"] = sample_order_no(sample["name"])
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
