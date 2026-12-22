"""Qwen3-VL-Plus 文字识别客户端（PP-OCRv4 失败时的保底识别）。

通过阿里云百炼 OpenAI 兼容接口，一次识别回单中的单号、公司、日期和
客户 / 司机签名姓名。调用参数从独立配置文件 configs/qwen.yaml 读取。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import urllib.request
from collections import OrderedDict
from typing import Any

import cv2
import numpy as np

from .config import QwenConfig

DEFAULT_PROMPT = """你是物流回单文字识别引擎。请读取图片中的文字，提取以下字段：
- order_time: 回单日期，格式 YYYY-MM-DD
- company: 公司名称
- order_no: 单号
- customer_name: “客户签收”栏中的手写签名姓名
- driver_name: “司机签字”栏中的手写签名姓名
只返回一个 JSON 对象，不要解释，不要 Markdown 代码块。字段名必须是 order_time、company、order_no、customer_name、driver_name。看不清或不存在的字段返回空字符串，不要猜测。"""

_EMPTY = {
    "order_time": "",
    "company": "",
    "order_no": "",
    "customer_name": "",
    "driver_name": "",
}


class QwenOCR:
    def __init__(self, cfg: QwenConfig) -> None:
        self.cfg = cfg
        self.api_key = str(os.environ.get("QWEN_API_KEY") or cfg.api_key or "").strip()
        self._cache: OrderedDict[str, dict[str, str]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.model and self.cfg.base_url and self.api_key)

    def recognize(self, image: np.ndarray) -> dict[str, str] | None:
        """识别一张图；返回字段字典，网络/解析失败返回 None。"""
        if not self.ready or image is None or getattr(image, "size", 0) == 0:
            return None
        data_url, digest = self._encode(image)
        with self._lock:
            if digest in self._cache:
                self._cache.move_to_end(digest)
                return dict(self._cache[digest])
            try:
                content = self._call(data_url)
                fields = self._parse_fields(content)
            except Exception as exc:  # noqa: BLE001
                print(f"[qwen_ocr] 识别失败: {exc}", flush=True)
                return None
            if fields is None:
                return None
            self._cache[digest] = fields
            while len(self._cache) > max(1, int(self.cfg.cache_size)):
                self._cache.popitem(last=False)
            return dict(fields)

    def _encode(self, image: np.ndarray) -> tuple[str, str]:
        h, w = image.shape[:2]
        scale = min(1.0, float(self.cfg.max_side) / float(max(h, w)))
        if scale < 1.0:
            image = cv2.resize(
                image,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("图片编码失败")
        raw = buf.tobytes()
        digest = hashlib.sha1(raw).hexdigest()
        return "data:image/jpeg;base64," + base64.b64encode(raw).decode(), digest

    def _call(self, data_url: str) -> str:
        payload = {
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": DEFAULT_PROMPT},
                    ],
                }
            ],
            "temperature": float(self.cfg.temperature),
            "max_tokens": int(self.cfg.max_tokens),
        }
        req = urllib.request.Request(
            self.cfg.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(self.cfg.timeout_s)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        return str(text or "")

    @classmethod
    def _parse_fields(cls, text: str) -> dict[str, str] | None:
        obj = cls._parse_json(text)
        if not isinstance(obj, dict):
            return None
        if isinstance(obj.get("data"), dict):
            obj = obj["data"]

        def pick(*keys: str) -> str:
            for key in keys:
                if key in obj and obj[key] is not None:
                    return str(obj[key])
            return ""

        return {
            "order_time": _normalize_date(pick("order_time", "date", "time")),
            "company": _clean_company(pick("company", "company_name")),
            "order_no": _clean_order_no(pick("order_no", "order_number", "tracking_no")),
            "customer_name": _clean_name(pick("customer_name", "customer", "customer_signature")),
            "driver_name": _clean_name(pick("driver_name", "driver", "driver_signature")),
        }

    @staticmethod
    def _parse_json(text: str) -> Any:
        s = str(text or "").strip()
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()
        try:
            return json.loads(s)
        except Exception:  # noqa: BLE001
            match = re.search(r"\{.*\}", s, flags=re.S)
            if match:
                try:
                    return json.loads(match.group(0))
                except Exception:  # noqa: BLE001
                    pass
        return None


def _normalize_date(value: str) -> str:
    match = re.search(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})", value)
    if match:
        year, month, day = (int(v) for v in match.groups())
        return f"{year:04d}-{month:02d}-{day:02d}"
    return ""


def _clean_company(value: str) -> str:
    return re.sub(r"\s+", "", str(value or "").strip())


def _clean_order_no(value: str) -> str:
    s = re.sub(r"^(?:单号|订单号|运单号|订单编号)\s*[:：]?\s*", "", str(value or "").strip())
    return re.sub(r"\s+", "", s)


def _clean_name(value: str) -> str:
    s = re.sub(r"^(?:客户签收|司机签字|客户|司机)\s*[:：]?\s*", "", str(value or "").strip())
    return re.sub(r"\s+", "", s).strip("，。；;、")


__all__ = ["QwenOCR", "DEFAULT_PROMPT"]
