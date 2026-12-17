"""从回单图片中识别印刷单号、公司和日期。"""
from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from typing import Iterable

import cv2
import numpy as np

from .ocr import ocr

ORDER_RE = re.compile(
    r"(?:单号|订单号|运单号|订单编号)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9_-]{3,})"
)
FALLBACK_RE = re.compile(r"([A-Za-z]{1,6}\d[A-Za-z0-9_-]{4,})")
COMPANY_RE = re.compile(
    r"([\u4e00-\u9fff]{2,}(?:有限责任公司|股份有限公司|有限公司|公司|配送中心|物流中心))"
)
DATE_RE = re.compile(
    r"(?:日期|时间|开单日期)\s*[:：]?\s*"
    r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})"
)
BARE_DATE_RE = re.compile(r"(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})")


def _join(texts: Iterable[str]) -> str:
    return " ".join(str(t) for t in texts if t)


def parse_order_no(texts: Iterable[str]) -> str:
    joined = _join(texts)
    for pattern in (ORDER_RE, FALLBACK_RE):
        match = pattern.search(joined)
        if match:
            value = match.group(1).strip(" .,;:，。；：")
            if value:
                return value
    return ""


def parse_company(texts: Iterable[str]) -> str:
    for text in texts:
        compact = re.sub(r"\s+", "", str(text or ""))
        match = COMPANY_RE.search(compact)
        if match:
            return match.group(1)
    return ""


def parse_order_time(texts: Iterable[str]) -> str:
    joined = _join(texts)
    for pattern in (DATE_RE, BARE_DATE_RE):
        match = pattern.search(joined)
        if match:
            year, month, day = (int(v) for v in match.groups())
            return f"{year:04d}-{month:02d}-{day:02d}"
    return ""


def parse_fields(texts: Iterable[str]) -> dict[str, str]:
    texts = list(texts)
    return {
        "order_no": parse_order_no(texts),
        "company": parse_company(texts),
        "order_time": parse_order_time(texts),
    }


_FIELD_CACHE: "OrderedDict[tuple, dict[str, str]]" = OrderedDict()
_FIELD_CACHE_LOCK = threading.Lock()
_FIELD_CACHE_MAX = 128


class OrderNoRecognizer:
    """顶部区域优先；先用快速 OCR，字段缺失时回退默认/整图识别。"""

    def __init__(self, top_ratio: float = 0.30, max_side: int = 1800) -> None:
        self.top_ratio = top_ratio
        self.max_side = max_side

    def _cache_key(self, image: np.ndarray) -> tuple:
        h = hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest()
        return (h, tuple(image.shape), self.top_ratio, self.max_side)

    def _resize(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(1.0, float(self.max_side) / float(max(h, w)))
        if scale >= 1.0:
            return image
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _ocr(image: np.ndarray, *, fast: bool = False) -> list[str]:
        result = ocr(image, fast=fast, use_cls=False) if fast else ocr(image)
        return [str(item[1]) for item in result if len(item) >= 3 and item[1]]

    def _cache_get(self, key: tuple) -> dict[str, str] | None:
        with _FIELD_CACHE_LOCK:
            cached = _FIELD_CACHE.get(key)
            if cached is not None:
                _FIELD_CACHE.move_to_end(key)
                return dict(cached)
        return None

    def _cache_put(self, key: tuple, fields: dict[str, str]) -> None:
        with _FIELD_CACHE_LOCK:
            _FIELD_CACHE[key] = dict(fields)
            _FIELD_CACHE.move_to_end(key)
            while len(_FIELD_CACHE) > _FIELD_CACHE_MAX:
                _FIELD_CACHE.popitem(last=False)

    def recognize_fields(self, image: np.ndarray) -> dict[str, str]:
        if image is None or image.size == 0:
            return {"order_no": "", "company": "", "order_time": ""}
        key = self._cache_key(image)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        h = image.shape[0]
        top = image[: max(1, int(h * self.top_ratio)), :]
        top_resized = self._resize(top)
        # 快速路径覆盖大部分清晰回单；任一字段缺失才使用默认检测配置兜底，
        # 避免把所有请求都压到慢的默认检测器上。
        fields = parse_fields(self._ocr(top_resized, fast=True))
        if not (fields["order_no"] and fields["company"] and fields["order_time"]):
            fallback = parse_fields(self._ocr(top_resized))
            fields = {k: fields[k] or fallback[k] for k in fields}
        if not (fields["order_no"] and fields["company"] and fields["order_time"]):
            full = parse_fields(self._ocr(self._resize(image)))
            fields = {k: fields[k] or full[k] for k in fields}
        self._cache_put(key, fields)
        return fields

    def recognize_order_time(self, image: np.ndarray) -> str:
        if image is None or image.size == 0:
            return ""
        key = self._cache_key(image)
        cached = self._cache_get(key)
        if cached is not None:
            return str(cached.get("order_time") or "")
        h = image.shape[0]
        top = image[: max(1, int(h * self.top_ratio)), :]
        top_resized = self._resize(top)
        value = parse_order_time(self._ocr(top_resized, fast=True))
        if not value:
            value = parse_order_time(self._ocr(top_resized))
        if not value:
            value = parse_order_time(self._ocr(self._resize(image)))
        return value

    def recognize(self, image: np.ndarray) -> str:
        return self.recognize_fields(image)["order_no"]
