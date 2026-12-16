"""从回单图片中识别印刷单号、公司和日期。"""
from __future__ import annotations

import re
from typing import Iterable

import cv2
import numpy as np

from .ocr import ocr

ORDER_RE = re.compile(
    r"(?:单号|订单号|运单号|订单编号)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9_-]{3,})"
)
FALLBACK_RE = re.compile(r"([A-Za-z]{1,6}\d[A-Za-z0-9_-]{4,})")
COMPANY_RE = re.compile(
    r"([\u4e00-\u9fff]{2,}(?:有限责任公司|股份有限公司|有限公司|公司))"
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


class OrderNoRecognizer:
    """顶部区域优先，字段缺失时回退整图识别。"""

    def __init__(self, top_ratio: float = 0.30, max_side: int = 1800) -> None:
        self.top_ratio = top_ratio
        self.max_side = max_side

    def _resize(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(1.0, float(self.max_side) / float(max(h, w)))
        if scale >= 1.0:
            return image
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _ocr(image: np.ndarray) -> list[str]:
        result = ocr(image)
        return [str(item[1]) for item in result if len(item) >= 3 and item[1]]

    def recognize_fields(self, image: np.ndarray) -> dict[str, str]:
        if image is None or image.size == 0:
            return {"order_no": "", "company": "", "order_time": ""}
        h = image.shape[0]
        top = image[: max(1, int(h * self.top_ratio)), :]
        fields = parse_fields(self._ocr(self._resize(top)))
        if not (fields["order_no"] and fields["company"] and fields["order_time"]):
            full = parse_fields(self._ocr(self._resize(image)))
            fields = {k: fields[k] or full[k] for k in fields}
        return fields

    def recognize_order_time(self, image: np.ndarray) -> str:
        if image is None or image.size == 0:
            return ""
        h = image.shape[0]
        top = image[: max(1, int(h * self.top_ratio)), :]
        value = parse_order_time(self._ocr(self._resize(top)))
        if not value:
            value = parse_order_time(self._ocr(self._resize(image)))
        return value

    def recognize(self, image: np.ndarray) -> str:
        return self.recognize_fields(image)["order_no"]
