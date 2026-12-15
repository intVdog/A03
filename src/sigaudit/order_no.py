"""从回单图片中识别印刷单号（单号 / 订单号 / 运单号）。"""
from __future__ import annotations

import re
from typing import Iterable

import cv2
import numpy as np

ORDER_RE = re.compile(
    r"(?:单号|订单号|运单号|订单编号)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9_-]{3,})"
)
FALLBACK_RE = re.compile(r"([A-Za-z]{1,6}\d[A-Za-z0-9_-]{4,})")


def parse_order_no(texts: Iterable[str]) -> str:
    joined = " ".join(str(t) for t in texts if t)
    for pattern in (ORDER_RE, FALLBACK_RE):
        match = pattern.search(joined)
        if match:
            value = match.group(1).strip(" .,;:，。；：")
            if value:
                return value
    return ""


class OrderNoRecognizer:
    """RapidOCR 封装：先用顶部区域识别，失败后再扫描整张图。"""

    def __init__(self, top_ratio: float = 0.30, max_side: int = 1800) -> None:
        self.top_ratio = top_ratio
        self.max_side = max_side
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def _resize(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(1.0, float(self.max_side) / float(max(h, w)))
        if scale >= 1.0:
            return image
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def _ocr(self, image: np.ndarray) -> list[str]:
        result, _ = self._get_engine()(image)
        if not result:
            return []
        return [str(item[1]) for item in result if len(item) >= 3 and item[1]]

    def recognize(self, image: np.ndarray) -> str:
        if image is None or image.size == 0:
            return ""
        h = image.shape[0]
        top = image[: max(1, int(h * self.top_ratio)), :]
        for region in (top, image):
            value = parse_order_no(self._ocr(self._resize(region)))
            if value:
                return value
        return ""
