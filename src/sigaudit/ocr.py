"""RapidOCR 共享引擎封装。"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

_ENGINE = None
_LOCK = threading.Lock()


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    return _ENGINE


def ocr(image: np.ndarray, *, use_det: bool = True, use_cls: bool = True) -> list[Any]:
    """返回 RapidOCR 原始结果；识别失败时返回空列表。"""
    if image is None or getattr(image, "size", 0) == 0:
        return []
    with _LOCK:
        result, _ = get_engine()(image, use_det=use_det, use_cls=use_cls)
    return result or []
