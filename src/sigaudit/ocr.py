"""RapidOCR 共享引擎封装。"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

_ENGINE = None
_FAST_ENGINE = None
_LOCK = threading.Lock()


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    return _ENGINE


def get_fast_engine():
    """顶部印刷字段识别用的快速配置。

    回单抬头字段字号大、方向正，不需要把检测短边放大到 736；限制长边并
    关闭方向分类器可把单次抬头 OCR 从约 1.3~2.0s 降到约 0.3~0.6s。
    低置信/字段缺失时调用方仍会回退到默认引擎，保住识别率。
    """
    global _FAST_ENGINE
    if _FAST_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _FAST_ENGINE = RapidOCR(
            det_limit_side_len=1280,
            det_limit_type="max",
            intra_op_num_threads=4,
            inter_op_num_threads=1,
        )
    return _FAST_ENGINE


def ocr(image: np.ndarray, *, use_det: bool = True, use_cls: bool = True,
        fast: bool = False) -> list[Any]:
    """返回 RapidOCR 原始结果；识别失败时返回空列表。"""
    if image is None or getattr(image, "size", 0) == 0:
        return []
    with _LOCK:
        engine = get_fast_engine() if fast else get_engine()
        result, _ = engine(image, use_det=use_det, use_cls=use_cls)
    return result or []
