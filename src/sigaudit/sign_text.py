"""签名文字识别：从签名 ROI 中识别客户 / 司机姓名。"""
from __future__ import annotations

import re

import cv2
import numpy as np

from .ocr import ocr
from .quality import crop_roi

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LABEL_RE = re.compile(r"^(?:客户签收|司机签字|客户|司机)\s*[:：]?\s*")
CLEAN_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z·.\- ]")


def _blue_ink_mask(roi: np.ndarray) -> np.ndarray:
    """回单签名通常为蓝黑墨水；去掉红章、表格线和黑色印刷文字。"""
    b, g, r = cv2.split(roi.astype(np.int16))
    mask = (b - r > 15) & (b - g > 15) & (b > 50)
    if int(mask.sum()) >= 20:
        return mask
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th > 0


def _clean_name(text: str) -> str:
    text = LABEL_RE.sub("", str(text or "").strip())
    text = CLEAN_RE.sub("", text).strip()
    if CJK_RE.search(text):
        text = re.sub(r"\s+", "", text)
    else:
        text = re.sub(r"\s+", " ", text).strip()
    if len(re.findall(r"[\u4e00-\u9fffA-Za-z]", text)) < 2:
        return ""
    return text


class SignatureTextRecognizer:
    """签名 ROI 去章后按单行识别，低置信结果返回空字符串。"""

    def __init__(self, pad_ratio: float = 0.12, min_score: float = 0.70) -> None:
        self.pad_ratio = pad_ratio
        self.min_score = min_score

    def recognize(self, image: np.ndarray, box) -> str:
        if image is None or box is None:
            return ""
        roi = crop_roi(image, box, self.pad_ratio)
        if roi.size == 0:
            return ""
        mask = _blue_ink_mask(roi)
        processed = np.full(roi.shape[:2], 255, dtype=np.uint8)
        processed[mask] = 0
        result = ocr(processed, use_det=False, use_cls=False)
        if not result:
            return ""
        best_text = ""
        best_score = 0.0
        for item in result:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                text = str(item[0])
                score = float(item[1])
                if score > best_score:
                    best_text, best_score = text, score
        if best_score < self.min_score:
            return ""
        return _clean_name(best_text)
