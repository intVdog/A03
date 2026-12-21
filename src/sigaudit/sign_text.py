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
    """签名 ROI 去章后按单行识别，低置信结果返回空字符串。

    手写签名对裁切边界很敏感，同一张回单在不同外扩比例下可能得到
    完整姓名、截断姓名或空结果。这里用多组裁切比例分别识别，再按
    一致票数和最高置信度选择姓名，避免单次裁切失败。
    """

    _EXTRA_PADS = (0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30)

    def __init__(self, pad_ratio: float = 0.12, min_score: float = 0.70) -> None:
        self.pad_ratio = pad_ratio
        self.min_score = min_score

    def _pads(self) -> list[float]:
        pads = {round(float(self.pad_ratio), 3)} | {round(float(p), 3) for p in self._EXTRA_PADS}
        return sorted(p for p in pads if p >= 0)

    def _read_roi(self, roi: np.ndarray, pad: float, rotation: int = 0) -> list[dict]:
        if roi.size == 0:
            return []
        if rotation:
            code = {
                90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE,
            }.get(int(rotation))
            if code is None:
                return []
            roi = cv2.rotate(roi, code)
        mask = _blue_ink_mask(roi)
        processed = np.full(roi.shape[:2], 255, dtype=np.uint8)
        processed[mask] = 0
        result = ocr(processed, use_det=False, use_cls=False)
        found: list[dict] = []
        for item in result or []:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            name = _clean_name(str(item[0]))
            if not name:
                continue
            score = float(item[1])
            if score < self.min_score:
                continue
            found.append({"name": name, "score": score, "pad": pad, "rotation": rotation})
        return found

    def _candidates(self, image: np.ndarray, box) -> list[dict]:
        candidates: list[dict] = []
        for pad in self._pads():
            candidates.extend(self._read_roi(crop_roi(image, box, pad), pad))
        if candidates:
            return candidates
        # 某些拍摄方向下整个签名在画面中旋转了 90 度，正向识别会为空；
        # 仅在正向全部失败时尝试旋转，避免正常图片引入额外误识别。
        for pad in (0.08, 0.16, 0.25):
            roi = crop_roi(image, box, pad)
            for rotation in (90, 180, 270):
                candidates.extend(self._read_roi(roi, pad, rotation))
        return candidates

    def recognize_detail(self, image: np.ndarray, box) -> dict:
        if image is None or box is None:
            return {"name": "", "score": 0.0, "candidates": []}
        candidates = self._candidates(image, box)
        if not candidates:
            return {"name": "", "score": 0.0, "candidates": []}
        groups: dict[str, dict] = {}
        for c in candidates:
            g = groups.setdefault(c["name"], {"name": c["name"], "count": 0, "best": 0.0, "pads": []})
            g["count"] += 1
            g["best"] = max(g["best"], c["score"])
            g["pads"].append(c["pad"])
        ranked = sorted(
            groups.values(),
            key=lambda g: (g["count"], len(g["name"]), g["best"]),
            reverse=True,
        )
        chosen = ranked[0]
        return {
            "name": chosen["name"],
            "score": round(float(chosen["best"]), 4),
            "candidates": candidates,
            "votes": ranked,
        }

    def recognize(self, image: np.ndarray, box) -> str:
        return str(self.recognize_detail(image, box).get("name") or "")
