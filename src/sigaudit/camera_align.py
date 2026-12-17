"""实时摄像头：用参考画面 + 特征匹配跟踪回单位置。

实时取景往往只包含回单下半部分，纸张四角可能不在画面内，单靠
``find_document_quad`` 无法知道表单在画面中的位置。这里保存一帧
参考画面和两个签收栏的坐标；每帧用 SIFT（不可用时退化为 ORB）
匹配参考画面的印刷表格/文字特征，求单应矩阵，再把栏位映射到当前帧。

同一个回单在画面中平移、缩放、旋转或轻微透视变化时，参考框会跟着走。
如果当前回单换成了另一张版式，重新锁定一次参考即可。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

_MAX_SIDE = 1000
_MIN_MATCHES = 12
_RATIO = 0.75
_MAX_FEATURES = 1800


class ReferenceTracker:
    """加载一份参考画面与签收栏，提供“参考坐标 → 当前帧坐标”的映射。"""

    def __init__(self, image_path: str | Path, meta_path: str | Path) -> None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"无法读取参考画面: {image_path}")
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        raw_slots = meta.get("slots") or []
        if len(raw_slots) < 2:
            raise ValueError("参考画面至少需要两个签收栏")
        self.slots: list[dict] = []
        for item in raw_slots:
            rect = tuple(float(v) for v in item["rect"])
            self.slots.append({
                "role": str(item.get("role", "signature")),
                "required": bool(item.get("required", True)),
                "rect": rect,
            })

        self._use_sift = hasattr(cv2, "SIFT_create")
        if self._use_sift:
            self._detector = cv2.SIFT_create(nfeatures=_MAX_FEATURES)
            self._norm = cv2.NORM_L2
        else:
            self._detector = cv2.ORB_create(nfeatures=_MAX_FEATURES * 2)
            self._norm = cv2.NORM_HAMMING

        gray = self._gray(image)
        self._ref_h, self._ref_w = gray.shape[:2]
        self._ref_kp, self._ref_des = self._detector.detectAndCompute(gray, None)

    @staticmethod
    def _resize(image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(1.0, _MAX_SIDE / float(max(h, w)))
        if scale >= 1.0:
            return image
        return cv2.resize(image, (max(1, int(round(w * scale))),
                                  max(1, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA)

    def _gray(self, image: np.ndarray) -> np.ndarray:
        small = self._resize(image)
        if small.ndim == 3:
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small

    def map_to_frame(self, frame: np.ndarray) -> dict | None:
        """返回当前帧归一化坐标下的 slots；匹配失败返回 None。"""
        if self._ref_des is None or len(self._ref_kp) < _MIN_MATCHES:
            return None
        gray = self._gray(frame)
        kp, des = self._detector.detectAndCompute(gray, None)
        if des is None or len(kp) < _MIN_MATCHES:
            return None
        matcher = cv2.BFMatcher(self._norm)
        try:
            pairs = matcher.knnMatch(self._ref_des, des, k=2)
        except cv2.error:
            return None
        good = [m for m, n in pairs if m.distance < _RATIO * n.distance]
        if len(good) < _MIN_MATCHES:
            return None
        src = np.float32([self._ref_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if homography is None or inlier_mask is None:
            return None
        inliers = int(inlier_mask.sum())
        if inliers < _MIN_MATCHES or inliers / max(1, len(good)) < 0.30:
            return None

        frame_h, frame_w = gray.shape[:2]
        corners = np.float32([
            [0, 0], [self._ref_w - 1, 0],
            [self._ref_w - 1, self._ref_h - 1], [0, self._ref_h - 1],
        ]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
        if not np.isfinite(projected).all():
            return None
        area = cv2.contourArea(projected.astype(np.float32))
        if area < 0.03 * frame_w * frame_h:
            return None

        mapped_slots: list[dict] = []
        for slot in self.slots:
            x1, y1, x2, y2 = slot["rect"]
            pts = np.float32([
                [x1 * self._ref_w, y1 * self._ref_h],
                [x2 * self._ref_w, y1 * self._ref_h],
                [x2 * self._ref_w, y2 * self._ref_h],
                [x1 * self._ref_w, y2 * self._ref_h],
            ]).reshape(-1, 1, 2)
            out = cv2.perspectiveTransform(pts, homography).reshape(-1, 2)
            if not np.isfinite(out).all():
                return None
            mapped_slots.append({
                "role": slot["role"],
                "required": slot["required"],
                "rect": (
                    max(0.0, min(1.0, float(out[:, 0].min() / frame_w))),
                    max(0.0, min(1.0, float(out[:, 1].min() / frame_h))),
                    max(0.0, min(1.0, float(out[:, 0].max() / frame_w))),
                    max(0.0, min(1.0, float(out[:, 1].max() / frame_h))),
                ),
            })
        return {
            "slots": mapped_slots,
            "inliers": inliers,
            "matches": len(good),
            "method": "sift" if self._use_sift else "orb",
        }


__all__ = ["ReferenceTracker"]
