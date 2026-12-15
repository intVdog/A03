"""阶段3 前半：传统图像指标（预标注 + 分类器显式特征）。

核心立场：传统指标不单独做硬判决，它的两个用途是
  (1) 给标注流水线做自动预标注，标注员只复核"不确定"样本；
  (2) 作为 MobileNetV3-Small 分类器的显式输入特征（4~5 维），提供物理意义上
      的兜底信号 —— 对模糊和断裂的敏感度优于纯端到端方案。

重要工程细节：拉普拉斯方差的绝对值受分辨率影响极大，因此所有 ROI 先缩放到
固定高度（canonical_h）再计算，保证跨样本可比。
"""
from __future__ import annotations

import cv2
import numpy as np

from .schema import QualityMetrics

CANONICAL_H = 128


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def resize_by_height(img: np.ndarray, target_h: int = CANONICAL_H) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return img
    scale = target_h / float(h)
    return cv2.resize(img, (max(1, int(round(w * scale))), target_h), interpolation=cv2.INTER_AREA)


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """提取笔画（前景）掩码。

    纸张亮、墨迹暗，先用 Otsu 反相分割；若前景占比异常（>60%，说明 ROI 大面积
    是暗色/印章），退回自适应阈值，避免把整块背景当成笔画。
    """
    if gray.size == 0:
        return np.zeros_like(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if otsu.mean() > 0.6 * 255:
        adapt = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 10
        )
        return adapt
    return otsu


def small_component_stats(mask: np.ndarray) -> tuple[float, int, int]:
    """返回 (最大连通域面积占比, 细碎连通域数量, 前景像素数)。"""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0.0, 0, 0
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    total = float(areas.sum())
    if total <= 0:
        return 0.0, 0, 0
    largest = float(areas.max())
    largest_ratio = largest / total
    # "细碎"：面积小于最大连通域 10%，且 ≥ 4 像素（滤掉噪点）
    small = int(np.sum((areas < max(4.0, 0.10 * largest)) & (areas >= 4)))
    return largest_ratio, small, int(total)


def mean_stroke_width(mask: np.ndarray) -> float:
    """用距离变换估计平均笔画宽度（2×距离均值）。"""
    if mask.sum() == 0:
        return 0.0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    vals = dist[mask > 0]
    if vals.size == 0:
        return 0.0
    return float(np.mean(vals) * 2.0)


def estimate_noise(gray: np.ndarray) -> float:
    """Immerkaer 快速噪声估计（拉普拉斯掩码）。"""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, m)
    return float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(conv)) / 6.0)


def compute_metrics(roi_bgr: np.ndarray, canonical_h: int = CANONICAL_H) -> QualityMetrics:
    """计算签名 ROI 的传统质量指标。

    参数
    ----
    roi_bgr : 裁剪出的签名区域（BGR 或灰度）
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return QualityMetrics()

    img = resize_by_height(roi_bgr, canonical_h)
    gray = to_gray(img).astype(np.uint8)

    lap_var = float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F).var())
    mask = ink_mask(gray)
    ink_px = int((mask > 0).sum())
    roi_area = float(gray.size)
    ink_ratio = ink_px / roi_area if roi_area else 0.0

    if ink_px >= 8:
        ys, xs = np.where(mask > 0)
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        bbox_area = float(max(1, bw * bh))
        fill_ratio = float(ink_px / bbox_area)
        largest_ratio, small_count, _ = small_component_stats(mask)
        stroke_w = mean_stroke_width(mask)
        fg = gray[mask > 0].astype(np.float64)
        bg = gray[mask == 0].astype(np.float64)
        contrast = float(abs(float(bg.mean()) - float(fg.mean()))) if bg.size else 0.0
    else:
        fill_ratio = largest_ratio = stroke_w = contrast = 0.0
        small_count = 0

    return QualityMetrics(
        lap_var=lap_var,
        fill_ratio=fill_ratio,
        largest_cc_ratio=largest_ratio,
        small_cc_count=small_count,
        stroke_width=stroke_w,
        ink_ratio=ink_ratio,
        contrast=contrast,
        noise=estimate_noise(gray),
    )


def crop_roi(img: np.ndarray, box, pad_ratio: float = 0.10) -> np.ndarray:
    """按检测框裁剪 ROI，并按框尺寸比例外扩（默认 10%）。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * pad_ratio
    dy = (y2 - y1) * pad_ratio
    x1 = int(max(0, np.floor(x1 - dx)))
    y1 = int(max(0, np.floor(y1 - dy)))
    x2 = int(min(w, np.ceil(x2 + dx)))
    y2 = int(min(h, np.ceil(y2 + dy)))
    if x2 <= x1 or y2 <= y1:
        return img[0:0, 0:0]
    return img[y1:y2, x1:x2]


def prelabel(metrics: QualityMetrics, lap_thr: float, fill_thr: float, cc_ratio_thr: float,
             small_cc_thr: int, uncertain_band: float = 0.15) -> dict[str, str]:
    """用传统指标生成预标注标签。

    返回 {'clarity': clear|blur|uncertain, 'completeness': complete|broken|uncertain}
    —— 只给"确定的"和"不确定的"，不确定的交给人工复核，这正是预标注的正确用法。
    """
    def band(value: float, thr: float, higher_is_better: bool) -> str:
        lo, hi = thr * (1 - uncertain_band), thr * (1 + uncertain_band)
        if higher_is_better:
            if value >= hi:
                return "pos"
            if value <= lo:
                return "neg"
        else:
            if value <= lo:
                return "pos"
            if value >= hi:
                return "neg"
        return "uncertain"

    clarity = band(metrics.lap_var, lap_thr, True)
    clarity_label = {"pos": "clear", "neg": "blur", "uncertain": "uncertain"}[clarity]

    # 完整性由两个指标投票：填充率与最大连通域占比
    votes = [
        band(metrics.fill_ratio, fill_thr, True),
        band(metrics.largest_cc_ratio, cc_ratio_thr, True),
    ]
    if metrics.small_cc_count > small_cc_thr:
        votes.append("neg")
    if votes.count("neg") >= 2:
        comp = "broken"
    elif votes.count("pos") == len(votes):
        comp = "complete"
    else:
        comp = "uncertain"

    return {"clarity": clarity_label, "completeness": comp}
