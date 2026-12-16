"""拍照/扫描采集端预处理：纸张边缘、透视校正、反光/阴影/空白/清晰度检查。

这些都是**确定性图像处理**，不增加模型权重：
- `find_document_quad`：在照片里找纸张四边形（不是表格内框）。只有存在明显背景、
  且四角不是全白纸时才认为需要透视校正；扫描件/合成回单不会误裁边。
- `warp_document`：四点透视变换，返回校正图和单应矩阵；后续流水线在校正图上跑，
  展示/叠加时再用逆矩阵把坐标映射回原图。
- `image_checks`：空白、曝光/高光、阴影、清晰度等现场质量提示，只做引导，
  不替代最终阶段3的质量分级。
- `map_box_to_source` / `map_result_to_source`：把校正图坐标映射回原图。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .schema import AuditResult

__all__ = [
    "DocQuad",
    "find_document_quad",
    "warp_document",
    "map_box_to_source",
    "map_result_to_source",
    "image_checks",
    "order_quad",
    "focus_score",
]


@dataclass
class DocQuad:
    """检测到的纸张四边形。"""

    quad: np.ndarray          # (4, 2) 原图坐标，顺序 TL/TR/BR/BL
    area_ratio: float
    background_contrast: float
    method: str = "contour"


def order_quad(points) -> np.ndarray:
    """把四个点按 TL、TR、BR、BL 排序。"""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[int(np.argmin(s))]
    ordered[2] = pts[int(np.argmax(s))]
    ordered[1] = pts[int(np.argmax(d))]
    ordered[3] = pts[int(np.argmin(d))]
    return ordered


def _paper_like(pix: np.ndarray, max_side: int = 1200) -> np.ndarray:
    """判断像素是否像白纸：亮度高、饱和度低。用于排除整页扫描件。"""
    if pix.size == 0:
        return np.zeros(0, dtype=bool)
    gray = cv2.cvtColor(pix, cv2.COLOR_BGR2GRAY) if pix.ndim == 3 else pix
    hsv = cv2.cvtColor(pix, cv2.COLOR_BGR2HSV) if pix.ndim == 3 else None
    sat = hsv[..., 1] if hsv is not None else np.zeros_like(gray)
    return (gray > 175) & (sat < 65)


def _corner_paperlike(small: np.ndarray) -> bool:
    h, w = small.shape[:2]
    pw, ph = max(3, int(w * 0.04)), max(3, int(h * 0.04))
    patches = [
        small[:ph, :pw], small[:ph, -pw:], small[-ph:, :pw], small[-ph:, -pw:]
    ]
    vals = []
    for p in patches:
        mask = _paper_like(p)
        vals.append(float(mask.mean()) if mask.size else 0.0)
    return all(v >= 0.8 for v in vals)


def _find_quad_candidates(gray: np.ndarray) -> list[np.ndarray]:
    """返回候选四边形（小图坐标）。优先使用边缘，再用亮纸区域兜底。"""
    candidates: list[np.ndarray] = []
    h, w = gray.shape[:2]

    # 1) 边缘轮廓：纸张边缘通常是一条很长的直线段矩形
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 35, 110)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_img = float(h * w)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        area = cv2.contourArea(c)
        if area < area_img * 0.18:
            break
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.035, 0.05):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                candidates.append(approx.reshape(4, 2).astype(np.float32))
                break

    # 2) 亮纸区域兜底（暗背景/桌面上的白纸）
    try:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            area = cv2.contourArea(c)
            if area < area_img * 0.18 or area > area_img * 0.995:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.035, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidates.append(approx.reshape(4, 2).astype(np.float32))
                    break
    except cv2.error:
        pass
    return candidates


def find_document_quad(img: np.ndarray, max_side: int = 1200,
                       min_area: float = 0.18, max_area: float = 0.97) -> DocQuad | None:
    """寻找纸张外轮廓；没有明显背景/整页铺满时返回 None。

    对扫描件、合成回单和整页特写，四角通常是白纸且外围也是白纸，
    此时不做裁边，避免把表格内框当成纸张边框；拍照/高拍仪有明显背景时才会校正。
    """
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if _corner_paperlike(small):
        return None

    hh, ww = gray.shape[:2]
    area_img = float(hh * ww)
    paper_mask = _paper_like(small)
    best: DocQuad | None = None
    for cand in _find_quad_candidates(gray):
        cand = order_quad(cand)
        area = cv2.contourArea(cand)
        ratio = area / area_img if area_img else 0.0
        if not (min_area <= ratio <= max_area):
            continue
        # 四边必须够长，避免把印章/表格小框当成纸张
        side_lens = [np.linalg.norm(cand[i] - cand[(i + 1) % 4]) for i in range(4)]
        if min(side_lens) < min(ww, hh) * 0.12:
            continue
        mask = np.zeros((hh, ww), dtype=np.uint8)
        cv2.fillConvexPoly(mask, cand.astype(np.int32), 255)
        inside = mask > 0
        outside = ~inside
        if inside.sum() < 100 or outside.sum() < 50:
            continue
        # 纸张应比背景亮；如果外部大部分也像白纸，说明是扫描件/内框候选，跳过。
        outside_paperlike = float(paper_mask[outside].mean()) if outside.any() else 1.0
        if outside_paperlike > 0.80:
            continue
        inside_gray = gray[inside].mean()
        outside_gray = gray[outside].mean()
        contrast = float(inside_gray - outside_gray)
        if contrast < 10.0:
            continue
        score = ratio * max(contrast, 1.0)
        if best is None or score > best.area_ratio * max(best.background_contrast, 1.0):
            best = DocQuad(order_quad(cand / scale), ratio, contrast)
    return best


def warp_document(img: np.ndarray, quad: np.ndarray, max_side: int = 4096,
                  aspect: float | None = None
                  ) -> tuple[np.ndarray, np.ndarray, dict]:
    """四点透视校正。返回 (校正图, 源→校正单应矩阵, 尺寸信息)。

    aspect 指定校正后宽高比（默认保持四边形实测比例）。实时双签取景只拍
    回单下半部分时，用它把可见区域映射到“回单下半部分”的固定比例，
    使 camera_* 模板坐标与纸张位置/透视无关。
    """
    q = order_quad(quad)
    tl, tr, br, bl = q
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    out_w = int(round(max(width_top, width_bottom)))
    if aspect and aspect > 0:
        out_h = int(round(out_w / float(aspect)))
    else:
        out_h = int(round(max(height_left, height_right)))
    out_w = max(32, out_w)
    out_h = max(32, out_h)
    scale = min(1.0, max_side / float(max(out_w, out_h)))
    if scale < 1.0:
        out_w, out_h = max(32, int(out_w * scale)), max(32, int(out_h * scale))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    H = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    warped = cv2.warpPerspective(img, H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    inv = cv2.getPerspectiveTransform(dst, q.astype(np.float32))
    info = {"source_width": int(img.shape[1]), "source_height": int(img.shape[0]),
            "width": int(out_w), "height": int(out_h),
            "quad": [[float(x), float(y)] for x, y in q]}
    return warped, H, {**info, "_inv": inv}


def map_box_to_source(box, inv_h: np.ndarray, shape: tuple[int, int],
                      pad: float = 0.0) -> tuple[float, float, float, float]:
    """把校正图上的轴对齐框映射回原图（四角透视变换后取外接框）。"""
    if box is None:
        return box
    x1, y1, x2, y2 = [float(v) for v in box]
    pts = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pts, inv_h).reshape(-1, 2)
    h, w = shape
    return (max(0.0, float(mapped[:, 0].min())), max(0.0, float(mapped[:, 1].min())),
            min(float(w), float(mapped[:, 0].max())), min(float(h), float(mapped[:, 1].max())))


def map_result_to_source(result: AuditResult, inv_h: np.ndarray, shape: tuple[int, int]) -> None:
    """就地把 AuditResult 中的检测框、签名栏、二维码框映射回原图坐标。"""
    for det in result.stage1.detections:
        det.box = map_box_to_source(det.box, inv_h, shape)  # type: ignore[assignment]
    # best 通常是 detections 中的同一个对象；如果实现方换了引用，也一并处理
    if result.stage1.best is not None and not any(
            result.stage1.best is d for d in result.stage1.detections):
        result.stage1.best.box = map_box_to_source(result.stage1.best.box, inv_h, shape)
    if result.stage2.slot:
        result.stage2.slot = map_box_to_source(result.stage2.slot, inv_h, shape)
    if result.provenance.bbox:
        result.provenance.bbox = map_box_to_source(result.provenance.bbox, inv_h, shape)
    # 多方会签栏位与额外签名框也位于校正图坐标中，叠加层/前端需要映射回原图。
    for slot in result.multisign.slots:
        if slot.rect:
            slot.rect = map_box_to_source(slot.rect, inv_h, shape)
        if slot.box:
            slot.box = map_box_to_source(slot.box, inv_h, shape)
    for extra in result.multisign.extras:
        if extra.box:
            extra.box = map_box_to_source(extra.box, inv_h, shape)


def image_checks(img: np.ndarray) -> dict:
    """现场图像质量指标（给摄像头/拍照端作提示，不作为最终质量判决）。

    输出所有原始数值 + 轻量告警。阈值故意保守：合成回单和正常扫描件应全部通过。
    """
    h, w = img.shape[:2]
    scale = min(1.0, 512.0 / float(max(h, w)))
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 25, 15)
    ink_ratio = float((bw > 0).mean())
    bright_ratio = float((gray >= 250).mean())

    # 反光：非常亮且明显高于大尺度局部亮度（用大核平滑近似局部背景）
    illum = cv2.GaussianBlur(gray, (0, 0), max(8.0, min(gray.shape) * 0.06))
    high = (gray >= 247) & ((gray.astype(np.float32) - illum.astype(np.float32)) > 9.0)
    glare_ratio = float(high.mean())

    # 阴影：整体亮度明显低于中位背景的像素；文字本身面积很小，不应触发
    p50 = float(np.median(gray))
    shadow_ratio = float((gray < max(35.0, p50 * 0.55)).mean())

    # 光照不均：分块中位数的最亮/最暗比（避开纯黑背景的影响）
    gh, gw = gray.shape
    tiles = []
    for iy in range(3):
        for ix in range(3):
            tile = gray[iy * gh // 3:(iy + 1) * gh // 3, ix * gw // 3:(ix + 1) * gw // 3]
            if tile.size:
                tiles.append(float(np.median(tile)))
    uneven = (max(tiles) / max(1.0, min(tiles))) if tiles else 1.0
    blank = bool(ink_ratio < 0.0015 and lap_var < 120.0)

    warnings: list[str] = []
    if blank:
        warnings.append("blank")
    if glare_ratio > 0.16:
        warnings.append("glare")
    if shadow_ratio > 0.16 or uneven > 2.2:
        warnings.append("shadow")
    if lap_var < 55.0:
        warnings.append("blur")
    return {
        "lap_var": round(lap_var, 1),
        "ink_ratio": round(ink_ratio, 5),
        "bright_ratio": round(bright_ratio, 4),
        "glare_ratio": round(glare_ratio, 4),
        "shadow_ratio": round(shadow_ratio, 4),
        "unevenness": round(uneven, 3),
        "blank": blank,
        "warnings": warnings,
    }


def focus_score(img: np.ndarray, box=None) -> float:
    """签名 ROI（或整图）的拉普拉斯方差，用作拍照端对焦提示。"""
    if box is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2 - x1) * 0.1, (y2 - y1) * 0.1
        x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        x2, y2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
        if x2 > x1 + 2 and y2 > y1 + 2:
            img = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    scale = min(1.0, 512.0 / float(max(h, w)))
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
