"""合成"物流回单"图像生成器 —— 补齐检测与质量分级所需的成对标签。

为什么需要它
------------
开源签名数据集（Ultralytics/Signature、LibreYOLO/signatures-xc8up）只有检测框，
没有"清晰度/完整性/位置"三类质量标签，也无法控制"签名栏位置"这一版面变量。
本生成器按业务版面渲染回单，同时输出：

    images/xxxx.jpg     合成回单（含表格线、红章、纸张纹理、轻微倾斜、JPEG 压缩）
    labels/xxxx.txt     YOLO 检测标签（仅签名，class 0）
    meta.jsonl          质量标签：clarity(clear|blur) / completeness(complete|broken)
                        / position(in_slot|out_slot) / 签名栏归一化坐标 / 模板名

难度旋钮刻意贴近真实痛点：红章与签名重叠、字迹细笔画、模糊、笔画断裂、签名出界。

用法:
    python tools/gen_synthetic_receipts.py --n 800 --out data/synthetic
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
]

COMPANIES = [
    "伟星集团物流有限公司", "华东供应链管理有限公司", "顺达货运代理有限公司",
    "中远物流配送中心", "恒通仓储物流有限公司", "捷运国际货运有限公司",
]
CITIES = ["杭州市", "宁波市", "苏州市", "上海市", "南京市", "合肥市", "温州市"]
SURNAMES = list("张王李赵刘陈杨黄周吴徐孙马朱胡郭何高林罗")
GIVEN = ["伟", "芳", "娜", "敏", "静", "磊", "强", "洋", "勇", "军", "杰", "涛", "明", "超", "霞", "平"]


# ----------------------------------------------------------------- 基础绘制
def _load_font_uncached(size: int) -> ImageFont.FreeTypeFont | None:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:  # noqa: BLE001
                continue
    return None


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | None] = {}


def load_font(size: int) -> ImageFont.FreeTypeFont | None:
    """按字号缓存字体对象（ImageFont.truetype 是生成器里最贵的调用之一）。"""
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = _load_font_uncached(size)
    return _FONT_CACHE[size]


def smooth_curve(rng: random.Random, n_ctrl: int = 4, n_pts: int = 40) -> np.ndarray:
    """生成一条平滑曲线（Catmull-Rom 插值），模拟连笔运笔轨迹。"""
    pts = np.array([[rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)] for _ in range(n_ctrl)], dtype=np.float64)
    if len(pts) < 2:
        return pts
    # 端点复制一次，保证曲线经过首尾
    p = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(len(p) - 3):
        p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
        for t in np.linspace(0, 1, max(2, n_pts // (len(p) - 3)), endpoint=False):
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            out.append(pt)
    out.append(p[-2])
    return np.array(out, dtype=np.float64)


@dataclass
class SignatureSpec:
    """一次签名的生成参数。"""

    style: str = "clear"        # clear | blur | broken | sparse
    strokes: int = 4
    slant: float = 0.3
    ink: tuple[int, int, int] = (110, 45, 30)  # BGR：深蓝黑
    width: float = 2.4
    seed: int = 0


def _harmonic_curve(rng: random.Random, n: int) -> np.ndarray:
    """低频谐波叠加：产生自然的手写上下起伏，而不是随机折线。"""
    t = np.linspace(0.0, 1.0, n)
    y = np.zeros(n, dtype=np.float64)
    for _ in range(rng.randint(2, 3)):
        freq = rng.uniform(1.0, 3.6)
        amp = rng.uniform(0.25, 1.0)
        phase = rng.uniform(0, 2 * math.pi)
        y += amp * np.sin(2 * math.pi * freq * t + phase)
    y /= np.abs(y).max() + 1e-6
    return y


def _cursive_stroke(
    rng: random.Random, w: int, h: int, x_from: float, x_to: float, baseline: float,
    amp_ratio: float = 0.55, add_loop: bool = True, add_tail: bool = True,
) -> list[np.ndarray]:
    """生成一条"从左写到右"的连笔笔画（可带环路与收笔）。"""
    n = rng.randint(60, 130)
    t = np.linspace(0.0, 1.0, n)
    xs = x_from + (x_to - x_from) * (t + 0.02 * np.sin(rng.uniform(1, 4) * np.pi * t))
    amp = h * amp_ratio
    ys = baseline + amp * _harmonic_curve(rng, n) * 0.80

    parts = [np.stack([xs, ys], axis=1)]

    # 环路：真实签名里常出现的回环
    if add_loop and rng.random() < 0.55:
        cx = rng.uniform(x_from + (x_to - x_from) * 0.25, x_to - (x_to - x_from) * 0.25)
        cy = baseline + rng.uniform(-0.25, 0.25) * amp
        rx = rng.uniform(0.012, 0.03) * w
        ry = rng.uniform(0.10, 0.22) * h
        ang = np.linspace(0, 2 * np.pi * rng.choice([1, 1.5, -1]), 26)
        loop = np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=1)
        # 按 x 插入到合适位置
        idx = int(np.clip(np.searchsorted(xs, cx), 1, n - 1))
        parts = [np.vstack([parts[0][:idx], loop, parts[0][idx:]])]

    # 收笔：签名末尾常见的长尾
    if add_tail and rng.random() < 0.45:
        ty = baseline + amp * rng.uniform(0.3, 0.75)
        tail = np.stack([
            np.linspace(xs[-1], min(w - 2, xs[-1] + (x_to - x_from) * rng.uniform(0.10, 0.30)), 22),
            np.linspace(ys[-1], ty, 22),
        ], axis=1)
        parts.append(tail)

    return parts


def render_signature(
    size: tuple[int, int],
    spec: SignatureSpec,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray | None]:
    """在独立图层上绘制签名（左到右的连笔 + 多笔 + 断笔 + 模糊）。

    返回 (alpha 图层, 笔画掩码)；笔画掩码用于计算真实包围盒，避免标签框过大。
    """
    w, h = size
    ss = 4  # 超采样抗锯齿
    big = np.zeros((h * ss, w * ss), dtype=np.uint8)
    mask_big = np.zeros_like(big)

    baseline = h * 0.60
    x_from, x_to = w * 0.04, w * 0.96
    n_strokes = spec.strokes

    def to_px(pts: np.ndarray) -> np.ndarray:
        return np.round(pts * ss).astype(np.int32)

    for s in range(n_strokes):
        # 多笔时把横向区间切片，笔画之间有重叠
        span = (x_to - x_from) / max(1, n_strokes - 0.4)
        sx = x_from + span * s * rng.uniform(0.75, 1.0)
        ex = min(x_to, sx + span * rng.uniform(1.0, 1.6))
        if ex <= sx + 4:
            continue
        parts = _cursive_stroke(
            rng, w, h, sx, ex,
            baseline + rng.uniform(-0.12, 0.12) * h,
            amp_ratio=rng.uniform(0.48, 0.72),
            add_loop=(s < n_strokes - 1),
            add_tail=(s == n_strokes - 1),
        )

        thickness = max(1, int(round(spec.width * ss * rng.uniform(0.85, 1.2))))
        if spec.style == "sparse":
            thickness = max(1, int(thickness * 0.55))

        for pi, pts in enumerate(parts):
            if spec.style == "broken":
                # 断笔：把这条笔画随机切成若干段并丢掉一部分
                n_seg = rng.randint(2, 4)
                bounds = np.linspace(0, len(pts), n_seg + 1).astype(int)
                for k in range(n_seg):
                    if rng.random() < 0.45:
                        continue
                    seg = pts[bounds[k]: bounds[k + 1]]
                    if len(seg) >= 2:
                        cv2.polylines(big, [to_px(seg)], False, 255, thickness, lineType=cv2.LINE_AA)
                        cv2.polylines(mask_big, [to_px(seg)], False, 255, thickness, lineType=cv2.LINE_AA)
            else:
                cv2.polylines(big, [to_px(pts)], False, 255, thickness, lineType=cv2.LINE_AA)
                cv2.polylines(mask_big, [to_px(pts)], False, 255, thickness, lineType=cv2.LINE_AA)

    layer = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask_big, (w, h), interpolation=cv2.INTER_AREA)

    if spec.style == "blur":
        k = rng.choice([5, 7, 9, 11])
        if rng.random() < 0.5:
            layer = cv2.GaussianBlur(layer, (k, k), 0)
        else:
            kernel = np.zeros((k, k), dtype=np.float32)
            ang = rng.uniform(0, math.pi)
            cv2.line(
                kernel,
                (int(k / 2 - (k / 2 - 1) * math.cos(ang)), int(k / 2 - (k / 2 - 1) * math.sin(ang))),
                (int(k / 2 + (k / 2 - 1) * math.cos(ang)), int(k / 2 + (k / 2 - 1) * math.sin(ang))),
                1.0, 1,
            )
            kernel /= kernel.sum()
            layer = cv2.filter2D(layer, -1, kernel)
        layer = (layer.astype(np.float32) * rng.uniform(0.7, 0.95)).clip(0, 255).astype(np.uint8)

    return layer, mask


def paste_signature(
    canvas: np.ndarray,
    box: tuple[int, int, int, int],
    spec: SignatureSpec,
    rng: random.Random,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """把签名贴到指定区域，返回 (新画布, 实际笔画包围盒)。"""
    x1, y1, x2, y2 = box
    w, h = max(8, x2 - x1), max(8, y2 - y1)
    alpha, mask = render_signature((w, h), spec, rng)

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    a = (alpha.astype(np.float32) / 255.0)[..., None] * rng.uniform(0.75, 1.0)
    ink = np.array(spec.ink, dtype=np.float32)
    # 墨迹与纸张按 alpha 混合
    blended = roi * (1 - a) + ink * a
    canvas[y1:y2, x1:x2] = blended.clip(0, 255).astype(np.uint8)

    ys, xs = np.where(mask > 16)
    if len(xs) == 0:
        return canvas, (x1, y1, x2, y2)
    bx1, bx2 = x1 + int(xs.min()), x1 + int(xs.max())
    by1, by2 = y1 + int(ys.min()), y1 + int(ys.max())
    return canvas, (bx1, by1, bx2, by2)


# ------------------------------------------------------------------ 版面渲染
@dataclass
class Layout:
    """一个回单模板的版面参数（归一化）。

    签名栏的归一化坐标会被写入模板库，供阶段2 位置校验直接使用。
    """

    name: str
    canvas: tuple[int, int]
    slot: tuple[float, float, float, float]        # 客户签名栏
    driver_slot: tuple[float, float, float, float]  # 司机签名栏
    table_rows: tuple[int, int] = (5, 8)
    table_cols: int = 4
    elements: dict = field(default_factory=dict)


LAYOUTS = [
    Layout("standard_bottom", (1240, 1754), (0.545, 0.760, 0.945, 0.845), (0.075, 0.760, 0.335, 0.845)),
    Layout("wide_table", (1654, 2339), (0.500, 0.800, 0.955, 0.880), (0.060, 0.800, 0.320, 0.880)),
    Layout("compact", (993, 1403), (0.530, 0.700, 0.950, 0.800), (0.070, 0.700, 0.330, 0.800)),
]


def draw_document(layout: Layout, rng: random.Random) -> tuple[np.ndarray, dict]:
    """绘制回单底版（表格、文字、红章），返回图像与元素坐标。"""
    W, H = layout.canvas
    paper = int(rng.uniform(246, 253))
    img = np.full((H, W, 3), paper, dtype=np.uint8)
    # 纸张纹理
    noise = rng.uniform(0.985, 1.005)
    img = (img.astype(np.float32) * noise).clip(0, 255).astype(np.uint8)

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    m = int(min(W, H) * 0.055)           # 页边距
    line_c = (60, 60, 65)
    lw = max(1, int(min(W, H) * 0.0018))

    f_title = load_font(int(H * 0.032))
    f_head = load_font(int(H * 0.019))
    f_body = load_font(int(H * 0.016))
    f_small = load_font(int(H * 0.0125))

    company = rng.choice(COMPANIES)
    title = rng.choice(["货物运输回单", "物流签收回单", "货物签收单"])
    if f_title:
        tw = draw.textlength(title, font=f_title)
        draw.text(((W - tw) / 2, m * 0.55), title, font=f_title, fill=(25, 25, 30))
    if f_head:
        draw.text((m, m * 1.55), company, font=f_head, fill=(35, 35, 40))

    # 单号 / 日期
    order_no = f"YD{rng.randint(202401, 202499)}{rng.randint(10000, 99999)}"
    date = f"20{rng.randint(23, 25)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    info_y = m * 1.55
    if f_body:
        draw.text((W * 0.66, info_y), f"单号：{order_no}", font=f_body, fill=line_c)
        draw.text((W * 0.66, info_y + H * 0.0215), f"日期：{date}", font=f_small, fill=line_c)

    # 表格
    tx1, tx2 = m, W - m
    ty1 = int(m * 2.35)
    ty2 = int(H - m * 1.15)
    n_rows = rng.randint(*layout.table_rows)
    rows = n_rows
    row_h = (ty2 - ty1) / rows
    col_x = [tx1 + (tx2 - tx1) * c / layout.table_cols for c in range(layout.table_cols + 1)]

    draw.rectangle([tx1, ty1, tx2, ty2], outline=line_c, width=lw)
    for r in range(1, rows):
        y = int(ty1 + row_h * r)
        draw.line([tx1, y, tx2, y], fill=line_c, width=lw)
    for cx in col_x[1:-1]:
        draw.line([int(cx), ty1, int(cx), ty2], fill=line_c, width=lw)

    labels = ["货物名称", "件数", "重量(kg)", "签收情况"]
    if f_small:
        for c in range(layout.table_cols):
            draw.text((col_x[c] + 6, ty1 + 5), labels[c % len(labels)], font=f_small, fill=(70, 70, 75))
        goods = ["纸箱", "托盘", "编织袋", "木箱", "卷材"]
        for r in range(1, rows):
            if rng.random() < 0.7:
                draw.text((col_x[0] + 6, ty1 + row_h * r + 5), rng.choice(goods), font=f_small, fill=(60, 60, 65))
                draw.text((col_x[1] + 8, ty1 + row_h * r + 5), str(rng.randint(1, 40)), font=f_small, fill=(60, 60, 65))

    # 签名栏文字（真实图像里签名栏本身也是表格的一部分）
    slot_px = _norm_to_px(layout.slot, W, H)
    drv_px = _norm_to_px(layout.driver_slot, W, H)
    for (sx1, sy1, sx2, sy2), text in ((slot_px, "客户签收"), (drv_px, "司机签字")):
        draw.rectangle([sx1, sy1, sx2, sy2], outline=line_c, width=lw)
        if f_small:
            draw.text((sx1 + 5, sy1 + 3), text, font=f_small, fill=(70, 70, 75))

    # 备注行
    if f_small:
        draw.text((m, ty2 + int(H * 0.008)), "备注：货物外包装完好，数量核对无误。", font=f_small, fill=(80, 80, 85))

    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # 红色公章（与签名区域可能重叠 —— 这是真实场景的主要干扰源）
    stamp_center = (
        int(rng.uniform(W * 0.45, W * 0.9)),
        int(rng.uniform(H * 0.62, H * 0.9)),
    )
    radius = int(min(W, H) * rng.uniform(0.075, 0.11))
    img = draw_stamp(img, stamp_center, radius, rng, company)

    elements = {
        "order_no": order_no,
        "date": date,
        "company": company,
        "slot_px": slot_px,
        "driver_slot_px": drv_px,
        "stamp_center": stamp_center,
        "stamp_radius": radius,
    }
    return img, elements


def _norm_to_px(rect, W, H) -> tuple[int, int, int, int]:
    return (int(rect[0] * W), int(rect[1] * H), int(rect[2] * W), int(rect[3] * H))


_STAMP_CACHE: dict[tuple[str, int], np.ndarray] = {}
STAMP_BASE_R = 220  # 公章模板的基准半径；实际使用时缩放


def _build_stamp_rgba(text: str, radius: int) -> np.ndarray:
    """渲染一枚公章模板（RGBA，BGR 通道序），按 (文字, 半径) 缓存。"""
    key = (text, radius)
    if key in _STAMP_CACHE:
        return _STAMP_CACHE[key]

    red = (46, 46, 200)  # cv2 的 BGR 顺序 -> 红色
    size = radius * 2 + 4
    layer = np.zeros((size, size, 3), dtype=np.uint8)
    c = (radius + 2, radius + 2)
    cv2.circle(layer, c, radius, red, max(2, radius // 12), lineType=cv2.LINE_AA)
    cv2.circle(layer, c, int(radius * 0.78), red, max(1, radius // 30), lineType=cv2.LINE_AA)

    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = radius * (0.34 if i % 2 == 0 else 0.14)
        pts.append([c[0] + r * math.cos(ang), c[1] + r * math.sin(ang)])
    cv2.fillPoly(layer, [np.array(pts, dtype=np.int32)], red, lineType=cv2.LINE_AA)

    # 环绕文字：逐字旋转后合成到一张 RGBA 图上（一次性完成并缓存）
    font = load_font(max(10, int(radius * 0.20)))
    if font:
        tmp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        n = len(text)
        for i, ch in enumerate(text):
            ang = -math.pi / 2 + (i - (n - 1) / 2) * (math.pi * 1.5 / max(1, n))
            ch_img = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
            ImageDraw.Draw(ch_img).text((40, 40), ch, font=font, fill=(200, 46, 46, 255), anchor="mm")
            ch_img = ch_img.rotate(-math.degrees(ang) - 90, resample=Image.BICUBIC, expand=False)
            px = int(c[0] + (radius * 0.89) * math.cos(ang) - 40)
            py = int(c[1] + (radius * 0.89) * math.sin(ang) - 40)
            tmp.alpha_composite(ch_img, (px, py))
        arr = np.array(tmp)
        a = arr[:, :, 3].astype(np.float32) / 255.0
        rgb_bgr = arr[:, :, :3][:, :, ::-1].astype(np.float32)
        for ch in range(3):
            layer[:, :, ch] = np.maximum(layer[:, :, ch], (rgb_bgr[:, :, ch] * a).astype(np.uint8))

    alpha = (layer.max(axis=2) > 0).astype(np.uint8) * 255
    rgba = np.dstack([layer, alpha])
    _STAMP_CACHE[key] = rgba
    return rgba


def draw_stamp(img: np.ndarray, center: tuple[int, int], radius: int, rng: random.Random,
               company: str) -> np.ndarray:
    """绘制红色圆形公章：缓存模板 + 缩放 + 半透明混合。"""
    text = (company[:10] or "合同专用章")
    radius_q = int(round(radius / 10.0) * 10)  # 半径量化，提升缓存命中率
    radius_q = max(40, radius_q)
    rgba = _build_stamp_rgba(text, STAMP_BASE_R)
    scale = radius_q / float(STAMP_BASE_R)
    new_size = max(8, int(round(rgba.shape[0] * scale)))
    scaled = cv2.resize(rgba, (new_size, new_size), interpolation=cv2.INTER_AREA)

    h, w = img.shape[:2]
    x1 = center[0] - new_size // 2
    y1 = center[1] - new_size // 2
    x2, y2 = x1 + new_size, y1 + new_size
    sx1, sy1 = max(0, -x1), max(0, -y1)
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(w, x2), min(h, y2)
    if dx2 <= dx1 or dy2 <= dy1:
        return img
    sub = scaled[sy1: sy1 + (dy2 - dy1), sx1: sx1 + (dx2 - dx1)]

    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0 * rng.uniform(0.45, 0.7)
    rgb = sub[:, :, :3].astype(np.float32)
    region = img[dy1:dy2, dx1:dx2].astype(np.float32)
    img[dy1:dy2, dx1:dx2] = (region * (1 - alpha) + rgb * alpha).clip(0, 255).astype(np.uint8)
    return img


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """模拟手机拍摄：轻微旋转、光照不均、透视、JPEG 压缩。"""
    h, w = img.shape[:2]
    if rng.random() < 0.7:
        ang = rng.uniform(-1.2, 1.2)
        Mrot = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, Mrot, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.35:
        d = rng.uniform(0.0, 0.012)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[w * d, h * d * 0.5], [w * (1 - d * 0.3), 0],
                          [w * (1 - d), h * (1 - d * 0.4)], [0, h * (1 - d)]])
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # 光照渐变
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 + rng.uniform(-0.10, 0.10) * (yy / h) + rng.uniform(-0.08, 0.08) * (xx / w)
    img = (img.astype(np.float32) * grad[..., None]).clip(0, 255).astype(np.uint8)

    q = rng.randint(62, 92)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


# --------------------------------------------------------------------- 生成
def make_one(idx: int, rng: random.Random, blur_prob: float, broken_prob: float,
             out_prob: float, unsigned_prob: float) -> tuple[np.ndarray, list, dict]:
    layout = rng.choice(LAYOUTS)
    img, elements = draw_document(layout, rng)
    W, H = layout.canvas
    meta = {
        "id": idx,
        "template": layout.name,
        "width": W,
        "height": H,
        "slot_norm": layout.slot,
        "company": elements["company"],
        "order_no": elements["order_no"],
        "has_signature": True,
        "clarity": "clear",
        "completeness": "complete",
        "position": "in_slot",
        "n_boxes": 0,
    }
    labels: list[tuple[float, float, float, float]] = []

    if rng.random() >= unsigned_prob:
        sx1, sy1, sx2, sy2 = elements["slot_px"]
        u = rng.random()
        if u < out_prob:
            # 位置异常：签名画到签名栏之外（常见于签错栏、签到表头或页边）
            mode = rng.choice(["below", "left", "above"])
            bw, bh = sx2 - sx1, sy2 - sy1
            if mode == "below":
                box = (sx1 + int(rng.uniform(0, 0.2 * W)), sy2 + int(0.012 * H),
                       min(W - 8, sx1 + bw), min(H - 8, sy2 + int(0.012 * H) + bh))
            elif mode == "left":
                box = (max(8, sx1 - int(bw * 1.05)), sy1, max(9, sx1 - int(bw * 0.05)), sy2)
            else:
                box = (sx1, max(8, sy1 - int(bh * 1.25)), sx2, max(9, sy1 - int(bh * 0.25)))
            meta["position"] = "out_slot"
        else:
            box = (sx1 + int((sx2 - sx1) * rng.uniform(0.02, 0.14)),
                   sy1 + int((sy2 - sy1) * rng.uniform(0.12, 0.24)),
                   sx2 - int((sx2 - sx1) * rng.uniform(0.02, 0.12)),
                   sy2 - int((sy2 - sy1) * rng.uniform(0.04, 0.16)))

        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(2, x1), max(2, y1)
        x2, y2 = min(W - 2, max(x1 + 40, x2)), min(H - 2, max(y1 + 26, y2))

        u2 = rng.random()
        if u2 < broken_prob:
            style = "broken"
            meta["completeness"] = "broken"
        elif u2 < broken_prob + blur_prob:
            style = "blur"
            meta["clarity"] = "blur"
        elif u2 < broken_prob + blur_prob + 0.10:
            style = "sparse"
            meta["completeness"] = rng.choice(["complete", "broken"])
        else:
            style = "clear"

        spec = SignatureSpec(
            style=style,
            strokes=rng.randint(2, 6),
            slant=rng.uniform(0.1, 0.6),
            ink=(rng.randint(90, 150), rng.randint(25, 60), rng.randint(20, 55)),
            width=max(1.8, min(W, H) * rng.uniform(0.0019, 0.0031)),
        )
        img, bbox = paste_signature(img, (x1, y1, x2, y2), spec, rng)
        bx1, by1, bx2, by2 = bbox
        # YOLO 归一化坐标（略外扩 2 像素，避免过紧）
        pad = 2
        bx1, by1 = max(0, bx1 - pad), max(0, by1 - pad)
        bx2, by2 = min(W, bx2 + pad), min(H, by2 + pad)
        cx, cy = (bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H
        bw_, bh_ = (bx2 - bx1) / W, (by2 - by1) / H
        labels.append((cx, cy, bw_, bh_))
        meta["box_px"] = [bx1, by1, bx2, by2]
        meta["signature_style"] = style
    else:
        meta["has_signature"] = False
        meta["clarity"] = "skipped"
        meta["completeness"] = "skipped"
        meta["position"] = "skipped"

    img = degrade(img, rng)
    meta["n_boxes"] = len(labels)
    return img, labels, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--blur-prob", type=float, default=0.16)
    ap.add_argument("--broken-prob", type=float, default=0.16)
    ap.add_argument("--out-slot-prob", type=float, default=0.10)
    ap.add_argument("--unsigned-prob", type=float, default=0.18)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    metas = []
    for i in range(args.n):
        img, labels, meta = make_one(
            i, rng, args.blur_prob, args.broken_prob, args.out_slot_prob, args.unsigned_prob
        )
        name = f"syn_{i:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        with open(out / "labels" / f"{name}.txt", "w", encoding="utf-8") as f:
            for cx, cy, bw, bh in labels:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        meta["file"] = f"{name}.jpg"
        metas.append(meta)

    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    # 统计
    from collections import Counter

    print(f"生成 {len(metas)} 张 -> {out}")
    print("  有无签名:", Counter(m["has_signature"] for m in metas))
    print("  清晰度  :", Counter(m["clarity"] for m in metas))
    print("  完整性  :", Counter(m["completeness"] for m in metas))
    print("  位置    :", Counter(m["position"] for m in metas))
    print("  模板    :", Counter(m["template"] for m in metas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
