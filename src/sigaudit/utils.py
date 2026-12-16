"""可视化与 IO 小工具。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .decision import VERDICT_TEXT, explain
from .schema import AuditResult

PALETTE = {
    "pass": (60, 180, 75),      # 绿
    "reject": (40, 40, 220),    # 红
    "manual": (0, 165, 255),    # 橙
}


def imread_unicode(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图像: {path}")
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    buf.tofile(str(path))


_FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
]
_FONTS: dict[int, object] = {}


def _get_font(size: int):
    """按字号缓存 CJK 字体；找不到则返回 None（回退 cv2 英文渲染）。"""
    if size in _FONTS:
        return _FONTS[size]
    font = None
    for path in _FONT_PATHS:
        if Path(path).exists():
            try:
                from PIL import ImageFont

                font = ImageFont.truetype(path, size)
                break
            except Exception:  # noqa: BLE001
                continue
    _FONTS[size] = font
    return font


def _put_text_cn(img: np.ndarray, text: str, org: tuple[int, int], color, scale=0.6, thickness=1):
    """单条中文文本（PIL 渲染；无字体时退化为 cv2 英文）。"""
    draw_texts(img, [(text, org, color, max(12, int(28 * scale)))])


def draw_texts(img: np.ndarray, items: list[tuple]) -> np.ndarray:
    """批量绘制文本：items = [(text, (x, y), (B,G,R), font_size), ...]

    一次性做 PIL 往返，避免逐条转换带来的开销。中文字体缺失时自动退回 cv2。
    """
    from PIL import Image, ImageDraw

    if not items:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, (x, y), color_bgr, size in items:
        font = _get_font(int(size))
        rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        if font is not None:
            draw.text((int(x), int(y)), str(text), font=font, fill=rgb)
        else:  # 无 CJK 字体：英文/ASCII 兜底
            safe = str(text).encode("ascii", "replace").decode("ascii")
            draw.text((int(x), int(y)), safe, fill=rgb)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def annotate(img: np.ndarray, result: AuditResult) -> np.ndarray:
    """在原图上画出检测框、签名栏 ROI 与审核结论（中文标注）。"""
    vis = img.copy()
    color = PALETTE.get(result.verdict, (200, 200, 200))
    texts: list[tuple] = []

    # 防伪二维码（阶段0）
    prov = result.provenance
    if prov is not None and prov.bbox:
        x1, y1, x2, y2 = [int(v) for v in prov.bbox]
        qc = PALETTE.get("pass" if prov.status == "valid" else "reject", (180, 180, 180))
        cv2.rectangle(vis, (x1, y1), (x2, y2), qc, 3)
        texts.append((f"防伪码 {prov.status}", (x1 + 4, max(2, y1 - 32)), qc, 24))

    # 多签栏位（阶段2.5）；单签时沿用原 stage2 槽位展示
    multi = result.multisign
    if multi.enabled:
        for s in multi.slots:
            if not s.rect:
                continue
            x1, y1, x2, y2 = [int(v) for v in s.rect]
            if not s.signed:
                sc = (0, 140, 255)
            elif s.position_ok is False:
                sc = PALETTE["reject"]
            elif s.quality_fail:
                sc = PALETTE["reject"]
            elif s.quality_uncertain:
                sc = PALETTE["manual"]
            else:
                sc = PALETTE["pass"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), sc, 3)
            tag = f"{s.role_label}:{'已签' if s.signed else '未签'}"
            if s.signed:
                tag += "(不匹配)" if s.position_ok is False else ""
                tag += f"({s.quality.clarity}/{s.quality.completeness})"
            texts.append((tag, (x1 + 6, max(2, y1 - 34)), sc, 26))
    # 签名栏（阶段2）
    slot = result.stage2.slot
    if slot and not multi.enabled:
        x1, y1, x2, y2 = [int(v) for v in slot]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 170, 0), 3)
        if result.stage2.method == "layout":
            tag = "签名栏(版面分析)"
        elif result.stage2.template:
            tag = f"签名栏(模板:{result.stage2.template})"
        else:
            tag = "签名栏(模板)"
        texts.append((tag, (x1 + 6, max(2, y1 - 34)), (255, 170, 0), 26))

    # 检测框（阶段1）
    for i, det in enumerate(result.stage1.detections):
        x1, y1, x2, y2 = [int(v) for v in det.box]
        c = color if i == 0 else (150, 150, 150)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 4 if i == 0 else 2)
        texts.append((f"签名 {det.score:.2f}", (x1 + 4, max(2, y1 - 30)), c, 24))

    # 结论条画在底部：顶部通常是单据抬头/单号，不能被遮挡
    bar_h = max(104, int(vis.shape[1] * 0.070))
    bar_top = vis.shape[0] - bar_h
    bar = vis.copy()
    cv2.rectangle(bar, (0, bar_top), (vis.shape[1], vis.shape[0]), (28, 30, 34), -1)
    vis = cv2.addWeighted(bar, 0.62, vis, 0.38, 0)

    s3 = result.stage3
    verdict_cn = VERDICT_TEXT.get(result.verdict, result.verdict)
    f1 = max(26, int(bar_h * 0.30))
    f2 = max(17, int(bar_h * 0.20))
    texts.append((verdict_cn, (14, bar_top + int(bar_h * 0.04)), color, f1))
    texts.append((f"检测 {result.stage1.top_score:.2f}", (14, bar_top + int(bar_h * 0.52)), (228, 228, 228), f2))
    if multi.enabled:
        mm = " | ".join(
            f"{s.role_label} {'已签' if s.signed else '未签'}"
            for s in multi.slots
        )
        texts.append((
            f"{mm} | {result.total_ms:.0f}ms",
            (150, bar_top + int(bar_h * 0.52)), (228, 228, 228), f2,
        ))
    else:
        texts.append((
            f"位置 {result.stage2.status} | 清晰度 {s3.clarity} | 完整性 {s3.completeness} | "
            f"{result.total_ms:.0f}ms", (150, bar_top + int(bar_h * 0.52)), (228, 228, 228), f2))
    if result.reasons:
        from .decision import REASON_TEXT

        rs = "原因：" + "、".join(REASON_TEXT.get(r, r) for r in result.reasons)
        texts.append((rs, (14, bar_top + int(bar_h * 0.75)), (252, 200, 200), f2))
    return draw_texts(vis, texts)


def write_csv(rows: Iterable[dict], path: str | Path) -> Path:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def summarize(results: Sequence[AuditResult]) -> dict:
    n = len(results)
    if n == 0:
        return {"total": 0}
    counts: dict[str, int] = {}
    categories: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
        if r.category:
            categories[r.category] = categories.get(r.category, 0) + 1
        for reason in r.reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    times = sorted(r.total_ms for r in results)
    return {
        "total": n,
        "pass": counts.get("pass", 0),
        "reject": counts.get("reject", 0),
        "manual": counts.get("manual", 0),
        "categories": categories,
        "reasons": reason_counts,
        "avg_ms": round(sum(times) / n, 1),
        "p95_ms": round(times[int(0.95 * (n - 1))], 1),
        "verdict_cn": {VERDICT_TEXT.get(k, k): v for k, v in counts.items()},
    }


__all__ = ["annotate", "explain", "imread_unicode", "imwrite_unicode", "summarize", "write_csv"]
