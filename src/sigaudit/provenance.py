"""防伪来源校验：带签名的二维码（QR + HMAC-SHA256）。

为什么不是"普通可见水印"
------------------------
生成模型可以画出任何可见的水印图案，修图也能去掉水印；所以"看得见的水印"
挡不住 AI 伪造。真正仿不了的是**密钥**：

    发行端（有密钥）          审核端（有同一密钥 / 或公钥）
    回单画面 + 订单号  ──HMAC──>  防伪码（二维码）  ──校验──>  来源可信

* 密钥由发行方保管。AI 生成图片时拿不到密钥，算不出合法签名，也编不出
  一个能通过校验的防伪码；即便它画出"像二维码"的图案，验签也会失败。
* 审核端**不依赖水印是否"看得像"**，而是解出令牌、验签、查登记表（订单存在）。
* 防伪码必须放在能经受"打印→拍摄"的位置，所以载体选二维码（可见、鲁棒），
  而不是 LSB/DCT 这类一拍照就丢的隐写水印。

局限（必须说清楚）
------------------
* 只能证明"这张回单从未被系统签发过"；如果伪造者直接把一张真回单的二维码
  复制到伪造画面上，验签仍会通过 —— 需要再用"订单登记 + 重复使用检测 +
  内容绑定（订单号/金额/签名区域）"来防复制，属于下一步。
* 它回答的是"来源是否可信"，不是"这张图是不是 AI 生成的"。AI 生成的图天然
  没有合法防伪码，因此会被判为"来源不明"；但任何非系统签发的图（扫描件、
  翻拍照）同样没有，也会被拒——这是策略选择，不是 AI 检测器。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:  # 可选依赖：更稳的二维码检测（低分辨率 / 畸变场景）
    import zxingcpp  # type: ignore
except Exception:  # noqa: BLE001
    zxingcpp = None

TOKEN_PREFIX = "SR1"
KEY_BYTES = 32
SIG_BYTES = 12
QR_MIN_SIDE = 120


# --------------------------------------------------------------------- 密钥
def load_or_create_key(path: str | Path) -> bytes:
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        return bytes.fromhex(p.read_text().strip())
    key = os.urandom(KEY_BYTES)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(key.hex(), encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return key


# --------------------------------------------------------------------- 令牌
def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(order_id: str, key: bytes, *, issued_at: float | None = None,
               nonce: str | None = None) -> str:
    """生成防伪令牌：SR1.<payload>.<hmac>。payload 含订单号、签发时间、随机数。"""
    payload = {
        "id": str(order_id),
        "t": int(time.time() if issued_at is None else issued_at),
        "n": nonce or _b64e(os.urandom(6)),
    }
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    sig = hmac.new(key, body, hashlib.sha256).digest()[:SIG_BYTES]
    return f"{TOKEN_PREFIX}.{_b64e(body)}.{_b64e(sig)}"


def verify_token(token: str, key: bytes, *, max_age_days: float | None = None
                 ) -> tuple[bool, dict[str, Any] | None, str]:
    parts = (token or "").split(".")
    if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
        return False, None, "令牌格式无效"
    try:
        body = _b64d(parts[1])
        sig = _b64d(parts[2])
    except Exception:  # noqa: BLE001
        return False, None, "令牌解码失败"
    expect = hmac.new(key, body, hashlib.sha256).digest()[:SIG_BYTES]
    if not hmac.compare_digest(sig, expect):
        return False, None, "签名校验失败"
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return False, None, "载荷解析失败"
    if max_age_days and (time.time() - float(payload.get("t", 0))) > max_age_days * 86400:
        return False, payload, "令牌已过期"
    return True, payload, ""


# ------------------------------------------------------------------ 二维码
def render_qr(token: str, target_side: int = QR_MIN_SIDE) -> np.ndarray:
    """生成二维码（带静区、最近邻放大，保证可读）。"""
    enc = cv2.QRCodeEncoder_create()
    qr = enc.encode(token)
    qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    side = max(QR_MIN_SIDE, int(target_side))
    return cv2.resize(qr, (side, side), interpolation=cv2.INTER_NEAREST)


def stamp_qr(img: np.ndarray, token: str, *, ratio: float = 0.12,
             corner: str = "bottom-left", label: str = "防伪码") -> tuple[np.ndarray, tuple]:
    """把防伪码贴到回单空白处（白底 + 细边框，避免压在表格线上不可读）。"""
    h, w = img.shape[:2]
    side = max(QR_MIN_SIDE, int(min(h, w) * ratio))
    qr = render_qr(token, side)
    pad = max(8, side // 12)
    box_w, box_h = side + pad * 2, side + pad * 2 + 22  # 下方留一行文字
    if corner.startswith("bottom"):
        x = int(min(h, w) * 0.025) if "left" in corner else w - box_w - int(min(h, w) * 0.025)
        y = h - box_h - int(min(h, w) * 0.020)
    else:
        x = int(min(h, w) * 0.025) if "left" in corner else w - box_w - int(min(h, w) * 0.025)
        y = int(min(h, w) * 0.020)
    x, y = max(0, min(x, w - box_w)), max(0, min(y, h - box_h))
    out = img.copy()
    cv2.rectangle(out, (x, y), (x + box_w, y + box_h), (255, 255, 255), -1)
    cv2.rectangle(out, (x, y), (x + box_w, y + box_h), (205, 205, 205), 1)
    out[y + pad: y + pad + side, x + pad: x + pad + side] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    # 用 PIL 写中文标签（无字体时退化为英文）
    try:
        from PIL import Image, ImageDraw, ImageFont

        pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        font = None
        for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
            if Path(fp).exists():
                font = ImageFont.truetype(fp, max(13, side // 9))
                break
        if font is not None:
            ImageDraw.Draw(pil).text((x + pad, y + pad + side + 2), label, font=font, fill=(90, 90, 90))
        out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001
        pass
    return out, (x, y, x + box_w, y + box_h)


_WECHAT = None
_OPENCV_DET = None


def _wechat_detector():
    """微信开源 QR 检测器（opencv-contrib 自带，速度快，带超分）。不可用时返回 None。"""
    global _WECHAT
    if _WECHAT is None:
        try:
            _WECHAT = cv2.wechat_qrcode_WeChatQRCode()
        except Exception:  # noqa: BLE001
            _WECHAT = False
    return _WECHAT or None


def _opencv_detector():
    global _OPENCV_DET
    if _OPENCV_DET is None:
        _OPENCV_DET = cv2.QRCodeDetector()
    return _OPENCV_DET


def detect_tokens(img: np.ndarray) -> tuple[list[str], list[tuple]]:
    """检测并解码二维码（打印 / 拍摄 / 摄像头画面都适用）。

    顺序：
      1. 画面高度足够时，先扫底部左右角的 2x 裁剪（zxing-cpp + OpenCV，便宜且
         能解 2K/竖屏画面里偏小的二维码）；
      2. 微信 QR 半分辨率（带超分；4K 画面里的二维码主要靠它）；
      3. zxing-cpp 整图；
      4. OpenCV 整图（单码/多码）；
      5. 小图整图 2x。

    实测微信 QR 在"无码"的角部裁剪上要 0.3~1.2s，而过早放大搜索会把无码帧拖慢；
    因此角部只保留便宜的 zxing/OpenCV。画面高度 <1300px 的 720p/1080p 横屏整张 A4，
    二维码物理像素不够，直接建议改用“签名栏特写”。
    """
    tokens: list[str] = []
    boxes: list[tuple] = []
    h, w = img.shape[:2]
    wq = _wechat_detector()
    det = _opencv_detector()

    def _rotate_box(p, ox: float = 0.0, oy: float = 0.0, scale: float = 1.0):
        p = np.array(p).reshape(-1, 2)
        return (p[:, 0].min() / scale + ox, p[:, 1].min() / scale + oy,
                p[:, 0].max() / scale + ox, p[:, 1].max() / scale + oy)

    def _try_zxing(im: np.ndarray, ox: float = 0.0, oy: float = 0.0,
                   scale: float = 1.0) -> bool:
        if zxingcpp is None:
            return False
        try:
            results = zxingcpp.read_barcodes(im)
        except Exception:  # noqa: BLE001
            return False
        got = False
        for r in results or []:
            text = getattr(r, "text", "") or ""
            pos = getattr(r, "position", None)
            if not text or pos is None:
                continue
            xs, ys = [], []
            for name in ("top_left", "top_right", "bottom_right", "bottom_left"):
                pt = getattr(pos, name, None)
                if pt is not None:
                    xs.append(float(pt.x))
                    ys.append(float(pt.y))
            if not xs:
                continue
            tokens.append(str(text))
            boxes.append((min(xs) / scale + ox, min(ys) / scale + oy,
                          max(xs) / scale + ox, max(ys) / scale + oy))
            got = True
        return got

    def _try(im: np.ndarray, ox: float = 0.0, oy: float = 0.0, scale: float = 1.0) -> bool:
        try:
            data, pts, _ = det.detectAndDecode(im)
        except Exception:  # noqa: BLE001
            data, pts = "", None
        if data and pts is not None:
            tokens.append(str(data))
            boxes.append(_rotate_box(pts, ox, oy, scale))
            return True
        try:
            ok, infos, points, _ = det.detectAndDecodeMulti(im)
        except Exception:  # noqa: BLE001
            ok, infos, points = False, None, None
        if ok and infos:
            got = False
            for info, p in zip(infos, points):
                if info and p is not None:
                    tokens.append(str(info))
                    boxes.append(_rotate_box(p, ox, oy, scale))
                    got = True
            if got:
                return True
        return False

    def _corner_scan() -> bool:
        if not (max(h, w) <= 3000 and h >= 1300):
            return False
        for x0, x1 in ((0, min(w, int(w * 0.5))), (int(w * 0.5), w)):
            y0 = int(h * 0.55)
            crop = img[y0:h, x0:x1]
            if not crop.size:
                continue
            up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            if _try_zxing(up, ox=float(x0), oy=float(y0), scale=2.0):
                return True
            if _try(up, ox=float(x0), oy=float(y0), scale=2.0):
                return True
        return False

    # 1) 角部快速扫描
    if _corner_scan():
        return tokens, boxes

    # 2) 微信 QR 半分辨率
    if wq is not None:
        small = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        try:
            vals, pts = wq.detectAndDecode(small)
        except Exception:  # noqa: BLE001
            vals, pts = [], []
        for info, p in zip(vals or [], pts or []):
            if info:
                tokens.append(str(info))
                # 微信检测在半分辨率图上；_rotate_box 做 p/scale，所以 scale=0.5 即放大 2 倍
                boxes.append(_rotate_box(p, scale=0.5))
        if tokens:
            return tokens, boxes

    # 3) zxing 整图；4) OpenCV 整图
    if _try_zxing(img):
        return tokens, boxes
    if _try(img):
        return tokens, boxes

    # 5) 小图整图 2x
    if max(h, w) <= 1600:
        up = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        if _try_zxing(up, scale=2.0) or _try(up, scale=2.0):
            return tokens, boxes
    return tokens, boxes


# ------------------------------------------------------------------- 校验器
class ProvenanceChecker:
    """审核端的防伪校验。"""

    def __init__(self, key_path: str | Path, registry_path: str | Path | None = None,
                 max_age_days: float | None = None) -> None:
        self.key = load_or_create_key(key_path)
        self.registry: set[str] | None = None
        self.registry_path = str(registry_path) if registry_path else None
        if registry_path and Path(registry_path).exists():
            self.registry = self._load_registry(Path(registry_path))
        self.max_age_days = max_age_days

    @staticmethod
    def _load_registry(path: Path) -> set[str]:
        ids: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("order_id"):
                    ids.add(str(rec["order_id"]))
            except Exception:  # noqa: BLE001
                continue
        return ids

    def check(self, img: np.ndarray) -> "ProvenanceResult":
        from .schema import ProvenanceResult

        t0 = time.perf_counter()
        tokens, boxes = detect_tokens(img)
        if not tokens:
            return ProvenanceResult(
                status="missing", reason="未检测到防伪码",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        last_reason = ""
        for tok, box in zip(tokens, boxes):
            ok, payload, reason = verify_token(tok, self.key, max_age_days=self.max_age_days)
            if not ok:
                last_reason = reason or "验签失败"
                continue
            if self.registry is not None and str(payload.get("id")) not in self.registry:
                last_reason = "订单未在签发登记表中"
                continue
            return ProvenanceResult(
                status="valid",
                reason="",
                payload=payload or {},
                bbox=box,
                n_qr=len(tokens),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return ProvenanceResult(
            status="invalid",
            reason=last_reason or "防伪码无效",
            n_qr=len(tokens),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "ProvenanceChecker", "detect_tokens", "load_or_create_key", "make_token",
    "render_qr", "stamp_qr", "verify_token", "TOKEN_PREFIX",
]
