"""生成可打印的 A4 回单测试对：一份带防伪二维码，一份不带。

版式为打印测试单独设计（不再复用训练用的合成底版）：
  * 元素间留足行距，单号/日期不再压到表格，备注不再被二维码遮挡；
  * 无红章（去掉盖章）；
  * 默认签收栏留空（不印姓名）；--signature scribble 放一个不带姓名的抽象签名。
两份文件除二维码外完全一致。

输出默认:
    outputs/print/blank/receipt_with_qr.pdf / .png
    outputs/print/blank/receipt_without_qr.pdf / .png
    outputs/print/blank/ledger.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import gen_synthetic_receipts as G  # noqa: E402
from sigaudit.provenance import load_or_create_key, make_token, render_qr  # noqa: E402

W, H = 2480, 3508  # A4 @ 300dpi
MARGIN = 150
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
# 生成器会在 Linux / Windows / macOS 上被调用，不能只依赖 Noto 的固定路径。
_FONT_CANDIDATES = {
    "reg": [
        FONT_REG,
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ],
    "bold": [
        FONT_BOLD,
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ],
}

_FONTS: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font_path(bold: bool) -> str:
    candidates = _FONT_CANDIDATES["bold" if bold else "reg"]
    for path in candidates:
        if Path(path).is_file():
            return path
    if bold:
        reg_candidates = _FONT_CANDIDATES["reg"]
        for path in reg_candidates:
            if Path(path).is_file():
                return path
    raise FileNotFoundError("未找到可用的中文字体（Noto/WenQuanYi/微软雅黑/SimHei/PingFang）")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = ("bold" if bold else "reg", size)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(_font_path(bold), size)
    return _FONTS[key]


def _clip(text: str, limit: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else text[:max(0, limit - 1)] + "…"


def draw_form(order_id: str, date_str: str, background: Image.Image,
              company: str = "", customer_name: str = "",
              sender_address: str = "", receiver_address: str = "") -> tuple[Image.Image, tuple]:
    """在底图上画面板；返回 (图, 防伪码区域 (x1,y1,x2,y2))。"""
    img = background.copy()
    d = ImageDraw.Draw(img)
    ink = (32, 32, 38)
    line = (45, 45, 52)
    company = str(company or "").strip() or "伟星集团物流有限公司"

    # 标题
    d.text((W // 2, 132), "货物运输回单", font=font(128, bold=True), fill=(22, 22, 28), anchor="ma")

    # 抬头
    d.text((MARGIN, 330), _clip(company, 18), font=font(70), fill=ink, anchor="la")
    d.text((W - MARGIN, 330), f"单号：{order_id}", font=font(46), fill=ink, anchor="ra")
    d.text((W - MARGIN, 398), f"日期：{date_str}", font=font(46), fill=ink, anchor="ra")

    # 客户与收发货地址（新订单字段）
    if customer_name or sender_address or receiver_address:
        left = []
        if customer_name:
            left.append("客户：" + _clip(customer_name, 32))
        if sender_address:
            left.append("发货地址：" + _clip(sender_address, 52))
        d.text((MARGIN, 464), "    ".join(left), font=font(30), fill=ink, anchor="la")
        if receiver_address:
            d.text((MARGIN, 506), "收货地址：" + _clip(receiver_address, 72),
                   font=font(30), fill=ink, anchor="la")

    # 表格
    tx0, tx1 = MARGIN, W - MARGIN
    ty0 = 560
    header_h = 96
    row_h = 250
    n_rows = 8
    ty1 = ty0 + header_h + n_rows * row_h
    widths = [0.36, 0.13, 0.17, 0.34]
    total = tx1 - tx0
    xs = [tx0]
    for f in widths[:-1]:
        xs.append(xs[-1] + int(total * f))
    xs.append(tx1)

    d.rectangle([tx0, ty0, tx1, ty1], outline=line, width=5)
    d.line([tx0, ty0 + header_h, tx1, ty0 + header_h], fill=line, width=3)
    for r in range(1, n_rows):
        y = ty0 + header_h + r * row_h
        d.line([tx0, y, tx1, y], fill=line, width=3)
    for x in xs[1:-1]:
        d.line([x, ty0, x, ty1], fill=line, width=3)

    for c, title in enumerate(["货物名称", "件数", "重量(kg)", "签收情况"]):
        d.text((xs[c] + 18, ty0 + 22), title, font=font(44), fill=(70, 70, 76))

    # 填充少量表格内容，避免大片空白
    fill_rows = {1: ("纸箱", "8", "37"), 3: ("托盘", "12", "12"), 6: ("卷材", "6", "8")}
    for r, (name, qty, weight) in fill_rows.items():
        y = ty0 + header_h + r * row_h
        d.text((xs[0] + 18, y + 26), name, font=font(44), fill=ink)
        d.text((xs[1] + 18, y + 26), qty, font=font(44), fill=ink)
        d.text((xs[2] + 18, y + 26), weight, font=font(44), fill=ink)

    # 签字栏 + 防伪码区域
    by0, by1 = 2740, 3140
    boxes = {
        "司机签字": (MARGIN, by0, 900, by1),
        "客户签收": (940, by0, 1760, by1),
        "防伪码": (1800, by0, W - MARGIN, by1),
    }
    for label, (x1, y1, x2, y2) in boxes.items():
        d.rectangle([x1, y1, x2, y2], outline=line, width=4)
        d.text((x1 + 16, y1 + 14), label, font=font(42), fill=(70, 70, 76))

    # 备注（与防伪码区错开）
    d.text((MARGIN, 3230), "备注：货物外包装完好，数量核对无误。", font=font(42), fill=(80, 80, 86))

    return img, boxes["防伪码"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signature", choices=["none", "name", "scribble"], default="none")
    ap.add_argument("--name", default="张伟")
    ap.add_argument("--out", default="outputs/print/blank")
    ap.add_argument("--order-id", default="YD900001")
    ap.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261214)
    background = Image.new("RGB", (W, H), (252, 252, 250))
    img, qr_box = draw_form(args.order_id, args.date, background)

    # 签名
    if args.signature == "name":
        sys.path.insert(0, str(ROOT / "tools"))
        import gen_handwriting_receipts as GHR  # noqa: E402

        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        box = (980, 2830, 1720, 3090)
        alpha = GHR._alpha_from_text(args.name, (box[2] - box[0], box[3] - box[1]),
                                     "/usr/share/fonts/truetype/arphic/ukai.ttc", rng)
        bgr, _ = GHR._apply_alpha(bgr, box, alpha, rng)
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    elif args.signature == "scribble":
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        box = (980, 2830, 1720, 3090)
        spec = G.SignatureSpec(style="clear", strokes=4, slant=0.3, ink=(110, 45, 30),
                               width=max(2.0, min(W, H) * 0.0022))
        bgr, _ = G.paste_signature(bgr, box, spec, rng)
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # 无二维码版本
    img.save(str(out / "receipt_without_qr.png"))
    img.save(str(out / "receipt_without_qr.pdf"), "PDF", resolution=300.0)

    # 带二维码版本：在"防伪码"框里贴二维码
    key = load_or_create_key(str(ROOT / "configs" / "anti_counterfeit.key"))
    token = make_token(args.order_id, key)
    qx1, qy1, qx2, qy2 = qr_box
    qr_side = 300
    qx = qx1 + (qx2 - qx1 - qr_side) // 2
    qy = qy1 + (qy2 - qy1 - qr_side) // 2 + 14
    qr = render_qr(token, qr_side)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    bgr[qy:qy + qr_side, qx:qx + qr_side] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    img_qr = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    img_qr.save(str(out / "receipt_with_qr.png"))
    img_qr.save(str(out / "receipt_with_qr.pdf"), "PDF", resolution=300.0)

    rec = {"order_id": args.order_id, "issued_at": int(time.time()), "token": token,
           "image": "receipt_with_qr.png",
           "qr_box": [int(qx), int(qy), int(qx + qr_side), int(qy + qr_side)]}
    for ledger in (out / "ledger.jsonl", ROOT / "data" / "issued" / "ledger.jsonl"):
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("已生成：")
    for name in ("receipt_without_qr.pdf", "receipt_without_qr.png",
                 "receipt_with_qr.pdf", "receipt_with_qr.png", "ledger.jsonl"):
        p = out / name
        print(f"  {p}  ({p.stat().st_size/1024:.0f} KB)")
    print(f"订单号: {args.order_id}  签名: {args.signature}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
