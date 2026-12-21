"""生成带可读防伪二维码的 PDF 回单。

复用打印模板工具 ``tools/make_print_pair.py`` 的版面绘制，二维码内容由
``make_receipt_token`` 生成：客户名、单号、日期和 HMAC 校验码。本模块只负责
生成 PDF/预览，不修改审核流水线；登记表写入由 Web 层完成。
"""
from __future__ import annotations

import io
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from .provenance import (make_receipt_token, receipt_verification_code,
                         render_qr)

_ROOT = Path(__file__).resolve().parents[2]
_COMPANY_NAME = "伟星集团物流有限公司"
_GEN_LOCK = threading.Lock()
_MODULE: Any = None


def _tools_module():
    """延迟导入打印模板工具，避免拖慢审核服务启动。"""
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    tools = _ROOT / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import make_print_pair  # type: ignore  # noqa: E402
    _MODULE = make_print_pair
    return _MODULE


def _validate(customer_name: str, order_no: str, date: str,
              company: str = "", sender_address: str = "",
              receiver_address: str = "") -> tuple[str, str, str, str, str, str]:
    customer_name = str(customer_name or "").strip()
    order_no = str(order_no or "").strip()
    date = str(date or "").strip()
    company = str(company or "").strip() or _COMPANY_NAME
    sender_address = str(sender_address or "").strip()
    receiver_address = str(receiver_address or "").strip()
    if not customer_name or not order_no or not date:
        raise ValueError("客户名、单号、日期均不能为空")
    if len(customer_name) > 40 or len(order_no) > 40 or len(company) > 64:
        raise ValueError("客户名、单号最长 40 个字符，公司最长 64 个字符")
    if len(sender_address) > 120 or len(receiver_address) > 120:
        raise ValueError("发货地址和收货地址最长 120 个字符")
    if any(ord(ch) < 32 for ch in customer_name + order_no + date + company
           + sender_address + receiver_address):
        raise ValueError("字段不能包含控制字符")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("日期格式应为 YYYY-MM-DD") from exc
    return customer_name, order_no, date, company, sender_address, receiver_address


def build_receipt(customer_name: str, order_no: str, date: str,
                  key: bytes, *, company: str = "",
                  sender_address: str = "", receiver_address: str = "") -> dict[str, Any]:
    """生成带防伪二维码的回单，返回 PDF/PNG/二维码和已签字段。"""
    customer_name, order_no, date, company, sender_address, receiver_address = _validate(
        customer_name, order_no, date, company, sender_address, receiver_address)
    token = make_receipt_token(customer_name, order_no, date, key,
                               company=company)
    code = receipt_verification_code(customer_name, order_no, date, key,
                                     company=company)

    tools = _tools_module()
    with _GEN_LOCK:
        background = Image.new("RGB", (tools.W, tools.H), (252, 252, 250))
        img, qr_box = tools.draw_form(order_no, date, background,
                                      company=company, customer_name=customer_name,
                                      sender_address=sender_address,
                                      receiver_address=receiver_address)
        qx1, qy1, qx2, qy2 = qr_box
        qr_side = 300                    # 与打印模板中的二维码尺寸一致
        qx = qx1 + (qx2 - qx1 - qr_side) // 2
        qy = qy1 + (qy2 - qy1 - qr_side) // 2 + 14
        qr = render_qr(token, qr_side)
        qr_img = Image.fromarray(qr, mode="L").convert("RGB")
        img.paste(qr_img, (qx, qy))

    pdf_buf = io.BytesIO()
    img.save(pdf_buf, "PDF", resolution=300.0)
    png_buf = io.BytesIO()
    img.save(png_buf, "PNG")
    qr_buf = io.BytesIO()
    qr_img.save(qr_buf, "PNG")

    return {
        "company": company,
        "customer_name": customer_name,
        "order_no": order_no,
        "date": date,
        "sender_address": sender_address,
        "receiver_address": receiver_address,
        "verification_code": code,
        "qr_content": token,
        "qr_box": [int(qx), int(qy), int(qx + qr_side), int(qy + qr_side)],
        "pdf": pdf_buf.getvalue(),
        "preview_png": png_buf.getvalue(),
        "qr_png": qr_buf.getvalue(),
    }
