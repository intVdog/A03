"""手机端信息查询服务（默认端口 7861）。

只提供轻量 HTTP API，不加载检测模型：
  GET  /health                      服务状态
  GET  /api/mobile/info?order_no=   精确查询单号
  GET  /api/mobile/search?          按公司/客户/单号/地址/日期查询
  GET  /api/mobile/meta             库内公司列表与总条数
  POST /api/mobile/verify           核对手机端识别出的公司/单号/时间/客户名
  OPTIONS /api/...                  浏览器/WebView 跨域预检
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.info_match import match_info  # noqa: E402
from sigaudit.logistics import companies, get_record, search_records  # noqa: E402

CFG: PipelineConfig | None = None
MAX_BODY = 2 * 1024 * 1024


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "sigaudit-mobile-info/1.0"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, _json_bytes(obj), "application/json; charset=utf-8")

    def _err(self, message: str, code: int = 400) -> None:
        self._json({"ok": False, "error": message}, code)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > MAX_BODY:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length) if length else b"{}"
        obj = json.loads(raw or b"{}")
        if not isinstance(obj, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return obj

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
        try:
            if path in ("/health", "/api/mobile/health"):
                self._json({
                    "ok": True,
                    "service": "mobile-info",
                    "port": self.server.server_address[1],
                    "backend": (CFG.database.backend if CFG else ""),
                })
                return
            if path == "/api/mobile/info":
                order_no = (query.get("order_no") or [""])[0]
                if not str(order_no).strip():
                    self._err("缺少 order_no", 400)
                    return
                if CFG is None:
                    raise RuntimeError("配置尚未加载")
                record = get_record(CFG.database, str(order_no))
                if record is None:
                    self._json({"ok": False, "error": "单号不存在"}, 404)
                    return
                self._json({"ok": True, "record": record})
                return
            if path in ("/api/mobile/search", "/api/logistics/search"):
                if CFG is None:
                    raise RuntimeError("配置尚未加载")
                keys = ("company", "customer_name", "order_no", "sender_address",
                        "receiver_address", "date_from", "date_to")
                filters = {key: (query.get(key) or [""])[0] for key in keys}
                try:
                    limit = int((query.get("limit") or ["200"])[0])
                except ValueError:
                    limit = 200
                try:
                    offset = int((query.get("offset") or ["0"])[0])
                except ValueError:
                    offset = 0
                self._json(search_records(CFG.database, filters, limit=limit, offset=offset))
                return
            if path == "/api/mobile/meta":
                if CFG is None:
                    raise RuntimeError("配置尚未加载")
                data = search_records(CFG.database, {}, limit=1, offset=0)
                self._json({
                    "ok": True,
                    "backend": data.get("backend", ""),
                    "total": data.get("total", 0),
                    "companies": companies(CFG.database),
                })
                return
            self._err("not found", 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._err(str(exc), 500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/mobile/verify":
                if CFG is None:
                    raise RuntimeError("配置尚未加载")
                body = self._read_json()
                recognized = {
                    "company": str(body.get("company") or "").strip(),
                    "order_no": str(body.get("order_no") or "").strip(),
                    "order_time": str(body.get("order_time") or body.get("date") or "").strip(),
                    "customer_name": str(body.get("customer_name") or body.get("customer") or "").strip(),
                }
                info = match_info(recognized, CFG.database)
                self._json({"ok": True, "info": info})
                return
            self._err("not found", 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._err(str(exc), 400)


def main() -> int:
    global CFG
    ap = argparse.ArgumentParser(description="手机端信息查询服务")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    CFG = PipelineConfig.from_yaml(args.config)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"[mobile-info] 信息查询服务启动: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
