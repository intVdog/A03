"""可选的大模型复核（OpenAI 兼容的视觉语言模型接口）。

用途：把小模型级联"转人工"的样本连同结构化结果交给大模型做二次复核，
只作为辅助建议（不直接改判决），接口不可用时静默降级，不影响主流程。

配置（configs/default.yaml）::

    llm:
      enabled: false
      base_url: http://127.0.0.1:8000/v1
      model: qwen2.5-vl-7b-instruct
      api_key_env: LLM_API_KEY
      timeout_s: 30
      only_manual: true
      send_image: true

说明：这是"支持结合大模型"的扩展点。真正部署时把 base_url/model 指向任意
OpenAI 兼容服务即可；不配置时本模块不参与推理。
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMConfig:
    enabled: bool = False
    base_url: str = ""
    model: str = ""
    api_key_env: str = "LLM_API_KEY"
    timeout_s: float = 30.0
    only_manual: bool = True
    send_image: bool = True
    max_side: int = 1024


class LLMReviewer:
    """把审核结果（+ 回单缩略图）发给 OpenAI 兼容的 chat/completions 接口。"""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    @property
    def ready(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.base_url and self.cfg.model)

    def _summary_text(self, result: Any) -> str:
        s3 = result.stage3
        return json.dumps({
            "image": getattr(result, "image", ""),
            "verdict": result.verdict,
            "category": result.category,
            "reasons_text": [r for r in result.reasons],
            "detections": len(result.stage1.detections),
            "det_score": round(float(result.stage1.top_score), 3),
            "position": {"status": result.stage2.status, "method": result.stage2.method,
                         "overlap": round(float(result.stage2.overlap), 3)},
            "quality": {
                "clarity": s3.clarity, "clarity_conf": round(float(s3.clarity_conf), 3),
                "completeness": s3.completeness,
                "completeness_conf": round(float(s3.completeness_conf), 3),
                "metrics": {
                    "lap_var": round(float(s3.metrics.lap_var), 1),
                    "fill_ratio": round(float(s3.metrics.fill_ratio), 4),
                    "largest_cc_ratio": round(float(s3.metrics.largest_cc_ratio), 4),
                    "small_cc_count": int(s3.metrics.small_cc_count),
                },
            },
        }, ensure_ascii=False)

    @staticmethod
    def _image_data_url(img: Any, max_side: int) -> str | None:
        try:
            import cv2
            import numpy as np

            h, w = img.shape[:2]
            scale = min(1.0, max_side / float(max(h, w)))
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                return None
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        except Exception:  # noqa: BLE001
            return None

    def review(self, img: Any, result: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not self.ready:
            return {"status": "disabled"}
        prompt = (
            "你是物流回单签名审核的复核助手。小模型级联给出的结构化结果如下：\n"
            f"{self._summary_text(result)}\n\n"
            "审核规则：签名位置在签名栏内、清晰可辨、笔画完整才算合格；"
            "任一不通过应判不合格；证据不足转人工。\n"
            "请复核并给出建议，只返回 JSON："
            '{"verdict":"pass|reject|manual","reason":"简短中文原因"}'
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if self.cfg.send_image:
            url = self._image_data_url(img, self.cfg.max_side)
            if url:
                content.append({"type": "image_url", "image_url": {"url": url}})
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": 200,
        }
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.cfg.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            if isinstance(text, list):  # 某些服务返回 content parts
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            parsed = self._parse_json(text)
            return {"status": "ok", "verdict": parsed.get("verdict", ""),
                    "reason": parsed.get("reason", ""), "raw": text[:500],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            return {}
        s = text.strip()
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:  # noqa: BLE001
            m = re.search(r"\{.*\}", s, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    return obj if isinstance(obj, dict) else {}
                except Exception:  # noqa: BLE001
                    pass
        return {"reason": s[:200]}


__all__ = ["LLMConfig", "LLMReviewer"]
