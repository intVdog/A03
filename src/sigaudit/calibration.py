"""检测置信度校准（Platt scaling）。

YOLO 的原始分类分数在验证集上明显偏保守：原始 0.8+ 的框几乎全部命中，
但原始 0.6 左右仍可能是真实手写签名。这里把原始分数映射成更接近实测
命中率的概率（受试者工作特征不变，排序不变）；原始分数仍保留在
`Detection.raw_score` / API 的 `*_raw` 字段里。

校准参数由 `tools/fit_calibration.py` 在检测验证集上拟合；更改检测权重后
需要重新拟合。校准只负责把分数解释得更准，不改变检测框本身。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

__all__ = ["load_calibrator", "calibrate_score"]


def load_calibrator(source: str | Path | dict | None) -> dict | None:
    """读取校准参数；文件不存在/格式不正确时返回 None（退回原始分数）。"""
    if not source:
        return None
    try:
        if isinstance(source, dict):
            data = source
        else:
            path = Path(source)
            if not path.exists():
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("method") == "platt":
            return {"a": float(data["a"]), "b": float(data["b"])}
    except Exception:  # noqa: BLE001
        return None
    return None


def calibrate_score(score: float, calibrator: dict | None) -> float:
    """原始分数 -> 校准概率（Platt: sigmoid(a*logit(p)+b)）。"""
    if not calibrator:
        return float(score)
    s = min(max(float(score), 1e-4), 1.0 - 1e-4)
    z = float(calibrator["a"]) * math.log(s / (1.0 - s)) + float(calibrator["b"])
    return float(1.0 / (1.0 + math.exp(-z)))
