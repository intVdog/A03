"""低光/低对比回单的检测前增强模块。

只做"看得更清"的归一化，不改几何：整图尺寸与像素坐标原样保留，
因此下游的位置校验、质量分级、标注画框仍然能用同一套坐标。

处理链（按需、自适应）::

    照度评估 -> 自适应 gamma -> CLAHE(L 通道) -> 降噪(L 通道) -> 锐化(L 通道)

* ``auto`` 模式只在图像偏暗（平均亮度低）或对比度不足时触发；
  正常光照图片直接返回原图，几乎零成本，不会影响既有评测结果。
* 只处理 LAB 的 L 通道，保留纸张/墨迹的色相，避免整体偏色。
* 不做 resize / crop / 透视变换，检测框坐标与原图一一对应。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EnhanceConfig:
    """低光增强参数（可写入 YAML 的 enhance 节）。"""

    mode: str = "auto"          # auto（按需）| always（强制）| off（关闭）
    dark_luma: float = 85.0     # 平均亮度低于此值视为低光
    low_contrast: float = 65.0  # p95-p5 低于此值视为低对比度
    low_contrast_luma: float = 140.0  # 低对比度只在偏暗图（均值低于此值）上触发
    target_luma: float = 120.0  # gamma 校正后的目标平均亮度
    gamma_min: float = 0.45     # gamma 下限（更亮的图会过曝）
    gamma_max: float = 2.2      # gamma 上限（更暗的图救不回来）
    clip_limit: float = 2.0     # CLAHE 裁剪限幅
    tile_grid: int = 8          # CLAHE 网格
    denoise: bool = True
    denoise_h: float = 4.0      # fastNlMeans 强度（L 通道）
    denoise_max_pixels: int = 4_000_000  # 超过此像素改用双边滤波，控制耗时
    sharpen_amount: float = 0.55
    sharpen_sigma: float = 1.0


def _luma_stats(gray: np.ndarray) -> dict:
    """亮度、动态范围与高频噪声的快速估计。"""
    mean = float(gray.mean())
    p5, p95 = np.percentile(gray, (5.0, 95.0))
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    med = float(np.median(lap))
    noise = 1.4826 * float(np.median(np.abs(lap - med)))
    return {
        "mean_luma": round(mean, 2),
        "p5": round(float(p5), 2),
        "p95": round(float(p95), 2),
        "contrast": round(float(p95 - p5), 2),
        "noise": round(noise, 2),
    }


def _auto_gamma(mean_luma: float, cfg: EnhanceConfig) -> float:
    """把平均亮度拉到 target_luma 的 gamma 值。"""
    m = min(max(mean_luma, 1.0), 254.0)
    target = min(max(cfg.target_luma, 1.0), 254.0)
    gamma = math.log(target / 255.0) / math.log(m / 255.0)
    return float(min(max(gamma, cfg.gamma_min), cfg.gamma_max))


def _denoise_l(l_chan: np.ndarray, cfg: EnhanceConfig) -> np.ndarray:
    if l_chan.size > cfg.denoise_max_pixels:
        # 超大扫描件：双边滤波快得多，且对边缘友好
        return cv2.bilateralFilter(l_chan, d=5, sigmaColor=cfg.denoise_h * 12.0, sigmaSpace=5.0)
    return cv2.fastNlMeansDenoising(
        l_chan, None, h=cfg.denoise_h, templateWindowSize=7, searchWindowSize=15
    )


class LowLightEnhancer:
    """自适应低光增强器。``enhancer(img) -> (out, info)``。"""

    def __init__(self, cfg: EnhanceConfig | None = None) -> None:
        self.cfg = cfg or EnhanceConfig()

    def analyze(self, img_bgr: np.ndarray) -> dict:
        return _luma_stats(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    def __call__(self, img_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        cfg = self.cfg
        info: dict = {"applied": False, "reason": "", "steps": []}

        if cfg.mode == "off":
            info.update(reason="off", elapsed_ms=0.0)
            return img_bgr, info

        stats = self.analyze(img_bgr)
        info.update(stats)
        # 低对比度只在整体偏暗时才算“低光低对比”；纯白回单整图 p95-p5 天然很小，
        # 若不加亮度约束，正常白天照片也会被误触发增强。
        dark = stats["mean_luma"] < cfg.dark_luma
        washed = stats["contrast"] < cfg.low_contrast and stats["mean_luma"] < cfg.low_contrast_luma
        need = cfg.mode == "always" or dark or washed
        if not need:
            info.update(reason="bright", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))
            return img_bgr, info

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]

        gamma = 1.0
        if stats["mean_luma"] < cfg.dark_luma:
            gamma = _auto_gamma(stats["mean_luma"], cfg)
            table = np.array(
                [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8
            )
            l_chan = cv2.LUT(l_chan, table)
            info["steps"].append("gamma")

        clahe = cv2.createCLAHE(
            clipLimit=float(cfg.clip_limit), tileGridSize=(int(cfg.tile_grid), int(cfg.tile_grid))
        )
        l_chan = clahe.apply(l_chan)
        info["steps"].append("clahe")

        if cfg.denoise:
            l_chan = _denoise_l(l_chan, cfg)
            info["steps"].append("denoise")

        if cfg.sharpen_amount > 0:
            blur = cv2.GaussianBlur(l_chan, (0, 0), sigmaX=float(cfg.sharpen_sigma))
            l_chan = cv2.addWeighted(
                l_chan, 1.0 + cfg.sharpen_amount, blur, -cfg.sharpen_amount, 0
            )
            info["steps"].append("sharpen")

        out = lab.copy()
        out[:, :, 0] = l_chan
        out = cv2.cvtColor(out, cv2.COLOR_LAB2BGR)

        after = self.analyze(out)
        info.update(
            applied=True,
            reason="low_light" if stats["mean_luma"] < cfg.dark_luma else "low_contrast",
            gamma=round(gamma, 3),
            mean_luma_after=after["mean_luma"],
            contrast_after=after["contrast"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return out, info


def enhance(img_bgr: np.ndarray, cfg: EnhanceConfig | None = None) -> tuple[np.ndarray, dict]:
    """函数式入口，便于脚本单测。"""
    return LowLightEnhancer(cfg)(img_bgr)
