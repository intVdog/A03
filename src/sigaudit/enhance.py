"""低光/低对比/过曝回单的检测前增强模块。

只做"看得更清"的归一化，不改几何：整图尺寸与像素坐标原样保留，
因此下游的位置校验、质量分级、标注画框仍然能用同一套坐标。

处理链（按需、自适应）::

    照度评估 -> 分支：
      偏暗   : 自适应 gamma(提亮) -> CLAHE -> 降噪 -> 锐化
      过曝   : 固定 gamma(压暗)   -> CLAHE -> 锐化（保留淡笔画，不做降噪）

* 过曝分支只在“整体很亮且几乎没有深色像素”时触发，避免把正常白底回单
  （有黑色墨迹/印刷字）误判成过曝；正常光照图片直接返回原图。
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
    """增强参数（可写入 YAML 的 enhance 节）。"""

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
    # 过曝/高光溢出分支：整体很亮、且几乎没有深色像素（墨迹被冲淡）时触发
    bright_luma: float = 215.0        # 平均亮度高于此值才考虑过曝
    bright_dark_ratio: float = 0.001  # 暗像素（<100）占比低于此值视为“无深色墨迹”
    bright_gamma: float = 1.6         # 压暗 gamma（>1 压暗中间调、拉开墨迹与纸面）
    bright_clip_limit: float = 3.0    # 过曝分支的 CLAHE 限幅（比低光更强）
    bright_sharpen: float = 0.0       # 过曝分支的锐化强度（0=不锐化；实测锐化会掉召回）


def _luma_stats(gray: np.ndarray) -> dict:
    """亮度、动态范围与高频噪声的快速估计。"""
    mean = float(gray.mean())
    p5, p95 = np.percentile(gray, (5.0, 95.0))
    p1 = np.percentile(gray, 1.0)
    dark_ratio = float(np.mean(gray < 100))
    clip_ratio = float(np.mean(gray >= 250))
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    med = float(np.median(lap))
    noise = 1.4826 * float(np.median(np.abs(lap - med)))
    return {
        "mean_luma": round(mean, 2),
        "p5": round(float(p5), 2),
        "p95": round(float(p95), 2),
        "p1": round(float(p1), 2),
        "contrast": round(float(p95 - p5), 2),
        "dark_ratio": round(dark_ratio, 4),
        "clip_ratio": round(clip_ratio, 4),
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
        # 过曝：整体很亮，且几乎找不到深色像素（墨迹被冲淡成浅灰）。
        # 正常白底回单通常有黑色签名/印刷字，dark_ratio 会明显大于阈值，不会误触发。
        overbright = (
            cfg.mode != "off"
            and stats["mean_luma"] >= cfg.bright_luma
            and stats["dark_ratio"] <= cfg.bright_dark_ratio
        )
        if overbright:
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            l_chan = lab[:, :, 0]
            gamma = max(float(cfg.bright_gamma), 1.0)
            table = np.array(
                [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8
            )
            l_chan = cv2.LUT(l_chan, table)
            info["steps"].append("gamma")
            clahe = cv2.createCLAHE(
                clipLimit=float(cfg.bright_clip_limit),
                tileGridSize=(int(cfg.tile_grid), int(cfg.tile_grid)),
            )
            l_chan = clahe.apply(l_chan)
            info["steps"].append("clahe")
            if cfg.bright_sharpen > 0:
                blur = cv2.GaussianBlur(l_chan, (0, 0), sigmaX=float(cfg.sharpen_sigma))
                l_chan = cv2.addWeighted(
                    l_chan, 1.0 + cfg.bright_sharpen, blur, -cfg.bright_sharpen, 0
                )
                info["steps"].append("sharpen")
            out = lab.copy()
            out[:, :, 0] = l_chan
            out = cv2.cvtColor(out, cv2.COLOR_LAB2BGR)
            after = self.analyze(out)
            info.update(
                applied=True,
                reason="overexposed",
                gamma=round(gamma, 3),
                mean_luma_after=after["mean_luma"],
                contrast_after=after["contrast"],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return out, info
        # 低对比度只在整体偏暗时才算“低光低对比”；纯白回单整图 p95-p5 天然很小，
        # 若不加亮度约束，正常白天照片也会被误触发增强。
        dark = stats["mean_luma"] < cfg.dark_luma
        washed = stats["contrast"] < cfg.low_contrast and stats["mean_luma"] < cfg.low_contrast_luma
        need = cfg.mode == "always" or dark or washed
        if not need:
            info.update(reason="normal", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))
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
