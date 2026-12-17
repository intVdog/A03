"""阶段3 后半：MobileNetV3-Small 质量分类器（深度特征 + 手工指标融合）。

网络结构
--------
    ROI(224×224) ──> MobileNetV3-Small backbone ──> 576 维深度特征
                                                      │
    传统指标(5 维: lap_var / 填充率 / 最大连通域占比 / 碎连通域数 / 笔画宽度)
                                                      │
                                                      ├─> concat(581) ─> FC ─> 两个分类头
                                                                              ├─ 清晰度 clear/blur
                                                                              └─ 完整性 complete/broken

* 共享骨干 + 双头：一个前向同时给出两路判断，比两个独立模型省一半推理。
* 融合显式特征：模型既有语义判别力，又有物理指标兜底。
* `RuleGrader` 与 `QualityGrader` 同接口 —— 可直接在"规则 → MobileNet → 更优骨干"
  之间替换，不影响上层决策逻辑。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .schema import QualityMetrics, Stage3Result
from .quality import compute_metrics, crop_roi

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------- 网络
def build_model(n_handcraft: int = 5, dropout: float = 0.2, pretrained: bool = False):
    """构建 MobileNetV3-Small + 特征融合 + 双分类头。"""
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = None
    if pretrained:
        try:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        except Exception:  # noqa: BLE001  离线环境退回随机初始化
            weights = None

    class QualityNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = mobilenet_v3_small(weights=weights)
            self.features = base.features          # 输出 576 通道
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fuse = nn.Sequential(
                nn.Linear(576 + n_handcraft, 256),
                nn.Hardswish(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.Hardswish(inplace=True),
            )
            self.head_clarity = nn.Linear(128, 2)
            self.head_completeness = nn.Linear(128, 2)

        def forward(self, x, hand):  # type: ignore[override]
            feat = self.pool(self.features(x)).flatten(1)   # (B, 576)
            z = torch.cat([feat, hand], dim=1)              # (B, 581)
            z = self.fuse(z)
            return self.head_clarity(z), self.head_completeness(z)

    return QualityNet()


# ------------------------------------------------------------------- 工具
def handcraft_normalize(vec: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (vec - mean) / std


def prepare_input_numpy(roi_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """BGR ROI -> float32 NCHW（ONNX 路径使用，不导入 torch）。"""
    import cv2

    img = cv2.resize(roi_bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None]).astype(np.float32)


def prepare_input(roi_bgr: np.ndarray, size: int = 224):
    """BGR ROI -> 归一化 CHW 张量（与训练保持一致，PyTorch 模型使用）。"""
    import torch

    return torch.from_numpy(prepare_input_numpy(roi_bgr, size))


# ------------------------------------------------------------------ 评分器
class RuleGrader:
    """纯规则评分器：无权重时的兜底线，也是 MobileNet 的对照组。"""

    name = "rule"

    def __init__(self, thresholds: dict[str, Any]) -> None:
        self.t = thresholds

    def _band(self, value: float, thr: float, higher_is_better: bool) -> str:
        band = float(self.t.get("uncertain_band", 0.15))
        lo, hi = thr * (1 - band), thr * (1 + band)
        if higher_is_better:
            if value >= hi:
                return "pass"
            if value <= lo:
                return "fail"
        else:
            if value <= lo:
                return "pass"
            if value >= hi:
                return "fail"
        return "uncertain"

    def grade(self, roi_bgr: np.ndarray, metrics: QualityMetrics | None = None) -> Stage3Result:
        t0 = time.perf_counter()
        m = metrics or compute_metrics(roi_bgr)
        clarity = self._band(m.lap_var, self.t["lap_var"], True)
        votes = [
            self._band(m.fill_ratio, self.t["fill_ratio"], True),
            self._band(m.largest_cc_ratio, self.t["largest_cc_ratio"], True),
        ]
        if m.small_cc_count > self.t.get("small_cc_count", 99):
            votes.append("fail")
        if votes.count("fail") >= 2:
            completeness = "fail"
        elif votes.count("pass") == len(votes):
            completeness = "pass"
        else:
            completeness = "uncertain"

        def conf_of(label: str) -> float:
            return {"pass": 0.85, "fail": 0.85}.get(label, 0.5)

        return Stage3Result(
            clarity=clarity,
            clarity_conf=conf_of(clarity),
            completeness=completeness,
            completeness_conf=conf_of(completeness),
            metrics=m,
            probs={},
            grader="rule",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class MobileNetGrader:
    """MobileNetV3-Small + 手工特征融合评分器。"""

    name = "mobilenet_v3_small"

    def __init__(self, checkpoint: str | Path, device: str = "cpu", size: int = 224) -> None:
        import torch

        self.device = torch.device(device)
        self.size = size
        ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.labels: dict[str, list[str]] = cfg.get(
            "labels", {"clarity": ["clear", "blur"], "completeness": ["complete", "broken"]}
        )
        self.thresholds: dict[str, float] = ckpt.get("thresholds", {"clarity_hi": 0.6, "clarity_lo": 0.4,
                                                                    "completeness_hi": 0.6, "completeness_lo": 0.4})
        self.feat_mean = np.asarray(ckpt.get("feat_mean", np.zeros(5)), dtype=np.float32)
        self.feat_std = np.asarray(ckpt.get("feat_std", np.ones(5)), dtype=np.float32)

        self.model = build_model(n_handcraft=len(self.feat_mean), dropout=float(cfg.get("dropout", 0.2)))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(self.device)

    def _probs(self, roi_bgr: np.ndarray, metrics: QualityMetrics) -> tuple[float, float]:
        import torch

        with torch.no_grad():
            x = prepare_input(roi_bgr, self.size).to(self.device)
            hand = handcraft_normalize(np.asarray(metrics.vector(), dtype=np.float32),
                                       self.feat_mean, self.feat_std)
            h = torch.from_numpy(hand).unsqueeze(0).to(self.device)
            logit_c, logit_k = self.model(x, h)
            # 类别索引约定：0 = 清晰/完整的反类(blur/broken)，1 = 正类(clear/complete)
            p_c = torch.softmax(logit_c, dim=1)[0, 1].item()  # P(clear)
            p_k = torch.softmax(logit_k, dim=1)[0, 1].item()  # P(complete)
        return float(p_c), float(p_k)

    @staticmethod
    def _map(prob: float, hi: float, lo: float) -> tuple[str, float]:
        if prob >= hi:
            return "pass", prob
        if prob <= lo:
            return "fail", 1.0 - prob
        return "uncertain", max(prob, 1.0 - prob) * 0.5 + 0.25

    def grade(self, roi_bgr: np.ndarray, metrics: QualityMetrics | None = None,
              thresholds: dict[str, float] | None = None) -> Stage3Result:
        t0 = time.perf_counter()
        m = metrics or compute_metrics(roi_bgr)
        p_clear, p_complete = self._probs(roi_bgr, m)
        thr = thresholds or self.thresholds
        clarity, c_conf = self._map(p_clear, thr["clarity_hi"], thr["clarity_lo"])
        completeness, k_conf = self._map(
            p_complete, thr["completeness_hi"], thr["completeness_lo"]
        )
        return Stage3Result(
            clarity=clarity,
            clarity_conf=c_conf,
            completeness=completeness,
            completeness_conf=k_conf,
            metrics=m,
            probs={"clear": p_clear, "complete": p_complete},
            grader="mobilenet",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class OnnxMobileNetGrader(MobileNetGrader):
    """ONNX Runtime 版质量评分器（部署用）。

    权重由 weights/quality_mobilenetv3s.onnx 提供，阈值/特征均值写在同名 .json。
    """

    name = "mobilenet_v3_small_onnx"

    def __init__(self, checkpoint: str | Path, meta_path: str | Path | None = None,
                 device: str = "cpu", size: int = 224) -> None:
        import onnxruntime as ort

        self.device = device
        self.size = size
        self.session = ort.InferenceSession(str(checkpoint), providers=["CPUExecutionProvider"])
        meta_file = Path(meta_path) if meta_path else Path(checkpoint).with_suffix(".json")
        meta: dict = {}
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        self.thresholds = meta.get(
            "thresholds",
            {"clarity_hi": 0.6, "clarity_lo": 0.4, "completeness_hi": 0.6, "completeness_lo": 0.4})
        self.feat_mean = np.asarray(meta.get("feat_mean", np.zeros(5)), dtype=np.float32)
        self.feat_std = np.asarray(meta.get("feat_std", np.ones(5)), dtype=np.float32)
        self.labels = meta.get(
            "labels", {"clarity": ["clear", "blur"], "completeness": ["complete", "broken"]})

    def _probs(self, roi_bgr: np.ndarray, metrics: QualityMetrics) -> tuple[float, float]:
        x = prepare_input_numpy(roi_bgr, self.size)
        hand = handcraft_normalize(np.asarray(metrics.vector(), dtype=np.float32),
                                   self.feat_mean, self.feat_std).astype(np.float32)[None, :]
        logit_c, logit_k = self.session.run(None, {"image": x, "handcraft": hand})

        def softmax2(v: np.ndarray) -> np.ndarray:
            e = np.exp(v - v.max())
            return e / e.sum()

        return float(softmax2(logit_c[0])[1]), float(softmax2(logit_k[0])[1])


class QualityGrader:
    """评分器工厂 + 统一入口（含"无 ROI"时的跳过逻辑）。"""

    def __init__(
        self,
        mode: str = "auto",
        checkpoint: str | Path | None = None,
        rule_thresholds: dict[str, Any] | None = None,
        device: str = "cpu",
        pad_ratio: float = 0.10,
        enhanced_clarity_hi: float | None = None,
        model_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.mode = mode
        self.pad_ratio = pad_ratio
        # 增强图的清晰度概率整体下移（质量模型没见过增强域），
        # 用低光标定的 pass 阈值覆盖默认值；None = 不改。
        self.enhanced_clarity_hi = enhanced_clarity_hi
        known = {"clarity_hi", "clarity_lo", "completeness_hi", "completeness_lo"}
        self.model_thresholds = {
            k: float(v) for k, v in (model_thresholds or {}).items()
            if k in known and v is not None
        }
        self.rule = RuleGrader(rule_thresholds or {})
        self.model: MobileNetGrader | None = None
        self.loaded_from = ""

        if checkpoint and Path(checkpoint).exists() and mode in ("auto", "mobilenet"):
            try:
                if str(checkpoint).lower().endswith(".onnx"):
                    self.model = OnnxMobileNetGrader(checkpoint, device=device)
                else:
                    self.model = MobileNetGrader(checkpoint, device=device)
                self.loaded_from = str(checkpoint)
            except Exception as exc:  # noqa: BLE001
                if mode == "mobilenet":
                    raise
                print(f"[QualityGrader] 加载 {checkpoint} 失败，回退规则评分: {exc}")

    @property
    def backend(self) -> str:
        return self.model.name if self.model else self.rule.name

    def _base_thresholds(self) -> dict[str, float]:
        thresholds = dict(self.model.thresholds) if self.model else {}
        thresholds.update(self.model_thresholds)
        return thresholds

    def _grade_model(self, roi, metrics, enhanced: bool = False) -> Stage3Result:
        """MobileNet 评分；低光/过曝增强图可用单独的清晰度阈值。"""
        if self.model is None:
            return self.rule.grade(roi, metrics)
        thresholds = self._base_thresholds()
        if enhanced and self.enhanced_clarity_hi is not None:
            thresholds["clarity_hi"] = float(self.enhanced_clarity_hi)
        return self.model.grade(roi, metrics, thresholds=thresholds)

    def grade_box(self, img: np.ndarray, box, pad_ratio: float | None = None,
                  pad_ratios=None, enhanced: bool = False) -> Stage3Result:
        """质量分级。

        - ``enhanced`` 为 True 时使用低光/过曝增强图重标定的清晰度阈值；
        - ``pad_ratios`` 非空且 MobileNet 可用时启用多 ROI 裁切 TTA：同一检测框
          按若干外扩比例分别裁切，对清晰度/完整性概率取平均后再进双阈值。
          特写画面里签名框通常刚好卡住笔画，单次裁切稍微宽/窄就可能翻转边界；
          多比例平均能降低这种波动，同时不会像单纯放宽阈值那样放过模糊签名。
        """
        use_model = bool(self.model and self.mode in ("auto", "mobilenet"))
        if use_model and pad_ratios:
            pads = [float(p) for p in pad_ratios if p >= 0]
            if pads:
                # 先跑默认 pad；两个头都已明确通过就不必再跑多裁切 TTA，
                # 只有在边界/失败时才融合多比例，兼顾精度和实时帧率。
                roi0 = crop_roi(img, box, self.pad_ratio)
                if roi0.size:
                    metrics0 = compute_metrics(roi0)
                    first = self._grade_model(roi0, metrics0, enhanced)
                    if first.clarity == "pass" and first.completeness == "pass":
                        return first
                return self._grade_box_tta(img, box, pads, enhanced=enhanced)
        roi = crop_roi(img, box, self.pad_ratio if pad_ratio is None else pad_ratio)
        if roi.size == 0:
            return Stage3Result(clarity="skipped", completeness="skipped", grader=self.backend)
        metrics = compute_metrics(roi)
        if use_model:
            return self._grade_model(roi, metrics, enhanced)
        return self.rule.grade(roi, metrics)

    def _grade_box_tta(self, img: np.ndarray, box, pads: list[float],
                       enhanced: bool = False) -> Stage3Result:
        import time
        t0 = time.perf_counter()
        samples: list[tuple[np.ndarray, object]] = []
        for pad in pads:
            roi = crop_roi(img, box, pad)
            if roi.size == 0:
                continue
            samples.append((roi, compute_metrics(roi)))
        if not samples:
            return Stage3Result(clarity="skipped", completeness="skipped", grader=self.backend)
        p_clear = []
        p_complete = []
        for roi, metrics in samples:
            c, k = self.model._probs(roi, metrics)  # type: ignore[union-attr]
            p_clear.append(float(c))
            p_complete.append(float(k))
        c_avg = float(np.mean(p_clear))
        k_avg = float(np.mean(p_complete))
        thresholds = self._base_thresholds()
        if enhanced and self.enhanced_clarity_hi is not None:
            thresholds["clarity_hi"] = float(self.enhanced_clarity_hi)
        clarity, c_conf = self.model._map(c_avg, thresholds["clarity_hi"], thresholds["clarity_lo"])  # type: ignore[union-attr]
        completeness, k_conf = self.model._map(k_avg, thresholds["completeness_hi"], thresholds["completeness_lo"])  # type: ignore[union-attr]
        # 显示用的传统指标取默认 pad（中间值）对应的 ROI，避免多组指标来回跳变
        mid_idx = min(range(len(samples)), key=lambda i: abs(pads[i] - self.pad_ratio)) if len(samples) == len(pads) else len(samples) // 2
        metrics = samples[mid_idx][1]
        return Stage3Result(
            clarity=clarity,
            clarity_conf=c_conf,
            completeness=completeness,
            completeness_conf=k_conf,
            metrics=metrics,
            probs={"clear": c_avg, "complete": k_avg},
            grader=self.model.name,  # type: ignore[union-attr]
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
