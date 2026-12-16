"""sigaudit —— 物流回单智能签名审核系统（级联架构）。

级联四层，每层可独立验证与替换：
    阶段1  SAHI 切片 + YOLO 签名检测      -> detector.py
    阶段2  签名栏 ROI 位置校验（版面规则） -> position.py / layout.py
    阶段2.5 多方会签栏位分配与分栏汇总     -> multisign.py
    阶段3  ROI 质量分级（传统指标 + MobileNetV3-Small 融合） -> quality.py / classifier.py
    决策层 位置 ∧ 清晰度 ∧ 完整性          -> decision.py
"""
from __future__ import annotations

__version__ = "1.1.0"

from .schema import (  # noqa: F401
    AuditResult,
    Detection,
    DecisionResult,
    ExtraSignature,
    MultiSignResult,
    QualityMetrics,
    SlotResult,
    Stage1Result,
    Stage2Result,
    Stage3Result,
)
