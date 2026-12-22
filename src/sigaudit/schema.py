"""级联各层之间传递的数据结构。

这些 dataclass 就是"层与层之间的契约"：只要字段不变，任何一层都可以被替换
（YOLOv8s -> YOLOv11 -> 微调版；规则 -> MobileNet；预定义区域 -> 版面分析）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

Box = tuple[float, float, float, float]  # x1, y1, x2, y2（原图像素坐标）


@dataclass
class Detection:
    """单个签名检测框。"""

    box: Box
    score: float
    source: str = ""  # 例如 "sahi:yolov11n" / "full:yolov8s"
    raw_score: float | None = None  # 校准前的模型分数

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class Stage1Result:
    """阶段1：签名检测输出。"""

    detections: list[Detection] = field(default_factory=list)
    has_signature: bool = False
    best: Detection | None = None
    elapsed_ms: float = 0.0
    model: str = ""
    sliced: bool = False
    fallback: bool = False  # 是否触发"低置信度二次切片"兜底
    enhanced: bool = False  # 是否做了低光增强 / 曝光增强 / 灰度兜底
    # 多帧合成时使用：综合置信度（例如三帧平均），不覆盖检测框自身的逐帧分数
    score_override: float | None = None
    raw_score_override: float | None = None

    @property
    def top_score(self) -> float:
        if self.score_override is not None:
            return float(self.score_override)
        return self.best.score if self.best else 0.0

    @property
    def raw_top_score(self) -> float:
        if self.raw_score_override is not None:
            return float(self.raw_score_override)
        if self.best is None:
            return 0.0
        return self.best.raw_score if self.best.raw_score is not None else self.best.score


@dataclass
class Stage2Result:
    """阶段2：签名栏位置校验输出。"""

    # pass: 位置通过 | fail: 位置异常 | skipped: 未配置模板/版面分析失败
    status: str = "skipped"
    reason: str = ""
    center_in_slot: bool | None = None
    overlap: float = 0.0        # 检测框与签名栏的面积交集比（以检测框为分母）
    slot: tuple | None = None   # 签名栏展示矩形：通过时为命中栏，不通过时保留最佳/模板候选
    # 供界面叠加与标注绘制签名栏框；是否通过只看 status，框的存在与否不代表通过。
    template: str = ""
    method: str = ""            # template | layout | none
    elapsed_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return self.status in ("pass", "skipped")


@dataclass
class QualityMetrics:
    """阶段3：传统图像指标（同时作为分类器显式输入特征）。"""

    lap_var: float = 0.0            # 拉普拉斯方差（清晰度）
    fill_ratio: float = 0.0         # 笔画填充率 = 笔画像素 / 笔画包围盒面积
    largest_cc_ratio: float = 0.0   # 最大连通域面积占比
    small_cc_count: int = 0         # 细碎连通域数量（断裂判据）
    stroke_width: float = 0.0       # 平均笔画宽度（距离变换）
    ink_ratio: float = 0.0          # 笔画像素占 ROI 面积比
    contrast: float = 0.0           # 灰度对比度（前景/背景均差）
    noise: float = 0.0              # 高频噪声估计

    FEATURE_ORDER = ("lap_var", "fill_ratio", "largest_cc_ratio", "small_cc_count", "stroke_width")

    def vector(self) -> list[float]:
        """分类器融合用的显式特征（5 维，顺序固定）。"""
        return [float(getattr(self, k)) for k in self.FEATURE_ORDER]


@dataclass
class Stage3Result:
    """阶段3：质量分级输出。

    clarity / completeness 取值：pass | fail | uncertain | skipped
    """

    clarity: str = "skipped"
    clarity_conf: float = 0.0
    completeness: str = "skipped"
    completeness_conf: float = 0.0
    metrics: QualityMetrics = field(default_factory=QualityMetrics)
    probs: dict[str, float] = field(default_factory=dict)
    grader: str = "rule"  # rule | mobilenet
    elapsed_ms: float = 0.0

    def passed(self) -> bool:
        return self.clarity == "pass" and self.completeness == "pass"

    def uncertain(self) -> bool:
        return "uncertain" in (self.clarity, self.completeness)

    def failed(self) -> bool:
        return "fail" in (self.clarity, self.completeness)


ROLE_TEXT = {
    "customer": "客户签收",
    "driver": "司机签字",
    "signature": "签名",
}


@dataclass
class SlotResult:
    """多方会签中的一个签名栏位结果。"""

    index: int = 0
    role: str = "signature"
    role_label: str = "签名"
    required: bool = True
    rect: tuple | None = None
    signed: bool = False
    position_ok: bool | None = None
    overlap: float = 0.0
    box: tuple | None = None
    det_score: float = 0.0
    quality: Stage3Result = field(default_factory=Stage3Result)
    reason: str = ""
    text: str = ""

    @property
    def quality_pass(self) -> bool:
        return self.quality.clarity == "pass" and self.quality.completeness == "pass"

    @property
    def quality_uncertain(self) -> bool:
        return "uncertain" in (self.quality.clarity, self.quality.completeness)

    @property
    def quality_fail(self) -> bool:
        return "fail" in (self.quality.clarity, self.quality.completeness)


@dataclass
class ExtraSignature:
    """没有分配到空栏位的检测框：重复签或签在栏外。"""

    box: tuple | None = None
    score: float = 0.0
    kind: str = "out_of_slot"
    slot_index: int | None = None
    reason: str = ""


@dataclass
class MultiSignResult:
    """多签名栏（多方会签）核验结果。"""

    enabled: bool = False
    template: str = ""
    slots: list[SlotResult] = field(default_factory=list)
    extras: list[ExtraSignature] = field(default_factory=list)
    n_required: int = 0
    n_signed_required: int = 0
    missing_roles: list[str] = field(default_factory=list)
    slot_mismatch_roles: list[str] = field(default_factory=list)
    quality_fail_roles: list[str] = field(default_factory=list)
    quality_uncertain_roles: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def all_required_signed(self) -> bool:
        return self.n_required > 0 and self.n_signed_required >= self.n_required

    @property
    def has_duplicate(self) -> bool:
        return any(e.kind == "duplicate" for e in self.extras)

    @property
    def has_out_of_slot(self) -> bool:
        return any(e.kind == "out_of_slot" for e in self.extras)


@dataclass
class DecisionResult:
    """审核决策层输出。"""

    verdict: str = "manual"  # pass（合格）| reject（不合格）| manual（转人工）
    reasons: list[str] = field(default_factory=list)
    risk: float = 0.0

    @staticmethod
    def reason_texts(code: str) -> str:
        return {
            "no_signature": "未检测到签名",
            "missing_signature": "缺少必填签名栏",
            "missing_signature_customer": "缺少客户签收",
            "missing_signature_driver": "缺少司机签字",
            "slot_mismatch": "签名偏离签名栏",
            "slot_mismatch_customer": "客户签名偏离签名栏",
            "slot_mismatch_driver": "司机签字偏离签名栏",
            "duplicate_signature": "同一签名栏出现重复签名",
            "extra_signature": "检测到签名栏外的额外签名",
            "info_mismatch": "回单信息与数据库不匹配",
            "info_not_found": "单号无效",
            "no_order_no": "未识别到单号",
            "db_error": "数据库比对失败",
            "info_partial": "部分信息无法比对",
            "position": "签名位置异常（不在签名栏内）",
            "blur": "签名模糊、不清晰",
            "broken": "签名不完整、笔画断裂或缺失",
            "uncertain_quality": "质量判定处于双阈值中间区间",
            "low_det_conf": "检测置信度偏低",
        }.get(code, code)


@dataclass
class ProvenanceResult:
    """防伪来源校验输出。"""

    status: str = "skipped"   # valid | invalid | missing | skipped
    reason: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    bbox: tuple | None = None
    n_qr: int = 0
    elapsed_ms: float = 0.0


@dataclass
class AuditResult:
    """单张回单的完整审核结果。"""

    image: str = ""
    verdict: str = "manual"
    reasons: list[str] = field(default_factory=list)
    category: str = ""          # 多类别输出：无签名 / 合格 / 不合格 / 待人工
    category_detail: str = ""   # 不合格 / 待人工的细分原因
    stage1: Stage1Result = field(default_factory=Stage1Result)
    stage2: Stage2Result = field(default_factory=Stage2Result)
    stage3: Stage3Result = field(default_factory=Stage3Result)
    multisign: MultiSignResult = field(default_factory=MultiSignResult)
    provenance: ProvenanceResult = field(default_factory=ProvenanceResult)
    llm: dict[str, Any] = field(default_factory=dict)
    decision: DecisionResult = field(default_factory=DecisionResult)
    preprocess: dict[str, Any] = field(default_factory=dict)  # 透视校正/裁剪等预处理信息
    consensus: dict[str, Any] = field(default_factory=dict)   # 多帧一致性投票信息
    sign_text: dict[str, str] = field(default_factory=dict)
    info_match: dict[str, Any] = field(default_factory=dict)
    order_check: dict[str, Any] = field(default_factory=dict)
    # 流程第六步“信息核验”通过时，按业务规则忽略第 4 步签名栏位置/栏位
    # 和第 5 步质量分级对最终判决的影响；原始检测结果保留，此字段只记录哪些
    # 判决因素被忽略，以及忽略前的判决，便于审计追溯。
    info_verified: bool = False
    ignored_checks: list[str] = field(default_factory=list)
    pre_info_verdict: str = ""
    pre_info_reasons: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_row(self) -> dict[str, Any]:
        """导出 CSV 用的一行。"""
        return {
            "image": self.image,
            "verdict": self.verdict,
            "category": self.category,
            "category_detail": self.category_detail,
            "reasons": ";".join(self.reasons),
            "has_signature": self.stage1.has_signature,
            "enhanced": self.stage1.enhanced,
            "det_score": round(self.stage1.top_score, 4),
            "det_score_raw": round(self.stage1.raw_top_score, 4),
            "n_boxes": len(self.stage1.detections),
            "multisign": self.multisign.enabled,
            "n_slots": len(self.multisign.slots),
            "n_required_signed": self.multisign.n_signed_required,
            "missing_roles": ";".join(self.multisign.missing_roles),
            "slot_mismatch_roles": ";".join(self.multisign.slot_mismatch_roles),
            "quality_fail_roles": ";".join(self.multisign.quality_fail_roles),
            "customer_name": self.sign_text.get("customer", ""),
            "info_match": self.info_match.get("status", ""),
            "info_verified": self.info_verified,
            "ignored_checks": ";".join(self.ignored_checks),
            "pre_info_verdict": self.pre_info_verdict,
            "position": self.stage2.status,
            "overlap": round(self.stage2.overlap, 4),
            "clarity": self.stage3.clarity,
            "clarity_conf": round(self.stage3.clarity_conf, 4),
            "completeness": self.stage3.completeness,
            "completeness_conf": round(self.stage3.completeness_conf, 4),
            "lap_var": round(self.stage3.metrics.lap_var, 2),
            "fill_ratio": round(self.stage3.metrics.fill_ratio, 4),
            "largest_cc_ratio": round(self.stage3.metrics.largest_cc_ratio, 4),
            "small_cc_count": self.stage3.metrics.small_cc_count,
            "grader": self.stage3.grader,
            "provenance": self.provenance.status,
            "rectified": bool(self.preprocess.get("rectified")),
            "consensus_frames": int(self.consensus.get("n_frames", 1) or 1),
            "order_id": str(self.provenance.payload.get("id", "")) if self.provenance.payload else "",
            "llm_status": self.llm.get("status", ""),
            "llm_verdict": self.llm.get("verdict", ""),
            "total_ms": round(self.total_ms, 1),
            "error": self.error,
        }
