"""配置加载：YAML -> dataclass，每层参数独立，便于逐层替换与 A/B 对照。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .decision import DecisionPolicy
from .enhance import EnhanceConfig
from .llm import LLMConfig


def _expand(value: Any) -> Any:
    """把配置里的相对路径按项目根目录展开。"""
    if isinstance(value, str) and value.split("/")[0] in ("weights", "configs", "data", "outputs", "docs"):
        root = Path(__file__).resolve().parents[2]
        return str(root / value)
    return value


@dataclass
class DetectorConfig:
    weights: str = "weights/best.pt"
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    device: str = "cpu"
    use_sahi: bool | str = "auto"   # true | false | "auto"（按图像尺寸自适应）
    sahi_min_side: int = 6000       # auto 模式下启用切片的最长边阈值
    fallback_below: float = 0.5     # 整图置信度低于此值时补一次切片推理
    enhance_below: float = 0.75     # 原始置信度低于此值时再试灰度/最大通道（手写拍照兜底）
    # 彩色图完全零检测时的兜底：红色/彩色笔迹在灰度通道下往往更明显。
    # 为避免空白单据误检，只有最高分达到 empty_top，或至少 2 个框达到
    # empty_two 时才采纳灰度结果。
    empty_fallback: bool = True
    empty_top: float = 0.60
    empty_two: float = 0.50
    calibration: str | None = "configs/detector_calibration.json"  # Platt 置信度校准
    slice_wh: list[int] | None = field(default_factory=lambda: [512, 512])
    overlap: float = 0.35
    batch_slices: int = 8
    max_det: int = 30
    min_area: float = 0.0
    backend: str = "native"  # native | sahi

    def resolved(self) -> "DetectorConfig":
        self.weights = _expand(self.weights)
        if self.calibration:
            self.calibration = _expand(self.calibration)
        self.slice_wh = list(self.slice_wh) if self.slice_wh else None
        return self


@dataclass
class PositionConfig:
    method: str = "template"          # template | layout | none
    template: str | None = None
    templates_path: str = "configs/templates.yaml"
    margin: float = 0.02
    min_overlap: float = 0.5
    require_center: bool = True
    auto_min_iou: float = 0.9     # template=auto 时，版式候选与模板的最小 IoU
    # 实时摄像头双签场景：直接用检测到的两个手写签名框作为参考位置（自动贴框）。
    # 静态上传不使用；关闭后实时也回退到模板/参考跟踪。
    auto_slots_from_detections: bool = True
    layout: dict[str, Any] = field(default_factory=dict)

    def resolved(self) -> "PositionConfig":
        self.templates_path = _expand(self.templates_path)
        return self


@dataclass
class QualityConfig:
    mode: str = "auto"                # auto | mobilenet | rule
    checkpoint: str = "weights/quality_mobilenetv3s.pt"
    device: str = "cpu"
    pad_ratio: float = 0.10
    closeup_pad_ratios: list[float] = field(default_factory=lambda: [0.05, 0.10, 0.20])  # 特写质量 TTA：多裁切比例融合
    # 增强图的清晰度阈值重标定（None = 沿用模型自带阈值）
    enhanced_clarity_hi: float | None = 0.70
    rule: dict[str, Any] = field(
        default_factory=lambda: {
            "lap_var": 400.0,
            "fill_ratio": 0.05,
            "largest_cc_ratio": 0.45,
            "small_cc_count": 12,
            "uncertain_band": 0.15,
        }
    )

    def resolved(self) -> "QualityConfig":
        self.checkpoint = _expand(self.checkpoint)
        return self


@dataclass
class ProvenanceConfig:
    """防伪来源校验（带签名的二维码）。"""

    enabled: bool = False
    method: str = "qr"
    key_path: str = "configs/anti_counterfeit.key"
    registry: str | None = None      # 签发登记表（jsonl），用于查订单是否存在
    max_age_days: float | None = None

    def resolved(self) -> "ProvenanceConfig":
        self.key_path = _expand(self.key_path)
        if self.registry:
            self.registry = _expand(self.registry)
        return self


@dataclass
class CameraConfig:
    """实时摄像头取景参数。

    实时画面只覆盖回单下半部分，不能用整页模板坐标；这里指定专用的
    下半部分双签模板名（见 configs/templates.yaml 的 camera_* 模板）。
    """

    dual_template: str = "camera_lower_dual"
    # 预检是否必须先看到签名才允许开始滚动采样。两签场景下设为 false，
    # 让“两栏都未签/缺签”也能进入多签判定并给出不合格原因。
    precheck_require_signature: bool = False
    # 实时画面只拍回单下半部分：用纸张四角做透视校正，再按下半部分模板
    # （宽度 / 高度，A4 下半约为 1.414）定位签收栏。
    use_document_quad: bool = True
    lower_half_aspect: float = 1.4142
    # 实时参考画面：在浏览器里锁定一帧后保存；之后用特征匹配跟踪该回单。
    reference_image: str = "configs/camera_reference.jpg"

    def resolved(self) -> "CameraConfig":
        self.reference_image = _expand(self.reference_image)
        return self


@dataclass
class OCRConfig:
    """文字识别配置；默认用 Qwen3-VL-Plus，缺少 API Key 时回退本地 RapidOCR。"""

    provider: str = "qwen"                 # qwen | local
    model: str = "qwen3-vl-plus"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: str = ""
    timeout_s: float = 60.0
    max_side: int = 1800
    temperature: float = 0.01
    max_tokens: int = 800
    cache_size: int = 16


@dataclass
class DatabaseConfig:
    """物流信息库配置；没有 MySQL 时默认关闭。"""
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 3306
    user: str = "root"
    password: str = "123456"
    name: str = "logistics"
    table: str = "logistics_info"
    connect_timeout: int = 3


@dataclass
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    position: PositionConfig = field(default_factory=PositionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    decision: DecisionPolicy = field(default_factory=DecisionPolicy)
    camera: CameraConfig = field(default_factory=CameraConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    out_dir: str = "outputs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PipelineConfig":
        def pick(dc, src):
            known = set(dc.__dataclass_fields__)  # type: ignore[attr-defined]
            return dc(**{k: v for k, v in (src or {}).items() if k in known})

        return cls(
            detector=pick(DetectorConfig, raw.get("detector")).resolved(),
            enhance=pick(EnhanceConfig, raw.get("enhance")),
            position=pick(PositionConfig, raw.get("position")).resolved(),
            quality=pick(QualityConfig, raw.get("quality")).resolved(),
            provenance=pick(ProvenanceConfig, raw.get("provenance")).resolved(),
            llm=pick(LLMConfig, raw.get("llm")),
            decision=DecisionPolicy.from_dict(raw.get("decision")),
            camera=pick(CameraConfig, raw.get("camera")).resolved(),
            database=pick(DatabaseConfig, raw.get("database")),
            ocr=pick(OCRConfig, raw.get("ocr")),
            out_dir=raw.get("out_dir", "outputs"),
        )
