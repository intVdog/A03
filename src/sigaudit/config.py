"""配置加载：YAML -> dataclass，每层参数独立，便于逐层替换与 A/B 对照。"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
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
    # 质量模型阈值覆盖（可只写部分 key；未写项沿用模型自带阈值）
    # 例如 clarity_hi / completeness_hi 调小可减少"双阈值中间区间"转人工。
    thresholds: dict[str, float] = field(default_factory=dict)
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
class QwenConfig:
    """Qwen3-VL-Plus 调用配置，独立存放在 configs/qwen.yaml。"""

    enabled: bool = True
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
    """物流信息比对配置：本地 JSONL 或 MySQL。"""

    enabled: bool = True
    backend: str = "local"
    path: str = "data/logistics_info.jsonl"
    host: str = "127.0.0.1"
    port: int = 3306
    user: str = "root"
    password: str = "123456"
    name: str = "logistics"
    table: str = "logistics_info"
    connect_timeout: int = 3

    def resolved(self) -> "DatabaseConfig":
        self.path = _expand(self.path)
        return self


def _qwen_config_path(main_path: str | Path, raw: dict[str, Any]) -> Path:
    """定位独立的 Qwen 调用配置文件。

    优先级：SIGAUDIT_QWEN_CONFIG / QWEN_CONFIG 环境变量、主配置的 qwen_config、
    项目默认 configs/qwen.yaml。相对路径先按主配置所在目录解析，再按项目根目录解析。
    """
    env = os.environ.get("SIGAUDIT_QWEN_CONFIG") or os.environ.get("QWEN_CONFIG")
    rel = env or raw.get("qwen_config") or "configs/qwen.yaml"
    p = Path(str(rel)).expanduser()
    if p.is_absolute():
        return p
    main = Path(main_path).resolve()
    root = Path(__file__).resolve().parents[2]
    for base in (main.parent, root):
        cand = base / p
        if cand.is_file():
            return cand.resolve()
    return (root / p).resolve()


def _load_qwen_config(main_path: str | Path, raw: dict[str, Any]) -> tuple[QwenConfig, Path]:
    path = _qwen_config_path(main_path, raw)
    data: dict[str, Any] = {}
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            data = loaded
    inline = raw.get("qwen") if isinstance(raw.get("qwen"), dict) else {}
    merged = {**inline, **data}
    known = set(QwenConfig.__dataclass_fields__)  # type: ignore[attr-defined]
    return QwenConfig(**{k: v for k, v in merged.items() if k in known}), path


@dataclass
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    position: PositionConfig = field(default_factory=PositionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    decision: DecisionPolicy = field(default_factory=DecisionPolicy)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    qwen_config: str = "configs/qwen.yaml"
    qwen: QwenConfig = field(default_factory=QwenConfig)
    # 审核角色：当前产品只审核客户签收和防伪码，司机签字不输出/不参与判定。
    active_roles: list[str] = field(default_factory=lambda: ["customer"])
    out_dir: str = "outputs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls.from_dict(raw)
        qwen_cfg, qwen_path = _load_qwen_config(path, raw)
        cfg.qwen = qwen_cfg
        cfg.qwen_config = str(qwen_path)
        return cfg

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
            database=pick(DatabaseConfig, raw.get("database")).resolved(),
            qwen_config=str(raw.get("qwen_config") or "configs/qwen.yaml"),
            qwen=pick(QwenConfig, raw.get("qwen")),
            active_roles=list(raw.get("active_roles", ["customer"]) or []),
            out_dir=raw.get("out_dir", "outputs"),
        )
