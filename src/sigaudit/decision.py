"""审核决策层：位置 ∧ 清晰度 ∧ 完整性 -> 合格 / 不合格原因 / 转人工。

三条业务原则
------------
1. **判决与原因分离**：不通过时给出具体原因码，便于运营按原因分流（而非一个"不合格"）。
2. **拒识优于误判**：任一路处于双阈值中间区间即转人工，而不是硬判。
3. **代价可配**：不同原因（漏签 vs 模糊）的业务代价不同，可用 `weights` 调风险分，
   用 `reject_uncertain` 控制"不确定时是转人工还是直接驳回"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schema import DecisionResult, Stage1Result, Stage2Result, Stage3Result


@dataclass
class DecisionPolicy:
    """决策策略参数（全部可在 configs/default.yaml 中覆盖）。"""

    min_det_score: float = 0.25          # 低于该分数视为"可能有签名但不确定"
    manual_below_score: float = 0.40     # 检测置信度低于此值 -> 转人工
    require_position: bool = True        # 位置不通过是否直接驳回
    require_clarity: bool = True
    require_completeness: bool = True
    position_fail_is_manual: bool = False  # True: 位置异常也转人工（模板不可靠时用）
    require_provenance: bool = False       # 开启后：无有效防伪码一律不合格
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "no_signature": 1.0,
            "position": 0.8,
            "blur": 0.7,
            "broken": 0.7,
            "uncertain": 0.35,
            "low_det_conf": 0.5,
            "no_provenance": 1.0,
            "invalid_provenance": 1.0,
        }
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "DecisionPolicy":
        d = d or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


class DecisionMaker:
    """把三路的输出合成为最终审核结论。"""

    def __init__(self, policy: DecisionPolicy | None = None) -> None:
        self.policy = policy or DecisionPolicy()

    def decide(
        self,
        s1: Stage1Result,
        s2: Stage2Result,
        s3: Stage3Result,
        prov=None,
    ) -> DecisionResult:
        p = self.policy

        # 防伪来源（可选）：无有效防伪码 -> 一律不合格，压过其他结论
        prov_reason = None
        if p.require_provenance:
            if prov is None or prov.status == "skipped":
                prov_reason = "no_provenance"
            elif prov.status == "missing":
                prov_reason = "no_provenance"
            elif prov.status != "valid":
                prov_reason = "invalid_provenance"

        def finish(verdict: str, reasons: list[str], risk: float) -> DecisionResult:
            reasons = list(reasons)
            if prov_reason:
                reasons = [prov_reason] + [r for r in reasons if r != prov_reason]
                verdict = "reject"
            return DecisionResult(verdict, reasons, risk=risk)

        if not s1.has_signature or s1.best is None:
            return finish("reject", ["no_signature"], 1.0)

        reasons: list[str] = []
        if p.require_position and s2.status == "fail":
            reasons.append("position")
            if p.position_fail_is_manual:
                return finish("manual", reasons, p.weights.get("position", 0.8))
        if s3.clarity == "fail" and p.require_clarity:
            reasons.append("blur")
        if s3.completeness == "fail" and p.require_completeness:
            reasons.append("broken")
        if reasons:
            risk = min(1.0, sum(p.weights.get(r, 0.5) for r in reasons))
            return finish("reject", reasons, risk)

        # 证据不足 -> 转人工
        manual_reasons: list[str] = []
        if s3.uncertain():
            manual_reasons.append("uncertain_quality")
        if s1.top_score < p.manual_below_score:
            manual_reasons.append("low_det_conf")
        if s2.status == "skipped":
            if s3.uncertain() or s1.top_score < p.manual_below_score:
                manual_reasons.append("position_unchecked")
        if manual_reasons:
            risk = min(1.0, sum(p.weights.get(r, p.weights.get("uncertain", 0.35))
                                for r in manual_reasons))
            return finish("manual", manual_reasons, risk)

        risk = max(0.0, 1.0 - min(s1.top_score, min(s3.clarity_conf, s3.completeness_conf)))
        return finish("pass", [], round(risk, 4))


VERDICT_TEXT = {
    "pass": "合格",
    "reject": "不合格",
    "manual": "转人工",
}

REASON_TEXT = {
    "no_signature": "未检测到签名",
    "position": "签名位置异常（不在签名栏内）",
    "blur": "签名模糊、不清晰",
    "broken": "签名不完整、笔画断裂或缺失",
    "uncertain_quality": "质量判定处于双阈值中间区间",
    "low_det_conf": "检测置信度偏低",
    "position_unchecked": "位置未校验且证据不足",
    "no_provenance": "未检测到防伪码（无法验证来源，疑似伪造或 AI 生成）",
    "invalid_provenance": "防伪码校验失败（来源不可信）",
    "consensus_uncertain": "多帧签名证据不一致，建议人工复核",
}


def derive_category(has_signature: bool, verdict: str,
                    reasons: list[str] | None = None) -> tuple[str, str]:
    """把内部判决映射成需求里的多类别输出（类别, 细分原因）。

    无签名 / 合格 / 不合格 / 待人工 四类；不合格再附具体原因（模糊/断裂/位置异常/来源未验证）。
    """
    reasons = list(reasons or [])
    if not has_signature:
        return "无签名", ""
    detail = "、".join(REASON_TEXT.get(r, r) for r in reasons)
    if verdict == "pass":
        return "合格", ""
    if verdict == "manual":
        return "待人工", detail or "证据不足"
    return "不合格", detail


def explain(result: DecisionResult) -> str:
    head = VERDICT_TEXT.get(result.verdict, result.verdict)
    if not result.reasons:
        return head
    return f"{head}（" + "、".join(REASON_TEXT.get(r, r) for r in result.reasons) + "）"
