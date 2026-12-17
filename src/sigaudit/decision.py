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

from .schema import (
    DecisionResult,
    MultiSignResult,
    Stage1Result,
    Stage2Result,
    Stage3Result,
)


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
            "missing_signature": 1.0,
            "duplicate_signature": 0.7,
            "extra_signature": 0.8,
            "slot_mismatch": 0.8,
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
        multisign: MultiSignResult | None = None,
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

        # 多方会签：模板栏位齐全 + 每个已签栏位质量通过，才自动通过。
        if multisign is not None and multisign.enabled:
            return self._decide_multi(s1, s3, multisign, finish)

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

    # ------------------------------------------------------------ 多方会签
    @staticmethod
    def _role_reason(base: str, role: str) -> str:
        """客户/司机使用带角色的原因码；自定义角色退回通用原因码。"""
        if role in ("customer", "driver"):
            return f"{base}_{role}"
        return base

    def _weight_for(self, reason: str) -> float:
        p = self.policy
        if reason in p.weights:
            return float(p.weights[reason])
        for base in ("missing_signature", "duplicate_signature", "slot_mismatch", "blur", "broken"):
            if reason.startswith(base + "_"):
                return float(p.weights.get(base, 0.7))
        return float(p.weights.get("uncertain", 0.35))

    def _decide_multi(
        self,
        s1: Stage1Result,
        s3: Stage3Result,
        multisign: MultiSignResult,
        finish,
    ) -> DecisionResult:
        """多签聚合：缺签/重复/栏外签名 -> 驳回；质量不合格 -> 驳回；
        质量不确定或检测置信度低 -> 转人工；全部必填栏合格 -> 通过。
        """
        p = self.policy
        reasons: list[str] = []

        if multisign.missing_roles:
            for role in multisign.missing_roles:
                reasons.append(self._role_reason("missing_signature", role))
        if multisign.slot_mismatch_roles:
            for role in multisign.slot_mismatch_roles:
                reasons.append(self._role_reason("slot_mismatch", role))
        if multisign.has_duplicate:
            reasons.append("duplicate_signature")
        if multisign.has_out_of_slot:
            reasons.append("extra_signature")

        if p.require_clarity:
            for slot in multisign.slots:
                if slot.signed and slot.quality.clarity == "fail":
                    reasons.append(self._role_reason("blur", slot.role))
        if p.require_completeness:
            for slot in multisign.slots:
                if slot.signed and slot.quality.completeness == "fail":
                    reasons.append(self._role_reason("broken", slot.role))

        if reasons:
            risk = min(1.0, sum(self._weight_for(r) for r in reasons))
            # 缺签/质量失败都要驳回；位置类单独一个原因时允许按策略转人工。
            if p.position_fail_is_manual and set(reasons) <= {"position", "extra_signature"}:
                return finish("manual", reasons, risk)
            return finish("reject", reasons, risk)

        if multisign.quality_uncertain_roles:
            return finish(
                "manual",
                ["uncertain_quality"],
                min(1.0, self._weight_for("uncertain_quality")),
            )
        for slot in multisign.slots:
            if slot.signed and slot.det_score < p.manual_below_score:
                return finish(
                    "manual",
                    ["low_det_conf"],
                    min(1.0, self._weight_for("low_det_conf")),
                )

        risk = max(0.0, 1.0 - min(
            [s1.top_score]
            + [min(s.quality.clarity_conf, s.quality.completeness_conf)
               for s in multisign.slots if s.signed]
        ))
        return finish("pass", [], round(risk, 4))


VERDICT_TEXT = {
    "pass": "合格",
    "reject": "不合格",
    "manual": "转人工",
}

REASON_TEXT = {
    "no_signature": "未检测到签名",
    "missing_signature": "缺少必填签名栏",
    "missing_signature_customer": "缺少客户签收",
    "missing_signature_driver": "缺少司机签字",
    "slot_mismatch": "签名偏离签名栏超过 50%",
    "slot_mismatch_customer": "客户签名偏离签名栏超过 50%",
    "slot_mismatch_driver": "司机签字偏离签名栏超过 50%",
    "duplicate_signature": "同一签名栏出现重复签名",
    "extra_signature": "检测到签名栏外的额外签名",
    "blur_customer": "客户签收模糊、不清晰",
    "blur_driver": "司机签字模糊、不清晰",
    "broken_customer": "客户签收不完整、笔画断裂或缺失",
    "broken_driver": "司机签字不完整、笔画断裂或缺失",
    "info_mismatch": "回单信息与数据库不匹配",
    "info_not_found": "数据库未找到该单号",
    "no_order_no": "未识别到单号",
    "db_error": "数据库比对失败",
    "info_partial": "部分信息无法比对",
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
