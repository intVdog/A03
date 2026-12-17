"""多帧窗口：保留最新连续 3 帧，取判定最佳的一帧，不做三帧平均。

每帧独立完整审核；窗口只保留最近 3 帧。最终取：
1. 防伪码有效优先；
2. 有签名检出优先；
3. 判决合格/待人工、质量通过、检测置信度依次优先。

签名仍保留原版的多数保护：若所有帧里只有少数帧有签名，而选中帧本应合格，
则降级为待人工；但不会清空选中帧的签名框。窗口随每来一帧滑动。
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Sequence

from .decision import derive_category
from .schema import AuditResult

__all__ = ["combine"]


def _rank(r: AuditResult) -> tuple:
    s3 = r.stage3
    qpass = int(s3.clarity == "pass") + int(s3.completeness == "pass")
    ms = r.multisign
    ms_complete = int(bool(ms.enabled) and not ms.missing_roles)
    ms_signed = int(ms.n_signed_required) if ms.enabled else 0
    return (
        int(r.provenance.status == "valid"),
        int(bool(r.stage1.has_signature and r.stage1.best is not None)),
        ms_complete,
        ms_signed,
        int(r.verdict == "pass"),
        int(r.verdict == "manual"),
        qpass,
        float(r.stage1.top_score),
        -float(r.total_ms),
    )


def combine(results: Sequence[AuditResult]) -> AuditResult:
    """返回多帧窗口中的最佳帧，附 consensus 明细。"""
    if not results:
        raise ValueError("多帧综合至少需要一帧结果")
    n = len(results)
    sig_votes = [bool(r.stage1.has_signature and r.stage1.best is not None) for r in results]
    dual_mode = any(r.multisign.enabled for r in results)
    ms_votes = [bool(r.multisign.enabled and not r.multisign.missing_roles) for r in results]
    qr_valid_votes = [r.provenance.status == "valid" for r in results]
    qr_statuses = [r.provenance.status for r in results]
    verdicts = [r.verdict for r in results]
    frame_details = []
    for i, r in enumerate(results):
        frame_details.append({
            "index": i,
            "verdict": r.verdict,
            "verdict_text": {"pass": "合格", "reject": "不合格", "manual": "转人工"}.get(
                r.verdict, r.verdict),
            "score": round(float(r.stage1.top_score), 4),
            "signature": sig_votes[i],
            "qr": qr_statuses[i],
            "position": r.stage2.status,
            "multisign": r.multisign.enabled,
            "ms_signed": r.multisign.n_signed_required if r.multisign.enabled else None,
            "ms_required": r.multisign.n_required if r.multisign.enabled else None,
            "clarity": r.stage3.clarity,
            "completeness": r.stage3.completeness,
            "reasons": list(r.reasons),
        })

    selected_idx = max(range(n), key=lambda i: _rank(results[i]))
    selected = copy.deepcopy(results[selected_idx])
    strict_majority = n // 2 + 1
    sig_majority = sum(sig_votes) >= strict_majority
    # 双签实时模式下，多数保护改为检查“必填栏是否都有签名”的帧数量；
    # 单签模式保持原来的签名多数保护不变。
    guard_votes = ms_votes if dual_mode else sig_votes
    guard_majority = sum(guard_votes) >= strict_majority

    # 签名多数保护：只有少数帧有签名（双签时：只有少数帧两栏都有签名）时，
    # 宁可转人工也不直接放行。
    if n >= 2 and selected.stage1.has_signature and not guard_majority and selected.verdict == "pass":
        reasons = list(selected.reasons)
        if "consensus_uncertain" not in reasons:
            reasons.append("consensus_uncertain")
        selected.decision.verdict = "manual"
        selected.decision.reasons = reasons
        selected.verdict = "manual"
        selected.reasons = reasons
        selected.category, selected.category_detail = derive_category(
            selected.stage1.has_signature, "manual", reasons)

    verdict_counts = Counter(verdicts)
    selected.consensus = {
        "n_frames": n,
        "selected_frame": selected_idx,
        "frame_details": frame_details,
        "signature_votes": sig_votes,
        "signature_majority": bool(sig_majority),
        "dual_mode": dual_mode,
        "multisign_votes": ms_votes if dual_mode else [],
        "multisign_majority": bool(guard_majority) if dual_mode else None,
        "qr_valid_votes": qr_valid_votes,
        "qr_valid_any": bool(any(qr_valid_votes)),
        "qr_statuses": qr_statuses,
        "verdicts": verdicts,
        "verdict_counts": {
            "pass": verdict_counts.get("pass", 0),
            "reject": verdict_counts.get("reject", 0),
            "manual": verdict_counts.get("manual", 0),
        },
        "policy": "best_frame/majority_signature_guard",
    }
    return selected
