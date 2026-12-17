"""多方会签（客户 + 司机等多签名栏）核验。

职责边界：
  * 只做"模板栏位 <-> 检测框"的分配、每个栏位单独质量评分和栏位级汇总；
  * 不改变检测器，也不依赖 OCR/姓名识别。谁是客户、谁是司机由模板栏位决定；
  * 单签字模板不走本模块，保持原 pipeline 的行为。

分配规则（一对一）：
  1. 先按"中心落入扩展栏位/重叠度高"严格分配；没分到的签名再按
     到栏位边缘的距离补到最近的空栏（双签模式不做独立的位置阶段）；
  2. 一个检测框只能占一个栏位，中心落在已填栏位内的多余框按重复签名处理；
  3. 签名框与所属栏位的交集不足 50% -> slot_mismatch_roles（偏离超过 50%）；
     没分到任何栏位的检测框 -> extra；
  4. required=true 的栏位没有检测框 -> missing_roles。

后续若需要支持模板栏位重叠/复杂版式，可把这里的贪心替换为匈牙利算法，
上层接口（run 的输入输出）保持不变。
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
from math import hypot

from .position import TemplateStore, _expand, box_overlap_ratio, point_in_box
from .schema import (
    ROLE_TEXT,
    Detection,
    ExtraSignature,
    MultiSignResult,
    SlotResult,
)


def filter_boxes_in_slots(
    detections: Sequence[Detection],
    slots: Sequence[tuple[float, float, float, float]],
    min_overlap: float = 0.5,
) -> list[Detection]:
    """移除落在指定签名栏内的检测框（用于屏蔽未启用角色，如司机栏）。"""
    if not slots or not detections:
        return list(detections)
    return [
        det for det in detections
        if not any(
            point_in_box(det.center, slot)
            or box_overlap_ratio(det.box, slot) >= min_overlap
            for slot in slots
        )
    ]


class MultiSignValidator:
    """多签名栏核验器（模板驱动，复用现有质量评分器）。"""

    def __init__(
        self,
        store: TemplateStore,
        margin: float = 0.02,
        min_overlap: float = 0.5,
        require_center: bool = True,
        relaxed_position: bool = True,
    ) -> None:
        self.store = store
        self.margin = margin
        self.min_overlap = min_overlap
        self.require_center = require_center
        # 多签模式默认不做严格位置门控：栏位只用于区分客户/司机角色，
        # 签名稍微偏移仍可归到最近的空栏；空白位置/重复签名另有判据。
        self.relaxed_position = relaxed_position

    def is_multi(self, template: str | None) -> bool:
        return self.store.is_multi(template)

    @staticmethod
    def _role_label(role: str) -> str:
        return ROLE_TEXT.get(role, role)

    def _assign(
        self,
        detections: Sequence[Detection],
        expanded_slots: list[tuple[float, float, float, float]],
        relaxed: bool = False,
    ) -> tuple[dict[int, int], dict[int, float], list[Detection]]:
        """返回 slot_idx -> det_idx、slot_idx -> overlap、未分配检测框。"""
        pairs: list[tuple[float, int, int, float]] = []
        for di, det in enumerate(detections):
            for si, slot in enumerate(expanded_slots):
                overlap = box_overlap_ratio(det.box, slot)
                center_hit = point_in_box(det.center, slot)
                valid = center_hit or overlap >= self.min_overlap
                if not valid:
                    continue
                # 中心命中优先，其次看重叠比例；同分时按检测索引稳定排序。
                score = (1.0 if center_hit else 0.0) + overlap
                pairs.append((score, di, si, overlap))

        # 一对一贪心：先匹配分数最高的一对。
        pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
        used_det: set[int] = set()
        used_slot: set[int] = set()
        slot_to_det: dict[int, int] = {}
        slot_overlap: dict[int, float] = {}
        for _score, di, si, ov in pairs:
            if di in used_det or si in used_slot:
                continue
            used_det.add(di)
            used_slot.add(si)
            slot_to_det[si] = di
            slot_overlap[si] = ov

        # 多签模式：如果某个空栏附近还有未分配签名，允许按"离栏位最近"补齐，
        # 但中心已落在其他已填栏位内的框仍按重复签名处理，不拿去填别的栏。
        if relaxed:
            filled_slot = set(slot_to_det)
            candidates: list[tuple[float, int, int]] = []
            for di, det in enumerate(detections):
                if di in used_det:
                    continue
                if any(point_in_box(det.center, expanded_slots[si]) for si in filled_slot):
                    continue
                for si, slot in enumerate(expanded_slots):
                    if si in used_slot:
                        continue
                    # 到矩形边缘的距离（矩形内为 0）
                    dx = max(slot[0] - det.center[0], 0.0, det.center[0] - slot[2])
                    dy = max(slot[1] - det.center[1], 0.0, det.center[1] - slot[3])
                    dist = hypot(dx, dy)
                    # 不再用距离限制丢弃签名；先归到最近空栏，再用重叠率判断
                    # 是否属于"偏离超过 50%"（见 run 中的 position_ok）。
                    candidates.append((dist, di, si))
            candidates.sort(key=lambda x: (x[0], x[1], x[2]))
            for dist, di, si in candidates:
                if di in used_det or si in used_slot:
                    continue
                used_det.add(di)
                used_slot.add(si)
                slot_to_det[si] = di
                slot_overlap[si] = box_overlap_ratio(detections[di].box, expanded_slots[si])

        unmatched = [d for i, d in enumerate(detections) if i not in used_det]
        return slot_to_det, slot_overlap, unmatched

    def run(
        self,
        img: np.ndarray,
        detections: Sequence[Detection],
        template: str | None,
        shape: tuple[int, int],
        grader: Any,
        pad_ratios=None,
        enhanced: bool = False,
        active_roles: Sequence[str] | None = None,
        ignore_unmatched: bool = False,
    ) -> MultiSignResult:
        """执行多签核验。shape = (h, w)。"""
        t0 = time.perf_counter()
        h, w = shape
        tname, metas = self.store.get_slot_meta(template, w, h)
        if tname is None or not metas:
            return MultiSignResult(
                enabled=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0
            )
        allowed = set(active_roles) if active_roles else None
        if allowed is not None:
            inactive_rects = [m["rect"] for m in metas if m["role"] not in allowed]
            metas = [m for m in metas if m["role"] in allowed]
            if inactive_rects:
                detections = filter_boxes_in_slots(
                    detections, inactive_rects, self.min_overlap)
            if not metas:
                return MultiSignResult(
                    enabled=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0
                )

        expanded = [_expand(m["rect"], self.margin, w, h) for m in metas]
        slot_to_det, slot_overlaps, unmatched = self._assign(
            detections, expanded, relaxed=self.relaxed_position
        )

        slots: list[SlotResult] = []
        for si, meta in enumerate(metas):
            role = str(meta["role"])
            slot = SlotResult(
                index=si,
                role=role,
                role_label=self._role_label(role),
                required=bool(meta["required"]),
                rect=meta["rect"],
            )
            di = slot_to_det.get(si)
            if di is not None:
                det = detections[di]
                slot.signed = True
                slot.overlap = float(slot_overlaps.get(si, 0.0))
                # 多签模式不再走独立的 stage2 位置阶段，但栏位匹配仍要求
                # "签名框至少 50% 落在该栏位内"；不足 50% 视为不匹配。
                slot.position_ok = slot.overlap >= self.min_overlap
                slot.box = det.box
                slot.det_score = float(det.score)
                slot.quality = grader.grade_box(
                    img, det.box, pad_ratios=pad_ratios, enhanced=enhanced)
            else:
                slot.signed = False
                slot.reason = "缺签" if slot.required else "未签（非必填）"
            slots.append(slot)

        extras: list[ExtraSignature] = []
        for det in ([] if ignore_unmatched else unmatched):
            hit: tuple[int, float] | None = None
            for si, rect in enumerate(expanded):
                if point_in_box(det.center, rect):
                    ov = box_overlap_ratio(det.box, rect)
                    if hit is None or ov > hit[1]:
                        hit = (si, ov)
            if hit is not None:
                extras.append(ExtraSignature(
                    box=det.box, score=float(det.score),
                    kind="duplicate", slot_index=hit[0],
                    reason="该栏位已有签名，检测框为重复签名",
                ))
            else:
                extras.append(ExtraSignature(
                    box=det.box, score=float(det.score),
                    kind="out_of_slot", reason="签名框不在任何签名栏内",
                ))

        required_slots = [s for s in slots if s.required]
        missing = [s.role for s in required_slots if not s.signed]
        mismatch = [s.role for s in slots if s.signed and not s.position_ok]
        fail_roles = [s.role for s in slots if s.signed and s.quality_fail]
        uncertain_roles = [s.role for s in slots if s.signed and s.quality_uncertain]
        return MultiSignResult(
            enabled=True,
            template=tname,
            slots=slots,
            extras=extras,
            n_required=len(required_slots),
            n_signed_required=sum(1 for s in required_slots if s.signed),
            missing_roles=missing,
            slot_mismatch_roles=mismatch,
            quality_fail_roles=fail_roles,
            quality_uncertain_roles=uncertain_roles,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


def select_multi_template(
    store: TemplateStore,
    detections: Sequence[Detection],
    shape: tuple[int, int],
    margin: float = 0.02,
    min_overlap: float = 0.5,
    require_center: bool = True,
) -> str | None:
    """auto 模式下，为多签名检测结果选择一个能填满全部必填栏的多栏模板。

    只在检测到至少 2 个签名时才可能返回模板；如果所有多栏模板都不能让
    必填栏全部有签名，则返回 None，让上层回退原来的单签 auto 逻辑。
    这不会改变单签图片的模板选择。
    """
    if len(detections) < 2:
        return None
    h, w = shape
    best_name: str | None = None
    best_key: tuple[int, int, float] | None = None
    validator = MultiSignValidator(
        store, margin=margin, min_overlap=min_overlap, require_center=require_center
    )
    for name in sorted(store.templates):
        if not store.is_multi(name):
            continue
        # dual_sign 是旧的宽松通用模板，自动模式不使用；只在显式指定时生效。
        if name == "dual_sign":
            continue
        tname, metas = store.get_slot_meta(name, w, h)
        if not tname or not metas:
            continue
        expanded = [_expand(m["rect"], margin, w, h) for m in metas]
        # auto 选模板时仍用严格匹配，避免两个签名被"就近"塞进任意双签模板。
        slot_to_det, overlaps, _ = validator._assign(detections, expanded, relaxed=False)
        required_idx = [i for i, m in enumerate(metas) if m["required"]]
        if not required_idx or not all(i in slot_to_det for i in required_idx):
            continue
        key = (len(required_idx), len(slot_to_det), sum(overlaps.values()))
        if best_key is None or key > best_key:
            best_name, best_key = tname, key
    return best_name


__all__ = ["MultiSignValidator", "filter_boxes_in_slots", "select_multi_template"]
