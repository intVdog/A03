"""多方会签（客户 + 司机等多签名栏）核验。

职责边界：
  * 只做"模板栏位 <-> 检测框"的分配、每个栏位单独质量评分和栏位级汇总；
  * 不改变检测器，也不依赖 OCR/姓名识别。谁是客户、谁是司机由模板栏位决定；
  * 单签字模板不走本模块，保持原 pipeline 的行为。

分配规则（一对一）：
  1. 检测框中心落入扩展后的栏位，或与栏位交集足够大，才视为可分配；
  2. 按匹配分数从高到低贪心分配，一个检测框只能占一个栏位；
  3. 没分到栏位的检测框：落在已填栏位内 -> 重复签；否则 -> 栏外签名；
  4. required=true 的栏位没有检测框 -> missing_roles。

后续若需要支持模板栏位重叠/复杂版式，可把这里的贪心替换为匈牙利算法，
上层接口（run 的输入输出）保持不变。
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from .position import TemplateStore, _expand, box_overlap_ratio, point_in_box
from .schema import (
    ROLE_TEXT,
    Detection,
    ExtraSignature,
    MultiSignResult,
    SlotResult,
)


class MultiSignValidator:
    """多签名栏核验器（模板驱动，复用现有质量评分器）。"""

    def __init__(
        self,
        store: TemplateStore,
        margin: float = 0.02,
        min_overlap: float = 0.5,
        require_center: bool = True,
    ) -> None:
        self.store = store
        self.margin = margin
        self.min_overlap = min_overlap
        self.require_center = require_center

    def is_multi(self, template: str | None) -> bool:
        return self.store.is_multi(template)

    @staticmethod
    def _role_label(role: str) -> str:
        return ROLE_TEXT.get(role, role)

    def _assign(
        self,
        detections: Sequence[Detection],
        expanded_slots: list[tuple[float, float, float, float]],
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
        unmatched = [d for i, d in enumerate(detections) if i not in used_det]
        return slot_to_det, slot_overlap, unmatched

    def run(
        self,
        img: np.ndarray,
        detections: Sequence[Detection],
        template: str | None,
        shape: tuple[int, int],
        grader: Any,
    ) -> MultiSignResult:
        """执行多签核验。shape = (h, w)。"""
        t0 = time.perf_counter()
        h, w = shape
        tname, metas = self.store.get_slot_meta(template, w, h)
        if tname is None or not metas:
            return MultiSignResult(
                enabled=False, elapsed_ms=(time.perf_counter() - t0) * 1000.0
            )

        expanded = [_expand(m["rect"], self.margin, w, h) for m in metas]
        slot_to_det, slot_overlaps, unmatched = self._assign(detections, expanded)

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
                slot.position_ok = True
                slot.overlap = float(slot_overlaps.get(si, 0.0))
                slot.box = det.box
                slot.det_score = float(det.score)
                slot.quality = grader.grade_box(img, det.box)
            else:
                slot.signed = False
                slot.reason = "缺签" if slot.required else "未签（非必填）"
            slots.append(slot)

        extras: list[ExtraSignature] = []
        for det in unmatched:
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
        tname, metas = store.get_slot_meta(name, w, h)
        if not tname or not metas:
            continue
        expanded = [_expand(m["rect"], margin, w, h) for m in metas]
        slot_to_det, overlaps, _ = validator._assign(detections, expanded)
        required_idx = [i for i, m in enumerate(metas) if m["required"]]
        if not required_idx or not all(i in slot_to_det for i in required_idx):
            continue
        key = (len(required_idx), len(slot_to_det), sum(overlaps.values()))
        if best_key is None or key > best_key:
            best_name, best_key = tname, key
    return best_name


__all__ = ["MultiSignValidator", "select_multi_template"]
