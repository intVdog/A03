"""阶段2：签名栏 ROI 位置校验（确定性规则，零训练成本）。

"位置不对"是版面属性 —— 检测置信度和图像质量指标都回答不了，必须引入空间约束。
两条可替换路径：

1. `TemplatePositionChecker`：模板固定时，为每个模板手工标注签名栏相对坐标。
   确定性最高，应作为第一优先级。
2. `LayoutPositionChecker`：模板不固定时，用表格线检测 + 形态学修补得到候选单元格，
   取签名行所在的面积最小单元格作为参考区域。准确率不需要 100%，只提供空间约束信号。

二者统一接口，可通过配置 `position.method` 切换；任一不可用时降级为 skipped，
即"不做位置校验，只输出检测和质量结果"。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from .schema import Box, Detection, Stage2Result

SlotRect = tuple[float, float, float, float]  # 归一化 (x1, y1, x2, y2)


def _iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _expand(rect: Box, margin: float, w: int, h: int) -> Box:
    """按图像尺寸比例外扩矩形（负值收缩）。"""
    dx, dy = margin * w, margin * h
    return (
        max(0.0, rect[0] - dx),
        max(0.0, rect[1] - dy),
        min(float(w), rect[2] + dx),
        min(float(h), rect[3] + dy),
    )


def box_overlap_ratio(det: Box, ref: Box) -> float:
    """交集面积 / 检测框面积 —— 衡量"签名有多少落在签名栏内"。"""
    ix1, iy1 = max(det[0], ref[0]), max(det[1], ref[1])
    ix2, iy2 = min(det[2], ref[2]), min(det[3], ref[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    det_area = max(1e-6, (det[2] - det[0]) * (det[3] - det[1]))
    return float(min(1.0, inter / det_area))


def point_in_box(pt: tuple[float, float], box: Box) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


class TemplateStore:
    """签名栏模板库（归一化坐标，与图像分辨率解耦）。"""

    def __init__(self, path: str | Path | None = None, templates: dict | None = None) -> None:
        self.templates: dict[str, list[SlotRect]] = {}
        self.roles: dict[str, list[str]] = {}
        self.required: dict[str, list[bool]] = {}
        self.qr_meta: dict[str, tuple[tuple[float, float, float, float], int]] = {}
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            for name, spec in (data.get("templates") or {}).items():
                slots = spec.get("slots", spec) if isinstance(spec, dict) else spec
                slot_list = [tuple(float(v) for v in s) for s in slots]
                self.templates[name] = slot_list
                self._set_meta(name, slot_list, spec)
        if templates:
            for k, v in templates.items():
                slot_list = [tuple(s) for s in v]
                self.templates[k] = slot_list
                self._set_meta(k, slot_list, None)
        if not self.templates:
            self.templates["default"] = [(0.45, 0.62, 0.97, 0.86)]
            self.roles["default"] = ["signature"]
            self.required["default"] = [True]

    def _set_meta(self, name: str, slots: list[SlotRect], spec: object) -> None:
        n = len(slots)
        roles = ["signature"] * n
        required = [True] * n
        if isinstance(spec, dict):
            raw_roles = spec.get("roles")
            raw_required = spec.get("required")
            if isinstance(raw_roles, (list, tuple)):
                values = [str(v) for v in raw_roles]
                if len(values) == n:
                    roles = values
            elif isinstance(raw_roles, str) and n == 1:
                roles = [raw_roles]
            if isinstance(raw_required, (list, tuple)):
                values = [bool(v) for v in raw_required]
                if len(values) == n:
                    required = values
            elif isinstance(raw_required, bool) and n == 1:
                required = [raw_required]
        self.roles[name] = roles
        self.required[name] = required
        if isinstance(spec, dict):
            raw_qr = spec.get("qr_square")
            raw_side = spec.get("qr_side")
            try:
                if isinstance(raw_qr, (list, tuple)) and len(raw_qr) == 4 and raw_side:
                    qr = tuple(float(v) for v in raw_qr)
                    side = int(raw_side)
                    if qr[0] < qr[2] and qr[1] < qr[3] and side > 0:
                        self.qr_meta[name] = (qr, side)
            except (TypeError, ValueError):
                pass

    def get_qr_meta(self, name: str | None) -> tuple[tuple[float, float, float, float], int] | None:
        if not name:
            return None
        return self.qr_meta.get(name)

    def is_multi(self, name: str | None) -> bool:
        if not name or name not in self.templates:
            return False
        return len(self.templates[name]) > 1

    def get_slot_meta(self, name: str | None, w: int, h: int):
        tname, slots = self.get(name)
        if tname is None or slots is None:
            return None, None
        roles = self.roles.get(tname, ["signature"] * len(slots))
        required = self.required.get(tname, [True] * len(slots))
        metas = []
        for i, s in enumerate(slots):
            metas.append({
                "index": i,
                "rect": (s[0] * w, s[1] * h, s[2] * w, s[3] * h),
                "role": roles[i] if i < len(roles) else "signature",
                "required": required[i] if i < len(required) else True,
            })
        return tname, metas

    def get(self, name: str | None) -> tuple[str, list[SlotRect]] | tuple[None, None]:
        if name and name in self.templates:
            return name, self.templates[name]
        if name is None and len(self.templates) == 1:
            k = next(iter(self.templates))
            return k, self.templates[k]
        if "default" in self.templates:
            return "default", self.templates["default"]
        return None, None

    def resolve(self, name: str | None, w: int, h: int) -> tuple[str, list[Box]] | tuple[None, None]:
        tname, slots = self.get(name)
        if tname is None or slots is None:
            return None, None
        return tname, [(s[0] * w, s[1] * h, s[2] * w, s[3] * h) for s in slots]


class TemplatePositionChecker:
    """基于预定义模板的位置校验。"""

    def __init__(
        self,
        store: TemplateStore,
        margin: float = 0.02,
        min_overlap: float = 0.5,
        require_center: bool = True,
    ) -> None:
        self.store = store
        self.margin = margin          # 宽松画框：比实际签名栏稍大，降低误判
        self.min_overlap = min_overlap
        self.require_center = require_center

    def check(self, det: Detection, template: str | None, shape: tuple[int, int]) -> Stage2Result:
        t0 = time.perf_counter()
        h, w = shape
        name, slots = self.store.resolve(template, w, h)
        if name is None or slots is None:
            return Stage2Result(status="skipped", reason="未配置签名栏模板", method="template")

        best_overlap = 0.0
        center_hit = False
        best_slot: Box | None = None
        for slot in slots:
            slot = _expand(slot, self.margin, w, h)
            ov = box_overlap_ratio(det.box, slot)
            if ov > best_overlap:
                best_overlap, best_slot = ov, slot
            if point_in_box(det.center, slot):
                center_hit = True
                best_slot = slot

        ok = center_hit if self.require_center else best_overlap >= self.min_overlap
        if self.require_center and not center_hit:
            ok = best_overlap >= self.min_overlap

        status = "pass" if ok else "fail"
        reason = "" if ok else "检测框中心/主体不在签名栏 ROI 内"
        # 即使位置判为不通过，也保留最接近的候选/模板签名栏作为“展示框”。
        # 框只用于界面叠加和标注，是否通过仍由 status 决定，不会被这张展示框
        # 改写为通过；修复了位置失败时 slot=null 导致签名栏完全不可见的问题。
        display_slot = best_slot if best_slot is not None else (slots[0] if slots else None)
        return Stage2Result(
            status=status,
            reason=reason,
            center_in_slot=center_hit,
            overlap=best_overlap,
            slot=display_slot,
            template=name,
            method="template",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class LayoutPositionChecker:
    """备选：版面分析辅助定位签名栏（霍夫直线 + 形态学修补 -> 候选单元格）。

    定位流程：
      1. 二值化后分别用水平/垂直结构元做形态学开运算，修补表格线断连；
      2. 霍夫变换提取长直线，合并共线线段；
      3. 由直线交点/轮廓得到候选单元格；
      4. 按尺寸、长宽比、版面先验（偏下、偏右）筛选，取面积最小的若干个作为签名栏候选。
    """

    def __init__(
        self,
        min_cell_area_ratio: float = 0.005,
        max_cell_area_ratio: float = 0.25,
        min_aspect: float = 1.2,
        topk: int = 5,
        min_overlap: float = 0.5,
        lower_bias: float = 0.40,
    ) -> None:
        self.min_cell_area_ratio = min_cell_area_ratio
        self.max_cell_area_ratio = max_cell_area_ratio
        self.min_aspect = min_aspect
        self.topk = topk
        self.min_overlap = min_overlap
        self.lower_bias = lower_bias

    def candidate_slots(self, img: np.ndarray, topk: int | None = None) -> list[Box]:
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        # 自适应二值化，抗光照不均
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15
        )
        # 形态学修补断连的表格线
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 40), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 40)))
        horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk, iterations=1)
        vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk, iterations=1)
        lines = cv2.add(horiz, vert)
        lines = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1)

        # 霍夫直线（用于验证券商线是否存在；单元格由 lines 掩码的连通域给出）
        _ = cv2.HoughLinesP(
            horiz, 1, np.pi / 180, threshold=80, minLineLength=int(w * 0.15), maxLineGap=10
        )

        grid = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        inv = cv2.bitwise_not(grid)
        n, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

        img_area = float(h * w)
        cands: list[tuple[float, Box]] = []
        for i in range(1, n):
            x, y, cw, ch, area = stats[i]
            if cw < w * 0.08 or ch < h * 0.03:
                continue
            ratio = area / img_area
            if not (self.min_cell_area_ratio <= ratio <= self.max_cell_area_ratio):
                continue
            if cw / max(1, ch) < self.min_aspect:
                continue
            cy = (y + ch / 2) / h
            if cy < self.lower_bias:  # 只保留版面下半部分
                continue
            # 先验打分：越靠下、越靠右、面积越小，越可能是签名栏
            prior = 0.5 * cy + 0.2 * ((x + cw / 2) / w) - 0.3 * min(ratio / self.max_cell_area_ratio, 1.0)
            cands.append((prior, (float(x), float(y), float(x + cw), float(y + ch))))

        cands.sort(key=lambda t: t[0], reverse=True)
        slots = [b for _, b in cands[: (self.topk if topk is None else int(topk))]]
        if not slots:
            # 兜底：整页下半部分
            slots = [(0.0, h * self.lower_bias, float(w), float(h))]
        return slots

    def check(self, det: Detection, img: np.ndarray) -> Stage2Result:
        t0 = time.perf_counter()
        try:
            slots = self.candidate_slots(img)
        except Exception as exc:  # noqa: BLE001
            return Stage2Result(
                status="skipped", reason=f"版面分析失败: {exc}", method="layout"
            )
        best_ov, best_slot, center_hit = 0.0, None, False
        for slot in slots:
            ov = box_overlap_ratio(det.box, slot)
            if ov > best_ov:
                best_ov, best_slot = ov, slot
            if point_in_box(det.center, slot):
                center_hit = True
                best_slot = slot
        ok = center_hit or best_ov >= self.min_overlap
        # 与模板校验一致：位置失败时仍给出最近的候选签名栏用于展示。
        display_slot = best_slot if best_slot is not None else (slots[0] if slots else None)
        return Stage2Result(
            status="pass" if ok else "fail",
            reason="" if ok else "签名不在任何候选签名栏单元格内",
            center_in_slot=center_hit,
            overlap=best_ov,
            slot=display_slot,
            template="auto",
            method="layout",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class PositionValidator:
    """位置校验总入口：method = template | layout | none。"""

    def __init__(
        self,
        method: str = "template",
        template_path: str | Path | None = None,
        templates: dict | None = None,
        margin: float = 0.02,
        min_overlap: float = 0.5,
        require_center: bool = True,
        layout_kwargs: dict | None = None,
        auto_min_iou: float = 0.9,
    ) -> None:
        self.method = method
        self.auto_min_iou = auto_min_iou
        self.template_checker = TemplatePositionChecker(
            TemplateStore(template_path, templates),
            margin=margin,
            min_overlap=min_overlap,
            require_center=require_center,
        )
        self.layout_checker = LayoutPositionChecker(**(layout_kwargs or {}))

    def check(
        self,
        det: Detection | None,
        template: str | None = None,
        shape: tuple[int, int] | None = None,
        img: np.ndarray | None = None,
    ) -> Stage2Result:
        if det is None:
            return Stage2Result(status="fail", reason="无检测框，位置校验不适用", method=self.method)
        if self.method == "none":
            return Stage2Result(status="skipped", reason="位置校验已关闭", method="none")
        if self.method == "layout":
            if img is None:
                return Stage2Result(status="skipped", reason="缺少图像，无法做版面分析", method="layout")
            return self.layout_checker.check(det, img)
        if template == "auto":
            template = self._auto_template(img)
        if shape is None:
            return Stage2Result(status="skipped", reason="缺少图像尺寸", method="template")
        return self.template_checker.check(det, template, shape)

    def _auto_template(self, img: np.ndarray | None) -> str:
        """用版面分析的候选单元格去匹配模板库，命中足够高才采用，否则回退 default。

        只用于"模板未知/新版式"场景：识别的是页面上的签收栏，而不是检测框，
        所以不会破坏位置校验的独立性。自动匹配前会把图缩到 1100px 以降低耗时。
        """
        if img is None:
            return "default"
        h, w = img.shape[:2]
        scale = min(1.0, 1100.0 / float(max(h, w)))
        small = img if scale >= 1.0 else cv2.resize(
            img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        try:
            cands = self.layout_checker.candidate_slots(small)
        except Exception:  # noqa: BLE001
            return "default"
        if not cands:
            return "default"
        sh, sw = small.shape[:2]
        best_name, best = "default", 0.0
        for name, slots in self.template_checker.store.templates.items():
            if name == "default":
                continue
            if self.template_checker.store.is_multi(name):
                continue
            for s in slots:
                for c in cands:
                    v = _iou((c[0] / sw, c[1] / sh, c[2] / sw, c[3] / sh), s)
                    if v > best:
                        best, best_name = v, name
        return best_name if best >= self.auto_min_iou else "default"

    def layout_multi_template(
        self,
        img: np.ndarray | None,
        min_iou: float = 0.75,
        topk: int = 12,
    ) -> str | None:
        """根据印刷版面中的多个签名框选择多签模板。

        与只看检测签名的 ``select_multi_template`` 不同：即使只签了一栏，只要
        版面上能同时找到模板全部必填签名栏对应的印刷框，也能确定多签模板，
        从而正确应用角色过滤（当前只审核客户签收）。
        """
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = min(1.0, 1100.0 / float(max(h, w)))
        small = img if scale >= 1.0 else cv2.resize(
            img, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA)
        try:
            cands = self.layout_checker.candidate_slots(small, topk=topk)
        except Exception:  # noqa: BLE001
            return None
        if not cands:
            return None
        sh, sw = small.shape[:2]
        cand_norm = [(c[0] / sw, c[1] / sh, c[2] / sw, c[3] / sh) for c in cands]
        store = self.template_checker.store
        best_name: str | None = None
        best_score = 0.0
        for name, slots in store.templates.items():
            if not store.is_multi(name) or name == "dual_sign" or name.startswith("camera_"):
                continue
            required = [i for i, ok in enumerate(store.required.get(name, [])) if ok]
            if not required:
                continue
            edges: list[tuple[float, int, int]] = []
            for si in required:
                for ci, cand in enumerate(cand_norm):
                    iou = _iou(slots[si], cand)
                    if iou >= min_iou:
                        edges.append((iou, si, ci))
            edges.sort(key=lambda x: x[0], reverse=True)
            assigned: dict[int, float] = {}
            used_cands: set[int] = set()
            for iou, si, ci in edges:
                if si in assigned or ci in used_cands:
                    continue
                assigned[si] = iou
                used_cands.add(ci)
            if len(assigned) != len(required):
                continue
            score = sum(assigned.values())
            if score > best_score:
                best_name, best_score = name, score
        return best_name

    def auto_multi_template(
        self,
        img: np.ndarray | None,
        min_iou: float = 0.25,
        exclude: tuple[str, ...] = ("dual_sign",),
    ) -> str | None:
        if img is None:
            return None
        h, w = img.shape[:2]
        scale = min(1.0, 1100.0 / float(max(h, w)))
        small = img if scale >= 1.0 else cv2.resize(
            img, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        try:
            cands = self.layout_checker.candidate_slots(small)
        except Exception:  # noqa: BLE001
            return None
        if not cands:
            return None
        sh, sw = small.shape[:2]
        store = self.template_checker.store
        best_name: str | None = None
        best = 0.0
        for name, slots in store.templates.items():
            if not store.is_multi(name) or name in exclude:
                continue
            for s in slots:
                for c in cands:
                    v = _iou((c[0] / sw, c[1] / sh, c[2] / sw, c[3] / sh), s)
                    if v > best:
                        best, best_name = v, name
        return best_name if best >= min_iou else None
