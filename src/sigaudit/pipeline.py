"""级联编排：把四个可替换的层串成一条审核流水线。

    image ──> Detector(阶段1) ──> PositionValidator(阶段2) ──> QualityGrader(阶段3) ──> DecisionMaker
                     │                     │                        │                    │
                 可换权重              可换规则/版面分析          可换规则/MobileNet       可换策略

每一层单独计时、单独产出 dataclass，因此任意一层都可以被单独替换或单独评测：
    pipeline.detector   = SignatureDetector(weights="weights/yolov11n.pt")
    pipeline.grader.mode = "rule"      # 关掉 MobileNet，只跑传统指标
    pipeline.position.method = "none"  # 关掉位置校验
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .calibration import calibrate_score, load_calibrator
from .capture import (find_document_quad, image_checks,
                      map_result_to_source, warp_document)
from .classifier import QualityGrader
from .config import PipelineConfig
from .decision import DecisionMaker, DecisionResult, derive_category
from .detector import SignatureDetector, _load_image
from .enhance import LowLightEnhancer
from .position import PositionValidator, point_in_box
from .llm import LLMReviewer
from .multisign import (MultiSignValidator, filter_boxes_in_slots,
                        select_multi_template)
from .provenance import (ProvenanceChecker, detect_qr_geometry, probe_qr,
                         render_qr)
from .schema import AuditResult, ProvenanceResult, Stage2Result
from .utils import annotate, imread_unicode, imwrite_unicode, summarize, write_csv


def _filter_qr_detections(stage1, bbox) -> None:
    """命中防伪码时过滤掉二维码纹理误检（保持 Stage1Result 的 best/detections 一致）。"""
    if not bbox or not stage1.detections:
        return
    qx1, qy1, qx2, qy2 = bbox
    kept = []
    for det in stage1.detections:
        cx, cy = det.center
        inside_center = qx1 <= cx <= qx2 and qy1 <= cy <= qy2
        ix1, iy1 = max(det.box[0], qx1), max(det.box[1], qy1)
        ix2, iy2 = min(det.box[2], qx2), min(det.box[3], qy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        det_area = max(1e-6, (det.box[2] - det.box[0]) * (det.box[3] - det.box[1]))
        if inside_center or inter / det_area > 0.5:
            continue
        kept.append(det)
    if len(kept) != len(stage1.detections):
        stage1.detections = kept
        stage1.best = max(kept, key=lambda d: d.score) if kept else None
        stage1.has_signature = bool(kept)


class SignatureAuditPipeline:
    """完整的签名审核级联。"""

    def __init__(
        self,
        cfg: PipelineConfig | None = None,
        detector: SignatureDetector | None = None,
        position: PositionValidator | None = None,
        grader: QualityGrader | None = None,
        decision: DecisionMaker | None = None,
    ) -> None:
        self.cfg = cfg or PipelineConfig()
        # 低光增强只在这里做一次，检测/防伪/位置/质量共用同一视角，避免重复处理
        self._enhancer = LowLightEnhancer(self.cfg.enhance)
        self._detector = detector
        self._position = position
        self._position_layout = None
        self._position_none = None
        self._grader = grader
        self._provenance = None
        self._llm = None
        # 置信度校准：检测分数已校准，决策阈值仍以原始模型分数配置，
        # 这里把阈值映射到校准空间，保证"低置信转人工"的判定点不变。
        self._calibrator = load_calibrator(self.cfg.detector.calibration)
        if decision is None:
            policy = self.cfg.decision
            if self._calibrator:
                policy = replace(
                    policy,
                    min_det_score=calibrate_score(policy.min_det_score, self._calibrator),
                    manual_below_score=calibrate_score(policy.manual_below_score, self._calibrator),
                )
            decision = DecisionMaker(policy)
        self._decision = decision

    # -------------------------------------------------- 延迟构建（便于替换）
    @property
    def detector(self) -> SignatureDetector:
        if self._detector is None:
            d = self.cfg.detector
            self._detector = SignatureDetector(
                weights=d.weights,
                conf=d.conf,
                iou=d.iou,
                imgsz=d.imgsz,
                device=d.device,
                use_sahi=d.use_sahi,
                sahi_min_side=d.sahi_min_side,
                fallback_below=d.fallback_below,
                enhance_below=d.enhance_below,
                calibration=d.calibration,
                slice_wh=tuple(d.slice_wh) if d.slice_wh else None,  # type: ignore[arg-type]
                overlap=d.overlap,
                batch_slices=d.batch_slices,
                max_det=d.max_det,
                min_area=d.min_area,
                backend=d.backend,
                enhance=self.cfg.enhance,
            )
        return self._detector

    @detector.setter
    def detector(self, value: SignatureDetector) -> None:
        self._detector = value

    def _build_position(self, method: str) -> PositionValidator:
        p = self.cfg.position
        return PositionValidator(
            method=method,
            template_path=p.templates_path,
            margin=p.margin,
            min_overlap=p.min_overlap,
            require_center=p.require_center,
            auto_min_iou=p.auto_min_iou,
            layout_kwargs=p.layout,
        )

    @property
    def position(self) -> PositionValidator:
        if self._position is None:
            self._position = self._build_position(self.cfg.position.method)
        return self._position

    def _position_for(self, method: str | None) -> PositionValidator:
        """按请求临时切换位置校验方式（摄像头特写模式用 layout）。"""
        if not method or method == self.position.method:
            return self.position
        if method == "layout":
            if self._position_layout is None:
                self._position_layout = self._build_position("layout")
            return self._position_layout
        if method == "none":
            if self._position_none is None:
                self._position_none = self._build_position("none")
            return self._position_none
        return self.position

    @position.setter
    def position(self, value: PositionValidator) -> None:
        self._position = value

    @property
    def grader(self) -> QualityGrader:
        if self._grader is None:
            q = self.cfg.quality
            self._grader = QualityGrader(
                mode=q.mode,
                checkpoint=q.checkpoint,
                rule_thresholds=q.rule,
                device=q.device,
                pad_ratio=q.pad_ratio,
                enhanced_clarity_hi=q.enhanced_clarity_hi,
                model_thresholds=q.thresholds,
            )
        return self._grader

    @grader.setter
    def grader(self, value: QualityGrader) -> None:
        self._grader = value

    @property
    def provenance(self) -> ProvenanceChecker:
        if self._provenance is None:
            p = self.cfg.provenance
            self._provenance = ProvenanceChecker(
                key_path=p.key_path, registry_path=p.registry, max_age_days=p.max_age_days)
        return self._provenance

    @property
    def llm(self) -> LLMReviewer:
        if self._llm is None:
            self._llm = LLMReviewer(self.cfg.llm)
        return self._llm

    @property
    def decision(self) -> DecisionMaker:
        return self._decision

    @staticmethod
    def _normalize_enhance_mode(value: str | None) -> str:
        raw = str(value or "").strip().lower()
        raw = {"1": "always", "true": "always", "yes": "always", "on": "always",
               "0": "off", "false": "off", "no": "off"}.get(raw, raw)
        return raw if raw in ("auto", "always", "off") else ""

    def _enhancer_for_mode(self, mode: str | None):
        wanted = self._normalize_enhance_mode(mode) or self._normalize_enhance_mode(
            self.cfg.enhance.mode) or "auto"
        if wanted == self._normalize_enhance_mode(self.cfg.enhance.mode):
            return self._enhancer, wanted
        return LowLightEnhancer(replace(self.cfg.enhance, mode=wanted)), wanted

    # -------------------------------------------------------------- 单张审核
    def run(
        self,
        image: str | Path | np.ndarray,
        template: str | None = None,
        image_name: str | None = None,
        position_method: str | None = None,
        rectify: bool = False,
        closeup: bool = False,
        hint_box: tuple[float, float, float, float] | None = None,
        enhance_mode: str | None = None,
        order_guard: Callable[[AuditResult], dict[str, Any]] | None = None,
    ) -> AuditResult:
        t0 = time.perf_counter()
        if closeup:
            position_method = "none"  # 签名栏特写没有整页版面，不做整页位置校验
        result = AuditResult(image=image_name or (str(image) if not isinstance(image, np.ndarray) else "<ndarray>"))

        try:
            img = _load_image(image)
        except Exception as exc:  # noqa: BLE001
            result.error = f"读图失败: {exc}"
            result.decision.reasons = ["read_error"]
            result.category, result.category_detail = "待人工", "读图失败"
            result.total_ms = (time.perf_counter() - t0) * 1000.0
            return result

        enhancer, enhance_mode_used = self._enhancer_for_mode(enhance_mode)
        img, enhance_info = enhancer(img)
        enhance_info = {**enhance_info, "mode": enhance_mode_used}
        pre_enhanced = bool(enhance_info.get("applied"))
        h, w = img.shape[:2]
        work = img
        inv_h = None
        preprocess = {"rectified": False}
        if rectify and not closeup:
            doc = find_document_quad(img)
            if doc is not None:
                work, _h, winfo = warp_document(img, doc.quad)
                inv_h = winfo.get("_inv")
                preprocess = {
                    "rectified": True,
                    "document": {
                        "quad": winfo.get("quad"),
                        "area_ratio": round(float(doc.area_ratio), 4),
                        "background_contrast": round(float(doc.background_contrast), 2),
                    },
                    "source": {"width": w, "height": h},
                    "warped": {"width": winfo.get("width"), "height": winfo.get("height")},
                }
            else:
                preprocess = {"rectified": False,
                              "reason": "未找到有明显背景的纸张边缘，保持原图"}
        result.preprocess = preprocess
        result.preprocess["enhance"] = enhance_info

        # ---- 阶段0：防伪来源校验（可选）----
        if self.cfg.provenance.enabled:
            result.provenance = self.provenance.check(work)

        # ---- 阶段0.5：单号有效性门禁（先查物流库，无效则不做签名检测）----
        if order_guard is not None:
            gate = order_guard(result) or {}
            if gate:
                result.order_check = {
                    "checked": bool(gate.get("checked", True)),
                    "valid": gate.get("valid"),
                    "status": str(gate.get("status") or ""),
                    "order_no": str(gate.get("order_no") or ""),
                    "elapsed_ms": float(gate.get("elapsed_ms") or 0.0),
                }
                if gate.get("valid") is False:
                    result.info_match = gate.get("info") or {}
                    reason = str(gate.get("reason") or "info_not_found")
                    result.decision = DecisionResult(verdict="reject", reasons=[reason], risk=1.0)
                    result.verdict = "reject"
                    result.reasons = [reason]
                    result.category = "不合格"
                    result.category_detail = DecisionResult.reason_texts(reason)
                    result.total_ms = (time.perf_counter() - t0) * 1000.0
                    return result

        # ---- 阶段1：签名检测 ----
        result.stage1 = self.detector.detect(work, closeup=closeup,
                                             pre_enhanced=pre_enhanced,
                                             auto_enhance=False)
        if pre_enhanced:
            result.stage1.enhanced = True
        # 特写滚动帧若偶发漏检，用预检刚给出的签名位置做一次局部 ROI 复核；
        # 只在全图完全没有候选时触发，不会用旧框伪造当前帧结果。
        if closeup and result.stage1.best is None and hint_box is not None:
            recovered = self._recover_with_hint(work, hint_box, pre_enhanced=pre_enhanced)
            if recovered is not None:
                recovered.elapsed_ms += result.stage1.elapsed_ms
                result.stage1 = recovered
                result.preprocess["hint_recovery"] = True

        # 防伪二维码区域内的检出多为"二维码纹理"误检：命中防伪码时过滤掉。
        _filter_qr_detections(result.stage1, result.provenance.bbox)

        # ---- 阶段2：位置校验 / 多方会签模板选择 ----
        position = self._position_for(position_method)
        requested_template = template or self.cfg.position.template
        resolved_template = requested_template
        store = position.template_checker.store if position.method == "template" else None
        active_roles = [str(r) for r in (self.cfg.active_roles or [])]
        active_set = set(active_roles)
        if position.method == "template" and resolved_template == "auto":
            assert store is not None
            multi_template = select_multi_template(
                store,
                result.stage1.detections,
                (work.shape[0], work.shape[1]),
                margin=self.cfg.position.margin,
                min_overlap=self.cfg.position.min_overlap,
                require_center=self.cfg.position.require_center,
            )
            if multi_template:
                resolved_template = multi_template
            else:
                # 即使只签了一栏，只要版面上能同时识别多签模板的印刷栏位，
                # 仍使用多签模板，再由 active_roles 过滤掉不审核的角色。
                layout_multi = position.layout_multi_template(work)
                if layout_multi:
                    resolved_template = layout_multi
                else:
                    multi_template = None
                    if len(result.stage1.detections) >= 2:
                        multi_template = position.auto_multi_template(work)
                    resolved_template = multi_template or position._auto_template(work)
                    # 纸张外轮廓检测不准时，布局法可能找不到打印模板；用防伪二维码
                    # 反解页面透视，再与源图上的印刷框候选比对，恢复 print_a4_dual。
                    if (active_set and not closeup
                            and not store.is_multi(resolved_template)):
                        qr_template = self._select_template_by_qr(
                            img, store, active_set, position)
                        if qr_template:
                            resolved_template = qr_template
                    # 只有一个签名框、但落在某个多签模板的未启用角色栏（如司机栏）
                    # 时，仍切换到该多签模板，让下面的 active_roles 把它过滤掉；
                    # 否则它会以单签结果进入 OCR 和界面。
                    if (active_set and not closeup and resolved_template
                            and not store.is_multi(resolved_template)
                            and len(result.stage1.detections) == 1):
                        det = result.stage1.detections[0]
                        for tname, _slots in store.templates.items():
                            if (not store.is_multi(tname) or tname == "dual_sign"
                                    or tname.startswith("camera_")):
                                continue
                            _, metas = store.get_slot_meta(tname, work.shape[1], work.shape[0])
                            active_rects = [m["rect"] for m in metas if m["role"] in active_set]
                            inactive_rects = [m["rect"] for m in metas
                                              if m["role"] not in active_set]
                            if (active_rects and inactive_rects
                                    and any(point_in_box(det.center, r) for r in inactive_rects)
                                    and not any(point_in_box(det.center, r) for r in active_rects)):
                                resolved_template = tname
                                break
        multi_mode = bool(
            store is not None and resolved_template and store.is_multi(resolved_template)
        )
        prune_to_active = False
        if multi_mode and store is not None:
            _, slot_metas = store.get_slot_meta(
                resolved_template, work.shape[1], work.shape[0])
            inactive = [m["rect"] for m in slot_metas
                        if active_set and m["role"] not in active_set]
            prune_to_active = bool(inactive)
            if inactive:
                before = len(result.stage1.detections)
                cleaned = filter_boxes_in_slots(
                    result.stage1.detections, inactive, self.cfg.position.min_overlap)
                if len(cleaned) != before:
                    result.preprocess["inactive_roles_filtered"] = before - len(cleaned)
                    result.stage1.detections = cleaned
                    result.stage1.best = max(cleaned, key=lambda d: d.score) if cleaned else None
                    result.stage1.has_signature = bool(cleaned)
        if multi_mode:
            result.stage2 = Stage2Result(
                status="skipped",
                reason="多方会签模式跳过签名栏位置校验",
                template=resolved_template or "",
                method="template",
            )
        elif result.stage1.best is None:
            result.stage2.status = "fail"
            result.stage2.reason = "未检测到签名，无法做位置校验"
            result.stage2.method = position.method
            # 未能检出签名时也给出单签模板的候选签名栏用于展示（不改 status）。
            if (store is not None and resolved_template and not multi_mode
                    and resolved_template in store.templates):
                _, slot_meta = store.get_slot_meta(
                    resolved_template, work.shape[1], work.shape[0])
                if slot_meta:
                    result.stage2.template = resolved_template
                    result.stage2.slot = slot_meta[0]["rect"]
        else:
            result.stage2 = position.check(
                result.stage1.best,
                template=resolved_template,
                shape=(work.shape[0], work.shape[1]),
                img=work,
            )

        # ---- 阶段3：质量分级 ----
        if result.stage1.best is None:
            result.stage3.clarity = "skipped"
            result.stage3.completeness = "skipped"
            result.stage3.grader = self.grader.backend
        else:
            result.stage3 = self.grader.grade_box(
                work, result.stage1.best.box,
                pad_ratios=self.cfg.quality.closeup_pad_ratios if closeup else None,
                enhanced=result.stage1.enhanced)

        # ---- 可选：多方会签（多栏模板启用时）----
        if multi_mode and store is not None:
            validator = MultiSignValidator(
                store,
                margin=self.cfg.position.margin,
                min_overlap=self.cfg.position.min_overlap,
                require_center=self.cfg.position.require_center,
            )
            result.multisign = validator.run(
                work, result.stage1.detections, resolved_template,
                (work.shape[0], work.shape[1]), self.grader,
                pad_ratios=self.cfg.quality.closeup_pad_ratios if closeup else None,
                enhanced=result.stage1.enhanced,
                active_roles=active_roles or None,
                ignore_unmatched=prune_to_active,
            )

        # 只保留启用角色栏位内且真正分配到的签名；额外/未启用角色签名不进入结果。
        if result.multisign.enabled and prune_to_active:
            assigned_boxes = {s.box for s in result.multisign.slots if s.box is not None}
            kept = [d for d in result.stage1.detections if d.box in assigned_boxes]
            result.stage1.detections = kept
            result.stage1.best = max(kept, key=lambda d: d.score) if kept else None
            result.stage1.has_signature = bool(kept)
            result.multisign.extras = []

        # ---- 决策层 ----
        result.decision = self._decision.decide(result.stage1, result.stage2, result.stage3,
                                                result.provenance, multisign=result.multisign)
        result.verdict = result.decision.verdict
        result.reasons = list(result.decision.reasons)
        result.category, result.category_detail = derive_category(
            result.stage1.has_signature, result.verdict, result.reasons)

        # 校正图坐标映射回原图，供页面叠加/标注和审计追溯
        if inv_h is not None:
            map_result_to_source(result, inv_h, (h, w))
        # 有防伪二维码的打印模板，再用二维码四角反解页面透视，修正纸张裁边
        # 检测失败时的签名栏位置（只改展示/OCR 用的模板框，不改检测框）。
        self._align_template_slots_from_qr(
            result, img, resolved_template, store, active_set=active_set,
            position=position, closeup=closeup)

        # ---- 可选：大模型复核（默认关闭，只在转人工/按配置时调用）----
        llm_cfg = self.cfg.llm
        if llm_cfg.enabled and self.llm.ready:
            if (not llm_cfg.only_manual) or result.verdict == "manual":
                result.llm = self.llm.review(img, result)

        result.total_ms = (time.perf_counter() - t0) * 1000.0
        return result

    @staticmethod
    def _box_iou(a, b) -> float:
        ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
        ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
        area_b = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
        return inter / max(1e-6, area_a + area_b - inter)

    def _qr_mapped_slots(self, img: np.ndarray, template: str | None, store,
                         expected_bbox=None):
        """用二维码四角求模板→原图单应，返回 {slot_index: 原图矩形}。"""
        if store is None or not template:
            return None
        meta = store.get_qr_meta(template)
        if not meta:
            return None
        geoms = detect_qr_geometry(img)
        if not geoms:
            return None

        def _bbox(corners):
            return (float(corners[:, 0].min()), float(corners[:, 1].min()),
                    float(corners[:, 0].max()), float(corners[:, 1].max()))

        if expected_bbox:
            ex = (float(expected_bbox[0]) + float(expected_bbox[2])) / 2.0
            ey = (float(expected_bbox[1]) + float(expected_bbox[3])) / 2.0

            def _distance(g):
                b = _bbox(g["corners"])
                return (((b[0] + b[2]) / 2.0) - ex) ** 2 + (((b[1] + b[3]) / 2.0) - ey) ** 2

            geom = min(geoms, key=_distance)
        else:
            geom = max(geoms, key=lambda g: (
                _bbox(g["corners"])[2] - _bbox(g["corners"])[0])
                * (_bbox(g["corners"])[3] - _bbox(g["corners"])[1]))

        qr_square, qr_side = meta
        reference = detect_qr_geometry(render_qr(geom["text"], qr_side))
        if not reference:
            return None
        src_corners = geom["corners"]
        ref_corners = reference[0]["corners"]
        if len(src_corners) != 4 or len(ref_corners) != 4:
            return None
        try:
            homography = cv2.getPerspectiveTransform(
                ref_corners.astype(np.float32), src_corners.astype(np.float32))
        except cv2.error:
            return None

        sx1, sy1, sx2, sy2 = qr_square
        page_w = float(qr_side) / max(1e-6, sx2 - sx1)
        page_h = float(qr_side) / max(1e-6, sy2 - sy1)
        qx, qy = sx1 * page_w, sy1 * page_h
        h, w = img.shape[:2]

        def _map_rect(rect):
            x1, y1, x2, y2 = [float(v) for v in rect]
            pts = np.array([
                [[x1 * page_w - qx, y1 * page_h - qy]],
                [[x2 * page_w - qx, y1 * page_h - qy]],
                [[x2 * page_w - qx, y2 * page_h - qy]],
                [[x1 * page_w - qx, y2 * page_h - qy]],
            ], dtype=np.float32)
            mapped = cv2.perspectiveTransform(pts, homography).reshape(-1, 2)
            return (max(0.0, float(mapped[:, 0].min())),
                    max(0.0, float(mapped[:, 1].min())),
                    min(float(w), float(mapped[:, 0].max())),
                    min(float(h), float(mapped[:, 1].max())))

        _, metas = store.get_slot_meta(template, 1, 1)
        if not metas:
            return None
        return {int(m["index"]): _map_rect(m["rect"]) for m in metas}

    def _select_template_by_qr(self, img: np.ndarray, store, active_set: set[str],
                              position) -> str | None:
        """布局检测失败时，用二维码反解的模板框与源图印刷框候选匹配。"""
        try:
            candidates = position.layout_checker.candidate_slots(img)
        except Exception:  # noqa: BLE001
            return None
        if not candidates:
            return None
        best_name: str | None = None
        best_score = 0.0
        for name in store.templates:
            if not store.is_multi(name) or not store.get_qr_meta(name):
                continue
            mapped = self._qr_mapped_slots(img, name, store)
            if not mapped:
                continue
            _, metas = store.get_slot_meta(name, 1, 1)
            active_rects = [mapped[int(m["index"])] for m in (metas or [])
                            if m["role"] in active_set and int(m["index"]) in mapped]
            if not active_rects:
                continue
            scores = [max((self._box_iou(rect, cand) for cand in candidates), default=0.0)
                      for rect in active_rects]
            if min(scores) < 0.60:
                continue
            score = sum(scores) / len(scores)
            if score > best_score:
                best_name, best_score = name, score
        return best_name

    def _align_template_slots_from_qr(self, result, img: np.ndarray,
                                      template: str | None, store,
                                      *, active_set: set[str], position,
                                      closeup: bool = False) -> None:
        if closeup or store is None or not template:
            return
        expected = getattr(getattr(result, "provenance", None), "bbox", None)
        mapped = self._qr_mapped_slots(img, template, store, expected_bbox=expected)
        if not mapped:
            return
        # 映射必须落在原图内且与印刷框/版面候选一致，避免二维码不在模板
        # 预期位置时把签名栏投到奇怪的位置。
        h, w = img.shape[:2]
        _, metas = store.get_slot_meta(template, 1, 1)
        active_rects = [mapped[int(m["index"])] for m in (metas or [])
                        if m["role"] in active_set and int(m["index"]) in mapped]
        if not active_rects:
            return
        if not any((r[2] - r[0]) > w * 0.02 and (r[3] - r[1]) > h * 0.01
                   for r in active_rects):
            return
        try:
            candidates = position.layout_checker.candidate_slots(img)
        except Exception:  # noqa: BLE001
            candidates = []
        if candidates:
            if max((max((self._box_iou(r, c) for c in candidates), default=0.0)
                    for r in active_rects), default=0.0) < 0.50:
                return
        changed = False
        for slot in getattr(getattr(result, "multisign", None), "slots", []) or []:
            rect = mapped.get(getattr(slot, "index", None))
            if rect:
                slot.rect = rect  # type: ignore[assignment]
                changed = True
        if (getattr(result, "stage2", None) is not None
                and not getattr(result.multisign, "enabled", False)
                and 0 in mapped):
            # 位置校验失败/未检出签名时 stage2.slot 可能是 None 或仅为近似模板框；
            # QR 反解得到更准确的原图签名栏坐标后，一并补上展示框。
            result.stage2.slot = mapped[0]  # type: ignore[assignment]
            changed = True
        if changed:
            result.preprocess["template_slots_qr_aligned"] = True

    def _recover_with_hint(self, work: np.ndarray,
                           hint_box: tuple[float, float, float, float],
                           pre_enhanced: bool = False):
        """用归一化提示框裁出局部区域再检测一次，坐标全部映射回原图。"""
        x1n, y1n, x2n, y2n = [float(v) for v in hint_box]
        h, w = work.shape[:2]
        bw, bh = (x2n - x1n), (y2n - y1n)
        ex = max(0.08, bw * 0.65)   # 签名可能轻微移动/手抖，给足上下文
        ey = max(0.08, bh * 0.65)
        gx1 = int(max(0.0, (x1n - ex)) * w)
        gy1 = int(max(0.0, (y1n - ey)) * h)
        gx2 = int(min(1.0, (x2n + ex)) * w)
        gy2 = int(min(1.0, (y2n + ey)) * h)
        if gx2 - gx1 < 32 or gy2 - gy1 < 32:
            return None
        crop = work[gy1:gy2, gx1:gx2]
        s1 = self.detector.detect(crop, closeup=True, pre_enhanced=pre_enhanced,
                                  auto_enhance=False)
        if s1.best is None:
            return None
        for det in s1.detections:
            bx1, by1, bx2, by2 = det.box
            det.box = (bx1 + gx1, by1 + gy1, bx2 + gx1, by2 + gy1)
        return s1

    # -------------------------------------------------------------- 拍照预检
    def precheck(self, image: str | Path | np.ndarray,
                 enhance_mode: str | None = None) -> dict:
        """签名栏特写的低分辨率快速预检。

        只做实时特写需要的事：取景质量检查、二维码/签名是否存在、是否可开始采样。
        位置校验和整页透视校正与特写无关，不在这里执行。
        """
        try:
            src = _load_image(image)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc), "ready": False,
                    "recommendations": [{"code": "read_error", "text": "无法读取画面"}]}
        h, w = src.shape[:2]
        scale = min(1.0, 1600.0 / float(max(h, w)))
        work = src if scale >= 1.0 else cv2.resize(
            src, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        sw, sh = work.shape[1], work.shape[0]
        checks = image_checks(work)
        enhancer, enhance_mode_used = self._enhancer_for_mode(enhance_mode)
        analysis, enhance_info = work, {"applied": False, "reason": "off", "steps": []}
        if not checks.get("blank"):
            analysis, enhance_info = enhancer(work)
        enhance_info = {**enhance_info, "mode": enhance_mode_used}
        enh_applied = bool(enhance_info.get("applied"))
        qr_required = bool(self.cfg.decision.require_provenance)
        prov = ProvenanceResult(status="skipped")
        qinfo: dict = {"present": False, "decoded": False, "regions": [], "bbox": None}
        if self.cfg.provenance.enabled and not checks.get("blank"):
            prov, qinfo = probe_qr(analysis, self.provenance, try_regions=True, fast=False)

        skip_reason = ""
        if checks.get("blank"):
            skip_reason = "blank"
        elif qr_required and (not self.cfg.provenance.enabled or prov.status != "valid"):
            skip_reason = "provenance"

        s1 = None
        s3 = None
        if not skip_reason:
            s1 = self.detector.detect(analysis, closeup=True, pre_enhanced=enh_applied,
                                      auto_enhance=False)
            _filter_qr_detections(s1, prov.bbox)
            if s1.best is not None:
                s3 = self.grader.grade_box(
                    analysis, s1.best.box,
                    pad_ratios=self.cfg.quality.closeup_pad_ratios,
                    enhanced=s1.enhanced)

        dets = []
        best_box = None
        if s1 is not None:
            for d in s1.detections:
                item = {"box": [round(float(v), 1) for v in d.box],
                        "score": round(float(d.score), 4)}
                dets.append(item)
                if d is s1.best:
                    best_box = item["box"]

        recs: list[dict] = []

        def rec(code: str, text: str) -> None:
            if not any(r["code"] == code for r in recs):
                recs.append({"code": code, "text": text})

        if skip_reason == "blank":
            rec("blank", "画面几乎空白：请把签名栏和防伪码放入取景框。")
        elif skip_reason == "provenance":
            if not self.cfg.provenance.enabled:
                rec("provenance", "策略要求防伪校验但当前已关闭，请启用 provenance 后再拍照。")
            elif prov.status == "invalid":
                rec("qr_invalid", "防伪码校验失败：请确认回单来源，或对准二维码重新拍摄。")
            elif qinfo.get("present"):
                rec("qr_unreadable", "二维码区域不够清晰：请靠近、对焦并避开反光。")
            else:
                rec("qr_missing", "未识别到防伪码：请让签名栏和防伪码同时清晰完整入镜。")
        else:
            if "glare" in checks.get("warnings", []):
                rec("glare", "检测到反光/高光：请调整拍摄角度或避开灯光直射。")
            if "shadow" in checks.get("warnings", []):
                rec("shadow", "画面光照不均或阴影较重：建议补光或移动到均匀光源处。")
            if s1 is None or s1.best is None:
                rec("no_signature", "未检测到签名：请让签名栏完整、清晰入镜，避免裁切。")
            elif s3 is not None:
                if s3.clarity == "fail":
                    rec("blur", "签名区域模糊：请对焦、保持稳定后再拍。")
                elif s3.clarity == "uncertain":
                    rec("clarity_uncertain", "签名清晰度处于边界：建议再靠近一点并保持稳定。")
                if s3.completeness == "fail":
                    rec("broken", "签名可能不完整：请让签名的笔画全部入镜，避免裁切。")
            if prov.status == "missing" and not qr_required:
                rec("qr_missing", "画面中未识别到防伪码；如该回单应有防伪码，请靠近二维码重新拍摄。")

        quality_ok = s3 is None or (s3.clarity != "fail" and s3.completeness != "fail")
        ready = bool(
            not skip_reason and s1 is not None and s1.best is not None
            and quality_ok
            and (prov.status == "valid" if qr_required else True)
        )
        if ready:
            rec("ready", "画面就绪，开始自动滚动采样。")

        qr_bbox = prov.bbox or qinfo.get("bbox")
        return {
            "ok": True,
            "ready": ready,
            "image": {"width": sw, "height": sh},
            "qr": {
                "decoded": bool(qinfo.get("decoded")),
                "bbox": [round(float(v), 1) for v in qr_bbox] if qr_bbox else None,
                "regions": [[round(float(v), 1) for v in b] for b in (qinfo.get("regions") or [])],
            },
            "signature": {"box": best_box},
            "detections": dets,
            "enhance": {
                "mode": enhance_mode_used,
                "applied": enh_applied,
                "reason": enhance_info.get("reason", ""),
                "steps": list(enhance_info.get("steps") or []),
            },
            "recommendations": recs,
        }

    # -------------------------------------------------------------- 批量审核
    def run_batch(
        self,
        paths: Sequence[str | Path],
        out_dir: str | Path | None = None,
        template: str | None = None,
        save_vis: bool = True,
        save_csv: bool = True,
        verbose: bool = True,
    ) -> list[AuditResult]:
        out = Path(out_dir or self.cfg.out_dir)
        vis_dir = out / "annotated"
        results: list[AuditResult] = []
        for i, p in enumerate(paths, 1):
            try:
                img = imread_unicode(p)
                res = self.run(img, template=template, image_name=str(p))
                if save_vis:
                    imwrite_unicode(vis_dir / f"{Path(p).stem}.jpg", annotate(img, res))
            except Exception as exc:  # noqa: BLE001
                res = AuditResult(image=str(p), error=str(exc), verdict="manual",
                                  category="待人工", category_detail="处理失败")
            results.append(res)
            if verbose:
                print(f"[{i}/{len(paths)}] {Path(p).name}: {res.verdict} "
                      f"({','.join(res.reasons) or 'ok'}) {res.total_ms:.0f}ms")

        if save_csv:
            write_csv([r.summary_row() for r in results], out / "audit_results.csv")
            import json

            (out / "summary.json").write_text(
                json.dumps(summarize(results), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return results

    def describe(self) -> dict:
        d = self.cfg.detector
        return {
            "stage1_detector": {
                "weights": Path(d.weights).name,
                "sahi": d.use_sahi,
                "slice_wh": d.slice_wh,
                "overlap": d.overlap,
                "conf": d.conf,
            },
            "stage2_position": {
                "method": self.cfg.position.method,
                "template": self.cfg.position.template,
                "margin": self.cfg.position.margin,
            },
            "stage3_quality": {
                "grader": self.grader.backend,
                "checkpoint": Path(self.cfg.quality.checkpoint).name
                if Path(self.cfg.quality.checkpoint).exists()
                else None,
            },
            "provenance": {
                "enabled": self.cfg.provenance.enabled,
                "method": self.cfg.provenance.method,
                "require": self.cfg.decision.require_provenance,
            },
            "llm": {"enabled": self.cfg.llm.enabled, "model": self.cfg.llm.model},
            "decision": {
                "manual_below_score": self.cfg.decision.manual_below_score,
                "position_fail_is_manual": self.cfg.decision.position_fail_is_manual,
            },
            "enhance": {"mode": self.cfg.enhance.mode},
        }
