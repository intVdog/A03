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
from typing import Sequence

import cv2
import numpy as np

from .calibration import calibrate_score, load_calibrator
from .camera_align import ReferenceTracker
from .capture import (find_document_quad, image_checks,
                      map_box_to_source, map_result_to_source, warp_document)
from .classifier import QualityGrader
from .config import PipelineConfig
from .decision import DecisionMaker, derive_category
from .detector import SignatureDetector, _load_image
from .enhance import LowLightEnhancer
from .position import PositionValidator
from .llm import LLMReviewer
from .multisign import MultiSignValidator, select_multi_template
from .provenance import ProvenanceChecker, probe_qr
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
        self._position_template = None
        self._grader = grader
        self._provenance = None
        self._llm = None
        self._ref_tracker = None
        self._ref_key: tuple | None = None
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
                empty_fallback=d.empty_fallback,
                empty_top=d.empty_top,
                empty_two=d.empty_two,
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
        if method == "template":
            if self.position.method == "template":
                return self.position
            if self._position_template is None:
                self._position_template = self._build_position("template")
            return self._position_template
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

    def invalidate_reference(self) -> None:
        """参考画面更新后丢弃缓存的特征，下一次相机帧重新加载。"""
        self._ref_tracker = None
        self._ref_key = None

    def _reference_tracker(self) -> ReferenceTracker | None:
        path = Path(self.cfg.camera.reference_image)
        meta = path.with_suffix(".json")
        if not path.is_file() or not meta.is_file():
            self._ref_tracker = None
            self._ref_key = None
            return None
        try:
            key = (str(path), path.stat().st_mtime_ns, path.stat().st_size,
                   meta.stat().st_mtime_ns, meta.stat().st_size)
        except OSError:
            return None
        if key != self._ref_key:
            try:
                self._ref_tracker = ReferenceTracker(path, meta)
            except Exception:  # noqa: BLE001
                self._ref_tracker = None
            self._ref_key = key
        return self._ref_tracker

    def _map_camera_template(
        self,
        template: str,
        image: np.ndarray,
        position: PositionValidator,
    ) -> tuple[str, dict | None]:
        """把下半部分模板映射到当前帧的源坐标，供实时检测直接使用。

        实时取景只拍回单下半部分，且纸张在画面中的位置/透视会变化。
        camera_* 模板坐标按“校正后的下半部分”定义；这里用纸张四角求出
        源图→下半部分的单应矩阵，把模板栏位反向映射回源图坐标，这样
        检测、防伪码和叠加层仍然全部使用原始摄像头帧，不改变它们的行为。
        """
        if position.method != "template" or template.endswith("__live"):
            return template, None
        store = position.template_checker.store
        if template not in store.templates:
            return template, None

        # 优先用参考画面做特征匹配：回单被挪动/缩放/旋转时参考框一起跟随。
        tracker = self._reference_tracker()
        if tracker is not None:
            matched = tracker.map_to_frame(image)
            if matched is not None and matched.get("slots"):
                live_name = template + "__live"
                slots = matched["slots"]
                store.set_template(
                    live_name,
                    [s["rect"] for s in slots],
                    roles=[s["role"] for s in slots],
                    required=[s["required"] for s in slots],
                )
                info = {
                    "method": matched.get("method", "reference"),
                    "inliers": matched.get("inliers"),
                    "matches": matched.get("matches"),
                }
                return live_name, info

        doc = find_document_quad(image)
        if doc is None:
            return template, None
        _, _homography, winfo = warp_document(
            image, doc.quad, aspect=self.cfg.camera.lower_half_aspect)
        inv = winfo.get("_inv")
        if inv is None:
            return template, None

        h, w = image.shape[:2]
        warp_w, warp_h = int(winfo["width"]), int(winfo["height"])
        mapped: list[tuple[float, float, float, float]] = []
        for rect in store.templates[template]:
            x1, y1, x2, y2 = rect
            box = (x1 * warp_w, y1 * warp_h, x2 * warp_w, y2 * warp_h)
            src = map_box_to_source(box, inv, (h, w))
            mapped.append((src[0] / w, src[1] / h, src[2] / w, src[3] / h))

        live_name = template + "__live"
        store.set_template(
            live_name, mapped,
            roles=store.roles.get(template),
            required=store.required.get(template),
        )
        info = {
            "quad": winfo.get("quad"),
            "area_ratio": round(float(doc.area_ratio), 4),
            "source": {"width": w, "height": h},
            "rectified": {"width": warp_w, "height": warp_h},
        }
        return live_name, info

    def _auto_slot_template_for_detections(
        self,
        template: str | None,
        position: PositionValidator,
        detections: Sequence,
        image: np.ndarray,
    ) -> str | None:
        """双签时直接用检测到的两个签名框作为参考栏位（自动贴框）。

        左框归司机、右框归客户，按检测框外扩一点后写入一个临时多栏模板。
        仅当恰好检出两个签名、左右分离明显、且 base 模板角色是
        customer/driver 时启用；其余情况回退到原有的模板/参考跟踪逻辑。
        """
        if position.method != "template" or len(detections) != 2:
            return None
        h, w = image.shape[:2]
        if h <= 0 or w <= 0:
            return None
        left, right = sorted(detections, key=lambda det: det.center[0])
        if right.center[0] - left.center[0] < w * 0.08:
            return None

        store = position.template_checker.store
        base = (template if template and template in store.templates
                and not template.endswith("__live") else None)
        if base is None:
            base = self.cfg.camera.dual_template
        if base not in store.templates:
            return None
        roles = list(store.roles.get(base) or [])
        required = list(store.required.get(base) or [])
        if sorted(roles) != ["customer", "driver"]:
            return None
        if len(required) != len(roles):
            required = [True] * len(roles)

        role_boxes = {"driver": left.box, "customer": right.box}

        def _padded(box):
            x1, y1, x2, y2 = box
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            px, py = bw * 0.15, bh * 0.15
            return (
                max(0.0, x1 - px), max(0.0, y1 - py),
                min(float(w), x2 + px), min(float(h), y2 + py),
            )

        slots = []
        for role in roles:
            x1, y1, x2, y2 = _padded(role_boxes[role])
            slots.append((x1 / w, y1 / h, x2 / w, y2 / h))
        name = f"{base}__live"
        store.set_template(name, slots, roles=roles, required=required)
        return name

    def camera_reference_slots(self, image: np.ndarray) -> list[dict]:
        """计算“锁定当前画面”时应保存的两个签收栏坐标（归一化到当前帧）。"""
        template = self.cfg.camera.dual_template
        position = self._position_for("template")
        name, _ = self._map_camera_template(template, image, position)
        store = position.template_checker.store
        rects = store.templates.get(name) or store.templates.get(template)
        if not rects:
            raise RuntimeError(f"找不到摄像头模板: {template}")
        roles = store.roles.get(name) or store.roles.get(template) or []
        required = store.required.get(name) or store.required.get(template) or []
        return [
            {
                "role": roles[i] if i < len(roles) else "signature",
                "required": bool(required[i]) if i < len(required) else True,
                "rect": [float(v) for v in rect],
            }
            for i, rect in enumerate(rects)
        ]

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
        camera_view: bool = False,
    ) -> AuditResult:
        t0 = time.perf_counter()
        # 纯签名栏特写没有整页版面，跳过位置校验；但如果显式指定了
        # （实时下半部分专用的）多签模板，则保留位置/栏位归属判定。
        if closeup and not template:
            position_method = "none"
        result = AuditResult(image=image_name or (str(image) if not isinstance(image, np.ndarray) else "<ndarray>"))

        try:
            img = _load_image(image)
        except Exception as exc:  # noqa: BLE001
            result.error = f"读图失败: {exc}"
            result.decision.reasons = ["read_error"]
            result.category, result.category_detail = "待人工", "读图失败"
            result.total_ms = (time.perf_counter() - t0) * 1000.0
            return result

        img, enhance_info = self._enhancer(img)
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
                    "source": {"width": h, "height": w},
                    "warped": {"width": winfo.get("width"), "height": winfo.get("height")},
                }
            else:
                preprocess = {"rectified": False,
                              "reason": "未找到有明显背景的纸张边缘，保持原图"}
        result.preprocess = preprocess

        # ---- 阶段0：防伪来源校验（可选）----
        if self.cfg.provenance.enabled:
            result.provenance = self.provenance.check(work)

        # ---- 阶段1：签名检测 ----
        result.stage1 = self.detector.detect(work, closeup=closeup,
                                             pre_enhanced=pre_enhanced)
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

        # ---- 阶段2：位置校验 ----
        position = self._position_for(position_method)
        original_template = template
        auto_slots_applied = False
        # 双签自动贴框：直接使用检测器给出的两个签名框，参考位置框随签名
        # 一起移动。只用于实时模式；静态上传仍按印刷栏位模板做位置校验。
        if (position.method == "template"
                and self.cfg.position.auto_slots_from_detections
                and camera_view):
            auto_template = self._auto_slot_template_for_detections(
                template, position, result.stage1.detections, work)
            if auto_template:
                template = auto_template
                auto_slots_applied = True
                result.preprocess["auto_slots"] = {
                    "method": "detections",
                    "count": len(result.stage1.detections),
                }
        if camera_view and template and not auto_slots_applied:
            mapped_template, camera_info = self._map_camera_template(template, img, position)
            if mapped_template != template:
                template = mapped_template
                if camera_info is not None:
                    result.preprocess["camera_view"] = camera_info
        requested_template = template or self.cfg.position.template
        resolved_template = requested_template
        store = position.template_checker.store if position.method == "template" else None
        # auto 模式：若检测到多个签名且能填满某个多栏模板的全部必填栏，
        # 优先选多栏模板；否则按原逻辑只选单栏模板，避免旧单签流程被误判缺签。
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
                # 检测框完全贴栏时用上面的严格匹配；若签名有偏移导致没有模板
                # 能填满全部栏位，再用版面分析找最接近的多栏模板，避免宽松
                # 的通用双签模板把"完全签在栏外"误放过去。
                multi_template = None
                if len(result.stage1.detections) >= 2:
                    multi_template = position.auto_multi_template(work)
                resolved_template = multi_template or position._auto_template(work)
        multi_mode = bool(
            store is not None and resolved_template and store.is_multi(resolved_template)
        )
        if multi_mode:
            # 双签/会签：角色由栏位模板就近归类，不做单独的"签名栏位置"门控，
            # 避免签名稍微越栏就被位置阶段判错；缺签由多签模块单独判定。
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
                enhanced=pre_enhanced)

        # ---- 可选：多方会签（显式选择多栏模板时才启用）----
        if multi_mode and store is not None:
            validator = MultiSignValidator(
                store,
                margin=self.cfg.position.margin,
                min_overlap=self.cfg.position.min_overlap,
                require_center=self.cfg.position.require_center,
                position_on_base=not camera_view,
            )
            result.multisign = validator.run(
                work, result.stage1.detections, resolved_template,
                (work.shape[0], work.shape[1]), self.grader,
                pad_ratios=self.cfg.quality.closeup_pad_ratios if closeup else None,
                enhanced=pre_enhanced,
            )

        # ---- 决策层 ----
        result.decision = self._decision.decide(result.stage1, result.stage2, result.stage3,
                                                result.provenance, multisign=result.multisign)
        result.verdict = result.decision.verdict
        result.reasons = list(result.decision.reasons)
        result.category, result.category_detail = derive_category(
            result.stage1.has_signature, result.verdict, result.reasons)
        if result.multisign.enabled and template != original_template:
            # 前端/日志显示配置里的模板名（如 camera_lower_dual），
            # 而不是运行时映射出来的临时模板名。
            result.multisign.template = original_template or "auto"
            if result.stage2.template:
                result.stage2.template = result.multisign.template

        # 校正图坐标映射回原图，供页面叠加/标注和审计追溯
        if inv_h is not None:
            map_result_to_source(result, inv_h, (h, w))

        # ---- 可选：大模型复核（默认关闭，只在转人工/按配置时调用）----
        llm_cfg = self.cfg.llm
        if llm_cfg.enabled and self.llm.ready:
            if (not llm_cfg.only_manual) or result.verdict == "manual":
                result.llm = self.llm.review(img, result)

        result.total_ms = (time.perf_counter() - t0) * 1000.0
        return result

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
        s1 = self.detector.detect(crop, closeup=True, pre_enhanced=pre_enhanced)
        if s1.best is None:
            return None
        for det in s1.detections:
            bx1, by1, bx2, by2 = det.box
            det.box = (bx1 + gx1, by1 + gy1, bx2 + gx1, by2 + gy1)
        return s1

    # -------------------------------------------------------------- 拍照预检
    def precheck(self, image: str | Path | np.ndarray,
                 require_signature: bool = True) -> dict:
        """签名栏特写的低分辨率快速预检。

        只做实时特写需要的事：取景质量检查、二维码/签名是否存在、是否可开始采样。
        位置校验和整页透视校正与特写无关，不在这里执行。
        require_signature=False 时允许“尚未看到签名”也进入滚动采样，
        让多签模式能自行判定缺签/未签，而不是在预检阶段就卡住。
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
        qr_required = bool(self.cfg.decision.require_provenance)
        prov = ProvenanceResult(status="skipped")
        qinfo: dict = {"present": False, "decoded": False, "regions": [], "bbox": None}
        if self.cfg.provenance.enabled and not checks.get("blank"):
            prov, qinfo = probe_qr(work, self.provenance, try_regions=True, fast=False)

        skip_reason = ""
        if checks.get("blank"):
            skip_reason = "blank"
        elif qr_required and (not self.cfg.provenance.enabled or prov.status != "valid"):
            skip_reason = "provenance"

        s1 = None
        s3 = None
        if not skip_reason:
            s1 = self.detector.detect(work, closeup=True)
            _filter_qr_detections(s1, prov.bbox)
            if s1.best is not None:
                s3 = self.grader.grade_box(
                    work, s1.best.box, pad_ratios=self.cfg.quality.closeup_pad_ratios)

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
            not skip_reason
            and quality_ok
            and (prov.status == "valid" if qr_required else True)
            and (not require_signature or (s1 is not None and s1.best is not None))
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
        }
