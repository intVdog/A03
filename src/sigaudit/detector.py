"""阶段1：签名检测（SAHI 切片 + YOLO）。

设计要点
--------
* 检测器可替换：任何 ultralytics 兼容权重（YOLOv8s / YOLOv8n / YOLO11 / 微调版）
  或导出的 ONNX 都能直接通过 `weights` 切换，不需要改调用方代码。
* 切片可关闭：`slice_wh=None` 退化为整图推理，便于做 A/B 对照（这正是
  "SAHI 到底有没有用" 的实验入口）。
* 合并策略：切片内检测框映射回原图坐标后做类无关 NMS。这是 SAHI 的核心逻辑，
  自实现一份可避免对 sahi 版本细节的强依赖；若安装了 sahi，可选其后端做交叉验证。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calibration import calibrate_score, load_calibrator
from .enhance import EnhanceConfig, LowLightEnhancer
from .schema import Detection, Stage1Result


def _load_image(image: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    data = np.fromfile(str(image), dtype=np.uint8)  # 兼容中文路径
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图像: {image}")
    return img


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> list[int]:
    """纯 numpy 实现的类无关 NMS。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[iou <= iou_thr]
    return keep


def box_iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def union_box(a: tuple, b: tuple) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


class _BoxArrays:
    """轻量 boxes 容器，形状/属性对齐 ultralytics 的 Results.boxes。"""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy)
        self.conf = np.asarray(conf)

    def __len__(self) -> int:
        return int(len(self.xyxy))


class _ResultArrays:
    def __init__(self, boxes: _BoxArrays) -> None:
        self.boxes = boxes


class _OnnxYolo:
    """直接运行导出的 YOLOv8/YOLO11 ONNX 检测模型。

    避免为了 ONNX 推理导入 ultralytics（该包在本机首次导入约 30 秒）。
    输出按 YOLOv8 的 ``[1, 4+nc, N]``（xywh + class score）解码。
    """

    def __init__(self, path: str) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.input_h = int(inp.shape[2])
        self.input_w = int(inp.shape[3])
        self.names = {0: "signature"}

    def _predict_one(self, img: np.ndarray, conf: float, iou: float,
                     max_det: int) -> _ResultArrays:
        h, w = img.shape[:2]
        scale = min(self.input_h / float(h), self.input_w / float(w))
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = self.input_w - nw, self.input_h - nh
        left, top = dw // 2, dh // 2
        padded = cv2.copyMakeBorder(resized, top, dh - top, left, dw - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None] / 255.0)
        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        if out.ndim == 3:
            out = out[0]
        if out.ndim != 2 or out.shape[0] < 5:
            return _ResultArrays(_BoxArrays(np.zeros((0, 4), np.float32),
                                            np.zeros((0,), np.float32)))
        # [4+nc, N] -> [N, 4+nc]
        pred = out.T
        boxes = pred[:, :4]
        cls_scores = pred[:, 4:]
        scores = cls_scores.max(axis=1) if cls_scores.shape[1] > 0 else np.zeros((len(pred),), np.float32)
        mask = scores >= conf
        boxes = boxes[mask]
        scores = scores[mask]
        if len(boxes) == 0:
            return _ResultArrays(_BoxArrays(np.zeros((0, 4), np.float32),
                                            np.zeros((0,), np.float32)))
        xyxy = np.stack([
            boxes[:, 0] - boxes[:, 2] / 2.0,
            boxes[:, 1] - boxes[:, 3] / 2.0,
            boxes[:, 0] + boxes[:, 2] / 2.0,
            boxes[:, 1] + boxes[:, 3] / 2.0,
        ], axis=1).astype(np.float32)
        keep = nms_boxes(xyxy, scores.astype(np.float32), float(iou))[:int(max_det)]
        if not keep:
            return _ResultArrays(_BoxArrays(np.zeros((0, 4), np.float32),
                                            np.zeros((0,), np.float32)))
        xyxy = xyxy[keep]
        scores = scores[keep]
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / max(scale, 1e-6)
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / max(scale, 1e-6)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        return _ResultArrays(_BoxArrays(xyxy.astype(np.float32),
                                        scores.astype(np.float32)))

    def predict(self, images, conf: float = 0.25, iou: float = 0.5,
                imgsz: int | None = None, device: str | None = None,
                verbose: bool = False, max_det: int = 30, **kwargs):
        single = isinstance(images, np.ndarray)
        items = [images] if single else list(images)
        return [self._predict_one(img, float(conf), float(iou), int(max_det))
                for img in items]


def make_tiles(h: int, w: int, slice_wh: tuple[int, int], overlap: float) -> list[tuple[int, int, int, int]]:
    """生成带重叠的切片坐标 (x1, y1, x2, y2)。

    最后一列/行贴着图像边缘对齐，避免产生过小的边界切片。
    """
    sw, sh = slice_wh
    stride_x = max(1, int(sw * (1.0 - overlap)))
    stride_y = max(1, int(sh * (1.0 - overlap)))
    xs = list(range(0, max(w - sw, 0) + 1, stride_x))
    ys = list(range(0, max(h - sh, 0) + 1, stride_y))
    if not xs or xs[-1] + sw < w:
        xs.append(max(0, w - sw))
    if not ys or ys[-1] + sh < h:
        ys.append(max(0, h - sh))
    xs = sorted(set(xs))
    ys = sorted(set(ys))
    tiles = []
    for y in ys:
        for x in xs:
            tiles.append((x, y, min(x + sw, w), min(y + sh, h)))
    return tiles


class SignatureDetector:
    """YOLO 签名检测器（支持 SAHI 切片推理）。"""

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str = "cpu",
        use_sahi: bool | str = "auto",
        slice_wh: tuple[int, int] | None = (512, 512),
        sahi_min_side: int = 6000,
        fallback_below: float = 0.5,
        enhance_below: float = 0.0,
        calibration: str | Path | dict | None = None,
        overlap: float = 0.35,
        batch_slices: int = 8,
        max_det: int = 30,
        min_area: float = 0.0,
        backend: str = "native",
        enhance: EnhanceConfig | None = None,
    ) -> None:
        self.weights = str(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        # use_sahi: True 强制切片 / False 强制整图 / "auto" 按图像尺寸自适应
        # "auto" 的依据来自实测：合成回单（最长边 993~1654px）上整图推理的
        # 图像级准确率 98.3%、误检 0；而强制切片反而在空白回单上产生 12 个误检
        # （切片把表格线/印章局部放大，偏离训练尺度）。只有超大扫描件
        # （最长边 >= sahi_min_side）才启用切片。
        self.use_sahi_cfg = use_sahi
        self.sahi_min_side = sahi_min_side
        # 整图推理置信度低于该值时，再补一次切片推理（小目标兜底）。
        # 只在"整图已有候选框"时触发，避免空白单据被切片误检。
        self.fallback_below = fallback_below
        # 低置信/真实拍照场景：再试灰度、BGR 最大通道，取更可信的框（只用于低分图片）
        self.enhance_below = enhance_below
        self._calib = load_calibrator(calibration)
        self.use_sahi = (use_sahi is not False) and slice_wh is not None
        self._adaptive = use_sahi == "auto"
        self.slice_wh = tuple(slice_wh) if slice_wh else None
        self.overlap = overlap
        self.batch_slices = batch_slices
        self.max_det = max_det
        self.min_area = min_area
        self.backend = backend
        # 检测前低光增强：auto 模式只在偏暗/低对比图像上生效，正常图直通
        self.enhancer = LowLightEnhancer(enhance or EnhanceConfig())

        if self.weights.lower().endswith(".onnx"):
            self.model = _OnnxYolo(self.weights)
            self.names = {0: "signature"}
            self.task = "detect"
        else:
            from ultralytics import YOLO  # PT 权重才需要导入 ultralytics

            self.model = YOLO(self.weights)
            self.names = getattr(self.model, "names", {0: "signature"})
            self.task = getattr(self.model, "task", "detect")
        # 切片推理时把 imgsz 对齐到切片尺寸，避免 512 切片被额外放大到 640 的浪费
        self._slice_imgsz = int(max(self.slice_wh)) if self.slice_wh else self.imgsz
        self._sahi_model: Any = None

    @staticmethod
    def _enhance_variants(img: np.ndarray, closeup: bool = False) -> dict[str, np.ndarray]:
        """低置信画面的简化增强（几何位置不变）。

        灰度、最大通道、反锐化掩模用于真实拍照/摄像头的低对比画面；
        特写还会加入伽马提亮和 LAB 自动对比度，针对摄像头自动曝光偏暗时
        签名框时有时无的问题。只有低置信/特写失败时才尝试，且要求几何一致。
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        maxbgr = np.max(img, axis=2)
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        sharp = cv2.addWeighted(img, 2.2, blur, -1.2, 0)
        variants = {
            "gray": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
            "maxbgr": cv2.cvtColor(maxbgr.astype(np.uint8), cv2.COLOR_GRAY2BGR),
            "unsharp": sharp,
        }
        if closeup:
            # gamma=0.5：提亮暗部；auto-contrast：按亮度分布拉伸，二者都不改几何
            gamma = cv2.LUT(img, np.array(
                [((i / 255.0) ** 0.5) * 255 for i in range(256)], dtype=np.uint8))
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = cv2.normalize(l, None, 0, 255, cv2.NORM_MINMAX)
            autocontrast = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
            variants["gamma"] = gamma
            variants["autocontrast"] = autocontrast
        return variants

    def _closeup_rescue(self, img: np.ndarray) -> list[Detection]:
        """特写低光而且整图没有任何候选时的兜底：多增强视图一致才接受。"""
        variants = self._enhance_variants(img, closeup=True)
        found: list[tuple[str, Detection]] = []
        for name, view in variants.items():
            dets = [d for d in self._parse(self._predict(view)[0], source=f"{name}:{Path(self.weights).stem}")
                    if d.area >= self.min_area]
            if dets:
                found.append((name, max(dets, key=lambda d: d.score)))
        if len(found) < 2:
            return []
        best: tuple[tuple[float, float], Detection, str] | None = None
        for name, cand in found:
            support = sum(1 for _, other in found if box_iou(cand.box, other.box) > 0.4)
            if support < 2:
                continue
            key = (float(support), float(cand.score))
            if best is None or key > best[0]:
                best = (key, cand, name)
        if best is None:
            return []
        _, winner, _ = best
        winner.source = f"rescue:{winner.source}"
        return [winner]

    # ------------------------------------------------------------------ 后端
    def _sahi_active(self, shape: tuple[int, int]) -> bool:
        if not self.use_sahi:
            return False
        if not self._adaptive:
            return True
        return max(shape) >= self.sahi_min_side

    @property
    def tag(self) -> str:
        stem = Path(self.weights).stem
        mode = "auto" if self._adaptive else ("sahi" if self.use_sahi else "full")
        return f"{mode}:{stem}"

    def _predict(self, img: np.ndarray):
        return self.model.predict(
            img,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            max_det=self.max_det,
        )

    @staticmethod
    def _parse(res, offset: tuple[int, int] = (0, 0), source: str = "") -> list[Detection]:
        out: list[Detection] = []
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy
        confs = res.boxes.conf
        xyxy = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else np.asarray(xyxy)
        confs = confs.cpu().numpy() if hasattr(confs, "cpu") else np.asarray(confs)
        ox, oy = offset
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            out.append(
                Detection(
                    box=(float(x1) + ox, float(y1) + oy, float(x2) + ox, float(y2) + oy),
                    score=float(c),
                    source=source,
                )
            )
        return out

    # ------------------------------------------------------------ 推理入口
    def detect(self, image: str | Path | np.ndarray, closeup: bool = False,
               pre_enhanced: bool = False, auto_enhance: bool = True) -> Stage1Result:
        """检测签名。

        ``pre_enhanced=True`` 表示调用方已经做过低光/过曝增强（流水线统一入口），
        这里不再重复处理，避免二次增强与额外耗时；流水线会传
        ``auto_enhance=False``，由统一的增强模式决定是否增强。直接调用检测器
        （脚本/评测）仍默认自动增强。``closeup`` 保留特写漏检救援。
        """
        t0 = time.perf_counter()
        img = _load_image(image)
        enhanced = bool(pre_enhanced)
        if not pre_enhanced and auto_enhance:
            img, einfo = self.enhancer(img)
            enhanced = bool(einfo.get("applied"))
        h, w = img.shape[:2]

        use_sahi = self._sahi_active((h, w))
        if not use_sahi:
            dets = self._parse(self._predict(img)[0], source=f"full:{Path(self.weights).stem}")
        elif self.backend == "sahi":
            dets = self._detect_sahi(img)
        else:
            dets = self._detect_native(img)

        # 特写低光兜底：自动曝光偏暗时，单帧可能完全检测不到签名。用多种
        # 亮度/对比度增强视图再推理，至少两个视图给出同一个框才接受，避免误检。
        if closeup and not dets:
            mean_luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
            if mean_luma < 120.0:
                rescued = self._closeup_rescue(img)
                if rescued:
                    dets = rescued
                    enhanced = True

        # 低置信增强兜底：真实手写拍照时，灰度/最大通道往往比彩色图更稳。
        # 只替换"同一目标"的检测（高置信且与原框有重叠），避免换到背景上的错误目标。
        if (not use_sahi) and dets and self.enhance_below > 0 and not enhanced:
            top0 = max(d.score for d in dets)
            if top0 < self.enhance_below:
                base_best = max(dets, key=lambda d: d.score)
                best_dets: list[Detection] | None = None
                best_top = top0
                for name, view in self._enhance_variants(img, closeup=closeup).items():
                    alt = self._parse(self._predict(view)[0], source=f"{name}:{Path(self.weights).stem}")
                    alt = [d for d in alt if d.area >= self.min_area]
                    if not alt:
                        continue
                    alt_best = max(alt, key=lambda d: d.score)
                    if alt_best.score > best_top + 0.02 and box_iou(alt_best.box, base_best.box) > 0.1:
                        best_dets, best_top = alt, alt_best.score
                if best_dets is not None:
                    dets = best_dets
                    enhanced = True

        # 小目标兜底：整图分数偏低时再用切片找一遍，取更好的那一组
        fallback = False
        if (not use_sahi) and dets and self.fallback_below > 0:
            full_top = max(d.score for d in dets)
            if full_top < self.fallback_below:
                dets2 = self._detect_native(img)
                top2 = max((d.score for d in dets2), default=0.0)
                if top2 > full_top:
                    # 切片能把置信度提上来，但切片框常常只框住签名的一条横画（几何偏小）。
                    # 两个框指向同一个目标时取并集：分数用切片的，几何用整图候选兜底。
                    full_best = max(dets, key=lambda d: d.score)
                    fb_best = max(dets2, key=lambda d: d.score)
                    if box_iou(full_best.box, fb_best.box) > 0.05:
                        merged = Detection(
                            box=union_box(full_best.box, fb_best.box),
                            score=fb_best.score,
                            source=fb_best.source + "+full",
                        )
                        rest = [d for d in dets2 if d is not fb_best and box_iou(d.box, merged.box) < 0.5]
                        dets = [merged] + rest
                    else:
                        dets = dets2
                    fallback, use_sahi = True, True

        # 过滤过小框（噪声触发）并做一次全局合并
        dets = [d for d in dets if d.area >= self.min_area]
        dets.sort(key=lambda d: d.score, reverse=True)
        dets = dets[: self.max_det]

        # 置信度校准（仅改展示/决策用的分数，排序不变；原始分数保留在 raw_score）
        if self._calib:
            for d in dets:
                d.raw_score = float(d.score)
                d.score = calibrate_score(d.score, self._calib)
            dets.sort(key=lambda d: d.score, reverse=True)

        elapsed = (time.perf_counter() - t0) * 1000.0
        best = dets[0] if dets else None
        return Stage1Result(
            detections=dets,
            has_signature=best is not None,
            best=best,
            elapsed_ms=elapsed,
            model=self.tag,
            sliced=use_sahi,
            fallback=fallback,
            enhanced=enhanced,
        )

    # --------------------------------------------------------- 原生切片实现
    def _detect_native(self, img: np.ndarray) -> list[Detection]:
        h, w = img.shape[:2]
        sw, sh = self.slice_wh  # type: ignore[misc]
        # 图像本身小于切片时，等价于整图推理
        if h <= sh and w <= sw:
            return self._parse(self._predict(img)[0], source=f"full:{Path(self.weights).stem}")

        tiles = make_tiles(h, w, (sw, sh), self.overlap)
        all_dets: list[Detection] = []
        for start in range(0, len(tiles), self.batch_slices):
            chunk = tiles[start : start + self.batch_slices]
            crops = [img[y1:y2, x1:x2] for (x1, y1, x2, y2) in chunk]
            results = self.model.predict(
                crops,
                conf=self.conf,
                iou=self.iou,
                imgsz=self._slice_imgsz,
                device=self.device,
                verbose=False,
                max_det=self.max_det,
            )
            for (x1, y1, _, _), res in zip(chunk, results):
                all_dets.extend(self._parse(res, offset=(x1, y1), source=f"sahi:{Path(self.weights).stem}"))

        if not all_dets:
            return []
        boxes = np.array([d.box for d in all_dets], dtype=np.float32)
        scores = np.array([d.score for d in all_dets], dtype=np.float32)
        keep = nms_boxes(boxes, scores, self.iou)
        return [all_dets[i] for i in keep]

    # -------------------------------------------------- 可选 sahi 库后端
    def _detect_sahi(self, img: np.ndarray) -> list[Detection]:
        if self._sahi_model is None:
            from sahi import AutoDetectionModel
            from sahi.utils.cv import read_image  # noqa: F401

            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=self.weights,
                confidence_threshold=self.conf,
                device=self.device,
            )
        from sahi.predict import get_sliced_prediction

        sw, sh = self.slice_wh  # type: ignore[misc]
        result = get_sliced_prediction(
            img,
            self._sahi_model,
            slice_height=sh,
            slice_width=sw,
            overlap_height_ratio=self.overlap,
            overlap_width_ratio=self.overlap,
            verbose=False,
        )
        dets = []
        for pred in result.object_prediction_list:
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            dets.append(
                Detection(
                    box=(float(x1), float(y1), float(x2), float(y2)),
                    score=float(pred.score.value),
                    source=f"sahi:{Path(self.weights).stem}",
                )
            )
        return dets
