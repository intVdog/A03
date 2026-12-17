"""实时摄像头下半部分双签：模板、位置/角色分配与判定逻辑。"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.camera_align import ReferenceTracker  # noqa: E402
from sigaudit.consensus import combine  # noqa: E402
from sigaudit.multisign import select_multi_template  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.position import TemplateStore  # noqa: E402
from sigaudit.schema import Detection, Stage1Result, Stage3Result  # noqa: E402


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = list(boxes)

    def detect(self, image, closeup=False, pre_enhanced=False):
        dets = [Detection(box=tuple(b), score=0.9) for b in self.boxes]
        s1 = Stage1Result(detections=dets, has_signature=bool(dets))
        s1.best = max(dets, key=lambda d: d.score) if dets else None
        return s1


class FakeGrader:
    def grade_box(self, img, box, pad_ratios=None, enhanced=False):
        return Stage3Result(clarity="pass", completeness="pass",
                            clarity_conf=0.95, completeness_conf=0.95)


CUSTOMER = (650, 560, 850, 660)
DRIVER = (100, 560, 300, 660)


def make_pipeline(boxes):
    cfg = PipelineConfig.from_yaml(ROOT / "configs" / "default.yaml")
    cfg.provenance.enabled = False
    cfg.decision.require_provenance = False
    cfg.camera.reference_image = str(ROOT / "configs" / "__no_camera_reference__.jpg")
    return SignatureAuditPipeline(cfg, detector=FakeDetector(boxes), grader=FakeGrader())


def test_camera_lower_template_is_multi_with_roles():
    store = TemplateStore(ROOT / "configs" / "templates.yaml")
    assert store.is_multi("camera_lower_dual")
    assert store.roles["camera_lower_dual"] == ["customer", "driver"]
    assert store.required["camera_lower_dual"] == [True, True]


def test_print_a4_dual_template_has_two_roles():
    store = TemplateStore(ROOT / "configs" / "templates.yaml")
    assert store.is_multi("print_a4_dual")
    assert store.roles["print_a4_dual"] == ["customer", "driver"]
    assert store.required["print_a4_dual"] == [True, True]
    assert len(store.templates["print_a4_dual"]) == 2


def test_static_auto_multi_does_not_select_camera_template():
    store = TemplateStore(ROOT / "configs" / "templates.yaml")
    dets = [
        Detection(box=(600, 780, 900, 830), score=0.9),
        Detection(box=(100, 780, 300, 830), score=0.9),
    ]
    selected = select_multi_template(store, dets, (1000, 1000))
    assert selected is not None
    assert not selected.startswith("camera_")


def test_realtime_dual_assigns_roles_and_passes():
    pipe = make_pipeline([CUSTOMER, DRIVER])
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    res = pipe.run(img, template="camera_lower_dual",
                   position_method="template", closeup=True, image_name="dual")

    assert res.multisign.enabled
    assert res.multisign.template == "camera_lower_dual"
    assert [s.role for s in res.multisign.slots] == ["customer", "driver"]
    assert all(s.signed and s.position_ok for s in res.multisign.slots)
    assert res.verdict == "pass"


def test_camera_view_auto_locks_slots_to_detections():
    pipe = make_pipeline([(620, 860, 840, 960), (80, 860, 300, 960)])
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    res = pipe.run(img, template="camera_lower_dual",
                   position_method="template", closeup=True, camera_view=True,
                   image_name="auto-slots")

    assert res.verdict == "pass"
    assert res.preprocess["auto_slots"]["method"] == "detections"
    assert [s.role for s in res.multisign.slots] == ["customer", "driver"]
    assert all(s.signed and s.position_ok for s in res.multisign.slots)
    assert res.multisign.template == "camera_lower_dual"


def test_static_uses_printed_positions_and_50_percent_rule():
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    # 客户签名 54% 落在印刷栏内，司机完整在栏内 -> 合格
    pipe = make_pipeline([(600, 760, 750, 840), (100, 800, 250, 880)])
    res = pipe.run(img, template="print_a4_dual", position_method="template",
                   closeup=False, image_name="static-offset-pass")
    assert "auto_slots" not in res.preprocess
    assert res.verdict == "pass"

    # 按外扩栏位计算本会通过，但按实际印刷框重叠不足 50% -> 必须不合格
    pipe = make_pipeline([(600, 740, 750, 820), (100, 800, 250, 880)])
    res = pipe.run(img, template="print_a4_dual", position_method="template",
                   closeup=False, image_name="static-base-overlap-reject")
    assert res.verdict == "reject"
    assert "slot_mismatch_customer" in res.reasons

    # 客户签名完全偏到栏外（重叠 0%）-> 不合格
    pipe = make_pipeline([(600, 600, 750, 680), (100, 800, 250, 880)])
    res = pipe.run(img, template="print_a4_dual", position_method="template",
                   closeup=False, image_name="static-offset-reject")
    assert res.verdict == "reject"
    assert "slot_mismatch_customer" in res.reasons


def test_static_wide_table_rejects_driver_outside_printed_box():
    pipe = make_pipeline([(600, 820, 900, 870), (120, 600, 300, 700)])
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    res = pipe.run(img, template="wide_table_dual", position_method="template",
                   closeup=False, image_name="static-wide-offset")
    assert res.verdict == "reject"
    assert "slot_mismatch_driver" in res.reasons


def test_realtime_dual_missing_driver_rejects():
    pipe = make_pipeline([CUSTOMER])
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    res = pipe.run(img, template="camera_lower_dual",
                   position_method="template", closeup=True, image_name="driver_missing")

    assert res.multisign.enabled
    assert res.multisign.missing_roles == ["driver"]
    assert res.verdict == "reject"


def test_precheck_without_signature_can_start_sampling():
    pipe = make_pipeline([])
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(600, 800, 3), dtype=np.uint8)

    assert pipe.precheck(img, require_signature=False)["ready"] is True
    assert pipe.precheck(img, require_signature=True)["ready"] is False


def test_dual_consensus_prefers_complete_frames_and_keeps_majority_guard():
    img = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    good = make_pipeline([CUSTOMER, DRIVER]).run(
        img, template="camera_lower_dual", position_method="template",
        closeup=True, image_name="good")
    missing = make_pipeline([CUSTOMER]).run(
        img, template="camera_lower_dual", position_method="template",
        closeup=True, image_name="missing")

    out = combine([good, missing, missing])
    assert out.verdict == "manual"
    assert out.consensus["dual_mode"] is True
    assert out.consensus["multisign_majority"] is False

    out2 = combine([good, good, missing])
    assert out2.verdict == "pass"
    assert out2.consensus["multisign_majority"] is True


def test_camera_template_maps_to_source_frame_with_quad():
    cfg = PipelineConfig.from_yaml(ROOT / "configs" / "default.yaml")
    cfg.camera.reference_image = str(ROOT / "configs" / "__no_camera_reference__.jpg")
    pipe = SignatureAuditPipeline(cfg)
    position = pipe._position_for("template")
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    quad = np.array([[100, 80], [700, 60], [710, 520], [90, 540]], dtype=np.int32)
    cv2.fillConvexPoly(img, quad, (240, 240, 240))
    for y in range(200, 500, 60):
        cv2.line(img, (150, y), (650, y), (80, 80, 80), 2)

    name, info = pipe._map_camera_template("camera_lower_dual", img, position)
    assert name == "camera_lower_dual__live"
    assert info is not None
    live = position.template_checker.store.templates[name]
    assert len(live) == 2
    assert position.template_checker.store.roles[name] == ["customer", "driver"]
    assert all(0.0 <= s[0] < s[2] <= 1.0 and 0.0 <= s[1] < s[3] <= 1.0 for s in live)


def test_reference_tracker_follows_moved_receipt(tmp_path):
    store = TemplateStore(ROOT / "configs" / "templates.yaml")
    ref_img = cv2.imread(str(ROOT / "data" / "samples" / "lowerhalf_dual.jpg"))
    rects = store.templates["camera_lower_dual"]
    meta = {"slots": [
        {"role": store.roles["camera_lower_dual"][i],
         "required": bool(store.required["camera_lower_dual"][i]),
         "rect": list(rect)}
        for i, rect in enumerate(rects)
    ]}
    ref_path = tmp_path / "reference.jpg"
    cv2.imwrite(str(ref_path), ref_img)
    ref_path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    tracker = ReferenceTracker(ref_path, ref_path.with_suffix(".json"))

    h, w = ref_img.shape[:2]
    quad = np.array([[200, 90], [1000, 70], [1010, 590], [180, 610]], dtype=np.float32)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, quad)
    query = cv2.warpPerspective(ref_img, H, (1120, 630))
    mapped = tracker.map_to_frame(query)
    assert mapped is not None
    assert [s["role"] for s in mapped["slots"]] == ["customer", "driver"]

    for i, slot in enumerate(mapped["slots"]):
        x1, y1, x2, y2 = rects[i]
        pts = np.array([[[x1 * w, y1 * h], [x2 * w, y1 * h],
                         [x2 * w, y2 * h], [x1 * w, y2 * h]]], dtype=np.float32)
        expected = cv2.perspectiveTransform(pts, H)[0]
        exp = (expected[:, 0].min() / 1120, expected[:, 1].min() / 630,
               expected[:, 0].max() / 1120, expected[:, 1].max() / 630)
        assert all(abs(slot["rect"][k] - exp[k]) < 0.03 for k in range(4))


def test_pipeline_prefers_reference_tracking(tmp_path):
    store = TemplateStore(ROOT / "configs" / "templates.yaml")
    ref_img = cv2.imread(str(ROOT / "data" / "samples" / "lowerhalf_dual.jpg"))
    rects = store.templates["camera_lower_dual"]
    meta = {"slots": [
        {"role": store.roles["camera_lower_dual"][i],
         "required": bool(store.required["camera_lower_dual"][i]),
         "rect": list(rect)}
        for i, rect in enumerate(rects)
    ]}
    ref_path = tmp_path / "reference.jpg"
    cv2.imwrite(str(ref_path), ref_img)
    ref_path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")

    cfg = PipelineConfig.from_yaml(ROOT / "configs" / "default.yaml")
    cfg.camera.reference_image = str(ref_path)
    pipe = SignatureAuditPipeline(cfg)
    h, w = ref_img.shape[:2]
    quad = np.array([[200, 90], [1000, 70], [1010, 590], [180, 610]], dtype=np.float32)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    query = cv2.warpPerspective(ref_img, cv2.getPerspectiveTransform(src, quad), (1120, 630))
    position = pipe._position_for("template")
    name, info = pipe._map_camera_template("camera_lower_dual", query, position)
    assert name.endswith("__live")
    assert info is not None and info.get("method") in ("sift", "orb")
    assert len(position.template_checker.store.templates[name]) == 2
