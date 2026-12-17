"""多方会签的单元测试（不加载检测/质量模型，使用假检测框和假评分器）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.decision import DecisionMaker, DecisionPolicy  # noqa: E402
from sigaudit.multisign import MultiSignValidator, select_multi_template  # noqa: E402
from sigaudit.position import TemplateStore  # noqa: E402
from sigaudit.schema import Detection, Stage1Result, Stage2Result, Stage3Result  # noqa: E402


class FakeGrader:
    def __init__(self, *, customer_fail=False, driver_fail=False,
                 customer_uncertain=False, driver_uncertain=False):
        self.customer_fail = customer_fail
        self.driver_fail = driver_fail
        self.customer_uncertain = customer_uncertain
        self.driver_uncertain = driver_uncertain

    def grade_box(self, img, box, **kwargs):
        is_customer = box[0] >= 500
        fail = self.customer_fail if is_customer else self.driver_fail
        uncertain = self.customer_uncertain if is_customer else self.driver_uncertain
        if fail:
            return Stage3Result(clarity="fail", completeness="pass",
                                clarity_conf=0.8, completeness_conf=0.8)
        if uncertain:
            return Stage3Result(clarity="uncertain", completeness="pass",
                                clarity_conf=0.5, completeness_conf=0.8)
        return Stage3Result(clarity="pass", completeness="pass",
                            clarity_conf=0.95, completeness_conf=0.95)


def make_store():
    return TemplateStore(ROOT / "configs" / "templates.yaml")


def make_detections(*boxes, score=0.9):
    return [Detection(box=tuple(b), score=score) for b in boxes]


CUSTOMER = (600, 780, 900, 830)
DRIVER = (100, 780, 300, 830)
OUTSIDE = (600, 600, 900, 650)


def run_validator(detections, grader=None):
    store = make_store()
    validator = MultiSignValidator(store)
    ms = validator.run(
        np.zeros((1000, 1000, 3), dtype=np.uint8),
        detections,
        "standard_bottom_dual",
        (1000, 1000),
        grader or FakeGrader(),
    )
    return ms


def make_s1(detections):
    s1 = Stage1Result(detections=list(detections), has_signature=bool(detections))
    s1.best = max(detections, key=lambda d: d.score) if detections else None
    return s1


def test_template_roles_are_parsed():
    store = make_store()
    assert store.roles["standard_bottom_dual"] == ["customer", "driver"]
    assert store.required["standard_bottom_dual"] == [True, True]
    assert store.is_multi("standard_bottom_dual")
    assert not store.is_multi("standard_bottom")
    assert store.roles["standard_bottom"] == ["signature"]


def test_both_signed():
    ms = run_validator(make_detections(CUSTOMER, DRIVER))
    assert ms.enabled and ms.all_required_signed
    assert ms.missing_roles == []
    assert len(ms.slots) == 2
    assert all(s.signed for s in ms.slots)
    assert [s.role for s in ms.slots] == ["customer", "driver"]


def test_only_customer_signed():
    ms = run_validator(make_detections(CUSTOMER))
    assert ms.missing_roles == ["driver"]
    assert ms.n_signed_required == 1
    assert ms.slots[0].signed and not ms.slots[1].signed


def test_only_driver_signed():
    ms = run_validator(make_detections(DRIVER))
    assert ms.missing_roles == ["customer"]
    assert ms.slots[0].signed is False and ms.slots[1].signed is True


def test_no_signature():
    ms = run_validator([])
    assert ms.missing_roles == ["customer", "driver"]
    assert ms.n_signed_required == 0
    assert all(not s.signed for s in ms.slots)


def test_duplicate_signature_in_one_slot():
    # 同栏位两个框：一个分配，一个成为 duplicate。
    ms = run_validator(make_detections(CUSTOMER, (610, 785, 890, 828)))
    assert ms.n_signed_required == 1
    assert ms.missing_roles == ["driver"]
    assert ms.has_duplicate
    assert not ms.has_out_of_slot


def test_out_of_slot_signature():
    ms = run_validator(make_detections(CUSTOMER, DRIVER, OUTSIDE))
    assert ms.all_required_signed
    assert ms.has_out_of_slot
    assert not ms.has_duplicate
    assert ms.extras[0].kind == "out_of_slot"


def test_auto_selects_multi_template_only_with_both_slots():
    store = make_store()
    both = make_detections(CUSTOMER, DRIVER)
    selected = select_multi_template(store, both, (1000, 1000))
    assert selected is not None and store.is_multi(selected)
    # 一个签名不应被 auto 错当成多签模板
    assert select_multi_template(store, both[:1], (1000, 1000)) is None


def test_signature_far_from_slot_is_mismatch():
    # 两个签名框中心在栏内，但都超过一半在栏位外 -> 重叠不足 50%，应判不匹配。
    customer = (450, 700, 1050, 900)
    driver = (0, 700, 400, 900)
    ms = run_validator(make_detections(customer, driver))
    assert all(s.signed for s in ms.slots)
    assert ms.slot_mismatch_roles == ["customer", "driver"]
    d = decide(ms, s1=make_s1(make_detections(customer, driver)))
    assert d.verdict == "reject"
    assert "slot_mismatch_customer" in d.reasons
    assert "slot_mismatch_driver" in d.reasons


def test_off_slot_signature_assigned_to_nearest_slot():
    # 双签模式不再用距离丢弃签名：越过栏位边界的签名归到最近空栏，
    # 再按 50% 重叠率判"不匹配"，而不是把它当成缺签。
    store = make_store()
    validator = MultiSignValidator(store)
    ms = validator.run(
        np.zeros((1000, 1000, 3), dtype=np.uint8),
        make_detections((410, 750, 610, 850), (270, 750, 470, 850)),
        "standard_bottom_dual",
        (1000, 1000),
        FakeGrader(),
    )
    assert all(s.signed for s in ms.slots)
    assert ms.missing_roles == []
    assert ms.slot_mismatch_roles == ["customer", "driver"]


def decide(ms, s1=None, grader=None):
    dets = s1.detections if s1 else make_detections(CUSTOMER, DRIVER)
    s1 = s1 or make_s1(dets)
    return DecisionMaker(DecisionPolicy(require_provenance=False)).decide(
        s1, Stage2Result(status="pass"), Stage3Result(clarity="pass", completeness="pass"),
        None, multisign=ms,
    )


def test_decision_all_signed_passes():
    ms = run_validator(make_detections(CUSTOMER, DRIVER))
    d = decide(ms)
    assert d.verdict == "pass"
    assert d.reasons == []


def test_decision_missing_required_rejects():
    ms = run_validator(make_detections(CUSTOMER))
    d = decide(ms, s1=make_s1(make_detections(CUSTOMER)))
    assert d.verdict == "reject"
    assert d.reasons == ["missing_signature_driver"]


def test_decision_quality_fail_role_specific():
    ms = run_validator(make_detections(CUSTOMER, DRIVER), FakeGrader(customer_fail=True))
    d = decide(ms)
    assert d.verdict == "reject"
    assert d.reasons == ["blur_customer"]


def test_decision_quality_uncertain_is_manual():
    ms = run_validator(make_detections(CUSTOMER, DRIVER), FakeGrader(driver_uncertain=True))
    d = decide(ms)
    assert d.verdict == "manual"
    assert d.reasons == ["uncertain_quality"]


def test_decision_duplicate_rejects():
    ms = run_validator(make_detections(CUSTOMER, (610, 785, 890, 828), DRIVER))
    d = decide(ms)
    assert d.verdict == "reject"
    assert "duplicate_signature" in d.reasons


def test_single_sign_path_unchanged():
    dets = make_detections(CUSTOMER)
    s1 = make_s1(dets)
    d = DecisionMaker(DecisionPolicy(require_provenance=False)).decide(
        s1, Stage2Result(status="pass"),
        Stage3Result(clarity="pass", completeness="pass",
                     clarity_conf=0.95, completeness_conf=0.95),
    )
    assert d.verdict == "pass"
