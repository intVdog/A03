"""生成多方会签（客户 + 司机）回单数据。

不改变原有单签数据生成器，直接复用它的：
  * Layout（客户 slot / 司机 driver_slot）
  * 中英文字体渲染 alpha 蒙版（H._alpha_from_text）
  * 模糊/断裂模拟（H._break_alpha）
  * 贴签名、整图退化（G.degrade）

每个签名栏随机出现/缺签，并带清清晰度/完整性标签。输出目录与现有数据同构，
可直接被检测/质量评测脚本读取；额外的 `slots` 字段描述每个栏位的真值。

用法:
    python tools/gen_multisign_receipts.py --n 800 --out data/multisign --seed 101
    python tools/gen_multisign_receipts.py --n 200 --out data/multisign_eval --seed 202
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_handwriting_receipts as H  # noqa: E402
import gen_synthetic_receipts as G  # noqa: E402


DUAL_TEMPLATE = {
    "standard_bottom": "standard_bottom_dual",
    "wide_table": "wide_table_dual",
    "compact": "compact_dual",
}


def _box_inside_slot(slot: tuple[int, int, int, int], rng: random.Random) -> tuple[int, int, int, int]:
    """在签名栏内随机取一个足够大的签名框（与外扩/位置抖动类似）。"""
    sx1, sy1, sx2, sy2 = slot
    sw, sh = sx2 - sx1, sy2 - sy1
    x1 = sx1 + int(sw * rng.uniform(0.03, 0.14))
    x2 = sx2 - int(sw * rng.uniform(0.03, 0.12))
    y1 = sy1 + int(sh * rng.uniform(0.10, 0.23))
    y2 = sy2 - int(sh * rng.uniform(0.04, 0.14))
    x1, y1 = max(2, x1), max(2, y1)
    x2, y2 = max(x1 + 40, x2), max(y1 + 26, y2)
    return int(x1), int(y1), int(x2), int(y2)


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _sample_outside_box(rng: random.Random, W: int, H: int,
                         slot_px: tuple[int, int, int, int],
                         other_slot_px: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """在两个签名栏之外取一个框，用来模拟签错位置/额外签名。"""
    sx1, sy1, sx2, sy2 = slot_px
    bw, bh = sx2 - sx1, sy2 - sy1
    candidates = []
    candidates.append((
        sx1 + int(rng.uniform(0, 0.2 * W)), sy2 + int(0.012 * H),
        min(W - 8, sx1 + bw), min(H - 8, sy2 + int(0.012 * H) + bh),
    ))
    candidates.append((
        max(8, sx1 - int(bw * 1.05)), sy1,
        max(9, sx1 - int(bw * 0.05)), sy2,
    ))
    candidates.append((
        sx1, max(8, sy1 - int(bh * 1.25)), sx2, max(9, sy1 - int(bh * 0.25)),
    ))
    rng.shuffle(candidates)
    for box in candidates:
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(2, x1), max(2, y1)
        x2, y2 = min(W - 2, max(x1 + 40, x2)), min(H - 2, max(y1 + 26, y2))
        candidate = (x1, y1, x2, y2)
        if _boxes_overlap(candidate, slot_px) or _boxes_overlap(candidate, other_slot_px):
            continue
        return candidate
    # 兜底：放在页面上方空白区域；若仍冲突则放到最底部。
    for candidate in [
        (max(8, int(0.05 * W)), max(8, int(0.05 * H)),
         min(W - 8, int(0.25 * W)), max(32, int(0.10 * H))),
        (max(8, int(0.05 * W)), max(8, H - int(0.10 * H) - 4),
         min(W - 8, int(0.25 * W)), H - 4),
    ]:
        if not _boxes_overlap(candidate, slot_px) and not _boxes_overlap(candidate, other_slot_px):
            return candidate
    raise RuntimeError("无法找到不与签名栏重叠的栏外签名位置")


def _render_and_paste(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    rng: random.Random,
    cn_fonts: list[str],
    en_fonts: list[str],
    cn_ratio: float,
    broken_rate: float,
    blur_rate: float,
) -> dict | None:
    """渲染一个名字并贴到框内，返回该签名的真值与框。"""
    script = "cn" if rng.random() < cn_ratio else "en"
    if script == "cn":
        text = rng.choice(H.CN_NAMES)
        font_path = rng.choice(cn_fonts)
    else:
        text = rng.choice(H.EN_NAMES)
        font_path = rng.choice(en_fonts)

    x1, y1, x2, y2 = box
    alpha = H._alpha_from_text(text, (x2 - x1, y2 - y1), font_path, rng)
    if alpha is None:
        return None

    style = "clear"
    clarity, completeness = "clear", "complete"
    u = rng.random()
    if u < broken_rate:
        alpha = H._break_alpha(alpha, rng)
        style, completeness = "broken", "broken"
    elif u < broken_rate + blur_rate:
        alpha = cv2.GaussianBlur(alpha, (5, 5), rng.uniform(0.8, 1.6))
        alpha = (alpha.astype(np.float32) * rng.uniform(0.7, 0.95)).clip(0, 255).astype(np.uint8)
        style, clarity = "blur", "blur"

    img2, bbox = H._apply_alpha(img, box, alpha, rng)
    bx1, by1, bx2, by2 = bbox
    bx1, by1 = max(0, bx1 - 2), max(0, by1 - 2)
    bx2, by2 = min(img.shape[1], bx2 + 2), min(img.shape[0], by2 + 2)
    return {
        "img": img2,
        "box": [int(bx1), int(by1), int(bx2), int(by2)],
        "text": text,
        "script": script,
        "style": style,
        "clarity": clarity,
        "completeness": completeness,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--out", default="data/multisign")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--cn-ratio", type=float, default=0.8,
                    help="每份签名为中文的概率（另一部分为英文）")
    ap.add_argument("--broken", type=float, default=0.15)
    ap.add_argument("--blur", type=float, default=0.15)
    ap.add_argument("--extra", type=float, default=0.05,
                    help="额外在签名栏外签一份（签错位置）的概率")
    ap.add_argument("--none", type=float, default=0.10,
                    help="两栏都未签的概率")
    ap.add_argument("--only-customer", type=float, default=0.25)
    ap.add_argument("--only-driver", type=float, default=0.25)
    args = ap.parse_args()
    # 四个主要状态概率和为 1；both 为剩余概率。
    args.both = max(0.0, 1.0 - args.none - args.only_customer - args.only_driver)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    cn_fonts = [f for f in H.CN_FONTS if Path(f).exists()]
    en_fonts = [f for f in H.EN_FONTS if Path(f).exists()]
    if not cn_fonts or not en_fonts:
        raise SystemExit(f"缺少字体: cn={cn_fonts}, en={en_fonts}")

    metas: list[dict] = []
    layout_counts: Counter = Counter()
    state_counts: Counter = Counter()

    for i in range(args.n):
        layout = rng.choice(G.LAYOUTS)
        layout_counts[layout.name] += 1
        img, elements = G.draw_document(layout, rng)
        W, Hh = layout.canvas
        customer_slot = tuple(int(v) for v in elements["slot_px"])
        driver_slot = tuple(int(v) for v in elements["driver_slot_px"])

        u = rng.random()
        if u < args.none:
            state = "none"
        elif u < args.none + args.only_customer:
            state = "only_customer"
        elif u < args.none + args.only_customer + args.only_driver:
            state = "only_driver"
        else:
            state = "both"
        state_counts[state] += 1

        slot_plan = {
            "customer": state in ("both", "only_customer"),
            "driver": state in ("both", "only_driver"),
        }
        slots_meta: list[dict] = []
        yolo_labels: list[tuple[float, float, float, float]] = []
        for role, slot_px in (("customer", customer_slot), ("driver", driver_slot)):
            slot_meta = {
                "role": role,
                "required": True,
                "signed": bool(slot_plan[role]),
                "box_px": None,
                "clarity": "skipped",
                "completeness": "skipped",
                "style": "unsigned",
                "script": "",
                "text": "",
            }
            if slot_plan[role]:
                box = _box_inside_slot(slot_px, rng)
                res = _render_and_paste(
                    img, box, rng, cn_fonts, en_fonts,
                    args.cn_ratio, args.broken, args.blur,
                )
                if res is None:
                    slot_meta["signed"] = False
                    slot_meta["style"] = "render_failed"
                    slots_meta.append(slot_meta)
                    continue
                img = res["img"]
                x1, y1, x2, y2 = res["box"]
                slot_meta.update({
                    "box_px": res["box"],
                    "clarity": res["clarity"],
                    "completeness": res["completeness"],
                    "style": res["style"],
                    "script": res["script"],
                    "text": res["text"],
                })
                yolo_labels.append(((x1 + x2) / 2 / W, (y1 + y2) / 2 / Hh,
                                    (x2 - x1) / W, (y2 - y1) / Hh))
            slots_meta.append(slot_meta)

        # 可选的栏外额外签名：不参与客户/司机栏位，但会成为未分配检测框。
        extra_meta: list[dict] = []
        if rng.random() < args.extra:
            box = _sample_outside_box(rng, W, Hh, customer_slot, driver_slot)
            res = _render_and_paste(
                img, box, rng, cn_fonts, en_fonts,
                args.cn_ratio, 0.0, 0.0,
            )
            if res is not None:
                img = res["img"]
                x1, y1, x2, y2 = res["box"]
                yolo_labels.append(((x1 + x2) / 2 / W, (y1 + y2) / 2 / Hh,
                                    (x2 - x1) / W, (y2 - y1) / Hh))
                extra_meta.append({
                    "box_px": res["box"], "text": res["text"],
                    "script": res["script"], "kind": "out_of_slot",
                })

        signed_slots = [s for s in slots_meta if s["signed"]]
        has_signature = bool(signed_slots or extra_meta)
        if signed_slots:
            clarity = "blur" if any(s["clarity"] == "blur" for s in signed_slots) else "clear"
            completeness = (
                "broken" if any(s["completeness"] == "broken" for s in signed_slots) else "complete"
            )
            position = "out_slot" if extra_meta else "in_slot"
            first = signed_slots[0]
        elif extra_meta:
            clarity, completeness, position = "clear", "complete", "out_slot"
            first = extra_meta[0]
        else:
            clarity = completeness = position = "skipped"
            first = None

        img = G.degrade(img, rng)
        name = f"ms_{i:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        with open(out / "labels" / f"{name}.txt", "w", encoding="utf-8") as f:
            for cx, cy, bw, bh in yolo_labels:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        meta = {
            "id": i,
            "file": f"{name}.jpg",
            "template": DUAL_TEMPLATE.get(layout.name, "dual_sign"),
            "width": W,
            "height": Hh,
            "slot_norm": layout.slot,
            "company": elements["company"],
            "order_no": elements["order_no"],
            "has_signature": has_signature,
            "clarity": clarity,
            "completeness": completeness,
            "position": position,
            "n_boxes": len(yolo_labels),
            "signature_style": "multi",
            "script": first["script"] if first else "",
            "text": first["text"] if first else "",
            "box_px": first["box_px"] if first else None,
            "slot_state": state,
            "slots": slots_meta,
            "extra_signatures": extra_meta,
        }
        metas.append(meta)

    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    stats = {
        "n": len(metas),
        "layouts": dict(layout_counts),
        "states": dict(state_counts),
        "scripts": dict(Counter(
            s["script"] for m in metas for s in m["slots"] if s["signed"]
        )),
        "clarity": dict(Counter(m["clarity"] for m in metas)),
        "completeness": dict(Counter(m["completeness"] for m in metas)),
        "extra": sum(1 for m in metas if m["extra_signatures"]),
    }
    (out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"生成 {len(metas)} 张多方会签回单 -> {out}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
