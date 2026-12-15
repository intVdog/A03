"""生成中英文手写签名回单（带质量/位置标签），用于补齐跨文种签名数据。

与 gen_synthetic_receipts.py 共用回单底版与退化逻辑，只把签名内容换成：
  * 中文：楷体 / 汉仪相思体 渲染的中文姓名（含旋转、拉伸、轻微模糊）
  * 英文：Z003 花体渲染的英文姓名
并随机生成 清晰/模糊、完整/断裂、栏内/栏外、有/无签名 四类标签。

输出（与 data/synthetic 同构，可直接被 prepare_dataset / build_quality_dataset 读取）:
    images/*.jpg, labels/*.txt (YOLO), meta.jsonl

用法:
    python tools/gen_handwriting_receipts.py --n 800 --out data/handwriting
    python tools/gen_handwriting_receipts.py --n 200 --out data/handwriting_eval
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_synthetic_receipts as G  # noqa: E402

CN_FONTS = [
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/wps-office/HTYYXSTJ.ttf",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]
EN_FONTS = ["/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf"]

CN_NAMES = ["张伟", "王芳", "李娜", "刘敏", "陈静", "杨洋", "赵磊", "黄强", "周勇", "吴军",
            "徐杰", "孙涛", "马明", "朱超", "胡霞", "郭平", "何林", "高远", "林峰", "罗丹"]
EN_NAMES = ["John Smith", "Zhang Wei", "Li Na", "Wang Fang", "Mike Chen", "Anna Liu",
            "David Xu", "Grace Yang", "Peter Wang", "Linda Sun", "Tom Zhao", "Amy Zhou"]


def _alpha_from_text(text: str, size: tuple[int, int], font_path: str, rng: random.Random) -> np.ndarray | None:
    """把一段文字渲染成 alpha 蒙版（带旋转/伸缩/倾斜），适配到目标框。"""
    w, h = size
    font_size = int(h * rng.uniform(0.52, 0.78))
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:  # noqa: BLE001
        return None
    pad = 30
    tmp = Image.new("L", (max(1, w) + pad * 2, max(1, h) + pad * 2), 0)
    d = ImageDraw.Draw(tmp)
    tw = d.textlength(text, font=font)
    x = pad + (w - tw) / 2 + rng.uniform(-0.05, 0.05) * w
    y = pad + (h - font_size) / 2 + rng.uniform(-0.08, 0.08) * h
    d.text((x, y), text, font=font, fill=255)
    tmp = tmp.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, expand=True)
    tmp = tmp.resize((max(1, int(tmp.width * rng.uniform(0.85, 1.15))), tmp.height), Image.BICUBIC)
    arr = np.array(tmp)
    ys, xs = np.where(arr > 24)
    if len(xs) == 0:
        return None
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = min((w * 0.92) / arr.shape[1], (h * 0.80) / arr.shape[0])
    nw, nh = max(1, int(arr.shape[1] * scale)), max(1, int(arr.shape[0] * scale))
    arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w), dtype=np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = arr
    return out


def _break_alpha(alpha: np.ndarray, rng: random.Random) -> np.ndarray:
    """模拟"写到一半/漏笔"：删除部分连通笔画或一道横向笔画带。"""
    out = alpha.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats((alpha > 24).astype(np.uint8), 8)
    if n > 3:
        candidates = list(range(1, n))
        rng.shuffle(candidates)
        ink = (alpha > 24).sum()
        for cid in candidates:
            if rng.random() < 0.5:
                continue
            out[lab == cid] = 0
            if (out > 24).sum() < 0.55 * ink:
                break
        if (out > 24).sum() < 0.2 * ink:  # 删多了 -> 只删一条带
            out = alpha.copy()
            h, w = alpha.shape
            x0 = int(rng.uniform(0.25, 0.55) * w)
            x1 = x0 + int(rng.uniform(0.15, 0.3) * w)
            out[:, x0:x1] = 0
    else:
        h, w = alpha.shape
        x0 = int(rng.uniform(0.25, 0.55) * w)
        x1 = x0 + int(rng.uniform(0.15, 0.3) * w)
        out[:, x0:x1] = 0
    return out


def _apply_alpha(img: np.ndarray, box: tuple[int, int, int, int], alpha: np.ndarray,
                 rng: random.Random) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """把 alpha 蒙版以蓝黑墨水贴到回单上，返回 (图像, 真实墨迹包围盒)。"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    alpha = alpha[:h, :w] if alpha.shape[0] >= h and alpha.shape[1] >= w else cv2.resize(alpha, (w, h))
    ink = np.array([rng.randint(95, 145), rng.randint(25, 55), rng.randint(20, 50)], dtype=np.float32)
    a = (alpha.astype(np.float32) / 255.0)[..., None] * rng.uniform(0.82, 1.0)
    region = img[y1:y2, x1:x2].astype(np.float32)
    img[y1:y2, x1:x2] = (region * (1 - a) + ink * a).clip(0, 255).astype(np.uint8)
    ys, xs = np.where(alpha > 24)
    if len(xs) == 0:
        return img, box
    return img, (x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()), y1 + int(ys.max()))


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--out", default="data/handwriting")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cn-ratio", type=float, default=0.6)
    ap.add_argument("--unsigned", type=float, default=0.12)
    ap.add_argument("--blur", type=float, default=0.15)
    ap.add_argument("--broken", type=float, default=0.17)
    ap.add_argument("--out-slot", type=float, default=0.10)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    cn_fonts = [f for f in CN_FONTS if Path(f).exists()]
    en_fonts = [f for f in EN_FONTS if Path(f).exists()]

    metas = []
    for i in range(args.n):
        layout = rng.choice(G.LAYOUTS)
        img, elements = G.draw_document(layout, rng)
        W, H = layout.canvas
        sx1, sy1, sx2, sy2 = elements["slot_px"]
        meta = {
            "id": i, "template": layout.name, "width": W, "height": H, "slot_norm": layout.slot,
            "company": elements["company"], "order_no": elements["order_no"],
            "has_signature": True, "clarity": "clear", "completeness": "complete",
            "position": "in_slot", "n_boxes": 0,
        }
        labels = []

        if rng.random() >= args.unsigned:
            u = rng.random()
            if u < args.out_slot:
                bw, bh = sx2 - sx1, sy2 - sy1
                mode = rng.choice(["below", "left", "above"])
                if mode == "below":
                    box = (sx1 + int(rng.uniform(0, 0.2 * W)), sy2 + int(0.012 * H),
                           min(W - 8, sx1 + bw), min(H - 8, sy2 + int(0.012 * H) + bh))
                elif mode == "left":
                    box = (max(8, sx1 - int(bw * 1.05)), sy1, max(9, sx1 - int(bw * 0.05)), sy2)
                else:
                    box = (sx1, max(8, sy1 - int(bh * 1.25)), sx2, max(9, sy1 - int(bh * 0.25)))
                meta["position"] = "out_slot"
            else:
                box = (sx1 + int((sx2 - sx1) * rng.uniform(0.02, 0.14)),
                       sy1 + int((sy2 - sy1) * rng.uniform(0.12, 0.24)),
                       sx2 - int((sx2 - sx1) * rng.uniform(0.02, 0.12)),
                       sy2 - int((sy2 - sy1) * rng.uniform(0.04, 0.16)))
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(2, x1), max(2, y1)
            x2, y2 = min(W - 2, max(x1 + 40, x2)), min(H - 2, max(y1 + 26, y2))

            script = "cn" if rng.random() < args.cn_ratio else "en"
            if script == "cn":
                text = rng.choice(CN_NAMES)
                font_path = rng.choice(cn_fonts)
            else:
                text = rng.choice(EN_NAMES)
                font_path = rng.choice(en_fonts)

            alpha = _alpha_from_text(text, (x2 - x1, y2 - y1), font_path, rng)
            if alpha is None:
                continue
            u2 = rng.random()
            if u2 < args.broken:
                alpha = _break_alpha(alpha, rng)
                meta["completeness"] = "broken"
                style = "broken"
            elif u2 < args.broken + args.blur:
                alpha = cv2.GaussianBlur(alpha, (5, 5), rng.uniform(0.8, 1.6))
                alpha = (alpha.astype(np.float32) * rng.uniform(0.7, 0.95)).clip(0, 255).astype(np.uint8)
                meta["clarity"] = "blur"
                style = "blur"
            else:
                style = "clear"

            img, bbox = _apply_alpha(img, (x1, y1, x2, y2), alpha, rng)
            bx1, by1, bx2, by2 = bbox
            bx1, by1 = max(0, bx1 - 2), max(0, by1 - 2)
            bx2, by2 = min(W, bx2 + 2), min(H, by2 + 2)
            labels.append(((bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H, (bx2 - bx1) / W, (by2 - by1) / H))
            meta["box_px"] = [bx1, by1, bx2, by2]
            meta["signature_style"] = style
            meta["script"] = script
            meta["text"] = text
        else:
            meta["has_signature"] = False
            meta["clarity"] = "skipped"
            meta["completeness"] = "skipped"
            meta["position"] = "skipped"

        img = G.degrade(img, rng)
        meta["n_boxes"] = len(labels)
        name = f"hwr_{i:05d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        with open(out / "labels" / f"{name}.txt", "w", encoding="utf-8") as f:
            for cx, cy, bw, bh in labels:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        meta["file"] = f"{name}.jpg"
        metas.append(meta)

    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    from collections import Counter

    print(f"生成 {len(metas)} 张中英文手写签名回单 -> {out}")
    print("  文种    :", Counter(m.get("script", "无签名") for m in metas))
    print("  有无签名:", Counter(m["has_signature"] for m in metas))
    print("  清晰度  :", Counter(m["clarity"] for m in metas))
    print("  完整性  :", Counter(m["completeness"] for m in metas))
    print("  位置    :", Counter(m["position"] for m in metas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
