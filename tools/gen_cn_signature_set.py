"""生成"中文手写体签名"回单，用于检验中文签名上的检测置信度/召回。

与 gen_synthetic_receipts.py 的唯一差别：签名不再是抽象连笔，而是把中文姓名
用楷体（AR PL UKai）渲染后做旋转/缩放/轻微抖动贴进签名栏 —— 更接近真实中文签名
的字形密度与结构。

输出: data/_cn_sig/images/*.jpg + labels/*.txt + meta.jsonl
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gen_synthetic_receipts as G  # noqa: E402

FONTS = [
    "/usr/share/fonts/truetype/arphic/ukai.ttc",          # 楷体，最接近手写
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]
NAMES = ["张伟", "王芳", "李娜", "刘敏", "陈静", "杨洋", "赵磊", "黄强", "周勇",
         "吴军", "徐杰", "孙涛", "马明", "朱超", "胡霞", "郭平", "何林", "高远"]


def render_cn(name: str, size: tuple[int, int], font_path: str, rng: random.Random):
    """把中文姓名渲染成 alpha 蒙版（含随机旋转），返回 (alpha, ink_bbox)。"""
    w, h = size
    font_size = int(h * rng.uniform(0.55, 0.78))
    font = ImageFont.truetype(font_path, font_size)
    pad = 24
    tmp = Image.new("L", (w + pad * 2, h + pad * 2), 0)
    d = ImageDraw.Draw(tmp)
    tw = d.textlength(name, font=font)
    x = pad + (w - tw) / 2 + rng.uniform(-0.06, 0.06) * w
    y = pad + (h - font_size) / 2 + rng.uniform(-0.08, 0.08) * h
    d.text((x, y), name, font=font, fill=255)
    ang = rng.uniform(-7, 7)
    tmp = tmp.rotate(ang, resample=Image.BICUBIC, expand=True)
    # 轻微横向伸缩，减少"印刷体"的规整感
    stretch = rng.uniform(0.85, 1.15)
    tmp = tmp.resize((max(1, int(tmp.width * stretch)), tmp.height), Image.BICUBIC)
    arr = np.array(tmp)
    arr = cv2.resize(arr, (max(1, int(arr.shape[1] * w / max(1, arr.shape[1]))), arr.shape[0]))
    # 裁剪到实际墨迹
    ys, xs = np.where(arr > 24)
    if len(xs) == 0:
        return None, None
    arr = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    # 放进目标框，留边距
    scale = min((w * 0.92) / arr.shape[1], (h * 0.80) / arr.shape[0])
    nw, nh = max(1, int(arr.shape[1] * scale)), max(1, int(arr.shape[0] * scale))
    arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w), dtype=np.uint8)
    ox = (w - nw) // 2
    oy = (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = arr
    return canvas, (ox, oy, ox + nw, oy + nh)


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    out = Path("data/cn_signature")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)

    metas = []
    for i in range(n):
        layout = rng.choice(G.LAYOUTS)
        img, elements = G.draw_document(layout, rng)
        W, H = layout.canvas
        sx1, sy1, sx2, sy2 = elements["slot_px"]
        box = (sx1 + int((sx2 - sx1) * rng.uniform(0.04, 0.12)),
               sy1 + int((sy2 - sy1) * rng.uniform(0.14, 0.24)),
               sx2 - int((sx2 - sx1) * rng.uniform(0.04, 0.10)),
               sy2 - int((sy2 - sy1) * rng.uniform(0.06, 0.14)))
        w, h = box[2] - box[0], box[3] - box[1]
        name = rng.choice(NAMES)
        font_path = next((f for f in FONTS if Path(f).exists()), None)
        alpha, _ = render_cn(name, (w, h), font_path, rng)
        if alpha is None:
            continue
        # 墨迹颜色：蓝黑/纯黑
        ink = np.array([rng.randint(95, 145), rng.randint(25, 55), rng.randint(20, 50)], dtype=np.float32)
        alpha_f = alpha.astype(np.float32) / 255.0
        if rng.random() < 0.25:  # 轻微模糊（相机失焦）
            alpha_f = cv2.GaussianBlur(alpha_f, (3, 3), 0.6)
        a = alpha_f[..., None] * rng.uniform(0.82, 1.0)
        region = img[box[1]:box[3], box[0]:box[2]].astype(np.float32)
        img[box[1]:box[3], box[0]:box[2]] = (region * (1 - a) + ink * a).clip(0, 255).astype(np.uint8)

        ys, xs = np.where(alpha > 24)
        x1, y1 = box[0] + int(xs.min()), box[1] + int(ys.min())
        x2, y2 = box[0] + int(xs.max()), box[1] + int(ys.max())
        x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(W, x2 + 2), min(H, y2 + 2)

        img = G.degrade(img, rng)
        fn = f"cn_{i:04d}"
        cv2.imwrite(str(out / "images" / f"{fn}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        with open(out / "labels" / f"{fn}.txt", "w", encoding="utf-8") as f:
            f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        metas.append({"file": f"{fn}.jpg", "pattern": "cn", "text": name, "template": layout.name,
                      "box_px": [x1, y1, x2, y2], "width": W, "height": H})
    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"生成 {len(metas)} 张中文签名回单 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
