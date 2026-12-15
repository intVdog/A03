"""把 Label Studio 导出的检测 JSON 转回 YOLO 标签。

用法:
    python tools/import_labelstudio.py --json labelstudio_export.json \
        --images data/detection/images/test --out data/detection/labels/test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from urllib.parse import unquote

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--images", required=True, help="图片目录（用于补全缺失的尺寸）")
    ap.add_argument("--out", required=True, help="YOLO 标签输出目录")
    ap.add_argument("--class-map", default="signature:0", help="标签名:类别号，逗号分隔")
    args = ap.parse_args()

    class_map = {}
    for item in args.class_map.split(","):
        name, _, idx = item.partition(":")
        class_map[name.strip()] = int(idx)
    default_cls = next(iter(class_map.values()), 0)

    tasks = json.loads(Path(args.json).read_text(encoding="utf-8"))
    img_dir = Path(args.images)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_tasks = n_boxes = 0
    for task in tasks:
        image_ref = (task.get("data") or {}).get("image", "")
        name = Path(unquote(image_ref.split("?")[-1] if "?" in image_ref else image_ref)).name
        if not name:
            continue
        results = []
        for ann in task.get("annotations") or []:
            results.extend(ann.get("result") or [])
        lines = []
        for r in results:
            if r.get("type") != "rectanglelabels":
                continue
            v = r.get("value") or {}
            labels = v.get("rectanglelabels") or []
            if not labels:
                continue
            cls = class_map.get(labels[0], default_cls)
            cx = (float(v.get("x", 0)) + float(v.get("width", 0)) / 2) / 100.0
            cy = (float(v.get("y", 0)) + float(v.get("height", 0)) / 2) / 100.0
            bw = float(v.get("width", 0)) / 100.0
            bh = float(v.get("height", 0)) / 100.0
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_boxes += 1
        stem = Path(name).stem
        if lines:
            (out_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        elif (img_dir / name).exists():
            # 有标注任务但空结果：显式写空文件，作为"无签名"负样本
            (out_dir / f"{stem}.txt").write_text("", encoding="utf-8")
        n_tasks += 1
    print(f"处理 {n_tasks} 个任务，写入 {n_boxes} 个框 -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
