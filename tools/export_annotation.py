"""把项目数据导出为 Label Studio / LabelImg 可用的标注格式。

支持:
  * Label Studio 目标检测 JSON（rectanglelabels，百分比坐标）+ 配套标注配置 XML
  * LabelImg / Pascal VOC XML（每张图一个 .xml）+ classes.txt

用法:
    python tools/export_annotation.py --split test --max 200 --out outputs/annotation
    python tools/export_annotation.py --split test --format labelstudio
    python tools/export_annotation.py --split test --format voc
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image_size(path: Path) -> tuple[int, int] | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    return w, h


def read_yolo(label_path: Path, w: int, h: int) -> list[tuple[float, float, float, float, int, str]]:
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h, cls, "signature"))
    return out


def export_labelstudio(images: list[Path], labels_dir: Path, out_dir: Path, split: str) -> int:
    tasks = []
    for img_path in images:
        size = read_image_size(img_path)
        if size is None:
            continue
        w, h = size
        boxes = read_yolo(labels_dir / f"{img_path.stem}.txt", w, h)
        results = []
        for x1, y1, bw, bh, _cls, name in boxes:
            results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": w,
                "original_height": h,
                "image_rotation": 0,
                "value": {
                    "rotation": 0,
                    "x": round(x1 / w * 100, 4),
                    "y": round(y1 / h * 100, 4),
                    "width": round(bw / w * 100, 4),
                    "height": round(bh / h * 100, 4),
                    "rectanglelabels": [name],
                },
            })
        tasks.append({
            "data": {"image": f"/data/local-files/?d={split}/images/{img_path.name}"},
            "annotations": [{"result": results, "ground_truth": True}],
            "predictions": [],
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "labelstudio.json").write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    config = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" showInline="true">
    <Label value="signature" background="#4f6ef7"/>
  </RectangleLabels>
</View>
"""
    (out_dir / "labelstudio_config.xml").write_text(config, encoding="utf-8")
    return len(tasks)


def export_voc(images: list[Path], labels_dir: Path, out_dir: Path) -> int:
    voc_dir = out_dir / "voc"
    voc_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in images:
        size = read_image_size(img_path)
        if size is None:
            continue
        w, h = size
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "images"
        ET.SubElement(root, "filename").text = img_path.name
        sz = ET.SubElement(root, "size")
        ET.SubElement(sz, "width").text = str(w)
        ET.SubElement(sz, "height").text = str(h)
        ET.SubElement(sz, "depth").text = "3"
        for x1, y1, bw, bh, _cls, name in read_yolo(labels_dir / f"{img_path.stem}.txt", w, h):
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bnd = ET.SubElement(obj, "bndbox")
            ET.SubElement(bnd, "xmin").text = str(int(round(x1)))
            ET.SubElement(bnd, "ymin").text = str(int(round(y1)))
            ET.SubElement(bnd, "xmax").text = str(int(round(x1 + bw)))
            ET.SubElement(bnd, "ymax").text = str(int(round(y1 + bh)))
        tree = ET.ElementTree(root)
        tree.write(voc_dir / f"{img_path.stem}.xml", encoding="utf-8", xml_declaration=True)
        n += 1
    (out_dir / "classes.txt").write_text("signature\n", encoding="utf-8")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/detection")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--format", default="both", choices=["both", "labelstudio", "voc"])
    ap.add_argument("--out", default="outputs/annotation")
    ap.add_argument("--max", type=int, default=0, help="最多导出多少张（0=全部）")
    args = ap.parse_args()

    root = Path(args.data)
    img_dir = root / "images" / args.split
    lbl_dir = root / "labels" / args.split
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if args.max:
        images = images[: args.max]
    out_dir = Path(args.out)

    if args.format in ("both", "labelstudio"):
        n = export_labelstudio(images, lbl_dir, out_dir / args.split, args.split)
        print(f"Label Studio: {n} 个任务 -> {out_dir / args.split / 'labelstudio.json'}"
              f"（配置见 labelstudio_config.xml）")
    if args.format in ("both", "voc"):
        n = export_voc(images, lbl_dir, out_dir / args.split)
        print(f"LabelImg/VOC: {n} 个 XML -> {out_dir / args.split / 'voc'}"
              f"（LabelImg 里指向该目录，classes.txt 已生成）")
    print("导入提示：Label Studio 需把数据目录挂载为 /data/local-files；本数据集为 YOLO 格式，"
          "LabelImg 也可直接打开 YOLO 标签目录。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
