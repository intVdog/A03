"""汇总多来源数据 -> 标准 YOLO 检测数据集。

来源
----
* ultralytics : Ultralytics/Signature（100/35）—— 视频帧签名
* libreyolo   : LibreYOLO/signatures-xc8up（257/74/37）—— 文档扫描签名
* synthetic   : 合成物流回单（含表格线、红章、签名栏，带质量标签）
* handwriting : 合成中英文手写签名回单（带清晰度/完整性/位置标签）

输出
----
    data/detection/images/{train,val,test}
    data/detection/labels/{train,val,test}
    data/detection/data.yaml

用法:
    python tools/prepare_dataset.py
    python tools/prepare_dataset.py --no-synthetic      # 消融：只用公开数据
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _pair_dirs(root: Path) -> list[tuple[Path, Path]]:
    """返回 (images_dir, labels_dir) 列表，自动识别 train/valid/test 结构。"""
    out = []
    for split in ("train", "valid", "val", "test"):
        img = root / split / "images"
        lbl = root / split / "labels"
        if img.is_dir():
            out.append((img, lbl))
    if not out:  # 扁平结构 images/ labels/
        if (root / "images").is_dir():
            out.append((root / "images", root / "labels"))
    return out


def collect(root: Path) -> list[tuple[Path, Path]]:
    """收集 (image, label) 对；无标签的图也保留（负样本，标签为空文件）。"""
    pairs: list[tuple[Path, Path]] = []
    for img_dir, lbl_dir in _pair_dirs(root):
        split_name = img_dir.parent.name
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXT or not img.is_file():
                continue
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                # LibreYOLO 的图名带 .rf.xxx 后缀，标签名截断到第一个 .rf.
                if ".rf." in img.stem:
                    alt = lbl_dir / f"{img.name.split('.rf.')[0]}.txt"
                    lbl = alt if alt.exists() else lbl
            pairs.append((img, lbl, split_name))  # type: ignore[arg-type]
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/detection")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--synthetic", default="data/synthetic")
    ap.add_argument("--extra", nargs="*", default=["data/handwriting"],
                    help="额外带质量标签的合成数据目录（images/+labels/+meta.jsonl）")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--syn-val", type=float, default=0.15)
    ap.add_argument("--syn-test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            d = out / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    stats: dict[str, dict[str, int]] = {}
    counter = {"train": 0, "val": 0, "test": 0}

    def add(image: Path, label: Path | None, split: str, prefix: str) -> None:
        if split not in counter:
            split = "train"
        counter[split] += 1
        dst = out / "images" / split / f"{prefix}_{counter[split]:05d}{image.suffix.lower()}"
        shutil.copy2(image, dst)
        text = ""
        if label is not None and label.exists() and label.stat().st_size > 0:
            text = label.read_text(encoding="utf-8", errors="ignore")
        (out / "labels" / split / f"{dst.stem}.txt").write_text(text, encoding="utf-8")

    # ---- 公开数据集：沿用其自带划分 ----
    for key in ("ultralytics_signature", "libreyolo_signatures"):
        root = Path(args.raw) / key
        if not root.exists():
            print(f"[SKIP] 未找到 {root}")
            continue
        pairs = collect(root)
        st = {"train": 0, "val": 0, "test": 0}
        for item in pairs:
            img, lbl = item[0], item[1]
            raw_split = item[2]
            split = {"train": "train", "valid": "val", "val": "val", "test": "test"}[raw_split]
            add(img, lbl, split, key[:4])
            st[split] += 1
        stats[key] = st
        print(f"{key}: {st}")

    # ---- 合成回单：按比例切分 ----
    synth_sources: list[tuple[str, Path]] = []
    if not args.no_synthetic:
        synth_sources.append(("syn", Path(args.synthetic)))
    for extra in args.extra:
        synth_sources.append(("hwr", Path(extra)))

    for prefix, syn in synth_sources:
        if not (syn / "images").is_dir():
            print(f"[SKIP] 未找到 {syn}")
            continue
        imgs = sorted((syn / "images").glob("*.jpg")) + sorted((syn / "images").glob("*.png"))
        rng.shuffle(imgs)
        n = len(imgs)
        n_val = int(n * args.syn_val)
        n_test = int(n * args.syn_test)
        st = {"train": 0, "val": 0, "test": 0}
        for i, img in enumerate(imgs):
            split = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
            add(img, syn / "labels" / f"{img.stem}.txt", split, prefix)
            st[split] += 1
        stats[str(syn)] = st
        print(f"{syn}: {st}")

    # ---- data.yaml ----
    yaml_text = (
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: signature\n"
    )
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8")

    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n汇总:")
    for k, v in stats.items():
        print(f"  {k:26s} train={v['train']:4d} val={v['val']:3d} test={v['test']:3d}")
    print(f"  总计 train={counter['train']} val={counter['val']} test={counter['test']}")
    print(f"\ndata.yaml -> {out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
