"""阶段1 训练：YOLOv8 微调（预训练起步，20~30 epoch 收敛）。

策略与依据
----------
* 用 COCO 预训练的 yolov8s/n 作初始化，只在签名数据上微调，不从头训练；
* 标注里刻意保留"无签名"负样本（空标签），避免模型学到"每张图都有签名"的偏置；
* CPU 环境下把 `imgsz` / `epochs` 控制在可行范围，`--device cpu` 时自动降低 workers。

用法:
    python tools/train_detector.py --data data/detection/data.yaml --model yolov8s.pt
    python tools/train_detector.py --data data/detection/data.yaml --model yolov8n.pt --epochs 30
    python tools/train_detector.py --data data/detection/data.yaml --smoke   # 冒烟测试(1 epoch, 子集)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/detection/data.yaml")
    ap.add_argument("--model", default="weights/yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--project", default="outputs/detector")
    ap.add_argument("--name", default="yolov8s_signature")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 epoch + 小分辨率，用于验证流水线")
    ap.add_argument("--export-onnx", action="store_true", help="训练后导出 ONNX（会触发 ultralytics 自动装依赖）")
    ap.add_argument("--fraction", type=float, default=1.0, help="只用部分训练数据")
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.smoke:
        args.epochs = 1
        args.imgsz = 320
        args.fraction = min(args.fraction, 0.2)
        args.name = args.name + "_smoke"

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"数据配置不存在: {data_path}（先运行 tools/prepare_dataset.py）")
    with open(data_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    root = Path(data["path"])
    for split in ("train", "val"):
        n = len(list((root / data[split]).glob("*")))
        if n == 0:
            raise SystemExit(f"{split} 划分没有图像: {root / data[split]}")

    # project 用绝对路径，否则会落到 runs/detect/ 下
    project = Path(args.project).resolve()
    project.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers if args.device != "cpu" else 2,
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=args.patience,
        project=str(project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        cos_lr=True,
        close_mosaic=10,
        seed=0,
        deterministic=True,
        plots=True,
        val=True,
        fraction=args.fraction,
        resume=args.resume,
        verbose=True,
        cache=False,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"\n训练完成，最优权重: {best}")

    if args.export_onnx:
        try:
            onnx_path = model.export(format="onnx", imgsz=args.imgsz, opset=12, dynamic=False)
            print(f"ONNX: {onnx_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] ONNX 导出失败: {exc}")

    meta = {
        "data": str(data_path),
        "model_init": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "best": str(best),
        "results_dict": getattr(results, "results_dict", None),
    }
    (save_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
