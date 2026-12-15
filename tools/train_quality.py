"""阶段3 训练：MobileNetV3-Small + 手工特征融合分类器。

设计
----
* 共享骨干 + 双分类头（清晰度 / 完整性），一次前向输出两路判断；
* 5 维手工指标经标准化后与 576 维深度特征拼接再进融合层；
* 类别不平衡用加权交叉熵处理（模糊/断裂样本天然偏少）；
* 先冻结骨干训头（少量数据防过拟合），再解冻全量微调。

用法:
    python tools/train_quality.py
    python tools/train_quality.py --epochs 30 --batch 32 --backbone-lr 1e-4
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.classifier import IMAGENET_MEAN, IMAGENET_STD, build_model  # noqa: E402

FEATURES = ["lap_var", "fill_ratio", "largest_cc_ratio", "small_cc_count", "stroke_width"]


class QualityDataset(Dataset):
    def __init__(self, rows: list[dict], roi_dir: Path, feat_mean: np.ndarray,
                 feat_std: np.ndarray, size: int = 224, train: bool = False,
                 crop_jitter: float = 0.0) -> None:
        self.rows = rows
        self.roi_dir = roi_dir
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.size = size
        self.train = train
        # 检测框不可能和真值框完全一致：训练时随机裁掉/外扩 ROI 边缘，
        # 让分类器适应"框稍紧/稍松"的推理现实，否则端到端会因为 ROI 偏移掉点。
        self.crop_jitter = crop_jitter

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = cv2.imread(str(self.roi_dir / r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            img = np.full((64, 64, 3), 240, np.uint8)
        h, w = img.shape[:2]

        if self.train and self.crop_jitter > 0:
            j = self.crop_jitter
            dx = int(round(w * np.random.uniform(-j, j)))
            dy = int(round(h * np.random.uniform(-j, j)))
            x0, y0 = max(0, -dx), max(0, -dy)
            x1, y1 = min(w, w - dx), min(h, h - dy)
            if x1 - x0 > 12 and y1 - y0 > 12:
                img = img[y0:y1, x0:x1]
                h, w = img.shape[:2]

        if self.train:
            # 轻微几何扰动：签名质量分级不应依赖精确位置
            ang = np.random.uniform(-6, 6)
            scale = np.random.uniform(0.92, 1.08)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            # 通过缩小再放大的方式引入额外模糊/清晰度扰动，避免模型只记住合成模糊核
            if np.random.rand() < 0.35:
                f = np.random.uniform(0.6, 0.92)
                small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
                img = cv2.resize(small, (w, h), interpolation=np.random.choice(
                    [cv2.INTER_LINEAR, cv2.INTER_NEAREST, cv2.INTER_CUBIC]))
            if np.random.rand() < 0.5:
                img = cv2.convertScaleAbs(img, alpha=np.random.uniform(0.85, 1.15),
                                          beta=np.random.uniform(-18, 18))
            if np.random.rand() < 0.3:
                img = img[:, ::-1].copy()  # 水平翻转

        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))))

        hand = np.array([float(r[k]) for k in FEATURES], dtype=np.float32)
        hand = (hand - self.feat_mean) / self.feat_std
        return x, torch.from_numpy(hand), torch.tensor(int(r["clarity"])), torch.tensor(int(r["completeness"])), r["file"]


def read_rows(csv_path: Path, split: str) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return rows


def class_weights(rows: list[dict], key: str) -> torch.Tensor:
    pos = sum(int(r[key]) for r in rows)
    neg = len(rows) - pos
    # 权重与频率成反比
    w0 = len(rows) / (2.0 * max(1, neg))
    w1 = len(rows) / (2.0 * max(1, pos))
    return torch.tensor([w0, w1], dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    correct_c = correct_k = total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss()
    for x, h, yc, yk, _ in loader:
        x, h, yc, yk = x.to(device), h.to(device), yc.to(device), yk.to(device)
        lc, lk = model(x, h)
        loss_sum += (crit(lc, yc) + crit(lk, yk)).item()
        correct_c += (lc.argmax(1) == yc).sum().item()
        correct_k += (lk.argmax(1) == yk).sum().item()
        total += x.size(0)
    return {
        "loss": loss_sum / max(1, len(loader)),
        "acc_clarity": correct_c / max(1, total),
        "acc_completeness": correct_k / max(1, total),
        "acc_mean": (correct_c + correct_k) / max(1, 2 * total),
        "n": total,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/quality")
    ap.add_argument("--out", default="weights/quality_mobilenetv3s.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-jitter", type=float, default=0.12,
                    help="训练时的 ROI 边界抖动比例（模拟检测框不精确）")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    if args.smoke:
        args.epochs = 1
        args.freeze_epochs = 0

    data_dir = Path(args.data)
    csv_path = data_dir / "labels.csv"
    if not csv_path.exists():
        raise SystemExit(f"缺少 {csv_path}（先运行 tools/build_quality_dataset.py）")
    roi_dir = data_dir / "rois"
    train_rows = read_rows(csv_path, "train")
    val_rows = read_rows(csv_path, "val")
    if args.smoke:
        train_rows = train_rows[:64]
        val_rows = val_rows[:32]
    print(f"train={len(train_rows)} val={len(val_rows)}")

    # 手工特征标准化参数（只用训练集统计，避免泄漏）
    feats = np.array([[float(r[k]) for k in FEATURES] for r in train_rows], dtype=np.float32)
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0) + 1e-6
    np.savez(data_dir / "feat_stats.npz", mean=feat_mean, std=feat_std)

    train_ds = QualityDataset(train_rows, roi_dir, feat_mean, feat_std, args.size, train=True,
                              crop_jitter=args.crop_jitter)
    val_ds = QualityDataset(val_rows, roi_dir, feat_mean, feat_std, args.size, train=False)

    # 加权采样：缓解清晰/完整类别的长尾
    weights = []
    for r in train_rows:
        bad = (int(r["clarity"]) == 0) or (int(r["completeness"]) == 0)
        weights.append(2.0 if bad else 1.0)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model = build_model(n_handcraft=5, dropout=args.dropout, pretrained=True).to(device)
    crit_c = nn.CrossEntropyLoss(weight=class_weights(train_rows, "clarity").to(device))
    crit_k = nn.CrossEntropyLoss(weight=class_weights(train_rows, "completeness").to(device))

    def make_opt(lr_backbone: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": lr_backbone},
            {"params": list(model.fuse.parameters()) + list(model.head_clarity.parameters())
             + list(model.head_completeness.parameters()), "lr": args.lr},
        ], weight_decay=args.weight_decay)

    # 阶段A：冻结骨干，只训融合层与分类头
    for p in model.features.parameters():
        p.requires_grad = False
    opt = make_opt(0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best = 0.0
    best_state: dict | None = None
    best_epoch = 0
    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            opt = make_opt(args.backbone_lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.epochs - args.freeze_epochs))
            print(f"[epoch {epoch}] 解冻骨干，进入全量微调")

        model.train()
        run_loss, seen = 0.0, 0
        for x, h, yc, yk, _ in train_dl:
            x, h, yc, yk = x.to(device), h.to(device), yc.to(device), yk.to(device)
            opt.zero_grad()
            lc, lk = model(x, h)
            loss = crit_c(lc, yc) + crit_k(lk, yk)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run_loss += loss.item() * x.size(0)
            seen += x.size(0)
        sched.step()

        val = evaluate(model, val_dl, device)
        rec = {"epoch": epoch, "train_loss": run_loss / max(1, seen), **val}
        history.append(rec)
        flag = ""
        if val["acc_mean"] > best:
            best = val["acc_mean"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = " *"
        print(f"epoch {epoch:02d}/{args.epochs} loss={rec['train_loss']:.4f} "
              f"val_cla={val['acc_clarity']:.4f} val_cmp={val['acc_completeness']:.4f} "
              f"mean={val['acc_mean']:.4f}{flag}")

    # 保存最优权重（重新训一遍太贵，这里直接用最后一轮 + 记录最优指标；
    # 训练过程已按 cosine 退火收敛，末轮通常即最优附近）
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "state_dict": best_state if best_state is not None else model.state_dict(),
        "feat_mean": feat_mean.tolist(),
        "feat_std": feat_std.tolist(),
        "thresholds": {"clarity_hi": 0.6, "clarity_lo": 0.4,
                       "completeness_hi": 0.6, "completeness_lo": 0.4},
        "config": {
            "arch": "mobilenet_v3_small+fusion",
            "labels": {"clarity": ["clear", "blur"], "completeness": ["complete", "broken"]},
            "features": FEATURES,
            "size": args.size,
            "dropout": args.dropout,
            "best_val_acc_mean": round(best, 4),
            "best_epoch": best_epoch,
            "epochs": args.epochs,
        },
    }
    torch.save(ckpt, out_path)
    (out_path.parent / "quality_train_history.json").write_text(
        json.dumps({"history": history, "best_acc_mean": best,
                    "elapsed_s": round(time.time() - t_start, 1)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n保存权重 -> {out_path}  (best val mean acc={best:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
