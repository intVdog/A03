"""推理性能基准：逐层耗时 + SAHI 开关对照。

方案里"推理速度需满足批量处理需求"必须有实测数字支撑，而不是估计值。
本脚本在同一批图上分别测：
    阶段1（整图 vs SAHI 切片）、阶段2、阶段3、端到端

用法:
    python tools/benchmark.py --input data/synthetic/images --n 30
    python tools/benchmark.py --input data/synthetic/images --n 30 --compare-sahi
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def warmup(pipe: SignatureAuditPipeline, paths: list[Path], k: int = 3) -> None:
    for p in paths[:k]:
        try:
            pipe.run(p)
        except Exception:  # noqa: BLE001
            pass


def bench(pipe: SignatureAuditPipeline, paths: list[Path], cpu_cost_per_hour: float = 2.0) -> dict:
    s1, s2, s3, total = [], [], [], []
    for p in paths:
        r = pipe.run(p)
        s1.append(r.stage1.elapsed_ms)
        s2.append(r.stage2.elapsed_ms)
        s3.append(r.stage3.elapsed_ms)
        total.append(r.total_ms)

    def stats(xs: list[float]) -> dict:
        xs = sorted(xs)
        n = len(xs)
        return {
            "mean_ms": round(statistics.mean(xs), 1) if n else 0.0,
            "p50_ms": round(xs[n // 2], 1) if n else 0.0,
            "p95_ms": round(xs[min(n - 1, int(0.95 * n))], 1) if n else 0.0,
            "max_ms": round(xs[-1], 1) if n else 0.0,
        }

    e2e = stats(total)
    per_image_cny = (e2e["mean_ms"] / 1000.0 / 3600.0) * float(cpu_cost_per_hour)
    return {
        "n": len(paths),
        "stage1_detect": stats(s1),
        "stage2_position": stats(s2),
        "stage3_quality": stats(s3),
        "end_to_end": e2e,
        "throughput_img_per_s": round(1000.0 / max(1e-6, statistics.mean(total)), 2) if total else 0.0,
        "cpu_cost_per_hour_cny": round(float(cpu_cost_per_hour), 2),
        "cost_per_image_cny": round(per_image_cny, 6),
        "cost_per_1000_images_cny": round(per_image_cny * 1000.0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/synthetic/images")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--quality-ckpt", default=None)
    ap.add_argument("--compare-sahi", action="store_true", help="同时测整图推理与 SAHI 切片")
    ap.add_argument("--no-provenance", action="store_true", help="测速时关闭防伪码校验")
    ap.add_argument("--out", default="outputs/benchmark.json")
    ap.add_argument("--cpu-cost-per-hour", type=float, default=2.0,
                    help="单票成本估算用的 CPU 小时成本（默认 ¥2/小时）")
    args = ap.parse_args()

    src = Path(args.input)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)[: args.n] if src.is_dir() else [src]
    if not paths:
        raise SystemExit("没有找到图像")

    report: dict = {"input": str(src), "n_images": len(paths)}

    # 默认沿用配置里的 use_sahi（通常是 auto）；--compare-sahi 才强制对照
    variants = [("configured", None)] if not args.compare_sahi else [
        ("configured", None), ("full", False), ("sahi", True)]
    for name, use_sahi in variants:
        cfg = PipelineConfig.from_yaml(args.config)
        if use_sahi is not None:
            cfg.detector.use_sahi = use_sahi
        if args.weights:
            cfg.detector.weights = args.weights
        if args.quality_ckpt:
            cfg.quality.checkpoint = args.quality_ckpt
        if args.no_provenance:
            cfg.provenance.enabled = False
            cfg.decision.require_provenance = False
        pipe = SignatureAuditPipeline(cfg)
        _ = pipe.detector  # 预热加载
        warmup(pipe, paths)
        rep = bench(pipe, paths, cpu_cost_per_hour=args.cpu_cost_per_hour)
        rep["detector"] = Path(cfg.detector.weights).name
        rep["use_sahi"] = use_sahi
        rep["slice_wh"] = cfg.detector.slice_wh
        rep["overlap"] = cfg.detector.overlap
        rep["grader"] = pipe.grader.backend
        report[name] = rep
        print(f"[{name}] 端到端 mean={rep['end_to_end']['mean_ms']}ms "
              f"p95={rep['end_to_end']['p95_ms']}ms "
              f"吞吐={rep['throughput_img_per_s']} img/s "
              f"成本≈¥{rep['cost_per_image_cny']}/张")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {out}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
