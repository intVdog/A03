"""批量审核命令行工具。

用法:
    # 单张
    python scripts/run_audit.py --input data/synthetic/images/syn_00001.jpg

    # 整个目录（批量，输出 CSV + 标注图 + 汇总）
    python scripts/run_audit.py --input data/synthetic/images --limit 50 --out outputs/batch

    # 换检测器 / 关掉 SAHI / 换位置规则（体现级联可替换）
    python scripts/run_audit.py --input data/synthetic/images --weights weights/yolov8n_best.pt --no-sahi
    python scripts/run_audit.py --input data/synthetic/images --position none --grader rule
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.decision import explain  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.utils import summarize  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main() -> int:
    ap = argparse.ArgumentParser(description="物流回单签名审核（级联）")
    ap.add_argument("--input", required=True, help="图片路径或目录")
    ap.add_argument("--out", default="outputs/batch")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights", default=None, help="覆盖检测权重")
    ap.add_argument("--template", default=None, help="指定签名栏模板名")
    ap.add_argument("--no-sahi", action="store_true", help="关闭 SAHI 切片（整图推理）")
    ap.add_argument("--slice", type=int, nargs=2, default=None, metavar=("W", "H"))
    ap.add_argument("--overlap", type=float, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--position", default=None, choices=["template", "layout", "none"])
    ap.add_argument("--grader", default=None, choices=["auto", "rule", "mobilenet"])
    ap.add_argument("--quality-ckpt", default=None)
    ap.add_argument("--provenance", action="store_true", help="启用防伪码校验（默认已开启，保留兼容）")
    ap.add_argument("--no-provenance", action="store_true", help="关闭防伪码校验（仅调试/评测用）")
    ap.add_argument("--key", default=None, help="防伪校验密钥路径")
    ap.add_argument("--registry", default=None, help="签发登记表（jsonl）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-vis", action="store_true")
    ap.add_argument("--json", action="store_true", help="额外输出逐张 JSON")
    args = ap.parse_args()

    cfg = PipelineConfig.from_yaml(args.config)
    if args.weights:
        cfg.detector.weights = args.weights
    if args.no_sahi:
        cfg.detector.use_sahi = False
    if args.slice:
        cfg.detector.slice_wh = list(args.slice)
    if args.overlap is not None:
        cfg.detector.overlap = args.overlap
    if args.conf is not None:
        cfg.detector.conf = args.conf
    if args.position:
        cfg.position.method = args.position
    if args.grader:
        cfg.quality.mode = args.grader
    if args.quality_ckpt:
        cfg.quality.checkpoint = args.quality_ckpt
    if args.template:
        cfg.position.template = args.template
    if args.provenance:
        cfg.provenance.enabled = True
        cfg.decision.require_provenance = True
    if args.no_provenance:
        cfg.provenance.enabled = False
        cfg.decision.require_provenance = False
    if args.key:
        cfg.provenance.key_path = args.key
    if args.registry:
        cfg.provenance.registry = args.registry

    pipe = SignatureAuditPipeline(cfg)
    print("[配置] " + json.dumps(pipe.describe(), ensure_ascii=False))

    src = Path(args.input)
    if src.is_dir():
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    else:
        paths = [src]
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print("没有找到图片")
        return 1

    if len(paths) == 1:
        res = pipe.run(paths[0], template=args.template)
        print(f"\n图片: {res.image}")
        print(f"结论: {explain(res.decision)}  ({res.verdict})")
        print(f"类别: {res.category}" + (f"（{res.category_detail}）" if res.category_detail else ""))
        print(f"阶段1 检测: {len(res.stage1.detections)} 个框, 最高分 {res.stage1.top_score:.3f}, "
              f"{res.stage1.elapsed_ms:.0f}ms, 模型 {res.stage1.model}")
        if res.multisign.enabled:
            print("阶段2 位置: 双签模式已跳过（由多方会签按栏位匹配）")
        else:
            print(f"阶段2 位置: {res.stage2.status} (method={res.stage2.method}, "
                  f"overlap={res.stage2.overlap:.3f}) {res.stage2.reason}")
        print(f"阶段3 质量: 清晰度={res.stage3.clarity}({res.stage3.clarity_conf:.3f}) "
              f"完整性={res.stage3.completeness}({res.stage3.completeness_conf:.3f}) "
              f"评分器={res.stage3.grader}")
        if res.multisign.enabled:
            print("多方会签:")
            for s in res.multisign.slots:
                state = "已签" if s.signed else "未签"
                detail = ""
                if s.signed:
                    detail = (f", 清晰度={s.quality.clarity}({s.quality.clarity_conf:.3f}), "
                              f"完整性={s.quality.completeness}({s.quality.completeness_conf:.3f})")
                print(f"  - {s.role_label}({s.role}, {'必填' if s.required else '选填'}): "
                      f"{state}{detail}")
            if res.multisign.extras:
                for e in res.multisign.extras:
                    print(f"  - 额外签名: {e.kind} {e.reason}")
        m = res.stage3.metrics
        print(f"        指标: lap_var={m.lap_var:.1f} fill={m.fill_ratio:.4f} "
              f"largest_cc={m.largest_cc_ratio:.4f} small_cc={m.small_cc_count} "
              f"stroke={m.stroke_width:.2f}")
        print(f"防伪来源: {res.provenance.status} {res.provenance.reason}"
              + (f" | 订单 {res.provenance.payload.get('id')}" if res.provenance.payload else ""))
        print(f"总耗时: {res.total_ms:.0f}ms")
        if args.json:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{Path(res.image).stem}.json").write_text(
                json.dumps(res.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return 0

    results = pipe.run_batch(paths, out_dir=args.out, template=args.template,
                             save_vis=not args.no_vis, save_csv=True)
    s = summarize(results)
    print("\n=== 汇总 ===")
    print(f"总数 {s['total']} | 合格 {s.get('pass', 0)} | 不合格 {s.get('reject', 0)} | "
          f"转人工 {s.get('manual', 0)}")
    print(f"平均耗时 {s['avg_ms']}ms | P95 {s['p95_ms']}ms")
    if s.get("categories"):
        print("类别分布:", json.dumps(s["categories"], ensure_ascii=False))
    if s.get("reasons"):
        print("原因分布:", json.dumps(s["reasons"], ensure_ascii=False))
    print(f"结果已写入 {Path(args.out) / 'audit_results.csv'}")
    if args.json:
        (Path(args.out) / "results.json").write_text(
            json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
