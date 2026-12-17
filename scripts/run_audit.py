"""批量审核命令行工具（图片 / 目录 / 多页 PDF，支持多进程）。

用法:
    # 单张
    python scripts/run_audit.py --input data/synthetic/images/syn_00001.jpg

    # 整个目录（批量，输出 CSV + 标注图 + 汇总）
    python scripts/run_audit.py --input data/synthetic/images --limit 50 --out outputs/batch

    # 扫描仪/高拍仪导出的多页 PDF，按页拆分并审核
    python scripts/run_audit.py --input 回单扫描.pdf --out outputs/batch --workers 4

    # 拍照/高拍仪图片开启自动裁边和透视校正
    python scripts/run_audit.py --input 照片目录 --rectify

    # 换检测器 / 关掉 SAHI / 换位置规则（体现级联可替换）
    python scripts/run_audit.py --input data/synthetic/images --weights weights/yolov8n_best.pt --no-sahi
    python scripts/run_audit.py --input data/synthetic/images --position none --grader rule
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.decision import explain  # noqa: E402
from sigaudit.pdf import render_pdf_files  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.schema import AuditResult  # noqa: E402
from sigaudit.utils import annotate, imread_unicode, imwrite_unicode, summarize, write_csv  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PDF_EXT = {".pdf"}
_WORKER_PIPE: SignatureAuditPipeline | None = None


def _init_worker(cfg: PipelineConfig) -> None:
    global _WORKER_PIPE
    _WORKER_PIPE = SignatureAuditPipeline(cfg)
    _ = _WORKER_PIPE.detector
    _ = _WORKER_PIPE.grader


def _run_job(job: dict) -> AuditResult:
    try:
        img = imread_unicode(job["path"])
        res = _WORKER_PIPE.run(img, template=job.get("template"), image_name=job["name"],
                               rectify=bool(job.get("rectify")))
        vis_dir = job.get("vis_dir")
        if vis_dir:
            imwrite_unicode(Path(vis_dir) / f"{job['stem']}.jpg", annotate(img, res))
        return res
    except Exception as exc:  # noqa: BLE001
        return AuditResult(image=job.get("name", job.get("path", "")), error=str(exc),
                           verdict="manual", category="待人工", category_detail="处理失败")


def _collect(paths: list[Path], tmpdir: str, pdf_dpi: int, max_pdf_pages: int) -> list[dict]:
    items: list[dict] = []
    for idx, p in enumerate(paths):
        if p.suffix.lower() in PDF_EXT:
            outdir = Path(tmpdir) / f"pdf_{idx}"
            pages = render_pdf_files(p, outdir, stem="page", dpi=pdf_dpi, max_pages=max_pdf_pages)
            for pno, page in pages:
                items.append({
                    "path": str(page), "name": f"{p.name} · 第{pno}页",
                    "stem": f"{p.stem}_p{pno:03d}",
                })
        else:
            items.append({"path": str(p), "name": p.name, "stem": p.stem})
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="物流回单签名审核（级联）")
    ap.add_argument("--input", required=True, help="图片/PDF 路径，或包含图片/PDF 的目录")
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
    ap.add_argument("--rectify", action="store_true", help="自动查找纸张边缘并做透视校正（拍照/高拍仪）")
    ap.add_argument("--pdf-dpi", type=int, default=200, help="PDF 栅格化 DPI（默认 200）")
    ap.add_argument("--max-pdf-pages", type=int, default=0, help="每个 PDF 最多处理多少页（0=不限）")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行推理进程数；0=自动（>=4 个任务时最多用 4 个进程，否则串行）")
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
        paths = sorted(p for p in src.iterdir()
                       if p.suffix.lower() in IMG_EXT | PDF_EXT)
    else:
        paths = [src]
    if not paths:
        print("没有找到图片或 PDF")
        return 1

    with tempfile.TemporaryDirectory(prefix="sigaudit_batch_") as tmp:
        try:
            items = _collect(paths, tmp, args.pdf_dpi, args.max_pdf_pages)
        except Exception as exc:  # noqa: BLE001
            print(f"输入展开失败: {exc}")
            return 1
        if args.limit:
            items = items[: args.limit]
        if not items:
            print("没有可审核的页面")
            return 1

        for it in items:
            it["template"] = args.template
            it["rectify"] = args.rectify

        if len(items) == 1:
            it = items[0]
            res = pipe.run(it["path"], template=args.template, image_name=it["name"],
                           rectify=args.rectify)
            print(f"\n图片: {res.image}")
            print(f"结论: {explain(res.decision)}  ({res.verdict})")
            print(f"类别: {res.category}" + (f"（{res.category_detail}）" if res.category_detail else ""))
            print(f"阶段1 检测: {len(res.stage1.detections)} 个框, 最高分 {res.stage1.top_score:.3f}, "
                  f"{res.stage1.elapsed_ms:.0f}ms, 模型 {res.stage1.model}"
                  + ("（低光增强）" if res.stage1.enhanced else ""))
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
            if res.preprocess.get("rectified"):
                print("预处理: 已自动透视校正")
            print(f"总耗时: {res.total_ms:.0f}ms")
            if args.json:
                out = Path(args.out)
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{Path(res.image).stem}.json").write_text(
                    json.dumps(res.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            return 0

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        vis_dir = out / "annotated"
        if not args.no_vis:
            vis_dir.mkdir(parents=True, exist_ok=True)
        for it in items:
            it["vis_dir"] = str(vis_dir) if not args.no_vis else None

        workers = args.workers
        if workers <= 0:
            workers = min(4, os.cpu_count() or 1) if len(items) >= 4 else 1
        workers = max(1, min(workers, len(items)))
        t0 = time.perf_counter()
        if workers > 1:
            print(f"[批量] {len(items)} 页，{workers} 个进程并行推理")
            from concurrent.futures import ProcessPoolExecutor
            try:
                # 使用 spawn 而不是 fork：主进程可能已经加载过 torch/OpenMP，
                # 直接 fork 可能在子进程初始化推理线程时死锁。
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                         initargs=(cfg,), mp_context=ctx) as ex:
                    results = list(ex.map(_run_job, items, chunksize=1))
            except Exception as exc:  # noqa: BLE001
                print(f"[批量] 多进程启动失败，退回串行: {exc}")
                workers = 1
                results = []
        else:
            results = []

        if workers == 1 or not results:
            print(f"[批量] {len(items)} 页，串行推理")
            for i, it in enumerate(items, 1):
                img = imread_unicode(it["path"])
                res = pipe.run(img, template=args.template, image_name=it["name"],
                               rectify=args.rectify)
                if not args.no_vis:
                    imwrite_unicode(vis_dir / f"{it['stem']}.jpg", annotate(img, res))
                results.append(res)
                print(f"[{i}/{len(items)}] {it['name']}: {res.verdict} "
                      f"({','.join(res.reasons) or 'ok'}) {res.total_ms:.0f}ms", flush=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        summary = summarize(results)
        summary.update({
            "workers": workers,
            "wall_ms": round(wall_ms, 1),
            "throughput_img_per_s": round(len(results) / max(1e-6, wall_ms / 1000.0), 2),
        })
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        write_csv([r.summary_row() for r in results], out / "audit_results.csv")
        print("\n=== 汇总 ===")
        print(f"总数 {summary['total']} | 合格 {summary.get('pass', 0)} | 不合格 {summary.get('reject', 0)} | "
              f"转人工 {summary.get('manual', 0)}")
        print(f"平均耗时 {summary['avg_ms']}ms | P95 {summary['p95_ms']}ms | "
              f"墙钟 {summary['wall_ms']:.0f}ms | 吞吐 {summary['throughput_img_per_s']} 页/秒")
        if summary.get("categories"):
            print("类别分布:", json.dumps(summary["categories"], ensure_ascii=False))
        if summary.get("reasons"):
            print("原因分布:", json.dumps(summary["reasons"], ensure_ascii=False))
        print(f"结果已写入 {out / 'audit_results.csv'}")
        if args.json:
            (out / "results.json").write_text(
                json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2, default=str),
                encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
