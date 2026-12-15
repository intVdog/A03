"""需求指标汇总：从各评测结果生成验收 JSON（不写文档，只输出机器可读结果）。

用法:
    python tools/acceptance_report.py
输出:
    outputs/acceptance.json
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: str) -> dict:
    p = ROOT / path
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _rows() -> list[dict]:
    det = _load("outputs/eval_detector_v2_test.json")
    audit = _load("outputs/eval_audit_test.json")
    hw = _load("outputs/eval_handwriting_after.json")
    bench = _load("outputs/benchmark_pt.json").get("configured", {})
    export = _load("outputs/export_report.json")
    cal = _load("configs/detector_calibration.json")
    prov = _load("outputs/provenance_demo.json")
    stats = _load("data/detection/stats.json")

    rows: list[dict] = []

    def add(name: str, target: str, actual, source: str, ok: bool | None = None) -> None:
        rows.append({"指标": name, "要求": target, "实测": actual, "来源": source,
                     "通过": ok if ok is not None else "—"})

    img = det.get("image_level", {})
    add("签名检测准确率（图像级，有/无签名）", "≥ 80%", f"{img.get('accuracy', 0)*100:.2f}%",
        "outputs/eval_detector_v2_test.json", img.get("accuracy", 0) >= 0.80)
    add("签名检测召回率（图像级）", "—", f"{img.get('recall', 0)*100:.2f}%",
        "outputs/eval_detector_v2_test.json")
    add("检测框 mAP@0.5（测试集 307 张）", "—", det.get("mAP50"), "outputs/eval_detector_v2_test.json")
    add("误检（无签名图误判有签名）", "—", img.get("fp"), "outputs/eval_detector_v2_test.json")

    st = audit.get("stage_accuracy", {})
    add("端到端判决准确率（质量维度，防伪码另计）", "—", audit.get("verdict_accuracy"),
        "outputs/eval_audit_test.json")
    for key, label in (("clarity", "清晰度分级准确率"), ("completeness", "完整性分级准确率"),
                       ("position", "位置校验准确率"), ("presence", "有/无签名准确率")):
        acc = (st.get(key) or {}).get("acc")
        add(label, "—", f"{acc*100:.2f}%" if acc is not None else "—", "outputs/eval_audit_test.json")

    if hw:
        for script, label in (("cn", "中文手写签名"), ("en", "英文手写签名")):
            v = hw.get(script, {})
            if v:
                add(f"{label} 端到端判决准确率", "—", v.get("verdict_acc"),
                    "outputs/eval_handwriting_after.json")
                if v.get("mean_conf") is not None:
                    add(f"{label} + 检测置信度（原始→校准）", "—",
                        f"{v.get('mean_conf_raw')} → {v.get('mean_conf')}",
                        "outputs/eval_handwriting_after.json")
    if cal:
        test = cal.get("test") or {}
        add("检测置信度校准 Brier（验证/测试，越低越好）", "—",
            f"{cal.get('brier_raw'):.4f}→{cal.get('brier_calibrated'):.4f} / "
            f"{test.get('brier_raw')}→{test.get('brier_calibrated')}",
            "configs/detector_calibration.json")

    e2e = bench.get("end_to_end", {})
    add("单张推理耗时（CPU，均值，含防伪码）", "满足批量处理", f"{e2e.get('mean_ms')} ms",
        "outputs/benchmark_pt.json", (e2e.get("mean_ms") or 9999) < 1000)
    add("吞吐", "—", f"{bench.get('throughput_img_per_s')} 张/秒", "outputs/benchmark_pt.json")
    add("模型大小（检测 + 质量，PyTorch）", "轻量",
        f"{_size('weights/signature_yolo_best.pt')} MB + {_size('weights/quality_mobilenetv3s.pt')} MB",
        "weights/")
    add("模型导出（ONNX）", "支持部署",
        f"检测 {export.get('detector', {}).get('size_mb')} MB / 质量 {export.get('quality', {}).get('size_mb')} MB",
        "outputs/export_report.json",
        bool(export.get("detector", {}).get("onnx")))
    add("批量审核", "支持", "scripts/run_audit.py --input <目录>；Web 批量上传", "—")
    add("多类别输出", "有签名/无签名/合格/不合格",
        "category 字段（无签名/合格/不合格/待人工）+ has_signature", "—")
    add("标注工具支持", "LabelImg / LabelStudio",
        "tools/export_annotation.py（LS JSON + VOC XML）、tools/import_labelstudio.py", "—")
    add("大模型结合", "支持", "可选 LLM 复核接口（默认关闭，配置 llm.* 开启）", "—")

    try:
        import yaml

        cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
        prov_on = bool(cfg["provenance"]["enabled"]) and bool(cfg["decision"]["require_provenance"])
        add("防伪码校验（默认策略）", "无有效码即不合格",
            f"provenance={cfg['provenance']['enabled']}, require_provenance={cfg['decision']['require_provenance']}",
            "configs/default.yaml", prov_on)
    except Exception:  # noqa: BLE001
        pass

    if prov:
        v = prov.get("verify", {})
        add("防伪来源校验（额外）", "—",
            f"已签发 {v.get('issued', {})} / 无码 {v.get('unmarked', {})}",
            "outputs/provenance_demo.json")
    if stats:
        add("数据集规模", "—",
            f"train {sum(x.get('train', 0) for x in stats.values())} / "
            f"val {sum(x.get('val', 0) for x in stats.values())} / "
            f"test {sum(x.get('test', 0) for x in stats.values())}",
            "data/detection/stats.json")
    return rows


def _size(rel: str) -> float:
    p = ROOT / rel
    return round(p.stat().st_size / 1e6, 2) if p.exists() else 0.0


def main() -> int:
    rows = _rows()
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"),
              "rows": rows,
              "summary": {"passed": sum(1 for r in rows if r["通过"] is True),
                          "failed": sum(1 for r in rows if r["通过"] is False)}}
    out = ROOT / "outputs" / "acceptance.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'指标':<32}{'要求':<22}{'实测':<52}{'来源'}")
    for r in rows:
        print(f"{r['指标']:<32}{r['要求']:<22}{str(r['实测']):<52}{r['来源']}")
    print(f"\n通过 {report['summary']['passed']} / 未通过 {report['summary']['failed']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
