"""模型/阈值升级后的置信度重校准 + 回归检查。

典型用法（换检测权重后）:
    python tools/regression_check.py --refit \
        --with-detection --save-baseline

快速验证（复用现有评测结果，不重新跑推理）:
    python tools/regression_check.py --quick

输出:
    outputs/regression/regression.json
    outputs/regression/*.json（本次真实运行的评测结果）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _run(script: str, args: list[str], log_dir: Path) -> None:
    cmd = [PY, str(ROOT / "tools" / script)] + args
    print("[regression] " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=7200)
    (log_dir / (script + ".log")).write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-8:])
        raise RuntimeError(f"{script} 执行失败，退出码 {proc.returncode}\n{tail}")


def _check(checks: dict, metrics: dict, skip_prefixes: tuple[str, ...] = ()) -> tuple[list[dict], bool]:
    rows = []
    ok_all = True
    for key, rule in checks.items():
        if skip_prefixes and key.startswith(skip_prefixes):
            continue
        val = metrics.get(key)
        ok = val is not None
        if ok and "min" in rule:
            ok = float(val) >= float(rule["min"])
        if ok and "max" in rule:
            ok = float(val) <= float(rule["max"])
        rows.append({"metric": key, "value": val, "rule": rule, "ok": bool(ok)})
        ok_all = ok_all and ok
    return rows, ok_all


def main() -> int:
    ap = argparse.ArgumentParser(description="重校准 + 回归检查")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--refit", action="store_true", help="先用检测验证集重新拟合 Platt 校准")
    ap.add_argument("--quick", action="store_true", help="复用现有 outputs/ 评测结果，只做基线检查")
    ap.add_argument("--with-detection", action="store_true", help="额外评估检测 mAP（较慢）")
    ap.add_argument("--skip-handwriting", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--baseline", default="configs/regression_baseline.json")
    ap.add_argument("--out", default="outputs/regression/regression.json")
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()

    root_out = ROOT / "outputs" / "regression"
    root_out.mkdir(parents=True, exist_ok=True)
    quick = args.quick

    if args.refit and not quick:
        _run("fit_calibration.py", ["--config", args.config], root_out)

    if quick:
        hw_path = ROOT / "outputs" / "eval_handwriting_after.json"
        audit_path = ROOT / "outputs" / "eval_audit_test.json"
        bench_path = ROOT / "outputs" / "benchmark_pt.json"
        det_path = ROOT / "outputs" / "eval_detector_v2_test.json"
    else:
        hw_path = root_out / "handwriting.json"
        audit_path = root_out / "audit.json"
        bench_path = root_out / "benchmark.json"
        det_path = root_out / "detection.json"
        if not args.skip_handwriting:
            _run("eval_handwriting.py", ["--config", args.config, "--out", str(hw_path)], root_out)
        if not args.skip_audit:
            _run("evaluate.py", ["audit", "--config", args.config, "--split", "test",
                                 "--out", str(audit_path)], root_out)
        if not args.skip_benchmark:
            _run("benchmark.py", ["--config", args.config,
                                  "--input", "data/handwriting_eval/images",
                                  "--n", "20", "--out", str(bench_path)], root_out)
        if args.with_detection:
            # 读取配置中的权重；优先检测模型本身，不看 provenance
            import yaml
            cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8")) or {}
            weights = cfg.get("detector", {}).get("weights", "weights/signature_yolo_best.pt")
            if not Path(weights).is_absolute():
                weights = str(ROOT / weights)
            _run("evaluate.py", ["detect", "--weights", weights, "--split", "test",
                                 "--out", str(det_path)], root_out)

    metrics: dict = {}
    hw = _read(hw_path)
    if hw:
        for script in ("cn", "en"):
            v = hw.get(script) or {}
            for src, dst in (("verdict_acc", "verdict_acc"), ("mean_conf", "mean_conf")):
                if v.get(src) is not None:
                    metrics[f"handwriting_{script}_{dst}"] = v[src]
    audit = _read(audit_path)
    if audit:
        if audit.get("verdict_accuracy") is not None:
            metrics["audit_verdict_accuracy"] = audit["verdict_accuracy"]
    bench = _read(bench_path).get("configured", {}) if _read(bench_path) else {}
    if bench:
        e2e = bench.get("end_to_end", {})
        if e2e.get("p95_ms") is not None:
            metrics["benchmark_p95_ms"] = e2e["p95_ms"]
        if e2e.get("mean_ms") is not None:
            metrics["benchmark_mean_ms"] = e2e["mean_ms"]
    cal = _read(ROOT / "configs" / "detector_calibration.json")
    if cal:
        metrics["calibration_brier_val"] = cal.get("brier_calibrated")
        test = cal.get("test") or {}
        metrics["calibration_brier_test"] = test.get("brier_calibrated")
    det = _read(det_path)
    if det:
        img = det.get("image_level", {})
        if img.get("accuracy") is not None:
            metrics["detection_image_accuracy"] = img["accuracy"]
        if det.get("mAP50") is not None:
            metrics["detection_map50"] = det["mAP50"]

    baseline_path = ROOT / args.baseline
    baseline = _read(baseline_path)
    checks = baseline.get("checks", {})
    skip_prefixes = tuple(
        p for p, skip in (
            ("handwriting_", args.skip_handwriting),
            ("audit_", args.skip_audit),
            ("benchmark_", args.skip_benchmark),
            ("detection_", not (args.with_detection or quick)),
        ) if skip
    )
    rows, ok = [], True
    if checks:
        rows, ok = _check(checks, metrics, skip_prefixes)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": args.config,
        "quick": quick,
        "refit": bool(args.refit and not quick),
        "metrics": metrics,
        "checks": rows,
        "passed": bool(ok),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 回归检查 ===")
    print(f"配置: {args.config}  quick={quick}  refit={report['refit']}")
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v}")
    if rows:
        for r in rows:
            print(f"  {'OK ' if r['ok'] else 'FAIL'} {r['metric']} = {r['value']}  规则 {r['rule']}")
    print(f"\n{'通过' if ok else '未通过'} -> {out}")

    if args.save_baseline and metrics:
        # 保存当前指标为基线“下限/上限”，并保留一定抖动余量
        new_checks = {}
        for k, v in metrics.items():
            if v is None:
                continue
            if k in ("benchmark_p95_ms", "benchmark_mean_ms", "calibration_brier_val",
                     "calibration_brier_test"):
                new_checks[k] = {"max": round(float(v) * 1.25, 4)}
            elif k in ("detection_image_accuracy", "detection_map50"):
                new_checks[k] = {"min": round(float(v) - 0.01, 4)}
            else:
                new_checks[k] = {"min": round(float(v) - 0.01, 4)}
        baseline_path.write_text(json.dumps({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "config": args.config, "metrics": metrics, "checks": new_checks,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"基线已更新: {baseline_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
