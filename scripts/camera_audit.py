"""实时摄像头审核（USB / 手机 IP Webcam / RTSP / 视频文件）。

示例::

    # 电脑 USB 摄像头（默认第 0 个）
    python scripts/camera_audit.py --source 0

    # 1080p 摄像头（默认双签）：让回单下半部分的两个签名栏和防伪码同时入镜
    python scripts/camera_audit.py --source 0

    # 手机当网络摄像头（Android "IP Webcam" 等在局域网提供的 MJPEG）
    python scripts/camera_audit.py --source http://192.168.1.23:8080/video

    # RTSP 摄像头
    python scripts/camera_audit.py --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101"

    # 用视频文件测试（无图形界面环境用 --no-display）
    python scripts/camera_audit.py --source demo.mp4 --no-display --max-frames 3 --jsonl outputs/camera.jsonl

窗口内按 q / ESC 退出，按 s 保存当前截图（jpg + json）；--no-display 时把逐帧结果打印到终端，
可用 --snapshot-every N 每 N 帧保存一张带标注的截图。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.decision import REASON_TEXT, VERDICT_TEXT  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.utils import PALETTE, annotate, draw_texts, imwrite_unicode  # noqa: E402


def parse_source(value: str):
    s = str(value).strip()
    if s.isdigit():
        return int(s)
    return s


def open_capture(source, width: int, height: int):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened() and isinstance(source, int) and sys.platform.startswith("win"):
        cap.release()
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(
            f"无法打开视频源: {source!r}\n"
            "  USB 摄像头: --source 0\n"
            "  手机 IP Webcam: --source http://<手机IP>:8080/video\n"
            "  RTSP: --source rtsp://user:pass@<IP>:554/Streaming/Channels/101\n"
            "  或给一个视频文件路径。"
        )
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def pipeline_from_args(args) -> SignatureAuditPipeline:
    cfg = PipelineConfig.from_yaml(args.config)
    if args.no_provenance:
        cfg.provenance.enabled = False
        cfg.decision.require_provenance = False
    if args.weights:
        cfg.detector.weights = args.weights
    if args.template:
        cfg.position.template = args.template
        cfg.camera.dual_template = args.template
    # dual：回单下半部分双签，按 camera 专用模板做位置/栏位判定；
    # closeup：旧版单人签名栏特写，跳过位置校验。
    cfg.position.method = "none" if args.mode == "closeup" else "template"
    if args.no_sahi:
        cfg.detector.use_sahi = False
    return SignatureAuditPipeline(cfg)


def run_frame(pipe: SignatureAuditPipeline, frame, args):
    """按实时模式审核一帧：dual=下半部分双签；closeup=单人特写。"""
    if args.mode == "closeup":
        return pipe.run(frame, closeup=True)
    template = args.template or pipe.cfg.camera.dual_template
    return pipe.run(frame, template=template, position_method="template",
                    closeup=True, camera_view=True)


def open_jsonl(path: str | None):
    if not path:
        return None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return open(p, "a", encoding="utf-8")


def write_record(fh, res, frame_id: int) -> None:
    if fh is None:
        return
    row = res.summary_row()
    row["frame"] = frame_id
    row["wall_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    fh.flush()


def summary_line(res, count: int, frame_id: int) -> str:
    return (f"[{time.strftime('%H:%M:%S')}] #{count} frame={frame_id} {res.verdict} "
            f"| {res.category} | 防伪 {res.provenance.status} | {res.total_ms:.0f}ms")


def save_snapshot(vis: np.ndarray, res, out_dir: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = "snap_" + time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    target = out / f"{stem}.jpg"
    imwrite_unicode(target, vis)
    if res is not None:
        (out / f"{stem}.json").write_text(
            json.dumps(res.summary_row(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[camera] 截图已保存: {target}")
    return target


def build_hud(width: int, res) -> np.ndarray:
    """把审核结论渲染成一条中文状态栏（只在结果更新时重建，供实时预览快速贴图）。"""
    bar_h = max(96, int(width * 0.06))
    strip = np.full((bar_h, width, 3), (28, 30, 34), dtype=np.uint8)
    color = PALETTE.get(res.verdict, (220, 220, 220))
    f1 = max(20, int(bar_h * 0.27))
    f2 = max(13, int(bar_h * 0.19))
    title = f"{VERDICT_TEXT.get(res.verdict, res.verdict)} · {res.category}"
    if res.category_detail:
        title += f"（{res.category_detail}）"
    items = [
        (title, (14, 2), color, f1),
        (f"防伪 {res.provenance.status} | "
         + (f"双签 {res.multisign.n_signed_required}/{res.multisign.n_required}"
            if res.multisign.enabled else f"位置 {res.stage2.status}")
         + f" | 清晰度 {res.stage3.clarity} | "
         f"完整性 {res.stage3.completeness} | 检测 {res.stage1.top_score:.2f} | {res.total_ms:.0f}ms",
         (14, int(bar_h * 0.46)), (228, 228, 228), f2),
    ]
    if res.reasons:
        items.append(("原因：" + "、".join(REASON_TEXT.get(r, r) for r in res.reasons),
                      (14, int(bar_h * 0.70)), (252, 200, 200), f2))
    return draw_texts(strip, items)


def draw_live(frame: np.ndarray, res, hud: np.ndarray | None) -> np.ndarray:
    """在实时帧上画框 + 贴 HUD 状态栏。"""
    vis = frame.copy()
    if res is not None:
        color = PALETTE.get(res.verdict, (220, 220, 220))
        if res.multisign.enabled:
            for s in res.multisign.slots:
                if not s.rect:
                    continue
                x1, y1, x2, y2 = [int(v) for v in s.rect]
                sc = PALETTE.get(
                    "pass" if (s.signed and s.position_ok is not False and not s.quality_fail)
                    else ("reject" if (s.signed and (s.position_ok is False or s.quality_fail)) else "manual"),
                    (0, 170, 255),
                )
                cv2.rectangle(vis, (x1, y1), (x2, y2), sc, 2)
                tag = f"{s.role_label}:{'已签' if s.signed else '未签'}"
                cv2.putText(vis, tag, (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, sc, 1, cv2.LINE_AA)
        elif res.stage2.slot:
            x1, y1, x2, y2 = [int(v) for v in res.stage2.slot]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 170, 255), 2)
            cv2.putText(vis, "slot", (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 170, 255), 1, cv2.LINE_AA)
        if res.provenance.bbox:
            qx1, qy1, qx2, qy2 = [int(v) for v in res.provenance.bbox]
            qc = PALETTE.get("pass" if res.provenance.status == "valid" else "reject")
            cv2.rectangle(vis, (qx1, qy1), (qx2, qy2), qc, 3)
            cv2.putText(vis, f"QR {res.provenance.status}", (qx1 + 4, max(18, qy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, qc, 1, cv2.LINE_AA)
        for det in res.stage1.detections:
            x1, y1, x2, y2 = [int(v) for v in det.box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, f"sig {det.score:.2f}", (x1 + 4, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    if hud is not None and hud.shape[1] == vis.shape[1] and hud.shape[0] < vis.shape[0]:
        vis[-hud.shape[0]:, :, :] = hud
    return vis


def run_headless(args, pipe, cap, jsonl) -> int:
    processed = 0
    read = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        read += 1
        if args.stride > 1 and (read - 1) % args.stride != 0:
            continue
        res = run_frame(pipe, frame, args)
        processed += 1
        print(summary_line(res, processed, read), flush=True)
        write_record(jsonl, res, read)
        if args.snapshot_every and processed % args.snapshot_every == 0:
            save_snapshot(annotate(frame, res), res, args.out)
        if args.max_frames and processed >= args.max_frames:
            break
    print(f"[camera] 结束：读取 {read} 帧，审核 {processed} 帧，用时 {time.time() - t0:.1f}s")
    return processed


def gui_available(args) -> bool:
    if args.no_display:
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("[camera] 未检测到图形界面，自动切换为 --no-display（仅打印结果 / 可存截图）")
        return False
    return True


def run_display(args, pipe, cap, jsonl) -> int:
    lock = threading.Lock()
    stop = threading.Event()
    state = {"frame": None, "frame_id": 0, "res": None, "hud": None, "ended": False, "processed": 0}

    def reader() -> None:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                with lock:
                    state["ended"] = True
                break
            with lock:
                state["frame"] = frame
                state["frame_id"] += 1
            time.sleep(0.001)

    def inference() -> None:
        last_id = -1
        while not stop.is_set():
            with lock:
                frame = state["frame"]
                fid = state["frame_id"]
                ended = state["ended"]
            if frame is None or fid == last_id:
                if ended:
                    # 文件/流已结束且最后一帧已处理
                    with lock:
                        done = state["processed"] > 0 and last_id >= state["frame_id"]
                    if done:
                        stop.set()
                        break
                time.sleep(0.005)
                continue
            last_id = fid
            res = run_frame(pipe, frame, args)
            hud = build_hud(frame.shape[1], res)
            with lock:
                state["res"] = res
                state["hud"] = hud
                state["processed"] += 1
                processed = state["processed"]
            print(summary_line(res, processed, fid), flush=True)
            write_record(jsonl, res, fid)
            if args.snapshot_every and processed % args.snapshot_every == 0:
                save_snapshot(annotate(frame, res), res, args.out)
            if args.max_frames and processed >= args.max_frames:
                stop.set()
                break

    tr = threading.Thread(target=reader, name="camera-reader", daemon=True)
    ti = threading.Thread(target=inference, name="camera-infer", daemon=True)
    tr.start()
    ti.start()
    win = args.window
    try:
        while not stop.is_set():
            with lock:
                frame = state["frame"]
                res = state["res"]
                hud = state["hud"]
                ended = state["ended"]
            if frame is None:
                if ended:
                    break
                time.sleep(0.01)
                continue
            vis = draw_live(frame, res, hud)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                stop.set()
            elif key == ord("s"):
                snap = annotate(frame, res) if res is not None else frame
                save_snapshot(snap, res, args.out)
    except cv2.error as exc:
        print(f"[camera] 无法打开显示窗口（无 GUI）：{exc}\n请改用 --no-display。")
        stop.set()
    finally:
        stop.set()
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    with lock:
        processed = state["processed"]
    print(f"[camera] 结束：审核 {processed} 帧")
    return processed


def main() -> int:
    ap = argparse.ArgumentParser(description="实时摄像头签名审核")
    ap.add_argument("--source", default="0",
                    help="0/1=USB 摄像头；http://.../video=手机 MJPEG；rtsp://...；或视频文件")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights", default=None, help="覆盖检测权重（例如 ONNX）")
    ap.add_argument("--template", default=None,
                    help="指定模板（dual 模式默认用配置 camera.dual_template）")
    ap.add_argument("--mode", choices=["dual", "closeup"], default="dual",
                    help="dual=回单下半部分双签（默认）；closeup=单人签名栏特写")
    ap.add_argument("--no-sahi", action="store_true", help="关闭 SAHI 切片")
    ap.add_argument("--no-provenance", action="store_true", help="关闭防伪码校验（仅调试）")
    ap.add_argument("--width", type=int, default=1920, help="请求的摄像头宽度（0=不设置；默认 1080p）")
    ap.add_argument("--height", type=int, default=1080, help="请求的摄像头高度（0=不设置）")
    # 保留参数兼容旧脚本；等价于切换到旧版单人签名栏特写
    ap.add_argument("--closeup", action="store_true",
                    help="兼容旧命令；等价于 --mode closeup（单人特写）")
    ap.add_argument("--no-display", action="store_true", help="不开窗口，只打印/记录结果")
    ap.add_argument("--stride", type=int, default=1, help="no-display 时每 N 帧处理 1 帧")
    ap.add_argument("--max-frames", type=int, default=0, help="最多审核多少帧（0=不限）")
    ap.add_argument("--snapshot-every", type=int, default=0, help="每 N 个审核结果保存一张标注截图（0=关闭）")
    ap.add_argument("--out", default="outputs/camera", help="截图目录")
    ap.add_argument("--jsonl", default=None, help="逐帧结果写入 JSONL")
    ap.add_argument("--window", default="sigaudit-camera")
    args = ap.parse_args()
    if args.closeup:
        args.mode = "closeup"

    src = parse_source(args.source)
    cap = open_capture(src, args.width, args.height)
    pipe = pipeline_from_args(args)
    # 预热，避免第一帧特别慢
    _ = pipe.detector
    _ = pipe.grader
    jsonl = open_jsonl(args.jsonl)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    mode_text = "签名栏特写（单签）" if args.mode == "closeup" else "回单下半部分（双签）"
    print(f"[camera] 源={src!r} 配置={args.config} 防伪={'off' if args.no_provenance else 'on'}"
          f" 模式={mode_text} 采集={actual_w}x{actual_h}")
    if args.mode == "closeup":
        print("[camera] 提示：签名栏特写模式，请让签名栏和防伪码同时清晰入镜。")
    else:
        print("[camera] 提示：请让回单下半部分的客户/司机两个签名栏和防伪码同时清晰入镜。")
    if gui_available(args):
        print("[camera] 窗口按键：q / ESC 退出，s 保存当前截图")
        n = run_display(args, pipe, cap, jsonl)
    else:
        n = run_headless(args, pipe, cap, jsonl)
    if jsonl is not None:
        jsonl.close()
    cap.release()
    return 0 if n >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
