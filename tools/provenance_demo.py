"""防伪码演示：签发真回单 + 构造伪造集 + 校验 + 端到端判决。

伪造集四类：
  unmarked  未贴防伪码（等价于 AI 生成 / 翻拍图：根本没有合法防伪码）
  fake_qr   贴了用错误密钥签的二维码（模拟 AI/伪造者"画"了一个二维码）
  tampered  把真回单上的二维码涂糊（模拟抹掉水印）
  copied_qr 把真回单的二维码复制到另一张图上（已知局限：验签单独挡不住复制）

用法:
    python tools/provenance_demo.py --n 12
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sigaudit.config import PipelineConfig  # noqa: E402
from sigaudit.pipeline import SignatureAuditPipeline  # noqa: E402
from sigaudit.provenance import (  # noqa: E402
    ProvenanceChecker, detect_tokens, load_or_create_key, make_token, stamp_qr,
)

SRC_META = Path("data/handwriting_eval/meta.jsonl")
SRC_IMAGES = Path("data/handwriting_eval/images")


def read_img(p: Path):
    im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    return im


def save_img(p: Path, im) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def gt_pass(m: dict) -> bool:
    return bool(m.get("has_signature") and m.get("position") == "in_slot"
                and m.get("clarity") == "clear" and m.get("completeness") == "complete")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--key", default="configs/anti_counterfeit.key")
    ap.add_argument("--out", default="data/issued")
    ap.add_argument("--demo", default="data/provenance_demo")
    args = ap.parse_args()

    metas = [json.loads(l) for l in SRC_META.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_tpl: dict[str, list[dict]] = {}
    for m in metas:
        if gt_pass(m):
            by_tpl.setdefault(m.get("template", ""), []).append(m)
    template = max(by_tpl, key=lambda k: len(by_tpl[k]))
    picked = by_tpl[template][: args.n]
    print(f"选用模板 {template}，{len(picked)} 张真值合格的中文/英文手写回单")

    key = load_or_create_key(args.key)
    issue_dir = Path(args.out)
    (issue_dir / "images").mkdir(parents=True, exist_ok=True)
    ledger = issue_dir / "ledger.jsonl"
    # 保留已有签发记录（默认登记表是 data/issued/ledger.jsonl，
    # 其中也有打印测试单等其它订单，不能因为重跑 demo 被清空）。

    demo = Path(args.demo)
    for sub in ("unmarked", "fake_qr", "tampered", "copied_qr"):
        d = demo / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    issued: list[tuple[dict, np.ndarray, tuple]] = []
    for m in picked:
        img = read_img(SRC_IMAGES / m["file"])
        if img is None:
            continue
        order_id = f"YD{m['id']:06d}" if "id" in m else f"YD{os.urandom(4).hex().upper()}"
        token = make_token(order_id, key)
        stamped, box = stamp_qr(img, token)
        save_img(issue_dir / "images" / f"{Path(m['file']).stem}_issued.jpg", stamped)
        with open(ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"order_id": order_id, "token": token, "source": m["file"]},
                               ensure_ascii=False) + "\n")
        issued.append((m, img, (order_id, token, stamped, box)))

    # 给已签发样本写一份 meta（供 Web 示例库展示，带真值与"已签发"标记）
    issued_meta = []
    for m, _img, (order_id, _tok, _st, _box) in issued:
        mm = dict(m)
        mm["file"] = f"{Path(m['file']).stem}_issued.jpg"
        mm["issued"] = True
        mm["order_id"] = order_id
        issued_meta.append(mm)
    with open(issue_dir / "meta.jsonl", "w", encoding="utf-8") as f:
        for mm in issued_meta:
            f.write(json.dumps(mm, ensure_ascii=False) + "\n")

    # 伪造集
    wrong_key = os.urandom(32)
    for i, (m, img, (order_id, token, stamped, box)) in enumerate(issued):
        stem = Path(m["file"]).stem
        save_img(demo / "unmarked" / f"{stem}_unmarked.jpg", img)
        fake_tok = make_token(f"YD-FAKE-{i}", wrong_key)
        fake_img, _ = stamp_qr(img, fake_tok)
        save_img(demo / "fake_qr" / f"{stem}_fake.jpg", fake_img)
        # tampered：把二维码区域涂糊
        t = stamped.copy()
        x1, y1, x2, y2 = [int(v) for v in box]
        pad = 6
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(t.shape[1], x2 + pad), min(t.shape[0], y2 + pad)
        t[y1:y2, x1:x2] = cv2.GaussianBlur(t[y1:y2, x1:x2], (41, 41), 0)
        save_img(demo / "tampered" / f"{stem}_tampered.jpg", t)
        # copied_qr：用下一张的二维码贴到本张
        other = issued[(i + 1) % len(issued)]
        ox1, oy1, ox2, oy2 = [int(v) for v in other[2][3]]
        qr_crop = other[2][2][oy1:oy2, ox1:ox2].copy()
        c = img.copy()
        h, w = c.shape[:2]
        qh, qw = qr_crop.shape[:2]
        if oy1 + qh <= h and ox1 + qw <= w:
            c[oy1:oy1 + qh, ox1:ox1 + qw] = qr_crop
            save_img(demo / "copied_qr" / f"{stem}_copied.jpg", c)

    # 校验：验签 + 查登记表
    checker = ProvenanceChecker(args.key, ledger)
    report: dict[str, dict] = {}
    sets = {
        "issued": list((issue_dir / "images").glob("*.jpg")),
        "unmarked": sorted((demo / "unmarked").glob("*.jpg")),
        "fake_qr": sorted((demo / "fake_qr").glob("*.jpg")),
        "tampered": sorted((demo / "tampered").glob("*.jpg")),
        "copied_qr": sorted((demo / "copied_qr").glob("*.jpg")),
    }
    for name, files in sets.items():
        c: Counter = Counter()
        for f in files:
            im = read_img(f)
            if im is None:
                continue
            c[checker.check(im).status] += 1
        report[name] = dict(c)
        print(f"{name:10s} 校验结果: {dict(c)}")

    # 端到端（启用防伪校验的配置）
    pipe = SignatureAuditPipeline(PipelineConfig.from_yaml("configs/anti_forgery.yaml"))
    e2e: dict[str, dict] = {}
    for name, files in sets.items():
        c = Counter()
        for f in files:
            m = None
            stem = f.stem.replace("_issued", "").replace("_unmarked", "") \
                .replace("_fake", "").replace("_tampered", "").replace("_copied", "")
            for mm in picked:
                if Path(mm["file"]).stem == stem:
                    m = mm
                    break
            r = pipe.run(imread := read_img(f), template=(m or {}).get("template"),
                         image_name=f.name)
            c[r.verdict] += 1
        e2e[name] = dict(c)
        print(f"{name:10s} 端到端判决: {dict(c)}")

    out = Path("outputs/provenance_demo.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(picked), "verify": report, "verdict": e2e},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
