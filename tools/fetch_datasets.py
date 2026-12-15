"""从 HF 镜像下载开源签名数据集（非 gated）。

用法:
    python tools/fetch_datasets.py --out data/raw
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

DATASETS = {
    # Ultralytics 官方签名检测数据集：train 100 / valid 35
    "ultralytics_signature": "Ultralytics/Signature",
    # Roboflow rf100 文档签名数据集：train 257 / valid 74 / test 37
    "libreyolo_signatures": "LibreYOLO/signatures-xc8up",
}


def _get(url: str, timeout: int = 60, retries: int = 6) -> bytes:
    """带指数退避的 GET，规避 hf-mirror 的 429 限流。"""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sigaudit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 503, 502, 504):
                raise
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"GET 失败 {url}: {last}")


def api_dataset_files(dataset_id: str) -> list[str]:
    info = json.loads(_get(f"{HF_ENDPOINT}/api/datasets/{dataset_id}"))
    return [s["rfilename"] for s in info.get("siblings", [])]


def download_file(dataset_id: str, rfilename: str, dest_root: Path) -> tuple[str, int]:
    url = f"{HF_ENDPOINT}/datasets/{dataset_id}/resolve/main/{rfilename}"
    dest = dest_root / rfilename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return rfilename, 0
    try:
        data = _get(url, timeout=180)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 失败 {rfilename}: {exc}", file=sys.stderr)
        return rfilename, -1
    dest.write_bytes(data)
    return rfilename, len(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None, help="只下载指定数据集 key")
    args = ap.parse_args()

    out_root = Path(args.out)
    for key, ds_id in DATASETS.items():
        if args.only and args.only != key:
            continue
        print(f"==> {key} ({ds_id})")
        files = api_dataset_files(ds_id)
        files = [f for f in files if not f.startswith(".")]
        dest_root = out_root / key
        dest_root.mkdir(parents=True, exist_ok=True)
        ok = bad = 0
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(download_file, ds_id, f, dest_root) for f in files]
            for i, fut in enumerate(as_completed(futs), 1):
                name, size = fut.result()
                if size < 0:
                    bad += 1
                else:
                    ok += 1
                    total_bytes += size
                if i % 50 == 0 or i == len(files):
                    print(f"    {i}/{len(files)} 完成")
        print(f"    成功 {ok}，失败 {bad}，新增 {total_bytes/1e6:.1f} MB -> {dest_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
