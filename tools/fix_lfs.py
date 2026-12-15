"""修复 HF git clone 得到的 Git-LFS 指针文件。

`git clone` 在未安装 git-lfs 时只会拿到 130 字节的指针：
    version https://git-lfs.github.com/spec/v1
某文件 size 55820
需按 resolve 端点重新取真实内容。本脚本扫描目录中的指针文件并原地替换。

用法:
    python tools/fix_lfs.py --root data/raw/libreyolo_signatures \
        --repo datasets/LibreYOLO/signatures-xc8up
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
PTR_MAGIC = b"version https://git-lfs.github.com/spec/v1"


def is_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > 1024:
            return False
        with open(path, "rb") as f:
            return f.read(len(PTR_MAGIC)) == PTR_MAGIC
    except OSError:
        return False


def fetch(url: str, retries: int = 5) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sigaudit/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(str(last))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", required=True, help="例如 datasets/LibreYOLO/signatures-xc8up")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    root = Path(args.root)
    ptrs = [p for p in root.rglob("*") if p.is_file() and is_pointer(p)]
    print(f"发现 {len(ptrs)} 个 LFS 指针文件")
    if not ptrs:
        return 0

    ok = bad = 0
    total = 0

    def work(p: Path) -> tuple[Path, int]:
        rel = p.relative_to(root).as_posix()
        url = f"{HF_ENDPOINT}/{args.repo}/resolve/main/{rel}"
        data = fetch(url)
        if data.startswith(PTR_MAGIC):
            raise RuntimeError("仍然是指针")
        p.write_bytes(data)
        return p, len(data)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(work, p): p for p in ptrs}
        for i, fut in enumerate(as_completed(futs), 1):
            p = futs[fut]
            try:
                _, n = fut.result()
                ok += 1
                total += n
            except Exception as exc:  # noqa: BLE001
                bad += 1
                print(f"[WARN] {p}: {exc}", file=sys.stderr)
            if i % 50 == 0 or i == len(ptrs):
                print(f"  {i}/{len(ptrs)}")

    print(f"完成：修复 {ok}，失败 {bad}，共 {total/1e6:.1f} MB")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
