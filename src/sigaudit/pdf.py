"""多页 PDF 按页栅格化：批量扫描件/高拍仪导出的常见入口。

优先使用系统自带的 poppler `pdftoppm`（当前环境已安装），不新增 Python 依赖；
退出码/超时会给出清晰错误。每个 PDF 页转成独立图像后交给现有单张流水线。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

__all__ = ["is_pdf", "render_pdf_pages", "render_pdf_files"]


def is_pdf(value) -> bool:
    return str(value).lower().endswith(".pdf")


def _pdftoppm() -> str:
    exe = shutil.which("pdftoppm")
    if not exe:
        raise RuntimeError("未找到 pdftoppm（poppler-utils），无法处理 PDF；请安装 poppler-utils 或把 PDF 导出成图片。")
    return exe


def _sort_pages(paths: list[Path]) -> list[Path]:
    def num(p: Path) -> int:
        m = re.search(r"-(\d+)\.(?:jpg|jpeg|png|ppm)$", p.name, re.I)
        return int(m.group(1)) if m else 0
    return sorted(paths, key=lambda p: (num(p), p.name))


def _run_pdftoppm(src: Path, out_prefix: Path, dpi: int, max_pages: int) -> None:
    cmd = [_pdftoppm(), "-r", str(int(dpi)), "-jpeg", "-jpegopt", "quality=90"]
    if max_pages:
        cmd += ["-l", str(int(max_pages))]
    cmd += [str(src), str(out_prefix)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=max(60, 30 * 60))
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "ignore").strip().splitlines()
        raise RuntimeError("PDF 渲染失败: " + (detail[-1] if detail else f"exit {proc.returncode}"))


def render_pdf_files(pdf: str | Path, out_dir: str | Path, stem: str | None = None,
                     dpi: int = 200, max_pages: int = 0) -> list[tuple[int, Path]]:
    """把 PDF 渲染成目录中的 jpg 页文件，返回 [(页码, 路径)]。"""
    src = Path(pdf)
    if not src.is_file():
        raise FileNotFoundError(src)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem or src.stem) or "pdf"
    prefix = out / base
    _run_pdftoppm(src, prefix, dpi, max_pages)
    files = _sort_pages(list(out.glob(f"{base}-*.jpg")) + list(out.glob(f"{base}-*.jpeg")))
    return [(int(re.search(r"-(\d+)\.", p.name).group(1)), p) for p in files]


def render_pdf_pages(pdf: str | Path | bytes, *, name: str | None = None, dpi: int = 200,
                     max_pages: int = 0) -> list[tuple[int, np.ndarray]]:
    """把 PDF（路径或字节）渲染成内存图像列表，供 Web 批处理使用。"""
    with tempfile.TemporaryDirectory(prefix="sigaudit_pdf_") as tmp:
        if isinstance(pdf, (bytes, bytearray)):
            src = Path(tmp) / (name or "upload.pdf")
            src.write_bytes(bytes(pdf))
        else:
            src = Path(pdf)
        files = render_pdf_files(src, tmp, stem="page", dpi=dpi, max_pages=max_pages)
        pages: list[tuple[int, np.ndarray]] = []
        for pno, p in files:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                pages.append((pno, img))
        return pages
