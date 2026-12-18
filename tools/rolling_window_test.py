"""滚动窗口接口测试：服务端始终只保留最近连续三帧，并返回其中的最佳帧结论。

用法：python tools/rolling_window_test.py http://127.0.0.1:7860
"""
from __future__ import annotations

import io
import os
import sys
import uuid
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GOOD = ROOT / "data/samples/closeup_signature.jpg"


def post(session: requests.Session, base: str, sid: str, data: bytes, name: str) -> dict:
    r = session.post(
        base.rstrip("/") + "/api/camera/frame",
        data={"session": sid, "annotated": "0", "source": "camera"},
        files={"file": (name, data, "image/jpeg")},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def login(base: str) -> requests.Session:
    """接口已启用登录会话，测试前使用默认管理员登录。"""
    session = requests.Session()
    r = session.post(
        base.rstrip("/") + "/api/auth/login",
        json={"username": os.environ.get("SIGAUDIT_USER", "admin"),
              "password": os.environ.get("SIGAUDIT_PASSWORD", "123456")},
        timeout=30,
    )
    r.raise_for_status()
    return session


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
    session = login(base)
    good = GOOD.read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (1200, 1600), "white").save(buf, format="JPEG")
    blank = buf.getvalue()
    sid = "rolling-test-" + uuid.uuid4().hex
    checks: list[tuple[str, bool, str]] = []

    frames = [("good", good)] * 3
    results = []
    for i, (label, data) in enumerate(frames, 1):
        p = post(session, base, sid, data, f"{label}_{i}.jpg")
        results.append(p)
        if i < 3:
            checks.append((f"sampling_{i}", p.get("sampling") is True and p.get("n_frames") == i,
                           str(p.get("n_frames"))))
        else:
            checks.append(("third_frame_final", p.get("sampling") is not True and
                           (p.get("consensus") or {}).get("n_frames") == 3, str(p.get("verdict"))))
            checks.append(("first_window_pass", p.get("verdict") == "pass",
                           f"{p.get('verdict')}/{p.get('category')}"))

    # 连续送入空白帧：窗口依次变为 [好,好,空] [好,空,空] [空,空,空]
    good_blank_steps = [
        ("blank1", blank, [True, True, False], "pass"),
        ("blank2", blank, [True, False, False], "manual"),
        ("blank3", blank, [False, False, False], "reject"),
    ]
    for label, data, expected_sig, expected_verdict in good_blank_steps:
        p = post(session, base, sid, data, label + ".jpg")
        cons = p.get("consensus") or {}
        checks.append((f"window_{label}_sig", cons.get("signature_votes") == expected_sig,
                       str(cons.get("signature_votes"))))
        checks.append((f"window_{label}_verdict", p.get("verdict") == expected_verdict,
                       str(p.get("verdict"))))

    # 再连续送入有效帧：窗口滑动到 [空,空,好] [空,好,好]
    for n, expected_sig, expected_verdict in [(1, [False, False, True], "manual"),
                                              (2, [False, True, True], "pass")]:
        p = post(session, base, sid, good, f"good_again_{n}.jpg")
        cons = p.get("consensus") or {}
        checks.append((f"window_recover{n}_sig", cons.get("signature_votes") == expected_sig,
                       str(cons.get("signature_votes"))))
        checks.append((f"window_recover{n}_verdict", p.get("verdict") == expected_verdict,
                       str(p.get("verdict"))))

    ok = True
    for name, passed, value in checks:
        print(f"{'ok' if passed else 'FAIL'}  {name}: {value}")
        ok = ok and passed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
