#!/usr/bin/env python3
"""Normalize Windows aapt2 ZIP entry names (backslashes -> forward slashes).

Windows 版 aapt2 在 link 时会把 assets\mobile\... 以反斜杠写入 APK 的 ZIP 文件名；
Android AssetManager 只认正斜杠路径，导致 WebView 请求 assets 时全部 404。
本脚本在 zipalign / apksigner 之前原地修补未签名 APK 的 ZIP 文件名（等长替换，
不改动压缩数据、偏移和长度）。Linux/macOS 上 aapt2 已使用正斜杠，运行本脚本无操作。
"""
import os
import struct
import sys


def normalize(path: str) -> int:
    with open(path, "rb") as f:
        data = bytearray(f.read())
    fixed = 0
    pos = 0
    n_local = 0
    while pos + 30 <= len(data) and data[pos:pos + 4] == b"PK\x03\x04":
        (_sig, _ver, _flag, _comp, _t, _d, _crc, _csz, _usz,
         nlen, elen) = struct.unpack_from("<IHHHHHIIIHH", data, pos)
        start = pos + 30
        if b"\\" in data[start:start + nlen]:
            fixed += 1
            for i in range(start, start + nlen):
                if data[i] == 0x5C:
                    data[i] = 0x2F
        n_local += 1
        pos = start + nlen + elen + _csz
    pos = data.find(b"PK\x01\x02")
    n_central = 0
    while pos >= 0 and data[pos:pos + 4] == b"PK\x01\x02":
        (_sig, _vmade, _vneed, _flag, _comp, _t, _d, _crc, _csz, _usz,
         nlen, elen, clen, _disk, _iattr, _eattr, _off) = struct.unpack_from(
            "<IHHHHHHIIIHHHHHII", data, pos)
        start = pos + 46
        for i in range(start, start + nlen):
            if data[i] == 0x5C:
                data[i] = 0x2F
        n_central += 1
        pos = start + nlen + elen + clen
    print("zip entries local=%d central=%d; backslash names fixed=%d" % (n_local, n_central, fixed))
    if fixed:
        tmp = path + ".fixing"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return fixed


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: fix_zip_names.py <unsigned APK/zip>")
    normalize(sys.argv[1])
