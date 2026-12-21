#!/usr/bin/env bash
# 一键启动：激活项目环境并启动统一前端（上传审核 + 实时摄像头）
# 用法:
#   ./start.sh
#   ./start.sh --port 8080
#   HOST=0.0.0.0 PORT=7860 ./start.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ ! -f scripts/env.sh ]; then
  echo "[start] 找不到 scripts/env.sh，请在项目根目录运行。" >&2
  exit 1
fi
# shellcheck disable=SC1091
source scripts/env.sh

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"
MOBILE_PORT="${MOBILE_PORT:-7861}"
if [ "$#" -eq 0 ]; then
  python -u app/webapp.py --host "$HOST" --port "$PORT" &
  MAIN_PID=$!
  MOBILE_PID=""
  if [ "$MOBILE_PORT" != "$PORT" ]; then
    python -u app/mobile_info.py --host "$HOST" --port "$MOBILE_PORT" &
    MOBILE_PID=$!
  fi
  cleanup() {
    kill "$MAIN_PID" 2>/dev/null || true
    if [ -n "$MOBILE_PID" ]; then kill "$MOBILE_PID" 2>/dev/null || true; fi
  }
  trap cleanup EXIT INT TERM
  wait "$MAIN_PID"
else
  exec python -u app/webapp.py "$@"
fi
