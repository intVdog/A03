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
if [ "$#" -eq 0 ]; then
  exec python -u app/webapp.py --host "$HOST" --port "$PORT"
fi
exec python -u app/webapp.py "$@"
