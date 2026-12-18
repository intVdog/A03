#!/usr/bin/env bash
# 启动项目内的 MySQL 8.4（用户态安装，默认端口 3306）
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MYSQL_HOME="$PROJECT_ROOT/env/mysql"
MYSQL_BASE="$MYSQL_HOME/mysql-8.4.6-linux-glibc2.28-x86_64"
SOCK="$MYSQL_HOME/mysql.sock"
PIDFILE="$MYSQL_HOME/mysqld.pid"
LOGFILE="$MYSQL_HOME/mysqld.log"
export LD_LIBRARY_PATH="$MYSQL_HOME/lib:$MYSQL_BASE/lib:$MYSQL_BASE/lib/private:${LD_LIBRARY_PATH:-}"

# 以 socket/TCP 实际存活为准，避免容器/命名空间里 PID 文件误判。
if [ -S "$SOCK" ] && "$MYSQL_BASE/bin/mysqladmin" \
    --socket="$SOCK" -uroot -p"${MYSQL_ROOT_PASSWORD:-123456}" ping >/dev/null 2>&1; then
  echo "MySQL 已在运行，socket=$SOCK"
  exit 0
fi
if (exec 3<>/dev/tcp/127.0.0.1/"${MYSQL_PORT:-3306}") 2>/dev/null; then
  exec 3>&-
  echo "MySQL 端口 127.0.0.1:${MYSQL_PORT:-3306} 已被占用，但 socket 不可用：$SOCK" >&2
  echo "请先执行 ./scripts/mysql_stop.sh 修复，再重新启动。" >&2
  exit 1
fi

rm -f "$SOCK" "$SOCK.lock" "$PIDFILE"
"$MYSQL_BASE/bin/mysqld" \
  --no-defaults \
  --basedir="$MYSQL_BASE" \
  --datadir="$MYSQL_HOME/data" \
  --socket="$SOCK" \
  --pid-file="$PIDFILE" \
  --log-error="$LOGFILE" \
  --port="${MYSQL_PORT:-3306}" \
  --bind-address=127.0.0.1 \
  --tmpdir="$MYSQL_HOME/tmp" \
  --lc-messages-dir="$MYSQL_BASE/share" \
  --character-set-server=utf8mb4 \
  --collation-server=utf8mb4_0900_ai_ci \
  --mysqlx=0 \
  --daemonize

for _ in $(seq 1 30); do
  [ -S "$SOCK" ] && break
  sleep 1
done
[ -S "$SOCK" ] || { echo "MySQL 启动失败，请查看 $LOGFILE"; exit 1; }
echo "MySQL 已启动：127.0.0.1:${MYSQL_PORT:-3306}，socket=$SOCK"
