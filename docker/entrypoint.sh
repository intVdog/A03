#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/app"
MYSQL_ROOT_PASSWORD="${MYSQL_ROOT_PASSWORD:-123456}"
MYSQL_SOCKET="/var/run/mysqld/mysqld.sock"
MYSQL_DATADIR="/var/lib/mysql"
MYSQL_LOG="/var/log/mysql/error.log"

cd "$APP_DIR"
mkdir -p /var/run/mysqld /var/log/mysql /app/data/issued /app/outputs/print
chown -R mysql:mysql /var/run/mysqld "$MYSQL_DATADIR" /var/log/mysql 2>/dev/null || true
touch /app/data/issued/ledger.jsonl

# 首次启动时初始化项目 MySQL 数据目录（支持挂载空数据卷）。
if [ ! -d "$MYSQL_DATADIR/mysql" ]; then
  echo "[entrypoint] 初始化 MySQL 数据目录"
  mysqld --no-defaults --basedir=/usr --initialize-insecure --user=mysql --datadir="$MYSQL_DATADIR"
fi

if ! mysqladmin --protocol=socket --socket="$MYSQL_SOCKET" -uroot ping >/dev/null 2>&1; then
  echo "[entrypoint] 启动 MySQL"
  mysqld --no-defaults --basedir=/usr --user=mysql --datadir="$MYSQL_DATADIR" \
    --socket="$MYSQL_SOCKET" --pid-file=/var/run/mysqld/mysqld.pid \
    --port=3306 --bind-address=127.0.0.1 --mysqlx=0 \
    --log-error="$MYSQL_LOG" &
  MYSQL_PID=$!
fi

# 等待 MySQL ready
for _ in $(seq 1 60); do
  if mysqladmin --protocol=socket --socket="$MYSQL_SOCKET" -uroot ping >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
if ! mysqladmin --protocol=socket --socket="$MYSQL_SOCKET" -uroot ping >/dev/null 2>&1; then
  echo "[entrypoint] MySQL 启动失败，日志如下：" >&2
  tail -n 80 "$MYSQL_LOG" >&2 || true
  exit 1
fi

# 设置 root 密码（初始为无密码；持久化数据卷重启时幂等处理）。
if mysql --protocol=socket --socket="$MYSQL_SOCKET" -uroot -e 'SELECT 1' >/dev/null 2>&1; then
  MYSQL_AUTH=(-uroot)
elif mysql --protocol=socket --socket="$MYSQL_SOCKET" -uroot -p"$MYSQL_ROOT_PASSWORD" -e 'SELECT 1' >/dev/null 2>&1; then
  MYSQL_AUTH=(-uroot -p"$MYSQL_ROOT_PASSWORD")
else
  echo "[entrypoint] 无法登录 MySQL root 账号" >&2
  exit 1
fi

mysql --protocol=socket --socket="$MYSQL_SOCKET" "${MYSQL_AUTH[@]}" <<SQL
ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY '${MYSQL_ROOT_PASSWORD}';
CREATE USER IF NOT EXISTS 'root'@'%' IDENTIFIED WITH mysql_native_password BY '${MYSQL_ROOT_PASSWORD}';
GRANT ALL PRIVILEGES ON *.* TO 'root'@'%' WITH GRANT OPTION;
FLUSH PRIVILEGES;
SQL

mysql --protocol=socket --socket="$MYSQL_SOCKET" -uroot -p"$MYSQL_ROOT_PASSWORD" < "$APP_DIR/database/schema.sql"

export PYTHONPATH="$APP_DIR/src:$APP_DIR"
python -u "$APP_DIR/docker/seed.py"
export PYTHONUNBUFFERED=1
echo "[entrypoint] 启动 Web 服务 :7860 与手机信息查询 :7861"
python -u "$APP_DIR/app/mobile_info.py" --host 0.0.0.0 --port 7861 &
MOBILE_PID=$!
python -u "$APP_DIR/app/webapp.py" --config "$APP_DIR/configs/docker.yaml" --host 0.0.0.0 --port 7860 &
WEB_PID=$!

cleanup() {
  if [ -n "${WEB_PID:-}" ]; then kill "$WEB_PID" 2>/dev/null || true; fi
  if [ -n "${MOBILE_PID:-}" ]; then kill "$MOBILE_PID" 2>/dev/null || true; fi
  if [ -n "${MYSQL_PID:-}" ]; then kill "$MYSQL_PID" 2>/dev/null || true; fi
}
trap cleanup TERM INT EXIT

wait "$WEB_PID"
