#!/usr/bin/env bash
# 停止项目内的 MySQL
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MYSQL_HOME="$PROJECT_ROOT/env/mysql"
MYSQL_BASE="$MYSQL_HOME/mysql-8.4.6-linux-glibc2.28-x86_64"
SOCK="$MYSQL_HOME/mysql.sock"
export LD_LIBRARY_PATH="$MYSQL_HOME/lib:$MYSQL_BASE/lib:$MYSQL_BASE/lib/private:${LD_LIBRARY_PATH:-}"

"$MYSQL_BASE/bin/mysqladmin" \
  --no-defaults \
  --socket="$SOCK" \
  -uroot \
  -p"${MYSQL_ROOT_PASSWORD:-123456}" \
  shutdown
echo "MySQL 已停止"
