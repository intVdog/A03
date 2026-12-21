#!/usr/bin/env bash
# MySQL 客户端入口：scripts/mysql.sh -uroot -p123456
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MYSQL_HOME="$PROJECT_ROOT/env/mysql"
MYSQL_BASE="$MYSQL_HOME/mysql-8.4.6-linux-glibc2.28-x86_64"
export LD_LIBRARY_PATH="$MYSQL_HOME/lib:$MYSQL_BASE/lib:$MYSQL_BASE/lib/private:${LD_LIBRARY_PATH:-}"

exec "$MYSQL_BASE/bin/mysql" \
  --no-defaults \
  --socket="$MYSQL_HOME/mysql.sock" \
  --default-character-set=utf8mb4 \
  "$@"
