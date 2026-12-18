"""Web 账号与会话存储（MySQL）。

账号名和口令散列保存在物流库的 ``app_users`` 表，登录会话保存其 SHA-256
摘要到 ``app_sessions`` 表。口令使用 PBKDF2-HMAC-SHA256 + 随机盐，不保存明文。
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .config import DatabaseConfig

SESSION_COOKIE = "sigaudit_session"
SESSION_DAYS = 7
_PBKDF2_ITERATIONS = 240_000
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.\-\u4e00-\u9fff]{2,32}$")


class AuthError(Exception):
    """可反馈给登录页的账号错误。"""

    def __init__(self, message: str, code: int = 400) -> None:
        super().__init__(message)
        self.code = int(code)


def _connect(cfg: "DatabaseConfig"):
    import pymysql

    return pymysql.connect(
        host=cfg.host,
        port=int(cfg.port),
        user=cfg.user,
        password=cfg.password,
        database=cfg.name,
        charset="utf8mb4",
        connect_timeout=int(cfg.connect_timeout or 3),
        read_timeout=5,
        write_timeout=5,
        autocommit=False,
    )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, expected_hex = str(stored or "").split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        rounds = int(iterations)
        if rounds < 1000:
            return False
        salt = bytes.fromhex(salt_hex)
        digest = hashlib.pbkdf2_hmac("sha256", str(password).encode("utf-8"), salt, rounds)
        return hmac.compare_digest(digest.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def _validate_username(username: str) -> str:
    value = str(username or "").strip()
    if not _USERNAME_RE.fullmatch(value):
        raise AuthError("用户名需为 2-32 位字母、数字、中文或 _. -")
    return value


def _validate_password(password: str) -> str:
    value = str(password or "")
    if len(value) < 6 or len(value) > 128:
        raise AuthError("密码长度需为 6-128 位")
    return value


def _ensure_tables(conn) -> None:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS app_users (
              id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
              username VARCHAR(64) NOT NULL,
              password_hash VARCHAR(255) NOT NULL,
              role VARCHAR(16) NOT NULL DEFAULT 'user',
              created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY (id),
              UNIQUE KEY uk_app_users_username (username)
            ) ENGINE=InnoDB
              DEFAULT CHARSET=utf8mb4
              COLLATE=utf8mb4_0900_ai_ci
              COMMENT='Web 登录账号'
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS app_sessions (
              token_hash CHAR(64) NOT NULL,
              user_id BIGINT UNSIGNED NOT NULL,
              created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              expires_at DATETIME NOT NULL,
              PRIMARY KEY (token_hash),
              KEY idx_app_sessions_user (user_id),
              KEY idx_app_sessions_expires (expires_at),
              CONSTRAINT fk_app_sessions_user FOREIGN KEY (user_id)
                REFERENCES app_users (id) ON DELETE CASCADE
            ) ENGINE=InnoDB
              DEFAULT CHARSET=utf8mb4
              COLLATE=utf8mb4_0900_ai_ci
              COMMENT='Web 登录会话'
            """
        )


def ensure_schema(cfg: "DatabaseConfig") -> bool:
    """建账号/会话表，并在缺少时创建 admin / 123456。返回是否新建了 admin。"""
    conn = _connect(cfg)
    created_admin = False
    try:
        _ensure_tables(conn)
        with conn.cursor() as cursor:
            cursor.execute("SELECT id, role FROM app_users WHERE username=%s", ("admin",))
            row = cursor.fetchone()
            if row is None:
                cursor.execute(
                    "INSERT INTO app_users (username, password_hash, role) VALUES (%s,%s,%s)",
                    ("admin", hash_password("123456"), "admin"),
                )
                created_admin = True
            elif str(row[1] or "") != "admin":
                cursor.execute("UPDATE app_users SET role='admin' WHERE id=%s", (row[0],))
        conn.commit()
    finally:
        conn.close()
    return created_admin


def register_user(cfg: "DatabaseConfig", username: str, password: str) -> dict[str, Any]:
    username = _validate_username(username)
    password = _validate_password(password)
    import pymysql

    conn = _connect(cfg)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO app_users (username, password_hash, role) VALUES (%s,%s,'user')",
                (username, hash_password(password)),
            )
            user_id = int(cursor.lastrowid)
        conn.commit()
    except pymysql.err.IntegrityError as exc:
        conn.rollback()
        raise AuthError("用户名已存在", 409) from exc
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return {"id": user_id, "username": username, "role": "user"}


def authenticate(cfg: "DatabaseConfig", username: str, password: str) -> dict[str, Any] | None:
    username = str(username or "").strip()
    if not username:
        return None
    conn = _connect(cfg)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, username, password_hash, role FROM app_users WHERE username=%s",
                (username,),
            )
            row = cursor.fetchone()
    finally:
        conn.close()
    if not row or not verify_password(str(password or ""), str(row[2] or "")):
        return None
    return {
        "id": int(row[0]),
        "username": str(row[1]),
        "role": str(row[3] or "user"),
    }


def create_session(cfg: "DatabaseConfig", user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    conn = _connect(cfg)
    try:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM app_sessions WHERE expires_at <= NOW()")
            cursor.execute(
                "INSERT INTO app_sessions (token_hash, user_id, expires_at) "
                "VALUES (%s,%s,DATE_ADD(NOW(), INTERVAL %s DAY))",
                (digest, int(user_id), SESSION_DAYS),
            )
        conn.commit()
    finally:
        conn.close()
    return token


def get_session_user(cfg: "DatabaseConfig", token: str) -> dict[str, Any] | None:
    token = str(token or "")
    if not token:
        return None
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    conn = _connect(cfg)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT u.id, u.username, u.role FROM app_sessions s "
                "JOIN app_users u ON u.id=s.user_id "
                "WHERE s.token_hash=%s AND s.expires_at > NOW() LIMIT 1",
                (digest,),
            )
            row = cursor.fetchone()
            if row is not None:
                return {"id": int(row[0]), "username": str(row[1]), "role": str(row[2] or "user")}
            cursor.execute("DELETE FROM app_sessions WHERE token_hash=%s", (digest,))
        conn.commit()
    finally:
        conn.close()
    return None


def delete_session(cfg: "DatabaseConfig", token: str) -> None:
    token = str(token or "")
    if not token:
        return
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    conn = _connect(cfg)
    try:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM app_sessions WHERE token_hash=%s", (digest,))
        conn.commit()
    finally:
        conn.close()
