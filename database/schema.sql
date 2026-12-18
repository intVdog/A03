CREATE DATABASE IF NOT EXISTS logistics
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_0900_ai_ci;

USE logistics;

CREATE TABLE IF NOT EXISTS logistics_info (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  company VARCHAR(128) NOT NULL COMMENT '公司',
  order_no VARCHAR(64) NOT NULL COMMENT '单号',
  order_time DATETIME NOT NULL COMMENT '时间',
  driver_name VARCHAR(64) DEFAULT NULL COMMENT '司机名',
  customer_name VARCHAR(64) DEFAULT NULL COMMENT '客户名',
  sender_address VARCHAR(255) NOT NULL COMMENT '发货地址',
  receiver_address VARCHAR(255) NOT NULL COMMENT '收货地址',
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  UNIQUE KEY uk_order_no (order_no),
  KEY idx_company_time (company, order_time),
  KEY idx_order_time (order_time)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci
  COMMENT='物流回单信息表';

CREATE TABLE IF NOT EXISTS app_users (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  username VARCHAR(64) NOT NULL COMMENT '账号',
  password_hash VARCHAR(255) NOT NULL COMMENT 'PBKDF2 口令散列',
  role VARCHAR(16) NOT NULL DEFAULT 'user' COMMENT '角色：admin/user',
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  PRIMARY KEY (id),
  UNIQUE KEY uk_app_users_username (username)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci
  COMMENT='Web 登录账号';

CREATE TABLE IF NOT EXISTS app_sessions (
  token_hash CHAR(64) NOT NULL COMMENT '会话令牌 SHA-256',
  user_id BIGINT UNSIGNED NOT NULL COMMENT '账号 ID',
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  expires_at DATETIME NOT NULL COMMENT '过期时间',
  PRIMARY KEY (token_hash),
  KEY idx_app_sessions_user (user_id),
  KEY idx_app_sessions_expires (expires_at),
  CONSTRAINT fk_app_sessions_user FOREIGN KEY (user_id)
    REFERENCES app_users (id) ON DELETE CASCADE
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci
  COMMENT='Web 登录会话';
