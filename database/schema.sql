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
