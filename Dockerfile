# 物流回单智能签名审核系统 —— 服务端镜像
# 镜像内包含：Python 虚拟环境 + 项目 MySQL 8 + Web 推理服务（7860）+ 手机信息查询服务（7861）
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PATH=/opt/venv/bin:$PATH \
    LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    MYSQL_ROOT_PASSWORD=123456

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

RUN printf '#!/bin/sh\nexit 101\n' > /usr/sbin/policy-rc.d \
    && chmod +x /usr/sbin/policy-rc.d \
    && apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv \
      mysql-server mysql-client \
      poppler-utils \
      fonts-noto-cjk \
      tzdata ca-certificates curl \
      libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/* /usr/sbin/policy-rc.d \
    && rm -rf /var/lib/mysql /var/run/mysqld \
    && mkdir -p /var/lib/mysql /var/run/mysqld /var/log/mysql /app \
    && chown -R mysql:mysql /var/lib/mysql /var/run/mysqld /var/log/mysql \
    && mysqld --no-defaults --basedir=/usr --initialize-insecure --user=mysql --datadir=/var/lib/mysql

WORKDIR /app
COPY requirements-docker.txt /tmp/requirements-docker.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -i "$PIP_INDEX_URL" --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -i "$PIP_INDEX_URL" -r /tmp/requirements-docker.txt \
    && rm -f /tmp/requirements-docker.txt

COPY app ./app
COPY src ./src
COPY configs ./configs
COPY database ./database
COPY tools ./tools
COPY weights ./weights
COPY docker ./docker
COPY seed ./seed
RUN chmod +x /app/docker/entrypoint.sh \
    && mkdir -p /app/data/issued /app/outputs/print \
    && touch /app/data/issued/ledger.jsonl

EXPOSE 7860 7861 3306
VOLUME ["/var/lib/mysql", "/app/data"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=5 \
  CMD curl -fsS http://127.0.0.1:7860/api/health || exit 1

CMD ["/app/docker/entrypoint.sh"]
