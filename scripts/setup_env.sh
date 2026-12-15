#!/usr/bin/env bash
# 从零重建 sigaudit 运行环境（micromamba + conda-forge）
#
#   bash scripts/setup_env.sh
#   source scripts/env.sh
#
# 背景：本机原本没有安装 conda，且 $HOME 在沙箱内只读，因此：
#   * 用 micromamba（单个静态二进制，比 Miniconda 安装器健壮）替代 conda 安装器；
#   * 把 conda 根前缀放在项目内的 env/mamba，缓存目录也全部重定向到项目内；
#   * 依赖优先走 conda-forge（pip 在本机下载大 wheel 会被限速/卡住）。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$PROJECT_ROOT/env/mamba}"
export HOME="$PROJECT_ROOT/env/home"
export CONDA_PKGS_DIRS="$PROJECT_ROOT/env/pkgs"
mkdir -p "$HOME" "$CONDA_PKGS_DIRS" env/bin

MM="$PROJECT_ROOT/env/bin/micromamba"

# 1) 安装 micromamba
if [ ! -x "$MM" ]; then
  echo "[1/4] 下载 micromamba"
  curl -L --retry 3 -o /tmp/mm.tar.bz2 \
    "https://micro.mamba.pm/api/micromamba/linux-64/latest"
  tar -xjf /tmp/mm.tar.bz2 -C "$PROJECT_ROOT/env"
  rm -rf "$PROJECT_ROOT/env/bin/bin"
  chmod +x "$MM"
else
  echo "[1/4] micromamba 已存在"
fi
"$MM" --version

# 2) 创建环境（python 3.10 + conda-forge 依赖）
if ! "$MM" env list | grep -qw sigaudit; then
  echo "[2/4] 创建环境 sigaudit（conda-forge）"
  "$MM" create -y -n sigaudit -f environment.yml
else
  echo "[2/4] 环境已存在，同步依赖"
  "$MM" install -y -n sigaudit -f environment.yml
fi

# 3) torch（CPU 版；有 GPU 请改用官方 CUDA 版命令）
PY="$MAMBA_ROOT_PREFIX/envs/sigaudit/bin/python"
echo "[3/4] 检查 torch"
if ! "$PY" -c "import torch" >/dev/null 2>&1; then
  "$PY" -m pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu
fi

# 4) 自检
echo "[4/4] 自检"
"$PY" - <<'EOF'
import torch, torchvision, cv2, numpy, ultralytics
print(f"torch={torch.__version__} torchvision={torchvision.__version__}")
print(f"opencv={cv2.__version__} numpy={numpy.__version__} ultralytics={ultralytics.__version__}")
EOF

cat <<'MSG'

环境就绪。下一步：
  source scripts/env.sh
  python tools/fetch_datasets.py
  python tools/gen_synthetic_receipts.py --n 1000
  python tools/prepare_dataset.py
MSG
