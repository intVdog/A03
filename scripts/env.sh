#!/usr/bin/env bash
# 激活本项目的 conda 环境（micromamba 管理的 sigaudit 环境）
#
#   source scripts/env.sh
#
# 说明：本机原本没有 conda，且 $HOME 在沙箱中只读，因此 conda 根前缀与 HOME
# 都被重定向到项目目录内，保证任何机器上 `source scripts/env.sh` 即可复现。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

# conda/micromamba 根前缀（环境 sigaudit 位于 $MAMBA_ROOT_PREFIX/envs/sigaudit）
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$PROJECT_ROOT/env/mamba}"
export CONDA_PREFIX="$MAMBA_ROOT_PREFIX/envs/sigaudit"

# 兼容本机没有 micromamba 环境、但已经建好项目内 venv 的情况：
#   python3 -m venv env/venv && env/venv/bin/pip install ...
# 如果真正的 conda 环境存在，优先使用 conda 环境。
if [ ! -x "$CONDA_PREFIX/bin/python" ] && [ -x "$PROJECT_ROOT/env/venv/bin/python" ]; then
    export CONDA_PREFIX="$PROJECT_ROOT/env/venv"
fi

# 沙箱内 $HOME 只读：把 HOME 与各缓存重定向到项目目录
export HOME="$PROJECT_ROOT/env/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/env/cache"
export MPLCONFIGDIR="$PROJECT_ROOT/env/mpl"
export TMPDIR="$PROJECT_ROOT/env/tmp"
export PIP_CACHE_DIR="$PROJECT_ROOT/env/pipcache"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR"

export PATH="$CONDA_PREFIX/bin:$PROJECT_ROOT/env/bin:$PATH"
# conda-forge 的 opencv 需要 env 内的 libstdc++（系统版本过旧，缺 CXXABI_1.3.15）
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 国内镜像（下载权重/数据集时用）
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# CPU 推理/训练线程数
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

echo "[env] python=$(command -v python)"
python -c "import torch, cv2, ultralytics; print(f'[env] torch={torch.__version__} cv2={cv2.__version__} ultralytics={ultralytics.__version__}')"
