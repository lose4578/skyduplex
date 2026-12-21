#!/usr/bin/env bash
# Reproducible setup script for conda env `skydive-sft` (Python 3.12, CUDA 13.0, SM 8.9 L20Y).
# Run on a GPU compute node:
#   srun -p gpu-l20y-sz-full-rdma --gres=gpu:1 -c 16 --mem=64G --time=01:30:00 bash scripts/setup_env.sh

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/cluster-home/lose4578/code/streaming-qwen}"
ENV_NAME="${ENV_NAME:-skydive-sft}"

# Compute nodes do not run the login-node proxy
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export PIP_INDEX_URL="http://mirrors.cloud.aliyuncs.com/pypi/simple/"
export PIP_TRUSTED_HOST="mirrors.cloud.aliyuncs.com"

CONDA_SH="/cluster-home/lose4578/miniforge3/etc/profile.d/conda.sh"
source "$CONDA_SH"

# Create env with Python 3.12 + aria2 + ffmpeg from conda-forge (TUNA mirror in ~/.condarc)
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    mamba create -y -n "$ENV_NAME" python=3.12 aria2 ffmpeg -c conda-forge
else
    mamba install -y -n "$ENV_NAME" aria2 ffmpeg -c conda-forge
fi

conda activate "$ENV_NAME"

# PRIORITY 1: Fast download & API stack (unblocks data-mirror-scout immediately)
pip install -U pip wheel setuptools
pip install -U modelscope huggingface_hub openai httpx pyyaml pytest

# PRIORITY 2: Core ML stack (Aliyun VPC intranet mirror — 70+ MB/s, HTTP + trusted-host!)
pip install -U torch torchvision --index-url http://mirrors.cloud.aliyuncs.com/pypi/simple/ --trusted-host mirrors.cloud.aliyuncs.com || \
    pip install -U torch torchvision --index-url https://mirrors.aliyun.com/pypi/simple/
pip install -U "transformers>=5.26.0" accelerate peft datasets safetensors pillow numpy scipy av "qwen-vl-utils>=0.0.14" ms-swift playwright

# Optional/compiled attention & linear-attention kernels (build with SM 8.9 arch)
export TORCH_CUDA_ARCH_LIST="8.9"
export MAX_JOBS=16
pip install -U flash-attn --no-build-isolation || echo "WARN: flash-attn build failed"
pip install -U flash-linear-attention || echo "WARN: flash-linear-attention build failed"
pip install -U causal-conv1d --no-build-isolation || echo "WARN: causal-conv1d build failed"

# Install editable skydive package
pip install -e "$REPO_ROOT" --no-build-isolation --no-deps

# Install Playwright Chromium browser (using mirror fallback)
PLAYWRIGHT_DOWNLOAD_HOST="https://npmmirror.com/mirrors/playwright" playwright install chromium || \
    playwright install chromium
