#!/usr/bin/env bash
# Shared environment setup for SLURM compute jobs in streaming-qwen.
# Usage: source scripts/slurm_env.sh

REPO_ROOT="${REPO_ROOT:-/cluster-home/lose4578/code/streaming-qwen}"

# CRITICAL: login node proxy 127.0.0.1:1056 is NOT listening on szgpu compute nodes.
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

# Activate conda env skydive-sft
CONDA_SH="/cluster-home/lose4578/miniforge3/etc/profile.d/conda.sh"
if [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate skydive-sft
else
    echo "WARN: conda.sh not found at $CONDA_SH" >&2
fi

# Load local secrets (.env.local) without printing any values
if [ -f "$REPO_ROOT/.env.local" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env.local"
    set +a
fi

# China mirror & OSS cache paths
export HF_ENDPOINT="https://hf-mirror.com"
export MODELSCOPE_CACHE="/oss/stellaredge-sz/ckpt/skydive/modelscope_cache"
export HF_HOME="/oss/stellaredge-sz/ckpt/skydive/hf_cache"
export SCRATCH_DIR="${SLURM_TMPDIR:-/local_scratch/jobs/${SLURM_JOB_ID:-tmp}}"
export PIP_INDEX_URL="http://mirrors.cloud.aliyuncs.com/pypi/simple/"
export PIP_TRUSTED_HOST="mirrors.cloud.aliyuncs.com"
export PYTHONUNBUFFERED=1

if [ -d "/usr/local/cuda-13.0" ]; then
    export CUDA_HOME="/usr/local/cuda-13.0"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi

# Expose conda-forge user-space libs (e.g. Playwright Chromium atk/gbm/X11)
if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/lib" ]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

# Pre-installed Playwright Chromium binary (full chrome-linux64/chrome)
export PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH="/cluster-home/lose4578/.cache/ms-playwright/chromium-1259/chrome-linux64/chrome"
