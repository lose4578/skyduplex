#!/usr/bin/env bash
# Shared environment setup for SLURM compute jobs in streaming-qwen.
# Usage: source scripts/slurm_env.sh
#
# All paths/mirrors default to the current cluster layout and can be overridden via
# pre-exported environment variables or `.env.local`.

_SKYDIVE_SLURM_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd "$_SKYDIVE_SLURM_ENV_DIR/.." && pwd)}"
unset _SKYDIVE_SLURM_ENV_DIR

# CRITICAL: login node proxy 127.0.0.1:1056 is NOT listening on szgpu compute nodes.
if [ "${SKYDIVE_KEEP_PROXY:-0}" != "1" ]; then
    unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
fi

# Activate conda env (default: skydive-sft)
ENV_NAME="${ENV_NAME:-skydive-sft}"
if [ -z "${CONDA_SH:-}" ]; then
    if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
        CONDA_SH="$HOME/miniforge3/etc/profile.d/conda.sh"
    elif command -v conda >/dev/null 2>&1; then
        CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        CONDA_SH="$HOME/anaconda3/etc/profile.d/conda.sh"
    else
        CONDA_SH=""
    fi
fi

if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$ENV_NAME"
else
    echo "WARN: conda.sh not found (checked CONDA_SH=${CONDA_SH:-unset})" >&2
fi

# Load local secrets & path overrides (.env.local) without printing any values
if [ -f "$REPO_ROOT/.env.local" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env.local"
    set +a
fi

# Storage roots, mirrors & cache paths (all overrideable via env or .env.local)
export SKY_OSS_CKPT="${SKY_OSS_CKPT:-/oss/stellaredge-sz/ckpt/skydive}"
export SKY_OSS_DATA="${SKY_OSS_DATA:-/oss/stellaredge-sz/datasets/skydive}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$SKY_OSS_CKPT/modelscope_cache}"
export HF_HOME="${HF_HOME:-$SKY_OSS_CKPT/hf_cache}"
export SCRATCH_DIR="${SCRATCH_DIR:-${SLURM_TMPDIR:-/local_scratch/jobs/${SLURM_JOB_ID:-tmp}}}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-http://mirrors.cloud.aliyuncs.com/pypi/simple/}"
export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-mirrors.cloud.aliyuncs.com}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

_SKYDIVE_CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
if [ -d "$_SKYDIVE_CUDA_HOME" ]; then
    export CUDA_HOME="$_SKYDIVE_CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
unset _SKYDIVE_CUDA_HOME

# Expose conda-forge user-space libs (e.g. Playwright Chromium atk/gbm/X11)
if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/lib" ]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

# Pre-installed Playwright Chromium binary (respects env override, else checks default/auto-discovers)
if [ -z "${PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH:-}" ]; then
    _SKYDIVE_PW_DEFAULT="$HOME/.cache/ms-playwright/chromium-1259/chrome-linux64/chrome"
    if [ -x "$_SKYDIVE_PW_DEFAULT" ]; then
        export PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH="$_SKYDIVE_PW_DEFAULT"
    elif [ -d "$HOME/.cache/ms-playwright" ]; then
        _SKYDIVE_PW_AUTO="$(find "$HOME/.cache/ms-playwright" -maxdepth 3 -path '*/chrome-linux*/chrome' -type f 2>/dev/null | sort -V | tail -n 1 || true)"
        if [ -n "$_SKYDIVE_PW_AUTO" ]; then
            export PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH="$_SKYDIVE_PW_AUTO"
        fi
        unset _SKYDIVE_PW_AUTO
    fi
    unset _SKYDIVE_PW_DEFAULT
fi
