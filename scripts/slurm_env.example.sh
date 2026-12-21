#!/usr/bin/env bash
# Portable environment setup template for SLURM or local GPU jobs in SkyDuplex.
# Usage:
#   cp scripts/slurm_env.example.sh scripts/slurm_env.sh
#   # (customize storage roots, conda env, or mirrors if needed)
#   source scripts/slurm_env.sh
#
# All paths and endpoints use portable defaults and can be overridden via
# pre-exported environment variables or `.env.local`.

_SKYDIVE_SLURM_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd "$_SKYDIVE_SLURM_ENV_DIR/.." && pwd)}"
unset _SKYDIVE_SLURM_ENV_DIR

# Load local secrets & path overrides (.env.local) first so ENV_NAME / CONDA_SH / proxy overrides take effect
if [ -f "$REPO_ROOT/.env.local" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env.local"
    set +a
fi

# Optional: set SKYDIVE_UNSET_PROXIES=1 on compute nodes that cannot reach a login-node proxy
if [ "${SKYDIVE_UNSET_PROXIES:-0}" = "1" ]; then
    unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
fi

# Activate conda env (default: skydive-sft)
ENV_NAME="${ENV_NAME:-skydive-sft}"
if [ -z "${CONDA_SH:-}" ]; then
    if command -v conda >/dev/null 2>&1; then
        CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
    elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
        CONDA_SH="$HOME/miniforge3/etc/profile.d/conda.sh"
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

# Storage roots, endpoints & cache paths (all overrideable via env or .env.local)
export SKY_OSS_CKPT="${SKY_OSS_CKPT:-./checkpoints}"
export SKY_OSS_DATA="${SKY_OSS_DATA:-./data}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$SKY_OSS_CKPT/modelscope_cache}"
export HF_HOME="${HF_HOME:-$SKY_OSS_CKPT/hf_cache}"
export SCRATCH_DIR="${SCRATCH_DIR:-${SLURM_TMPDIR:-/tmp/skydive_${SLURM_JOB_ID:-local}}}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

_SKYDIVE_CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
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

# Auto-discover Playwright Chromium binary when PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH is unset
if [ -z "${PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH:-}" ] && [ -d "$HOME/.cache/ms-playwright" ]; then
    _SKYDIVE_PW_AUTO="$(find "$HOME/.cache/ms-playwright" -maxdepth 3 -path '*/chrome-linux*/chrome' -type f 2>/dev/null | sort -V | tail -n 1 || true)"
    if [ -n "$_SKYDIVE_PW_AUTO" ]; then
        export PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH="$_SKYDIVE_PW_AUTO"
    fi
    unset _SKYDIVE_PW_AUTO
fi
