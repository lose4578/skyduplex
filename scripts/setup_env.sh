#!/usr/bin/env bash
# Reproducible setup script for conda env `skydive-sft` (SkyDuplex, Python 3.12, CUDA).
# Run locally on a GPU machine or on a SLURM GPU node:
#   srun -p <gpu-partition> --gres=gpu:1 -c 16 --mem=64G --time=01:30:00 bash scripts/setup_env.sh
#
# Optional overrides:
#   REPO_ROOT, ENV_NAME, PYTHON_VERSION, CONDA_SH, UNSET_PROXIES=0|1,
#   PIP_INDEX_URL, PIP_FALLBACK_INDEX_URL, PIP_TRUSTED_HOST, HF_ENDPOINT,
#   MODELSCOPE_CACHE, TORCH_CUDA_ARCH_LIST, MAX_JOBS, PLAYWRIGHT_DOWNLOAD_HOST

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ENV_NAME="${ENV_NAME:-skydive-sft}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

# Optional: set UNSET_PROXIES=1 on compute nodes without a reachable login-node proxy
if [ "${UNSET_PROXIES:-0}" = "1" ]; then
    unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
fi

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
PIP_FALLBACK_INDEX_URL="${PIP_FALLBACK_INDEX_URL:-https://pypi.org/simple}"
if [ -n "${PIP_TRUSTED_HOST:-}" ]; then
    export PIP_TRUSTED_HOST="$PIP_TRUSTED_HOST"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
if [ -n "${MODELSCOPE_CACHE:-}" ]; then
    export MODELSCOPE_CACHE="$MODELSCOPE_CACHE"
fi

# Locate conda.sh (respect explicit CONDA_SH, then $HOME/miniforge3, then active conda base)
if [ -z "${CONDA_SH:-}" ]; then
    if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
        CONDA_SH="$HOME/miniforge3/etc/profile.d/conda.sh"
    elif command -v conda >/dev/null 2>&1; then
        CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
    else
        echo "ERROR: conda.sh not found; set CONDA_SH=/path/to/etc/profile.d/conda.sh" >&2
        exit 1
    fi
fi
# shellcheck disable=SC1090
source "$CONDA_SH"

CONDA_SOLVER="$(command -v mamba || echo conda)"
CONDA_PKGS=(
    aria2
    ffmpeg
    # User-space shared libraries required by Playwright headless Chromium on non-root Linux nodes
    atk-1.0
    at-spi2-atk
    at-spi2-core
    mesa-libgallium
    xorg-libxcomposite
    xorg-libxdamage
)

# Create/update env with Python + aria2 + ffmpeg + headless-Chromium libs from conda-forge
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    "$CONDA_SOLVER" create -y -n "$ENV_NAME" "python=${PYTHON_VERSION}" pip "${CONDA_PKGS[@]}" -c conda-forge
else
    "$CONDA_SOLVER" install -y -n "$ENV_NAME" pip "${CONDA_PKGS[@]}" -c conda-forge
fi

conda activate "$ENV_NAME"

# PRIORITY 1: Fast download, serialization & API stack
pip install -U pip wheel setuptools
pip install -U modelscope huggingface_hub httpx pyyaml pyarrow tokenizers tiktoken pytest

# PRIORITY 2: Core ML stack (uses PIP_INDEX_URL with fallback mirror)
TORCH_PIP_ARGS=(--index-url "$PIP_INDEX_URL")
if [ -n "${PIP_TRUSTED_HOST:-}" ]; then
    TORCH_PIP_ARGS+=(--trusted-host "$PIP_TRUSTED_HOST")
fi
pip install -U torch torchvision "${TORCH_PIP_ARGS[@]}" || \
    pip install -U torch torchvision --index-url "$PIP_FALLBACK_INDEX_URL"

# Cap transformers below 5.27 (model loaders enforce use_kernels=False verified on 5.26.0)
pip install -U "transformers>=5.26.0,<5.27" accelerate peft datasets safetensors pillow numpy scipy einops av "qwen-vl-utils>=0.0.14" ms-swift playwright

# PRIORITY 3: Optional/compiled linear-attention & attention kernels (adjust TORCH_CUDA_ARCH_LIST for your GPU)
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-16}"
pip install -U ninja
pip install -U flash-linear-attention || echo "WARN: flash-linear-attention install failed"
pip install -U causal-conv1d --no-build-isolation || echo "WARN: causal-conv1d build failed"
pip install -U flash-attn --no-build-isolation || echo "WARN: flash-attn build failed (Skydive auto-falls back to PyTorch SDPA)"

# Install editable skydive package
pip install -e "$REPO_ROOT" --no-build-isolation --no-deps

# Install Playwright Chromium browser (honors optional PLAYWRIGHT_DOWNLOAD_HOST override)
if [ -n "${PLAYWRIGHT_DOWNLOAD_HOST:-}" ]; then
    PLAYWRIGHT_DOWNLOAD_HOST="$PLAYWRIGHT_DOWNLOAD_HOST" playwright install chromium || playwright install chromium
else
    playwright install chromium
fi

# Note for demo video rendering (`scripts/render_demo_videos.py`):
# Ensure a CJK TrueType font (e.g., NotoSansSC-Regular.ttf) is installed under
# ~/.local/share/fonts/ or /usr/share/fonts/ so bilingual HUD overlays render cleanly.
echo "NOTE: For demo video rendering (scripts/render_demo_videos.py), ensure NotoSansSC-Regular.ttf is present in ~/.local/share/fonts/ or /usr/share/fonts/."
