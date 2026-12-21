"""Shared helpers for portable, resumable, secret-safe downloads."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[2])))
DEFAULT_ENV_FILE = Path(os.environ.get("SKYDIVE_ENV_FILE", str(REPO_ROOT / ".env.local")))
DEFAULT_OSS_CKPT = Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints"))
DEFAULT_OSS_DATA = Path(os.environ.get("SKY_OSS_DATA", "./data"))

PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")


def unset_proxies() -> None:
    """Clear HTTP(S)/ALL proxy env vars when direct network access is desired."""
    for var in PROXY_VARS:
        os.environ.pop(var, None)


def load_env_local(env_file: Path = DEFAULT_ENV_FILE, *, override: bool = False) -> Dict[str, str]:
    """Parse KEY=VALUE pairs from .env.local into os.environ without ever logging values."""
    loaded: Dict[str, str] = {}
    if not env_file.is_file():
        return loaded
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if override or key not in os.environ:
            os.environ[key] = val
        loaded[key] = "<redacted>"
    return loaded


def prepare_china_env(*, keep_proxy: bool = False) -> tuple[Path, Path]:
    """Configure download environment with global defaults (overrideable via env/.env.local).

    Returns ``(ckpt_root, data_root)``. Set ``SKYDIVE_UNSET_PROXIES=1`` to clear proxy env vars
    unless ``keep_proxy=True``.
    """
    if not keep_proxy and os.environ.get("SKYDIVE_UNSET_PROXIES", "0") == "1":
        unset_proxies()
    load_env_local()
    os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    os.environ.setdefault("MODELSCOPE_REPO_TREE_PAGE_TIMEOUT_SECONDS", "120")
    oss_ckpt = Path(os.environ.get("SKY_OSS_CKPT", str(DEFAULT_OSS_CKPT)))
    oss_data = Path(os.environ.get("SKY_OSS_DATA", str(DEFAULT_OSS_DATA)))
    os.environ.setdefault("MODELSCOPE_CACHE", str(oss_ckpt / "modelscope_cache"))
    os.environ.setdefault("HF_HOME", str(oss_ckpt / "hf_cache"))
    return oss_ckpt, oss_data


prepare_download_env = prepare_china_env


def dir_stats(path: Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) recursively under path."""
    if not path.exists():
        return 0, 0
    count = 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            try:
                if fp.is_file():
                    count += 1
                    total += fp.stat().st_size
            except OSError:
                pass
    return count, total


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def log(msg: str) -> None:
    print(msg, file=sys.stdout, flush=True)
