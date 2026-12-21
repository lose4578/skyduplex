#!/usr/bin/env python3
"""Resumable downloader for Qwen models via Hugging Face Hub (default) or ModelScope."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dir_stats, fmt_bytes, log, prepare_china_env

MODEL_TARGETS = {
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "Qwen3.5-4B"),
    "qwen3.5-2b": ("Qwen/Qwen3.5-2B", "Qwen3.5-2B"),
    "qwen4-35b-a3b-fp8": ("Qwen/Qwen4-35B-A3B-FP8", "Qwen4-35B-A3B-FP8"),
    "qwen3.5-35b-a3b-fp8": ("Qwen/Qwen3.5-35B-A3B-FP8", "Qwen3.5-35B-A3B-FP8"),
    "qwen4-35b-a3b": ("Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B"),
    "qwen3.5-35b-a3b": ("Qwen/Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B"),
}

GROUPS = {
    "p1": ["qwen3.5-4b"],
    "p3": ["qwen4-35b-a3b-fp8", "qwen3.5-35b-a3b-fp8"],
    "all": ["qwen3.5-4b", "qwen4-35b-a3b-fp8", "qwen3.5-35b-a3b-fp8"],
}


def verify_model_dir(model_dir: Path, repo_id: str) -> None:
    cfg = model_dir / "config.json"
    if not cfg.is_file():
        raise RuntimeError(f"[{repo_id}] Missing config.json in {model_dir}")
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        expected = sorted(set(idx.get("weight_map", {}).values()))
        missing = [f for f in expected if not (model_dir / f).is_file() or (model_dir / f).stat().st_size == 0]
        if missing:
            raise RuntimeError(f"[{repo_id}] Missing/empty safetensors shards: {missing[:5]} (total {len(missing)})")
        sf_count = len(expected)
    else:
        sfs = [p for p in model_dir.glob("*.safetensors") if p.stat().st_size > 0]
        if not sfs:
            raise RuntimeError(f"[{repo_id}] No non-empty .safetensors files in {model_dir}")
        sf_count = len(sfs)
    n_files, n_bytes = dir_stats(model_dir)
    log(f"[{repo_id}] VERIFIED OK: {sf_count} safetensors, {n_files} files total, {fmt_bytes(n_bytes)} -> {model_dir}")


def download_via_modelscope(repo_id: str, local_dir: Path, max_workers: int) -> None:
    from modelscope.hub.snapshot_download import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    log(f"[{repo_id}] Downloading via ModelScope direct -> {local_dir}")
    snapshot_download(
        model_id=repo_id,
        local_dir=str(local_dir),
        max_workers=max_workers,
    )


def download_via_hf(repo_id: str, local_dir: Path, max_workers: int) -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    log(f"[{repo_id}] Downloading via {hf_endpoint} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(local_dir),
        token=hf_token,
        max_workers=max_workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Qwen models into local/shared storage.")
    parser.add_argument(
        "--targets",
        nargs="+",
        required=True,
        help=f"Target keys ({list(MODEL_TARGETS.keys())}) or groups ({list(GROUPS.keys())}).",
    )
    parser.add_argument("--source", choices=["hf", "modelscope"], default="hf")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--keep-proxy", action="store_true")
    args = parser.parse_args()

    oss_ckpt, _oss_data = prepare_china_env(keep_proxy=args.keep_proxy)
    models_root = oss_ckpt / "models"

    expanded: list[str] = []
    for t in args.targets:
        if t in GROUPS:
            expanded.extend(GROUPS[t])
        elif t in MODEL_TARGETS:
            expanded.append(t)
        else:
            raise SystemExit(f"Unknown target: {t}")

    for key in dict.fromkeys(expanded):
        repo_id, dirname = MODEL_TARGETS[key]
        dest = models_root / dirname
        if args.source == "modelscope":
            download_via_modelscope(repo_id, dest, args.max_workers)
        else:
            download_via_hf(repo_id, dest, args.max_workers)
        verify_model_dir(dest, repo_id)


if __name__ == "__main__":
    main()
