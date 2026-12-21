#!/usr/bin/env python3
"""Resumable downloader for Batch-0 open datasets into OSS via ModelScope direct (or hf-mirror fallback)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dir_stats, fmt_bytes, log, prepare_china_env

DATASET_SPECS = {
    "showui": {
        "repo_id": "showlab/ShowUI-pi-data",
        "subdir": "showui_pi",
        "allow_patterns": [
            "README.md",
            "meta/*",
            "meta/**",
            "data/chunk-000/file-000.parquet",
            "data/chunk-001/file-000.parquet",
        ],
        "expected_min_files": 3,
    },
    "onestreamer_1m": {
        "repo_id": "MCG-NJU/OneStreamer-1M",
        "subdir": "onestreamer_1m",
        "allow_patterns": None,
        "expected_min_files": 130,
    },
    "onestreamer_1m_core": {
        "repo_id": "MCG-NJU/OneStreamer-1M",
        "subdir": "onestreamer_1m",
        "allow_patterns": [
            "README.md",
            "Proactive_Interaction/OneStreamer-Core/Active_counting/*",
            "Proactive_Interaction/OneStreamer-Core/Alerts_and_reminders/*",
            "Proactive_QA/OneStreamer-Core/Anomaly_QA/*",
            "Perception_and_Memory_QA/OneStreamer-Core/Procedural_QA/*",
            "Perception_and_Memory_QA/StreamForest/Temporal_grounding/internvid_temporal_25001_25001_clean.jsonl",
        ],
        "expected_min_files": 8,
    },
    "pixmo_docs": {
        "repo_id": "allenai/pixmo-docs",
        "subdir": "pixmo_docs",
        "allow_patterns": [
            "README.md",
            "diagrams/*",
            "charts/train-00000-of-00050.parquet",
            "charts/train-00001-of-00050.parquet",
            "tables/train-00000-of-00014.parquet",
            "tables/train-00001-of-00014.parquet",
        ],
        "expected_min_files": 10,
    },
    "agentnet": {
        "repo_id": "xlangai/AgentNet",
        "subdir": "agentnet",
        "allow_patterns": [
            "README.md",
            "LICENSE.txt",
            "agentnet_ubuntu_5k.jsonl",
            "meta_data_merged.jsonl",
            "ubuntu_images/*",
        ],
        "expected_min_files": 17,
    },
}

GROUPS = {
    "p2": ["showui", "onestreamer_1m", "pixmo_docs"],
    "p4": ["agentnet"],
    "all": ["showui", "onestreamer_1m", "pixmo_docs", "agentnet"],
}


def download_dataset(key: str, raw_root: Path, source: str, max_workers: int) -> None:
    spec = DATASET_SPECS[key]
    repo_id = spec["repo_id"]
    dest = raw_root / spec["subdir"]
    dest.mkdir(parents=True, exist_ok=True)
    allow_patterns = spec["allow_patterns"]

    if source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download

        log(f"[{key}] Downloading {repo_id} via ModelScope direct -> {dest}")
        kwargs = {
            "repo_id": repo_id,
            "repo_type": "dataset",
            "local_dir": str(dest),
            "max_workers": max_workers,
        }
        if allow_patterns is not None:
            kwargs["allow_patterns"] = allow_patterns
        snapshot_download(**kwargs)
    else:
        from huggingface_hub import snapshot_download

        hf_token = os.environ.get("HF_TOKEN", "").strip() or None
        hf_endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
        log(f"[{key}] Downloading {repo_id} via {hf_endpoint} -> {dest}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(dest),
            allow_patterns=allow_patterns,
            token=hf_token,
            max_workers=max_workers,
        )

    n_files, n_bytes = dir_stats(dest)
    if n_files < spec["expected_min_files"] or n_bytes == 0:
        raise RuntimeError(
            f"[{key}] Incomplete download in {dest}: found {n_files} files ({fmt_bytes(n_bytes)}), "
            f"expected >= {spec['expected_min_files']}"
        )
    if key == "agentnet":
        zparts = list((dest / "ubuntu_images").glob("images.*"))
        if len(zparts) < 14:
            raise RuntimeError(f"[agentnet] Expected 14 ubuntu_images split-zip files, found {len(zparts)}")
    log(f"[{key}] VERIFIED OK: {n_files} files, {fmt_bytes(n_bytes)} -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Batch-0 open datasets into OSS.")
    parser.add_argument(
        "--targets",
        nargs="+",
        required=True,
        help=f"Target keys ({list(DATASET_SPECS.keys())}) or groups ({list(GROUPS.keys())}).",
    )
    parser.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--keep-proxy", action="store_true")
    args = parser.parse_args()

    _oss_ckpt, oss_data = prepare_china_env(keep_proxy=args.keep_proxy)
    raw_root = oss_data / "raw"

    expanded: list[str] = []
    for t in args.targets:
        if t in GROUPS:
            expanded.extend(GROUPS[t])
        elif t in DATASET_SPECS:
            expanded.append(t)
        else:
            raise SystemExit(f"Unknown target: {t}")

    for key in dict.fromkeys(expanded):
        download_dataset(key, raw_root, args.source, args.max_workers)


if __name__ == "__main__":
    main()
