#!/usr/bin/env python3
"""Selective resumable downloader for target .tar shards of yyd7/OneStreamer-Core-SourceVideo.

Uses HF_ENDPOINT (default: https://huggingface.co) + HF_TOKEN from .env.local (never logged) via
aria2c (multi-connection resumable) or huggingface_hub fallback.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dir_stats, fmt_bytes, log, prepare_china_env

REPO_ID = "yyd7/OneStreamer-Core-SourceVideo"


def parse_tar_list(tar_list_file: Path | None, inline_tars: list[str] | None) -> list[str]:
    items: list[str] = []
    if tar_list_file is not None:
        text = tar_list_file.read_text(encoding="utf-8").strip()
        if tar_list_file.suffix == ".json":
            data = json.loads(text)
            if isinstance(data, list):
                items.extend(str(x).strip() for x in data if str(x).strip())
            elif isinstance(data, dict):
                for key in ("tars", "archive_paths", "shards", "files"):
                    if isinstance(data.get(key), list):
                        items.extend(str(x).strip() for x in data[key] if str(x).strip())
                        break
        else:
            for line in text.splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    items.append(s)
    if inline_tars:
        items.extend(t.strip() for t in inline_tars if t.strip())
    # Deduplicate preserving order and normalize leading slashes
    return list(dict.fromkeys(p.lstrip("/") for p in items))


def download_via_aria2(
    rel_path: str,
    dest: Path,
    connections: int = 4,
    rate_limit: str = "6M",
) -> None:
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    url = f"{hf_endpoint}/datasets/{REPO_ID}/resolve/main/{rel_path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "aria2c",
        "-c",
        "-x",
        str(connections),
        "-s",
        str(connections),
        "-k",
        "1M",
        "--file-allocation=none",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        "--max-tries=5",
        "--retry-wait=3",
        "--console-log-level=warn",
        "--summary-interval=30",
        "-d",
        str(dest.parent),
        "-o",
        dest.name,
    ]
    if rate_limit and rate_limit != "0":
        cmd.append(f"--max-overall-download-limit={rate_limit}")
    if hf_token:
        cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
    cmd.append(url)
    log(f"[aria2c] Fetching {rel_path} -> {dest}")
    # Do NOT print cmd (contains auth header)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"aria2c failed (exit {proc.returncode}) for {rel_path}")


def download_via_hf_hub(rel_paths: list[str], out_dir: Path, max_workers: int = 4) -> None:
    from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    log(f"[hf_hub] Fetching {len(rel_paths)} tar shards -> {out_dir}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=rel_paths,
        token=hf_token,
        max_workers=max_workers,
    )


def verify_tar_integrity(tar_path: Path, manifest_path: Path | None) -> tuple[int, int]:
    if not tar_path.is_file() or tar_path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty tar: {tar_path}")
    # Quick header scan (fast for uncompressed tar)
    with tarfile.open(tar_path, "r") as tf:
        members = tf.getmembers()
    if manifest_path is not None and manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = len(m.get("assets", []))
        if expected > 0 and len(members) < expected:
            raise RuntimeError(
                f"Tar member mismatch for {tar_path.name}: got {len(members)}, manifest expects {expected}"
            )
    return len(members), tar_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Selectively download OneStreamer source video .tar shards.")
    parser.add_argument("--tar-list", type=Path, help="Text or JSON file listing relative .tar paths.")
    parser.add_argument("--tars", nargs="*", help="Inline relative .tar paths (e.g. UCF-Crime/part-00000.tar).")
    parser.add_argument("--method", choices=["aria2", "hf_hub"], default="aria2")
    parser.add_argument("--connections", type=int, default=8, help="aria2c connections per shard.")
    parser.add_argument("--rate-limit", default="0", help="aria2c --max-overall-download-limit (0=unlimited on compute nodes).")
    parser.add_argument("--max-workers", type=int, default=8, help="hf_hub parallel workers.")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--keep-proxy", action="store_true")
    args = parser.parse_args()

    _oss_ckpt, oss_data = prepare_china_env(keep_proxy=args.keep_proxy)
    out_dir = oss_data / "raw" / "onestreamer_videos"
    manifest_root = oss_data / "raw" / "onestreamer_manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    rel_paths = parse_tar_list(args.tar_list, args.tars)
    if not rel_paths:
        raise SystemExit("No .tar paths provided via --tar-list or --tars.")

    log(f"[OneStreamer tars] Target shard count: {len(rel_paths)} -> {out_dir}")
    use_aria2 = args.method == "aria2" and shutil.which("aria2c") is not None
    if use_aria2:
        for idx, rel in enumerate(rel_paths, 1):
            dest = out_dir / rel
            manifest_rel = rel[:-4] + ".manifest.json" if rel.endswith(".tar") else None
            manifest_path = (manifest_root / manifest_rel) if manifest_rel else None
            # Skip already-verified shards
            if dest.is_file() and dest.stat().st_size > 0 and not args.skip_verify:
                try:
                    n_mem, sz = verify_tar_integrity(dest, manifest_path)
                    log(f"[{idx}/{len(rel_paths)}] SKIP (already verified): {rel} ({n_mem} members, {fmt_bytes(sz)})")
                    continue
                except Exception:
                    log(f"[{idx}/{len(rel_paths)}] Existing file incomplete, resuming: {rel}")
            download_via_aria2(rel, dest, connections=args.connections, rate_limit=args.rate_limit)
            if not args.skip_verify:
                n_mem, sz = verify_tar_integrity(dest, manifest_path)
                log(f"[{idx}/{len(rel_paths)}] VERIFIED: {rel} ({n_mem} members, {fmt_bytes(sz)})")
    else:
        download_via_hf_hub(rel_paths, out_dir, max_workers=args.max_workers)
        if not args.skip_verify:
            for rel in rel_paths:
                dest = out_dir / rel
                manifest_rel = rel[:-4] + ".manifest.json" if rel.endswith(".tar") else None
                manifest_path = (manifest_root / manifest_rel) if manifest_rel else None
                verify_tar_integrity(dest, manifest_path)

    n_files, n_bytes = dir_stats(out_dir)
    log(f"[OneStreamer tars] DONE: {n_files} files, {fmt_bytes(n_bytes)} -> {out_dir}")


if __name__ == "__main__":
    main()
