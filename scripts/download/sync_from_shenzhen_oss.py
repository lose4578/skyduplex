#!/usr/bin/env python3
"""High-speed intranet sync from a cn-shenzhen OSS staging bucket into /oss/stellaredge-sz/.

Uses https://oss-cn-shenzhen-internal.aliyuncs.com (~150+ MiB/s to local NVMe from szgpu VPC
nodes, bypassing public NAT completely). Stages downloads on local NVMe before sequential copy
into fuse.ossfs2 (which rejects random-offset multipart pwrite on files >100 MB).
Reads credentials via ~/.ossutilconfig (never echoed).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dir_stats, fmt_bytes, log, prepare_china_env

SZ_REGION = os.environ.get("SKY_OSS_REGION", "cn-shenzhen")
SZ_INTERNAL_ENDPOINT = os.environ.get(
    "SKY_OSS_INTERNAL_ENDPOINT",
    "https://oss-cn-shenzhen-internal.aliyuncs.com",
)
OSS_MOUNT_PREFIX = os.environ.get("SKY_OSS_MOUNT_PREFIX", "/oss/")

DEFAULT_LAYOUT = {
    "qwen3.5-4b": ("models/Qwen3.5-4B", "ckpt", "models/Qwen3.5-4B"),
    "qwen3.5-35b-a3b-fp8": ("models/Qwen3.5-35B-A3B-FP8", "ckpt", "models/Qwen3.5-35B-A3B-FP8"),
    "qwen4-35b-a3b-fp8": ("models/Qwen4-35B-A3B-FP8", "ckpt", "models/Qwen4-35B-A3B-FP8"),
    "qwen4-35b-a3b": ("models/Qwen4-35B-A3B", "ckpt", "models/Qwen4-35B-A3B"),
    "pixmo_docs": ("raw/pixmo_docs", "data", "raw/pixmo_docs"),
    "agentnet": ("raw/agentnet", "data", "raw/agentnet"),
    "onestreamer_videos": ("raw/onestreamer_videos", "data", "raw/onestreamer_videos"),
}


def find_ossutil() -> str:
    for cand in ("/usr/local/bin/ossutil", shutil.which("ossutil"), str(Path.home() / ".local/bin/ossutil")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("ossutil binary not found in /usr/local/bin/ossutil, PATH, or ~/.local/bin/ossutil")


def resolve_stage_root(stage_dir: Path | None) -> Path:
    if stage_dir is not None:
        return stage_dir
    for env_key in ("SLURM_TMPDIR", "SCRATCH_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).exists() and os.access(val, os.W_OK):
            return Path(val) / "skydive_oss_stage"
    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    cand = Path(f"/local_scratch/jobs/{job_id}")
    if cand.exists() and os.access(cand, os.W_OK):
        return cand / "skydive_oss_stage"
    return Path(f"/tmp/skydive_oss_stage_{job_id}")


def sequential_copy_tree(src_root: Path, dst_root: Path) -> tuple[int, int]:
    """Copy staged files sequentially into fuse.ossfs2 (zero random-offset pwrite)."""
    copied = 0
    total_bytes = 0
    for root, _dirs, files in os.walk(src_root):
        rel_dir = Path(root).relative_to(src_root)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in sorted(files):
            src_fp = Path(root) / fn
            dst_fp = target_dir / fn
            src_sz = src_fp.stat().st_size
            if dst_fp.is_file() and dst_fp.stat().st_size == src_sz:
                total_bytes += src_sz
                continue
            # Remove any stale partial file first, then write sequentially in 16 MiB chunks
            if dst_fp.exists():
                dst_fp.unlink()
            with open(src_fp, "rb") as fin, open(dst_fp, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
            if dst_fp.stat().st_size != src_sz:
                raise RuntimeError(f"Size mismatch after sequential copy: {dst_fp}")
            copied += 1
            total_bytes += src_sz
    return copied, total_bytes


def sync_prefix(
    ossutil: str,
    bucket: str,
    src_prefix: str,
    dst_dir: Path,
    *,
    stage_root: Path,
    jobs: int = 16,
    parallel: int = 8,
    dry_run: bool = False,
) -> None:
    bkt = bucket.removeprefix("oss://").strip("/")
    prefix = src_prefix.strip("/")
    src_uri = f"oss://{bkt}/{prefix}/" if prefix else f"oss://{bkt}/"
    dst_dir.mkdir(parents=True, exist_ok=True)

    use_stage = str(dst_dir).startswith(OSS_MOUNT_PREFIX)
    dl_target = (stage_root / prefix.replace("/", "__")) if use_stage else dst_dir
    out_dir = stage_root / "_ossutil_output"
    if not dry_run:
        dl_target.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        ossutil,
        "cp",
        "-r",
        "-u",
        "-f",
        src_uri,
        str(dl_target) + "/",
        "--region",
        SZ_REGION,
        "--endpoint",
        SZ_INTERNAL_ENDPOINT,
        "-j",
        str(jobs),
        "--parallel",
        str(parallel),
        "--output-dir",
        str(out_dir),
    ]
    log(f"[oss-sz-sync] {src_uri} -> {dl_target} -> {dst_dir} (jobs={jobs}, parallel={parallel}, stage={use_stage})")
    if dry_run:
        log("  [dry-run] " + " ".join(cmd))
        return

    t0 = time.monotonic()
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ossutil cp failed (exit {proc.returncode}) for {src_uri}")
    dt_dl = time.monotonic() - t0
    st_files, st_bytes = dir_stats(dl_target)
    log(
        f"[oss-sz-sync] Stage download complete: {st_files} files, {fmt_bytes(st_bytes)} "
        f"in {dt_dl:.1f}s ({(st_bytes / 1048576.0) / max(dt_dl, 0.1):.1f} MiB/s)"
    )

    if use_stage:
        t1 = time.monotonic()
        copied, total_b = sequential_copy_tree(dl_target, dst_dir)
        dt_cp = time.monotonic() - t1
        log(
            f"[oss-sz-sync] Sequential copy -> OSS complete: {copied} new files ({fmt_bytes(total_b)}) "
            f"in {dt_cp:.1f}s ({(total_b / 1048576.0) / max(dt_cp, 0.1):.1f} MiB/s)"
        )
        shutil.rmtree(dl_target, ignore_errors=True)

    n_files, n_bytes = dir_stats(dst_dir)
    if n_files < st_files or n_bytes < st_bytes:
        raise RuntimeError(
            f"[oss-sz-sync] Verification mismatch in {dst_dir}: {n_files}/{st_files} files, {n_bytes}/{st_bytes} bytes"
        )
    log(f"[oss-sz-sync] VERIFIED OK: {n_files} files, {fmt_bytes(n_bytes)} -> {dst_dir}")


def main() -> None:
    default_bucket = os.environ.get("SKY_OSS_STAGING_BUCKET", "").strip() or None
    parser = argparse.ArgumentParser(description="Sync models/datasets from a cn-shenzhen OSS bucket via intranet.")
    parser.add_argument(
        "--bucket",
        default=default_bucket,
        required=default_bucket is None,
        help="cn-shenzhen bucket name (or set SKY_OSS_STAGING_BUCKET; e.g. env-reconstruct-acs-sz).",
    )
    parser.add_argument(
        "--targets",
        nargs="*",
        choices=sorted(DEFAULT_LAYOUT.keys()),
        help="Standard targets to sync using default prefix layout.",
    )
    parser.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="SRC_PREFIX=DST_DIR",
        help="Explicit mapping from bucket prefix to absolute destination directory (repeatable).",
    )
    parser.add_argument("--list-bucket", action="store_true", help="List top-level prefixes in --bucket and exit.")
    parser.add_argument("--stage-dir", type=Path, default=None, help="Local NVMe staging directory.")
    parser.add_argument("--jobs", "-j", type=int, default=16, help="Concurrent multi-file tasks (default 16).")
    parser.add_argument("--parallel", type=int, default=8, help="Per-file multipart concurrency (default 8).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    oss_ckpt, oss_data = prepare_china_env(keep_proxy=False)
    ossutil = find_ossutil()
    stage_root = resolve_stage_root(args.stage_dir)

    if args.list_bucket:
        bkt = args.bucket.removeprefix("oss://").strip("/")
        subprocess.run(
            [
                ossutil,
                "ls",
                f"oss://{bkt}/",
                "-d",
                "--region",
                SZ_REGION,
                "--endpoint",
                SZ_INTERNAL_ENDPOINT,
            ],
            check=True,
        )
        return

    pairs: list[tuple[str, Path]] = []
    for key in args.targets or []:
        src_prefix, kind, rel_dst = DEFAULT_LAYOUT[key]
        base = oss_ckpt if kind == "ckpt" else oss_data
        pairs.append((src_prefix, base / rel_dst))

    for raw_map in args.map:
        if "=" not in raw_map:
            raise SystemExit(f"Invalid --map '{raw_map}', expected SRC_PREFIX=DST_DIR")
        src_prefix, dst_str = raw_map.split("=", 1)
        pairs.append((src_prefix, Path(dst_str)))

    if not pairs:
        raise SystemExit("Provide --targets, --map SRC_PREFIX=DST_DIR, or --list-bucket.")

    for src_prefix, dst_dir in pairs:
        sync_prefix(
            ossutil,
            args.bucket,
            src_prefix,
            dst_dir,
            stage_root=stage_root,
            jobs=args.jobs,
            parallel=args.parallel,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
