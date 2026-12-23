#!/usr/bin/env python3
"""Stage a SkyDuplex training manifest's shard caches onto node-local NVMe scratch.

Eliminates remote object-storage FUSE / network read stalls during multi-GPU SFT by
copying each manifest entry's shard directory into node-local scratch in parallel,
preserving physical ``clean/`` vs ``research_only/`` isolation, reusing already-staged
entries across jobs via atomic ``.ready.json`` sentinels + ``fcntl.flock`` locks, and
emitting a rewritten node-local training manifest validated by ``load_training_manifest()``.

Example (inside a SLURM per-node prologue before ``torchrun``):
    python scripts/stage_manifest_to_local_scratch.py \\
        --manifest "$SKY_OSS_DATA/vit_cache_qwen4_corners/qwen4_35b_wave3_polish_manifest.json" \\
        --local-root "${SKY_LOCAL_SCRATCH:-/local_scratch/skydive_cache}" \\
        --out-manifest "${LOCAL_BASE}/local_manifest.json" \\
        --workers 16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skydive.cache.schema import load_training_manifest

READY_FILENAME = ".ready.json"
DEFAULT_LOCAL_ROOT = os.environ.get("SKY_LOCAL_SCRATCH") or "/local_scratch/skydive_cache"


def _list_cache_files(src_dir: Path) -> List[Tuple[str, int]]:
    """Return sorted ``(relative_posix_path, byte_size)`` for regular files inside a cache dir."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source cache directory not found: {src_dir}")
    files: List[Tuple[str, int]] = []
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        if name == READY_FILENAME or name.endswith(".lock") or ".tmp." in name:
            continue
        rel = p.relative_to(src_dir).as_posix()
        files.append((rel, int(p.stat().st_size)))
    if not any(rel == "manifest.json" for rel, _ in files):
        raise FileNotFoundError(f"Source cache directory missing manifest.json: {src_dir}")
    return files


def _content_fingerprint(files: Sequence[Tuple[str, int]]) -> str:
    h = hashlib.sha256()
    for rel, sz in files:
        h.update(f"{rel}\0{sz}\n".encode("utf-8"))
    return h.hexdigest()


def _staged_entry_dir(
    local_root: Path,
    src_dir: Path,
    *,
    trust_tier: str,
    bucket: str,
    cache_key_hash: str,
) -> Path:
    """Compute collision-free local dir preserving ``<trust_tier>/<bucket>/<cache_key_hash>`` isolation."""
    src_tag = hashlib.sha1(str(src_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    return local_root / "shards" / src_tag / trust_tier / bucket / cache_key_hash


def _is_entry_ready(dst_dir: Path, expected_fp: str, files: Sequence[Tuple[str, int]]) -> bool:
    ready_path = dst_dir / READY_FILENAME
    if not ready_path.is_file():
        return False
    try:
        meta = json.loads(ready_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("content_sha256") != expected_fp:
        return False
    if int(meta.get("num_files", -1)) != len(files):
        return False
    # Fast stat check to verify no file was externally deleted or truncated.
    for rel, sz in files:
        fp = dst_dir / rel
        try:
            if not fp.is_file() or int(fp.stat().st_size) != sz:
                return False
        except OSError:
            return False
    return True


def _copy_file_atomic(src: Path, dst: Path, expected_size: int) -> int:
    """Copy one file into a sibling temp path and atomically replace ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        try:
            if int(dst.stat().st_size) == expected_size:
                return 0
        except OSError:
            pass
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{os.urandom(4).hex()}"
    try:
        shutil.copyfile(src, tmp)
        actual_size = int(tmp.stat().st_size)
        if actual_size != expected_size:
            raise OSError(
                f"Short copy for {src} -> {dst}: copied {actual_size} B != expected {expected_size} B"
            )
        os.replace(tmp, dst)
        return actual_size
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _stage_one_entry(
    src_dir: Path,
    dst_dir: Path,
    files: Sequence[Tuple[str, int]],
    expected_fp: str,
    *,
    workers: int,
) -> Tuple[bool, int]:
    """Stage one cache directory under an exclusive node-local flock.

    Returns ``(reused, bytes_copied)``.
    """
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst_dir.parent / f".{dst_dir.name}.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if _is_entry_ready(dst_dir, expected_fp, files):
                return True, 0

            dst_dir.mkdir(parents=True, exist_ok=True)
            ready_path = dst_dir / READY_FILENAME
            if ready_path.exists():
                try:
                    ready_path.unlink()
                except OSError:
                    pass

            n_threads = max(1, min(int(workers), len(files)))
            if n_threads > 1:
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    copied_list = list(
                        pool.map(
                            lambda item: _copy_file_atomic(
                                src_dir / item[0], dst_dir / item[0], item[1]
                            ),
                            files,
                        )
                    )
                bytes_copied = sum(copied_list)
            else:
                bytes_copied = sum(
                    _copy_file_atomic(src_dir / rel, dst_dir / rel, sz) for rel, sz in files
                )

            ready_payload = {
                "source_dir": str(src_dir.resolve()),
                "content_sha256": expected_fp,
                "num_files": len(files),
                "total_bytes": sum(sz for _, sz in files),
                "staged_at_epoch": time.time(),
            }
            tmp_ready = dst_dir / f"{READY_FILENAME}.tmp.{os.getpid()}"
            tmp_ready.write_text(json.dumps(ready_payload, indent=2), encoding="utf-8")
            os.replace(tmp_ready, ready_path)
            return False, bytes_copied
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def stage_manifest_to_local_scratch(
    manifest_path: str | Path,
    local_root: str | Path = DEFAULT_LOCAL_ROOT,
    *,
    out_manifest: str | Path | None = None,
    workers: int = 16,
    min_free_gb: float = 50.0,
    allow_partial: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Stage shard directories from ``manifest_path`` onto node-local scratch and rewrite manifest.

    Checks available local disk space before copying uncached bytes, reuses entries whose
    ``.ready.json`` matches the source file fingerprint, and validates the emitted manifest via
    ``load_training_manifest()``.
    """
    t0 = time.perf_counter()
    src_manifest_path = Path(manifest_path).resolve()
    local_root_path = Path(local_root)
    local_root_path.mkdir(parents=True, exist_ok=True)

    manifest = load_training_manifest(src_manifest_path)
    entries = list(manifest.get("entries", []))
    if not entries:
        raise ValueError(f"Training manifest has 0 entries: {src_manifest_path}")

    # Inspect unique source cache directories once (handles duplicate manifest references cleanly)
    unique_plans: Dict[str, Dict[str, Any]] = {}
    for idx, entry in enumerate(entries):
        src_dir = Path(entry["cache_dir"])
        src_key = str(src_dir.resolve())
        if src_key not in unique_plans:
            files = _list_cache_files(src_dir)
            fp = _content_fingerprint(files)
            total_bytes = sum(sz for _, sz in files)
            dst_dir = _staged_entry_dir(
                local_root_path,
                src_dir,
                trust_tier=str(entry["trust_tier"]),
                bucket=str(entry["bucket"]),
                cache_key_hash=str(entry["cache_key_hash"]),
            )
            already_ready = _is_entry_ready(dst_dir, fp, files)
            priority = float(entry.get("loss_weight_scale", 1.0)) * float(
                entry.get("target_weight", 1.0)
            )
            unique_plans[src_key] = {
                "src_dir": src_dir,
                "dst_dir": dst_dir,
                "files": files,
                "fp": fp,
                "total_bytes": total_bytes,
                "already_ready": already_ready,
                "priority": priority,
                "first_idx": idx,
                "bucket": str(entry["bucket"]),
            }
        else:
            unique_plans[src_key]["priority"] = max(
                unique_plans[src_key]["priority"],
                float(entry.get("loss_weight_scale", 1.0)) * float(entry.get("target_weight", 1.0)),
            )

    free_bytes = int(shutil.disk_usage(local_root_path).free)
    reserve_bytes = int(max(0.0, float(min_free_gb)) * (1024**3))
    available_budget = max(0, free_bytes - reserve_bytes)

    uncached_plans = [p for p in unique_plans.values() if not p["already_ready"]]
    needed_bytes = sum(int(p["total_bytes"]) for p in uncached_plans)

    selected_to_stage: set[str] = {
        str(p["src_dir"].resolve()) for p in unique_plans.values() if p["already_ready"]
    }
    skipped_keys: List[str] = []

    if needed_bytes <= available_budget:
        for p in uncached_plans:
            selected_to_stage.add(str(p["src_dir"].resolve()))
    elif allow_partial:
        # Prioritize highest effective gradient weight, breaking ties by smaller byte size.
        ordered = sorted(
            uncached_plans,
            key=lambda p: (-float(p["priority"]), int(p["total_bytes"]), int(p["first_idx"])),
        )
        rem = available_budget
        for p in ordered:
            sz = int(p["total_bytes"])
            skey = str(p["src_dir"].resolve())
            if sz <= rem:
                selected_to_stage.add(skey)
                rem -= sz
            else:
                skipped_keys.append(skey)
    else:
        raise OSError(
            f"Insufficient free space on {local_root_path}: need {needed_bytes / (1024**3):.2f} GiB "
            f"+ {min_free_gb:.1f} GiB reserve, but only {free_bytes / (1024**3):.2f} GiB free. "
            f"Pass --allow-partial or lower --min-free-gb."
        )

    manifest_hash = hashlib.sha1(
        json.dumps(
            [(k, unique_plans[k]["fp"], k in selected_to_stage) for k in sorted(unique_plans)],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    if out_manifest is None:
        out_manifest_path = (
            local_root_path / "manifests" / f"{src_manifest_path.stem}_{manifest_hash}.json"
        )
    else:
        out_manifest_path = Path(out_manifest)

    reused_dirs = 0
    staged_dirs = 0
    bytes_copied = 0
    if not dry_run:
        for skey in sorted(selected_to_stage):
            plan = unique_plans[skey]
            reused, copied = _stage_one_entry(
                plan["src_dir"],
                plan["dst_dir"],
                plan["files"],
                plan["fp"],
                workers=workers,
            )
            if reused:
                reused_dirs += 1
            else:
                staged_dirs += 1
                bytes_copied += copied

        rewritten = dict(manifest)
        new_entries: List[Dict[str, Any]] = []
        for entry in entries:
            e_copy = dict(entry)
            skey = str(Path(entry["cache_dir"]).resolve())
            if skey in selected_to_stage:
                e_copy["cache_dir"] = str(unique_plans[skey]["dst_dir"])
            new_entries.append(e_copy)
        rewritten["entries"] = new_entries
        meta = dict(rewritten.get("metadata") or {})
        meta["staged_from_manifest"] = str(src_manifest_path)
        meta["staged_local_root"] = str(local_root_path)
        meta["staged_entries"] = len(selected_to_stage)
        meta["total_unique_entries"] = len(unique_plans)
        rewritten["metadata"] = meta

        out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_manifest_path.parent / f".{out_manifest_path.name}.tmp.{os.getpid()}"
        tmp_out.write_text(json.dumps(rewritten, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_out, out_manifest_path)
        # Validate rewritten manifest with canonical physical-isolation loader
        load_training_manifest(out_manifest_path)
    else:
        reused_dirs = sum(1 for p in unique_plans.values() if p["already_ready"])
        staged_dirs = len(selected_to_stage) - reused_dirs

    elapsed_s = max(1e-6, time.perf_counter() - t0)
    return {
        "source_manifest": str(src_manifest_path),
        "out_manifest": str(out_manifest_path),
        "local_root": str(local_root_path),
        "unique_dirs": len(unique_plans),
        "staged_dirs": staged_dirs,
        "reused_dirs": reused_dirs,
        "skipped_dirs": len(skipped_keys),
        "total_manifest_gib": round(
            sum(int(p["total_bytes"]) for p in unique_plans.values()) / (1024**3), 3
        ),
        "copied_gib": round(bytes_copied / (1024**3), 3),
        "free_before_gib": round(free_bytes / (1024**3), 2),
        "elapsed_s": round(elapsed_s, 2),
        "throughput_mb_s": round((bytes_copied / (1024**2)) / elapsed_s, 1),
        "dry_run": bool(dry_run),
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage a SkyDuplex training manifest onto node-local NVMe scratch."
    )
    ap.add_argument("--manifest", required=True, help="Path to source training manifest JSON.")
    ap.add_argument(
        "--local-root",
        default=DEFAULT_LOCAL_ROOT,
        help="Node-local NVMe cache root (default: $SKY_LOCAL_SCRATCH or /local_scratch/skydive_cache).",
    )
    ap.add_argument(
        "--out-manifest",
        default=None,
        help="Output path for rewritten node-local manifest JSON.",
    )
    ap.add_argument("--workers", type=int, default=16, help="Parallel copy worker threads.")
    ap.add_argument(
        "--min-free-gb",
        type=float,
        default=50.0,
        help="Minimum local scratch headroom (GiB) kept free after staging.",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="If local space is tight, stage highest-priority entries and leave others on source.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute exact staging plan and disk checks without copying files.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = stage_manifest_to_local_scratch(
        args.manifest,
        args.local_root,
        out_manifest=args.out_manifest,
        workers=args.workers,
        min_free_gb=args.min_free_gb,
        allow_partial=args.allow_partial,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
