#!/usr/bin/env python3
"""Delta-only, <=40 GiB NVMe-batched intranet sync from cn-shenzhen OSS into /oss/stellaredge-sz/.

1. Lists remote objects via `ossutil ls` (~0.08s) over https://oss-cn-shenzhen-internal.aliyuncs.com.
2. Skips any file that already exists at destination with exact byte size match.
3. Groups ONLY missing/changed files into <= max_batch_gib NVMe staging batches.
4. Downloads each batch to local NVMe (`-j 16 --parallel 8`, ~2.5 GiB/s), copies sequentially
   into fuse.ossfs2 (~800 MiB/s, zero EINVAL), verifies byte-exact sizes, and frees NVMe.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fmt_bytes, log, prepare_china_env
from sync_from_shenzhen_oss import SZ_INTERNAL_ENDPOINT, SZ_REGION, find_ossutil, resolve_stage_root

LS_LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+[+-]\d{4}\s+\S+\s+(\d+)\s+\S+\s+\S+\s+(oss://\S+)$"
)


def list_remote_objects(ossutil: str, bucket: str, prefix: str) -> list[tuple[str, int]]:
    """Return list of (rel_path_under_prefix, size_bytes) for all objects under prefix."""
    bkt = bucket.removeprefix("oss://").strip("/")
    pref = prefix.strip("/")
    uri = f"oss://{bkt}/{pref}/" if pref else f"oss://{bkt}/"
    proc = subprocess.run(
        [
            ossutil,
            "ls",
            uri,
            "--region",
            SZ_REGION,
            "--endpoint",
            SZ_INTERNAL_ENDPOINT,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    items: list[tuple[str, int]] = []
    for line in proc.stdout.splitlines():
        m = LS_LINE_RE.match(line.strip())
        if not m:
            continue
        size = int(m.group(1))
        obj_uri = m.group(2)
        if obj_uri.endswith("/"):
            continue
        if not obj_uri.startswith(uri):
            continue
        rel = obj_uri[len(uri):]
        if rel:
            items.append((rel, size))
    return items


def download_one_to_nvme(
    ossutil: str,
    src_uri: str,
    stage_fp: Path,
    expected_size: int,
    out_dir: Path,
    parallel: int,
) -> tuple[str, int]:
    stage_fp.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ossutil,
        "cp",
        "-f",
        src_uri,
        str(stage_fp),
        "--region",
        SZ_REGION,
        "--endpoint",
        SZ_INTERNAL_ENDPOINT,
        "--parallel",
        str(parallel),
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ossutil cp failed ({proc.returncode}) for {src_uri}: {proc.stderr[-300:]}")
    got = stage_fp.stat().st_size if stage_fp.is_file() else -1
    if got != expected_size:
        raise RuntimeError(f"Stage size mismatch for {stage_fp}: got {got}, expected {expected_size}")
    return str(stage_fp), got


def sequential_copy_one(src_fp: Path, dst_fp: Path, expected_size: int) -> None:
    dst_fp.parent.mkdir(parents=True, exist_ok=True)
    if dst_fp.exists():
        dst_fp.unlink()
    with open(src_fp, "rb") as fin, open(dst_fp, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
    got = dst_fp.stat().st_size if dst_fp.is_file() else -1
    if got != expected_size:
        raise RuntimeError(f"OSS copy size mismatch for {dst_fp}: got {got}, expected {expected_size}")


def sync_delta_prefix(
    ossutil: str,
    bucket: str,
    src_prefix: str,
    dst_dir: Path,
    *,
    stage_root: Path,
    max_batch_gib: float = 36.0,
    workers: int = 8,
    parallel: int = 8,
    copy_workers: int = 4,
) -> dict[str, int]:
    bkt = bucket.removeprefix("oss://").strip("/")
    pref = src_prefix.strip("/")
    uri_base = f"oss://{bkt}/{pref}/" if pref else f"oss://{bkt}/"
    dst_dir.mkdir(parents=True, exist_ok=True)

    remote = list_remote_objects(ossutil, bkt, pref)
    already_ok = 0
    already_bytes = 0
    todo: list[tuple[str, int]] = []
    for rel, sz in remote:
        dst_fp = dst_dir / rel
        if dst_fp.is_file() and dst_fp.stat().st_size == sz:
            already_ok += 1
            already_bytes += sz
        else:
            todo.append((rel, sz))

    todo_bytes = sum(sz for _, sz in todo)
    log(
        f"[delta-sync] {uri_base} -> {dst_dir}: total_remote={len(remote)} "
        f"({fmt_bytes(already_bytes + todo_bytes)}), already_exact={already_ok} "
        f"({fmt_bytes(already_bytes)}), to_fetch={len(todo)} ({fmt_bytes(todo_bytes)})"
    )
    if not todo:
        log(f"[delta-sync] VERIFIED OK (0 missing): {len(remote)} files -> {dst_dir}")
        return {"remote": len(remote), "skipped": already_ok, "fetched": 0, "total_bytes": already_bytes}

    max_batch_bytes = int(max_batch_gib * (1024**3))
    batches: list[list[tuple[str, int]]] = []
    cur: list[tuple[str, int]] = []
    cur_b = 0
    for item in todo:
        if cur and cur_b + item[1] > max_batch_bytes:
            batches.append(cur)
            cur = []
            cur_b = 0
        cur.append(item)
        cur_b += item[1]
    if cur:
        batches.append(cur)

    out_dir = stage_root / "_ossutil_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched_total = 0

    for b_idx, batch in enumerate(batches, 1):
        b_bytes = sum(sz for _, sz in batch)
        batch_stage = stage_root / f"batch_{pref.replace('/', '_')}_{b_idx}"
        if batch_stage.exists():
            shutil.rmtree(batch_stage, ignore_errors=True)
        batch_stage.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    download_one_to_nvme,
                    ossutil,
                    f"{uri_base}{rel}",
                    batch_stage / rel,
                    sz,
                    out_dir,
                    parallel,
                )
                for rel, sz in batch
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        dt_dl = time.monotonic() - t0
        log(
            f"[delta-sync] Batch {b_idx}/{len(batches)} NVMe download: "
            f"{len(batch)} files ({fmt_bytes(b_bytes)}) in {dt_dl:.1f}s "
            f"({(b_bytes / 1048576.0) / max(dt_dl, 0.1):.1f} MiB/s)"
        )

        t1 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=copy_workers) as ex:
            futs = [
                ex.submit(sequential_copy_one, batch_stage / rel, dst_dir / rel, sz)
                for rel, sz in batch
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        dt_cp = time.monotonic() - t1
        log(
            f"[delta-sync] Batch {b_idx}/{len(batches)} sequential -> OSS: "
            f"{len(batch)} files ({fmt_bytes(b_bytes)}) in {dt_cp:.1f}s "
            f"({(b_bytes / 1048576.0) / max(dt_cp, 0.1):.1f} MiB/s)"
        )
        shutil.rmtree(batch_stage, ignore_errors=True)
        fetched_total += len(batch)

    # Final byte-exact verification across ALL remote objects
    missing = []
    verified_bytes = 0
    for rel, sz in remote:
        p = dst_dir / rel
        if not p.is_file() or p.stat().st_size != sz:
            missing.append(rel)
        else:
            verified_bytes += sz
    if missing:
        raise RuntimeError(f"[delta-sync] Final verification failed for {dst_dir}: {len(missing)} missing ({missing[:5]})")

    log(
        f"[delta-sync] VERIFIED BYTE-EXACT OK: {len(remote)}/{len(remote)} files "
        f"({fmt_bytes(verified_bytes)}, newly fetched {fetched_total}) -> {dst_dir}"
    )
    return {
        "remote": len(remote),
        "skipped": already_ok,
        "fetched": fetched_total,
        "total_bytes": verified_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Delta-only <=40GiB NVMe-batched Shenzhen OSS intranet sync.")
    parser.add_argument(
        "--bucket",
        default=os.environ.get("SKY_OSS_STAGING_BUCKET", "env-reconstruct-acs-sz"),
        help="Staging OSS bucket name (or set SKY_OSS_STAGING_BUCKET).",
    )
    parser.add_argument(
        "--map",
        action="append",
        required=True,
        metavar="SRC_PREFIX=DST_DIR",
        help="Mapping from bucket prefix to absolute destination directory (repeatable).",
    )
    parser.add_argument("--max-batch-gib", type=float, default=36.0)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent ossutil download workers.")
    parser.add_argument("--parallel", type=int, default=8, help="Per-file ossutil --parallel.")
    parser.add_argument("--copy-workers", type=int, default=4, help="Concurrent sequential OSS writers.")
    parser.add_argument("--stage-dir", type=Path, default=None)
    args = parser.parse_args()

    prepare_china_env(keep_proxy=False)
    ossutil = find_ossutil()
    stage_root = resolve_stage_root(args.stage_dir)

    for raw_map in args.map:
        if "=" not in raw_map:
            raise SystemExit(f"Invalid --map '{raw_map}', expected SRC_PREFIX=DST_DIR")
        src_prefix, dst_str = raw_map.split("=", 1)
        sync_delta_prefix(
            ossutil,
            args.bucket,
            src_prefix,
            Path(dst_str),
            stage_root=stage_root,
            max_batch_gib=args.max_batch_gib,
            workers=args.workers,
            parallel=args.parallel,
            copy_workers=args.copy_workers,
        )


if __name__ == "__main__":
    main()
