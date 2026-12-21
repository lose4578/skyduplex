#!/usr/bin/env python3
"""Download lightweight eval dedup lists (OVO-Bench, StreamingBench, OSWorld) and
OneStreamer-Core-SourceVideo .manifest.json files into local/shared storage.

Strictly read-only w.r.t. secrets: reads HF_TOKEN from .env.local, never logs it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dir_stats, fmt_bytes, log, prepare_china_env


def download_url(
    url: str,
    dest: Path,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 45,
    retries: int = 4,
) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": "skydive-downloader/1.0"}
    if headers:
        req_headers.update(headers)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dest)
            return dest.stat().st_size
        except Exception as exc:
            last_err = exc
            log(f"  [retry {attempt}/{retries}] failed {url}: {exc}")
    raise RuntimeError(f"Failed downloading {url} after {retries} retries: {last_err}")


def fetch_ovo_bench(dedup_root: Path) -> None:
    out_dir = dedup_root / "ovo_bench"
    out_file = out_dir / "ovo_bench_new.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not out_file.is_file() or out_file.stat().st_size == 0:
        tmp_repo = Path("/tmp/_skydive_ovo_sparse")
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo)
        log("[OVO-Bench] Sparse cloning JoeLeelyf/OVO-Bench (data/ovo_bench_new.json)...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/JoeLeelyf/OVO-Bench.git",
                str(tmp_repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "sparse-checkout", "set", "data"],
            check=True,
        )
        shutil.copy2(tmp_repo / "data" / "ovo_bench_new.json", out_file)
        shutil.rmtree(tmp_repo, ignore_errors=True)
    data = json.loads(out_file.read_text(encoding="utf-8"))
    unique_videos = len({row.get("video") for row in data if isinstance(row, dict) and row.get("video")})
    log(f"[OVO-Bench] OK: {fmt_bytes(out_file.stat().st_size)}, {len(data)} QA entries, {unique_videos} unique video paths")


def fetch_streaming_bench(dedup_root: Path) -> None:
    out_dir = dedup_root / "streaming_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    csv_names = [
        "Contextual_Understanding.csv",
        "Omni_Source_Understanding.csv",
        "Proactive_Output.csv",
        "Proactive_Output_50.csv",
        "Real_Time_Visual_Understanding.csv",
        "Sequential_Question_Answering.csv",
    ]
    total = 0
    for name in csv_names:
        url = f"{hf_endpoint}/datasets/mjuicem/StreamingBench/resolve/main/StreamingBench/{name}"
        dest = out_dir / name
        sz = download_url(url, dest, headers=headers)
        total += sz
    # Also fetch GitHub README for provenance/source documentation
    gh_readme = "https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/main/README.md"
    try:
        total += download_url(gh_readme, out_dir / "README.md")
    except Exception as exc:
        log(f"[StreamingBench] WARN: could not fetch GH README ({exc})")
    log(f"[StreamingBench] OK: {len(csv_names)} CSVs, total {fmt_bytes(total)} -> {out_dir}")


def fetch_osworld(dedup_root: Path) -> None:
    out_dir = dedup_root / "osworld"
    eval_dir = out_dir / "evaluation_examples"
    test_all = eval_dir / "test_all.json"
    if not test_all.is_file():
        tmp_repo = Path("/tmp/_skydive_osworld_sparse")
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo)
        log("[OSWorld] Sparse cloning xlang-ai/OSWorld (evaluation_examples/) from GitHub...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/xlang-ai/OSWorld.git",
                str(tmp_repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "sparse-checkout", "set", "evaluation_examples"],
            check=True,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        if eval_dir.exists():
            shutil.rmtree(eval_dir)
        shutil.copytree(tmp_repo / "evaluation_examples", eval_dir)
        shutil.rmtree(tmp_repo, ignore_errors=True)
    data = json.loads(test_all.read_text(encoding="utf-8"))
    n_tasks = sum(len(v) for v in data.values())
    n_files, n_bytes = dir_stats(eval_dir)
    log(f"[OSWorld] OK: {n_tasks} tasks in test_all.json, {n_files} files ({fmt_bytes(n_bytes)}) -> {eval_dir}")


def fetch_onestreamer_manifests(raw_root: Path, max_workers: int = 8) -> None:
    from huggingface_hub import snapshot_download

    out_dir = raw_root / "onestreamer_manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    log(
        f"[OneStreamer manifests] Pulling *.manifest.json + README.md from "
        f"yyd7/OneStreamer-Core-SourceVideo via {hf_endpoint} -> {out_dir}"
    )
    snapshot_download(
        repo_id="yyd7/OneStreamer-Core-SourceVideo",
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=["**/*.manifest.json", "*.manifest.json", "README.md"],
        token=hf_token,
        max_workers=max_workers,
    )
    manifests = list(out_dir.rglob("*.manifest.json"))
    n_files, n_bytes = dir_stats(out_dir)
    log(
        f"[OneStreamer manifests] OK: {len(manifests)} manifest JSONs "
        f"({n_files} files total, {fmt_bytes(n_bytes)}) -> {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download dedup lists and OneStreamer manifests.")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=["ovo", "streamingbench", "osworld", "manifests"],
        help="Optional subset of targets to fetch.",
    )
    parser.add_argument("--keep-proxy", action="store_true", help="Keep HTTP(S)_PROXY env vars.")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    _oss_ckpt, oss_data = prepare_china_env(keep_proxy=args.keep_proxy)
    dedup_root = oss_data / "dedup"
    raw_root = oss_data / "raw"
    targets = set(args.only) if args.only else {"ovo", "streamingbench", "osworld", "manifests"}

    if "ovo" in targets:
        fetch_ovo_bench(dedup_root)
    if "streamingbench" in targets:
        fetch_streaming_bench(dedup_root)
    if "osworld" in targets:
        fetch_osworld(dedup_root)
    if "manifests" in targets:
        fetch_onestreamer_manifests(raw_root, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
