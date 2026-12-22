#!/usr/bin/env python3
"""0-GPU CPU 1:1 Streaming-Protocol Re-Packer for Zoom & Full-Duplex Chat Caches (`#690` Part B).

Reuses exact pre-computed BF16 ViT embeddings already on disk in existing static caches
(`zoom_foveation_pack_v1`, `full_duplex_chat_pack_v1` Packs A+C+D, `b1_interactive_chat` Pack B),
converting all visual samples (Zoom Z1/Z2, Packs A/B/C) into exact 1:1 `StatefulSessionRunner`
streaming Skydive protocol via `build_streaming_zoom_or_chat_sample()` while keeping text-only
Pack D verbatim in static ChatML format!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from safetensors import safe_open
import torch
from transformers import AutoTokenizer

from skydive.cache.extractor import build_streaming_zoom_or_chat_sample, merge_rank_manifests
from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    resolve_bucket_cache_dir,
)
from skydive.protocol.effort import ModelFamily, ReasoningEffort, normalize_reasoning_effort
from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, bind_protocol_tokens


def _extract_image_grids_from_sample(rec: CachedSample) -> List[torch.Tensor]:
    """Slice exact `[H_k, W_k, D]` BF16 visual grids from an existing static cache record."""
    ids = rec.input_ids.tolist()
    pos = rec.position_ids
    vis = rec.visual_embeds
    grids: List[torch.Tensor] = []
    v_off = 0
    i = 0
    n = len(ids)
    while i < n:
        if ids[i] in (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID):
            tok = ids[i]
            st = i
            while i < n and ids[i] == tok:
                i += 1
            span_len = i - st
            hs = pos[2, st:i] - pos[1, st:i]
            ws = pos[3, st:i] - pos[1, st:i]
            hk = int(hs.max().item()) + 1
            wk = int(ws.max().item()) + 1
            if hk * wk != span_len:
                raise ValueError(
                    f"Sample {rec.meta.sample_id}: image span_len={span_len} != hk*wk={hk}*{wk}"
                )
            chunk = vis[v_off : v_off + span_len].reshape(hk, wk, -1).contiguous()
            grids.append(chunk)
            v_off += span_len
        else:
            i += 1
    if v_off != int(vis.shape[0]):
        raise ValueError(f"Sample {rec.meta.sample_id}: extracted {v_off} vis tok != {vis.shape[0]}")
    return grids


def _streaming_gate_hash(orig_gate_hash: str) -> str:
    return hashlib.sha256(f"{orig_gate_hash}:streaming_v2_corners2_nowait".encode("utf-8")).hexdigest()[:16]


def _load_jsonl_by_id(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("id") or r.get("sample_id") or "")
            if rid:
                by_id[rid] = r
    return by_id


def repack_cache_rank(
    src_cache_dir: Path,
    src_jsonl: Path,
    dst_root: Path,
    tokenizer_path: str,
    model_family: ModelFamily,
    *,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    pt = bind_protocol_tokens(tokenizer)
    rows_by_id = _load_jsonl_by_id(src_jsonl)

    mf = json.loads((src_cache_dir / "manifest.json").read_text(encoding="utf-8"))
    ck = mf["cache_key"]
    bucket = str(mf["bucket"])
    new_ck = CacheKeySpec(
        vit_model_id=str(ck["vit_model_id"]),
        grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
        bitrate_tier="streaming_v2",
        gate_params_hash=_streaming_gate_hash(str(ck["gate_params_hash"])),
    )
    shard_prefix = f"r{shard_rank:02d}_shard" if shard_world_size > 1 else "shard"
    writer = CacheShardWriter(
        cache_root=dst_root,
        bucket=bucket,
        cache_key=new_ck,
        shard_prefix=shard_prefix,
    )
    out_dir = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())

    n_stream = 0
    n_static_packd = 0
    n_skipped = 0

    def _process_record(rec: CachedSample) -> None:
        nonlocal n_stream, n_static_packd, n_skipped
        grids = _extract_image_grids_from_sample(rec)
        if not grids:
            # Pack D text-only general chat: preserve 100% verbatim in static ChatML format (#687/#690)!
            writer.add(rec)
            n_static_packd += 1
            return

        row = rows_by_id.get(rec.meta.sample_id)
        if row is None:
            n_skipped += 1
            return
        msgs = list(row.get("messages") or [])
        if not msgs:
            n_skipped += 1
            return

        raw_eff = row.get("reasoning_effort") or row.get("source_qwen4_effort")
        eff: Optional[ReasoningEffort] = None
        if model_family == "qwen4":
            if raw_eff is not None:
                eff = normalize_reasoning_effort(str(raw_eff))
            else:
                for m in msgs:
                    if str(m.get("role", "")).lower() == "system":
                        txt = str(m.get("content", "")).lower()
                        for cand in ("xhigh", "high", "low", "off"):
                            if f"set to {cand}" in txt:
                                eff = cand  # type: ignore[assignment]
                                break

        sub_scen = (
            str(row.get("sub_kind") or rec.meta.scenario_type)
            if bucket == "full_duplex_chat_pack_v1"
            else rec.meta.scenario_type
        )
        sample = build_streaming_zoom_or_chat_sample(
            sample_id=rec.meta.sample_id,
            bucket=bucket,
            scenario_type=sub_scen,
            messages=msgs,
            image_grids=grids,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            model_family=model_family,
            reasoning_effort=eff,
            force_corner_anchors=True,
            inject_initial_wait_prob=0.0,
            script_id=rec.meta.script_id,
            variant_id=rec.meta.variant_id,
            extra=dict(rec.meta.extra),
        )
        writer.add(sample)
        n_stream += 1

    shards_list = list(mf.get("shards") or [])
    if max_samples is None and len(shards_list) >= shard_world_size:
        # Partition strictly by disjoint source shard files so every `.safetensors`
        # file is opened and read ONCE across all workers (eliminates Nx OSS FUSE read amplification).
        my_shards = [s for si, s in enumerate(shards_list) if (si % shard_world_size) == shard_rank]
        for s_info in my_shards:
            idx_path = src_cache_dir / str(s_info["index_file"])
            sf_path = src_cache_dir / str(s_info["shard_file"])
            metas: List[CacheSampleMeta] = []
            with idx_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        metas.append(CacheSampleMeta.from_dict(json.loads(line)))
            with safe_open(str(sf_path), framework="pt", device="cpu") as handle:
                for meta in metas:
                    p = meta.tensor_prefix
                    rec = CachedSample(
                        visual_embeds=handle.get_tensor(f"{p}.visual_embeds"),
                        quad_coords=handle.get_tensor(f"{p}.quad_coords"),
                        input_ids=handle.get_tensor(f"{p}.input_ids"),
                        position_ids=handle.get_tensor(f"{p}.position_ids"),
                        loss_weights=handle.get_tensor(f"{p}.loss_weights"),
                        ple_input_ids=handle.get_tensor(f"{p}.ple_input_ids"),
                        meta=meta,
                    )
                    _process_record(rec)
    else:
        reader = CacheShardReader(src_cache_dir, allow_research_only=True)
        n_total = len(reader) if max_samples is None else min(len(reader), max_samples)
        for idx in range(shard_rank, n_total, shard_world_size):
            _process_record(reader[idx])
        reader.close()

    manifest_out = writer.close()
    if shard_world_size > 1:
        (out_dir / f"manifest_rank{shard_rank:02d}.json").write_text(
            json.dumps(manifest_out.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return {
        "src_cache_dir": str(src_cache_dir),
        "out_dir": str(out_dir),
        "rank": shard_rank,
        "total_samples": manifest_out.total_samples,
        "total_tokens": manifest_out.total_tokens,
        "total_valid_tokens": manifest_out.total_valid_tokens,
        "d_llm": manifest_out.d_llm,
        "shards": len(manifest_out.shards),
        "n_streaming": n_stream,
        "n_static_packd": n_static_packd,
        "n_skipped": n_skipped,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _worker_repack(args_t: Tuple[str, str, str, str, str, int, int, Optional[int]]) -> Dict[str, Any]:
    return repack_cache_rank(
        Path(args_t[0]),
        Path(args_t[1]),
        Path(args_t[2]),
        args_t[3],
        args_t[4],  # type: ignore[arg-type]
        shard_rank=args_t[5],
        shard_world_size=args_t[6],
        max_samples=args_t[7],
    )


def repack_parallel(
    src_cache_dir: Path,
    src_jsonl: Path,
    dst_root: Path,
    tokenizer_path: str,
    model_family: ModelFamily,
    *,
    workers: int = 4,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    if workers <= 1:
        return repack_cache_rank(
            src_cache_dir, src_jsonl, dst_root, tokenizer_path, model_family, max_samples=max_samples
        )
    t0 = time.perf_counter()
    mf = json.loads((src_cache_dir / "manifest.json").read_text(encoding="utf-8"))
    n_shards = len(mf.get("shards") or [])
    if max_samples is None and n_shards > 0 and workers > n_shards:
        workers = n_shards
    if workers <= 1:
        return repack_cache_rank(
            src_cache_dir, src_jsonl, dst_root, tokenizer_path, model_family, max_samples=max_samples
        )
    ck = mf["cache_key"]
    bucket = str(mf["bucket"])
    new_ck = CacheKeySpec(
        vit_model_id=str(ck["vit_model_id"]),
        grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
        bitrate_tier="streaming_v2",
        gate_params_hash=_streaming_gate_hash(str(ck["gate_params_hash"])),
    )
    final_out = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())
    final_out.mkdir(parents=True, exist_ok=True)
    stage_base = dst_root / f"._stage_stream_{bucket}_{new_ck.cache_key_hash()}"
    if stage_base.exists():
        shutil.rmtree(stage_base)

    tasks = [
        (str(src_cache_dir), str(src_jsonl), str(stage_base / f"r{r:02d}"), tokenizer_path, model_family, r, workers, max_samples)
        for r in range(workers)
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_repack, tasks))

    n_stream = sum(int(r["n_streaming"]) for r in results)
    n_packd = sum(int(r["n_static_packd"]) for r in results)
    n_skip = sum(int(r["n_skipped"]) for r in results)
    for r_res in results:
        r_dir = Path(r_res["out_dir"])
        for f in r_dir.iterdir():
            if f.name == "manifest.json":
                continue
            shutil.move(str(f), str(final_out / f.name))

    merged = merge_rank_manifests(final_out, workers)
    for r in range(workers):
        rmf = final_out / f"manifest_rank{r:02d}.json"
        if rmf.exists():
            rmf.unlink()
    if stage_base.exists():
        shutil.rmtree(stage_base)

    return {
        "src_cache_dir": str(src_cache_dir),
        "out_dir": str(final_out),
        "workers": workers,
        "total_samples": merged.total_samples,
        "total_tokens": merged.total_tokens,
        "total_valid_tokens": merged.total_valid_tokens,
        "d_llm": merged.d_llm,
        "shards": len(merged.shards),
        "n_streaming": n_stream,
        "n_static_packd": n_packd,
        "n_skipped": n_skip,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="0-GPU Streaming Zoom/Chat Re-Packer (#690 Part B)")
    parser.add_argument("--src-cache-dir", type=Path, required=True)
    parser.add_argument("--src-jsonl", type=Path, required=True)
    parser.add_argument("--dst-root", type=Path, required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--model-family", required=True, choices=["qwen3_5", "qwen4"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    res = repack_parallel(
        args.src_cache_dir,
        args.src_jsonl,
        args.dst_root,
        args.tokenizer_path,
        args.model_family,
        workers=args.workers,
        max_samples=args.max_samples,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
