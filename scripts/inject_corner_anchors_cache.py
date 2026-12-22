#!/usr/bin/env python3
"""0-GPU CPU 2-Corner Anchor Injection for Existing Streaming ViT Caches (`#690` Part A).

Reuses exact pre-computed BF16 ViT embeddings already stored in every streaming cache's
keyframes & delta ticks (zero GPU ViT re-extraction!):
- Recovers exact `(h, w)` coordinates of every `<|video_pad|>` token from `position_ids`:
  `h = pos[2] - pos[1]`, `w = pos[3] - pos[1]`.
- Tracks `last_corner_embeds[(0, 0)]` and `last_corner_embeds[(H-1, W-4)]` across keyframes
  and sparse delta ticks.
- On every non-empty sparse delta tick (`0 < len(quads) < H * (W // 4)`) missing `(0, 0)` or
  `(H-1, W-4)`, inserts the missing corner quad(s) (`+4` or `+8` `<|video_pad|>` tokens) in
  strict row-major raster order (preserving exact mod-4 alignment since `+4/+8 == 0 (mod 4)`!).
- Strictly preserves `seq_len <= 16384` (skips corner injection on trailing ticks if
  `new_len + 4*missing > 16384` so `over16k = 0`).
- Shifts `s3_fork_token_indices` and `think_spans` (`start/end/content_start/content_end`)
  via exact `old_to_new` index map, keeping `s3_fork_loss_weight=0.20` pinned to the exact
  1st post-fork token, recomputes exact 4D `position_ids` & `ple_input_ids`, and asserts
  `sample.validate(strict_s3_weights=True)` + exact mod-4 `<|vision_start|>` alignment!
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

from skydive.cache.extractor import merge_rank_manifests
from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    resolve_bucket_cache_dir,
)
from skydive.perception.gate import DualKeyGateConfig
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_START_ID,
)

MAX_SEQ_LEN = 16384


def _corner_gate_hash(orig_gate_hash: str) -> str:
    g3_orig = DualKeyGateConfig(tau_sem_floor=0.0274, k_sigma=3.0, k_sigma_lossy=1.82).params_hash()
    if orig_gate_hash == g3_orig:
        return DualKeyGateConfig(
            tau_sem_floor=0.0274,
            k_sigma=3.0,
            k_sigma_lossy=1.82,
            force_corner_anchors=True,
        ).params_hash()
    return hashlib.sha256(f"{orig_gate_hash}:force_corner_anchors=true".encode("utf-8")).hexdigest()[:16]


def inject_corners_into_sample(
    rec: CachedSample,
    default_grid_hw: Tuple[int, int] = (22, 40),
    max_seq_len: int = MAX_SEQ_LEN,
) -> Tuple[CachedSample, Dict[str, int]]:
    """Inject missing `(0, 0)` and `(H-1, W-4)` 1x4 corner quads into all sparse delta ticks of `rec`."""
    ids = rec.input_ids.tolist()
    weights = rec.loss_weights.tolist()
    pos = rec.position_ids  # [4, L]
    vis_embeds = rec.visual_embeds  # [N_vis, D]
    seq_len = len(ids)

    # 1. Parse all visual spans (`VIDEO_TOKEN_ID` / `IMAGE_TOKEN_ID`) and recover coords + embeds.
    spans: Dict[int, Tuple[int, int, int, List[Tuple[int, int]]]] = {}
    vis_cursor = 0
    i = 0
    inferred_grid_hw: Optional[Tuple[int, int]] = None
    while i < seq_len:
        tok = ids[i]
        if tok == VIDEO_TOKEN_ID or tok == IMAGE_TOKEN_ID:
            st = i
            while i < seq_len and ids[i] == tok:
                i += 1
            en = i
            coords: List[Tuple[int, int]] = []
            for j in range(st, en):
                h = int(pos[2, j].item() - pos[1, j].item())
                w = int(pos[3, j].item() - pos[1, j].item())
                coords.append((h, w))
            spans[st] = (en, tok, vis_cursor, coords)
            vis_cursor += en - st
            if tok == VIDEO_TOKEN_ID and inferred_grid_hw is None:
                max_h = max(c[0] for c in coords)
                max_w = max(c[1] for c in coords)
                if len(coords) == (max_h + 1) * (max_w + 1) and (max_w + 1) % 4 == 0:
                    inferred_grid_hw = (max_h + 1, max_w + 1)
        else:
            i += 1

    if vis_cursor != int(vis_embeds.shape[0]):
        raise ValueError(
            f"Sample {rec.meta.sample_id}: visual token count {vis_cursor} != visual_embeds.shape[0] {vis_embeds.shape[0]}"
        )

    grid_h, grid_w = inferred_grid_hw or (int(default_grid_hw[0]), int(default_grid_hw[1]))
    if grid_w % 4 != 0:
        raise ValueError(f"Sample {rec.meta.sample_id}: grid_w={grid_w} not divisible by 4")
    full_num_quads = grid_h * (grid_w // 4)
    corner_tl = (0, 0)
    corner_br = (grid_h - 1, grid_w - 4)

    # 2. Walk sequence, injecting missing corner quads on non-empty sparse delta `<|video_pad|>` spans.
    new_ids: List[int] = []
    new_weights: List[float] = []
    new_vis_coords: List[Tuple[int, int]] = []
    new_quad_coords: List[Tuple[int, int]] = []
    new_vis_chunks: List[torch.Tensor] = []
    old_to_new: List[int] = [0] * (seq_len + 1)

    last_corner_embeds: Dict[Tuple[int, int], torch.Tensor] = {}
    stats = {
        "keyframes": 0,
        "sparse_ticks": 0,
        "sparse_ticks_injected": 0,
        "corners_added": 0,
        "skipped_budget": 0,
    }

    i = 0
    while i < seq_len:
        if i not in spans:
            old_to_new[i] = len(new_ids)
            new_ids.append(ids[i])
            new_weights.append(weights[i])
            i += 1
            continue

        en, tok, voff, coords = spans[i]
        span_len = en - i
        if tok == IMAGE_TOKEN_ID:
            for k in range(span_len):
                old_to_new[i + k] = len(new_ids)
                new_ids.append(ids[i + k])
                new_weights.append(weights[i + k])
            new_vis_coords.extend(coords)
            new_vis_chunks.append(vis_embeds[voff : voff + span_len])
            i = en
            continue

        # `<|video_pad|>` span: group into `1x4` horizontal quads `(h, w0)`
        if span_len % 4 != 0:
            raise ValueError(f"Sample {rec.meta.sample_id}: video_pad span len {span_len} not multiple of 4")
        quad_embeds: Dict[Tuple[int, int], torch.Tensor] = {}
        for q_idx in range(0, span_len, 4):
            h0, w0 = coords[q_idx]
            if w0 % 4 != 0:
                raise ValueError(f"Sample {rec.meta.sample_id}: non-mod4 quad col {(h0, w0)}")
            quad_embeds[(h0, w0)] = vis_embeds[voff + q_idx : voff + q_idx + 4]

        if corner_tl in quad_embeds:
            last_corner_embeds[corner_tl] = quad_embeds[corner_tl]
        if corner_br in quad_embeds:
            last_corner_embeds[corner_br] = quad_embeds[corner_br]

        is_keyframe = len(quad_embeds) >= full_num_quads
        if is_keyframe:
            stats["keyframes"] += 1
            final_quads = sorted(quad_embeds.keys())
        else:
            stats["sparse_ticks"] += 1
            missing = [c for c in (corner_tl, corner_br) if c not in quad_embeds and c in last_corner_embeds]
            remaining_after_span = seq_len - en
            projected_len = len(new_ids) + span_len + 4 * len(missing) + remaining_after_span
            if missing and projected_len <= max_seq_len:
                for c in missing:
                    quad_embeds[c] = last_corner_embeds[c]
                stats["sparse_ticks_injected"] += 1
                stats["corners_added"] += len(missing)
            elif missing:
                stats["skipped_budget"] += 1
            final_quads = sorted(quad_embeds.keys())

        span_new_start = len(new_ids)
        for k in range(span_len):
            old_to_new[i + k] = span_new_start + k

        for qh, qw0 in final_quads:
            new_quad_coords.append((qh, qw0))
            for off in range(4):
                new_ids.append(VIDEO_TOKEN_ID)
                new_weights.append(0.0)
                new_vis_coords.append((qh, qw0 + off))
            new_vis_chunks.append(quad_embeds[(qh, qw0)])

        i = en

    old_to_new[seq_len] = len(new_ids)

    # 3. Verify mod-4 alignment on every `<|vision_start|>` preceding `<|video_pad|>`
    for idx in range(len(new_ids) - 1):
        if new_ids[idx] == VISION_START_ID and new_ids[idx + 1] == VIDEO_TOKEN_ID:
            if idx % 4 != 3:
                raise AssertionError(
                    f"Sample {rec.meta.sample_id}: mod-4 alignment broken at <|vision_start|> idx={idx}"
                )

    # 4. Recompute exact 4D M-RoPE `position_ids` & `ple_input_ids`
    mrope_res = compute_sparse_mrope_positions(
        input_ids=new_ids,
        visual_coords=new_vis_coords if new_vis_coords else None,
        grid_hw=(grid_h, grid_w),
        mode="full_canvas",
    )

    # 5. Remap `s3_fork_token_indices` and `think_spans` accurately via `old_to_new`
    new_s3_indices = [old_to_new[idx] for idx in rec.meta.s3_fork_token_indices]
    new_think_spans: List[ThinkSpan] = []
    for sp in rec.meta.think_spans:
        new_think_spans.append(
            ThinkSpan(
                start=old_to_new[sp.start],
                end=old_to_new[sp.end],
                step_idx=sp.step_idx,
                is_s3_exempt=sp.is_s3_exempt,
                content_start=(old_to_new[sp.content_start] if sp.content_start is not None else None),
                content_end=(old_to_new[sp.content_end] if sp.content_end is not None else None),
            )
        )

    new_vis_embeds = (
        torch.cat(new_vis_chunks, dim=0).to(dtype=torch.bfloat16).contiguous()
        if new_vis_chunks
        else vis_embeds.new_empty((0, vis_embeds.shape[-1]), dtype=torch.bfloat16)
    )
    quad_t = (
        torch.tensor(new_quad_coords, dtype=torch.int32)
        if new_quad_coords
        else torch.empty((0, 2), dtype=torch.int32)
    )
    new_extra = dict(rec.meta.extra)
    new_extra["force_corner_anchors"] = True
    new_extra["corners_added"] = stats["corners_added"]
    if isinstance(new_extra.get("decision_targets"), list):
        remapped_dts: List[Dict[str, Any]] = []
        for dt in new_extra["decision_targets"]:
            if isinstance(dt, dict):
                dt_copy = dict(dt)
                old_p = dt_copy.get("prefix_end_idx")
                if isinstance(old_p, int) and 0 <= old_p <= seq_len:
                    dt_copy["prefix_end_idx"] = int(old_to_new[old_p])
                remapped_dts.append(dt_copy)
            else:
                remapped_dts.append(dt)
        new_extra["decision_targets"] = remapped_dts

    new_meta = CacheSampleMeta(
        sample_id=rec.meta.sample_id,
        bucket=rec.meta.bucket,
        scenario_type=rec.meta.scenario_type,
        is_s3_fork=rec.meta.is_s3_fork,
        think_spans=new_think_spans,
        script_id=rec.meta.script_id,
        variant_id=rec.meta.variant_id,
        trust_tier=rec.meta.trust_tier,
        visual_token_id=rec.meta.visual_token_id,
        s3_fork_token_indices=new_s3_indices,
        extra=new_extra,
    )
    new_sample = CachedSample(
        visual_embeds=new_vis_embeds,
        quad_coords=quad_t,
        input_ids=torch.tensor(new_ids, dtype=torch.int64),
        position_ids=mrope_res.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(new_weights, dtype=torch.float32),
        ple_input_ids=mrope_res.ple_input_ids.to(dtype=torch.int64),
        meta=new_meta,
    )
    if len(new_ids) > max(max_seq_len, seq_len):
        raise AssertionError(
            f"Sample {rec.meta.sample_id}: exceeded budget {len(new_ids)} > max({max_seq_len}, {seq_len})"
        )
    new_sample.validate(strict_s3_weights=True)
    return new_sample, stats


def convert_cache_dir(
    src_dir: Path,
    dst_root: Path,
    *,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Convert all samples (or rank shard) from `src_dir` into 2-corner-anchored cache under `dst_root`."""
    t0 = time.perf_counter()
    mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    ck = mf["cache_key"]
    new_gate_hash = _corner_gate_hash(str(ck["gate_params_hash"]))
    new_ck = CacheKeySpec(
        vit_model_id=str(ck["vit_model_id"]),
        grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
        bitrate_tier=str(ck["bitrate_tier"]),
        gate_params_hash=new_gate_hash,
    )
    bucket = str(mf["bucket"])
    shard_prefix = f"r{shard_rank:02d}_shard" if shard_world_size > 1 else "shard"

    writer = CacheShardWriter(
        cache_root=dst_root,
        bucket=bucket,
        cache_key=new_ck,
        shard_prefix=shard_prefix,
    )
    out_dir = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())

    tot = {
        "samples": 0,
        "keyframes": 0,
        "sparse_ticks": 0,
        "sparse_ticks_injected": 0,
        "corners_added": 0,
        "skipped_budget": 0,
    }
    grid_hw = (int(ck["grid_hw"][0]), int(ck["grid_hw"][1]))
    shards_list = list(mf.get("shards") or [])

    if max_samples is None and len(shards_list) >= shard_world_size:
        # Partition strictly by disjoint source shard files so every `.safetensors`
        # file is opened and read ONCE across all workers (eliminates Nx OSS FUSE read amplification).
        my_shards = [s for si, s in enumerate(shards_list) if (si % shard_world_size) == shard_rank]
        for s_info in my_shards:
            idx_path = src_dir / str(s_info["index_file"])
            sf_path = src_dir / str(s_info["shard_file"])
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
                    new_sample, st = inject_corners_into_sample(rec, default_grid_hw=grid_hw)
                    writer.add(new_sample)
                    tot["samples"] += 1
                    for k in ("keyframes", "sparse_ticks", "sparse_ticks_injected", "corners_added", "skipped_budget"):
                        tot[k] += st[k]
    else:
        reader = CacheShardReader(src_dir, allow_research_only=True)
        n_total = len(reader) if max_samples is None else min(len(reader), max_samples)
        for idx in range(shard_rank, n_total, shard_world_size):
            rec = reader[idx]
            new_sample, st = inject_corners_into_sample(rec, default_grid_hw=grid_hw)
            writer.add(new_sample)
            tot["samples"] += 1
            for k in ("keyframes", "sparse_ticks", "sparse_ticks_injected", "corners_added", "skipped_budget"):
                tot[k] += st[k]
        reader.close()

    manifest_out = writer.close()
    if shard_world_size > 1:
        rank_mf_path = out_dir / f"manifest_rank{shard_rank:02d}.json"
        rank_mf_path.write_text(json.dumps(manifest_out.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "rank": shard_rank,
        "world_size": shard_world_size,
        "total_samples": manifest_out.total_samples,
        "total_tokens": manifest_out.total_tokens,
        "total_valid_tokens": manifest_out.total_valid_tokens,
        "d_llm": manifest_out.d_llm,
        "shards": len(manifest_out.shards),
        "stats": tot,
        "elapsed_s": elapsed,
    }


def _worker_convert(args_tuple: Tuple[str, str, int, int, Optional[int]]) -> Dict[str, Any]:
    src_s, tmp_dst_s, rank, world, max_s = args_tuple
    return convert_cache_dir(
        Path(src_s),
        Path(tmp_dst_s),
        shard_rank=rank,
        shard_world_size=world,
        max_samples=max_s,
    )


def convert_cache_dir_parallel(
    src_dir: Path,
    dst_root: Path,
    *,
    workers: int = 4,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Race-free multi-process 0-GPU conversion: each worker writes to its own staging root, then merges cleanly."""
    if workers <= 1:
        return convert_cache_dir(src_dir, dst_root, shard_rank=0, shard_world_size=1, max_samples=max_samples)

    t0 = time.perf_counter()
    mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    n_shards = len(mf.get("shards") or [])
    if max_samples is None and n_shards > 0 and workers > n_shards:
        workers = n_shards
    if workers <= 1:
        return convert_cache_dir(src_dir, dst_root, shard_rank=0, shard_world_size=1, max_samples=max_samples)
    ck = mf["cache_key"]
    new_ck = CacheKeySpec(
        vit_model_id=str(ck["vit_model_id"]),
        grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
        bitrate_tier=str(ck["bitrate_tier"]),
        gate_params_hash=_corner_gate_hash(str(ck["gate_params_hash"])),
    )
    bucket = str(mf["bucket"])
    final_out = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())
    final_out.mkdir(parents=True, exist_ok=True)
    stage_base = dst_root / f"._stage_{bucket}_{new_ck.cache_key_hash()}"
    if stage_base.exists():
        shutil.rmtree(stage_base)

    tasks = [(str(src_dir), str(stage_base / f"r{r:02d}"), r, workers, max_samples) for r in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_convert, tasks))

    agg_stats = {
        "samples": 0,
        "keyframes": 0,
        "sparse_ticks": 0,
        "sparse_ticks_injected": 0,
        "corners_added": 0,
        "skipped_budget": 0,
    }
    for r_idx, r_res in enumerate(results):
        r_dir = Path(r_res["out_dir"])
        for f in r_dir.iterdir():
            if f.name == "manifest.json":
                continue
            shutil.move(str(f), str(final_out / f.name))
        for k in agg_stats:
            agg_stats[k] += int(r_res["stats"][k])

    merged = merge_rank_manifests(final_out, workers)
    # Clean up rank manifests & staging dirs
    for r_idx in range(workers):
        rmf = final_out / f"manifest_rank{r_idx:02d}.json"
        if rmf.exists():
            rmf.unlink()
    if stage_base.exists():
        shutil.rmtree(stage_base)

    return {
        "src_dir": str(src_dir),
        "out_dir": str(final_out),
        "workers": workers,
        "total_samples": merged.total_samples,
        "total_tokens": merged.total_tokens,
        "total_valid_tokens": merged.total_valid_tokens,
        "d_llm": merged.d_llm,
        "shards": len(merged.shards),
        "stats": agg_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="0-GPU CPU 2-Corner Anchor Injection (#690 Part A)")
    parser.add_argument("--src-dir", type=Path, required=True, help="Source cache dir containing manifest.json")
    parser.add_argument("--dst-root", type=Path, required=True, help="Destination cache_root dir")
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU worker processes (race-free)")
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--shard-world-size", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true", help="Merge rank manifests in out_dir")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    if args.merge_only:
        mf = json.loads((args.src_dir / "manifest.json").read_text(encoding="utf-8"))
        ck = mf["cache_key"]
        new_ck = CacheKeySpec(
            vit_model_id=str(ck["vit_model_id"]),
            grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
            bitrate_tier=str(ck["bitrate_tier"]),
            gate_params_hash=_corner_gate_hash(str(ck["gate_params_hash"])),
        )
        out_dir = resolve_bucket_cache_dir(args.dst_root, str(mf["bucket"]), new_ck.cache_key_hash())
        merged = merge_rank_manifests(out_dir, args.shard_world_size)
        print(
            json.dumps(
                {
                    "out_dir": str(out_dir),
                    "total_samples": merged.total_samples,
                    "total_tokens": merged.total_tokens,
                    "total_valid_tokens": merged.total_valid_tokens,
                    "d_llm": merged.d_llm,
                    "shards": len(merged.shards),
                },
                indent=2,
            )
        )
        return

    if args.workers > 1 and args.shard_world_size == 1:
        res = convert_cache_dir_parallel(
            args.src_dir,
            args.dst_root,
            workers=args.workers,
            max_samples=args.max_samples,
        )
    else:
        res = convert_cache_dir(
            args.src_dir,
            args.dst_root,
            shard_rank=args.shard_rank,
            shard_world_size=args.shard_world_size,
            max_samples=args.max_samples,
        )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
