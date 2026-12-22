#!/usr/bin/env python3
"""0-GPU CPU Label Repair for `bucket3_agentnet` ViT Caches (`P1-29` / `P1-30`).

Reuses existing pre-computed BF16 `visual_embeds` and `quad_coords` on disk (zero GPU
ViT re-extraction!) while replacing corrupted legacy `prepare_extra_215k.py` `<tool_call>`
labels using the canonical AST parser in `skydive.datasets.agentnet`:
  - Repairs `moveTo + dragTo` -> canonical `drag` with BOTH `coordinate` & `end_coordinate`
  - Repairs `moveTo + (scroll|hscroll)+` -> canonical `scroll` with cursor `coordinate` + `delta`/`dx`
  - Repairs `write + press('enter')` -> canonical `type` with `press_enter: true`
  - Drops unrepresentable multi-op sequences (`press('backspace') + write`, `press + write + press`,
    `write + press + write`, degenerate drags missing endpoints, etc.) cleanly instead of corrupting
    them into `type: "backspace"` or hybrid `{"action": "key", "text": ...}`.
  - Writes clean output to a NEW versioned cache key directory under `--dst-root` (never
    mutates source caches in-place), recomputes exact 4D M-RoPE `position_ids` & `ple_input_ids`,
    and enforces `CachedSample.validate(strict_s3_weights=True)` on 100% of written records.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
from transformers import AutoTokenizer

from skydive.cache.extractor import merge_rank_manifests
from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    resolve_bucket_cache_dir,
)
from skydive.datasets.agentnet import _parse_step_action, format_tool_call_response
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    bind_protocol_tokens,
)

_DEFAULT_DATA_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
_DEFAULT_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_P110_JSONL = (
    _DEFAULT_DATA_ROOT
    / "clean"
    / "bucket3_agentnet"
    / "tier_a_full270k"
    / "bucket3_agentnet_full270k_p110.jsonl"
)
DEFAULT_RAW_JSONLS: Tuple[Path, ...] = (
    _DEFAULT_DATA_ROOT / "raw" / "agentnet" / "agentnet_ubuntu_5k.jsonl",
    _DEFAULT_DATA_ROOT / "raw" / "agentnet" / "agentnet_win_mac_18k.jsonl",
)
DEFAULT_TOKENIZER_MAP: Dict[str, Path] = {
    "qwen4": _DEFAULT_CKPT_ROOT / "models" / "Qwen4-35B-A3B",
    "qwen3.5": _DEFAULT_CKPT_ROOT / "models" / "Qwen3.5-4B",
}

TOOL_CALL_START_ID = 248058
TOOL_CALL_END_ID = 248059
IM_END_ID = 248046


def _repair_gate_hash(orig_gate_hash: str, tag: str = "agentnet_labels_v2") -> str:
    return hashlib.sha256(f"{orig_gate_hash}:{tag}".encode("utf-8")).hexdigest()[:16]


def infer_tokenizer_path(vit_model_id: str, override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    low = str(vit_model_id).lower()
    if "qwen4" in low:
        return DEFAULT_TOKENIZER_MAP["qwen4"]
    return DEFAULT_TOKENIZER_MAP["qwen3.5"]


def load_raw_code_index(
    p110_jsonl: Path,
    raw_jsonls: Sequence[Path],
) -> Dict[str, Tuple[str, int, int]]:
    """Build exact `sample_id -> (raw_code, orig_width, orig_height)` map."""
    raw_by_key: Dict[Tuple[str, str], str] = {}
    for rp in raw_jsonls:
        with rp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tid = str(rec.get("task_id", ""))
                for step in rec.get("traj") or ():
                    img_name = Path(str(step.get("image") or "")).name
                    if not img_name:
                        continue
                    val = step.get("value") or {}
                    code = str(val.get("code") or val.get("action") or val.get("pyautogui") or "")
                    raw_by_key[(tid, img_name)] = code

    sample_map: Dict[str, Tuple[str, int, int]] = {}
    missing = 0
    with p110_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sid = str(r["id"])
            tid = str(r.get("task_id", ""))
            img_name = Path(str(r.get("image_path") or "")).name
            code = raw_by_key.get((tid, img_name))
            if code is None:
                missing += 1
                continue
            w = int(r.get("orig_width") or 1920)
            h = int(r.get("orig_height") or 1080)
            sample_map[sid] = (code, w, h)
    if missing > 0:
        raise RuntimeError(
            f"Raw code index mismatch: {missing} rows in {p110_jsonl} missing from {list(raw_jsonls)}"
        )
    return sample_map


def parse_canonical_tool_call(raw_code: str, width: int = 1920, height: int = 1080) -> Tuple[Optional[str], Dict[str, Any]]:
    """Parse raw pyautogui step code -> canonical `<tool_call>{...}</tool_call>` or `None` if unrepresentable."""
    ir = _parse_step_action({"code": raw_code, "width": width, "height": height})
    atype = str(ir.get("action_type", "other"))
    if atype == "other":
        reason = str((ir.get("params") or {}).get("unrepresentable_reason") or "other")
        sig = str((ir.get("params") or {}).get("call_signature") or "")
        return None, {"action_type": "other", "reason": reason, "call_signature": sig}
    tc_text = format_tool_call_response(ir, coord_format="0-1000", width=width, height=height)
    # Hard sanity check: valid JSON, non-empty action, no degenerate drag, no pyautogui leakage
    inner = tc_text[len("<tool_call>") : -len("</tool_call>")]
    obj = json.loads(inner)
    if obj.get("action") == "drag" and "end_coordinate" not in obj:
        raise ValueError(f"Degenerate drag escaped parser: {tc_text}")
    if "pyautogui" in tc_text.lower():
        raise ValueError(f"Raw pyautogui leaked into tool_call: {tc_text}")
    return tc_text, {"action_type": atype}


def _find_supervised_tool_call_span(ids: Sequence[int], lw: Sequence[float]) -> Tuple[int, int]:
    """Locate the `[tc_start, tc_end]` inclusive indices of `<tool_call>...</tool_call>` inside supervised span."""
    sup = [i for i, w in enumerate(lw) if w > 0.0]
    if not sup:
        raise ValueError("Sample has no supervised tokens")
    sup_start, sup_end = sup[0], sup[-1]
    tc_start = -1
    tc_end = -1
    for i in range(sup_start, sup_end + 1):
        if ids[i] == TOOL_CALL_START_ID and tc_start < 0:
            tc_start = i
        elif ids[i] == TOOL_CALL_END_ID:
            tc_end = i
    if tc_start < 0 or tc_end < tc_start:
        raise ValueError(
            f"Could not locate <tool_call>...</tool_call> in supervised span [{sup_start}, {sup_end}]"
        )
    return tc_start, tc_end


def _extract_visual_coords_and_grid(
    ids: Sequence[int],
    position_ids: torch.Tensor,
    extra: Mapping[str, Any],
) -> Tuple[List[Tuple[int, int]], Tuple[int, int]]:
    coords: List[Tuple[int, int]] = []
    for j, tok in enumerate(ids):
        if tok == IMAGE_TOKEN_ID or tok == VIDEO_TOKEN_ID:
            h = int(position_ids[2, j].item() - position_ids[1, j].item())
            w = int(position_ids[3, j].item() - position_ids[1, j].item())
            coords.append((h, w))
    ghw = extra.get("grid_hw")
    if isinstance(ghw, (list, tuple)) and len(ghw) == 2 and int(ghw[0]) > 0 and int(ghw[1]) > 0:
        grid_hw = (int(ghw[0]), int(ghw[1]))
    elif coords:
        grid_hw = (max(c[0] for c in coords) + 1, max(c[1] for c in coords) + 1)
    else:
        grid_hw = (22, 40)
    return coords, grid_hw


def repair_agentnet_sample(
    rec: CachedSample,
    raw_code: str,
    tokenizer: Any,
    *,
    width: int = 1920,
    height: int = 1080,
) -> Tuple[Optional[CachedSample], str, Dict[str, Any]]:
    """Repair or drop one `bucket3_agentnet` `CachedSample` reusing exact on-disk `visual_embeds`."""
    tc_text, detail = parse_canonical_tool_call(raw_code, width=width, height=height)
    if tc_text is None:
        return None, "dropped", detail

    ids = rec.input_ids.tolist()
    lw = rec.loss_weights.tolist()
    tc_start, tc_end = _find_supervised_tool_call_span(ids, lw)
    old_tc_text = tokenizer.decode(ids[tc_start : tc_end + 1], skip_special_tokens=False)

    if old_tc_text == tc_text:
        rec.validate(strict_s3_weights=True)
        return rec, "unchanged", detail

    # Ensure all visual tokens lie strictly before the replaced `<tool_call>` tail
    for j in range(tc_start, len(ids)):
        if ids[j] in (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID):
            raise ValueError(
                f"Sample {rec.meta.sample_id}: unexpected visual token at {j} >= tc_start {tc_start}"
            )

    new_tc_ids = tokenizer.encode(tc_text, add_special_tokens=False)
    if not new_tc_ids or new_tc_ids[0] != TOOL_CALL_START_ID or new_tc_ids[-1] != TOOL_CALL_END_ID:
        raise ValueError(
            f"Tokenizer did not encode canonical <tool_call> boundaries cleanly: {tc_text!r} -> {new_tc_ids}"
        )

    old_span_len = tc_end + 1 - tc_start
    delta = len(new_tc_ids) - old_span_len
    new_ids = ids[:tc_start] + list(new_tc_ids) + ids[tc_end + 1 :]
    new_lw = lw[:tc_start] + [1.0] * len(new_tc_ids) + lw[tc_end + 1 :]

    vis_coords, grid_hw = _extract_visual_coords_and_grid(ids, rec.position_ids, rec.meta.extra)
    mrope_res = compute_sparse_mrope_positions(
        input_ids=new_ids,
        visual_coords=vis_coords if vis_coords else None,
        grid_hw=grid_hw,
        mode="full_canvas",
    )

    new_think_spans: List[ThinkSpan] = []
    for sp in rec.meta.think_spans:
        def _shift(idx: int) -> int:
            return idx + delta if idx > tc_end else idx

        new_think_spans.append(
            ThinkSpan(
                start=_shift(sp.start),
                end=_shift(sp.end),
                step_idx=sp.step_idx,
                is_s3_exempt=sp.is_s3_exempt,
                content_start=(_shift(sp.content_start) if sp.content_start is not None else None),
                content_end=(_shift(sp.content_end) if sp.content_end is not None else None),
            )
        )

    new_extra = dict(rec.meta.extra)
    new_extra["agentnet_label_repaired"] = True
    new_extra["repaired_action_type"] = detail["action_type"]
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
        s3_fork_token_indices=list(rec.meta.s3_fork_token_indices),
        extra=new_extra,
    )
    new_sample = CachedSample(
        visual_embeds=rec.visual_embeds,
        quad_coords=rec.quad_coords,
        input_ids=torch.tensor(new_ids, dtype=torch.int64),
        position_ids=mrope_res.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(new_lw, dtype=torch.float32),
        ple_input_ids=mrope_res.ple_input_ids.to(dtype=torch.int64),
        meta=new_meta,
    )
    new_sample.validate(strict_s3_weights=True)
    detail["old_tc"] = old_tc_text
    detail["new_tc"] = tc_text
    return new_sample, "repaired", detail


def _load_local_tokenizer(tok_path: Path) -> Any:
    tok = AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=True, local_files_only=True)
    bind_protocol_tokens(tok)
    return tok


def _worker_process_shards(payload: Dict[str, Any]) -> Dict[str, Any]:
    src_dir = Path(payload["src_dir"])
    dst_root = Path(payload["dst_root"]) if payload["dst_root"] is not None else None
    tok_path = Path(payload["tokenizer_path"])
    shards_info: List[Dict[str, Any]] = payload["shards"]
    sample_map: Dict[str, Tuple[str, int, int]] = payload["sample_map"]
    rank = int(payload["rank"])
    world = int(payload["world"])
    dry_run = bool(payload["dry_run"])
    max_samples = payload["max_samples"]
    new_ck = CacheKeySpec.from_dict(payload["new_ck"])
    bucket = str(payload["bucket"])

    tok = _load_local_tokenizer(tok_path)
    writer: Optional[CacheShardWriter] = None
    out_dir: Optional[Path] = None
    if not dry_run:
        assert dst_root is not None
        shard_prefix = f"r{rank:02d}_shard" if world > 1 else "shard"
        writer = CacheShardWriter(
            cache_root=dst_root,
            bucket=bucket,
            cache_key=new_ck,
            shard_prefix=shard_prefix,
        )
        out_dir = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())

    counts = Counter()
    repaired_by_action = Counter()
    unchanged_by_action = Counter()
    dropped_by_reason = Counter()
    dropped_by_sig = Counter()
    missing_raw = 0
    seen = 0

    for s_info in shards_info:
        if max_samples is not None and seen >= max_samples:
            break
        idx_path = src_dir / str(s_info["index_file"])
        sf_path = src_dir / str(s_info["shard_file"])
        metas: List[CacheSampleMeta] = []
        with idx_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metas.append(CacheSampleMeta.from_dict(json.loads(line)))

        with safe_open(str(sf_path), framework="pt", device="cpu") as h:
            for meta in metas:
                if max_samples is not None and seen >= max_samples:
                    break
                seen += 1
                entry = sample_map.get(meta.sample_id)
                if entry is None:
                    missing_raw += 1
                    counts["missing_raw"] += 1
                    continue
                raw_code, width, height = entry
                p = meta.tensor_prefix

                if dry_run:
                    tc_text, detail = parse_canonical_tool_call(raw_code, width=width, height=height)
                    if tc_text is None:
                        counts["dropped"] += 1
                        dropped_by_reason[detail["reason"]] += 1
                        if detail.get("call_signature"):
                            dropped_by_sig[detail["call_signature"]] += 1
                        continue
                    ids = h.get_tensor(f"{p}.input_ids").tolist()
                    lw = h.get_tensor(f"{p}.loss_weights").tolist()
                    tc_start, tc_end = _find_supervised_tool_call_span(ids, lw)
                    old_tc_text = tok.decode(ids[tc_start : tc_end + 1], skip_special_tokens=False)
                    if old_tc_text == tc_text:
                        counts["unchanged"] += 1
                        unchanged_by_action[detail["action_type"]] += 1
                    else:
                        counts["repaired"] += 1
                        repaired_by_action[detail["action_type"]] += 1
                else:
                    assert writer is not None
                    rec = CachedSample(
                        visual_embeds=h.get_tensor(f"{p}.visual_embeds"),
                        quad_coords=h.get_tensor(f"{p}.quad_coords"),
                        input_ids=h.get_tensor(f"{p}.input_ids"),
                        position_ids=h.get_tensor(f"{p}.position_ids"),
                        loss_weights=h.get_tensor(f"{p}.loss_weights"),
                        ple_input_ids=h.get_tensor(f"{p}.ple_input_ids"),
                        meta=meta,
                    )
                    repaired, status, detail = repair_agentnet_sample(
                        rec, raw_code, tok, width=width, height=height
                    )
                    counts[status] += 1
                    if status == "dropped":
                        dropped_by_reason[detail["reason"]] += 1
                        if detail.get("call_signature"):
                            dropped_by_sig[detail["call_signature"]] += 1
                    elif status == "repaired":
                        repaired_by_action[detail["action_type"]] += 1
                        assert repaired is not None
                        writer.add(repaired)
                    else:
                        unchanged_by_action[detail["action_type"]] += 1
                        assert repaired is not None
                        writer.add(repaired)

    res: Dict[str, Any] = {
        "rank": rank,
        "seen": seen,
        "missing_raw": missing_raw,
        "counts": dict(counts),
        "repaired_by_action": dict(repaired_by_action),
        "unchanged_by_action": dict(unchanged_by_action),
        "dropped_by_reason": dict(dropped_by_reason),
        "dropped_by_sig": dict(dropped_by_sig.most_common(15)),
    }
    if not dry_run and writer is not None and out_dir is not None:
        manifest_out = writer.close()
        if world > 1:
            rank_mf_path = out_dir / f"manifest_rank{rank:02d}.json"
            rank_mf_path.write_text(
                json.dumps(manifest_out.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        res["out_dir"] = str(out_dir)
        res["total_samples"] = manifest_out.total_samples
        res["total_tokens"] = manifest_out.total_tokens
        res["total_valid_tokens"] = manifest_out.total_valid_tokens
        res["d_llm"] = manifest_out.d_llm
    return res


def repair_agentnet_cache_dir(
    src_dir: Path,
    dst_root: Optional[Path],
    *,
    p110_jsonl: Path = DEFAULT_P110_JSONL,
    raw_jsonls: Sequence[Path] = DEFAULT_RAW_JSONLS,
    tokenizer_path: Optional[Path] = None,
    workers: int = 8,
    dry_run: bool = False,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Repair an entire `bucket3_agentnet` ViT cache directory in parallel across disjoint shards."""
    t0 = time.perf_counter()
    mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    ck = mf["cache_key"]
    bucket = str(mf["bucket"])
    if bucket != "bucket3_agentnet":
        raise ValueError(f"Expected bucket='bucket3_agentnet', got {bucket!r}")
    new_ck = CacheKeySpec(
        vit_model_id=str(ck["vit_model_id"]),
        grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
        bitrate_tier=str(ck["bitrate_tier"]),
        gate_params_hash=_repair_gate_hash(str(ck["gate_params_hash"])),
    )
    tok_path = infer_tokenizer_path(str(ck["vit_model_id"]), tokenizer_path)
    sample_map = load_raw_code_index(p110_jsonl, raw_jsonls)
    shards_list = list(mf.get("shards") or [])
    if not shards_list:
        raise ValueError(f"No shards found in {src_dir / 'manifest.json'}")

    eff_workers = max(1, min(int(workers), len(shards_list)))
    if max_samples is not None:
        eff_workers = 1

    stage_base: Optional[Path] = None
    final_out: Optional[Path] = None
    if not dry_run:
        if dst_root is None:
            raise ValueError("--dst-root is required when not running with --dry-run")
        final_out = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())
        if final_out.resolve() == src_dir.resolve():
            raise ValueError("Refusing to overwrite source cache directory in-place!")
        final_out.mkdir(parents=True, exist_ok=True)
        if eff_workers > 1:
            stage_base = dst_root / f"._stage_repair_{bucket}_{new_ck.cache_key_hash()}"
            if stage_base.exists():
                shutil.rmtree(stage_base)

    # Partition shards cleanly and slice `sample_map` strictly to IDs present in each worker's shards
    worker_payloads: List[Dict[str, Any]] = []
    for r in range(eff_workers):
        my_shards = [s for si, s in enumerate(shards_list) if (si % eff_workers) == r]
        my_ids: set[str] = set()
        for s_info in my_shards:
            idx_path = src_dir / str(s_info["index_file"])
            with idx_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        my_ids.add(str(json.loads(line)["sample_id"]))
        sub_map = {sid: sample_map[sid] for sid in my_ids if sid in sample_map}
        w_dst = (
            None
            if dry_run
            else (stage_base / f"r{r:02d}" if stage_base is not None else dst_root)
        )
        worker_payloads.append(
            {
                "src_dir": str(src_dir),
                "dst_root": str(w_dst) if w_dst is not None else None,
                "tokenizer_path": str(tok_path),
                "shards": my_shards,
                "sample_map": sub_map,
                "rank": r,
                "world": eff_workers,
                "dry_run": dry_run,
                "max_samples": max_samples,
                "new_ck": new_ck.to_dict(),
                "bucket": bucket,
            }
        )

    if eff_workers == 1:
        results = [_worker_process_shards(worker_payloads[0])]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            results = list(ex.map(_worker_process_shards, worker_payloads))

    agg_counts = Counter()
    agg_repaired = Counter()
    agg_unchanged = Counter()
    agg_drop_reason = Counter()
    agg_drop_sig = Counter()
    total_seen = 0
    total_missing = 0
    for r_res in results:
        total_seen += int(r_res["seen"])
        total_missing += int(r_res["missing_raw"])
        agg_counts.update(r_res["counts"])
        agg_repaired.update(r_res["repaired_by_action"])
        agg_unchanged.update(r_res["unchanged_by_action"])
        agg_drop_reason.update(r_res["dropped_by_reason"])
        agg_drop_sig.update(r_res["dropped_by_sig"])

    out_summary: Dict[str, Any] = {
        "src_dir": str(src_dir),
        "dry_run": dry_run,
        "workers": eff_workers,
        "tokenizer_path": str(tok_path),
        "seen": total_seen,
        "missing_raw": total_missing,
        "counts": dict(agg_counts),
        "repaired_by_action": dict(agg_repaired),
        "unchanged_by_action": dict(agg_unchanged),
        "dropped_by_reason": dict(agg_drop_reason),
        "top_dropped_signatures": dict(agg_drop_sig.most_common(15)),
    }

    if not dry_run and final_out is not None:
        if eff_workers > 1 and stage_base is not None:
            for r_res in results:
                r_dir = Path(r_res["out_dir"])
                for f in r_dir.iterdir():
                    if f.name == "manifest.json":
                        continue
                    shutil.move(str(f), str(final_out / f.name))
            merged = merge_rank_manifests(final_out, eff_workers)
            for r in range(eff_workers):
                rmf = final_out / f"manifest_rank{r:02d}.json"
                if rmf.exists():
                    rmf.unlink()
            if stage_base.exists():
                shutil.rmtree(stage_base)
            out_summary.update(
                {
                    "out_dir": str(final_out),
                    "total_samples": merged.total_samples,
                    "total_tokens": merged.total_tokens,
                    "total_valid_tokens": merged.total_valid_tokens,
                    "d_llm": merged.d_llm,
                    "shards": len(merged.shards),
                }
            )
        else:
            r0 = results[0]
            out_summary.update(
                {
                    "out_dir": str(final_out),
                    "total_samples": r0["total_samples"],
                    "total_tokens": r0["total_tokens"],
                    "total_valid_tokens": r0["total_valid_tokens"],
                    "d_llm": r0["d_llm"],
                }
            )

    out_summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="0-GPU CPU label repair for bucket3_agentnet ViT caches (P1-29 / P1-30)."
    )
    parser.add_argument("--src-dir", type=Path, required=True, help="Source bucket3_agentnet cache dir")
    parser.add_argument("--dst-root", type=Path, default=None, help="Destination cache_root (required unless --dry-run)")
    parser.add_argument("--p110-jsonl", type=Path, default=DEFAULT_P110_JSONL)
    parser.add_argument("--raw-jsonls", type=Path, nargs="+", default=list(DEFAULT_RAW_JSONLS))
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    summary = repair_agentnet_cache_dir(
        args.src_dir,
        args.dst_root,
        p110_jsonl=args.p110_jsonl,
        raw_jsonls=args.raw_jsonls,
        tokenizer_path=args.tokenizer_path,
        workers=args.workers,
        dry_run=args.dry_run,
        max_samples=args.max_samples,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
