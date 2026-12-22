#!/usr/bin/env python3
"""Fast 0-GPU Selective Corner-Cache Cleanup for Wave-1 Training (`#73`–`#77`).

Reuses pre-computed BF16 `visual_embeds` on disk (zero GPU ViT re-extraction!) and applies
clean, composable repairs across parallel disjoint shards, writing clean versioned output
under `--dst-root` (never mutates source caches in-place):

  - `F-P1-8` (`--mask-z2-turn0`): Masks random Turn-0 `zoom(x1,y1,x2,y2)` on `z2_dense_ocr`
    samples in `zoom_foveation_pack_v1` (`lw=0.0` before 2nd visual span), keeping 100% of
    post-crop OCR supervision.
  - `G-02A` (`--fix-q4-off-think`): Rewrites Qwen4 `effort="off"` samples carrying non-empty
    `<think>` to native `effort="low"` (`Reasoning effort is set to low.` + `extra["reasoning_effort"]="low"`).
  - `F-P1-6` (`--fix-old-sys-prompt`): Rewrites legacy `"You are a real-time full-duplex GUI/desktop agent."`
    system prompt to canonical `DEFAULT_GUI_SYSTEM_PROMPT` (`"You are Skydive, ..."`), preserving
    exact mod-4 `<|vision_start|>` alignment (`v0 % 4 == 3`).
  - `F-P0-4` (`--clean-dummy-ledger`): Strips leaked `[Action Receipt Ledger]` and `(no prior actions)`
    lines inside `[ACTION_LEDGER]...[/ACTION_LEDGER]` -> canonical `(none)`, preserving exact mod-4 alignment.
  - `F-P0-2/3` (`--clean-b1-defects`): Masks `lw=0.0` on occluded rejected first clicks
    (immediately preceding `[ack #...: rejected: target_changed]`), masks (or drops via
    `--drop-legacy-s3-hardcode`) legacy S3 hardcoded `click(500,550)`, and masks S1/S3 blind
    retries with 0 intervening `<|video_pad|>` tokens.
  - `C-P1-13` (`--clean-protocol-in-think`): Re-encodes any literal protocol/vision special
    token ID inside `<think>...</think>` as plain non-special sub-tokens while preserving
    downstream mod-4 `<|vision_start|><|video_pad|>` alignment.
  - `<=16K` (`--trim-max-seq-len 16384`): Trims oversized sequences cleanly at the last safe
    block boundary `<= max_seq_len` (never splitting visual spans, `<think>`, `<|act|>`, `<|say|>`,
    or `<note>`), slicing `visual_embeds` & `quad_coords` consistently.
  - `P1-25` (`--remap-decision-targets`): Aligns `extra["decision_targets"][i]["prefix_end_idx"]`
    to the exact surviving supervised decision start (`<think>`/`<|act|>`/`<|say|>`).

Every written sample is verified with BOTH `CachedSample.validate(strict_s3_weights=True)` AND
the 7-invariant linter `lint_sample(...) == []`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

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
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.rendering import DEFAULT_GUI_SYSTEM_PROMPT
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)

# Import shared constants & self-check linter cleanly from sibling script
from lint_training_caches import (  # type: ignore
    ACT_END_ID,
    ACT_START_ID,
    FORBIDDEN_IN_THINK_IDS,
    NOTE_END_ID,
    NOTE_START_ID,
    SAY_END_ID,
    SAY_START_ID,
    SLEEP_ID,
    STREAMING_GUI_BUCKETS,
    THINK_END_ID,
    THINK_START_ID,
    WAIT_ID,
    _is_z2_dense_ocr,
    infer_model_family_from_vit,
    infer_tokenizer_path,
    lint_sample,
)

_TS_SUFFIX_RE = re.compile(r"(\n*)(<\d+(?:\.\d+)?\s*seconds>)$")
_ACT_CALL_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*)\)\s*$", re.DOTALL)
_FIRST_TWO_INTS_RE = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)")

_LEGACY_SYS_PROMPTS = (
    "You are a real-time full-duplex GUI agent.",
    "You are a real-time full-duplex desktop agent.",
)


def _clean_gate_hash(orig_gate_hash: str, tag: str = "wave1_clean_v1") -> str:
    return hashlib.sha256(f"{orig_gate_hash}:{tag}".encode("utf-8")).hexdigest()[:16]


def _load_local_tokenizer(tok_path: Path) -> Tuple[Any, int]:
    tok = AutoTokenizer.from_pretrained(str(tok_path), trust_remote_code=True, local_files_only=True)
    pt = bind_protocol_tokens(tok)
    return tok, int(pt.pad_align_id)


def _recover_visual_coords_and_grid(
    ids: Sequence[int],
    position_ids: torch.Tensor,
    extra: Mapping[str, Any],
    default_grid_hw: Tuple[int, int] = (22, 40),
) -> Tuple[List[Tuple[int, int]], Tuple[int, int]]:
    coords: List[Tuple[int, int]] = []
    inferred: Optional[Tuple[int, int]] = None
    i = 0
    n = len(ids)
    while i < n:
        tok = ids[i]
        if tok == VIDEO_TOKEN_ID or tok == IMAGE_TOKEN_ID:
            st = i
            while i < n and ids[i] == tok:
                h = int(position_ids[2, i].item() - position_ids[1, i].item())
                w = int(position_ids[3, i].item() - position_ids[1, i].item())
                coords.append((h, w))
                i += 1
            if tok == VIDEO_TOKEN_ID and inferred is None:
                span_coords = coords[len(coords) - (i - st) :]
                max_h = max(c[0] for c in span_coords)
                max_w = max(c[1] for c in span_coords)
                if len(span_coords) == (max_h + 1) * (max_w + 1) and (max_w + 1) % 4 == 0:
                    inferred = (max_h + 1, max_w + 1)
        else:
            i += 1

    if inferred is not None:
        return coords, inferred
    ghw = extra.get("grid_hw")
    if isinstance(ghw, (list, tuple)) and len(ghw) == 2 and int(ghw[0]) > 0 and int(ghw[1]) > 0:
        return coords, (int(ghw[0]), int(ghw[1]))
    return coords, (int(default_grid_hw[0]), int(default_grid_hw[1]))


def _has_nonempty_think(ids: Sequence[int], tokenizer: Any) -> bool:
    j = 0
    n = len(ids)
    while j < n:
        if ids[j] == THINK_START_ID:
            k = j + 1
            while k < n and ids[k] != THINK_END_ID:
                k += 1
            if k < n and k > j + 1:
                if tokenizer.decode(ids[j + 1 : k], skip_special_tokens=False).strip():
                    return True
            j = k + 1
            continue
        j += 1
    return False


def _clean_action_ledger_text(prefix_body: str) -> Tuple[str, bool]:
    """Strip leaked `[Action Receipt Ledger]` / `(no prior actions)` lines inside `[ACTION_LEDGER]`."""
    start_tag = "[ACTION_LEDGER]"
    end_tag = "[/ACTION_LEDGER]"
    if start_tag not in prefix_body or end_tag not in prefix_body:
        return prefix_body, False
    pre, rest = prefix_body.split(start_tag, 1)
    seg, post = rest.split(end_tag, 1)
    if "[Action Receipt Ledger]" not in seg and "(no prior actions)" not in seg:
        return prefix_body, False
    cleaned_lines = [
        ln.strip()
        for ln in seg.splitlines()
        if ln.strip()
        and not ln.strip().startswith("[Action Receipt Ledger")
        and ln.strip() not in ("(no prior actions)", "(none)")
    ]
    new_body = "\n".join(cleaned_lines) if cleaned_lines else "(none)"
    return f"{pre}{start_tag}\n{new_body}\n{end_tag}{post}", True


def _realign_prefix_before_first_vision(
    ids: List[int],
    lw: List[float],
    tokenizer: Any,
    pad_align_id: int,
    *,
    rewrite_q4_off_to_low: bool,
    fix_old_sys: bool,
    clean_dummy_ledger: bool,
) -> Tuple[List[int], List[float], int, Dict[str, bool]]:
    """Rewrite pre-visual prefix cleanly while strictly preserving `v0 % 4 == 3` (`delta % 4 == 0`)."""
    flags = {"q4_off_fixed": False, "old_sys_fixed": False, "dummy_ledger_fixed": False}
    first_vs = -1
    for idx, tok in enumerate(ids):
        if tok == VISION_START_ID:
            first_vs = idx
            break
    if first_vs <= 0:
        return ids, lw, 0, flags

    prefix_text = tokenizer.decode(ids[:first_vs], skip_special_tokens=False)
    is_video_first = (first_vs + 1 < len(ids)) and (ids[first_vs + 1] == VIDEO_TOKEN_ID)

    m_ts = _TS_SUFFIX_RE.search(prefix_text) if is_video_first else None
    if m_ts is not None:
        body_str = prefix_text[: m_ts.start()]
        ts_str = m_ts.group(2)
    else:
        body_str = prefix_text
        ts_str = ""

    new_body = body_str
    if rewrite_q4_off_to_low and "Reasoning effort is set to off." in new_body:
        new_body = new_body.replace("Reasoning effort is set to off.", "Reasoning effort is set to low.", 1)
        flags["q4_off_fixed"] = True

    if fix_old_sys:
        for legacy in _LEGACY_SYS_PROMPTS:
            if legacy in new_body:
                new_body = new_body.replace(legacy, DEFAULT_GUI_SYSTEM_PROMPT)
                flags["old_sys_fixed"] = True

    if clean_dummy_ledger:
        new_body, did_ledger = _clean_action_ledger_text(new_body)
        if did_ledger:
            flags["dummy_ledger_fixed"] = True

    if not any(flags.values()):
        return ids, lw, 0, flags

    body_ids = [int(t) for t in tokenizer.encode(new_body, add_special_tokens=False)]
    ts_ids = [int(t) for t in tokenizer.encode(ts_str, add_special_tokens=False)] if ts_str else []
    if is_video_first:
        # Preserve `new_first_vs % 4 == 3` so EVERY downstream `<|vision_start|><|video_pad|>`
        # shifts by an exact multiple of 4 (`delta % 4 == 0`)!
        needed_pad = (3 - ((len(body_ids) + len(ts_ids)) % 4)) % 4
        new_prefix_ids = body_ids + [pad_align_id] * needed_pad + ts_ids
    else:
        new_prefix_ids = body_ids + ts_ids

    delta = len(new_prefix_ids) - first_vs
    if is_video_first and (delta % 4 != 0):
        raise AssertionError(
            f"Prefix rewrite broke mod-4 invariant: old_v0={first_vs} new_v0={len(new_prefix_ids)}"
        )

    new_ids = new_prefix_ids + ids[first_vs:]
    new_lw = [0.0] * len(new_prefix_ids) + lw[first_vs:]
    return new_ids, new_lw, delta, flags


def _encode_plain_untrusted(tokenizer: Any, text: str) -> List[int]:
    """Encode literal special-token text without emitting any forbidden special token ID."""
    # Break `<|foo|>` into `<` + `|foo|` + `>` pieces so NO special token ID is emitted on any tokenizer.
    pieces: List[int] = []
    for ch_part in re.split(r"(<\|[^|]+?\|>|<[^>]+?>)", text):
        if not ch_part:
            continue
        if ch_part.startswith("<") and ch_part.endswith(">") and len(ch_part) >= 3:
            sub = [ch_part[0], ch_part[1:-1], ch_part[-1]]
            for s in sub:
                pieces.extend(int(t) for t in tokenizer.encode(s, add_special_tokens=False))
        else:
            pieces.extend(int(t) for t in tokenizer.encode(ch_part, add_special_tokens=False))
    return pieces


def _clean_protocol_tokens_in_think(
    ids: List[int],
    lw: List[float],
    tokenizer: Any,
    pad_align_id: int,
) -> Tuple[List[int], List[float], List[int], bool]:
    """Replace forbidden protocol/vision special tokens inside `<think>...</think>` with plain text.

    Returns `(new_ids, new_lw, old_to_new, modified)` while re-aligning any downstream
    `<|vision_start|><|video_pad|>` to `idx % 4 == 3`.
    """
    n = len(ids)
    # Fast path check
    has_bad = False
    j = 0
    while j < n:
        if ids[j] == THINK_START_ID:
            k = j + 1
            while k < n and ids[k] != THINK_END_ID:
                if ids[k] in FORBIDDEN_IN_THINK_IDS:
                    has_bad = True
                    break
                k += 1
            if has_bad:
                break
            j = k + 1
            continue
        j += 1
    if not has_bad:
        return ids, lw, list(range(n + 1)), False

    new_ids: List[int] = []
    new_lw: List[float] = []
    old_to_new: List[int] = [0] * (n + 1)
    in_think = False
    j = 0
    while j < n:
        tok = ids[j]
        old_to_new[j] = len(new_ids)
        if tok == THINK_START_ID:
            in_think = True
            new_ids.append(tok)
            new_lw.append(lw[j])
            j += 1
        elif tok == THINK_END_ID:
            in_think = False
            new_ids.append(tok)
            new_lw.append(lw[j])
            j += 1
        elif in_think and tok in FORBIDDEN_IN_THINK_IDS:
            raw_s = tokenizer.decode([tok], skip_special_tokens=False)
            rep_ids = _encode_plain_untrusted(tokenizer, raw_s)
            rep_ids = [t for t in rep_ids if t not in FORBIDDEN_IN_THINK_IDS]
            w_val = lw[j]
            new_ids.extend(rep_ids)
            new_lw.extend([w_val] * len(rep_ids))
            j += 1
        elif tok == VISION_START_ID and j + 1 < n and ids[j + 1] == VIDEO_TOKEN_ID:
            # Ensure `<|vision_start|>` lands on `idx % 4 == 3` by inserting `pad_align_id`
            # strictly BEFORE the immediately preceding `<t.t seconds>` timestamp tag!
            cur_vs = len(new_ids)
            rem = (3 - (cur_vs % 4)) % 4
            if rem != 0:
                # Walk back over `<t.t seconds>` (up to 16 tokens) to insert padding before `<`
                look_start = max(0, cur_vs - 16)
                tail_txt = tokenizer.decode(new_ids[look_start:cur_vs], skip_special_tokens=False)
                m_ts = _TS_SUFFIX_RE.search(tail_txt)
                if m_ts is not None:
                    ts_ids = [int(t) for t in tokenizer.encode(m_ts.group(2), add_special_tokens=False)]
                    ins_at = cur_vs - len(ts_ids)
                else:
                    ins_at = cur_vs
                new_ids[ins_at:ins_at] = [pad_align_id] * rem
                new_lw[ins_at:ins_at] = [0.0] * rem
                # Update old_to_new for any tokens shifted inside `[ins_at, cur_vs)`
                for prev_k in range(max(0, j - 16), j):
                    if old_to_new[prev_k] >= ins_at:
                        old_to_new[prev_k] += rem
                old_to_new[j] = len(new_ids)
            new_ids.append(tok)
            new_lw.append(lw[j])
            j += 1
        else:
            new_ids.append(tok)
            new_lw.append(lw[j])
            j += 1
    old_to_new[n] = len(new_ids)
    return new_ids, new_lw, old_to_new, True


def _find_safe_trim_boundary(ids: Sequence[int], max_seq_len: int) -> int:
    """Find the largest clean cut index `<= max_seq_len` that never splits visual/protocol blocks."""
    n = len(ids)
    if n <= max_seq_len:
        return n

    # Mark positions `p` that are INSIDE an unbreakable block `(start < p < end)` as forbidden cuts.
    forbidden = bytearray(max_seq_len + 1)

    def _forbid_interior(st: int, en: int) -> None:
        lo = max(1, st + 1)
        hi = min(max_seq_len, en - 1)
        for p in range(lo, hi + 1):
            forbidden[p] = 1

    # 1. Visual ticks: from pre-timestamp alignment / `<t.t seconds>` through `<|vision_end|>`
    i = 0
    while i < n:
        if ids[i] == VISION_START_ID:
            vs = i
            ve = i + 1
            while ve < n and ids[ve] != VISION_END_ID:
                ve += 1
            en = min(n, ve + 1)
            # Walk back up to 20 unsupervised non-special tokens before `<|vision_start|>`
            # so we don't leave a dangling `<21.0 seconds>` or alignment `\n`s at EOF.
            tick_st = vs
            while tick_st > 0 and (vs - tick_st) < 20 and ids[tick_st - 1] not in (
                VISION_END_ID,
                ACT_END_ID,
                SAY_END_ID,
                NOTE_END_ID,
                WAIT_ID,
                SLEEP_ID,
                THINK_END_ID,
            ):
                tick_st -= 1
            _forbid_interior(tick_st, en)
            i = en
            continue
        i += 1

    # 2. Paired protocol blocks: `<think>...</think>`, `<|act|>...<|/act|>`, `<|say|>...<|/say|>`, `<note>...</note>`
    #    Note: S3 mid-think visual splices have `<|vision_start|>...<|vision_end|>` INSIDE `<think>...</think>`,
    #    so marking the entire `<think>...</think>` (+ immediately following `<|act|>`/`<|say|>`) atomic protects
    #    mid-think splices from ever being split!
    pair_ends = {
        THINK_START_ID: THINK_END_ID,
        ACT_START_ID: ACT_END_ID,
        SAY_START_ID: SAY_END_ID,
        NOTE_START_ID: NOTE_END_ID,
    }
    i = 0
    while i < n:
        end_tok = pair_ends.get(ids[i])
        if end_tok is not None:
            st = i
            k = i + 1
            while k < n and ids[k] != end_tok:
                k += 1
            en = min(n, k + 1)
            # If `<think>...</think>` is immediately followed by `<|act|>` or `<|say|>`, keep the pair atomic!
            if ids[i] == THINK_START_ID and en < n and ids[en] in (ACT_START_ID, SAY_START_ID):
                pair_end2 = pair_ends[ids[en]]
                k2 = en + 1
                while k2 < n and ids[k2] != pair_end2:
                    k2 += 1
                en = min(n, k2 + 1)
            _forbid_interior(st, en)
            i = en
            continue
        i += 1

    # Walk down from `max_seq_len` to find largest clean cut boundary
    for cut in range(max_seq_len, 0, -1):
        if not forbidden[cut]:
            return cut
    return 0


def _collect_supervised_decisions(
    ids: Sequence[int],
    lw: Sequence[float],
    tokenizer: Any,
) -> List[Dict[str, Any]]:
    """Enumerate all supervised decision starts (`<think>`+`<|act|>/<|say|>` or bare `<|act|>/<|say|>`) in order."""
    n = len(ids)
    cands: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        if lw[i] <= 0.0:
            i += 1
            continue
        tok = ids[i]
        prev_ok = (i == 0) or (lw[i - 1] == 0.0) or (ids[i - 1] == SAY_END_ID)
        if not prev_ok:
            i += 1
            continue
        if tok == THINK_START_ID:
            k = i + 1
            while k < n and ids[k] != THINK_END_ID:
                k += 1
            after_think = k + 1
            act_type = ""
            xy: Optional[Tuple[int, int]] = None
            kind = "think"
            end_pos = min(n, after_think)
            if after_think < n and ids[after_think] == ACT_START_ID and lw[after_think] > 0.0:
                kind = "act"
                a_en = after_think + 1
                while a_en < n and ids[a_en] != ACT_END_ID:
                    a_en += 1
                end_pos = min(n, a_en + 1)
                act_body = tokenizer.decode(ids[after_think + 1 : a_en], skip_special_tokens=False)
                m = _ACT_CALL_RE.match(act_body)
                if m:
                    act_type = m.group(1).strip().lower()
                    m_xy = _FIRST_TWO_INTS_RE.match(m.group(2))
                    if m_xy:
                        xy = (int(m_xy.group(1)), int(m_xy.group(2)))
            elif after_think < n and ids[after_think] == SAY_START_ID and lw[after_think] > 0.0:
                kind = "say"
                s_en = after_think + 1
                while s_en < n and ids[s_en] != SAY_END_ID:
                    s_en += 1
                end_pos = min(n, s_en + 1)
            cands.append(
                {
                    "start_pos": i,
                    "end_pos": end_pos,
                    "kind": kind,
                    "action_type": act_type,
                    "xy": xy,
                }
            )
            i = max(i + 1, end_pos)
            continue
        if tok == ACT_START_ID:
            a_en = i + 1
            while a_en < n and ids[a_en] != ACT_END_ID:
                a_en += 1
            act_body = tokenizer.decode(ids[i + 1 : a_en], skip_special_tokens=False)
            act_type = ""
            xy = None
            m = _ACT_CALL_RE.match(act_body)
            if m:
                act_type = m.group(1).strip().lower()
                m_xy = _FIRST_TWO_INTS_RE.match(m.group(2))
                if m_xy:
                    xy = (int(m_xy.group(1)), int(m_xy.group(2)))
            cands.append(
                {
                    "start_pos": i,
                    "end_pos": min(n, a_en + 1),
                    "kind": "act",
                    "action_type": act_type,
                    "xy": xy,
                }
            )
            i = min(n, a_en + 1)
            continue
        if tok == SAY_START_ID:
            s_en = i + 1
            while s_en < n and ids[s_en] != SAY_END_ID:
                s_en += 1
            cands.append(
                {
                    "start_pos": i,
                    "end_pos": min(n, s_en + 1),
                    "kind": "say",
                    "action_type": "say",
                    "xy": None,
                }
            )
            i = min(n, s_en + 1)
            continue
        i += 1
    return cands


def _dt_candidate_score(dt: Mapping[str, Any], cand: Mapping[str, Any], delta_prefix: int) -> float:
    """Compute compatibility score (>0 means match, -inf means incompatible) between `dt` and `cand`."""
    dt_act = str(dt.get("action_type") or "").strip().lower()
    cand_act = str(cand.get("action_type") or "").strip().lower()
    old_p = dt.get("prefix_end_idx")
    c_pos = int(cand["start_pos"])

    # Corner injection ONLY adds tokens (>= 0), and prefix rewrite adds `delta_prefix`,
    # so `c_pos` should never move dramatically backward relative to `old_p + delta_prefix`.
    if isinstance(old_p, int) and c_pos < old_p + delta_prefix - 32:
        return -1e9

    score = 1.0
    if dt_act and cand_act:
        if dt_act == cand_act:
            score += 10.0
        elif dt_act.replace("_", "") == cand_act.replace("_", ""):
            score += 8.0
        else:
            return -1e9

    pt = dt.get("target_point_norm")
    c_xy = cand.get("xy")
    if isinstance(pt, (list, tuple)) and len(pt) == 2 and c_xy is not None:
        scale = float(dt.get("coord_scale") or 1000.0)
        ex = round(float(pt[0]) * scale)
        ey = round(float(pt[1]) * scale)
        dist = abs(c_xy[0] - ex) + abs(c_xy[1] - ey)
        if dist <= 4:
            score += 20.0 - dist
        elif dist <= 12:
            score += 5.0
        else:
            return -1e9

    if isinstance(old_p, int):
        shift = c_pos - (old_p + delta_prefix)
        if shift >= 0:
            score -= min(shift, 5000) * 1e-4
        else:
            score -= abs(shift) * 1e-2
    return score


def _remap_decision_targets_list(
    old_dts: Sequence[Any],
    ids: Sequence[int],
    lw: Sequence[float],
    tokenizer: Any,
    delta_prefix: int,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Monotonically align `extra["decision_targets"]` to exact surviving supervised decision starts."""
    dict_dts = [dict(dt) for dt in old_dts if isinstance(dt, dict)]
    if not dict_dts:
        return [], False

    cands = _collect_supervised_decisions(ids, lw, tokenizer)
    if not cands:
        return [], True

    m = len(dict_dts)
    k = len(cands)

    # DP maximizing total matched score over monotonic injective alignment (allowing skipping
    # masked/trimmed `dt`s or non-tracked candidates like `<|say|>`).
    dp = [[0.0] * (k + 1) for _ in range(m + 1)]
    bt = [[0] * (k + 1) for _ in range(m + 1)]  # 1=skip dt, 2=skip cand, 3=match(i-1, j-1)
    for i in range(1, m + 1):
        for j in range(1, k + 1):
            best = dp[i - 1][j]
            act_bt = 1
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                act_bt = 2
            sc = _dt_candidate_score(dict_dts[i - 1], cands[j - 1], delta_prefix)
            if sc > 0.0 and dp[i - 1][j - 1] + sc > best:
                best = dp[i - 1][j - 1] + sc
                act_bt = 3
            dp[i][j] = best
            bt[i][j] = act_bt

    matched_pairs: List[Tuple[int, int]] = []
    i, j = m, k
    while i > 0 and j > 0:
        move = bt[i][j]
        if move == 3:
            matched_pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    matched_pairs.reverse()

    new_dts: List[Dict[str, Any]] = []
    changed = len(matched_pairs) != len(dict_dts)
    for dt_i, cand_j in matched_pairs:
        dt_new = dict(dict_dts[dt_i])
        new_p = int(cands[cand_j]["start_pos"])
        if dt_new.get("prefix_end_idx") != new_p:
            changed = True
        dt_new["prefix_end_idx"] = new_p
        new_dts.append(dt_new)

    return new_dts, changed


def clean_wave1_sample(
    rec: CachedSample,
    tokenizer: Any,
    pad_align_id: int,
    *,
    model_family: str,
    default_grid_hw: Tuple[int, int] = (22, 40),
    mask_z2_turn0: bool = True,
    fix_q4_off_think: bool = True,
    fix_old_sys_prompt: bool = True,
    clean_dummy_ledger: bool = True,
    clean_b1_defects: bool = True,
    drop_legacy_s3_hardcode: bool = False,
    clean_protocol_in_think: bool = True,
    trim_max_seq_len: int = 16384,
    remap_decision_targets: bool = True,
) -> Tuple[Optional[CachedSample], str, Dict[str, int]]:
    """Apply Wave-1 cleanup rules cleanly to one `CachedSample`.

    Returns `(cleaned_sample_or_None, status, rule_hits)` where `status` is one of
    `"unchanged"`, `"cleaned"`, `"dropped_legacy_s3"`, `"dropped_empty_after_clean"`.
    """
    hits: Dict[str, int] = {}
    ids = rec.input_ids.tolist()
    lw = [float(x) for x in rec.loss_weights.tolist()]
    vis_coords, grid_hw = _recover_visual_coords_and_grid(ids, rec.position_ids, rec.meta.extra, default_grid_hw)
    vis_embeds = rec.visual_embeds
    quad_coords = rec.quad_coords
    think_spans = list(rec.meta.think_spans)
    s3_indices = list(rec.meta.s3_fork_token_indices)
    is_s3_fork = bool(rec.meta.is_s3_fork)
    new_extra = dict(rec.meta.extra or {})
    modified = False
    delta_prefix = 0

    # ------------------------------------------------------------------
    # Pass 1: Pre-visual prefix fixes (`G-02A`, `F-P1-6`, `F-P0-4`)
    # ------------------------------------------------------------------
    eff_fam = str(new_extra.get("model_family") or model_family).lower()
    is_q4 = "qwen4" in eff_fam
    need_q4_off_fix = (
        fix_q4_off_think
        and is_q4
        and (
            str(new_extra.get("reasoning_effort") or "").lower() == "off"
            or "Reasoning effort is set to off." in tokenizer.decode(ids[: min(40, len(ids))], skip_special_tokens=False)
        )
        and _has_nonempty_think(ids, tokenizer)
    )
    need_sys_fix = fix_old_sys_prompt and (rec.meta.bucket in STREAMING_GUI_BUCKETS)

    ids, lw, delta_prefix, pflags = _realign_prefix_before_first_vision(
        ids,
        lw,
        tokenizer,
        pad_align_id,
        rewrite_q4_off_to_low=need_q4_off_fix,
        fix_old_sys=need_sys_fix,
        clean_dummy_ledger=clean_dummy_ledger,
    )
    if any(pflags.values()):
        modified = True
        if pflags["q4_off_fixed"]:
            new_extra["reasoning_effort"] = "low"
            hits["fix_q4_off_think"] = 1
        if pflags["old_sys_fixed"]:
            hits["fix_old_sys_prompt"] = 1
        if pflags["dummy_ledger_fixed"]:
            hits["clean_dummy_ledger"] = 1
        if delta_prefix != 0:
            s3_indices = [idx + delta_prefix for idx in s3_indices]
            think_spans = [
                ThinkSpan(
                    start=sp.start + delta_prefix,
                    end=sp.end + delta_prefix,
                    step_idx=sp.step_idx,
                    is_s3_exempt=sp.is_s3_exempt,
                    content_start=(sp.content_start + delta_prefix if sp.content_start is not None else None),
                    content_end=(sp.content_end + delta_prefix if sp.content_end is not None else None),
                )
                for sp in think_spans
            ]
    elif need_q4_off_fix and str(new_extra.get("reasoning_effort") or "").lower() == "off":
        new_extra["reasoning_effort"] = "low"
        hits["fix_q4_off_think"] = 1
        modified = True

    # ------------------------------------------------------------------
    # Pass 2: `C-P1-13` — Strip/re-encode forbidden protocol tokens inside `<think>`
    # ------------------------------------------------------------------
    if clean_protocol_in_think:
        ids2, lw2, o2n, did_proto = _clean_protocol_tokens_in_think(ids, lw, tokenizer, pad_align_id)
        if did_proto:
            modified = True
            hits["clean_protocol_in_think"] = 1
            ids, lw = ids2, lw2
            s3_indices = [o2n[idx] for idx in s3_indices if 0 <= idx < len(o2n)]
            remapped_spans: List[ThinkSpan] = []
            for sp in think_spans:
                if sp.end <= 0 or sp.end >= len(o2n):
                    continue
                n_st = o2n[sp.start]
                n_en = o2n[sp.end - 1] + 1
                if sp.content_start is not None and sp.content_end is not None:
                    if sp.content_end > sp.content_start:
                        n_cs = o2n[sp.content_start]
                        n_ce = o2n[sp.content_end - 1] + 1
                    else:
                        n_cs = min(n_st + 1, n_en)
                        n_ce = n_cs
                else:
                    n_cs, n_ce = None, None
                remapped_spans.append(
                    ThinkSpan(
                        start=n_st,
                        end=n_en,
                        step_idx=sp.step_idx,
                        is_s3_exempt=sp.is_s3_exempt,
                        content_start=n_cs,
                        content_end=n_ce,
                    )
                )
            think_spans = remapped_spans

    # ------------------------------------------------------------------
    # Pass 3: `F-P1-8` — Mask random Turn-0 on `z2_dense_ocr`
    # ------------------------------------------------------------------
    if mask_z2_turn0 and _is_z2_dense_ocr(rec.meta):
        vis_spans: List[Tuple[int, int]] = []
        i = 0
        while i < len(ids):
            if ids[i] in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID):
                st = i
                t = ids[i]
                while i < len(ids) and ids[i] == t:
                    i += 1
                vis_spans.append((st, i))
            else:
                i += 1
        if len(vis_spans) >= 2:
            crop_start = vis_spans[1][0]
            if any(lw[idx] > 0.0 for idx in range(crop_start)):
                for idx in range(crop_start):
                    lw[idx] = 0.0
                think_spans = [sp for sp in think_spans if sp.start >= crop_start]
                s3_indices = [idx for idx in s3_indices if idx >= crop_start]
                new_extra["z2_turn0_masked"] = True
                modified = True
                hits["mask_z2_turn0"] = 1

    # ------------------------------------------------------------------
    # Pass 4: `F-P0-2/3` — Mask occluded rejected clicks, legacy S3 click(500,550), & S1 blind retries
    # ------------------------------------------------------------------
    if clean_b1_defects and rec.meta.bucket in STREAMING_GUI_BUCKETS:
        is_s3 = is_s3_fork or ("s3" in str(rec.meta.scenario_type or "").lower())
        pending_reject_needs_vis = False
        masked_ranges: List[Tuple[int, int]] = []

        j = 0
        n = len(ids)
        while j < n:
            tok = ids[j]
            if tok == VIDEO_TOKEN_ID:
                pending_reject_needs_vis = False
                j += 1
                continue
            if tok == ACT_START_ID:
                k = j + 1
                while k < n and ids[k] != ACT_END_ID:
                    k += 1
                if k >= n:
                    break
                # Find paired `<think>...</think>` immediately preceding `<|act|>`
                blk_start = j
                if j > 0 and ids[j - 1] == THINK_END_ID:
                    t_back = j - 2
                    while t_back >= 0 and ids[t_back] != THINK_START_ID:
                        t_back -= 1
                    if t_back >= 0 and ids[t_back] == THINK_START_ID:
                        blk_start = t_back

                act_supervised = any(lw[idx] > 0.0 for idx in range(j, k + 1))
                act_body = tokenizer.decode(ids[j + 1 : k], skip_special_tokens=False)
                is_legacy_500 = is_s3 and ("click(500,550)" in act_body.replace(" ", ""))

                # Inspect immediately following unsupervised env segment
                env_st = k + 1
                env_en = env_st
                while env_en < n and lw[env_en] == 0.0 and ids[env_en] not in (
                    VISION_START_ID,
                    VIDEO_TOKEN_ID,
                    IMAGE_TOKEN_ID,
                    THINK_START_ID,
                    ACT_START_ID,
                    SAY_START_ID,
                    WAIT_ID,
                    SLEEP_ID,
                ):
                    env_en += 1
                env_txt = tokenizer.decode(ids[env_st:env_en], skip_special_tokens=False) if env_en > env_st else ""
                is_rejected_ack = "rejected: target_changed" in env_txt

                if act_supervised and is_legacy_500:
                    if drop_legacy_s3_hardcode:
                        return None, "dropped_legacy_s3", {"drop_legacy_s3_hardcode": 1}
                    masked_ranges.append((blk_start, k + 1))
                    hits["mask_legacy_s3_500_550"] = hits.get("mask_legacy_s3_500_550", 0) + 1
                elif act_supervised and is_rejected_ack:
                    masked_ranges.append((blk_start, k + 1))
                    hits["mask_occluded_rejected_act"] = hits.get("mask_occluded_rejected_act", 0) + 1
                elif act_supervised and pending_reject_needs_vis:
                    masked_ranges.append((blk_start, k + 1))
                    hits["mask_s1_blind_retry"] = hits.get("mask_s1_blind_retry", 0) + 1

                if is_rejected_ack or (is_legacy_500 and "[ack #" in env_txt):
                    pending_reject_needs_vis = True

                j = env_en
                continue
            j += 1

        if masked_ranges:
            modified = True
            for st, en in masked_ranges:
                for idx in range(st, en):
                    lw[idx] = 0.0
            s3_indices = [
                idx for idx in s3_indices if not any(st <= idx < en for st, en in masked_ranges)
            ]
            if is_s3_fork and not s3_indices:
                is_s3_fork = False
                new_extra["s3_fork_masked_clean"] = True

    # ------------------------------------------------------------------
    # Pass 5: `<= 16384` Clean Visual-Span-Safe Trimming
    # ------------------------------------------------------------------
    if trim_max_seq_len > 0 and len(ids) > trim_max_seq_len:
        cut_idx = _find_safe_trim_boundary(ids, trim_max_seq_len)
        if cut_idx <= 0:
            return None, "dropped_empty_after_clean", {"dropped_untrimmable": 1}
        ids = ids[:cut_idx]
        lw = lw[:cut_idx]
        n_vis_kept = sum(1 for t in ids if t in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID))
        vis_coords = vis_coords[:n_vis_kept]
        vis_embeds = vis_embeds[:n_vis_kept].contiguous()
        # Reconstruct exact kept quad_coords matching kept `<|video_pad|>` spans
        kept_quads: List[Tuple[int, int]] = []
        vc_cursor = 0
        i = 0
        while i < len(ids):
            tok = ids[i]
            if tok == VIDEO_TOKEN_ID:
                st = i
                while i < len(ids) and ids[i] == VIDEO_TOKEN_ID:
                    i += 1
                span_len = i - st
                for q in range(0, span_len, 4):
                    kept_quads.append(vis_coords[vc_cursor + q])
                vc_cursor += span_len
            elif tok == IMAGE_TOKEN_ID:
                vc_cursor += 1
                i += 1
            else:
                i += 1
        quad_coords = (
            torch.tensor(kept_quads, dtype=torch.int32)
            if kept_quads
            else torch.empty((0, 2), dtype=torch.int32)
        )
        think_spans = [sp for sp in think_spans if sp.end <= cut_idx]
        s3_indices = [idx for idx in s3_indices if idx < cut_idx]
        if is_s3_fork and not s3_indices:
            is_s3_fork = False
            new_extra["s3_fork_trimmed"] = True
        new_extra["trimmed_to_seq_len"] = cut_idx
        modified = True
        hits["trimmed_over16k"] = 1

    # Ensure sample still has supervised tokens after cleaning/trimming
    if not any(w > 0.0 for w in lw):
        return None, "dropped_empty_after_clean", {"dropped_zero_supervised": 1}

    # ------------------------------------------------------------------
    # Pass 6: `P1-25` — Remap `extra["decision_targets"]` cleanly
    # ------------------------------------------------------------------
    if remap_decision_targets and isinstance(new_extra.get("decision_targets"), list) and new_extra["decision_targets"]:
        new_dts, dt_changed = _remap_decision_targets_list(
            new_extra["decision_targets"],
            ids,
            lw,
            tokenizer,
            delta_prefix=delta_prefix,
        )
        if dt_changed:
            new_extra["decision_targets"] = new_dts
            modified = True
            hits["remap_decision_targets"] = 1

    if not modified:
        rec.validate(strict_s3_weights=True)
        return rec, "unchanged", hits

    # Recompute exact 4D M-RoPE `position_ids` & `ple_input_ids`
    mrope_res = compute_sparse_mrope_positions(
        input_ids=ids,
        visual_coords=vis_coords if vis_coords else None,
        grid_hw=grid_hw,
        mode="full_canvas",
    )

    new_meta = CacheSampleMeta(
        sample_id=rec.meta.sample_id,
        bucket=rec.meta.bucket,
        scenario_type=rec.meta.scenario_type,
        is_s3_fork=is_s3_fork,
        think_spans=think_spans,
        script_id=rec.meta.script_id,
        variant_id=rec.meta.variant_id,
        trust_tier=rec.meta.trust_tier,
        visual_token_id=rec.meta.visual_token_id,
        s3_fork_token_indices=s3_indices,
        extra=new_extra,
    )
    new_sample = CachedSample(
        visual_embeds=vis_embeds.to(dtype=torch.bfloat16).contiguous(),
        quad_coords=quad_coords.to(dtype=torch.int32).contiguous(),
        input_ids=torch.tensor(ids, dtype=torch.int64),
        position_ids=mrope_res.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(lw, dtype=torch.float32),
        ple_input_ids=mrope_res.ple_input_ids.to(dtype=torch.int64),
        meta=new_meta,
    )
    new_sample.validate(strict_s3_weights=True)

    # Built-in 7-invariant self-check on every cleaned record!
    viols = lint_sample(
        ids,
        lw,
        int(new_sample.visual_embeds.shape[0]),
        new_meta,
        tokenizer,
        model_family=model_family,
        max_seq_len=(trim_max_seq_len if trim_max_seq_len > 0 else 10**9),
    )
    if viols:
        raise AssertionError(
            f"Cleaned sample {new_meta.sample_id!r} still has lint violations: {viols}"
        )
    return new_sample, "cleaned", hits


def _worker_clean_shards(payload: Dict[str, Any]) -> Dict[str, Any]:
    src_dir = Path(payload["src_dir"])
    dst_root = Path(payload["dst_root"]) if payload["dst_root"] is not None else None
    tok_path = Path(payload["tokenizer_path"])
    shards_info: List[Dict[str, Any]] = payload["shards"]
    rank = int(payload["rank"])
    world = int(payload["world"])
    dry_run = bool(payload["dry_run"])
    max_samples = payload["max_samples"]
    new_ck = CacheKeySpec.from_dict(payload["new_ck"])
    bucket = str(payload["bucket"])
    model_family = str(payload["model_family"])
    grid_hw = (int(new_ck.grid_hw[0]), int(new_ck.grid_hw[1]))
    opts: Dict[str, Any] = payload["opts"]

    tok, pad_align_id = _load_local_tokenizer(tok_path)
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

    status_counts = Counter()
    rule_hits = Counter()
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
                p = meta.tensor_prefix
                if dry_run:
                    # Lightweight dummy visual_embeds matching exact shape so dry-run skips
                    # paging multi-GB BF16 visual embeddings over OSS FUSE!
                    vshape = tuple(int(x) for x in h.get_slice(f"{p}.visual_embeds").get_shape())
                    vis_t = torch.empty(vshape, dtype=torch.bfloat16)
                else:
                    vis_t = h.get_tensor(f"{p}.visual_embeds")
                rec = CachedSample(
                    visual_embeds=vis_t,
                    quad_coords=h.get_tensor(f"{p}.quad_coords"),
                    input_ids=h.get_tensor(f"{p}.input_ids"),
                    position_ids=h.get_tensor(f"{p}.position_ids"),
                    loss_weights=h.get_tensor(f"{p}.loss_weights"),
                    ple_input_ids=h.get_tensor(f"{p}.ple_input_ids"),
                    meta=meta,
                )
                cleaned, status, hits = clean_wave1_sample(
                    rec,
                    tok,
                    pad_align_id,
                    model_family=model_family,
                    default_grid_hw=grid_hw,
                    **opts,
                )
                status_counts[status] += 1
                rule_hits.update(hits)
                if not dry_run and cleaned is not None and writer is not None:
                    writer.add(cleaned)

    res: Dict[str, Any] = {
        "rank": rank,
        "seen": seen,
        "status_counts": dict(status_counts),
        "rule_hits": dict(rule_hits),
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


def clean_wave1_cache_dir(
    src_dir: Path,
    dst_root: Optional[Path],
    *,
    tokenizer_path: Optional[Path] = None,
    workers: int = 4,
    dry_run: bool = False,
    max_samples: Optional[int] = None,
    mask_z2_turn0: bool = True,
    fix_q4_off_think: bool = True,
    fix_old_sys_prompt: bool = True,
    clean_dummy_ledger: bool = True,
    clean_b1_defects: bool = True,
    drop_legacy_s3_hardcode: bool = False,
    clean_protocol_in_think: bool = True,
    trim_max_seq_len: int = 16384,
    remap_decision_targets: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    ck = mf["cache_key"]
    bucket = str(mf["bucket"])
    vit_model_id = str(ck.get("vit_model_id") or "")
    model_family = infer_model_family_from_vit(vit_model_id)
    tok_path = infer_tokenizer_path(vit_model_id, tokenizer_path)
    new_ck = CacheKeySpec(
        vit_model_id=vit_model_id,
        grid_hw=(int(ck["grid_hw"][0]), int(ck["grid_hw"][1])),
        bitrate_tier=str(ck["bitrate_tier"]),
        gate_params_hash=_clean_gate_hash(str(ck["gate_params_hash"])),
    )

    shards_list = list(mf.get("shards") or [])
    eff_workers = max(1, min(int(workers), len(shards_list)))
    if max_samples is not None:
        eff_workers = 1

    stage_base: Optional[Path] = None
    final_out: Optional[Path] = None
    if not dry_run:
        if dst_root is None:
            raise ValueError("--dst-root is required unless --dry-run is set")
        final_out = resolve_bucket_cache_dir(dst_root, bucket, new_ck.cache_key_hash())
        if final_out.resolve() == src_dir.resolve():
            raise ValueError("Refusing to overwrite source cache directory in-place!")
        final_out.mkdir(parents=True, exist_ok=True)
        if eff_workers > 1:
            stage_base = dst_root / f"._stage_clean_{bucket}_{new_ck.cache_key_hash()}"
            if stage_base.exists():
                shutil.rmtree(stage_base)

    opts = {
        "mask_z2_turn0": mask_z2_turn0,
        "fix_q4_off_think": fix_q4_off_think,
        "fix_old_sys_prompt": fix_old_sys_prompt,
        "clean_dummy_ledger": clean_dummy_ledger,
        "clean_b1_defects": clean_b1_defects,
        "drop_legacy_s3_hardcode": drop_legacy_s3_hardcode,
        "clean_protocol_in_think": clean_protocol_in_think,
        "trim_max_seq_len": trim_max_seq_len,
        "remap_decision_targets": remap_decision_targets,
    }

    payloads: List[Dict[str, Any]] = []
    for r in range(eff_workers):
        my_shards = [s for si, s in enumerate(shards_list) if (si % eff_workers) == r]
        w_dst = (
            None
            if dry_run
            else (stage_base / f"r{r:02d}" if stage_base is not None else dst_root)
        )
        payloads.append(
            {
                "src_dir": str(src_dir),
                "dst_root": str(w_dst) if w_dst is not None else None,
                "tokenizer_path": str(tok_path),
                "shards": my_shards,
                "rank": r,
                "world": eff_workers,
                "dry_run": dry_run,
                "max_samples": max_samples,
                "new_ck": new_ck.to_dict(),
                "bucket": bucket,
                "model_family": model_family,
                "opts": opts,
            }
        )

    if eff_workers == 1:
        results = [_worker_clean_shards(payloads[0])]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            results = list(ex.map(_worker_clean_shards, payloads))

    agg_status = Counter()
    agg_hits = Counter()
    total_seen = 0
    for r_res in results:
        total_seen += int(r_res["seen"])
        agg_status.update(r_res["status_counts"])
        agg_hits.update(r_res["rule_hits"])

    summary: Dict[str, Any] = {
        "src_dir": str(src_dir),
        "bucket": bucket,
        "model_family": model_family,
        "dry_run": dry_run,
        "workers": eff_workers,
        "seen": total_seen,
        "status_counts": dict(sorted(agg_status.items())),
        "rule_hits": dict(sorted(agg_hits.items())),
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
            summary.update(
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
            summary.update(
                {
                    "out_dir": str(final_out),
                    "total_samples": r0["total_samples"],
                    "total_tokens": r0["total_tokens"],
                    "total_valid_tokens": r0["total_valid_tokens"],
                    "d_llm": r0["d_llm"],
                }
            )

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast 0-GPU selective corner-cache cleanup for Wave-1 training (#73-#77)."
    )
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--dst-root", type=Path, default=None)
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)

    parser.add_argument("--mask-z2-turn0", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fix-q4-off-think", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fix-old-sys-prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clean-dummy-ledger", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clean-b1-defects", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drop-legacy-s3-hardcode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--clean-protocol-in-think", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trim-max-seq-len", type=int, default=16384)
    parser.add_argument("--remap-decision-targets", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    summary = clean_wave1_cache_dir(
        args.src_dir,
        args.dst_root,
        tokenizer_path=args.tokenizer_path,
        workers=args.workers,
        dry_run=args.dry_run,
        max_samples=args.max_samples,
        mask_z2_turn0=args.mask_z2_turn0,
        fix_q4_off_think=args.fix_q4_off_think,
        fix_old_sys_prompt=args.fix_old_sys_prompt,
        clean_dummy_ledger=args.clean_dummy_ledger,
        clean_b1_defects=args.clean_b1_defects,
        drop_legacy_s3_hardcode=args.drop_legacy_s3_hardcode,
        clean_protocol_in_think=args.clean_protocol_in_think,
        trim_max_seq_len=args.trim_max_seq_len,
        remap_decision_targets=args.remap_decision_targets,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
