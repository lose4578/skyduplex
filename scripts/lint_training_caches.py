#!/usr/bin/env python3
"""7-Invariant Hard Data Lint for SkyDuplex / Qwen-Skydive Offline ViT Caches (`#73`–`#77`).

Fast 0-GPU parallel verifier across one or more cache directories (or a YAML training manifest).
Reads ONLY safetensors header shapes for `visual_embeds` + lightweight `input_ids`/`loss_weights`
tensors (never loads gigabytes of BF16 `visual_embeds` into RAM) and decodes only targeted
short spans, validating ALL 7 unanimous invariants:

  1. `INV1_VISUAL_SPAN_AND_LEN`: `seq_len <= max_seq_len` (16384), balanced `<|vision_start|>`/
     `<|vision_end|>`, mod-4 alignment on `<|vision_start|><|video_pad|>` (`idx % 4 == 3`) and
     `<|video_pad|>` span lengths (`% 4 == 0`), `n_vis_slots == visual_embeds.shape[0]`,
     finite non-negative `loss_weights` (`0.0` on visual tokens), and strict N1/EOT rule.
  2. `INV2_NATIVE_EFFORT_FORMAT`: Zero Qwen4 `effort="off"` samples with non-empty `<think>`
     (`G-02A`), and zero Qwen3.5 samples containing `"Reasoning effort is set to "` headers.
  3. `INV3_NO_PROTOCOL_IN_THINK`: Zero literal protocol/vision special token IDs inside
     `<think>...</think>` blocks (`C-P1-13`).
  4. `INV4_AGENTNET_TOOL_CALL`: Valid JSON `<tool_call>...</tool_call>` payloads with zero
     `drag` missing `end_coordinate`, zero `type: "backspace"` corruption, zero hybrid
     `key + text` corruption, and zero `pyautogui` substrings (`P1-29` / `P1-30`).
  5. `INV5_STREAMING_B1_ZOOM_DEFECTS`: Zero legacy S3 `click(500,550)` (`F-P0-2`), zero
     supervised `<|act|>` immediately followed by `[ack #...: rejected: target_changed]`
     (`F-P0-2/3`), zero S1 blind retries with 0 intervening `<|video_pad|>` (`F-P0-3`), zero
     S4 dummy ledger leaks (`[Action Receipt Ledger]` / `(no prior actions)`) (`F-P0-4`),
     and zero `z2_dense_ocr` supervised Turn-0 random `zoom(...)` (`F-P1-8`).
  6. `INV6_SYSTEM_PROMPT_DRIFT`: Zero legacy `"You are a real-time full-duplex GUI/desktop agent."`
     system prompts missing `"Skydive,"` (`F-P1-6`).
  7. `INV7_DECISION_TARGETS_ALIGN`: Every `extra["decision_targets"][i]["prefix_end_idx"]`
     is in-bounds, supervised (`loss_weights[idx] > 0`), starts a decision block
     (`idx == 0 or lw[idx-1] == 0 or ids[idx-1] == <|/say|>`), and lands on
     `<think>`, `<|act|>`, or `<|say|>` (`P1-25`).

Exits with code `0` iff total violations == 0 across all checked caches, else `1`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
from transformers import AutoTokenizer
import yaml

from skydive.cache.schema import CacheSampleMeta
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)

# Canonical Qwen3.5 / Qwen4 shared special & protocol token IDs
THINK_START_ID = 248068
THINK_END_ID = 248069
SAY_START_ID = 248077
SAY_END_ID = 248078
ACT_START_ID = 248079
ACT_END_ID = 248080
NOTE_START_ID = 248081
NOTE_END_ID = 248082
WAIT_ID = 248083
SLEEP_ID = 248084
TOOL_CALL_START_ID = 248058
TOOL_CALL_END_ID = 248059
CHAT_EOS_IDS = frozenset((248046, 151645, 151643, 248044))

FORBIDDEN_IN_THINK_IDS = frozenset(
    (
        SAY_START_ID,
        SAY_END_ID,
        ACT_START_ID,
        ACT_END_ID,
        NOTE_START_ID,
        NOTE_END_ID,
        WAIT_ID,
        SLEEP_ID,
    )
)
VISION_TOKEN_IDS = frozenset(
    (
        VISION_START_ID,
        VISION_END_ID,
        IMAGE_TOKEN_ID,
        VIDEO_TOKEN_ID,
    )
)

STREAMING_GUI_BUCKETS = frozenset(
    (
        "bucket1_farm",
        "b1_composite_ops_v1",
        "tier_b_deep_think_b1",
        "ablation_c_s4_c2",
        "ablation_c_s4_c3",
        "b1_gui_narration_pack_v1",
        "real_os_streaming_grounding",
        "real_os_streaming_agentnet",
    )
)

_DEFAULT_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_TOKENIZER_MAP: Dict[str, Path] = {
    "qwen4": _DEFAULT_CKPT_ROOT / "models" / "Qwen4-35B-A3B",
    "qwen3.5": _DEFAULT_CKPT_ROOT / "models" / "Qwen3.5-4B",
}


def infer_model_family_from_vit(vit_model_id: str) -> str:
    low = str(vit_model_id or "").lower()
    if "qwen4" in low:
        return "qwen4"
    return "qwen3_5"


def infer_tokenizer_path(vit_model_id: str, override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    fam = infer_model_family_from_vit(vit_model_id)
    return DEFAULT_TOKENIZER_MAP["qwen4" if fam == "qwen4" else "qwen3.5"]


_WORKER_TOK_CACHE: Dict[str, Any] = {}


def _load_local_tokenizer(tok_path: Path) -> Any:
    key = str(tok_path)
    tok = _WORKER_TOK_CACHE.get(key)
    if tok is None:
        tok = AutoTokenizer.from_pretrained(key, trust_remote_code=True, local_files_only=True)
        bind_protocol_tokens(tok)
        _WORKER_TOK_CACHE[key] = tok
    return tok


def _is_z2_dense_ocr(meta: CacheSampleMeta) -> bool:
    if meta.bucket != "zoom_foveation_pack_v1":
        return False
    scen = str(meta.scenario_type or "").lower()
    sub = str((meta.extra or {}).get("sub_kind") or "").lower()
    sid = str(meta.sample_id or "").lower()
    return "z2_dense_ocr" in scen or "z2_dense_ocr" in sub or "_z2_" in sid


def lint_sample(
    input_ids: Sequence[int],
    loss_weights: Sequence[float],
    n_vis_embeds: int,
    meta: CacheSampleMeta,
    tokenizer: Any,
    *,
    model_family: str,
    max_seq_len: int = 16384,
) -> List[Tuple[str, str]]:
    """Return list of `(violation_code, detail)` for one sample across all 7 invariants."""
    violations: List[Tuple[str, str]] = []
    seq_len = len(input_ids)

    # ------------------------------------------------------------------
    # INV1: Visual spans, length <= 16384, mod-4 alignment, loss weights, N1/EOT
    # ------------------------------------------------------------------
    if seq_len != len(loss_weights):
        violations.append(("inv1_len_mismatch", f"ids={seq_len} lw={len(loss_weights)}"))
        return violations

    if seq_len > max_seq_len:
        violations.append(("inv1_over_max_seq_len", f"seq_len={seq_len}>{max_seq_len}"))

    vis_spans: List[Tuple[int, int, int]] = []  # (vis_tok_id, start, end)
    n_vs = 0
    n_ve = 0
    n_vis_slots = 0
    bad_mod4 = False
    bad_vis_span_mod4 = False
    bad_vis_balance = False
    bad_vis_lw = False
    bad_lw_val = False
    in_vision = False

    i = 0
    while i < seq_len:
        tok = input_ids[i]
        w = float(loss_weights[i])
        if not math.isfinite(w) or w < 0.0:
            bad_lw_val = True
        if tok == VISION_START_ID:
            n_vs += 1
            if in_vision:
                bad_vis_balance = True
            in_vision = True
            if i + 1 < seq_len and input_ids[i + 1] == VIDEO_TOKEN_ID and (i % 4 != 3):
                bad_mod4 = True
            i += 1
        elif tok == VISION_END_ID:
            n_ve += 1
            if not in_vision:
                bad_vis_balance = True
            in_vision = False
            i += 1
        elif tok == VIDEO_TOKEN_ID or tok == IMAGE_TOKEN_ID:
            st = i
            while i < seq_len and input_ids[i] == tok:
                if float(loss_weights[i]) != 0.0:
                    bad_vis_lw = True
                i += 1
            span_len = i - st
            n_vis_slots += span_len
            vis_spans.append((tok, st, i))
            if tok == VIDEO_TOKEN_ID and (span_len % 4 != 0):
                bad_vis_span_mod4 = True
            if not in_vision:
                bad_vis_balance = True
        else:
            i += 1

    if in_vision or n_vs != n_ve:
        bad_vis_balance = True
    if bad_vis_balance:
        violations.append(("inv1_unbalanced_vision_tags", f"n_vs={n_vs} n_ve={n_ve}"))
    if bad_mod4:
        violations.append(("inv1_bad_mod4_vision_start", "vision_start before video_pad not idx%4==3"))
    if bad_vis_span_mod4:
        violations.append(("inv1_bad_mod4_video_span", "video_pad span length not divisible by 4"))
    if n_vis_slots != n_vis_embeds:
        violations.append(("inv1_vis_embed_count_mismatch", f"slots={n_vis_slots} embeds={n_vis_embeds}"))
    if bad_vis_lw:
        violations.append(("inv1_nonzero_vis_loss_weight", "visual token has loss_weight != 0"))
    if bad_lw_val:
        violations.append(("inv1_invalid_loss_weight", "NaN/Inf/negative loss_weight"))

    # N1 / EOT check matching CachedSample.validate() (#74/#80)
    for j in range(seq_len - 1):
        if loss_weights[j] <= 0.0:
            continue
        cur = input_ids[j]
        nxt = input_ids[j + 1]
        if cur in (WAIT_ID, SLEEP_ID) and nxt == THINK_START_ID:
            violations.append(("inv1_n1_wait_to_think", f"pos={j}"))
            break
        if loss_weights[j + 1] > 0.0:
            if cur in (WAIT_ID, SLEEP_ID, ACT_END_ID) and nxt not in CHAT_EOS_IDS:
                violations.append(("inv1_n1_eot_violation", f"pos={j} {cur}->{nxt}"))
                break
            if cur == SAY_END_ID and nxt not in CHAT_EOS_IDS and nxt not in (THINK_START_ID, SLEEP_ID):
                violations.append(("inv1_n1_say_end_violation", f"pos={j} {cur}->{nxt}"))
                break

    # First visual start index (used for fast header decoding in INV2/INV5/INV6)
    first_vs = -1
    for j, tok in enumerate(input_ids):
        if tok == VISION_START_ID:
            first_vs = j
            break
    prefix_limit = first_vs if first_vs >= 0 else min(seq_len, 160)
    prefix_text = tokenizer.decode(input_ids[:prefix_limit], skip_special_tokens=False) if prefix_limit > 0 else ""

    # ------------------------------------------------------------------
    # INV2 & INV3: Native effort format + zero protocol/vision tokens inside <think>
    # ------------------------------------------------------------------
    extra = meta.extra or {}
    eff_fam = str(extra.get("model_family") or model_family).lower()
    if "qwen3" in eff_fam and "Reasoning effort is set to " in prefix_text:
        violations.append(("inv2_qwen35_effort_header_leak", "Qwen3.5 has Qwen4 effort header"))

    is_q4_off = (
        ("qwen4" in eff_fam)
        and (
            str(extra.get("reasoning_effort") or "").lower() == "off"
            or "Reasoning effort is set to off." in prefix_text
        )
    )

    found_q4_off_nonempty = False
    found_proto_in_think = False
    j = 0
    while j < seq_len:
        if input_ids[j] == THINK_START_ID:
            t_st = j
            k = j + 1
            while k < seq_len and input_ids[k] != THINK_END_ID:
                # Protocol control tokens (<|act|>, <|say|>, <|wait|>, <|sleep|>, <note>, etc.)
                # are ALWAYS forbidden inside <think>; visual tokens (<|vision_start|><|video_pad|><|vision_end|>)
                # are legal ONLY as unsupervised (lw == 0.0) S3 mid-think visual splices!
                if input_ids[k] in FORBIDDEN_IN_THINK_IDS:
                    found_proto_in_think = True
                elif input_ids[k] in VISION_TOKEN_IDS and loss_weights[k] > 0.0:
                    found_proto_in_think = True
                k += 1
            if k < seq_len and input_ids[k] == THINK_END_ID:
                if is_q4_off and k > t_st + 1 and not found_q4_off_nonempty:
                    inner_non_vis = [t for t in input_ids[t_st + 1 : k] if t not in VISION_TOKEN_IDS]
                    inner_txt = tokenizer.decode(inner_non_vis, skip_special_tokens=False)
                    if inner_txt.strip():
                        found_q4_off_nonempty = True
                j = k + 1
                continue
        j += 1

    if found_q4_off_nonempty:
        violations.append(("inv2_qwen4_off_nonempty_think", "Qwen4 effort=off contains non-empty <think>"))
    if found_proto_in_think:
        violations.append(("inv3_protocol_token_in_think", "Forbidden protocol/vision token inside <think>"))

    # ------------------------------------------------------------------
    # INV4: bucket3_agentnet / <tool_call> integrity (P1-29 / P1-30)
    # ------------------------------------------------------------------
    if meta.bucket == "bucket3_agentnet" or TOOL_CALL_START_ID in input_ids:
        j = 0
        while j < seq_len:
            if input_ids[j] == TOOL_CALL_START_ID and loss_weights[j] > 0.0:
                k = j + 1
                while k < seq_len and input_ids[k] != TOOL_CALL_END_ID:
                    k += 1
                if k >= seq_len:
                    violations.append(("inv4_unclosed_tool_call", f"pos={j}"))
                    break
                inner_txt = tokenizer.decode(input_ids[j + 1 : k], skip_special_tokens=False).strip()
                if "pyautogui" in inner_txt.lower():
                    violations.append(("inv4_pyautogui_in_tool_call", inner_txt[:80]))
                try:
                    obj = json.loads(inner_txt)
                except Exception as exc:
                    violations.append(("inv4_invalid_tool_call_json", f"{exc}: {inner_txt[:80]}"))
                    j = k + 1
                    continue
                if not isinstance(obj, dict) or not obj.get("action"):
                    violations.append(("inv4_missing_action", inner_txt[:80]))
                else:
                    act_name = str(obj["action"]).lower()
                    if act_name == "drag":
                        ec = obj.get("end_coordinate")
                        if not (isinstance(ec, list) and len(ec) == 2):
                            violations.append(("inv4_drag_missing_end_coordinate", inner_txt[:80]))
                    elif act_name == "type":
                        txt_val = str(obj.get("text") or "").strip().lower()
                        if txt_val == "backspace":
                            violations.append(("inv4_type_backspace_corruption", inner_txt[:80]))
                    elif act_name == "key" and "text" in obj:
                        violations.append(("inv4_hybrid_key_text_corruption", inner_txt[:80]))
                j = k + 1
                continue
            j += 1

    # ------------------------------------------------------------------
    # INV5: Streaming B1 & Zoom defects (F-P0-2/3/4, F-P1-8)
    # ------------------------------------------------------------------
    if _is_z2_dense_ocr(meta) and len(vis_spans) >= 2:
        crop_vis_start = vis_spans[1][1]
        if any(loss_weights[idx] > 0.0 for idx in range(crop_vis_start)):
            violations.append(("inv5_z2_turn0_supervised", f"supervised tokens before crop at {crop_vis_start}"))

    if "[ACTION_LEDGER]" in prefix_text and "[/ACTION_LEDGER]" in prefix_text:
        try:
            ledger_seg = prefix_text.split("[ACTION_LEDGER]", 1)[1].split("[/ACTION_LEDGER]", 1)[0]
            if "[Action Receipt Ledger]" in ledger_seg or "(no prior actions)" in ledger_seg:
                violations.append(("inv5_s4_dummy_ledger_leak", "dummy header/placeholder inside [ACTION_LEDGER]"))
        except Exception:
            pass

    if meta.bucket in STREAMING_GUI_BUCKETS:
        is_s3 = bool(meta.is_s3_fork) or ("s3" in str(meta.scenario_type or "").lower())
        seen_legacy_s3 = False
        seen_occluded_reject = False
        seen_s1_blind_retry = False
        pending_reject_needs_vis = False

        j = 0
        while j < seq_len:
            tok = input_ids[j]
            if tok == VIDEO_TOKEN_ID:
                pending_reject_needs_vis = False
                j += 1
                continue
            if tok == ACT_START_ID:
                k = j + 1
                while k < seq_len and input_ids[k] != ACT_END_ID:
                    k += 1
                if k >= seq_len:
                    break
                act_supervised = any(loss_weights[idx] > 0.0 for idx in range(j, k + 1))
                act_body = tokenizer.decode(input_ids[j + 1 : k], skip_special_tokens=False)

                if act_supervised and is_s3 and "click(500,550)" in act_body.replace(" ", ""):
                    seen_legacy_s3 = True

                if act_supervised and pending_reject_needs_vis:
                    seen_s1_blind_retry = True

                # Inspect immediately following unsupervised environment segment (until next decision/visual)
                env_st = k + 1
                env_en = env_st
                while env_en < seq_len and loss_weights[env_en] == 0.0 and input_ids[env_en] not in (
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
                env_txt = (
                    tokenizer.decode(input_ids[env_st:env_en], skip_special_tokens=False)
                    if env_en > env_st
                    else ""
                )
                if "rejected: target_changed" in env_txt:
                    if act_supervised:
                        seen_occluded_reject = True
                    pending_reject_needs_vis = True
                elif is_s3 and "click(500,550)" in act_body.replace(" ", "") and "[ack #" in env_txt:
                    pending_reject_needs_vis = True

                j = env_en
                continue
            j += 1

        if seen_legacy_s3:
            violations.append(("inv5_legacy_s3_click_500_550", "supervised legacy S3 click(500,550)"))
        if seen_occluded_reject:
            violations.append(("inv5_occluded_rejected_act_supervised", "supervised <|act|> followed by rejected: target_changed"))
        if seen_s1_blind_retry:
            violations.append(("inv5_s1_blind_retry_zero_vis", "supervised retry <|act|> with 0 intervening <|video_pad|>"))

    # ------------------------------------------------------------------
    # INV6: System prompt drift (F-P1-6)
    # ------------------------------------------------------------------
    if meta.bucket in STREAMING_GUI_BUCKETS:
        if (
            "You are a real-time full-duplex GUI agent." in prefix_text
            or "You are a real-time full-duplex desktop agent." in prefix_text
        ):
            violations.append(("inv6_old_system_prompt", "missing 'Skydive,' in system prompt"))

    # ------------------------------------------------------------------
    # INV7: extra["decision_targets"][i]["prefix_end_idx"] exact alignment (P1-25)
    # ------------------------------------------------------------------
    dts = extra.get("decision_targets")
    if isinstance(dts, list) and dts:
        bad_dt = 0
        first_bad_detail = ""
        for dt_i, dt in enumerate(dts):
            if not isinstance(dt, dict):
                continue
            pidx = dt.get("prefix_end_idx")
            if not isinstance(pidx, int) or pidx < 0 or pidx >= seq_len:
                bad_dt += 1
                if not first_bad_detail:
                    first_bad_detail = f"dt[{dt_i}].prefix_end_idx={pidx} out of [0,{seq_len})"
                continue
            tok_at = input_ids[pidx]
            prev_ok = (pidx == 0) or (loss_weights[pidx - 1] == 0.0) or (input_ids[pidx - 1] == SAY_END_ID)
            if loss_weights[pidx] <= 0.0 or not prev_ok or tok_at not in (THINK_START_ID, ACT_START_ID, SAY_START_ID):
                bad_dt += 1
                if not first_bad_detail:
                    first_bad_detail = (
                        f"dt[{dt_i}] idx={pidx} tok={tok_at} lw={loss_weights[pidx]:.2f} "
                        f"prev_lw={loss_weights[pidx-1] if pidx>0 else -1:.2f}"
                    )
        if bad_dt > 0:
            violations.append(("inv7_stale_decision_targets", f"{bad_dt}/{len(dts)} misaligned ({first_bad_detail})"))

    return violations


def _worker_lint_shards(payload: Dict[str, Any]) -> Dict[str, Any]:
    cache_dir = Path(payload["cache_dir"])
    shards_info: List[Dict[str, Any]] = payload["shards"]
    tok_path = Path(payload["tokenizer_path"])
    model_family = str(payload["model_family"])
    max_seq_len = int(payload["max_seq_len"])
    sample_per_shard = int(payload["sample_per_shard"])
    max_examples = int(payload["max_examples"])

    tok = _load_local_tokenizer(tok_path)
    viol_counts = Counter()
    viol_examples: Dict[str, List[str]] = {}
    samples_checked = 0
    samples_with_violations = 0

    for s_info in shards_info:
        idx_path = cache_dir / str(s_info["index_file"])
        sf_path = cache_dir / str(s_info["shard_file"])
        metas: List[CacheSampleMeta] = []
        with idx_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metas.append(CacheSampleMeta.from_dict(json.loads(line)))
        if sample_per_shard > 0 and len(metas) > sample_per_shard:
            step = max(1, len(metas) // sample_per_shard)
            metas = metas[::step][:sample_per_shard]

        with safe_open(str(sf_path), framework="pt", device="cpu") as h:
            for meta in metas:
                samples_checked += 1
                p = meta.tensor_prefix
                ids = h.get_tensor(f"{p}.input_ids").tolist()
                lw = h.get_tensor(f"{p}.loss_weights").tolist()
                vis_shape = h.get_slice(f"{p}.visual_embeds").get_shape()
                n_vis_embeds = int(vis_shape[0]) if vis_shape else 0

                viols = lint_sample(
                    ids,
                    lw,
                    n_vis_embeds,
                    meta,
                    tok,
                    model_family=model_family,
                    max_seq_len=max_seq_len,
                )
                if viols:
                    samples_with_violations += 1
                    seen_codes = set()
                    for code, detail in viols:
                        if code in seen_codes:
                            continue
                        seen_codes.add(code)
                        viol_counts[code] += 1
                        ex_list = viol_examples.setdefault(code, [])
                        if len(ex_list) < max_examples:
                            ex_list.append(f"{meta.sample_id}: {detail}")

    return {
        "samples_checked": samples_checked,
        "samples_with_violations": samples_with_violations,
        "violation_counts": dict(viol_counts),
        "violation_examples": viol_examples,
    }


def lint_cache_dir(
    cache_dir: Path,
    *,
    tokenizer_path: Optional[Path] = None,
    workers: int = 4,
    max_seq_len: int = 16384,
    sample_per_shard: int = 0,
    max_examples: int = 3,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mf = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    ck = mf["cache_key"]
    vit_model_id = str(ck.get("vit_model_id") or "")
    model_family = infer_model_family_from_vit(vit_model_id)
    tok_path = infer_tokenizer_path(vit_model_id, tokenizer_path)
    shards_list = list(mf.get("shards") or [])
    eff_workers = max(1, min(int(workers), len(shards_list)))

    payloads = [
        {
            "cache_dir": str(cache_dir),
            "shards": [s for si, s in enumerate(shards_list) if (si % eff_workers) == r],
            "tokenizer_path": str(tok_path),
            "model_family": model_family,
            "max_seq_len": max_seq_len,
            "sample_per_shard": sample_per_shard,
            "max_examples": max_examples,
        }
        for r in range(eff_workers)
    ]

    if eff_workers == 1:
        results = [_worker_lint_shards(payloads[0])]
    elif executor is not None:
        results = list(executor.map(_worker_lint_shards, payloads))
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            results = list(ex.map(_worker_lint_shards, payloads))

    agg_counts = Counter()
    agg_examples: Dict[str, List[str]] = {}
    checked = 0
    bad_samples = 0
    for r in results:
        checked += int(r["samples_checked"])
        bad_samples += int(r["samples_with_violations"])
        agg_counts.update(r["violation_counts"])
        for code, exs in r["violation_examples"].items():
            dst = agg_examples.setdefault(code, [])
            for ex_item in exs:
                if len(dst) < max_examples:
                    dst.append(ex_item)

    return {
        "cache_dir": str(cache_dir),
        "bucket": str(mf.get("bucket", "")),
        "model_family": model_family,
        "total_manifest_samples": int(mf.get("total_samples", 0)),
        "samples_checked": checked,
        "samples_with_violations": bad_samples,
        "total_violations": int(sum(agg_counts.values())),
        "violation_counts": dict(sorted(agg_counts.items())),
        "violation_examples": agg_examples,
        "passed": bad_samples == 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def resolve_dirs_from_manifest(manifest_yaml: Path) -> List[Path]:
    data = yaml.safe_load(manifest_yaml.read_text(encoding="utf-8")) or {}
    dirs: List[Path] = []
    for key in ("cache_dirs", "train_cache_dirs", "caches", "datasets"):
        val = data.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    dirs.append(Path(item))
                elif isinstance(item, dict) and item.get("path"):
                    dirs.append(Path(str(item["path"])))
    if not dirs and isinstance(data.get("data"), dict):
        for item in data["data"].get("cache_dirs") or []:
            dirs.append(Path(str(item)))
    return dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="7-Invariant Hard Data Lint for Offline ViT Caches.")
    parser.add_argument("--cache-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--manifest", type=Path, default=None, help="Optional YAML config/manifest listing cache_dirs")
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--sample-per-shard", type=int, default=0, help="0 = full scan; >0 = fast stratified sample")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    dirs: List[Path] = list(args.cache_dirs)
    if args.manifest is not None:
        dirs.extend(resolve_dirs_from_manifest(args.manifest))
    if not dirs:
        parser.error("Provide at least one path via --cache-dirs or --manifest")

    reports: List[Dict[str, Any]] = []
    total_bad = 0
    total_viols = Counter()
    if args.workers > 1 and len(dirs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as shared_ex:
            for d in dirs:
                rep = lint_cache_dir(
                    d,
                    tokenizer_path=args.tokenizer_path,
                    workers=args.workers,
                    max_seq_len=args.max_seq_len,
                    sample_per_shard=args.sample_per_shard,
                    executor=shared_ex,
                )
                reports.append(rep)
                total_bad += int(rep["samples_with_violations"])
                total_viols.update(rep["violation_counts"])
    else:
        for d in dirs:
            rep = lint_cache_dir(
                d,
                tokenizer_path=args.tokenizer_path,
                workers=args.workers,
                max_seq_len=args.max_seq_len,
                sample_per_shard=args.sample_per_shard,
            )
            reports.append(rep)
            total_bad += int(rep["samples_with_violations"])
            total_viols.update(rep["violation_counts"])

    summary = {
        "passed": total_bad == 0,
        "num_caches": len(reports),
        "total_samples_checked": sum(int(r["samples_checked"]) for r in reports),
        "total_samples_with_violations": total_bad,
        "aggregate_violation_counts": dict(sorted(total_viols.items())),
        "caches": reports,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text, flush=True)
    sys.exit(0 if total_bad == 0 else 1)


if __name__ == "__main__":
    main()
