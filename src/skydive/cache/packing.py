"""16,384-token cu_seqlens-aware sequence packer, SFT-v1 think-drop transform, and mixed-batch sampler.

Enforces blueprint invariants (§6.1, §7.1):
- Strict ``cu_seqlens`` boundary tracking for ``fla`` ``chunk_gated_delta_rule`` and FlashAttention-2
  varlen attention isolation, plus explicit zeroing of cross-boundary loss targets.
- SFT-v1 online 30-50% random ``<think>...</think>`` -> ``<think>\\n\\n</think>`` drop that strictly
  EXEMPTS S3 scheduled interruption steps (and never drops spans containing visual tokens).
- Strict mixed-batch enforcement forbidding pure ``0.20``-weight S3-only microbatches at both
  the packed-bin level and the ``MixedS3BatchSampler`` level.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import struct
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import torch
from torch.utils.data import Dataset, Sampler

from skydive.cache.schema import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    CacheSampleMeta,
    CacheShardReader,
    CachedSample,
    ThinkSpan,
)

from skydive.protocol.tokens import VISION_END_ID, VISION_START_ID

# Native Qwen3.5 / Qwen4 `<think>` and `</think>` token IDs.
THINK_START_ID: int = 248068
THINK_END_ID: int = 248069
_QWEN4_NATIVE_EFFORTS = frozenset({"off", "low", "high", "xhigh"})
_NEWLINE_TOKEN_IDS = frozenset({198, 271})


def _is_span_s3_exempt(sample: CachedSample, span: ThinkSpan) -> bool:
    """Return True if a ThinkSpan must be exempt from SFT-v1 random think-drop."""
    if span.is_s3_exempt:
        return True
    # Check if any recorded S3 fork token lies inside or immediately adjacent to this think span
    for fork_idx in sample.meta.s3_fork_token_indices:
        if span.start <= fork_idx < span.end:
            return True
    # Defensive fallback: if the sample is explicitly marked S3 positive fork and NO span
    # has an explicit is_s3_exempt=True annotation, exempt all think spans in this sample so an
    # unannotated S3 positive interruption is never accidentally dropped.
    is_s3_pos = sample.meta.is_s3_fork or sample.meta.scenario_type.lower() in ("s3", "s3_fork_pos")
    if is_s3_pos and not any(s.is_s3_exempt for s in sample.meta.think_spans):
        return True
    return False


class ThinkDropTransform:
    """SFT-v1 online random ``<think>...</think>`` -> ``<think>\\n\\n</think>`` drop transform.

    Strictly exempts:
    - Any ``ThinkSpan`` with ``is_s3_exempt=True`` or containing an ``s3_fork_token_index``.
    - Any ``ThinkSpan`` in an S3 sample without explicit per-span exemption annotations.
    - Any ``ThinkSpan`` containing visual placeholder tokens (preserves ``visual_embeds`` parity).

    Also re-aligns pre-timestamp mod-4 alignment padding before any subsequent streaming visual
    tick (``<|vision_start|><|video_pad|>``) so every ``<|video_pad|>`` remains ``0 (mod 4)``
    with zero intervening tokens between ``<t.t seconds>``, ``<|vision_start|>``, and ``<|video_pad|>``,
    and preserves each dropped span's original ``loss_weights``.
    """

    def __init__(
        self,
        drop_prob: float = 0.40,
        empty_think_token_ids: Sequence[int] = (271,),  # Qwen tokenizer ID for "\n\n"
        pad_align_id: int = 198,  # Single-token newline "\n" for pre-timestamp mod-4 re-alignment
        seed: int = 42,
        effort_protected: bool = True,
        target_buckets: Sequence[str] | None = None,
    ) -> None:
        if not (0.0 <= drop_prob <= 1.0):
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}")
        self.drop_prob = float(drop_prob)
        self.empty_think_token_ids = [int(t) for t in empty_think_token_ids]
        self.pad_align_id = int(pad_align_id)
        self.seed = int(seed)
        self.effort_protected = bool(effort_protected)
        self.target_buckets: frozenset[str] | None = (
            frozenset(str(b) for b in target_buckets) if target_buckets else None
        )

    def applies_to_meta(self, meta: CacheSampleMeta) -> bool:
        """Return True iff this sample is eligible for online 0-CoT think-drop."""
        if self.drop_prob <= 0.0 or not meta.think_spans:
            return False
        if self.target_buckets is not None and meta.bucket not in self.target_buckets:
            return False
        if self.effort_protected:
            extra = meta.extra or {}
            if bool(extra.get("disable_think_drop", False)):
                return False
            if str(extra.get("model_family", "")).lower() == "qwen4":
                return False
            eff = extra.get("reasoning_effort")
            if eff in _QWEN4_NATIVE_EFFORTS:
                return False
            # Without explicit bucket scoping, preserve legacy shield on any reasoning_effort tag;
            # with explicit `target_buckets`, Qwen3.5 binary markers (`None` / `binary_on` / `binary_off`)
            # are eligible while Qwen4 4-tier effort levels above remain strictly shielded.
            if self.target_buckets is None and eff is not None:
                return False
        return True

    @staticmethod
    def _is_meta_span_s3_exempt(meta: CacheSampleMeta, span: ThinkSpan) -> bool:
        if span.is_s3_exempt:
            return True
        for fork_idx in meta.s3_fork_token_indices:
            if span.start <= fork_idx < span.end:
                return True
        is_s3_pos = meta.is_s3_fork or meta.scenario_type.lower() in ("s3", "s3_fork_pos")
        if is_s3_pos and not any(s.is_s3_exempt for s in meta.think_spans):
            return True
        return False

    def _plan_edits(
        self,
        input_ids: torch.Tensor,
        loss_weights: torch.Tensor,
        meta: CacheSampleMeta,
        *,
        rng: random.Random | None = None,
        sample_seed: int | None = None,
    ) -> tuple[
        list[ThinkSpan],
        list[tuple[int, int, ThinkSpan, float]],
        list[tuple[int, int, torch.Tensor, torch.Tensor, bool]],
    ]:
        local_rng = rng if rng is not None else random.Random(
            self.seed if sample_seed is None else sample_seed
        )
        seq_len = int(input_ids.shape[0])
        sorted_spans = sorted(meta.think_spans, key=lambda s: (s.start, s.end))
        vis_mask = (input_ids == VIDEO_TOKEN_ID) | (input_ids == IMAGE_TOKEN_ID)
        ids_list = input_ids.tolist()
        lw_list = loss_weights.tolist()

        # Decide which think spans to drop: (replace_start, replace_end, span, span_weight)
        drop_edits: list[tuple[int, int, ThinkSpan, float]] = []
        last_end = 0
        for span in sorted_spans:
            if span.start < last_end or span.end > seq_len:
                continue
            last_end = span.end
            if self._is_meta_span_s3_exempt(meta, span):
                continue
            c_start = span.content_start if span.content_start is not None else (span.start + 1)
            c_end = span.content_end if span.content_end is not None else (span.end - 1)
            if c_start > c_end or c_start < span.start or c_end > span.end:
                continue
            # When Qwen3.5 <think>\n<body>\n</think> wraps `content_start..content_end` with
            # single-token `\n` padding inside `<think>`/`</think>`, replace the full interior
            # `[span.start + 1 : span.end - 1]` with `empty_think_token_ids` (`[271]` = `\n\n`)
            # so dropped spans match canonical `[<think>, \n\n, </think>]` (never 4 newlines!).
            rep_start, rep_end = c_start, c_end
            if (
                span.end - span.start >= 2
                and ids_list[span.start] == THINK_START_ID
                and ids_list[span.end - 1] == THINK_END_ID
                and (rep_start > span.start + 1 or rep_end < span.end - 1)
                and all(tid in _NEWLINE_TOKEN_IDS for tid in ids_list[span.start + 1 : rep_start])
                and all(tid in _NEWLINE_TOKEN_IDS for tid in ids_list[rep_end : span.end - 1])
            ):
                rep_start = span.start + 1
                rep_end = span.end - 1
            # Never drop a span that contains visual placeholders
            if rep_end > rep_start and bool(vis_mask[rep_start:rep_end].any().item()):
                continue
            if local_rng.random() < self.drop_prob:
                if rep_end > rep_start:
                    span_w = float(loss_weights[rep_start:rep_end].max().item())
                else:
                    span_w = float(loss_weights[span.start].item())
                drop_edits.append((rep_start, rep_end, span, span_w))

        if not drop_edits:
            return sorted_spans, [], []

        empty_ids = torch.tensor(self.empty_think_token_ids, dtype=torch.int64)
        empty_len = int(empty_ids.shape[0])

        vis_starts = [
            i
            for i in range(seq_len - 1)
            if ids_list[i] == VISION_START_ID and ids_list[i + 1] == VIDEO_TOKEN_ID
        ]

        unified_edits: list[tuple[int, int, torch.Tensor, torch.Tensor, bool]] = []
        d_ptr = 0
        v_ptr = 0
        cum_delta = 0  # old_len - new_len
        min_safe_boundary = 0

        while d_ptr < len(drop_edits) or v_ptr < len(vis_starts):
            next_d = drop_edits[d_ptr][0] if d_ptr < len(drop_edits) else seq_len + 1
            next_v = vis_starts[v_ptr] if v_ptr < len(vis_starts) else seq_len + 1

            if next_d <= next_v:
                rep_start, rep_end, span, span_w = drop_edits[d_ptr]
                d_ptr += 1
                repl_w = torch.full((empty_len,), span_w, dtype=torch.float32)
                unified_edits.append((rep_start, rep_end, empty_ids, repl_w, True))
                cum_delta += (rep_end - rep_start) - empty_len
                min_safe_boundary = max(min_safe_boundary, span.end)
            else:
                vs = vis_starts[v_ptr]
                v_ptr += 1
                proj_vid = (vs + 1) - cum_delta
                if proj_vid % 4 != 0:
                    tick_start = vs
                    while (
                        tick_start > min_safe_boundary
                        and lw_list[tick_start - 1] == 0.0
                        and ids_list[tick_start - 1] != VISION_END_ID
                    ):
                        tick_start -= 1
                    existing_p = 0
                    while (
                        existing_p < 3
                        and tick_start + existing_p < vs
                        and ids_list[tick_start + existing_p] == self.pad_align_id
                    ):
                        existing_p += 1
                    adj = (-proj_vid) % 4
                    new_p = (existing_p + adj) % 4
                    pad_ids = torch.full((new_p,), self.pad_align_id, dtype=torch.int64)
                    pad_w = torch.zeros(new_p, dtype=torch.float32)
                    unified_edits.append((tick_start, tick_start + existing_p, pad_ids, pad_w, False))
                    cum_delta += existing_p - new_p
                min_safe_boundary = max(min_safe_boundary, vs + 2)

        return sorted_spans, drop_edits, unified_edits

    def transform_ids_and_weights(
        self,
        input_ids: torch.Tensor,
        loss_weights: torch.Tensor,
        meta: CacheSampleMeta,
        *,
        rng: random.Random | None = None,
        sample_seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CacheSampleMeta]:
        """Lightweight zero-visual-I/O equivalent of ``__call__`` for fast global weight stats."""
        if not self.applies_to_meta(meta):
            return input_ids, loss_weights, meta
        _, _, unified_edits = self._plan_edits(
            input_ids, loss_weights, meta, rng=rng, sample_seed=sample_seed
        )
        if not unified_edits:
            return input_ids, loss_weights, meta
        seq_len = int(input_ids.shape[0])
        new_id_chunks: list[torch.Tensor] = []
        new_w_chunks: list[torch.Tensor] = []
        cursor = 0
        for e_start, e_end, repl_ids, repl_w, _ in unified_edits:
            if e_start > cursor:
                new_id_chunks.append(input_ids[cursor:e_start])
                new_w_chunks.append(loss_weights[cursor:e_start])
            if int(repl_ids.shape[0]) > 0:
                new_id_chunks.append(repl_ids.clone())
                new_w_chunks.append(repl_w.clone())
            cursor = e_end
        if cursor < seq_len:
            new_id_chunks.append(input_ids[cursor:])
            new_w_chunks.append(loss_weights[cursor:])
        new_ids = torch.cat(new_id_chunks, dim=0)
        new_lw = torch.cat(new_w_chunks, dim=0)
        if not meta.s3_fork_token_indices:
            return new_ids, new_lw, meta

        def _map_index(old_idx: int) -> int:
            shift = 0
            for e_start, e_end, repl_ids, _, _ in unified_edits:
                r_len = int(repl_ids.shape[0])
                if old_idx >= e_end:
                    shift += (e_end - e_start) - r_len
                elif old_idx > e_start:
                    return e_start - shift
            return old_idx - shift

        new_meta = copy.copy(meta)
        new_meta.s3_fork_token_indices = [_map_index(i) for i in meta.s3_fork_token_indices]
        return new_ids, new_lw, new_meta

    def __call__(
        self,
        sample: CachedSample,
        *,
        rng: random.Random | None = None,
        sample_seed: int | None = None,
    ) -> CachedSample:
        if not self.applies_to_meta(sample.meta):
            return sample

        sorted_spans, drop_edits, unified_edits = self._plan_edits(
            sample.input_ids, sample.loss_weights, sample.meta, rng=rng, sample_seed=sample_seed
        )
        if not unified_edits:
            return sample

        seq_len = int(sample.input_ids.shape[0])
        empty_len = len(self.empty_think_token_ids)

        # Apply unified edits left-to-right, shifting position_ids cleanly
        new_input_chunks: list[torch.Tensor] = []
        new_ple_chunks: list[torch.Tensor] = []
        new_weight_chunks: list[torch.Tensor] = []
        new_pos_chunks: list[torch.Tensor] = []

        cursor = 0
        running_delta = 0

        for e_start, e_end, repl_ids, repl_w, _ in unified_edits:
            if e_start > cursor:
                new_input_chunks.append(sample.input_ids[cursor:e_start])
                new_ple_chunks.append(sample.ple_input_ids[cursor:e_start])
                new_weight_chunks.append(sample.loss_weights[cursor:e_start])
                pos_slice = sample.position_ids[:, cursor:e_start].clone()
                if running_delta != 0:
                    pos_slice -= running_delta
                new_pos_chunks.append(pos_slice)

            repl_len = int(repl_ids.shape[0])
            if repl_len > 0:
                new_input_chunks.append(repl_ids.clone())
                new_ple_chunks.append(repl_ids.clone())
                new_weight_chunks.append(repl_w.clone())
                if new_pos_chunks:
                    prev_pos = new_pos_chunks[-1][:, -1]
                    base_1d = int(prev_pos[0].item()) + 1
                    base_s = int(prev_pos[1:].max().item()) + 1
                else:
                    base_1d = 0
                    base_s = 0
                offsets = torch.arange(repl_len, dtype=torch.int64)
                emp_pos = torch.stack(
                    [base_1d + offsets, base_s + offsets, base_s + offsets, base_s + offsets],
                    dim=0,
                )
                new_pos_chunks.append(emp_pos)

            running_delta += (e_end - e_start) - repl_len
            cursor = e_end

        if cursor < seq_len:
            new_input_chunks.append(sample.input_ids[cursor:])
            new_ple_chunks.append(sample.ple_input_ids[cursor:])
            new_weight_chunks.append(sample.loss_weights[cursor:])
            pos_tail = sample.position_ids[:, cursor:].clone()
            if running_delta != 0:
                pos_tail -= running_delta
            new_pos_chunks.append(pos_tail)

        new_input_ids = torch.cat(new_input_chunks, dim=0)
        new_ple_ids = torch.cat(new_ple_chunks, dim=0)
        new_loss_weights = torch.cat(new_weight_chunks, dim=0)
        new_position_ids = torch.cat(new_pos_chunks, dim=1)

        # Shift metadata indices cleanly across all unified edits
        def _map_index(old_idx: int) -> int:
            shift = 0
            for e_start, e_end, repl_ids, _, _ in unified_edits:
                r_len = int(repl_ids.shape[0])
                if old_idx >= e_end:
                    shift += (e_end - e_start) - r_len
                elif old_idx > e_start:
                    return e_start - shift
            return old_idx - shift

        dropped_by_span = {(sp.start, sp.end): (rs, re_) for rs, re_, sp, _ in drop_edits}
        new_spans: list[ThinkSpan] = []
        for span in sorted_spans:
            new_s = _map_index(span.start)
            new_e = _map_index(span.end)
            if (span.start, span.end) in dropped_by_span:
                rs, _ = dropped_by_span[(span.start, span.end)]
                new_cs = _map_index(rs)
                new_ce = new_cs + empty_len
            else:
                c_start = span.content_start if span.content_start is not None else (span.start + 1)
                c_end = span.content_end if span.content_end is not None else (span.end - 1)
                new_cs = _map_index(c_start) if span.content_start is not None else None
                new_ce = _map_index(c_end) if span.content_end is not None else None
            new_spans.append(
                ThinkSpan(
                    start=new_s,
                    end=new_e,
                    step_idx=span.step_idx,
                    is_s3_exempt=span.is_s3_exempt,
                    content_start=new_cs,
                    content_end=new_ce,
                )
            )

        new_meta = copy.deepcopy(sample.meta)
        new_meta.think_spans = new_spans
        new_meta.s3_fork_token_indices = [_map_index(i) for i in sample.meta.s3_fork_token_indices]
        new_meta.seq_len = int(new_input_ids.shape[0])
        new_meta.num_valid_tokens = int((new_loss_weights > 0.0).sum().item())
        new_meta.sum_loss_weights = float(new_loss_weights.sum().item())

        return CachedSample(
            visual_embeds=sample.visual_embeds,
            quad_coords=sample.quad_coords,
            input_ids=new_input_ids,
            position_ids=new_position_ids,
            loss_weights=new_loss_weights,
            ple_input_ids=new_ple_ids,
            meta=new_meta,
        )


@dataclass
class PackedBin:
    """Plan describing which dataset indices are packed into one <=16,384-token sequence."""

    sample_indices: list[int] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    total_len: int = 0
    has_s3: bool = False
    has_regular: bool = False
    s3_tokens: int = 0
    regular_tokens: int = 0

    @property
    def cu_seqlens(self) -> list[int]:
        out = [0]
        acc = 0
        for length in self.lengths:
            acc += length
            out.append(acc)
        return out

    @property
    def is_pure_s3(self) -> bool:
        return self.has_s3 and not self.has_regular


@dataclass
class PackedSequence:
    """Concrete packed tensors ready for Collator -> ms-swift / fla / FlashAttention-2."""

    input_ids: torch.Tensor  # [L_pack], int64
    position_ids: torch.Tensor  # [4, L_pack], int64
    loss_weights: torch.Tensor  # [L_pack], float32
    ple_input_ids: torch.Tensor  # [L_pack], int64
    visual_embeds: torch.Tensor  # [N_vis_total, D_llm], bfloat16
    quad_coords: torch.Tensor  # [N_quads_total, 2], int32
    cu_seqlens: torch.Tensor  # [num_seqs + 1], int32
    max_seqlen: int
    has_s3: bool
    has_regular: bool
    sample_ids: list[str]
    buckets: list[str]
    s3_fork_mask: torch.Tensor | None = None  # [L_pack], bool (exact S3 fork token positions)
    truncated_samples: int = 0
    truncated_tokens: int = 0


def _snap_visual_safe_len(input_ids: torch.Tensor, max_len: int) -> int:
    """Snap `max_len` backward to avoid slicing mid-<|vision_start|>...<|vision_end|> or breaking mod-4 video quads."""
    L = min(int(input_ids.shape[0]), int(max_len))
    if L >= int(input_ids.shape[0]) or L <= 0:
        return max(0, L)
    prefix_ids = input_ids[:L]
    vs_pos = torch.nonzero(prefix_ids == VISION_START_ID, as_tuple=False).flatten()
    ve_pos = torch.nonzero(prefix_ids == VISION_END_ID, as_tuple=False).flatten()
    if int(vs_pos.numel()) > int(ve_pos.numel()):
        snap_l = int(vs_pos[int(ve_pos.numel())].item())
        if snap_l > 0:
            L = snap_l
    while L > 0:
        pref_chk = input_ids[:L]
        n_vp_chk = int((pref_chk == VIDEO_TOKEN_ID).sum().item())
        if n_vp_chk % 4 == 0:
            break
        vs_chk = torch.nonzero(pref_chk == VISION_START_ID, as_tuple=False).flatten()
        if int(vs_chk.numel()) == 0:
            break
        snap_l = int(vs_chk[-1].item())
        if snap_l <= 0 or snap_l >= L:
            break
        L = snap_l
    return L


def pack_samples(
    samples: Sequence[CachedSample],
    *,
    max_seq_len: int = 16384,
    truncate_oversized: bool = False,
    sample_max_lens: Sequence[int] | None = None,
    forbid_b2r_positive_say_truncation: bool = True,
    forbid_supervised_action_truncation: bool = False,
    say_start_token_id: int | None = None,
    act_start_token_id: int | None = None,
) -> PackedSequence:
    """Concatenate one or more CachedSample objects into a cu_seqlens-isolated PackedSequence.

    Explicitly zeroes ``loss_weights`` at the start of every packed sub-sequence so causal
    next-token cross-entropy can never leak across packed sample boundaries.
    """
    if not samples:
        raise ValueError("pack_samples requires at least one CachedSample")

    input_chunks: list[torch.Tensor] = []
    pos_chunks: list[torch.Tensor] = []
    weight_chunks: list[torch.Tensor] = []
    ple_chunks: list[torch.Tensor] = []
    vis_chunks: list[torch.Tensor] = []
    coord_chunks: list[torch.Tensor] = []
    s3_mask_chunks: list[torch.Tensor] = []
    cu = [0]
    max_sub_len = 0
    has_s3 = False
    has_regular = False
    sample_ids: list[str] = []
    buckets: list[str] = []
    truncated_samples = 0
    truncated_tokens = 0

    d_llm = int(samples[0].visual_embeds.shape[1])
    total_len = 0

    for idx_s, sample in enumerate(samples):
        L_orig = int(sample.input_ids.shape[0])
        L = L_orig
        planned_cap = (
            int(sample_max_lens[idx_s])
            if (sample_max_lens is not None and idx_s < len(sample_max_lens))
            else None
        )
        need_trunc = (planned_cap is not None and L > planned_cap) or (total_len + L > max_seq_len)
        if need_trunc:
            if not truncate_oversized or (planned_cap is None and total_len > 0):
                raise ValueError(
                    f"Packed length {total_len + L} exceeds max_seq_len={max_seq_len}"
                )
            # Oversized sample truncation preserving visual slot parity & reserved bin budget
            budget = max_seq_len - total_len
            if planned_cap is not None:
                budget = min(budget, planned_cap)
            if budget <= 0:
                raise ValueError(
                    f"Packed length {total_len + L} exceeds max_seq_len={max_seq_len} (no budget left)"
                )
            L = min(L, budget)
            if L < L_orig:
                # Snap L backward to avoid slicing mid-<|vision_start|>...<|video_pad|>/<|image_pad|>...<|vision_end|>!
                # Guarantees balanced vision markers (n_vs == n_ve) and intact 1x4 video quad spans (n_vp % 4 == 0).
                L = _snap_visual_safe_len(sample.input_ids, L)
                truncated_samples += 1
                truncated_tokens += L_orig - L
                # P0-N2 guard: NEVER silently drop supervised <|say|> (which turns a B2R positive
                # into a pure-<|wait|> negative!), and optionally forbid dropping <|act|> too!
                tail_ids = sample.input_ids[L:]
                tail_sup = sample.loss_weights[L:] > 0.0
                if bool(tail_sup.any().item()):
                    say_id = int(say_start_token_id) if say_start_token_id is not None else 248077
                    act_id = int(act_start_token_id) if act_start_token_id is not None else 248079
                    dropped_say = int(((tail_ids == say_id) & tail_sup).sum().item())
                    dropped_act = int(((tail_ids == act_id) & tail_sup).sum().item())
                    if forbid_b2r_positive_say_truncation and dropped_say > 0:
                        raise ValueError(
                            f"P0-N2 guard: tail truncation of sample {sample.meta.sample_id!r} "
                            f"(bucket={sample.meta.bucket!r}, len={L_orig} -> {L}) would drop "
                            f"{dropped_say} supervised <|say|> token(s) (id={say_id}), silently "
                            f"turning a positive proactive sample into a wait-only negative!"
                        )
                    if forbid_supervised_action_truncation and (dropped_say > 0 or dropped_act > 0):
                        raise ValueError(
                            f"P0-N2 guard: tail truncation of sample {sample.meta.sample_id!r} "
                            f"(bucket={sample.meta.bucket!r}, len={L_orig} -> {L}) would drop "
                            f"supervised action/say tokens (say={dropped_say}, act={dropped_act})!"
                        )
            inp = sample.input_ids[:L]
            pos = sample.position_ids[:, :L]
            lw = sample.loss_weights[:L].clone()
            ple = sample.ple_input_ids[:L]
            n_vis_keep = int(((inp == VIDEO_TOKEN_ID) | (inp == IMAGE_TOKEN_ID)).sum().item())
            vis = sample.visual_embeds[:n_vis_keep]
            n_quads_keep = min(int(sample.quad_coords.shape[0]), math.ceil(n_vis_keep / 4))
            coords = sample.quad_coords[:n_quads_keep]
        else:
            inp = sample.input_ids
            pos = sample.position_ids
            lw = sample.loss_weights.clone()
            ple = sample.ple_input_ids
            vis = sample.visual_embeds
            coords = sample.quad_coords

        # Zero boundary start token weight to guarantee zero cross-sample CE leakage
        lw[0] = 0.0

        s3_m = torch.zeros(L, dtype=torch.bool)
        for fi in sample.meta.s3_fork_token_indices:
            if 0 < int(fi) < L:
                s3_m[int(fi)] = True

        input_chunks.append(inp)
        pos_chunks.append(pos)
        weight_chunks.append(lw)
        ple_chunks.append(ple)
        s3_mask_chunks.append(s3_m)
        if vis.shape[0] > 0:
            vis_chunks.append(vis)
        if coords.shape[0] > 0:
            coord_chunks.append(coords)

        total_len += L
        cu.append(total_len)
        max_sub_len = max(max_sub_len, L)
        sample_ids.append(sample.meta.sample_id)
        buckets.append(sample.meta.bucket)
        if sample.meta.has_s3_downweighted_tokens or sample.meta.is_s3_fork:
            has_s3 = True
        else:
            has_regular = True

    visual_embeds = (
        torch.cat(vis_chunks, dim=0)
        if vis_chunks
        else torch.empty((0, d_llm), dtype=torch.bfloat16)
    )
    quad_coords = (
        torch.cat(coord_chunks, dim=0)
        if coord_chunks
        else torch.empty((0, 2), dtype=torch.int32)
    )

    return PackedSequence(
        input_ids=torch.cat(input_chunks, dim=0),
        position_ids=torch.cat(pos_chunks, dim=1),
        loss_weights=torch.cat(weight_chunks, dim=0),
        ple_input_ids=torch.cat(ple_chunks, dim=0),
        visual_embeds=visual_embeds,
        quad_coords=quad_coords,
        cu_seqlens=torch.tensor(cu, dtype=torch.int32),
        max_seqlen=max_sub_len,
        has_s3=has_s3,
        has_regular=has_regular,
        sample_ids=sample_ids,
        buckets=buckets,
        s3_fork_mask=torch.cat(s3_mask_chunks, dim=0),
        truncated_samples=truncated_samples,
        truncated_tokens=truncated_tokens,
    )


class SequencePacker:
    """Packs variable-length samples into <=16,384-token bins while forbidding pure S3 bins.

    Algorithm:
    1. Partition indices into S3 (containing 0.20-weighted fork tokens) and regular (1.0-weight).
    2. First place regular samples into bins using First-Fit-Decreasing (with optional shuffling
       before grouping for epoch diversity).
    3. Place S3 samples ONLY into bins that already contain at least one regular sample (respecting
       ``max_s3_fraction_per_bin``), or pair leftover S3 samples with regular samples by splitting/
       rebalancing regular samples across bins so NO pure S3 bin is ever emitted when
       ``forbid_pure_s3_bins=True``.
    """

    def __init__(
        self,
        max_seq_len: int = 16384,
        *,
        forbid_pure_s3_bins: bool = True,
        max_s3_fraction_per_bin: float = 0.50,
    ) -> None:
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if not (0.0 < max_s3_fraction_per_bin <= 1.0):
            raise ValueError(
                f"max_s3_fraction_per_bin must be in (0, 1], got {max_s3_fraction_per_bin}"
            )
        self.max_seq_len = int(max_seq_len)
        self.forbid_pure_s3_bins = bool(forbid_pure_s3_bins)
        self.max_s3_fraction_per_bin = float(max_s3_fraction_per_bin)

    def pack_metadata(
        self,
        metas: Sequence[CacheSampleMeta],
        *,
        seed: int = 42,
        shuffle: bool = True,
    ) -> list[PackedBin]:
        if not metas:
            return []

        rng = random.Random(seed)
        s3_items: list[tuple[int, int]] = []
        reg_items: list[tuple[int, int]] = []

        for idx, meta in enumerate(metas):
            length = min(int(meta.seq_len), self.max_seq_len)
            if length <= 0:
                raise ValueError(f"Sample {meta.sample_id!r} has non-positive seq_len={meta.seq_len}")
            is_s3 = bool(meta.has_s3_downweighted_tokens or meta.is_s3_fork)
            if is_s3:
                s3_items.append((idx, length))
            else:
                reg_items.append((idx, length))

        if s3_items and not reg_items and self.forbid_pure_s3_bins:
            raise ValueError(
                "Cannot pack S3 samples with zero regular (1.0-weight) samples when "
                "forbid_pure_s3_bins=True: pure 0.20-weight S3 microbatches are strictly forbidden."
            )

        # Ensure oversized S3 samples (e.g. >16K long-horizon R3 chained sessions) leave
        # guaranteed room for a regular 1.0-weight anchor inside the <=max_seq_len bin.
        if s3_items and reg_items and self.forbid_pure_s3_bins:
            sorted_reg_lens = sorted(l for _, l in reg_items)
            anchor_reserve = sorted_reg_lens[min(len(sorted_reg_lens) - 1, len(s3_items) - 1)]
            if anchor_reserve < self.max_seq_len:
                max_s3_single = self.max_seq_len - anchor_reserve
                s3_items = [(idx, min(l, max_s3_single)) for idx, l in s3_items]

        if shuffle:
            rng.shuffle(reg_items)
            rng.shuffle(s3_items)
        else:
            reg_items.sort(key=lambda x: x[1], reverse=True)
            s3_items.sort(key=lambda x: x[1], reverse=True)

        bins: list[PackedBin] = []

        # Step 1: If we have S3 samples, create dedicated mixed bins anchored by one regular sample
        # each whenever S3 samples need guaranteed room alongside regular samples.
        # Uses O(N) capacity-bucketed packing (<=65 buckets) so >1M-sample manifests pack in <1s.
        max_s3_tok = int(math.floor(self.max_seq_len * self.max_s3_fraction_per_bin))
        bucket_w = max(1, self.max_seq_len // 64)
        num_buckets = (self.max_seq_len // bucket_w) + 1

        # Sort S3 descending for clean bin fitting
        s3_sorted = sorted(s3_items, key=lambda x: x[1], reverse=True)
        reg_pool = list(reg_items)

        # First place all S3 items into bins via O(N) S3-headroom bucketing
        s3_open_buckets: list[list[PackedBin]] = [[] for _ in range(num_buckets)]
        s3_closed_bins: list[PackedBin] = []
        for idx, length in s3_sorted:
            chosen: PackedBin | None = None
            if length <= max_s3_tok:
                k_tight = min(num_buckets - 1, length // bucket_w)
                tb = s3_open_buckets[k_tight]
                for probe in range(len(tb) - 1, max(-1, len(tb) - 9), -1):
                    cand = tb[probe]
                    if (
                        cand.total_len + length <= self.max_seq_len
                        and cand.s3_tokens + length <= max_s3_tok
                    ):
                        chosen = tb.pop(probe)
                        break
                if chosen is None:
                    k_guar = (length + bucket_w - 1) // bucket_w
                    for k in range(k_guar, num_buckets):
                        if s3_open_buckets[k]:
                            chosen = s3_open_buckets[k].pop()
                            break
            if chosen is not None:
                chosen.sample_indices.append(idx)
                chosen.lengths.append(length)
                chosen.total_len += length
                chosen.has_s3 = True
                chosen.s3_tokens += length
                b = chosen
            else:
                b = PackedBin(
                    sample_indices=[idx],
                    lengths=[length],
                    total_len=length,
                    has_s3=True,
                    has_regular=False,
                    s3_tokens=length,
                    regular_tokens=0,
                )
            s3_rem = min(self.max_seq_len - b.total_len, max_s3_tok - b.s3_tokens)
            if s3_rem > 0:
                s3_open_buckets[min(num_buckets - 1, s3_rem // bucket_w)].append(b)
            else:
                s3_closed_bins.append(b)

        s3_bins: list[PackedBin] = s3_closed_bins
        for bk in s3_open_buckets:
            s3_bins.extend(bk)

        # Anchor every S3 bin with at least one regular sample in O(N) via length buckets
        if s3_bins and self.forbid_pure_s3_bins:
            reg_len_buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(num_buckets)]
            for pos, (r_idx, r_len) in enumerate(reg_pool):
                reg_len_buckets[min(num_buckets - 1, r_len // bucket_w)].append((pos, r_idx, r_len))
            # Sort each bucket descending by r_len so shortest fitting sample is at [-1] (O(1) pop)
            for bk_reg in reg_len_buckets:
                if len(bk_reg) > 1:
                    bk_reg.sort(key=lambda t: t[2], reverse=True)

            used_reg_positions: set[int] = set()
            for b in s3_bins:
                remaining = self.max_seq_len - b.total_len
                max_k = min(num_buckets - 1, remaining // bucket_w)
                picked: tuple[int, int, int] | None = None
                for k in range(0, max_k + 1):
                    bk_reg = reg_len_buckets[k]
                    if bk_reg and bk_reg[-1][2] <= remaining:
                        picked = bk_reg.pop()
                        break
                if picked is None:
                    if len(b.sample_indices) > 1:
                        raise ValueError(
                            f"Unable to fit any regular sample into S3 bin of length {b.total_len} "
                            f"(max_seq_len={self.max_seq_len}); reduce S3 sample lengths or increase max_seq_len."
                        )
                    raise ValueError(
                        f"S3 sample length {b.total_len} leaves only {remaining} tokens, "
                        f"smaller than shortest regular sample; cannot form mixed S3+regular bin."
                    )
                pos, r_idx, r_len = picked
                used_reg_positions.add(pos)
                b.sample_indices.append(r_idx)
                b.lengths.append(r_len)
                b.total_len += r_len
                b.has_regular = True
                b.regular_tokens += r_len

            reg_pool = [item for pos, item in enumerate(reg_pool) if pos not in used_reg_positions]

        bins.extend(s3_bins)

        # Step 2: Pack remaining regular samples via O(N) capacity-bucketed Best-Fit (<=65 buckets)
        if reg_pool:
            min_reg_len = min(l for _, l in reg_pool)
            open_buckets: list[list[PackedBin]] = [[] for _ in range(num_buckets)]
            closed_bins: list[PackedBin] = []
            for b in bins:
                rem = self.max_seq_len - b.total_len
                if rem >= min_reg_len:
                    open_buckets[min(num_buckets - 1, rem // bucket_w)].append(b)
                else:
                    closed_bins.append(b)

            for r_idx, r_len in reg_pool:
                chosen_reg: PackedBin | None = None
                k_tight = min(num_buckets - 1, r_len // bucket_w)
                tb = open_buckets[k_tight]
                for probe in range(len(tb) - 1, max(-1, len(tb) - 9), -1):
                    if tb[probe].total_len + r_len <= self.max_seq_len:
                        chosen_reg = tb.pop(probe)
                        break
                if chosen_reg is None:
                    k_guar = (r_len + bucket_w - 1) // bucket_w
                    for k in range(k_guar, num_buckets):
                        if open_buckets[k]:
                            chosen_reg = open_buckets[k].pop()
                            break
                if chosen_reg is not None:
                    chosen_reg.sample_indices.append(r_idx)
                    chosen_reg.lengths.append(r_len)
                    chosen_reg.total_len += r_len
                    chosen_reg.has_regular = True
                    chosen_reg.regular_tokens += r_len
                    rem = self.max_seq_len - chosen_reg.total_len
                    if rem >= min_reg_len:
                        open_buckets[min(num_buckets - 1, rem // bucket_w)].append(chosen_reg)
                    else:
                        closed_bins.append(chosen_reg)
                else:
                    nb = PackedBin(
                        sample_indices=[r_idx],
                        lengths=[r_len],
                        total_len=r_len,
                        has_s3=False,
                        has_regular=True,
                        s3_tokens=0,
                        regular_tokens=r_len,
                    )
                    rem = self.max_seq_len - nb.total_len
                    if rem >= min_reg_len:
                        open_buckets[min(num_buckets - 1, rem // bucket_w)].append(nb)
                    else:
                        closed_bins.append(nb)

            bins = closed_bins
            for bk in open_buckets:
                bins.extend(bk)

        # Final strict assertion
        if self.forbid_pure_s3_bins:
            for b in bins:
                if b.is_pure_s3:
                    raise RuntimeError("Internal invariant failure: pure S3 packed bin constructed")

        # Shuffle internal sample order inside each bin so S3 isn't always first, and shuffle bin order
        if shuffle:
            for b in bins:
                paired = list(zip(b.sample_indices, b.lengths))
                rng.shuffle(paired)
                b.sample_indices = [p[0] for p in paired]
                b.lengths = [p[1] for p in paired]
            rng.shuffle(bins)

        return bins


class MixedS3BatchSampler(Sampler[list[int]]):
    """Batch sampler that strictly forbids pure ``0.20``-weight S3-only microbatches.

    Every yielded batch is guaranteed to contain at least ``min_regular_per_batch`` regular
    (1.0-weight) items whenever any S3 item is present. Supports distributed DDP/FSDP2 sharding.
    """

    def __init__(
        self,
        is_s3_flags: Sequence[bool],
        batch_size: int,
        *,
        is_pure_s3_flags: Sequence[bool] | None = None,
        min_regular_per_batch: int = 1,
        max_s3_per_batch: int | None = None,
        drop_last: bool = False,
        seed: int = 42,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_replicas <= 0 or not (0 <= rank < num_replicas):
            raise ValueError(f"Invalid distributed params: rank={rank}, num_replicas={num_replicas}")

        self.is_s3_flags = [bool(x) for x in is_s3_flags]
        self.is_pure_s3_flags = (
            [bool(x) for x in is_pure_s3_flags]
            if is_pure_s3_flags is not None
            else list(self.is_s3_flags)
        )
        if len(self.is_pure_s3_flags) != len(self.is_s3_flags):
            raise ValueError("is_pure_s3_flags must match length of is_s3_flags")

        self.batch_size = int(batch_size)
        self.min_regular_per_batch = int(min_regular_per_batch)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.epoch = 0

        self._pure_s3_indices = [i for i, f in enumerate(self.is_pure_s3_flags) if f]
        self._regular_or_mixed_indices = [i for i, f in enumerate(self.is_pure_s3_flags) if not f]

        if self._pure_s3_indices:
            if self.batch_size == 1:
                raise ValueError(
                    "Pure S3 items cannot be sampled with batch_size=1 without forming a pure "
                    "0.20-weight microbatch. Use SequencePacker (forbid_pure_s3_bins=True) or "
                    "batch_size >= 2."
                )
            if self.min_regular_per_batch < 1 or self.min_regular_per_batch >= self.batch_size:
                raise ValueError(
                    f"min_regular_per_batch must be in [1, {self.batch_size - 1}], "
                    f"got {self.min_regular_per_batch}"
                )
            if not self._regular_or_mixed_indices:
                raise ValueError(
                    "Cannot form mixed batches: dataset contains pure S3 items and zero regular items."
                )

        default_max_s3 = max(1, self.batch_size - self.min_regular_per_batch) if self.batch_size > 1 else 0
        self.max_s3_per_batch = (
            default_max_s3 if max_s3_per_batch is None else min(int(max_s3_per_batch), default_max_s3)
        )
        if self._pure_s3_indices and self.max_s3_per_batch <= 0:
            raise ValueError("max_s3_per_batch must be >= 1 when pure S3 items are present")

        self._cached_batches = self._build_batches(epoch=0)

    def set_epoch(
        self,
        epoch: int,
        *,
        is_s3_flags: Sequence[bool] | None = None,
        is_pure_s3_flags: Sequence[bool] | None = None,
    ) -> None:
        self.epoch = int(epoch)
        if is_s3_flags is not None:
            self.is_s3_flags = [bool(x) for x in is_s3_flags]
            self.is_pure_s3_flags = (
                [bool(x) for x in is_pure_s3_flags]
                if is_pure_s3_flags is not None
                else list(self.is_s3_flags)
            )
            if len(self.is_pure_s3_flags) != len(self.is_s3_flags):
                raise ValueError("is_pure_s3_flags must match length of is_s3_flags")
            self._pure_s3_indices = [i for i, f in enumerate(self.is_pure_s3_flags) if f]
            self._regular_or_mixed_indices = [
                i for i, f in enumerate(self.is_pure_s3_flags) if not f
            ]
        self._cached_batches = self._build_batches(epoch=self.epoch)

    def _build_batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + epoch * 1000003)
        pure_s3 = list(self._pure_s3_indices)
        regular = list(self._regular_or_mixed_indices)
        rng.shuffle(pure_s3)
        rng.shuffle(regular)

        if not pure_s3:
            # All items are regular or already mixed bins
            all_batches: list[list[int]] = []
            for i in range(0, len(regular), self.batch_size):
                chunk = regular[i : i + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                all_batches.append(chunk)
        else:
            # Compute how many S3-containing batches are needed
            n_s3_batches = math.ceil(len(pure_s3) / self.max_s3_per_batch)
            if len(regular) < n_s3_batches * self.min_regular_per_batch:
                raise ValueError(
                    f"Insufficient regular items ({len(regular)}) to guarantee "
                    f">={self.min_regular_per_batch} regular item(s) in each of {n_s3_batches} "
                    f"S3-containing batches (pure S3 items={len(pure_s3)}, max_s3_per_batch={self.max_s3_per_batch})."
                )

            all_batches = []
            reg_cursor = 0
            # Build S3-containing batches first, anchoring each with >= min_regular_per_batch regular items
            for b_idx in range(n_s3_batches):
                s3_slice = pure_s3[
                    b_idx * self.max_s3_per_batch : (b_idx + 1) * self.max_s3_per_batch
                ]
                reg_anchor = regular[reg_cursor : reg_cursor + self.min_regular_per_batch]
                reg_cursor += self.min_regular_per_batch
                batch = list(s3_slice) + list(reg_anchor)
                all_batches.append(batch)

            # Fill remaining slots in S3 batches with remaining regular items
            remaining_reg = regular[reg_cursor:]
            r_pos = 0
            for batch in all_batches:
                need = self.batch_size - len(batch)
                if need > 0 and r_pos < len(remaining_reg):
                    take = min(need, len(remaining_reg) - r_pos)
                    batch.extend(remaining_reg[r_pos : r_pos + take])
                    r_pos += take

            # Pack leftover regular items into pure-regular batches
            while r_pos < len(remaining_reg):
                chunk = remaining_reg[r_pos : r_pos + self.batch_size]
                r_pos += len(chunk)
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                all_batches.append(chunk)

            if self.drop_last:
                all_batches = [b for b in all_batches if len(b) == self.batch_size]

            for batch in all_batches:
                rng.shuffle(batch)
            rng.shuffle(all_batches)

        # Strict verification before sharding across ranks
        for batch in all_batches:
            if all(self.is_pure_s3_flags[idx] for idx in batch):
                raise RuntimeError("Invariant failure: pure S3 microbatch generated!")

        # Distributed rank sharding
        if self.num_replicas > 1:
            if self.drop_last:
                total = (len(all_batches) // self.num_replicas) * self.num_replicas
                all_batches = all_batches[:total]
            else:
                rem = len(all_batches) % self.num_replicas
                if rem != 0 and all_batches:
                    pad_needed = self.num_replicas - rem
                    all_batches.extend(all_batches[:pad_needed])
            return all_batches[self.rank :: self.num_replicas]
        return all_batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._cached_batches

    def __len__(self) -> int:
        return len(self._cached_batches)


class PackedCacheDataset(Dataset[PackedSequence]):
    """Dataset yielding 16,384-token cu_seqlens-aware PackedSequence items from CacheShardReader."""

    def __init__(
        self,
        reader: CacheShardReader,
        *,
        max_seq_len: int = 16384,
        forbid_pure_s3_bins: bool = True,
        max_s3_fraction_per_bin: float = 0.50,
        think_drop: ThinkDropTransform | None = None,
        bucket_loss_scales: Mapping[str, float] | None = None,
        scenario_loss_scales: Mapping[str, float] | None = None,
        b2r_wait_weight_scale: float = 1.0,
        b2r_say_open_weight_scale: float = 1.0,
        gui_wait_weight_scale: float = 1.0,
        gui_say_open_weight_scale: float = 1.0,
        gui_sleep_weight_scale: float = 1.0,
        mask_gui_t0_preroll_wait: bool = False,
        mask_gui_post_say_wait: bool = False,
        wait_token_id: int | None = None,
        say_start_token_id: int | None = None,
        say_end_token_id: int | None = None,
        sleep_token_id: int | None = None,
        act_start_token_id: int | None = None,
        forbid_b2r_positive_say_truncation: bool = True,
        forbid_supervised_action_truncation: bool = False,
        entry_repeat_weights: Sequence[float] | None = None,
        data_fraction: float = 1.0,
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        if not (0.0 < float(data_fraction) <= 1.0):
            raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction}")
        self.reader = reader
        self.max_seq_len = int(max_seq_len)
        self.packer = SequencePacker(
            max_seq_len=max_seq_len,
            forbid_pure_s3_bins=forbid_pure_s3_bins,
            max_s3_fraction_per_bin=max_s3_fraction_per_bin,
        )
        self.think_drop = think_drop
        self.bucket_loss_scales: dict[str, float] = {
            str(k): float(v) for k, v in (bucket_loss_scales or {}).items()
        }
        for bname, sc in self.bucket_loss_scales.items():
            if sc <= 0.0:
                raise ValueError(f"bucket_loss_scales[{bname!r}] must be > 0, got {sc}")
        self.scenario_loss_scales: dict[str, float] = {
            str(k): float(v) for k, v in (scenario_loss_scales or {}).items()
        }
        for sname, sc in self.scenario_loss_scales.items():
            if sc <= 0.0:
                raise ValueError(f"scenario_loss_scales[{sname!r}] must be > 0, got {sc}")
        self.b2r_wait_weight_scale = float(b2r_wait_weight_scale)
        self.b2r_say_open_weight_scale = float(b2r_say_open_weight_scale)
        self.gui_wait_weight_scale = float(gui_wait_weight_scale)
        self.gui_say_open_weight_scale = float(gui_say_open_weight_scale)
        self.gui_sleep_weight_scale = float(gui_sleep_weight_scale)
        self.mask_gui_t0_preroll_wait = bool(mask_gui_t0_preroll_wait)
        self.mask_gui_post_say_wait = bool(mask_gui_post_say_wait)
        if self.b2r_wait_weight_scale <= 0.0:
            raise ValueError(f"b2r_wait_weight_scale must be > 0, got {self.b2r_wait_weight_scale}")
        if self.b2r_say_open_weight_scale <= 0.0:
            raise ValueError(
                f"b2r_say_open_weight_scale must be > 0, got {self.b2r_say_open_weight_scale}"
            )
        if self.gui_wait_weight_scale <= 0.0:
            raise ValueError(f"gui_wait_weight_scale must be > 0, got {self.gui_wait_weight_scale}")
        if self.gui_say_open_weight_scale <= 0.0:
            raise ValueError(
                f"gui_say_open_weight_scale must be > 0, got {self.gui_say_open_weight_scale}"
            )
        if self.gui_sleep_weight_scale <= 0.0:
            raise ValueError(
                f"gui_sleep_weight_scale must be > 0, got {self.gui_sleep_weight_scale}"
            )
        self.wait_token_id = int(wait_token_id) if wait_token_id is not None else None
        self.say_start_token_id = int(say_start_token_id) if say_start_token_id is not None else None
        self.say_end_token_id = int(say_end_token_id) if say_end_token_id is not None else None
        self.sleep_token_id = int(sleep_token_id) if sleep_token_id is not None else None
        self.act_start_token_id = int(act_start_token_id) if act_start_token_id is not None else None
        self.forbid_b2r_positive_say_truncation = bool(forbid_b2r_positive_say_truncation)
        self.forbid_supervised_action_truncation = bool(forbid_supervised_action_truncation)
        if (
            self.b2r_wait_weight_scale != 1.0
            or self.gui_wait_weight_scale != 1.0
            or self.mask_gui_t0_preroll_wait
            or self.mask_gui_post_say_wait
        ) and self.wait_token_id is None:
            raise ValueError(
                "wait_token_id (from ProtocolTokens.wait_id) is required when "
                "b2r_wait_weight_scale != 1.0, gui_wait_weight_scale != 1.0, "
                "mask_gui_t0_preroll_wait=True, or mask_gui_post_say_wait=True"
            )
        if self.mask_gui_post_say_wait and self.say_end_token_id is None:
            raise ValueError(
                "say_end_token_id (from ProtocolTokens.say_end_id) is required when "
                "mask_gui_post_say_wait=True"
            )
        if (
            self.b2r_say_open_weight_scale != 1.0 or self.gui_say_open_weight_scale != 1.0
        ) and self.say_start_token_id is None:
            raise ValueError(
                "say_start_token_id (from ProtocolTokens.say_start_id) is required when "
                "b2r_say_open_weight_scale != 1.0 or gui_say_open_weight_scale != 1.0"
            )
        if self.gui_sleep_weight_scale != 1.0 and self.sleep_token_id is None:
            raise ValueError(
                "sleep_token_id (from ProtocolTokens.sleep_id) is required when "
                "gui_sleep_weight_scale != 1.0"
            )
        self.data_fraction = float(data_fraction)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

        all_metas = [reader.get_meta(i) for i in range(len(reader))]
        # Optional exact fractional entry_repeat_weights supporting BOTH:
        # - fractional subsampling (`0 < w < 1.0`, e.g. `target_weight: 0.20` -> deterministic 20% slice), and
        # - fractional upsampling (`w > 1.0`, e.g. `1.5x` compact pools) without duplicating shard files.
        base_indices: list[int] | None = None
        self.entry_sampling_stats: list[dict[str, Any]] = []
        if entry_repeat_weights is not None:
            weights_list = [float(w) for w in entry_repeat_weights]
            if any(w <= 0.0 for w in weights_list):
                raise ValueError(f"All entry_repeat_weights must be > 0, got {weights_list}")
            manifests = getattr(reader, "manifests", None)
            if any(abs(w - 1.0) > 1e-6 for w in weights_list):
                if manifests is None or len(manifests) != len(weights_list):
                    raise ValueError(
                        f"entry_repeat_weights length ({len(weights_list)}) must match "
                        f"reader.manifests length ({len(manifests) if manifests is not None else 0})"
                    )
                expanded: list[int] = []
                offset = 0
                for entry_idx, (mf, w) in enumerate(zip(manifests, weights_list)):
                    n_i = int(sum(int(s.num_samples) for s in mf.shards))
                    idxs = list(range(offset, offset + n_i))
                    offset += n_i
                    full_reps = int(math.floor(w))
                    chosen_for_entry: list[int] = []
                    for _ in range(full_reps):
                        chosen_for_entry.extend(idxs)
                    frac = w - full_reps
                    if frac > 1e-6 and n_i > 0:
                        k_extra = min(n_i, max(1, int(round(n_i * frac))))
                        extra = list(idxs)
                        random.Random(self.seed + entry_idx * 7919).shuffle(extra)
                        slice_extra = extra[:k_extra]
                        # Preserve shard-order locality for pure fractional subsampling (0 < w < 1)
                        if full_reps == 0:
                            slice_extra.sort()
                        chosen_for_entry.extend(slice_extra)
                    expanded.extend(chosen_for_entry)
                    self.entry_sampling_stats.append(
                        {
                            "entry_idx": entry_idx,
                            "bucket": str(mf.bucket),
                            "target_weight": float(w),
                            "original_samples": n_i,
                            "selected_samples": len(chosen_for_entry),
                        }
                    )
                if offset != len(all_metas):
                    raise RuntimeError(
                        f"reader.manifests total samples ({offset}) != len(reader) ({len(all_metas)})"
                    )
                base_indices = expanded
            elif manifests is not None and len(manifests) == len(weights_list):
                for entry_idx, (mf, w) in enumerate(zip(manifests, weights_list)):
                    n_i = int(sum(int(s.num_samples) for s in mf.shards))
                    self.entry_sampling_stats.append(
                        {
                            "entry_idx": entry_idx,
                            "bucket": str(mf.bucket),
                            "target_weight": float(w),
                            "original_samples": n_i,
                            "selected_samples": n_i,
                        }
                    )

        if self.data_fraction < 1.0:
            # Deterministic bucket-stratified subsampling for 25%/50%/100% Tier A scaling curve
            pool_indices = base_indices if base_indices is not None else list(range(len(all_metas)))
            by_bucket: dict[str, list[int]] = {}
            for r_idx in pool_indices:
                by_bucket.setdefault(all_metas[r_idx].bucket, []).append(r_idx)
            rng_sub = random.Random(self.seed)
            selected: list[int] = []
            for bname in sorted(by_bucket.keys()):
                idxs = list(by_bucket[bname])
                rng_sub.shuffle(idxs)
                k = max(1, int(round(len(idxs) * self.data_fraction)))
                selected.extend(idxs[:k])
            selected.sort()
            self._selected_indices: list[int] | None = selected
            self.metas = [all_metas[i] for i in selected]
        elif base_indices is not None:
            self._selected_indices = base_indices
            self.metas = [all_metas[i] for i in base_indices]
        else:
            self._selected_indices = None
            self.metas = all_metas

        self.bins = self.packer.pack_metadata(self.metas, seed=self.seed, shuffle=self.shuffle)
        self.truncation_stats = self._compute_truncation_stats()

    def _compute_truncation_stats(self) -> dict[str, Any]:
        """Compute exact per-epoch sample & token truncation counts across packed bins (P1-1)."""
        trunc_samples = 0
        trunc_tokens = 0
        by_bucket: dict[str, int] = {}
        by_scenario: dict[str, int] = {}
        for b in self.bins:
            for local_idx, planned_len in zip(b.sample_indices, b.lengths):
                m = self.metas[local_idx]
                orig_len = int(m.seq_len)
                if orig_len > int(planned_len):
                    diff = orig_len - int(planned_len)
                    trunc_samples += 1
                    trunc_tokens += diff
                    by_bucket[m.bucket] = by_bucket.get(m.bucket, 0) + 1
                    by_scenario[m.scenario_type] = by_scenario.get(m.scenario_type, 0) + 1
        return {
            "truncated_samples": trunc_samples,
            "truncated_tokens": trunc_tokens,
            "by_bucket": by_bucket,
            "by_scenario": by_scenario,
        }

    def _resolve_loss_scale(self, meta: CacheSampleMeta) -> tuple[float, bool]:
        """Return ``(scale, is_scenario_override)`` for a sample meta."""
        if self.scenario_loss_scales:
            if meta.scenario_type in self.scenario_loss_scales:
                return self.scenario_loss_scales[meta.scenario_type], True
            for prefix, sc in self.scenario_loss_scales.items():
                if meta.scenario_type.startswith(prefix):
                    return sc, True
        return self.bucket_loss_scales.get(meta.bucket, 1.0), False

    def effective_bucket_valid_token_shares(self) -> dict[str, dict[str, Any]]:
        """Report raw vs loss_weight_scale-weighted valid-token shares per bucket."""
        raw_by_b: dict[str, float] = {}
        eff_by_b: dict[str, float] = {}
        for m in self.metas:
            sc, is_scen = self._resolve_loss_scale(m)
            if (not is_scen) and m.is_s3_fork:
                sc = 1.0
            v = float(m.num_valid_tokens)
            raw_by_b[m.bucket] = raw_by_b.get(m.bucket, 0.0) + v
            eff_by_b[m.bucket] = eff_by_b.get(m.bucket, 0.0) + v * sc
        tot_raw = max(1.0, sum(raw_by_b.values()))
        tot_eff = max(1.0, sum(eff_by_b.values()))
        out: dict[str, dict[str, Any]] = {}
        for b in sorted(raw_by_b.keys()):
            raw_v = raw_by_b[b]
            eff_v = eff_by_b[b]
            entry: dict[str, Any] = {
                "raw_valid_tokens": int(raw_v),
                "raw_share": round(raw_v / tot_raw, 4),
                "loss_weight_scale": self.bucket_loss_scales.get(b, 1.0),
                "mean_effective_scale": round(eff_v / max(1.0, raw_v), 4),
                "effective_share": round(eff_v / tot_eff, 4),
            }
            if b == "bucket2_onestreamer":
                if self.b2r_wait_weight_scale != 1.0:
                    entry["b2r_wait_weight_scale"] = self.b2r_wait_weight_scale
                if self.b2r_say_open_weight_scale != 1.0:
                    entry["b2r_say_open_weight_scale"] = self.b2r_say_open_weight_scale
            else:
                if self.gui_wait_weight_scale != 1.0:
                    entry["gui_wait_weight_scale"] = self.gui_wait_weight_scale
                if self.gui_say_open_weight_scale != 1.0:
                    entry["gui_say_open_weight_scale"] = self.gui_say_open_weight_scale
                if self.gui_sleep_weight_scale != 1.0:
                    entry["gui_sleep_weight_scale"] = self.gui_sleep_weight_scale
            out[b] = entry
        return out

    def effective_scenario_valid_token_shares(self) -> dict[str, dict[str, float]]:
        """Report raw vs scaled valid-token shares per scenario_type."""
        raw_by_s: dict[str, float] = {}
        eff_by_s: dict[str, float] = {}
        for m in self.metas:
            sc, is_scen = self._resolve_loss_scale(m)
            if (not is_scen) and m.is_s3_fork:
                sc = 1.0
            v = float(m.num_valid_tokens)
            raw_by_s[m.scenario_type] = raw_by_s.get(m.scenario_type, 0.0) + v
            eff_by_s[m.scenario_type] = eff_by_s.get(m.scenario_type, 0.0) + v * sc
        tot_raw = max(1.0, sum(raw_by_s.values()))
        tot_eff = max(1.0, sum(eff_by_s.values()))
        return {
            s: {
                "raw_valid_tokens": int(raw_by_s[s]),
                "raw_share": round(raw_by_s[s] / tot_raw, 4),
                "effective_share": round(eff_by_s[s] / tot_eff, 4),
            }
            for s in sorted(raw_by_s.keys())
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.bins = self.packer.pack_metadata(
            self.metas, seed=self.seed + self.epoch * 9973, shuffle=self.shuffle
        )
        self.truncation_stats = self._compute_truncation_stats()

    @property
    def is_s3_flags(self) -> list[bool]:
        return [b.has_s3 for b in self.bins]

    @property
    def is_pure_s3_flags(self) -> list[bool]:
        return [b.is_pure_s3 for b in self.bins]

    def __len__(self) -> int:
        return len(self.bins)

    def _apply_sample_loss_scales(
        self,
        input_ids: torch.Tensor,
        loss_weights: torch.Tensor,
        meta: CacheSampleMeta,
    ) -> torch.Tensor:
        """Apply sample-level bucket/scenario, surgical GUI wait masks, & per-token scales to non-S3 supervised tokens."""
        scale, is_scen = self._resolve_loss_scale(meta)
        need_b2r_tok_scale = meta.bucket == "bucket2_onestreamer" and (
            self.b2r_wait_weight_scale != 1.0 or self.b2r_say_open_weight_scale != 1.0
        )
        need_gui_wait_mask = meta.bucket != "bucket2_onestreamer" and (
            self.mask_gui_t0_preroll_wait or self.mask_gui_post_say_wait
        )
        need_gui_tok_scale = meta.bucket != "bucket2_onestreamer" and (
            self.gui_wait_weight_scale != 1.0
            or self.gui_say_open_weight_scale != 1.0
            or self.gui_sleep_weight_scale != 1.0
        )
        if not (scale != 1.0 or need_b2r_tok_scale or need_gui_wait_mask or need_gui_tok_scale):
            return loss_weights
        lw = loss_weights.clone()
        # Build explicit S3 fork mask from metadata (NEVER rely on a fragile `lw > 0.5` heuristic!)
        s3_mask = torch.zeros(lw.shape[0], dtype=torch.bool)
        for fi in meta.s3_fork_token_indices:
            if 0 <= int(fi) < lw.shape[0]:
                s3_mask[int(fi)] = True
        non_s3_sup = (lw > 0.0) & (~s3_mask)

        # 0. Surgical GUI wait masks (non-B2R GUI buckets ONLY; preserves B2R 0.12 & post-action S2 loading waits!)
        if need_gui_wait_mask and self.wait_token_id is not None:
            is_wait = (input_ids == self.wait_token_id) & non_s3_sup
            if bool(is_wait.any()):
                if self.mask_gui_t0_preroll_wait:
                    # Mask all leading `<|wait|>` tokens strictly before the first non-`<|wait|>`
                    # supervised decision (settled Playwright T0 pre-rolls -> 0%, while post-action
                    # S2 loading-spinner waits stay supervised and hypothetical wait-only samples are preserved).
                    non_wait_sup = non_s3_sup & (input_ids != self.wait_token_id)
                    nz_real = non_wait_sup.nonzero(as_tuple=False)
                    if nz_real.numel() > 0:
                        first_real = int(nz_real[0].item())
                        if first_real > 0 and bool(is_wait[:first_real].any()):
                            lw[:first_real] = torch.where(
                                is_wait[:first_real],
                                torch.zeros_like(lw[:first_real]),
                                lw[:first_real],
                            )
                if self.mask_gui_post_say_wait and self.say_end_token_id is not None:
                    # Mask any contiguous `<|wait|>` decision(s) immediately following `<|/say|>`
                    # (eliminating `b1_gui_narration`'s post-`<|/say|>` Playwright backoff wait branch).
                    say_ends = (input_ids == self.say_end_token_id).nonzero(as_tuple=False)
                    if say_ends.numel() > 0:
                        sup_positions = non_s3_sup.nonzero(as_tuple=False).view(-1).tolist()
                        ids_list = input_ids.tolist()
                        wait_id = self.wait_token_id
                        # Walk sorted supervised positions once per `<|/say|>` using bisect
                        import bisect

                        for p_end_t in say_ends.view(-1).tolist():
                            k = bisect.bisect_right(sup_positions, p_end_t)
                            while k < len(sup_positions):
                                pos = sup_positions[k]
                                if ids_list[pos] == wait_id:
                                    lw[pos] = 0.0
                                    k += 1
                                else:
                                    break
                non_s3_sup = (lw > 0.0) & (~s3_mask)

        # 1. Apply sample-level scenario or bucket scale to supervised non-S3 tokens
        if scale != 1.0 and (is_scen or not meta.is_s3_fork):
            lw = torch.where(non_s3_sup, lw * float(scale), lw)

        # 2. Apply per-token wait / say-open scales strictly to supervised non-S3 tokens
        if need_b2r_tok_scale:
            if self.b2r_wait_weight_scale != 1.0 and self.wait_token_id is not None:
                w_mask = (input_ids == self.wait_token_id) & non_s3_sup
                lw = torch.where(w_mask, lw * self.b2r_wait_weight_scale, lw)
            if self.b2r_say_open_weight_scale != 1.0 and self.say_start_token_id is not None:
                s_mask = (input_ids == self.say_start_token_id) & non_s3_sup
                lw = torch.where(s_mask, lw * self.b2r_say_open_weight_scale, lw)
        if need_gui_tok_scale:
            if self.gui_wait_weight_scale != 1.0 and self.wait_token_id is not None:
                gw_mask = (input_ids == self.wait_token_id) & non_s3_sup
                lw = torch.where(gw_mask, lw * self.gui_wait_weight_scale, lw)
            if self.gui_say_open_weight_scale != 1.0 and self.say_start_token_id is not None:
                gs_mask = (input_ids == self.say_start_token_id) & non_s3_sup
                lw = torch.where(gs_mask, lw * self.gui_say_open_weight_scale, lw)
            if self.gui_sleep_weight_scale != 1.0 and self.sleep_token_id is not None:
                gsl_mask = (input_ids == self.sleep_token_id) & non_s3_sup
                lw = torch.where(gsl_mask, lw * self.gui_sleep_weight_scale, lw)
        return lw.to(torch.float32)

    @staticmethod
    def _read_shard_ids_and_weights_direct(
        shard_path: Path,
        items: Sequence[tuple[int, CacheSampleMeta, int]],
    ) -> list[tuple[torch.Tensor, torch.Tensor, CacheSampleMeta, int]]:
        """Read ONLY `input_ids` and `loss_weights` slices from one `.safetensors` shard via direct seek.

        Avoids `mmap()` page-fault prefetching of huge `visual_embeds` tensors on object-storage
        FUSE mounts (~20x faster than `safe_open` per shard, zero persistent mmap RSS).
        """
        _ST_DTYPES = {
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "U8": torch.uint8,
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "F64": torch.float64,
        }
        out: list[tuple[torch.Tensor, torch.Tensor, CacheSampleMeta, int]] = []
        with open(shard_path, "rb") as fp:
            hdr_len_bytes = fp.read(8)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Truncated safetensors header in {shard_path}")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            header = json.loads(fp.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for _, meta, mult in items:
                p = meta.tensor_prefix
                id_info = header[f"{p}.input_ids"]
                lw_info = header[f"{p}.loss_weights"]
                id_dt = _ST_DTYPES[id_info["dtype"]]
                lw_dt = _ST_DTYPES[lw_info["dtype"]]
                s0, e0 = int(id_info["data_offsets"][0]), int(id_info["data_offsets"][1])
                s1, e1 = int(lw_info["data_offsets"][0]), int(lw_info["data_offsets"][1])
                if e0 > s0:
                    fp.seek(data_base + s0)
                    ids = torch.frombuffer(bytearray(fp.read(e0 - s0)), dtype=id_dt)
                    if id_dt != torch.int64:
                        ids = ids.to(torch.int64)
                else:
                    ids = torch.empty(0, dtype=torch.int64)
                if e1 > s1:
                    fp.seek(data_base + s1)
                    lw = torch.frombuffer(bytearray(fp.read(e1 - s1)), dtype=lw_dt)
                    if lw_dt != torch.float32:
                        lw = lw.to(torch.float32)
                else:
                    lw = torch.empty(0, dtype=torch.float32)
                out.append((ids, lw, meta, mult))
        return out

    def compute_post_transform_weight_stats(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        io_workers: int = 8,
    ) -> tuple[float, int, dict[str, float], dict[str, int]]:
        """Compute exact post-transform CE weight totals & per-bucket splits over this rank's shard.

        When `think_drop is None` and the reader exposes `get_ids_and_weights()`, reads ONLY 1D
        `input_ids` + `loss_weights` (~0.5% of shard size; ZERO `visual_embeds` I/O!), groups
        non-truncated samples by shard file so each shard is opened at most once across the
        distributed cluster using direct byte-range reads + bounded thread parallelism, and
        attributes every sample in mixed packed bins to its own bucket.
        """
        w_sum_total = 0.0
        n_valid_total = 0
        by_bucket_w: dict[str, float] = {}
        by_bucket_n: dict[str, int] = {}
        fast_lightweight = hasattr(self.reader, "get_ids_and_weights")
        r = max(0, int(rank))
        ws = max(1, int(world_size))

        records = getattr(self.reader, "_records", None) if fast_lightweight else None
        if fast_lightweight and records is not None:
            # Group non-truncated samples by shard_path so each .safetensors shard is opened
            # AT MOST ONCE across the entire distributed cluster (~100x faster on multi-million
            # sample OSS FUSE caches), while preserving exact sequential bin replay for any
            # truncated bins AND bit-exact per-occurrence ThinkDropTransform seeds when active.
            shard_paths: dict[str, Path] = {}
            shard_groups: dict[str, dict[int, list[int]]] = {}
            trunc_bins: list[int] = []
            for bin_idx, b in enumerate(self.bins):
                has_trunc = (sum(int(pl) for pl in b.lengths) > self.max_seq_len) or any(
                    int(self.metas[li].seq_len) > int(pl)
                    for li, pl in zip(b.sample_indices, b.lengths)
                )
                if has_trunc:
                    trunc_bins.append(bin_idx)
                    continue
                for pos_in_bin, local_idx in enumerate(b.sample_indices):
                    sample_idx = (
                        self._selected_indices[local_idx]
                        if self._selected_indices is not None
                        else local_idx
                    )
                    base_dir, meta = records[sample_idx]
                    sp = base_dir / meta.shard_file
                    shard_key = str(sp)
                    if shard_key not in shard_paths:
                        shard_paths[shard_key] = sp
                    grp = shard_groups.setdefault(shard_key, {})
                    sample_seed = self.seed + self.epoch * 1000003 + sample_idx * 31 + pos_in_bin
                    grp.setdefault(sample_idx, []).append(sample_seed)

            rank_shard_keys = sorted(shard_groups.keys())[r::ws]

            def _scan_one_shard(shard_key: str) -> tuple[float, int, dict[str, float], dict[str, int]]:
                sp = shard_paths[shard_key]
                seed_map = shard_groups[shard_key]
                items = [
                    (sample_idx, records[sample_idx][1], len(seeds))
                    for sample_idx, seeds in seed_map.items()
                ]
                local_w = 0.0
                local_n = 0
                local_bw: dict[str, float] = {}
                local_bn: dict[str, int] = {}
                for (sample_idx, _, _), (ids, lw_raw, meta, mult) in zip(
                    items, self._read_shard_ids_and_weights_direct(sp, items)
                ):
                    if self.think_drop is not None and self.think_drop.applies_to_meta(meta):
                        for s_seed in seed_map[sample_idx]:
                            t_ids, t_lw_raw, t_meta = self.think_drop.transform_ids_and_weights(
                                ids, lw_raw, meta, sample_seed=s_seed
                            )
                            lw = self._apply_sample_loss_scales(t_ids, t_lw_raw, t_meta)
                            pos_m = lw > 0.0
                            n_v = int(pos_m.sum().item())
                            w_s = float(lw[pos_m].sum().item()) if n_v > 0 else 0.0
                            local_w += w_s
                            local_n += n_v
                            b_lbl = str(t_meta.bucket)
                            local_bw[b_lbl] = local_bw.get(b_lbl, 0.0) + w_s
                            local_bn[b_lbl] = local_bn.get(b_lbl, 0) + n_v
                    else:
                        lw = self._apply_sample_loss_scales(ids, lw_raw, meta)
                        pos_m = lw > 0.0
                        n_v = int(pos_m.sum().item()) * mult
                        w_s = (float(lw[pos_m].sum().item()) * mult) if n_v > 0 else 0.0
                        local_w += w_s
                        local_n += n_v
                        b_lbl = str(meta.bucket)
                        local_bw[b_lbl] = local_bw.get(b_lbl, 0.0) + w_s
                        local_bn[b_lbl] = local_bn.get(b_lbl, 0) + n_v
                return local_w, local_n, local_bw, local_bn

            n_threads = max(1, min(int(io_workers), len(rank_shard_keys)))
            if n_threads > 1:
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    shard_results = list(pool.map(_scan_one_shard, rank_shard_keys))
            else:
                shard_results = [_scan_one_shard(sk) for sk in rank_shard_keys]

            for lw_s, ln_v, lbw, lbn in shard_results:
                w_sum_total += lw_s
                n_valid_total += ln_v
                for k, v in lbw.items():
                    by_bucket_w[k] = by_bucket_w.get(k, 0.0) + v
                for k, v in lbn.items():
                    by_bucket_n[k] = by_bucket_n.get(k, 0) + v

            for bin_idx in trunc_bins[r::ws]:
                b = self.bins[bin_idx]
                used_len = 0
                for pos_in_bin, (local_idx, planned_len) in enumerate(zip(b.sample_indices, b.lengths)):
                    sample_idx = (
                        self._selected_indices[local_idx]
                        if self._selected_indices is not None
                        else local_idx
                    )
                    ids, lw_raw, meta = self.reader.get_ids_and_weights(sample_idx)
                    if self.think_drop is not None and self.think_drop.applies_to_meta(meta):
                        sample_seed = self.seed + self.epoch * 1000003 + sample_idx * 31 + pos_in_bin
                        ids, lw_raw, meta = self.think_drop.transform_ids_and_weights(
                            ids, lw_raw, meta, sample_seed=sample_seed
                        )
                    lw = self._apply_sample_loss_scales(ids, lw_raw, meta)
                    L = int(ids.shape[0])
                    budget = min(int(planned_len), self.max_seq_len - used_len)
                    if L > budget:
                        L = _snap_visual_safe_len(ids, budget)
                    used_len += L
                    lw_slice = lw[:L]
                    pos_m = lw_slice > 0.0
                    n_v = int(pos_m.sum().item())
                    w_s = float(lw_slice[pos_m].sum().item()) if n_v > 0 else 0.0
                    w_sum_total += w_s
                    n_valid_total += n_v
                    b_lbl = str(meta.bucket)
                    by_bucket_w[b_lbl] = by_bucket_w.get(b_lbl, 0.0) + w_s
                    by_bucket_n[b_lbl] = by_bucket_n.get(b_lbl, 0) + n_v
            return w_sum_total, n_valid_total, by_bucket_w, by_bucket_n

        for bin_idx in range(r, len(self.bins), ws):
            b = self.bins[bin_idx]
            if fast_lightweight:
                used_len = 0
                for pos_in_bin, (local_idx, planned_len) in enumerate(zip(b.sample_indices, b.lengths)):
                    sample_idx = (
                        self._selected_indices[local_idx]
                        if self._selected_indices is not None
                        else local_idx
                    )
                    ids, lw_raw, meta = self.reader.get_ids_and_weights(sample_idx)
                    if self.think_drop is not None and self.think_drop.applies_to_meta(meta):
                        sample_seed = self.seed + self.epoch * 1000003 + sample_idx * 31 + pos_in_bin
                        ids, lw_raw, meta = self.think_drop.transform_ids_and_weights(
                            ids, lw_raw, meta, sample_seed=sample_seed
                        )
                    lw = self._apply_sample_loss_scales(ids, lw_raw, meta)
                    L = int(ids.shape[0])
                    budget = min(int(planned_len), self.max_seq_len - used_len)
                    if L > budget:
                        L = _snap_visual_safe_len(ids, budget)
                    used_len += L
                    lw_slice = lw[:L]
                    pos_m = lw_slice > 0.0
                    n_v = int(pos_m.sum().item())
                    w_s = float(lw_slice[pos_m].sum().item()) if n_v > 0 else 0.0
                    w_sum_total += w_s
                    n_valid_total += n_v
                    b_lbl = str(meta.bucket)
                    by_bucket_w[b_lbl] = by_bucket_w.get(b_lbl, 0.0) + w_s
                    by_bucket_n[b_lbl] = by_bucket_n.get(b_lbl, 0) + n_v
            else:
                item = self[bin_idx]
                cu = item.cu_seqlens.tolist()
                for s_i, b_lbl in enumerate(item.buckets):
                    st = int(cu[s_i])
                    en = int(cu[s_i + 1])
                    lw_slice = item.loss_weights[st:en]
                    pos_m = lw_slice > 0.0
                    n_v = int(pos_m.sum().item())
                    w_s = float(lw_slice[pos_m].sum().item()) if n_v > 0 else 0.0
                    w_sum_total += w_s
                    n_valid_total += n_v
                    by_bucket_w[b_lbl] = by_bucket_w.get(b_lbl, 0.0) + w_s
                    by_bucket_n[b_lbl] = by_bucket_n.get(b_lbl, 0) + n_v
        return w_sum_total, n_valid_total, by_bucket_w, by_bucket_n

    def __getitem__(self, bin_idx: int) -> PackedSequence:
        b = self.bins[bin_idx]
        samples: list[CachedSample] = []
        for pos_in_bin, local_idx in enumerate(b.sample_indices):
            sample_idx = (
                self._selected_indices[local_idx]
                if self._selected_indices is not None
                else local_idx
            )
            sample = self.reader[sample_idx]
            if self.think_drop is not None:
                sample_seed = self.seed + self.epoch * 1000003 + sample_idx * 31 + pos_in_bin
                sample = self.think_drop(sample, sample_seed=sample_seed)
            new_lw = self._apply_sample_loss_scales(
                sample.input_ids, sample.loss_weights, sample.meta
            )
            if new_lw is not sample.loss_weights:
                sample = CachedSample(
                    visual_embeds=sample.visual_embeds,
                    quad_coords=sample.quad_coords,
                    input_ids=sample.input_ids,
                    position_ids=sample.position_ids,
                    loss_weights=new_lw,
                    ple_input_ids=sample.ple_input_ids,
                    meta=sample.meta,
                )
            samples.append(sample)
        return pack_samples(
            samples,
            max_seq_len=self.max_seq_len,
            truncate_oversized=True,
            sample_max_lens=b.lengths,
            forbid_b2r_positive_say_truncation=self.forbid_b2r_positive_say_truncation,
            forbid_supervised_action_truncation=self.forbid_supervised_action_truncation,
            say_start_token_id=self.say_start_token_id,
            act_start_token_id=self.act_start_token_id,
        )
