"""Offline-ViT DataCollator producing [4, B, L] position_ids, BF16 visual_embeds, and float32 loss_weights.

Bridges ``CachedSample`` / ``PackedSequence`` records from ``src/skydive/cache/`` directly into
``ms-swift`` / ``Qwen3_5ForConditionalGeneration`` / ``Qwen4MoeForConditionalGeneration`` via
Hooks 1-3 in ``src/skydive/train/swift_hooks.py``.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from skydive.cache.packing import PackedSequence, ThinkDropTransform
from skydive.cache.schema import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, CachedSample
from skydive.train.swift_hooks import scatter_offline_visual_embeds


def build_packed_block_causal_mask(
    seq_idx: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Construct an exact 4D block-diagonal causal mask ``[B, 1, L, L]`` from ``seq_idx``.

    Prevents ALL cross-sample attention leakage in packed 16K rows under SDPA/eager backends
    (P0-2). For padded query rows (``attention_mask == 0``), enables diagonal self-attention
    so softmax never divides by zero / emits NaN gradients while ``loss_weights == 0`` masks loss.
    """
    if seq_idx.ndim != 2:
        raise ValueError(f"Expected seq_idx of shape [B, L], got {tuple(seq_idx.shape)}")
    B, L = seq_idx.shape
    device = seq_idx.device
    same_sample = seq_idx[:, :, None] == seq_idx[:, None, :]  # [B, L, L]
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device)).unsqueeze(0)
    if attention_mask is not None:
        valid = attention_mask.to(device=device).bool()  # [B, L]
        valid_q = valid[:, :, None]
        valid_k = valid[:, None, :]
        eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
        allow = (same_sample & causal & valid_q & valid_k) | ((~valid_q) & eye)
    else:
        allow = same_sample & causal

    mask_4d = allow.unsqueeze(1)  # [B, 1, L, L] bool
    if dtype is not None and dtype.is_floating_point:
        min_val = torch.finfo(dtype).min
        return torch.where(mask_4d, torch.zeros((), dtype=dtype, device=device), torch.full((), min_val, dtype=dtype, device=device))
    return mask_4d


class SkydiveOfflineCollator:
    """Collates CachedSample or PackedSequence items into training batches for ms-swift.

    Guarantees:
    - Exact ``[4, B, L]`` sparse 3D M-RoPE ``position_ids`` tensor layout.
    - Exact batch row-major concatenation of BF16 ``visual_embeds`` matching all
      ``VIDEO_TOKEN_ID`` (248057) and ``IMAGE_TOKEN_ID`` (248056) slots across ``input_ids``.
    - Float32 ``loss_weights`` with ``0.0`` on all padded positions and packed sub-sequence starts.
    - ``ple_input_ids`` preserved identically to ``input_ids`` for Qwen4-35B-A3B zero-rework.
    - Optional runtime guard (``enforce_mixed_s3_batch=True``) rejecting any pure-S3 microbatch.
    """

    def __init__(
        self,
        *,
        pad_token_id: int = 151643,
        video_token_id: int = VIDEO_TOKEN_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
        pad_to_multiple_of: int | None = None,
        enforce_mixed_s3_batch: bool = True,
        think_drop: ThinkDropTransform | None = None,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.video_token_id = int(video_token_id)
        self.image_token_id = int(image_token_id)
        self.pad_to_multiple_of = int(pad_to_multiple_of) if pad_to_multiple_of else None
        self.enforce_mixed_s3_batch = bool(enforce_mixed_s3_batch)
        self.think_drop = think_drop
        self._call_counter = 0

    def _normalize_item(self, item: CachedSample | PackedSequence) -> dict[str, Any]:
        if isinstance(item, PackedSequence):
            L = int(item.input_ids.shape[0])
            s3_m = (
                item.s3_fork_mask
                if item.s3_fork_mask is not None
                else torch.zeros(L, dtype=torch.bool)
            )
            return {
                "input_ids": item.input_ids,
                "position_ids": item.position_ids,
                "loss_weights": item.loss_weights,
                "ple_input_ids": item.ple_input_ids,
                "visual_embeds": item.visual_embeds,
                "cu_seqlens": item.cu_seqlens,
                "max_seqlen": item.max_seqlen,
                "has_s3": item.has_s3,
                "has_regular": item.has_regular,
                "s3_fork_mask": s3_m,
                "buckets": list(item.buckets),
            }
        if isinstance(item, CachedSample):
            sample = item
            if self.think_drop is not None:
                self._call_counter += 1
                sample = self.think_drop(sample, sample_seed=self.think_drop.seed + self._call_counter)
            L = int(sample.input_ids.shape[0])
            lw = sample.loss_weights.clone()
            lw[0] = 0.0
            is_s3 = bool(sample.meta.has_s3_downweighted_tokens or sample.meta.is_s3_fork)
            s3_m = torch.zeros(L, dtype=torch.bool)
            for fi in sample.meta.s3_fork_token_indices:
                if 0 < int(fi) < L:
                    s3_m[int(fi)] = True
            return {
                "input_ids": sample.input_ids,
                "position_ids": sample.position_ids,
                "loss_weights": lw,
                "ple_input_ids": sample.ple_input_ids,
                "visual_embeds": sample.visual_embeds,
                "cu_seqlens": torch.tensor([0, L], dtype=torch.int32),
                "max_seqlen": L,
                "has_s3": is_s3,
                "has_regular": not is_s3,
                "s3_fork_mask": s3_m,
                "buckets": [sample.meta.bucket],
            }
        raise TypeError(f"Unsupported item type for SkydiveOfflineCollator: {type(item).__name__}")

    def __call__(
        self,
        items: Sequence[CachedSample | PackedSequence],
    ) -> dict[str, Any]:
        if not items:
            raise ValueError("SkydiveOfflineCollator received empty batch")

        norm_items = [self._normalize_item(it) for it in items]
        batch_size = len(norm_items)

        has_s3 = any(it["has_s3"] for it in norm_items)
        has_regular = any(it["has_regular"] for it in norm_items)
        if self.enforce_mixed_s3_batch and has_s3 and not has_regular:
            raise ValueError(
                "Pure 0.20-weight S3-only microbatch rejected by SkydiveOfflineCollator! "
                "Every microbatch containing S3 fork tokens must also contain regular 1.0-weight samples."
            )

        lengths = [int(it["input_ids"].shape[0]) for it in norm_items]
        max_len = max(lengths)
        if self.pad_to_multiple_of is not None and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        d_llm = int(norm_items[0]["visual_embeds"].shape[1])

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.int64)
        ple_input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.int64)
        position_ids = torch.zeros((4, batch_size, max_len), dtype=torch.int64)
        loss_weights = torch.zeros((batch_size, max_len), dtype=torch.float32)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.int64)
        seq_idx = torch.zeros((batch_size, max_len), dtype=torch.int32)
        s3_fork_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
        row_buckets: list[list[str]] = []

        vis_chunks: list[torch.Tensor] = []
        unpadded_cu_parts: list[int] = [0]
        padded_cu_parts: list[int] = [0]
        max_sub_seqlen = 0
        unpadded_offset = 0
        padded_offset = 0
        has_row_padding = False
        has_multi_packed_seqs = False

        for b_idx, it in enumerate(norm_items):
            L = lengths[b_idx]
            input_ids[b_idx, :L] = it["input_ids"]
            ple_input_ids[b_idx, :L] = it["ple_input_ids"]
            position_ids[:, b_idx, :L] = it["position_ids"]
            loss_weights[b_idx, :L] = it["loss_weights"]
            attention_mask[b_idx, :L] = 1
            s3_fork_mask[b_idx, :L] = it["s3_fork_mask"]
            row_buckets.append(it["buckets"])

            vis = it["visual_embeds"]
            if vis.shape[0] > 0:
                vis_chunks.append(vis.to(dtype=torch.bfloat16))

            sub_cu = it["cu_seqlens"].tolist()
            n_sub = max(1, len(sub_cu) - 1)
            if n_sub > 1:
                has_multi_packed_seqs = True
            for seg_i in range(n_sub):
                s_start = int(sub_cu[seg_i])
                s_end = int(sub_cu[seg_i + 1])
                seq_idx[b_idx, s_start:s_end] = seg_i
            for endpoint in sub_cu[1:]:
                unpadded_cu_parts.append(unpadded_offset + int(endpoint))
                padded_cu_parts.append(padded_offset + int(endpoint))
            unpadded_offset += L
            if L < max_len:
                has_row_padding = True
                # Isolate trailing pad tokens into their own strictly monotonic segment id (n_sub)
                seq_idx[b_idx, L:max_len] = n_sub
                padded_cu_parts.append(padded_offset + max_len)
                max_sub_seqlen = max(max_sub_seqlen, max_len - L)
            padded_offset += max_len
            max_sub_seqlen = max(max_sub_seqlen, int(it["max_seqlen"]))

        visual_embeds = (
            torch.cat(vis_chunks, dim=0)
            if vis_chunks
            else torch.empty((0, d_llm), dtype=torch.bfloat16)
        )

        # Sanity-check exact batch-wide visual slot parity before leaving the collator
        n_vis_slots = int(
            ((input_ids == self.video_token_id) | (input_ids == self.image_token_id)).sum().item()
        )
        if n_vis_slots != int(visual_embeds.shape[0]):
            raise ValueError(
                f"Collated visual slot mismatch: {n_vis_slots} placeholders in input_ids "
                f"!= {visual_embeds.shape[0]} rows in visual_embeds"
            )

        # For 1D packed batches (B == 1) or unpadded uniform-length batches, cu_seqlens[-1] == B * max_len.
        # For padded multi-row batches (B > 1 with row padding), set cu_seqlens=None so attention_mask
        # drives 2D padded attention cleanly while unpadded_cu_seqlens stays available for varlen unpadding.
        if batch_size == 1 or not has_row_padding:
            cu_seqlens: torch.Tensor | None = torch.tensor(padded_cu_parts, dtype=torch.int32)
            assert int(cu_seqlens[-1].item()) == batch_size * max_len
            if cu_seqlens.numel() >= 2:
                exact_max_seg = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
                max_sub_seqlen = max(max_sub_seqlen, exact_max_seg)
                assert max_sub_seqlen >= exact_max_seg
        else:
            cu_seqlens = None

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "loss_weights": loss_weights,
            "ple_input_ids": ple_input_ids,
            "attention_mask": attention_mask,
            "seq_idx": seq_idx,
            "s3_fork_mask": s3_fork_mask,
            "visual_embeds": visual_embeds,
            "cu_seqlens": cu_seqlens,
            "unpadded_cu_seqlens": torch.tensor(unpadded_cu_parts, dtype=torch.int32),
            "max_seqlen": max_sub_seqlen,
            "has_s3": has_s3,
            "has_regular": has_regular,
            "has_multi_packed_seqs": has_multi_packed_seqs,
            "buckets": row_buckets,
        }
        return batch

    def materialize_inputs_embeds(
        self,
        batch: dict[str, Any],
        embed_tokens: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Convenience wrapper performing Hook 1 masked_scatter on a collated batch."""
        return scatter_offline_visual_embeds(
            input_ids=batch["input_ids"],
            visual_embeds=batch["visual_embeds"],
            embed_tokens=embed_tokens,
            video_token_id=self.video_token_id,
            image_token_id=self.image_token_id,
        )
