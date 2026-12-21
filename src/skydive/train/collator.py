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

        vis_chunks: list[torch.Tensor] = []
        unpadded_cu_parts: list[int] = [0]
        padded_cu_parts: list[int] = [0]
        max_sub_seqlen = 0
        unpadded_offset = 0
        padded_offset = 0
        has_row_padding = False

        for b_idx, it in enumerate(norm_items):
            L = lengths[b_idx]
            input_ids[b_idx, :L] = it["input_ids"]
            ple_input_ids[b_idx, :L] = it["ple_input_ids"]
            position_ids[:, b_idx, :L] = it["position_ids"]
            loss_weights[b_idx, :L] = it["loss_weights"]
            attention_mask[b_idx, :L] = 1

            vis = it["visual_embeds"]
            if vis.shape[0] > 0:
                vis_chunks.append(vis.to(dtype=torch.bfloat16))

            sub_cu = it["cu_seqlens"].tolist()
            for endpoint in sub_cu[1:]:
                unpadded_cu_parts.append(unpadded_offset + int(endpoint))
                padded_cu_parts.append(padded_offset + int(endpoint))
            unpadded_offset += L
            if L < max_len:
                has_row_padding = True
                # Isolate trailing pad tokens into their own masked (loss_weight=0) segment
                padded_cu_parts.append(padded_offset + max_len)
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
        else:
            cu_seqlens = None

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "loss_weights": loss_weights,
            "ple_input_ids": ple_input_ids,
            "attention_mask": attention_mask,
            "visual_embeds": visual_embeds,
            "cu_seqlens": cu_seqlens,
            "unpadded_cu_seqlens": torch.tensor(unpadded_cu_parts, dtype=torch.int32),
            "max_seqlen": max_sub_seqlen,
            "has_s3": has_s3,
            "has_regular": has_regular,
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
