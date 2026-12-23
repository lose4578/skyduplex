"""Comprehensive CPU unit tests for Skydive offline ViT cache, packing, ms-swift 4-hooks, and 32+32 relabeler."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from skydive.cache.extractor import (
    OfflineViTExtractor,
    StaticImageSampleInput,
    StreamingEpisodeInput,
    StreamingEvent,
)
from skydive.cache.packing import (
    MixedS3BatchSampler,
    PackedCacheDataset,
    SequencePacker,
    ThinkDropTransform,
    pack_samples,
)
from skydive.cache.schema import (
    IMAGE_TOKEN_ID,
    S3_FORK_LOSS_WEIGHT,
    VIDEO_TOKEN_ID,
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    TrainingMixEntry,
    compute_gate_params_hash,
    load_training_manifest,
    resolve_bucket_cache_dir,
    validate_bucket_path_isolation,
    write_training_manifest,
)
from skydive.perception.gate import DualKeyGateConfig
from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.tokens import (
    PROTOCOL_TOKENS,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VISION_END_ID,
    VISION_END_TOKEN,
    VISION_START_ID,
    VISION_START_TOKEN,
    bind_protocol_tokens,
)
from skydive.train.collator import SkydiveOfflineCollator
from skydive.train.relabel_32x32 import (
    DecisionTarget,
    Symmetric32x32Relabeler,
    decide_cot_label,
    is_action_hit,
    parse_action_completion,
)
from skydive.train.sft_runner import (
    SFTConfig,
    build_sft_dataset_and_dataloader,
    prepare_model_with_hooks,
    run_torch_sft_loop,
)
from skydive.train.swift_hooks import (
    CpuPinnedPLEWrapper,
    PositionIdsPassthroughHook,
    ProtocolTokenGradMaskHook,
    RouterEntropyMonitor,
    attach_skydive_hooks,
    compute_weighted_causal_lm_loss,
    drop_online_visual_and_mtp,
    forward_with_offline_visual_hooks,
    offload_ple_to_cpu_pinned,
    scatter_offline_visual_embeds,
)


# ---------------------------------------------------------------------------
# Lightweight Mock Tokenizer & Mock Qwen3.5 / Qwen4 VLM for CPU Tests
# ---------------------------------------------------------------------------


class _SimpleTokenizer:
    """Deterministic tokenizer supporting Qwen native vision IDs and zero-resize tail slots."""

    def __init__(self, vocab_size: int = 248320) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "\n": 1,
            " ": 2,
            "\n\n": 271,
            THINK_START_TOKEN: 100,
            THINK_END_TOKEN: 101,
            VISION_START_TOKEN: VISION_START_ID,
            VISION_END_TOKEN: VISION_END_ID,
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 1000
        self._tail_cursor = 248100
        self._vocab_size = vocab_size
        self.additional_special_tokens: list[str] = []
        self.pad_token_id = 0
        self.eos_token_id = 0
        self.unk_token_id = None

    def __len__(self) -> int:
        return self._tail_cursor

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, special_tokens_dict: dict[str, list[str]]) -> int:
        added = 0
        for tok in special_tokens_dict.get("additional_special_tokens", []):
            if tok not in self._vocab:
                tid = self._tail_cursor
                self._tail_cursor += 1
                self._vocab[tok] = tid
                self._id_to_tok[tid] = tok
                self.additional_special_tokens.append(tok)
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def convert_ids_to_tokens(self, tid: int) -> str | None:
        return self._id_to_tok.get(tid)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        # Split on whitespace while keeping tokens deterministic
        parts = text.split()
        ids: list[int] = []
        for p in parts:
            if p not in self._vocab:
                tid = self._next_id
                self._next_id += 1
                self._vocab[p] = tid
                self._id_to_tok[tid] = p
            ids.append(self._vocab[p])
        return ids


class _MockTextBackbone(nn.Module):
    """Minimal language backbone accepting inputs_embeds, [4, B, L] position_ids, and optional PLE."""

    def __init__(self, vocab_size: int, hidden_size: int, *, with_moe: bool = False, with_ple: bool = False) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_proj = nn.Linear(4, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Linear(hidden_size, hidden_size)
        self.last_position_ids: torch.Tensor | None = None
        self.last_ple_input_ids: torch.Tensor | None = None

        if with_moe:
            # Two mock MoE router linear layers matching Hook 4b naming
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            for idx, layer in enumerate(self.layers):
                mlp = nn.Module()
                mlp.gate = nn.Linear(hidden_size, 8, bias=False)
                layer.mlp = mlp
                if idx == 1:
                    # Force severe collapse onto expert 0 for layer 1
                    with torch.no_grad():
                        mlp.gate.weight.zero_()
                        mlp.gate.weight[0, :] = 10.0
        else:
            self.layers = nn.ModuleList()

        if with_ple:
            self.ple_embed_tokens = nn.Embedding(vocab_size, hidden_size)
        else:
            self.ple_embed_tokens = None

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        ple_input_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        self.last_position_ids = position_ids.detach().clone() if position_ids is not None else None
        self.last_ple_input_ids = ple_input_ids.detach().clone() if ple_input_ids is not None else None

        h = inputs_embeds
        if position_ids is not None:
            # Incorporate [4, B, L] M-RoPE coordinates directly into hidden states so any
            # overwrite/corruption of [4, B, L] changes logits measurably!
            pos_feat = position_ids.permute(1, 2, 0).to(dtype=h.dtype) * 1e-3  # [B, L, 4]
            h = h + self.pos_proj(pos_feat)
        if self.ple_embed_tokens is not None and ple_input_ids is not None:
            ple_vec = self.ple_embed_tokens(ple_input_ids)
            h = h + ple_vec.to(device=h.device, dtype=h.dtype) * 0.1
        for layer in self.layers:
            _ = layer.mlp.gate(h)
        return self.ffn(self.norm(h))


class _MockQwenVLM(nn.Module):
    """Minimal Qwen3.5/Qwen4-structured VLM with .model.visual, .model.language_model, .mtp, .lm_head."""

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 32,
        *,
        with_moe: bool = False,
        with_ple: bool = False,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = MockVisualEncoder(hidden_size=hidden_size)
        self.model.language_model = _MockTextBackbone(
            vocab_size=vocab_size, hidden_size=hidden_size, with_moe=with_moe, with_ple=with_ple
        )
        self.mtp = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.get_rope_index_called = 0

    def get_input_embeddings(self) -> nn.Module:
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def get_rope_index(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self.get_rope_index_called += 1
        raise AssertionError("Dense get_rope_index should have been bypassed by Hook 2!")

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        ple_input_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.model.language_model.embed_tokens(input_ids)
            if pixel_values is not None and self.model.visual is not None:
                vis_out = self.model.visual(pixel_values, grid_thw=grid_thw)
                vis_mask = (input_ids == VIDEO_TOKEN_ID) | (input_ids == IMAGE_TOKEN_ID)
                inputs_embeds = inputs_embeds.masked_scatter(
                    vis_mask.unsqueeze(-1).expand_as(inputs_embeds),
                    vis_out.to(dtype=inputs_embeds.dtype),
                )
        hidden = self.model.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            ple_input_ids=ple_input_ids,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(hidden)
        return {"logits": logits}


def _make_sample(
    sample_id: str,
    *,
    bucket: str = "bucket1_farm",
    seq_len: int = 24,
    n_quads: int = 2,
    d_llm: int = 32,
    is_s3_fork: bool = False,
    with_think: bool = False,
    s3_exempt_think: bool = False,
    static_image: bool = False,
    seed: int = 0,
) -> CachedSample:
    gen = torch.Generator().manual_seed(seed + 13)
    vis_tok = IMAGE_TOKEN_ID if static_image else VIDEO_TOKEN_ID
    n_vis = 4 * n_quads
    assert seq_len >= n_vis + 12

    ids = torch.randint(10, 80, (seq_len,), dtype=torch.int64, generator=gen)
    # Place visual tokens starting at index 4 (mod-4 aligned!)
    ids[3] = VISION_START_ID
    ids[4 : 4 + n_vis] = vis_tok
    ids[4 + n_vis] = VISION_END_ID

    quad_coords = torch.tensor([[0, 4 * q] for q in range(n_quads)], dtype=torch.int32)
    expanded_coords = [(0, 4 * q + off) for q in range(n_quads) for off in range(4)]

    loss_weights = torch.zeros(seq_len, dtype=torch.float32)
    sup_start = 4 + n_vis + 1
    loss_weights[sup_start:] = 1.0

    think_spans: list[ThinkSpan] = []
    if with_think:
        t_start = sup_start
        t_end = min(seq_len - 2, t_start + 5)
        ids[t_start] = 100  # <think>
        ids[t_end - 1] = 101  # </think>
        think_spans.append(
            ThinkSpan(
                start=t_start,
                end=t_end,
                step_idx=0,
                is_s3_exempt=s3_exempt_think,
                content_start=t_start + 1,
                content_end=t_end - 1,
            )
        )

    s3_fork_indices: list[int] = []
    if is_s3_fork:
        fork_idx = sup_start + 1
        loss_weights[fork_idx] = S3_FORK_LOSS_WEIGHT
        s3_fork_indices = [fork_idx]

    mrope = compute_sparse_mrope_positions(
        input_ids=ids,
        visual_coords=expanded_coords,
        grid_hw=(4, max(4, 4 * n_quads)),
        mode="full_canvas",
    )
    vis_embeds = torch.randn((n_vis, d_llm), generator=gen).to(torch.bfloat16)

    meta = CacheSampleMeta(
        sample_id=sample_id,
        bucket=bucket,
        scenario_type="s3_fork_pos" if is_s3_fork else ("static_agentnet" if static_image else "regular"),
        is_s3_fork=is_s3_fork,
        think_spans=think_spans,
        script_id=f"script_{sample_id}",
        variant_id="v0",
        visual_token_id=vis_tok,
        s3_fork_token_indices=s3_fork_indices,
    )
    sample = CachedSample(
        visual_embeds=vis_embeds,
        quad_coords=quad_coords,
        input_ids=ids,
        position_ids=mrope.position_ids,
        loss_weights=loss_weights,
        ple_input_ids=mrope.ple_input_ids,
        meta=meta,
    )
    sample.validate(strict_s3_weights=True)
    return sample


# ---------------------------------------------------------------------------
# 1. Cache Schema, Physical Bucket Isolation & Sharded I/O
# ---------------------------------------------------------------------------


def test_schema_physical_bucket_isolation_and_key_hash(tmp_path: Path) -> None:
    g_hash = compute_gate_params_hash({"tau_sem_floor": 0.04, "k_sigma": 3.0})
    spec1 = CacheKeySpec("Qwen/Qwen3.5-4B", (22, 40), "lossless", g_hash)
    spec2 = CacheKeySpec("Qwen/Qwen3.5-4B", (22, 40), "4mbps", g_hash)
    spec3 = CacheKeySpec("Qwen/Qwen4-35B-A3B", (22, 40), "lossless", g_hash)
    assert spec1.cache_key_hash() != spec2.cache_key_hash()
    assert spec1.cache_key_hash() != spec3.cache_key_hash()

    clean_dir = resolve_bucket_cache_dir(tmp_path, "bucket1_farm", spec1.cache_key_hash())
    res_dir = resolve_bucket_cache_dir(tmp_path, "bucket4_showui", spec1.cache_key_hash())
    assert "clean" in clean_dir.parts and "research_only" not in clean_dir.parts
    assert "research_only" in res_dir.parts and "clean" not in res_dir.parts

    with pytest.raises(ValueError, match="isolation"):
        validate_bucket_path_isolation(tmp_path / "research_only" / "bucket1_farm", "bucket1_farm")
    with pytest.raises(ValueError, match="isolation"):
        validate_bucket_path_isolation(tmp_path / "clean" / "bucket4_showui", "bucket4_showui")

    # Write clean & research_only shards and verify allow_research_only=False blocks research_only
    with CacheShardWriter(tmp_path, "bucket1_farm", spec1, max_samples_per_shard=2) as w:
        for i in range(3):
            w.add(_make_sample(f"c{i}", bucket="bucket1_farm", seed=i))
        m_clean = w.close()
    assert len(m_clean.shards) == 2

    with CacheShardWriter(tmp_path, "bucket4_showui", spec1) as w:
        w.add(_make_sample("r0", bucket="bucket4_showui", seed=99))
        w.close()

    with pytest.raises(ValueError, match="research_only"):
        CacheShardReader([clean_dir, res_dir], allow_research_only=False)

    reader = CacheShardReader([clean_dir, res_dir], allow_research_only=True)
    assert len(reader) == 4
    s0 = reader[0]
    assert s0.visual_embeds.dtype == torch.bfloat16
    assert s0.loss_weights.dtype == torch.float32
    assert s0.position_ids.shape == (4, s0.input_ids.shape[0])

    # Manifest symmetry: reject tampered trust_tier in load_training_manifest
    manifest_path = tmp_path / "mix.json"
    write_training_manifest(
        manifest_path,
        [
            TrainingMixEntry(
                bucket="bucket1_farm",
                trust_tier="clean",
                cache_dir=str(clean_dir),
                target_weight=1.0,
                cache_key_hash=spec1.cache_key_hash(),
                vit_model_id=spec1.vit_model_id,
            )
        ],
        allow_research_only=False,
    )
    loaded = load_training_manifest(manifest_path, allow_research_only=False)
    assert len(loaded["entries"]) == 1

    # Tamper trust_tier and ensure load_training_manifest rejects it
    loaded["entries"][0]["trust_tier"] = "research_only"
    manifest_path.write_text(json.dumps(loaded), encoding="utf-8")
    with pytest.raises(ValueError, match="trust_tier mismatch"):
        load_training_manifest(manifest_path, allow_research_only=True)


def test_schema_strict_s3_and_bucket3_validation() -> None:
    # 1. Valid S3 sample passes
    s3_ok = _make_sample("s3_ok", is_s3_fork=True)
    assert s3_ok.meta.has_s3_downweighted_tokens

    # 2. Post-fork token mistakenly weighted 0.20 MUST fail validation!
    s3_bad_post = _make_sample("s3_bad_post", is_s3_fork=True)
    fork_idx = s3_bad_post.meta.s3_fork_token_indices[0]
    s3_bad_post.loss_weights[fork_idx + 1] = S3_FORK_LOSS_WEIGHT
    with pytest.raises(ValueError, match="Downweighted tokens"):
        s3_bad_post.validate(strict_s3_weights=True)

    # 3. Adjacent S3 fork indices MUST fail validation!
    s3_bad_adj = _make_sample("s3_bad_adj", is_s3_fork=True)
    s3_bad_adj.loss_weights[fork_idx + 1] = S3_FORK_LOSS_WEIGHT
    s3_bad_adj.meta.s3_fork_token_indices.append(fork_idx + 1)
    with pytest.raises(ValueError, match="Adjacent S3 fork"):
        s3_bad_adj.validate(strict_s3_weights=True)

    # 4. Bucket 3 AgentNet with VIDEO_TOKEN_ID MUST fail validation!
    b3_ok = _make_sample("b3_ok", bucket="bucket3_agentnet", static_image=True)
    assert b3_ok.meta.visual_token_id == IMAGE_TOKEN_ID

    b3_bad = _make_sample("b3_bad", bucket="bucket3_agentnet", static_image=True)
    b3_bad.input_ids[4] = VIDEO_TOKEN_ID
    b3_bad.ple_input_ids[4] = VIDEO_TOKEN_ID
    with pytest.raises(ValueError, match="VIDEO_TOKEN_ID"):
        b3_bad.validate(strict_s3_weights=True)


# ---------------------------------------------------------------------------
# 2. Offline ViT Extractor (Streaming 1x4 Quads + Static Bucket 3)
# ---------------------------------------------------------------------------


def test_offline_vit_extractor_streaming_and_static(tmp_path: Path) -> None:
    tok = _SimpleTokenizer()
    ptok = bind_protocol_tokens(tok)
    vit_mod = MockVisualEncoder(hidden_size=32)
    vit = FrozenStaticPairViT(vit_mod, model_id="Qwen/Qwen3.5-4B")
    extractor = OfflineViTExtractor(
        vit,
        tok,
        protocol_tokens=ptok,
        gate_config=DualKeyGateConfig(tau_sem_floor=0.02),
        target_size=(128, 64),  # 2x4 merged grid -> 2 quads per full frame
        vit_batch_size=2,
    )

    frame0 = np.zeros((64, 128, 3), dtype=np.uint8)
    frame1 = frame0.copy()  # identical -> gated out!
    frame2 = frame0.copy()
    frame2[0:32, 0:64, :] = 220  # local change in top-left quad

    ep = StreamingEpisodeInput(
        sample_id="ep0",
        bucket="bucket1_farm",
        scenario_type="s3_fork_pos",
        frames=[frame0, frame1, frame2],
        frame_timestamps_sec=[0.0, 0.5, 1.0],
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="sys"),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="open settings"),
            StreamingEvent(kind="wait_heartbeat", timestamp_sec=0.5),
            StreamingEvent(
                kind="model_think",
                timestamp_sec=1.0,
                text="Wait modal appeared",
                is_s3_fork_start=True,
                is_s3_exempt=True,
                step_idx=0,
            ),
            StreamingEvent(kind="model_output", timestamp_sec=1.0, text="<|act|>click(100,200)<|/act|>"),
        ],
        script_id="sc0",
    )
    manifest_s = extractor.extract_streaming_episodes_to_cache(
        [ep], cache_root=tmp_path, bucket="bucket1_farm"
    )
    assert manifest_s.total_samples == 1
    assert manifest_s.total_s3_samples == 1

    # Verify extracted sample has 1x4 quads, mod-4 aligned <|video_pad|>, and single 0.20 fork token
    cache_dir = resolve_bucket_cache_dir(tmp_path, "bucket1_farm", manifest_s.cache_key.cache_key_hash())
    sample = CacheShardReader(cache_dir, allow_research_only=False)[0]
    assert sample.visual_embeds.dtype == torch.bfloat16
    assert sample.quad_coords.shape[0] == sample.visual_embeds.shape[0] // 4
    assert len(sample.meta.s3_fork_token_indices) == 1
    fork_i = sample.meta.s3_fork_token_indices[0]
    assert math.isclose(float(sample.loss_weights[fork_i].item()), 0.20, abs_tol=1e-4)
    assert math.isclose(float(sample.loss_weights[fork_i + 1].item()), 1.0, abs_tol=1e-4)

    # Static Bucket 3 AgentNet extraction
    static_item = StaticImageSampleInput(
        sample_id="ag0",
        bucket="bucket3_agentnet",
        image=frame2,
        prompt_prefix_text="Click submit",
        prompt_suffix_text="Action:",
        target_text="click(500, 500)",
    )
    manifest_b3 = extractor.extract_static_samples_to_cache(
        [static_item], cache_root=tmp_path, bucket="bucket3_agentnet"
    )
    b3_dir = resolve_bucket_cache_dir(tmp_path, "bucket3_agentnet", manifest_b3.cache_key.cache_key_hash())
    b3_sample = CacheShardReader(b3_dir, allow_research_only=False)[0]
    assert int((b3_sample.input_ids == IMAGE_TOKEN_ID).sum().item()) == 8  # 2x4 merged grid
    assert int((b3_sample.input_ids == VIDEO_TOKEN_ID).sum().item()) == 0


# ---------------------------------------------------------------------------
# 3. Hook 1 (Drop ViT/MTP + Offline Scatter Parity) & Hook 2 ([4, B, L] Passthrough)
# ---------------------------------------------------------------------------


def test_hook1_scatter_parity_and_drop_visual_mtp() -> None:
    torch.manual_seed(7)
    model = _MockQwenVLM(vocab_size=248320, hidden_size=32)
    model.eval()

    # Build a synthetic full-frame input matching MockVisualEncoder
    from skydive.perception.resize import build_static_pair_patches, preprocess_frame

    frame = np.random.default_rng(0).integers(0, 255, size=(64, 128, 3), dtype=np.uint8)
    frame_chw, (h_m, w_m) = preprocess_frame(frame, target_size=(128, 64), dtype=torch.float32)
    pixel_values, grid_thw = build_static_pair_patches(frame_chw)
    n_vis = h_m * w_m

    input_ids = torch.tensor([[10, 11, 12, VISION_START_ID] + [VIDEO_TOKEN_ID] * n_vis + [VISION_END_ID, 20, 21]])
    coords = [(h, w) for h in range(h_m) for w in range(w_m)]
    pos_4 = compute_sparse_mrope_positions(input_ids[0], coords, grid_hw=(h_m, w_m)).position_ids.unsqueeze(1)

    # Online forward with model.visual intact
    with torch.no_grad():
        online_vis_bf16 = model.model.visual(pixel_values, grid_thw=grid_thw).to(torch.bfloat16)
        # Compare online BF16 visual embeds vs offline scattered BF16 embeds
        online_out = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            grid_thw=grid_thw,
            position_ids=pos_4,
        )["logits"]

    # Now drop online visual & MTP (Hook 1) and run offline masked_scatter
    hooks = attach_skydive_hooks(model, drop_visual=True, drop_mtp=True, strict_4d_position_ids=True)
    assert hooks.drop_report["dropped_visual"] is True
    assert hooks.drop_report["dropped_mtp"] is True
    assert hooks.drop_report["freed_params"] > 0
    assert model.model.visual is None
    assert model.mtp is None

    batch = {
        "input_ids": input_ids,
        "visual_embeds": online_vis_bf16,
        "position_ids": pos_4,
        "loss_weights": torch.ones_like(input_ids, dtype=torch.float32),
        "ple_input_ids": input_ids.clone(),
    }
    with torch.no_grad():
        offline_out, _ = forward_with_offline_visual_hooks(
            model, batch, position_hook=hooks.position_hook
        )
    max_diff = float((online_out - offline_out["logits"]).abs().max().item())
    assert max_diff < 1e-2, f"Offline scatter vs online ViT logit mismatch: {max_diff}"

    # Verify Hook 2 delivered exact [4, B, L] position_ids to language_model without calling get_rope_index
    assert model.get_rope_index_called == 0
    assert hooks.position_hook.passthrough_calls == 1
    assert hooks.position_hook.last_position_ids_shape == tuple(pos_4.shape)
    assert torch.equal(model.model.language_model.last_position_ids, pos_4)

    # Verify Hook 2 recovers [4, B, L] even if an outer caller mistakenly passes flattened 2D [B, L]
    flat_2d = torch.arange(input_ids.shape[1]).unsqueeze(0)
    with hooks.position_hook.bind_position_ids(pos_4):
        _ = model(
            inputs_embeds=scatter_offline_visual_embeds(
                input_ids, online_vis_bf16, model.get_input_embeddings()
            ),
            position_ids=flat_2d,
        )
    assert torch.equal(model.model.language_model.last_position_ids, pos_4)

    # Verify calling get_rope_index without bound [4, B, L] raises RuntimeError
    with pytest.raises(RuntimeError, match="without bound"):
        model.get_rope_index(input_ids)


# ---------------------------------------------------------------------------
# 4. Hook 3: Per-Token 0.20 S3 Loss Weighting + Global Valid-Token Denominator
# ---------------------------------------------------------------------------


def test_hook3_s3_020_weighting_and_global_denominator_equivalence() -> None:
    torch.manual_seed(11)
    vocab = 32
    # Construct asymmetric 2-rank batches:
    # Rank 0: 1 S3 fork token (0.20) + 3 post-fork tokens (1.0) = 4 valid tokens
    # Rank 1: 12 regular tokens (1.0) = 12 valid tokens
    # Global valid tokens = 16
    logits_r0 = torch.randn(1, 6, vocab, requires_grad=True)
    ids_r0 = torch.randint(0, vocab, (1, 6))
    w_r0 = torch.tensor([[0.0, 0.0, 0.20, 1.0, 1.0, 1.0]], dtype=torch.float32)

    logits_r1 = torch.randn(1, 14, vocab, requires_grad=True)
    ids_r1 = torch.randint(0, vocab, (1, 14))
    w_r1 = torch.tensor([[0.0, 0.0] + [1.0] * 12], dtype=torch.float32)

    # Reference: exact single combined global batch with denominator = 16
    out_r0_ref = compute_weighted_causal_lm_loss(
        logits_r0, ids_r0, w_r0, global_valid_tokens_override=16.0, distributed_world_size_override=1, return_details=True
    )
    out_r1_ref = compute_weighted_causal_lm_loss(
        logits_r1, ids_r1, w_r1, global_valid_tokens_override=16.0, distributed_world_size_override=1, return_details=True
    )
    total_ref_loss = out_r0_ref.loss + out_r1_ref.loss
    grad_r0_ref, grad_r1_ref = torch.autograd.grad(total_ref_loss, (logits_r0, logits_r1))

    # DDP simulation (world_size=2): DDP averages per-rank gradients (0.5 * grad_r0_ddp, 0.5 * grad_r1_ddp)
    out_r0_ddp = compute_weighted_causal_lm_loss(
        logits_r0, ids_r0, w_r0, global_valid_tokens_override=16.0, distributed_world_size_override=2, return_details=True
    )
    out_r1_ddp = compute_weighted_causal_lm_loss(
        logits_r1, ids_r1, w_r1, global_valid_tokens_override=16.0, distributed_world_size_override=2, return_details=True
    )
    grad_r0_ddp = torch.autograd.grad(out_r0_ddp.loss, logits_r0)[0] * 0.5
    grad_r1_ddp = torch.autograd.grad(out_r1_ddp.loss, logits_r1)[0] * 0.5

    assert torch.allclose(grad_r0_ddp, grad_r0_ref, atol=1e-6)
    assert torch.allclose(grad_r1_ddp, grad_r1_ref, atol=1e-6)
    assert out_r0_ddp.s3_fork_token_count == 1
    assert out_r0_ddp.regular_token_count == 3

    # Verify masked token position (index 0 predicting index 1 with w=0.0) has EXACT zero gradient
    assert float(grad_r0_ddp[0, 0].abs().max().item()) == 0.0

    # Verify S3 0.20 fork token vs 1.0 post-fork token exact 1/5 gradient ratio under identical logits/targets
    same_logits = torch.zeros(1, 3, vocab, requires_grad=True)
    same_ids = torch.tensor([[0, 5, 5]])
    same_w = torch.tensor([[0.0, 0.20, 1.0]], dtype=torch.float32)
    loss = compute_weighted_causal_lm_loss(same_logits, same_ids, same_w)
    g = torch.autograd.grad(loss, same_logits)[0]
    ratio = float(g[0, 0].norm().item() / g[0, 1].norm().item())
    assert math.isclose(ratio, 0.20, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# 5. Hook 4: 8-Token Grad Mask + MoE Router Entropy + CPU-Pinned PLE
# ---------------------------------------------------------------------------


def test_hook4_protocol_grad_mask_router_entropy_and_cpu_ple() -> None:
    torch.manual_seed(3)
    vocab = 512
    hidden = 16
    model = _MockQwenVLM(vocab_size=vocab, hidden_size=hidden, with_moe=True, with_ple=True)
    protocol_ids = list(range(500, 508))  # 8 protocol token tail slots

    # Verify PLE parity before vs after CPU-pinned offload
    ple_ids = torch.randint(0, vocab, (2, 10))
    ref_ple_out = model.model.language_model.ple_embed_tokens(ple_ids).detach().clone()

    offloaded = offload_ple_to_cpu_pinned(model, pin_memory=False)
    assert len(offloaded) == 1
    ple_mod = model.model.language_model.ple_embed_tokens
    assert isinstance(ple_mod, CpuPinnedPLEWrapper)
    assert ple_mod.weight.device.type == "cpu"
    assert torch.allclose(ple_mod(ple_ids), ref_ple_out, atol=1e-6)
    ple_mod.prefetch(ple_ids, target_device="cpu")
    assert torch.allclose(ple_mod(ple_ids), ref_ple_out, atol=1e-6)

    # Attach 8-token grad mask + Router entropy monitor
    grad_hook = ProtocolTokenGradMaskHook(protocol_ids).attach(model)
    router_mon = RouterEntropyMonitor(top_k=2, collapse_max_load_multiplier=2.0).attach(model)

    inp = torch.randint(0, 100, (2, 8))
    inp[0, 3] = protocol_ids[0]
    inp[1, 5] = protocol_ids[7]
    pos = torch.zeros((4, 2, 8), dtype=torch.int64)
    out = model(
        inputs_embeds=model.get_input_embeddings()(inp),
        position_ids=pos,
        ple_input_ids=inp,
    )["logits"]
    loss = out.float().pow(2).mean()
    loss.backward()

    # Check embed_tokens and lm_head gradients are non-zero ONLY on the 8 protocol rows
    for param in (model.get_input_embeddings().weight, model.get_output_embeddings().weight):
        assert param.grad is not None
        row_norms = param.grad.abs().sum(dim=-1)
        non_zero_rows = set(torch.nonzero(row_norms > 0, as_tuple=False).squeeze(-1).tolist())
        assert non_zero_rows.issubset(set(protocol_ids))
        assert len(non_zero_rows) > 0

    # Check Router entropy monitor flagged collapsed layer 1
    metrics = router_mon.get_metrics()
    assert "router/mean_entropy" in metrics
    assert metrics["router/collapse_alert_layers"] >= 1.0
    grad_hook.remove()
    router_mon.remove()


# ---------------------------------------------------------------------------
# 6. SFT-v1 Think-Drop S3 Exemption + Mixed-Batch Enforcement + cu_seqlens Packing
# ---------------------------------------------------------------------------


def test_think_drop_exempts_s3_and_shifts_mrope_positions() -> None:
    td = ThinkDropTransform(drop_prob=1.0, empty_think_token_ids=(271,), seed=123)

    # Regular sample with think span -> MUST be dropped to <think>\n\n</think>
    reg = _make_sample("reg_think", seq_len=30, with_think=True, is_s3_fork=False, s3_exempt_think=False)
    orig_len = reg.input_ids.shape[0]
    dropped = td(reg)
    assert dropped.input_ids.shape[0] < orig_len
    span = dropped.meta.think_spans[0]
    assert dropped.input_ids[span.content_start : span.content_end].tolist() == [271]
    assert dropped.position_ids.shape == (4, dropped.input_ids.shape[0])
    # Monotonic 1D pos_ids intact after shift
    assert dropped.position_ids[0].tolist() == list(range(dropped.input_ids.shape[0]))
    dropped.validate(strict_s3_weights=True)

    # S3-exempt think span -> MUST NEVER be dropped even at drop_prob=1.0!
    s3_exempt = _make_sample(
        "s3_exempt", seq_len=30, with_think=True, is_s3_fork=True, s3_exempt_think=True
    )
    kept = td(s3_exempt)
    assert torch.equal(kept.input_ids, s3_exempt.input_ids)
    assert torch.equal(kept.position_ids, s3_exempt.position_ids)
    assert torch.equal(kept.loss_weights, s3_exempt.loss_weights)

    # Defensive fallback: S3 sample with is_s3_fork=True & unannotated think span -> STILL exempt!
    s3_unannotated = _make_sample(
        "s3_unann", seq_len=30, with_think=True, is_s3_fork=True, s3_exempt_think=False
    )
    kept2 = td(s3_unannotated)
    assert torch.equal(kept2.input_ids, s3_unannotated.input_ids)


def test_mixed_batch_enforcement_packer_sampler_and_collator(tmp_path: Path) -> None:
    spec = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "lossless", "abcd1234abcd1234")
    with CacheShardWriter(tmp_path, "bucket1_farm", spec) as w:
        for i in range(6):
            w.add(_make_sample(f"reg_{i}", seq_len=32, is_s3_fork=False, seed=i))
        for j in range(3):
            w.add(_make_sample(f"s3_{j}", seq_len=32, is_s3_fork=True, seed=100 + j))
        m = w.close()

    cache_dir = resolve_bucket_cache_dir(tmp_path, "bucket1_farm", m.cache_key.cache_key_hash())
    reader = CacheShardReader(cache_dir, allow_research_only=False)

    # 1. Pure S3 packing MUST raise ValueError
    s3_only_metas = [reader.get_meta(i) for i in range(len(reader)) if reader.get_meta(i).is_s3_fork]
    with pytest.raises(ValueError, match="pure 0.20-weight S3"):
        SequencePacker(max_seq_len=128, forbid_pure_s3_bins=True).pack_metadata(s3_only_metas)

    # 2. Mixed dataset packing produces ZERO pure S3 bins and valid cu_seqlens
    ds = PackedCacheDataset(reader, max_seq_len=96, forbid_pure_s3_bins=True, seed=7)
    assert all(not b.is_pure_s3 for b in ds.bins)
    packed0 = ds[0]
    assert packed0.cu_seqlens[0].item() == 0
    assert packed0.cu_seqlens[-1].item() == packed0.input_ids.shape[0]
    # Every sub-sequence start token has loss_weight == 0.0 (zero cross-sample CE leakage)
    for start_idx in packed0.cu_seqlens[:-1].tolist():
        assert float(packed0.loss_weights[start_idx].item()) == 0.0

    # 3. MixedS3BatchSampler rejects pure-S3 batch_size=1 and enforces >=1 regular per batch for batch_size>=2
    with pytest.raises(ValueError, match="pure 0.20-weight"):
        MixedS3BatchSampler([True, False, False], batch_size=1)

    sampler = MixedS3BatchSampler(
        is_s3_flags=[True, True, True, False, False, False, False, False, False],
        batch_size=3,
        min_regular_per_batch=1,
        num_replicas=2,
        rank=0,
    )
    for batch_indices in sampler:
        assert any(not sampler.is_pure_s3_flags[i] for i in batch_indices)

    # 4. Collator directly rejects manually constructed pure-S3 microbatch
    collator = SkydiveOfflineCollator(enforce_mixed_s3_batch=True)
    s3_sample = _make_sample("pure_s3", is_s3_fork=True)
    with pytest.raises(ValueError, match="Pure 0.20-weight S3-only"):
        collator([s3_sample])


# ---------------------------------------------------------------------------
# 7. 32+32 Symmetric Relabeler & YAML Config / End-to-End CPU SFT Smoke Loop
# ---------------------------------------------------------------------------


def test_relabel_32x32_decision_rule_and_flipped_output(tmp_path: Path) -> None:
    # Math check: c = 0.0025 * 30 = 0.075
    keep, p0, pcot, c = decide_cot_label(
        hits_empty=16, n_empty=32, hits_cot=24, n_cot=32, mean_think_toks=30.0, lambda_tok=0.0025
    )
    assert math.isclose(p0, 0.5) and math.isclose(pcot, 0.75) and math.isclose(c, 0.075)
    assert keep is True  # 0.75 - 0.075 = 0.675 > 0.50

    keep2, _, _, _ = decide_cot_label(
        hits_empty=22, n_empty=32, hits_cot=24, n_cot=32, mean_think_toks=30.0, lambda_tok=0.0025
    )
    assert keep2 is False  # 0.75 - 0.075 = 0.675 <= 0.6875 -> flip to 0-CoT!

    # Action parsing + bbox hit check
    parsed = parse_action_completion("<think>check btn</think><|act|>click(520, 480)<|/act|>")
    tgt = DecisionTarget(
        script_id="sc1",
        step_idx=2,
        prefix_end_idx=10,
        action_type="click",
        current_has_cot=True,
        target_bbox_norm=(0.50, 0.45, 0.55, 0.52),
    )
    assert is_action_hit(parsed, tgt) is True

    # End-to-end relabeler with deterministic mock sampler
    sample = _make_sample("rel0", seq_len=24)

    def _mock_sampler(
        _s: CachedSample, target: DecisionTarget, use_cot: bool, n: int
    ) -> list[tuple[str, int]]:
        if target.step_idx == 0:
            # Easy intuitive step: both 0-CoT and CoT hit 30/32 -> flips CoT -> 0-CoT!
            return [("<|act|>click(520, 480)<|/act|>", 30 if use_cot else 0)] * 30 + [
                ("<|act|>click(10, 10)<|/act|>", 30 if use_cot else 0)
            ] * (n - 30)
        # Hard step: 0-CoT hits 10/32, CoT hits 28/32 -> keeps CoT!
        hits = 28 if use_cot else 10
        return [("<|act|>click(520, 480)<|/act|>", 25 if use_cot else 0)] * hits + [
            ("<|act|>click(10, 10)<|/act|>", 25 if use_cot else 0)
        ] * (n - hits)

    relabeler = Symmetric32x32Relabeler(sampler_fn=_mock_sampler, n_empty=32, n_cot=32, lambda_tok=0.0025)
    t0 = DecisionTarget("sc_flip", 0, 10, "click", current_has_cot=True, target_bbox_norm=(0.50, 0.45, 0.55, 0.52))
    t1 = DecisionTarget("sc_keep", 1, 10, "click", current_has_cot=True, target_bbox_norm=(0.50, 0.45, 0.55, 0.52))
    t2 = DecisionTarget("sc_s3", 2, 10, "click", current_has_cot=True, is_s3_exempt=True, target_bbox_norm=(0.50, 0.45, 0.55, 0.52))

    summary = relabeler.run_all([(sample, t0), (sample, t1), (sample, t2)], output_dir=tmp_path / "relabel")
    assert summary["flipped_step_count"] == 1
    assert summary["flipped_scripts"] == ["sc_flip"]
    assert (tmp_path / "relabel" / "flipped_steps.jsonl").is_file()


def test_yaml_configs_and_end_to_end_cpu_sft_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "src" / "skydive" / "train" / "configs"
    for name in (
        "smoke_showui.yaml",
        "sft_v1_4b.yaml",
        "sft_v2_4b.yaml",
        "tier_b_pp_4b_v2.yaml",
        "qwen4_35b_full_fsdp2.yaml",
    ):
        cfg = SFTConfig.from_yaml(cfg_dir / name)
        cfg.validate()

    # Verify ${SKY_OSS_CKPT} / ${SKY_OSS_DATA} / ${SKY_LOG_DIR} expansion (portable defaults + env overrides)
    monkeypatch.delenv("SKY_OSS_CKPT", raising=False)
    monkeypatch.delenv("SKY_OSS_DATA", raising=False)
    monkeypatch.delenv("SKY_LOG_DIR", raising=False)
    cfg_4b_def = SFTConfig.from_yaml(cfg_dir / "tier_b_pp_4b_v2.yaml")
    assert cfg_4b_def.model_path == "./checkpoints/sft_v2/tier_b_pp_4b_full/final"
    assert cfg_4b_def.output_dir == "./checkpoints/sft_v2/tier_b_pp_4b_v2_1"
    assert cfg_4b_def.live_log_dir == "./logs/live_tier_b_pp_4b_v2_1"
    assert cfg_4b_def.training_manifest == "./data/vit_cache_tier_b_pp_corners/tier_b_pp_4b_v2_1_manifest.json"
    assert cfg_4b_def.force_corner_anchors is True

    monkeypatch.setenv("SKY_OSS_CKPT", "/custom/ckpt")
    monkeypatch.setenv("SKY_OSS_DATA", "/custom/data")
    monkeypatch.setenv("SKY_LOG_DIR", "/custom/logs")
    cfg_q4_env = SFTConfig.from_yaml(cfg_dir / "qwen4_35b_full_fsdp2.yaml")
    cfg_q4_env.validate()
    assert cfg_q4_env.model_path == "/custom/ckpt/models/Qwen4-35B-A3B"
    assert cfg_q4_env.output_dir == "/custom/ckpt/sft_v2/qwen4_35b_full_fsdp2"
    assert cfg_q4_env.live_log_dir == "/custom/logs/live_qwen4_35b_full_fsdp2"
    assert cfg_q4_env.training_manifest == "/custom/data/vit_cache_qwen4_corners/qwen4_35b_full_corners_manifest.json"
    assert cfg_q4_env.force_corner_anchors is True

    # SFT-v2 MUST reject non-zero think_drop_prob and SFT-v1 base checkpoint
    with pytest.raises(ValueError, match="think_drop_prob == 0.0"):
        SFTConfig(stage="sft_v2", think_drop_prob=0.3, cache_dirs=[str(tmp_path)]).validate()
    with pytest.raises(ValueError, match="clean official base"):
        SFTConfig(
            stage="sft_v2",
            think_drop_prob=0.0,
            model_path="./checkpoints/sft_v1/qwen3_5_4b",
            cache_dirs=[str(tmp_path)],
        ).validate()

    # End-to-end 2-step CPU training loop with MockQwenVLM
    spec = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "lossless", "1111222233334444")
    with CacheShardWriter(tmp_path / "cache", "bucket1_farm", spec) as w:
        for i in range(4):
            w.add(_make_sample(f"r{i}", seq_len=24, with_think=True, is_s3_fork=False, seed=i))
        w.add(_make_sample("s3_0", seq_len=24, with_think=True, is_s3_fork=True, s3_exempt_think=True, seed=77))
        m = w.close()

    cdir = resolve_bucket_cache_dir(tmp_path / "cache", "bucket1_farm", m.cache_key.cache_key_hash())
    cfg = SFTConfig(
        stage="sft_v1",
        run_name="cpu_smoke",
        model_path="mock",
        output_dir=str(tmp_path / "out"),
        cache_dirs=[str(cdir)],
        allow_research_only=False,
        max_seq_len=96,
        think_drop_prob=0.40,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=1.0,
        max_steps=2,
        bf16=False,
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        logging_steps=1,
        save_steps=0,
    )
    cfg.validate()

    model = _MockQwenVLM(vocab_size=248320, hidden_size=32)
    model, hooks = prepare_model_with_hooks(model, cfg)
    dataset, sampler, collator, _ = build_sft_dataset_and_dataloader(cfg)
    result = run_torch_sft_loop(
        model,
        cfg,
        dataset=dataset,
        sampler=sampler,
        collator=collator,
        hooks=hooks,
        device="cpu",
    )
    assert result["global_step"] == 2
    assert result["drop_report"]["dropped_visual"] is True
    assert result["drop_report"]["dropped_mtp"] is True
    assert result["position_ids_passthrough_calls"] == 2
    assert result["last_position_ids_shape"][0] == 4
    assert (tmp_path / "out" / "final" / "pytorch_model.bin").is_file()


# ---------------------------------------------------------------------------
# 8. Regression Tests for #48 Audit Findings
# ---------------------------------------------------------------------------


def test_hook2_prefill_plus_incremental_decode_under_bind_position_ids() -> None:
    torch.manual_seed(17)
    model = _MockQwenVLM(vocab_size=248320, hidden_size=32)
    hooks = attach_skydive_hooks(model, drop_visual=True, drop_mtp=True, strict_4d_position_ids=True)

    # Prefill with sparse M-RoPE [4, B=2, L=10] where final token has 1D=9, s=45
    B, L_pre = 2, 10
    pos_pre = torch.zeros((4, B, L_pre), dtype=torch.int64)
    pos_pre[0] = torch.arange(L_pre).unsqueeze(0).expand(B, -1)
    pos_pre[1:] = (torch.arange(L_pre) + 36).view(1, 1, L_pre).expand(3, B, -1)
    emb_pre = torch.randn(B, L_pre, 32)
    emb_step = torch.randn(B, 1, 32)
    dummy_ids_1 = torch.ones((B, 1), dtype=torch.int64)

    with hooks.position_hook.bind_position_ids(pos_pre):
        # Step 0: prefill
        _ = model(inputs_embeds=emb_pre, position_ids=pos_pre, use_cache=True)
        assert torch.equal(model.model.language_model.last_position_ids, pos_pre)

        # Steps 1..3: 1-token autoregressive decode (simulating model.generate passing 2D [B, 1] or get_rope_index)
        for step in range(1, 4):
            pos_rope, _ = model.get_rope_index(input_ids=dummy_ids_1)
            assert pos_rope.shape == (4, B, 1)
            assert pos_rope[0, 0, 0].item() == 9 + step
            assert pos_rope[1, 0, 0].item() == 45 + step
            assert pos_rope[2, 0, 0].item() == 45 + step
            assert pos_rope[3, 0, 0].item() == 45 + step

            _ = model(inputs_embeds=emb_step, position_ids=torch.full((B, 1), 9 + step), use_cache=True)
            got = model.model.language_model.last_position_ids
            assert got is not None and got.shape == (4, B, 1)
            assert got[0, 0, 0].item() == 9 + step
            assert got[1, 0, 0].item() == 45 + step

    assert hooks.position_hook.incremental_decode_steps == 3


def test_think_drop_realigns_subsequent_visual_ticks_mod4_and_preserves_weight() -> None:
    # Build a 2-tick streaming sample:
    # Tick 1: [pad*3, <vis_start>(3), <vid>*4(4..7), <vis_end>(8)]
    # Think 1 (supervised, len 5 inner -> drop to 1 => delta=4? Use inner len 3 -> drop to 1 => delta=2 != 0 mod 4!)
    # Action 1: [act(14), click(15), </act>(16)] (supervised 1.0)
    # Tick 2: [ts0(17), ts1(18), <vis_start>(19), <vid>*4(20..23), <vis_end>(24)] (masked 0.0; 20 % 4 == 0!)
    # Think 2 (masked 0.0, inner len 2 -> verify dropped replacement preserves 0.0 weight!)
    pad_id = 198
    ids = torch.tensor(
        [
            pad_id, pad_id, pad_id, VISION_START_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VISION_END_ID,
            100, 50, 51, 52, 101,  # Think 1: start=9, end=14, content=[10, 13) len 3 -> delta=2!
            60, 61, 62,            # Action 1: 14..16 (supervised)
            70, 71, VISION_START_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VISION_END_ID,  # Tick 2: vs=19, vid=20
            100, 80, 81, 101,      # Think 2: start=25, end=29, masked 0.0
            90,
        ],
        dtype=torch.int64,
    )
    lw = torch.zeros(len(ids), dtype=torch.float32)
    lw[9:17] = 1.0  # Think 1 + Action 1 supervised; Think 2 stays masked 0.0
    lw[29] = 1.0

    coords = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
    mrope = compute_sparse_mrope_positions(ids, coords, grid_hw=(4, 4), mode="full_canvas")
    sample = CachedSample(
        visual_embeds=torch.randn((8, 16), dtype=torch.bfloat16),
        quad_coords=torch.tensor([[0, 0], [1, 0]], dtype=torch.int32),
        input_ids=ids,
        position_ids=mrope.position_ids,
        loss_weights=lw,
        ple_input_ids=mrope.ple_input_ids,
        meta=CacheSampleMeta(
            sample_id="mod4_drop",
            bucket="bucket1_farm",
            scenario_type="regular",
            is_s3_fork=False,
            think_spans=[
                ThinkSpan(start=9, end=14, step_idx=0, is_s3_exempt=False, content_start=10, content_end=13),
                ThinkSpan(start=25, end=29, step_idx=1, is_s3_exempt=False, content_start=26, content_end=28),
            ],
        ),
    )
    sample.validate(strict_s3_weights=True)

    td = ThinkDropTransform(drop_prob=1.0, empty_think_token_ids=(271,), pad_align_id=pad_id, seed=0)
    dropped = td(sample)
    dropped.validate(strict_s3_weights=True)

    # Every <|vision_start|><|video_pad|> MUST have <|video_pad|> at index 0 (mod 4)
    # AND preserve zero intervening tokens between timestamp (70, 71) and <|vision_start|>!
    out_ids = dropped.input_ids.tolist()
    vs_positions = [i for i in range(len(out_ids) - 1) if out_ids[i] == VISION_START_ID and out_ids[i + 1] == VIDEO_TOKEN_ID]
    assert len(vs_positions) == 2
    for vs in vs_positions:
        assert vs % 4 == 3, f"<|vision_start|> at {vs} is not 3 (mod 4)"
        assert (vs + 1) % 4 == 0, f"first <|video_pad|> at {vs + 1} is not 0 (mod 4)"
    # Verify timestamp [70, 71] is immediately contiguous before Tick 2's <|vision_start|>
    vs2 = vs_positions[1]
    assert out_ids[vs2 - 2 : vs2] == [70, 71]

    # Verify Think 1 kept weight 1.0 while masked Think 2 preserved weight 0.0!
    sp0, sp1 = dropped.meta.think_spans
    assert float(dropped.loss_weights[sp0.content_start].item()) == 1.0
    assert float(dropped.loss_weights[sp1.content_start].item()) == 0.0


def test_full_mode_binds_8_protocol_tokens_zero_resize(tmp_path: Path) -> None:
    tok = _SimpleTokenizer(vocab_size=248320)
    # Initially none of the 8 protocol tokens are registered
    for ptok in PROTOCOL_TOKENS:
        assert tok.convert_tokens_to_ids(ptok) == -1

    model = _MockQwenVLM(vocab_size=248320, hidden_size=32)
    cfg = SFTConfig(
        stage="sft_v1",
        train_mode="full",
        cache_dirs=[str(tmp_path)],
        think_drop_prob=0.40,
        gradient_checkpointing=False,
    )
    _, _ = prepare_model_with_hooks(model, cfg, tokenizer=tok)

    # All 8 protocol tokens must now be bound within vocab_size=248320 (zero vocab resize!)
    for ptok in PROTOCOL_TOKENS:
        tid = tok.convert_tokens_to_ids(ptok)
        assert 0 <= tid < 248320
    assert len(tok) <= 248320


def test_trailing_grad_accum_flush_and_padded_cu_seqlens(tmp_path: Path) -> None:
    # 1. Collator cu_seqlens consistency for B=1 padded and B=2 heterogeneous
    collator = SkydiveOfflineCollator(pad_to_multiple_of=4, enforce_mixed_s3_batch=True)
    s_unaligned = _make_sample("u0", seq_len=25, is_s3_fork=False, seed=1)
    b1 = collator([s_unaligned])
    assert b1["input_ids"].shape == (1, 28)
    assert b1["cu_seqlens"] is not None
    assert int(b1["cu_seqlens"][-1].item()) == 28
    assert int(b1["unpadded_cu_seqlens"][-1].item()) == 25

    s_a = _make_sample("a", seq_len=24, is_s3_fork=False, seed=2)
    s_b = _make_sample("b", seq_len=30, is_s3_fork=False, seed=3)
    b2 = collator([s_a, s_b])
    assert b2["input_ids"].shape == (2, 32)
    assert b2["cu_seqlens"] is None  # 2D padded batch uses attention_mask cleanly
    assert int(b2["unpadded_cu_seqlens"][-1].item()) == 54

    # 2. Trailing grad-accum flush: 3 bins with grad_accum=2 -> must complete 2 optimizer steps in 1 epoch!
    spec = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "lossless", "5555666677778888")
    with CacheShardWriter(tmp_path / "c", "bucket1_farm", spec) as w:
        for i in range(3):
            w.add(_make_sample(f"r{i}", seq_len=32, is_s3_fork=False, seed=i))
        m = w.close()

    cdir = resolve_bucket_cache_dir(tmp_path / "c", "bucket1_farm", m.cache_key.cache_key_hash())
    cfg = SFTConfig(
        stage="smoke",
        run_name="flush_test",
        model_path="mock",
        output_dir=str(tmp_path / "out_flush"),
        cache_dirs=[str(cdir)],
        allow_research_only=False,
        max_seq_len=32,  # 1 sample per bin -> exactly 3 bins!
        think_drop_prob=0.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_train_epochs=1.0,
        max_steps=-1,
        bf16=False,
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        logging_steps=1,
        save_steps=0,
    )
    model = _MockQwenVLM(vocab_size=248320, hidden_size=32)
    model, hooks = prepare_model_with_hooks(model, cfg)
    dataset, sampler, col, _ = build_sft_dataset_and_dataloader(cfg)
    assert len(dataset) == 3
    res = run_torch_sft_loop(
        model, cfg, dataset=dataset, sampler=sampler, collator=col, hooks=hooks, device="cpu"
    )
    assert res["global_step"] == 2  # 2 batches + 1 trailing flushed batch = 2 optimizer steps!


def test_farm_bucket1_canonical_ir_s3_benign_twin_and_bare_wait() -> None:
    """Regression test for #146: canonical ActionStep grammar, S3 benign-twin isolation, bare <|wait|>."""
    from skydive.cache.extractor import _render_farm_step_action_text
    from skydive.protocol.ir import parse_action_text

    # 1. Canonical round-trip for click, type (CLICK_AND_TYPE), select (SELECT), scroll, key
    for raw_step, exp_type in [
        ({"action_type": "click", "point_norm": [0.25, 0.5]}, "click"),
        ({"action_type": "type", "point_norm": [0.3, 0.4], "text": 'hello "world"\nline2'}, "click_and_type"),
        ({"action_type": "select", "point_norm": [0.6, 0.7], "text": "Pro"}, "select"),
        ({"action_type": "scroll", "point_norm": [0.5, 0.5], "scroll_dy": -240}, "scroll"),
        ({"action_type": "key", "key": "Enter"}, "key"),
    ]:
        canon_type, txt, params = _render_farm_step_action_text(raw_step)
        assert canon_type == exp_type
        parsed_ir = parse_action_text(txt)
        assert parsed_ir.action_type == exp_type
        parsed_rel = parse_action_completion(txt)
        assert parsed_rel is not None and parsed_rel.action_type == exp_type
        if exp_type == "select":
            assert parsed_ir.params["value"] == "Pro"
            assert parsed_rel.params["value"] == "Pro"
        if exp_type == "click_and_type":
            assert parsed_ir.params["text"] == 'hello "world"\nline2'
            assert parsed_rel.x_norm is not None and abs(parsed_rel.x_norm - 0.3) < 0.01

    # 2. Bare <|wait|> returns wait with no <|act|> wrapper
    w_type, w_txt, _ = _render_farm_step_action_text({"action_type": "wait"})
    assert w_type == "wait" and w_txt == "<|wait|>"


def test_s3_mid_think_clause_boundary_splice_pos_and_benign_twin() -> None:
    """Verify Blueprint §4.3/§5.2 true mid-think visual splicing on S3 positive & benign twin negative."""
    from skydive.cache.extractor import (
        MidThinkSpliceSpec,
        OfflineViTExtractor,
        StreamingEpisodeInput,
        StreamingEvent,
        _detect_s3_splice_frame_window,
    )
    from skydive.protocol.tokens import bind_protocol_tokens

    class _FakeViT:
        model_id = "Qwen/Qwen3.5-4B"

        def encode_batch(self, frames, preset="default", target_size=None):
            # Return [B, H=4, W=8, D=16] BF16 embeddings with distinct cosine direction for modal frame
            out = []
            for f in frames:
                m = float(f.mean()) / 255.0
                grid = torch.zeros((4, 8, 16), dtype=torch.bfloat16)
                grid[:, :, :8] = 1.0 - m
                grid[:, :, 8:] = m + 0.05
                out.append(grid)
            return torch.stack(out, dim=0)

    tok = _SimpleTokenizer(vocab_size=248320)
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    ext = OfflineViTExtractor(_FakeViT(), tok, protocol_tokens=ptok)

    f0 = np.zeros((128, 256, 3), dtype=np.uint8)
    # Tiny cursor-blink frame at f_idx=1 (mean RGB diff ~0.01) before real modal at f_idx=2!
    f1_blink = f0.copy()
    f1_blink[0:4, 0:4, :] = 200
    f2_modal = np.full((128, 256, 3), 200, dtype=np.uint8)
    f1_subtle = np.zeros((128, 256, 3), dtype=np.uint8)

    # Regression for #173: positive modal detector MUST skip f_idx=1 cursor blink and select f_idx=2!
    pref_pos, max_pos = _detect_s3_splice_frame_window(
        [f0, f1_blink, f2_modal], [0.0, 0.1, 1.0], t_step_sec=2.0, is_s3_positive=True
    )
    assert pref_pos == 2 and max_pos == 2

    for is_pos, post_txt, frames_seq, ts_seq, pref_i, max_i in [
        (
            True,
            "Wait, an unexpected modal appeared; handling it first.",
            [f0, f1_blink, f2_modal],
            [0.0, 0.1, 1.0],
            pref_pos,
            max_pos,
        ),
        (
            False,
            " continuing with the planned action; corner badge is benign.",
            [f0, f1_subtle],
            [0.0, 1.0],
            1,
            1,
        ),
    ]:
        ep = StreamingEpisodeInput(
            sample_id=f"s3_{'pos' if is_pos else 'neg'}",
            bucket="bucket1_farm",
            scenario_type="s3_fork_pos" if is_pos else "s3_fork_neg",
            frames=frames_seq,
            frame_timestamps_sec=ts_seq,
            events=[
                StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="You are Skydive."),
                StreamingEvent(kind="model_output", timestamp_sec=2.0, text="<|act|>click(500,300)<|/act|>", supervised=True),
            ],
            is_s3_fork=True,
            mid_think_splice=MidThinkSpliceSpec(
                pre_clause="Looking at the workspace, next I will click submit,",
                post_clause=post_txt,
                is_s3_positive=is_pos,
                preferred_frame_idx=pref_i,
                max_frame_idx=max_i,
                min_quads=4 if is_pos else 1,
                fallback_corner_quad=not is_pos,
            ),
        )
        sample, _ = ext.extract_streaming_episode(ep)
        sample.validate(strict_s3_weights=True)

        # Must have EXACTLY ONE 0.20 fork token, immediately preceded by <|vision_end|>!
        assert len(sample.meta.s3_fork_token_indices) == 1
        fidx = sample.meta.s3_fork_token_indices[0]
        assert int(sample.input_ids[fidx - 1].item()) == VISION_END_ID
        assert abs(float(sample.loss_weights[fidx].item()) - S3_FORK_LOSS_WEIGHT) < 1e-6
        assert float(sample.loss_weights[fidx + 1].item()) == 1.0

        # The spliced visual tick MUST sit inside an open <think>...<|vision_start|>...<|vision_end|>...</think>
        assert len(sample.meta.think_spans) == 1
        sp = sample.meta.think_spans[0]
        assert sp.is_s3_exempt is True
        assert sp.start < fidx < sp.end
        span_ids = sample.input_ids[sp.start : sp.end].tolist()
        assert VISION_START_ID in span_ids and VIDEO_TOKEN_ID in span_ids and VISION_END_ID in span_ids
        if is_pos:
            # Real modal splice must contain >= 4 quads (16 visual tokens), never a fabricated 1-quad corner!
            assert span_ids.count(VIDEO_TOKEN_ID) >= 16

        # Every <|video_pad|> run starts at 0 (mod 4)
        ids_list = sample.input_ids.tolist()
        for i in range(len(ids_list) - 1):
            if ids_list[i] == VISION_START_ID and ids_list[i + 1] == VIDEO_TOKEN_ID:
                assert (i + 1) % 4 == 0

        # ThinkDropTransform MUST NEVER drop a spliced mid-think span!
        td = ThinkDropTransform(drop_prob=1.0, empty_think_token_ids=(271,), pad_align_id=ptok.pad_align_id, seed=0)
        after_td = td(sample)
        assert torch.equal(after_td.input_ids, sample.input_ids)
        assert torch.equal(after_td.loss_weights, sample.loss_weights)


def test_bucket_loss_weight_scale_and_stratified_data_fraction(tmp_path: Path) -> None:
    """Verify Tier A valid-token-share-balanced Bucket 2R scaling & stratified 25%/50%/100% subsampling."""
    spec_b1 = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "lossless", "aaaa1111bbbb2222")
    spec_b2 = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "mixed_1_4_8_20Mbps", "aaaa1111bbbb2222")
    with CacheShardWriter(tmp_path / "c", "bucket1_farm", spec_b1) as w1:
        for i in range(6):
            w1.add(_make_sample(f"b1_{i}", bucket="bucket1_farm", seq_len=32, is_s3_fork=(i == 0), seed=i))
        m1 = w1.close()
    with CacheShardWriter(tmp_path / "c", "bucket2_onestreamer", spec_b2) as w2:
        for i in range(4):
            w2.add(_make_sample(f"b2_{i}", bucket="bucket2_onestreamer", seq_len=32, is_s3_fork=False, seed=100 + i))
        m2 = w2.close()

    d1 = resolve_bucket_cache_dir(tmp_path / "c", "bucket1_farm", m1.cache_key.cache_key_hash())
    d2 = resolve_bucket_cache_dir(tmp_path / "c", "bucket2_onestreamer", m2.cache_key.cache_key_hash())
    reader = CacheShardReader([d1, d2], allow_research_only=True)

    ds_full = PackedCacheDataset(
        reader,
        max_seq_len=64,
        bucket_loss_scales={"bucket2_onestreamer": 6.0},
        data_fraction=1.0,
        seed=42,
    )
    shares = ds_full.effective_bucket_valid_token_shares()
    assert shares["bucket2_onestreamer"]["loss_weight_scale"] == 6.0
    assert shares["bucket2_onestreamer"]["effective_share"] > shares["bucket2_onestreamer"]["raw_share"]

    # Check packed tensors: Bucket 2R tokens get 6.0 weight while S3 fork token stays strictly 0.20!
    saw_scaled = False
    saw_s3_020 = False
    for bi in range(len(ds_full)):
        seq = ds_full[bi]
        if float(seq.loss_weights.max().item()) >= 5.99:
            saw_scaled = True
        if bool(((seq.loss_weights > 0.15) & (seq.loss_weights < 0.25)).any().item()):
            saw_s3_020 = True
    assert saw_scaled and saw_s3_020

    # Stratified data_fraction=0.50 keeps half of each bucket deterministically
    ds_half = PackedCacheDataset(reader, max_seq_len=64, data_fraction=0.50, seed=42)
    b_counts = {}
    for m in ds_half.metas:
        b_counts[m.bucket] = b_counts.get(m.bucket, 0) + 1
    assert b_counts == {"bucket1_farm": 3, "bucket2_onestreamer": 2}


def test_recovery_pack_r2_noop_mask_and_r3_live_goals_s3_pivot(tmp_path: Path) -> None:
    """Verify R2 backdrop misclick loss masking + R3 live follow-up goals + mid-task S3 pivot."""
    import json
    import av
    from skydive.cache.extractor import extract_farm_bucket1_to_cache

    farm_dir = tmp_path / "tier_a_recovery_pack"
    vids_dir = farm_dir / "videos"
    vids_dir.mkdir(parents=True)

    # Write a tiny 6-frame synthetic MP4/MKV so decode_video_frames works identically to real clips
    mkv_path = vids_dir / "rec_test.mkv"
    with av.open(str(mkv_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width = 128
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(6):
            arr = np.full((64, 128, 3), 20 + i * 35, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    # R2 script (step 0 = intentional backdrop misclick, step 1 = recovery dismiss with inline think_text)
    sc_r2 = {
        "script_id": "rec_r2_001",
        "stratum": "R2",
        "app_id": "crm",
        "goal": "Create customer.",
        "eval_only": False,
        "steps": [
            {
                "step_idx": 0,
                "action_type": "click",
                "point_norm": [0.1, 0.5],
                "is_noop_misclick": True,
            },
            {
                "step_idx": 1,
                "action_type": "click",
                "point_norm": [0.8, 0.5],
                "think_text": "Backdrop click had no effect; clicking modal primary button to dismiss.",
            },
        ],
    }
    rd_r2 = {
        "script_id": "rec_r2_001",
        "variant_id": "v0",
        "app_id": "crm",
        "scenario": "recovery_r2_backdrop_noop",
        "kept": True,
        "video_path": str(mkv_path),
        "feasible_timings": [
            {"step_idx": 0, "t_feasible_ms": 40.0, "wait_ticks_ms": []},
            {"step_idx": 1, "t_feasible_ms": 110.0, "wait_ticks_ms": []},
        ],
        "receipts": [
            {"seq": 1, "step_idx": 0, "t_fresh_frame_ms": 60.0, "status": "dispatched", "patch_diff": 0.0},
            {"seq": 2, "step_idx": 1, "t_fresh_frame_ms": 140.0, "status": "dispatched", "patch_diff": 0.2},
        ],
        "meta": {"stratum": "R2", "is_s3_positive": False},
    }

    # R3 script (followup_live goal_events + mid-task is_s3_pivot at step_idx=1)
    sc_r3 = {
        "script_id": "rec_r3_001",
        "stratum": "R3",
        "app_id": "workspace",
        "goal": "Archive EM-4.",
        "eval_only": False,
        "goal_events": [
            {"goal_idx": 0, "goal": "Archive EM-4.", "t_ms": 0.0, "mode": "initial"},
            {"goal_idx": 1, "goal": "Schedule Security Triage.", "t_ms": 80.0, "mode": "followup_live"},
        ],
        "steps": [
            {"step_idx": 0, "action_type": "click", "point_norm": [0.7, 0.4]},
            {
                "step_idx": 1,
                "action_type": "click",
                "point_norm": [0.6, 0.6],
                "think_text": "Wait, a modal appeared mid-task; dismissing it first.",
                "is_s3_pivot": True,
            },
        ],
    }
    rd_r3 = {
        "script_id": "rec_r3_001",
        "variant_id": "v0",
        "app_id": "workspace",
        "scenario": "recovery_r3_chained_long",
        "kept": True,
        "video_path": str(mkv_path),
        "feasible_timings": [
            {"step_idx": 0, "t_feasible_ms": 40.0, "wait_ticks_ms": []},
            {"step_idx": 1, "t_feasible_ms": 120.0, "wait_ticks_ms": []},
        ],
        "receipts": [
            {"seq": 1, "step_idx": 0, "t_fresh_frame_ms": 60.0, "status": "dispatched"},
            {"seq": 2, "step_idx": 1, "t_fresh_frame_ms": 150.0, "status": "dispatched"},
        ],
        "meta": {"stratum": "R3", "is_s3_positive": True, "mid_modal_mode": "mid_task_s3"},
    }

    # Use fallback recovery_scripts.jsonl / recovery_renders.jsonl filenames
    with open(farm_dir / "recovery_scripts.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(sc_r2) + "\n" + json.dumps(sc_r3) + "\n")
    with open(farm_dir / "recovery_renders.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(rd_r2) + "\n" + json.dumps(rd_r3) + "\n")

    from skydive.protocol.tokens import bind_protocol_tokens

    class _FakeViT:
        model_id = "Qwen/Qwen3.5-4B"

        def encode_batch(self, frames, preset="default", target_size=None):
            out = []
            for f in frames:
                m = float(f.mean()) / 255.0
                grid = torch.zeros((4, 8, 32), dtype=torch.bfloat16)
                grid[:, :, :16] = 1.0 - m
                grid[:, :, 16:] = m + 0.05
                out.append(grid)
            return torch.stack(out, dim=0)

    tok = _SimpleTokenizer(vocab_size=248320)
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    ext = OfflineViTExtractor(vit=_FakeViT(), tokenizer=tok, protocol_tokens=ptok, target_size=(128, 64))

    manifest, out_dir = extract_farm_bucket1_to_cache(
        farm_dir,
        extractor=ext,
        cache_root=tmp_path / "vit_cache",
        bucket="bucket1_farm",
    )
    assert manifest.total_samples == 2
    reader = CacheShardReader([out_dir], allow_research_only=False)
    by_sid = {reader[i].meta.script_id: reader[i] for i in range(len(reader))}

    # R2 assertions: step 0 misclick is masked (loss_weight == 0.0), step 1 recovery CoT is supervised
    s_r2 = by_sid["rec_r2_001"]
    s_r2.validate(strict_s3_weights=True)
    assert s_r2.meta.is_s3_fork is False
    # Only step 1 has a decision_target and a think_span (step 0 misclick is masked & excluded!)
    assert len(s_r2.meta.think_spans) == 1
    assert s_r2.meta.think_spans[0].step_idx == 1
    assert len(s_r2.meta.extra["decision_targets"]) == 1
    assert s_r2.meta.extra["decision_targets"][0]["step_idx"] == 1
    # Everything before step 1's think_span (including step 0's misclick!) must have loss_weight == 0.0!
    assert float(s_r2.loss_weights[: s_r2.meta.think_spans[0].start].sum().item()) == 0.0
    assert float(s_r2.loss_weights[s_r2.meta.think_spans[0].start :].sum().item()) > 0.0

    # R3 assertions: followup_live goal emitted as user_input + step 1 mid-task S3 pivot has 0.20 fork weight!
    s_r3 = by_sid["rec_r3_001"]
    s_r3.validate(strict_s3_weights=True)
    assert s_r3.meta.is_s3_fork is True
    assert len(s_r3.meta.s3_fork_token_indices) == 1
    fidx = s_r3.meta.s3_fork_token_indices[0]
    assert abs(float(s_r3.loss_weights[fidx].item()) - S3_FORK_LOSS_WEIGHT) < 1e-6
    assert float(s_r3.loss_weights[fidx + 1].item()) == 1.0
    assert len(s_r3.meta.think_spans) == 1
    assert s_r3.meta.think_spans[0].step_idx == 1
    assert s_r3.meta.think_spans[0].is_s3_exempt is True
    # Verify followup_live goal text made it into the token stream (via user_input tick)
    followup_toks = tok.encode("Schedule Security Triage.", add_special_tokens=False)
    ids_r3 = s_r3.input_ids.tolist()
    assert any(ids_r3[i : i + len(followup_toks)] == followup_toks for i in range(len(ids_r3)))


def test_bucket2r_post_vision_wait_and_t0_order(tmp_path: Path) -> None:
    """Regression for #339: Bucket 2R must supervise <|wait|> after non-onset <|vision_end|>
    and enforce deterministic t=0.0 order: system_prefix -> user_input -> keyframe -> <|wait|>.
    """
    import json
    import av
    from skydive.cache.extractor import extract_onestreamer_bucket2r_to_cache
    from skydive.protocol.tokens import bind_protocol_tokens

    # Write a tiny 2-second 5fps synthetic MP4 with distinct visual changes at t=0.0, 0.8, 1.6s
    mp4_path = tmp_path / "b2r_clip.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width = 128
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        vals = [20, 20, 20, 20, 120, 120, 120, 120, 230, 230]
        for v in vals:
            arr = np.full((64, 128, 3), v, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    pos_row = {
        "id": "b2r_001_pos",
        "pair_id": "b2r_001",
        "sample_role": "positive",
        "bucket": "bucket2_onestreamer",
        "t_vis_ms": 1600,
        "t_end_ms": 1640,
        "bitrate_tier": "4Mbps_gop0.5s",
        "reencoded_video_path": str(mp4_path),
        "streaming_events": [
            {"t_ms": 0, "kind": "user", "text": "Alert me when the flash appears."},
            {"t_ms": 250, "kind": "wait", "text": "<|wait|>"},
            {"t_ms": 1640, "kind": "say", "text": "<|say|> flash appeared <|/say|>"},
        ],
    }
    neg_row = {
        "id": "b2r_001_neg",
        "pair_id": "b2r_001",
        "sample_role": "wait_only_negative",
        "bucket": "bucket2_onestreamer",
        "t_vis_ms": None,
        "t_end_ms": 1200,
        "bitrate_tier": "4Mbps_gop0.5s",
        "reencoded_video_path": str(mp4_path),
        "streaming_events": [
            {"t_ms": 0, "kind": "user", "text": "Alert me when the flash appears."},
            {"t_ms": 250, "kind": "wait", "text": "<|wait|>"},
        ],
    }
    jp = tmp_path / "b2r.jsonl"
    jp.write_text(json.dumps(pos_row) + "\n" + json.dumps(neg_row) + "\n", encoding="utf-8")

    class _FakeViT:
        model_id = "Qwen/Qwen3.5-4B"

        def encode_batch(self, frames, preset="default", target_size=None):
            out = []
            for f in frames:
                m = float(f.mean()) / 255.0
                grid = torch.zeros((4, 8, 32), dtype=torch.bfloat16)
                grid[:, :, :16] = 1.0 - m
                grid[:, :, 16:] = m + 0.05
                out.append(grid)
            return torch.stack(out, dim=0)

    tok = _SimpleTokenizer(vocab_size=248320)
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    wait_id = ptok.wait_id
    say_id = ptok.say_start_id
    ext = OfflineViTExtractor(vit=_FakeViT(), tokenizer=tok, protocol_tokens=ptok, target_size=(128, 64))

    manifest, out_dir = extract_onestreamer_bucket2r_to_cache(
        jp, extractor=ext, cache_root=tmp_path / "vit_cache", sample_fps=5.0
    )
    assert manifest.total_samples == 2
    reader = CacheShardReader([out_dir], allow_research_only=True)
    by_id = {reader[i].meta.sample_id: reader[i] for i in range(len(reader))}

    user_toks = tok.encode("Alert me when the flash appears.", add_special_tokens=False)

    # 1. Negative clip: user_input BEFORE first <|vision_start|>, >=1 post-<|vision_end|> <|wait|>,
    #    ZERO consecutive <|vision_end|> -> <|vision_start|> without <|wait|>, 0 <|say|>.
    s_neg = by_id["b2r_001_neg"]
    s_neg.validate(strict_s3_weights=True)
    ids_n = s_neg.input_ids.tolist()
    first_vs_n = ids_n.index(VISION_START_ID)
    user_pos_n = next(i for i in range(len(ids_n)) if ids_n[i : i + len(user_toks)] == user_toks)
    assert user_pos_n < first_vs_n, "user_input at t=0.0 must precede keyframe <|vision_start|>"
    post_ve_wait_n = [
        i + 1
        for i in range(len(ids_n) - 1)
        if ids_n[i] == VISION_END_ID and ids_n[i + 1] == wait_id and float(s_neg.loss_weights[i + 1]) == 1.0
    ]
    assert len(post_ve_wait_n) >= 1, "negative clip must supervise <|wait|> directly after <|vision_end|>"
    assert say_id not in ids_n, "negative clip must never contain <|say|>"

    def _count_back_to_back_vis_no_wait(id_list: list[int]) -> int:
        ve_indices = [idx for idx, tid in enumerate(id_list) if tid == VISION_END_ID]
        vs_indices = [idx for idx, tid in enumerate(id_list) if tid == VISION_START_ID]
        bad = 0
        for ve in ve_indices:
            next_vs = next((vs for vs in vs_indices if vs > ve), None)
            if next_vs is not None and wait_id not in id_list[ve + 1 : next_vs]:
                bad += 1
        return bad

    assert _count_back_to_back_vis_no_wait(ids_n) == 0
    for i in range(len(ids_n) - 1):
        if ids_n[i] == VISION_START_ID and ids_n[i + 1] == VIDEO_TOKEN_ID:
            assert (i + 1) % 4 == 0

    # 2. Positive clip: user_input BEFORE first <|vision_start|>, ZERO consecutive visual ticks
    #    without <|wait|>, t=0.0 keyframe -> <|wait|>, final onset tick -> <|say|>.
    s_pos = by_id["b2r_001_pos"]
    s_pos.validate(strict_s3_weights=True)
    ids_p = s_pos.input_ids.tolist()
    first_vs_p = ids_p.index(VISION_START_ID)
    user_pos_p = next(i for i in range(len(ids_p)) if ids_p[i : i + len(user_toks)] == user_toks)
    assert user_pos_p < first_vs_p, "user_input at t=0.0 must precede keyframe <|vision_start|>"
    assert _count_back_to_back_vis_no_wait(ids_p) == 0, "#372 regression: consecutive visual ticks without <|wait|>!"
    first_ve_p = ids_p.index(VISION_END_ID)
    assert ids_p[first_ve_p + 1] == wait_id and float(s_pos.loss_weights[first_ve_p + 1]) == 1.0
    assert say_id in ids_p
    last_ve_p = len(ids_p) - 1 - ids_p[::-1].index(VISION_END_ID)
    assert ids_p[last_ve_p + 1] == say_id and float(s_pos.loss_weights[last_ve_p + 1]) == 1.0
    for i in range(len(ids_p) - 1):
        if ids_p[i] == VISION_START_ID and ids_p[i + 1] == VIDEO_TOKEN_ID:
            assert (i + 1) % 4 == 0


def test_rerender_orig_variant_id_preserves_sibling_s3(tmp_path: Path) -> None:
    """Regression for #345: variant-scoped rerender replacement must replace ONLY (sid, orig_variant_id)
    and preserve untouched sibling variants (including S3-positive renders) 100% intact.
    """
    import json
    import av
    from skydive.cache.extractor import extract_farm_bucket1_to_cache
    from skydive.protocol.tokens import bind_protocol_tokens

    farm_dir = tmp_path / "farm"
    vids_dir = farm_dir / "videos"
    vids_dir.mkdir(parents=True)
    mkv_orig = vids_dir / "orig.mkv"
    mkv_flip = vids_dir / "flip.mkv"
    for p, base_v in ((mkv_orig, 20), (mkv_flip, 40)):
        with av.open(str(p), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=30)
            stream.width = 128
            stream.height = 64
            stream.pix_fmt = "yuv420p"
            for i in range(6):
                arr = np.full((64, 128, 3), min(250, base_v + i * 35), dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)

    sc = {
        "script_id": "sc_sib_001",
        "app_id": "kanban",
        "goal": "Move card.",
        "eval_only": False,
        "steps": [{"step_idx": 0, "action_type": "click", "point_norm": [0.5, 0.5]}],
    }
    rd_v0 = {
        "script_id": "sc_sib_001",
        "variant_id": "v0",
        "app_id": "kanban",
        "scenario": "regular_s2",
        "kept": True,
        "video_path": str(mkv_orig),
        "feasible_timings": [{"step_idx": 0, "t_feasible_ms": 100.0, "wait_ticks_ms": []}],
        "receipts": [{"seq": 1, "step_idx": 0, "t_fresh_frame_ms": 133.0, "status": "dispatched"}],
        "meta": {"is_s3_positive": False, "oversample_copies": 1},
    }
    rd_v1_s3 = {
        "script_id": "sc_sib_001",
        "variant_id": "v1",
        "app_id": "kanban",
        "scenario": "s3",
        "kept": True,
        "video_path": str(mkv_orig),
        "feasible_timings": [{"step_idx": 0, "t_feasible_ms": 120.0, "wait_ticks_ms": []}],
        "receipts": [{"seq": 1, "step_idx": 0, "t_fresh_frame_ms": 153.0, "status": "dispatched"}],
        "meta": {"is_s3_positive": True, "oversample_copies": 2, "s3_pivot_word": "Wait"},
    }
    rw_v0 = {
        "script_id": "sc_sib_001",
        "variant_id": "v0",
        "step_idx": 0,
        "status": "kept_cot",
        "think_text": "Original CoT before flip.",
    }
    rr_v0_flip = dict(rd_v0)
    rr_v0_flip["variant_id"] = "v0_v2flip"
    rr_v0_flip["orig_variant_id"] = "v0"
    rr_v0_flip["video_path"] = str(mkv_flip)

    fl_v0 = {
        "script_id": "sc_sib_001",
        "variant_id": "v0",
        "step_idx": 0,
        "old_has_cot": True,
        "new_has_cot": False,
        "new_use_cot": False,
    }

    (farm_dir / "phase1_scripts.jsonl").write_text(json.dumps(sc) + "\n", encoding="utf-8")
    (farm_dir / "phase2_renders.jsonl").write_text(
        json.dumps(rd_v0) + "\n" + json.dumps(rd_v1_s3) + "\n", encoding="utf-8"
    )
    (farm_dir / "phase3_rewrites.jsonl").write_text(json.dumps(rw_v0) + "\n", encoding="utf-8")
    rr_path = tmp_path / "rerendered_flipped.jsonl"
    rr_path.write_text(json.dumps(rr_v0_flip) + "\n", encoding="utf-8")
    fl_path = tmp_path / "flipped_steps.jsonl"
    fl_path.write_text(json.dumps(fl_v0) + "\n", encoding="utf-8")

    class _FakeViT:
        model_id = "Qwen/Qwen3.5-4B"

        def encode_batch(self, frames, preset="default", target_size=None):
            out = []
            for f in frames:
                m = float(f.mean()) / 255.0
                grid = torch.zeros((4, 8, 32), dtype=torch.bfloat16)
                grid[:, :, :16] = 1.0 - m
                grid[:, :, 16:] = m + 0.05
                out.append(grid)
            return torch.stack(out, dim=0)

    tok = _SimpleTokenizer(vocab_size=248320)
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    ext = OfflineViTExtractor(vit=_FakeViT(), tokenizer=tok, protocol_tokens=ptok, target_size=(128, 64))

    manifest, out_dir = extract_farm_bucket1_to_cache(
        farm_dir,
        extractor=ext,
        cache_root=tmp_path / "vit_cache",
        flips_jsonl=fl_path,
        rerender_jsonl=rr_path,
    )
    # Must contain 1 flipped v0_v2flip (0-CoT!) + 2 oversampled sibling v1 S3-positive copies = 3 samples!
    assert manifest.total_samples == 3
    reader = CacheShardReader([out_dir], allow_research_only=False)
    metas = [reader.get_meta(i) for i in range(len(reader))]
    v0_metas = [m for m in metas if m.variant_id == "v0_v2flip"]
    v1_s3_metas = [m for m in metas if m.variant_id == "v1" and m.scenario_type == "s3_fork_pos"]
    assert len(v0_metas) == 1 and len(v0_metas[0].think_spans) == 0  # Flipped cleanly to 0-CoT!
    assert len(v1_s3_metas) == 2 and all(m.is_s3_fork for m in v1_s3_metas)  # Sibling S3 100% preserved!


def test_b2r_token_level_wait_and_say_open_scales(tmp_path: Path) -> None:
    """Verify #361/#363: b2r_wait_weight_scale & b2r_say_open_weight_scale use dynamically bound
    ProtocolTokens IDs, apply strictly to bucket2_onestreamer (never Bucket 1 GUI <|wait|>!),
    and scale ONLY <|say|> opener (leaving utterance & <|/say|> at bucket_scale * 1.0).
    """
    from skydive.protocol.tokens import bind_protocol_tokens

    tok = _SimpleTokenizer(vocab_size=248320)
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    wait_id = ptok.wait_id
    say_id = ptok.say_start_id
    say_end_id = ptok.say_end_id

    # Build 1 Bucket 2R sample containing masked prompt + supervised <|wait|> + <|say|> + utterance + <|/say|>
    s_b2r = _make_sample("b2r_cal_0", bucket="bucket2_onestreamer", seq_len=32, is_s3_fork=False, seed=11)
    s_b2r.input_ids[18] = wait_id
    s_b2r.loss_weights[18] = 1.0
    s_b2r.input_ids[19] = say_id
    s_b2r.loss_weights[19] = 1.0
    s_b2r.input_ids[20] = 555  # utterance token
    s_b2r.loss_weights[20] = 1.0
    s_b2r.input_ids[21] = say_end_id
    s_b2r.loss_weights[21] = 1.0
    s_b2r.input_ids[2] = wait_id  # masked prompt token must stay 0.0!
    s_b2r.loss_weights[2] = 0.0

    # Build 1 Bucket 1 GUI sample containing supervised <|wait|> (MUST remain strictly 1.0!)
    s_b1 = _make_sample("b1_cal_0", bucket="bucket1_farm", seq_len=32, is_s3_fork=False, seed=22)
    s_b1.input_ids[18] = wait_id
    s_b1.loss_weights[18] = 1.0
    s_b1.input_ids[19] = say_id
    s_b1.loss_weights[19] = 1.0

    spec_b1 = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "lossless", "aaaa1111bbbb2222")
    spec_b2 = CacheKeySpec("Qwen/Qwen3.5-4B", (4, 8), "mixed_1_4_8_20Mbps", "aaaa1111bbbb2222")
    with CacheShardWriter(tmp_path / "c", "bucket1_farm", spec_b1) as w1:
        w1.add(s_b1)
        m1 = w1.close()
    with CacheShardWriter(tmp_path / "c", "bucket2_onestreamer", spec_b2) as w2:
        w2.add(s_b2r)
        m2 = w2.close()

    d1 = resolve_bucket_cache_dir(tmp_path / "c", "bucket1_farm", m1.cache_key.cache_key_hash())
    d2 = resolve_bucket_cache_dir(tmp_path / "c", "bucket2_onestreamer", m2.cache_key.cache_key_hash())
    reader = CacheShardReader([d1, d2], allow_research_only=True)

    # Requires dynamic wait_token_id / say_start_token_id when scales != 1.0
    with pytest.raises(ValueError, match="wait_token_id"):
        PackedCacheDataset(reader, max_seq_len=32, b2r_wait_weight_scale=0.05)

    ds = PackedCacheDataset(
        reader,
        max_seq_len=32,
        bucket_loss_scales={"bucket2_onestreamer": 10.0},
        b2r_wait_weight_scale=0.05,
        b2r_say_open_weight_scale=3.0,
        wait_token_id=wait_id,
        say_start_token_id=say_id,
        seed=42,
        shuffle=False,
    )
    assert len(ds) == 2
    by_b = {ds[i].buckets[0]: ds[i] for i in range(len(ds))}

    # Bucket 2R: <|wait|>=0.5, <|say|>=30.0, utterance=10.0, <|/say|>=10.0, masked <|wait|>=0.0
    pb2 = by_b["bucket2_onestreamer"]
    assert math.isclose(float(pb2.loss_weights[18].item()), 0.5, rel_tol=1e-5)
    assert math.isclose(float(pb2.loss_weights[19].item()), 30.0, rel_tol=1e-5)
    assert math.isclose(float(pb2.loss_weights[20].item()), 10.0, rel_tol=1e-5)
    assert math.isclose(float(pb2.loss_weights[21].item()), 10.0, rel_tol=1e-5)
    assert float(pb2.loss_weights[2].item()) == 0.0

    # Bucket 1 GUI: <|wait|> and <|say|> MUST stay strictly 1.0!
    pb1 = by_b["bucket1_farm"]
    assert math.isclose(float(pb1.loss_weights[18].item()), 1.0, rel_tol=1e-5)
    assert math.isclose(float(pb1.loss_weights[19].item()), 1.0, rel_tol=1e-5)








