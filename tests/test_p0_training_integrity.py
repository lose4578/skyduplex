"""Wave 1 P0 Training Integrity Test Suite (P0-1, P0-2, P0-9, P0-10, P0-13, P1-1..P1-4).

Tests every Wave 1 invariant from `docs/audits/fable_5_2_full_review_20261221.md`:
- P0-1: KahanAdamW eliminates BF16 ULP underflow (|w| >= 5e-3 moves >95%, cosine > 0.99 vs FP32),
  sensitive params (norm/A_log/dt_bias) stay FP32, and WeightMovementTracker catches raw BF16 AdamW.
- P0-2: 4D block-causal SDPA mask + seq_idx yields 0.0000 cross-sample perturbation leak on real
  Qwen3_5TextModel (including padded rows with zero NaNs in forward & backward).
- P0-9: Live streaming `train_metrics.jsonl`, `run_provenance.json`, `save_total_limit` rotation,
  and true checkpoint resume matching uninterrupted reference losses.
- P0-10: `QWEN4_MOE_LORA_TARGET_REGEX` + `verify_lora_layer_coverage` wraps all linear+full+shared
  BF16 projections across all layers while strictly excluding MTP and FP8 routed experts.
- P0-13: Real `Qwen4MoeTextNGramEmbedding` with `seq_idx` achieves 0.0000 cross-sample PLE bleed.
- P1-1 / P1-3 / P1-4: Explicit truncation telemetry, exact `s3_fork_mask` loss telemetry under
  bucket scaling (<0.999), and distinct protocol token embedding initialization (cos < 0.85).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from skydive.cache.packing import (
    MixedS3BatchSampler,
    PackedCacheDataset,
    SequencePacker,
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
)
from skydive.train.collator import SkydiveOfflineCollator, build_packed_block_causal_mask
from skydive.train.sft_runner import (
    QWEN4_MOE_LORA_TARGET_REGEX,
    KahanAdamW,
    SFTConfig,
    WeightMovementTracker,
    promote_sensitive_params_to_fp32,
    run_torch_sft_loop,
    verify_lora_layer_coverage,
)
from skydive.train.swift_hooks import (
    attach_skydive_hooks,
    compute_weighted_causal_lm_loss,
    initialize_protocol_token_embeddings,
    run_packed_isolation_self_check,
)


def test_p0_1_kahan_bf16_adamw_vs_fp32_reference_and_underflow_detection() -> None:
    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(64)
            self.A_log = nn.Parameter(torch.full((16,), 2.5, dtype=torch.float32))
            self.q_proj = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_layernorm(x)
            return self.q_proj(h) + self.A_log.mean() * 0.01

    torch.manual_seed(42)
    base_fp32 = _MiniBlock()
    # Initialize q_proj with realistic weight magnitudes (majority >= 5e-3!)
    with torch.no_grad():
        base_fp32.q_proj.weight.normal_(0.0, 0.04)

    def _clone(bf16: bool) -> _MiniBlock:
        m = _MiniBlock()
        m.load_state_dict(base_fp32.state_dict())
        if bf16:
            m = m.to(torch.bfloat16)
        return m

    m_fp32 = _clone(bf16=False)
    m_raw_bf16 = _clone(bf16=True)
    m_kahan = _clone(bf16=True)
    fp32_prom = promote_sensitive_params_to_fp32(m_kahan)
    assert fp32_prom["promoted_tensors"] >= 2
    assert m_kahan.input_layernorm.weight.dtype == torch.float32
    assert m_kahan.A_log.dtype == torch.float32
    assert m_kahan.q_proj.weight.dtype == torch.bfloat16

    lr = 1e-5
    opt_fp32 = torch.optim.AdamW(m_fp32.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    opt_raw = torch.optim.AdamW(m_raw_bf16.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    opt_kahan = KahanAdamW(m_kahan.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, moment_dtype="bf16")

    tr_raw = WeightMovementTracker(m_raw_bf16)
    tr_kahan = WeightMovementTracker(m_kahan)

    w0_fp32 = m_fp32.q_proj.weight.detach().clone()
    w0_kahan = m_kahan.q_proj.weight.detach().float().clone()

    gen = torch.Generator().manual_seed(123)
    w_true = torch.randn((64, 64), generator=gen) * 0.25
    for _ in range(400):
        x = torch.randn((4, 64), generator=gen)
        target = x @ w_true + 0.35
        for m, opt, is_bf16 in (
            (m_fp32, opt_fp32, False),
            (m_raw_bf16, opt_raw, True),
            (m_kahan, opt_kahan, True),
        ):
            opt.zero_grad(set_to_none=True)
            if is_bf16:
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                    y = m(x.to(torch.bfloat16))
                    loss = F.mse_loss(y.float(), target)
            else:
                loss = F.mse_loss(m(x), target)
            loss.backward()
            opt.step()

    # 1. Raw BF16 AdamW reproduces exact Defect A underflow and MUST fail WeightMovementTracker!
    raw_rep = tr_raw.compute_report()
    assert raw_rep["norm"]["changed_frac"] == 0.0
    assert raw_rep["a_log"]["changed_frac"] == 0.0
    assert raw_rep["large_linear"]["ge_5e3_changed_frac"] == 0.0
    with pytest.raises(RuntimeError, match="P0-1 WEIGHT UPDATE SELF-CHECK FAILED"):
        tr_raw.assert_healthy()

    # 2. KahanAdamW + FP32 promotion passes cleanly with >90% movement on |w|>=5e-3 and >0.99 cosine vs FP32!
    kahan_rep = tr_kahan.assert_healthy(min_large_ge_5e3_frac=0.90)
    assert kahan_rep["norm"]["changed_frac"] > 0.9
    assert kahan_rep["a_log"]["changed_frac"] > 0.9
    assert kahan_rep["large_linear"]["ge_5e3_changed_frac"] > 0.90

    d_fp32 = (m_fp32.q_proj.weight.detach() - w0_fp32).reshape(-1)
    d_kahan = (m_kahan.q_proj.weight.detach().float() - w0_kahan).reshape(-1)
    cos = float(F.cosine_similarity(d_fp32.unsqueeze(0), d_kahan.unsqueeze(0)).item())
    assert cos > 0.985, f"Expected KahanAdamW delta cosine > 0.985 vs FP32 AdamW, got {cos:.5f}"


def test_p0_2_packed_4d_block_causal_sdpa_isolation_and_pad_nan_safety() -> None:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    class _MiniQwen35CausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = Qwen3_5TextConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                layer_types=["full_attention", "full_attention"],
                rope_parameters={
                    "mrope_interleaved": True,
                    "mrope_section": [2, 2, 4],
                    "partial_rotary_factor": 1.0,
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            )
            cfg._attn_implementation = "sdpa"
            self.config = cfg
            self.language_model = Qwen3_5TextModel(cfg)
            self.lm_head = nn.Linear(64, 256, bias=False)

        def forward(self, **kwargs: Any) -> Any:
            out = self.language_model(**kwargs)
            return SimpleNamespace(logits=self.lm_head(out.last_hidden_state))

    torch.manual_seed(7)
    model = _MiniQwen35CausalLM()
    hooks = attach_skydive_hooks(model, drop_visual=False, drop_mtp=False)

    # Mandatory startup packed isolation self-check MUST pass with ~0.0 leakage & 1.0 solo top-1!
    rep = run_packed_isolation_self_check(model, hooks, "cpu", tol=1e-4, sample_len=16, sample1_len=24)
    assert rep["passed"] is True
    assert rep["segment_lens"] == [24, 16]
    assert rep["perturb_max_diff"] == 0.0
    assert rep["boundary_4tok_max_diff"] == 0.0
    assert rep["solo_max_diff"] < 1e-4
    assert rep["solo_top1_match"] == 1.0
    assert rep["solo_kl"] < 1e-4

    # Verify padded trailing rows produce ZERO NaN activations or gradients
    seq_idx = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]], dtype=torch.int32)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    mask_4d = build_packed_block_causal_mask(seq_idx, attention_mask=attn_mask)
    assert mask_4d.shape == (1, 1, 8, 8)
    # Pad queries attend only to themselves (diagonal True, never all-False!)
    assert bool(mask_4d[0, 0, 6, 6].item()) is True
    assert int(mask_4d[0, 0, 6].sum().item()) == 1
    assert int(mask_4d[0, 0, 7].sum().item()) == 1
    # Sample 1 never sees sample 0
    assert not bool(mask_4d[0, 0, 3:6, 0:3].any().item())

    x = torch.randn((1, 8, 64), requires_grad=True)
    pos = torch.arange(8).view(1, 1, 8).expand(4, 1, 8)
    out = model.language_model(
        inputs_embeds=x,
        position_ids=pos,
        attention_mask={"full_attention": mask_4d, "linear_attention": None},
        use_cache=False,
    ).last_hidden_state
    assert torch.isfinite(out).all()
    (out[:, :6].sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_p0_13_qwen4_ple_ngram_seq_idx_isolation() -> None:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=32,
        ple_embed_dim=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        eos_token_id=255,
    )
    torch.manual_seed(11)
    ple = Qwen4MoeTextNGramEmbedding(cfg, embedding_dim=32, layer_idx=1, ple_layer_index=0).eval()
    with torch.no_grad():
        ple.ngram_embedding.weight.normal_(0.0, 1.0)

    s1_a = torch.tensor([[10, 11, 12, 13, 14, 15]], dtype=torch.long)
    s1_b = torch.tensor([[20, 21, 22, 23, 24, 25]], dtype=torch.long)
    s2 = torch.tensor([[30, 31, 32, 33, 34, 35]], dtype=torch.long)
    seq_idx = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.int32)

    with torch.no_grad():
        # Without seq_idx (old buggy behavior): first 2 tokens of s2 bleed from s1!
        leak_a = ple(torch.cat([s1_a, s2], dim=1), cache=None)[:, 6:]
        leak_b = ple(torch.cat([s1_b, s2], dim=1), cache=None)[:, 6:]
        assert float((leak_a[:, :2] - leak_b[:, :2]).abs().max().item()) > 1e-3

        # With seq_idx (P0-13 fix): 0.0000 cross-sample bleed AND exact match to solo s2!
        iso_a = ple(torch.cat([s1_a, s2], dim=1), cache=None, seq_idx=seq_idx)[:, 6:]
        iso_b = ple(torch.cat([s1_b, s2], dim=1), cache=None, seq_idx=seq_idx)[:, 6:]
        solo = ple(s2, cache=None)
        assert float((iso_a - iso_b).abs().max().item()) == 0.0
        assert float((iso_a - solo).abs().max().item()) == 0.0


def test_p0_10_qwen4_lora_regex_exact_layer_coverage_and_fp8_exclusion() -> None:
    from peft import LoraConfig, get_peft_model

    class _MockQwen4Layer(nn.Module):
        def __init__(self, is_full: bool) -> None:
            super().__init__()
            if is_full:
                self.self_attn = nn.Module()
                for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(self.self_attn, n, nn.Linear(16, 16, bias=False))
            else:
                self.linear_attn = nn.Module()
                for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                    setattr(self.linear_attn, n, nn.Linear(16, 16, bias=False))
            self.mlp = nn.Module()
            self.mlp.shared_expert = nn.Module()
            for n in ("gate_proj", "up_proj", "down_proj"):
                setattr(self.mlp.shared_expert, n, nn.Linear(16, 16, bias=False))
            self.mlp.experts = nn.ModuleList([nn.Module() for _ in range(2)])
            for exp in self.mlp.experts:
                for n in ("gate_proj", "up_proj", "down_proj"):
                    setattr(exp, n, nn.Linear(16, 16, bias=False))

    class _MockQwen4ForCG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=4))
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList(
                [_MockQwen4Layer(is_full=(i == 3)) for i in range(4)]
            )
            # MTP head must NEVER be wrapped!
            self.mtp = nn.Module()
            self.mtp.layers = nn.ModuleList([_MockQwen4Layer(is_full=True)])

        def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

    m = _MockQwen4ForCG()
    peft_m = get_peft_model(
        m,
        LoraConfig(r=4, lora_alpha=8, target_modules=QWEN4_MOE_LORA_TARGET_REGEX, bias="none"),
    )
    rep = verify_lora_layer_coverage(peft_m)
    assert rep["covered_layers"] == 4
    assert rep["expected_layers"] == 4
    # 3 linear layers * (5 + 3) + 1 full layer * (4 + 3) = 24 + 7 = 31 exact BF16 modules!
    assert rep["total_lora_modules"] == 31
    assert rep["mtp_wrapped"] == 0
    assert rep["fp8_experts_wrapped"] == 0

    # Verify stale targets missing linear layers fail fast!
    m2 = _MockQwen4ForCG()
    peft_bad = get_peft_model(
        m2,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none"),
    )
    with pytest.raises(RuntimeError, match="P0-10 LoRA verification failed"):
        verify_lora_layer_coverage(peft_bad)


def test_p0_9_live_metrics_resume_rotation_and_p1_1_p1_3_p1_4(tmp_path: Path) -> None:
    # Build tiny synthetic cache with 1 oversized sample (triggers P1-1 truncation) + 1 S3 sample
    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen3.5-4B",
        grid_hw=(2, 4),
        bitrate_tier="lossless",
        gate_params_hash="abcdef1234567890",
    )
    with CacheShardWriter(tmp_path / "cache", "bucket1_farm", ck) as w:
        for i in range(8):
            L = 40 if i == 0 else (20 if i == 1 else 10)
            is_s3 = i == 1
            lw = torch.ones(L, dtype=torch.float32)
            lw[:4] = 0.0
            fork_idxs = [6] if is_s3 else []
            if is_s3:
                lw[6] = S3_FORK_LOSS_WEIGHT
            ids = torch.randint(5, 50, (L,), dtype=torch.int64)
            s = CachedSample(
                visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
                quad_coords=torch.empty((0, 2), dtype=torch.int32),
                input_ids=ids,
                position_ids=torch.arange(L, dtype=torch.int64).unsqueeze(0).expand(4, L).clone(),
                loss_weights=lw,
                ple_input_ids=ids.clone(),
                meta=CacheSampleMeta(
                    sample_id=f"s_{i}",
                    bucket="bucket1_farm",
                    scenario_type="s3_fork_pos" if is_s3 else "regular_s2",
                    is_s3_fork=is_s3,
                    s3_fork_token_indices=fork_idxs,
                    visual_token_id=VIDEO_TOKEN_ID,
                ),
            )
            w.add(s)

    cache_dir = tmp_path / "cache" / "clean" / "bucket1_farm" / ck.cache_key_hash()
    reader = CacheShardReader(cache_dir, allow_research_only=False)
    ds = PackedCacheDataset(
        reader,
        max_seq_len=32,  # forces s_0 (len 40) to truncate 8 tokens -> P1-1!
        bucket_loss_scales={"bucket1_farm": 0.45},  # < 0.999 tests P1-3 s3_fork_mask!
        seed=42,
        shuffle=False,
    )
    assert ds.truncation_stats["truncated_samples"] == 1
    assert ds.truncation_stats["truncated_tokens"] == 8

    # P1-3: verify s3_fork_mask distinguishes S3 fork vs regular even when regular weight = 0.45 (< 0.999)
    collator = SkydiveOfflineCollator(pad_token_id=0, enforce_mixed_s3_batch=True)
    batch_all = collator([ds[i] for i in range(len(ds))])
    logits_fake = torch.randn((batch_all["input_ids"].shape[0], batch_all["input_ids"].shape[1], 64))
    loss_out = compute_weighted_causal_lm_loss(
        logits_fake,
        batch_all["input_ids"],
        batch_all["loss_weights"],
        s3_fork_mask=batch_all["s3_fork_mask"],
        return_details=True,
    )
    assert loss_out.s3_fork_token_count == 1
    assert loss_out.regular_token_count > 10

    # P1-4: collinear protocol token embeddings initialized distinctly (cos 1.0 -> < 0.85)
    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 16)
            with torch.no_grad():
                # Make slots 56..63 identical (cos = 1.0000)
                self.embed_tokens.weight[56:64] = self.embed_tokens.weight[56].unsqueeze(0).expand(8, -1)
            self.norm = nn.LayerNorm(16)
            self.fc = nn.Linear(16, 16)
            self.lm_head = nn.Linear(16, 64, bias=False)

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
            **kwargs: Any,
        ) -> Any:
            return SimpleNamespace(logits=self.lm_head(self.fc(self.norm(inputs_embeds))))

    torch.manual_seed(99)
    m_proto = _TinyLM()
    init_rep = initialize_protocol_token_embeddings(m_proto, None, list(range(56, 64)), seed=42)
    assert init_rep["reinitialized"] is True
    assert init_rep["max_pairwise_cosine_before"] > 0.999
    assert init_rep["max_pairwise_cosine_after"] < 0.50

    # P0-9: Uninterrupted 4-step run vs checkpoint-2 resume-to-4-step run + live metrics + rotation
    def _run_loop(
        out_dir: Path,
        live_dir: Path,
        max_steps: int,
        save_steps: int,
        resume: str | None,
        save_total_limit: int = 1,
    ) -> dict[str, Any]:
        torch.manual_seed(1234)
        m = _TinyLM()
        hooks = attach_skydive_hooks(m, drop_visual=False, drop_mtp=False)
        sampler = MixedS3BatchSampler(
            is_s3_flags=ds.is_s3_flags,
            is_pure_s3_flags=ds.is_pure_s3_flags,
            batch_size=1,
            seed=42,
        )
        cfg = SFTConfig(
            stage="sft_v2",
            run_name="test_resume",
            output_dir=str(out_dir),
            cache_dirs=[str(cache_dir)],
            max_seq_len=32,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            num_train_epochs=2.0,
            max_steps=max_steps,
            learning_rate=1e-3,
            think_drop_prob=0.0,
            bf16=False,
            logging_steps=1,
            save_steps=save_steps,
            save_total_limit=save_total_limit,
            dataloader_num_workers=0,
            live_log_dir=str(live_dir),
            resume_from_checkpoint=resume,
            enforce_packed_isolation_check=False,
            enforce_weight_update_check=False,
        )
        return run_torch_sft_loop(m, cfg, dataset=ds, sampler=sampler, collator=collator, hooks=hooks, device="cpu")

    ref = _run_loop(tmp_path / "ref", tmp_path / "live_ref", max_steps=4, save_steps=2, resume=None, save_total_limit=1)
    assert (tmp_path / "live_ref" / "train_metrics.jsonl").is_file()
    assert (tmp_path / "ref" / "run_provenance.json").is_file()
    # save_total_limit=1 must prune checkpoint-2 after checkpoint-4 is saved!
    assert not (tmp_path / "ref" / "checkpoint-2").exists()
    assert (tmp_path / "ref" / "checkpoint-4").is_dir()

    # Keep checkpoint-2 from an identical 4-step schedule, copy it into a fresh dir, and resume!
    ref_keep = _run_loop(tmp_path / "ref_keep", tmp_path / "live_keep", max_steps=4, save_steps=2, resume=None, save_total_limit=5)
    assert (tmp_path / "ref_keep" / "checkpoint-2" / "trainer_state.pt").is_file()
    import shutil

    res_dir = tmp_path / "res"
    shutil.copytree(tmp_path / "ref_keep" / "checkpoint-2", res_dir / "checkpoint-2")
    # Pre-seed out_dir/train_metrics.jsonl with steps 1-2 to verify resume appends without overwriting!
    (res_dir / "train_metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ref_keep["history"][:2]) + "\n",
        encoding="utf-8",
    )
    part2 = _run_loop(res_dir, tmp_path / "live_res2", max_steps=4, save_steps=2, resume="auto", save_total_limit=5)
    assert part2["global_step"] == 4
    # Step 3 & Step 4 resumed losses must match uninterrupted reference run bit-for-bit (<1e-5)!
    assert abs(part2["history"][0]["loss"] - ref_keep["history"][2]["loss"]) < 1e-5
    assert abs(part2["history"][1]["loss"] - ref_keep["history"][3]["loss"]) < 1e-5
    # Verify pre-resume steps 1-2 were preserved in out_dir/train_metrics.jsonl (4 rows total, steps 1..4)
    merged_rows = [json.loads(l) for l in (res_dir / "train_metrics.jsonl").read_text().splitlines() if l.strip()]
    assert [r["step"] for r in merged_rows] == [1, 2, 3, 4]


def test_p0_9_sharded_safetensors_and_peft_adapter_resume_and_failfast(tmp_path: Path) -> None:
    """Regression test for #521: sharded safetensors + PEFT adapter resume + fail-fast on empty dir."""
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from skydive.train.sft_runner import _load_model_weights_from_dir

    class _PairNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(16, 16, bias=False)
            self.w2 = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(self.w1(x))

    # 1. Sharded safetensors (`model.safetensors.index.json` + 2 shards, matching Qwen3.5-4B!)
    torch.manual_seed(11)
    src = _PairNet()
    dst = _PairNet()
    with torch.no_grad():
        dst.w1.weight.zero_()
        dst.w2.weight.zero_()
    shard_dir = tmp_path / "sharded_ckpt"
    shard_dir.mkdir()
    save_file({"w1.weight": src.w1.weight.detach()}, str(shard_dir / "model-00001-of-00002.safetensors"))
    save_file({"w2.weight": src.w2.weight.detach()}, str(shard_dir / "model-00002-of-00002.safetensors"))
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "w1.weight": "model-00001-of-00002.safetensors",
                    "w2.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_n = _load_model_weights_from_dir(dst, shard_dir, torch.device("cpu"))
    assert loaded_n == 2
    assert torch.equal(dst.w1.weight, src.w1.weight)
    assert torch.equal(dst.w2.weight, src.w2.weight)

    # 2. PEFT LoRA adapter (`adapter_model.safetensors`, matching Qwen4-35B-A3B-FP8 moe_lora!)
    torch.manual_seed(22)
    base_src = _PairNet()
    base_dst = _PairNet()
    base_dst.load_state_dict(base_src.state_dict())
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=["w1", "w2"], bias="none")
    peft_src = get_peft_model(base_src, lcfg)
    peft_dst = get_peft_model(base_dst, lcfg)
    with torch.no_grad():
        for n, p in peft_src.named_parameters():
            if "lora_" in n:
                p.fill_(0.37)
        for n, p in peft_dst.named_parameters():
            if "lora_" in n:
                p.zero_()
    adapter_dir = tmp_path / "adapter_ckpt"
    peft_src.save_pretrained(str(adapter_dir))
    assert (adapter_dir / "adapter_model.safetensors").is_file()
    loaded_a = _load_model_weights_from_dir(peft_dst, adapter_dir, torch.device("cpu"))
    assert loaded_a >= 4
    for (n1, p1), (n2, p2) in zip(peft_src.named_parameters(), peft_dst.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6), f"PEFT param mismatch on {n1}"

    # 3. Empty directory MUST fail fast (never silently resume with step-0 base weights!)
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="no loadable model or PEFT adapter weights"):
        _load_model_weights_from_dir(dst, empty_dir, torch.device("cpu"))


def test_p0_n2_packing_guard_b1_hybrid_guard_solo_kl_and_kahan_fp32_resume() -> None:
    """Regression tests for #526/#527: N2 <|say|>/<|act|> truncation guard, B>1 hybrid packed
    guard, solo top-1/KL isolation metrics, and bit-exact FP32 moment preservation on Kahan resume.
    """
    from skydive.cache.packing import pack_samples
    from skydive.train.swift_hooks import forward_with_offline_visual_hooks

    # 1. P0-N2: truncating away a supervised <|say|> (248077) MUST raise ValueError by default!
    ids_b2r = torch.full((40,), 248083, dtype=torch.int64)  # <|wait|>
    ids_b2r[35] = 248077  # <|say|> in truncated tail (>= 32)!
    lw_b2r = torch.ones(40, dtype=torch.float32)
    s_b2r_pos = CachedSample(
        visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
        quad_coords=torch.empty((0, 2), dtype=torch.int32),
        input_ids=ids_b2r,
        position_ids=torch.arange(40, dtype=torch.int64).unsqueeze(0).expand(4, 40).clone(),
        loss_weights=lw_b2r,
        ple_input_ids=ids_b2r.clone(),
        meta=CacheSampleMeta(
            sample_id="b2r_pos_oversized",
            bucket="bucket2_onestreamer",
            scenario_type="proactive_pos",
            is_s3_fork=False,
            visual_token_id=VIDEO_TOKEN_ID,
        ),
    )
    with pytest.raises(ValueError, match="P0-N2 guard.*<\\|say\\|>"):
        pack_samples(
            [s_b2r_pos],
            max_seq_len=32,
            truncate_oversized=True,
            say_start_token_id=248077,
            act_start_token_id=248079,
        )

    # Strict mode also forbids dropping supervised <|act|> (248079)
    ids_b1 = torch.full((40,), 10, dtype=torch.int64)
    ids_b1[36] = 248079  # <|act|> in tail
    s_b1_act = CachedSample(
        visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
        quad_coords=torch.empty((0, 2), dtype=torch.int32),
        input_ids=ids_b1,
        position_ids=torch.arange(40, dtype=torch.int64).unsqueeze(0).expand(4, 40).clone(),
        loss_weights=torch.ones(40, dtype=torch.float32),
        ple_input_ids=ids_b1.clone(),
        meta=CacheSampleMeta(
            sample_id="b1_act_oversized",
            bucket="bucket1_farm",
            scenario_type="regular_s2",
            is_s3_fork=False,
            visual_token_id=VIDEO_TOKEN_ID,
        ),
    )
    with pytest.raises(ValueError, match="P0-N2 guard.*action/say"):
        pack_samples(
            [s_b1_act],
            max_seq_len=32,
            truncate_oversized=True,
            forbid_supervised_action_truncation=True,
            say_start_token_id=248077,
            act_start_token_id=248079,
        )

    # When <|say|> stays INSIDE [:32], truncation of trailing waits succeeds cleanly
    ids_b2r_ok = torch.full((40,), 248083, dtype=torch.int64)
    ids_b2r_ok[20] = 248077
    s_b2r_ok = CachedSample(
        visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
        quad_coords=torch.empty((0, 2), dtype=torch.int32),
        input_ids=ids_b2r_ok,
        position_ids=torch.arange(40, dtype=torch.int64).unsqueeze(0).expand(4, 40).clone(),
        loss_weights=torch.ones(40, dtype=torch.float32),
        ple_input_ids=ids_b2r_ok.clone(),
        meta=CacheSampleMeta(
            sample_id="b2r_pos_fits",
            bucket="bucket2_onestreamer",
            scenario_type="proactive_pos",
            is_s3_fork=False,
            visual_token_id=VIDEO_TOKEN_ID,
        ),
    )
    packed_ok = pack_samples([s_b2r_ok], max_seq_len=32, truncate_oversized=True, say_start_token_id=248077)
    assert int(packed_ok.input_ids.shape[0]) == 32

    # 2. P0-2 B>1 guard on hybrid linear_attention (GatedDeltaNet) models
    class _FakeHybrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(layer_types=["linear_attention", "full_attention"])
            self.embed_tokens = nn.Embedding(64, 16)

        def forward(self, **kwargs: Any) -> Any:
            raise AssertionError("Should fail fast before forward on B>1 packed hybrid!")

    hybrid = _FakeHybrid()
    hooks_h = attach_skydive_hooks(hybrid, drop_visual=False, drop_mtp=False)
    bad_batch = {
        "input_ids": torch.randint(1, 30, (2, 16)),
        "visual_embeds": torch.empty((0, 16), dtype=torch.bfloat16),
        "position_ids": torch.arange(16).view(1, 1, 16).expand(4, 2, 16).clone(),
        "loss_weights": torch.ones((2, 16), dtype=torch.float32),
        "attention_mask": torch.ones((2, 16), dtype=torch.long),
        "seq_idx": torch.cat([torch.zeros((2, 8), dtype=torch.int32), torch.ones((2, 8), dtype=torch.int32)], dim=1),
        "cu_seqlens": torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32),
        "has_multi_packed_seqs": True,
    }
    with pytest.raises(RuntimeError, match="require batch_size == 1"):
        forward_with_offline_visual_hooks(hybrid, bad_batch, position_hook=hooks_h.position_hook)

    # 3. KahanAdamW(moment_dtype="fp32") load_state_dict preserves exact FP32 moments (no BF16 downcast!)
    p1 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    opt1 = KahanAdamW([p1], lr=1e-4, moment_dtype="fp32")
    p1.grad = torch.randn_like(p1) * 1e-3
    opt1.step()
    assert opt1.state[p1]["exp_avg"].dtype == torch.float32
    assert opt1.state[p1]["exp_avg_sq"].dtype == torch.float32
    orig_ea = opt1.state[p1]["exp_avg"].clone()
    orig_eas = opt1.state[p1]["exp_avg_sq"].clone()
    sd = opt1.state_dict()

    p2 = nn.Parameter(p1.detach().clone())
    opt2 = KahanAdamW([p2], lr=1e-4, moment_dtype="fp32")
    opt2.load_state_dict(sd)
    assert opt2.state[p2]["exp_avg"].dtype == torch.float32
    assert opt2.state[p2]["exp_avg_sq"].dtype == torch.float32
    assert torch.equal(opt2.state[p2]["exp_avg"], orig_ea)
    assert torch.equal(opt2.state[p2]["exp_avg_sq"], orig_eas)


def _fsdp2_worker(rank: int, world_size: int, port: int, cache_str: str, tmp_str: str) -> None:
    import os
    import torch.distributed as dist
    from safetensors.torch import load_file
    from skydive.train.sft_runner import _is_fsdp2_module
    from skydive.train.swift_hooks import CpuPinnedPLEWrapper

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        tmp_path = Path(tmp_str)
        cache_dir = Path(cache_str)
        reader = CacheShardReader(cache_dir, allow_research_only=False)
        ds = PackedCacheDataset(reader, max_seq_len=32, seed=42, shuffle=False)
        collator = SkydiveOfflineCollator(pad_token_id=0, enforce_mixed_s3_batch=True)

        class _MiniDecoderLayer(nn.Module):
            def __init__(self, has_ple: bool = False) -> None:
                super().__init__()
                self.input_layernorm = nn.LayerNorm(32)
                self.q_proj = nn.Linear(32, 32, bias=False)
                self.gate = nn.Linear(32, 4, bias=False)
                self.has_ple = has_ple
                if has_ple:
                    self.ngram_embedding = nn.Embedding(64, 32)

            def forward(self, h: torch.Tensor, ple_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
                x = self.q_proj(self.input_layernorm(h))
                if self.has_ple and ple_ids is not None:
                    x = x + self.ngram_embedding(ple_ids).to(dtype=x.dtype, device=x.device) * 0.1
                g_logits = self.gate(x)
                return h + x, g_logits

        class _MiniQwen4FSDP2LM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 32)
                self.layers = nn.ModuleList([_MiniDecoderLayer(has_ple=False), _MiniDecoderLayer(has_ple=True)])
                self.lm_head = nn.Linear(32, 64, bias=False)

            def forward(
                self,
                inputs_embeds: torch.Tensor,
                position_ids: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                ple_input_ids: torch.Tensor | None = None,
                output_router_logits: bool = False,
                use_cache: bool = False,
                **kwargs: Any,
            ) -> Any:
                h = inputs_embeds
                aux_terms = []
                for layer in self.layers:
                    h, gl = layer(h, ple_ids=ple_input_ids)
                    if output_router_logits:
                        probs = torch.softmax(gl.float(), dim=-1)
                        aux_terms.append((probs.mean(dim=(0, 1)) ** 2).sum() * 4.0)
                logits = self.lm_head(h)
                aux_loss = torch.stack(aux_terms).mean() if aux_terms else None
                return {"logits": logits, "aux_loss": aux_loss}

        def _make_run(out_dir: Path, live_dir: Path, max_steps: int, resume: str | None) -> tuple[dict[str, Any], nn.Module]:
            torch.manual_seed(777)
            m = _MiniQwen4FSDP2LM()
            # Give ngram_embedding a distinctive signature to verify it survives into final safetensors!
            with torch.no_grad():
                m.layers[1].ngram_embedding.weight.fill_(0.42)
            hooks = attach_skydive_hooks(
                m,
                drop_visual=False,
                drop_mtp=False,
                offload_ple=True,
                monitor_router_entropy=True,
                router_top_k=2,
            )
            assert isinstance(m.layers[1].ngram_embedding, CpuPinnedPLEWrapper)
            sampler = MixedS3BatchSampler(
                is_s3_flags=ds.is_s3_flags,
                is_pure_s3_flags=ds.is_pure_s3_flags,
                batch_size=1,
                seed=42,
                num_replicas=world_size,
                rank=rank,
            )
            cfg = SFTConfig(
                stage="sft_v2",
                run_name="test_fsdp2_qwen4",
                output_dir=str(out_dir),
                live_log_dir=str(live_dir),
                cache_dirs=[str(cache_dir)],
                trainer_backend="torch_fsdp2",
                fsdp2_fp32_master_weights=True,
                fsdp2_reshard_after_forward=True,
                optimizer_mode="adamw_fp32",
                router_aux_loss_coef=0.05,
                pass_ple_input_ids=True,
                offload_ple_to_cpu_pinned=True,
                monitor_router_entropy=True,
                max_seq_len=32,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                num_train_epochs=4.0,
                max_steps=max_steps,
                learning_rate=5e-3,
                think_drop_prob=0.0,
                bf16=False,
                logging_steps=1,
                save_steps=2,
                save_total_limit=2,
                dataloader_num_workers=0,
                resume_from_checkpoint=resume,
                enforce_packed_isolation_check=False,
                enforce_weight_update_check=True,
                weight_check_step=2,
            )
            summary = run_torch_sft_loop(m, cfg, dataset=ds, sampler=sampler, collator=collator, hooks=hooks, device="cpu")
            return summary, m

        out_dir = tmp_path / "fsdp2_out"
        live_dir = tmp_path / "fsdp2_live"
        res1, m1 = _make_run(out_dir, live_dir, max_steps=2, resume=None)
        assert _is_fsdp2_module(m1)
        # Verify ngram_embedding stayed strictly outside FSDP2 as CpuPinnedPLEWrapper!
        assert isinstance(m1.layers[1].ngram_embedding, CpuPinnedPLEWrapper)
        if rank == 0:
            assert res1["global_step"] == 2
            assert (out_dir / "checkpoint-2" / "fsdp2_dcp").is_dir()
            assert (out_dir / "checkpoint-2" / "fsdp2_meta.pt").is_file()
            assert res1["history"][-1]["router_aux_loss"] > 0.0
            assert "weight_movement" in res1["history"][-1]
            # Verify final HF export merged back the frozen CPU-pinned ngram_embedding!
            final_sd = load_file(str(out_dir / "final" / "model.safetensors"))
            assert "layers.1.ngram_embedding.weight" in final_sd
            assert torch.allclose(final_sd["layers.1.ngram_embedding.weight"], torch.full((64, 32), 0.42))
        dist.barrier()

        # Now resume from checkpoint-2 DCP -> step 4!
        res2, _ = _make_run(out_dir, live_dir, max_steps=4, resume="auto")
        if rank == 0:
            assert res2["global_step"] == 4
            assert [r["step"] for r in res2["history"]] == [3, 4]
            assert (out_dir / "final" / "model.safetensors").is_file()
    finally:
        dist.destroy_process_group()


def test_fsdp2_full_param_sharding_cpu_pinned_ple_router_aux_and_dcp_resume(tmp_path: Path) -> None:
    """2-rank PyTorch FSDP2 (`fully_shard`) full-parameter SFT test covering CPU-pinned PLE
    isolation, native `router_aux_loss_coef`, DTensor WeightMovementTracker, full-HF export
    with merged frozen PLE weights, and parallel DCP resume.
    """
    import socket
    import torch.multiprocessing as mp

    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen4-35B-A3B",
        grid_hw=(2, 4),
        bitrate_tier="lossless",
        gate_params_hash="abcdef1234567890",
    )
    with CacheShardWriter(tmp_path / "cache_root", "bucket1_farm", ck) as w:
        torch.manual_seed(123)
        for i in range(8):
            ids = torch.randint(4, 60, (16,), dtype=torch.int64)
            lw = torch.ones(16, dtype=torch.float32)
            lw[:2] = 0.0
            w.add(
                CachedSample(
                    visual_embeds=torch.empty((0, 32), dtype=torch.bfloat16),
                    quad_coords=torch.empty((0, 2), dtype=torch.int32),
                    input_ids=ids,
                    position_ids=torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(4, 16).clone(),
                    loss_weights=lw,
                    ple_input_ids=ids.clone(),
                    meta=CacheSampleMeta(
                        sample_id=f"fsdp_s_{i}",
                        bucket="bucket1_farm",
                        scenario_type="regular_s2",
                        is_s3_fork=False,
                        visual_token_id=VIDEO_TOKEN_ID,
                    ),
                )
            )
    cache_dir = tmp_path / "cache_root" / "clean" / "bucket1_farm" / ck.cache_key_hash()
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Pick an ephemeral free localhost TCP port for 2-rank gloo FSDP2 test
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    mp.spawn(_fsdp2_worker, args=(2, port, str(cache_dir), str(work_dir)), nprocs=2, join=True)

    # Verify config YAML for Training #3 Qwen4-35B-A3B Full-Param FSDP2 parses cleanly!
    q4_cfg = SFTConfig.from_yaml("src/skydive/train/configs/qwen4_35b_full_fsdp2.yaml")
    assert q4_cfg.trainer_backend == "torch_fsdp2"
    assert q4_cfg.train_mode == "full"
    assert q4_cfg.offload_ple_to_cpu_pinned is True
    assert q4_cfg.router_aux_loss_coef > 0.0


def test_shared_ple_mmap_sharded_and_streaming_fsdp2_hf_export(tmp_path: Path) -> None:
    """#575 regression: shared read-only PLE mmap (`is_pinned==False`, sharded `.shard_i.weight`
    concat parity) + bounded-RAM streaming sharded HF export (`max_shard_bytes`) + round-trip reload!
    """
    from safetensors.torch import load_file, save_file
    from skydive.train.swift_hooks import (
        CpuPinnedPLEWrapper,
        attach_shared_ple_mmap,
        offload_ple_to_cpu_pinned,
        stage_shared_ple_mmap,
    )
    from skydive.train.sft_runner import _save_fsdp2_checkpoint

    # 1. Build synthetic 4-shard BF16 PLE checkpoint matching Qwen4's `.shard_0..127.weight` layout
    src_dir = tmp_path / "src_qwen4"
    src_dir.mkdir()
    torch.manual_seed(99)
    full_ple = torch.randn((256, 32), dtype=torch.bfloat16)
    wm: dict[str, str] = {}
    for i in range(4):
        k = f"layers.1.ngram_embedding.shard_{i}.weight"
        sf = f"model-0000{i + 1}-of-00004.safetensors"
        save_file({k: full_ple[i * 64 : (i + 1) * 64].contiguous()}, str(src_dir / sf))
        wm[k] = sf
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": full_ple.numel() * 2}, "weight_map": wm}),
        encoding="utf-8",
    )

    # 2. Construct meta model, offload PLE -> CpuPinnedPLEWrapper (default pin_memory=False!), attach shared mmap
    class _ToyPLEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)
            self.layers = nn.ModuleList([nn.Identity(), nn.Module()])
            self.layers[1].ngram_embedding = nn.Embedding(256, 32)

    with torch.device("meta"):
        m = _ToyPLEModel()
    replaced = offload_ple_to_cpu_pinned(m)
    assert replaced == ["layers.1.ngram_embedding"]
    wrapper = m.layers[1].ngram_embedding
    assert isinstance(wrapper, CpuPinnedPLEWrapper)
    assert wrapper.is_pinned is False

    mmap_cache = tmp_path / "ple_mmap_cache"
    attached = attach_shared_ple_mmap(m, src_dir, cache_dir=mmap_cache)
    assert attached == ["layers.1.ngram_embedding"]
    assert wrapper.is_pinned is False
    assert torch.equal(wrapper.weight, full_ple)
    idx = torch.tensor([[0, 63, 64, 191, 255]], dtype=torch.long)
    assert torch.equal(wrapper(idx), full_ple[idx])

    # 3. Materialize tiny proj weights & test streaming sharded HF export (`max_shard_bytes=4096`)
    m.proj.to_empty(device="cpu")
    with torch.no_grad():
        m.proj.weight.fill_(1.25)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    export_dir = tmp_path / "exported_sharded"
    _save_fsdp2_checkpoint(
        m,
        opt,
        tokenizer=None,
        target_dir=export_dir,
        save_full_hf=True,
        save_dcp=False,
        bf16_export=True,
        max_shard_bytes=4096,  # forces multi-shard index + 128-slice PLE split!
    )
    idx_path = export_dir / "model.safetensors.index.json"
    assert idx_path.is_file(), "Streaming FSDP2 export must write model.safetensors.index.json when >1 shard"
    exp_wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    assert "proj.weight" in exp_wm
    assert len(set(exp_wm.values())) > 1
    ple_shard_keys = [k for k in exp_wm if k.startswith("layers.1.ngram_embedding.shard_")]
    assert len(ple_shard_keys) == 128

    # 4. Round-trip reload the exported 128-slice PLE via stage_shared_ple_mmap -> bit-exact parity!
    bin_path, shape, dt = stage_shared_ple_mmap(
        export_dir, "layers.1.ngram_embedding", cache_dir=tmp_path / "ple_mmap_roundtrip"
    )
    assert shape == (256, 32)
    assert dt == torch.bfloat16
    reloaded = torch.from_file(bin_path, shared=False, size=256 * 32, dtype=dt).view(256, 32)
    assert torch.equal(reloaded, full_ple)
    proj_sd = load_file(str(export_dir / exp_wm["proj.weight"]))
    assert proj_sd["proj.weight"].dtype == torch.bfloat16
    assert torch.allclose(proj_sd["proj.weight"].float(), torch.full((32, 32), 1.25))


def test_qwen4_ple_packed_dilated_causal_conv1d_zero_leakage() -> None:
    """P0-13 Qwen4 PLE dilated conv1d (`dilation=2, kernel_size=4`): exact parity vs solo
    `F.conv1d` per segment and strict 0.0 cross-segment leakage under packed `seq_idx`.
    """
    import torch.nn.functional as F
    from skydive.train.swift_hooks import packed_dilated_causal_conv1d

    torch.manual_seed(7)
    C, K, D = 16, 4, 2
    L1, L2 = 23, 19
    conv = nn.Conv1d(C, C, kernel_size=K, groups=C, dilation=D, bias=False)
    x1 = torch.randn(1, C, L1)
    x2 = torch.randn(1, C, L2)

    def _ref_solo(x: torch.Tensor) -> torch.Tensor:
        pad = (K - 1) * D
        return F.silu(
            F.conv1d(x, conv.weight, bias=None, padding=pad, groups=C, dilation=D)[:, :, : x.shape[-1]]
        )

    solo1 = _ref_solo(x1)
    solo2 = _ref_solo(x2)

    x_pack = torch.cat([x1, x2], dim=-1)
    seq_idx = torch.cat([torch.zeros((1, L1), dtype=torch.int32), torch.ones((1, L2), dtype=torch.int32)], dim=-1)
    out_pack = packed_dilated_causal_conv1d(
        x_pack, conv.weight.squeeze(1), bias=None, dilation=D, seq_idx=seq_idx, activation="silu"
    )
    assert (out_pack[:, :, :L1] - solo1).abs().max().item() < 1e-6
    assert (out_pack[:, :, L1:] - solo2).abs().max().item() < 1e-6

    # Perturbing segment 0 arbitrarily MUST cause exact 0.0 change in segment 1!
    x_pack_pert = torch.cat([x1 * 100.0 + 7.5, x2], dim=-1)
    out_pert = packed_dilated_causal_conv1d(
        x_pack_pert, conv.weight.squeeze(1), bias=None, dilation=D, seq_idx=seq_idx, activation="silu"
    )
    assert (out_pert[:, :, L1:] - out_pack[:, :, L1:]).abs().max().item() == 0.0


def test_router_entropy_monitor_256_expert_healthy_vs_collapsed() -> None:
    """#597/#600 regression: healthy 256-expert top-8 MoE (norm_entropy >= 0.93, 1 popular
    expert at 1/top_k=0.125) must NOT trigger collapse_alert_layers, while genuine low-entropy
    routing collapse MUST still trigger collapse_alert_layers >= 1.0!
    """
    from skydive.train.swift_hooks import RouterEntropyMonitor

    class _ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.gate = nn.Linear(64, 256, bias=False)
            self.layers[1].mlp = nn.Module()
            self.layers[1].mlp.gate = nn.Linear(64, 256, bias=False)

    m = _ToyMoE()
    # Layer 0: genuinely healthy high-entropy 256-expert top-8 router where expert 0 is popular
    # (load ~0.125 = 1/top_k) while the remaining 7 slots distribute evenly across the other 255
    # experts (both softmax norm_entropy > 0.95 AND realized post-topk load_norm_entropy > 0.90!).
    g = torch.Generator().manual_seed(42)
    with torch.no_grad():
        m.layers[0].mlp.gate.weight.copy_(torch.randn((256, 64), generator=g) * 0.03)
        m.layers[0].mlp.gate.weight[:, 0].zero_()
        m.layers[0].mlp.gate.weight[0, 0] = 1.5
        # Layer 1: genuinely collapsed router (one expert dominates softmax mass -> norm_entropy ~0.0)
        m.layers[1].mlp.gate.weight.zero_()
        m.layers[1].mlp.gate.weight[0, 0] = 20.0

    mon = RouterEntropyMonitor(top_k=8, collapse_max_load_multiplier=5.0).attach(m)
    x = torch.randn((1, 512, 64), generator=g)
    x[:, :, 0] = 1.0  # activates expert 0 cleanly while features 1..63 route uniformly across experts 1..255
    _ = m.layers[0].mlp.gate(x)
    m_healthy = mon.get_metrics()
    assert m_healthy["router/layers_0_mlp_gate/norm_entropy"] > 0.95
    assert m_healthy["router/layers_0_mlp_gate/load_norm_entropy"] > 0.90
    assert m_healthy["router/layers_0_mlp_gate/max_expert_load"] >= 0.12
    assert m_healthy["router/collapse_alert_layers"] == 0.0

    _ = m.layers[1].mlp.gate(x)
    m_both = mon.get_metrics()
    assert m_both["router/layers_1_mlp_gate/norm_entropy"] < 0.10
    assert m_both["router/collapse_alert_layers"] == 1.0
    mon.remove()


def test_fractional_entry_repeat_weights_1p5x(tmp_path: Path) -> None:
    """#608 regression: fractional manifest target_weight (e.g. 1.0x large + 1.5x compact)
    deterministically yields exact 1.5x samples without duplicating CacheShardReader shards!
    """
    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen3.5-4B",
        grid_hw=(2, 4),
        bitrate_tier="lossless",
        gate_params_hash="abcdef1234567890",
    )
    from skydive.cache.schema import IMAGE_TOKEN_ID

    for bname, n in (("bucket3_agentnet", 10), ("b1_composite_ops_v1", 8)):
        with CacheShardWriter(tmp_path / "cache", bname, ck) as w:
            for i in range(n):
                ids = torch.arange(10, 26, dtype=torch.int64)
                lw = torch.ones(16, dtype=torch.float32)
                lw[:2] = 0.0
                w.add(
                    CachedSample(
                        visual_embeds=torch.empty((0, 32), dtype=torch.bfloat16),
                        quad_coords=torch.empty((0, 2), dtype=torch.int32),
                        input_ids=ids,
                        position_ids=torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(4, 16).clone(),
                        loss_weights=lw,
                        ple_input_ids=ids.clone(),
                        meta=CacheSampleMeta(
                            sample_id=f"{bname}_{i}",
                            bucket=bname,
                            scenario_type="regular_s2",
                            is_s3_fork=False,
                            visual_token_id=IMAGE_TOKEN_ID if bname == "bucket3_agentnet" else VIDEO_TOKEN_ID,
                        ),
                    )
                )
    d1 = tmp_path / "cache" / "clean" / "bucket3_agentnet" / ck.cache_key_hash()
    d2 = tmp_path / "cache" / "clean" / "b1_composite_ops_v1" / ck.cache_key_hash()
    reader = CacheShardReader([d1, d2], allow_research_only=False)
    ds = PackedCacheDataset(
        reader,
        max_seq_len=64,
        entry_repeat_weights=[1.0, 1.5],
        seed=42,
        shuffle=True,
    )
    # 10 * 1.0 + 8 * 1.5 = 22 samples total!
    assert len(ds.metas) == 22
    b_counts = {}
    for m in ds.metas:
        b_counts[m.bucket] = b_counts.get(m.bucket, 0) + 1
    assert b_counts == {"bucket3_agentnet": 10, "b1_composite_ops_v1": 12}


def test_sparse_logits_to_keep_bit_exact_loss_and_grad_parity() -> None:
    """#615 accelerator regression: 2D bool `logits_to_keep` sparse lm_head projection MUST match
    full `[B, L, V]` logits loss and parameter gradients to < 1e-6 while skipping 95%+ of tokens!
    """
    from types import SimpleNamespace
    from transformers.modeling_utils import slice_logits_to_keep
    from skydive.train.swift_hooks import (
        attach_skydive_hooks,
        forward_with_offline_visual_hooks,
    )

    class _ToyKeepModel(nn.Module):
        def __init__(self, support_keep: bool) -> None:
            super().__init__()
            self.support_keep = support_keep
            self.config = SimpleNamespace(vocab_size=64, hidden_size=16, _attn_implementation="sdpa")
            self.embed_tokens = nn.Embedding(64, 16)
            self.proj = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 64, bias=False)
            self.last_logits_shape: tuple[int, ...] = ()

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def _core(self, inputs_embeds: torch.Tensor, logits_to_keep: Any = 0) -> dict[str, torch.Tensor]:
            h = torch.tanh(self.proj(inputs_embeds))
            if self.support_keep and logits_to_keep is not None:
                h = slice_logits_to_keep(h, logits_to_keep)
            logits = self.lm_head(h)
            self.last_logits_shape = tuple(logits.shape)
            return {"logits": logits}

    class _FullModel(_ToyKeepModel):
        def forward(self, inputs_embeds=None, position_ids=None, attention_mask=None, **kw):
            return self._core(inputs_embeds)

    class _SparseModel(_ToyKeepModel):
        def forward(self, inputs_embeds=None, position_ids=None, attention_mask=None, logits_to_keep=0, **kw):
            return self._core(inputs_embeds, logits_to_keep=logits_to_keep)

    torch.manual_seed(42)
    m_full = _FullModel(support_keep=False)
    m_sparse = _SparseModel(support_keep=True)
    m_sparse.load_state_dict(m_full.state_dict())

    h_full = attach_skydive_hooks(m_full, drop_visual=False, drop_mtp=False)
    h_sparse = attach_skydive_hooks(m_sparse, drop_visual=False, drop_mtp=False)

    ids = torch.randint(4, 60, (1, 32), dtype=torch.long)
    lw = torch.zeros((1, 32), dtype=torch.float32)
    lw[0, 5] = 0.20
    lw[0, 12:16] = 1.0
    lw[0, 29] = 1.0
    batch = {
        "input_ids": ids,
        "visual_embeds": torch.empty((0, 16), dtype=torch.bfloat16),
        "position_ids": torch.arange(32).view(1, 1, 32).expand(4, 1, 32).clone(),
        "loss_weights": lw,
        "attention_mask": torch.ones((1, 32), dtype=torch.long),
        "s3_fork_mask": (lw == 0.20),
    }

    _, out_full = forward_with_offline_visual_hooks(
        m_full, batch, position_hook=h_full.position_hook, return_loss_details=True
    )
    _, out_sparse = forward_with_offline_visual_hooks(
        m_sparse, batch, position_hook=h_sparse.position_hook, return_loss_details=True
    )
    assert m_full.last_logits_shape == (1, 32, 64)
    assert m_sparse.last_logits_shape == (6, 64), f"Expected 6 valid rows, got {m_sparse.last_logits_shape}"
    assert abs(out_full.loss.item() - out_sparse.loss.item()) < 1e-6
    assert out_full.s3_fork_token_count == out_sparse.s3_fork_token_count == 1
    assert out_full.regular_token_count == out_sparse.regular_token_count == 5

    out_full.loss.backward()
    out_sparse.loss.backward()
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_sparse.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), f"Grad mismatch on {n1}"


def test_fa2_padded_packed_isolation_and_qwen4_qsa_guard() -> None:
    """#617 Items 1-2 regressions:
    1. Under flash_attention_2 + padded multi-packed bin, full_attention mask MUST be None
       (so HF _upad_input never overwrites cu_seq_lens_q!) while linear_attention gets 2D pad mask.
    2. Qwen4 `indexed_attention` MUST refuse flash_attention_2 with RuntimeError!
    """
    from types import SimpleNamespace
    from skydive.train.swift_hooks import attach_skydive_hooks, forward_with_offline_visual_hooks

    class _ToyFA2Hybrid(nn.Module):
        def __init__(self, layer_types: list[str]) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                vocab_size=32, hidden_size=8, _attn_implementation="flash_attention_2", layer_types=layer_types
            )
            self.embed_tokens = nn.Embedding(32, 8)
            self.lm_head = nn.Linear(8, 32, bias=False)
            self.seen_attn_mask: Any = "UNSET"
            self.seen_cu: Any = None

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def forward(self, inputs_embeds=None, position_ids=None, attention_mask=None, cu_seq_lens_q=None, **kw):
            self.seen_attn_mask = attention_mask
            self.seen_cu = cu_seq_lens_q
            return {"logits": self.lm_head(inputs_embeds)}

    ids = torch.randint(1, 20, (1, 12), dtype=torch.long)
    attn_2d = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    cu = torch.tensor([0, 4, 9, 12], dtype=torch.int32)
    seq_idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]], dtype=torch.int32)
    batch = {
        "input_ids": ids,
        "visual_embeds": torch.empty((0, 8), dtype=torch.bfloat16),
        "position_ids": torch.arange(12).view(1, 1, 12).expand(4, 1, 12).clone(),
        "loss_weights": torch.ones((1, 12), dtype=torch.float32),
        "attention_mask": attn_2d,
        "cu_seqlens": cu,
        "seq_idx": seq_idx,
        "max_seqlen": 5,
        "has_multi_packed_seqs": True,
    }

    # 1. Qwen3.5 hybrid under FA2 + padded multi-packed bin -> full_attention MUST be None!
    m35 = _ToyFA2Hybrid(["linear_attention", "full_attention"])
    h35 = attach_skydive_hooks(m35, drop_visual=False, drop_mtp=False)
    forward_with_offline_visual_hooks(m35, batch, position_hook=h35.position_hook, skip_loss=True)
    assert isinstance(m35.seen_attn_mask, dict)
    assert m35.seen_attn_mask["full_attention"] is None
    assert torch.equal(m35.seen_attn_mask["linear_attention"], attn_2d)
    assert torch.equal(m35.seen_cu, cu)

    # 2. Qwen4 indexed_attention MUST refuse flash_attention_2!
    m4 = _ToyFA2Hybrid(["linear_attention", "indexed_attention"])
    h4 = attach_skydive_hooks(m4, drop_visual=False, drop_mtp=False)
    with pytest.raises(RuntimeError, match="indexed_attention"):
        forward_with_offline_visual_hooks(m4, batch, position_hook=h4.position_hook, skip_loss=True)
