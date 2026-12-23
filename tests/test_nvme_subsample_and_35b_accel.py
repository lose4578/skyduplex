"""Unit tests for #342:
1. Local NVMe hot-cache staging (`scripts/stage_manifest_to_local_scratch.py`) + DataLoader prefetch config
2. Deterministic fractional subsampling (`0 < target_weight < 1.0`) in `PackedCacheDataset` & `SFTConfig`
3. 35B acceleration stack:
   - Liger RMSNorm (`offset=1.0, casting_mode="gemma", in_place=False`) + strict `group_size is None` guard
   - Selective in-place `nn.Module.compile` (zero `_orig_mod.` state_dict pollution)
   - Real 4-rank PyTorch 2.15 2D `FSDP2 (dp_shard=2) x EP (ep=2)` forward, exact gradient,
     mesh-safe global L2 grad clipping, and standard HF `[E_global, ...]` gather/scatter roundtrip!
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace
from typing import Any, List, Tuple

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from skydive.cache.packing import PackedCacheDataset
from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    IMAGE_TOKEN_ID,
    TrainingMixEntry,
    VIDEO_TOKEN_ID,
    load_training_manifest,
    resolve_bucket_cache_dir,
    write_training_manifest,
)
from skydive.train.expert_parallel import (
    build_ep_param_map,
    clip_grad_norm_distributed,
    gather_ep_expert_param,
    scatter_ep_expert_param,
)
from skydive.train.sft_runner import (
    SFTConfig,
    apply_fsdp2_sharding,
    apply_selective_torch_compile,
    build_sft_dataset_and_dataloader,
    patch_liger_kernels,
    resolve_cache_dirs_scales_and_weights,
)


def _load_stage_module() -> Any:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "stage_manifest_to_local_scratch.py"
    spec = importlib.util.spec_from_file_location("stage_manifest_to_local_scratch", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_bucket(
    root: Path,
    bucket: str,
    ck: CacheKeySpec,
    n_samples: int,
    *,
    visual_token_id: int = VIDEO_TOKEN_ID,
) -> Path:
    with CacheShardWriter(root, bucket, ck, max_shard_bytes=1024 * 1024) as w:
        for i in range(n_samples):
            ids = torch.arange(100, 124, dtype=torch.int64)
            lw = torch.ones(24, dtype=torch.float32)
            lw[:4] = 0.0
            w.add(
                CachedSample(
                    visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
                    quad_coords=torch.empty((0, 2), dtype=torch.int32),
                    input_ids=ids,
                    position_ids=torch.arange(24, dtype=torch.int64).unsqueeze(0).expand(4, 24).clone(),
                    loss_weights=lw,
                    ple_input_ids=ids.clone(),
                    meta=CacheSampleMeta(
                        sample_id=f"{bucket}_{i:03d}",
                        bucket=bucket,
                        scenario_type="regular_s2",
                        is_s3_fork=False,
                        visual_token_id=visual_token_id,
                    ),
                )
            )
    return resolve_bucket_cache_dir(root, bucket, ck.cache_key_hash())


# ---------------------------------------------------------------------------
# 1. Local NVMe Hot-Cache Staging + DataLoader Prefetch Config
# ---------------------------------------------------------------------------


def test_stage_manifest_to_local_scratch_full_reuse_invalidation_and_partial(tmp_path: Path) -> None:
    stage_mod = _load_stage_module()
    ck = CacheKeySpec("Qwen/Qwen4-35B-A3B", (2, 4), "streaming_v2", "nvme1234567890ab")
    src_root = tmp_path / "remote_oss"
    d_clean = _write_synthetic_bucket(src_root, "bucket3_agentnet", ck, 6, visual_token_id=IMAGE_TOKEN_ID)
    d_res = _write_synthetic_bucket(src_root, "bucket2_onestreamer", ck, 4, visual_token_id=VIDEO_TOKEN_ID)

    src_manifest = tmp_path / "train_manifest.json"
    write_training_manifest(
        src_manifest,
        [
            TrainingMixEntry("bucket3_agentnet", "clean", str(d_clean), 1.0, ck.cache_key_hash(), ck.vit_model_id, 0.85),
            TrainingMixEntry("bucket2_onestreamer", "research_only", str(d_res), 1.0, ck.cache_key_hash(), ck.vit_model_id, 20.0),
        ],
        allow_research_only=True,
        name="nvme_test",
    )

    local_root = tmp_path / "local_nvme"
    out_manifest = tmp_path / "staged_manifest.json"

    # First run: stages both dirs cleanly with atomic .ready.json sentinels
    s1 = stage_mod.stage_manifest_to_local_scratch(
        src_manifest, local_root, out_manifest=out_manifest, workers=4, min_free_gb=0.0
    )
    assert s1["unique_dirs"] == 2
    assert s1["staged_dirs"] == 2
    assert s1["reused_dirs"] == 0
    assert s1["skipped_dirs"] == 0
    assert out_manifest.is_file()

    # Rewritten manifest passes physical clean/research isolation & CacheShardReader reads exact samples
    loaded = load_training_manifest(out_manifest, allow_research_only=True)
    staged_dirs = [Path(e["cache_dir"]) for e in loaded["entries"]]
    assert all(str(d).startswith(str(local_root)) for d in staged_dirs)
    assert all((d / stage_mod.READY_FILENAME).is_file() for d in staged_dirs)
    reader = CacheShardReader(staged_dirs, allow_research_only=True)
    assert len(reader) == 10

    # Second run (cross-job reuse!): 0 bytes copied, both dirs reused instantaneously!
    s2 = stage_mod.stage_manifest_to_local_scratch(
        src_manifest, local_root, out_manifest=out_manifest, workers=4, min_free_gb=0.0
    )
    assert s2["staged_dirs"] == 0
    assert s2["reused_dirs"] == 2
    assert s2["copied_gib"] == 0.0

    # Source mutation invalidates ONLY the mutated entry!
    (d_clean / "extra_note.txt").write_text("changed", encoding="utf-8")
    s3 = stage_mod.stage_manifest_to_local_scratch(
        src_manifest, local_root, out_manifest=out_manifest, workers=4, min_free_gb=0.0
    )
    assert s3["staged_dirs"] == 1
    assert s3["reused_dirs"] == 1

    # Tight free space guard: fail fast without --allow-partial, fallback cleanly with --allow-partial
    local_root2 = tmp_path / "local_nvme_tight"
    with pytest.raises(OSError, match="Insufficient free space"):
        stage_mod.stage_manifest_to_local_scratch(
            src_manifest, local_root2, min_free_gb=1e9, allow_partial=False
        )
    out_partial = tmp_path / "partial_manifest.json"
    s_part = stage_mod.stage_manifest_to_local_scratch(
        src_manifest, local_root2, out_manifest=out_partial, min_free_gb=1e9, allow_partial=True
    )
    assert s_part["skipped_dirs"] == 2
    part_loaded = load_training_manifest(out_partial, allow_research_only=True)
    assert [Path(e["cache_dir"]) for e in part_loaded["entries"]] == [d_clean, d_res]


def test_dataloader_prefetch_and_yaml_workers_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for yname in ("qwen4_35b_wave3_polish.yaml", "qwen4_35b_full_fsdp2.yaml"):
        cfg = SFTConfig.from_yaml(repo_root / "src/skydive/train/configs" / yname)
        cfg.validate()
        assert cfg.dataloader_num_workers == 4
        assert cfg.dataloader_prefetch_factor == 2
        assert cfg.dataloader_persistent_workers is True
    with pytest.raises(ValueError, match="dataloader_prefetch_factor"):
        SFTConfig(cache_dirs=["/tmp/x"], dataloader_prefetch_factor=0).validate()
    with pytest.raises(ValueError, match="ep_size"):
        SFTConfig(cache_dirs=["/tmp/x"], trainer_backend="torch_ddp", ep_size=4).validate()


# ---------------------------------------------------------------------------
# 2. Deterministic Fractional Subsampling (0 < target_weight < 1.0)
# ---------------------------------------------------------------------------


def test_fractional_subsampling_determinism_counts_and_weight_stats_parity(tmp_path: Path) -> None:
    ck = CacheKeySpec("Qwen/Qwen4-35B-A3B", (2, 4), "streaming_v2", "sub1234567890abc")
    root = tmp_path / "cache"
    d_ug = _write_synthetic_bucket(root, "tier_b_uground_v1_g3b_hybrid", ck, 50, visual_token_id=IMAGE_TOKEN_ID)
    d_farm = _write_synthetic_bucket(root, "bucket1_farm", ck, 10, visual_token_id=VIDEO_TOKEN_ID)

    man_path = tmp_path / "sub_manifest.json"
    write_training_manifest(
        man_path,
        [
            TrainingMixEntry(
                "tier_b_uground_v1_g3b_hybrid",
                "research_only",
                str(d_ug),
                0.20,  # 50 * 0.20 = 10 samples (-80% tokens!)
                ck.cache_key_hash(),
                ck.vit_model_id,
                0.50,
            ),
            TrainingMixEntry(
                "bucket1_farm",
                "clean",
                str(d_farm),
                1.0,
                ck.cache_key_hash(),
                ck.vit_model_id,
                8.5,
            ),
        ],
        allow_research_only=True,
        name="fractional_sub_test",
    )

    cfg = SFTConfig(
        stage="sft_v2",
        model_path="/models/Qwen4-35B-A3B",
        training_manifest=str(man_path),
        allow_research_only=True,
        max_seq_len=256,
        think_drop_prob=0.0,
        dataloader_num_workers=0,
        seed=42,
    )
    ds1, _, _, _ = build_sft_dataset_and_dataloader(cfg)
    ds2, _, _, _ = build_sft_dataset_and_dataloader(cfg)
    cfg_seed99 = SFTConfig(**{**cfg.__dict__, "seed": 99})
    ds_diff, _, _, _ = build_sft_dataset_and_dataloader(cfg_seed99)

    # Exact counts: 50 * 0.20 = 10 unique uground samples + 10 farm samples = 20 total!
    assert len(ds1.metas) == 20
    ug_ids_1 = [m.sample_id for m in ds1.metas if m.bucket == "tier_b_uground_v1_g3b_hybrid"]
    ug_ids_2 = [m.sample_id for m in ds2.metas if m.bucket == "tier_b_uground_v1_g3b_hybrid"]
    ug_ids_99 = [m.sample_id for m in ds_diff.metas if m.bucket == "tier_b_uground_v1_g3b_hybrid"]
    assert len(ug_ids_1) == 10
    assert len(set(ug_ids_1)) == 10  # zero duplicates!
    assert ug_ids_1 == sorted(ug_ids_1)  # preserves shard-order locality!
    assert ug_ids_1 == ug_ids_2  # 100% deterministic for same seed!
    assert ug_ids_1 != ug_ids_99  # distinct seed selects distinct subset!
    assert ds1.entry_sampling_stats[0]["original_samples"] == 50
    assert ds1.entry_sampling_stats[0]["selected_samples"] == 10

    # SFTConfig.bucket_target_weights override cleanly adjusts subsampling from YAML
    cfg_ov = SFTConfig(
        stage="sft_v2",
        model_path="/models/Qwen4-35B-A3B",
        training_manifest=str(man_path),
        allow_research_only=True,
        bucket_target_weights={"tier_b_uground_v1_g3b_hybrid": 0.40},
        think_drop_prob=0.0,
    )
    _, _, weights_ov = resolve_cache_dirs_scales_and_weights(cfg_ov)
    assert weights_ov == [0.40, 1.0]

    # Exact compute_post_transform_weight_stats() parity against full __getitem__!
    w_exact = 0.0
    n_exact = 0
    bw_exact: dict[str, float] = {}
    for b_idx in range(len(ds1)):
        item = ds1[b_idx]
        cu = item.cu_seqlens.tolist()
        for s_i, b_lbl in enumerate(item.buckets):
            seg_lw = item.loss_weights[int(cu[s_i]) : int(cu[s_i + 1])]
            pm = seg_lw > 0.0
            ws = float(seg_lw[pm].sum().item())
            w_exact += ws
            n_exact += int(pm.sum().item())
            bw_exact[b_lbl] = bw_exact.get(b_lbl, 0.0) + ws

    w_fast, n_fast, bw_fast, _ = ds1.compute_post_transform_weight_stats()
    assert n_fast == n_exact
    assert w_fast == pytest.approx(w_exact, rel=1e-6)
    for b_lbl, val in bw_exact.items():
        assert bw_fast[b_lbl] == pytest.approx(val, rel=1e-6)


# ---------------------------------------------------------------------------
# 3A. Liger RMSNorm offset=1.0 + group_size Guard & Selective torch.compile
# ---------------------------------------------------------------------------


def test_liger_rmsnorm_offset_gemma_guard_and_selective_compile() -> None:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRMSNorm,
        Qwen4MoeTextRMSNormGated,
    )

    # 1. Exact formula parity: Gemma-style offset=1.0 FP32 compute matches BOTH Qwen4MoeTextRMSNorm(group_size=None)
    #    and Qwen3_5RMSNorm in forward AND backward for bf16 inputs & fp32 promoted weights!
    for norm_cls in (Qwen4MoeTextRMSNorm, Qwen3_5RMSNorm):
        torch.manual_seed(7)
        mod = norm_cls(32, eps=1e-6)
        with torch.no_grad():
            mod.weight.copy_(torch.randn(32) * 0.1)
        x_ref = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
        y_ref = mod(x_ref)
        g_out = torch.randn_like(y_ref)
        y_ref.backward(g_out)

        # Gemma offset=1.0 reference math (exact kernel equation of LigerRMSNormFunction(..., 1.0, "gemma"))
        x_chk = x_ref.detach().clone().requires_grad_(True)
        w_chk = mod.weight.detach().clone().float().requires_grad_(True)
        xf = x_chk.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        y_chk = (xf * rstd * (1.0 + w_chk)).to(x_chk.dtype)
        y_chk.backward(g_out)

        assert float((y_ref.float() - y_chk.float()).abs().max().item()) < 1e-5
        assert float((x_ref.grad.float() - x_chk.grad.float()).abs().max().item()) < 1e-5
        assert float((mod.weight.grad.float() - w_chk.grad.float()).abs().max().item()) < 1e-5

    # 2. Grouped Qwen4MoeTextRMSNorm(group_size=16) MUST differ from ungrouped & MUST be skipped by patch_liger_kernels!
    class _ToyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 16)
            self.q_norm = Qwen4MoeTextRMSNorm(16, eps=1e-6)
            self.hc_norm = Qwen4MoeTextRMSNorm(64, group_size=16, eps=1e-6)
            self.gated_norm = Qwen4MoeTextRMSNormGated(16, eps=1e-6)
            self.q35_norm = Qwen3_5RMSNorm(16, eps=1e-6)

    m = _ToyBackbone()
    keys_before = list(m.state_dict().keys())
    orig_hc_fwd = m.hc_norm.forward
    orig_gated_fwd = m.gated_norm.forward
    rep = patch_liger_kernels(m, patch_swiglu=False, patch_rmsnorm=True)
    assert rep["patched_rmsnorm"] == 2  # q_norm + q35_norm ONLY!
    assert rep["skipped_grouped_rmsnorm"] == 1  # hc_norm strictly preserved!
    assert m.hc_norm.forward == orig_hc_fwd
    assert m.gated_norm.forward == orig_gated_fwd
    assert list(m.state_dict().keys()) == keys_before

    # 3. Selective torch.compile compiles ONLY safe submodules in-place (zero `_orig_mod.` state_dict pollution!)
    class Qwen4MoeTextGatedResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(self.lin(x))

    class Qwen4MoeTextTopKRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class Qwen4MoeTextMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _UnsafeLinearAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _ToyCompileModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 8)
            self.hc = Qwen4MoeTextGatedResidual()
            self.gate = Qwen4MoeTextTopKRouter()
            self.shared_expert = Qwen4MoeTextMLP()
            self.linear_attn = _UnsafeLinearAttn()

    cm = _ToyCompileModel()
    keys_c_before = list(cm.state_dict().keys())
    c_rep = apply_selective_torch_compile(cm, scope="submodules", skip_liger_mlp=True)
    assert c_rep["scope"] == "submodules"
    assert c_rep["compiled_modules"] == 2
    assert c_rep["compiled_types"] == {"Qwen4MoeTextGatedResidual": 1, "Qwen4MoeTextTopKRouter": 1}
    assert list(cm.state_dict().keys()) == keys_c_before
    assert not any("_orig_mod" in k for k in cm.state_dict().keys())


# ---------------------------------------------------------------------------
# 3B. Real 4-Rank PyTorch 2.15 2D FSDP2 (dp_shard=2) x EP (ep=2) Parity Test
# ---------------------------------------------------------------------------


class Qwen4MoeTextExperts(nn.Module):
    """Exact mirror of HF `Qwen4MoeTextExperts` for multi-rank 2D FSDP2 x EP unit testing."""

    def __init__(self, num_experts: int = 8, hidden_dim: int = 16, intermediate_dim: int = 8) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_dim, hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
        self.act_fn = F.silu

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            pos, tok = torch.where(top_k_index.t() == e)
            if tok.numel() == 0:
                continue
            cur = hidden_states[tok]
            g, u = F.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
            h = self.act_fn(g) * u
            y = F.linear(h, self.down_proj[e]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y)
        return out


class _ToyEPBlock(nn.Module):
    def __init__(self, num_experts: int = 8, hidden_dim: int = 16, intermediate_dim: int = 8) -> None:
        super().__init__()
        self.pre_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.experts = Qwen4MoeTextExperts(num_experts, hidden_dim, intermediate_dim)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        h = self.pre_proj(x)
        return h + self.experts(h, topk_idx, topk_w)


class _ToyEPModel(nn.Module):
    def __init__(self, num_experts: int = 8, hidden_dim: int = 16, intermediate_dim: int = 8) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(16, hidden_dim)
        self.embed_tokens.weight.requires_grad_(False)
        self.layers = nn.ModuleList(
            [_ToyEPBlock(num_experts, hidden_dim, intermediate_dim) for _ in range(2)]
        )
        self.head = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        h = x
        for lyr in self.layers:
            h = lyr(h, topk_idx, topk_w)
        return self.head(h)


def _init_toy_ep_weights(model: _ToyEPModel, seed: int = 123) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.2)


def _ep_fsdp2_worker(rank: int, world_size: int, port: int, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        num_experts, hidden_dim, inter_dim, top_k = 8, 16, 8, 2
        # Deterministic inputs per rank (total 4 microbatches, 6 tokens each)
        g_in = torch.Generator().manual_seed(9000 + rank)
        x_r = torch.randn((6, hidden_dim), generator=g_in, dtype=torch.float32)
        logits_r = torch.randn((6, num_experts), generator=g_in, dtype=torch.float32)
        topk_w_r, topk_idx_r = torch.topk(F.softmax(logits_r, dim=-1), k=top_k, dim=-1)
        target_r = torch.randn((6, hidden_dim), generator=g_in, dtype=torch.float32)

        # Build identical initial weights on every rank, then apply 2D FSDP2 (dp_shard=2) x EP (ep=2)!
        model = _ToyEPModel(num_experts, hidden_dim, inter_dim)
        _init_toy_ep_weights(model, seed=123)
        ref_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        cfg = SFTConfig(
            stage="sft_v2",
            cache_dirs=["/tmp/dummy"],
            trainer_backend="torch_fsdp2",
            bf16=False,
            fsdp2_fp32_master_weights=True,
            fsdp2_reshard_after_forward=True,
            ep_size=2,
            think_drop_prob=0.0,
        )
        model = apply_fsdp2_sharding(model, cfg, device=torch.device("cpu"))

        # Forward + Hook-3-style global-scaled loss (loss_r = W * mean_r / W = mean_r -> Wait:
        # Hook 3 multiplies by W so 1/W average across W ranks yields exact global mean!)
        y_r = model(x_r, topk_idx_r, topk_w_r)
        loss_r = F.mse_loss(y_r, target_r)  # avg over rank's tokens; FSDP2 divides summed grad by W
        loss_r.backward()

        # Reconstruct full unclipped gradients across all params BEFORE clipping
        ep_map = build_ep_param_map(model)
        gathered_grads: dict[str, torch.Tensor] = {}
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None, f"Missing grad on {pname}"
            if pname in ep_map:
                g_full = gather_ep_expert_param(p.grad, ep_map[pname][0])
            else:
                g_full = p.grad.detach().full_tensor() if hasattr(p.grad, "full_tensor") else p.grad.detach()
            if rank == 0 and g_full is not None:
                gathered_grads[pname] = g_full.cpu().clone()

        # Mesh-safe global L2 gradient clipping across heterogeneous 1D (dp) + 2D (dp_shard x ep) meshes!
        grad_norm_2d = clip_grad_norm_distributed(
            model.parameters(), max_norm=1.0, device=torch.device("cpu"), is_fsdp2=True
        )

        # Standard HF [E_global, ...] gather & scatter roundtrip verification
        gathered_params: dict[str, torch.Tensor] = {}
        for pname, p in model.named_parameters():
            if pname in ep_map:
                t_full = gather_ep_expert_param(p, ep_map[pname][0])
                if rank == 0 and t_full is not None:
                    gathered_params[pname] = t_full.cpu().clone()
                # Now zero local shard and reload via scatter_ep_expert_param!
                loc = p.to_local() if hasattr(p, "to_local") else p
                with torch.no_grad():
                    loc.zero_()
                scatter_ep_expert_param(
                    p,
                    ep_map[pname][0],
                    ref_state[pname] if rank == 0 else None,
                    device=torch.device("cpu"),
                )
                t_reloaded = gather_ep_expert_param(p, ep_map[pname][0])
                if rank == 0 and t_reloaded is not None:
                    assert torch.allclose(t_reloaded, ref_state[pname], atol=1e-6)

        # Gather rank outputs to rank 0 for comparison against dense single-process reference
        y_list = [torch.empty_like(y_r) for _ in range(world_size)] if rank == 0 else None
        dist.gather(y_r.detach(), gather_list=y_list, dst=0)
        if rank == 0:
            assert y_list is not None
            torch.save(
                {
                    "outputs": [t.cpu() for t in y_list],
                    "grads": gathered_grads,
                    "grad_norm_2d": grad_norm_2d,
                    "gathered_expert_params": gathered_params,
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_fsdp2_2d_expert_parallel_exact_forward_backward_clip_and_hf_roundtrip(tmp_path: Path) -> None:
    world_size = 4
    num_experts, hidden_dim, inter_dim, top_k = 8, 16, 8, 2
    out_path = str(tmp_path / "ep_result.pt")
    port = _find_free_port()

    mp.spawn(_ep_fsdp2_worker, args=(world_size, port, out_path), nprocs=world_size, join=True)
    res = torch.load(out_path, map_location="cpu", weights_only=False)

    # Compute exact single-process dense reference over the exact same 4 microbatches!
    ref = _ToyEPModel(num_experts, hidden_dim, inter_dim)
    _init_toy_ep_weights(ref, seed=123)
    ref_outputs: list[torch.Tensor] = []
    total_loss = torch.zeros(())
    for r in range(world_size):
        g_in = torch.Generator().manual_seed(9000 + r)
        x_r = torch.randn((6, hidden_dim), generator=g_in, dtype=torch.float32)
        logits_r = torch.randn((6, num_experts), generator=g_in, dtype=torch.float32)
        topk_w_r, topk_idx_r = torch.topk(F.softmax(logits_r, dim=-1), k=top_k, dim=-1)
        target_r = torch.randn((6, hidden_dim), generator=g_in, dtype=torch.float32)
        y_ref = ref(x_r, topk_idx_r, topk_w_r)
        ref_outputs.append(y_ref.detach())
        total_loss = total_loss + F.mse_loss(y_ref, target_r) / float(world_size)
    total_loss.backward()

    # 1. Exact forward output parity across all 4 ranks!
    for r in range(world_size):
        diff_y = float((res["outputs"][r] - ref_outputs[r]).abs().max().item())
        assert diff_y < 1e-5, f"Rank {r} forward mismatch: {diff_y}"

    # 2. Exact gradient parity across BOTH expert params (proves 1/W divide factor!) AND dense params!
    for pname, p in ref.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None
        diff_g = float((res["grads"][pname] - p.grad).abs().max().item())
        assert diff_g < 1e-5, f"Grad mismatch on {pname}: max_abs_diff={diff_g}"

    # 3. Exact global L2 grad norm match across heterogeneous 1D + 2D meshes!
    ref_norm = float(
        torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.requires_grad], max_norm=1.0).item()
    )
    assert res["grad_norm_2d"] == pytest.approx(ref_norm, rel=1e-5)

    # 4. Standard HF [E_global, ...] expert gather parity!
    for pname, t_full in res["gathered_expert_params"].items():
        ref_p = dict(ref.named_parameters())[pname]
        assert tuple(t_full.shape) == tuple(ref_p.shape)
        assert torch.allclose(t_full, ref_p.detach(), atol=1e-6)
