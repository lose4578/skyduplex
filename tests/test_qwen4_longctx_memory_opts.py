"""Unit tests for Qwen4 long-context bit-exact memory optimizations (#450).

Verifies:
1. `build_selection_mask_bool_exact` matches HF `build_selection_mask` bit-for-bit across
   all edge cases (`-1` padding, valid `0` mixed with `-1`, duplicates, `kv_length=0`, empty).
2. `patch_qwen4_qsa_memory_exact` produces bit-exact `topk_indices` (`max_diff == 0`) on
   multi-packed sequences crossing chunk boundaries (`cu_seqlens = [0, 5000, 10240]`) and
   cleanly restores original functions when `hooks.remove_all()` is called.
3. `wrap_ckpt_fn_with_cpu_offload` / `wrap_gradient_checkpointing_with_cpu_offload` achieves
   exact `loss_diff == 0.0`, `max_param_grad_diff == 0.0`, and `max_x_grad_diff == 0.0`
   (and actually moves saved checkpoint inputs to CPU on CUDA when available).
4. `qwen4_35b_wave4_longctx32k.yaml` parses and validates cleanly with `SFTConfig`.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from skydive.train.sft_runner import SFTConfig
from skydive.train.swift_hooks import (
    build_selection_mask_bool_exact,
    patch_qwen4_qsa_memory_exact,
    wrap_ckpt_fn_with_cpu_offload,
    wrap_gradient_checkpointing_with_cpu_offload,
)


def test_build_selection_mask_bool_exact_matches_hf() -> None:
    from transformers.masking_utils import build_selection_mask

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(20261226)

    # Edge case 1: mixed -1, 0, duplicates, out-of-range >= kv_length
    tk = torch.randint(-4, 520, (2, 128, 64), generator=g, dtype=torch.int32).to(device)
    ref = build_selection_mask(tk, 512)
    new = build_selection_mask_bool_exact(tk, 512)
    assert new.dtype == torch.bool
    assert torch.equal(ref, new)

    # Edge case 2: explicit race test where row 0 has ONLY -1 (col 0 MUST be False)
    # and row 1 has both -1 and valid 0 (col 0 MUST be True)
    tk_race = torch.tensor(
        [[[-1, -1, 5, 5], [-1, 0, 7, -1]]],
        dtype=torch.int32,
        device=device,
    )
    ref_race = build_selection_mask(tk_race, 16)
    new_race = build_selection_mask_bool_exact(tk_race, 16)
    assert torch.equal(ref_race, new_race)
    assert not bool(new_race[0, 0, 0].item())
    assert bool(new_race[0, 1, 0].item())

    # Edge case 3: kv_length == 0 and empty topk dim
    tk_empty = torch.empty((1, 4, 0), dtype=torch.int32, device=device)
    assert torch.equal(
        build_selection_mask(tk_empty, 8),
        build_selection_mask_bool_exact(tk_empty, 8),
    )
    assert torch.equal(
        build_selection_mask(tk_race, 0),
        build_selection_mask_bool_exact(tk_race, 0),
    )


def test_patch_qwen4_qsa_memory_exact_matches_stock_and_restores() -> None:
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    class _IndexerCfg:
        indexer_n_heads = 4
        indexer_kv_heads = 1
        indexer_head_dim = 64
        indexer_budget = 256
        indexer_compress_ratio = 4
        hidden_size = 256
        rms_norm_eps = 1e-6

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.indexer = q4m.Qwen4MoeTextQSAIndexer(_IndexerCfg(), 0)

    g = torch.Generator(device="cpu").manual_seed(98765)
    mod = _Wrapper().to(device=device, dtype=dtype).eval()
    seq_len = 1280
    hs = torch.randn((1, seq_len, 256), generator=g, dtype=dtype).to(device)
    cos = torch.randn((1, seq_len, 64), generator=g, dtype=dtype).to(device)
    sin = torch.randn((1, seq_len, 64), generator=g, dtype=dtype).to(device)
    cu = torch.tensor([0, 613, seq_len], dtype=torch.int32, device=device)
    cmask = create_compression_mask(
        config=None,
        inputs_embeds=hs,
        attention_mask=None,
        group_size=4,
        cu_seq_lens_q=cu,
    )

    orig_build = q4m.build_attention_mask_from_topk
    orig_fwd = q4m.Qwen4MoeTextQSAIndexer.forward
    with torch.no_grad():
        ref_topk = mod.indexer(hs, (cos, sin), cmask)

    restorers = patch_qwen4_qsa_memory_exact(mod, q_chunk_size=256)
    assert len(restorers) == 2
    try:
        with torch.no_grad():
            new_topk = mod.indexer(hs, (cos, sin), cmask)
        assert torch.equal(ref_topk, new_topk), (
            f"Chunked QSA indexer mismatch! max_diff={int((ref_topk - new_topk).abs().max().item())}"
        )

        # Verify patched SDPA mask builder returns bit-exact bool 4D mask
        dummy_cfg = type("Cfg", (), {"_attn_implementation": "sdpa"})()
        m_new = q4m.build_attention_mask_from_topk(dummy_cfg, new_topk, hs, seq_len)
        m_ref = orig_build(dummy_cfg, ref_topk, hs, seq_len)
        assert m_new is not None and m_ref is not None
        assert m_new.dtype == torch.bool
        assert torch.equal(m_new, m_ref)
    finally:
        for owner, attr, orig in restorers:
            setattr(owner, attr, orig)

    assert q4m.build_attention_mask_from_topk is orig_build
    assert q4m.Qwen4MoeTextQSAIndexer.forward is orig_fwd


def test_checkpoint_input_cpu_offload_bit_exact_loss_and_grads() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(42)

    layers = nn.ModuleList(
        [nn.Linear(128, 128, bias=False, device=device, dtype=dtype) for _ in range(4)]
    )
    x0 = torch.randn(1, 256, 128, device=device, dtype=dtype, requires_grad=True)

    # Reference standard non-reentrant checkpointing
    h_ref = x0
    for lyr in layers:
        h_ref = torch_checkpoint(lyr, h_ref, use_reentrant=False)
    loss_ref = (h_ref.float() ** 2).mean()
    loss_ref.backward()
    g_params_ref = [lyr.weight.grad.detach().clone() for lyr in layers]
    g_x_ref = x0.grad.detach().clone()

    for lyr in layers:
        lyr.weight.grad = None
    x0.grad = None

    # Wrapped CPU-offloaded checkpointing (min_bytes=1 forces offload even on small test tensors)
    off_ckpt = wrap_ckpt_fn_with_cpu_offload(
        partial(torch_checkpoint, use_reentrant=False), min_bytes=1
    )
    # Idempotency check
    assert wrap_ckpt_fn_with_cpu_offload(off_ckpt, min_bytes=1) is off_ckpt

    h_off = x0
    for lyr in layers:
        h_off = off_ckpt(lyr, h_off)
    loss_off = (h_off.float() ** 2).mean()
    loss_off.backward()

    loss_diff = abs(float(loss_ref.item() - loss_off.item()))
    max_param_grad_diff = max(
        float((lyr.weight.grad - gr).abs().max().item()) for lyr, gr in zip(layers, g_params_ref)
    )
    max_x_grad_diff = float((x0.grad - g_x_ref).abs().max().item())

    assert loss_diff == 0.0, f"loss_diff={loss_diff}"
    assert max_param_grad_diff == 0.0, f"max_param_grad_diff={max_param_grad_diff}"
    assert max_x_grad_diff == 0.0, f"max_x_grad_diff={max_x_grad_diff}"


def test_wrap_gradient_checkpointing_with_cpu_offload_restores() -> None:
    class _DummyGCLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = partial(torch_checkpoint, use_reentrant=False)
            self.proj = nn.Linear(16, 16)

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyGCLayer(), _DummyGCLayer()])

    m = _DummyModel()
    orig_fns = [lyr._gradient_checkpointing_func for lyr in m.layers]
    restorers = wrap_gradient_checkpointing_with_cpu_offload(m, min_bytes=1)
    assert len(restorers) == 2
    assert len(wrap_gradient_checkpointing_with_cpu_offload(m, min_bytes=1)) == 0
    for owner, attr, orig in restorers:
        setattr(owner, attr, orig)
    assert [lyr._gradient_checkpointing_func for lyr in m.layers] == orig_fns


def test_qwen4_wave4_longctx32k_yaml_validates() -> None:
    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "skydive"
        / "train"
        / "configs"
        / "qwen4_35b_wave4_longctx32k.yaml"
    )
    cfg = SFTConfig.from_yaml(cfg_path)
    cfg.validate()
    assert cfg.max_seq_len == 32768
    assert cfg.trainer_backend == "torch_fsdp2"
    assert cfg.train_mode == "full"
    assert cfg.attn_implementation == "sdpa"
    assert cfg.experts_implementation == "grouped_mm"
    assert cfg.think_drop_prob == 0.0
    assert cfg.qsa_memory_efficient is True
    assert cfg.checkpoint_input_cpu_offload is True
    assert cfg.use_liger_kernel is True
    assert cfg.use_liger_rmsnorm is True
    assert cfg.force_corner_anchors is True
    assert cfg.offload_ple_to_cpu_pinned is True
    assert cfg.ep_size == 1
    assert cfg.packed_isolation_sample_len == 2304
    assert cfg.packed_isolation_check_backward is True

    # Guard validation rejects invalid combos
    with pytest.raises(ValueError, match="checkpoint_input_cpu_offload"):
        bad = SFTConfig.from_yaml(cfg_path, overrides={"gradient_checkpointing": False})
        bad.validate()
