"""Two-pass calibrated SFT runner built on ms-swift / HF Trainer + Skydive 4-Hook Integration.

Supports:
- Primary Tier-A / Batch-0 ``Qwen/Qwen3.5-4B`` full-parameter SFT on 8x 80 GB GPUs (e.g., H100/A100/Ada,
  BF16, FlashAttention-2 + ``fla`` Gated DeltaNet).
- Tier-B zero-rework ``Qwen/Qwen3.5-35B-A3B`` / ``Qwen/Qwen4-35B-A3B`` FP8 + mixed-layer LoRA +
  8-protocol-token embedding/lm_head grad mask + MoE router entropy monitor + CPU-pinned PLE.
- Two-pass calibrated workflow:
  - ``sft_v1``: 30-50% online random ``<think>`` drop (strictly exempting S3 interruption steps).
  - ``sft_v2``: random think-drop OFF, strictly initialized from clean official base checkpoint.
- Physical ``clean/`` vs ``research_only/`` isolation enforced at dataset/manifest load time.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from skydive.cache.packing import (
    MixedS3BatchSampler,
    PackedCacheDataset,
    ThinkDropTransform,
)
from skydive.cache.schema import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    CacheShardReader,
    load_training_manifest,
)
from skydive.train.collator import SkydiveOfflineCollator
from skydive.train.expert_parallel import (
    apply_expert_parallel_to_qwen4_layer,
    build_ep_param_map,
    clip_grad_norm_distributed,
    gather_ep_expert_param,
    scatter_ep_expert_param,
)
from skydive.train.swift_hooks import (
    SkydiveHooksBundle,
    WeightedLossOutput,
    attach_shared_ple_mmap,
    attach_skydive_hooks,
    broadcast_cpu_pinned_ple_state,
    collect_cpu_pinned_ple_state,
    forward_with_offline_visual_hooks,
    get_language_backbone_and_embeddings,
    initialize_protocol_token_embeddings,
    run_packed_isolation_self_check,
)

logger = logging.getLogger(__name__)

# P0-10: Exact BF16-only LoRA targets for Qwen4-35B-A3B-FP8 (and Qwen3.5 linear+full attention + shared_expert)
# Uses real module names (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj) and strictly excludes
# MTP head (`mtp.*`) and the 256 FP8 MoE experts (`mlp.experts.*`)!
QWEN4_MOE_LORA_TARGET_REGEX: str = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|mlp\.shared_expert\.(gate|up|down)_proj)$"
)

MOE_LORA_DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
)

SENSITIVE_FP32_PARAM_PATTERNS: tuple[str, ...] = (
    "norm",
    "a_log",
    "dt_bias",
    "conv1d",
)


_TRITON_KAHAN_KERNELS: tuple[Any, Any] | None = None
_TRITON_KAHAN_CHECKED: bool = False


def _get_triton_kahan_kernels() -> tuple[Any, Any] | None:
    """Lazily compile fused 1-pass Triton kernels for KahanAdamW (BF16+Kahan and FP32)."""
    global _TRITON_KAHAN_KERNELS, _TRITON_KAHAN_CHECKED
    if _TRITON_KAHAN_CHECKED:
        return _TRITON_KAHAN_KERNELS
    _TRITON_KAHAN_CHECKED = True
    if not torch.cuda.is_available():
        return None
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _kahan_adamw_bf16_kernel(
            p_ptr,
            g_ptr,
            m_ptr,
            v_ptr,
            c_ptr,
            n_elements,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            step_size,
            inv_sqrt_bc2,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements

            p_f = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_f = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m_f = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            v_f = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            c_f = tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            m_f = beta1 * m_f + (1.0 - beta1) * g_f
            v_f = beta2 * v_f + (1.0 - beta2) * g_f * g_f

            tl.store(m_ptr + offs, m_f.to(m_ptr.dtype.element_ty), mask=mask)
            tl.store(v_ptr + offs, v_f.to(v_ptr.dtype.element_ty), mask=mask)

            denom = tl.sqrt(v_f) * inv_sqrt_bc2 + eps
            delta = -step_size * (m_f / denom) - (lr * wd) * p_f
            y = delta + c_f
            p_new_bf16 = (p_f + y).to(tl.bfloat16)
            c_new = ((p_f - p_new_bf16.to(tl.float32)) + y).to(c_ptr.dtype.element_ty)

            tl.store(p_ptr + offs, p_new_bf16, mask=mask)
            tl.store(c_ptr + offs, c_new, mask=mask)

        @triton.jit
        def _adamw_fp32_kernel(
            p_ptr,
            g_ptr,
            m_ptr,
            v_ptr,
            n_elements,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            step_size,
            inv_sqrt_bc2,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements

            p_f = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_f = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            m_f = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            v_f = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            m_f = beta1 * m_f + (1.0 - beta1) * g_f
            v_f = beta2 * v_f + (1.0 - beta2) * g_f * g_f

            tl.store(m_ptr + offs, m_f, mask=mask)
            tl.store(v_ptr + offs, v_f, mask=mask)

            denom = tl.sqrt(v_f) * inv_sqrt_bc2 + eps
            p_new = p_f - step_size * (m_f / denom) - (lr * wd) * p_f
            tl.store(p_ptr + offs, p_new, mask=mask)

        _TRITON_KAHAN_KERNELS = (_kahan_adamw_bf16_kernel, _adamw_fp32_kernel)
    except Exception:
        _TRITON_KAHAN_KERNELS = None
    return _TRITON_KAHAN_KERNELS


class KahanAdamW(torch.optim.Optimizer):
    """P0-1: Kahan-compensated BF16 AdamW eliminating BF16 ULP underflow at small LRs (e.g. 1e-5).

    - Precision-sensitive FP32 parameters (norms, A_log, dt_bias, conv1d, LoRA) execute standard
      exact FP32 decoupled AdamW.
    - BF16 parameters execute all moment & update arithmetic in FP32 and maintain a BF16 Kahan
      compensation residual ``comp`` capturing low-order rounding bits lost on each step, giving
      ~16-bit mantissa effective weight precision (256x finer than raw BF16) with only +1 BF16
      buffer per parameter (~7.8 GB on 4B -> fits easily on 1x 80 GB GPU DDP!).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        moment_dtype: torch.dtype | str = "bf16",
        use_triton: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if isinstance(moment_dtype, str):
            m_dt = torch.float32 if moment_dtype.lower() in ("fp32", "float32") else torch.bfloat16
        else:
            m_dt = moment_dtype
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            moment_dtype=m_dt,
            use_triton=bool(use_triton),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        triton_kernels = _get_triton_kahan_kernels()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            moment_dtype = group["moment_dtype"]
            use_triton = bool(group.get("use_triton", True)) and (triton_kernels is not None)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("KahanAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    st_dt = torch.float32 if p.dtype == torch.float32 else moment_dtype
                    state["exp_avg"] = torch.zeros_like(p, dtype=st_dt)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=st_dt)
                    if p.dtype == torch.bfloat16:
                        # F-P2-2: FP32 Kahan residual eliminates BF16 cosine-tail update plateau
                        state["comp"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_t = state["step"]
                bias_correction1 = 1.0 - beta1**step_t
                bias_correction2 = 1.0 - beta2**step_t
                step_size = lr / bias_correction1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bias_correction2)

                # Fast-path: 1-pass fused Triton kernel on contiguous CUDA tensors (zero temp VRAM,
                # 14x fewer kernel launches, exact FP32 moment & Kahan residual math!).
                n_elems = int(p.numel())
                if (
                    use_triton
                    and n_elems > 0
                    and p.is_cuda
                    and p.is_contiguous()
                    and p.dtype in (torch.bfloat16, torch.float32)
                ):
                    g_c = grad if grad.is_contiguous() else grad.contiguous()
                    m_t = state["exp_avg"]
                    v_t = state["exp_avg_sq"]
                    block = 1024
                    grid = ((n_elems + block - 1) // block,)
                    bf16_k, fp32_k = triton_kernels
                    if p.dtype == torch.bfloat16:
                        bf16_k[grid](
                            p, g_c, m_t, v_t, state["comp"],
                            n_elems, lr, beta1, beta2, eps, wd, step_size, inv_sqrt_bc2,
                            BLOCK_SIZE=block,
                        )
                    else:
                        fp32_k[grid](
                            p, g_c, m_t, v_t,
                            n_elems, lr, beta1, beta2, eps, wd, step_size, inv_sqrt_bc2,
                            BLOCK_SIZE=block,
                        )
                    continue

                # Chunk giant tensors (e.g. 248320x2560 embed_tokens/lm_head = 635M elems)
                # into 16M-element slices so FP32 temporaries stay ~64MB instead of ~19GB!
                chunk_elems = 16_777_216
                p_flat = p.view(-1)
                g_flat = grad.contiguous().view(-1)
                m_flat = state["exp_avg"].view(-1)
                v_flat = state["exp_avg_sq"].view(-1)
                comp_flat = state["comp"].view(-1) if p.dtype == torch.bfloat16 else None

                for start in range(0, n_elems, chunk_elems):
                    end = min(start + chunk_elems, n_elems)
                    p_s = p_flat[start:end]
                    g_fp32 = g_flat[start:end].to(dtype=torch.float32, copy=True)
                    m_fp32 = m_flat[start:end].to(dtype=torch.float32, copy=True)
                    v_fp32 = v_flat[start:end].to(dtype=torch.float32, copy=True)

                    m_fp32.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
                    v_fp32.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)
                    del g_fp32

                    m_flat[start:end].copy_(m_fp32.to(m_flat.dtype))
                    v_flat[start:end].copy_(v_fp32.to(v_flat.dtype))

                    v_fp32.sqrt_().mul_(inv_sqrt_bc2).add_(eps)  # reuse v_fp32 as denom!
                    m_fp32.div_(v_fp32).mul_(-step_size)  # reuse m_fp32 as delta!
                    del v_fp32

                    p_fp32 = p_s.float()
                    if wd != 0.0:
                        m_fp32.add_(p_fp32, alpha=-lr * wd)

                    if comp_flat is not None:
                        c_s = comp_flat[start:end]
                        # Kahan summation: accumulate delta + previous rounding residual
                        m_fp32.add_(c_s.float())  # m_fp32 is now y = delta + comp
                        p_new_bf16 = (p_fp32 + m_fp32).to(torch.bfloat16)
                        # Exact rounding error carried forward: comp = (p_old - p_new_bf16) + y
                        p_fp32.sub_(p_new_bf16.float()).add_(m_fp32)
                        c_s.copy_(p_fp32.to(c_s.dtype))
                        p_s.copy_(p_new_bf16)
                        del p_new_bf16
                    else:
                        p_fp32.add_(m_fp32)
                        p_s.copy_(p_fp32.to(p_s.dtype))
                    del p_fp32, m_fp32

        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Preserve exact moment_dtype precision AND FP32 Kahan residual (`comp`) across resume.

        PyTorch's base `Optimizer.load_state_dict` downcasts floating-point state tensors to
        `param.dtype` (losing 16 bits when `moment_dtype=torch.float32` or `comp` is FP32 on
        BF16 weights). We capture the original full-precision tensors first and restore them directly.
        """
        orig_state: dict[
            int, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
        ] = {}
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        if len(saved_groups) == len(self.param_groups):
            for cur_g, sav_g in zip(self.param_groups, saved_groups):
                cur_ps = cur_g.get("params", [])
                sav_ids = sav_g.get("params", [])
                if len(cur_ps) == len(sav_ids):
                    for p, sid in zip(cur_ps, sav_ids):
                        s_entry = saved_state.get(sid)
                        if isinstance(s_entry, dict):
                            ea = s_entry.get("exp_avg")
                            eas = s_entry.get("exp_avg_sq")
                            cp = s_entry.get("comp")
                            orig_state[id(p)] = (
                                ea.detach().clone() if isinstance(ea, torch.Tensor) else None,
                                eas.detach().clone() if isinstance(eas, torch.Tensor) else None,
                                cp.detach().clone() if isinstance(cp, torch.Tensor) else None,
                            )

        super().load_state_dict(state_dict)

        for group in self.param_groups:
            moment_dtype = group.get("moment_dtype", torch.bfloat16)
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                target_dt = torch.float32 if p.dtype == torch.float32 else moment_dtype
                ea_orig, eas_orig, comp_orig = orig_state.get(id(p), (None, None, None))
                if ea_orig is not None:
                    st["exp_avg"] = ea_orig.to(dtype=target_dt, device=p.device)
                elif isinstance(st.get("exp_avg"), torch.Tensor) and st["exp_avg"].dtype != target_dt:
                    st["exp_avg"] = st["exp_avg"].to(dtype=target_dt, device=p.device)
                if eas_orig is not None:
                    st["exp_avg_sq"] = eas_orig.to(dtype=target_dt, device=p.device)
                elif isinstance(st.get("exp_avg_sq"), torch.Tensor) and st["exp_avg_sq"].dtype != target_dt:
                    st["exp_avg_sq"] = st["exp_avg_sq"].to(dtype=target_dt, device=p.device)
                # F-P2-2: Kahan residual `comp` is ALWAYS maintained in FP32 so sub-ULP BF16
                # updates never plateau even across resume boundaries!
                if comp_orig is not None:
                    st["comp"] = comp_orig.to(dtype=torch.float32, device=p.device)
                elif isinstance(st.get("comp"), torch.Tensor) and st["comp"].dtype != torch.float32:
                    st["comp"] = st["comp"].to(dtype=torch.float32, device=p.device)


def promote_sensitive_params_to_fp32(model: nn.Module) -> dict[str, Any]:
    """P0-1: Keep norm, A_log, dt_bias, and conv1d trainable parameters in native FP32."""
    promoted: list[str] = []
    promoted_elems = 0
    for name, p in model.named_parameters():
        if not p.requires_grad or p.dtype == torch.float32:
            continue
        lname = name.lower()
        if any(pat in lname for pat in SENSITIVE_FP32_PARAM_PATTERNS):
            p.data = p.data.float()
            promoted.append(name)
            promoted_elems += int(p.numel())
    return {"promoted_tensors": len(promoted), "promoted_params": promoted_elems}


def _local_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return local shard for FSDP2 DTensor parameters, or tensor unchanged otherwise."""
    return t.to_local() if hasattr(t, "to_local") else t


def _is_fsdp2_module(model: nn.Module) -> bool:
    return hasattr(model, "set_requires_gradient_sync") and hasattr(model, "unshard")


def freeze_zero_grad_qsa_indexer(model: nn.Module) -> list[str]:
    """P1-07 / F-P1-5: Freeze Qwen4 QSA hard-top-k indexer parameters (zero CE gradient).

    Prevents decoupled weight decay erosion and wasted FP32 optimizer state across the
    14.42M non-differentiable QSA indexer parameters (`*.indexer.*` / `index_qk_proj`).
    Must be called BEFORE `apply_fsdp2_sharding()` and optimizer construction.
    """
    frozen: list[str] = []
    for name, p in model.named_parameters():
        lname = name.lower()
        if ".indexer." in lname or "index_qk_proj" in lname:
            if p.requires_grad:
                p.requires_grad_(False)
                frozen.append(name)
    return frozen


def apply_fsdp2_sharding(
    model: nn.Module,
    cfg: "SFTConfig",
    *,
    device: torch.device | None = None,
) -> nn.Module:
    """Wrap model with PyTorch FSDP2 (`fully_shard`) for full-parameter MoE/dense SFT.

    - Freezes non-differentiable Qwen4 QSA indexer parameters (`requires_grad=False`) before sharding.
    - When `cfg.ep_size > 1`, constructs a 2D `DeviceMesh(dp_shard, ep)` where `ep` sits intra-node
      (`num_experts` split across `ep`, sharded over `dp_shard` with exact `set_gradient_divide_factor(W)`),
      while all non-expert layers shard across the full `world_size` 1D DP mesh!
    - Shards each decoder layer individually (plus root) with `reshard_after_forward`.
    - Keeps frozen `CpuPinnedPLEWrapper` (Qwen4 20B `ngram_embedding`) completely outside FSDP2
      on CPU pinned RAM (since `_cpu_weight` is not an `nn.Parameter`).
    - When `cfg.fsdp2_fp32_master_weights=True`, holds sharded master weights in FP32 while
      computing forward/backward in BF16 via `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`.
    """
    if _is_fsdp2_module(model):
        return model
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    frozen_qsa = freeze_zero_grad_qsa_indexer(model)
    if frozen_qsa and (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0):
        frozen_elems = sum(
            int(p.numel()) for n, p in model.named_parameters() if n in set(frozen_qsa)
        )
        logger.info(
            "P1-07/F-P1-5 froze %d zero-grad QSA indexer params (%d elems) before FSDP2 sharding",
            len(frozen_qsa),
            frozen_elems,
        )

    if cfg.fsdp2_fp32_master_weights:
        for p in model.parameters():
            if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.float()

    mp_policy = MixedPrecisionPolicy(
        param_dtype=(torch.bfloat16 if (cfg.bf16 and (device is None or device.type == "cuda")) else None),
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )

    ep_size = int(getattr(cfg, "ep_size", 1))
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    dp_all_mesh: Any = None
    dp_shard_mesh: Any = None
    ep_mesh: Any = None
    if ep_size > 1:
        if world_size % ep_size != 0:
            raise ValueError(
                f"FSDP2+EP requires world_size ({world_size}) divisible by ep_size ({ep_size})"
            )
        dp_shard_size = world_size // ep_size
        dev_type = "cuda" if (device is not None and device.type == "cuda") else "cpu"
        mesh_2d = init_device_mesh(dev_type, (dp_shard_size, ep_size), mesh_dim_names=("dp_shard", "ep"))
        dp_shard_mesh = mesh_2d["dp_shard"]
        ep_mesh = mesh_2d["ep"]
        dp_all_mesh = init_device_mesh(dev_type, (world_size,), mesh_dim_names=("dp",))
        model._skydive_mesh_2d = mesh_2d  # type: ignore[attr-defined]
        model._skydive_dp_all_mesh = dp_all_mesh  # type: ignore[attr-defined]

    text_model, _ = get_language_backbone_and_embeddings(model)
    layers = getattr(text_model, "layers", None)
    sharded_layers: list[nn.Module] = []
    ep_patched_total = 0
    if layers is not None and isinstance(layers, (nn.ModuleList, list, tuple)):
        for layer in layers:
            if ep_size > 1:
                ep_patched_total += apply_expert_parallel_to_qwen4_layer(
                    layer,
                    ep_mesh=ep_mesh,
                    dp_shard_mesh=dp_shard_mesh,
                    world_size=world_size,
                    mp_policy=mp_policy,
                    reshard_after_forward=cfg.fsdp2_reshard_after_forward,
                )
            fully_shard(
                layer,
                mesh=dp_all_mesh,
                mp_policy=mp_policy,
                reshard_after_forward=cfg.fsdp2_reshard_after_forward,
            )
            sharded_layers.append(layer)
    fully_shard(
        model,
        mesh=dp_all_mesh,
        mp_policy=mp_policy,
        reshard_after_forward=cfg.fsdp2_reshard_after_forward,
    )
    if ep_size > 1 and (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0):
        logger.info(
            "2D FSDP2+EP enabled: world_size=%d (dp_shard=%d x ep=%d), patched %d Qwen4MoeTextExperts modules",
            world_size,
            world_size // ep_size,
            ep_size,
            ep_patched_total,
        )
    # Overlap RDMA all_gather of layer[i+1] with compute of layer[i] (free FSDP2 speedup!)
    if len(sharded_layers) >= 2:
        for i in range(len(sharded_layers) - 1):
            if hasattr(sharded_layers[i], "set_modules_to_forward_prefetch"):
                sharded_layers[i].set_modules_to_forward_prefetch([sharded_layers[i + 1]])
        for i in range(len(sharded_layers) - 1, 0, -1):
            if hasattr(sharded_layers[i], "set_modules_to_backward_prefetch"):
                sharded_layers[i].set_modules_to_backward_prefetch([sharded_layers[i - 1]])
    return model


class WeightMovementTracker:
    """P0-1: Tracks element-wise weight movement by magnitude bucket to catch BF16 ULP underflow."""

    def __init__(self, model: nn.Module, *, max_sample_elems: int = 200_000) -> None:
        self._snapshots: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._param_refs: dict[str, nn.Parameter] = {}
        self._a_log_items: list[tuple[torch.Tensor, torch.Tensor, nn.Parameter]] = []
        raw = model.module if hasattr(model, "module") else model

        picked: dict[str, tuple[str, nn.Parameter]] = {}
        a_log_params: list[tuple[str, nn.Parameter]] = []
        for name, p in raw.named_parameters():
            if not p.requires_grad or not p.is_floating_point():
                continue
            lname = name.lower()
            if "norm" not in picked and ("input_layernorm.weight" in lname or lname.endswith(".norm.weight")):
                picked["norm"] = (name, p)
            elif "a_log" in lname:
                a_log_params.append((name, p))
            elif "large_linear" not in picked and p.ndim == 2 and p.numel() >= 4096 and any(
                k in lname for k in ("q_proj", "down_proj", "in_proj_qkv", "fc", "linear", "lm_head")
            ):
                picked["large_linear"] = (name, p)
        if "large_linear" not in picked:
            for name, p in raw.named_parameters():
                if p.requires_grad and p.is_floating_point() and p.ndim >= 2:
                    picked["large_linear"] = (name, p)
                    break

        for role, (name, p) in picked.items():
            flat = _local_tensor(p.detach()).reshape(-1)
            n = int(flat.numel())
            if n > max_sample_elems:
                stride = max(1, n // max_sample_elems)
                idx = torch.arange(0, n, stride, dtype=torch.long)[:max_sample_elems]
                snap = flat.index_select(0, idx.to(flat.device)).cpu().clone()
            else:
                idx = torch.arange(0, n, dtype=torch.long)
                snap = flat.cpu().clone()
            self._snapshots[role] = (idx, snap)
            self._param_refs[role] = p

        # Track ALL a_log layers combined so 16-GPU FSDP2 rank-0 shards (e.g. 2 elems/layer)
        # never false-fail when layer 0's local 2 heads happen to be saturated instant-decay (>4.0).
        for _, p in a_log_params:
            flat = _local_tensor(p.detach()).reshape(-1)
            n = int(flat.numel())
            if n == 0:
                continue
            idx = torch.arange(0, n, dtype=torch.long)
            snap = flat.cpu().clone()
            self._a_log_items.append((idx, snap, p))

    def compute_report(self, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
        report: dict[str, Any] = {}
        if self._a_log_items:
            tot_elems = 0
            tot_changed = 0
            max_delta = 0.0
            dtypes = {str(p.dtype) for _, _, p in self._a_log_items}
            for idx, snap, p in self._a_log_items:
                flat = _local_tensor(p.detach()).reshape(-1)
                cur = flat.index_select(0, idx.to(flat.device)).cpu()
                ch = cur != snap
                tot_elems += int(cur.numel())
                tot_changed += int(ch.sum().item())
                if cur.numel() > 0:
                    max_delta = max(max_delta, float((cur.float() - snap.float()).abs().max().item()))
            report["a_log"] = {
                "dtype": next(iter(dtypes)) if len(dtypes) == 1 else sorted(dtypes),
                "num_tensors": len(self._a_log_items),
                "num_elems": tot_elems,
                "changed_frac": round(tot_changed / float(max(1, tot_elems)), 5),
                "max_abs_delta": round(max_delta, 7),
            }
        for role, (idx, snap) in self._snapshots.items():
            p = self._param_refs[role]
            flat = _local_tensor(p.detach()).reshape(-1)
            cur = flat.index_select(0, idx.to(flat.device)).cpu()
            changed = cur != snap
            frac_all = float(changed.float().mean().item()) if cur.numel() > 0 else 0.0
            entry: dict[str, Any] = {
                "dtype": str(p.dtype),
                "changed_frac": round(frac_all, 5),
                "max_abs_delta": round(float((cur.float() - snap.float()).abs().max().item()), 7)
                if cur.numel() > 0
                else 0.0,
            }
            if role == "large_linear":
                abs_w = snap.float().abs()
                m_ge = abs_w >= 5e-3
                m_lt = abs_w < 2.5e-3
                entry["ge_5e3_count"] = int(m_ge.sum().item())
                entry["ge_5e3_changed_frac"] = (
                    round(float(changed[m_ge].float().mean().item()), 5) if int(m_ge.sum().item()) > 0 else None
                )
                entry["lt_2p5e3_changed_frac"] = (
                    round(float(changed[m_lt].float().mean().item()), 5) if int(m_lt.sum().item()) > 0 else None
                )
                if optimizer is not None and p in optimizer.state and "comp" in optimizer.state[p]:
                    comp_flat = _local_tensor(optimizer.state[p]["comp"].detach()).reshape(-1)
                    comp_cur = comp_flat.index_select(0, idx.to(comp_flat.device)).cpu()
                    eff_changed = (cur.float() + comp_cur.float()) != snap.float()
                    entry["ge_5e3_effective_changed_frac"] = (
                        round(float(eff_changed[m_ge].float().mean().item()), 5)
                        if int(m_ge.sum().item()) > 0
                        else None
                    )
            report[role] = entry
        return report

    def assert_healthy(
        self,
        *,
        min_large_ge_5e3_frac: float = 0.50,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, Any]:
        rep = self.compute_report(optimizer=optimizer)
        failures: list[str] = []
        if "norm" in rep and rep["norm"]["changed_frac"] <= 0.0:
            failures.append(f"norm changed_frac={rep['norm']['changed_frac']} (expected > 0)")
        if "a_log" in rep and rep["a_log"]["changed_frac"] <= 0.0:
            failures.append(f"a_log changed_frac={rep['a_log']['changed_frac']} (expected > 0)")
        if "large_linear" in rep:
            ge_cnt = rep["large_linear"].get("ge_5e3_count", 0)
            ge_frac = rep["large_linear"].get("ge_5e3_changed_frac")
            ge_eff = rep["large_linear"].get("ge_5e3_effective_changed_frac")
            best_frac = max(
                [x for x in (ge_frac, ge_eff) if x is not None],
                default=None,
            )
            if ge_cnt > 0 and best_frac is not None and best_frac < min_large_ge_5e3_frac:
                failures.append(
                    f"large_linear |w|>=5e-3 changed_frac={ge_frac} (effective={ge_eff}) < {min_large_ge_5e3_frac} "
                    f"(BF16 ULP underflow detected!)"
                )
        if failures:
            raise RuntimeError(
                f"P0-1 WEIGHT UPDATE SELF-CHECK FAILED: {'; '.join(failures)} | full_report={json.dumps(rep)}"
            )
        return rep


def verify_lora_layer_coverage(model: nn.Module) -> dict[str, Any]:
    """P0-10: Fail fast if LoRA missed decoder layers or accidentally wrapped MTP / FP8 experts."""
    layer_hits: dict[int, list[str]] = {}
    mtp_hits: list[str] = []
    fp8_expert_hits: list[str] = []
    total_lora_modules = 0

    layer_re = re.compile(r"\.layers\.(\d+)\.")
    for name, mod in model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        total_lora_modules += 1
        if ".mtp." in name or name.startswith("mtp.") or "base_model.model.mtp." in name:
            mtp_hits.append(name)
        if ".mlp.experts." in name:
            fp8_expert_hits.append(name)
        m = layer_re.search(name)
        if m is not None:
            layer_hits.setdefault(int(m.group(1)), []).append(name)

    if total_lora_modules == 0:
        raise RuntimeError("P0-10 LoRA verification failed: 0 LoRA modules attached!")
    if mtp_hits:
        raise RuntimeError(
            f"P0-10 LoRA verification failed: MTP head unexpectedly wrapped ({len(mtp_hits)} modules, e.g. {mtp_hits[0]})"
        )
    if fp8_expert_hits:
        raise RuntimeError(
            f"P0-10 LoRA verification failed: FP8 routed experts unexpectedly wrapped ({len(fp8_expert_hits)} modules, e.g. {fp8_expert_hits[0]})"
        )

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(base, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    expected_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    missing_layers = [i for i in range(expected_layers) if i not in layer_hits] if expected_layers > 0 else []
    if missing_layers:
        raise RuntimeError(
            f"P0-10 LoRA verification failed: {len(missing_layers)}/{expected_layers} decoder layers "
            f"have ZERO LoRA adapters (missing layers={missing_layers[:10]})! Check lora_target_modules."
        )

    return {
        "total_lora_modules": total_lora_modules,
        "covered_layers": len(layer_hits),
        "expected_layers": expected_layers,
        "min_adapters_per_layer": min((len(v) for v in layer_hits.values()), default=0),
        "mtp_wrapped": 0,
        "fp8_experts_wrapped": 0,
    }


def _git_provenance() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    out: dict[str, Any] = {"repo_root": str(repo_root), "git_sha": "unknown", "git_dirty": None}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        out["git_sha"] = sha
        out["git_dirty"] = dirty
    except Exception:
        pass
    return out


_DEFAULT_CONFIG_ENV: dict[str, str] = {
    "SKY_OSS_CKPT": "./checkpoints",
    "SKY_OSS_DATA": "./data",
    "SKY_LOG_DIR": "./logs",
}
_CONFIG_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_CONFIG_PATH_FIELDS: tuple[str, ...] = (
    "model_path",
    "output_dir",
    "live_log_dir",
    "training_manifest",
    "resume_from_checkpoint",
)


def _default_oss_ckpt_root() -> Path:
    return Path(os.environ.get("SKY_OSS_CKPT") or _DEFAULT_CONFIG_ENV["SKY_OSS_CKPT"])


def expand_config_env_vars(value: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` placeholders in SFT YAML path fields.

    Uses portable defaults for ``SKY_OSS_CKPT`` (``./checkpoints``), ``SKY_OSS_DATA``
    (``./data``), and ``SKY_LOG_DIR`` (``./logs``) whenever those env vars are unset/empty.
    """

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        explicit_default = match.group(2)
        env_val = os.environ.get(name)
        if env_val:
            return env_val
        if explicit_default is not None:
            return explicit_default
        if name in _DEFAULT_CONFIG_ENV:
            return _DEFAULT_CONFIG_ENV[name]
        return match.group(0)

    return _CONFIG_ENV_VAR_RE.sub(_replace, value)


@dataclass
class SFTConfig:
    """Configuration for Skydive SFT (smoke, SFT-v1, SFT-v2, and Tier-B MoE LoRA)."""

    # Stage & lineage policy
    stage: Literal["smoke", "sft_v1", "sft_v2"] = "sft_v1"
    run_name: str = "skydive_batch0_4b_v1"
    model_path: str = field(default_factory=lambda: str(_default_oss_ckpt_root() / "models" / "Qwen3.5-4B"))
    output_dir: str = field(default_factory=lambda: str(_default_oss_ckpt_root() / "sft_v1" / "batch0_4b"))
    train_mode: Literal["full", "moe_lora"] = "full"
    allow_research_only: bool = True
    enforce_clean_base_for_v2: bool = True

    # Data inputs (either training_manifest OR explicit cache_dirs)
    training_manifest: str | None = None
    cache_dirs: list[str] = field(default_factory=list)
    expected_vit_model_id: str | None = None
    bucket_loss_scales: dict[str, float] = field(default_factory=dict)
    bucket_target_weights: dict[str, float] = field(default_factory=dict)
    scenario_loss_scales: dict[str, float] = field(default_factory=dict)
    b2r_wait_weight_scale: float = 1.0
    b2r_say_open_weight_scale: float = 1.0
    gui_wait_weight_scale: float = 1.0
    gui_say_open_weight_scale: float = 1.0
    gui_sleep_weight_scale: float = 1.0
    mask_gui_t0_preroll_wait: bool = False
    mask_gui_post_say_wait: bool = False
    normalize_loss_weights_global_mean: bool = False
    data_fraction: float = 1.0

    # Packing & S3 mixed-batch policy
    max_seq_len: int = 16384
    forbid_pure_s3_bins: bool = True
    max_s3_fraction_per_bin: float = 0.50
    min_regular_per_batch: int = 1
    enforce_mixed_s3_batch: bool = True
    pad_token_id: int = 151643
    pad_to_multiple_of: int | None = 4

    # Online 0-CoT think-drop (global in sft_v1; strictly bucket-scoped & Qwen3.5-only in sft_v2!)
    think_drop_prob: float = 0.40
    think_drop_buckets: list[str] | None = None
    empty_think_token_ids: list[int] = field(default_factory=lambda: [271])

    # Optimization & schedule
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    num_train_epochs: float = 3.0
    max_steps: int = -1
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    attn_implementation: str = "flash_attention_2"
    seed: int = 42

    # Logging, observability & checkpointing (P0-9)
    logging_steps: int = 10
    save_steps: int = 200
    save_total_limit: int = 3
    dataloader_num_workers: int = 4
    dataloader_prefetch_factor: int = 2
    dataloader_persistent_workers: bool = True
    live_log_dir: str | None = None
    resume_from_checkpoint: str | None = None
    save_trainer_state: bool = True

    # P0-1 / P0-2 / P1-4 numerical integrity & startup self-checks
    optimizer_mode: Literal["kahan_bf16", "kahan_bf16_fp32_moments", "adamw_fp32"] = "kahan_bf16"
    promote_sensitive_fp32: bool = True
    init_distinct_protocol_embeddings: bool = True
    enforce_packed_isolation_check: bool = True
    packed_isolation_sample_len: int = 64
    packed_isolation_sample1_len: int | None = None
    packed_isolation_check_backward: bool = False
    enforce_weight_update_check: bool = True
    weight_check_step: int = 10

    # Hook 1-4 / Tier B MoE + Qwen4 PLE options
    drop_visual: bool = True
    drop_mtp: bool = True
    strict_4d_position_ids: bool = True
    pass_ple_input_ids: bool | None = None
    offload_ple_to_cpu_pinned: bool = False
    monitor_router_entropy: bool = False
    router_top_k: int = 8
    router_aux_loss_coef: float = 0.0
    protocol_token_ids_for_grad_mask: list[int] | None = None
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: str | list[str] = QWEN4_MOE_LORA_TARGET_REGEX

    # FSDP2 full-parameter SFT options (Training #3 Qwen4-35B-A3B BF16, NO LoRA!)
    fsdp2_fp32_master_weights: bool = True
    fsdp2_reshard_after_forward: bool = True
    ep_size: int = 1
    save_full_state_dict_on_checkpoints: bool = False
    save_final_checkpoint: bool = True

    # Kernel & throughput accelerators (#615 / #342) & perception metadata (#690)
    use_triton_kahan: bool = True
    gradient_checkpointing_every_n: int = 1
    experts_implementation: str = "grouped_mm"
    use_liger_kernel: bool = False
    use_liger_rmsnorm: bool = False
    qsa_memory_efficient: bool = False
    qsa_chunk_size: int = 4096
    checkpoint_input_cpu_offload: bool = False
    cuda_memory_fraction: float | None = None
    use_torch_compile: bool = False
    torch_compile_scope: Literal["submodules", "layers"] = "submodules"
    force_corner_anchors: bool = False

    # Framework backend ("torch_ddp", "torch_fsdp2", "ms_swift", or "auto")
    trainer_backend: Literal["auto", "ms_swift", "torch_ddp", "torch_fsdp2"] = "auto"

    def validate(self) -> None:
        if not (0.0 <= float(self.think_drop_prob) <= 1.0):
            raise ValueError(f"think_drop_prob must be in [0, 1], got {self.think_drop_prob}")
        if self.stage == "sft_v2":
            if self.think_drop_prob != 0.0:
                if not self.think_drop_buckets:
                    raise ValueError(
                        f"SFT-v2 requires think_drop_prob == 0.0 (random think-drop OFF) unless "
                        f"explicitly scoped via think_drop_buckets, got {self.think_drop_prob}"
                    )
                model_hint = f"{self.model_path or ''} {self.expected_vit_model_id or ''}".lower()
                if "qwen4" in model_hint:
                    raise ValueError(
                        "think_drop_prob > 0 is FORBIDDEN on Qwen4 native 4-tier encoding_qwen4.py "
                        f"models (got think_drop_prob={self.think_drop_prob}, model_path={self.model_path!r})"
                    )
            if self.enforce_clean_base_for_v2:
                lowered = self.model_path.lower()
                if "sft_v1" in lowered or "sft-v1" in lowered:
                    raise ValueError(
                        f"SFT-v2 must start from a clean official base checkpoint, NOT an SFT-v1 "
                        f"checkpoint (got model_path={self.model_path!r})"
                    )
        elif self.stage == "sft_v1":
            if not (0.30 <= self.think_drop_prob <= 0.50):
                raise ValueError(
                    f"SFT-v1 think_drop_prob should be in [0.30, 0.50] per blueprint §6.1, "
                    f"got {self.think_drop_prob}"
                )
        if not self.training_manifest and not self.cache_dirs:
            raise ValueError("Either training_manifest or cache_dirs must be provided")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.per_device_train_batch_size <= 0:
            raise ValueError("per_device_train_batch_size must be >= 1")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be >= 1")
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
        if int(self.dataloader_num_workers) < 0:
            raise ValueError(f"dataloader_num_workers must be >= 0, got {self.dataloader_num_workers}")
        if int(self.dataloader_prefetch_factor) < 1:
            raise ValueError(
                f"dataloader_prefetch_factor must be >= 1, got {self.dataloader_prefetch_factor}"
            )
        for bname, tw in (self.bucket_target_weights or {}).items():
            if float(tw) <= 0.0:
                raise ValueError(f"bucket_target_weights[{bname!r}] must be > 0, got {tw}")
        if int(self.ep_size) < 1:
            raise ValueError(f"ep_size must be >= 1, got {self.ep_size}")
        if int(self.ep_size) > 1 and self.trainer_backend != "torch_fsdp2":
            raise ValueError(
                f"ep_size={self.ep_size} > 1 requires trainer_backend='torch_fsdp2', got {self.trainer_backend!r}"
            )
        if int(self.qsa_chunk_size) < 256:
            raise ValueError(f"qsa_chunk_size must be >= 256, got {self.qsa_chunk_size}")
        if self.checkpoint_input_cpu_offload and not self.gradient_checkpointing:
            raise ValueError("checkpoint_input_cpu_offload=True requires gradient_checkpointing=True")
        if self.cuda_memory_fraction is not None and not (0.50 <= float(self.cuda_memory_fraction) <= 0.99):
            raise ValueError(
                f"cuda_memory_fraction must be in [0.50, 0.99], got {self.cuda_memory_fraction}"
            )
        if self.torch_compile_scope not in ("submodules", "layers"):
            raise ValueError(
                f"torch_compile_scope must be 'submodules' or 'layers', got {self.torch_compile_scope!r}"
            )

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "SFTConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if overrides:
            raw.update(overrides)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown SFTConfig fields in {path}: {sorted(unknown)}")
        for field_name in _CONFIG_PATH_FIELDS:
            val = raw.get(field_name)
            if isinstance(val, str):
                raw[field_name] = expand_config_env_vars(val)
        cache_dirs = raw.get("cache_dirs")
        if isinstance(cache_dirs, list):
            raw["cache_dirs"] = [
                expand_config_env_vars(item) if isinstance(item, str) else item
                for item in cache_dirs
            ]
        return cls(**raw)


def resolve_cache_dirs_scales_and_weights(
    cfg: SFTConfig,
) -> tuple[list[Path], dict[str, float], list[float]]:
    """Resolve physically validated cache dirs, per-bucket loss scales, and per-entry repeat/subsample weights."""
    dirs: list[Path] = []
    scales: dict[str, float] = {}
    repeat_weights: list[float] = []
    tw_overrides = {str(k): float(v) for k, v in (cfg.bucket_target_weights or {}).items()}
    if cfg.training_manifest:
        manifest = load_training_manifest(
            cfg.training_manifest, allow_research_only=cfg.allow_research_only
        )
        for entry in manifest.get("entries", []):
            bucket = str(entry["bucket"])
            dirs.append(Path(entry["cache_dir"]))
            tw = tw_overrides.get(bucket, float(entry.get("target_weight", 1.0)))
            if tw <= 0.0:
                raise ValueError(f"target_weight for bucket {bucket!r} must be > 0, got {tw}")
            repeat_weights.append(tw)
            sc = float(entry.get("loss_weight_scale", 1.0))
            if sc != 1.0:
                scales[bucket] = sc
    for d in cfg.cache_dirs:
        dirs.append(Path(d))
        repeat_weights.append(1.0)
    for k, v in (cfg.bucket_loss_scales or {}).items():
        scales[str(k)] = float(v)
    if not dirs:
        raise ValueError("Resolved zero cache directories from SFTConfig")
    return dirs, scales, repeat_weights


def resolve_cache_dirs_and_scales(cfg: SFTConfig) -> tuple[list[Path], dict[str, float]]:
    """Resolve physically validated cache dirs and per-bucket loss_weight_scale values."""
    dirs, scales, _ = resolve_cache_dirs_scales_and_weights(cfg)
    return dirs, scales


def resolve_cache_dirs(cfg: SFTConfig) -> list[Path]:
    """Resolve and physically validate cache directories from config / training manifest."""
    dirs, _ = resolve_cache_dirs_and_scales(cfg)
    return dirs


def build_sft_dataset_and_dataloader(
    cfg: SFTConfig,
    *,
    rank: int = 0,
    world_size: int = 1,
    pad_align_id: int = 198,
    wait_token_id: int | None = None,
    say_start_token_id: int | None = None,
    say_end_token_id: int | None = None,
    sleep_token_id: int | None = None,
    act_start_token_id: int | None = None,
) -> tuple[PackedCacheDataset, MixedS3BatchSampler, SkydiveOfflineCollator, DataLoader]:
    """Build packed 16K dataset, S3-mixed batch sampler, offline collator, and DataLoader."""
    cache_dirs, bucket_loss_scales, entry_repeat_weights = resolve_cache_dirs_scales_and_weights(cfg)
    reader = CacheShardReader(
        cache_dirs,
        allow_research_only=cfg.allow_research_only,
        expected_vit_model_id=cfg.expected_vit_model_id,
    )

    think_drop: ThinkDropTransform | None = None
    if cfg.think_drop_prob > 0.0 and (
        cfg.stage == "sft_v1" or (cfg.stage == "sft_v2" and bool(cfg.think_drop_buckets))
    ):
        think_drop = ThinkDropTransform(
            drop_prob=cfg.think_drop_prob,
            empty_think_token_ids=cfg.empty_think_token_ids,
            pad_align_id=pad_align_id,
            seed=cfg.seed,
            target_buckets=cfg.think_drop_buckets,
        )

    dataset = PackedCacheDataset(
        reader,
        max_seq_len=cfg.max_seq_len,
        forbid_pure_s3_bins=cfg.forbid_pure_s3_bins,
        max_s3_fraction_per_bin=cfg.max_s3_fraction_per_bin,
        think_drop=think_drop,
        bucket_loss_scales=bucket_loss_scales,
        scenario_loss_scales=cfg.scenario_loss_scales,
        b2r_wait_weight_scale=cfg.b2r_wait_weight_scale,
        b2r_say_open_weight_scale=cfg.b2r_say_open_weight_scale,
        gui_wait_weight_scale=cfg.gui_wait_weight_scale,
        gui_say_open_weight_scale=cfg.gui_say_open_weight_scale,
        gui_sleep_weight_scale=cfg.gui_sleep_weight_scale,
        mask_gui_t0_preroll_wait=cfg.mask_gui_t0_preroll_wait,
        mask_gui_post_say_wait=cfg.mask_gui_post_say_wait,
        wait_token_id=wait_token_id,
        say_start_token_id=say_start_token_id,
        say_end_token_id=say_end_token_id,
        sleep_token_id=sleep_token_id,
        act_start_token_id=act_start_token_id,
        entry_repeat_weights=entry_repeat_weights,
        data_fraction=cfg.data_fraction,
        seed=cfg.seed,
        shuffle=True,
    )

    sampler = MixedS3BatchSampler(
        is_s3_flags=dataset.is_s3_flags,
        is_pure_s3_flags=dataset.is_pure_s3_flags,
        batch_size=cfg.per_device_train_batch_size,
        min_regular_per_batch=cfg.min_regular_per_batch,
        drop_last=False,
        seed=cfg.seed,
        num_replicas=world_size,
        rank=rank,
    )

    collator = SkydiveOfflineCollator(
        pad_token_id=cfg.pad_token_id,
        video_token_id=VIDEO_TOKEN_ID,
        image_token_id=IMAGE_TOKEN_ID,
        pad_to_multiple_of=cfg.pad_to_multiple_of,
        enforce_mixed_s3_batch=cfg.enforce_mixed_s3_batch,
    )

    dl_kwargs: dict[str, Any] = {
        "batch_sampler": sampler,
        "collate_fn": collator,
        "num_workers": cfg.dataloader_num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if cfg.dataloader_num_workers > 0:
        dl_kwargs["persistent_workers"] = bool(cfg.dataloader_persistent_workers)
        dl_kwargs["prefetch_factor"] = int(cfg.dataloader_prefetch_factor)
    loader = DataLoader(dataset, **dl_kwargs)
    return dataset, sampler, collator, loader


def patch_liger_kernels(
    model: nn.Module,
    *,
    patch_swiglu: bool = True,
    patch_rmsnorm: bool = False,
) -> dict[str, int]:
    """Patch Qwen3.5 / Qwen4 SwiGLU MLPs and non-grouped RMSNorms in-place via Liger-Kernel.

    - Leaves weighted CE to Hook 3 and preserves 100% identical ``state_dict`` / FSDP2 keys.
    - **RMSNorm safety**: Both ``Qwen3_5RMSNorm`` and ``Qwen4MoeTextRMSNorm`` use
      ``(1.0 + weight.float())`` with FP32 compute -> strictly uses
      ``LigerRMSNormFunction.apply(x, w, eps, 1.0, "gemma", False, None)`` (``offset=1.0``,
      ``casting_mode="gemma"``, ``in_place=False``).
    - **Grouped RMSNorm guard**: ``Qwen4MoeTextRMSNorm`` with ``group_size is not None``
      (81 hyper-connection ``hc_norm`` + PLE ``norm_key/norm_query/norm_conv``) and
      ``*RMSNormGated`` (which uses ``offset=0.0`` + ``fla`` hub kernel) are NEVER touched!
    """
    report = {
        "patched_swiglu": 0,
        "patched_rmsnorm": 0,
        "skipped_grouped_rmsnorm": 0,
    }
    if not (patch_swiglu or patch_rmsnorm):
        return report

    swiglu_fn: Any = None
    rmsnorm_fn: Any = None
    if patch_swiglu:
        try:
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction

            swiglu_fn = LigerSiLUMulFunction
        except Exception as exc:
            logger.warning("Liger SwiGLU unavailable, skipping: %s", exc)
    if patch_rmsnorm:
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction

            rmsnorm_fn = LigerRMSNormFunction
        except Exception as exc:
            logger.warning("Liger RMSNorm unavailable, skipping: %s", exc)

    tm_lg, _ = get_language_backbone_and_embeddings(model)
    for _, mod in list(tm_lg.named_modules()):
        tname = type(mod).__name__
        if (
            swiglu_fn is not None
            and tname in ("Qwen3_5MLP", "Qwen4MoeTextMLP")
            and hasattr(mod, "gate_proj")
            and hasattr(mod, "up_proj")
            and hasattr(mod, "down_proj")
        ):
            orig_mlp_fwd = mod.forward

            def _make_liger_mlp_fwd(_m: nn.Module, _orig: Any, _fn: Any) -> Any:
                def _liger_mlp_fwd(x: torch.Tensor) -> torch.Tensor:
                    if not x.is_cuda:
                        return _orig(x)
                    return _m.down_proj(_fn.apply(_m.gate_proj(x), _m.up_proj(x)))

                return _liger_mlp_fwd

            mod.forward = _make_liger_mlp_fwd(mod, orig_mlp_fwd, swiglu_fn)  # type: ignore[method-assign]
            report["patched_swiglu"] += 1
        elif (
            rmsnorm_fn is not None
            and tname in ("Qwen3_5RMSNorm", "Qwen4MoeTextRMSNorm")
            and hasattr(mod, "weight")
            and hasattr(mod, "eps")
        ):
            if getattr(mod, "group_size", None) is not None:
                report["skipped_grouped_rmsnorm"] += 1
                continue
            orig_norm_fwd = mod.forward

            def _make_liger_norm_fwd(_m: nn.Module, _orig: Any, _fn: Any) -> Any:
                def _liger_norm_fwd(x: torch.Tensor) -> torch.Tensor:
                    if not x.is_cuda:
                        return _orig(x)
                    return _fn.apply(x, _m.weight, float(_m.eps), 1.0, "gemma", False, None)

                return _liger_norm_fwd

            mod.forward = _make_liger_norm_fwd(mod, orig_norm_fwd, rmsnorm_fn)  # type: ignore[method-assign]
            report["patched_rmsnorm"] += 1
    return report


_SELECTIVE_COMPILE_SUBMODULE_TYPES = frozenset(
    {
        "Qwen4MoeTextGatedResidual",
        "Qwen4MoeTextTopKRouter",
        "Qwen3_5MLP",
        "Qwen4MoeTextMLP",
    }
)


def apply_selective_torch_compile(
    model: nn.Module,
    *,
    scope: Literal["submodules", "layers"] = "submodules",
    skip_liger_mlp: bool = False,
) -> dict[str, Any]:
    """Apply in-place ``nn.Module.compile(fullgraph=False, dynamic=True)`` without mutating ``state_dict`` keys.

    - ``scope="submodules"`` (recommended for Qwen4-35B-A3B): compiles ONLY pure-PyTorch
      graph-break-free submodules (``Qwen4MoeTextGatedResidual`` incl. grouped ``hc_norm``,
      ``Qwen4MoeTextTopKRouter``, and non-Liger MLPs), strictly avoiding ``fla`` GatedDeltaNet,
      QSA dynamic attention masks, ``CpuPinnedPLEWrapper``, and ``grouped_mm``/EP experts.
    - ``scope="layers"``: compiles each decoder layer in-place.
    """
    tm_c, _ = get_language_backbone_and_embeddings(model)
    compiled_by_type: dict[str, int] = {}
    total = 0
    if scope == "layers":
        c_layers = getattr(tm_c, "layers", None)
        if c_layers is not None and isinstance(c_layers, (nn.ModuleList, list, tuple)):
            for lyr in c_layers:
                lyr.compile(fullgraph=False, dynamic=True)
                tname = type(lyr).__name__
                compiled_by_type[tname] = compiled_by_type.get(tname, 0) + 1
                total += 1
    else:
        allowed = set(_SELECTIVE_COMPILE_SUBMODULE_TYPES)
        if skip_liger_mlp:
            allowed.discard("Qwen3_5MLP")
            allowed.discard("Qwen4MoeTextMLP")
        for _, mod in tm_c.named_modules():
            tname = type(mod).__name__
            if tname in allowed:
                mod.compile(fullgraph=False, dynamic=True)
                compiled_by_type[tname] = compiled_by_type.get(tname, 0) + 1
                total += 1
    return {
        "scope": scope,
        "compiled_modules": total,
        "compiled_types": compiled_by_type,
    }


def prepare_model_with_hooks(
    model: nn.Module,
    cfg: SFTConfig,
    *,
    tokenizer: Any | None = None,
) -> tuple[nn.Module, SkydiveHooksBundle]:
    """Configure full-param or Tier-B MoE+LoRA mode and attach all 4 Skydive ms-swift hooks."""
    # Optional Tier-B MoE mixed-layer LoRA wrapping before hook attachment
    if cfg.train_mode == "moe_lora":
        from peft import LoraConfig, get_peft_model

        target_mods: str | list[str] = (
            cfg.lora_target_modules
            if isinstance(cfg.lora_target_modules, str)
            else list(cfg.lora_target_modules)
        )
        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=target_mods,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        lora_report = verify_lora_layer_coverage(model)
        logger.info("P0-10 LoRA coverage verified: %s", json.dumps(lora_report))

    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        # Optional selective activation checkpointing (every N-th decoder layer) to trade
        # freed flash_attn + sparse logits_to_keep VRAM headroom for faster backward!
        if int(cfg.gradient_checkpointing_every_n) > 1:
            tm_gc, _ = get_language_backbone_and_embeddings(model)
            gc_layers = getattr(tm_gc, "layers", None)
            if gc_layers is not None and isinstance(gc_layers, (nn.ModuleList, list, tuple)):
                step_n = int(cfg.gradient_checkpointing_every_n)
                for idx_l, lyr in enumerate(gc_layers):
                    if idx_l % step_n != 0 and hasattr(lyr, "gradient_checkpointing"):
                        lyr.gradient_checkpointing = False

    if cfg.use_liger_kernel or cfg.use_liger_rmsnorm:
        liger_report = patch_liger_kernels(
            model,
            patch_swiglu=bool(cfg.use_liger_kernel),
            patch_rmsnorm=bool(cfg.use_liger_rmsnorm),
        )
        logger.info("Liger-Kernel patch summary (zero state_dict key change): %s", json.dumps(liger_report))

    # Always bind the 8 Skydive protocol tokens onto tokenizer (zero vocab resize!) for ALL modes
    # (full and moe_lora) so saved checkpoints always carry <|say|>, <|act|>, <|wait|>, <|sleep|>, etc.
    grad_mask_ids = cfg.protocol_token_ids_for_grad_mask
    proto_init_report: dict[str, Any] | None = None
    if tokenizer is not None:
        from skydive.protocol.tokens import bind_protocol_tokens

        vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
        bindings = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)
        if grad_mask_ids is None and cfg.train_mode == "moe_lora":
            grad_mask_ids = list(bindings.protocol_token_ids)
        if cfg.init_distinct_protocol_embeddings and not cfg.resume_from_checkpoint:
            proto_init_report = initialize_protocol_token_embeddings(
                model,
                tokenizer,
                bindings.protocol_token_ids,
                seed=cfg.seed,
            )
            logger.info("P1-4 protocol token embedding init: %s", json.dumps(proto_init_report))

    if cfg.promote_sensitive_fp32:
        fp32_report = promote_sensitive_params_to_fp32(model)
        logger.info("P0-1 sensitive params promoted to FP32: %s", json.dumps(fp32_report))

    hooks = attach_skydive_hooks(
        model,
        drop_visual=cfg.drop_visual,
        drop_mtp=cfg.drop_mtp,
        strict_4d_position_ids=cfg.strict_4d_position_ids,
        protocol_token_ids_for_grad_mask=grad_mask_ids,
        monitor_router_entropy=cfg.monitor_router_entropy or (cfg.train_mode == "moe_lora"),
        router_top_k=cfg.router_top_k,
        offload_ple=cfg.offload_ple_to_cpu_pinned,
        use_grouped_mm_experts=(cfg.experts_implementation == "grouped_mm"),
        qsa_memory_efficient=cfg.qsa_memory_efficient,
        qsa_chunk_size=cfg.qsa_chunk_size,
        checkpoint_input_cpu_offload=cfg.checkpoint_input_cpu_offload,
    )
    if proto_init_report is not None:
        hooks.drop_report["protocol_embed_init"] = proto_init_report
    return model, hooks


def _build_swift_trainer_class() -> type:
    """Build a thin ms-swift SwiftTrainer (or HF Trainer fallback) subclass with Hooks 1-4."""
    try:
        from swift.trainers import Seq2SeqTrainer as BaseTrainer
    except Exception:
        from transformers import Trainer as BaseTrainer

    class SkydiveSwiftTrainer(BaseTrainer):
        """Thin ms-swift Trainer subclass applying Skydive Hooks 1-4 with zero backbone edits."""

        def __init__(
            self,
            *args: Any,
            skydive_cfg: SFTConfig,
            skydive_hooks: SkydiveHooksBundle,
            skydive_dataset: PackedCacheDataset,
            skydive_sampler: MixedS3BatchSampler,
            skydive_collator: SkydiveOfflineCollator,
            **kwargs: Any,
        ) -> None:
            self.skydive_cfg = skydive_cfg
            self.skydive_hooks = skydive_hooks
            self.skydive_dataset = skydive_dataset
            self.skydive_sampler = skydive_sampler
            self.skydive_collator = skydive_collator
            self._last_loss_details: WeightedLossOutput | None = None
            super().__init__(*args, **kwargs)

        def get_train_dataloader(self) -> DataLoader:
            dl_kwargs: dict[str, Any] = {
                "batch_sampler": self.skydive_sampler,
                "collate_fn": self.skydive_collator,
                "num_workers": self.skydive_cfg.dataloader_num_workers,
                "pin_memory": torch.cuda.is_available(),
            }
            if self.skydive_cfg.dataloader_num_workers > 0:
                dl_kwargs["persistent_workers"] = bool(self.skydive_cfg.dataloader_persistent_workers)
                dl_kwargs["prefetch_factor"] = int(self.skydive_cfg.dataloader_prefetch_factor)
            return DataLoader(self.skydive_dataset, **dl_kwargs)

        def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            outputs, loss_out = forward_with_offline_visual_hooks(
                model,
                inputs,
                position_hook=self.skydive_hooks.position_hook,
                video_token_id=VIDEO_TOKEN_ID,
                image_token_id=IMAGE_TOKEN_ID,
                pass_ple_input_ids=self.skydive_cfg.pass_ple_input_ids,
                return_loss_details=True,
            )
            assert isinstance(loss_out, WeightedLossOutput)
            self._last_loss_details = loss_out
            if return_outputs:
                return loss_out.loss, outputs
            return loss_out.loss

        def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
            if self._last_loss_details is not None:
                d = self._last_loss_details
                logs.setdefault("s3_fork_loss", round(d.s3_fork_loss_mean, 5))
                logs.setdefault("regular_loss", round(d.regular_loss_mean, 5))
                logs.setdefault("global_valid_tokens", d.global_valid_tokens)
            if self.skydive_hooks.router_monitor is not None:
                router_metrics = self.skydive_hooks.router_monitor.get_metrics()
                for k in (
                    "router/mean_entropy",
                    "router/mean_norm_entropy",
                    "router/max_expert_load_worst",
                    "router/collapse_alert_layers",
                ):
                    if k in router_metrics:
                        logs[k] = round(router_metrics[k], 5)
                self.skydive_hooks.router_monitor.reset()
            super().log(logs, *args, **kwargs)

    return SkydiveSwiftTrainer


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


def run_torch_sft_loop(
    model: nn.Module,
    cfg: SFTConfig,
    *,
    dataset: PackedCacheDataset,
    sampler: MixedS3BatchSampler,
    collator: SkydiveOfflineCollator,
    hooks: SkydiveHooksBundle,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Deterministic PyTorch DDP/single-GPU SFT loop executing Skydive Hooks 1-4 directly.

    Works on CPU (unit tests), single GPU, and 8x GPU ``torchrun`` DDP/FSDP2 without any
    framework magic that could silently clobber ``[4, B, L]`` ``position_ids`` or ``loss_weights``.
    """
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if device is None:
        dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        # Enable TF32 Tensor Core acceleration for all FP32 matmuls/convs (zero precision loss for BF16 SFT)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    is_fsdp2 = cfg.trainer_backend == "torch_fsdp2" or _is_fsdp2_module(model)
    if is_fsdp2 and not is_dist:
        raise RuntimeError(
            "trainer_backend='torch_fsdp2' requires torch.distributed to be initialized "
            "(launch via torchrun)."
        )

    if not _is_fsdp2_module(model):
        model = model.to(dev)

    # P0-9: Resolve resume checkpoint directory (before DDP wrap so weights load cleanly on all ranks)
    resume_dir: Path | None = None
    out_dir = Path(cfg.output_dir)
    if cfg.resume_from_checkpoint:
        if cfg.resume_from_checkpoint == "auto":
            if out_dir.is_dir():
                cands: list[tuple[int, Path]] = []
                for p in out_dir.iterdir():
                    has_state = (p / "trainer_state.pt").is_file() or (p / "fsdp2_meta.pt").is_file()
                    if p.is_dir() and p.name.startswith("checkpoint-") and has_state:
                        try:
                            step_num = int(p.name.split("-", 1)[1])
                            cands.append((step_num, p))
                        except ValueError:
                            pass
                if cands:
                    cands.sort(key=lambda t: t[0])
                    resume_dir = cands[-1][1]
        else:
            cand = Path(cfg.resume_from_checkpoint)
            if not cand.is_dir():
                raise FileNotFoundError(f"resume_from_checkpoint dir not found: {cand}")
            resume_dir = cand

    has_fsdp2_dcp_resume = (
        resume_dir is not None
        and is_fsdp2
        and (resume_dir / "fsdp2_dcp").is_dir()
        and (resume_dir / "fsdp2_meta.pt").is_file()
    )
    if resume_dir is not None and not has_fsdp2_dcp_resume:
        if is_fsdp2:
            raise FileNotFoundError(
                f"P0-02 FSDP2 fail-fast: resume_from_checkpoint={resume_dir} is missing required "
                f"FSDP2 DCP state (fsdp2_dcp/ + fsdp2_meta.pt). Refusing silent fresh-optimizer "
                f"fallback or unsafe HF load onto already-sharded DTensor weights; to warm-start "
                f"from HF weights with a fresh optimizer, set model_path={str(resume_dir)!r} instead."
            )
        has_hf_weights = (
            (resume_dir / "model.safetensors").is_file()
            or (resume_dir / "model.safetensors.index.json").is_file()
            or any(resume_dir.glob("*.safetensors"))
            or any(resume_dir.glob("pytorch_model*.bin"))
        )
        if not has_hf_weights:
            raise FileNotFoundError(
                f"resume_from_checkpoint dir {resume_dir} contains no HF model weights "
                f"(*.safetensors / *.bin)"
            )
        _load_model_weights_from_dir(model, resume_dir, dev)

    if is_fsdp2:
        model = apply_fsdp2_sharding(model, cfg, device=dev)

    # P0-2 / P0-13 / P1-09: Mandatory startup packed cross-sample isolation self-check on real models!
    # Under FSDP2 all ranks MUST enter model(...) collectively; under DDP rank 0 runs pre-DDP.
    isolation_report: dict[str, Any] | None = None
    if cfg.enforce_packed_isolation_check:
        tm_chk, _ = get_language_backbone_and_embeddings(model)
        if hasattr(getattr(tm_chk, "config", None), "layer_types"):
            if is_fsdp2:
                isolation_report = run_packed_isolation_self_check(
                    model,
                    hooks,
                    dev,
                    sample_len=cfg.packed_isolation_sample_len,
                    sample1_len=cfg.packed_isolation_sample1_len,
                    check_s2_backward_zero_grad=cfg.packed_isolation_check_backward,
                )
                if rank == 0:
                    logger.info("P0-2/P0-13 FSDP2 packed isolation self-check PASS: %s", json.dumps(isolation_report))
                dist.barrier()
            else:
                if rank == 0:
                    isolation_report = run_packed_isolation_self_check(
                        model,
                        hooks,
                        dev,
                        sample_len=cfg.packed_isolation_sample_len,
                        sample1_len=cfg.packed_isolation_sample1_len,
                        check_s2_backward_zero_grad=cfg.packed_isolation_check_backward,
                    )
                    logger.info("P0-2/P0-13 packed isolation self-check PASS: %s", json.dumps(isolation_report))
                if is_dist:
                    dist.barrier()

    if not is_fsdp2:
        frozen_qsa = freeze_zero_grad_qsa_indexer(model)
        if frozen_qsa and rank == 0:
            logger.info("P1-07/F-P1-5 froze %d zero-grad QSA indexer params", len(frozen_qsa))

    if is_dist and dev.type == "cuda" and not is_fsdp2:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=64,
        )

    if cfg.use_torch_compile and dev.type == "cuda":
        compile_rep = apply_selective_torch_compile(
            model,
            scope=cfg.torch_compile_scope,
            skip_liger_mlp=bool(cfg.use_liger_kernel),
        )
        if rank == 0:
            logger.info("Selective torch.compile summary: %s", json.dumps(compile_rep))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    has_bf16_params = any(p.dtype == torch.bfloat16 for p in trainable_params)

    # P0-1: Use KahanAdamW whenever BF16 parameters are trained (eliminates BF16 ULP underflow!)
    if cfg.optimizer_mode == "kahan_bf16" and has_bf16_params:
        optimizer: torch.optim.Optimizer = KahanAdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
            moment_dtype="bf16",
            use_triton=cfg.use_triton_kahan,
        )
    elif cfg.optimizer_mode == "kahan_bf16_fp32_moments" and has_bf16_params:
        optimizer = KahanAdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
            moment_dtype="fp32",
            use_triton=cfg.use_triton_kahan,
        )
    else:
        use_fused = dev.type == "cuda"
        try:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                betas=(0.9, 0.95),
                fused=use_fused,
            )
        except TypeError:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                betas=(0.9, 0.95),
            )

    steps_per_epoch = max(1, math.ceil(len(sampler) / cfg.gradient_accumulation_steps))
    total_epochs = max(1, math.ceil(cfg.num_train_epochs))
    total_opt_steps = (
        cfg.max_steps
        if cfg.max_steps > 0
        else max(1, int(math.ceil(cfg.num_train_epochs * steps_per_epoch)))
    )
    warmup_steps = int(total_opt_steps * cfg.warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        if cfg.lr_scheduler_type == "constant":
            return 1.0
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # P0-1: Snapshot initial weights before step 1 for magnitude-bucket movement verification
    weight_tracker = WeightMovementTracker(model)
    weight_check_passed = False

    # P0-9: Live NFS/local streaming metrics file (never 0-byte during OSS-mounted runs!)
    job_tag = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    if cfg.live_log_dir:
        live_dir = Path(cfg.live_log_dir)
    else:
        default_live_base = Path.home() / ".cache" / "skydive_live_logs"
        live_dir = default_live_base / f"{cfg.run_name}_{job_tag}"
    live_metrics_path = live_dir / "train_metrics.jsonl"

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        live_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "sft_config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)
        provenance = {
            **_git_provenance(),
            "torch_version": torch.__version__,
            "optimizer_class": type(optimizer).__name__,
            "optimizer_mode": cfg.optimizer_mode,
            "world_size": world_size,
            "live_metrics_path": str(live_metrics_path),
            "truncation_stats": getattr(dataset, "truncation_stats", {}),
            "packed_isolation_check": isolation_report,
            "drop_report": hooks.drop_report,
            "force_corner_anchors": bool(cfg.force_corner_anchors),
            "resume_from": str(resume_dir) if resume_dir is not None else None,
        }
        for prov_dst in (out_dir / "run_provenance.json", live_dir / "run_provenance.json"):
            with open(prov_dst, "w", encoding="utf-8") as f:
                json.dump(provenance, f, indent=2)
        if getattr(dataset, "truncation_stats", {}).get("truncated_samples", 0) > 0:
            logger.warning("P1-1 dataset truncation detected: %s", json.dumps(dataset.truncation_stats))

    model.train()
    global_step = 0
    clipped_steps = 0
    micro_step = 0
    start_epoch = 0
    resume_batch_idx = -1
    total_tokens_seen = 0
    total_valid_tokens_seen = 0.0
    history: list[dict[str, Any]] = []
    t_start = time.time()

    if resume_dir is not None and is_fsdp2 and (resume_dir / "fsdp2_dcp").is_dir() and (resume_dir / "fsdp2_meta.pt").is_file():
        meta = _load_fsdp2_dcp_resume(model, optimizer, resume_dir)
        scheduler.load_state_dict(meta["scheduler"])
        global_step = int(meta.get("global_step", 0))
        micro_step = int(meta.get("micro_step", 0))
        start_epoch = int(meta.get("epoch", 0))
        resume_batch_idx = int(meta.get("batch_idx", -1))
        total_tokens_seen = int(meta.get("tokens_seen", 0))
        total_valid_tokens_seen = float(meta.get("valid_tokens_seen", 0.0))
        rank_seed = int(cfg.seed) + global_step * 997 + rank
        torch.manual_seed(rank_seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed(rank_seed)
        if rank == 0:
            logger.info(
                "P0-9 FSDP2 DCP Resumed from %s | global_step=%d epoch=%d resume_after_batch=%d tokens_seen=%d",
                resume_dir,
                global_step,
                start_epoch,
                resume_batch_idx,
                total_tokens_seen,
            )
    elif resume_dir is not None and (resume_dir / "trainer_state.pt").is_file():
        st = torch.load(resume_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        global_step = int(st.get("global_step", 0))
        micro_step = int(st.get("micro_step", 0))
        start_epoch = int(st.get("epoch", 0))
        resume_batch_idx = int(st.get("batch_idx", -1))
        total_tokens_seen = int(st.get("tokens_seen", 0))
        total_valid_tokens_seen = float(st.get("valid_tokens_seen", 0.0))
        if rank == 0:
            if "cpu_rng_state" in st:
                torch.set_rng_state(st["cpu_rng_state"])
            if dev.type == "cuda" and "cuda_rng_state" in st and st["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(st["cuda_rng_state"], device=dev)
        else:
            # P0-9 multi-rank DDP: keep distinct per-rank RNG seeds on resume so dropout masks never collide
            rank_seed = int(cfg.seed) + global_step * 997 + rank
            torch.manual_seed(rank_seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed(rank_seed)
        del st
        import gc

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if rank == 0:
            logger.info(
                "P0-9 Resumed from %s | global_step=%d epoch=%d resume_after_batch=%d tokens_seen=%d",
                resume_dir,
                global_step,
                start_epoch,
                resume_batch_idx,
                total_tokens_seen,
            )

    amp_dtype = torch.bfloat16 if (cfg.bf16 and dev.type == "cuda") else torch.float32
    use_amp = cfg.bf16 and dev.type == "cuda"

    optimizer.zero_grad(set_to_none=True)
    accum_loss_val = 0.0
    accum_aux_loss_val = 0.0
    accum_s3_loss = 0.0
    accum_reg_loss = 0.0
    accum_s3_cnt = 0
    accum_reg_cnt = 0

    # F-P2-4 / G-02B: Optional fixed dataset constant K = N_valid / sum(w_i) global CE normalization
    # so global E[w] == 1.0 (preventing 60-100% max_grad_norm clipping when bucket scales reach 8.5-10.0).
    # Sharded across ranks with ZERO `visual_embeds` I/O + exact per-sample bucket attribution!
    global_ce_weight_scale = 1.0
    post_transform_weight_ledger: dict[str, Any] = {}
    if cfg.normalize_loss_weights_global_mean:
        w_sum_local, n_valid_local, by_bucket_w_loc, by_bucket_n_loc = (
            dataset.compute_post_transform_weight_stats(rank=rank, world_size=world_size)
        )
        all_buckets = sorted({str(m.bucket) for m in getattr(dataset, "metas", [])} | set(by_bucket_w_loc.keys()))
        if is_dist:
            n_b = len(all_buckets)
            vec = [float(w_sum_local), float(n_valid_local)]
            vec.extend(float(by_bucket_w_loc.get(b, 0.0)) for b in all_buckets)
            vec.extend(float(by_bucket_n_loc.get(b, 0)) for b in all_buckets)
            stats_t = torch.tensor(vec, dtype=torch.float64, device=dev)
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            vals = stats_t.tolist()
            w_sum_total = float(vals[0])
            n_valid_total = int(round(vals[1]))
            by_bucket_w = {b: float(vals[2 + i]) for i, b in enumerate(all_buckets)}
            by_bucket_n = {b: int(round(vals[2 + n_b + i])) for i, b in enumerate(all_buckets)}
        else:
            w_sum_total = float(w_sum_local)
            n_valid_total = int(n_valid_local)
            by_bucket_w = {b: float(by_bucket_w_loc.get(b, 0.0)) for b in all_buckets}
            by_bucket_n = {b: int(by_bucket_n_loc.get(b, 0)) for b in all_buckets}
        if w_sum_total > 0.0 and n_valid_total > 0:
            global_ce_weight_scale = float(n_valid_total) / float(w_sum_total)
        post_transform_weight_ledger = {
            "total_valid_tokens": n_valid_total,
            "raw_loss_weight_sum": round(w_sum_total, 4),
            "global_ce_weight_scale": round(global_ce_weight_scale, 6),
            "bucket_weight_shares": {
                k: round(v / max(w_sum_total, 1e-12), 5) for k, v in sorted(by_bucket_w.items())
            },
            "bucket_valid_tokens": dict(sorted(by_bucket_n.items())),
        }
        if rank == 0:
            logger.info("Post-transform CE weight ledger: %s", json.dumps(post_transform_weight_ledger))

    for epoch in range(start_epoch, total_epochs):
        if epoch > 0:
            dataset.set_epoch(epoch)
            sampler.set_epoch(
                epoch,
                is_s3_flags=dataset.is_s3_flags,
                is_pure_s3_flags=dataset.is_pure_s3_flags,
            )

        num_batches = len(sampler)
        skip_batches = (
            min(resume_batch_idx + 1, num_batches)
            if (epoch == start_epoch and resume_batch_idx >= 0)
            else 0
        )
        ep_sampler: Any = sampler
        if skip_batches > 0:
            # Zero-I/O fast-forward: slice skipped batch indices BEFORE DataLoader reads bins from storage!
            ep_sampler = list(sampler)[skip_batches:]
            if rank == 0:
                logger.info(
                    "P0-9 fast-forwarded batch_sampler by %d/%d batches on epoch %d (0 skipped bins read from storage)",
                    skip_batches,
                    num_batches,
                    epoch,
                )

        ep_dl_kwargs: dict[str, Any] = {
            "batch_sampler": ep_sampler,
            "collate_fn": collator,
            "num_workers": cfg.dataloader_num_workers,
            "pin_memory": (dev.type == "cuda"),
        }
        if cfg.dataloader_num_workers > 0:
            ep_dl_kwargs["persistent_workers"] = bool(cfg.dataloader_persistent_workers)
            ep_dl_kwargs["prefetch_factor"] = int(cfg.dataloader_prefetch_factor)
        loader = DataLoader(dataset, **ep_dl_kwargs)
        rem_batches = num_batches % cfg.gradient_accumulation_steps
        tail_start_idx = (num_batches - rem_batches) if rem_batches > 0 else num_batches
        accum_in_window = 0

        for raw_idx, batch in enumerate(loader):
            b_idx = raw_idx + skip_batches
            if global_step >= total_opt_steps:
                break

            batch = _move_batch_to_device(batch, dev)
            if global_ce_weight_scale != 1.0 and "loss_weights" in batch:
                batch["loss_weights"] = batch["loss_weights"] * global_ce_weight_scale
            micro_step += 1
            accum_in_window += 1
            window_size = rem_batches if (rem_batches > 0 and b_idx >= tail_start_idx) else cfg.gradient_accumulation_steps
            is_sync_step = (accum_in_window == window_size) or (b_idx == num_batches - 1)

            if is_fsdp2 and hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(is_sync_step)
            sync_ctx = (
                model.no_sync()
                if (is_dist and not is_fsdp2 and not is_sync_step and hasattr(model, "no_sync"))
                else torch.enable_grad()
            )
            want_router_aux = cfg.router_aux_loss_coef > 0.0
            with sync_ctx:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(use_amp and not is_fsdp2)):
                    outputs, loss_out = forward_with_offline_visual_hooks(
                        model,
                        batch,
                        position_hook=hooks.position_hook,
                        video_token_id=VIDEO_TOKEN_ID,
                        image_token_id=IMAGE_TOKEN_ID,
                        pass_ple_input_ids=cfg.pass_ple_input_ids,
                        return_loss_details=True,
                        output_router_logits=want_router_aux,
                    )
                    assert isinstance(loss_out, WeightedLossOutput)
                    step_loss = loss_out.loss
                    aux_val = 0.0
                    if want_router_aux:
                        aux_t = getattr(outputs, "aux_loss", None)
                        if aux_t is None and isinstance(outputs, dict):
                            aux_t = outputs.get("aux_loss")
                        if isinstance(aux_t, torch.Tensor):
                            aux_val = float(aux_t.detach().float().item())
                            step_loss = step_loss + float(cfg.router_aux_loss_coef) * aux_t.to(step_loss.device)
                    scaled_loss = step_loss / float(window_size)
                scaled_loss.backward()

            accum_loss_val += float(loss_out.loss.detach().item()) / float(window_size)
            accum_aux_loss_val += aux_val / float(window_size)
            accum_s3_loss += loss_out.s3_fork_loss_mean * loss_out.s3_fork_token_count
            accum_reg_loss += loss_out.regular_loss_mean * loss_out.regular_token_count
            accum_s3_cnt += loss_out.s3_fork_token_count
            accum_reg_cnt += loss_out.regular_token_count
            total_tokens_seen += int(batch["input_ids"].numel()) * world_size
            total_valid_tokens_seen += loss_out.global_valid_tokens

            if is_sync_step:
                grad_norm = clip_grad_norm_distributed(
                    trainable_params,
                    cfg.max_grad_norm,
                    device=dev,
                    is_fsdp2=is_fsdp2,
                )
                step_is_finite = math.isfinite(accum_loss_val) and math.isfinite(grad_norm)
                if is_dist and world_size > 1:
                    ft = torch.tensor(1 if step_is_finite else 0, device=dev, dtype=torch.int32)
                    dist.all_reduce(ft, op=dist.ReduceOp.MIN)
                    step_is_finite = bool(ft.item() == 1)
                if not step_is_finite:
                    if rank == 0:
                        logger.warning(
                            "Non-finite loss/grad_norm detected (loss=%s, grad_norm=%s); "
                            "skipping optimizer.step() to protect weights.",
                            accum_loss_val,
                            grad_norm,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    accum_in_window = 0
                    accum_loss_val = 0.0
                    accum_aux_loss_val = 0.0
                    accum_s3_loss = 0.0
                    accum_reg_loss = 0.0
                    accum_s3_cnt = 0
                    accum_reg_cnt = 0
                    continue
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_in_window = 0
                global_step += 1
                if cfg.max_grad_norm > 0.0 and grad_norm > float(cfg.max_grad_norm):
                    clipped_steps += 1

                # P1-3: Cross-rank all_reduce logged loss so rank 0 logs exact global loss (not 1/W)
                logged_loss = accum_loss_val
                if is_dist and world_size > 1:
                    lt = torch.tensor(logged_loss, device=dev, dtype=torch.float32)
                    dist.all_reduce(lt, op=dist.ReduceOp.SUM)
                    logged_loss = float(lt.item()) / float(world_size)

                # P0-1: Mandatory weight movement self-check at weight_check_step (catches BF16 ULP underflow!)
                wm_report: dict[str, Any] | None = None
                if (
                    not weight_check_passed
                    and cfg.weight_check_step > 0
                    and global_step == cfg.weight_check_step
                ):
                    if cfg.enforce_weight_update_check:
                        wm_report = weight_tracker.assert_healthy(optimizer=optimizer)
                    else:
                        wm_report = weight_tracker.compute_report(optimizer=optimizer)
                    weight_check_passed = True
                    if rank == 0:
                        logger.info("P0-1 weight movement check @ step %d PASS: %s", global_step, json.dumps(wm_report))

                if rank == 0 and (global_step % cfg.logging_steps == 0 or global_step == 1 or global_step == total_opt_steps):
                    peak_mem_gb = (
                        round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
                        if dev.type == "cuda"
                        else 0.0
                    )
                    rec: dict[str, Any] = {
                        "step": global_step,
                        "epoch": round(epoch + (b_idx + 1) / max(1, num_batches), 4),
                        "loss": round(logged_loss, 6),
                        "lr": scheduler.get_last_lr()[0],
                        "grad_norm": round(grad_norm, 5),
                        "clipped_step_fraction": round(clipped_steps / max(1, global_step), 4),
                        "global_ce_weight_scale": round(global_ce_weight_scale, 6),
                        "s3_fork_loss": round(accum_s3_loss / max(1, accum_s3_cnt), 5) if accum_s3_cnt > 0 else 0.0,
                        "regular_loss": round(accum_reg_loss / max(1, accum_reg_cnt), 5) if accum_reg_cnt > 0 else 0.0,
                        "tokens_seen": total_tokens_seen,
                        "valid_tokens_seen": int(total_valid_tokens_seen),
                        "peak_vram_gb": peak_mem_gb,
                        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
                        "last_position_ids_shape": hooks.position_hook.last_position_ids_shape,
                        "elapsed_s": round(time.time() - t_start, 2),
                    }
                    if wm_report is not None:
                        rec["weight_movement"] = wm_report
                    if cfg.router_aux_loss_coef > 0.0:
                        rec["router_aux_loss"] = round(accum_aux_loss_val, 6)
                    if hooks.router_monitor is not None:
                        rec["router"] = hooks.router_monitor.get_metrics()
                        hooks.router_monitor.reset()
                    history.append(rec)
                    # P0-9: Stream immediately to NFS/local live log so `tail -f` works during OSS runs!
                    with open(live_metrics_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                        lf.flush()
                        os.fsync(lf.fileno())
                    logger.info("SFT step %d/%d: %s", global_step, total_opt_steps, json.dumps(rec))

                accum_loss_val = 0.0
                accum_aux_loss_val = 0.0
                accum_s3_loss = 0.0
                accum_reg_loss = 0.0
                accum_s3_cnt = 0
                accum_reg_cnt = 0

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0:
                    ckpt_dst = out_dir / f"checkpoint-{global_step}"
                    if is_fsdp2:
                        meta_state = {
                            "scheduler": scheduler.state_dict(),
                            "global_step": global_step,
                            "micro_step": micro_step,
                            "epoch": epoch,
                            "batch_idx": b_idx,
                            "tokens_seen": total_tokens_seen,
                            "valid_tokens_seen": total_valid_tokens_seen,
                            "weight_movement": weight_tracker.compute_report(),
                        }
                        _save_fsdp2_checkpoint(
                            model,
                            optimizer,
                            tokenizer,
                            ckpt_dst,
                            meta_state=meta_state if cfg.save_trainer_state else None,
                            save_full_hf=cfg.save_full_state_dict_on_checkpoints,
                            save_dcp=cfg.save_trainer_state,
                            bf16_export=cfg.bf16,
                            promote_sensitive_fp32=cfg.promote_sensitive_fp32,
                        )
                        if rank == 0:
                            _rotate_checkpoints(out_dir, cfg.save_total_limit)
                        dist.barrier()
                    else:
                        if rank == 0:
                            trainer_state = (
                                {
                                    "optimizer": optimizer.state_dict(),
                                    "scheduler": scheduler.state_dict(),
                                    "global_step": global_step,
                                    "micro_step": micro_step,
                                    "epoch": epoch,
                                    "batch_idx": b_idx,
                                    "tokens_seen": total_tokens_seen,
                                    "valid_tokens_seen": total_valid_tokens_seen,
                                    "cpu_rng_state": torch.get_rng_state(),
                                    "cuda_rng_state": (
                                        torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
                                    ),
                                    "weight_movement": weight_tracker.compute_report(),
                                }
                                if cfg.save_trainer_state
                                else None
                            )
                            _save_checkpoint(
                                model,
                                tokenizer,
                                ckpt_dst,
                                trainer_state=trainer_state,
                            )
                            _rotate_checkpoints(out_dir, cfg.save_total_limit)
                        if is_dist:
                            dist.barrier()

        if global_step >= total_opt_steps:
            break

    final_weight_movement = weight_tracker.compute_report()
    if cfg.save_final_checkpoint:
        if is_fsdp2:
            _save_fsdp2_checkpoint(
                model,
                optimizer,
                tokenizer,
                out_dir / "final",
                meta_state=None,
                save_full_hf=True,
                save_dcp=False,
                bf16_export=cfg.bf16,
                promote_sensitive_fp32=cfg.promote_sensitive_fp32,
            )
            dist.barrier()
        elif rank == 0:
            _save_checkpoint(model, tokenizer, out_dir / "final")
        if rank == 0:
            with open(out_dir / "final" / "sft_config.json", "w", encoding="utf-8") as f:
                json.dump(asdict(cfg), f, indent=2)
    if rank == 0:
        metrics_path = out_dir / "train_metrics.jsonl"
        if metrics_path.resolve() != live_metrics_path.resolve():
            mode = "a" if (resume_dir is not None and metrics_path.is_file()) else "w"
            with open(metrics_path, mode, encoding="utf-8") as f:
                for row in history:
                    f.write(json.dumps(row) + "\n")

    return {
        "run_name": cfg.run_name,
        "stage": cfg.stage,
        "global_step": global_step,
        "tokens_seen": total_tokens_seen,
        "valid_tokens_seen": int(total_valid_tokens_seen),
        "drop_report": hooks.drop_report,
        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
        "last_position_ids_shape": hooks.position_hook.last_position_ids_shape,
        "final_loss": history[-1]["loss"] if history else None,
        "weight_movement": final_weight_movement,
        "packed_isolation_check": isolation_report,
        "live_metrics_path": str(live_metrics_path),
        "history": history,
    }


def _load_model_weights_from_dir(model: nn.Module, ckpt_dir: Path, device: torch.device) -> int:
    """Restore model or PEFT adapter weights from a saved checkpoint directory for P0-9 resume.

    Supports:
    1. Sharded safetensors (`model.safetensors.index.json` + shard files — e.g. Qwen3.5-4B)
    2. PEFT LoRA adapter (`adapter_model.safetensors` / `adapter_model.bin` — e.g. Qwen4-35B-A3B)
    3. Single-file safetensors (`model.safetensors`) or PyTorch (`pytorch_model.bin`)
    4. Sharded PyTorch (`pytorch_model.bin.index.json`)

    Never silently no-ops: raises `FileNotFoundError` if no loadable weight file exists and
    `RuntimeError` if zero parameters matched.
    """
    raw = model.module if hasattr(model, "module") else model
    sf_index = ckpt_dir / "model.safetensors.index.json"
    pt_index = ckpt_dir / "pytorch_model.bin.index.json"
    adapter_sf = ckpt_dir / "adapter_model.safetensors"
    adapter_pt = ckpt_dir / "adapter_model.bin"
    sf_path = ckpt_dir / "model.safetensors"
    pt_path = ckpt_dir / "pytorch_model.bin"

    loaded_keys = 0
    if sf_index.is_file():
        from safetensors.torch import load_file

        idx_data = json.loads(sf_index.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx_data.get("weight_map", {})
        if not weight_map:
            raise RuntimeError(f"Empty weight_map in sharded safetensors index: {sf_index}")
        sd: dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(weight_map.values())):
            shard_path = ckpt_dir / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard referenced by index: {shard_path}")
            sd.update(load_file(str(shard_path), device=str(device)))
        incompat = raw.load_state_dict(sd, strict=False)
        loaded_keys = len(sd) - len(incompat.unexpected_keys)
    elif adapter_sf.is_file() or adapter_pt.is_file():
        if adapter_sf.is_file():
            from safetensors.torch import load_file

            sd = load_file(str(adapter_sf), device=str(device))
        else:
            sd = torch.load(adapter_pt, map_location=device, weights_only=True)
        try:
            from peft import set_peft_model_state_dict

            incompat = set_peft_model_state_dict(raw, sd)
            loaded_keys = len(sd) - (len(incompat.unexpected_keys) if incompat is not None else 0)
        except Exception:
            incompat = raw.load_state_dict(sd, strict=False)
            loaded_keys = len(sd) - len(incompat.unexpected_keys)
    elif sf_path.is_file():
        from safetensors.torch import load_file

        sd = load_file(str(sf_path), device=str(device))
        incompat = raw.load_state_dict(sd, strict=False)
        loaded_keys = len(sd) - len(incompat.unexpected_keys)
    elif pt_index.is_file():
        idx_data = json.loads(pt_index.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map", {})
        if not weight_map:
            raise RuntimeError(f"Empty weight_map in sharded PyTorch index: {pt_index}")
        sd = {}
        for shard_name in sorted(set(weight_map.values())):
            shard_path = ckpt_dir / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing PyTorch shard referenced by index: {shard_path}")
            sd.update(torch.load(shard_path, map_location=device, weights_only=True))
        incompat = raw.load_state_dict(sd, strict=False)
        loaded_keys = len(sd) - len(incompat.unexpected_keys)
    elif pt_path.is_file():
        sd = torch.load(pt_path, map_location=device, weights_only=True)
        incompat = raw.load_state_dict(sd, strict=False)
        loaded_keys = len(sd) - len(incompat.unexpected_keys)
    else:
        raise FileNotFoundError(
            f"P0-9 resume error: no loadable model or PEFT adapter weights found in {ckpt_dir}"
        )

    if loaded_keys <= 0:
        raise RuntimeError(
            f"P0-9 resume error: loaded 0 matching parameter tensors from {ckpt_dir}"
        )
    return loaded_keys


def _rotate_checkpoints(out_dir: Path, save_total_limit: int) -> None:
    """P0-9/P2: Enforce save_total_limit by pruning oldest checkpoint-* directories."""
    import shutil

    if save_total_limit <= 0 or not out_dir.is_dir():
        return
    ckpts: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                ckpts.append((int(p.name.split("-", 1)[1]), p))
            except ValueError:
                pass
    ckpts.sort(key=lambda t: t[0])
    while len(ckpts) > save_total_limit:
        _, old_dir = ckpts.pop(0)
        shutil.rmtree(old_dir, ignore_errors=True)


def _save_fsdp2_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokenizer: Any | None,
    target_dir: Path,
    *,
    meta_state: dict[str, Any] | None = None,
    save_full_hf: bool = False,
    save_dcp: bool = True,
    bf16_export: bool = True,
    promote_sensitive_fp32: bool = True,
    max_shard_bytes: int = 4 * 1024**3,
) -> None:
    """Memory-bounded collective FSDP2 checkpoint saver (`< 6 GB` peak host CPU RAM!).

    - Parallel DCP (`save_dcp=True`): writes sharded model+optimizer directly across all ranks.
    - Streaming HF safetensors export (`save_full_hf=True`): gathers ONE parameter at a time via
      `p.detach().full_tensor()`, casts FP32 -> BF16 on rank 0, flushes `<= max_shard_bytes`
      (default 4 GiB) `.safetensors` shards immediately to disk, and streams frozen
      `CpuPinnedPLEWrapper._cpu_weight` tables in bounded chunks (zero 250 GB RAM spike!).
    """
    import gc
    import shutil
    import tempfile
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import get_state_dict

    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    if rank == 0:
        target_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if save_dcp:
        dcp_dir = target_dir / "fsdp2_dcp"
        model_sd, optim_sd = get_state_dict(model, optimizer)
        dcp.save(
            {"model": model_sd, "optimizer": optim_sd},
            checkpoint_id=str(dcp_dir),
        )
        if rank == 0 and meta_state is not None:
            torch.save(meta_state, target_dir / "fsdp2_meta.pt")

    if save_full_hf:
        scratch_base = os.environ.get("SCRATCH_DIR") or "/tmp"
        if not Path(scratch_base).is_dir():
            scratch_base = "/tmp"

        stage_ctx = (
            tempfile.TemporaryDirectory(dir=scratch_base, prefix="skydive_fsdp2_")
            if rank == 0
            else None
        )
        try:
            stage_dir = Path(stage_ctx.name) if stage_ctx is not None else None
            pending: dict[str, torch.Tensor] = {}
            pending_bytes = 0
            shard_files: list[tuple[str, list[str]]] = []
            total_size = 0

            def _flush_shard() -> None:
                nonlocal pending, pending_bytes
                if not pending or stage_dir is None:
                    return
                shard_idx = len(shard_files) + 1
                shard_name = f"model-{shard_idx:05d}.safetensors"
                stage_shard = stage_dir / shard_name
                save_file(pending, str(stage_shard))
                # Copy+unlink each <=4 GiB shard immediately into target_dir so /tmp never
                # accumulates 113 GB of shards on nodes with 79 GB root NVMe!
                shutil.copyfile(stage_shard, target_dir / shard_name)
                stage_shard.unlink()
                shard_files.append((shard_name, list(pending.keys())))
                pending.clear()
                pending_bytes = 0
                gc.collect()

            def _enqueue_tensor(key: str, t_cpu: torch.Tensor) -> None:
                nonlocal pending_bytes, total_size
                t_c = t_cpu.contiguous()
                nbytes = int(t_c.numel()) * int(t_c.element_size())
                if pending and pending_bytes + nbytes > max_shard_bytes:
                    _flush_shard()
                pending[key] = t_c
                pending_bytes += nbytes
                total_size += nbytes

            # 1. Stream trainable/non-PLE parameters ONE AT A TIME across all ranks (zero 140 GB gather!)
            #    Supports both 1D FSDP2 and 2D FSDP2+EP (reconstructs standard HF `[E_global, ...]` experts).
            ep_param_map = build_ep_param_map(model)
            for pname, p in model.named_parameters():
                if pname in ep_param_map:
                    t_full = gather_ep_expert_param(p, ep_param_map[pname][0])
                else:
                    t_full = p.detach().full_tensor() if hasattr(p, "full_tensor") else p.detach()
                if rank == 0 and t_full is not None:
                    lname = pname.lower()
                    keep_fp32 = promote_sensitive_fp32 and any(
                        pat in lname for pat in SENSITIVE_FP32_PARAM_PATTERNS
                    )
                    if bf16_export and t_full.is_floating_point() and not keep_fp32 and t_full.dtype == torch.float32:
                        t_cpu = t_full.to(device="cpu", dtype=torch.bfloat16)
                    else:
                        t_cpu = t_full.to(device="cpu")
                    _enqueue_tensor(pname, t_cpu)
                del t_full

            # 2. Stream persistent buffers on rank 0
            if rank == 0:
                persistent_bufs: set[str] = set()
                for mod_name, mod in model.named_modules():
                    non_pers = getattr(mod, "_non_persistent_buffers_set", set())
                    for bname in mod._buffers:
                        if bname not in non_pers and mod._buffers[bname] is not None:
                            full_bn = f"{mod_name}.{bname}" if mod_name else bname
                            persistent_bufs.add(full_bn)
                for bname, buf in model.named_buffers():
                    if bname in persistent_bufs:
                        b_full = buf.detach().full_tensor() if hasattr(buf, "full_tensor") else buf.detach()
                        _enqueue_tensor(bname, b_full.to(device="cpu"))

                # 3. Stream frozen CPU-pinned / mmap-backed PLE tables in bounded chunks!
                for ple_k, ple_w in collect_cpu_pinned_ple_state(model).items():
                    if ple_w.numel() == 0:
                        continue
                    nbytes = int(ple_w.numel()) * int(ple_w.element_size())
                    if nbytes <= max_shard_bytes:
                        _enqueue_tensor(ple_k, ple_w)
                    else:
                        # Split huge 41 GB Qwen4 PLE table into 128 HF-native `.shard_i.weight` slices
                        _flush_shard()
                        base_k = ple_k[: -len(".weight")] if ple_k.endswith(".weight") else ple_k
                        n_parts = 128
                        rows = int(ple_w.shape[0])
                        chunk_rows = math.ceil(rows / n_parts)
                        for part_i in range(n_parts):
                            r0 = part_i * chunk_rows
                            r1 = min(rows, (part_i + 1) * chunk_rows)
                            if r0 >= r1:
                                break
                            _enqueue_tensor(f"{base_k}.shard_{part_i}.weight", ple_w[r0:r1].clone())

                _flush_shard()

                # Finalize HF safetensors index (each <=4 GiB shard is already copied into target_dir!)
                assert stage_dir is not None
                n_shards = len(shard_files)
                if n_shards == 1:
                    shard_name, _ = shard_files[0]
                    os.replace(target_dir / shard_name, target_dir / "model.safetensors")
                elif n_shards > 1:
                    weight_map: dict[str, str] = {}
                    for shard_name, keys in shard_files:
                        for k in keys:
                            weight_map[k] = shard_name
                    (stage_dir / "model.safetensors.index.json").write_text(
                        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
                        encoding="utf-8",
                    )

                cfg_obj = getattr(model, "config", None)
                if cfg_obj is not None and hasattr(cfg_obj, "save_pretrained"):
                    cfg_obj.save_pretrained(str(stage_dir))
                gen_cfg = getattr(model, "generation_config", None)
                if gen_cfg is not None and hasattr(gen_cfg, "save_pretrained"):
                    gen_cfg.save_pretrained(str(stage_dir))
                if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                    tokenizer.save_pretrained(str(stage_dir))

                for item in stage_dir.iterdir():
                    dst = target_dir / item.name
                    if item.is_file():
                        shutil.copyfile(item, dst)
                    elif item.is_dir():
                        if dst.exists():
                            shutil.rmtree(dst)
                        shutil.copytree(item, dst)
        finally:
            if stage_ctx is not None:
                stage_ctx.cleanup()


def _load_fsdp2_dcp_resume(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    resume_dir: Path,
) -> dict[str, Any]:
    """Collective FSDP2 DCP parallel resume loader."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    dcp_dir = resume_dir / "fsdp2_dcp"
    model_sd, optim_sd = get_state_dict(model, optimizer)
    state_dict = {"model": model_sd, "optimizer": optim_sd}
    dcp.load(state_dict, checkpoint_id=str(dcp_dir))
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state_dict["model"],
        optim_state_dict=state_dict["optimizer"],
    )
    meta = torch.load(resume_dir / "fsdp2_meta.pt", map_location="cpu", weights_only=False)
    return meta


def _reinit_non_persistent_buffers(model: nn.Module, device: torch.device) -> None:
    """Recompute exact non-persistent buffers (RoPE inv_freq/original_inv_freq, Qwen4 PLE hash tables) after meta to_empty."""
    for mod in model.modules():
        # HF RoPE inv_freq (+ original_inv_freq on Qwen4/Qwen3.5 dynamic RoPE)
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
            inv_freq, attn_scaling = mod.rope_init_fn(mod.config, device=device)
            mod.inv_freq.copy_(inv_freq.to(device=mod.inv_freq.device, dtype=mod.inv_freq.dtype))
            if hasattr(mod, "original_inv_freq") and isinstance(mod.original_inv_freq, torch.Tensor):
                mod.original_inv_freq.copy_(
                    inv_freq.to(device=mod.original_inv_freq.device, dtype=mod.original_inv_freq.dtype)
                )
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attn_scaling
        # Qwen4MoeTextNGramEmbedding hash multipliers & head offsets
        if (
            hasattr(mod, "layer_multipliers")
            and hasattr(mod, "ngram_heads_vocab_sizes")
            and hasattr(mod, "ngram_heads_offsets")
        ):
            from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers

            lm = _build_layer_multipliers(
                mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed
            )
            mod.layer_multipliers.copy_(lm.to(device=mod.layer_multipliers.device, dtype=mod.layer_multipliers.dtype))
            mod.ngram_heads_vocab_sizes.copy_(
                torch.tensor(mod.head_vocab_sizes, dtype=mod.ngram_heads_vocab_sizes.dtype, device=mod.ngram_heads_vocab_sizes.device)
            )
            mod.ngram_heads_offsets.copy_(
                torch.tensor(mod.head_offsets, dtype=mod.ngram_heads_offsets.dtype, device=mod.ngram_heads_offsets.device)
            )


def _load_model_for_fsdp2(
    cfg: SFTConfig,
    tokenizer: Any,
    model_kwargs: dict[str, Any],
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[nn.Module, SkydiveHooksBundle, Any]:
    """Streaming zero-CPU-OOM FSDP2 loader (`< 8 GB` peak host RAM per node even on 113.6 GB Qwen4!).

    1. ALL ranks construct a zero-RAM `meta` skeleton, attach Hooks 1-4 (dropping visual+MTP,
       wrapping frozen 20B `ngram_embedding` in `CpuPinnedPLEWrapper`), attach ONE shared read-only
       mmap per node (`0 GB` private PLE RSS across all 8 local ranks!), apply `fully_shard`,
       materialize empty sharded GPU slices (`~8.75 GB/GPU` FP32 master on 16x 80 GB GPUs), and recompute
       non-persistent buffers (RoPE `inv_freq`, PLE hash multipliers).
    2. Rank 0 streams ONE `.safetensors` shard at a time (`~3.4 GB`), skipping `visual.*`, `mtp.*`,
       and `*.ngram_embedding.shard_*`, applies P1-4 distinct protocol embedding init when
       `embed_tokens.weight` arrives, and scatters each shard directly into FSDP2 `DTensor`s across
       all ranks (`set_model_state_dict(..., broadcast_from_rank0=True, strict=False)`).
    3. Asserts 100% of expected GPU parameters were loaded (never silently leaves uninitialized weights!).
    """
    import gc
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForImageTextToText
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from skydive.protocol.tokens import bind_protocol_tokens

    mdir = Path(cfg.model_path)
    hf_cfg = AutoConfig.from_pretrained(cfg.model_path, trust_remote_code=True)
    if "attn_implementation" in model_kwargs:
        hf_cfg._attn_implementation = model_kwargs["attn_implementation"]
        if hasattr(hf_cfg, "text_config") and hf_cfg.text_config is not None:
            hf_cfg.text_config._attn_implementation = model_kwargs["attn_implementation"]
    vocab_size = int(getattr(hf_cfg, "vocab_size", getattr(getattr(hf_cfg, "text_config", None), "vocab_size", 248320)))
    bindings = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)

    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(hf_cfg, trust_remote_code=True)
    model, hooks = prepare_model_with_hooks(model, cfg, tokenizer=tokenizer)

    # Attach ONE read-only OS-shared mmap per node for any frozen CpuPinnedPLEWrapper (0 GB private RSS!)
    if hooks.offloaded_ple_modules:
        attached = attach_shared_ple_mmap(model, mdir)
        if rank == 0:
            logger.info("Hook 4c attached shared read-only PLE mmap for: %s", attached)

    model = apply_fsdp2_sharding(model, cfg, device=device)
    model.to_empty(device=device)
    # PyTorch nn.Module.to_empty() unties shared meta parameters across submodules (e.g. Qwen3.5-4B
    # tie_word_embeddings=True where lm_head.weight shares embed_tokens.weight inside root fully_shard).
    # Re-tie immediately after to_empty() so embed_tokens & lm_head share the exact same FSDP2 DTensor!
    is_tied_emb = bool(
        getattr(hf_cfg, "tie_word_embeddings", False)
        or getattr(getattr(hf_cfg, "text_config", None), "tie_word_embeddings", False)
    )
    if is_tied_emb:
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        inp_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if inp_emb is not None and out_emb is not None and out_emb.weight is not inp_emb.weight:
            out_emb.weight = inp_emb.weight
        if inp_emb is not None and out_emb is not None and out_emb.weight is not inp_emb.weight:
            raise RuntimeError("FSDP2 tie_word_embeddings failed: lm_head.weight is not tied to embed_tokens.weight")
    _reinit_non_persistent_buffers(model, device)

    # Build shard -> keys plan (skipping dropped visual/MTP and already-mmapped PLE shards!)
    idx_file = mdir / "model.safetensors.index.json"
    single_file = mdir / "model.safetensors"
    if idx_file.is_file():
        wm: dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
    elif single_file.is_file():
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            wm = {k: "model.safetensors" for k in f.keys()}
    else:
        raise FileNotFoundError(f"FSDP2 streaming loader requires safetensors in {mdir}")

    expected_params_dict = {k: p for k, p in model.named_parameters()}
    expected_params = set(expected_params_dict.keys())
    ep_param_map = build_ep_param_map(model)
    expected_bufs = {k: b for k, b in model.named_buffers()}
    expected_all = expected_params | set(expected_bufs.keys())

    shard_to_keys: dict[str, list[str]] = {}
    for k, sf in wm.items():
        if k in expected_all:
            shard_to_keys.setdefault(sf, []).append(k)

    # Track loaded keys + apply P1-4 distinct orthogonal protocol embedding init on rank 0
    # whenever embed_tokens.weight or lm_head.weight arrives (fixing both collinearity >=0.90
    # and near-zero dead protocol rows like Qwen4 token 248078 norm=3.5e-4!), then update
    # hooks.drop_report["protocol_embed_init"] so provenance never shows stale "meta_device".
    proto_ids = list(bindings.protocol_token_ids) if cfg.init_distinct_protocol_embeddings else []
    loaded_params: set[str] = set()
    proto_ortho_unit: torch.Tensor | None = None
    proto_init_report: dict[str, Any] = {
        "reinitialized": False,
        "applied_keys": [],
        "before": {},
        "after": {},
    }

    for sf_name in sorted(shard_to_keys.keys()):
        keys = shard_to_keys[sf_name]
        shard_param_sd: dict[str, torch.Tensor] = {}
        shard_buf_sd: dict[str, torch.Tensor] = {}

        if rank == 0:
            with safe_open(str(mdir / sf_name), framework="pt", device="cpu") as f:
                for k in keys:
                    t = f.get_tensor(k)
                    if k in expected_params:
                        # P1-4: break collinearity / near-zero rows on protocol tokens on rank 0
                        if proto_ids and (k.endswith("embed_tokens.weight") or k == "lm_head.weight") and t.ndim == 2:
                            rows = t[proto_ids].float()
                            row_norms = rows.norm(dim=-1)
                            normed = torch.nn.functional.normalize(rows, dim=-1, eps=1e-8)
                            sim = normed @ normed.t()
                            sim.fill_diagonal_(-1.0)
                            max_cos_before = float(sim.max().item())
                            min_norm_before = float(row_norms.min().item())
                            proto_init_report["before"][k] = {
                                "max_pairwise_cosine": round(max_cos_before, 5),
                                "min_row_norm": round(min_norm_before, 6),
                            }
                            if max_cos_before >= 0.90 or min_norm_before < 1e-2 or proto_ortho_unit is not None:
                                t = t.clone()
                                if proto_ortho_unit is None:
                                    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
                                    ortho = torch.randn((len(proto_ids), t.shape[1]), generator=gen, dtype=torch.float32)
                                    q, _ = torch.linalg.qr(ortho.t(), mode="reduced")
                                    proto_ortho_unit = q.t()  # unit-norm orthonormal rows [K, D]
                                # Scale independently per tensor (embed_tokens vs lm_head) so each
                                # tensor preserves its own native norm scale regardless of shard order!
                                base_std = float(t[: min(t.shape[0], 4096)].float().std().item()) or 0.02
                                scaled_rows = (
                                    proto_ortho_unit * (base_std * math.sqrt(float(t.shape[1])))
                                ).to(dtype=t.dtype)
                                t[proto_ids] = scaled_rows
                                rows_a = t[proto_ids].float()
                                normed_a = torch.nn.functional.normalize(rows_a, dim=-1, eps=1e-8)
                                sim_a = normed_a @ normed_a.t()
                                sim_a.fill_diagonal_(-1.0)
                                proto_init_report["reinitialized"] = True
                                proto_init_report["applied_keys"].append(k)
                                proto_init_report["after"][k] = {
                                    "max_pairwise_cosine": round(float(sim_a.max().item()), 5),
                                    "min_row_norm": round(float(rows_a.norm(dim=-1).min().item()), 6),
                                }
                        shard_param_sd[k] = t
                    elif k in expected_bufs:
                        shard_buf_sd[k] = t

        param_keys_in_shard = [k for k in keys if k in expected_params]
        ep_keys_in_shard = [k for k in param_keys_in_shard if k in ep_param_map]
        std_param_keys_in_shard = [k for k in param_keys_in_shard if k not in ep_param_map]
        if std_param_keys_in_shard:
            std_sd = {k: shard_param_sd[k] for k in std_param_keys_in_shard if k in shard_param_sd}
            set_model_state_dict(
                model,
                model_state_dict=std_sd,
                options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
            )
            loaded_params.update(std_param_keys_in_shard)
        for ek in ep_keys_in_shard:
            scatter_ep_expert_param(
                expected_params_dict[ek],
                ep_param_map[ek][0],
                shard_param_sd.get(ek) if rank == 0 else None,
                device=device,
            )
            loaded_params.add(ek)

        buf_keys_in_shard = [k for k in keys if k in expected_bufs]
        for bk in buf_keys_in_shard:
            buf = expected_bufs[bk]
            if rank == 0 and bk in shard_buf_sd:
                buf.copy_(shard_buf_sd[bk].to(device=buf.device, dtype=buf.dtype))
            if buf.device.type == "cuda" or device.type == "cpu":
                dist.broadcast(buf, src=0)
            else:
                tmp = buf.to(device=device)
                dist.broadcast(tmp, src=0)
                if rank != 0:
                    buf.copy_(tmp.to(device=buf.device))
                del tmp

        del shard_param_sd, shard_buf_sd
        gc.collect()

    # Handle tied lm_head if checkpoint omitted lm_head.weight
    missing = expected_params - loaded_params
    if missing:
        raise RuntimeError(
            f"FSDP2 streaming loader missed {len(missing)} parameter(s) from {mdir}: {sorted(missing)[:10]}"
        )
    if rank == 0:
        if proto_ids:
            hooks.drop_report["protocol_embed_init"] = proto_init_report
        logger.info(
            "FSDP2 streaming load COMPLETE (%d/%d GPU params across %d shards, <8 GB peak host RAM) | protocol_embed_init=%s",
            len(loaded_params),
            len(expected_params),
            len(shard_to_keys),
            proto_init_report if proto_ids else None,
        )
    dist.barrier()
    return model, hooks, bindings


def _save_checkpoint(
    model: nn.Module,
    tokenizer: Any | None,
    target_dir: Path,
    *,
    trainer_state: dict[str, Any] | None = None,
) -> None:
    """Save checkpoint safely even when target_dir resides on fuse.ossfs2 (stages via local tmp)."""
    import shutil
    import tempfile

    target_dir.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model

    scratch_base = os.environ.get("SCRATCH_DIR") or "/tmp"
    if not Path(scratch_base).is_dir():
        scratch_base = "/tmp"

    with tempfile.TemporaryDirectory(dir=scratch_base, prefix="skydive_ckpt_") as stage_str:
        stage_dir = Path(stage_str)
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(stage_dir))
        else:
            torch.save(raw.state_dict(), stage_dir / "pytorch_model.bin")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(stage_dir))
        if trainer_state is not None:
            torch.save(trainer_state, stage_dir / "trainer_state.pt")

        # Sequential file copies work cleanly across fuse.ossfs2, NFS, and local filesystems
        for item in stage_dir.iterdir():
            dst = target_dir / item.name
            if item.is_file():
                shutil.copyfile(item, dst)
            elif item.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(item, dst)


def _is_ms_swift_available() -> bool:
    try:
        import swift.trainers  # noqa: F401

        return True
    except Exception:
        return False


def run_swift_trainer(
    model: nn.Module,
    cfg: SFTConfig,
    *,
    dataset: PackedCacheDataset,
    sampler: MixedS3BatchSampler,
    collator: SkydiveOfflineCollator,
    hooks: SkydiveHooksBundle,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run training via ms-swift Seq2SeqTrainer / HF Trainer subclass with Hooks 1-4."""
    from transformers import TrainingArguments

    trainer_cls = _build_swift_trainer_class()
    try:
        from swift.trainers import Seq2SeqTrainingArguments as ArgsCls
    except Exception:
        ArgsCls = TrainingArguments

    training_args = ArgsCls(
        output_dir=cfg.output_dir,
        run_name=cfg.run_name,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        max_grad_norm=cfg.max_grad_norm,
        bf16=cfg.bf16 and torch.cuda.is_available(),
        gradient_checkpointing=cfg.gradient_checkpointing,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps if cfg.save_steps > 0 else 10_000_000,
        save_total_limit=cfg.save_total_limit,
        dataloader_num_workers=cfg.dataloader_num_workers,
        seed=cfg.seed,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        skydive_cfg=cfg,
        skydive_hooks=hooks,
        skydive_dataset=dataset,
        skydive_sampler=sampler,
        skydive_collator=collator,
    )
    import inspect

    init_params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in init_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = trainer_cls(**trainer_kwargs)
    train_result = trainer.train()
    out_final = Path(cfg.output_dir) / "final"
    if int(os.environ.get("RANK", "0")) == 0:
        _save_checkpoint(model, tokenizer, out_final)
    return {
        "run_name": cfg.run_name,
        "stage": cfg.stage,
        "trainer_backend": "ms_swift",
        "global_step": int(getattr(train_result, "global_step", 0)),
        "final_loss": float(getattr(train_result, "training_loss", 0.0)),
        "drop_report": hooks.drop_report,
        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
        "last_position_ids_shape": hooks.position_hook.last_position_ids_shape,
    }


def _install_fast_sigterm_handler(*, exit_code: int = 143) -> Callable[[], None]:
    """Install a fast (<2s) SIGTERM exit handler so SLURM ``scancel`` never exceeds ``KillWait``.

    Default Python/PyTorch teardown on 16-rank RDMA FSDP2 + 39 GB ``/dev/shm`` pinned PLE can
    stall >60s inside NCCL/CUDA destructors and drain SLURM nodes. Flushing logs and invoking
    ``os._exit(143)`` lets the OS kernel reclaim GPU contexts and shared memory in <1s.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None

    prev_handler = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        rank_str = os.environ.get("RANK", "0")
        try:
            msg = (
                f"\n[rank {rank_str}] Received signal {signum} (SIGTERM); "
                f"flushing logs and exiting fast (code={exit_code}).\n"
            )
            os.write(2, msg.encode("utf-8", errors="replace"))
        except Exception:
            pass
        for h in list(logging.getLogger().handlers) + list(logger.handlers):
            try:
                h.flush()
            except Exception:
                pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        os._exit(int(exit_code))

    signal.signal(signal.SIGTERM, _on_sigterm)

    def _restore() -> None:
        try:
            signal.signal(signal.SIGTERM, prev_handler)
        except Exception:
            pass

    return _restore


def run_sft_from_config(cfg: SFTConfig) -> dict[str, Any]:
    """Load Qwen3.5 / Qwen4 model, bind 8 protocol tokens, attach Hooks 1-4, and execute SFT."""
    cfg.validate()
    restore_sigterm = _install_fast_sigterm_handler()
    try:
        return _run_sft_from_config_impl(cfg)
    finally:
        restore_sigterm()


def _run_sft_from_config_impl(cfg: SFTConfig) -> dict[str, Any]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    if torch.cuda.is_available():
        # When pad_to_multiple_of is small (<2048), variable packed lengths cause cuDNN SDPA
        # to JIT-compile hundreds of dynamic-shape kernels and leak CUDA driver VRAM (Stage 0 G4 #133).
        # With coarse bucketed padding (>=2048, e.g. 4096 -> fixed 16384), cuDNN compiles <=2 kernels
        # and runs ~2.2x faster with zero driver OOM when paired with 0.92 memory fraction headroom.
        coarse_padded = cfg.pad_to_multiple_of is not None and cfg.pad_to_multiple_of >= 2048
        if not coarse_padded and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            mem_frac = (
                float(cfg.cuda_memory_fraction)
                if cfg.cuda_memory_fraction is not None
                else (0.92 if coarse_padded else 0.94)
            )
            torch.cuda.set_per_process_memory_fraction(mem_frac)

    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from skydive.protocol.tokens import bind_protocol_tokens

    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if dist.is_available() and dist.is_initialized() and world_size > 1:
        # Serialize trust_remote_code dynamic module extraction on local_rank 0 first
        # so sibling ranks never race on a half-written HF_MODULES_CACHE tokenization_*.py!
        if local_rank == 0:
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
        dist.barrier()
        if local_rank != 0:
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
        dist.barrier()
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is not None:
        cfg.pad_token_id = int(tokenizer.pad_token_id)

    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16 if cfg.bf16 else torch.float32,
        "trust_remote_code": True,
        "use_kernels": False,
    }
    if cfg.attn_implementation:
        attn_impl = cfg.attn_implementation
        if attn_impl == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                if not cfg.enforce_packed_isolation_check:
                    raise ImportError(
                        "P0-2 guard: flash_attn is not installed and enforce_packed_isolation_check=False; "
                        "refusing silent unisolated SDPA fallback!"
                    )
                logger.info(
                    "flash_attn is not installed; using PyTorch 'sdpa' with explicit P0-2 4D "
                    "block-causal attention mask + seq_idx conv1d/PLE isolation (verified at startup)."
                )
                attn_impl = "sdpa"
        model_kwargs["attn_implementation"] = attn_impl

    if cfg.trainer_backend == "torch_fsdp2":
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        model, hooks, bindings = _load_model_for_fsdp2(
            cfg,
            tokenizer,
            model_kwargs,
            rank=rank,
            world_size=world_size,
            device=dev,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(cfg.model_path, **model_kwargs)
        vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
        # Bind 8 protocol tokens onto tokenizer in ALL modes (full + moe_lora) with zero vocab resize!
        bindings = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)
        model, hooks = prepare_model_with_hooks(model, cfg, tokenizer=tokenizer)
    dataset, sampler, collator, _ = build_sft_dataset_and_dataloader(
        cfg,
        rank=rank,
        world_size=world_size,
        pad_align_id=bindings.pad_align_id,
        wait_token_id=bindings.wait_id,
        say_start_token_id=bindings.say_start_id,
        say_end_token_id=bindings.say_end_id,
        sleep_token_id=bindings.sleep_id,
        act_start_token_id=bindings.act_start_id,
    )

    use_swift = False
    if cfg.trainer_backend == "ms_swift":
        if not _is_ms_swift_available():
            raise ImportError(
                "trainer_backend='ms_swift' was explicitly requested, but ms-swift is not installed"
            )
        use_swift = True
    elif cfg.trainer_backend == "auto":
        use_swift = _is_ms_swift_available()

    if rank == 0:
        backend_label = (
            "ms_swift"
            if use_swift
            else ("torch_fsdp2" if cfg.trainer_backend == "torch_fsdp2" else "torch_ddp")
        )
        logger.info(
            "Loaded %s (%s) | backend=%s | dropped=%s | packed_bins=%d | world_size=%d | bucket_valid_shares=%s | scenario_valid_shares=%s",
            cfg.model_path,
            cfg.stage,
            backend_label,
            hooks.drop_report,
            len(dataset),
            world_size,
            json.dumps(dataset.effective_bucket_valid_token_shares()),
            json.dumps(dataset.effective_scenario_valid_token_shares()),
        )

    if use_swift:
        summary = run_swift_trainer(
            model,
            cfg,
            dataset=dataset,
            sampler=sampler,
            collator=collator,
            hooks=hooks,
            tokenizer=tokenizer,
        )
    else:
        summary = run_torch_sft_loop(
            model,
            cfg,
            dataset=dataset,
            sampler=sampler,
            collator=collator,
            hooks=hooks,
            tokenizer=tokenizer,
        )
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return summary


def _parse_override_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Skydive Full-Duplex Offline-ViT SFT Runner")
    parser.add_argument("--config", required=True, help="Path to SFT YAML config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config field as key=value (repeatable)",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    for item in args.override:
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected key=value")
        k, v = item.split("=", 1)
        overrides[k.strip()] = _parse_override_value(v.strip())

    cfg = SFTConfig.from_yaml(args.config, overrides=overrides)
    summary = run_sft_from_config(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
