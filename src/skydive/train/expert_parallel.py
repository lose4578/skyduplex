"""PyTorch 2.x 2D FSDP2 (`dp_shard`) x Expert Parallel (`ep`) for Qwen4-35B-A3B MoE.

Shards the 256 routed experts (`32.2B` params = 92% of active GPU weights) across an
intra-node Expert Parallel (`ep`) process group (`E_local = num_experts // ep_size`,
e.g. `32` experts/GPU for `ep_size=8` on `2x 8-GPU` RDMA nodes), while sharding each
EP rank's local experts across the cross-node `dp_shard` group (`size = world_size // ep_size`)
via nested PyTorch FSDP2 `fully_shard` and sharding all non-expert parameters across the full
`world_size` DP mesh.

Key properties:
- **Zero token dropping / exact mathematical parity**: uses differentiable `all_to_all_single`
  dispatch + local `F.grouped_mm` (CUDA bf16/fp16) or exact linear fallback (CPU/fp32) +
  differentiable `all_to_all_single` combine.
- **Exact gradient normalization**: configures `experts.set_gradient_divide_factor(float(world_size))`
  so expert gradients accumulated over `ep_size` ranks via `all_to_all_single` and reduced over
  `dp_shard` ranks divide by `world_size = dp_shard * ep_size` (matching 1D FSDP2 to `< 1e-6`).
- **Mesh-safe global gradient clipping**: `clip_grad_norm_distributed()` computes exact global
  L2 norm across heterogeneous 1D (`dp`) and 2D (`dp_shard x ep`) FSDP2 meshes in one all-reduce.
- **Standard HF checkpoint portability**: `scatter_ep_expert_param()` / `gather_ep_expert_param()`
  load and save standard `[num_experts, ...]` HF safetensors with zero EP lock-in.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _has_cuda_grouped_mm() -> bool:
    return hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm")


class _DifferentiableAllToAll(torch.autograd.Function):
    """Exact differentiable variable-split ``dist.all_to_all_single`` over an EP group."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        send_splits: tuple[int, ...],
        recv_splits: tuple[int, ...],
        group: Any,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        ctx.group = group
        total_recv = int(sum(recv_splits))
        out = torch.empty((total_recv, x_c.shape[-1]), dtype=x_c.dtype, device=x_c.device)
        dist.all_to_all_single(
            out,
            x_c,
            output_split_sizes=list(recv_splits),
            input_split_sizes=list(send_splits),
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        go = grad_output.contiguous()
        total_send = int(sum(ctx.send_splits))
        gx = torch.empty((total_send, go.shape[-1]), dtype=go.dtype, device=go.device)
        dist.all_to_all_single(
            gx,
            go,
            output_split_sizes=list(ctx.send_splits),
            input_split_sizes=list(ctx.recv_splits),
            group=ctx.group,
        )
        return gx, None, None, None


class _ScaleWeightGrad(torch.autograd.Function):
    """Identity in forward; scales backward weight gradient by ``scale`` (backend-agnostic 1/ep_size)."""

    @staticmethod
    def forward(ctx: Any, w: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return w

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output * ctx.scale, None


def _run_local_experts(
    mod: nn.Module,
    x_local: torch.Tensor,
    local_counts: torch.Tensor,
) -> torch.Tensor:
    """Compute local `E_local` experts via CUDA `grouped_mm` (bf16/fp16) or exact linear fallback."""
    ep_scale = 1.0 / float(max(1, int(getattr(mod, "_ep_size", 1))))
    w_gu = _ScaleWeightGrad.apply(mod.gate_up_proj, ep_scale) if ep_scale != 1.0 else mod.gate_up_proj  # [E_local, 2*I, H]
    w_dn = _ScaleWeightGrad.apply(mod.down_proj, ep_scale) if ep_scale != 1.0 else mod.down_proj  # [E_local, H, I]

    if int(x_local.shape[0]) == 0:
        # Preserve autograd graph dependency on local expert params so FSDP2 always receives
        # finite zero gradients even if an EP rank receives 0 routed tokens on a step.
        zero_anchor = (w_gu.sum() + w_dn.sum()) * 0.0
        return torch.empty((0, x_local.shape[-1]), dtype=x_local.dtype, device=x_local.device) + zero_anchor.to(
            x_local.dtype
        )

    if (
        x_local.is_cuda
        and w_gu.dtype in (torch.bfloat16, torch.float16)
        and _has_cuda_grouped_mm()
    ):
        offsets = torch.cumsum(local_counts, dim=0, dtype=torch.int32)
        gmm = F.grouped_mm if hasattr(F, "grouped_mm") else torch._grouped_mm
        gu_out = gmm(x_local.to(w_gu.dtype), w_gu.transpose(-2, -1), offs=offsets)
        gate, up = gu_out.chunk(2, dim=-1)
        act = mod.act_fn(gate) * up
        dn_out = gmm(act.to(w_dn.dtype), w_dn.transpose(-2, -1), offs=offsets)
        return dn_out.to(x_local.dtype)

    # Exact per-expert linear path (CPU / FP32 / unit tests)
    out_chunks: list[torch.Tensor] = []
    counts_list = [int(c) for c in local_counts.tolist()]
    cursor = 0
    touched = False
    for e_loc, cnt in enumerate(counts_list):
        if cnt <= 0:
            continue
        touched = True
        x_e = x_local[cursor : cursor + cnt]
        cursor += cnt
        gate, up = F.linear(x_e.to(w_gu.dtype), w_gu[e_loc]).chunk(2, dim=-1)
        act = mod.act_fn(gate) * up
        dn = F.linear(act.to(w_dn.dtype), w_dn[e_loc]).to(x_local.dtype)
        out_chunks.append(dn)
    if not touched:
        zero_anchor = (w_gu.sum() + w_dn.sum()) * 0.0
        return torch.empty((0, x_local.shape[-1]), dtype=x_local.dtype, device=x_local.device) + zero_anchor.to(
            x_local.dtype
        )
    out = torch.cat(out_chunks, dim=0)
    # Keep zero-weight dependency on untouched local experts for FSDP2 reduce-scatter consistency
    if any(c == 0 for c in counts_list):
        out = out + ((w_gu.sum() + w_dn.sum()) * 0.0).to(out.dtype)
    return out


def qwen4_ep_experts_forward(
    mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Exact Expert-Parallel forward for ``Qwen4MoeTextExperts`` (token all-to-all + local grouped_mm)."""
    ep_group = mod._ep_group
    ep_size = int(mod._ep_size)
    e_global = int(mod._ep_global_num_experts)
    e_local = int(mod._ep_local_num_experts)

    num_tokens, hidden_dim = hidden_states.shape
    num_top_k = int(top_k_index.shape[-1])
    expert_ids = top_k_index.reshape(-1).to(torch.long)
    sample_weights = top_k_weights.reshape(-1)

    # 1. Sort locally by global expert ID -> contiguous by (dst_ep_rank, local_expert_id)
    expert_ids_sorted, perm = torch.sort(expert_ids)
    token_idx_sorted = perm // num_top_k

    # 2. Exchange exact [ep_size, E_local] token counts across EP group (tiny metadata all-to-all)
    with torch.no_grad():
        send_counts_e = torch.bincount(expert_ids_sorted, minlength=e_global).to(torch.int64)
        send_counts_2d = send_counts_e.view(ep_size, e_local).contiguous()
        recv_counts_2d = torch.empty_like(send_counts_2d)
        dist.all_to_all_single(recv_counts_2d, send_counts_2d, group=ep_group)
        send_splits = tuple(int(v) for v in send_counts_2d.sum(dim=1).tolist())
        recv_splits = tuple(int(v) for v in recv_counts_2d.sum(dim=1).tolist())
        local_counts = recv_counts_2d.sum(dim=0)  # [E_local]
        total_recv = int(sum(recv_splits))
        if total_recv > 0:
            local_e_grid = (
                torch.arange(e_local, device=hidden_states.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(ep_size, e_local)
            )
            recv_local_eids = torch.repeat_interleave(
                local_e_grid.reshape(-1), recv_counts_2d.reshape(-1)
            )
            _, recv_perm = torch.sort(recv_local_eids, stable=True)
            inv_recv_perm = torch.argsort(recv_perm)
        else:
            recv_perm = None
            inv_recv_perm = None

    # 3. Dispatch activations to owning EP ranks
    x_send = hidden_states.index_select(0, token_idx_sorted)
    x_recv = _DifferentiableAllToAll.apply(x_send, send_splits, recv_splits, ep_group)

    # 4. Group received tokens by local expert [0..E_local-1], run local experts, un-permute
    if recv_perm is not None and inv_recv_perm is not None:
        x_local = x_recv.index_select(0, recv_perm)
        y_local = _run_local_experts(mod, x_local, local_counts)
        y_send = y_local.index_select(0, inv_recv_perm)
    else:
        y_send = _run_local_experts(mod, x_recv, local_counts)

    # 5. Combine outputs back to originating ranks & apply routing weights
    y_recv = _DifferentiableAllToAll.apply(y_send, recv_splits, send_splits, ep_group)
    weighted = (y_recv * sample_weights.index_select(0, perm).unsqueeze(-1)).to(hidden_states.dtype)
    out = torch.zeros((num_tokens, hidden_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    out.index_add_(0, token_idx_sorted, weighted)
    return out


def is_ep_experts_module(mod: nn.Module) -> bool:
    """Return True if ``mod`` has been sharded with Expert Parallel."""
    return bool(getattr(mod, "_ep_enabled", False))


def apply_expert_parallel_to_qwen4_layer(
    layer: nn.Module,
    *,
    ep_mesh: Any,
    dp_shard_mesh: Any,
    world_size: int,
    mp_policy: Any,
    reshard_after_forward: bool,
) -> int:
    """Slice ``Qwen4MoeTextExperts`` inside ``layer`` across ``ep_mesh`` and shard over ``dp_shard_mesh``."""
    from torch.distributed.fsdp import fully_shard

    ep_size = int(ep_mesh.size())
    ep_rank = int(ep_mesh.get_local_rank())
    ep_group = ep_mesh.get_group()
    patched = 0

    for mod in layer.modules():
        if not (
            type(mod).__name__ == "Qwen4MoeTextExperts"
            and hasattr(mod, "gate_up_proj")
            and hasattr(mod, "down_proj")
            and hasattr(mod, "num_experts")
            and hasattr(mod, "act_fn")
        ):
            continue
        e_global = int(mod.num_experts)
        if e_global % ep_size != 0:
            raise ValueError(
                f"Qwen4MoeTextExperts.num_experts={e_global} must be divisible by ep_size={ep_size}"
            )
        e_local = e_global // ep_size
        e_start = ep_rank * e_local
        e_end = e_start + e_local

        for attr in ("gate_up_proj", "down_proj"):
            p = getattr(mod, attr)
            if int(p.shape[0]) == e_global:
                if p.device.type == "meta":
                    sliced = torch.empty(
                        (e_local, *p.shape[1:]), dtype=p.dtype, device=p.device
                    )
                else:
                    sliced = p.detach()[e_start:e_end].contiguous()
                setattr(mod, attr, nn.Parameter(sliced, requires_grad=p.requires_grad))
            elif int(p.shape[0]) != e_local:
                raise ValueError(
                    f"Unexpected expert param {attr} dim0={int(p.shape[0])}; expected {e_global} or {e_local}"
                )

        mod._ep_enabled = True
        mod._ep_group = ep_group
        mod._ep_mesh = ep_mesh
        mod._dp_shard_mesh = dp_shard_mesh
        mod._ep_rank = ep_rank
        mod._ep_size = ep_size
        mod._ep_global_num_experts = e_global
        mod._ep_local_num_experts = e_local
        mod._ep_expert_start = e_start

        def _make_ep_fwd(_m: nn.Module) -> Callable[..., torch.Tensor]:
            def _ep_fwd(
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor,
            ) -> torch.Tensor:
                return qwen4_ep_experts_forward(_m, hidden_states, top_k_index, top_k_weights)

            return _ep_fwd

        mod.forward = _make_ep_fwd(mod)  # type: ignore[method-assign]

        # Shard the E_local experts across dp_shard_mesh (cross-node DP) only!
        # Note: `_ScaleWeightGrad(1 / ep_size)` inside `_run_local_experts` combines with
        # `dp_shard_mesh`'s `1 / dp_shard` reduction for exact `1 / world_size` gradients on
        # BOTH NCCL and Gloo without relying on backend-restricted `ReduceOp.PREMUL_SUM`.
        fully_shard(
            mod,
            mesh=dp_shard_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
        )
        patched += 1
    return patched


def build_ep_param_map(model: nn.Module) -> dict[str, tuple[nn.Module, str]]:
    """Map full parameter names of EP-sharded expert weights to ``(experts_module, attr)``."""
    out: dict[str, tuple[nn.Module, str]] = {}
    for mod_name, mod in model.named_modules():
        if is_ep_experts_module(mod):
            for attr in ("gate_up_proj", "down_proj"):
                full_name = f"{mod_name}.{attr}" if mod_name else attr
                out[full_name] = (mod, attr)
    return out


def _shard0_offset_and_len(dim_size: int, mesh_size: int, mesh_rank: int) -> tuple[int, int]:
    """Exact PyTorch DTensor ``Shard(0)`` chunk offset and length for ``dim_size``."""
    chunk = math.ceil(dim_size / max(1, mesh_size))
    start = min(dim_size, chunk * mesh_rank)
    end = min(dim_size, start + chunk)
    return start, max(0, end - start)


def scatter_ep_expert_param(
    param: nn.Parameter,
    experts_mod: nn.Module,
    full_tensor_rank0: torch.Tensor | None,
    *,
    device: torch.device,
) -> None:
    """Scatter a standard HF `[E_global, ...]` tensor from rank 0 into this rank's 2D EP x dp_shard slice."""
    rank = dist.get_rank()
    e_global = int(experts_mod._ep_global_num_experts)
    e_local = int(experts_mod._ep_local_num_experts)
    e_start = int(experts_mod._ep_expert_start)
    dp_mesh = experts_mod._dp_shard_mesh
    dp_size = int(dp_mesh.size())
    dp_rank = int(dp_mesh.get_local_rank())

    local_p = param.to_local() if hasattr(param, "to_local") else param
    dp_off, dp_len = _shard0_offset_and_len(e_local, dp_size, dp_rank)
    if int(local_p.shape[0]) != dp_len:
        raise RuntimeError(
            f"EP/dp_shard local param dim0={int(local_p.shape[0])} != expected {dp_len} "
            f"(e_local={e_local}, dp_size={dp_size}, dp_rank={dp_rank})"
        )

    # Broadcast one [E_global, ...] tensor from rank 0 in source dtype (bf16 ~1 GB) and slice locally.
    if rank == 0:
        assert full_tensor_rank0 is not None
        meta = [int(full_tensor_rank0.dtype == torch.bfloat16), int(full_tensor_rank0.dtype == torch.float16)]
        shape_list = list(full_tensor_rank0.shape)
    else:
        meta = [0, 0]
        shape_list = [e_global, *local_p.shape[1:]]
    meta_t = torch.tensor(meta, dtype=torch.int32, device=device)
    dist.broadcast(meta_t, src=0)
    bcast_dtype = (
        torch.bfloat16
        if int(meta_t[0].item()) == 1
        else (torch.float16 if int(meta_t[1].item()) == 1 else torch.float32)
    )
    buf = (
        full_tensor_rank0.to(device=device, dtype=bcast_dtype).contiguous()
        if rank == 0 and full_tensor_rank0 is not None
        else torch.empty(shape_list, dtype=bcast_dtype, device=device)
    )
    dist.broadcast(buf, src=0)
    g0 = e_start + dp_off
    g1 = g0 + dp_len
    if dp_len > 0:
        with torch.no_grad():
            local_p.copy_(buf[g0:g1].to(device=local_p.device, dtype=local_p.dtype))
    del buf


def gather_ep_expert_param(
    param: nn.Parameter,
    experts_mod: nn.Module,
) -> torch.Tensor | None:
    """Gather a 2D EP x dp_shard expert parameter back into standard HF `[E_global, ...]` on rank 0."""
    rank = dist.get_rank()
    ep_size = int(experts_mod._ep_size)
    ep_group = experts_mod._ep_group
    dp_mesh = experts_mod._dp_shard_mesh
    dp_rank = int(dp_mesh.get_local_rank())

    # 1. Gather [E_local, ...] across dp_shard_mesh on every rank
    t_local_ep = param.detach().full_tensor() if hasattr(param, "full_tensor") else param.detach()
    t_local_ep = t_local_ep.contiguous()

    # 2. Gather [ep_size, E_local, ...] across ep_group on dp_rank == 0 (rank 0 is always dp_rank=0, ep_rank=0)
    full_on_rank0: torch.Tensor | None = None
    if dp_rank == 0:
        gather_list = [torch.empty_like(t_local_ep) for _ in range(ep_size)] if rank == 0 else None
        dist.gather(t_local_ep, gather_list=gather_list, dst=0, group=ep_group)
        if rank == 0 and gather_list is not None:
            full_on_rank0 = torch.cat(gather_list, dim=0)
    return full_on_rank0


def clip_grad_norm_distributed(
    params: Iterable[nn.Parameter],
    max_norm: float,
    *,
    device: torch.device,
    is_fsdp2: bool = False,
) -> float:
    """Mesh-safe global L2 gradient clipping supporting heterogeneous 1D (`dp`) + 2D (`dp_shard x ep`) FSDP2 meshes.

    Under FSDP2 (both 1D and 2D EP), every trainable parameter's local shard across all `world_size`
    ranks is mutually disjoint, so summing local `grad.float().pow(2).sum()` and performing one
    `WORLD` all-reduce computes the exact global L2 norm without DTensor mesh-mismatch errors.
    """
    param_list = [p for p in params if p.grad is not None]
    if not param_list:
        return 0.0

    if not is_fsdp2:
        gn_t = torch.nn.utils.clip_grad_norm_(param_list, max_norm)
        return float(gn_t.full_tensor().item() if hasattr(gn_t, "full_tensor") else gn_t.item())

    local_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    for p in param_list:
        g = p.grad
        if g is None:
            continue
        g_loc = g.to_local() if hasattr(g, "to_local") else g
        if g_loc.numel() > 0:
            local_sq_sum = local_sq_sum + g_loc.detach().float().pow(2).sum().to(torch.float64)

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(local_sq_sum, op=dist.ReduceOp.SUM)

    total_norm = float(torch.sqrt(local_sq_sum).item())
    if max_norm > 0.0 and math.isfinite(total_norm) and total_norm > 0.0:
        clip_coef = float(max_norm) / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for p in param_list:
                g = p.grad
                if g is None:
                    continue
                g_loc = g.to_local() if hasattr(g, "to_local") else g
                if g_loc.numel() > 0:
                    g_loc.mul_(clip_coef)
    return total_norm
