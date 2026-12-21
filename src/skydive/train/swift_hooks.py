"""ms-swift 4-Hook Integration for Skydive Full-Duplex Offline-ViT SFT.

Implements the 4 minimal non-invasive hooks specified in blueprint §6.1, §6.2, and §7.1:
- Hook 1: Drop online ``model.visual`` and ``mtp`` at startup + BF16 offline visual feature
  ``masked_scatter`` into ``embed_tokens(input_ids)`` -> ``inputs_embeds`` (+ ``ple_input_ids``).
- Hook 2: Bypass ``get_rope_index`` and pass precomputed ``[4, B, L]`` sparse 3D M-RoPE
  ``position_ids`` straight to ``Qwen3_5TextModel`` / ``Qwen4MoeTextModel``.
- Hook 3: Unreduced float32 cross-entropy multiplied by per-token ``loss_weights``
  (``0.0`` masked, ``0.20`` ONLY on S3 first fork token, ``1.0`` on all other supervised tokens),
  normalized by cross-rank ``all_reduce`` global valid-token count (never local batch mean).
- Hook 4: 8-protocol-token row-only gradient mask on ``embed_tokens`` & ``lm_head``,
  MoE router entropy & max-expert-load logger, and CPU-pinned ``PLE`` embedding wrapper
  for ``Qwen4-35B-A3B`` Tier-B zero-rework readiness.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID
except Exception:  # pragma: no cover - fallback before core-arch lands
    IMAGE_TOKEN_ID = 248056
    VIDEO_TOKEN_ID = 248057


# ---------------------------------------------------------------------------
# Hook 1: Drop online ViT / MTP + Offline BF16 Visual Feature Scatter
# ---------------------------------------------------------------------------


def _unwrap_peft_and_ddp(model: nn.Module) -> nn.Module:
    """Peel DDP/FSDP and PEFT wrappers to locate the underlying HF PreTrainedModel."""
    cur: Any = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
            continue
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            try:
                base = cur.get_base_model()
                if isinstance(base, nn.Module) and base is not cur:
                    cur = base
                    continue
            except Exception:
                pass
        break
    return cur


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _drop_submodule_attr(parent: nn.Module, attr: str) -> int:
    """Remove an nn.Module attribute from parent if present directly in _modules. Returns freed params."""
    if not isinstance(parent, nn.Module):
        return 0
    if attr in parent._modules and parent._modules[attr] is not None:
        sub = parent._modules[attr]
        freed = _count_params(sub)
        parent._modules[attr] = None
        return freed
    return 0


def drop_online_visual_and_mtp(
    model: nn.Module,
    *,
    drop_visual: bool = True,
    drop_mtp: bool = True,
) -> dict[str, Any]:
    """Hook 1a: Drop online ``visual`` (ViT) and ``mtp`` heads at training startup.

    Checks both the top-level model and ``model.model`` (standard HF Qwen3.5 / Qwen4 layout)
    without mutating any language backbone layers.
    """
    base = _unwrap_peft_and_ddp(model)
    containers: list[nn.Module] = [base]
    inner = getattr(base, "model", None)
    if isinstance(inner, nn.Module) and inner is not base:
        containers.append(inner)

    dropped_visual = False
    dropped_mtp = False
    freed_params = 0

    for container in containers:
        if drop_visual:
            for attr in ("visual", "vision_tower", "vision_model"):
                n = _drop_submodule_attr(container, attr)
                if n > 0:
                    dropped_visual = True
                    freed_params += n
        if drop_mtp:
            for attr in ("mtp", "mtp_head", "mtp_layers"):
                n = _drop_submodule_attr(container, attr)
                if n > 0:
                    dropped_mtp = True
                    freed_params += n

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dropped_visual": dropped_visual,
        "dropped_mtp": dropped_mtp,
        "freed_params": freed_params,
    }


def scatter_offline_visual_embeds(
    input_ids: torch.Tensor,
    visual_embeds: torch.Tensor | None,
    embed_tokens: nn.Module | Callable[[torch.Tensor], torch.Tensor],
    *,
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> torch.Tensor:
    """Hook 1b: Scatter cached BF16 visual embeddings into ``embed_tokens(input_ids)``.

    Args:
        input_ids: ``[B, L]`` token IDs.
        visual_embeds: ``[N_vis_total, D_llm]`` cached visual embeddings (or None/empty if 0 visual tokens).
        embed_tokens: Embedding module or callable mapping ``[B, L] -> [B, L, D_llm]``.
        video_token_id: Streaming visual placeholder ID (248057).
        image_token_id: Static single-turn visual placeholder ID (248056).

    Returns:
        ``inputs_embeds`` of shape ``[B, L, D_llm]`` with visual placeholder slots replaced via
        autograd-safe ``masked_scatter``.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must have shape [B, L], got {tuple(input_ids.shape)}")

    inputs_embeds = embed_tokens(input_ids)
    vis_mask = (input_ids == video_token_id) | (input_ids == image_token_id)
    n_vis_slots = int(vis_mask.sum().item())

    if n_vis_slots == 0:
        if visual_embeds is not None and visual_embeds.numel() > 0:
            raise ValueError(
                f"Found 0 visual placeholder tokens in input_ids, but visual_embeds has "
                f"{visual_embeds.shape[0]} rows"
            )
        return inputs_embeds

    if visual_embeds is None:
        raise ValueError(
            f"input_ids contains {n_vis_slots} visual placeholder tokens, but visual_embeds is None"
        )
    if visual_embeds.ndim != 2:
        raise ValueError(
            f"visual_embeds must be 2D [N_vis, D_llm], got {tuple(visual_embeds.shape)}"
        )
    if int(visual_embeds.shape[0]) != n_vis_slots:
        raise ValueError(
            f"Visual placeholder count ({n_vis_slots}) != visual_embeds.shape[0] "
            f"({visual_embeds.shape[0]})"
        )
    if int(visual_embeds.shape[1]) != int(inputs_embeds.shape[-1]):
        raise ValueError(
            f"Hidden dim mismatch: visual_embeds has {visual_embeds.shape[1]}, "
            f"embed_tokens outputs {inputs_embeds.shape[-1]}"
        )

    vis_cast = visual_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    mask_3d = vis_mask.unsqueeze(-1).expand_as(inputs_embeds)
    return inputs_embeds.masked_scatter(mask_3d, vis_cast)


def get_language_backbone_and_embeddings(
    model: nn.Module,
) -> tuple[nn.Module, nn.Module]:
    """Locate ``(text_model, embed_tokens)`` on Qwen3.5 / Qwen4 / mock models."""
    base = _unwrap_peft_and_ddp(model)
    embed_tokens = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None

    # Standard HF Qwen3.5 / Qwen4 hierarchy: ForConditionalGeneration -> model -> language_model
    candidates = [
        getattr(getattr(base, "model", None), "language_model", None),
        getattr(base, "language_model", None),
        getattr(base, "model", None),
        base,
    ]
    text_model = base
    for cand in candidates:
        if isinstance(cand, nn.Module):
            text_model = cand
            break

    if embed_tokens is None:
        for cand in (text_model, getattr(base, "model", None), base):
            if cand is not None and hasattr(cand, "embed_tokens"):
                embed_tokens = cand.embed_tokens
                break

    if embed_tokens is None:
        raise AttributeError(f"Could not locate embed_tokens on model of type {type(base).__name__}")
    return text_model, embed_tokens


# ---------------------------------------------------------------------------
# Hook 2: [4, B, L] Sparse 3D M-RoPE position_ids Passthrough
# ---------------------------------------------------------------------------


class PositionIdsPassthroughHook:
    """Hook 2: Bypass ``get_rope_index`` and guarantee ``[4, B, L]`` ``position_ids`` reach RoPE.

    Installs:
    1. A ``get_rope_index`` override on the VLM wrapper that returns the precomputed ``[4, B, L]``
       ``position_ids`` on prefill and advances an incremental ``[4, B, cur_len]`` cursor on
       cached autoregressive decode steps (so ``model.generate(..., use_cache=True)`` works cleanly).
    2. A forward pre-hook on ``text_model`` that verifies and records every incoming ``position_ids``
       shape so silent overwrites by ``ms-swift`` or HF internals are caught immediately.
    """

    def __init__(self, *, strict_4d: bool = True) -> None:
        self.strict_4d = bool(strict_4d)
        self.passthrough_calls: int = 0
        self.get_rope_index_bypasses: int = 0
        self.incremental_decode_steps: int = 0
        self.last_position_ids_shape: tuple[int, ...] | None = None
        self.last_position_ids_checksum: int | None = None
        self._active_position_ids: torch.Tensor | None = None
        self._active_ple_input_ids: torch.Tensor | None = None
        self._decode_next_1d: torch.Tensor | None = None  # [B]
        self._decode_next_s: torch.Tensor | None = None  # [B]
        self._prefill_consumed: bool = False
        self._step_pos_from_rope: torch.Tensor | None = None
        self._handles: list[Any] = []
        self._patched_rope_owners: list[tuple[Any, str, Any]] = []

    def _init_decode_cursor(self, pos_4d: torch.Tensor) -> None:
        # pos_4d: [4, B, L_prefill]
        if pos_4d.shape[-1] == 0:
            zeros = torch.zeros(pos_4d.shape[1], dtype=pos_4d.dtype, device=pos_4d.device)
            self._decode_next_1d = zeros.clone()
            self._decode_next_s = zeros.clone()
        else:
            self._decode_next_1d = pos_4d[0, :, -1].detach().clone() + 1
            # Advance spatial/temporal cursor past the max coordinate of the final prefill token
            self._decode_next_s = pos_4d[1:, :, -1].detach().max(dim=0).values + 1
        self._prefill_consumed = False
        self._step_pos_from_rope = None

    def _next_incremental_position_ids(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        assert self._decode_next_1d is not None and self._decode_next_s is not None
        next_1d = self._decode_next_1d.to(device=device, dtype=dtype)
        next_s = self._decode_next_s.to(device=device, dtype=dtype)
        if next_1d.shape[0] != batch_size:
            if next_1d.shape[0] == 1:
                next_1d = next_1d.expand(batch_size).clone()
                next_s = next_s.expand(batch_size).clone()
            else:
                raise RuntimeError(
                    f"Batch size mismatch during incremental decode: cursor has B={next_1d.shape[0]}, "
                    f"incoming batch has B={batch_size}"
                )
        offs = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(0)  # [1, cur_len]
        row_1d = next_1d.unsqueeze(1) + offs  # [B, cur_len]
        row_s = next_s.unsqueeze(1) + offs  # [B, cur_len]
        pos_inc = torch.stack([row_1d, row_s, row_s, row_s], dim=0)  # [4, B, cur_len]
        self._decode_next_1d = (next_1d + seq_len).detach()
        self._decode_next_s = (next_s + seq_len).detach()
        self.incremental_decode_steps += 1
        return pos_inc

    @contextlib.contextmanager
    def bind_position_ids(
        self,
        position_ids: torch.Tensor,
        *,
        ple_input_ids: torch.Tensor | None = None,
    ) -> Iterator[None]:
        if position_ids.ndim != 3 or position_ids.shape[0] != 4:
            raise ValueError(
                f"Expected precomputed position_ids of shape [4, B, L], got {tuple(position_ids.shape)}"
            )
        prev_active = self._active_position_ids
        prev_ple = self._active_ple_input_ids
        prev_1d = self._decode_next_1d
        prev_s = self._decode_next_s
        prev_consumed = self._prefill_consumed
        prev_step_rope = self._step_pos_from_rope

        self._active_position_ids = position_ids
        self._active_ple_input_ids = ple_input_ids
        self._init_decode_cursor(position_ids)
        try:
            yield
        finally:
            self._active_position_ids = prev_active
            self._active_ple_input_ids = prev_ple
            self._decode_next_1d = prev_1d
            self._decode_next_s = prev_s
            self._prefill_consumed = prev_consumed
            self._step_pos_from_rope = prev_step_rope

    def _infer_batch_and_seq_len(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[int | None, int | None, torch.device | None]:
        for key in ("inputs_embeds", "input_ids"):
            t = kwargs.get(key)
            if isinstance(t, torch.Tensor) and t.ndim >= 2:
                return int(t.shape[0]), int(t.shape[1]), t.device
        for a in args:
            if isinstance(a, torch.Tensor) and a.ndim >= 2:
                return int(a.shape[0]), int(a.shape[1]), a.device
        pos = kwargs.get("position_ids")
        if isinstance(pos, torch.Tensor):
            if pos.ndim == 3:
                return int(pos.shape[1]), int(pos.shape[2]), pos.device
            if pos.ndim == 2:
                return int(pos.shape[0]), int(pos.shape[1]), pos.device
        return None, None, None

    def _make_text_pre_hook(self) -> Callable[..., Any]:
        def _pre_hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            pos = kwargs.get("position_ids", None)
            in_b, in_l, in_dev = self._infer_batch_and_seq_len(args, kwargs)

            if self._active_position_ids is not None:
                prefill_len = int(self._active_position_ids.shape[-1])
                dev = in_dev or self._active_position_ids.device
                dtype = self._active_position_ids.dtype

                if self._step_pos_from_rope is not None and (
                    in_l is None or int(self._step_pos_from_rope.shape[-1]) == in_l
                ):
                    # Already computed for this exact step inside _bypass_get_rope_index
                    pos = self._step_pos_from_rope
                    kwargs["position_ids"] = pos
                    self._step_pos_from_rope = None
                elif (in_l is None or in_l == prefill_len) and not self._prefill_consumed:
                    # Prefill step: UNCONDITIONALLY inject exact bound [4, B, L_prefill]
                    # (overrides any flat [4, B, L] synthesized by _prepare_position_ids_for_generation!)
                    pos = self._active_position_ids.to(device=dev)
                    kwargs["position_ids"] = pos
                    self._prefill_consumed = True
                elif in_l is not None and in_l != prefill_len:
                    # Incremental cached decode step (e.g. L == 1 during model.generate):
                    # UNCONDITIONALLY advance [4, B, in_l] cursor cleanly (overrides zero rope_deltas!).
                    b_size = in_b if in_b is not None else int(self._active_position_ids.shape[1])
                    pos = self._next_incremental_position_ids(b_size, in_l, dev, dtype)
                    kwargs["position_ids"] = pos
                elif pos is None or pos.ndim != 3:
                    # Repeated prefill call inside the same context (e.g. second forward with same L)
                    pos = self._active_position_ids.to(device=dev)
                    kwargs["position_ids"] = pos

            if pos is not None:
                if self.strict_4d and (pos.ndim != 3 or pos.shape[0] not in (3, 4)):
                    raise RuntimeError(
                        f"Hook 2 violation: text_model received position_ids with shape "
                        f"{tuple(pos.shape)} instead of [4, B, L] (or [3, B, L])!"
                    )
                if in_l is not None and int(pos.shape[-1]) != in_l:
                    raise RuntimeError(
                        f"Hook 2 length mismatch: position_ids has L={pos.shape[-1]} "
                        f"but text_model input has L={in_l}!"
                    )
                self.passthrough_calls += 1
                self.last_position_ids_shape = tuple(int(x) for x in pos.shape)
                self.last_position_ids_checksum = int(pos.detach().to(torch.int64).sum().item())

            # Inject exact ple_input_ids directly at text_model boundary (avoids Qwen4MoeModel
            # reverse_embedding corruption AND duplicate-kwarg TypeError while preserving DDP!).
            if self._active_ple_input_ids is not None and (
                in_l is None or int(self._active_ple_input_ids.shape[-1]) == in_l
            ):
                if "ple_input_ids" in kwargs or hasattr(module, "reverse_embedding"):
                    kwargs["ple_input_ids"] = self._active_ple_input_ids.to(
                        device=in_dev or self._active_ple_input_ids.device
                    )
            return args, kwargs

        return _pre_hook

    def attach(self, model: nn.Module) -> "PositionIdsPassthroughHook":
        base = _unwrap_peft_and_ddp(model)
        text_model, _ = get_language_backbone_and_embeddings(base)

        # Register pre-hook on the language backbone receiving RoPE position_ids
        handle = text_model.register_forward_pre_hook(self._make_text_pre_hook(), with_kwargs=True)
        self._handles.append(handle)

        # Patch Qwen4MoeTextModel.reverse_embedding so bound ple_input_ids bypasses O(L*V) lookup
        hook_self = self
        if hasattr(text_model, "reverse_embedding"):
            orig_rev = getattr(text_model, "reverse_embedding")

            def _bypass_reverse_embedding(inputs_embeds: torch.Tensor, _orig: Any = orig_rev) -> torch.Tensor:
                if (
                    hook_self._active_ple_input_ids is not None
                    and int(hook_self._active_ple_input_ids.shape[-1]) == int(inputs_embeds.shape[1])
                ):
                    return hook_self._active_ple_input_ids.to(device=inputs_embeds.device)
                return _orig(inputs_embeds)

            setattr(text_model, "reverse_embedding", _bypass_reverse_embedding)
            self._patched_rope_owners.append((text_model, "reverse_embedding", orig_rev))

        # Patch get_rope_index on wrapper containers to bypass dense grid assumption
        containers = [base]
        inner = getattr(base, "model", None)
        if isinstance(inner, nn.Module) and inner is not base:
            containers.append(inner)

        for container in containers:
            if hasattr(container, "get_rope_index"):
                orig = getattr(container, "get_rope_index")

                def _bypass_get_rope_index(*args: Any, _orig: Any = orig, **kwargs: Any) -> Any:
                    if hook_self._active_position_ids is not None:
                        hook_self.get_rope_index_bypasses += 1
                        active = hook_self._active_position_ids
                        req_b: int | None = None
                        req_l: int | None = None
                        req_dev = active.device
                        for cand in (
                            kwargs.get("input_ids"),
                            args[0] if args else None,
                            kwargs.get("attention_mask"),
                        ):
                            if isinstance(cand, torch.Tensor) and cand.ndim == 2:
                                req_b, req_l, req_dev = int(cand.shape[0]), int(cand.shape[1]), cand.device
                                break

                        prefill_len = int(active.shape[-1])
                        if req_l is None or (req_l == prefill_len and not hook_self._prefill_consumed):
                            pos = active.to(device=req_dev)
                            hook_self._prefill_consumed = True
                        elif req_l != prefill_len:
                            b_size = req_b if req_b is not None else int(active.shape[1])
                            pos = hook_self._next_incremental_position_ids(
                                b_size, req_l, req_dev, active.dtype
                            )
                        else:
                            pos = active.to(device=req_dev)

                        hook_self._step_pos_from_rope = pos
                        rope_deltas = torch.zeros(
                            (pos.shape[1], 1), dtype=pos.dtype, device=pos.device
                        )
                        return pos, rope_deltas
                    if hook_self.strict_4d:
                        raise RuntimeError(
                            "get_rope_index was called without bound [4, B, L] position_ids! "
                            "Offline sparse M-RoPE requires precomputed position_ids."
                        )
                    return _orig(*args, **kwargs)

                setattr(container, "get_rope_index", _bypass_get_rope_index)
                self._patched_rope_owners.append((container, "get_rope_index", orig))

        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for owner, attr, orig in self._patched_rope_owners:
            setattr(owner, attr, orig)
        self._patched_rope_owners.clear()


# ---------------------------------------------------------------------------
# Hook 3: Per-Token Float loss_weights + Global Valid-Token Denominator
# ---------------------------------------------------------------------------


@dataclass
class WeightedLossOutput:
    """Loss tensor plus detailed calibration diagnostics for S3 vs regular tokens."""

    loss: torch.Tensor
    weighted_loss_sum: float
    local_valid_tokens: float
    global_valid_tokens: float
    s3_fork_token_count: int
    s3_fork_loss_mean: float
    regular_token_count: int
    regular_loss_mean: float


def _all_reduce_scalar(
    value: torch.Tensor,
    *,
    process_group: Any = None,
) -> tuple[torch.Tensor, int]:
    """Sum a scalar tensor across distributed ranks if torch.distributed is initialized."""
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size(group=process_group)
        if world_size > 1:
            reduced = value.detach().clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=process_group)
            return reduced, world_size
    return value.detach().clone(), 1


def compute_weighted_causal_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_weights: torch.Tensor,
    *,
    ignore_index: int = -100,
    global_valid_tokens_override: float | torch.Tensor | None = None,
    distributed_world_size_override: int | None = None,
    process_group: Any = None,
    return_details: bool = False,
) -> torch.Tensor | WeightedLossOutput:
    """Hook 3: Per-token weighted causal LM CE normalized by global valid token count.

    Aligns ``logits[:, :-1, :]`` with target tokens ``input_ids[:, 1:]`` and per-token float32
    weights ``loss_weights[:, 1:]`` (``0.0`` masked, ``0.20`` ONLY on S3 first fork token,
    ``1.0`` on all other supervised tokens).

    Under DDP/FSDP2 where gradients are averaged across ``W`` ranks, each rank returns:
        ``loss_r = W * sum(w_i * ce_i) / all_reduce_sum(count(w_i > 0))``
    so that the cross-rank gradient average equals the exact global valid-token normalized gradient.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be [B, L, V], got {tuple(logits.shape)}")
    if input_ids.shape != logits.shape[:2]:
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} != logits[:2] {tuple(logits.shape[:2])}"
        )
    if loss_weights.shape != input_ids.shape:
        raise ValueError(
            f"loss_weights shape {tuple(loss_weights.shape)} != input_ids shape {tuple(input_ids.shape)}"
        )

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_weights = loss_weights[:, 1:].to(device=logits.device, dtype=torch.float32)

    valid_mask = shift_weights > 0.0
    vocab_size = shift_logits.shape[-1]

    flat_logits = shift_logits.reshape(-1, vocab_size)
    flat_labels = shift_labels.reshape(-1)
    flat_weights = shift_weights.reshape(-1)
    valid_indices = torch.nonzero(valid_mask.reshape(-1), as_tuple=False).squeeze(-1)
    local_valid_tokens = torch.tensor(
        float(valid_indices.numel()), device=logits.device, dtype=torch.float32
    )

    # Compute float32 CE ONLY on valid (weight > 0) positions in bounded chunks so 16K packed
    # sequences with 248K vocab never materialize a 16+ GiB float32 [16384, 248320] tensor!
    chunk_size = 1024
    if valid_indices.numel() == 0:
        weighted_loss_sum = flat_logits[:1, :1].float().sum() * 0.0
        valid_ce_all = torch.empty((0,), device=logits.device, dtype=torch.float32)
        valid_w_all = torch.empty((0,), device=logits.device, dtype=torch.float32)
    else:
        ce_parts: list[torch.Tensor] = []
        w_parts: list[torch.Tensor] = []
        loss_acc: torch.Tensor | None = None
        for start in range(0, int(valid_indices.numel()), chunk_size):
            idx_chunk = valid_indices[start : start + chunk_size]
            logits_chunk = flat_logits.index_select(0, idx_chunk).float()
            labels_chunk = flat_labels.index_select(0, idx_chunk)
            weights_chunk = flat_weights.index_select(0, idx_chunk)
            ce_chunk = F.cross_entropy(
                logits_chunk,
                labels_chunk,
                ignore_index=ignore_index,
                reduction="none",
            )
            term = (ce_chunk * weights_chunk).sum()
            loss_acc = term if loss_acc is None else (loss_acc + term)
            if return_details:
                ce_parts.append(ce_chunk.detach())
                w_parts.append(weights_chunk.detach())
        assert loss_acc is not None
        weighted_loss_sum = loss_acc
        valid_ce_all = torch.cat(ce_parts, dim=0) if ce_parts else torch.empty((0,), device=logits.device)
        valid_w_all = torch.cat(w_parts, dim=0) if w_parts else torch.empty((0,), device=logits.device)

    if global_valid_tokens_override is not None:
        if isinstance(global_valid_tokens_override, torch.Tensor):
            global_valid_tokens = global_valid_tokens_override.to(
                device=logits.device, dtype=torch.float32
            )
        else:
            global_valid_tokens = torch.tensor(
                float(global_valid_tokens_override), device=logits.device, dtype=torch.float32
            )
        world_size = (
            int(distributed_world_size_override)
            if distributed_world_size_override is not None
            else (
                dist.get_world_size(group=process_group)
                if (dist.is_available() and dist.is_initialized())
                else 1
            )
        )
    else:
        global_valid_tokens, world_size = _all_reduce_scalar(
            local_valid_tokens, process_group=process_group
        )
        if distributed_world_size_override is not None:
            world_size = int(distributed_world_size_override)

    denom = torch.clamp(global_valid_tokens, min=1.0)
    # Multiply by world_size so DDP/FSDP2 1/W gradient average recovers exact global denominator
    loss = (weighted_loss_sum * float(world_size)) / denom

    if not return_details:
        return loss

    with torch.no_grad():
        s3_mask = valid_w_all < 0.999
        reg_mask = valid_w_all >= 0.999
        s3_cnt = int(s3_mask.sum().item())
        reg_cnt = int(reg_mask.sum().item())
        s3_mean = float(valid_ce_all[s3_mask].mean().item()) if s3_cnt > 0 else 0.0
        reg_mean = float(valid_ce_all[reg_mask].mean().item()) if reg_cnt > 0 else 0.0

    return WeightedLossOutput(
        loss=loss,
        weighted_loss_sum=float(weighted_loss_sum.detach().item()),
        local_valid_tokens=float(local_valid_tokens.detach().item()),
        global_valid_tokens=float(global_valid_tokens.detach().item()),
        s3_fork_token_count=s3_cnt,
        s3_fork_loss_mean=s3_mean,
        regular_token_count=reg_cnt,
        regular_loss_mean=reg_mean,
    )


# ---------------------------------------------------------------------------
# Hook 4a: 8-Protocol-Token Embedding / LM-Head Gradient Mask
# ---------------------------------------------------------------------------


class ProtocolTokenGradMaskHook:
    """Hook 4a: Zeroes all embedding and lm_head gradient rows EXCEPT the 8 protocol tokens.

    Intended for Tier-B MoE + LoRA mode (``Qwen3.5-35B-A3B`` / ``Qwen4-35B-A3B``) where the base
    weights are frozen in FP8/BF16 and only the 8 tail protocol token rows are updated.
    """

    def __init__(self, protocol_token_ids: Sequence[int]) -> None:
        unique_ids = sorted({int(tid) for tid in protocol_token_ids})
        if not unique_ids:
            raise ValueError("protocol_token_ids must be non-empty")
        self.protocol_token_ids = unique_ids
        self._handles: list[Any] = []
        self._attached_params: list[str] = []

    def _make_row_mask_hook(self) -> Callable[[torch.Tensor], torch.Tensor]:
        ids_list = list(self.protocol_token_ids)

        def _grad_hook(grad: torch.Tensor) -> torch.Tensor:
            if grad is None or grad.ndim < 2:
                return grad
            idx = torch.tensor(ids_list, dtype=torch.long, device=grad.device)
            masked = torch.zeros_like(grad)
            masked.index_copy_(0, idx, grad.index_select(0, idx))
            return masked

        return _grad_hook

    def attach(self, model: nn.Module, *, unfreeze_targets: bool = True) -> "ProtocolTokenGradMaskHook":
        base = _unwrap_peft_and_ddp(model)
        targets: list[tuple[str, nn.Parameter]] = []

        in_emb = base.get_input_embeddings() if hasattr(base, "get_input_embeddings") else None
        if in_emb is not None and hasattr(in_emb, "weight") and isinstance(in_emb.weight, nn.Parameter):
            targets.append(("embed_tokens.weight", in_emb.weight))

        out_emb = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
        if (
            out_emb is not None
            and hasattr(out_emb, "weight")
            and isinstance(out_emb.weight, nn.Parameter)
        ):
            # Avoid double-registering if weights happen to be tied
            if not any(out_emb.weight is p for _, p in targets):
                targets.append(("lm_head.weight", out_emb.weight))

        if not targets:
            raise AttributeError("Could not find embed_tokens or lm_head weights to attach grad mask")

        for name, param in targets:
            if unfreeze_targets:
                param.requires_grad_(True)
            handle = param.register_hook(self._make_row_mask_hook())
            self._handles.append(handle)
            self._attached_params.append(name)

        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached_params.clear()


# ---------------------------------------------------------------------------
# Hook 4b: MoE Router Entropy & Max-Expert-Load Logger
# ---------------------------------------------------------------------------


@dataclass
class RouterLayerStats:
    layer_name: str
    num_experts: int
    top_k: int
    entropy_sum: float = 0.0
    norm_entropy_sum: float = 0.0
    max_load_max: float = 0.0
    max_load_sum: float = 0.0
    steps: int = 0
    expert_counts: torch.Tensor | None = None

    def update(self, router_logits: torch.Tensor, top_k: int) -> None:
        with torch.no_grad():
            logits_2d = router_logits.detach().reshape(-1, router_logits.shape[-1]).float()
            n_tokens, n_experts = logits_2d.shape
            if n_tokens == 0 or n_experts <= 1:
                return
            probs = F.softmax(logits_2d, dim=-1)
            log_probs = torch.log(torch.clamp(probs, min=1e-12))
            token_entropy = -(probs * log_probs).sum(dim=-1).mean().item()
            norm_entropy = token_entropy / math.log(n_experts)

            k = min(top_k, n_experts)
            top_indices = torch.topk(probs, k=k, dim=-1).indices.reshape(-1)
            counts = torch.bincount(top_indices, minlength=n_experts).float()
            load_frac = counts / float(n_tokens * k)
            max_load = float(load_frac.max().item())

            self.entropy_sum += float(token_entropy)
            self.norm_entropy_sum += float(norm_entropy)
            self.max_load_sum += max_load
            self.max_load_max = max(self.max_load_max, max_load)
            self.steps += 1
            cpu_counts = counts.cpu()
            self.expert_counts = (
                cpu_counts if self.expert_counts is None else (self.expert_counts + cpu_counts)
            )


class RouterEntropyMonitor:
    """Hook 4b: Logs per-layer MoE router distribution entropy and max-expert-load ratio.

    Detects expert routing collapse early when training LoRA on frozen MoE models
    (``Qwen3.5-35B-A3B`` / ``Qwen4-35B-A3B``) per blueprint §6.2.
    """

    def __init__(
        self,
        *,
        top_k: int = 8,
        collapse_max_load_multiplier: float = 5.0,
    ) -> None:
        self.top_k = int(top_k)
        self.collapse_max_load_multiplier = float(collapse_max_load_multiplier)
        self._handles: list[Any] = []
        self._stats: dict[str, RouterLayerStats] = {}

    def _extract_router_logits(self, output: Any) -> torch.Tensor | None:
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, (tuple, list)) and output:
            for item in output:
                if isinstance(item, torch.Tensor) and item.ndim >= 2:
                    return item
        return None

    def attach(
        self,
        model: nn.Module,
        *,
        router_modules: dict[str, nn.Module] | None = None,
    ) -> "RouterEntropyMonitor":
        base = _unwrap_peft_and_ddp(model)
        if router_modules is None:
            router_modules = {}
            for name, mod in base.named_modules():
                # Match standard Qwen3.5-MoE / Qwen4-MoE router linear modules (mlp.gate / router)
                lname = name.lower()
                is_router_name = (
                    lname.endswith(".mlp.gate")
                    or lname.endswith(".moe.gate")
                    or lname.endswith(".router")
                )
                is_router_mod = (
                    (isinstance(mod, nn.Linear) and mod.out_features >= 4)
                    or ("router" in type(mod).__name__.lower() and hasattr(mod, "weight"))
                )
                if is_router_name and is_router_mod:
                    router_modules[name] = mod

        for name, mod in router_modules.items():
            n_experts = getattr(mod, "out_features", 0)
            if n_experts <= 0 and hasattr(mod, "num_experts"):
                n_experts = int(getattr(mod, "num_experts"))
            elif n_experts <= 0 and hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
                n_experts = int(mod.weight.shape[0])
            self._stats[name] = RouterLayerStats(
                layer_name=name,
                num_experts=int(n_experts),
                top_k=self.top_k,
            )

            def _make_hook(layer_key: str) -> Callable[..., None]:
                def _fwd_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    logits = self._extract_router_logits(out)
                    if logits is None:
                        return
                    st = self._stats[layer_key]
                    if st.num_experts <= 0:
                        st.num_experts = int(logits.shape[-1])
                    st.update(logits, top_k=self.top_k)

                return _fwd_hook

            self._handles.append(mod.register_forward_hook(_make_hook(name)))
        return self

    def get_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        entropies: list[float] = []
        norm_entropies: list[float] = []
        max_loads: list[float] = []
        collapse_layers = 0

        for name, st in self._stats.items():
            if st.steps == 0:
                continue
            mean_ent = st.entropy_sum / st.steps
            mean_norm_ent = st.norm_entropy_sum / st.steps
            mean_max_load = st.max_load_sum / st.steps
            entropies.append(mean_ent)
            norm_entropies.append(mean_norm_ent)
            max_loads.append(mean_max_load)
            uniform_load = 1.0 / max(1, st.num_experts)
            if mean_max_load > self.collapse_max_load_multiplier * uniform_load:
                collapse_layers += 1
            safe_key = name.replace(".", "_")
            metrics[f"router/{safe_key}/entropy"] = mean_ent
            metrics[f"router/{safe_key}/norm_entropy"] = mean_norm_ent
            metrics[f"router/{safe_key}/max_expert_load"] = mean_max_load

        if entropies:
            metrics["router/mean_entropy"] = sum(entropies) / len(entropies)
            metrics["router/mean_norm_entropy"] = sum(norm_entropies) / len(norm_entropies)
            metrics["router/max_expert_load_mean"] = sum(max_loads) / len(max_loads)
            metrics["router/max_expert_load_worst"] = max(max_loads)
            metrics["router/collapse_alert_layers"] = float(collapse_layers)
        return metrics

    def reset(self) -> None:
        for st in self._stats.values():
            st.entropy_sum = 0.0
            st.norm_entropy_sum = 0.0
            st.max_load_max = 0.0
            st.max_load_sum = 0.0
            st.steps = 0
            st.expert_counts = None

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Hook 4c: CPU-Pinned Frozen PLE Lookup Wrapper (Qwen4-35B-A3B Tier B)
# ---------------------------------------------------------------------------


class CpuPinnedPLEWrapper(nn.Module):
    """Hook 4c: Keeps Qwen4's 20.5B (41 GB BF16) frozen PLE table in CPU pinned memory.

    Performs per-batch embedding lookup on CPU and asynchronously transfers only the active
    batch's PLE vectors (e.g., ~134 MB for 32K tokens) to the target GPU device before Layer 2.
    """

    def __init__(
        self,
        ple_embedding: nn.Embedding,
        *,
        pin_memory: bool = True,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(ple_embedding.num_embeddings)
        self.embedding_dim = int(ple_embedding.embedding_dim)
        self.padding_idx = ple_embedding.padding_idx
        self.target_dtype = target_dtype

        cpu_weight = ple_embedding.weight.detach().to(device="cpu").contiguous()
        if pin_memory and torch.cuda.is_available():
            cpu_weight = cpu_weight.pin_memory()
        # Register as non-persistent buffer (or frozen Parameter on CPU) so model.to(cuda)
        # does NOT pull 41 GB back onto GPU VRAM!
        self._cpu_weight: torch.Tensor = cpu_weight
        self._pinned: bool = bool(cpu_weight.is_pinned()) if torch.cuda.is_available() else False
        self._prefetched: torch.Tensor | None = None
        self._prefetch_stream: Any = (
            torch.cuda.Stream() if torch.cuda.is_available() else None
        )

    @property
    def weight(self) -> torch.Tensor:
        return self._cpu_weight

    @property
    def is_pinned(self) -> bool:
        return self._pinned

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "CpuPinnedPLEWrapper":
        # Override _apply so calling model.to("cuda") keeps _cpu_weight strictly on CPU!
        return self

    def lookup_cpu(self, ple_input_ids: torch.Tensor) -> torch.Tensor:
        cpu_ids = ple_input_ids.detach().to(device="cpu", dtype=torch.long)
        out = F.embedding(cpu_ids, self._cpu_weight, padding_idx=self.padding_idx)
        return out

    def prefetch(
        self,
        ple_input_ids: torch.Tensor,
        target_device: torch.device | str,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        """Asynchronously kick off CPU->GPU PLE transfer ahead of Layer 2."""
        dev = torch.device(target_device)
        dtype = target_dtype or self.target_dtype or self._cpu_weight.dtype
        cpu_out = self.lookup_cpu(ple_input_ids)
        if dev.type == "cuda" and self._prefetch_stream is not None:
            if not cpu_out.is_pinned():
                cpu_out = cpu_out.pin_memory()
            with torch.cuda.stream(self._prefetch_stream):
                self._prefetched = cpu_out.to(device=dev, dtype=dtype, non_blocking=True)
        else:
            self._prefetched = cpu_out.to(device=dev, dtype=dtype)

    def forward(
        self,
        ple_input_ids: torch.Tensor,
        *,
        target_device: torch.device | str | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self._prefetched is not None:
            if self._prefetch_stream is not None and torch.cuda.is_available():
                torch.cuda.current_stream().wait_stream(self._prefetch_stream)
            out = self._prefetched
            self._prefetched = None
            return out

        dev = torch.device(target_device) if target_device is not None else ple_input_ids.device
        dtype = target_dtype or self.target_dtype or self._cpu_weight.dtype
        cpu_out = self.lookup_cpu(ple_input_ids)
        if dev.type == "cuda":
            if not cpu_out.is_pinned():
                cpu_out = cpu_out.pin_memory()
            return cpu_out.to(device=dev, dtype=dtype, non_blocking=True)
        return cpu_out.to(device=dev, dtype=dtype)


def offload_ple_to_cpu_pinned(
    model: nn.Module,
    *,
    ple_attr_candidates: Sequence[str] = (
        "ngram_embedding",
        "ple_embed_tokens",
        "per_layer_embed_tokens",
        "embed_tokens_per_layer",
        "ple_embeddings",
    ),
    pin_memory: bool = True,
) -> list[str]:
    """Locate and replace frozen Qwen4 PLE nn.Embedding table(s) with CpuPinnedPLEWrapper."""
    base = _unwrap_peft_and_ddp(model)
    replaced: list[str] = []
    for parent_name, parent in list(base.named_modules()):
        for attr in ple_attr_candidates:
            if attr in parent._modules and isinstance(parent._modules[attr], nn.Embedding):
                wrapper = CpuPinnedPLEWrapper(parent._modules[attr], pin_memory=pin_memory)
                parent._modules[attr] = wrapper
                full_name = f"{parent_name}.{attr}" if parent_name else attr
                replaced.append(full_name)
    return replaced


# ---------------------------------------------------------------------------
# Unified Offline-ViT Forward Wrapper combining Hooks 1-4
# ---------------------------------------------------------------------------


@dataclass
class SkydiveHooksBundle:
    """Container holding all attached hook handles for lifecycle management & telemetry."""

    drop_report: dict[str, Any]
    position_hook: PositionIdsPassthroughHook
    grad_mask_hook: ProtocolTokenGradMaskHook | None = None
    router_monitor: RouterEntropyMonitor | None = None
    offloaded_ple_modules: list[str] = field(default_factory=list)

    def remove_all(self) -> None:
        self.position_hook.remove()
        if self.grad_mask_hook is not None:
            self.grad_mask_hook.remove()
        if self.router_monitor is not None:
            self.router_monitor.remove()


def attach_skydive_hooks(
    model: nn.Module,
    *,
    drop_visual: bool = True,
    drop_mtp: bool = True,
    strict_4d_position_ids: bool = True,
    protocol_token_ids_for_grad_mask: Sequence[int] | None = None,
    monitor_router_entropy: bool = False,
    router_top_k: int = 8,
    offload_ple: bool = False,
) -> SkydiveHooksBundle:
    """Attach all enabled Skydive ms-swift SFT hooks to a Qwen3.5 or Qwen4 model."""
    drop_report = drop_online_visual_and_mtp(
        model, drop_visual=drop_visual, drop_mtp=drop_mtp
    )
    pos_hook = PositionIdsPassthroughHook(strict_4d=strict_4d_position_ids).attach(model)

    grad_hook: ProtocolTokenGradMaskHook | None = None
    if protocol_token_ids_for_grad_mask is not None:
        grad_hook = ProtocolTokenGradMaskHook(protocol_token_ids_for_grad_mask).attach(model)

    router_mon: RouterEntropyMonitor | None = None
    if monitor_router_entropy:
        router_mon = RouterEntropyMonitor(top_k=router_top_k).attach(model)

    ple_modules: list[str] = []
    if offload_ple:
        ple_modules = offload_ple_to_cpu_pinned(model)

    return SkydiveHooksBundle(
        drop_report=drop_report,
        position_hook=pos_hook,
        grad_mask_hook=grad_hook,
        router_monitor=router_mon,
        offloaded_ple_modules=ple_modules,
    )


def forward_with_offline_visual_hooks(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    position_hook: PositionIdsPassthroughHook | None = None,
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
    pass_ple_input_ids: bool | None = None,
    return_loss_details: bool = False,
) -> tuple[Any, torch.Tensor | WeightedLossOutput]:
    """Execute one training forward + Hook 3 weighted loss step using offline visual embeds.

    Expects batch keys produced by ``SkydiveOfflineCollator``:
    - ``input_ids``: ``[B, L]``
    - ``visual_embeds``: ``[N_vis_total, D_llm]`` (BF16)
    - ``position_ids``: ``[4, B, L]``
    - ``loss_weights``: ``[B, L]`` (float32)
    - ``ple_input_ids``: ``[B, L]`` (optional, passed to Qwen4)
    - ``attention_mask``: ``[B, L]`` (optional)
    - ``cu_seqlens`` / ``max_seqlen`` (optional, for varlen FA-2 / fla)
    """
    input_ids: torch.Tensor = batch["input_ids"]
    visual_embeds: torch.Tensor | None = batch.get("visual_embeds", None)
    position_ids: torch.Tensor = batch["position_ids"]
    loss_weights: torch.Tensor = batch["loss_weights"]
    ple_input_ids: torch.Tensor | None = batch.get("ple_input_ids", None)

    text_model, embed_tokens = get_language_backbone_and_embeddings(model)
    inputs_embeds = scatter_offline_visual_embeds(
        input_ids=input_ids,
        visual_embeds=visual_embeds,
        embed_tokens=embed_tokens,
        video_token_id=video_token_id,
        image_token_id=image_token_id,
    )

    fwd_kwargs: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "position_ids": position_ids,
        "use_cache": False,
    }
    if batch.get("attention_mask") is not None:
        fwd_kwargs["attention_mask"] = batch["attention_mask"]
    if batch.get("cu_seqlens") is not None:
        base = _unwrap_peft_and_ddp(model)
        import inspect

        sig = inspect.signature(base.forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        cu = batch["cu_seqlens"]
        if "cu_seqlens" in params:
            fwd_kwargs["cu_seqlens"] = cu
        elif has_var_kw and int(input_ids.shape[0]) == 1 and int(cu.numel()) > 2:
            # HF transformers 5.26+ Qwen3_5GatedDeltaNet / packed varlen uses cu_seq_lens_q
            fwd_kwargs["cu_seq_lens_q"] = cu
            fwd_kwargs["cu_seq_lens_k"] = cu
            if batch.get("max_seqlen") is not None:
                fwd_kwargs["max_length_q"] = int(batch["max_seqlen"])
                fwd_kwargs["max_length_k"] = int(batch["max_seqlen"])
        if "max_seqlen" in params and batch.get("max_seqlen") is not None:
            fwd_kwargs["max_seqlen"] = batch["max_seqlen"]

    # Pass ple_input_ids cleanly:
    # - If top-level wrapper explicitly declares `ple_input_ids`, pass it as kwarg.
    # - Otherwise (e.g., Qwen4MoeForConditionalGeneration where Qwen4MoeModel calls reverse_embedding
    #   and forwards `ple_input_ids=...` internally), bind it via PositionIdsPassthroughHook so
    #   reverse_embedding returns exact ple_input_ids in O(1) without duplicate-kwarg TypeError!
    bind_ple: torch.Tensor | None = None
    if ple_input_ids is not None:
        base = _unwrap_peft_and_ddp(model)
        import inspect

        base_params = inspect.signature(base.forward).parameters
        text_params = inspect.signature(text_model.forward).parameters
        if pass_ple_input_ids is True and "ple_input_ids" in base_params:
            fwd_kwargs["ple_input_ids"] = ple_input_ids
        elif pass_ple_input_ids is False:
            bind_ple = None
        elif "ple_input_ids" in base_params:
            fwd_kwargs["ple_input_ids"] = ple_input_ids
        elif "ple_input_ids" in text_params or pass_ple_input_ids is True:
            bind_ple = ple_input_ids

    ctx = (
        position_hook.bind_position_ids(position_ids, ple_input_ids=bind_ple)
        if position_hook is not None
        else contextlib.nullcontext()
    )
    with ctx:
        outputs = model(**fwd_kwargs)

    logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
    loss_out = compute_weighted_causal_lm_loss(
        logits=logits,
        input_ids=input_ids,
        loss_weights=loss_weights,
        return_details=return_loss_details,
    )
    return outputs, loss_out
