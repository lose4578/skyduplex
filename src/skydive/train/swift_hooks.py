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
import os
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
        self._active_attention_mask_dict: dict[str, Any] | None = None
        self._active_seq_idx: torch.Tensor | None = None
        self._text_accepts_seq_idx: bool = False
        self._text_accepts_mask_dict: bool = False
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
        attention_mask_dict: dict[str, Any] | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> Iterator[None]:
        if position_ids.ndim != 3 or position_ids.shape[0] != 4:
            raise ValueError(
                f"Expected precomputed position_ids of shape [4, B, L], got {tuple(position_ids.shape)}"
            )
        prev_active = self._active_position_ids
        prev_ple = self._active_ple_input_ids
        prev_mask_dict = self._active_attention_mask_dict
        prev_seq_idx = self._active_seq_idx
        prev_1d = self._decode_next_1d
        prev_s = self._decode_next_s
        prev_consumed = self._prefill_consumed
        prev_step_rope = self._step_pos_from_rope

        self._active_position_ids = position_ids
        self._active_ple_input_ids = ple_input_ids
        self._active_attention_mask_dict = attention_mask_dict
        self._active_seq_idx = seq_idx
        self._init_decode_cursor(position_ids)
        try:
            yield
        finally:
            self._active_position_ids = prev_active
            self._active_ple_input_ids = prev_ple
            self._active_attention_mask_dict = prev_mask_dict
            self._active_seq_idx = prev_seq_idx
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

            # P0-2 / P0-13: Inject exact 4D block-causal attention_mask dict and seq_idx at
            # text_model boundary so full_attention (SDPA/eager), linear_attention causal_conv1d,
            # and Qwen4 PLE n-gram hashing are 100% isolated across packed sub-sequences.
            if (
                self._active_attention_mask_dict is not None
                and self._text_accepts_mask_dict
                and (
                    in_l is None
                    or (
                        self._active_position_ids is not None
                        and int(self._active_position_ids.shape[-1]) == in_l
                    )
                )
            ):
                kwargs["attention_mask"] = self._active_attention_mask_dict
            if (
                self._active_seq_idx is not None
                and self._text_accepts_seq_idx
                and (in_l is None or int(self._active_seq_idx.shape[-1]) == in_l)
            ):
                kwargs["seq_idx"] = self._active_seq_idx.to(
                    device=in_dev or self._active_seq_idx.device, dtype=torch.int32
                )
            return args, kwargs

        return _pre_hook

    def attach(self, model: nn.Module) -> "PositionIdsPassthroughHook":
        import inspect

        base = _unwrap_peft_and_ddp(model)
        text_model, _ = get_language_backbone_and_embeddings(base)

        try:
            tm_params = inspect.signature(text_model.forward).parameters
            self._text_accepts_seq_idx = ("seq_idx" in tm_params) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in tm_params.values()
            )
        except (TypeError, ValueError):
            self._text_accepts_seq_idx = False
        self._text_accepts_mask_dict = hasattr(getattr(text_model, "config", None), "layer_types")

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

        # P0-13 Qwen4 PLE packed dilated causal conv1d:
        # CUDA `causal_conv1d` only supports `dilation == 1`, while Qwen4MoeTextPLELayer uses
        # `dilation = ngram_size = 2` and fails in transformers' hub_kernels.py when `seq_idx`
        # is passed. Patch `_short_conv` to execute exact out-of-place seq_idx-masked dilated
        # depthwise causal conv1d whenever `seq_idx` is provided during packed training (cache=None).
        for mod in base.modules():
            if (
                hasattr(mod, "_short_conv")
                and callable(getattr(mod, "_short_conv"))
                and hasattr(mod, "conv1d")
                and isinstance(mod.conv1d, nn.Conv1d)
                and int(mod.conv1d.dilation[0]) > 1
            ):
                orig_short_conv = mod._short_conv

                def _packed_short_conv(
                    hidden_states: torch.Tensor,
                    cache: Any = None,
                    *,
                    _mod: nn.Module = mod,
                    _orig: Callable[..., torch.Tensor] = orig_short_conv,
                    **kwargs: Any,
                ) -> torch.Tensor:
                    seq_idx = kwargs.get("seq_idx")
                    if seq_idx is None or cache is not None:
                        return _orig(hidden_states, cache, **kwargs)
                    weight = _mod.conv1d.weight.squeeze(1)
                    dilation = int(_mod.conv1d.dilation[0])
                    out = packed_dilated_causal_conv1d(
                        hidden_states.transpose(1, 2),
                        weight=weight,
                        bias=_mod.conv1d.bias,
                        dilation=dilation,
                        seq_idx=seq_idx,
                        activation="silu",
                    )
                    return out.transpose(1, 2)

                setattr(mod, "_short_conv", _packed_short_conv)
                self._patched_rope_owners.append((mod, "_short_conv", orig_short_conv))

        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for owner, attr, orig in self._patched_rope_owners:
            setattr(owner, attr, orig)
        self._patched_rope_owners.clear()


def packed_dilated_causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    dilation: int = 1,
    seq_idx: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> torch.Tensor:
    """Exact out-of-place packed-isolated causal depthwise 1D convolution for ANY dilation >= 1.

    Used by Qwen4 PLE (`dilation=ngram_size=2`) where CUDA `causal_conv1d` does not support
    `dilation > 1`. Masks every causal tap `t - lag` where `seq_idx[:, t - lag] != seq_idx[:, t]`
    to zero, giving 0.0 cross-segment leakage and bit-exact equivalence to `F.conv1d` per segment.
    """
    _, _, seq_len = hidden_states.shape
    x_w = hidden_states.to(weight.dtype)
    k_size = int(weight.shape[-1])
    out = x_w * weight[:, k_size - 1].view(1, -1, 1)
    for k in range(k_size - 1):
        lag = (k_size - 1 - k) * int(dilation)
        if lag >= seq_len:
            continue
        w_k = weight[:, k].view(1, -1, 1)
        x_prev = x_w[:, :, :-lag]
        if seq_idx is not None:
            same_seg = (seq_idx[:, lag:] == seq_idx[:, :-lag]).unsqueeze(1).to(x_w.dtype)
            x_prev = x_prev * same_seg
        out = out + F.pad(x_prev * w_k, (lag, 0))
    if bias is not None:
        out = out + bias.to(weight.dtype).view(1, -1, 1)
    if activation == "silu":
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported packed_dilated_causal_conv1d activation: {activation!r}")
    return out.to(hidden_states.dtype)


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
    s3_fork_mask: torch.Tensor | None = None,
    sparse_valid_mask: torch.Tensor | None = None,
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

    When ``sparse_valid_mask`` is supplied (2D bool ``[B, L]`` passed as ``logits_to_keep`` to
    HF ``ForConditionalGeneration``), ``logits`` has pre-sliced shape ``[N_valid, V]`` (or
    ``[1, V]`` when ``N_valid == 0``), avoiding materializing an 8+ GiB ``[1, 16384, 248320]``
    logits tensor while producing bit-exact identical loss and gradients!

    Under DDP/FSDP2 where gradients are averaged across ``W`` ranks, each rank returns:
        ``loss_r = W * sum(w_i * ce_i) / all_reduce_sum(count(w_i > 0))``
    so that the cross-rank gradient average equals the exact global valid-token normalized gradient.
    """
    shift_labels = input_ids[:, 1:]
    shift_weights = loss_weights[:, 1:].to(device=logits.device, dtype=torch.float32)
    valid_mask = shift_weights > 0.0
    chunk_size = 1024

    if sparse_valid_mask is not None:
        if logits.ndim != 2:
            raise ValueError(
                f"sparse_valid_mask requires 2D pre-sliced logits [N_kept, V], got {tuple(logits.shape)}"
            )
        valid_indices = torch.nonzero(valid_mask.reshape(-1), as_tuple=False).squeeze(-1)
        n_valid = int(valid_indices.numel())
        local_valid_tokens = torch.tensor(float(n_valid), device=logits.device, dtype=torch.float32)
        if n_valid == 0:
            weighted_loss_sum = logits[:1, :1].float().sum() * 0.0
            valid_ce_all = torch.empty((0,), device=logits.device, dtype=torch.float32)
            valid_w_all = torch.empty((0,), device=logits.device, dtype=torch.float32)
        else:
            if int(logits.shape[0]) != n_valid:
                raise ValueError(
                    f"Sparse logits row count ({int(logits.shape[0])}) != valid token count ({n_valid})"
                )
            flat_labels = shift_labels.reshape(-1).index_select(0, valid_indices)
            flat_weights = shift_weights.reshape(-1).index_select(0, valid_indices)
            ce_parts: list[torch.Tensor] = []
            w_parts: list[torch.Tensor] = []
            loss_acc: torch.Tensor | None = None
            for start in range(0, n_valid, chunk_size):
                end = min(start + chunk_size, n_valid)
                ce_chunk = F.cross_entropy(
                    logits[start:end].float(),
                    flat_labels[start:end],
                    ignore_index=ignore_index,
                    reduction="none",
                )
                w_chunk = flat_weights[start:end]
                term = (ce_chunk * w_chunk).sum()
                loss_acc = term if loss_acc is None else (loss_acc + term)
                if return_details:
                    ce_parts.append(ce_chunk.detach())
                    w_parts.append(w_chunk.detach())
            assert loss_acc is not None
            weighted_loss_sum = loss_acc
            valid_ce_all = torch.cat(ce_parts, dim=0) if ce_parts else torch.empty((0,), device=logits.device)
            valid_w_all = torch.cat(w_parts, dim=0) if w_parts else torch.empty((0,), device=logits.device)
    else:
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
        if valid_indices.numel() == 0:
            weighted_loss_sum = flat_logits[:1, :1].float().sum() * 0.0
            valid_ce_all = torch.empty((0,), device=logits.device, dtype=torch.float32)
            valid_w_all = torch.empty((0,), device=logits.device, dtype=torch.float32)
        else:
            ce_parts = []
            w_parts = []
            loss_acc = None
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
        if s3_fork_mask is not None and valid_indices.numel() > 0:
            shift_s3 = s3_fork_mask[:, 1:].to(device=logits.device, dtype=torch.bool).reshape(-1)
            s3_mask = shift_s3.index_select(0, valid_indices)
            reg_mask = ~s3_mask
        else:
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
    load_norm_entropy_sum: float = 0.0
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
            # Post-topk realized routing load entropy catches hard-routed dead-expert collapse
            # even when pre-topk softmax logits stay near-uniform (e.g. +0.01 vs 0.0).
            nz = load_frac > 0
            load_entropy = float(-(load_frac[nz] * torch.log(load_frac[nz])).sum().item())
            load_norm_entropy = load_entropy / math.log(n_experts)

            self.entropy_sum += float(token_entropy)
            self.norm_entropy_sum += float(norm_entropy)
            self.load_norm_entropy_sum += float(load_norm_entropy)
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
        collapse_min_norm_entropy: float = 0.70,
        collapse_entropy_gate: float = 0.85,
    ) -> None:
        self.top_k = int(top_k)
        self.collapse_max_load_multiplier = float(collapse_max_load_multiplier)
        self.collapse_min_norm_entropy = float(collapse_min_norm_entropy)
        self.collapse_entropy_gate = float(collapse_entropy_gate)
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
            mean_load_norm_ent = st.load_norm_entropy_sum / st.steps
            effective_norm_ent = min(mean_norm_ent, mean_load_norm_ent)
            mean_max_load = st.max_load_sum / st.steps
            entropies.append(mean_ent)
            norm_entropies.append(mean_norm_ent)
            max_loads.append(mean_max_load)
            uniform_load = 1.0 / max(1, st.num_experts)
            # True MoE collapse: either pre-topk OR realized post-topk load normalized entropy
            # drops below floor (< 0.70), OR a single expert exceeds collapse_max_load_multiplier *
            # uniform while effective entropy is degraded (< 0.85). Prevents false positives on
            # healthy 256-expert top-8 MoEs while reliably catching dead-expert collapse!
            if (effective_norm_ent < self.collapse_min_norm_entropy) or (
                mean_max_load > self.collapse_max_load_multiplier * uniform_load
                and effective_norm_ent < self.collapse_entropy_gate
            ):
                collapse_layers += 1
            safe_key = name.replace(".", "_")
            metrics[f"router/{safe_key}/entropy"] = mean_ent
            metrics[f"router/{safe_key}/norm_entropy"] = mean_norm_ent
            metrics[f"router/{safe_key}/load_norm_entropy"] = mean_load_norm_ent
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
            st.load_norm_entropy_sum = 0.0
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
    """Hook 4c: Keeps Qwen4's 20.5B (41 GB BF16) frozen PLE table on CPU (shared read-only mmap).

    To avoid multiplying 41 GB x 8 ranks = 328 GB of unswappable pinned RAM per node, the 41 GB
    table itself is NEVER pinned by default (`pin_table=False`) and can be backed by ONE shared
    read-only OS mmap file across all local ranks. Only the tiny per-batch lookup output (~134 MB)
    is pinned and asynchronously transferred to GPU ahead of Layer 2.
    """

    def __init__(
        self,
        ple_embedding: nn.Embedding,
        *,
        pin_memory: bool = False,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(ple_embedding.num_embeddings)
        self.embedding_dim = int(ple_embedding.embedding_dim)
        self.padding_idx = ple_embedding.padding_idx
        self.target_dtype = target_dtype

        src_w = ple_embedding.weight.detach()
        if src_w.device.type == "meta":
            cpu_weight = torch.empty((0, self.embedding_dim), dtype=src_w.dtype, device="cpu")
        else:
            cpu_weight = src_w.to(device="cpu").contiguous()
        if pin_memory and cpu_weight.numel() > 0 and torch.cuda.is_available():
            cpu_weight = cpu_weight.pin_memory()
        # Plain Python attribute (NOT nn.Parameter or buffer) so FSDP2 / model.to(cuda)
        # never shards or moves the 41 GB frozen PLE table onto GPU VRAM!
        self._cpu_weight: torch.Tensor = cpu_weight
        self._pinned: bool = bool(cpu_weight.is_pinned()) if (cpu_weight.numel() > 0 and torch.cuda.is_available()) else False
        self._mmap_path: str | None = None
        self._prefetched: torch.Tensor | None = None
        self._prefetch_stream: Any = (
            torch.cuda.Stream() if torch.cuda.is_available() else None
        )

    def bind_shared_mmap(self, bin_path: str | os.PathLike[str], dtype: torch.dtype) -> None:
        """Bind `_cpu_weight` to a read-only OS-shared mmap file (`0 GB` private RSS per rank!)."""
        numel = self.num_embeddings * self.embedding_dim
        flat = torch.from_file(str(bin_path), shared=False, size=numel, dtype=dtype)
        self._cpu_weight = flat.view(self.num_embeddings, self.embedding_dim)
        self._pinned = False
        self._mmap_path = str(bin_path)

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
    pin_memory: bool = False,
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


def collect_cpu_pinned_ple_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return `{mod_name.weight: cpu_weight}` for every CpuPinnedPLEWrapper so checkpoints stay self-contained."""
    base = _unwrap_peft_and_ddp(model)
    out: dict[str, torch.Tensor] = {}
    for name, mod in base.named_modules():
        if isinstance(mod, CpuPinnedPLEWrapper):
            key = f"{name}.weight" if name else "weight"
            out[key] = mod._cpu_weight
    return out


def stage_shared_ple_mmap(
    model_dir: str | os.PathLike[str],
    key_prefix: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
) -> tuple[str, tuple[int, int], torch.dtype]:
    """Stream frozen PLE embedding shards from safetensors into ONE flock-guarded read-only mmap file.

    Uses `< 1 GB` peak CPU RAM (reads one shard at a time) and lets all 8 local ranks on a node
    share ONE OS page-cache-backed read-only mapping (`0 GB` private RSS per rank!).
    """
    import fcntl
    import hashlib
    import json
    from pathlib import Path
    from safetensors import safe_open

    mdir = Path(model_dir)
    idx_file = mdir / "model.safetensors.index.json"
    single_file = mdir / "model.safetensors"
    if idx_file.is_file():
        wm: dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
    elif single_file.is_file():
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            wm = {k: "model.safetensors" for k in f.keys()}
    else:
        raise FileNotFoundError(f"No safetensors index or file in {mdir} for shared PLE mmap")

    shard_prefix = f"{key_prefix}.shard_"
    shard_keys = [k for k in wm if k.startswith(shard_prefix) and k.endswith(".weight")]
    if shard_keys:
        shard_keys.sort(key=lambda s: int(s[len(shard_prefix) :].split(".", 1)[0]))
    elif f"{key_prefix}.weight" in wm:
        shard_keys = [f"{key_prefix}.weight"]
    else:
        raise KeyError(f"No PLE weight keys matching {key_prefix!r} found in {mdir}")

    tag = hashlib.sha1(f"{mdir.resolve()}::{key_prefix}::{len(shard_keys)}".encode()).hexdigest()[:16]
    if cache_dir is not None:
        cdir = Path(cache_dir)
    else:
        # Prefer /dev/shm (tmpfs on high-RAM multi-GPU nodes -> RAM speed & avoids filling root /tmp)
        shm_root = Path("/dev/shm")
        use_shm = False
        if shm_root.is_dir() and os.access(str(shm_root), os.W_OK):
            try:
                st = os.statvfs(str(shm_root))
                free_bytes = st.f_bavail * st.f_frsize
                use_shm = free_bytes >= 64 * 1024**3
            except OSError:
                use_shm = False
        cdir = (shm_root / "skydive_ple_mmap") if use_shm else Path("/tmp/skydive_ple_mmap")
    cdir.mkdir(parents=True, exist_ok=True)
    bin_path = cdir / f"ple_{tag}.bin"
    meta_path = cdir / f"ple_{tag}.meta.json"
    lock_path = cdir / f"ple_{tag}.lock"

    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if not (bin_path.is_file() and meta_path.is_file()):
                tmp_path = cdir / f"ple_{tag}.bin.tmp.{os.getpid()}"
                total_rows = 0
                emb_dim = 0
                dtype_str = ""
                with open(tmp_path, "wb") as out_f:
                    for k in shard_keys:
                        sf = mdir / wm[k]
                        with safe_open(str(sf), framework="pt", device="cpu") as f:
                            t = f.get_tensor(k).contiguous()
                        if t.ndim != 2:
                            raise ValueError(f"Expected 2D PLE tensor {k}, got {tuple(t.shape)}")
                        total_rows += int(t.shape[0])
                        emb_dim = int(t.shape[1])
                        dtype_str = str(t.dtype).replace("torch.", "")
                        # Write raw tensor bytes sequentially (zero-copy view, zero full-table RAM allocation!)
                        out_f.write(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
                        del t
                    out_f.flush()
                    os.fsync(out_f.fileno())
                os.replace(tmp_path, bin_path)
                meta_path.write_text(
                    json.dumps({"shape": [total_rows, emb_dim], "dtype": dtype_str, "num_shards": len(shard_keys)}),
                    encoding="utf-8",
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    dt = getattr(torch, meta["dtype"])
    return str(bin_path), (int(meta["shape"][0]), int(meta["shape"][1])), dt


def attach_shared_ple_mmap(
    model: nn.Module,
    model_dir: str | os.PathLike[str],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Attach read-only OS-shared mmap files to every CpuPinnedPLEWrapper in `model`."""
    base = _unwrap_peft_and_ddp(model)
    attached: list[str] = []
    for name, mod in base.named_modules():
        if not isinstance(mod, CpuPinnedPLEWrapper):
            continue
        bin_path, shape, dt = stage_shared_ple_mmap(model_dir, name, cache_dir=cache_dir)
        if shape != (mod.num_embeddings, mod.embedding_dim):
            raise ValueError(
                f"Shared PLE mmap shape {shape} != module {name!r} expected "
                f"({mod.num_embeddings}, {mod.embedding_dim})"
            )
        mod.bind_shared_mmap(bin_path, dt)
        attached.append(name)
    return attached


def broadcast_cpu_pinned_ple_state(
    model: nn.Module,
    *,
    device: torch.device,
    src_rank: int = 0,
    chunk_elems: int = 134_217_728,
) -> int:
    """Broadcast frozen CpuPinnedPLEWrapper weights from rank 0 to all ranks in bounded GPU chunks."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return 0
    rank = dist.get_rank()
    base = _unwrap_peft_and_ddp(model)
    count = 0
    for _, mod in base.named_modules():
        if not isinstance(mod, CpuPinnedPLEWrapper):
            continue
        w_flat = mod._cpu_weight.view(-1)
        total = int(w_flat.numel())
        for start in range(0, total, chunk_elems):
            end = min(start + chunk_elems, total)
            if device.type == "cuda":
                buf = w_flat[start:end].to(device=device) if rank == src_rank else torch.empty(
                    end - start, dtype=w_flat.dtype, device=device
                )
                dist.broadcast(buf, src=src_rank)
                if rank != src_rank:
                    w_flat[start:end].copy_(buf.cpu())
                del buf
            else:
                buf = w_flat[start:end].contiguous()
                dist.broadcast(buf, src=src_rank)
                if rank != src_rank:
                    w_flat[start:end].copy_(buf)
        count += 1
    return count


def _has_cuda_grouped_mm() -> bool:
    return hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm")


def qwen4_grouped_mm_experts_forward(
    mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Fused `torch.nn.functional.grouped_mm` drop-in replacement for Qwen4MoeTextExperts.forward.

    Replaces the 256-iteration Python for-loop + 256 `torch.where()` CPU-GPU syncs per layer
    (10,240 syncs/step across 40 layers!) with 2 fused grouped GEMM CUDA kernels per layer.
    """
    num_tokens, hidden_dim = hidden_states.shape
    num_top_k = int(top_k_index.shape[-1])
    expert_ids = top_k_index.reshape(-1)
    sample_weights = top_k_weights.reshape(-1)

    expert_ids_g, perm = torch.sort(expert_ids)
    token_idx_g = perm // num_top_k
    x_g = hidden_states.index_select(0, token_idx_g)

    histc_in = expert_ids_g.float() if hidden_states.device.type == "cpu" else expert_ids_g.int()
    counts = torch.histc(histc_in, bins=int(mod.num_experts), min=0, max=int(mod.num_experts) - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)

    w_gu = mod.gate_up_proj  # [E, 2*I, H]
    w_dn = mod.down_proj     # [E, H, I]
    gmm = F.grouped_mm if hasattr(F, "grouped_mm") else torch._grouped_mm

    gu_out = gmm(x_g.to(w_gu.dtype), w_gu.transpose(-2, -1), offs=offsets)
    gate, up = gu_out.chunk(2, dim=-1)
    act = mod.act_fn(gate) * up
    dn_out = gmm(act.to(w_dn.dtype), w_dn.transpose(-2, -1), offs=offsets)
    weighted = (dn_out * sample_weights.index_select(0, perm).unsqueeze(-1)).to(hidden_states.dtype)

    out = torch.zeros((num_tokens, hidden_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    out.index_add_(0, token_idx_g, weighted)
    return out


def patch_qwen4_grouped_mm_experts(model: nn.Module) -> list[tuple[nn.Module, Callable[..., Any]]]:
    """Patch all Qwen4MoeTextExperts modules in `model` to use fused `grouped_mm` on CUDA."""
    if not _has_cuda_grouped_mm():
        return []
    base = _unwrap_peft_and_ddp(model)
    patched: list[tuple[nn.Module, Callable[..., Any]]] = []
    for mod in base.modules():
        if (
            type(mod).__name__ == "Qwen4MoeTextExperts"
            and hasattr(mod, "gate_up_proj")
            and hasattr(mod, "down_proj")
            and hasattr(mod, "num_experts")
            and hasattr(mod, "act_fn")
        ):
            orig_fwd = mod.forward

            def _make_fwd(_m: nn.Module, _orig: Callable[..., Any]) -> Callable[..., Any]:
                def _grouped_fwd(
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    if (
                        hidden_states.is_cuda
                        and _m.gate_up_proj.dtype in (torch.bfloat16, torch.float16)
                    ):
                        return qwen4_grouped_mm_experts_forward(
                            _m, hidden_states, top_k_index, top_k_weights
                        )
                    return _orig(hidden_states, top_k_index, top_k_weights)

                return _grouped_fwd

            mod.forward = _make_fwd(mod, orig_fwd)  # type: ignore[method-assign]
            patched.append((mod, orig_fwd))
    return patched


def build_selection_mask_bool_exact(
    topk_indices: torch.Tensor,
    kv_length: int,
) -> torch.Tensor:
    """Race-free 1-byte ``torch.bool`` drop-in replacement for HF ``build_selection_mask``.

    Bit-exact equivalent to ``torch.zeros(..., dtype=torch.int32).scatter_add_(...).ne(0)``,
    saving 4x peak VRAM (e.g. ``1.0 GiB`` vs ``5.0 GiB`` at ``L=32,768``) with zero race on
    column 0 when invalid ``-1`` padding coexists with valid index ``0``.
    """
    topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)
    mask = torch.zeros(
        *topk_indices.shape[:-1],
        kv_length,
        dtype=torch.bool,
        device=topk_indices.device,
    )
    if kv_length > 0 and topk_indices.shape[-1] > 0:
        col0_valid = (topk_indices == 0).any(dim=-1)
        safe_indices = torch.where(topk_valid, topk_indices, 0).long()
        mask.scatter_(-1, safe_indices, True)
        mask[..., 0] = col0_valid
    return mask


def patch_qwen4_qsa_memory_exact(
    model: nn.Module,
    *,
    q_chunk_size: int = 4096,
) -> list[tuple[Any, str, Any]]:
    """Patch Qwen4 QSA indexer + SDPA top-k mask builder for bit-exact O(L*chunk) peak VRAM.

    1. Replaces ``build_attention_mask_from_topk`` under ``sdpa`` with ``build_selection_mask_bool_exact``
       (eliminating the ``L*L*4B`` int32 ``scatter_add_`` buffer).
    2. Replaces ``Qwen4MoeTextQSAIndexer.forward`` (when ``cache is None`` and ``L > q_chunk_size``)
       with chunked ``torch.no_grad()`` FP32 scoring (eliminating the ``2 * L^2 * 4B`` FP32 score
       buffers since ``select_compression_indices`` returns detached ``int32`` indices).
    """
    base = _unwrap_peft_and_ddp(model)
    has_qsa_indexer = any(type(m).__name__ == "Qwen4MoeTextQSAIndexer" for m in base.modules())
    if not has_qsa_indexer:
        return []

    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    chunk = max(256, int(q_chunk_size))
    orig_build = getattr(
        q4m, "_skydive_orig_build_attention_mask_from_topk", q4m.build_attention_mask_from_topk
    )
    orig_indexer_fwd = getattr(
        q4m, "_skydive_orig_qsa_indexer_forward", q4m.Qwen4MoeTextQSAIndexer.forward
    )
    setattr(q4m, "_skydive_orig_build_attention_mask_from_topk", orig_build)
    setattr(q4m, "_skydive_orig_qsa_indexer_forward", orig_indexer_fwd)

    def _patched_build_attention_mask_from_topk(
        config: Any,
        topk_indices: torch.Tensor,
        query_states: torch.Tensor,
        kv_length: int,
    ) -> torch.Tensor | None:
        if getattr(config, "_attn_implementation", None) == "sdpa":
            mask = build_selection_mask_bool_exact(topk_indices, kv_length)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            return mask
        return orig_build(config, topk_indices, query_states, kv_length)

    def _chunked_indexer_forward(
        self: Any,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        batch_size, seq_length, _ = hidden_states.shape
        if cache is not None or seq_length <= chunk:
            return orig_indexer_fwd(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                cache=cache,
                **kwargs,
            )

        with torch.no_grad():
            hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
            group_size = self.compress_ratio
            cos, sin = position_embeddings
            qk = self.index_qk_proj(hidden_states)
            q, k = torch.split(
                qk,
                [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
                dim=-1,
            )
            q = self.q_layernorm(q.reshape(*hidden_shape))
            q = q4m.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
            k = k.reshape(*hidden_shape).squeeze(2)

            rope_dim = cos.shape[-1]
            states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
            groups_t, _ = q4m.prepare_compression_groups(
                states, attention_mask, group_size=group_size, tail=None
            )
            keys, cos_groups, sin_groups = groups_t.split(
                [self.index_head_dim, rope_dim, rope_dim], dim=-1
            )
            k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
            k = q4m.apply_rotary_pos_emb(
                k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
            ).squeeze(2)

            attn_m = torch.atleast_2d(attention_mask)
            counts = attn_m[:, -(seq_length + 1) :, None]
            increments = counts.diff(dim=1)
            query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
            sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
            first_group = sequence_starts // group_size
            complete_groups = query_counts // group_size

            k_t = k.transpose(-1, -2).float().unsqueeze(1)
            n_groups = int(k_t.shape[-1])
            candidates = torch.arange(n_groups, device=q.device)
            group_budget = self.token_budget // group_size
            sqrt_d = math.sqrt(self.index_head_dim)

            group_chunks: list[torch.Tensor] = []
            for s in range(0, seq_length, chunk):
                e = min(s + chunk, seq_length)
                scores_c = torch.matmul(q[:, s:e].float(), k_t)
                scores_c.relu_()
                scores_c = scores_c.sum(dim=-2) / sqrt_d
                invalid_c = (candidates < first_group[:, s:e]) | (candidates >= complete_groups[:, s:e])
                scores_c.masked_fill_(invalid_c, float("-inf"))
                group_chunks.append(q4m.select_topk_indices(scores_c, group_budget))
                del scores_c, invalid_c

            groups = torch.cat(group_chunks, dim=1)
            offsets = torch.arange(group_size, device=q.device)
            indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
            if indices.shape[-1] < self.token_budget:
                indices = F.pad(indices, (0, self.token_budget - indices.shape[-1]), value=-1)
            tail = complete_groups * group_size + offsets[:-1]
            indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
            return (
                torch.searchsorted(attn_m, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
                - 1
                + attn_m[0, 0]
            )

    q4m.build_attention_mask_from_topk = _patched_build_attention_mask_from_topk
    q4m.Qwen4MoeTextQSAIndexer.forward = _chunked_indexer_forward  # type: ignore[method-assign]
    return [
        (q4m, "build_attention_mask_from_topk", orig_build),
        (q4m.Qwen4MoeTextQSAIndexer, "forward", orig_indexer_fwd),
    ]


def wrap_ckpt_fn_with_cpu_offload(
    orig_ckpt_fn: Callable[..., Any],
    *,
    min_bytes: int = 64 * 1024 * 1024,
) -> Callable[..., Any]:
    """Wrap a ``torch.utils.checkpoint`` callable to offload large CUDA layer inputs to CPU.

    During forward, moves ``args[0]`` (e.g. Qwen4's ``[1, 32768, 8192]`` ``hc_count=4`` hidden
    states, ``512 MiB``/layer -> ``20 GiB`` across 40 layers) to Host RAM via standard autograd
    ``to("cpu")`` while feeding the original GPU tensor directly on the first pass (zero forward
    H2D copy) and releasing GPU storage immediately after the layer returns. Bit-exact forward
    and backward parity (``loss_diff == 0.0``, ``grad_diff == 0.0``).
    """
    if getattr(orig_ckpt_fn, "_skydive_cpu_offload_wrapped", False):
        return orig_ckpt_fn

    def _offload_ckpt_fn(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if (
            args
            and isinstance(args[0], torch.Tensor)
            and args[0].is_cuda
            and args[0].requires_grad
            and (args[0].numel() * args[0].element_size() >= min_bytes)
        ):
            h_gpu = args[0]
            dev_h = h_gpu.device
            h_cpu = h_gpu.to("cpu")
            fwd_box: list[torch.Tensor] = [h_gpu]

            def _wrapped(hc: torch.Tensor, *rest: Any) -> Any:
                if fwd_box:
                    h_use = fwd_box.pop()
                else:
                    h_use = hc.to(dev_h)
                return func(h_use, *rest)

            return orig_ckpt_fn(_wrapped, h_cpu, *args[1:], **kwargs)
        return orig_ckpt_fn(func, *args, **kwargs)

    setattr(_offload_ckpt_fn, "_skydive_cpu_offload_wrapped", True)
    return _offload_ckpt_fn


def wrap_gradient_checkpointing_with_cpu_offload(
    model: nn.Module,
    *,
    min_bytes: int = 64 * 1024 * 1024,
) -> list[tuple[Any, str, Any]]:
    """Install bit-exact layer-input CPU offload on all active ``GradientCheckpointingLayer``s."""
    base = _unwrap_peft_and_ddp(model)
    restorers: list[tuple[Any, str, Any]] = []
    for mod in base.modules():
        if getattr(mod, "gradient_checkpointing", False) and hasattr(mod, "_gradient_checkpointing_func"):
            orig_fn = getattr(mod, "_gradient_checkpointing_func")
            if getattr(orig_fn, "_skydive_cpu_offload_wrapped", False):
                continue
            setattr(
                mod,
                "_gradient_checkpointing_func",
                wrap_ckpt_fn_with_cpu_offload(orig_fn, min_bytes=min_bytes),
            )
            restorers.append((mod, "_gradient_checkpointing_func", orig_fn))
    return restorers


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
    patched_grouped_mm_experts: int = 0
    _restorers: list[tuple[Any, str, Any]] = field(default_factory=list, repr=False)

    def remove_all(self) -> None:
        self.position_hook.remove()
        if self.grad_mask_hook is not None:
            self.grad_mask_hook.remove()
        if self.router_monitor is not None:
            self.router_monitor.remove()
        for owner, attr, orig in self._restorers:
            setattr(owner, attr, orig)
        self._restorers.clear()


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
    use_grouped_mm_experts: bool = True,
    qsa_memory_efficient: bool = False,
    qsa_chunk_size: int = 4096,
    checkpoint_input_cpu_offload: bool = False,
    checkpoint_input_cpu_offload_min_bytes: int = 64 * 1024 * 1024,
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

    restorers: list[tuple[Any, str, Any]] = []
    n_grouped_mm = 0
    if use_grouped_mm_experts:
        base_e = _unwrap_peft_and_ddp(model)
        # #616/#617: Prefer transformers 5.26 native `@use_experts_implementation` grouped_mm
        # on Qwen4MoeTextExperts; fall back to our custom patch only if unavailable.
        has_q4_experts = any(type(m).__name__ == "Qwen4MoeTextExperts" for m in base_e.modules())
        if has_q4_experts and hasattr(base_e, "set_experts_implementation"):
            try:
                base_e.set_experts_implementation("grouped_mm")
                n_grouped_mm = sum(1 for m in base_e.modules() if type(m).__name__ == "Qwen4MoeTextExperts")
                drop_report["grouped_mm_experts_mode"] = "hf_native"
                drop_report["grouped_mm_experts_patched"] = n_grouped_mm
            except Exception:
                patched = patch_qwen4_grouped_mm_experts(model)
                n_grouped_mm = len(patched)
                for mod, orig_fwd in patched:
                    restorers.append((mod, "forward", orig_fwd))
                if n_grouped_mm > 0:
                    drop_report["grouped_mm_experts_mode"] = "skydive_patch"
                    drop_report["grouped_mm_experts_patched"] = n_grouped_mm
        elif has_q4_experts:
            patched = patch_qwen4_grouped_mm_experts(model)
            n_grouped_mm = len(patched)
            for mod, orig_fwd in patched:
                restorers.append((mod, "forward", orig_fwd))
            if n_grouped_mm > 0:
                drop_report["grouped_mm_experts_mode"] = "skydive_patch"
                drop_report["grouped_mm_experts_patched"] = n_grouped_mm

    if qsa_memory_efficient:
        qsa_restorers = patch_qwen4_qsa_memory_exact(model, q_chunk_size=qsa_chunk_size)
        restorers.extend(qsa_restorers)
        drop_report["qsa_memory_efficient"] = bool(qsa_restorers)
        if qsa_restorers:
            drop_report["qsa_chunk_size"] = max(256, int(qsa_chunk_size))

    if checkpoint_input_cpu_offload:
        offload_restorers = wrap_gradient_checkpointing_with_cpu_offload(
            model, min_bytes=checkpoint_input_cpu_offload_min_bytes
        )
        restorers.extend(offload_restorers)
        drop_report["checkpoint_input_cpu_offload_layers"] = len(offload_restorers)

    return SkydiveHooksBundle(
        drop_report=drop_report,
        position_hook=pos_hook,
        grad_mask_hook=grad_hook,
        router_monitor=router_mon,
        offloaded_ple_modules=ple_modules,
        patched_grouped_mm_experts=n_grouped_mm,
        _restorers=restorers,
    )


def _model_attn_implementation(model: nn.Module) -> str:
    base = _unwrap_peft_and_ddp(model)
    text_model, _ = get_language_backbone_and_embeddings(base)
    for obj in (text_model, base):
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            impl = getattr(cfg, "_attn_implementation", None)
            if impl:
                return str(impl)
    return "sdpa"


def initialize_protocol_token_embeddings(
    model: nn.Module,
    tokenizer: Any | None,
    protocol_token_ids: Sequence[int],
    *,
    cosine_threshold: float = 0.90,
    seed: int = 42,
) -> dict[str, Any]:
    """P1-4: Break collinearity of the 8 Skydive protocol token embedding rows (cos ~ 1.0 -> < 0.5).

    In official Qwen3.5 / Qwen4 checkpoints, unused tail slots 248077..248084 share identical
    weight rows (pairwise cosine = 1.0000). Initializes each row distinctly in FP32 using
    semantic anchor tokens plus a deterministic orthogonal perturbation scaled to the base
    vocabulary embedding norm, updating both ``embed_tokens`` and untied ``lm_head`` if present.
    """
    pids = [int(i) for i in protocol_token_ids]
    if len(pids) < 2:
        return {"reinitialized": False, "max_pairwise_cosine_before": 0.0, "max_pairwise_cosine_after": 0.0}

    base = _unwrap_peft_and_ddp(model)
    _, embed_tokens = get_language_backbone_and_embeddings(base)
    emb_w = embed_tokens.weight
    if emb_w.device.type == "meta":
        return {"reinitialized": False, "reason": "meta_device"}

    def _max_offdiag_cos(w_mat: torch.Tensor) -> float:
        rows = w_mat.detach().index_select(0, torch.tensor(pids, device=w_mat.device)).float()
        normed = F.normalize(rows, dim=-1, eps=1e-8)
        sim = normed @ normed.t()
        sim.fill_diagonal_(-1.0)
        return float(sim.max().item())

    cos_before = _max_offdiag_cos(emb_w)
    if cos_before < cosine_threshold:
        return {
            "reinitialized": False,
            "max_pairwise_cosine_before": round(cos_before, 5),
            "max_pairwise_cosine_after": round(cos_before, 5),
        }

    # Aligned 1:1 with PROTOCOL_TOKENS order:
    # <|say|>, <|/say|>, <|act|>, <|/act|>, <note>, </note>, <|wait|>, <|sleep|>
    anchor_words = (
        "speak",
        "stop",
        "click",
        "done",
        "note",
        "note",
        "wait",
        "sleep",
        "vision",
        "align",
    )
    with torch.no_grad():
        vocab_norm = emb_w[: min(50000, int(emb_w.shape[0]))].detach().float().norm(dim=-1).median().item()
        if not math.isfinite(vocab_norm) or vocab_norm <= 0.0:
            vocab_norm = 1.0
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        dim = int(emb_w.shape[1])
        # Build orthonormal perturbation directions via QR in FP32
        rand_mat = torch.randn((dim, len(pids)), generator=gen, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(rand_mat, mode="reduced")  # [dim, K]
        ortho_dirs = q_mat.t()  # [K, dim], unit norm, mutually orthogonal

        new_rows = torch.empty((len(pids), dim), dtype=torch.float32)
        for k, pid in enumerate(pids):
            anchor_vec = None
            if tokenizer is not None and k < len(anchor_words):
                try:
                    a_ids = [
                        int(t)
                        for t in tokenizer.encode(anchor_words[k], add_special_tokens=False)
                        if 0 <= int(t) < int(emb_w.shape[0]) and int(t) not in pids
                    ]
                    if a_ids:
                        anchor_vec = emb_w.detach().index_select(
                            0, torch.tensor(a_ids, device=emb_w.device)
                        ).float().mean(dim=0).cpu()
                except Exception:
                    anchor_vec = None
            if anchor_vec is not None and float(anchor_vec.norm().item()) > 1e-6:
                vec = 0.60 * F.normalize(anchor_vec, dim=0) + 0.80 * ortho_dirs[k]
            else:
                vec = ortho_dirs[k]
            new_rows[k] = F.normalize(vec, dim=0) * float(vocab_norm)

        idx_t = torch.tensor(pids, device=emb_w.device, dtype=torch.long)
        emb_w.index_copy_(0, idx_t, new_rows.to(device=emb_w.device, dtype=emb_w.dtype))

        lm_head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
        if (
            lm_head is not None
            and hasattr(lm_head, "weight")
            and isinstance(lm_head.weight, torch.Tensor)
            and lm_head.weight.data_ptr() != emb_w.data_ptr()
        ):
            lm_head.weight.index_copy_(0, idx_t, new_rows.to(device=lm_head.weight.device, dtype=lm_head.weight.dtype))

    cos_after = _max_offdiag_cos(emb_w)
    return {
        "reinitialized": True,
        "max_pairwise_cosine_before": round(cos_before, 5),
        "max_pairwise_cosine_after": round(cos_after, 5),
    }


def _model_has_linear_attention(model: nn.Module) -> bool:
    """Return True if the model has any GatedDeltaNet / linear_attention decoder layers."""
    base = _unwrap_peft_and_ddp(model)
    cfg = getattr(base, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)):
        return any("linear" in str(lt) for lt in layer_types)
    for mod in base.modules():
        if "GatedDeltaNet" in type(mod).__name__:
            return True
    return False


def run_packed_isolation_self_check(
    model: nn.Module,
    hooks: SkydiveHooksBundle,
    device: torch.device | str,
    *,
    tol: float = 1e-2,
    sample_len: int = 64,
    sample1_len: int | None = None,
    solo_min_top1: float = 0.95,
    solo_max_kl: float = 0.05,
    check_s2_backward_zero_grad: bool = False,
) -> dict[str, Any]:
    """P0-2 / P0-13 mandatory startup gate: verify ZERO cross-sample leakage across packed rows.

    Packs unequal segments ``[sample_1 (L1), sample_2 (L2)]`` (default ``96 + 64 = 160`` crossing
    multiple 64-token DeltaNet chunks) into one row (``cu_seqlens=[0, L1, L1+L2]``,
    ``seq_idx=[0..0, 1..1]``, ``position_ids`` resetting at ``L1``), perturbs ``sample_1``
    completely, and asserts:
      1. ``perturb_max_diff < tol`` and ``boundary_4tok_max_diff < tol`` (full_attention SDPA/FA2,
         linear_attention ``causal_conv1d`` + ``chunk_gated_delta_rule``, and Qwen4 PLE n-gram).
      2. ``solo_top1_match >= solo_min_top1`` and ``solo_kl <= solo_max_kl`` vs unpacked solo S2.
    """
    dev = torch.device(device)
    base = _unwrap_peft_and_ddp(model)
    text_model, embed_tokens = get_language_backbone_and_embeddings(base)
    vocab_size = int(embed_tokens.weight.shape[0])
    d_llm = int(embed_tokens.weight.shape[1])
    L2 = int(sample_len)
    L1 = int(sample1_len) if sample1_len is not None else (max(L2, 96) if L2 >= 64 else L2)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261221)
    if vocab_size > 1004:
        safe_hi = min(vocab_size - 1000, 100000)
        safe_lo = min(100, safe_hi - 1)
    else:
        safe_hi = max(vocab_size - 4, 2)
        safe_lo = min(4, safe_hi - 1)
    s1_a = torch.randint(safe_lo, safe_hi, (1, L1), generator=gen, dtype=torch.long)
    s1_b = torch.randint(safe_lo, safe_hi, (1, L1), generator=gen, dtype=torch.long)
    s2 = torch.randint(safe_lo, safe_hi, (1, L2), generator=gen, dtype=torch.long)

    def _mk_pos(seg_len: int) -> torch.Tensor:
        ar = torch.arange(seg_len, dtype=torch.long)
        return ar.view(1, 1, seg_len).expand(4, 1, seg_len).clone()

    pos_pack = torch.cat([_mk_pos(L1), _mk_pos(L2)], dim=-1)
    pos_solo = _mk_pos(L2)
    cu_pack = torch.tensor([0, L1, L1 + L2], dtype=torch.int32)
    seq_idx_pack = torch.cat(
        [torch.zeros((1, L1), dtype=torch.int32), torch.ones((1, L2), dtype=torch.int32)], dim=-1
    )
    empty_vis = torch.empty((0, d_llm), dtype=torch.bfloat16)

    def _make_batch(inp: torch.Tensor, pos: torch.Tensor, cu: torch.Tensor | None, sidx: torch.Tensor | None, mlen: int) -> dict[str, Any]:
        tot = int(inp.shape[1])
        return {
            "input_ids": inp.to(dev),
            "visual_embeds": empty_vis.to(dev),
            "position_ids": pos.to(dev),
            "loss_weights": torch.ones((1, tot), dtype=torch.float32, device=dev),
            "ple_input_ids": inp.to(dev),
            "attention_mask": torch.ones((1, tot), dtype=torch.long, device=dev),
            "cu_seqlens": cu.to(dev) if cu is not None else None,
            "seq_idx": sidx.to(dev) if sidx is not None else None,
            "max_seqlen": mlen,
            "has_multi_packed_seqs": (cu is not None and int(cu.numel()) > 2),
        }

    was_training = model.training
    model.eval()
    keep_s2_logits = L2 if (L1 + L2) > 1024 else None
    try:
        with torch.no_grad():
            out_a, _ = forward_with_offline_visual_hooks(
                model,
                _make_batch(torch.cat([s1_a, s2], dim=1), pos_pack, cu_pack, seq_idx_pack, max(L1, L2)),
                position_hook=hooks.position_hook,
                skip_loss=True,
                logits_to_keep=keep_s2_logits,
            )
            la_raw = out_a.logits if hasattr(out_a, "logits") else out_a["logits"]
            la = la_raw[:, -L2:, :].float().cpu()
            del out_a, la_raw

            out_b, _ = forward_with_offline_visual_hooks(
                model,
                _make_batch(torch.cat([s1_b, s2], dim=1), pos_pack, cu_pack, seq_idx_pack, max(L1, L2)),
                position_hook=hooks.position_hook,
                skip_loss=True,
                logits_to_keep=keep_s2_logits,
            )
            lb_raw = out_b.logits if hasattr(out_b, "logits") else out_b["logits"]
            lb = lb_raw[:, -L2:, :].float().cpu()
            del out_b, lb_raw

            out_solo, _ = forward_with_offline_visual_hooks(
                model,
                _make_batch(s2, pos_solo, torch.tensor([0, L2], dtype=torch.int32), torch.zeros((1, L2), dtype=torch.int32), L2),
                position_hook=hooks.position_hook,
                skip_loss=True,
                logits_to_keep=keep_s2_logits,
            )
            ls_raw = out_solo.logits if hasattr(out_solo, "logits") else out_solo["logits"]
            ls = ls_raw[:, -L2:, :].float().cpu()
            del out_solo, ls_raw

        perturb_diff = float((la - lb).abs().max().item())
        solo_diff = float((la - ls).abs().max().item())
        # Check first 4 tokens of sample 2 specifically (catches conv1d kernel_size=4 & PLE ngram=3 leaks!)
        boundary_diff = float((la[:, :4, :] - lb[:, :4, :]).abs().max().item())
        solo_top1 = float((la.argmax(dim=-1) == ls.argmax(dim=-1)).float().mean().item())
        log_pa = F.log_softmax(la, dim=-1)
        ps = F.softmax(ls, dim=-1)
        solo_kl = float(F.kl_div(log_pa, ps, reduction="batchmean").item() / max(1, L2))
        del la, lb, ls, log_pa, ps
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        s2_bwd_s1_grad_max: float | None = None
        if check_s2_backward_zero_grad:
            # P1-09: Verify CE-only backward on S2 tokens leaks ZERO gradient into S1 inputs!
            # Enable train() mode so gradient_checkpointing stays active during the S1+S2 backward pass
            # (prevents ~55 GB un-checkpointed MoE activation OOM on 35B FSDP2 when L2=2304 > 2048).
            model.train()
            inp_cat = torch.cat([s1_a, s2], dim=1).to(dev)
            b_bwd = _make_batch(inp_cat, pos_pack, cu_pack, seq_idx_pack, max(L1, L2))
            lw_s2 = torch.zeros((1, L1 + L2), dtype=torch.float32, device=dev)
            lw_s2[:, L1 + 1 :] = 1.0
            b_bwd["loss_weights"] = lw_s2
            s1_grad_box: list[torch.Tensor] = []

            def _emb_grad_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                if out.requires_grad:
                    out.register_hook(lambda g: s1_grad_box.append(g[:, :L1, :].detach().abs().max().cpu()))
                return out

            h_bwd = embed_tokens.register_forward_hook(_emb_grad_hook)
            loss_bwd: Any = None
            try:
                _, loss_bwd = forward_with_offline_visual_hooks(
                    model, b_bwd, position_hook=hooks.position_hook, skip_loss=False
                )
                if isinstance(loss_bwd, WeightedLossOutput):
                    loss_bwd.loss.backward()
                elif isinstance(loss_bwd, torch.Tensor):
                    loss_bwd.backward()
                if s1_grad_box:
                    s2_bwd_s1_grad_max = float(s1_grad_box[-1].item())
            finally:
                h_bwd.remove()
                del loss_bwd, b_bwd, lw_s2, inp_cat
                model.zero_grad(set_to_none=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        model.train(was_training)

    tm_cfg = getattr(text_model, "config", None)
    is_sparse_moe = int(getattr(tm_cfg, "num_experts", 0) or 0) > 1
    # On sparse MoE (e.g. 256-expert Qwen4-35B-A3B), comparing packed M=160 vs solo M=64 triggers
    # 1-ULP cuBLAS BF16 GEMM M-tiling differences that flip top-8 MoE routers (verified in P0-14
    # audit #583: |dKL| ~0.105 even when bit-exact perturb_max_diff == 0.000000!). Keep strict
    # perturb_diff < tol and boundary_diff < tol (exact 0.0 leakage!) on ALL models, and use
    # the P0-14-calibrated MoE M-tiling envelope for the cross-length solo check only.
    eff_solo_min_top1 = min(solo_min_top1, 0.55) if is_sparse_moe else solo_min_top1
    eff_solo_max_kl = max(solo_max_kl, 0.25) if is_sparse_moe else solo_max_kl

    passed = bool(
        math.isfinite(perturb_diff)
        and math.isfinite(boundary_diff)
        and math.isfinite(solo_kl)
        and perturb_diff < tol
        and boundary_diff < tol
        and solo_top1 >= eff_solo_min_top1
        and solo_kl <= eff_solo_max_kl
        and (s2_bwd_s1_grad_max is None or s2_bwd_s1_grad_max <= tol)
    )
    report = {
        "passed": passed,
        "segment_lens": [L1, L2],
        "is_sparse_moe": is_sparse_moe,
        "perturb_max_diff": round(perturb_diff, 6),
        "boundary_4tok_max_diff": round(boundary_diff, 6),
        "solo_max_diff": round(solo_diff, 6),
        "solo_top1_match": round(solo_top1, 5),
        "solo_kl": round(solo_kl, 6),
        "s2_ce_bwd_s1_grad_max": round(s2_bwd_s1_grad_max, 6) if s2_bwd_s1_grad_max is not None else None,
        "tol": float(tol),
        "attn_implementation": _model_attn_implementation(model),
    }
    if not report["passed"]:
        raise RuntimeError(
            f"P0-2/P0-13 PACKED CROSS-SAMPLE LEAKAGE DETECTED! "
            f"sample2 perturb_max_diff={perturb_diff:.6f} (tol={tol}), "
            f"boundary_4tok={boundary_diff:.6f}, solo_diff={solo_diff:.6f}, "
            f"solo_top1={solo_top1:.4f} (min={eff_solo_min_top1}), solo_kl={solo_kl:.6f} (max={eff_solo_max_kl}), "
            f"attn={report['attn_implementation']}. Refusing to start training!"
        )
    return report


def forward_with_offline_visual_hooks(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    position_hook: PositionIdsPassthroughHook | None = None,
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
    pass_ple_input_ids: bool | None = None,
    return_loss_details: bool = False,
    skip_loss: bool = False,
    output_router_logits: bool = False,
    logits_to_keep: int | torch.Tensor | None = None,
) -> tuple[Any, torch.Tensor | WeightedLossOutput | None]:
    """Execute one training forward + Hook 3 weighted loss step using offline visual embeds.

    Expects batch keys produced by ``SkydiveOfflineCollator``:
    - ``input_ids``: ``[B, L]``
    - ``visual_embeds``: ``[N_vis_total, D_llm]`` (BF16)
    - ``position_ids``: ``[4, B, L]``
    - ``loss_weights``: ``[B, L]`` (float32)
    - ``ple_input_ids``: ``[B, L]`` (optional, passed to Qwen4)
    - ``attention_mask``: ``[B, L]`` (optional)
    - ``seq_idx``: ``[B, L]`` int32 (P0-2/P0-13: drives 4D block-causal SDPA mask, conv1d, and PLE)
    - ``s3_fork_mask``: ``[B, L]`` bool (P1-3: exact S3 fork telemetry mask)
    - ``cu_seqlens`` / ``max_seqlen`` (optional, for varlen FA-2 / fla)
    """
    input_ids: torch.Tensor = batch["input_ids"]
    visual_embeds: torch.Tensor | None = batch.get("visual_embeds", None)
    position_ids: torch.Tensor = batch["position_ids"]
    loss_weights: torch.Tensor | None = batch.get("loss_weights", None)
    if not skip_loss and loss_weights is None:
        raise KeyError("loss_weights")
    ple_input_ids: torch.Tensor | None = batch.get("ple_input_ids", None)
    seq_idx: torch.Tensor | None = batch.get("seq_idx", None)
    s3_fork_mask: torch.Tensor | None = batch.get("s3_fork_mask", None)

    text_model, embed_tokens = get_language_backbone_and_embeddings(model)
    is_fsdp2_root = hasattr(model, "set_requires_gradient_sync") and hasattr(model, "unshard")

    if is_fsdp2_root:
        # Defer scatter_offline_visual_embeds into a root forward pre-hook (registered AFTER
        # fully_shard's own _pre_forward) so FSDP2 root _lazy_init() runs BEFORE embed_tokens!
        embed_dtype = getattr(getattr(embed_tokens, "weight", None), "dtype", torch.bfloat16)
        fwd_kwargs: dict[str, Any] = {
            "position_ids": position_ids,
            "use_cache": False,
        }
    else:
        inputs_embeds = scatter_offline_visual_embeds(
            input_ids=input_ids,
            visual_embeds=visual_embeds,
            embed_tokens=embed_tokens,
            video_token_id=video_token_id,
            image_token_id=image_token_id,
        )
        embed_dtype = inputs_embeds.dtype
        fwd_kwargs = {
            "inputs_embeds": inputs_embeds,
            "position_ids": position_ids,
            "use_cache": False,
        }
    raw_attn_mask = batch.get("attention_mask")
    cu = batch.get("cu_seqlens")
    has_multi_packed = bool(batch.get("has_multi_packed_seqs", False)) or (
        cu is not None and int(cu.numel()) > 2
    )

    # Derive seq_idx automatically from cu_seqlens if a caller constructed batch without Collator
    if seq_idx is None and has_multi_packed and cu is not None and int(input_ids.shape[0]) == 1:
        B_sz, L_sz = int(input_ids.shape[0]), int(input_ids.shape[1])
        seq_idx = torch.zeros((B_sz, L_sz), dtype=torch.int32, device=input_ids.device)
        cu_list = cu.tolist()
        for seg_i in range(len(cu_list) - 1):
            seq_idx[0, int(cu_list[seg_i]) : int(cu_list[seg_i + 1])] = seg_i

    attn_mask_dict: dict[str, Any] | None = None
    bind_seq_idx: torch.Tensor | None = seq_idx if has_multi_packed else None

    tm_layer_types = tuple(getattr(getattr(text_model, "config", None), "layer_types", None) or ())
    uses_native_indexed_varlen = (
        "indexed_attention" in tm_layer_types and "full_attention" not in tm_layer_types
    )

    if has_multi_packed and seq_idx is not None:
        attn_impl = _model_attn_implementation(model)
        if uses_native_indexed_varlen:
            # #617 Item 2 guard: Qwen4 `indexed_attention` (QSA) MUST NOT use flash_attention_2
            # (HF's build_attention_mask_from_topk returns None under FA2 while FA2 ignores
            # `indices=topk_indices`, silently disabling sparse top-k QSA!).
            if attn_impl == "flash_attention_2":
                raise RuntimeError(
                    "P0-2/QSA guard: Qwen4 `indexed_attention` cannot use attn_implementation="
                    "'flash_attention_2' (it silently ignores top-k sparse indices); use 'sdpa'!"
                )
            # Qwen4 `indexed_attention` uses cumulative count masks built natively by
            # `create_compression_mask(..., cu_seq_lens_q=cu)` (NOT 4D bool masks!).
            # Only pass 2D `raw_attn_mask` when padding exists (for `conv_mask` / PLE EOS masking).
            if raw_attn_mask is not None and not bool(raw_attn_mask.bool().all().item()):
                fwd_kwargs["attention_mask"] = raw_attn_mask
        elif attn_impl != "flash_attention_2":
            from skydive.train.collator import build_packed_block_causal_mask

            mask_dtype = embed_dtype if attn_impl == "eager" else None
            mask_4d = build_packed_block_causal_mask(
                seq_idx.to(device=input_ids.device),
                attention_mask=raw_attn_mask,
                dtype=mask_dtype,
            )
            has_pad = bool(
                raw_attn_mask is not None and not bool(raw_attn_mask.bool().all().item())
            )
            linear_2d_mask = raw_attn_mask if has_pad else None
            attn_mask_dict = {
                "full_attention": mask_4d,
                "linear_attention": linear_2d_mask,
            }
            if position_hook is None:
                # Direct text_model call (without wrapper): pass dict only if model accepts it,
                # else fail fast to prevent silent cross-sample attention leakage (P0-2).
                base_chk = _unwrap_peft_and_ddp(model)
                if base_chk is text_model:
                    fwd_kwargs["attention_mask"] = attn_mask_dict
                else:
                    raise RuntimeError(
                        "P0-2 guard: Packed multi-sequence batch under non-FA2 backend requires "
                        "PositionIdsPassthroughHook to inject 4D block-causal attention_mask dict!"
                    )
            else:
                if raw_attn_mask is not None:
                    fwd_kwargs["attention_mask"] = raw_attn_mask
        else:
            # #617 Item 1 CRITICAL P0-2 FIX under flash_attention_2:
            # NEVER pass 2D `raw_attn_mask` to `full_attention` on multi-packed bins, because
            # HF's `_flash_attention_forward` runs `_upad_input(attention_mask)` BEFORE checking
            # `cu_seq_lens_q` and overwrites `cu_seq_lens_q` with `[0, total_non_pad]`!
            # `collator.py` already isolates trailing padding in its own `cu_seqlens` segment,
            # so bind `full_attention: None` and pass `linear_attention: raw_attn_mask` when padded!
            has_pad = bool(
                raw_attn_mask is not None and not bool(raw_attn_mask.bool().all().item())
            )
            if has_pad:
                attn_mask_dict = {
                    "full_attention": None,
                    "linear_attention": raw_attn_mask,
                }
                if position_hook is None:
                    base_chk = _unwrap_peft_and_ddp(model)
                    if base_chk is text_model:
                        fwd_kwargs["attention_mask"] = attn_mask_dict
                    else:
                        raise RuntimeError(
                            "P0-2 guard: Padded multi-packed FA2 batch requires "
                            "PositionIdsPassthroughHook to isolate full_attention=None from linear_attention mask!"
                        )
    elif raw_attn_mask is not None:
        fwd_kwargs["attention_mask"] = raw_attn_mask

    if has_multi_packed and int(input_ids.shape[0]) > 1 and _model_has_linear_attention(model):
        raise RuntimeError(
            f"P0-2 guard: Packed multi-sequence bins on hybrid linear_attention (GatedDeltaNet) "
            f"models require batch_size == 1 so fla cu_seq_lens_q isolates recurrent state across "
            f"packed segments; got batch_size={int(input_ids.shape[0])}!"
        )

    if cu is not None:
        base = _unwrap_peft_and_ddp(model)
        import inspect

        sig = inspect.signature(base.forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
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

    if output_router_logits:
        base_r = _unwrap_peft_and_ddp(model)
        import inspect

        r_params = inspect.signature(base_r.forward).parameters
        if "output_router_logits" in r_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in r_params.values()
        ):
            fwd_kwargs["output_router_logits"] = True

    # Sparse valid-token lm_head projection (`logits_to_keep`):
    # In 16K packed bins, only ~3-6% of tokens have loss_weights > 0. Passing the 2D bool
    # valid-source mask via HF's native `logits_to_keep` slices hidden_states BEFORE lm_head,
    # avoiding materializing an 8.13 GiB [1, 16384, 248320] logits tensor (+8.13 GiB grad)
    # and cutting lm_head FLOPs by ~20x with 100% bit-exact identical loss & gradients!
    sparse_valid_mask: torch.Tensor | None = None
    if not skip_loss and loss_weights is not None:
        base_l = _unwrap_peft_and_ddp(model)
        import inspect

        l_params = inspect.signature(base_l.forward).parameters
        if "logits_to_keep" in l_params:
            valid_src_mask = torch.zeros_like(loss_weights, dtype=torch.bool)
            valid_src_mask[:, :-1] = loss_weights[:, 1:] > 0.0
            if not bool(valid_src_mask.any().item()):
                # Keep 1 dummy position so lm_head stays in DDP/FSDP2 autograd graph (weight=0)
                valid_src_mask[0, 0] = True
            fwd_kwargs["logits_to_keep"] = valid_src_mask
            sparse_valid_mask = valid_src_mask
    elif skip_loss and logits_to_keep is not None:
        base_l = _unwrap_peft_and_ddp(model)
        import inspect

        l_params = inspect.signature(base_l.forward).parameters
        if "logits_to_keep" in l_params:
            fwd_kwargs["logits_to_keep"] = logits_to_keep

    ctx = (
        position_hook.bind_position_ids(
            position_ids,
            ple_input_ids=bind_ple,
            attention_mask_dict=attn_mask_dict,
            seq_idx=bind_seq_idx,
        )
        if position_hook is not None
        else contextlib.nullcontext()
    )
    fsdp2_scatter_handle = None
    if is_fsdp2_root:
        def _fsdp2_scatter_pre_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if "inputs_embeds" not in kwargs or kwargs["inputs_embeds"] is None:
                kwargs["inputs_embeds"] = scatter_offline_visual_embeds(
                    input_ids=input_ids,
                    visual_embeds=visual_embeds,
                    embed_tokens=embed_tokens,
                    video_token_id=video_token_id,
                    image_token_id=image_token_id,
                )
            return args, kwargs

        fsdp2_scatter_handle = model.register_forward_pre_hook(_fsdp2_scatter_pre_hook, with_kwargs=True)

    try:
        with ctx:
            outputs = model(**fwd_kwargs)
    finally:
        if fsdp2_scatter_handle is not None:
            fsdp2_scatter_handle.remove()

    if skip_loss:
        return outputs, None

    logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
    loss_out = compute_weighted_causal_lm_loss(
        logits=logits,
        input_ids=input_ids,
        loss_weights=loss_weights,
        s3_fork_mask=s3_fork_mask,
        sparse_valid_mask=sparse_valid_mask if logits.ndim == 2 else None,
        return_details=return_loss_details,
    )
    return outputs, loss_out
