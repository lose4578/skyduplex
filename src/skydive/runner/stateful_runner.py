"""Stateful `transformers` + `flash-attn` + `fla` full-duplex session runner.

Blueprint §4.2, §4.3, §4.4, §7.3 (Stage A):
- Keeps frozen ViT, `DualKeyBeliefGate`, `MRoPECursor`, `FreshFrameGuard`, `DualSilenceController`,
  `SyncCompactor`, and the Qwen3.5 / Qwen4 LLM (`DynamicCache` + `Gated DeltaNet` recurrent state
  + `Qwen4` `ple_input_ids` & compression cache) resident in one GPU process with zero CPU round-trips.
- Dual-watermark decoding from the single original `lm_head`:
  - `<|wait|>` / `<|sleep|>` -> immediate 1-token micro-turn exit.
  - `<think>` / `<|say|>` -> soft budget `B_soft = 16` tokens: after `12..16` tokens at a clause
    punctuation (`.,;!?，。；！？\n`) or closing tag, yield cleanly if an external event is pending
    (NO artificial yield token!).
  - `<|act|>` -> atomic hard budget `B_hard = 28` tokens (256 for `type(` / `select(`): ignores mid-action interrupts until
    `<|/act|>` closes (or hits the budget), then triggers `+16.7ms` fresh-frame guard.
- Includes `verify_incremental_logit_parity()` checking single full-forward vs tick-by-tick
  incremental `past_key_values` forward logit parity (required by Blueprint §4.2 & Stage 0).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, fields
import inspect
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from skydive.perception.gate import DualKeyBeliefGate, DualKeyGateConfig, GateDecision
from skydive.perception.resize import ResizePreset, smart_resize_128x32
from skydive.perception.vit_wrapper import FrameLike, FrozenStaticPairViT
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    validate_effort_for_model_family,
)
from skydive.protocol.ir import (
    ActionStep,
    ActionType,
    CoordConfig,
    map_zoom_to_global,
    parse_action_text,
    parse_streaming_tool_call,
)
from skydive.protocol.mrope import MRoPECursor, MRoPEMode, compute_sparse_mrope_positions
from skydive.protocol.rendering import (
    DEFAULT_GUI_SYSTEM_PROMPT,
    DEFAULT_PROACTIVE_SYSTEM_PROMPT,
    render_system_prefix,
)
from skydive.protocol.ticks import (
    AckStatus,
    TickSegment,
    build_ack_tick,
    build_static_image_tokens,
    build_user_input_tick,
    build_visual_tick,
    build_wait_heartbeat_tick,
    format_timestamp,
)
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    IMAGE_TOKEN_ID,
    SAY_END,
    SAY_START,
    VIDEO_TOKEN_ID,
    ProtocolTokens,
)
from skydive.runner.compaction import CompactedPrefix, CompactionConfig, SyncCompactor
from skydive.runner.guard import (
    DualSilenceController,
    FreshFrameGuard,
    GuardDecision,
    SilenceTransition,
    say_expects_user_reply,
)

CLAUSE_PUNCTUATION = frozenset(".,;!?，。；！？\n")

# Exact training-aligned system prompts & inference modes
GUI_SYSTEM_PROMPT: str = DEFAULT_GUI_SYSTEM_PROMPT
S4_GUI_SYSTEM_PROMPT: str = "You are a real-time full-duplex GUI agent."
VIDEO_SYSTEM_PROMPT: str = DEFAULT_PROACTIVE_SYSTEM_PROMPT
InferenceMode = Literal["gui", "video"]


# `type(...)`, `click(x,y);type(...)` and `select(x,y,...)`: the actions whose length depends on free text.
_TEXT_ACTION_RE = re.compile(r"(?:^|;)\s*(?:type|select)\(")


@dataclass
class RunnerConfig:
    """Configuration for `StatefulSessionRunner`."""

    mode: InferenceMode = "gui"
    system_prompt: str = GUI_SYSTEM_PROMPT
    grid_hw: Optional[Tuple[int, int]] = None  # None = dynamic native aspect ratio via smart_resize_128x32
    mrope_mode: MRoPEMode = "full_canvas"
    soft_budget_min: int = 12
    soft_budget_max: int = 16
    hard_act_budget: int = 28
    # `type(...)` / `select(...)` carry free text, which does not fit the coordinate-action budget.
    hard_type_act_budget: int = 256
    max_uninterrupted_tokens: int = 512
    coord_config: CoordConfig = field(default_factory=CoordConfig)
    gate_config: DualKeyGateConfig = field(default_factory=DualKeyGateConfig)
    compaction_config: CompactionConfig = field(default_factory=CompactionConfig)
    tau_target_changed: float = 0.06
    is_qwen4: bool = False
    model_family: ModelFamily = "qwen3_5"
    reasoning_effort: Optional[ReasoningEffort] = None
    enable_thinking: Optional[bool] = None  # Native Qwen3.5 binary thinking toggle (False -> 0-CoT short-circuit)
    temperature: float = 0.0  # greedy default for deterministic evals
    pixel_pregate_max_diff: int = 0  # opt-in conservative static-frame ViT skip (0=off; 2=live inference)
    allow_autonomous_sleep: bool = True  # True on live sessions; False only for external-verifier eval harnesses

    def __post_init__(self) -> None:
        if self.mode not in ("gui", "video"):
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'gui' or 'video'")
        if self.is_qwen4 and self.model_family != "qwen4":
            self.model_family = "qwen4"
        elif self.model_family == "qwen4" and not self.is_qwen4:
            self.is_qwen4 = True
        self.reasoning_effort = validate_effort_for_model_family(
            self.reasoning_effort,
            self.model_family,
            enable_thinking=self.enable_thinking,
        )
        if self.grid_hw is not None:
            self.grid_hw = (int(self.grid_hw[0]), int(self.grid_hw[1]))

    @classmethod
    def for_mode(
        cls,
        mode: InferenceMode = "gui",
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        enable_thinking: Optional[bool] = None,
        model_family: ModelFamily = "qwen3_5",
        fps: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **overrides: Any,
    ) -> "RunnerConfig":
        """Build a mode-calibrated `RunnerConfig` (`"gui"` or `"video"`), optionally seeded from checkpoint metadata."""
        if mode not in ("gui", "video"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'gui' or 'video'")

        meta: Optional[Dict[str, Any]] = None
        if metadata is not None:
            meta = metadata.to_dict() if hasattr(metadata, "to_dict") else dict(metadata)

        if mode == "gui":
            grid_hw: Optional[Tuple[int, int]] = None
            system_prompt = GUI_SYSTEM_PROMPT
            mode_fps = 30.0
            gate_kwargs: Dict[str, Any] = {"tau_sem_floor": 0.0274}
            comp_kwargs: Dict[str, Any] = {}
            mode_max_tokens: Optional[int] = None
        else:
            grid_hw = None
            system_prompt = VIDEO_SYSTEM_PROMPT
            mode_fps = 2.0
            gate_kwargs = {"tau_sem_floor": 0.0274}
            comp_kwargs = {
                "max_stale_keyframes": 0,
                "compact_on_goal_switch_after_stale": 0,
            }
            mode_max_tokens = 32

        resolved_family: ModelFamily = model_family
        resolved_mrope: MRoPEMode = "full_canvas"
        resolved_coord = CoordConfig()
        resolved_effort: Optional[ReasoningEffort] = reasoning_effort

        gate_field_names = {f.name for f in fields(DualKeyGateConfig)}
        comp_field_names = {f.name for f in fields(CompactionConfig)}

        if meta is not None:
            meta_family = meta.get("model_family")
            if meta_family in ("qwen3_5", "qwen4") and model_family == "qwen3_5":
                resolved_family = meta_family
            if meta.get("mrope_mode") is not None:
                resolved_mrope = meta["mrope_mode"]
            meta_coord = meta.get("coord_config")
            if isinstance(meta_coord, CoordConfig):
                resolved_coord = meta_coord
            elif isinstance(meta_coord, dict):
                resolved_coord = CoordConfig.from_dict(meta_coord)
            meta_gate = meta.get("gate_config")
            if isinstance(meta_gate, DualKeyGateConfig):
                gate_kwargs.update({k: getattr(meta_gate, k) for k in gate_field_names})
            elif isinstance(meta_gate, dict):
                for k, v in meta_gate.items():
                    if k in gate_field_names:
                        gate_kwargs[k] = v
            if resolved_effort is None and meta.get("default_reasoning_effort") is not None:
                resolved_effort = meta["default_reasoning_effort"]

            modes_meta = meta.get("modes")
            if isinstance(modes_meta, dict) and isinstance(modes_meta.get(mode), dict):
                mm = modes_meta[mode]
                if mm.get("grid_hw") is not None:
                    ghw = mm["grid_hw"]
                    grid_hw = (int(ghw[0]), int(ghw[1]))
                if mm.get("system_prompt") is not None:
                    system_prompt = str(mm["system_prompt"])
                if mm.get("fps") is not None:
                    mode_fps = float(mm["fps"])
                if mm.get("max_uninterrupted_tokens") is not None:
                    mode_max_tokens = int(mm["max_uninterrupted_tokens"])
                for k in comp_field_names:
                    if k in mm and mm[k] is not None:
                        comp_kwargs[k] = mm[k]
                if isinstance(mm.get("compaction_config"), dict):
                    for k, v in mm["compaction_config"].items():
                        if k in comp_field_names:
                            comp_kwargs[k] = v

        resolved_fps = float(fps) if fps is not None else mode_fps
        gate_kwargs["fps"] = resolved_fps

        if mode_max_tokens is None:
            if resolved_effort == "xhigh":
                mode_max_tokens = 1536
            elif resolved_effort == "high":
                mode_max_tokens = 768
            else:
                mode_max_tokens = 512

        cfg_kwargs: Dict[str, Any] = {
            "mode": mode,
            "system_prompt": system_prompt,
            "grid_hw": grid_hw,
            "mrope_mode": resolved_mrope,
            "max_uninterrupted_tokens": mode_max_tokens,
            "coord_config": resolved_coord,
            "gate_config": DualKeyGateConfig(**gate_kwargs),
            "compaction_config": CompactionConfig(**comp_kwargs),
            "is_qwen4": resolved_family == "qwen4",
            "model_family": resolved_family,
            "reasoning_effort": resolved_effort,
            "enable_thinking": enable_thinking,
        }
        if "is_qwen4" in overrides and "model_family" not in overrides:
            cfg_kwargs["model_family"] = "qwen4" if overrides["is_qwen4"] else "qwen3_5"
        if "context_window" in overrides:
            ctx_win = int(overrides.pop("context_window"))
            if "compaction_config" not in overrides:
                comp_kwargs["context_window"] = ctx_win
                cfg_kwargs["compaction_config"] = CompactionConfig(**comp_kwargs)
        cfg_kwargs.update(overrides)
        return cls(**cfg_kwargs)


@dataclass
class MicroTurnOutput:
    """Output produced by one micro-turn of `StatefulSessionRunner`."""

    generated_ids: List[int]
    generated_text: str
    stop_reason: str  # "wait" | "sleep" | "act_closed" | "act_hard_cap" | "clause_yield" | "closed_block" | "eos" | "max_tokens"
    mode: str  # "wait" | "sleep" | "think" | "say" | "act" | "note" | "text"
    parsed_action: Optional[ActionStep] = None
    silence_transition: Optional[SilenceTransition] = None
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    compacted: bool = False
    compaction_ms: float = 0.0


def _model_declares_kwarg(model: nn.Module, kwarg: str) -> bool:
    """Return True iff `model.forward` explicitly declares `kwarg` (NOT merely `**kwargs`)."""
    try:
        sig = inspect.signature(model.forward)
        return kwarg in sig.parameters
    except (TypeError, ValueError):
        return False


def _model_accepts_kwarg(model: nn.Module, kwarg: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
        if kwarg in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        return False


def _model_accepts_ple(target: nn.Module) -> bool:
    """Return True iff `target` genuinely supports `ple_input_ids` (explicit param or PLE module)."""
    return (
        _model_declares_kwarg(target, "ple_input_ids")
        or hasattr(target, "ple_embed")
        or hasattr(target, "ple_embedding")
    )


def _frame_to_grid_rgb(
    frame: Any,
    *,
    preset: ResizePreset,
    target_size: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """Convert a PIL Image or HWC numpy array to a 128x32-aligned uint8 RGB grid (no silent excepts)."""
    from PIL import Image as _PILImage

    pil_img: Optional[_PILImage.Image] = None
    if isinstance(frame, _PILImage.Image):
        pil_img = frame.convert("RGB")
    elif isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] >= 3:
        arr = frame[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = _PILImage.fromarray(arr, mode="RGB")
    if pil_img is None:
        return None
    if target_size is not None:
        grid_w, grid_h = int(target_size[0]), int(target_size[1])
    else:
        grid_w, grid_h = smart_resize_128x32(pil_img.width, pil_img.height, preset=preset)
    if pil_img.size != (grid_w, grid_h):
        pil_img = pil_img.resize((grid_w, grid_h), resample=_PILImage.Resampling.BICUBIC)
    return np.asarray(pil_img, dtype=np.uint8).copy()


def _unwrap_peft_model(model: nn.Module) -> nn.Module:
    """Unwrap PEFT wrapper(s) cleanly to the underlying Hugging Face / PyTorch causal LM."""
    cur: Any = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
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


def _scatter_visual_embeds(
    embed_layer: nn.Module,
    input_ids: torch.Tensor,
    visual_embeds: Optional[torch.Tensor],
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> torch.Tensor:
    """Embed `input_ids [B, L]` and scatter `visual_embeds [N_vis, D]` into visual placeholder slots."""
    inputs_embeds = embed_layer(input_ids)
    if visual_embeds is None or visual_embeds.numel() == 0:
        return inputs_embeds
    vis_mask = (input_ids == video_token_id) | (input_ids == image_token_id)
    n_slots = int(vis_mask.sum().item())
    if n_slots != int(visual_embeds.shape[0]):
        raise ValueError(
            f"Visual slot count ({n_slots}) != visual_embeds.shape[0] ({visual_embeds.shape[0]})"
        )
    inputs_embeds = inputs_embeds.clone()
    inputs_embeds[vis_mask] = visual_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    return inputs_embeds


def _sample_next_token(logits_1d: torch.Tensor, temperature: float = 0.0) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d, dim=-1).item())
    probs = torch.softmax(logits_1d.float() / temperature, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def _forward_lm_with_embeds(
    model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    ple_input_ids: Optional[torch.Tensor] = None,
    cache: Any = None,
    use_cache: bool = True,
    last_token_only: bool = False,
) -> Tuple[torch.Tensor, Any]:
    """Run causal LM forward cleanly on Qwen3.5 / Qwen4 (transformers>=5.26), PEFT wrappers, or plain/mock LMs.

    Unwraps PEFT wrappers safely (while keeping PEFT forward hooks active and in-place LoRA layers intact)
    and routes directly through `base.model.language_model` + `base.lm_head` when available so that:
    1. `[4, B, L]` sparse 3D M-RoPE `position_ids` reach `Qwen3_5TextModel` / `Qwen4MoeTextModel`
       directly without `get_rope_index` / `compute_3d_position_ids` interference.
    2. `ple_input_ids` is passed ONLY to targets that explicitly declare `ple_input_ids` or own a
       PLE embedding module (preventing invalid kwargs on Qwen3.5 and duplicate-kwarg errors on Qwen4).
    3. `last_token_only=True` slices hidden states BEFORE `lm_head` even under `PeftModel`.
    4. Uses `cache=` when explicitly declared by `transformers>=5.26`, falling back to `past_key_values=`.
    """
    base = _unwrap_peft_model(model)
    inner = getattr(base, "model", None)
    lang_model = getattr(inner, "language_model", None) if inner is not None else None
    lm_head = getattr(base, "lm_head", None)

    if lang_model is not None and lm_head is not None:
        target = lang_model
        use_split_head = True
    else:
        target = base
        use_split_head = False

    kwargs: Dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "use_cache": use_cache,
    }
    if _model_declares_kwarg(target, "cache"):
        kwargs["cache"] = cache
    else:
        kwargs["past_key_values"] = cache

    if position_ids is not None and _model_accepts_kwarg(target, "position_ids"):
        kwargs["position_ids"] = position_ids
    if ple_input_ids is not None and _model_accepts_ple(target):
        kwargs["ple_input_ids"] = ple_input_ids

    peft_ctx = (
        model._enable_peft_forward_hooks()
        if hasattr(model, "_enable_peft_forward_hooks") and callable(model._enable_peft_forward_hooks)
        else nullcontext()
    )
    with peft_ctx:
        out = target(**kwargs)
        next_cache = getattr(out, "cache", None)
        if next_cache is None:
            next_cache = getattr(out, "past_key_values", None)

        if use_split_head:
            hidden = out.last_hidden_state[:, -1:, :] if last_token_only else out.last_hidden_state
            lm_head_param = next(lm_head.parameters(), None)
            if lm_head_param is not None and hidden.device != lm_head_param.device:
                hidden = hidden.to(lm_head_param.device)
            logits = lm_head(hidden)
        else:
            logits = out.logits[:, -1:, :] if last_token_only else out.logits
    return logits, next_cache


class StatefulSessionRunner:
    """Single-process GPU-resident stateful runner for real-time streaming & Stage 0 gates."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        protocol_tokens: ProtocolTokens,
        vit: Optional[FrozenStaticPairViT] = None,
        config: Optional[RunnerConfig] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.pt = protocol_tokens
        self.vit = vit
        self.config = config or RunnerConfig()

        self.model.eval()
        # Disable cuDNN SDPA dynamic-shape plan-rebuild stall on incremental kv_len (+1/token),
        # keeping FlashAttention / MemEfficient SDPA active (~3.5x lower decode latency on 80GB GPUs).
        if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        embed_layer = self._get_embed_layer() if hasattr(self.model, "get_input_embeddings") or hasattr(_unwrap_peft_model(self.model), "get_input_embeddings") else None
        embed_param = next(embed_layer.parameters(), None) if embed_layer is not None else None
        first_param = embed_param if embed_param is not None else next(self.model.parameters(), None)
        self.device = first_param.device if first_param is not None else torch.device("cpu")
        self.dtype = first_param.dtype if first_param is not None else torch.float32

        self.gate = DualKeyBeliefGate(self.config.gate_config)
        self.cursor = MRoPECursor(grid_hw=self.config.grid_hw or (22, 40), mode=self.config.mrope_mode)
        self.guard = FreshFrameGuard(
            tau_target_changed=self.config.tau_target_changed,
            max_ledger_entries=self.config.compaction_config.max_ledger_entries,
            coord_config=self.config.coord_config,
        )
        self.silence = DualSilenceController(
            allow_autonomous_sleep=self.config.allow_autonomous_sleep
        )
        self.compactor = SyncCompactor(self.config.compaction_config)

        self.past_key_values: Any = None
        self.last_logits: Optional[torch.Tensor] = None
        self.seq_len: int = 0
        self.has_active_keyframe: bool = False
        self.stale_keyframes: int = 0
        self.open_block: Optional[str] = None  # None | "think" | "say" | "act" | "note"
        self.unclosed_buffer: str = ""
        self._say_buffer: str = ""
        self._note_buffer: str = ""
        self.last_seen_frame_embeds: Optional[torch.Tensor] = None
        self._last_belief_rgb: Optional[np.ndarray] = None
        self.last_timestamp_sec: float = 0.0
        self.last_note: str = ""
        self.completed_goals: List[str] = []
        self.dialogue_history: List[str] = []
        self.active_zoom_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_ingest_compacted: bool = False
        self.last_ingest_compaction_ms: float = 0.0
        self._awaiting_user_reply_after_say: bool = False

    def _get_embed_layer(self) -> nn.Module:
        if hasattr(self.model, "get_input_embeddings"):
            return self.model.get_input_embeddings()
        base = _unwrap_peft_model(self.model)
        if hasattr(base, "get_input_embeddings"):
            return base.get_input_embeddings()
        raise AttributeError(f"Model {type(self.model)} does not implement get_input_embeddings()")

    @torch.inference_mode()
    def _forward_chunk(
        self,
        token_ids: Sequence[int],
        position_ids_4l: torch.Tensor,
        ple_input_ids: Sequence[int],
        visual_embeds: Optional[torch.Tensor] = None,
        reset_cache: bool = False,
    ) -> torch.Tensor:
        """Append a chunk into the persistent `DynamicCache` / DeltaNet recurrent state."""
        if reset_cache:
            self.past_key_values = None
            self.seq_len = 0

        ids_t = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        inputs_embeds = _scatter_visual_embeds(
            self._get_embed_layer(),
            ids_t,
            visual_embeds,
            video_token_id=self.pt.video_token_id,
            image_token_id=self.pt.image_token_id,
        )

        # Build [4, 1, ΔL] position_ids matching Qwen3.5 / Qwen4 native M-RoPE input shape.
        pos_4bl = position_ids_4l.unsqueeze(1).to(device=self.device, dtype=torch.long)
        total_len = self.seq_len + ids_t.shape[1]
        attn_mask = torch.ones((1, total_len), dtype=torch.long, device=self.device)
        ple_t = torch.tensor([list(ple_input_ids)], dtype=torch.long, device=self.device)

        logits, next_cache = _forward_lm_with_embeds(
            model=self.model,
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            position_ids=pos_4bl,
            ple_input_ids=ple_t,
            cache=self.past_key_values,
            use_cache=True,
            last_token_only=True,
        )
        self.past_key_values = next_cache
        self.seq_len = total_len
        self.last_logits = logits[:, -1, :]
        return self.last_logits

    def start_session(
        self,
        initial_frame_embeds: Optional[torch.Tensor] = None,
        initial_frame: Optional[FrameLike] = None,
        timestamp_sec: float = 0.0,
        user_goal: Optional[str] = None,
        preset: Optional[ResizePreset] = None,
    ) -> None:
        """Initialize a fresh session with full state reset, system prompt, optional goal, and first full keyframe."""
        self.past_key_values = None
        self.last_logits = None
        self.seq_len = 0
        self.has_active_keyframe = False
        self.stale_keyframes = 0
        self.open_block = None
        self.unclosed_buffer = ""
        self._say_buffer = ""
        self._note_buffer = ""
        self.last_seen_frame_embeds = None
        self._last_belief_rgb = None
        self.last_note = ""
        self.completed_goals.clear()
        self.dialogue_history.clear()
        self.active_zoom_bbox = None
        self.last_ingest_compacted = False
        self.last_ingest_compaction_ms = 0.0
        self._awaiting_user_reply_after_say = False
        self.last_timestamp_sec = float(timestamp_sec)
        self.cursor.reset()
        self.gate.reset()
        self.silence.reset()
        self.guard.reset()
        self.compactor.metrics.reset()
        if self.vit is not None and hasattr(self.vit, "reset_pregate"):
            self.vit.reset_pregate()

        if initial_frame_embeds is None and initial_frame is not None:
            if self.vit is None:
                raise ValueError("vit must be provided when passing raw initial_frame")
            eff_preset: ResizePreset = (
                preset if preset is not None else ("low_res" if self.config.mode == "video" else "default")
            )
            target_size = (
                None
                if self.config.grid_hw is None
                else (self.config.grid_hw[1] * 32, self.config.grid_hw[0] * 32)
            )
            encode_kwargs: Dict[str, Any] = {
                "preset": eff_preset,
                "target_size": target_size,
            }
            if self.config.pixel_pregate_max_diff > 0:
                encode_kwargs["pixel_pregate_max_diff"] = self.config.pixel_pregate_max_diff
            initial_frame_embeds = self.vit.encode_frame(initial_frame, **encode_kwargs)
            # Commit initial frame RGB into `_last_belief_rgb` so tick 1 can immediately pre-gate
            # zero-change frames without a redundant ViT pass (`P1-34`) and stay locked to `belief_ref` (`P0-06`).
            self._last_belief_rgb = _frame_to_grid_rgb(
                initial_frame,
                preset=eff_preset,
                target_size=(int(initial_frame_embeds.shape[1]) * 32, int(initial_frame_embeds.shape[0]) * 32),
            )

        if initial_frame_embeds is not None:
            if initial_frame_embeds.ndim != 3:
                raise ValueError(
                    f"Expected initial_frame_embeds [H, W, D], got shape {tuple(initial_frame_embeds.shape)}"
                )
            frame_hw = (int(initial_frame_embeds.shape[0]), int(initial_frame_embeds.shape[1]))
            self.cursor.grid_hw = frame_hw

        sys_prefix = render_system_prefix(
            self.config.system_prompt,
            reasoning_effort=self.config.reasoning_effort,
            model_family=self.config.model_family,
        )
        sys_ids = [int(i) for i in self.tokenizer.encode(sys_prefix, add_special_tokens=False)]
        if user_goal:
            self.silence.push_goal(user_goal)
            self.dialogue_history.append(f"{format_timestamp(timestamp_sec)} User: {user_goal}")
            usr_tick = build_user_input_tick(timestamp_sec, user_goal, self.tokenizer)
            sys_ids = sys_ids + usr_tick.token_ids

        res = self.cursor.step(sys_ids)
        self._forward_chunk(sys_ids, res.position_ids, res.ple_input_ids.tolist(), reset_cache=True)
        self.compactor.metrics.record_append_tick(len(sys_ids))

        if initial_frame_embeds is not None:
            self.ingest_frame_embeds(initial_frame_embeds, timestamp_sec=timestamp_sec, force_keyframe=True)

    def complete_goal(self, goal: Optional[str] = None) -> Optional[str]:
        """Pop a completed or timed-out goal from the active stack and record it for compaction `<note>`."""
        if goal is not None and goal in self.silence.goal_stack:
            self.silence.goal_stack.remove(goal)
            popped = goal
        else:
            popped = self.silence.pop_goal()
        if popped is not None:
            self.completed_goals.append(popped)
        return popped

    def clear_goals(self) -> None:
        """Mark all active goals complete and record them in `completed_goals`."""
        self.completed_goals.extend(self.silence.goal_stack)
        self.silence.clear_goals()

    def update_post_action_frame(
        self,
        fresh_frame_embeds: torch.Tensor,
        timestamp_sec: Optional[float] = None,
    ) -> None:
        """Anchor `last_seen_frame_embeds` on the post-action fresh frame so goal-switch compaction never uses a stale pre-action frame."""
        self.last_seen_frame_embeds = fresh_frame_embeds.detach().clone()
        if timestamp_sec is not None:
            self.last_timestamp_sec = float(timestamp_sec)

    @property
    def is_safe_point(self) -> bool:
        return self.open_block is None

    @torch.inference_mode()
    def generate_compaction_note(self, max_tokens: Optional[int] = None) -> str:
        """Generate a 1-step `<note>...</note>` cross-page summary from live KV state (`c3_watermark_model_note`)."""
        if self.last_logits is None:
            return self.last_note
        budget = int(max_tokens or self.compactor.config.max_note_tokens)
        note_open = [self.pt.note_start_id]
        res = self.cursor.step(note_open)
        self._forward_chunk(note_open, res.position_ids, res.ple_input_ids.tolist())
        gen_ids: List[int] = []
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        eos_ids = (
            {int(x) for x in raw_eos if x is not None}
            if isinstance(raw_eos, (list, tuple, set))
            else ({int(raw_eos)} if raw_eos is not None else set())
        )
        for _ in range(max(1, budget)):
            nxt = _sample_next_token(self.last_logits[0], temperature=0.0)
            if nxt == self.pt.note_end_id or nxt in eos_ids:
                break
            gen_ids.append(nxt)
            r1 = self.cursor.step([nxt])
            self._forward_chunk([nxt], r1.position_ids, r1.ple_input_ids.tolist())
        text = (
            self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if hasattr(self.tokenizer, "decode")
            else ""
        )
        if text:
            self.last_note = text
        return self.last_note

    def _execute_compaction(
        self,
        latest_frame_embeds: torch.Tensor,
        timestamp_sec: float,
        *,
        reason: str,
        note_text: Optional[str] = None,
    ) -> CompactedPrefix:
        """Rebuild the 5-section prefix with `s = 0` M-RoPE reset and re-prefill live KV/DeltaNet state."""
        t0 = time.perf_counter()
        resolved_note = note_text
        if resolved_note is None and self.compactor.config.uses_model_generated_note:
            resolved_note = self.generate_compaction_note()
        if resolved_note is None:
            resolved_note = self.last_note

        unclosed = (
            self.unclosed_buffer
            if self.open_block is not None and self.unclosed_buffer
            else None
        )
        prefix = self.compactor.build_prefix(
            system_prompt=self.config.system_prompt,
            goal_stack=self.silence.goal_stack,
            ledger_entries=self.guard.ledger,
            note_text=resolved_note,
            latest_keyframe_embeds=latest_frame_embeds,
            timestamp_sec=timestamp_sec,
            tokenizer=self.tokenizer,
            protocol_tokens=self.pt,
            mrope_mode=self.config.mrope_mode,
            unclosed_tail_text=unclosed,
            reason=reason,
            reasoning_effort=self.config.reasoning_effort,
            model_family=self.config.model_family,
            completed_goals=self.completed_goals,
            dialogue_lines=self.dialogue_history,
        )
        # Reset M-RoPE cursor & belief_ref synchronously and single-step Prefill the rebuilt prefix.
        self.cursor.grid_hw = (int(latest_frame_embeds.shape[0]), int(latest_frame_embeds.shape[1]))
        self.cursor.cursor = prefix.next_cursor
        self.cursor.seq_pos = prefix.next_seq_pos
        self.gate.reset(belief_ref=latest_frame_embeds)
        self.last_seen_frame_embeds = latest_frame_embeds.detach().clone()
        self._last_belief_rgb = None
        self.active_zoom_bbox = None
        self.has_active_keyframe = True
        self.stale_keyframes = 0

        self._forward_chunk(
            token_ids=prefix.token_ids,
            position_ids_4l=prefix.position_ids,
            ple_input_ids=prefix.ple_input_ids,
            visual_embeds=prefix.visual_embeds,
            reset_cache=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prefix.compaction_ms = elapsed_ms
        self.compactor.metrics.record_compaction(len(prefix.token_ids), compaction_ms=elapsed_ms)
        return prefix

    def compact_now(
        self,
        *,
        latest_frame_embeds: Optional[torch.Tensor] = None,
        timestamp_sec: Optional[float] = None,
        note_text: Optional[str] = None,
        reason: str = "manual_compact",
    ) -> Optional[CompactedPrefix]:
        """Force synchronous 5-section compaction immediately around the latest visual frame."""
        frame_embeds = latest_frame_embeds if latest_frame_embeds is not None else self.last_seen_frame_embeds
        if frame_embeds is None:
            return None
        ts = self.last_timestamp_sec if timestamp_sec is None else float(timestamp_sec)
        return self._execute_compaction(
            latest_frame_embeds=frame_embeds,
            timestamp_sec=ts,
            reason=reason,
            note_text=note_text,
        )

    def maybe_compact(
        self,
        latest_frame_embeds: torch.Tensor,
        timestamp_sec: float,
        incoming_keyframe: bool = False,
        note_text: Optional[str] = None,
        goal_switched: bool = False,
    ) -> Optional[CompactedPrefix]:
        """Trigger `16K` 5-section synchronous compaction if watermark / stale-keyframe condition met."""
        should, reason = self.compactor.should_compact(
            seq_len=self.seq_len,
            is_safe_point=self.is_safe_point,
            incoming_keyframe=incoming_keyframe,
            stale_keyframes=self.stale_keyframes,
            is_qwen4=bool(self.config.is_qwen4 or self.config.model_family == "qwen4"),
            goal_switched=goal_switched,
        )
        if not should:
            return None

        return self._execute_compaction(
            latest_frame_embeds=latest_frame_embeds,
            timestamp_sec=timestamp_sec,
            reason=reason,
            note_text=note_text,
        )

    def ingest_zoom_observation(
        self,
        zoom_embeds: torch.Tensor,
        bbox: Tuple[float, float, float, float],
        timestamp_sec: float,
        ack_id: Optional[int] = None,
    ) -> TickSegment:
        """Append an isolated Option A high-res zoom crop observation (``<|image_pad|>``).

        Never overwrites ``DualKeyBeliefGate.belief_ref`` or ``last_seen_frame_embeds``.
        Emits ``<t.t seconds>[ack #k: zoom_ready bbox=(x1,y1,x2,y2)]<|vision_start|><|image_pad|>...<|vision_end|>``
        and stores normalized ``self.active_zoom_bbox`` for deterministic ``zoom_click`` -> global mapping.
        """
        if zoom_embeds.ndim != 3:
            raise ValueError(f"Expected zoom_embeds [H, W, D], got {tuple(zoom_embeds.shape)}")
        x1, y1, x2, y2 = [float(c) for c in bbox]
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.0:
            norm_bbox = (x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)
            i_bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        else:
            norm_bbox = (x1, y1, x2, y2)
            i_bbox = (
                int(round(x1 * 1000.0)),
                int(round(y1 * 1000.0)),
                int(round(x2 * 1000.0)),
                int(round(y2 * 1000.0)),
            )
        if not (0.0 <= norm_bbox[0] < norm_bbox[2] <= 1.0 and 0.0 <= norm_bbox[1] < norm_bbox[3] <= 1.0):
            raise ValueError(f"Invalid zoom bbox: {bbox}")

        self.last_timestamp_sec = float(timestamp_sec)
        self.silence.on_real_event()
        self.active_zoom_bbox = norm_bbox

        k = self.guard.allocate_ack_id(ack_id)
        header_txt = (
            f"{format_timestamp(timestamp_sec)}"
            f"[ack #{k}: zoom_ready bbox=({i_bbox[0]},{i_bbox[1]},{i_bbox[2]},{i_bbox[3]})]"
        )
        header_ids = [int(i) for i in self.tokenizer.encode(header_txt, add_special_tokens=False)]
        h_z, w_z, d_z = zoom_embeds.shape
        vis_tok_ids, vis_coords = build_static_image_tokens(h_z, w_z)
        token_ids = header_ids + vis_tok_ids
        tick = TickSegment(
            tick_type="zoom_observation",
            token_ids=token_ids,
            ple_input_ids=list(token_ids),
            visual_coords=vis_coords,
            pad_count=0,
            is_keyframe=False,
            timestamp_sec=float(timestamp_sec),
        )
        flat_embeds = zoom_embeds.reshape(h_z * w_z, d_z).detach()
        # `<|image_pad|>` spans use their own independent local grid advance in mrope.py,
        # so arbitrary non-16:9 zoom crops never collide with the global streaming canvas `grid_hw`.
        self.ingest_tick(tick, visual_embeds=flat_embeds)
        return tick

    def resolve_action_to_global(self, step: ActionStep, *, clear_zoom: bool = True) -> ActionStep:
        """Map Option A local ``zoom_*`` actions deterministically to global normalized coordinates."""
        zoom_map = {
            ActionType.ZOOM_CLICK.value: ActionType.CLICK.value,
            ActionType.ZOOM_DOUBLE_CLICK.value: ActionType.DOUBLE_CLICK.value,
            ActionType.ZOOM_RIGHT_CLICK.value: ActionType.RIGHT_CLICK.value,
        }
        if step.action_type not in zoom_map:
            if clear_zoom and step.action_type != ActionType.ZOOM.value:
                self.active_zoom_bbox = None
            return step
        if self.active_zoom_bbox is None:
            raise RuntimeError(
                f"Cannot resolve {step.action_type}: no active_zoom_bbox in session!"
            )
        if step.x is None or step.y is None:
            raise ValueError(f"{step.action_type} requires local (x, y) coordinates")
        gx, gy = map_zoom_to_global(step.x, step.y, self.active_zoom_bbox, local_scale=1.0)
        if clear_zoom:
            self.active_zoom_bbox = None
        return ActionStep(
            action_type=zoom_map[step.action_type],
            width=step.width,
            height=step.height,
            x=gx,
            y=gy,
            params=dict(step.params),
        )

    def reject_no_active_zoom(
        self,
        step: ActionStep,
        timestamp_sec: Optional[float] = None,
    ) -> GuardDecision:
        """Reject an unmapped `zoom_*click` with `[ack #k: rejected: no_active_zoom]` and ingest the ack."""
        ts = self.last_timestamp_sec if timestamp_sec is None else float(timestamp_sec)
        gdec = self.guard.reject_no_active_zoom(step, timestamp_sec=ts)
        self.ingest_action_ack(ts, gdec)
        return gdec

    def reject_invalid_action(
        self,
        out: MicroTurnOutput,
        timestamp_sec: Optional[float] = None,
    ) -> GuardDecision:
        """Tell the model that the `<|act|>` block it just emitted was NOT executed.

        Without this ack a cut-off or unparseable action looks like a successful one in context, and
        the model carries on as if it had run. An unclosed block is closed first, so the ack is not
        read as more of its quoted text.
        """
        if out.stop_reason != "act_closed":
            res = self.cursor.step([self.pt.act_end_id])
            self._forward_chunk([self.pt.act_end_id], res.position_ids, res.ple_input_ids.tolist())
        ts = self.last_timestamp_sec if timestamp_sec is None else float(timestamp_sec)
        body = out.generated_text.rpartition(ACT_START)[2].replace(ACT_END, "")
        gdec = self.guard.reject_invalid_action(body, timestamp_sec=ts)
        self.ingest_action_ack(ts, gdec)
        return gdec

    def ingest_tick(
        self,
        tick: TickSegment,
        visual_embeds: Optional[torch.Tensor] = None,
    ) -> float:
        """Append a pre-built `TickSegment` into the live session KV/DeltaNet state. Returns latency ms."""
        t0 = time.perf_counter()
        res = self.cursor.step(tick.token_ids, visual_coords=tick.visual_coords or None)
        self._forward_chunk(
            token_ids=tick.token_ids,
            position_ids_4l=res.position_ids,
            ple_input_ids=res.ple_input_ids.tolist(),
            visual_embeds=visual_embeds,
        )
        self.compactor.metrics.record_append_tick(tick.num_tokens)
        if tick.is_keyframe:
            if self.has_active_keyframe:
                self.stale_keyframes += 1
            else:
                self.has_active_keyframe = True
        return (time.perf_counter() - t0) * 1000.0

    def ingest_frame_embeds(
        self,
        frame_embeds: torch.Tensor,
        timestamp_sec: float,
        is_gop_keyframe: bool = False,
        force_keyframe: bool = False,
        pixel_dirty_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[GateDecision, Optional[TickSegment], bool]:
        """Gate full-frame ViT embeddings, compact if needed, and append visual tick if dirty."""
        if frame_embeds.ndim != 3:
            raise ValueError(f"Expected frame_embeds [H, W, D], got shape {tuple(frame_embeds.shape)}")
        frame_hw = (int(frame_embeds.shape[0]), int(frame_embeds.shape[1]))

        self.last_timestamp_sec = float(timestamp_sec)
        decision = self.gate.step(
            frame_embeds=frame_embeds,
            timestamp_sec=timestamp_sec,
            is_gop_keyframe=is_gop_keyframe,
            force_keyframe=force_keyframe,
            pixel_dirty_mask=pixel_dirty_mask,
        )
        # Keep M-RoPE canvas grid_hw synced with live frame grid (supports arbitrary aspect ratio & monitor switch).
        if frame_hw != self.cursor.grid_hw:
            self.cursor.grid_hw = frame_hw
        self.last_seen_frame_embeds = frame_embeds.detach().clone()

        if not decision.has_visual_update:
            self.last_ingest_compacted = False
            self.last_ingest_compaction_ms = 0.0
            return (decision, None, False)

        # Global visual update supersedes any active zoom crop canvas.
        self.active_zoom_bbox = None
        self.silence.on_real_event()

        # Check soft/hard compaction with incoming keyframe (or hard watermark on sparse dirty frames) before appending.
        if decision.is_keyframe or self.seq_len >= self.compactor.config.hard_watermark_tokens:
            compacted = self.maybe_compact(
                latest_frame_embeds=frame_embeds,
                timestamp_sec=timestamp_sec,
                incoming_keyframe=decision.is_keyframe,
            )
            if compacted is not None:
                self.last_ingest_compacted = True
                self.last_ingest_compaction_ms = float(compacted.compaction_ms)
                compacted_tick = TickSegment(
                    tick_type="compaction_keyframe",
                    timestamp_sec=timestamp_sec,
                    token_ids=list(compacted.token_ids),
                    ple_input_ids=list(compacted.ple_input_ids),
                    visual_coords=list(compacted.visual_coords),
                    is_keyframe=True,
                )
                return (decision, compacted_tick, True)

        tick = build_visual_tick(
            l_before=self.seq_len,
            timestamp_sec=timestamp_sec,
            quad_coords=decision.quad_coords,
            tokenizer=self.tokenizer,
            protocol_tokens=self.pt,
            is_keyframe=decision.is_keyframe,
        )
        self.ingest_tick(tick, visual_embeds=decision.visual_embeds)
        self.last_ingest_compacted = False
        self.last_ingest_compaction_ms = 0.0
        return (decision, tick, False)

    def ingest_frame(
        self,
        frame: FrameLike,
        timestamp_sec: float,
        *,
        preset: Optional[ResizePreset] = None,
        target_size: Optional[Tuple[int, int]] = None,
        is_gop_keyframe: bool = False,
        force_keyframe: bool = False,
        emit_heartbeat_if_clean: bool = True,
    ) -> Tuple[GateDecision, Optional[TickSegment], bool]:
        """Encode a raw RGB frame via frozen static-pair ViT, gate, compact if needed, and optionally heartbeat."""
        if self.vit is None:
            raise ValueError("vit must be provided to call ingest_frame() with raw images")
        eff_target_size = target_size
        if eff_target_size is None and self.config.grid_hw is not None:
            eff_target_size = (self.config.grid_hw[1] * 32, self.config.grid_hw[0] * 32)
        eff_preset: ResizePreset = (
            preset if preset is not None else ("low_res" if self.config.mode == "video" else "default")
        )

        # P1-34: Compute fast pure-NumPy 32x32 pixel-cell dirty mask BEFORE running ViT!
        # When `pixel_pregate_max_diff > 0` (live inference) and 0 cells changed against committed
        # `_last_belief_rgb`, skip the 1.0-1.5s ViT encode completely!
        cur_rgb = _frame_to_grid_rgb(frame, preset=eff_preset, target_size=eff_target_size)
        pixel_dirty_mask: Optional[torch.Tensor] = None
        if (
            cur_rgb is not None
            and self._last_belief_rgb is not None
            and self._last_belief_rgb.shape == cur_rgb.shape
            and not force_keyframe
            and not is_gop_keyframe
        ):
            h_px, w_px = cur_rgb.shape[0] // 32, cur_rgb.shape[1] // 32
            diff = np.abs(
                cur_rgb.astype(np.int16) - self._last_belief_rgb.astype(np.int16)
            ).max(axis=-1)
            cell_counts = (diff > 12).reshape(h_px, 32, w_px, 32).sum(axis=(1, 3))
            min_dirty_px = (
                max(1, int(round(float(self.config.gate_config.pixel_dirty_cell_floor) * 1024.0)))
                if float(self.config.gate_config.pixel_dirty_cell_floor) > 0.0
                else 4
            )
            pixel_dirty_mask = torch.from_numpy(cell_counts >= min_dirty_px)
            if (
                self.config.pixel_pregate_max_diff > 0
                and self.last_seen_frame_embeds is not None
                and not bool(pixel_dirty_mask.any().item())
            ):
                self.last_timestamp_sec = float(timestamp_sec)
                clean_dec = GateDecision(
                    is_keyframe=False,
                    quad_coords=[],
                    visual_embeds=None,
                    dirty_ratio=0.0,
                    needs_confirm_frame=False,
                )
                hb_tick: Optional[TickSegment] = None
                hb_compacted = False
                if emit_heartbeat_if_clean:
                    hb_tick = self.ingest_wait_heartbeat(timestamp_sec)
                    hb_compacted = self.last_ingest_compacted
                else:
                    self.last_ingest_compacted = False
                    self.last_ingest_compaction_ms = 0.0
                return (clean_dec, hb_tick, hb_compacted)

        encode_kwargs: Dict[str, Any] = {
            "preset": eff_preset,
            "target_size": eff_target_size,
        }
        if self.config.pixel_pregate_max_diff > 0:
            encode_kwargs["pixel_pregate_max_diff"] = self.config.pixel_pregate_max_diff
        frame_embeds = self.vit.encode_frame(frame, **encode_kwargs)
        h_m, w_m = int(frame_embeds.shape[0]), int(frame_embeds.shape[1])
        if pixel_dirty_mask is not None and pixel_dirty_mask.shape != (h_m, w_m):
            pixel_dirty_mask = None
            cur_rgb = None

        decision, tick, compacted = self.ingest_frame_embeds(
            frame_embeds=frame_embeds,
            timestamp_sec=timestamp_sec,
            is_gop_keyframe=is_gop_keyframe,
            force_keyframe=force_keyframe,
            pixel_dirty_mask=pixel_dirty_mask,
        )
        # P0-06: Keep committed RGB belief 100% locked cell-for-cell to `gate.belief_ref`
        # across BOTH full keyframes AND sparse delta quads (prevents A->B->A vanished-popup split!).
        if cur_rgb is not None:
            if (
                decision.is_keyframe
                or compacted
                or self._last_belief_rgb is None
                or self._last_belief_rgb.shape != cur_rgb.shape
            ):
                self._last_belief_rgb = cur_rgb.copy()
            elif decision.quad_coords:
                for qh, qw0 in decision.quad_coords:
                    y0, y1 = int(qh) * 32, (int(qh) + 1) * 32
                    x0, x1 = int(qw0) * 32, (int(qw0) + 4) * 32
                    self._last_belief_rgb[y0:y1, x0:x1] = cur_rgb[y0:y1, x0:x1]
        if not decision.has_visual_update and not compacted and emit_heartbeat_if_clean:
            tick = self.ingest_wait_heartbeat(timestamp_sec)
            compacted = self.last_ingest_compacted
        return (decision, tick, compacted)

    def ingest_wait_heartbeat(self, timestamp_sec: float) -> TickSegment:
        """Append an empty `<t.t seconds>` wait-backoff heartbeat tick (0 visual jump)."""
        self.last_timestamp_sec = float(timestamp_sec)
        tick = build_wait_heartbeat_tick(timestamp_sec, self.tokenizer)
        self.ingest_tick(tick)
        compacted_prefix: Optional[CompactedPrefix] = None
        if self.last_seen_frame_embeds is not None and self.is_safe_point:
            compacted_prefix = self.maybe_compact(
                self.last_seen_frame_embeds, timestamp_sec=timestamp_sec
            )
        self.last_ingest_compacted = compacted_prefix is not None
        self.last_ingest_compaction_ms = (
            float(compacted_prefix.compaction_ms) if compacted_prefix is not None else 0.0
        )
        return tick

    def ingest_user_input(
        self,
        timestamp_sec: float,
        user_text: str,
        *,
        push_goal: bool = True,
    ) -> TickSegment:
        """Append a streaming user-input tick, optionally pushing onto verbatim goal stack and compacting on goal switch."""
        self.last_timestamp_sec = float(timestamp_sec)
        self._awaiting_user_reply_after_say = False
        compacted_prefix: Optional[CompactedPrefix] = None
        if push_goal:
            had_prior_goal = len(self.silence.goal_stack) > 0
            if (
                had_prior_goal
                and self.last_seen_frame_embeds is not None
                and self.is_safe_point
            ):
                # Compact PRIOR state before recording/appending the incoming live user utterance
                # so the new utterance ALWAYS lands as the active trailing tick right after Section 5!
                compacted_prefix = self.maybe_compact(
                    latest_frame_embeds=self.last_seen_frame_embeds,
                    timestamp_sec=timestamp_sec,
                    goal_switched=True,
                )
            self.silence.push_goal(user_text)
        else:
            self.silence.on_real_event()
        self.last_ingest_compacted = compacted_prefix is not None
        self.last_ingest_compaction_ms = (
            float(compacted_prefix.compaction_ms) if compacted_prefix is not None else 0.0
        )
        self.dialogue_history.append(f"{format_timestamp(timestamp_sec)} User: {user_text}")
        tick = build_user_input_tick(timestamp_sec, user_text, self.tokenizer)
        self.ingest_tick(tick)
        return tick

    def ingest_action_feedback(self, timestamp_sec: float, text: str) -> TickSegment:
        """Append a timestamped environment observation without changing goals or dialogue."""
        self.last_timestamp_sec = float(timestamp_sec)
        self.silence.on_real_event()
        # Reuse the escaped text encoding and trailing newline, bypassing user-input bookkeeping.
        tick = build_user_input_tick(timestamp_sec, text, self.tokenizer)
        tick.tick_type = "action_feedback"
        self.ingest_tick(tick)
        return tick

    def ingest_action_ack(
        self,
        timestamp_sec: float,
        guard_decision: GuardDecision,
        quad_coords: Optional[Sequence[Tuple[int, int]]] = None,
        visual_embeds: Optional[torch.Tensor] = None,
        user_text: Optional[str] = None,
        is_keyframe: bool = False,
        fresh_frame_embeds: Optional[torch.Tensor] = None,
    ) -> TickSegment:
        """Append deterministic action ack tick (plus optional co-occurring visual delta / user input)."""
        self.last_timestamp_sec = float(timestamp_sec)
        if fresh_frame_embeds is not None:
            self.last_seen_frame_embeds = fresh_frame_embeds.detach().clone()
        self.silence.on_real_event()
        tick = build_ack_tick(
            timestamp_sec=timestamp_sec,
            ack_id=guard_decision.ack_id,
            status=guard_decision.status,
            tokenizer=self.tokenizer,
            l_before=self.seq_len,
            quad_coords=quad_coords,
            user_text=user_text,
            protocol_tokens=self.pt,
            is_keyframe=is_keyframe,
        )
        self.ingest_tick(tick, visual_embeds=visual_embeds)
        return tick

    def verify_and_ack(
        self,
        step: ActionStep,
        timestamp_sec: float,
        *,
        fresh_frame: Optional[FrameLike] = None,
        fresh_frame_embeds: Optional[torch.Tensor] = None,
        pre_act_embeds: Optional[torch.Tensor] = None,
        user_input_pending: bool = False,
        pixel_changed_override: Optional[bool] = None,
    ) -> Tuple[GuardDecision, Optional[GateDecision]]:
        """Run `+16.7ms` fresh-frame guard, register gate exemption or compute rejection delta, and ingest ack."""
        if fresh_frame_embeds is None and fresh_frame is not None:
            if self.vit is None:
                raise ValueError("vit must be provided when passing raw fresh_frame to verify_and_ack()")
            locked_size = (self.cursor.grid_hw[1] * 32, self.cursor.grid_hw[0] * 32)
            fresh_frame_embeds = self.vit.encode_frame(fresh_frame, target_size=locked_size)

        ref_pre_act = pre_act_embeds if pre_act_embeds is not None else self.last_seen_frame_embeds
        gdec = self.guard.evaluate(
            step=step,
            timestamp_sec=timestamp_sec,
            pre_act_embeds=ref_pre_act,
            fresh_embeds=fresh_frame_embeds,
            user_input_pending=user_input_pending,
            pixel_changed_override=pixel_changed_override,
        )
        gate_dec: Optional[GateDecision] = None
        if gdec.dispatched:
            if step.bbox is not None or step.has_point:
                self.gate.register_action_target(
                    timestamp_ms=float(timestamp_sec) * 1000.0,
                    norm_xy=(float(step.x), float(step.y)) if step.has_point else None,
                    norm_bbox=step.bbox,
                )
            self.ingest_action_ack(
                timestamp_sec=timestamp_sec,
                guard_decision=gdec,
                fresh_frame_embeds=fresh_frame_embeds,
            )
        else:
            if fresh_frame_embeds is not None:
                gate_dec = self.gate.step(fresh_frame_embeds, timestamp_sec=timestamp_sec)
                has_vis = bool(gate_dec.quad_coords)
                self.ingest_action_ack(
                    timestamp_sec=timestamp_sec,
                    guard_decision=gdec,
                    quad_coords=gate_dec.quad_coords if has_vis else None,
                    visual_embeds=gate_dec.visual_embeds if has_vis else None,
                    is_keyframe=gate_dec.is_keyframe if has_vis else False,
                    fresh_frame_embeds=fresh_frame_embeds,
                )
            else:
                self.ingest_action_ack(
                    timestamp_sec=timestamp_sec,
                    guard_decision=gdec,
                )
        return (gdec, gate_dec)

    @torch.inference_mode()
    def decode_micro_turn(
        self,
        external_event_pending: Optional[Callable[[], bool]] = None,
        awaiting_user_reply: bool = False,
        temperature: Optional[float] = None,
        on_token: Optional[Callable[[int, str, float], None]] = None,
    ) -> MicroTurnOutput:
        """Run dual-watermark autoregressive decoding from the single `lm_head`.

        - `<|wait|>` / `<|sleep|>`: 1-token immediate stop (never wrapped in `<think>`).
        - `<|act|>`: atomic protection up to `B_hard = 28` tokens (256 once the block contains a
          text-carrying `type(` / `select(`) ignoring mid-action interrupts
          and never truncated mid-block by `max_uninterrupted_tokens`.
        - `<note>...</note>`: captures summary text into `self.last_note` for 16K compaction Section 4.
        - `<think>` / `<|say|>`: soft clause safe-point (`B_soft = 12..16` tokens) when
          `external_event_pending()` returns True (zero artificial yield token inserted!).
        """
        if self.last_logits is None:
            raise RuntimeError("Session has no prefilled context; call start_session() first.")

        t0 = time.perf_counter()
        temp = self.config.temperature if temperature is None else float(temperature)
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        if raw_eos is None:
            eos_ids: set[int] = set()
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos if x is not None}
        else:
            eos_ids = {int(raw_eos)}

        generated_ids: List[int] = []
        generated_pieces: List[str] = []
        decoded_so_far = ""
        stop_reason = "max_tokens"

        def _decode_incremental(tid: int) -> str:
            nonlocal decoded_so_far
            if hasattr(self.tokenizer, "decode"):
                # Incremental full-prefix decode avoids splitting multi-byte UTF-8 CJK characters (`P2`).
                full_dec = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                if full_dec.startswith(decoded_so_far):
                    piece_txt = full_dec[len(decoded_so_far) :]
                    decoded_so_far = full_dec
                    return piece_txt
                # Handle replacement char \ufffd resolving into a full multi-byte character on next byte token.
                if "\ufffd" in decoded_so_far and "\ufffd" not in full_dec:
                    common = 0
                    for a, b in zip(decoded_so_far, full_dec):
                        if a != b:
                            break
                        common += 1
                    decoded_so_far = full_dec
                    return full_dec[common:]
                decoded_so_far = full_dec
                return self.tokenizer.decode([tid], skip_special_tokens=False)
            piece_txt = self.tokenizer.convert_ids_to_tokens(tid)
            decoded_so_far += piece_txt
            return piece_txt

        def _act_budget_exhausted() -> bool:
            cfg = self.config
            if act_tokens_in_block < cfg.hard_act_budget:
                return False
            if _TEXT_ACTION_RE.search(decoded_so_far.rpartition(ACT_START)[2]) is None:
                return True
            return act_tokens_in_block >= max(cfg.hard_act_budget, cfg.hard_type_act_budget)

        mode = self.open_block or "text"
        act_tokens_in_block = 0
        soft_tokens_in_turn = 0
        silence_transition: Optional[SilenceTransition] = None

        max_steps = self.config.max_uninterrupted_tokens
        steps_taken = 0

        while True:
            if steps_taken >= max_steps and self.open_block != "act":
                break
            if self.open_block == "act" and _act_budget_exhausted():
                self.open_block = None
                stop_reason = "act_hard_cap"
                break

            eff_awaiting = bool(awaiting_user_reply or self._awaiting_user_reply_after_say)
            next_logits = self.last_logits[0]
            if (
                self.open_block not in ("act", "note")
                and self.silence.forbids_initial_sleep
                and not eff_awaiting
                and 0 <= self.pt.sleep_id < int(next_logits.shape[-1])
            ):
                # Mask `<|sleep|>` BEFORE sampling while a brand-new user goal has zero `<|act|>`/`<|say|>`
                # emitted yet, so a spurious `<|sleep|>` never enters persistent KV or triggers a spin loop.
                next_logits = next_logits.clone()
                next_logits[self.pt.sleep_id] = float("-inf")
            next_id = _sample_next_token(next_logits, temperature=temp)

            # Check EOS BEFORE advancing persistent KV / DeltaNet cache so EOS never pollutes live state!
            if next_id in eos_ids:
                self.open_block = None
                self.unclosed_buffer = ""
                stop_reason = "eos"
                break

            generated_ids.append(next_id)
            piece = _decode_incremental(next_id)
            generated_pieces.append(piece)
            if on_token is not None:
                on_token(next_id, piece, time.monotonic())

            # Advance persistent KV + DeltaNet cache by 1 token.
            res = self.cursor.step([next_id])
            self._forward_chunk([next_id], res.position_ids, res.ple_input_ids.tolist())
            steps_taken += 1

            # 1. Immediate 1-token silence tokens (when not inside <|act|> or <note>).
            if self.open_block not in ("act", "note"):
                if next_id == self.pt.wait_id:
                    silence_transition = self.silence.on_wait_emitted()
                    stop_reason = "wait"
                    mode = "wait"
                    break
                if next_id == self.pt.sleep_id:
                    eff_awaiting = bool(awaiting_user_reply or self._awaiting_user_reply_after_say)
                    self._awaiting_user_reply_after_say = False
                    silence_transition = self.silence.on_sleep_emitted(
                        awaiting_user_reply=eff_awaiting
                    )
                    if silence_transition.completed_goals:
                        self.completed_goals.extend(silence_transition.completed_goals)
                    stop_reason = "sleep"
                    mode = silence_transition.effective_mode
                    break

            # 2. Block openers / closers.
            if next_id == self.pt.act_start_id and self.open_block not in ("note", "act"):
                self.open_block = "act"
                mode = "act"
                act_tokens_in_block = 1
                self.silence.on_model_action_or_say()
                continue

            if self.open_block == "act":
                act_tokens_in_block += 1
                if next_id == self.pt.act_end_id:
                    self.open_block = None
                    stop_reason = "act_closed"
                    break
                if _act_budget_exhausted():
                    self.open_block = None
                    stop_reason = "act_hard_cap"
                    break
                # Atomic protection: ignore external_event_pending inside <|act|>!
                continue

            if next_id == self.pt.note_start_id and self.open_block != "note":
                self.open_block = "note"
                mode = "note"
                self._note_buffer = ""
                self.unclosed_buffer = piece
                self.silence.on_real_event()
                continue

            if self.open_block == "note":
                if next_id == self.pt.note_end_id:
                    self.last_note = self._note_buffer.strip()
                    self._note_buffer = ""
                    self.open_block = None
                    self.unclosed_buffer = ""
                    stop_reason = "closed_block"
                    mode = "note"
                    break
                self._note_buffer += piece
                self.unclosed_buffer += piece
                continue

            if next_id == self.pt.say_start_id:
                self.open_block = "say"
                mode = "say"
                self._say_buffer = ""
                soft_tokens_in_turn = 0
                self.silence.on_model_action_or_say()
            elif self.pt.think_start_id is not None and next_id == self.pt.think_start_id:
                self.silence.on_real_event()
                short_circuit_think = (
                    self.config.reasoning_effort == "off"
                    or (
                        self.config.model_family == "qwen3_5"
                        and not self.config.is_qwen4
                        and self.config.enable_thinking is False
                    )
                )
                if short_circuit_think and self.pt.think_end_id is not None:
                    # Short-circuit <think> immediately under Qwen4 reasoning_effort="off" (`</think>`)
                    # or Qwen3.5 native enable_thinking=False (`\n\n</think>`) without wrapping <|wait|>/<|sleep|>.
                    if self.config.model_family == "qwen4" or self.config.is_qwen4:
                        close_ids = [self.pt.think_end_id]
                    else:
                        nl_ids = [int(i) for i in self.tokenizer.encode("\n\n", add_special_tokens=False)]
                        close_ids = nl_ids + [self.pt.think_end_id]
                    for cid in close_ids:
                        generated_ids.append(cid)
                        cpiece = _decode_incremental(cid)
                        generated_pieces.append(cpiece)
                        if on_token is not None:
                            on_token(cid, cpiece, time.monotonic())
                    res_close = self.cursor.step(close_ids)
                    self._forward_chunk(close_ids, res_close.position_ids, res_close.ple_input_ids.tolist())
                    steps_taken += len(close_ids)
                    self.open_block = None
                    self.unclosed_buffer = ""
                    soft_tokens_in_turn = 0
                    mode = "think"
                    if external_event_pending is not None and external_event_pending():
                        stop_reason = "clause_yield"
                        break
                    continue
                self.open_block = "think"
                mode = "think"
                soft_tokens_in_turn = 0
            elif next_id == self.pt.say_end_id and self.open_block == "say":
                self.open_block = None
                self.unclosed_buffer = ""
                stop_reason = "closed_block"
                break
            elif (
                self.pt.think_end_id is not None
                and next_id == self.pt.think_end_id
                and self.open_block == "think"
            ):
                self.open_block = None
                self.unclosed_buffer = ""
                soft_tokens_in_turn = 0
                if external_event_pending is not None and external_event_pending():
                    stop_reason = "clause_yield"
                    break
                # Continue smoothly if think closed and no external event arrived (e.g., straight into <|act|>)
                continue
            elif self.open_block is None and mode == "think" and piece.strip():
                mode = "text"

            # 3. Soft clause safe-point yielding for <think> / <|say|> (12..16 tokens + punctuation).
            soft_tokens_in_turn += 1
            if self.open_block in ("think", "say"):
                self.unclosed_buffer += piece
                if self.open_block == "say" and next_id != self.pt.say_start_id:
                    self._say_buffer += piece
                has_event = external_event_pending is not None and external_event_pending()
                if has_event and soft_tokens_in_turn >= self.config.soft_budget_min:
                    at_punct = any(ch in CLAUSE_PUNCTUATION for ch in piece)
                    if at_punct or soft_tokens_in_turn >= self.config.soft_budget_max:
                        stop_reason = "clause_yield"
                        break

        # Never leave open_block stuck in "act" on exit.
        if self.open_block == "act":
            self.open_block = None

        gen_text = decoded_so_far if decoded_so_far else "".join(generated_pieces)
        if stop_reason == "closed_block" and mode == "say":
            # Record verbatim Assistant <|say|> utterance (including multi-call spans) for C2 dialogue history.
            if SAY_START in gen_text:
                say_span = gen_text[gen_text.find(SAY_START) :].strip()
                say_body_text = say_span[len(SAY_START) :].replace(SAY_END, "").strip()
            else:
                say_body_text = self._say_buffer.strip()
                say_span = f"{SAY_START}{say_body_text}{SAY_END}" if say_body_text else ""
            self._say_buffer = ""
            self._awaiting_user_reply_after_say = say_expects_user_reply(say_body_text)
            if say_span:
                self.dialogue_history.append(
                    f"{format_timestamp(self.last_timestamp_sec)} Assistant: {say_span}"
                )
        elif stop_reason != "sleep":
            self._awaiting_user_reply_after_say = False
        parsed_action: Optional[ActionStep] = None
        if stop_reason == "act_closed":
            try:
                h_m, w_m = self.gate.grid_hw or self.cursor.grid_hw or (22, 40)
                parsed_action = parse_action_text(
                    gen_text,
                    width=w_m * 32,
                    height=h_m * 32,
                    coord_config=self.config.coord_config,
                )
            except ValueError:
                parsed_action = None
            if parsed_action is not None and parsed_action.action_type in (
                ActionType.TERMINATE.value,
                ActionType.REFUSE.value,
            ):
                self.clear_goals()
                self.silence.mode = "sleep"
        elif "<tool_call>" in gen_text and "</tool_call>" in gen_text and self.open_block is None:
            # The single-turn Bucket 3 format (`<tool_call>{json}</tool_call>`) occasionally leaks into
            # the live stream (seen after a long first-tick <think>). Execute it like the `<|act|>` it
            # stands for, so the turn gets an action_seq / ack instead of silently doing nothing.
            h_m, w_m = self.gate.grid_hw or self.cursor.grid_hw or (22, 40)
            tool_action = parse_streaming_tool_call(
                gen_text,
                width=w_m * 32,
                height=h_m * 32,
                coord_config=self.config.coord_config,
            )
            if tool_action is not None:
                parsed_action = tool_action
                mode = "act"
                stop_reason = "tool_call"
                self.silence.on_model_action_or_say()
                if parsed_action.action_type in (
                    ActionType.TERMINATE.value,
                    ActionType.REFUSE.value,
                ):
                    self.clear_goals()
                    self.silence.mode = "sleep"

        if generated_ids:
            self.compactor.metrics.record_append_tick(len(generated_ids))

        # Measure decode_ms strictly BEFORE post-turn 16K compaction.
        decode_ms = (time.perf_counter() - t0) * 1000.0

        compacted_now = False
        compaction_ms = 0.0
        if (
            stop_reason in ("wait", "sleep")
            and self.is_safe_point
            and self.last_seen_frame_embeds is not None
        ):
            with torch.inference_mode(False):
                compacted_prefix = self.maybe_compact(
                    latest_frame_embeds=self.last_seen_frame_embeds,
                    timestamp_sec=self.last_timestamp_sec,
                )
            if compacted_prefix is not None:
                compacted_now = True
                compaction_ms = float(compacted_prefix.compaction_ms)

        return MicroTurnOutput(
            generated_ids=generated_ids,
            generated_text=gen_text,
            stop_reason=stop_reason,
            mode=mode,
            parsed_action=parsed_action,
            silence_transition=silence_transition,
            decode_ms=decode_ms,
            compacted=compacted_now,
            compaction_ms=compaction_ms,
        )


@torch.inference_mode()
def verify_incremental_logit_parity(
    model: nn.Module,
    chunk_token_ids: Sequence[Sequence[int]],
    chunk_visual_coords: Sequence[Optional[Sequence[Tuple[int, int]]]],
    chunk_visual_embeds: Sequence[Optional[torch.Tensor]],
    grid_hw: Tuple[int, int],
    mrope_mode: MRoPEMode = "full_canvas",
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
) -> Dict[str, float]:
    """Compare single full-sequence forward logits against incremental `past_key_values` forward logits.

    Required by Blueprint §4.2 & Stage 0 verification (catches M-RoPE / DeltaNet / Qwen4 PLE cache drift).
    """
    model.eval()
    embed_layer = (
        model.get_input_embeddings()
        if hasattr(model, "get_input_embeddings")
        else _unwrap_peft_model(model).get_input_embeddings()
    )
    embed_param = next(embed_layer.parameters(), None)
    first_param = embed_param if embed_param is not None else next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")

    # 1. Single full-sequence forward pass
    full_ids: List[int] = []
    full_coords: List[Tuple[int, int]] = []
    vis_embed_chunks: List[torch.Tensor] = []
    for tids, coords, vemb in zip(chunk_token_ids, chunk_visual_coords, chunk_visual_embeds):
        full_ids.extend(int(i) for i in tids)
        if coords:
            full_coords.extend(coords)
        if vemb is not None and vemb.numel() > 0:
            vis_embed_chunks.append(vemb)

    full_vis_embeds = torch.cat(vis_embed_chunks, dim=0) if vis_embed_chunks else None
    full_mrope = compute_sparse_mrope_positions(
        full_ids,
        full_coords or None,
        grid_hw=grid_hw,
        mode=mrope_mode,
        video_token_id=video_token_id,
        image_token_id=image_token_id,
    )
    full_ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
    full_embeds = _scatter_visual_embeds(
        embed_layer, full_ids_t, full_vis_embeds, video_token_id=video_token_id, image_token_id=image_token_id
    )
    full_logits_raw, _ = _forward_lm_with_embeds(
        model=model,
        inputs_embeds=full_embeds,
        attention_mask=torch.ones((1, len(full_ids)), dtype=torch.long, device=device),
        position_ids=full_mrope.position_ids.unsqueeze(1).to(device),
        ple_input_ids=full_mrope.ple_input_ids.unsqueeze(0).to(device),
        cache=None,
        use_cache=False,
    )
    full_logits = full_logits_raw.float()  # [1, L, V]

    # 2. Chunk-by-chunk incremental forward pass with persistent cache
    cursor = MRoPECursor(grid_hw=grid_hw, mode=mrope_mode, video_token_id=video_token_id, image_token_id=image_token_id)
    past_kv = None
    seq_len = 0
    inc_logits_list: List[torch.Tensor] = []

    for tids, coords, vemb in zip(chunk_token_ids, chunk_visual_coords, chunk_visual_embeds):
        mres = cursor.step(tids, visual_coords=coords or None)
        ids_t = torch.tensor([list(tids)], dtype=torch.long, device=device)
        emb = _scatter_visual_embeds(
            embed_layer, ids_t, vemb, video_token_id=video_token_id, image_token_id=image_token_id
        )
        seq_len += len(tids)
        chunk_logits, past_kv = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=emb,
            attention_mask=torch.ones((1, seq_len), dtype=torch.long, device=device),
            position_ids=mres.position_ids.unsqueeze(1).to(device),
            ple_input_ids=mres.ple_input_ids.unsqueeze(0).to(device),
            cache=past_kv,
            use_cache=True,
        )
        inc_logits_list.append(chunk_logits.float())

    inc_logits = torch.cat(inc_logits_list, dim=1)
    diff = (full_logits - inc_logits).abs()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "last_token_max_abs_diff": float(diff[:, -1, :].max().item()),
        "top1_match_rate": float(
            (full_logits.argmax(dim=-1) == inc_logits.argmax(dim=-1)).float().mean().item()
        ),
        "seq_len": float(len(full_ids)),
    }
