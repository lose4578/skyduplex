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
  - `<|act|>` -> atomic hard budget `B_hard = 28` tokens: ignores mid-action interrupts until
    `<|/act|>` closes (or hits 28 tokens), then triggers `+16.7ms` fresh-frame guard.
- Includes `verify_incremental_logit_parity()` checking single full-forward vs tick-by-tick
  incremental `past_key_values` forward logit parity (required by Blueprint §4.2 & Stage 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from skydive.perception.gate import DualKeyBeliefGate, DualKeyGateConfig, GateDecision
from skydive.perception.vit_wrapper import FrameLike, FrozenStaticPairViT
from skydive.protocol.ir import ActionStep, CoordConfig, parse_action_text
from skydive.protocol.mrope import MRoPECursor, MRoPEMode, compute_sparse_mrope_positions
from skydive.protocol.ticks import (
    AckStatus,
    TickSegment,
    build_ack_tick,
    build_user_input_tick,
    build_visual_tick,
    build_wait_heartbeat_tick,
)
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    ProtocolTokens,
)
from skydive.runner.compaction import CompactedPrefix, CompactionConfig, SyncCompactor
from skydive.runner.guard import DualSilenceController, FreshFrameGuard, GuardDecision, SilenceTransition

CLAUSE_PUNCTUATION = frozenset(".,;!?，。；！？\n")


@dataclass
class RunnerConfig:
    """Configuration for `StatefulSessionRunner`."""

    grid_hw: Tuple[int, int] = (22, 40)
    mrope_mode: MRoPEMode = "full_canvas"
    soft_budget_min: int = 12
    soft_budget_max: int = 16
    hard_act_budget: int = 28
    max_uninterrupted_tokens: int = 128
    system_prompt: str = (
        "You are Skydive, a real-time full-duplex visual agent. "
        "Emit <|wait|> when idle with active goals, <|sleep|> only when all goals are done, "
        "<|act|>...<|/act|> for atomic actions, and <|say|>...<|/say|> to speak."
    )
    coord_config: CoordConfig = field(default_factory=CoordConfig)
    gate_config: DualKeyGateConfig = field(default_factory=DualKeyGateConfig)
    compaction_config: CompactionConfig = field(default_factory=CompactionConfig)
    tau_target_changed: float = 0.06
    is_qwen4: bool = False
    temperature: float = 0.0  # greedy default for deterministic evals


@dataclass
class MicroTurnOutput:
    """Output produced by one micro-turn of `StatefulSessionRunner`."""

    generated_ids: List[int]
    generated_text: str
    stop_reason: str  # "wait" | "sleep" | "act_closed" | "act_hard_cap" | "clause_yield" | "closed_block" | "eos" | "max_tokens"
    mode: str  # "wait" | "sleep" | "think" | "say" | "act" | "text"
    parsed_action: Optional[ActionStep] = None
    silence_transition: Optional[SilenceTransition] = None
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    compacted: bool = False


def _model_accepts_kwarg(model: nn.Module, kwarg: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
        if kwarg in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        return False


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
    """Run causal LM forward cleanly on Qwen3.5 / Qwen4 (transformers>=5.26) or plain/mock LMs.

    Routes directly through `model.model.language_model` + `model.lm_head` when available so that:
    1. `[4, B, L]` sparse 3D M-RoPE `position_ids` reach `Qwen3_5TextModel` / `Qwen4MoeTextModel`
       directly without `get_rope_index` / `compute_3d_position_ids` interference.
    2. `ple_input_ids` is passed straight into `Qwen4MoeTextModel` without triggering
       `Qwen4MoeModel.forward`'s `reverse_embedding()` + duplicate-kwarg `TypeError`.
    3. Uses `cache=` when supported by `transformers>=5.26` (avoiding deprecation warnings),
       falling back to `past_key_values=` on older/mock modules.
    """
    inner = getattr(model, "model", None)
    lang_model = getattr(inner, "language_model", None) if inner is not None else None
    lm_head = getattr(model, "lm_head", None)

    if lang_model is not None and lm_head is not None:
        target = lang_model
        use_split_head = True
    else:
        target = model
        use_split_head = False

    kwargs: Dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "use_cache": use_cache,
    }
    if _model_accepts_kwarg(target, "cache"):
        kwargs["cache"] = cache
    else:
        kwargs["past_key_values"] = cache

    if position_ids is not None and _model_accepts_kwarg(target, "position_ids"):
        kwargs["position_ids"] = position_ids
    if ple_input_ids is not None and _model_accepts_kwarg(target, "ple_input_ids"):
        kwargs["ple_input_ids"] = ple_input_ids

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
        embed_layer = self._get_embed_layer() if hasattr(self.model, "get_input_embeddings") else None
        embed_param = next(embed_layer.parameters(), None) if embed_layer is not None else None
        first_param = embed_param if embed_param is not None else next(self.model.parameters(), None)
        self.device = first_param.device if first_param is not None else torch.device("cpu")
        self.dtype = first_param.dtype if first_param is not None else torch.float32
        self._accepts_ple = _model_accepts_kwarg(self.model, "ple_input_ids")
        self._accepts_pos = _model_accepts_kwarg(self.model, "position_ids")

        self.gate = DualKeyBeliefGate(self.config.gate_config)
        self.cursor = MRoPECursor(grid_hw=self.config.grid_hw, mode=self.config.mrope_mode)
        self.guard = FreshFrameGuard(
            tau_target_changed=self.config.tau_target_changed,
            max_ledger_entries=self.config.compaction_config.max_ledger_entries,
            coord_config=self.config.coord_config,
        )
        self.silence = DualSilenceController()
        self.compactor = SyncCompactor(self.config.compaction_config)

        self.past_key_values: Any = None
        self.last_logits: Optional[torch.Tensor] = None
        self.seq_len: int = 0
        self.has_active_keyframe: bool = False
        self.stale_keyframes: int = 0
        self.open_block: Optional[str] = None  # None | "think" | "say" | "act"
        self.unclosed_buffer: str = ""
        self.last_seen_frame_embeds: Optional[torch.Tensor] = None
        self.last_timestamp_sec: float = 0.0
        self.last_note: str = ""

    def _get_embed_layer(self) -> nn.Module:
        if hasattr(self.model, "get_input_embeddings"):
            return self.model.get_input_embeddings()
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
    ) -> None:
        """Initialize a fresh session with system prompt, optional goal, and first full keyframe."""
        self.past_key_values = None
        self.last_logits = None
        self.seq_len = 0
        self.has_active_keyframe = False
        self.stale_keyframes = 0
        self.open_block = None
        self.unclosed_buffer = ""
        self.last_timestamp_sec = float(timestamp_sec)
        self.cursor.reset()
        self.gate.reset()

        sys_ids = [int(i) for i in self.tokenizer.encode(self.config.system_prompt + "\n", add_special_tokens=False)]
        if user_goal:
            self.silence.push_goal(user_goal)
            usr_tick = build_user_input_tick(timestamp_sec, user_goal, self.tokenizer)
            sys_ids = sys_ids + usr_tick.token_ids

        res = self.cursor.step(sys_ids)
        self._forward_chunk(sys_ids, res.position_ids, res.ple_input_ids.tolist(), reset_cache=True)
        self.compactor.metrics.record_append_tick(len(sys_ids))

        if initial_frame_embeds is None and initial_frame is not None:
            if self.vit is None:
                raise ValueError("vit must be provided when passing raw initial_frame")
            initial_frame_embeds = self.vit.encode_frame(initial_frame)

        if initial_frame_embeds is not None:
            self.ingest_frame_embeds(initial_frame_embeds, timestamp_sec=timestamp_sec, force_keyframe=True)

    @property
    def is_safe_point(self) -> bool:
        return self.open_block is None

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
            is_qwen4=self.config.is_qwen4,
            goal_switched=goal_switched,
        )
        if not should:
            return None

        unclosed = self.unclosed_buffer if reason == "hard_watermark" and self.open_block is not None else None
        prefix = self.compactor.build_prefix(
            system_prompt=self.config.system_prompt,
            goal_stack=self.silence.goal_stack,
            ledger_entries=self.guard.ledger,
            note_text=note_text if note_text is not None else self.last_note,
            latest_keyframe_embeds=latest_frame_embeds,
            timestamp_sec=timestamp_sec,
            tokenizer=self.tokenizer,
            protocol_tokens=self.pt,
            mrope_mode=self.config.mrope_mode,
            unclosed_tail_text=unclosed,
            reason=reason,
        )
        # Reset M-RoPE cursor & belief_ref synchronously and single-step Prefill the rebuilt prefix.
        self.cursor.cursor = prefix.next_cursor
        self.cursor.seq_pos = prefix.next_seq_pos
        self.gate.reset(belief_ref=latest_frame_embeds)
        self.last_seen_frame_embeds = latest_frame_embeds.detach().clone()
        self.has_active_keyframe = True
        self.stale_keyframes = 0

        self._forward_chunk(
            token_ids=prefix.token_ids,
            position_ids_4l=prefix.position_ids,
            ple_input_ids=prefix.ple_input_ids,
            visual_embeds=prefix.visual_embeds,
            reset_cache=True,
        )
        self.compactor.metrics.record_compaction(len(prefix.token_ids))
        return prefix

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
    ) -> Tuple[GateDecision, Optional[TickSegment], bool]:
        """Gate full-frame ViT embeddings, compact if needed, and append visual tick if dirty."""
        self.last_timestamp_sec = float(timestamp_sec)
        decision = self.gate.step(
            frame_embeds=frame_embeds,
            timestamp_sec=timestamp_sec,
            is_gop_keyframe=is_gop_keyframe,
            force_keyframe=force_keyframe,
        )
        self.last_seen_frame_embeds = frame_embeds.detach().clone()

        if not decision.has_visual_update:
            return (decision, None, False)

        self.silence.on_real_event()

        # Check soft/hard compaction with incoming keyframe before appending.
        if decision.is_keyframe:
            compacted = self.maybe_compact(
                latest_frame_embeds=frame_embeds,
                timestamp_sec=timestamp_sec,
                incoming_keyframe=True,
            )
            if compacted is not None:
                return (decision, None, True)

        tick = build_visual_tick(
            l_before=self.seq_len,
            timestamp_sec=timestamp_sec,
            quad_coords=decision.quad_coords,
            tokenizer=self.tokenizer,
            protocol_tokens=self.pt,
            is_keyframe=decision.is_keyframe,
        )
        self.ingest_tick(tick, visual_embeds=decision.visual_embeds)
        return (decision, tick, False)

    def ingest_wait_heartbeat(self, timestamp_sec: float) -> TickSegment:
        """Append an empty `<t.t seconds>` wait-backoff heartbeat tick (0 visual jump)."""
        self.last_timestamp_sec = float(timestamp_sec)
        tick = build_wait_heartbeat_tick(timestamp_sec, self.tokenizer)
        self.ingest_tick(tick)
        if self.last_seen_frame_embeds is not None and self.is_safe_point:
            self.maybe_compact(self.last_seen_frame_embeds, timestamp_sec=timestamp_sec)
        return tick

    def ingest_user_input(self, timestamp_sec: float, user_text: str) -> TickSegment:
        """Append a streaming user-input tick, push onto verbatim goal stack, and optionally compact on goal switch."""
        self.last_timestamp_sec = float(timestamp_sec)
        had_prior_goal = len(self.silence.goal_stack) > 0
        self.silence.push_goal(user_text)
        tick = build_user_input_tick(timestamp_sec, user_text, self.tokenizer)
        if (
            had_prior_goal
            and self.last_seen_frame_embeds is not None
            and self.is_safe_point
            and self.maybe_compact(
                latest_frame_embeds=self.last_seen_frame_embeds,
                timestamp_sec=timestamp_sec,
                goal_switched=True,
            )
            is not None
        ):
            # Goal is already preserved verbatim in Section 2 of the compacted prefix.
            return tick
        self.ingest_tick(tick)
        return tick

    def ingest_action_ack(
        self,
        timestamp_sec: float,
        guard_decision: GuardDecision,
        quad_coords: Optional[Sequence[Tuple[int, int]]] = None,
        visual_embeds: Optional[torch.Tensor] = None,
        user_text: Optional[str] = None,
    ) -> TickSegment:
        """Append deterministic action ack tick (plus optional co-occurring visual delta / user input)."""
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
        )
        self.ingest_tick(tick, visual_embeds=visual_embeds)
        return tick

    @torch.inference_mode()
    def decode_micro_turn(
        self,
        external_event_pending: Optional[Callable[[], bool]] = None,
        awaiting_user_reply: bool = False,
        temperature: Optional[float] = None,
        on_token: Optional[Callable[[int, str, float], None]] = None,
    ) -> MicroTurnOutput:
        """Run dual-watermark autoregressive decoding from the single `lm_head`.

        - `<|wait|>` / `<|sleep|>`: 1-token immediate stop.
        - `<|act|>`: atomic protection up to `B_hard = 28` tokens ignoring mid-action interrupts.
        - `<think>` / `<|say|>`: soft clause safe-point (`B_soft = 12..16` tokens) when
          `external_event_pending()` returns True (zero artificial yield token inserted!).
        """
        if self.last_logits is None:
            raise RuntimeError("Session has no prefilled context; call start_session() first.")

        t0 = time.perf_counter()
        temp = self.config.temperature if temperature is None else float(temperature)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        generated_ids: List[int] = []
        generated_pieces: List[str] = []
        stop_reason = "max_tokens"
        mode = self.open_block or "text"
        act_tokens_in_block = 0
        soft_tokens_in_turn = 0
        silence_transition: Optional[SilenceTransition] = None

        max_steps = self.config.max_uninterrupted_tokens

        for _ in range(max_steps):
            next_id = _sample_next_token(self.last_logits[0], temperature=temp)
            generated_ids.append(next_id)
            piece = self.tokenizer.decode([next_id], skip_special_tokens=False) if hasattr(self.tokenizer, "decode") else self.tokenizer.convert_ids_to_tokens(next_id)
            generated_pieces.append(piece)
            if on_token is not None:
                on_token(next_id, piece, time.monotonic())

            # Advance persistent KV + DeltaNet cache by 1 token.
            res = self.cursor.step([next_id])
            self._forward_chunk([next_id], res.position_ids, res.ple_input_ids.tolist())

            # 1. Immediate 1-token silence tokens (when not inside <|act|>).
            if self.open_block != "act":
                if next_id == self.pt.wait_id:
                    silence_transition = self.silence.on_wait_emitted()
                    stop_reason = "wait"
                    mode = "wait"
                    break
                if next_id == self.pt.sleep_id:
                    silence_transition = self.silence.on_sleep_emitted(
                        awaiting_user_reply=awaiting_user_reply
                    )
                    stop_reason = "sleep"
                    mode = silence_transition.effective_mode
                    break

            # 2. Block openers / closers.
            if next_id == self.pt.act_start_id:
                self.open_block = "act"
                mode = "act"
                act_tokens_in_block = 1
                self.silence.on_real_event()
                continue

            if self.open_block == "act":
                act_tokens_in_block += 1
                if next_id == self.pt.act_end_id:
                    self.open_block = None
                    stop_reason = "act_closed"
                    break
                if act_tokens_in_block >= self.config.hard_act_budget:
                    self.open_block = None
                    stop_reason = "act_hard_cap"
                    break
                # Atomic protection: ignore external_event_pending inside <|act|>!
                continue

            if next_id == self.pt.say_start_id:
                self.open_block = "say"
                mode = "say"
                self.silence.on_real_event()
            elif self.pt.think_start_id is not None and next_id == self.pt.think_start_id:
                self.open_block = "think"
                mode = "think"
                self.silence.on_real_event()
            elif next_id == self.pt.say_end_id and self.open_block == "say":
                self.open_block = None
                self.unclosed_buffer = ""
                stop_reason = "closed_block"
                break
            elif self.pt.think_end_id is not None and next_id == self.pt.think_end_id and self.open_block == "think":
                self.open_block = None
                self.unclosed_buffer = ""
                if external_event_pending is not None and external_event_pending():
                    stop_reason = "clause_yield"
                    break
                # Continue smoothly if think closed and no external event arrived (e.g., straight into <|act|>)
                continue

            if eos_id is not None and next_id == eos_id:
                self.open_block = None
                stop_reason = "eos"
                break

            # 3. Soft clause safe-point yielding for <think> / <|say|> (12..16 tokens + punctuation).
            soft_tokens_in_turn += 1
            if self.open_block in ("think", "say"):
                self.unclosed_buffer += piece
                has_event = external_event_pending is not None and external_event_pending()
                if has_event and soft_tokens_in_turn >= self.config.soft_budget_min:
                    at_punct = any(ch in CLAUSE_PUNCTUATION for ch in piece)
                    if at_punct or soft_tokens_in_turn >= self.config.soft_budget_max:
                        stop_reason = "clause_yield"
                        break

        gen_text = "".join(generated_pieces)
        parsed_action: Optional[ActionStep] = None
        if stop_reason == "act_closed":
            try:
                h_m, w_m = self.config.grid_hw
                parsed_action = parse_action_text(
                    gen_text,
                    width=w_m * 32,
                    height=h_m * 32,
                    coord_config=self.config.coord_config,
                )
            except ValueError:
                parsed_action = None

        if generated_ids:
            self.compactor.metrics.record_append_tick(len(generated_ids))

        compacted_now = False
        if (
            stop_reason in ("wait", "sleep")
            and self.is_safe_point
            and self.last_seen_frame_embeds is not None
        ):
            with torch.inference_mode(False):
                compacted_now = (
                    self.maybe_compact(
                        latest_frame_embeds=self.last_seen_frame_embeds,
                        timestamp_sec=self.last_timestamp_sec,
                    )
                    is not None
                )

        decode_ms = (time.perf_counter() - t0) * 1000.0
        return MicroTurnOutput(
            generated_ids=generated_ids,
            generated_text=gen_text,
            stop_reason=stop_reason,
            mode=mode,
            parsed_action=parsed_action,
            silence_transition=silence_transition,
            decode_ms=decode_ms,
            compacted=compacted_now,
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
    embed_layer = model.get_input_embeddings()
    embed_param = next(embed_layer.parameters(), None)
    first_param = embed_param if embed_param is not None else next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    accepts_ple = _model_accepts_kwarg(model, "ple_input_ids")
    accepts_pos = _model_accepts_kwarg(model, "position_ids")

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
