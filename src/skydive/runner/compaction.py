"""`16K` 5-section synchronous compaction at 75%–95% watermark with `s = 0` M-RoPE reset.

Blueprint §4.4 exact specification:
- Soft watermark: `75%` of `16,384` = `12,288` tokens (enters compaction-ready state).
  On `Qwen4`, also enters compaction-ready once `>= 2` superseded full keyframes accumulate.
  If a `>40%` incoming keyframe arrives while ready, compact immediately using it as Section 5.
  Otherwise compact synchronously at the next safe point (`<|wait|>`, `<|sleep|>`, or closed ack
  with no open `<think>`, `<|say|>`, `<|act|>`).
- Hard watermark: `95%` of `16,384` = `15,564` tokens -> force synchronous compaction and carry
  any unclosed trailing utterance verbatim after Section 5.
- Deterministic 5-section prefix (~1,400–1,900 tokens) with `s = 0` cursor reset:
    Section 1: Fixed system prompt
    Section 2: Engine-maintained VERBATIM original user goal stack (never summarized!)
    Section 3: Engine-maintained structured action ack ledger
    Section 4: Past-tense progress summary `<note>...</note>` (<= 150 tokens)
    Section 5: Latest full-screen static-pair keyframe (mod-4 aligned, syncing `belief_ref`)
- Production SLA metrics:
    - Zero-recompute tick ratio >= 99.8%
    - Token-weighted prefix KV reuse ratio >= 84.0%
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Sequence, Tuple

from skydive.protocol.effort import ModelFamily, ReasoningEffort
from skydive.protocol.rendering import render_compaction_prefix_before_visual
from skydive.protocol.ticks import build_visual_tick, encode_untrusted_text, full_grid_quad_coords
from skydive.protocol.tokens import ProtocolTokens
from skydive.runner.guard import ActionLedgerEntry

if TYPE_CHECKING:
    import torch
    from skydive.protocol.mrope import MRoPEMode

CompactionMode = Literal[
    "c1_legacy_stale3",
    "c2_watermark_rich_dialogue",
    "c3_watermark_model_note",
]


@dataclass
class CompactionConfig:
    """Thresholds and budgets for `16K` single-step synchronous compaction (Ablation C `c1/c2/c3`)."""

    compaction_mode: CompactionMode = "c2_watermark_rich_dialogue"
    context_window: int = 16384
    soft_watermark_ratio: float = 0.75  # 12,288 tokens
    hard_watermark_ratio: float = 0.95  # 15,564 tokens
    max_stale_keyframes: int = 3
    qwen4_max_stale_keyframes: int = 2
    compact_on_goal_switch_after_stale: int = 2
    max_note_tokens: int = 150
    max_ledger_entries: int = 32
    max_dialogue_entries: int = 32

    @property
    def soft_watermark_tokens(self) -> int:
        return int(self.context_window * self.soft_watermark_ratio)

    @property
    def hard_watermark_tokens(self) -> int:
        return int(self.context_window * self.hard_watermark_ratio)

    @property
    def preserves_dialogue_history(self) -> bool:
        return self.compaction_mode in ("c2_watermark_rich_dialogue", "c3_watermark_model_note")

    @property
    def uses_model_generated_note(self) -> bool:
        return self.compaction_mode == "c3_watermark_model_note"


@dataclass
class CompactionMetrics:
    """Running counters for Blueprint §4.4 SLA verification."""

    total_ticks: int = 0
    compaction_count: int = 0
    total_tokens_processed: int = 0
    recomputed_prefix_tokens: int = 0
    total_compaction_ms: float = 0.0
    last_compaction_ms: float = 0.0

    def reset(self) -> None:
        """Reset all compaction counters to zero for a new session."""
        self.total_ticks = 0
        self.compaction_count = 0
        self.total_tokens_processed = 0
        self.recomputed_prefix_tokens = 0
        self.total_compaction_ms = 0.0
        self.last_compaction_ms = 0.0

    def record_append_tick(self, num_new_tokens: int) -> None:
        self.total_ticks += 1
        self.total_tokens_processed += int(num_new_tokens)

    def record_compaction(self, new_prefix_tokens: int, compaction_ms: float = 0.0) -> None:
        self.total_ticks += 1
        self.compaction_count += 1
        self.total_tokens_processed += int(new_prefix_tokens)
        self.recomputed_prefix_tokens += int(new_prefix_tokens)
        ms = max(0.0, float(compaction_ms))
        self.total_compaction_ms += ms
        self.last_compaction_ms = ms

    @property
    def zero_recompute_tick_ratio(self) -> float:
        if self.total_ticks == 0:
            return 1.0
        return (self.total_ticks - self.compaction_count) / float(self.total_ticks)

    @property
    def prefix_kv_reuse_ratio(self) -> float:
        if self.total_tokens_processed == 0:
            return 1.0
        return 1.0 - (self.recomputed_prefix_tokens / float(self.total_tokens_processed))


@dataclass
class CompactedPrefix:
    """Deterministic 5-section rebuilt prefix ready for a single Prefill with `s = 0`."""

    token_ids: List[int]
    ple_input_ids: List[int]
    position_ids: "torch.Tensor"  # [4, L_prefix], starts at s=0
    visual_embeds: "torch.Tensor"  # [H_merged * W_merged, D_llm]
    visual_coords: List[Tuple[int, int]]
    next_cursor: int
    next_seq_pos: int
    reason: str
    section_token_counts: dict[str, int] = field(default_factory=dict)
    compaction_ms: float = 0.0


class SyncCompactor:
    """Manages 75%-95% compaction triggering and deterministic 5-section prefix construction."""

    def __init__(self, config: Optional[CompactionConfig] = None) -> None:
        self.config = config or CompactionConfig()
        self.metrics = CompactionMetrics()

    def should_compact(
        self,
        seq_len: int,
        is_safe_point: bool,
        incoming_keyframe: bool = False,
        stale_keyframes: int = 0,
        is_qwen4: bool = False,
        goal_switched: bool = False,
    ) -> Tuple[bool, str]:
        """Determine whether to synchronously compact on this micro-turn."""
        cfg = self.config
        if seq_len >= cfg.hard_watermark_tokens:
            return (True, "hard_watermark")

        # Ablation C: c2/c3 are strictly watermark-driven (disable early stale_keyframes=3 eviction!)
        if cfg.compaction_mode in ("c2_watermark_rich_dialogue", "c3_watermark_model_note"):
            stale_ready = False
            goal_switch_ready = False
        else:
            stale_limit = cfg.qwen4_max_stale_keyframes if is_qwen4 else cfg.max_stale_keyframes
            stale_ready = stale_limit > 0 and stale_keyframes >= stale_limit
            goal_switch_ready = (
                goal_switched
                and cfg.compact_on_goal_switch_after_stale > 0
                and stale_keyframes >= cfg.compact_on_goal_switch_after_stale
            )
        soft_ready = seq_len >= cfg.soft_watermark_tokens or stale_ready

        if not (soft_ready or goal_switch_ready):
            return (False, "")

        # Soft compaction must NEVER interrupt an open `<think>`/`<|say|>`/`<|act|>` block;
        # only `hard_watermark` above may preempt mid-block (preserving `unclosed_tail_text`).
        if not is_safe_point:
            return (False, "")

        if incoming_keyframe:
            return (True, "soft_incoming_keyframe")
        if goal_switch_ready and not soft_ready:
            return (True, "goal_switch_stale_keyframes")
        return (True, "soft_safe_point")

    def build_prefix(
        self,
        system_prompt: str,
        goal_stack: Sequence[str],
        ledger_entries: Sequence[ActionLedgerEntry],
        note_text: str,
        latest_keyframe_embeds: "torch.Tensor",
        timestamp_sec: float,
        tokenizer: Any,
        protocol_tokens: ProtocolTokens,
        mrope_mode: "MRoPEMode" = "full_canvas",
        unclosed_tail_text: Optional[str] = None,
        reason: str = "soft_safe_point",
        reasoning_effort: Optional[ReasoningEffort] = None,
        model_family: ModelFamily = "qwen3_5",
        completed_goals: Sequence[str] = (),
        dialogue_lines: Sequence[str] = (),
    ) -> CompactedPrefix:
        """Build the deterministic 5-section compacted prefix and reset M-RoPE to `s = 0`.

        Args:
            system_prompt: Section 1 fixed system prompt.
            goal_stack: Section 2 verbatim original user goals (NEVER paraphrased!).
            ledger_entries: Section 3 structured action ack ledger entries.
            note_text: Section 4 past-tense progress summary (truncated to `max_note_tokens`).
            latest_keyframe_embeds: Section 5 `[H_merged, W_merged, D_llm]` latest full frame.
            timestamp_sec: Current session timestamp for Section 5 anchor frame.
            tokenizer: Bound tokenizer.
            protocol_tokens: Bound `ProtocolTokens`.
            mrope_mode: M-RoPE mode (default `"full_canvas"`).
            unclosed_tail_text: Verbatim partial utterance carried over on hard-watermark force.
            reason: Trigger reason string.
        """
        if latest_keyframe_embeds.ndim != 3:
            raise ValueError(
                f"Expected latest_keyframe_embeds [H, W, D], got {tuple(latest_keyframe_embeds.shape)}"
            )
        h_merged, w_merged, d_dim = latest_keyframe_embeds.shape

        def enc_unclosed_tail(text: str) -> List[int]:
            # Preserve at most ONE genuine leading open-block protocol tag while blocking any
            # injected protocol tokens inside the partial untrusted body (C-P1-13).
            for open_tag in ("<think>", "<|say|>", "<|act|>", "<note>"):
                if text.startswith(open_tag):
                    tag_ids = [int(i) for i in tokenizer.encode(open_tag, add_special_tokens=False)]
                    rest = text[len(open_tag) :]
                    return tag_ids + encode_untrusted_text(tokenizer, rest)
            return encode_untrusted_text(tokenizer, text)

        ledger_lines = [e.format_line() for e in ledger_entries]
        kept_dialogue = dialogue_lines if self.config.preserves_dialogue_history else ()
        prefix_before_vis, sec_counts = render_compaction_prefix_before_visual(
            system_prompt=system_prompt,
            goal_stack=goal_stack,
            ledger_lines=ledger_lines,
            note_text=note_text,
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            reasoning_effort=reasoning_effort,
            model_family=model_family,
            max_ledger_entries=self.config.max_ledger_entries,
            max_note_tokens=self.config.max_note_tokens,
            completed_goals=completed_goals,
            dialogue_lines=kept_dialogue,
            max_dialogue_entries=self.config.max_dialogue_entries,
        )

        # Section 5: Mod-4 aligned latest full-screen keyframe
        all_quads = full_grid_quad_coords(h_merged, w_merged)
        vis_tick = build_visual_tick(
            l_before=len(prefix_before_vis),
            timestamp_sec=timestamp_sec,
            quad_coords=all_quads,
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            is_keyframe=True,
        )

        token_ids = prefix_before_vis + vis_tick.token_ids
        tail_ids: List[int] = []
        if unclosed_tail_text:
            tail_ids = enc_unclosed_tail(unclosed_tail_text)
            token_ids = token_ids + tail_ids

        # Fresh s = 0 M-RoPE computation
        from skydive.protocol.mrope import MRoPECursor

        cursor = MRoPECursor(grid_hw=(h_merged, w_merged), mode=mrope_mode)
        mrope_res = cursor.step(token_ids, visual_coords=vis_tick.visual_coords)

        flat_embeds = latest_keyframe_embeds.reshape(h_merged * w_merged, d_dim).detach().clone()
        return CompactedPrefix(
            token_ids=token_ids,
            ple_input_ids=mrope_res.ple_input_ids.tolist(),
            position_ids=mrope_res.position_ids,
            visual_embeds=flat_embeds,
            visual_coords=vis_tick.visual_coords,
            next_cursor=mrope_res.next_cursor,
            next_seq_pos=mrope_res.next_seq_pos,
            reason=reason,
            section_token_counts={
                **sec_counts,
                "keyframe": len(vis_tick.token_ids),
                "unclosed_tail": len(tail_ids),
            },
        )
