"""Unified single-source-of-truth rendering for train & inference (`P0-6`).

Eliminates train-vs-inference skew across `OfflineViTExtractor`, `StatefulSessionRunner`,
`SyncCompactor`, and evaluation harnesses by sharing ONE canonical implementation of:
- System prompt defaults (`DEFAULT_GUI_SYSTEM_PROMPT`, `DEFAULT_PROACTIVE_SYSTEM_PROMPT`)
  and `render_system_prefix()` (exact single trailing newline + strict native-only effort rules).
- Deterministic 5-section S4 compaction prefix (`[GOAL_STACK]`, `[ACTION_LEDGER]`, `<note>...</note>`)
  prior to Section 5 (mod-4 aligned latest keyframe).
- Deterministic past-tense progress `<note>` synthesis (`build_deterministic_progress_note`)
  so `<note>` carries the exact same distribution at training and inference time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    build_streaming_system_prefix,
)
from skydive.protocol.tokens import NOTE_END, NOTE_START, ProtocolTokens

DEFAULT_GUI_SYSTEM_PROMPT = "You are Skydive, a real-time full-duplex GUI agent."
DEFAULT_PROACTIVE_SYSTEM_PROMPT = "You are Skydive, a real-time full-duplex proactive visual assistant."


def render_system_prefix(
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
    *,
    reasoning_effort: Optional[ReasoningEffort] = None,
    model_family: ModelFamily = "qwen3_5",
) -> str:
    """Render canonical Section-1 system prefix shared by extractor, runner, and compactor.

    Always terminates with a single `\\n` and enforces strict native-only effort rules (`#453`).
    """
    clean = system_prompt.rstrip("\n")
    return build_streaming_system_prefix(
        clean,
        reasoning_effort=reasoning_effort,
        model_family=model_family,
    )


def render_goal_stack_section(goal_stack: Sequence[str]) -> str:
    """Render canonical Section-2 verbatim active goal stack."""
    active = [str(g).strip() for g in goal_stack if str(g).strip()]
    body = "\n".join(f"- {g}" for g in active) if active else "(none)"
    return f"[GOAL_STACK]\n{body}\n[/GOAL_STACK]\n"


def render_action_ledger_section(
    ledger_lines: Sequence[str],
    *,
    max_entries: int = 32,
) -> str:
    """Render canonical Section-3 structured action ack ledger."""
    recent = [str(x).strip() for x in list(ledger_lines)[-max_entries:] if str(x).strip()]
    body = "\n".join(recent) if recent else "(none)"
    return f"[ACTION_LEDGER]\n{body}\n[/ACTION_LEDGER]\n"


def render_dialogue_history_section(
    dialogue_lines: Sequence[str],
    *,
    max_entries: int = 32,
) -> str:
    """Render verbatim User + Model `<|say|>` dialogue history for Ablation C `c2`/`c3` compaction."""
    recent = [str(x).strip() for x in list(dialogue_lines)[-max_entries:] if str(x).strip()]
    if not recent:
        return ""
    body = "\n".join(recent)
    return f"[DIALOGUE_HISTORY]\n{body}\n[/DIALOGUE_HISTORY]\n"


def build_deterministic_progress_note(
    completed_goals: Sequence[str] = (),
    ledger_lines: Sequence[str] = (),
    *,
    max_chars: int = 240,
) -> str:
    """Build deterministic past-tense progress note shared by S4 training and live compaction."""
    parts: List[str] = []
    comp = [str(g).strip() for g in completed_goals if str(g).strip()]
    if comp:
        parts.append("Completed goals: " + "; ".join(comp[-3:]) + ".")
    recent = [str(x).strip() for x in ledger_lines if str(x).strip()]
    if recent:
        dispatched = sum(1 for x in recent if "dispatched" in x)
        rejected = sum(1 for x in recent if "rejected" in x)
        parts.append(
            f"Prior actions: {dispatched} dispatched, {rejected} rejected; last={recent[-1]}."
        )
    if not parts:
        return "Session active; no prior completed steps."
    text = " ".join(parts)
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def _normalize_note_body(
    note_text: str,
    *,
    completed_goals: Sequence[str] = (),
    ledger_lines: Sequence[str] = (),
) -> str:
    """Normalize explicit `<note>` text or synthesize canonical deterministic progress summary."""
    note_clean = (note_text or "").strip()
    if note_clean.startswith(NOTE_START):
        note_clean = note_clean[len(NOTE_START) :]
    if note_clean.endswith(NOTE_END):
        note_clean = note_clean[: -len(NOTE_END)]
    note_clean = note_clean.strip()
    if not note_clean:
        note_clean = build_deterministic_progress_note(
            completed_goals=completed_goals,
            ledger_lines=ledger_lines,
        )
    return note_clean


def render_compaction_prefix_text(
    system_prompt: str,
    goal_stack: Sequence[str],
    ledger_lines: Sequence[str],
    note_text: str = "",
    *,
    reasoning_effort: Optional[ReasoningEffort] = None,
    model_family: ModelFamily = "qwen3_5",
    max_ledger_entries: int = 32,
    max_note_tokens: int = 150,
    completed_goals: Sequence[str] = (),
    dialogue_lines: Sequence[str] = (),
    max_dialogue_entries: int = 32,
    tokenizer: Any = None,
) -> str:
    """Render canonical Sections 1–4 (+ optional C2 `[DIALOGUE_HISTORY]`) as plain text.

    Single source of truth shared by text-prompt backends (`LocalGGUFBackend`, `OllamaBackend`,
    `SGLangSessionEngine`) matching `render_compaction_prefix_before_visual()` byte-for-byte
    (strictly NO trailing newline after `</note>` before Section 5 `<t.t seconds>`).
    """
    sec1 = render_system_prefix(
        system_prompt,
        reasoning_effort=reasoning_effort,
        model_family=model_family,
    )
    sec2 = render_goal_stack_section(goal_stack)
    sec_dlg = render_dialogue_history_section(dialogue_lines, max_entries=max_dialogue_entries)
    sec3 = render_action_ledger_section(ledger_lines, max_entries=max_ledger_entries)

    note_clean = _normalize_note_body(
        note_text,
        completed_goals=completed_goals,
        ledger_lines=ledger_lines,
    )
    if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
        note_ids = [int(i) for i in tokenizer.encode(note_clean, add_special_tokens=False)][:max_note_tokens]
        note_clean = tokenizer.decode(note_ids, skip_special_tokens=False)
    else:
        max_note_chars = max(16, int(max_note_tokens) * 4)
        if len(note_clean) > max_note_chars:
            note_clean = note_clean[: max_note_chars - 3].rstrip() + "..."
    sec4 = f"{NOTE_START}{note_clean}{NOTE_END}"
    return sec1 + sec2 + sec_dlg + sec3 + sec4


def render_compaction_prefix_before_visual(
    system_prompt: str,
    goal_stack: Sequence[str],
    ledger_lines: Sequence[str],
    note_text: str,
    tokenizer: Any,
    protocol_tokens: ProtocolTokens,
    *,
    reasoning_effort: Optional[ReasoningEffort] = None,
    model_family: ModelFamily = "qwen3_5",
    max_ledger_entries: int = 32,
    max_note_tokens: int = 150,
    completed_goals: Sequence[str] = (),
    dialogue_lines: Sequence[str] = (),
    max_dialogue_entries: int = 32,
) -> Tuple[List[int], Dict[str, int]]:
    """Encode Sections 1–4 (+ optional verbatim `[DIALOGUE_HISTORY]` for Ablation C `c2`/`c3`).

    Shared verbatim by `SyncCompactor.build_prefix()` and `OfflineViTExtractor` S4 compaction.
    """
    from skydive.protocol.ticks import encode_untrusted_text

    def _enc_trusted(text: str) -> List[int]:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]

    def _enc_untrusted(text: str) -> List[int]:
        return encode_untrusted_text(tokenizer, text)

    sec1_ids = _enc_trusted(
        render_system_prefix(
            system_prompt,
            reasoning_effort=reasoning_effort,
            model_family=model_family,
        )
    )
    sec2_ids = _enc_untrusted(render_goal_stack_section(goal_stack))
    dlg_txt = render_dialogue_history_section(dialogue_lines, max_entries=max_dialogue_entries)
    sec_dlg_ids = _enc_untrusted(dlg_txt) if dlg_txt else []
    sec3_ids = _enc_untrusted(render_action_ledger_section(ledger_lines, max_entries=max_ledger_entries))

    note_clean = _normalize_note_body(
        note_text,
        completed_goals=completed_goals,
        ledger_lines=ledger_lines,
    )
    note_body_ids = _enc_untrusted(note_clean)[:max_note_tokens]
    sec4_ids = [protocol_tokens.note_start_id] + note_body_ids + [protocol_tokens.note_end_id]

    prefix_ids = sec1_ids + sec2_ids + sec_dlg_ids + sec3_ids + sec4_ids
    counts = {
        "system": len(sec1_ids),
        "goal_stack": len(sec2_ids),
        "dialogue_history": len(sec_dlg_ids),
        "action_ledger": len(sec3_ids),
        "note": len(sec4_ids),
    }
    return prefix_ids, counts
