"""Qwen-native thinking & `reasoning_effort` protocol (STRICT NATIVE-ONLY RULE `#453`).

Single source of truth enforcing zero invented / non-native prompt formats:

- **`model_family="qwen4"`** (byte-exact `Qwen4-35B-A3B-FP8/encoding_qwen4.py`):
  - Supports ALL 4 native effort levels: `SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")`.
  - Prepends leading token-0 system turn:
      `<|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n`
    followed by the app system turn.
  - Tight `<think>{reasoning.strip()}</think>` (empty: `<think></think>`).
  - Exact `encoding_qwen4.py` L429-443 loss masking: prefilled `<think>` has `loss=0.0`;
    `</think>` has `loss=0.0` iff `effort == "off"` and reasoning is empty, else `loss=1.0`.
- **`model_family="qwen3_5"`** (strictly native `Qwen3.5-4B/chat_template.jinja`):
  - **FORBIDS** non-native `reasoning_effort` system headers (raises `ValueError` if
    `reasoning_effort is not None`!).
  - Uses ONLY native binary `enable_thinking: bool` (`<think>\\n{reasoning}\\n</think>\\n\\n`
    / `<think>\\n\\n</think>\\n\\n`), trained natively on Qwen4 `effort="low"` trajectories
    without any `Reasoning effort is set to ...` prefix.
- **Streaming Full-Duplex Invariant**:
  1-token `<|wait|>` / `<|sleep|>` silence emissions NEVER wrap `<think>`; `<think>`
  applies only to decision turns, and `SyncCompactor` preserves the exact leading
  `Reasoning effort is set to {effort}.` header on `qwen4` across every 16K compaction.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

ReasoningEffort = Literal["off", "low", "high", "xhigh"]
ModelFamily = Literal["qwen4", "qwen3_5"]

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

SUPPORTED_REASONING_EFFORTS: Tuple[ReasoningEffort, ...] = ("xhigh", "high", "low", "off")
REASONING_EFFORT_INSTRUCTIONS: Dict[ReasoningEffort, str] = {
    effort: f"Reasoning effort is set to {effort}."
    for effort in SUPPORTED_REASONING_EFFORTS
}

# Exact mirror of `Qwen4ChatEncoder.THINKING_MAPPING` (`encoding_qwen4.py` L128-149)
THINKING_MAPPING: Dict[Tuple[Optional[bool], Optional[ReasoningEffort]], Optional[ReasoningEffort]] = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (False, "low"): None,
    (False, "high"): None,
    (False, "xhigh"): None,
    (True, None): "high",
    (True, "off"): None,
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}


def normalize_reasoning_effort(
    reasoning_effort: Optional[str] = "high",
    enable_thinking: Optional[bool] = None,
) -> ReasoningEffort:
    """Validate and normalize Qwen4 `(enable_thinking, reasoning_effort)` identically to `encoding_qwen4.py`."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError(
            f"Unsupported enable_thinking={enable_thinking!r}; expected True, False, or None"
        )
    if reasoning_effort is not None and reasoning_effort not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort={reasoning_effort!r}; expected one of {SUPPORTED_REASONING_EFFORTS}"
        )
    eff = THINKING_MAPPING.get((enable_thinking, reasoning_effort))  # type: ignore[arg-type]
    if eff is None:
        raise ValueError(
            f"Conflicting thinking controls: enable_thinking={enable_thinking!r}, reasoning_effort={reasoning_effort!r}"
        )
    return eff


def validate_effort_for_model_family(
    reasoning_effort: Optional[str],
    model_family: ModelFamily,
    *,
    enable_thinking: Optional[bool] = None,
) -> Optional[ReasoningEffort]:
    """Enforce strict native-only rule (`#453`): `reasoning_effort` is ONLY valid for `qwen4`."""
    if model_family not in ("qwen4", "qwen3_5"):
        raise ValueError(f"Unsupported model_family={model_family!r}; expected 'qwen4' or 'qwen3_5'")
    if model_family == "qwen3_5":
        if reasoning_effort is not None:
            raise ValueError(
                f"Non-native reasoning_effort={reasoning_effort!r} is FORBIDDEN for model_family='qwen3_5'! "
                "Qwen3.5-4B has no native reasoning_effort header; pass reasoning_effort=None and use "
                "native enable_thinking only (or model_family='qwen4' for Qwen4-native effort levels)."
            )
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"Unsupported enable_thinking={enable_thinking!r}; expected bool or None")
        return None
    if reasoning_effort is None and enable_thinking is None:
        return None
    return normalize_reasoning_effort(reasoning_effort, enable_thinking=enable_thinking)


def infer_model_family(model_or_name: Any) -> ModelFamily:
    """Infer `'qwen4'` vs `'qwen3_5'` from a model path, config, or module."""
    if isinstance(model_or_name, str):
        low = model_or_name.lower()
        return "qwen4" if "qwen4" in low else "qwen3_5"
    cfg = getattr(model_or_name, "config", None)
    mtype = str(getattr(cfg, "model_type", "") or "").lower()
    name = str(getattr(cfg, "_name_or_path", "") or "").lower()
    cls_name = type(model_or_name).__name__.lower()
    if "qwen4" in mtype or "qwen4" in name or "qwen4" in cls_name:
        return "qwen4"
    return "qwen3_5"


def effort_instruction_text(effort: ReasoningEffort) -> str:
    """Return exact Qwen4 instruction string `Reasoning effort is set to {effort}.`."""
    eff = normalize_reasoning_effort(effort)
    return REASONING_EFFORT_INSTRUCTIONS[eff]


def effort_system_message(effort: ReasoningEffort) -> Dict[str, str]:
    """Return leading Qwen4 system message dict matching `Qwen4ChatEncoder.encode()`."""
    return {"role": "system", "content": effort_instruction_text(effort)}


def format_effort_system_header(effort: ReasoningEffort) -> str:
    """Return exact leading token-0 Qwen4 system block `<|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n`."""
    return f"{IM_START}system\n{effort_instruction_text(effort)}{IM_END}\n"


def build_streaming_system_prefix(
    system_prompt: str,
    reasoning_effort: Optional[ReasoningEffort] = None,
    *,
    model_family: ModelFamily = "qwen3_5",
) -> str:
    """Build Section-1 system prefix for streaming sessions & 16K compaction.

    - Strictly enforces native-only rule: raises `ValueError` if `reasoning_effort is not None`
      when `model_family == "qwen3_5"`.
    - When `reasoning_effort is None`, returns `system_prompt + "\\n"` unchanged (100% backward-compatible).
    - When `model_family == "qwen4"` and `reasoning_effort` is set, prepends the exact Qwen4
      leading system turn at token 0 (idempotent if already prefixed).
    """
    eff = validate_effort_for_model_family(reasoning_effort, model_family)
    base = system_prompt if system_prompt.endswith("\n") else (system_prompt + "\n")
    if eff is None:
        return base
    header = format_effort_system_header(eff)
    if base.startswith(header):
        return base
    return header + base


def format_think_block(
    reasoning_text: str = "",
    *,
    model_family: ModelFamily = "qwen4",
    compact_streaming: bool = False,
) -> str:
    """Format a `<think>...</think>` block for `qwen4` (tight) or `qwen3_5` (newline-padded)."""
    body = reasoning_text.strip()
    if model_family == "qwen4":
        return f"{THINK_OPEN}{body}{THINK_CLOSE}"
    if compact_streaming:
        if body:
            return f"{THINK_OPEN}\n{body}\n{THINK_CLOSE}"
        return f"{THINK_OPEN}\n\n{THINK_CLOSE}"
    if body:
        return f"{THINK_OPEN}\n{body}\n{THINK_CLOSE}\n\n"
    return f"{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"


def format_assistant_turn(
    reasoning_text: str,
    content_text: str,
    *,
    model_family: ModelFamily = "qwen4",
    compact_streaming: bool = False,
) -> str:
    """Format an assistant turn body `<think>...</think>{content}` for `qwen4` or `qwen3_5`."""
    think_blk = format_think_block(
        reasoning_text,
        model_family=model_family,
        compact_streaming=compact_streaming,
    )
    return think_blk + content_text.strip()


def build_generation_prompt_suffix(
    reasoning_effort: Optional[ReasoningEffort] = None,
    *,
    enable_thinking: Optional[bool] = None,
    model_family: ModelFamily = "qwen4",
) -> str:
    """Build exact native `<|im_start|>assistant\\n<think>...` generation prompt suffix."""
    if model_family == "qwen3_5":
        validate_effort_for_model_family(reasoning_effort, "qwen3_5", enable_thinking=enable_thinking)
        if enable_thinking is False:
            return f"{IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"
        return f"{IM_START}assistant\n{THINK_OPEN}\n"

    eff = normalize_reasoning_effort(reasoning_effort, enable_thinking=enable_thinking)
    if eff == "off":
        return f"{IM_START}assistant\n{THINK_OPEN}{THINK_CLOSE}"
    return f"{IM_START}assistant\n{THINK_OPEN}"


def _tok_segment(tokenizer: Any, text: str, *, allow_special: bool = True) -> List[int]:
    """Tokenize a single segment using Qwen4's `tokenize_segment` when present, else HF `encode`."""
    if not text:
        return []
    if hasattr(tokenizer, "tokenize_segment"):
        return [int(i) for i in tokenizer.tokenize_segment(text, allow_special=allow_special)]
    if allow_special:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
    try:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)]
    except TypeError:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def encode_think_block_with_loss_mask(
    tokenizer: Any,
    reasoning_text: str = "",
    *,
    reasoning_effort: Optional[ReasoningEffort] = None,
    enable_thinking: Optional[bool] = None,
    model_family: ModelFamily = "qwen4",
    compact_streaming: bool = False,
    streaming_decision: bool = False,
) -> Tuple[List[int], List[float]]:
    """Encode `<think>...</think>` with exact native prefill vs trainable loss weights.

    - `qwen4` chat mode (`streaming_decision=False`): matches `Qwen4ChatEncoder._render_assistant()`
      (`encoding_qwen4.py` L429-443) byte-for-byte (`<think>` = `0.0`, `</think>` = `0.0` iff
      `effort == "off"` and empty, else `1.0` for adaptive 0-CoT short-circuit under `low`/`high`/`xhigh`).
    - `qwen4` streaming decision mode (`streaming_decision=True`, `P0-11`): the live streaming runner
      does NOT prefill `<think>` (the model itself decides between `<think>`, `<|wait|>`, `<|sleep|>`,
      `<|act|>`, `<|say|>`), so `<think>` MUST carry `trainable=True` (`loss = 1.0`, or `0.20` on S3 fork)
      and `</think>` also carries `trainable=True` so every decision boundary has non-zero gradient!
    - `qwen3_5`: forbids `reasoning_effort != None`; uses strictly native `enable_thinking`
      (`False` + empty -> prefilled `<think>\\n\\n</think>\\n\\n` `0.0`; `True` -> `<think>\\n`
      `0.0` + reasoning/close `1.0`, or `trainable=True` on `<think>` when `streaming_decision=True`).
    """
    body = reasoning_text.strip()
    ids: List[int] = []
    weights: List[float] = []

    def _add(txt: str, *, allow_special: bool, trainable: bool) -> None:
        toks = _tok_segment(tokenizer, txt, allow_special=allow_special)
        ids.extend(toks)
        weights.extend([1.0 if trainable else 0.0] * len(toks))

    if model_family == "qwen4":
        eff = normalize_reasoning_effort(reasoning_effort, enable_thinking=enable_thinking)
        thinking_off = eff == "off"
        open_trainable = bool(streaming_decision)
        close_trainable = True if streaming_decision else (not (thinking_off and not body))
        _add(THINK_OPEN, allow_special=True, trainable=open_trainable)
        if body:
            _add(body, allow_special=False, trainable=True)
        _add(THINK_CLOSE, allow_special=True, trainable=close_trainable)
        return ids, weights

    validate_effort_for_model_family(reasoning_effort, "qwen3_5", enable_thinking=enable_thinking)
    thinking_off = enable_thinking is False
    tail_nl = "" if compact_streaming else "\n\n"
    if streaming_decision:
        if body:
            _add(f"{THINK_OPEN}\n", allow_special=True, trainable=True)
            _add(body, allow_special=False, trainable=True)
            _add(f"\n{THINK_CLOSE}{tail_nl}", allow_special=True, trainable=True)
        else:
            _add(f"{THINK_OPEN}\n\n{THINK_CLOSE}{tail_nl}", allow_special=True, trainable=True)
        return ids, weights

    if thinking_off and not body:
        _add(f"{THINK_OPEN}\n\n{THINK_CLOSE}{tail_nl}", allow_special=True, trainable=False)
        return ids, weights

    _add(f"{THINK_OPEN}\n", allow_special=True, trainable=False)
    if body:
        _add(body, allow_special=False, trainable=True)
    _add(f"\n{THINK_CLOSE}{tail_nl}", allow_special=True, trainable=True)
    return ids, weights


def encode_chat_conversation_with_loss_mask(
    tokenizer: Any,
    messages: Sequence[Dict[str, Any]],
    *,
    reasoning_effort: Optional[ReasoningEffort] = None,
    enable_thinking: Optional[bool] = None,
    model_family: ModelFamily = "qwen4",
    add_generation_prompt: bool = False,
) -> Tuple[List[int], List[float]]:
    """Encode a chat conversation strictly in native `qwen4` or `qwen3_5` format.

    - `qwen4`: matches `Qwen4ChatEncoder.render_tokens_and_labels()` token-for-token across
      `off`/`low`/`high`/`xhigh`.
    - `qwen3_5`: rejects non-None `reasoning_effort`, NEVER injects `Reasoning effort is set to ...`,
      and uses strictly native `enable_thinking`.
    """
    if model_family == "qwen4":
        eff = normalize_reasoning_effort(reasoning_effort, enable_thinking=enable_thinking)
        msgs = [effort_system_message(eff)] + [dict(m) for m in messages]
    else:
        validate_effort_for_model_family(reasoning_effort, "qwen3_5", enable_thinking=enable_thinking)
        eff = None
        msgs = [dict(m) for m in messages]

    ids: List[int] = []
    weights: List[float] = []

    def _add(txt: str, *, allow_special: bool, trainable: bool) -> None:
        toks = _tok_segment(tokenizer, txt, allow_special=allow_special)
        ids.extend(toks)
        weights.extend([1.0 if trainable else 0.0] * len(toks))

    for m in msgs:
        role = str(m.get("role", "")).lower()
        if role == "developer":
            role = "system"
        content = m.get("content", "")
        content_str = str(content) if content is not None else ""

        if role == "system":
            _add(f"{IM_START}system\n", allow_special=True, trainable=False)
            if content_str:
                _add(content_str, allow_special=False, trainable=False)
            _add(f"{IM_END}\n", allow_special=True, trainable=False)
        elif role == "user":
            _add(f"{IM_START}user\n", allow_special=True, trainable=False)
            if content_str:
                _add(content_str, allow_special=False, trainable=False)
            _add(f"{IM_END}\n", allow_special=True, trainable=False)
        elif role == "assistant":
            _add(f"{IM_START}assistant\n", allow_special=True, trainable=False)
            reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "")
            t_ids, t_w = encode_think_block_with_loss_mask(
                tokenizer,
                reasoning,
                reasoning_effort=eff,
                enable_thinking=enable_thinking,
                model_family=model_family,
            )
            ids.extend(t_ids)
            weights.extend(t_w)
            stripped = content_str.strip()
            if stripped:
                _add(stripped, allow_special=False, trainable=True)
            _add(IM_END, allow_special=True, trainable=True)
            _add("\n", allow_special=True, trainable=False)
        else:
            raise ValueError(f"Unsupported chat role {role!r}")

    if add_generation_prompt:
        _add(
            build_generation_prompt_suffix(
                eff,
                enable_thinking=enable_thinking,
                model_family=model_family,
            ),
            allow_special=True,
            trainable=False,
        )
    return ids, weights
