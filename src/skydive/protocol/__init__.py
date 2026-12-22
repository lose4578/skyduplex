"""Public API for Skydive protocol layer (tokens, IR, ticks, sparse 3D M-RoPE).

`tokens`, `ir`, and `ticks` are pure-Python (zero `torch` import at package import time)
so lightweight download/farm/dataset scripts can import `skydive` in non-torch envs.
`mrope` exports are lazily resolved on access via PEP 562 `__getattr__`.
"""

from __future__ import annotations

from typing import Any

from skydive.protocol.effort import (
    REASONING_EFFORT_INSTRUCTIONS,
    SUPPORTED_REASONING_EFFORTS,
    THINKING_MAPPING,
    ModelFamily,
    ReasoningEffort,
    build_generation_prompt_suffix,
    build_streaming_system_prefix,
    effort_instruction_text,
    effort_system_message,
    encode_chat_conversation_with_loss_mask,
    encode_think_block_with_loss_mask,
    format_assistant_turn,
    format_effort_system_header,
    format_think_block,
    infer_model_family,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.ir import (
    ActionStep,
    ActionType,
    CoordConfig,
    CoordFormat,
    CoordOrder,
    TrajectoryIR,
    map_zoom_to_global,
    parse_action_text,
)
from skydive.protocol.rendering import (
    DEFAULT_GUI_SYSTEM_PROMPT,
    DEFAULT_PROACTIVE_SYSTEM_PROMPT,
    build_deterministic_progress_note,
    render_action_ledger_section,
    render_compaction_prefix_before_visual,
    render_dialogue_history_section,
    render_goal_stack_section,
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
    compute_mod4_pad_count,
    expand_quad_coords,
    format_ack_text,
    format_timestamp,
    full_grid_quad_coords,
)
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    DEFAULT_QWEN_VOCAB_SIZE,
    FORBIDDEN_TOKENS,
    IMAGE_PAD_TOKEN,
    IMAGE_TOKEN_ID,
    NOTE_END,
    NOTE_START,
    PROTOCOL_TOKENS,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VIDEO_PAD_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_END_TOKEN,
    VISION_START_ID,
    VISION_START_TOKEN,
    WAIT_TOKEN,
    ProtocolTokens,
    assert_no_forbidden_tokens,
    bind_protocol_tokens,
    build_protocol_grad_mask,
    get_single_whitespace_pad_id,
)

_MROPE_EXPORTS = frozenset(
    {
        "VALID_MROPE_MODES",
        "MRoPECursor",
        "MRoPEMode",
        "MRoPEResult",
        "batch_mrope_positions",
        "compute_sparse_mrope_positions",
    }
)


def __getattr__(name: str) -> Any:
    if name in _MROPE_EXPORTS:
        from skydive.protocol import mrope as _mrope

        return getattr(_mrope, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # tokens
    "ACT_END",
    "ACT_START",
    "DEFAULT_QWEN_VOCAB_SIZE",
    "FORBIDDEN_TOKENS",
    "IMAGE_PAD_TOKEN",
    "IMAGE_TOKEN_ID",
    "NOTE_END",
    "NOTE_START",
    "PROTOCOL_TOKENS",
    "SAY_END",
    "SAY_START",
    "SLEEP_TOKEN",
    "THINK_END_TOKEN",
    "THINK_START_TOKEN",
    "VIDEO_PAD_TOKEN",
    "VIDEO_TOKEN_ID",
    "VISION_END_ID",
    "VISION_END_TOKEN",
    "VISION_START_ID",
    "VISION_START_TOKEN",
    "WAIT_TOKEN",
    "ProtocolTokens",
    "assert_no_forbidden_tokens",
    "bind_protocol_tokens",
    "build_protocol_grad_mask",
    "get_single_whitespace_pad_id",
    # effort
    "REASONING_EFFORT_INSTRUCTIONS",
    "SUPPORTED_REASONING_EFFORTS",
    "THINKING_MAPPING",
    "ModelFamily",
    "ReasoningEffort",
    "build_generation_prompt_suffix",
    "build_streaming_system_prefix",
    "effort_instruction_text",
    "effort_system_message",
    "encode_chat_conversation_with_loss_mask",
    "encode_think_block_with_loss_mask",
    "format_assistant_turn",
    "format_effort_system_header",
    "format_think_block",
    "infer_model_family",
    "normalize_reasoning_effort",
    "validate_effort_for_model_family",
    # ir
    "ActionStep",
    "ActionType",
    "CoordConfig",
    "CoordFormat",
    "CoordOrder",
    "TrajectoryIR",
    "parse_action_text",
    # rendering
    "DEFAULT_GUI_SYSTEM_PROMPT",
    "DEFAULT_PROACTIVE_SYSTEM_PROMPT",
    "build_deterministic_progress_note",
    "render_action_ledger_section",
    "render_compaction_prefix_before_visual",
    "render_goal_stack_section",
    "render_system_prefix",
    # ticks
    "AckStatus",
    "TickSegment",
    "build_ack_tick",
    "build_static_image_tokens",
    "build_user_input_tick",
    "build_visual_tick",
    "build_wait_heartbeat_tick",
    "compute_mod4_pad_count",
    "expand_quad_coords",
    "format_ack_text",
    "format_timestamp",
    "full_grid_quad_coords",
    # mrope (lazy)
    "VALID_MROPE_MODES",
    "MRoPECursor",
    "MRoPEMode",
    "MRoPEResult",
    "batch_mrope_positions",
    "compute_sparse_mrope_positions",
]
