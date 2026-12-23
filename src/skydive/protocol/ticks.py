"""Skydive event tick builders with pre-timestamp mod-4 alignment padding.

Blueprint §4.2 exact sequence topology:
1. Visual delta / keyframe tick:
   [pad_id] * p  +  <t.t seconds>  +  <|vision_start|>  +  <|video_pad|> * (4*M)  +  <|vision_end|>
   where p = (-(L_before + L_ts + 1)) % 4 in {0, 1, 2, 3}.
   - Guarantees <|vision_start|> lands on index 4k + 3.
   - Guarantees the 1st <|video_pad|> lands on index 4(k + 1) (exact multiple of 4).
   - ZERO spaces/tokens between <t.t seconds>, <|vision_start|>, and <|video_pad|>.
2. Empty wait heartbeat tick:
   <t.t seconds> ONLY (0 visual tokens, 0 alignment padding).
3. Action ack tick:
   <t.t seconds> + one of the 5 deterministic single-line acks:
     [ack #k: dispatched]
     [ack #k: rejected: target_changed]
     [ack #k: rejected: user_input_pending]
     [ack #k: rejected: no_active_zoom]
     [ack #k: rejected: invalid_action]   (cut off or unparseable, so nothing was executed)
   (+ optional co-occurring visual delta / user input attached cleanly).
4. User input tick:
   <t.t seconds> + user text + \n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple

from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    ProtocolTokens,
    get_single_whitespace_pad_id,
)


class AckStatus(str, Enum):
    DISPATCHED = "dispatched"
    REJECTED_TARGET_CHANGED = "rejected: target_changed"
    REJECTED_USER_INPUT_PENDING = "rejected: user_input_pending"
    REJECTED_NO_ACTIVE_ZOOM = "rejected: no_active_zoom"
    REJECTED_INVALID_ACTION = "rejected: invalid_action"


def format_timestamp(timestamp_sec: float) -> str:
    """Format timestamp to Qwen-native `<t.t seconds>` string."""
    if timestamp_sec < 0:
        raise ValueError(f"timestamp_sec must be non-negative, got {timestamp_sec}")
    return f"<{timestamp_sec:.1f} seconds>"


def format_ack_text(ack_id: int, status: AckStatus | str) -> str:
    """Format deterministic single-line action acknowledgement."""
    if ack_id < 1:
        raise ValueError(f"ack_id must be >= 1, got {ack_id}")
    st = status.value if isinstance(status, AckStatus) else str(status)
    valid = {s.value for s in AckStatus}
    if st not in valid:
        raise ValueError(f"Invalid ack status {st!r}; must be one of {sorted(valid)}")
    return f"[ack #{ack_id}: {st}]"


def compute_mod4_pad_count(l_before: int, l_ts: int) -> int:
    """Compute pre-timestamp alignment pad count `p = (-(L_before + L_ts + 1)) % 4`.

    Places `<|vision_start|>` at `4k + 3` and the first `<|video_pad|>` at `4(k + 1)`.
    """
    if l_before < 0 or l_ts <= 0:
        raise ValueError(f"Expected l_before >= 0 and l_ts > 0, got l_before={l_before}, l_ts={l_ts}")
    return (-(l_before + l_ts + 1)) % 4


def expand_quad_coords(quad_coords: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Validate raster-ordered `1x4` horizontal quads `(h, w_start)` and expand to 4 patch coords."""
    if not quad_coords:
        raise ValueError("quad_coords must be non-empty for a visual tick")
    expanded: List[Tuple[int, int]] = []
    prev_key: Optional[Tuple[int, int]] = None
    for h, w0 in quad_coords:
        if h < 0 or w0 < 0:
            raise ValueError(f"Negative quad coordinate ({h}, {w0})")
        if w0 % 4 != 0:
            raise ValueError(f"1x4 quad start column w0={w0} must be divisible by 4")
        key = (int(h), int(w0))
        if prev_key is not None and key <= prev_key:
            raise ValueError(
                f"quad_coords must be strictly sorted in row-major raster order; "
                f"got {key} after {prev_key}"
            )
        prev_key = key
        expanded.extend([(key[0], key[1] + offset) for offset in range(4)])
    return expanded


def full_grid_quad_coords(h_merged: int, w_merged: int) -> List[Tuple[int, int]]:
    """Return all `(h, 4*q)` quads in row-major raster order for a full keyframe."""
    if h_merged <= 0 or w_merged <= 0 or w_merged % 4 != 0:
        raise ValueError(
            f"Invalid merged grid ({h_merged}, {w_merged}); w_merged must be positive multiple of 4"
        )
    return [(h, w0) for h in range(h_merged) for w0 in range(0, w_merged, 4)]


@dataclass
class TickSegment:
    """Serialized token segment produced by one of the 4 tick builders."""

    tick_type: str
    timestamp_sec: float
    token_ids: List[int]
    ple_input_ids: List[int]
    visual_coords: List[Tuple[int, int]] = field(default_factory=list)
    pad_count: int = 0
    is_keyframe: bool = False
    loss_mask_zero: bool = True

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_visual_tokens(self) -> int:
        return len(self.visual_coords)


def _encode_no_special(tokenizer: Any, text: str) -> List[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(i) for i in ids]


def encode_untrusted_text(tokenizer: Any, text: str) -> List[int]:
    """C-P1-13: Encode untrusted text (user input, goal, ledger, note) with ``split_special_tokens=True``.

    Prevents literal control tags like ``<|act|>`` or ``<|im_end|>`` inside user/page text from
    being tokenized into special protocol token IDs and injecting into the action channel.
    """
    try:
        ids = tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)
        return [int(i) for i in ids]
    except TypeError:
        pass
    if hasattr(tokenizer, "split_special_tokens"):
        prev = getattr(tokenizer, "split_special_tokens")
        try:
            setattr(tokenizer, "split_special_tokens", True)
            ids = tokenizer.encode(text, add_special_tokens=False)
            return [int(i) for i in ids]
        finally:
            try:
                setattr(tokenizer, "split_special_tokens", prev)
            except Exception:
                pass
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(i) for i in ids]


def _resolve_pad_id(
    tokenizer: Any,
    protocol_tokens: Optional[ProtocolTokens] = None,
    pad_token_id: Optional[int] = None,
) -> int:
    if pad_token_id is not None:
        return int(pad_token_id)
    if protocol_tokens is not None:
        return int(protocol_tokens.pad_align_id)
    return get_single_whitespace_pad_id(tokenizer)


def build_visual_tick(
    l_before: int,
    timestamp_sec: float,
    quad_coords: Sequence[Tuple[int, int]],
    tokenizer: Any,
    protocol_tokens: Optional[ProtocolTokens] = None,
    pad_token_id: Optional[int] = None,
    is_keyframe: bool = False,
) -> TickSegment:
    """Build a mod-4 aligned visual delta or keyframe tick.

    Layout: `[pad_id]*p + <t.t seconds> + <|vision_start|> + <|video_pad|>*(4*M) + <|vision_end|>`
    with ZERO intervening tokens between `<t.t seconds>`, `<|vision_start|>`, and `<|video_pad|>`.
    """
    expanded_coords = expand_quad_coords(quad_coords)
    ts_ids = _encode_no_special(tokenizer, format_timestamp(timestamp_sec))
    pad_id = _resolve_pad_id(tokenizer, protocol_tokens, pad_token_id)

    p = compute_mod4_pad_count(l_before, len(ts_ids))
    idx_vision_start = l_before + p + len(ts_ids)
    idx_first_video_pad = idx_vision_start + 1
    assert idx_vision_start % 4 == 3, (
        f"Alignment violation: <|vision_start|> at {idx_vision_start} (mod 4 = {idx_vision_start % 4})"
    )
    assert idx_first_video_pad % 4 == 0, (
        f"Alignment violation: first <|video_pad|> at {idx_first_video_pad} (mod 4 = {idx_first_video_pad % 4})"
    )

    n_vis = len(expanded_coords)
    token_ids = (
        [pad_id] * p
        + ts_ids
        + [VISION_START_ID]
        + [VIDEO_TOKEN_ID] * n_vis
        + [VISION_END_ID]
    )
    return TickSegment(
        tick_type="visual_keyframe" if is_keyframe else "visual_delta",
        timestamp_sec=timestamp_sec,
        token_ids=token_ids,
        ple_input_ids=list(token_ids),
        visual_coords=expanded_coords,
        pad_count=p,
        is_keyframe=is_keyframe,
        loss_mask_zero=True,
    )


def build_wait_heartbeat_tick(
    timestamp_sec: float,
    tokenizer: Any,
) -> TickSegment:
    """Build an empty wait backoff heartbeat tick: `<t.t seconds>` only (0 visual tokens)."""
    ts_ids = _encode_no_special(tokenizer, format_timestamp(timestamp_sec))
    return TickSegment(
        tick_type="wait_heartbeat",
        timestamp_sec=timestamp_sec,
        token_ids=ts_ids,
        ple_input_ids=list(ts_ids),
        visual_coords=[],
        pad_count=0,
        is_keyframe=False,
        loss_mask_zero=True,
    )


def build_ack_tick(
    timestamp_sec: float,
    ack_id: int,
    status: AckStatus | str,
    tokenizer: Any,
    l_before: Optional[int] = None,
    quad_coords: Optional[Sequence[Tuple[int, int]]] = None,
    user_text: Optional[str] = None,
    protocol_tokens: Optional[ProtocolTokens] = None,
    pad_token_id: Optional[int] = None,
    is_keyframe: bool = False,
) -> TickSegment:
    """Build a deterministic action-ack tick, optionally carrying co-occurring quads or user input.

    When `quad_coords` is provided alongside the ack, `l_before` is required so the trailing visual
    payload receives exact pre-timestamp mod-4 alignment padding without inserting any space
    between `<t.t seconds>`, `<|vision_start|>`, and `<|video_pad|>`.
    """
    ts_ids = _encode_no_special(tokenizer, format_timestamp(timestamp_sec))
    ack_ids = _encode_no_special(tokenizer, format_ack_text(ack_id, status))
    token_ids: List[int] = ts_ids + ack_ids
    visual_coords: List[Tuple[int, int]] = []
    pad_count = 0

    if user_text:
        nl_ids = _encode_no_special(tokenizer, "\n")
        body = str(user_text)
        token_ids.extend(nl_ids)
        token_ids.extend(encode_untrusted_text(tokenizer, body))
        if not body.endswith("\n"):
            token_ids.extend(nl_ids)

    if quad_coords:
        if l_before is None:
            raise ValueError("l_before must be provided when attaching quad_coords to an ack tick")
        vis_seg = build_visual_tick(
            l_before=l_before + len(token_ids),
            timestamp_sec=timestamp_sec,
            quad_coords=quad_coords,
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            pad_token_id=pad_token_id,
            is_keyframe=is_keyframe,
        )
        token_ids.extend(vis_seg.token_ids)
        visual_coords.extend(vis_seg.visual_coords)
        pad_count = vis_seg.pad_count

    return TickSegment(
        tick_type="action_ack",
        timestamp_sec=timestamp_sec,
        token_ids=token_ids,
        ple_input_ids=list(token_ids),
        visual_coords=visual_coords,
        pad_count=pad_count,
        is_keyframe=is_keyframe and bool(quad_coords),
        loss_mask_zero=True,
    )


def build_user_input_tick(
    timestamp_sec: float,
    user_text: str,
    tokenizer: Any,
) -> TickSegment:
    """Build a streaming user-input tick: `<t.t seconds>` + user instruction text + `\\n`.

    Always appends a trailing newline (`\\n`) when absent so bare unpunctuated user prompts
    have an explicit turn boundary before `<think>` (1:1 parity with `Arm B` caches,
    `SGLangSessionEngine`, and `LocalGGUFBackend`).
    """
    ts_ids = _encode_no_special(tokenizer, format_timestamp(timestamp_sec))
    body = str(user_text)
    text_ids = encode_untrusted_text(tokenizer, body)
    if not body.endswith("\n"):
        text_ids = text_ids + _encode_no_special(tokenizer, "\n")
    token_ids = ts_ids + text_ids
    return TickSegment(
        tick_type="user_input",
        timestamp_sec=timestamp_sec,
        token_ids=token_ids,
        ple_input_ids=list(token_ids),
        visual_coords=[],
        pad_count=0,
        is_keyframe=False,
        loss_mask_zero=True,
    )


def build_static_image_tokens(h_merged: int, w_merged: int) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Build non-streaming static single-image token sequence (Bucket 3 AgentNet ONLY).

    Strictly uses `IMAGE_TOKEN_ID = 248056` with NO timestamps and NO ledger.
    """
    if h_merged <= 0 or w_merged <= 0:
        raise ValueError(f"Expected positive grid dims, got ({h_merged}, {w_merged})")
    coords = [(h, w) for h in range(h_merged) for w in range(w_merged)]
    token_ids = [VISION_START_ID] + [IMAGE_TOKEN_ID] * len(coords) + [VISION_END_ID]
    return token_ids, coords
