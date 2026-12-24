"""Shared WebSocket wire protocol for SkyDuplex streaming inference server and thin clients.

Design invariant:
- ZERO `torch` or `transformers` imports so lightweight macOS / desktop thin clients
  can import `skydive.server.protocol` directly in minimal virtual environments.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field, fields
import io
import json
import math
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, Type, Union

from skydive.protocol.feedback import format_action_feedback, sanitize_action_error, sanitize_action_feedback

PROTOCOL_VERSION: int = 1

ControlCommand = Literal["pause", "resume", "stop", "reset", "compact"]
VALID_CONTROL_COMMANDS = frozenset({"pause", "resume", "stop", "reset", "compact"})
VALID_ENGINE_NAMES = frozenset({"transformers", "sglang"})


class ProtocolError(ValueError):
    """Raised when a WebSocket protocol message cannot be decoded or validated."""


class _BaseMessage:
    """Common serialization mixin for typed WebSocket JSON messages."""

    MSG_TYPE: ClassVar[str] = ""

    @property
    def type(self) -> str:
        return self.MSG_TYPE

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"type": self.MSG_TYPE}
        for f in fields(self):  # type: ignore[arg-type]
            val = getattr(self, f.name)
            if isinstance(val, tuple):
                val = list(val)
            out[f.name] = val
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Client -> Server messages
# ---------------------------------------------------------------------------


@dataclass
class SessionStartMessage(_BaseMessage):
    """Initialize or reconfigure a streaming inference session."""

    MSG_TYPE: ClassVar[str] = "session_start"

    goal: Optional[str] = None
    mode: str = "gui"
    grid_hw: Optional[List[int]] = None
    reasoning_effort: Optional[str] = None
    temperature: float = 0.0
    screen_info: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.mode not in ("gui", "video"):
            raise ProtocolError(f"Unsupported session mode {self.mode!r}; expected 'gui' or 'video'")
        if self.grid_hw is not None:
            if len(self.grid_hw) != 2:
                raise ProtocolError(f"grid_hw must have length 2, got {self.grid_hw!r}")
            self.grid_hw = [int(self.grid_hw[0]), int(self.grid_hw[1])]
            if self.grid_hw[0] <= 0 or self.grid_hw[1] <= 0:
                raise ProtocolError(f"grid_hw dimensions must be positive, got {self.grid_hw!r}")
        self.temperature = float(self.temperature)


@dataclass
class FrameMessage(_BaseMessage):
    """Client video/screen frame submitted for streaming inference."""

    MSG_TYPE: ClassVar[str] = "frame"

    seq: int
    timestamp_s: float
    data_b64: str
    format: str = "jpeg"
    force_keyframe: bool = False
    is_gop_keyframe: bool = False

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.timestamp_s = float(self.timestamp_s)
        self.data_b64 = str(self.data_b64)
        self.format = str(self.format)
        self.force_keyframe = bool(self.force_keyframe)
        self.is_gop_keyframe = bool(self.is_gop_keyframe)


@dataclass
class UserInputMessage(_BaseMessage):
    """Mid-session streaming user instruction / follow-up goal."""

    MSG_TYPE: ClassVar[str] = "user_input"

    timestamp_s: float
    text: str

    def __post_init__(self) -> None:
        self.timestamp_s = float(self.timestamp_s)
        self.text = str(self.text)


@dataclass
class FreshFrameMessage(_BaseMessage):
    """Post-`<|/act|>` (`+16.7ms`) fresh frame for pre-dispatch guard verification."""

    MSG_TYPE: ClassVar[str] = "fresh_frame"

    action_seq: int
    timestamp_s: float
    data_b64: str
    format: str = "jpeg"
    user_input_pending: bool = False

    def __post_init__(self) -> None:
        self.action_seq = int(self.action_seq)
        self.timestamp_s = float(self.timestamp_s)
        self.data_b64 = str(self.data_b64)
        self.format = str(self.format)
        self.user_input_pending = bool(self.user_input_pending)


@dataclass
class ActionResultMessage(_BaseMessage):
    """Client execution receipt after dispatching (or failing to dispatch) an approved action."""

    MSG_TYPE: ClassVar[str] = "action_result"

    action_seq: int
    timestamp_s: float
    dispatched: bool
    error: Optional[str] = None
    feedback: Optional[Dict[str, str]] = None

    def __post_init__(self) -> None:
        if type(self.action_seq) is not int or not 0 < self.action_seq < 2**63:
            raise ProtocolError("Expected a positive integer action sequence")
        self.timestamp_s = float(self.timestamp_s)
        if not math.isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ProtocolError("Expected a non-negative, finite receipt timestamp")
        if not isinstance(self.dispatched, bool):
            raise ProtocolError("Expected a boolean dispatched field")
        self.error = sanitize_action_error(self.error)
        if self.feedback is not None:
            self.feedback = sanitize_action_feedback(self.feedback)
            if self.feedback is None or not format_action_feedback(
                self.action_seq, self.dispatched, self.error, self.feedback
            ):
                raise ProtocolError("Invalid action feedback kind, fields or cell address")


@dataclass
class ZoomCropMessage(_BaseMessage):
    """Option A native region-zoom high-res crop sent by the client in response to ``zoom(...)``."""

    MSG_TYPE: ClassVar[str] = "zoom_crop"

    seq: int
    timestamp_s: float
    bbox: List[float]
    data_b64: str
    format: str = "jpeg"
    ack_id: Optional[int] = None

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.timestamp_s = float(self.timestamp_s)
        if not isinstance(self.bbox, (list, tuple)) or len(self.bbox) != 4:
            raise ProtocolError(f"ZoomCropMessage.bbox must have 4 floats, got {self.bbox!r}")
        self.bbox = [float(v) for v in self.bbox]
        self.data_b64 = str(self.data_b64)
        self.format = str(self.format)
        self.ack_id = int(self.ack_id) if self.ack_id is not None else None


@dataclass
class ControlMessage(_BaseMessage):
    """Session control command (`pause`, `resume`, `stop`, `reset`, `compact`)."""

    MSG_TYPE: ClassVar[str] = "control"

    cmd: ControlCommand

    def __post_init__(self) -> None:
        if self.cmd not in VALID_CONTROL_COMMANDS:
            raise ProtocolError(
                f"Invalid control command {self.cmd!r}; expected one of {sorted(VALID_CONTROL_COMMANDS)}"
            )


@dataclass
class PingMessage(_BaseMessage):
    """Client latency/keepalive ping."""

    MSG_TYPE: ClassVar[str] = "ping"

    t: float

    def __post_init__(self) -> None:
        self.t = float(self.t)


# ---------------------------------------------------------------------------
# Server -> Client messages
# ---------------------------------------------------------------------------


@dataclass
class SessionReadyMessage(_BaseMessage):
    """Server handshake response after `session_start`."""

    MSG_TYPE: ClassVar[str] = "session_ready"

    session_id: str
    engine: str
    model_family: str
    grid_hw: List[int]
    recommended_size: List[int]
    protocol_version: int = PROTOCOL_VERSION
    action_feedback: bool = False

    def __post_init__(self) -> None:
        self.session_id = str(self.session_id)
        self.engine = str(self.engine)
        self.model_family = str(self.model_family)
        self.grid_hw = [int(self.grid_hw[0]), int(self.grid_hw[1])]
        self.recommended_size = [int(self.recommended_size[0]), int(self.recommended_size[1])]
        self.protocol_version = int(self.protocol_version)
        self.action_feedback = self.action_feedback is True


@dataclass
class TokenMessage(_BaseMessage):
    """Incremental decoded token piece streamed during a micro-turn."""

    MSG_TYPE: ClassVar[str] = "token"

    seq: int
    piece: str
    mode: str

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.piece = str(self.piece)
        self.mode = str(self.mode)


@dataclass
class TurnMessage(_BaseMessage):
    """Completed micro-turn result returned for a processed frame."""

    MSG_TYPE: ClassVar[str] = "turn"

    seq: int
    timestamp_s: float
    mode: str
    stop_reason: str
    think: str
    text: str
    raw_text: str
    action: Optional[Dict[str, Any]]
    action_text: Optional[str]
    action_seq: Optional[int]
    needs_fresh_frame: bool
    compacted: bool
    vis_tokens_fed: int
    vis_tokens_dense: int
    kv_len: int
    decode_ms: float
    compaction_ms: float
    next_wait_sec: float

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.timestamp_s = float(self.timestamp_s)
        self.mode = str(self.mode)
        self.stop_reason = str(self.stop_reason)
        self.think = str(self.think)
        self.text = str(self.text)
        self.raw_text = str(self.raw_text)
        self.action_seq = int(self.action_seq) if self.action_seq is not None else None
        self.needs_fresh_frame = bool(self.needs_fresh_frame)
        self.compacted = bool(self.compacted)
        self.vis_tokens_fed = int(self.vis_tokens_fed)
        self.vis_tokens_dense = int(self.vis_tokens_dense)
        self.kv_len = int(self.kv_len)
        self.decode_ms = float(self.decode_ms)
        self.compaction_ms = float(self.compaction_ms)
        self.next_wait_sec = float(self.next_wait_sec)


@dataclass
class GuardDecisionMessage(_BaseMessage):
    """Outcome of the `+16.7ms` fresh-frame pre-dispatch guard."""

    MSG_TYPE: ClassVar[str] = "guard_decision"

    action_seq: int
    ack_id: int
    status: str
    dispatched: bool
    max_target_cos_dist: float

    def __post_init__(self) -> None:
        self.action_seq = int(self.action_seq)
        self.ack_id = int(self.ack_id)
        self.status = str(self.status)
        self.dispatched = bool(self.dispatched)
        self.max_target_cos_dist = float(self.max_target_cos_dist)


@dataclass
class StatusMessage(_BaseMessage):
    """Server status update (control acknowledgements, compaction updates, session state)."""

    MSG_TYPE: ClassVar[str] = "status"

    state: str
    message: str
    kv_len: int = 0
    compaction_count: int = 0

    def __post_init__(self) -> None:
        self.state = str(self.state)
        self.message = str(self.message)
        self.kv_len = int(self.kv_len)
        self.compaction_count = int(self.compaction_count)


@dataclass
class ErrorMessage(_BaseMessage):
    """Structured error notification."""

    MSG_TYPE: ClassVar[str] = "error"

    code: str
    message: str

    def __post_init__(self) -> None:
        self.code = str(self.code)
        self.message = str(self.message)


@dataclass
class PongMessage(_BaseMessage):
    """Server reply to `ping`."""

    MSG_TYPE: ClassVar[str] = "pong"

    t: float

    def __post_init__(self) -> None:
        self.t = float(self.t)


ClientMessage = Union[
    SessionStartMessage,
    FrameMessage,
    UserInputMessage,
    FreshFrameMessage,
    ZoomCropMessage,
    ActionResultMessage,
    ControlMessage,
    PingMessage,
]

ServerMessage = Union[
    SessionReadyMessage,
    TokenMessage,
    TurnMessage,
    GuardDecisionMessage,
    StatusMessage,
    ErrorMessage,
    PongMessage,
]

ProtocolMessage = Union[ClientMessage, ServerMessage]

CLIENT_MESSAGE_TYPES: Dict[str, Type[_BaseMessage]] = {
    SessionStartMessage.MSG_TYPE: SessionStartMessage,
    FrameMessage.MSG_TYPE: FrameMessage,
    UserInputMessage.MSG_TYPE: UserInputMessage,
    FreshFrameMessage.MSG_TYPE: FreshFrameMessage,
    ZoomCropMessage.MSG_TYPE: ZoomCropMessage,
    ActionResultMessage.MSG_TYPE: ActionResultMessage,
    ControlMessage.MSG_TYPE: ControlMessage,
    PingMessage.MSG_TYPE: PingMessage,
}

SERVER_MESSAGE_TYPES: Dict[str, Type[_BaseMessage]] = {
    SessionReadyMessage.MSG_TYPE: SessionReadyMessage,
    TokenMessage.MSG_TYPE: TokenMessage,
    TurnMessage.MSG_TYPE: TurnMessage,
    GuardDecisionMessage.MSG_TYPE: GuardDecisionMessage,
    StatusMessage.MSG_TYPE: StatusMessage,
    ErrorMessage.MSG_TYPE: ErrorMessage,
    PongMessage.MSG_TYPE: PongMessage,
}

MESSAGE_TYPES: Dict[str, Type[_BaseMessage]] = {
    **CLIENT_MESSAGE_TYPES,
    **SERVER_MESSAGE_TYPES,
}


def encode_message(msg: Union[_BaseMessage, Dict[str, Any]]) -> str:
    """Serialize a typed protocol message (or raw dict with `'type'`) to compact UTF-8 JSON."""
    if isinstance(msg, _BaseMessage):
        return msg.to_json()
    if isinstance(msg, dict):
        msg_type = msg.get("type")
        if not isinstance(msg_type, str) or msg_type not in MESSAGE_TYPES:
            raise ProtocolError(f"Unknown or missing message type: {msg_type!r}")
        # Round-trip through dataclass validation so wire payloads are always schema-compliant.
        typed = decode_message(msg)
        return typed.to_json()
    raise ProtocolError(f"Unsupported message object type: {type(msg).__name__}")


def decode_message(raw: Union[str, bytes, Dict[str, Any]]) -> ProtocolMessage:
    """Deserialize and validate a JSON string, UTF-8 bytes, or dict into a typed message."""
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"Invalid UTF-8 message bytes: {exc}") from exc

    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"Invalid JSON payload: {exc}") from exc
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ProtocolError(f"Expected str, bytes, or dict; got {type(raw).__name__}")

    if not isinstance(data, dict):
        raise ProtocolError(f"Protocol message must be a JSON object, got {type(data).__name__}")

    msg_type = data.get("type")
    if not isinstance(msg_type, str) or msg_type not in MESSAGE_TYPES:
        raise ProtocolError(f"Unknown or missing message type: {msg_type!r}")

    cls = MESSAGE_TYPES[msg_type]
    valid_field_names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    kwargs = {k: v for k, v in data.items() if k in valid_field_names}
    try:
        return cls(**kwargs)  # type: ignore[return-value]
    except ProtocolError:
        raise
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise ProtocolError(f"Invalid fields for message type {msg_type!r}: {exc}") from exc


# ---------------------------------------------------------------------------
# Lightweight JPEG/base64 frame encoding & decoding helpers (zero torch!)
# ---------------------------------------------------------------------------


def encode_frame_jpeg_b64(
    frame: Any,
    *,
    quality: int = 85,
    size: Optional[Tuple[int, int]] = None,
) -> str:
    """Encode a PIL Image, HWC RGB uint8 numpy array, or raw image bytes to base64 JPEG.

    Uses lazy Pillow import so importing `skydive.server.protocol` has minimal overhead
    and zero `torch` dependency.
    """
    from PIL import Image

    if isinstance(frame, Image.Image):
        img = frame.convert("RGB")
    elif isinstance(frame, (bytes, bytearray)):
        with Image.open(io.BytesIO(frame)) as loaded:
            img = loaded.convert("RGB")
    else:
        # Support numpy ndarray (or array-like) without hard-importing numpy unless needed
        import numpy as np

        arr = np.asarray(frame)
        if arr.ndim != 3:
            raise ProtocolError(f"Expected 3D image array [H, W, C], got shape {arr.shape}")
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.shape[2] != 3:
            raise ProtocolError(f"Expected 3 RGB channels, got shape {arr.shape}")
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
                arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    if size is not None:
        tw, th = int(size[0]), int(size[1])
        if tw <= 0 or th <= 0:
            raise ProtocolError(f"Target size must be positive, got {size!r}")
        if img.size != (tw, th):
            img = img.resize((tw, th), resample=Image.Resampling.BICUBIC)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_frame_b64(data_b64: str, *, fmt: Optional[str] = None) -> Any:
    """Decode a base64-encoded JPEG/PNG image string into a detached RGB `PIL.Image.Image`."""
    from PIL import Image

    if not isinstance(data_b64, str) or not data_b64.strip():
        raise ProtocolError("Frame data_b64 must be a non-empty base64 string")

    payload = data_b64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise ProtocolError(f"Failed to decode base64 frame data: {exc}") from exc

    if not raw:
        raise ProtocolError("Decoded frame payload is empty")

    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except Exception as exc:
        raise ProtocolError(f"Failed to decode image bytes (format={fmt!r}): {exc}") from exc


__all__ = [
    "ActionResultMessage",
    "CLIENT_MESSAGE_TYPES",
    "ClientMessage",
    "ControlCommand",
    "ControlMessage",
    "ErrorMessage",
    "FrameMessage",
    "FreshFrameMessage",
    "GuardDecisionMessage",
    "MESSAGE_TYPES",
    "PROTOCOL_VERSION",
    "PingMessage",
    "PongMessage",
    "ProtocolError",
    "ProtocolMessage",
    "SERVER_MESSAGE_TYPES",
    "ServerMessage",
    "SessionReadyMessage",
    "SessionStartMessage",
    "StatusMessage",
    "TokenMessage",
    "TurnMessage",
    "UserInputMessage",
    "VALID_CONTROL_COMMANDS",
    "VALID_ENGINE_NAMES",
    "ZoomCropMessage",
    "decode_frame_b64",
    "decode_message",
    "encode_frame_jpeg_b64",
    "encode_message",
]
