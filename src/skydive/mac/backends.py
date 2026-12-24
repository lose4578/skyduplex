"""Unified inference backends for the SkyDuplex macOS desktop client.

Zero top-level ``torch`` or ``transformers`` imports:
- :class:`WebSocketBackend`: connects to remote GPU ``skyduplex serve`` (supporting
  both native ``StatefulSessionRunner`` and ``SGLang`` engines) over the shared
  JSON WebSocket wire protocol, preferring ``websockets`` when installed with a
  complete RFC 6455 stdlib TCP/TLS fallback.
- :class:`LocalGGUFBackend`: runs local Apple Silicon Metal inference via an
  external or auto-supervised ``llama-server`` (``slot_id=0``, ``cache_prompt=True``,
  ``--mmproj``) OR an external ``ollama`` server (``provider="ollama"`` /
  :class:`OllamaBackend`), with pure-NumPy ``GridPixelGate`` heartbeat skipping,
  local ``+16.7ms`` Fresh-Frame Guard, verbatim goal stack + action ledger, and
  5-section proactive compaction.
- :class:`LocalPyTorchBackend`: strictly lazy-imports ``skydive.session.SkyDuplex``
  inside :meth:`connect` so ``skydive.mac`` stays 100% torch-free unless selected.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import hashlib
import io
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

from skydive.mac.capture import (
    DEFAULT_TARGET_SIZE,
    DEFAULT_ZOOM_SIZE,
    GridPixelGate,
    resize_to_grid,
    validate_target_size,
)
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.feedback import (
    ActionFeedbackState,
    format_action_feedback,
    sanitize_action_error,
    sanitize_action_feedback,
)
from skydive.protocol.ir import ActionStep, ActionType, CoordConfig, map_zoom_to_global, parse_action_text
from skydive.protocol.rendering import (
    DEFAULT_GUI_SYSTEM_PROMPT,
    DEFAULT_PROACTIVE_SYSTEM_PROMPT,
    render_compaction_prefix_text,
    render_system_prefix,
)
from skydive.protocol.ticks import AckStatus, format_ack_text, format_timestamp
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    NOTE_END,
    NOTE_START,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    WAIT_TOKEN,
)
from skydive.runner.compaction import CompactionConfig, SyncCompactor
from skydive.runner.guard import (
    BACKOFF_SCHEDULE_SEC,
    ActionLedgerEntry,
    DualSilenceController,
    ledger_excerpt,
    say_expects_user_reply,
)

GUI_SYSTEM_PROMPT: str = DEFAULT_GUI_SYSTEM_PROMPT
VIDEO_SYSTEM_PROMPT: str = DEFAULT_PROACTIVE_SYSTEM_PROMPT

SKYDUPLEX_STOP_SEQUENCES: Tuple[str, ...] = (
    ACT_END,
    SAY_END,
    WAIT_TOKEN,
    SLEEP_TOKEN,
    NOTE_END,
    "<|im_end|>",
)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SAY_RE = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)
_ACT_RE = re.compile(r"<\|act\|>(.*?)<\|/act\|>", re.DOTALL)
_NOTE_RE = re.compile(r"<note>(.*?)</note>", re.DOTALL)
_PROTOCOL_TAG_RE = re.compile(
    "|".join(
        re.escape(tok)
        for tok in (
            THINK_START_TOKEN,
            THINK_END_TOKEN,
            SAY_START,
            SAY_END,
            ACT_START,
            ACT_END,
            NOTE_START,
            NOTE_END,
            WAIT_TOKEN,
            SLEEP_TOKEN,
            "<|im_end|>",
        )
    )
)


@dataclass
class BackendTurn:
    """Unified turn result returned by all macOS agent backends."""

    timestamp_s: float
    mode: str
    stop_reason: str
    think: str
    text: str
    raw_text: str
    action: Optional[ActionStep]
    action_text: Optional[str]
    action_seq: Optional[int]
    needs_fresh_frame: bool
    compacted: bool
    vis_tokens_fed: int
    vis_tokens_dense: int
    kv_len: int
    decode_ms: float
    next_wait_sec: float
    compaction_ms: float = 0.0


@dataclass
class BackendGuardResult:
    """Unified ``+16.7ms`` Fresh-Frame Guard decision across all backends."""

    ack_id: int
    status: str
    dispatched: bool
    max_target_cos_dist: float


def encode_frame_jpeg_b64(
    image: Image.Image,
    *,
    target_size: Optional[Tuple[int, int]] = None,
    quality: int = 80,
) -> str:
    """Pure-scale resize image to exact 128x32 grid (native aspect ratio if None) and base64-encode as JPEG."""
    resized = resize_to_grid(image, target_size=target_size)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_model_turn(
    raw_text: str,
    *,
    stopping_word: str = "",
    width: int = 1280,
    height: int = 704,
    coord_config: CoordConfig = CoordConfig(),
) -> Tuple[str, str, str, str, Optional[ActionStep], Optional[str], Optional[str]]:
    """Parse raw model output into ``(mode, stop_reason, think, text, action, action_text, note_text)``."""
    full_text = raw_text
    if stopping_word and not full_text.endswith(stopping_word):
        full_text = full_text + stopping_word

    # 1. Extract <think>...</think>
    m_think = _THINK_RE.search(full_text)
    if m_think is not None:
        think = m_think.group(1).strip()
        without_think = _THINK_RE.sub("", full_text).strip()
    elif THINK_START_TOKEN in full_text:
        before, after = full_text.split(THINK_START_TOKEN, 1)
        think = after.strip()
        without_think = before.strip()
    else:
        think = ""
        without_think = full_text.strip()

    # 2. Extract <|act|>...<|/act|>
    action: Optional[ActionStep] = None
    action_text: Optional[str] = None
    note_text: Optional[str] = None

    m_act = _ACT_RE.search(without_think)
    if m_act is not None or ACT_START in without_think or stopping_word == ACT_END:
        if m_act is not None:
            action_text = m_act.group(1).strip()
        elif ACT_START in without_think:
            action_text = without_think.split(ACT_START, 1)[1].replace(ACT_END, "").strip()
        else:
            action_text = without_think.replace(ACT_END, "").strip()
        try:
            action = parse_action_text(
                f"{ACT_START}{action_text}{ACT_END}",
                width=width,
                height=height,
                coord_config=coord_config,
            )
        except ValueError:
            action = None
        stop_reason = "act_closed" if (ACT_END in full_text or stopping_word == ACT_END) else "act_hard_cap"
        return ("act", stop_reason, think, action_text or "", action, action_text, None)

    # 3. Extract <|say|>...<|/say|>
    m_say = _SAY_RE.search(without_think)
    if m_say is not None or SAY_START in without_think or stopping_word == SAY_END:
        if m_say is not None:
            say_body = m_say.group(1).strip()
        elif SAY_START in without_think:
            say_body = without_think.split(SAY_START, 1)[1].replace(SAY_END, "").strip()
        else:
            say_body = without_think.replace(SAY_END, "").strip()
        return ("say", "closed_block", think, say_body, None, None, None)

    # 4. Extract <note>...</note>
    m_note = _NOTE_RE.search(without_think)
    if m_note is not None or NOTE_START in without_think or stopping_word == NOTE_END:
        if m_note is not None:
            note_text = m_note.group(1).strip()
        elif NOTE_START in without_think:
            note_text = without_think.split(NOTE_START, 1)[1].replace(NOTE_END, "").strip()
        else:
            note_text = without_think.replace(NOTE_END, "").strip()
        return ("note", "closed_block", think, note_text, None, None, note_text)

    # 5. <|wait|> / <|sleep|>
    if WAIT_TOKEN in without_think or stopping_word == WAIT_TOKEN:
        return ("wait", "wait", think, "", None, None, None)
    if SLEEP_TOKEN in without_think or stopping_word == SLEEP_TOKEN:
        return ("sleep", "sleep", think, "", None, None, None)

    # 6. Plain text / EOS fallback
    clean = _PROTOCOL_TAG_RE.sub("", without_think).strip()
    stop_reason = "eos" if stopping_word == "<|im_end|>" else "max_tokens"
    mode = "think" if (think and not clean) else "text"
    return (mode, stop_reason, think, clean, None, None, None)


_NON_GUARD_ACTIONS = frozenset({
    ActionType.TERMINATE.value,
    ActionType.REFUSE.value,
    ActionType.ZOOM.value,
})

_ZOOM_CLICK_MAP: Dict[str, str] = {
    ActionType.ZOOM_CLICK.value: ActionType.CLICK.value,
    ActionType.ZOOM_DOUBLE_CLICK.value: ActionType.DOUBLE_CLICK.value,
    ActionType.ZOOM_RIGHT_CLICK.value: ActionType.RIGHT_CLICK.value,
}


def _resolve_zoom_action_step(
    action: Optional[ActionStep],
    active_bbox: Optional[Tuple[float, float, float, float]],
) -> Tuple[Optional[ActionStep], Optional[Tuple[float, float, float, float]]]:
    """Deterministically remap Option A ``zoom_*click`` to global ``[0, 1]`` coords."""
    if action is None:
        return None, active_bbox
    if action.action_type == ActionType.ZOOM.value:
        return action, (action.bbox if action.bbox is not None else active_bbox)
    mapped_type = _ZOOM_CLICK_MAP.get(action.action_type)
    if mapped_type is not None:
        if active_bbox is not None and action.x is not None and action.y is not None:
            gx, gy = map_zoom_to_global(action.x, action.y, active_bbox, local_scale=1.0)
            params = dict(action.params or {})
            params["mapped_from"] = action.action_type
            params["zoom_bbox"] = [round(v, 6) for v in active_bbox]
            return (
                ActionStep(
                    action_type=mapped_type,
                    width=action.width,
                    height=action.height,
                    x=gx,
                    y=gy,
                    params=params,
                ),
                None,
            )
        return action, None
    return action, None


class MacAgentBackend(ABC):
    """Abstract interface shared by WebSocket, Local GGUF/Ollama, and Local PyTorch backends."""

    @abstractmethod
    def connect(
        self,
        goal: Optional[str],
        mode: str = "gui",
        screen_info: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Initialize the backend session and return handshake metadata."""

    @abstractmethod
    def step_frame(
        self,
        image: Image.Image,
        timestamp_s: float,
        *,
        force_keyframe: bool = False,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        """Ingest one frame and return the resulting model micro-turn."""

    @abstractmethod
    def verify_action(
        self,
        action: ActionStep,
        action_seq: int,
        pre_image: Optional[Image.Image],
        fresh_image: Image.Image,
        timestamp_s: float,
        *,
        user_input_pending: bool = False,
    ) -> BackendGuardResult:
        """Run the ``+16.7ms`` Fresh-Frame Guard before OS action execution."""

    @abstractmethod
    def send_user_input(self, text: str, timestamp_s: float) -> None:
        """Inject a streaming follow-up user goal or message mid-session."""

    @abstractmethod
    def report_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
    ) -> None:
        """Report local OS execution result back to the session backend."""

    def report_feedback(self, action_seq: int, timestamp_s: float, feedback: Dict[str, Any]) -> bool:
        """Report a later observation about a dispatched action if this backend supports it."""
        return False

    def step_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        crop_image: Image.Image,
        timestamp_s: float,
        *,
        ack_id: Optional[int] = None,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        """Feed an Option A high-res zoom crop (``zoom_ready``) and decode the follow-up turn."""
        raise NotImplementedError(f"{type(self).__name__} does not implement step_zoom()")

    @abstractmethod
    def compact(self) -> None:
        """Trigger immediate 5-section context compaction."""

    @abstractmethod
    def close(self) -> None:
        """Cleanly close the backend connection or supervised local server."""


# ---------------------------------------------------------------------------
# Pure-stdlib RFC 6455 synchronous WebSocket client fallback (zero extra deps)
# ---------------------------------------------------------------------------


class _StdlibSyncWebSocketClient:
    """Minimal, RFC 6455-compliant synchronous WebSocket client using Python stdlib only."""

    def __init__(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.url = url
        self.timeout_s = float(timeout_s)
        self._sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._closed = False
        self._handshake(url, headers or {})

    def _handshake(self, url: str, extra_headers: Dict[str, str]) -> None:
        parsed = urllib.parse.urlparse(url)
        scheme = (parsed.scheme or "ws").lower()
        if scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket scheme in {url!r}; expected ws:// or wss://")

        host = parsed.hostname
        if not host:
            raise ValueError(f"Missing hostname in WebSocket URL: {url!r}")
        port = parsed.port or (443 if scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self.timeout_s)
        if scheme == "wss":
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock
        sock.settimeout(self.timeout_s)
        self._sock = sock

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = host if parsed.port is None else f"{host}:{port}"
        req_headers = {
            "Host": host_header,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": ws_key,
            "Sec-WebSocket-Version": "13",
        }
        req_headers.update(extra_headers)
        lines = [f"GET {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in req_headers.items()]
        raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")
        sock.sendall(raw_req)

        # Read HTTP response headers while keeping any trailing WebSocket frame bytes in self._buf
        header_end = -1
        while header_end == -1:
            chunk = sock.recv(4096)
            if not chunk:
                self.close()
                raise ConnectionError("WebSocket server closed connection during HTTP handshake.")
            self._buf.extend(chunk)
            header_end = self._buf.find(b"\r\n\r\n")
            if len(self._buf) > 65536 and header_end == -1:
                self.close()
                raise ConnectionError("WebSocket handshake HTTP response headers too large.")

        header_bytes = bytes(self._buf[:header_end])
        del self._buf[: header_end + 4]

        header_lines = header_bytes.decode("iso-8859-1", errors="replace").split("\r\n")
        status_line = header_lines[0] if header_lines else ""
        parts = status_line.split(" ", 2)
        if len(parts) < 2 or parts[1] != "101":
            self.close()
            raise ConnectionError(f"WebSocket handshake rejected: {status_line!r}")

        resp_headers: Dict[str, str] = {}
        for line in header_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        got_accept = resp_headers.get("sec-websocket-accept", "")
        if got_accept != expected_accept:
            self.close()
            raise ConnectionError(
                f"Invalid Sec-WebSocket-Accept header: got {got_accept!r}, expected {expected_accept!r}"
            )

    def _read_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("WebSocket connection closed unexpectedly.")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed or self._sock is None:
            raise ConnectionError("WebSocket connection is closed.")
        fin_op = 0x80 | (opcode & 0x0F)
        length = len(payload)
        mask_key = os.urandom(4)

        header = bytearray([fin_op])
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)

        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv(self) -> str:
        """Receive one complete text message (handling fragmentation and ping/pong)."""
        fragments: List[bytes] = []
        message_opcode: Optional[int] = None

        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F

            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]

            mask_key = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length > 0 else b""
            if masked:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x9:  # PING -> reply PONG
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # PONG
                continue
            if opcode == 0x8:  # CLOSE
                try:
                    self._send_frame(0x8, payload[:2])
                except Exception:
                    pass
                self.close()
                raise ConnectionError("WebSocket server closed the connection.")

            if opcode in (0x1, 0x2):
                message_opcode = opcode
                fragments = [payload]
            elif opcode == 0x0:
                fragments.append(payload)
            else:
                continue

            if fin and message_opcode is not None:
                data = b"".join(fragments)
                return data.decode("utf-8", errors="replace")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._sock is not None:
            try:
                self._send_frame(0x8, struct.pack("!H", 1000))
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class WebSocketBackend(MacAgentBackend):
    """Remote GPU streaming backend over the shared SkyDuplex WebSocket wire protocol.

    Prefers ``websockets.sync.client`` when installed and falls back automatically
    to :class:`_StdlibSyncWebSocketClient` (pure Python stdlib RFC 6455).
    """

    def __init__(
        self,
        url: str = "ws://127.0.0.1:8765/ws",
        *,
        api_key: Optional[str] = None,
        target_size: Optional[Tuple[int, int]] = None,
        jpeg_quality: int = 80,
        temperature: float = 0.0,
        timeout_s: float = 30.0,
        prefer_stdlib_ws: bool = False,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self._explicit_target_size: Optional[Tuple[int, int]] = (
            validate_target_size(target_size) if target_size is not None else None
        )
        self.target_size: Optional[Tuple[int, int]] = self._explicit_target_size
        self.grid_hw: Tuple[int, int] = (
            (self.target_size[1] // 32, self.target_size[0] // 32)
            if self.target_size is not None
            else (22, 40)
        )
        self.jpeg_quality = int(jpeg_quality)
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.prefer_stdlib_ws = bool(prefer_stdlib_ws)

        self._ws: Optional[Any] = None
        self._seq: int = 0
        self.session_info: Dict[str, Any] = {}
        self.last_status: Dict[str, Any] = {}

    def _open_socket(self) -> Any:
        headers: Dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        if not self.prefer_stdlib_ws:
            try:
                from websockets.sync.client import connect as ws_connect  # type: ignore[import-not-found]

                return ws_connect(
                    self.url,
                    additional_headers=headers or None,
                    open_timeout=self.timeout_s,
                    close_timeout=5.0,
                    max_size=16 * 1024 * 1024,
                )
            except ImportError:
                pass

        return _StdlibSyncWebSocketClient(
            self.url,
            headers=headers,
            timeout_s=self.timeout_s,
        )

    def _send_json(self, payload: Dict[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("WebSocketBackend is not connected; call connect() first.")
        self._ws.send(json.dumps(payload, ensure_ascii=False))

    def _recv_json(self) -> Dict[str, Any]:
        if self._ws is None:
            raise RuntimeError("WebSocketBackend is not connected; call connect() first.")
        raw = self._ws.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        msg = json.loads(raw)
        if not isinstance(msg, dict):
            raise ValueError(f"Expected JSON object from WebSocket server, got {type(msg).__name__}")
        return msg

    def connect(
        self,
        goal: Optional[str],
        mode: str = "gui",
        screen_info: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.close()
        self._seq = 0
        self.session_info = {}
        self._ws = self._open_socket()

        if reasoning_effort is not None:
            reasoning_effort = normalize_reasoning_effort(reasoning_effort)

        grid_hw = [self.grid_hw[0], self.grid_hw[1]] if self._explicit_target_size is not None else None
        self._send_json(
            {
                "type": "session_start",
                "goal": goal,
                "mode": mode,
                "grid_hw": grid_hw,
                "reasoning_effort": reasoning_effort,
                "temperature": self.temperature,
                "screen_info": screen_info or {},
            }
        )

        while True:
            msg = self._recv_json()
            mtype = msg.get("type")
            if mtype == "session_ready":
                self.session_info = msg
                if self._explicit_target_size is not None:
                    rec_size = msg.get("recommended_size")
                    if isinstance(rec_size, (list, tuple)) and len(rec_size) == 2:
                        try:
                            self.target_size = validate_target_size((int(rec_size[0]), int(rec_size[1])))
                            self.grid_hw = (self.target_size[1] // 32, self.target_size[0] // 32)
                        except ValueError:
                            pass
                    elif isinstance(msg.get("grid_hw"), (list, tuple)) and len(msg["grid_hw"]) == 2:
                        gh, gw = int(msg["grid_hw"][0]), int(msg["grid_hw"][1])
                        if gh > 0 and gw > 0 and gw % 4 == 0:
                            self.grid_hw = (gh, gw)
                            self.target_size = (gw * 32, gh * 32)
                return msg
            if mtype == "error":
                raise RuntimeError(
                    f"Server rejected session_start [{msg.get('code')}]: {msg.get('message')}"
                )
            if mtype == "status":
                self.last_status = msg

    def _recv_turn(
        self,
        seq: int,
        timestamp_s: float,
        *,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        while True:
            msg = self._recv_json()
            mtype = msg.get("type")
            if mtype == "token":
                if on_token is not None:
                    on_token(str(msg.get("piece", "")), str(msg.get("mode", "text")))
                continue
            if mtype == "status":
                self.last_status = msg
                continue
            if mtype == "pong":
                continue
            if mtype == "error":
                raise RuntimeError(
                    f"Server error during seq={seq} [{msg.get('code')}]: {msg.get('message')}"
                )
            if mtype == "turn":
                action_obj: Optional[ActionStep] = None
                raw_action = msg.get("action")
                if isinstance(raw_action, dict):
                    action_obj = ActionStep.from_dict(raw_action)
                elif msg.get("action_text"):
                    try:
                        eff_w = self.target_size[0] if self.target_size is not None else self.grid_hw[1] * 32
                        eff_h = self.target_size[1] if self.target_size is not None else self.grid_hw[0] * 32
                        action_obj = parse_action_text(
                            str(msg["action_text"]),
                            width=eff_w,
                            height=eff_h,
                        )
                    except ValueError:
                        action_obj = None

                action_seq_raw = msg.get("action_seq")
                action_seq = int(action_seq_raw) if action_seq_raw is not None else (
                    seq if action_obj is not None else None
                )
                default_needs = (
                    action_obj is not None and action_obj.action_type not in _NON_GUARD_ACTIONS
                )
                return BackendTurn(
                    timestamp_s=float(msg.get("timestamp_s", timestamp_s)),
                    mode=str(msg.get("mode", "wait")),
                    stop_reason=str(msg.get("stop_reason", "")),
                    think=str(msg.get("think", "")),
                    text=str(msg.get("text", "")),
                    raw_text=str(msg.get("raw_text", "")),
                    action=action_obj,
                    action_text=msg.get("action_text"),
                    action_seq=action_seq,
                    needs_fresh_frame=bool(msg.get("needs_fresh_frame", default_needs)),
                    compacted=bool(msg.get("compacted", False)),
                    vis_tokens_fed=int(msg.get("vis_tokens_fed", 0)),
                    vis_tokens_dense=int(msg.get("vis_tokens_dense", self.grid_hw[0] * self.grid_hw[1])),
                    kv_len=int(msg.get("kv_len", 0)),
                    decode_ms=float(msg.get("decode_ms", 0.0)),
                    next_wait_sec=float(msg.get("next_wait_sec", 0.25)),
                    compaction_ms=float(msg.get("compaction_ms", 0.0)),
                )

    def step_frame(
        self,
        image: Image.Image,
        timestamp_s: float,
        *,
        force_keyframe: bool = False,
        on_token: Optional[Callable[[str, str], None]] = None,
        is_gop_keyframe: bool = False,
    ) -> BackendTurn:
        self._seq += 1
        seq = self._seq
        resized = resize_to_grid(image, target_size=self.target_size)
        self.grid_hw = (resized.height // 32, resized.width // 32)
        data_b64 = encode_frame_jpeg_b64(
            resized,
            target_size=resized.size,
            quality=self.jpeg_quality,
        )
        self._send_json(
            {
                "type": "frame",
                "seq": seq,
                "timestamp_s": float(timestamp_s),
                "data_b64": data_b64,
                "format": "jpeg",
                "force_keyframe": bool(force_keyframe),
                "is_gop_keyframe": bool(is_gop_keyframe),
            }
        )
        return self._recv_turn(seq, timestamp_s, on_token=on_token)

    def step_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        crop_image: Image.Image,
        timestamp_s: float,
        *,
        ack_id: Optional[int] = None,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        self._seq += 1
        seq = self._seq
        zoom_size = (
            crop_image.size
            if (crop_image.size[0] % 128 == 0 and crop_image.size[1] % 32 == 0)
            else smart_resize_128x32(crop_image.width, crop_image.height, preset="default")
        )
        data_b64 = encode_frame_jpeg_b64(
            crop_image,
            target_size=zoom_size,
            quality=max(self.jpeg_quality, 90),
        )
        payload: Dict[str, Any] = {
            "type": "zoom_crop",
            "seq": seq,
            "timestamp_s": float(timestamp_s),
            "bbox": [float(v) for v in bbox],
            "data_b64": data_b64,
            "format": "jpeg",
        }
        if ack_id is not None:
            payload["ack_id"] = int(ack_id)
        self._send_json(payload)
        return self._recv_turn(seq, timestamp_s, on_token=on_token)

    def verify_action(
        self,
        action: ActionStep,
        action_seq: int,
        pre_image: Optional[Image.Image],
        fresh_image: Image.Image,
        timestamp_s: float,
        *,
        user_input_pending: bool = False,
    ) -> BackendGuardResult:
        del action, pre_image  # Server holds authoritative pre-action ViT/pixel reference
        data_b64 = encode_frame_jpeg_b64(
            fresh_image,
            target_size=self.target_size,
            quality=self.jpeg_quality,
        )
        self._send_json(
            {
                "type": "fresh_frame",
                "action_seq": int(action_seq),
                "timestamp_s": float(timestamp_s),
                "data_b64": data_b64,
                "format": "jpeg",
                "user_input_pending": bool(user_input_pending),
            }
        )

        while True:
            msg = self._recv_json()
            mtype = msg.get("type")
            if mtype == "guard_decision":
                return BackendGuardResult(
                    ack_id=int(msg.get("ack_id", action_seq)),
                    status=str(msg.get("status", AckStatus.DISPATCHED.value)),
                    dispatched=bool(msg.get("dispatched", False)),
                    max_target_cos_dist=float(msg.get("max_target_cos_dist", 0.0)),
                )
            if mtype == "status":
                self.last_status = msg
                continue
            if mtype == "error":
                raise RuntimeError(
                    f"Server guard error [{msg.get('code')}]: {msg.get('message')}"
                )

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        self._send_json(
            {
                "type": "user_input",
                "timestamp_s": float(timestamp_s),
                "text": str(text),
            }
        )

    def report_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
    ) -> None:
        self._send_json(
            {
                "type": "action_result",
                "action_seq": int(action_seq),
                "timestamp_s": float(timestamp_s),
                "dispatched": bool(dispatched),
                "error": sanitize_action_error(error) if not dispatched else None,
            }
        )

    def report_feedback(self, action_seq: int, timestamp_s: float, feedback: Dict[str, Any]) -> bool:
        if self._ws is None or self.session_info.get("action_feedback") is not True:
            return False
        clean = sanitize_action_feedback(feedback)
        if not clean or not format_action_feedback(action_seq, True, feedback=clean):
            return False
        self._send_json(
            {
                "type": "action_result",
                "action_seq": int(action_seq),
                "timestamp_s": float(timestamp_s),
                "dispatched": True,
                "feedback": clean,
            }
        )
        return True

    def send_control(self, cmd: Literal["pause", "resume", "stop", "reset", "compact"]) -> None:
        self._send_json({"type": "control", "cmd": cmd})

    def ping(self) -> float:
        t0 = time.monotonic()
        self._send_json({"type": "ping", "t": t0})
        while True:
            msg = self._recv_json()
            if msg.get("type") == "pong":
                return time.monotonic() - t0
            if msg.get("type") == "status":
                self.last_status = msg

    def compact(self) -> None:
        self.send_control("compact")

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._send_json({"type": "control", "cmd": "stop"})
            except Exception:
                pass
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None


# ---------------------------------------------------------------------------
# HTTP JSON helper (prefers httpx, falls back cleanly to stdlib urllib)
# ---------------------------------------------------------------------------


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _http_request_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    timeout_s: float = 60.0,
) -> Tuple[int, Dict[str, Any]]:
    """Send an HTTP GET/POST JSON request using ``httpx`` if installed, else ``urllib.request``."""
    bypass_proxy = _is_loopback_url(url)
    try:
        import httpx  # type: ignore[import-not-found]
    except ImportError:
        httpx = None

    if httpx is not None:
        with httpx.Client(timeout=timeout_s, trust_env=not bypass_proxy) as client:
            if method.upper() == "GET":
                resp = client.get(url)
            else:
                resp = client.post(url, json=payload)
            try:
                body = resp.json() if resp.content else {}
            except Exception:
                body = {"raw": resp.text}
            if not isinstance(body, dict):
                body = {"data": body}
            return resp.status_code, body

    data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method.upper())
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if bypass_proxy
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status_code = int(resp.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        status_code = int(exc.code)
    try:
        body = json.loads(raw) if raw.strip() else {}
    except Exception:
        body = {"raw": raw}
    if not isinstance(body, dict):
        body = {"data": body}
    return status_code, body


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Local GGUF Backend (llama-server default + optional Ollama provider)
# ---------------------------------------------------------------------------


class LocalGGUFBackend(MacAgentBackend):
    """Local Apple Silicon Metal GGUF inference backend (``llama-server`` default, or ``ollama``).

    Features:
    - Connects to an external ``llama_url`` OR auto-launches & supervises ``llama-server``
      with ``-m <gguf> --mmproj <mmproj> --ctx-size <ctx> -ngl <ngl> --flash-attn on``.
    - Calls ``/completion`` with ``slot_id=0`` and ``cache_prompt=True`` (or ``/v1/chat/completions``
      when ``api_mode="openai"``, or Ollama ``/api/generate`` when ``provider="ollama"``).
    - Uses :class:`GridPixelGate` to skip unchanged frames (pure ``<t.t seconds>`` text
      heartbeat with zero ``image_data`` -> maximum KV reuse).
    - Runs local pixel ``+16.7ms`` Fresh-Frame Guard over the target ``3x3`` grid neighborhood.
    - Maintains verbatim ``goal_stack``, ``[Action Receipt Ledger]``, and proactive 5-section
      compaction when estimated tokens >= ``75%`` of ``ctx_size`` or ``stale_keyframes >= max_stale_keyframes``.
    """

    def __init__(
        self,
        *,
        llama_url: Optional[str] = None,
        gguf_path: Optional[str] = None,
        mmproj_path: Optional[str] = None,
        provider: Literal["llama_cpp", "ollama"] = "llama_cpp",
        ollama_model: str = "skyduplex",
        api_mode: Literal["completion", "openai"] = "completion",
        llama_server_bin: str = "llama-server",
        host: str = "127.0.0.1",
        port: int = 8080,
        ctx_size: int = 16384,
        n_gpu_layers: int = -1,
        target_size: Optional[Tuple[int, int]] = None,
        jpeg_quality: int = 80,
        temperature: float = 0.0,
        max_tokens: int = 128,
        compaction_mode: Literal[
            "c1_legacy_stale3",
            "c2_watermark_rich_dialogue",
            "c3_watermark_model_note",
        ] = "c2_watermark_rich_dialogue",
        soft_watermark_ratio: float = 0.75,
        hard_watermark_ratio: float = 0.95,
        max_stale_keyframes: int = 3,
        max_note_tokens: int = 150,
        max_ledger_entries: int = 32,
        max_dialogue_entries: int = 32,
        tau_target_changed: float = 0.06,
        tau_cell_l1: float = 0.03,
        tau_cell_cos: float = 0.015,
        keyframe_dirty_ratio: float = 0.40,
        coord_config: CoordConfig = CoordConfig(),
        startup_timeout_s: float = 120.0,
        request_timeout_s: float = 60.0,
        keep_alive: str = "10m",
        system_prompt: Optional[str] = None,
        model_family: ModelFamily = "qwen3_5",
        allow_autonomous_sleep: bool = True,
    ) -> None:
        if provider not in ("llama_cpp", "ollama"):
            raise ValueError(f"Unsupported provider {provider!r}; expected 'llama_cpp' or 'ollama'")
        if api_mode not in ("completion", "openai"):
            raise ValueError(f"Unsupported api_mode {api_mode!r}; expected 'completion' or 'openai'")

        self.provider: Literal["llama_cpp", "ollama"] = provider
        self.ollama_model = ollama_model
        self.api_mode: Literal["completion", "openai"] = api_mode
        self.llama_server_bin = llama_server_bin
        self.gguf_path = gguf_path
        self.mmproj_path = mmproj_path
        self.host = host
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.n_gpu_layers = int(n_gpu_layers)
        self.target_size: Optional[Tuple[int, int]] = (
            validate_target_size(target_size) if target_size is not None else None
        )
        self.grid_hw: Tuple[int, int] = (
            (self.target_size[1] // 32, self.target_size[0] // 32)
            if self.target_size is not None
            else (22, 40)
        )
        self.jpeg_quality = int(jpeg_quality)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.compactor = SyncCompactor(
            CompactionConfig(
                compaction_mode=compaction_mode,
                context_window=int(ctx_size),
                soft_watermark_ratio=float(soft_watermark_ratio),
                hard_watermark_ratio=float(hard_watermark_ratio),
                max_stale_keyframes=int(max_stale_keyframes),
                max_note_tokens=int(max_note_tokens),
                max_ledger_entries=int(max_ledger_entries),
                max_dialogue_entries=int(max_dialogue_entries),
            )
        )
        self.compaction_mode = self.compactor.config.compaction_mode
        self.soft_watermark_ratio = self.compactor.config.soft_watermark_ratio
        self.max_stale_keyframes = self.compactor.config.max_stale_keyframes
        self.max_ledger_entries = self.compactor.config.max_ledger_entries
        self.max_dialogue_entries = self.compactor.config.max_dialogue_entries
        self.tau_target_changed = float(tau_target_changed)
        self.coord_config = coord_config
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.keep_alive = str(keep_alive)
        self._custom_system_prompt = system_prompt
        self.model_family: ModelFamily = model_family

        if llama_url is not None:
            self.base_url = llama_url.rstrip("/")
        elif provider == "ollama":
            self.base_url = "http://127.0.0.1:11434"
        else:
            self.base_url = f"http://{self.host}:{self.port}"
        self._explicit_url = llama_url is not None

        self.gate = GridPixelGate(
            grid_hw=self.grid_hw,
            tau_cell_l1=tau_cell_l1,
            tau_cell_cos=tau_cell_cos,
            keyframe_dirty_ratio=keyframe_dirty_ratio,
            tau_target_changed=tau_target_changed,
        )
        self.silence = DualSilenceController(
            allow_autonomous_sleep=bool(allow_autonomous_sleep)
        )

        # Managed subprocess state
        self._proc: Optional[subprocess.Popen[bytes]] = None

        # Stateful session fields
        self.mode: str = "gui"
        self.system_prompt: str = system_prompt or GUI_SYSTEM_PROMPT
        self.reasoning_effort: Optional[ReasoningEffort] = None
        self.completed_goals: List[str] = []
        self.dialogue_history: List[str] = []
        self.action_ledger: List[ActionLedgerEntry] = []
        self._progress_note: str = ""
        self._prompt_history: str = ""
        self._multimodal_data: List[str] = []
        self._media_marker: str = "<__media__>"
        self._sleep_token_id: Optional[int] = None
        self._openai_messages: List[Dict[str, Any]] = []
        self._next_img_id: int = 1
        self._next_action_seq: int = 1
        self._next_ack_id: int = 1
        self._action_feedback = ActionFeedbackState()
        self._estimated_tokens: int = 0
        self._stale_keyframes: int = 0
        self._keyframes_since_compact: int = 0
        self.compaction_count: int = 0
        self._pending_compacted: bool = False
        self._pending_compaction_ms: float = 0.0
        self._last_image: Optional[Image.Image] = None
        self._last_timestamp_s: float = 0.0
        self._active_zoom_bbox: Optional[Tuple[float, float, float, float]] = None
        self._just_said: bool = False
        self._awaiting_user_reply_after_say: bool = False

    @property
    def goal_stack(self) -> List[str]:
        return self.silence.goal_stack

    @goal_stack.setter
    def goal_stack(self, value: List[str]) -> None:
        self.silence.goal_stack = list(value)

    def clear_goals(self) -> None:
        """Mark all active goals complete and move them into ``completed_goals``."""
        self._action_feedback.invalidate()
        self.completed_goals.extend(self.silence.goal_stack)
        self.silence.clear_goals()
        self.silence.mode = "sleep"

    def build_llama_server_command(self) -> List[str]:
        """Build the Apple Silicon Metal ``llama-server`` launch command."""
        if not self.gguf_path:
            raise ValueError("gguf_path must be set to launch a managed llama-server subprocess.")
        cmd = [
            self.llama_server_bin,
            "-m",
            str(self.gguf_path),
        ]
        if self.mmproj_path:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
        cmd.extend(
            [
                "--ctx-size",
                str(self.ctx_size),
                "-ngl",
                str(self.n_gpu_layers),
                "--flash-attn",
                "on",
                "--special",
                "--host",
                self.host,
                "--port",
                str(self.port),
            ]
        )
        return cmd

    def _wait_until_healthy(self) -> None:
        health_url = (
            f"{self.base_url}/api/tags"
            if self.provider == "ollama"
            else f"{self.base_url}/health"
        )
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: str = ""
        while time.monotonic() < deadline:
            if self._proc is not None:
                ret = self._proc.poll()
                if ret is not None:
                    stderr_txt = ""
                    if self._proc.stderr is not None:
                        try:
                            stderr_txt = self._proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
                        except Exception:
                            pass
                    raise RuntimeError(
                        f"Managed llama-server exited early with code {ret}: {stderr_txt}"
                    )
            try:
                status_code, body = _http_request_json("GET", health_url, timeout_s=2.0)
                if status_code == 200:
                    st = str(body.get("status", "ok")).lower()
                    if st not in ("loading", "loading model"):
                        return
                last_err = f"HTTP {status_code}: {body}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.25)
        raise TimeoutError(
            f"Timed out waiting for {self.provider} server at {health_url} ({last_err})"
        )

    def _maybe_launch_server(self) -> None:
        if self.provider != "llama_cpp" or self._explicit_url or not self.gguf_path:
            return
        if self._proc is not None and self._proc.poll() is None:
            return  # reconnect (new session) reuses the server this backend already launched
        if self.port == 0:
            self.port = _pick_free_port(self.host)
        self.base_url = f"http://{self.host}:{self.port}"

        bin_resolved = shutil.which(self.llama_server_bin) or self.llama_server_bin
        if not os.path.isfile(bin_resolved) and shutil.which(bin_resolved) is None:
            raise FileNotFoundError(
                f"llama-server executable not found ({self.llama_server_bin!r}). "
                "Install llama.cpp (e.g. 'brew install llama.cpp') or pass --llama-url."
            )
        cmd = self.build_llama_server_command()
        cmd[0] = bin_resolved
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @property
    def _soft_watermark_tokens(self) -> int:
        return self.compactor.config.soft_watermark_tokens

    def _estimate_text_tokens(self, text: str) -> int:
        return max(1, (len(text) + 3) // 4) if text else 0

    def _build_initial_prompt(self) -> str:
        prefix = render_system_prefix(
            self.system_prompt,
            reasoning_effort=self.reasoning_effort,
            model_family=self.model_family,
        )
        if self.goal_stack:
            ts0 = format_timestamp(0.0)
            for g in self.goal_stack:
                prefix += f"{ts0}{g}\n"
        return prefix

    def _record_assistant_say(self, raw_text: str, timestamp_s: float) -> None:
        if SAY_START in raw_text:
            say_idx = raw_text.find(SAY_START)
            say_span = raw_text[say_idx:].strip()
            if say_span:
                self.dialogue_history.append(
                    f"{format_timestamp(timestamp_s)} Assistant: {say_span}"
                )

    def _build_5_section_prefix(self, timestamp_s: float, *, include_media_marker: bool) -> str:
        """Build deterministic 5-section compacted prefix via canonical ``render_compaction_prefix_text``."""
        ledger_lines = [e.format_line() for e in self.action_ledger]
        kept_dialogue = self.dialogue_history if self.compactor.config.preserves_dialogue_history else ()
        prefix_before_vis = render_compaction_prefix_text(
            system_prompt=self.system_prompt,
            goal_stack=self.goal_stack,
            ledger_lines=ledger_lines,
            note_text=self._progress_note,
            reasoning_effort=self.reasoning_effort,
            model_family=self.model_family,
            max_ledger_entries=self.compactor.config.max_ledger_entries,
            max_note_tokens=self.compactor.config.max_note_tokens,
            completed_goals=self.completed_goals,
            dialogue_lines=kept_dialogue,
            max_dialogue_entries=self.compactor.config.max_dialogue_entries,
        )
        ts_str = format_timestamp(timestamp_s)
        sec5 = f"{ts_str}{self._media_marker}" if include_media_marker else ts_str
        return prefix_before_vis + sec5

    def _perform_compaction(
        self,
        anchor_image: Optional[Image.Image],
        timestamp_s: float,
    ) -> Tuple[Optional[str], Optional[int]]:
        """Rebuild the 5-section prefix around ``anchor_image`` and sync ``GridPixelGate``."""
        t0 = time.perf_counter()
        self.compaction_count += 1
        self._stale_keyframes = 0
        self._keyframes_since_compact = 1 if anchor_image is not None else 0
        self._active_zoom_bbox = None

        b64_jpeg: Optional[str] = None
        img_id: Optional[int] = None
        use_media_marker = False
        self._multimodal_data = []
        if anchor_image is not None:
            resized_anchor = resize_to_grid(anchor_image, target_size=self.target_size)
            self.grid_hw = (resized_anchor.height // 32, resized_anchor.width // 32)
            self.gate.update(resized_anchor, force_keyframe=True)
            b64_jpeg = encode_frame_jpeg_b64(
                resized_anchor,
                target_size=resized_anchor.size,
                quality=self.jpeg_quality,
            )
            if self.provider == "llama_cpp" and self.api_mode == "completion":
                img_id = self._next_img_id
                self._next_img_id += 1
                self._multimodal_data = [b64_jpeg]
                use_media_marker = True

        prefix = self._build_5_section_prefix(timestamp_s, include_media_marker=use_media_marker)
        self._prompt_history = prefix
        self._openai_messages = [{"role": "system", "content": prefix}]

        dense_vis = self.grid_hw[0] * self.grid_hw[1]
        self._estimated_tokens = self._estimate_text_tokens(prefix) + (dense_vis if b64_jpeg else 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.compactor.metrics.record_compaction(self._estimated_tokens, compaction_ms=elapsed_ms)
        return b64_jpeg, img_id

    def connect(
        self,
        goal: Optional[str],
        mode: str = "gui",
        screen_info: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        del screen_info
        self.mode = mode
        self.system_prompt = (
            self._custom_system_prompt
            if self._custom_system_prompt is not None
            else (VIDEO_SYSTEM_PROMPT if mode == "video" else GUI_SYSTEM_PROMPT)
        )
        self.reasoning_effort = validate_effort_for_model_family(
            reasoning_effort, self.model_family
        )

        self.gate.reset()
        self.silence.reset()
        self.compactor.metrics.reset()
        self.completed_goals.clear()
        if goal:
            self.silence.push_goal(goal)
        self.dialogue_history = [f"{format_timestamp(0.0)} User: {goal}"] if goal else []
        self.action_ledger.clear()
        self._progress_note = ""
        self._next_img_id = 1
        self._next_action_seq = 1
        self._next_ack_id = 1
        self._action_feedback = ActionFeedbackState()
        self._stale_keyframes = 0
        self._keyframes_since_compact = 0
        self.compaction_count = 0
        self._pending_compacted = False
        self._pending_compaction_ms = 0.0
        self._last_image = None
        self._last_timestamp_s = 0.0
        self._active_zoom_bbox = None
        self._just_said = False
        self._awaiting_user_reply_after_say = False

        self._prompt_history = self._build_initial_prompt()
        self._multimodal_data = []
        self._openai_messages = [{"role": "system", "content": self._prompt_history}]
        self._estimated_tokens = self._estimate_text_tokens(self._prompt_history)

        self._maybe_launch_server()
        self._wait_until_healthy()
        self._media_marker = self._discover_media_marker()
        self._sleep_token_id = self._discover_sleep_token_id()

        return {
            "provider": self.provider,
            "api_mode": self.api_mode,
            "base_url": self.base_url,
            "grid_hw": list(self.grid_hw),
            "recommended_size": list(self.target_size) if self.target_size is not None else [self.grid_hw[1] * 32, self.grid_hw[0] * 32],
            "ctx_size": self.ctx_size,
            "media_marker": self._media_marker,
        }

    def _discover_media_marker(self) -> str:
        """Query llama-server ``GET /props`` for its active ``mtmd`` ``media_marker`` (fallback: ``<__media__>``)."""
        if self.provider != "llama_cpp":
            return "<__media__>"
        try:
            status_code, body = _http_request_json("GET", f"{self.base_url}/props", None, timeout_s=5.0)
            if status_code == 200 and isinstance(body, dict):
                marker = body.get("media_marker")
                if isinstance(marker, str) and marker.strip():
                    return marker
        except Exception:
            pass
        return "<__media__>"

    def _discover_sleep_token_id(self) -> Optional[int]:
        """Resolve exact `<|sleep|>` token ID via llama-server `POST /tokenize` for turn-0 logit masking."""
        if self.provider != "llama_cpp":
            return None
        try:
            status_code, body = _http_request_json(
                "POST",
                f"{self.base_url}/tokenize",
                {"content": SLEEP_TOKEN, "add_special": False, "parse_special": True},
                timeout_s=5.0,
            )
            if status_code == 200 and isinstance(body, dict):
                tokens = body.get("tokens")
                if isinstance(tokens, list) and len(tokens) == 1:
                    return int(tokens[0])
        except Exception:
            pass
        return None

    def _infer_llama_completion(
        self,
        prompt: str,
        *,
        b64_jpeg: Optional[str],
        img_id: Optional[int],
    ) -> Tuple[str, str, int, float]:
        del b64_jpeg, img_id
        prompt_field: Any = (
            {
                "prompt_string": prompt,
                "multimodal_data": list(self._multimodal_data),
            }
            if self._multimodal_data
            else prompt
        )
        payload: Dict[str, Any] = {
            "prompt": prompt_field,
            "id_slot": 0,
            "cache_prompt": True,
            "n_predict": self.max_tokens,
            "temperature": self.temperature,
            "stop": list(SKYDUPLEX_STOP_SEQUENCES),
        }
        if (
            self.silence.forbids_initial_sleep
            and not self._awaiting_user_reply_after_say
            and self._sleep_token_id is not None
        ):
            payload["logit_bias"] = [[int(self._sleep_token_id), False]]

        t0 = time.perf_counter()
        status_code, body = _http_request_json(
            "POST",
            f"{self.base_url}/completion",
            payload,
            timeout_s=self.request_timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if status_code != 200:
            raise RuntimeError(f"llama-server /completion failed ({status_code}): {body}")

        content = str(body.get("content", ""))
        stopping_word = str(body.get("stopping_word", "") or "")
        tokens_eval = int(body.get("tokens_evaluated", 0) or 0)
        tokens_pred = int(body.get("tokens_predicted", 0) or 0)
        kv_len = tokens_eval + tokens_pred if (tokens_eval or tokens_pred) else self._estimated_tokens
        timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
        decode_ms = float(timings.get("predicted_ms", elapsed_ms))
        return content, stopping_word, kv_len, decode_ms

    def _infer_openai_chat(
        self,
        timestamp_s: float,
        *,
        b64_jpeg: Optional[str],
        append_user_turn: bool = True,
    ) -> Tuple[str, str, int, float]:
        if append_user_turn:
            ts_str = format_timestamp(timestamp_s)
            if b64_jpeg is not None:
                self._openai_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": ts_str},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"},
                            },
                        ],
                    }
                )
            else:
                self._openai_messages.append({"role": "user", "content": ts_str})

        payload: Dict[str, Any] = {
            "model": self.ollama_model if self.provider == "ollama" else "skyduplex",
            "messages": self._openai_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stop": list(SKYDUPLEX_STOP_SEQUENCES),
            "cache_prompt": True,
            "id_slot": 0,
        }
        if (
            self.silence.forbids_initial_sleep
            and not self._awaiting_user_reply_after_say
            and self._sleep_token_id is not None
        ):
            payload["logit_bias"] = {str(self._sleep_token_id): -100}
        t0 = time.perf_counter()
        status_code, body = _http_request_json(
            "POST",
            f"{self.base_url}/v1/chat/completions",
            payload,
            timeout_s=self.request_timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if status_code != 200:
            raise RuntimeError(f"/v1/chat/completions failed ({status_code}): {body}")

        choices = body.get("choices") or [{}]
        first = choices[0] if isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = str(msg.get("content", ""))
        stopping_word = str(first.get("stopping_word") or body.get("stopping_word") or "")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        kv_len = int(usage.get("total_tokens", 0) or self._estimated_tokens)
        return content, stopping_word, kv_len, elapsed_ms

    def _infer_ollama_generate(
        self,
        prompt: str,
        *,
        b64_jpeg: Optional[str],
    ) -> Tuple[str, str, int, float]:
        payload: Dict[str, Any] = {
            "model": self.ollama_model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.ctx_size,
                "num_predict": self.max_tokens,
                "temperature": self.temperature,
                "stop": list(SKYDUPLEX_STOP_SEQUENCES),
            },
        }
        if b64_jpeg is not None:
            payload["images"] = [b64_jpeg]

        t0 = time.perf_counter()
        status_code, body = _http_request_json(
            "POST",
            f"{self.base_url}/api/generate",
            payload,
            timeout_s=self.request_timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if status_code != 200:
            raise RuntimeError(f"Ollama /api/generate failed ({status_code}): {body}")

        content = str(body.get("response", ""))
        stopping_word = str(body.get("stopping_word", "") or "")
        # Ollama strips matched stop sequences without returning stopping_word; restore closing tag if open
        if not stopping_word and body.get("done_reason") == "stop":
            if ACT_START in content and ACT_END not in content:
                stopping_word = ACT_END
            elif SAY_START in content and SAY_END not in content:
                stopping_word = SAY_END
            elif NOTE_START in content and NOTE_END not in content:
                stopping_word = NOTE_END
            elif not content.strip():
                stopping_word = WAIT_TOKEN

        p_eval = int(body.get("prompt_eval_count", 0) or 0)
        e_cnt = int(body.get("eval_count", 0) or 0)
        kv_len = (p_eval + e_cnt) if (p_eval or e_cnt) else self._estimated_tokens
        eval_ns = body.get("eval_duration")
        decode_ms = (float(eval_ns) / 1e6) if eval_ns else elapsed_ms
        return content, stopping_word, kv_len, decode_ms

    def step_frame(
        self,
        image: Image.Image,
        timestamp_s: float,
        *,
        force_keyframe: bool = False,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        just_said_continue = self._just_said and not force_keyframe and self._last_image is not None
        self._just_said = False

        if just_said_continue:
            # Zero-delay continuation directly after `<|/say|>`: decode follow-up (`<|sleep|>` or
            # `<think><|act|>`) without appending a spurious `<t.t seconds>` / visual tick!
            assert self._last_image is not None
            resized = self._last_image
            self._last_timestamp_s = float(timestamp_s)
            dense_vis = 0
            compacted = self._pending_compacted
            compaction_ms = self._pending_compaction_ms
            self._pending_compacted = False
            self._pending_compaction_ms = 0.0
            b64_jpeg = None
            img_id = None
            vis_tokens_fed = 0
        else:
            resized = resize_to_grid(image, target_size=self.target_size)
            self.grid_hw = (resized.height // 32, resized.width // 32)
            self._last_image = resized
            self._last_timestamp_s = float(timestamp_s)

            dense_vis = self.grid_hw[0] * self.grid_hw[1]
            compacted = self._pending_compacted
            compaction_ms = self._pending_compaction_ms
            self._pending_compacted = False
            self._pending_compaction_ms = 0.0
            b64_jpeg = None
            img_id = None
            vis_tokens_fed = 0

            gate_res = self.gate.update(resized, force_keyframe=force_keyframe)

            # Canonical SyncCompactor trigger BEFORE ingesting an incoming keyframe or at hard watermark (95%).
            should_pre, pre_reason = self.compactor.should_compact(
                seq_len=self._estimated_tokens,
                is_safe_point=True,
                incoming_keyframe=gate_res.is_keyframe,
                stale_keyframes=self._stale_keyframes,
                is_qwen4=(self.model_family == "qwen4"),
            )
            should_compact_now = should_pre and (
                gate_res.is_keyframe or pre_reason == "hard_watermark"
            )

            if should_compact_now:
                t_comp = time.perf_counter()
                b64_jpeg, img_id = self._perform_compaction(resized, timestamp_s)
                compaction_ms += (time.perf_counter() - t_comp) * 1000.0
                compacted = True
                vis_tokens_fed = dense_vis
                self.silence.on_real_event()
            else:
                ts_str = format_timestamp(timestamp_s)
                if gate_res.is_clean:
                    # Pure text heartbeat: ZERO new media markers -> 100% KV prefix reuse!
                    self._prompt_history += f"{ts_str}"
                    self._estimated_tokens += self._estimate_text_tokens(ts_str) + 1
                    vis_tokens_fed = 0
                else:
                    b64_jpeg = encode_frame_jpeg_b64(
                        resized,
                        target_size=resized.size,
                        quality=self.jpeg_quality,
                    )
                    if self.provider == "llama_cpp" and self.api_mode == "completion":
                        img_id = self._next_img_id
                        self._next_img_id += 1
                        self._multimodal_data.append(b64_jpeg)
                        self._prompt_history += f"{ts_str}{self._media_marker}"
                    else:
                        self._prompt_history += f"{ts_str}"
                    vis_tokens_fed = dense_vis
                    self._estimated_tokens += self._estimate_text_tokens(ts_str) + dense_vis
                    self.silence.on_real_event()
                    if gate_res.is_keyframe:
                        if self._keyframes_since_compact >= 1:
                            self._stale_keyframes += 1
                        self._keyframes_since_compact += 1

        self._flush_feedback(timestamp_s)
        # Invoke local GGUF / Ollama server
        if self.provider == "ollama":
            content, stopping_word, kv_len, decode_ms = self._infer_ollama_generate(
                self._prompt_history,
                b64_jpeg=b64_jpeg,
            )
        elif self.api_mode == "openai":
            content, stopping_word, kv_len, decode_ms = self._infer_openai_chat(
                timestamp_s,
                b64_jpeg=b64_jpeg,
                append_user_turn=not just_said_continue,
            )
        else:
            content, stopping_word, kv_len, decode_ms = self._infer_llama_completion(
                self._prompt_history,
                b64_jpeg=b64_jpeg,
                img_id=img_id,
            )

        raw_text = content + stopping_word if (stopping_word and not content.endswith(stopping_word)) else content
        mode, stop_reason, think, text, action, action_text, note_text = _parse_model_turn(
            content,
            stopping_word=stopping_word,
            width=resized.width,
            height=resized.height,
            coord_config=self.coord_config,
        )
        action, self._active_zoom_bbox = _resolve_zoom_action_step(action, self._active_zoom_bbox)

        # Canonical DualSilenceController (autonomous sleep moves active goal_stack -> completed_goals)
        if mode == "wait":
            trans = self.silence.on_wait_emitted()
            mode = trans.effective_mode
            next_wait_sec = float(trans.next_heartbeat_delay_sec or 0.0)
        elif mode == "sleep":
            eff_awaiting = bool(self._awaiting_user_reply_after_say)
            self._awaiting_user_reply_after_say = False
            trans = self.silence.on_sleep_emitted(awaiting_user_reply=eff_awaiting)
            if trans.completed_goals:
                self.completed_goals.extend(trans.completed_goals)
            mode = trans.effective_mode
            next_wait_sec = (
                0.0
                if trans.next_heartbeat_delay_sec is None
                else float(trans.next_heartbeat_delay_sec)
            )
        else:
            if action is not None and action.action_type in (
                ActionType.TERMINATE.value,
                ActionType.REFUSE.value,
            ):
                self.silence.on_model_action_or_say()
                self.clear_goals()
                next_wait_sec = 0.0
            elif mode in ("act", "say") or action is not None:
                self.silence.on_model_action_or_say()
                next_wait_sec = self.silence.next_wait_delay_sec
            else:
                self.silence.on_real_event()
                next_wait_sec = self.silence.next_wait_delay_sec

        self._just_said = (stop_reason == "closed_block" and mode == "say")
        if self._just_said:
            self._awaiting_user_reply_after_say = say_expects_user_reply(text)
        elif stop_reason != "sleep":
            self._awaiting_user_reply_after_say = False

        if note_text:
            self._progress_note = note_text
        self._record_assistant_say(raw_text, timestamp_s)

        # Keep prompt history continuous for KV prefix reuse
        if raw_text:
            self._prompt_history += raw_text
            if self.api_mode == "openai":
                self._openai_messages.append({"role": "assistant", "content": raw_text})
        self._estimated_tokens = max(
            int(kv_len),
            self._estimated_tokens + self._estimate_text_tokens(raw_text),
        )

        # Post-turn safe-point compaction on <|wait|> / <|sleep|> (matching StatefulSessionRunner).
        if not compacted and stop_reason in ("wait", "sleep") and self._last_image is not None:
            should_post, _ = self.compactor.should_compact(
                seq_len=self._estimated_tokens,
                is_safe_point=True,
                incoming_keyframe=False,
                stale_keyframes=self._stale_keyframes,
                is_qwen4=(self.model_family == "qwen4"),
            )
            if should_post:
                t_post = time.perf_counter()
                self._perform_compaction(self._last_image, timestamp_s)
                compaction_ms += (time.perf_counter() - t_post) * 1000.0
                compacted = True

        if on_token is not None and raw_text:
            on_token(raw_text, mode)
        if mode == "act" and action is None:
            self._reject_invalid_action(raw_text, action_text or "", timestamp_s)

        if mode in ("act", "sleep") or action is not None:
            self._action_feedback.invalidate()
        action_seq: Optional[int] = None
        if action is not None:
            action_seq = self._next_action_seq
            self._next_action_seq += 1

        return BackendTurn(
            timestamp_s=float(timestamp_s),
            mode=mode,
            stop_reason=stop_reason,
            think=think,
            text=text,
            raw_text=raw_text,
            action=action,
            action_text=action_text,
            action_seq=action_seq,
            needs_fresh_frame=(action is not None and action.action_type not in _NON_GUARD_ACTIONS),
            compacted=compacted,
            vis_tokens_fed=vis_tokens_fed,
            vis_tokens_dense=dense_vis,
            kv_len=int(self._estimated_tokens),
            decode_ms=float(decode_ms),
            next_wait_sec=float(next_wait_sec),
            compaction_ms=float(compaction_ms),
        )

    def step_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        crop_image: Image.Image,
        timestamp_s: float,
        *,
        ack_id: Optional[int] = None,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        """Feed an isolated Option A high-res zoom crop without mutating ``GridPixelGate``."""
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
        self._active_zoom_bbox = norm_bbox
        self._last_timestamp_s = float(timestamp_s)

        zoom_size = (
            crop_image.size
            if (crop_image.size[0] % 128 == 0 and crop_image.size[1] % 32 == 0)
            else smart_resize_128x32(crop_image.width, crop_image.height, preset="default")
        )
        b64_jpeg = encode_frame_jpeg_b64(
            crop_image,
            target_size=zoom_size,
            quality=max(self.jpeg_quality, 90),
        )
        # Never reuse an id: acks for actions that got no action_seq also advance the counter.
        k = max(int(ack_id or 0), self._next_ack_id)
        self._next_ack_id = k + 1
        header = (
            f"{format_timestamp(timestamp_s)}"
            f"[ack #{k}: zoom_ready bbox=({i_bbox[0]},{i_bbox[1]},{i_bbox[2]},{i_bbox[3]})]"
        )
        zoom_vis_tokens = (zoom_size[1] // 32) * (zoom_size[0] // 32)
        incoming_zoom_tokens = self._estimate_text_tokens(header) + zoom_vis_tokens

        # Check hard-watermark compaction BEFORE appending the zoom observation so compaction
        # never erases the active zoom crop from `_prompt_history` / `_multimodal_data`!
        compacted = self._pending_compacted
        compaction_ms = self._pending_compaction_ms
        self._pending_compacted = False
        self._pending_compaction_ms = 0.0
        should_hard, hard_reason = self.compactor.should_compact(
            seq_len=self._estimated_tokens + incoming_zoom_tokens,
            is_safe_point=True,
            incoming_keyframe=False,
            stale_keyframes=self._stale_keyframes,
            is_qwen4=(self.model_family == "qwen4"),
        )
        if should_hard and hard_reason == "hard_watermark" and self._last_image is not None:
            t_comp = time.perf_counter()
            self._perform_compaction(self._last_image, timestamp_s)
            compaction_ms += (time.perf_counter() - t_comp) * 1000.0
            compacted = True

        self._active_zoom_bbox = norm_bbox
        img_id: Optional[int] = None
        if self.provider == "llama_cpp" and self.api_mode == "completion":
            img_id = self._next_img_id
            self._next_img_id += 1
            self._multimodal_data.append(b64_jpeg)
            self._prompt_history += f"{header}{self._media_marker}"
        else:
            self._prompt_history += header

        self._just_said = False
        self._estimated_tokens += incoming_zoom_tokens
        self.silence.on_real_event()
        self._flush_feedback(timestamp_s)

        if self.provider == "ollama":
            content, stopping_word, kv_len, decode_ms = self._infer_ollama_generate(
                self._prompt_history,
                b64_jpeg=b64_jpeg,
            )
        elif self.api_mode == "openai":
            self._openai_messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": header},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"}},
                    ],
                }
            )
            payload: Dict[str, Any] = {
                "model": self.ollama_model if self.provider == "ollama" else "skyduplex",
                "messages": self._openai_messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "stop": list(SKYDUPLEX_STOP_SEQUENCES),
                "cache_prompt": True,
                "id_slot": 0,
            }
            t0 = time.perf_counter()
            status_code, body = _http_request_json(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                payload,
                timeout_s=self.request_timeout_s,
            )
            decode_ms = (time.perf_counter() - t0) * 1000.0
            if status_code != 200:
                raise RuntimeError(f"/v1/chat/completions zoom failed ({status_code}): {body}")
            choices = body.get("choices") or [{}]
            first = choices[0] if isinstance(choices[0], dict) else {}
            msg = first.get("message") if isinstance(first.get("message"), dict) else {}
            content = str(msg.get("content", ""))
            stopping_word = str(first.get("stopping_word") or body.get("stopping_word") or "")
            usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            kv_len = int(usage.get("total_tokens", 0) or self._estimated_tokens)
        else:
            content, stopping_word, kv_len, decode_ms = self._infer_llama_completion(
                self._prompt_history,
                b64_jpeg=b64_jpeg,
                img_id=img_id,
            )

        raw_text = content + stopping_word if (stopping_word and not content.endswith(stopping_word)) else content
        eff_w = self._last_image.width if self._last_image is not None else self.grid_hw[1] * 32
        eff_h = self._last_image.height if self._last_image is not None else self.grid_hw[0] * 32
        mode, stop_reason, think, text, action, action_text, note_text = _parse_model_turn(
            content,
            stopping_word=stopping_word,
            width=eff_w,
            height=eff_h,
            coord_config=self.coord_config,
        )
        action, self._active_zoom_bbox = _resolve_zoom_action_step(action, self._active_zoom_bbox)
        if mode == "wait":
            trans = self.silence.on_wait_emitted()
            mode = trans.effective_mode
            z_next_wait_sec = float(trans.next_heartbeat_delay_sec or 0.0)
        elif mode == "sleep":
            eff_awaiting = bool(self._awaiting_user_reply_after_say)
            self._awaiting_user_reply_after_say = False
            trans = self.silence.on_sleep_emitted(awaiting_user_reply=eff_awaiting)
            if trans.completed_goals:
                self.completed_goals.extend(trans.completed_goals)
            mode = trans.effective_mode
            z_next_wait_sec = (
                0.0
                if trans.next_heartbeat_delay_sec is None
                else float(trans.next_heartbeat_delay_sec)
            )
        else:
            if action is not None and action.action_type in (
                ActionType.TERMINATE.value,
                ActionType.REFUSE.value,
            ):
                self.silence.on_model_action_or_say()
                self.clear_goals()
                z_next_wait_sec = 0.0
            elif mode in ("act", "say") or action is not None:
                self.silence.on_model_action_or_say()
                z_next_wait_sec = self.silence.next_wait_delay_sec
            else:
                self.silence.on_real_event()
                z_next_wait_sec = float(BACKOFF_SCHEDULE_SEC[0])
        self._just_said = (stop_reason == "closed_block" and mode == "say")
        if self._just_said:
            self._awaiting_user_reply_after_say = say_expects_user_reply(text)
        elif stop_reason != "sleep":
            self._awaiting_user_reply_after_say = False
        if note_text:
            self._progress_note = note_text
        self._record_assistant_say(raw_text, timestamp_s)
        if raw_text:
            self._prompt_history += raw_text
            if self.api_mode == "openai":
                self._openai_messages.append({"role": "assistant", "content": raw_text})
        self._estimated_tokens = max(
            int(kv_len),
            self._estimated_tokens + self._estimate_text_tokens(raw_text),
        )
        if not compacted and stop_reason in ("wait", "sleep") and self._last_image is not None:
            should_post, _ = self.compactor.should_compact(
                seq_len=self._estimated_tokens,
                is_safe_point=True,
                incoming_keyframe=False,
                stale_keyframes=self._stale_keyframes,
                is_qwen4=(self.model_family == "qwen4"),
            )
            if should_post:
                t_post = time.perf_counter()
                self._perform_compaction(self._last_image, timestamp_s)
                compaction_ms += (time.perf_counter() - t_post) * 1000.0
                compacted = True
        if on_token is not None and raw_text:
            on_token(raw_text, mode)
        if mode == "act" and action is None:
            self._reject_invalid_action(raw_text, action_text or "", timestamp_s)

        if mode in ("act", "sleep") or action is not None:
            self._action_feedback.invalidate()
        action_seq: Optional[int] = None
        if action is not None:
            action_seq = self._next_action_seq
            self._next_action_seq += 1

        return BackendTurn(
            timestamp_s=float(timestamp_s),
            mode=mode,
            stop_reason=stop_reason,
            think=think,
            text=text,
            raw_text=raw_text,
            action=action,
            action_text=action_text,
            action_seq=action_seq,
            needs_fresh_frame=(action is not None and action.action_type not in _NON_GUARD_ACTIONS),
            compacted=compacted,
            vis_tokens_fed=zoom_vis_tokens,
            vis_tokens_dense=zoom_vis_tokens,
            kv_len=int(self._estimated_tokens),
            decode_ms=float(decode_ms),
            next_wait_sec=float(z_next_wait_sec),
            compaction_ms=float(compaction_ms),
        )

    def _append_ack(self, ack_id: int, status: AckStatus, action_text: str, timestamp_s: float) -> None:
        """Record the ack in the ledger and append its line to the prompt history."""
        self.action_ledger.append(
            ActionLedgerEntry(
                ack_id=ack_id,
                timestamp_sec=float(timestamp_s),
                action_text=action_text,
                status=status,
            )
        )
        if len(self.action_ledger) > self.max_ledger_entries:
            self.action_ledger = self.action_ledger[-self.max_ledger_entries :]

        ack_line = f"{format_timestamp(timestamp_s)}{format_ack_text(ack_id, status)}\n"
        self._prompt_history += ack_line
        self._estimated_tokens += self._estimate_text_tokens(ack_line)
        if self.api_mode == "openai":
            self._openai_messages.append({"role": "user", "content": ack_line.strip()})
        self.silence.on_real_event()

    def _reject_invalid_action(self, raw_text: str, action_text: str, timestamp_s: float) -> None:
        """Tell the model its cut-off or unparseable action was not executed (closing the block first)."""
        if ACT_END not in raw_text:
            self._prompt_history += ACT_END
            if self.api_mode == "openai":
                self._openai_messages[-1]["content"] += ACT_END
        ack_id = self._next_ack_id
        self._next_ack_id += 1
        self._append_ack(ack_id, AckStatus.REJECTED_INVALID_ACTION, ledger_excerpt(action_text), timestamp_s)

    def verify_action(
        self,
        action: ActionStep,
        action_seq: int,
        pre_image: Optional[Image.Image],
        fresh_image: Image.Image,
        timestamp_s: float,
        *,
        user_input_pending: bool = False,
    ) -> BackendGuardResult:
        ack_id = self._next_ack_id
        self._next_ack_id += 1

        ref_img = pre_image if pre_image is not None else self._last_image
        max_drift = 0.0
        if user_input_pending:
            status = AckStatus.REJECTED_USER_INPUT_PENDING
        elif action.action_type in _ZOOM_CLICK_MAP:
            status = AckStatus.REJECTED_NO_ACTIVE_ZOOM
        elif ref_img is not None and (action.has_point or action.bbox is not None):
            changed, max_drift = self.gate.check_target_changed(
                ref_img,
                fresh_image,
                action,
                tau=self.tau_target_changed,
            )
            status = AckStatus.REJECTED_TARGET_CHANGED if changed else AckStatus.DISPATCHED
        else:
            status = AckStatus.DISPATCHED

        action_text = action.render_action_text(self.coord_config, wrap_tags=False)
        self._append_ack(ack_id, status, action_text, timestamp_s)
        self._action_feedback.on_guard(action_seq, timestamp_s, status == AckStatus.DISPATCHED)

        if status == AckStatus.REJECTED_TARGET_CHANGED:
            # Update gate reference to fresh screen so next turn sees post-shift state cleanly
            self._last_image = resize_to_grid(fresh_image, target_size=self.target_size)

        return BackendGuardResult(
            ack_id=ack_id,
            status=status.value,
            dispatched=(status == AckStatus.DISPATCHED),
            max_target_cos_dist=float(max_drift),
        )

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        cleaned = str(text).strip()
        if not cleaned:
            return
        self._action_feedback.invalidate()
        self._just_said = False
        self._awaiting_user_reply_after_say = False
        self._last_timestamp_s = float(timestamp_s)
        had_prior_goal = len(self.goal_stack) > 0
        if had_prior_goal and self._last_image is not None:
            # Compact PRIOR state before pushing/appending the incoming live user utterance
            # so the new utterance ALWAYS lands as the active trailing tick right after Section 5!
            should_comp, _ = self.compactor.should_compact(
                seq_len=self._estimated_tokens,
                is_safe_point=True,
                incoming_keyframe=False,
                stale_keyframes=self._stale_keyframes,
                is_qwen4=(self.model_family == "qwen4"),
                goal_switched=True,
            )
            if should_comp:
                t_comp = time.perf_counter()
                self._perform_compaction(self._last_image, timestamp_s)
                self._pending_compacted = True
                self._pending_compaction_ms += (time.perf_counter() - t_comp) * 1000.0
        self.silence.push_goal(cleaned)
        ts_str = format_timestamp(timestamp_s)
        self.dialogue_history.append(f"{ts_str} User: {cleaned}")
        line = f"{ts_str}{cleaned}\n"
        self._prompt_history += line
        self._estimated_tokens += self._estimate_text_tokens(line)
        if self.api_mode == "openai":
            self._openai_messages.append({"role": "user", "content": line.strip()})

    def report_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
    ) -> None:
        self._action_feedback.record(action_seq, timestamp_s, dispatched, error=error)

    def report_feedback(self, action_seq: int, timestamp_s: float, feedback: Dict[str, Any]) -> bool:
        return self._action_feedback.record(action_seq, timestamp_s, True, feedback=feedback)

    def _flush_feedback(self, timestamp_s: float) -> None:
        """Ingest receipts after any compaction so they reach the next decode exactly once."""
        for note in self._action_feedback.pending:
            line = f"{format_timestamp(timestamp_s)}{note}\n"
            self._prompt_history += line
            self._estimated_tokens += self._estimate_text_tokens(line)
            if self.api_mode == "openai":
                # Match the ACK envelope. Receipts stay out of dialogue_history and goal_stack.
                self._openai_messages.append({"role": "user", "content": line.strip()})
            self.silence.on_real_event()
        self._action_feedback.pending.clear()

    def compact(self) -> None:
        """Immediately rebuild the deterministic 5-section prefix around the latest screen."""
        self._perform_compaction(self._last_image, self._last_timestamp_s)

    def close(self) -> None:
        self._action_feedback.invalidate()
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3.0)
                    except Exception:
                        pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass


class OllamaBackend(LocalGGUFBackend):
    """Thin Ollama wrapper targeting ``/api/generate`` (``raw=True``, ``images=[b64]``).

    For persistent ``slot_id=0`` + ``cache_prompt=True`` KV reuse on Apple Silicon,
    ``LocalGGUFBackend(provider="llama_cpp")`` with ``llama-server`` remains recommended.
    """

    def __init__(
        self,
        *,
        model: str = "skyduplex",
        ollama_url: str = "http://127.0.0.1:11434",
        **kwargs: Any,
    ) -> None:
        kwargs.pop("provider", None)
        kwargs.pop("llama_url", None)
        kwargs.pop("ollama_model", None)
        super().__init__(
            llama_url=ollama_url,
            provider="ollama",
            ollama_model=model,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Optional Local PyTorch / MPS Backend (strictly lazy torch/transformers import)
# ---------------------------------------------------------------------------


class LocalPyTorchBackend(MacAgentBackend):
    """Optional local PyTorch/MPS/CUDA backend with strictly lazy ``SkyDuplex`` import.

    ``torch`` and ``transformers`` are NEVER imported unless :meth:`connect` is called.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        base_model: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        temperature: float = 0.0,
        target_size: Optional[Tuple[int, int]] = None,
        ctx_size: int = 16384,
        pixel_pregate_max_diff: int = 2,
        agent: Optional[Any] = None,
    ) -> None:
        self.model_path = model_path
        self.base_model = base_model
        self.device = device
        self.dtype = dtype
        self.temperature = float(temperature)
        self.target_size: Optional[Tuple[int, int]] = (
            validate_target_size(target_size) if target_size is not None else None
        )
        self.grid_hw: Optional[Tuple[int, int]] = (
            (self.target_size[1] // 32, self.target_size[0] // 32)
            if self.target_size is not None
            else None
        )
        self.ctx_size = int(ctx_size)
        self.pixel_pregate_max_diff = max(0, int(pixel_pregate_max_diff))
        self._agent: Optional[Any] = agent
        self._session: Optional[Any] = None
        self._next_action_seq: int = 1
        self._last_guard_dispatched: Dict[int, bool] = {}
        self.external_event_pending: Optional[Callable[[], bool]] = None

    def connect(
        self,
        goal: Optional[str],
        mode: str = "gui",
        screen_info: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        del screen_info
        # Strictly lazy import so skydive.mac never imports torch/transformers unless selected
        if self._agent is None:
            if not self.model_path:
                raise ValueError("model_path is required for LocalPyTorchBackend when no agent is provided.")
            from skydive.session import SkyDuplex

            self._agent = SkyDuplex.from_pretrained(
                self.model_path,
                base_model=self.base_model,
                device=self.device,
                dtype=self.dtype,
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            )

        self._session = self._agent.session(
            goal=goal,
            mode=mode,
            reasoning_effort=reasoning_effort,
            grid_hw=self.grid_hw,
            temperature=self.temperature,
            context_window=self.ctx_size,
            pixel_pregate_max_diff=self.pixel_pregate_max_diff,
        )
        self._session.__enter__()
        self._next_action_seq = 1
        self._last_guard_dispatched.clear()
        return {
            "engine": "local_pytorch",
            "grid_hw": list(self.grid_hw) if self.grid_hw is not None else None,
            "recommended_size": list(self.target_size) if self.target_size is not None else None,
            "ctx_size": self.ctx_size,
        }

    def step_frame(
        self,
        image: Image.Image,
        timestamp_s: float,
        *,
        force_keyframe: bool = False,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        if self._session is None:
            raise RuntimeError("LocalPyTorchBackend is not connected; call connect() first.")

        prev_fed = int(self._session.cum_vis_fed)
        prev_dense = int(self._session.cum_vis_dense)

        tok_cb = None
        if on_token is not None:

            def _wrapped_cb(_tok_id: int, piece: str, _elapsed: float) -> None:
                on_token(piece, "text")

            tok_cb = _wrapped_cb

        res = self._session.step(
            image,
            timestamp_sec=float(timestamp_s),
            force_keyframe=force_keyframe,
            external_event_pending=self.external_event_pending,
            on_token=tok_cb,
        )

        action_seq: Optional[int] = None
        if res.action is not None:
            action_seq = self._next_action_seq
            self._next_action_seq += 1

        return BackendTurn(
            timestamp_s=float(res.timestamp_sec),
            mode=str(res.mode),
            stop_reason=str(res.stop_reason),
            think=str(res.think),
            text=str(res.text),
            raw_text=str(res.raw_text),
            action=res.action,
            action_text=res.action_text,
            action_seq=action_seq,
            needs_fresh_frame=(res.action is not None and res.action.action_type not in _NON_GUARD_ACTIONS),
            compacted=bool(res.compacted),
            vis_tokens_fed=int(self._session.cum_vis_fed) - prev_fed,
            vis_tokens_dense=int(self._session.cum_vis_dense) - prev_dense,
            kv_len=int(res.kv_len),
            decode_ms=float(res.decode_ms),
            next_wait_sec=float(res.next_wait_sec),
            compaction_ms=float(res.compaction_ms),
        )

    def step_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        crop_image: Image.Image,
        timestamp_s: float,
        *,
        ack_id: Optional[int] = None,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        if self._session is None:
            raise RuntimeError("LocalPyTorchBackend is not connected; call connect() first.")
        prev_fed = int(self._session.cum_vis_fed)
        tok_cb = None
        if on_token is not None:

            def _wrapped_cb(_tok_id: int, piece: str, _elapsed: float) -> None:
                on_token(piece, "text")

            tok_cb = _wrapped_cb

        zoom_size = (
            crop_image.size
            if (crop_image.size[0] % 128 == 0 and crop_image.size[1] % 32 == 0)
            else smart_resize_128x32(crop_image.width, crop_image.height, preset="default")
        )
        res = self._session.step_zoom(
            bbox,
            crop_image,
            timestamp_sec=float(timestamp_s),
            ack_id=ack_id,
            target_size=zoom_size,
            external_event_pending=self.external_event_pending,
            on_token=tok_cb,
        )
        action_seq: Optional[int] = None
        if res.action is not None:
            action_seq = self._next_action_seq
            self._next_action_seq += 1
        vis_fed = int(self._session.cum_vis_fed) - prev_fed
        return BackendTurn(
            timestamp_s=float(res.timestamp_sec),
            mode=str(res.mode),
            stop_reason=str(res.stop_reason),
            think=str(res.think),
            text=str(res.text),
            raw_text=str(res.raw_text),
            action=res.action,
            action_text=res.action_text,
            action_seq=action_seq,
            needs_fresh_frame=(res.action is not None and res.action.action_type not in _NON_GUARD_ACTIONS),
            compacted=bool(res.compacted),
            vis_tokens_fed=vis_fed,
            vis_tokens_dense=vis_fed,
            kv_len=int(res.kv_len),
            decode_ms=float(res.decode_ms),
            next_wait_sec=float(res.next_wait_sec),
            compaction_ms=float(res.compaction_ms),
        )

    def verify_action(
        self,
        action: ActionStep,
        action_seq: int,
        pre_image: Optional[Image.Image],
        fresh_image: Image.Image,
        timestamp_s: float,
        *,
        user_input_pending: bool = False,
        pixel_changed_override: Optional[bool] = None,
    ) -> BackendGuardResult:
        del pre_image
        if self._session is None:
            raise RuntimeError("LocalPyTorchBackend is not connected; call connect() first.")
        # Zoom and inline rejections can make the session's ACK number differ from action_seq.
        guard_options = {}
        if getattr(self._session, "supports_action_feedback", False) is True:
            guard_options["action_seq"] = int(action_seq)
        gdec = self._session.verify_and_ack(
            action,
            fresh_image,
            timestamp_sec=float(timestamp_s),
            user_input_pending=user_input_pending,
            pixel_changed_override=pixel_changed_override,
            **guard_options,
        )
        self._last_guard_dispatched.clear()
        self._last_guard_dispatched[int(action_seq)] = bool(gdec.dispatched)
        return BackendGuardResult(
            ack_id=int(gdec.ack_id),
            status=str(gdec.status.value if hasattr(gdec.status, "value") else gdec.status),
            dispatched=bool(gdec.dispatched),
            max_target_cos_dist=float(gdec.max_target_cos_dist),
        )

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        if self._session is None:
            raise RuntimeError("LocalPyTorchBackend is not connected; call connect() first.")
        self._session.push_user_input(text, timestamp_sec=float(timestamp_s))

    def report_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
    ) -> None:
        was_guard_dispatched = self._last_guard_dispatched.pop(int(action_seq), False)
        if self._session is None:
            return
        record = getattr(self._session, "record_action_result", None)
        clean_error = sanitize_action_error(error) if not dispatched else None
        if callable(record):
            record(int(action_seq), float(timestamp_s), dispatched=dispatched, error=clean_error)
        elif not dispatched and was_guard_dispatched:
            # Older sessions understand abort receipts only via their non-goal text path.
            note = format_action_feedback(action_seq, False, error=clean_error)
            if note:
                try:
                    self._session.push_user_input(note, timestamp_sec=float(timestamp_s), push_goal=False)
                except (AttributeError, TypeError):
                    pass

    def report_feedback(self, action_seq: int, timestamp_s: float, feedback: Dict[str, Any]) -> bool:
        record = getattr(self._session, "record_action_result", None)
        if not callable(record):
            return False
        clean = sanitize_action_feedback(feedback)
        if not clean:
            return False
        return bool(record(int(action_seq), float(timestamp_s), dispatched=True, feedback=clean))

    def compact(self) -> None:
        if self._session is None:
            return
        if hasattr(self._session, "compact") and callable(self._session.compact):
            self._session.compact()
            return
        runner = getattr(self._session, "runner", None)
        if runner is not None and hasattr(runner, "compact_now") and callable(runner.compact_now):
            runner.compact_now(reason="manual_compact")

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.__exit__(None, None, None)
            except Exception:
                pass
            self._session = None


__all__ = [
    "BACKOFF_SCHEDULE_SEC",
    "BackendGuardResult",
    "BackendTurn",
    "GUI_SYSTEM_PROMPT",
    "LocalGGUFBackend",
    "LocalPyTorchBackend",
    "MacAgentBackend",
    "OllamaBackend",
    "SKYDUPLEX_STOP_SEQUENCES",
    "VIDEO_SYSTEM_PROMPT",
    "WebSocketBackend",
    "encode_frame_jpeg_b64",
]
