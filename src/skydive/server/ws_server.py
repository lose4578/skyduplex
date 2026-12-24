"""Asyncio WebSocket streaming inference server for SkyDuplex.

Supports BOTH inference engines over the exact same JSON wire protocol (`skydive.server.protocol`):
1. `--engine transformers`: GPU-resident `StatefulSessionRunner` wrapped in `StreamSession`
   with serialized GPU execution (`asyncio.Lock` + `asyncio.to_thread`), live token streaming,
   and `+16.7ms` fresh-frame guard (`verify_and_ack`).
2. `--engine sglang`: Pure-Python/NumPy/Pillow `SGLangSessionEngine` communicating with a
   running SGLang `/generate` or `/v1/chat/completions` server (zero `torch` needed!).

Transport:
- Uses `websockets` natively when installed (`websockets>=13` `websockets.asyncio.server`
  or legacy `websockets.serve`).
- Falls back cleanly to a self-contained stdlib RFC 6455 asyncio WebSocket server (plus
  matching `stdlib_ws_connect` client helper) when `websockets` is not installed.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import hmac
from http import HTTPStatus
import json
import logging
import os
import signal
import ssl as ssl_mod
import struct
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
import urllib.parse
import uuid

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
from skydive.server.protocol import (
    PROTOCOL_VERSION,
    ActionResultMessage,
    ControlMessage,
    ErrorMessage,
    FrameMessage,
    FreshFrameMessage,
    GuardDecisionMessage,
    PingMessage,
    PongMessage,
    ProtocolError,
    SessionReadyMessage,
    SessionStartMessage,
    StatusMessage,
    TokenMessage,
    TurnMessage,
    UserInputMessage,
    ZoomCropMessage,
    decode_frame_b64,
    decode_message,
    encode_message,
)
from skydive.server.sglang_engine import (
    SGLangConfig,
    SGLangSessionEngine,
    build_sglang_launch_command,
)

logger = logging.getLogger(__name__)

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_OP_CONT = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


class WSConnectionClosed(Exception):
    """Raised when a WebSocket connection has closed."""

    def __init__(self, code: int = 1000, reason: str = "") -> None:
        super().__init__(f"WebSocket closed (code={code}, reason={reason!r})")
        self.code = code
        self.reason = reason


class WSHandshakeError(Exception):
    """Raised when a WebSocket HTTP upgrade handshake fails."""

    def __init__(self, status_code: int, reason: str = "", body: bytes = b"") -> None:
        super().__init__(f"WebSocket handshake failed: HTTP {status_code} {reason}")
        self.status_code = int(status_code)
        self.reason = reason
        self.body = body


# ---------------------------------------------------------------------------
# Pure-stdlib RFC 6455 asyncio WebSocket framing, server, and client fallback
# ---------------------------------------------------------------------------


def _xor_mask(data: bytes, mask: bytes) -> bytes:
    """Fast pure-stdlib XOR masking/unmasking for RFC 6455 WebSocket payloads."""
    n = len(data)
    if n == 0:
        return b""
    repeated = (mask * ((n // 4) + 1))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(repeated, "big")).to_bytes(n, "big")


def _compute_ws_accept(sec_ws_key: str) -> str:
    digest = hashlib.sha1((sec_ws_key.strip() + _WS_MAGIC_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _build_ws_frame(opcode: int, payload: bytes, *, mask: bool) -> bytes:
    fin_op = 0x80 | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00

    if length < 126:
        header = struct.pack("!BB", fin_op, mask_bit | length)
    elif length < 65536:
        header = struct.pack("!BBH", fin_op, mask_bit | 126, length)
    else:
        header = struct.pack("!BBQ", fin_op, mask_bit | 127, length)

    if mask:
        mask_key = os.urandom(4)
        return header + mask_key + _xor_mask(payload, mask_key)
    return header + payload


async def _read_http_block(
    reader: asyncio.StreamReader,
    *,
    max_bytes: int = 65536,
    timeout: float = 15.0,
) -> bytes:
    buf = bytearray()
    while not buf.endswith(b"\r\n\r\n"):
        line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not line:
            break
        buf.extend(line)
        if len(buf) > max_bytes:
            raise ValueError("HTTP header block exceeded limit")
    return bytes(buf)


def _format_http_response(
    status_code: int,
    reason: str,
    headers: Dict[str, str],
    body: bytes = b"",
) -> bytes:
    lines = [f"HTTP/1.1 {int(status_code)} {reason}"]
    has_cl = any(k.lower() == "content-length" for k in headers)
    for k, v in headers.items():
        lines.append(f"{k}: {v}")
    if not has_cl and status_code != 101:
        lines.append(f"Content-Length: {len(body)}")
    lines.append("")
    lines.append("")
    return "\r\n".join(lines).encode("latin-1") + body


class StdlibWSConnection:
    """RFC 6455 asyncio WebSocket connection compatible with `websockets` send/recv/close API."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        is_client: bool,
        path: str = "/",
        headers: Optional[Dict[str, str]] = None,
        max_message_size: int = 16 * 1024 * 1024,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._is_client = bool(is_client)
        self.path = path
        self.headers = dict(headers or {})
        self.max_message_size = int(max_message_size)
        self.closed = False
        self._close_sent = False
        self._send_lock = asyncio.Lock()

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        frame = _build_ws_frame(opcode, payload, mask=self._is_client)
        async with self._send_lock:
            if self._writer.is_closing():
                raise WSConnectionClosed(1006, "transport closing")
            self._writer.write(frame)
            await self._writer.drain()

    async def send(self, message: Union[str, bytes]) -> None:
        if self.closed:
            raise WSConnectionClosed(1000, "connection already closed")
        if isinstance(message, str):
            await self._send_frame(_OP_TEXT, message.encode("utf-8"))
        elif isinstance(message, (bytes, bytearray)):
            await self._send_frame(_OP_BINARY, bytes(message))
        else:
            raise TypeError(f"Expected str or bytes, got {type(message).__name__}")

    async def _read_single_frame(self) -> Tuple[bool, int, bytes]:
        try:
            hdr = await self._reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
            self.closed = True
            raise WSConnectionClosed(1006, "EOF") from exc

        b0, b1 = hdr[0], hdr[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F

        if length == 126:
            ext = await self._reader.readexactly(2)
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            ext = await self._reader.readexactly(8)
            length = struct.unpack("!Q", ext)[0]

        if length > self.max_message_size:
            await self.close(1009, "message too big")
            raise WSConnectionClosed(1009, "message too big")

        mask_key = await self._reader.readexactly(4) if masked else b""
        payload = await self._reader.readexactly(length) if length > 0 else b""
        if masked:
            payload = _xor_mask(payload, mask_key)
        return fin, opcode, payload

    async def recv(self) -> Union[str, bytes]:
        if self.closed:
            raise WSConnectionClosed(1000, "connection closed")

        frag_opcode: Optional[int] = None
        frag_chunks: List[bytes] = []
        frag_size = 0

        while True:
            fin, opcode, payload = await self._read_single_frame()

            # Control frames may appear between fragmented data frames.
            if opcode == _OP_PING:
                if not self.closed:
                    try:
                        await self._send_frame(_OP_PONG, payload)
                    except Exception:
                        pass
                continue
            if opcode == _OP_PONG:
                continue
            if opcode == _OP_CLOSE:
                code = 1000
                reason = ""
                if len(payload) >= 2:
                    code = struct.unpack("!H", payload[:2])[0]
                    reason = payload[2:].decode("utf-8", errors="replace")
                if not self._close_sent:
                    try:
                        await self._send_frame(_OP_CLOSE, struct.pack("!H", code))
                        self._close_sent = True
                    except Exception:
                        pass
                self.closed = True
                try:
                    self._writer.close()
                except Exception:
                    pass
                raise WSConnectionClosed(code, reason)

            if opcode in (_OP_TEXT, _OP_BINARY):
                if fin and frag_opcode is None:
                    return payload.decode("utf-8") if opcode == _OP_TEXT else payload
                frag_opcode = opcode
                frag_chunks = [payload]
                frag_size = len(payload)
            elif opcode == _OP_CONT:
                if frag_opcode is None:
                    await self.close(1002, "unexpected continuation frame")
                    raise WSConnectionClosed(1002, "unexpected continuation frame")
                frag_size += len(payload)
                if frag_size > self.max_message_size:
                    await self.close(1009, "message too big")
                    raise WSConnectionClosed(1009, "message too big")
                frag_chunks.append(payload)
                if fin:
                    joined = b"".join(frag_chunks)
                    op = frag_opcode
                    frag_opcode = None
                    frag_chunks = []
                    frag_size = 0
                    return joined.decode("utf-8") if op == _OP_TEXT else joined
            else:
                await self.close(1002, f"unsupported opcode {opcode}")
                raise WSConnectionClosed(1002, f"unsupported opcode {opcode}")

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if not self._close_sent and not self._writer.is_closing():
            self._close_sent = True
            payload = struct.pack("!H", int(code)) + reason.encode("utf-8")[:123]
            try:
                await self._send_frame(_OP_CLOSE, payload)
            except Exception:
                pass
        self.closed = True
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except Exception:
            pass

    def __aiter__(self) -> "StdlibWSConnection":
        return self

    async def __anext__(self) -> Union[str, bytes]:
        try:
            return await self.recv()
        except WSConnectionClosed:
            raise StopAsyncIteration


class StdlibWSServer:
    """Minimal RFC 6455 asyncio WebSocket server using only Python's standard library."""

    def __init__(
        self,
        handler: Callable[[StdlibWSConnection], Awaitable[None]],
        host: str,
        port: int,
        *,
        process_request: Optional[
            Callable[[str, Dict[str, str]], Optional[Tuple[int, str, Dict[str, str], bytes]]]
        ] = None,
        max_message_size: int = 16 * 1024 * 1024,
    ) -> None:
        self._handler = handler
        self._host = host
        self._port = int(port)
        self._process_request = process_request
        self._max_message_size = int(max_message_size)
        self._server: Optional[asyncio.AbstractServer] = None
        self._connections: set[StdlibWSConnection] = set()

    @property
    def bound_port(self) -> int:
        if self._server is None or not self._server.sockets:
            return self._port
        return int(self._server.sockets[0].getsockname()[1])

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._on_tcp_connect, self._host, self._port)

    async def _on_tcp_connect(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        ws: Optional[StdlibWSConnection] = None
        try:
            raw = await _read_http_block(reader)
            if not raw or b"\r\n\r\n" not in raw:
                return
            head, _ = raw.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            if not lines:
                return
            req_parts = lines[0].split(" ")
            if len(req_parts) < 2:
                return
            method, target = req_parts[0].upper(), req_parts[1]
            headers: Dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if self._process_request is not None:
                early = self._process_request(target, headers)
                if early is not None:
                    code, reason, resp_hdrs, body = early
                    writer.write(_format_http_response(code, reason, resp_hdrs, body))
                    await writer.drain()
                    return

            if (
                method != "GET"
                or headers.get("upgrade", "").lower() != "websocket"
                or "sec-websocket-key" not in headers
            ):
                body = json.dumps({"error": "upgrade_required"}).encode("utf-8")
                writer.write(
                    _format_http_response(
                        426,
                        "Upgrade Required",
                        {"Content-Type": "application/json", "Upgrade": "websocket", "Connection": "close"},
                        body,
                    )
                )
                await writer.drain()
                return

            accept = _compute_ws_accept(headers["sec-websocket-key"])
            writer.write(
                _format_http_response(
                    101,
                    "Switching Protocols",
                    {
                        "Upgrade": "websocket",
                        "Connection": "Upgrade",
                        "Sec-WebSocket-Accept": accept,
                    },
                )
            )
            await writer.drain()

            ws = StdlibWSConnection(
                reader,
                writer,
                is_client=False,
                path=target,
                headers=headers,
                max_message_size=self._max_message_size,
            )
            self._connections.add(ws)
            await self._handler(ws)
        except Exception as exc:
            logger.debug("StdlibWSServer connection ended with error: %s", exc)
        finally:
            if ws is not None:
                self._connections.discard(ws)
                await ws.close()
            else:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass

    async def close(self) -> None:
        for ws in list(self._connections):
            try:
                await ws.close(1001, "server shutdown")
            except Exception:
                pass
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


@asynccontextmanager
async def stdlib_ws_connect(
    uri: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    max_message_size: int = 16 * 1024 * 1024,
    timeout: float = 15.0,
) -> AsyncIterator[StdlibWSConnection]:
    """Connect to a `ws://` or `wss://` server using pure Python stdlib RFC 6455 framing."""
    parsed = urllib.parse.urlsplit(uri)
    if parsed.scheme not in ("ws", "wss"):
        raise ValueError(f"Unsupported WebSocket URI scheme: {parsed.scheme!r}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    ssl_ctx = ssl_mod.create_default_context() if parsed.scheme == "wss" else None
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx),
        timeout=timeout,
    )

    ws: Optional[StdlibWSConnection] = None
    try:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"{host}:{port}" if parsed.port else host
        req_headers: Dict[str, str] = {
            "Host": host_hdr,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": key,
            "Sec-WebSocket-Version": "13",
        }
        if headers:
            req_headers.update(headers)
        req_lines = [f"GET {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in req_headers.items()] + ["", ""]
        writer.write("\r\n".join(req_lines).encode("latin-1"))
        await writer.drain()

        # Read HTTP status & headers carefully (avoid consuming WS frame bytes past \r\n\r\n)
        header_buf = bytearray()
        while not header_buf.endswith(b"\r\n\r\n"):
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not line:
                break
            header_buf.extend(line)
            if len(header_buf) > 65536:
                raise WSHandshakeError(0, "response headers too large")

        raw_hdrs = bytes(header_buf).decode("latin-1").split("\r\n")
        if not raw_hdrs or not raw_hdrs[0].startswith("HTTP/"):
            raise WSHandshakeError(0, "malformed HTTP response")
        parts = raw_hdrs[0].split(" ", 2)
        status_code = int(parts[1])
        reason = parts[2] if len(parts) > 2 else ""

        resp_headers: Dict[str, str] = {}
        for line in raw_hdrs[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        if status_code != 101:
            body = b""
            cl = resp_headers.get("content-length")
            if cl and cl.isdigit():
                body = await asyncio.wait_for(reader.readexactly(int(cl)), timeout=timeout)
            raise WSHandshakeError(status_code, reason, body)

        expected_accept = _compute_ws_accept(key)
        got_accept = resp_headers.get("sec-websocket-accept", "")
        if got_accept != expected_accept:
            raise WSHandshakeError(101, f"invalid Sec-WebSocket-Accept: {got_accept!r}")

        ws = StdlibWSConnection(
            reader,
            writer,
            is_client=True,
            path=path,
            headers=resp_headers,
            max_message_size=max_message_size,
        )
        yield ws
    finally:
        if ws is not None:
            await ws.close()
        else:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# SkyDuplex WebSocket Server
# ---------------------------------------------------------------------------


@dataclass
class ServerConfig:
    """Configuration for `SkyDuplexWSServer`."""

    host: str = "0.0.0.0"
    port: int = 8765
    engine: Literal["transformers", "sglang"] = "transformers"
    model_path: Optional[str] = None
    base_model: Optional[str] = None
    device: str = "auto"
    dtype: str = "auto"
    sglang_url: str = "http://127.0.0.1:30000"
    sglang_api_mode: Literal["generate", "openai"] = "generate"
    api_key: Optional[str] = None
    reasoning_effort: Optional[str] = None
    default_mode: Literal["gui", "video"] = "gui"
    max_message_size: int = 16 * 1024 * 1024
    transport: Literal["auto", "websockets", "stdlib"] = "auto"

    def __post_init__(self) -> None:
        if self.engine not in ("transformers", "sglang"):
            raise ValueError(f"Unsupported engine {self.engine!r}; expected 'transformers' or 'sglang'")
        if self.default_mode not in ("gui", "video"):
            raise ValueError(f"Unsupported default_mode {self.default_mode!r}; expected 'gui' or 'video'")
        if self.sglang_api_mode not in ("generate", "openai"):
            raise ValueError(
                f"Unsupported sglang_api_mode {self.sglang_api_mode!r}; expected 'generate' or 'openai'"
            )
        if self.transport not in ("auto", "websockets", "stdlib"):
            raise ValueError(
                f"Unsupported transport {self.transport!r}; expected 'auto', 'websockets', or 'stdlib'"
            )
        self.port = int(self.port)
        self.sglang_url = self.sglang_url.rstrip("/")


class _TokenModeTracker:
    """Tracks the active protocol block mode (`think` / `say` / `act` / `note` / `wait` / `sleep`)."""

    def __init__(self) -> None:
        self.mode: str = "text"

    def update(self, piece: str) -> str:
        if piece == THINK_START_TOKEN:
            self.mode = "think"
            return "think"
        if piece == THINK_END_TOKEN:
            self.mode = "text"
            return "think"
        if piece == ACT_START:
            self.mode = "act"
            return "act"
        if piece == ACT_END:
            self.mode = "text"
            return "act"
        if piece == SAY_START:
            self.mode = "say"
            return "say"
        if piece == SAY_END:
            self.mode = "text"
            return "say"
        if piece == NOTE_START:
            self.mode = "note"
            return "note"
        if piece == NOTE_END:
            self.mode = "text"
            return "note"
        if piece == WAIT_TOKEN:
            return "wait"
        if piece == SLEEP_TOKEN:
            return "sleep"
        return self.mode


def _force_compact_transformers_session(session: Any) -> Tuple[bool, int, int]:
    """Force synchronous 5-section 16K compaction on a `StreamSession` / `StatefulSessionRunner`."""
    if hasattr(session, "compact") and callable(session.compact):
        try:
            ok = session.compact(reason="manual_control")
        except TypeError:
            ok = session.compact()
        compacted = True if ok is None else bool(ok)
        return compacted, int(getattr(session, "kv_len", 0)), int(getattr(session, "compaction_count", 0))

    runner = getattr(session, "runner", None)
    if runner is None:
        return False, int(getattr(session, "kv_len", 0)), int(getattr(session, "compaction_count", 0))

    if hasattr(runner, "compact_now") and callable(runner.compact_now):
        prefix = runner.compact_now(reason="manual_control")
        return (prefix is not None), int(session.kv_len), int(session.compaction_count)

    if runner.last_seen_frame_embeds is None:
        return False, int(session.kv_len), int(session.compaction_count)

    prefix = runner.compactor.build_prefix(
        system_prompt=runner.config.system_prompt,
        goal_stack=runner.silence.goal_stack,
        ledger_entries=runner.guard.ledger,
        note_text=runner.last_note,
        latest_keyframe_embeds=runner.last_seen_frame_embeds,
        timestamp_sec=runner.last_timestamp_sec,
        tokenizer=runner.tokenizer,
        protocol_tokens=runner.pt,
        mrope_mode=runner.config.mrope_mode,
        reason="manual_control",
        reasoning_effort=runner.config.reasoning_effort,
        model_family=runner.config.model_family,
        completed_goals=getattr(runner, "completed_goals", ()),
        dialogue_lines=getattr(runner, "dialogue_history", ()),
    )
    runner.cursor.grid_hw = (
        int(runner.last_seen_frame_embeds.shape[0]),
        int(runner.last_seen_frame_embeds.shape[1]),
    )
    runner.cursor.cursor = prefix.next_cursor
    runner.cursor.seq_pos = prefix.next_seq_pos
    runner.gate.reset(belief_ref=runner.last_seen_frame_embeds)
    runner.active_zoom_bbox = None
    runner.has_active_keyframe = True
    runner.stale_keyframes = 0
    runner._forward_chunk(
        token_ids=prefix.token_ids,
        position_ids_4l=prefix.position_ids,
        ple_input_ids=prefix.ple_input_ids,
        visual_embeds=prefix.visual_embeds,
        reset_cache=True,
    )
    runner.compactor.metrics.record_compaction(len(prefix.token_ids))
    return True, int(session.kv_len), int(session.compaction_count)


def _extract_auth_token(path: str, headers: Dict[str, str]) -> Optional[str]:
    """Extract API key from `Authorization: Bearer <key>` header or `?token=<key>` query param."""
    auth_hdr = headers.get("authorization")
    if auth_hdr:
        parts = auth_hdr.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            tok = parts[1].strip()
            if tok:
                return tok
    parsed = urllib.parse.urlsplit(path)
    qs = urllib.parse.parse_qs(parsed.query)
    tokens = qs.get("token")
    if tokens and tokens[0]:
        return tokens[0]
    return None


class SkyDuplexWSServer:
    """Real-time full-duplex WebSocket inference server (`transformers` and `sglang`)."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        agent: Any = None,
        session_factory: Optional[Callable[..., Any]] = None,
        sglang_config_overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config
        self._agent = agent
        self._session_factory = session_factory
        self._sglang_overrides = dict(sglang_config_overrides or {})
        self._inference_lock = asyncio.Lock()
        self.active_sessions: Dict[str, Any] = {}
        self._backend_server: Any = None
        self._using_websockets: bool = False
        self._bound_port: int = config.port

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def using_websockets(self) -> bool:
        return self._using_websockets

    def _ensure_transformers_agent(self) -> Any:
        if self._agent is not None:
            return self._agent
        if not self.config.model_path:
            raise RuntimeError(
                "ServerConfig.model_path is required for --engine transformers "
                "(unless an agent or session_factory is injected)."
            )
        # Lazy import so SGLang-only deployments never eagerly import torch/transformers.
        from skydive.session import SkyDuplex

        self._agent = SkyDuplex.from_pretrained(
            self.config.model_path,
            base_model=self.config.base_model,
            device=self.config.device,
            dtype=self.config.dtype,
            reasoning_effort=self.config.reasoning_effort,  # type: ignore[arg-type]
        )
        return self._agent

    def _health_payload(self) -> bytes:
        body = {
            "status": "ok",
            "engine": self.config.engine,
            "active_sessions": len(self.active_sessions),
        }
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def _process_http_request(
        self,
        path: str,
        headers_lower: Dict[str, str],
    ) -> Optional[Tuple[int, str, Dict[str, str], bytes]]:
        """Handle `GET /health` and optional Bearer/`?token=` auth before WebSocket upgrade."""
        parsed = urllib.parse.urlsplit(path)
        if parsed.path == "/health" and headers_lower.get("upgrade", "").lower() != "websocket":
            return (
                200,
                "OK",
                {"Content-Type": "application/json", "Connection": "close"},
                self._health_payload(),
            )

        if self.config.api_key:
            candidate = _extract_auth_token(path, headers_lower)
            if candidate is None or not hmac.compare_digest(candidate, self.config.api_key):
                body = json.dumps(
                    {"error": "unauthorized", "message": "Invalid or missing API key."},
                    ensure_ascii=False,
                ).encode("utf-8")
                return (
                    401,
                    "Unauthorized",
                    {
                        "Content-Type": "application/json",
                        "WWW-Authenticate": 'Bearer realm="skyduplex"',
                        "Connection": "close",
                    },
                    body,
                )
        return None

    async def start(self) -> None:
        """Start listening on `(config.host, config.port)`."""
        if self.config.engine == "transformers" and self._agent is None and self._session_factory is None:
            await asyncio.to_thread(self._ensure_transformers_agent)

        use_ws_pkg = False
        websockets_mod: Any = None
        if self.config.transport in ("auto", "websockets"):
            try:
                import websockets as _ws  # type: ignore[import-not-found]

                websockets_mod = _ws
                use_ws_pkg = True
            except ImportError:
                if self.config.transport == "websockets":
                    raise ImportError(
                        'websockets package is not installed. Install with: pip install "skydive[server]"'
                    )
                use_ws_pkg = False

        if use_ws_pkg and websockets_mod is not None:
            await self._start_websockets_pkg(websockets_mod)
        else:
            await self._start_stdlib_ws()

    async def _start_stdlib_ws(self) -> None:
        srv = StdlibWSServer(
            self._handle_connection,
            self.config.host,
            self.config.port,
            process_request=self._process_http_request,
            max_message_size=self.config.max_message_size,
        )
        await srv.start()
        self._backend_server = srv
        self._using_websockets = False
        self._bound_port = srv.bound_port

    async def _start_websockets_pkg(self, websockets_mod: Any) -> None:
        # Support both websockets>=13 (`websockets.asyncio.server`) and legacy `websockets.serve`.
        # The top-level package lazily exposes submodules. Attribute checks on a fresh import
        # can otherwise select the legacy callback signature for a modern asyncio server.
        try:
            from websockets.asyncio import server as asyncio_server
        except ImportError:
            asyncio_server = None
        if asyncio_server is not None:
            def _proc_v13(connection: Any, request: Any) -> Any:
                hdrs = {k.lower(): v for k, v in request.headers.items()}
                early = self._process_http_request(request.path, hdrs)
                if early is not None:
                    code, _reason, resp_hdrs, body = early
                    resp = connection.respond(HTTPStatus(code), body.decode("utf-8"))
                    for k, v in resp_hdrs.items():
                        resp.headers[k] = v
                    return resp
                return None

            srv = await asyncio_server.serve(
                self._handle_connection,
                self.config.host,
                self.config.port,
                process_request=_proc_v13,
                max_size=self.config.max_message_size,
            )
        else:
            async def _proc_legacy(path: str, request_headers: Any) -> Any:
                hdrs = {k.lower(): v for k, v in request_headers.items()}
                early = self._process_http_request(path, hdrs)
                if early is not None:
                    code, _reason, resp_hdrs, body = early
                    return (HTTPStatus(code), list(resp_hdrs.items()), body)
                return None

            srv = await websockets_mod.serve(
                self._handle_connection,
                self.config.host,
                self.config.port,
                process_request=_proc_legacy,
                max_size=self.config.max_message_size,
            )

        self._backend_server = srv
        self._using_websockets = True
        sockets = getattr(srv, "sockets", None) or []
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        if self._backend_server is None:
            return
        srv = self._backend_server
        self._backend_server = None
        if isinstance(srv, StdlibWSServer):
            await srv.close()
        else:
            srv.close()
            await srv.wait_closed()

    async def __aenter__(self) -> "SkyDuplexWSServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        await self.stop()
        return False

    # ------------------------------------------------------------------
    # Per-connection session factory & message dispatch loop
    # ------------------------------------------------------------------

    def _create_session_sync(
        self,
        start_msg: SessionStartMessage,
    ) -> Tuple[str, Any, str, List[int]]:
        mode = start_msg.mode or self.config.default_mode
        effort = (
            start_msg.reasoning_effort
            if start_msg.reasoning_effort is not None
            else self.config.reasoning_effort
        )
        req_grid: Optional[Tuple[int, int]] = (
            (int(start_msg.grid_hw[0]), int(start_msg.grid_hw[1]))
            if start_msg.grid_hw is not None
            else None
        )
        temperature = float(start_msg.temperature)

        if self.config.engine == "transformers":
            if self._session_factory is not None:
                sess = self._session_factory(
                    goal=start_msg.goal,
                    mode=mode,
                    grid_hw=req_grid,
                    reasoning_effort=effort,
                    temperature=temperature,
                )
            else:
                agent = self._ensure_transformers_agent()
                sess = agent.session(
                    goal=start_msg.goal,
                    mode=mode,
                    reasoning_effort=effort,
                    grid_hw=req_grid,
                    temperature=temperature,
                )
            runner = getattr(sess, "runner", None)
            if runner is not None and hasattr(runner, "config"):
                model_family = str(getattr(runner.config, "model_family", "qwen3_5"))
                ghw = runner.config.grid_hw or runner.cursor.grid_hw
                grid_hw = [int(ghw[0]), int(ghw[1])]
            else:
                model_family = str(getattr(sess, "model_family", "qwen3_5"))
                default_hw = req_grid or ((22, 40) if mode == "gui" else (11, 20))
                grid_hw = list(getattr(sess, "grid_hw", default_hw))
            return uuid.uuid4().hex, sess, model_family, grid_hw

        # SGLang engine
        if self._session_factory is not None:
            engine = self._session_factory(
                goal=start_msg.goal,
                mode=mode,
                grid_hw=req_grid,
                reasoning_effort=effort,
                temperature=temperature,
            )
        else:
            sgl_kwargs: Dict[str, Any] = {
                "base_url": self.config.sglang_url,
                "api_mode": self.config.sglang_api_mode,
                "mode": mode,
                "grid_hw": req_grid,
                "reasoning_effort": effort,
                "temperature": temperature,
            }
            sgl_kwargs.update(self._sglang_overrides)
            engine = SGLangSessionEngine(SGLangConfig(**sgl_kwargs))
            engine.get_model_info()
            engine.start_session(goal=start_msg.goal, timestamp_s=0.0)
        return engine.session_id, engine, engine.model_family, [int(engine.grid_hw[0]), int(engine.grid_hw[1])]

    @staticmethod
    def _close_session_sync(session: Any) -> None:
        if session is None:
            return
        if hasattr(session, "close") and callable(session.close):
            try:
                session.close()
            except Exception:
                pass
        elif hasattr(session, "__exit__") and callable(session.__exit__):
            try:
                session.__exit__(None, None, None)
            except Exception:
                pass

    @staticmethod
    def _supports_action_feedback(session: Any) -> bool:
        # Legacy SGLang sessions implement a receipt logger but never feed the model.
        return (
            getattr(session, "supports_action_feedback", False) is True
            and callable(getattr(session, "record_action_result", None))
        )

    @staticmethod
    def _session_metrics(session: Any) -> Tuple[int, int]:
        if session is None:
            return 0, 0
        kv_len = int(getattr(session, "kv_len", 0))
        comp_count = int(getattr(session, "compaction_count", 0))
        return kv_len, comp_count

    async def _send_msg(self, ws: Any, msg: Any) -> None:
        await ws.send(encode_message(msg))

    async def _handle_connection(self, ws: Any) -> None:
        conn_id = uuid.uuid4().hex
        session_id: Optional[str] = None
        session: Any = None
        last_start_msg: Optional[SessionStartMessage] = None
        paused: bool = False
        sleeping: bool = False
        action_seq_counter: int = 0
        last_user_input_seq: int = 0
        pending_actions: Dict[int, Any] = {}

        try:
            async for raw_payload in ws:
                try:
                    msg = decode_message(raw_payload)
                except ProtocolError as exc:
                    await self._send_msg(ws, ErrorMessage(code="protocol_error", message=str(exc)))
                    continue

                # 1. ping -> pong (always responsive, even before session_start or while paused)
                if isinstance(msg, PingMessage):
                    await self._send_msg(ws, PongMessage(t=msg.t))
                    continue

                # 2. session_start -> session_ready
                if isinstance(msg, SessionStartMessage):
                    if session is not None:
                        if session_id is not None:
                            self.active_sessions.pop(session_id, None)
                        await asyncio.to_thread(self._close_session_sync, session)
                        session = None

                    try:
                        session_id, session, model_family, grid_hw = await asyncio.to_thread(
                            self._create_session_sync, msg
                        )
                    except Exception as exc:
                        await self._send_msg(ws, ErrorMessage(code="session_init_error", message=str(exc)))
                        continue

                    last_start_msg = msg
                    paused = False
                    sleeping = False
                    action_seq_counter = 0
                    last_user_input_seq = 0
                    pending_actions.clear()
                    self.active_sessions[session_id] = session
                    rec_size = [int(grid_hw[1]) * 32, int(grid_hw[0]) * 32]
                    await self._send_msg(
                        ws,
                        SessionReadyMessage(
                            session_id=session_id,
                            engine=self.config.engine,
                            model_family=model_family,
                            grid_hw=grid_hw,
                            recommended_size=rec_size,
                            protocol_version=PROTOCOL_VERSION,
                            action_feedback=self._supports_action_feedback(session),
                        ),
                    )
                    continue

                # All other messages require an active session.
                if session is None:
                    await self._send_msg(
                        ws,
                        ErrorMessage(
                            code="session_not_started",
                            message="Send 'session_start' before streaming frames or commands.",
                        ),
                    )
                    continue

                # 3. control -> status
                if isinstance(msg, ControlMessage):
                    cmd = msg.cmd
                    if cmd == "pause":
                        paused = True
                        kv_len, comp_cnt = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            StatusMessage(
                                state="paused",
                                message="Session paused.",
                                kv_len=kv_len,
                                compaction_count=comp_cnt,
                            ),
                        )
                    elif cmd == "resume":
                        paused = False
                        sleeping = False
                        kv_len, comp_cnt = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            StatusMessage(
                                state="running",
                                message="Session resumed.",
                                kv_len=kv_len,
                                compaction_count=comp_cnt,
                            ),
                        )
                    elif cmd == "stop":
                        kv_len, comp_cnt = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            StatusMessage(
                                state="stopped",
                                message="Session stopped by client.",
                                kv_len=kv_len,
                                compaction_count=comp_cnt,
                            ),
                        )
                        break
                    elif cmd == "reset":
                        if session_id is not None:
                            self.active_sessions.pop(session_id, None)
                        await asyncio.to_thread(self._close_session_sync, session)
                        start_cfg = last_start_msg or SessionStartMessage(mode=self.config.default_mode)
                        session_id, session, _, _ = await asyncio.to_thread(
                            self._create_session_sync, start_cfg
                        )
                        self.active_sessions[session_id] = session
                        paused = False
                        sleeping = False
                        action_seq_counter = 0
                        last_user_input_seq = 0
                        pending_actions.clear()
                        kv_len, comp_cnt = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            StatusMessage(
                                state="reset",
                                message=f"Session reset (session_id={session_id}).",
                                kv_len=kv_len,
                                compaction_count=comp_cnt,
                            ),
                        )
                    elif cmd == "compact":
                        try:
                            if self.config.engine == "transformers":
                                async with self._inference_lock:
                                    ok, kv_len, comp_cnt = await asyncio.to_thread(
                                        _force_compact_transformers_session, session
                                    )
                                msg_txt = (
                                    "Compacted session prefix."
                                    if ok
                                    else "No frame available to compact yet."
                                )
                            else:
                                ok, _ms = await asyncio.to_thread(
                                    session.compact, reason="manual_control"
                                )
                                kv_len, comp_cnt = self._session_metrics(session)
                                msg_txt = (
                                    f"Compacted session (session_id={session.session_id})."
                                    if ok
                                    else "No frame available to compact yet."
                                )
                            await self._send_msg(
                                ws,
                                StatusMessage(
                                    state="compacted" if ok else ("paused" if paused else "running"),
                                    message=msg_txt,
                                    kv_len=kv_len,
                                    compaction_count=comp_cnt,
                                ),
                            )
                        except Exception as exc:
                            await self._send_msg(
                                ws, ErrorMessage(code="compaction_error", message=str(exc))
                            )
                    continue

                # 4. user_input -> status
                if isinstance(msg, UserInputMessage):
                    try:
                        if self.config.engine == "transformers":
                            async with self._inference_lock:
                                await asyncio.to_thread(
                                    session.push_user_input, msg.text, msg.timestamp_s
                                )
                        else:
                            await asyncio.to_thread(
                                session.push_user_input, msg.text, msg.timestamp_s
                            )
                        # A fresh frame for a previous goal may still be in flight.
                        last_user_input_seq = action_seq_counter
                        sleeping = False
                        kv_len, comp_cnt = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            StatusMessage(
                                state="paused" if paused else "running",
                                message="User input ingested.",
                                kv_len=kv_len,
                                compaction_count=comp_cnt,
                            ),
                        )
                    except Exception as exc:
                        await self._send_msg(
                            ws, ErrorMessage(code="user_input_error", message=str(exc))
                        )
                    continue

                # 5. action_result -> status
                if isinstance(msg, ActionResultMessage):
                    record = getattr(session, "record_action_result", None)
                    supported = self._supports_action_feedback(session)
                    queued = False
                    if callable(record):
                        extra = {"feedback": msg.feedback} if supported else {}
                        lock = self._inference_lock if self.config.engine == "transformers" else nullcontext()
                        try:
                            async with lock:
                                queued = await asyncio.to_thread(
                                    record, msg.action_seq, msg.timestamp_s, msg.dispatched, msg.error, **extra
                                )
                        except Exception:
                            await self._send_msg(
                                ws, ErrorMessage(code="action_result_error", message="Action receipt failed.")
                            )
                            continue
                    if not supported:
                        outcome = "Model feedback unsupported"
                    elif queued:
                        outcome = "Model feedback queued"
                        sleeping = False
                    else:
                        outcome = "No model feedback queued"
                    kv_len, comp_cnt = self._session_metrics(session)
                    await self._send_msg(
                        ws,
                        StatusMessage(
                            state="paused" if paused else "running",
                            message=f"{outcome} for action_seq={msg.action_seq}.",
                            kv_len=kv_len,
                            compaction_count=comp_cnt,
                        ),
                    )
                    continue

                # 6. fresh_frame -> guard_decision
                if isinstance(msg, FreshFrameMessage):
                    action = pending_actions.pop(msg.action_seq, None)
                    if action is None:
                        await self._send_msg(
                            ws,
                            ErrorMessage(
                                code="unknown_action_seq",
                                message=f"No pending action for action_seq={msg.action_seq}.",
                            ),
                        )
                        continue
                    try:
                        fresh_img = decode_frame_b64(msg.data_b64, fmt=msg.format)
                    except ProtocolError as exc:
                        await self._send_msg(ws, ErrorMessage(code="invalid_frame", message=str(exc)))
                        continue

                    try:
                        options = {"action_seq": msg.action_seq} if self._supports_action_feedback(session) else {}
                        lock = self._inference_lock if self.config.engine == "transformers" else nullcontext()
                        async with lock:
                            gdec = await asyncio.to_thread(
                                session.verify_and_ack,
                                action,
                                fresh_img,
                                msg.timestamp_s,
                                user_input_pending=msg.user_input_pending or msg.action_seq <= last_user_input_seq,
                                **options,
                            )
                        status_str = (
                            gdec.status.value if hasattr(gdec.status, "value") else str(gdec.status)
                        )
                        await self._send_msg(
                            ws,
                            GuardDecisionMessage(
                                action_seq=msg.action_seq,
                                ack_id=int(gdec.ack_id),
                                status=status_str,
                                dispatched=bool(gdec.dispatched),
                                max_target_cos_dist=float(gdec.max_target_cos_dist),
                            ),
                        )
                    except Exception as exc:
                        await self._send_msg(
                            ws, ErrorMessage(code="guard_error", message=str(exc))
                        )
                    continue

                # 7. frame -> live token* + turn
                if isinstance(msg, FrameMessage):
                    if paused:
                        kv_len, comp_cnt = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            StatusMessage(
                                state="paused",
                                message="Session is paused; frame ignored.",
                                kv_len=kv_len,
                                compaction_count=comp_cnt,
                            ),
                        )
                        continue

                    if sleeping and not msg.force_keyframe:
                        kv_len, _ = self._session_metrics(session)
                        await self._send_msg(
                            ws,
                            TurnMessage(
                                seq=msg.seq,
                                timestamp_s=float(msg.timestamp_s),
                                mode="sleep",
                                stop_reason="sleep",
                                think="",
                                text="",
                                raw_text="",
                                action=None,
                                action_text=None,
                                action_seq=None,
                                needs_fresh_frame=False,
                                compacted=False,
                                vis_tokens_fed=0,
                                vis_tokens_dense=0,
                                kv_len=kv_len,
                                decode_ms=0.0,
                                compaction_ms=0.0,
                                next_wait_sec=0.0,
                            ),
                        )
                        continue
                    sleeping = False

                    try:
                        img = decode_frame_b64(msg.data_b64, fmt=msg.format)
                    except ProtocolError as exc:
                        await self._send_msg(ws, ErrorMessage(code="invalid_frame", message=str(exc)))
                        continue

                    loop = asyncio.get_running_loop()
                    token_queue: asyncio.Queue[Optional[TokenMessage]] = asyncio.Queue()

                    async def _token_forwarder() -> None:
                        while True:
                            tok_msg = await token_queue.get()
                            if tok_msg is None:
                                break
                            await self._send_msg(ws, tok_msg)

                    forwarder_task = asyncio.create_task(_token_forwarder())
                    try:
                        if self.config.engine == "transformers":
                            tracker = _TokenModeTracker()

                            def _on_tf_token(_tid: int, piece: str, _ts: float) -> None:
                                mode_now = tracker.update(piece)
                                loop.call_soon_threadsafe(
                                    token_queue.put_nowait,
                                    TokenMessage(seq=msg.seq, piece=piece, mode=mode_now),
                                )

                            def _run_tf_step() -> Tuple[Any, int, int]:
                                prev_fed = int(getattr(session, "cum_vis_fed", 0))
                                prev_dense = int(getattr(session, "cum_vis_dense", 0))
                                res = session.step(
                                    img,
                                    timestamp_sec=msg.timestamp_s,
                                    force_keyframe=msg.force_keyframe,
                                    is_gop_keyframe=msg.is_gop_keyframe,
                                    on_token=_on_tf_token,
                                )
                                fed = int(getattr(session, "cum_vis_fed", prev_fed)) - prev_fed
                                dense = int(getattr(session, "cum_vis_dense", prev_dense)) - prev_dense
                                return res, fed, dense

                            async with self._inference_lock:
                                step_res, vis_fed, vis_dense = await asyncio.to_thread(_run_tf_step)

                            ts_out = float(step_res.timestamp_sec)
                            action_obj = step_res.action
                            action_text = step_res.action_text
                            mode_out = str(step_res.mode)
                            stop_reason = str(step_res.stop_reason)
                            think_out = str(step_res.think)
                            text_out = str(step_res.text)
                            raw_out = str(step_res.raw_text)
                            compacted_out = bool(step_res.compacted)
                            kv_len_out = int(step_res.kv_len)
                            decode_ms_out = float(step_res.decode_ms)
                            comp_ms_out = float(step_res.compaction_ms)
                            next_wait_out = float(step_res.next_wait_sec)
                        else:
                            def _on_sgl_token(piece: str, mode_now: str) -> None:
                                loop.call_soon_threadsafe(
                                    token_queue.put_nowait,
                                    TokenMessage(seq=msg.seq, piece=piece, mode=mode_now),
                                )

                            step_res = await asyncio.to_thread(
                                session.step,
                                img,
                                msg.timestamp_s,
                                force_keyframe=msg.force_keyframe,
                                is_gop_keyframe=msg.is_gop_keyframe,
                                on_token=_on_sgl_token,
                            )
                            ts_out = float(step_res.timestamp_s)
                            action_obj = step_res.action
                            action_text = step_res.action_text
                            mode_out = str(step_res.mode)
                            stop_reason = str(step_res.stop_reason)
                            think_out = str(step_res.think)
                            text_out = str(step_res.text)
                            raw_out = str(step_res.raw_text)
                            compacted_out = bool(step_res.compacted)
                            vis_fed = int(step_res.vis_tokens_fed)
                            vis_dense = int(step_res.vis_tokens_dense)
                            kv_len_out = int(step_res.kv_len)
                            decode_ms_out = float(step_res.decode_ms)
                            comp_ms_out = float(step_res.compaction_ms)
                            next_wait_out = float(step_res.next_wait_sec)
                    except Exception as exc:
                        await token_queue.put(None)
                        await forwarder_task
                        await self._send_msg(
                            ws, ErrorMessage(code="inference_error", message=str(exc))
                        )
                        continue
                    else:
                        await token_queue.put(None)
                        await forwarder_task

                    action_dict: Optional[Dict[str, Any]] = None
                    action_seq: Optional[int] = None
                    needs_fresh_frame = False
                    if action_obj is not None:
                        pending_actions.clear()
                        action_seq_counter += 1
                        action_seq = action_seq_counter
                        atype = getattr(action_obj, "action_type", None)
                        needs_fresh_frame = atype not in ("terminate", "refuse", "zoom")
                        if needs_fresh_frame:
                            pending_actions[action_seq] = action_obj
                        action_dict = (
                            action_obj.to_dict()
                            if hasattr(action_obj, "to_dict")
                            else dict(action_obj)
                        )
                    sleeping = (
                        mode_out == "sleep"
                        or (
                            action_obj is not None
                            and getattr(action_obj, "action_type", None) in ("terminate", "refuse")
                        )
                    )

                    await self._send_msg(
                        ws,
                        TurnMessage(
                            seq=msg.seq,
                            timestamp_s=ts_out,
                            mode=mode_out,
                            stop_reason=stop_reason,
                            think=think_out,
                            text=text_out,
                            raw_text=raw_out,
                            action=action_dict,
                            action_text=action_text,
                            action_seq=action_seq,
                            needs_fresh_frame=needs_fresh_frame,
                            compacted=compacted_out,
                            vis_tokens_fed=vis_fed,
                            vis_tokens_dense=vis_dense,
                            kv_len=kv_len_out,
                            decode_ms=decode_ms_out,
                            compaction_ms=comp_ms_out,
                            next_wait_sec=next_wait_out,
                        ),
                    )
                    continue

                # 8. zoom_crop -> live token* + turn (Option A native active foveation)
                if isinstance(msg, ZoomCropMessage):
                    try:
                        crop_img = decode_frame_b64(msg.data_b64, fmt=msg.format)
                    except ProtocolError as exc:
                        await self._send_msg(ws, ErrorMessage(code="invalid_frame", message=str(exc)))
                        continue

                    if not hasattr(session, "step_zoom") or not callable(session.step_zoom):
                        await self._send_msg(
                            ws,
                            ErrorMessage(
                                code="zoom_unsupported",
                                message=f"Engine {self.config.engine!r} session does not support zoom_crop.",
                            ),
                        )
                        continue

                    loop = asyncio.get_running_loop()
                    token_queue_z: asyncio.Queue[Optional[TokenMessage]] = asyncio.Queue()

                    async def _zoom_token_forwarder() -> None:
                        while True:
                            tok_msg = await token_queue_z.get()
                            if tok_msg is None:
                                break
                            await self._send_msg(ws, tok_msg)

                    z_forwarder = asyncio.create_task(_zoom_token_forwarder())
                    try:
                        tracker_z = _TokenModeTracker()

                        def _on_zoom_token(_tid: int, piece: str, _ts: float) -> None:
                            mode_now = tracker_z.update(piece)
                            loop.call_soon_threadsafe(
                                token_queue_z.put_nowait,
                                TokenMessage(seq=msg.seq, piece=piece, mode=mode_now),
                            )

                        def _run_zoom_step() -> Tuple[Any, int]:
                            prev_fed = int(getattr(session, "cum_vis_fed", 0))
                            res = session.step_zoom(
                                tuple(msg.bbox),
                                crop_img,
                                timestamp_sec=msg.timestamp_s,
                                ack_id=msg.ack_id,
                                on_token=_on_zoom_token,
                            )
                            fed = int(getattr(session, "cum_vis_fed", prev_fed)) - prev_fed
                            return res, fed

                        if self.config.engine == "transformers":
                            async with self._inference_lock:
                                z_res, z_vis_fed = await asyncio.to_thread(_run_zoom_step)
                        else:
                            z_res, z_vis_fed = await asyncio.to_thread(_run_zoom_step)
                    except Exception as exc:
                        await token_queue_z.put(None)
                        await z_forwarder
                        await self._send_msg(
                            ws, ErrorMessage(code="zoom_error", message=str(exc))
                        )
                        continue
                    else:
                        await token_queue_z.put(None)
                        await z_forwarder

                    z_action = z_res.action
                    z_action_dict: Optional[Dict[str, Any]] = None
                    z_action_seq: Optional[int] = None
                    z_needs_fresh = False
                    if z_action is not None:
                        pending_actions.clear()
                        action_seq_counter += 1
                        z_action_seq = action_seq_counter
                        z_atype = getattr(z_action, "action_type", None)
                        z_needs_fresh = z_atype not in ("terminate", "refuse", "zoom")
                        if z_needs_fresh:
                            pending_actions[z_action_seq] = z_action
                        z_action_dict = (
                            z_action.to_dict()
                            if hasattr(z_action, "to_dict")
                            else dict(z_action)
                        )
                    sleeping = (
                        str(z_res.mode) == "sleep"
                        or (
                            z_action is not None
                            and getattr(z_action, "action_type", None) in ("terminate", "refuse")
                        )
                    )

                    await self._send_msg(
                        ws,
                        TurnMessage(
                            seq=msg.seq,
                            timestamp_s=float(z_res.timestamp_sec),
                            mode=str(z_res.mode),
                            stop_reason=str(z_res.stop_reason),
                            think=str(z_res.think),
                            text=str(z_res.text),
                            raw_text=str(z_res.raw_text),
                            action=z_action_dict,
                            action_text=z_res.action_text,
                            action_seq=z_action_seq,
                            needs_fresh_frame=z_needs_fresh,
                            compacted=bool(z_res.compacted),
                            vis_tokens_fed=int(z_vis_fed),
                            vis_tokens_dense=int(z_vis_fed),
                            kv_len=int(z_res.kv_len),
                            decode_ms=float(z_res.decode_ms),
                            compaction_ms=float(z_res.compaction_ms),
                            next_wait_sec=float(z_res.next_wait_sec),
                        ),
                    )
                    continue

                await self._send_msg(
                    ws,
                    ErrorMessage(
                        code="unsupported_message",
                        message=f"Server does not accept message type {msg.type!r}.",
                    ),
                )
        finally:
            if session_id is not None:
                self.active_sessions.pop(session_id, None)
            if session is not None:
                await asyncio.to_thread(self._close_session_sync, session)
            logger.debug("Connection %s cleaned up", conn_id)


async def _serve_forever(config: ServerConfig) -> None:
    server = SkyDuplexWSServer(config)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    async with server:
        transport_name = "websockets" if server.using_websockets else "stdlib-rfc6455"
        print(
            f"SkyDuplex WS server listening on ws://{config.host}:{server.bound_port} "
            f"(engine={config.engine}, transport={transport_name}, health=http://{config.host}:{server.bound_port}/health)",
            flush=True,
        )
        await stop_event.wait()


def run_server(config: ServerConfig) -> None:
    """Start the SkyDuplex WebSocket inference server and block until SIGINT/SIGTERM."""
    try:
        asyncio.run(_serve_forever(config))
    except KeyboardInterrupt:
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skyduplex serve",
        description="Run the SkyDuplex WebSocket streaming inference server.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--engine",
        choices=("transformers", "sglang"),
        default="transformers",
        help="Inference backend engine (default: transformers).",
    )
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model_path",
        default=None,
        help="Model HF repo ID or local path (required for --engine transformers).",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Optional base model ID/path (for LoRA or dropped-ViT checkpoints).",
    )
    parser.add_argument("--device", default="auto", help="Device for transformers engine.")
    parser.add_argument("--dtype", default="auto", help="Dtype for transformers engine.")
    parser.add_argument(
        "--sglang-url",
        default="http://127.0.0.1:30000",
        help="Base URL of running SGLang server (default: http://127.0.0.1:30000).",
    )
    parser.add_argument(
        "--sglang-api-mode",
        choices=("generate", "openai"),
        default="generate",
        help="SGLang HTTP endpoint mode (default: generate).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer / ?token= API key (defaults to SKYDUPLEX_API_KEY env var).",
    )
    parser.add_argument(
        "--effort",
        "--reasoning-effort",
        dest="reasoning_effort",
        choices=("off", "low", "high", "xhigh"),
        default=None,
        help="Default reasoning effort level.",
    )
    parser.add_argument(
        "--mode",
        "--default-mode",
        dest="default_mode",
        choices=("gui", "video"),
        default="gui",
        help="Default session mode (default: gui).",
    )
    parser.add_argument(
        "--print-sglang-cmd",
        action="store_true",
        help="Print the recommended `python -m sglang.launch_server ...` command and exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.print_sglang_cmd:
        model_id = args.model_path or "SkyDuplex/SkyDuplex-4B"
        cmd = build_sglang_launch_command(model_id)
        print(" ".join(cmd))
        return 0

    api_key = args.api_key if args.api_key is not None else os.environ.get("SKYDUPLEX_API_KEY")
    cfg = ServerConfig(
        host=args.host,
        port=args.port,
        engine=args.engine,
        model_path=args.model_path,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
        sglang_url=args.sglang_url,
        sglang_api_mode=args.sglang_api_mode,
        api_key=api_key,
        reasoning_effort=args.reasoning_effort,
        default_mode=args.default_mode,
    )
    run_server(cfg)
    return 0


__all__ = [
    "ServerConfig",
    "SkyDuplexWSServer",
    "StdlibWSConnection",
    "StdlibWSServer",
    "WSConnectionClosed",
    "WSHandshakeError",
    "build_arg_parser",
    "main",
    "run_server",
    "stdlib_ws_connect",
]
