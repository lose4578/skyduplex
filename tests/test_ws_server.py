"""End-to-end unit & localhost TCP integration tests for SkyDuplex WebSocket server and SGLang gateway."""

from __future__ import annotations

import asyncio
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
from PIL import Image
import pytest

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
    decode_frame_b64,
    decode_message,
    encode_frame_jpeg_b64,
    encode_message,
)
from skydive.server.sglang_engine import (
    SGLangConfig,
    SGLangSessionEngine,
    SKYDIV_STOP_STRINGS,
    build_sglang_launch_command,
)
from skydive.server.ws_server import (
    ServerConfig,
    SkyDuplexWSServer,
    WSHandshakeError,
    build_arg_parser,
    stdlib_ws_connect,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers: synthetic frames, HTTP client, mock SGLang server, mock HF agent
# ---------------------------------------------------------------------------


def _solid_img(color: Tuple[int, int, int], size: Tuple[int, int] = (256, 128)) -> Image.Image:
    return Image.new("RGB", size, color=color)


def _patterned_img(seed: int = 0, size: Tuple[int, int] = (256, 128)) -> Image.Image:
    rng = np.random.RandomState(seed)
    arr = rng.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _http_get_json_loopback(url: str) -> Tuple[int, Dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


class _MockSGLangState:
    """Thread-safe scripted state for local `http.server` mock SGLang backend."""

    def __init__(self, responses: Sequence[Dict[str, Any]]) -> None:
        self.lock = threading.Lock()
        self.responses: deque[Dict[str, Any]] = deque(responses)
        self.generate_requests: List[Dict[str, Any]] = []
        self.openai_requests: List[Dict[str, Any]] = []
        self.headers_seen: List[Dict[str, str]] = []
        self.model_info_404: bool = False


class _MockSGLangServer:
    """Real localhost TCP `ThreadingHTTPServer` implementing SGLang `/health`, `/get_model_info`, `/generate`, `/v1/chat/completions`."""

    def __init__(self, responses: Sequence[Dict[str, Any]], *, model_info_404: bool = False) -> None:
        self.state = _MockSGLangState(responses)
        self.state.model_info_404 = model_info_404
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/get_model_info":
                    if state.model_info_404:
                        self._send_json(404, {"error": "not found"})
                    else:
                        self._send_json(
                            200,
                            {"model_path": "SkyDuplex/SkyDuplex-4B", "is_generation": True},
                        )
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": "SkyDuplex/SkyDuplex-Qwen4-Mock"}]},
                    )
                else:
                    self._send_json(404, {"error": "unknown endpoint"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req_json = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}

                with state.lock:
                    state.headers_seen.append(hdrs)
                    if state.responses:
                        reply = dict(state.responses.popleft())
                    else:
                        reply = {
                            "text": "",
                            "meta_info": {
                                "prompt_tokens": 120,
                                "completion_tokens": 1,
                                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
                            },
                        }

                    if self.path == "/generate":
                        state.generate_requests.append(req_json)
                        self._send_json(200, reply)
                    elif self.path == "/v1/chat/completions":
                        state.openai_requests.append(req_json)
                        if "choices" in reply:
                            self._send_json(200, reply)
                        else:
                            matched = (
                                (reply.get("meta_info") or {})
                                .get("finish_reason", {})
                                .get("matched")
                            )
                            self._send_json(
                                200,
                                {
                                    "id": "chatcmpl-mock",
                                    "object": "chat.completion",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "message": {
                                                "role": "assistant",
                                                "content": reply.get("text", ""),
                                            },
                                            "finish_reason": "stop",
                                            "matched_stop": matched,
                                        }
                                    ],
                                    "usage": {
                                        "prompt_tokens": 100,
                                        "completion_tokens": 10,
                                        "total_tokens": 110,
                                    },
                                },
                            )
                    else:
                        self._send_json(404, {"error": f"unknown path {self.path}"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        port = self._httpd.server_address[1]
        return f"http://127.0.0.1:{port}"

    def __enter__(self) -> "_MockSGLangServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return False


def _make_mock_transformers_agent(turns_text: Sequence[str]):
    """Build a lightweight real `SkyDuplex` + `StatefulSessionRunner` with scripted mock LM."""
    import torch
    import torch.nn as nn

    from skydive.model_loader import SkyDuplexMetadata
    from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
    from skydive.protocol.tokens import (
        DEFAULT_QWEN_VOCAB_SIZE,
        IMAGE_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VISION_END_ID,
        VISION_START_ID,
        bind_protocol_tokens,
    )
    from skydive.session import SkyDuplex

    class _DummyTokenizer:
        def __init__(self) -> None:
            self._tok2id: Dict[str, int] = {
                "\n": 198,
                " ": 220,
                "<|vision_start|>": VISION_START_ID,
                "<|vision_end|>": VISION_END_ID,
                "<|image_pad|>": IMAGE_TOKEN_ID,
                "<|video_pad|>": VIDEO_TOKEN_ID,
                "<think>": 248068,
                "</think>": 248069,
                "<|endoftext|>": 248044,
            }
            next_id = 1000
            for ch in (
                "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "<>[]():,;.-_+#\"'/\\!?=|"
            ):
                if ch not in self._tok2id:
                    self._tok2id[ch] = next_id
                    next_id += 1
            self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}
            self._len = 248077
            self.additional_special_tokens: List[str] = []
            self.unk_token_id = 0
            self.eos_token_id = 248044

        def __len__(self) -> int:
            return self._len

        def get_vocab(self) -> Dict[str, int]:
            return dict(self._tok2id)

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._tok2id.get(tok, self.unk_token_id)

        def convert_ids_to_tokens(self, tid: int) -> str:
            return self._id2tok.get(tid, "<unk>")

        def add_special_tokens(self, special_tokens_dict: Dict[str, List[str]]) -> int:
            added = 0
            for tok in special_tokens_dict.get("additional_special_tokens", []):
                if tok not in self._tok2id:
                    tid = self._len
                    self._len += 1
                    self._tok2id[tok] = tid
                    self._id2tok[tid] = tok
                    self.additional_special_tokens.append(tok)
                    added += 1
            return added

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            if text in self._tok2id:
                return [self._tok2id[text]]
            out: List[int] = []
            i = 0
            specials = sorted(
                self.additional_special_tokens + ["<think>", "</think>", "<|endoftext|>"],
                key=len,
                reverse=True,
            )
            while i < len(text):
                matched = False
                for sp in specials:
                    if text.startswith(sp, i):
                        out.append(self._tok2id[sp])
                        i += len(sp)
                        matched = True
                        break
                if not matched:
                    ch = text[i]
                    if ch not in self._tok2id:
                        tid = 5000 + (ord(ch) % 50000)
                        self._tok2id[ch] = tid
                        self._id2tok[tid] = ch
                    out.append(self._tok2id[ch])
                    i += 1
            return out

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            return "".join(self._id2tok.get(int(tid), "") for tid in ids)

    class _ScriptedMockLM(nn.Module):
        def __init__(self, default_tid: int) -> None:
            super().__init__()
            self.vocab_size = DEFAULT_QWEN_VOCAB_SIZE
            self.embed = nn.Embedding(self.vocab_size, 64)
            self.default_tid = default_tid
            self.config = SimpleNamespace(
                vocab_size=self.vocab_size,
                model_type="qwen3_5",
                _name_or_path="mock/SkyDuplex-4B",
            )
            self._turns: deque[List[int]] = deque()
            self._active: List[int] = []
            self._pos = 0

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

        def enqueue_turns(self, turns: Sequence[Sequence[int]]) -> None:
            for seq in turns:
                self._turns.append([int(x) for x in seq])
            if not self._active and self._turns:
                self._active = self._turns.popleft()
                self._pos = 0

        def _next_tid(self, seq_len: int) -> int:
            if seq_len == 1 and self._active:
                self._pos += 1
                if self._pos >= len(self._active):
                    if self._turns:
                        self._active = self._turns.popleft()
                        self._pos = 0
                    else:
                        self._active = []
                        self._pos = 0
            if self._active and self._pos < len(self._active):
                return self._active[self._pos]
            return self.default_tid

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            past_key_values: Any = None,
            use_cache: bool = True,
        ) -> SimpleNamespace:
            bsz, seq_len, _ = inputs_embeds.shape
            tid = self._next_tid(seq_len)
            logits = torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32)
            logits[:, -1, tid] = 25.0
            prev = int(past_key_values) if isinstance(past_key_values, int) else 0
            return SimpleNamespace(logits=logits, past_key_values=prev + seq_len)

    tok = _DummyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=DEFAULT_QWEN_VOCAB_SIZE)
    lm = _ScriptedMockLM(default_tid=pt.wait_id)
    lm.enqueue_turns([tok.encode(t) for t in turns_text])
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=64), model_id="mock/vit")
    meta = SkyDuplexMetadata(model_family="qwen3_5")
    return SkyDuplex.from_components(lm, tok, pt, vit, metadata=meta, source="mock/SkyDuplex-4B")


# ---------------------------------------------------------------------------
# 1. Zero eager `torch` import tests (subprocess isolation)
# ---------------------------------------------------------------------------


def test_server_modules_do_not_eagerly_import_torch() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys\n"
        "import skydive.server.protocol as proto\n"
        "assert 'torch' not in sys.modules, 'torch imported by skydive.server.protocol!'\n"
        "assert 'transformers' not in sys.modules, 'transformers imported by protocol!'\n"
        "assert 'numpy' not in sys.modules, 'numpy eagerly imported by protocol!'\n"
        "import skydive.server.sglang_engine as sgl\n"
        "assert 'torch' not in sys.modules, 'torch imported by skydive.server.sglang_engine!'\n"
        "assert 'transformers' not in sys.modules, 'transformers imported by sglang_engine!'\n"
        "import skydive.server.ws_server as wss\n"
        "assert 'torch' not in sys.modules, 'torch imported by skydive.server.ws_server!'\n"
        "assert proto.PROTOCOL_VERSION == 1\n"
        "assert callable(sgl.build_sglang_launch_command)\n"
        "assert callable(wss.run_server)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


# ---------------------------------------------------------------------------
# 2. Wire protocol round-trip & image helper tests
# ---------------------------------------------------------------------------


def test_protocol_all_message_roundtrips_and_validation() -> None:
    messages = [
        SessionStartMessage(goal="Open Settings", mode="gui", grid_hw=[22, 40], reasoning_effort="low", temperature=0.0, screen_info={"w": 1440, "h": 900}),
        FrameMessage(seq=1, timestamp_s=0.5, data_b64="AAAA", format="jpeg", force_keyframe=True, is_gop_keyframe=False),
        UserInputMessage(timestamp_s=1.2, text="Switch to dark mode"),
        FreshFrameMessage(action_seq=1, timestamp_s=1.22, data_b64="BBBB", format="jpeg", user_input_pending=False),
        ActionResultMessage(action_seq=1, timestamp_s=1.25, dispatched=True, error=None),
        ControlMessage(cmd="compact"),
        PingMessage(t=1234.5),
        SessionReadyMessage(session_id="abc", engine="transformers", model_family="qwen3_5", grid_hw=[22, 40], recommended_size=[1280, 704]),
        TokenMessage(seq=1, piece="click", mode="act"),
        TurnMessage(
            seq=1,
            timestamp_s=0.5,
            mode="act",
            stop_reason="act_closed",
            think="Need to click",
            text="click(500,300)",
            raw_text="<think>Need to click</think><|act|>click(500,300)<|/act|>",
            action={"action_type": "click", "x": 0.5, "y": 0.3},
            action_text="click(500,300)",
            action_seq=1,
            needs_fresh_frame=True,
            compacted=False,
            vis_tokens_fed=880,
            vis_tokens_dense=880,
            kv_len=920,
            decode_ms=14.5,
            compaction_ms=0.0,
            next_wait_sec=0.25,
        ),
        GuardDecisionMessage(action_seq=1, ack_id=1, status="dispatched", dispatched=True, max_target_cos_dist=0.002),
        StatusMessage(state="compacted", message="Compacted", kv_len=400, compaction_count=1),
        ErrorMessage(code="protocol_error", message="Bad payload"),
        PongMessage(t=1234.5),
    ]

    for msg in messages:
        encoded = encode_message(msg)
        decoded = decode_message(encoded)
        assert type(decoded) is type(msg)
        assert decoded.to_dict() == msg.to_dict()
        assert decoded.type == msg.type

    # Dict encoding also validates and round-trips
    raw_ping = encode_message({"type": "ping", "t": 42.0})
    assert decode_message(raw_ping) == PingMessage(t=42.0)

    # Invalid payloads raise ProtocolError
    with pytest.raises(ProtocolError):
        decode_message("{bad json")
    with pytest.raises(ProtocolError):
        decode_message({"type": "nonexistent"})
    with pytest.raises(ProtocolError):
        decode_message({"type": "control", "cmd": "explode"})
    with pytest.raises(ProtocolError):
        decode_message({"type": "session_start", "mode": "invalid"})

    # JPEG b64 encode/decode helpers with PIL, numpy, resize, and data-URI prefix
    src_pil = _patterned_img(seed=5, size=(160, 96))
    b64_pil = encode_frame_jpeg_b64(src_pil, quality=90, size=(128, 64))
    out_pil = decode_frame_b64(b64_pil)
    assert out_pil.size == (128, 64) and out_pil.mode == "RGB"

    b64_np = encode_frame_jpeg_b64(np.asarray(src_pil), quality=85)
    out_np = decode_frame_b64(f"data:image/jpeg;base64,{b64_np}")
    assert out_np.size == (160, 96)


# ---------------------------------------------------------------------------
# 3. Real localhost TCP WebSocket E2E: `--engine transformers`
# ---------------------------------------------------------------------------


def test_ws_server_transformers_engine_e2e_localhost() -> None:
    agent = _make_mock_transformers_agent(
        turns_text=[
            "<think>Click Save.</think><|act|>click(500,300)<|/act|>",
            "<|act|>click(500,300)<|/act|>",
            "<|act|>click(500,300)<|/act|>",
            "<|say|>Goal updated.<|/say|>",
        ]
    )
    frame_a = _patterned_img(seed=10, size=(256, 128))
    frame_b = _patterned_img(seed=77, size=(256, 128))
    b64_a = encode_frame_jpeg_b64(frame_a)
    b64_b = encode_frame_jpeg_b64(frame_b)

    async def _run() -> None:
        cfg = ServerConfig(host="127.0.0.1", port=0, engine="transformers", default_mode="gui")
        server = SkyDuplexWSServer(cfg, agent=agent)
        async with server:
            port = server.bound_port
            assert port > 0

            # 1. HTTP GET /health works on the same port
            code, health = await asyncio.to_thread(
                _http_get_json_loopback, f"http://127.0.0.1:{port}/health"
            )
            assert code == 200
            assert health == {"status": "ok", "engine": "transformers", "active_sessions": 0}

            async with stdlib_ws_connect(f"ws://127.0.0.1:{port}/ws") as ws:
                # 2. session_start -> session_ready
                await ws.send(
                    encode_message(
                        SessionStartMessage(goal="Save document", mode="gui", grid_hw=[4, 8])
                    )
                )
                ready = decode_message(await ws.recv())
                assert isinstance(ready, SessionReadyMessage)
                assert ready.engine == "transformers"
                assert ready.model_family == "qwen3_5"
                assert ready.grid_hw == [4, 8]
                assert ready.recommended_size == [256, 128]
                assert ready.protocol_version == PROTOCOL_VERSION

                # /health reflects active session = 1
                _, health_active = await asyncio.to_thread(
                    _http_get_json_loopback, f"http://127.0.0.1:{port}/health"
                )
                assert health_active["active_sessions"] == 1

                # 3. frame #1 -> live streaming TokenMessage* + TurnMessage with <|act|>
                await ws.send(encode_message(FrameMessage(seq=1, timestamp_s=0.0, data_b64=b64_a)))
                tokens_1: List[TokenMessage] = []
                while True:
                    m = decode_message(await ws.recv())
                    if isinstance(m, TokenMessage):
                        tokens_1.append(m)
                    else:
                        turn_1 = m
                        break
                assert len(tokens_1) >= 5
                assert all(t.seq == 1 for t in tokens_1)
                assert any(t.mode == "think" for t in tokens_1)
                assert any(t.mode == "act" for t in tokens_1)

                assert isinstance(turn_1, TurnMessage)
                assert turn_1.seq == 1
                assert turn_1.mode == "act"
                assert turn_1.stop_reason == "act_closed"
                assert turn_1.think == "Click Save."
                assert turn_1.action_text == "click(500,300)"
                assert turn_1.action is not None
                assert turn_1.action["action_type"] == "click"
                assert turn_1.action["x"] == pytest.approx(0.5, abs=1e-3)
                assert turn_1.action["y"] == pytest.approx(0.3, abs=1e-3)
                assert turn_1.action_seq == 1
                assert turn_1.needs_fresh_frame is True
                assert turn_1.vis_tokens_fed == 32
                assert turn_1.vis_tokens_dense == 32

                # 4. fresh_frame (identical) -> guard_decision dispatched=True
                await ws.send(
                    encode_message(
                        FreshFrameMessage(action_seq=1, timestamp_s=0.02, data_b64=b64_a)
                    )
                )
                g1 = decode_message(await ws.recv())
                assert isinstance(g1, GuardDecisionMessage)
                assert g1.action_seq == 1
                assert g1.ack_id == 1
                assert g1.dispatched is True
                assert g1.status == "dispatched"

                # action_result receipt
                await ws.send(
                    encode_message(
                        ActionResultMessage(action_seq=1, timestamp_s=0.04, dispatched=True)
                    )
                )
                ar1 = decode_message(await ws.recv())
                assert isinstance(ar1, StatusMessage)

                # 5. frame #2 -> second <|act|>, fresh_frame shifted -> rejected: target_changed
                await ws.send(encode_message(FrameMessage(seq=2, timestamp_s=0.2, data_b64=b64_a)))
                while True:
                    m = decode_message(await ws.recv())
                    if isinstance(m, TurnMessage):
                        turn_2 = m
                        break
                assert turn_2.action_seq == 2
                assert turn_2.needs_fresh_frame is True

                await ws.send(
                    encode_message(
                        FreshFrameMessage(action_seq=2, timestamp_s=0.22, data_b64=b64_b)
                    )
                )
                g2 = decode_message(await ws.recv())
                assert isinstance(g2, GuardDecisionMessage)
                assert g2.action_seq == 2
                assert g2.ack_id == 2
                assert g2.dispatched is False
                assert g2.status == "rejected: target_changed"
                assert g2.max_target_cos_dist > 0.06

                # 6. frame #3 -> third <|act|>, fresh_frame with user_input_pending=True -> rejected
                await ws.send(encode_message(FrameMessage(seq=3, timestamp_s=0.4, data_b64=b64_b)))
                while True:
                    m = decode_message(await ws.recv())
                    if isinstance(m, TurnMessage):
                        turn_3 = m
                        break
                await ws.send(
                    encode_message(
                        FreshFrameMessage(
                            action_seq=turn_3.action_seq,
                            timestamp_s=0.42,
                            data_b64=b64_b,
                            user_input_pending=True,
                        )
                    )
                )
                g3 = decode_message(await ws.recv())
                assert isinstance(g3, GuardDecisionMessage)
                assert g3.dispatched is False
                assert g3.status == "rejected: user_input_pending"

                # 7. user_input + frame #4 -> <|say|>
                await ws.send(
                    encode_message(UserInputMessage(timestamp_s=0.5, text="Also export PDF"))
                )
                u_st = decode_message(await ws.recv())
                assert isinstance(u_st, StatusMessage)

                await ws.send(encode_message(FrameMessage(seq=4, timestamp_s=0.6, data_b64=b64_b)))
                while True:
                    m = decode_message(await ws.recv())
                    if isinstance(m, TurnMessage):
                        turn_4 = m
                        break
                assert turn_4.mode == "say"
                assert turn_4.text == "Goal updated."

                # 8. control(pause) -> frame ignored -> control(resume)
                await ws.send(encode_message(ControlMessage(cmd="pause")))
                st_p = decode_message(await ws.recv())
                assert isinstance(st_p, StatusMessage) and st_p.state == "paused"

                await ws.send(encode_message(FrameMessage(seq=5, timestamp_s=0.7, data_b64=b64_b)))
                st_ign = decode_message(await ws.recv())
                assert isinstance(st_ign, StatusMessage) and st_ign.state == "paused"

                await ws.send(encode_message(ControlMessage(cmd="resume")))
                st_r = decode_message(await ws.recv())
                assert isinstance(st_r, StatusMessage) and st_r.state == "running"

                # 9. control(compact) -> status(compacted, compaction_count >= 1)
                await ws.send(encode_message(ControlMessage(cmd="compact")))
                st_c = decode_message(await ws.recv())
                assert isinstance(st_c, StatusMessage)
                assert st_c.state == "compacted"
                assert st_c.compaction_count >= 1
                assert st_c.kv_len > 0

                # 10. ping -> pong
                await ws.send(encode_message(PingMessage(t=99.25)))
                pong = decode_message(await ws.recv())
                assert isinstance(pong, PongMessage)
                assert pong.t == pytest.approx(99.25)

                # 11. control(stop) -> status(stopped)
                await ws.send(encode_message(ControlMessage(cmd="stop")))
                st_stop = decode_message(await ws.recv())
                assert isinstance(st_stop, StatusMessage) and st_stop.state == "stopped"

    asyncio.run(_run())


def test_ws_server_rfc6455_interop_with_aiohttp_client() -> None:
    """Verify our stdlib RFC 6455 WebSocket server interoperates cleanly with `aiohttp` WS client."""
    aiohttp = pytest.importorskip("aiohttp")
    agent = _make_mock_transformers_agent(turns_text=["<|wait|>"])
    b64 = encode_frame_jpeg_b64(_solid_img((40, 80, 120), size=(256, 128)))

    async def _run() -> None:
        cfg = ServerConfig(host="127.0.0.1", port=0, engine="transformers", transport="stdlib")
        server = SkyDuplexWSServer(cfg, agent=agent)
        async with server:
            url = f"ws://127.0.0.1:{server.bound_port}/ws"
            async with aiohttp.ClientSession(trust_env=False) as client:
                async with client.ws_connect(url) as ws:
                    await ws.send_str(encode_message(PingMessage(t=7.5)))
                    pong = decode_message(await ws.receive_str())
                    assert isinstance(pong, PongMessage) and pong.t == pytest.approx(7.5)

                    await ws.send_str(
                        encode_message(SessionStartMessage(goal="Watch", mode="gui", grid_hw=[4, 8]))
                    )
                    ready = decode_message(await ws.receive_str())
                    assert isinstance(ready, SessionReadyMessage)

                    await ws.send_str(encode_message(FrameMessage(seq=1, timestamp_s=0.0, data_b64=b64)))
                    got_turn = None
                    while True:
                        msg = decode_message(await ws.receive_str())
                        if isinstance(msg, TurnMessage):
                            got_turn = msg
                            break
                    assert got_turn is not None and got_turn.mode == "wait"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. SGLang Engine & `--engine sglang` WebSocket E2E against local mock SGLang
# ---------------------------------------------------------------------------


def test_build_sglang_launch_command_flags() -> None:
    cmd = build_sglang_launch_command(
        "SkyDuplex/SkyDuplex-4B",
        host="0.0.0.0",
        port=30000,
        tp=2,
        mamba_radix_cache_strategy="extra_buffer",
        page_size=64,
        context_length=16384,
        trust_remote_code=True,
    )
    assert cmd[:3] == ["python", "-m", "sglang.launch_server"]
    assert "--model-path" in cmd and cmd[cmd.index("--model-path") + 1] == "SkyDuplex/SkyDuplex-4B"
    assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "0.0.0.0"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "30000"
    assert "--tp" in cmd and cmd[cmd.index("--tp") + 1] == "2"
    assert "--page-size" in cmd and cmd[cmd.index("--page-size") + 1] == "64"
    assert "--context-length" in cmd and cmd[cmd.index("--context-length") + 1] == "16384"
    assert "--mamba-radix-cache-strategy" in cmd
    assert cmd[cmd.index("--mamba-radix-cache-strategy") + 1] == "extra_buffer"
    assert "--mamba-ssm-dtype" in cmd and cmd[cmd.index("--mamba-ssm-dtype") + 1] == "float32"
    assert "--trust-remote-code" in cmd

    cmd_no_trc = build_sglang_launch_command("org/model", trust_remote_code=False)
    assert "--trust-remote-code" not in cmd_no_trc


def test_sglang_engine_direct_gating_guard_compaction_and_fallbacks() -> None:
    responses = [
        # Turn 0 (initial keyframe): trimmed stop token `<|wait|>` re-attached
        {
            "text": "",
            "meta_info": {
                "prompt_tokens": 900,
                "completion_tokens": 1,
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
            },
        },
        # Turn 1 (unchanged frame -> heartbeat only): `<|wait|>`
        {
            "text": "<|wait|>",
            "meta_info": {
                "prompt_tokens": 905,
                "completion_tokens": 1,
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
            },
        },
        # Turn 2 (changed frame -> action with trimmed `<|/act|>`):
        {
            "text": "<think>Click submit.</think><|act|>click(500,300)",
            "meta_info": {
                "prompt_tokens": 1820,
                "completion_tokens": 16,
                "finish_reason": {"type": "stop", "matched": "<|/act|>"},
            },
        },
        # Turn 3 (note capture):
        {
            "text": "<note>Clicked submit once.",
            "meta_info": {
                "prompt_tokens": 2740,
                "completion_tokens": 8,
                "finish_reason": {"type": "stop", "matched": "</note>"},
            },
        },
        # Turn 4 (triggers proactive 5-section compaction & session_id rotation!):
        {
            "text": "<|say|>Compacted and continuing.",
            "meta_info": {
                "prompt_tokens": 1100,
                "completion_tokens": 6,
                "finish_reason": {"type": "stop", "matched": "<|/say|>"},
            },
        },
    ]

    frame_1 = _solid_img((30, 60, 90), size=(256, 128))
    frame_2 = _solid_img((210, 40, 40), size=(256, 128))
    frame_3 = _solid_img((40, 200, 80), size=(256, 128))
    frame_4 = _solid_img((180, 180, 20), size=(256, 128))

    with _MockSGLangServer(responses) as mock_sgl:
        cfg = SGLangConfig(
            base_url=mock_sgl.base_url,
            mode="gui",
            grid_hw=(4, 8),
            compaction_mode="c1_legacy_stale3",
            max_stale_keyframes=2,
            reasoning_effort=None,
            sparse_mrope_extension=True,
            prefer_httpx=False,  # Exercise stdlib urllib.request fallback too!
        )
        with SGLangSessionEngine(cfg) as engine:
            health = engine.check_health()
            assert health["healthy"] is True
            info = engine.get_model_info()
            assert info.get("model_path") == "SkyDuplex/SkyDuplex-4B"
            assert engine.model_family == "qwen3_5"

            sid0 = engine.start_session(goal="Submit the form", timestamp_s=0.0)
            assert sid0 == engine.session_id

            # Turn 0: initial keyframe -> 1 image sent
            r0 = engine.step(frame_1, timestamp_s=0.0)
            assert r0.mode == "wait"
            assert r0.sent_image is True
            assert r0.vis_tokens_fed == 32
            assert r0.next_wait_sec == pytest.approx(0.25)
            assert r0.session_id == sid0
            assert len(mock_sgl.state.generate_requests[0]["image_data"]) == 1
            assert mock_sgl.state.generate_requests[0]["session_id"] == sid0
            assert "skydive_sparse_mrope" in mock_sgl.state.generate_requests[0]
            assert mock_sgl.state.generate_requests[0]["sampling_params"]["stop"] == list(
                SKYDIV_STOP_STRINGS
            )

            # Turn 1: identical frame -> heartbeat only, ZERO new images added, same session_id!
            r1 = engine.step(frame_1, timestamp_s=0.3)
            assert r1.mode == "wait"
            assert r1.sent_image is False
            assert r1.vis_tokens_fed == 0
            assert r1.next_wait_sec == pytest.approx(0.5)
            assert r1.session_id == sid0
            req1 = mock_sgl.state.generate_requests[1]
            assert req1["session_id"] == sid0
            assert len(req1["image_data"]) == 1  # unchanged!
            assert req1["text"].endswith("<0.3 seconds>")

            # Turn 2: changed frame -> new JPEG appended, action parsed with stop re-attachment!
            r2 = engine.step(frame_2, timestamp_s=0.8)
            assert r2.sent_image is True
            assert r2.mode == "act"
            assert r2.stop_reason == "act_closed"
            assert r2.think == "Click submit."
            assert r2.action is not None
            assert r2.action.action_type == "click"
            assert r2.action.x == pytest.approx(0.5, abs=1e-3)
            assert r2.action.y == pytest.approx(0.3, abs=1e-3)
            assert len(mock_sgl.state.generate_requests[2]["image_data"]) == 2

            # Guard approval on identical fresh frame
            g_ok = engine.verify_and_ack(r2.action, frame_2, timestamp_s=0.82)
            assert g_ok.dispatched is True
            assert g_ok.ack_id == 1
            assert g_ok.status.value == "dispatched"

            # Guard rejection on shifted target fresh frame (attaches fresh frame!)
            imgs_before_rej = len(engine._images_b64)
            g_rej = engine.verify_and_ack(r2.action, frame_3, timestamp_s=0.85)
            assert g_rej.dispatched is False
            assert g_rej.ack_id == 2
            assert g_rej.status.value == "rejected: target_changed"
            assert g_rej.max_target_cos_dist > cfg.tau_target_changed
            assert len(engine._images_b64) == imgs_before_rej + 1

            # Turn 3: note capture (stale_keyframes >= 2 triggers compaction right here or next keyframe)
            r3 = engine.step(frame_3, timestamp_s=1.0)
            assert r3.mode == "note"
            assert engine.last_note == "Clicked submit once."

            # Turn 4: new keyframe -> triggers proactive 5-section compaction & rotates session_id!
            r4 = engine.step(frame_4, timestamp_s=1.5)
            assert r4.compacted is True
            assert r4.session_id != sid0
            assert engine.compaction_count >= 1
            req4 = mock_sgl.state.generate_requests[4]
            assert req4["session_id"] == r4.session_id
            assert len(req4["image_data"]) == 1  # reset to latest keyframe only!
            assert "[GOAL_STACK]" in req4["text"]
            assert "- Submit the form" in req4["text"]
            assert "[ACTION_LEDGER]" in req4["text"]
            assert "[ack #1: dispatched]" in req4["text"]
            assert "[ack #2: rejected: target_changed]" in req4["text"]
            assert "<note>Clicked submit once.</note>" in req4["text"]
            assert "Reasoning effort is set to" not in req4["text"]


def test_sglang_engine_default_c2_watermark_and_dialogue_history() -> None:
    """Default SGLangConfig uses c2_watermark_rich_dialogue: no stale_keyframes=3 eviction,
    and watermark compaction preserves verbatim User + Assistant <|say|> dialogue history."""
    responses = [
        {
            "text": "<think>Check screen</think><|say|>Ready to assist.",
            "meta_info": {
                "finish_reason": {"type": "stop", "matched": "<|/say|>"},
                "prompt_tokens": 200,
                "completion_tokens": 12,
            },
        },
        {
            "text": "",
            "meta_info": {
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
                "prompt_tokens": 300,
                "completion_tokens": 1,
            },
        },
        {
            "text": "",
            "meta_info": {
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
                "prompt_tokens": 400,
                "completion_tokens": 1,
            },
        },
        {
            "text": "",
            "meta_info": {
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
                "prompt_tokens": 1600,  # exceeds 75% of context_window=2000 (1500)
                "completion_tokens": 1,
            },
        },
        {
            "text": "",
            "meta_info": {
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
                "prompt_tokens": 450,
                "completion_tokens": 1,
            },
        },
    ]
    frames = [
        _solid_img((20, 40, 60), size=(256, 128)),
        _solid_img((200, 40, 40), size=(256, 128)),
        _solid_img((40, 200, 60), size=(256, 128)),
        _solid_img((60, 40, 200), size=(256, 128)),
        _solid_img((200, 200, 40), size=(256, 128)),
    ]
    with _MockSGLangServer(responses) as mock_sgl:
        cfg = SGLangConfig(
            base_url=mock_sgl.base_url,
            mode="gui",
            grid_hw=(4, 8),
            context_window=2000,
            prefer_httpx=False,
        )
        assert cfg.compaction_mode == "c2_watermark_rich_dialogue"
        with SGLangSessionEngine(cfg) as engine:
            engine.start_session(goal="Open Settings", timestamp_s=0.0)
            r0 = engine.step(frames[0], timestamp_s=0.0)
            assert r0.mode == "say" and r0.compacted is False
            engine.push_user_input("Check Wi-Fi name", timestamp_s=0.5)
            # 3 stale keyframes below watermark MUST NOT trigger compaction under C2!
            r1 = engine.step(frames[1], timestamp_s=1.0)
            r2 = engine.step(frames[2], timestamp_s=2.0)
            r3 = engine.step(frames[3], timestamp_s=3.0)
            assert (r1.compacted, r2.compacted) == (False, False)
            # Turn 3 reports 1601 tokens >= 1500 soft watermark -> post-turn wait compacts!
            assert r3.compacted is True
            assert engine.compaction_count == 1

            # Next turn request must carry verbatim [GOAL_STACK], [DIALOGUE_HISTORY] (without <think>), and [ACTION_LEDGER]
            engine.step(frames[4], timestamp_s=4.0)
            req_after = mock_sgl.state.generate_requests[-1]["text"]
            assert "[GOAL_STACK]" in req_after
            assert "[DIALOGUE_HISTORY]" in req_after
            assert "<0.0 seconds> User: Open Settings" in req_after
            assert "<0.0 seconds> Assistant: <|say|>Ready to assist.<|/say|>" in req_after
            assert "<0.5 seconds> User: Check Wi-Fi name" in req_after
            assert "<think>" not in req_after.split("[DIALOGUE_HISTORY]")[1].split("[/DIALOGUE_HISTORY]")[0]
            assert "[ACTION_LEDGER]" in req_after


def test_sglang_engine_openai_mode_and_older_models_endpoint() -> None:
    responses = [
        {
            "text": "<|act|>click(250,750)",
            "meta_info": {"finish_reason": {"type": "stop", "matched": "<|/act|>"}},
        }
    ]
    with _MockSGLangServer(responses, model_info_404=True) as mock_sgl:
        cfg = SGLangConfig(
            base_url=mock_sgl.base_url,
            api_mode="openai",
            mode="video",
            grid_hw=(4, 8),
        )
        with SGLangSessionEngine(cfg) as engine:
            info = engine.get_model_info()
            assert "data" in info
            assert engine.model_family == "qwen4"  # detected from "SkyDuplex-Qwen4-Mock"
            engine.start_session(goal="Detect button")
            res = engine.step(_solid_img((90, 90, 90)), timestamp_s=0.0)
            assert res.mode == "act"
            assert res.action is not None
            assert res.action.x == pytest.approx(0.25, abs=1e-3)
            assert res.action.y == pytest.approx(0.75, abs=1e-3)
            assert len(mock_sgl.state.openai_requests) == 1
            assert mock_sgl.state.openai_requests[0]["model"] == "SkyDuplex/SkyDuplex-Qwen4-Mock"


def test_ws_server_sglang_engine_e2e_localhost() -> None:
    responses = [
        {
            "text": "<think>Click button.</think><|act|>click(500,500)",
            "meta_info": {
                "prompt_tokens": 900,
                "completion_tokens": 12,
                "finish_reason": {"type": "stop", "matched": "<|/act|>"},
            },
        },
        {
            "text": "",
            "meta_info": {
                "prompt_tokens": 920,
                "completion_tokens": 1,
                "finish_reason": {"type": "stop", "matched": "<|wait|>"},
            },
        },
    ]
    frame_a = _solid_img((20, 40, 60), size=(256, 128))
    frame_b = _solid_img((220, 220, 220), size=(256, 128))
    b64_a = encode_frame_jpeg_b64(frame_a)
    b64_b = encode_frame_jpeg_b64(frame_b)

    with _MockSGLangServer(responses) as mock_sgl:
        async def _run() -> None:
            cfg = ServerConfig(
                host="127.0.0.1",
                port=0,
                engine="sglang",
                sglang_url=mock_sgl.base_url,
                sglang_api_mode="generate",
            )
            server = SkyDuplexWSServer(cfg)
            async with server:
                port = server.bound_port
                code, health = await asyncio.to_thread(
                    _http_get_json_loopback, f"http://127.0.0.1:{port}/health"
                )
                assert code == 200 and health["engine"] == "sglang"

                async with stdlib_ws_connect(f"ws://127.0.0.1:{port}/ws") as ws:
                    await ws.send(
                        encode_message(
                            SessionStartMessage(goal="Click center", mode="gui", grid_hw=[4, 8])
                        )
                    )
                    ready = decode_message(await ws.recv())
                    assert isinstance(ready, SessionReadyMessage)
                    assert ready.engine == "sglang"
                    assert ready.grid_hw == [4, 8]
                    assert ready.recommended_size == [256, 128]
                    orig_sid = ready.session_id

                    # Frame 1 -> action turn
                    await ws.send(encode_message(FrameMessage(seq=1, timestamp_s=0.0, data_b64=b64_a)))
                    tokens: List[TokenMessage] = []
                    while True:
                        m = decode_message(await ws.recv())
                        if isinstance(m, TokenMessage):
                            tokens.append(m)
                        else:
                            turn1 = m
                            break
                    assert len(tokens) >= 1
                    assert isinstance(turn1, TurnMessage)
                    assert turn1.mode == "act"
                    assert turn1.action is not None
                    assert turn1.action_seq == 1
                    assert turn1.needs_fresh_frame is True

                    # Fresh frame shifted -> rejected
                    await ws.send(
                        encode_message(
                            FreshFrameMessage(action_seq=1, timestamp_s=0.02, data_b64=b64_b)
                        )
                    )
                    gd = decode_message(await ws.recv())
                    assert isinstance(gd, GuardDecisionMessage)
                    assert gd.dispatched is False
                    assert gd.status == "rejected: target_changed"

                    # Frame 2 (same as fresh frame b -> clean gate heartbeat skip!)
                    await ws.send(encode_message(FrameMessage(seq=2, timestamp_s=0.3, data_b64=b64_b)))
                    while True:
                        m = decode_message(await ws.recv())
                        if isinstance(m, TurnMessage):
                            turn2 = m
                            break
                    assert turn2.mode == "wait"
                    assert turn2.vis_tokens_fed == 0
                    assert mock_sgl.state.generate_requests[0]["session_id"] == orig_sid
                    assert mock_sgl.state.generate_requests[1]["session_id"] == orig_sid

                    # Manual compact rotates session_id
                    await ws.send(encode_message(ControlMessage(cmd="compact")))
                    st_c = decode_message(await ws.recv())
                    assert isinstance(st_c, StatusMessage)
                    assert st_c.state == "compacted"
                    assert st_c.compaction_count == 1
                    assert orig_sid not in st_c.message

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Auth rejection & acceptance tests (`api_key`)
# ---------------------------------------------------------------------------


def test_ws_server_api_key_auth() -> None:
    secret = "test-skyduplex-token-999"

    async def _run() -> None:
        cfg = ServerConfig(
            host="127.0.0.1",
            port=0,
            engine="sglang",
            api_key=secret,
        )
        server = SkyDuplexWSServer(cfg)
        async with server:
            port = server.bound_port

            # 1. Missing auth -> HTTP 401
            with pytest.raises(WSHandshakeError) as exc_missing:
                async with stdlib_ws_connect(f"ws://127.0.0.1:{port}/ws"):
                    pass
            assert exc_missing.value.status_code == 401

            # 2. Wrong Bearer token -> HTTP 401
            with pytest.raises(WSHandshakeError) as exc_wrong:
                async with stdlib_ws_connect(
                    f"ws://127.0.0.1:{port}/ws",
                    headers={"Authorization": "Bearer wrong-key"},
                ):
                    pass
            assert exc_wrong.value.status_code == 401

            # 3. Valid Bearer header -> accepted!
            async with stdlib_ws_connect(
                f"ws://127.0.0.1:{port}/ws",
                headers={"Authorization": f"Bearer {secret}"},
            ) as ws:
                await ws.send(encode_message(PingMessage(t=1.0)))
                pong = decode_message(await ws.recv())
                assert isinstance(pong, PongMessage) and pong.t == pytest.approx(1.0)

            # 4. Valid ?token= query param -> accepted!
            async with stdlib_ws_connect(f"ws://127.0.0.1:{port}/ws?token={secret}") as ws:
                await ws.send(encode_message(PingMessage(t=2.0)))
                pong = decode_message(await ws.recv())
                assert isinstance(pong, PongMessage) and pong.t == pytest.approx(2.0)

            # 5. GET /health remains 200 OK
            code, health = await asyncio.to_thread(
                _http_get_json_loopback, f"http://127.0.0.1:{port}/health"
            )
            assert code == 200 and health["status"] == "ok"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. CLI parser & OSS hygiene checks
# ---------------------------------------------------------------------------


def test_ws_server_errors_reset_and_large_frames() -> None:
    """Verify protocol error handling, session_not_started, reset, and >65KB RFC 6455 payloads."""
    agent = _make_mock_transformers_agent(turns_text=["<|wait|>", "<|wait|>"])
    # Create a noisy high-res frame whose base64 JPEG exceeds 65,536 bytes (exercises 64-bit WS length)
    large_b64 = encode_frame_jpeg_b64(_patterned_img(seed=123, size=(512, 320)), quality=95)
    assert len(large_b64) > 65536

    async def _run() -> None:
        cfg = ServerConfig(host="127.0.0.1", port=0, engine="transformers", transport="stdlib")
        server = SkyDuplexWSServer(cfg, agent=agent)
        async with server:
            async with stdlib_ws_connect(f"ws://127.0.0.1:{server.bound_port}/ws") as ws:
                # 1. Invalid JSON -> ErrorMessage(code="protocol_error") without dropping connection
                await ws.send("{not valid json")
                err1 = decode_message(await ws.recv())
                assert isinstance(err1, ErrorMessage) and err1.code == "protocol_error"

                # 2. Frame before session_start -> ErrorMessage(code="session_not_started")
                await ws.send(encode_message(FrameMessage(seq=1, timestamp_s=0.0, data_b64=large_b64)))
                err2 = decode_message(await ws.recv())
                assert isinstance(err2, ErrorMessage) and err2.code == "session_not_started"

                # 3. Start session & send >65KB frame over stdlib RFC 6455 socket
                await ws.send(encode_message(SessionStartMessage(goal="Big frame", mode="gui", grid_hw=[4, 8])))
                ready = decode_message(await ws.recv())
                assert isinstance(ready, SessionReadyMessage)

                await ws.send(encode_message(FrameMessage(seq=1, timestamp_s=0.0, data_b64=large_b64)))
                while True:
                    m = decode_message(await ws.recv())
                    if isinstance(m, TurnMessage):
                        assert m.mode == "wait"
                        break

                # 4. Unknown action_seq on fresh_frame -> ErrorMessage(code="unknown_action_seq")
                await ws.send(
                    encode_message(FreshFrameMessage(action_seq=999, timestamp_s=0.1, data_b64=large_b64))
                )
                err3 = decode_message(await ws.recv())
                assert isinstance(err3, ErrorMessage) and err3.code == "unknown_action_seq"

                # 5. control(reset) -> StatusMessage(state="reset")
                await ws.send(encode_message(ControlMessage(cmd="reset")))
                st = decode_message(await ws.recv())
                assert isinstance(st, StatusMessage) and st.state == "reset"

    asyncio.run(_run())


def test_server_cli_parser_and_hygiene() -> None:
    parser = build_arg_parser()
    ns = parser.parse_args(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--engine",
            "sglang",
            "--sglang-url",
            "http://127.0.0.1:30000",
            "--sglang-api-mode",
            "openai",
            "--api-key",
            "k123",
            "--effort",
            "low",
            "--mode",
            "video",
        ]
    )
    assert ns.host == "127.0.0.1"
    assert ns.port == 9000
    assert ns.engine == "sglang"
    assert ns.sglang_api_mode == "openai"
    assert ns.api_key == "k123"
    assert ns.reasoning_effort == "low"
    assert ns.default_mode == "video"

    # Hygiene check: ensure zero absolute cluster paths leaked into any server module
    forbidden = ("/cluster-" + "home/", "/oss" + "/")
    owned = [
        REPO_ROOT / "src/skydive/server/__init__.py",
        REPO_ROOT / "src/skydive/server/protocol.py",
        REPO_ROOT / "src/skydive/server/sglang_engine.py",
        REPO_ROOT / "src/skydive/server/ws_server.py",
    ]
    for path in owned:
        text = path.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Forbidden path {bad!r} found in {path.name}"
