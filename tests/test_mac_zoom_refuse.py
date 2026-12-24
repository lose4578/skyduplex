"""End-to-end tests for Option A Active Zoom, Refuse, Retina HD cropping, WS zoom_crop, and LlamaCpp native zoom."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest
import torch

from skydive.mac.backends import (
    BackendGuardResult,
    BackendTurn,
    LocalGGUFBackend,
    MacAgentBackend,
    WebSocketBackend,
)
from skydive.mac.capture import DEFAULT_ZOOM_SIZE, MacScreenCapturer, crop_norm_bbox
from skydive.mac.client import MacClientConfig, MacDesktopAgent
from skydive.mac.input_control import MacInputController
from skydive.mac.llamacpp_native import LlamaCppSessionRunner, LlamaPositionTracker
from skydive.mac.permissions import DisplayInfo, PermissionStatus
from skydive.mac.recorder import classify_outcome, describe_action
from skydive.mac.visualizer import COLORS, OUTCOME_TEXT
from skydive.protocol.ir import ActionStep, ActionType, map_zoom_to_global, parse_action_text
from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, bind_protocol_tokens
from skydive.runner.stateful_runner import RunnerConfig
from skydive.server.protocol import ZoomCropMessage, decode_message, encode_message
from skydive.server.ws_server import ServerConfig, SkyDuplexWSServer


def _make_retina_quadrant_image(width: int = 2880, height: int = 1800) -> Image.Image:
    """Create a 2x Retina image with distinct colors in each quadrant to verify lossless HD cropping."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height // 2, : width // 2] = (220, 40, 40)  # top-left red
    arr[: height // 2, width // 2 :] = (40, 220, 40)  # top-right green
    arr[height // 2 :, : width // 2] = (40, 40, 220)  # bottom-left blue
    arr[height // 2 :, width // 2 :] = (230, 220, 50)  # bottom-right yellow
    return Image.fromarray(arr, mode="RGB")


def test_ir_zoom_refuse_and_crop_norm_bbox_retina() -> None:
    z = parse_action_text("<|act|>zoom(200,300,600,700)<|/act|>")
    assert z.action_type == ActionType.ZOOM.value
    assert z.bbox == pytest.approx((0.2, 0.3, 0.6, 0.7))

    zc = parse_action_text("<|act|>zoom_click(500,250)<|/act|>")
    assert zc.action_type == ActionType.ZOOM_CLICK.value
    gx, gy = map_zoom_to_global(zc.x, zc.y, z.bbox, local_scale=1.0)
    assert gx == pytest.approx(0.4)
    assert gy == pytest.approx(0.4)

    ref = parse_action_text("<|act|>refuse(target_not_found)<|/act|>")
    assert ref.action_type == ActionType.REFUSE.value
    assert ref.params.get("reason") == "target_not_found"

    # Retina 2880x1800 raw frame -> bottom-right yellow quadrant crop stays pure yellow
    # with native 16:10 aspect ratio preserved (128x32-aligned, 448..880 merged tokens, NOT squished 512x512!)
    retina = _make_retina_quadrant_image(2880, 1800)
    crop = crop_norm_bbox(retina, (0.55, 0.55, 0.95, 0.95), target_size=DEFAULT_ZOOM_SIZE)
    assert crop.width % 128 == 0 and crop.height % 32 == 0
    assert 448 <= (crop.width // 32) * (crop.height // 32) <= 1024
    assert abs((crop.width / crop.height) - (2880 / 1800)) < 0.2
    mean_rgb = np.asarray(crop).mean(axis=(0, 1))
    assert mean_rgb[0] > 210 and mean_rgb[1] > 200 and mean_rgb[2] < 70


def test_capturer_retains_native_retina_raw_frame() -> None:
    retina = _make_retina_quadrant_image(2880, 1800)
    cap = MacScreenCapturer.__new__(MacScreenCapturer)
    cap.target_size = (1280, 704)
    cap.last_raw_image = None
    cap.capture_raw = lambda: retina  # type: ignore[method-assign]

    grid_frame = cap.capture_frame()
    assert grid_frame.size == (1280, 704)
    assert cap.last_raw_image is retina
    assert cap.last_raw_image.size == (2880, 1800)

    crop = cap.crop_last_raw((0.05, 0.05, 0.45, 0.45))
    assert crop.width % 128 == 0 and crop.height % 32 == 0
    assert 448 <= (crop.width // 32) * (crop.height // 32) <= 1024
    assert np.asarray(crop).mean(axis=(0, 1))[0] > 200  # top-left red


def test_mac_desktop_agent_zoom_to_click_and_refuse_loop() -> None:
    retina = _make_retina_quadrant_image(2880, 1800)
    display = DisplayInfo(
        display_id=1,
        origin_x_pt=0.0,
        origin_y_pt=0.0,
        width_pt=1440.0,
        height_pt=900.0,
        pixel_width=2880,
        pixel_height=1800,
        scale_factor=2.0,
        is_main=True,
    )

    class _FakeCapturer:
        def __init__(self) -> None:
            self.last_raw_image: Optional[Image.Image] = None

        def capture_frame(self, *, target_size: Tuple[int, int] = (1280, 704)) -> Image.Image:
            self.last_raw_image = retina
            return retina.resize(target_size)

        def crop_last_raw(
            self,
            bbox: Tuple[float, float, float, float],
            *,
            fallback_image: Optional[Image.Image] = None,
            target_size: Optional[Tuple[int, int]] = DEFAULT_ZOOM_SIZE,
        ) -> Image.Image:
            return crop_norm_bbox(self.last_raw_image or fallback_image, bbox, target_size=target_size)

    class _FakeZoomBackend(MacAgentBackend):
        def __init__(self) -> None:
            self.zoom_crops: List[Tuple[Tuple[float, float, float, float], Tuple[int, int]]] = []
            self.verified_actions: List[ActionStep] = []
            self.step_count = 0

        def connect(self, goal: Optional[str], mode: str = "gui", screen_info=None, reasoning_effort=None):
            return {"ok": True}

        def step_frame(self, image, timestamp_s, *, force_keyframe=False, on_token=None):
            self.step_count += 1
            if self.step_count == 1:
                act = parse_action_text("<|act|>zoom(200,300,600,700)<|/act|>")
                return BackendTurn(
                    timestamp_s=timestamp_s,
                    mode="act",
                    stop_reason="act_closed",
                    think="Need closer view",
                    text="zoom(200,300,600,700)",
                    raw_text="<|act|>zoom(200,300,600,700)<|/act|>",
                    action=act,
                    action_text="zoom(200,300,600,700)",
                    action_seq=1,
                    needs_fresh_frame=False,
                    compacted=False,
                    vis_tokens_fed=880,
                    vis_tokens_dense=880,
                    kv_len=900,
                    decode_ms=10.0,
                    next_wait_sec=0.25,
                )
            act = parse_action_text("<|act|>refuse(target_not_found)<|/act|>")
            return BackendTurn(
                timestamp_s=timestamp_s,
                mode="act",
                stop_reason="act_closed",
                think="",
                text="refuse(target_not_found)",
                raw_text="<|act|>refuse(target_not_found)<|/act|>",
                action=act,
                action_text="refuse(target_not_found)",
                action_seq=3,
                needs_fresh_frame=False,
                compacted=False,
                vis_tokens_fed=0,
                vis_tokens_dense=880,
                kv_len=1200,
                decode_ms=5.0,
                next_wait_sec=0.25,
            )

        def step_zoom(self, bbox, crop_image, timestamp_s, *, ack_id=None, on_token=None):
            self.zoom_crops.append((tuple(bbox), crop_image.size))
            # Return raw zoom_click(500,250) to also test client-side fallback linear remap!
            act = parse_action_text("<|act|>zoom_click(500,250)<|/act|>")
            return BackendTurn(
                timestamp_s=timestamp_s,
                mode="act",
                stop_reason="act_closed",
                think="Found tiny icon",
                text="zoom_click(500,250)",
                raw_text="<|act|>zoom_click(500,250)<|/act|>",
                action=act,
                action_text="zoom_click(500,250)",
                action_seq=2,
                needs_fresh_frame=True,
                compacted=False,
                vis_tokens_fed=256,
                vis_tokens_dense=256,
                kv_len=1160,
                decode_ms=8.0,
                next_wait_sec=0.25,
            )

        def verify_action(self, action, action_seq, pre_image, fresh_image, timestamp_s, *, user_input_pending=False):
            self.verified_actions.append(action)
            return BackendGuardResult(ack_id=action_seq, status="dispatched", dispatched=True, max_target_cos_dist=0.0)

        def send_user_input(self, text, timestamp_s):
            pass

        def report_action_result(self, action_seq, timestamp_s, dispatched, error=None):
            pass

        def compact(self):
            pass

        def close(self):
            pass

    observed: List[Any] = []

    class _Obs:
        def on_tick(self, ev: Any) -> None:
            observed.append(ev)

    backend = _FakeZoomBackend()
    ctrl = MacInputController(display=display, dry_run=True)
    agent = MacDesktopAgent(
        MacClientConfig(dry_run=True, fresh_frame_delay_s=0.0, enable_global_hotkey_monitor=False),
        backend=backend,
        capturer=_FakeCapturer(),
        controller=ctrl,
        permission_checker=lambda prompt=False: PermissionStatus(
            platform="linux", screen_recording=True, accessibility=True, input_monitoring=True, displays=[display]
        ),
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
        observers=[_Obs()],
    )

    # Tick 0: zoom(200,300,600,700) -> HD crop -> zoom_click(500,250) -> remapped click(0.4, 0.4) -> logical (576, 360)
    tel0 = agent.run_tick(0, 0.0)
    assert len(backend.zoom_crops) == 1
    assert backend.zoom_crops[0][0] == pytest.approx((0.2, 0.3, 0.6, 0.7))
    zw, zh = backend.zoom_crops[0][1]
    assert zw % 128 == 0 and zh % 32 == 0 and 448 <= (zw // 32) * (zh // 32) <= 1024
    assert len(backend.verified_actions) == 1
    mapped_act = backend.verified_actions[0]
    assert mapped_act.action_type == ActionType.CLICK.value
    assert mapped_act.x == pytest.approx(0.4)
    assert mapped_act.y == pytest.approx(0.4)
    assert tel0.logical_point == pytest.approx((576.0, 360.0))
    assert len(observed) == 2  # zoom event + mapped click event
    assert classify_outcome("zoom", "zoom_ready", True, True) == "zoom"

    # Tick 1: refuse(target_not_found) -> clean termination without error
    tel1 = agent.run_tick(1, 1.0)
    assert agent._terminated is True
    assert tel1.guard_status == "refuse"
    assert classify_outcome("refuse", "refuse", False, True) == "refuse"
    assert "zoom" in COLORS and "refuse" in COLORS
    assert "zoom" in OUTCOME_TEXT and "refuse" in OUTCOME_TEXT
    desc = describe_action(parse_action_text("<|act|>zoom(200,300,600,700)<|/act|>"), display)
    assert desc is not None and desc["kind"] == "zoom" and desc["norm_bbox"] == pytest.approx([0.2, 0.3, 0.6, 0.7])


def test_local_gguf_backend_zoom_preserves_gate_and_remaps_click() -> None:
    calls: List[dict] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            body = {"status": "ok"} if self.path == "/health" else {"media_marker": "<__img__>"}
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/tokenize":
                # The sleep-token lookup is not a model turn.
                raw = json.dumps({"tokens": [123]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            assert self.path == "/completion"
            calls.append(payload)
            if len(calls) == 1:
                content, stop = "<|act|>zoom(200,400,600,800)", "<|/act|>"
            else:
                content, stop = "<|act|>zoom_click(250,500)", "<|/act|>"
            raw = json.dumps(
                {"content": content, "stopping_word": stop, "tokens_evaluated": 900, "tokens_predicted": 12}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        b = LocalGGUFBackend(llama_url=f"http://127.0.0.1:{port}", target_size=(1280, 704))
        b.connect(goal="Click tiny icon", mode="gui")
        img = _make_retina_quadrant_image(1280, 704)
        t1 = b.step_frame(img, timestamp_s=0.0)
        assert t1.action is not None and t1.action.action_type == ActionType.ZOOM.value
        assert t1.needs_fresh_frame is False
        belief_before = b.gate.belief_ref.copy()

        crop = crop_norm_bbox(img, t1.action.bbox, target_size=DEFAULT_ZOOM_SIZE)
        t2 = b.step_zoom(t1.action.bbox, crop, timestamp_s=0.05)
        # Gate belief_ref MUST NOT be mutated by zoom crop!
        assert np.array_equal(b.gate.belief_ref, belief_before)
        assert "[ack #1: zoom_ready bbox=(200,400,600,800)]<__img__>" in calls[1]["prompt"]["prompt_string"]
        assert t2.action is not None
        assert t2.action.action_type == ActionType.CLICK.value
        assert t2.action.x == pytest.approx(0.3)  # 0.2 + 0.25 * (0.6 - 0.2)
        assert t2.action.y == pytest.approx(0.6)  # 0.4 + 0.50 * (0.8 - 0.4)
        b.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_ws_protocol_and_server_zoom_crop_roundtrip() -> None:
    # 1. Wire encode/decode roundtrip for ZoomCropMessage
    zm = ZoomCropMessage(seq=4, timestamp_s=1.25, bbox=[0.2, 0.3, 0.6, 0.7], data_b64="AAAA", ack_id=2)
    dec = decode_message(encode_message(zm))
    assert isinstance(dec, ZoomCropMessage)
    assert dec.bbox == pytest.approx([0.2, 0.3, 0.6, 0.7])
    assert dec.ack_id == 2

    # 2. Live WebSocketBackend <-> SkyDuplexWSServer zoom_crop roundtrip
    class _FakeSession:
        def __init__(self) -> None:
            self.cum_vis_fed = 0
            self.cum_vis_dense = 0
            self.kv_len = 100
            self.compaction_count = 0

        def step(self, img, timestamp_sec=0.0, **kwargs):
            self.cum_vis_fed += 880
            self.cum_vis_dense += 880
            return type(
                "R",
                (),
                {
                    "timestamp_sec": timestamp_sec,
                    "mode": "act",
                    "stop_reason": "act_closed",
                    "think": "",
                    "text": "zoom(200,300,600,700)",
                    "raw_text": "<|act|>zoom(200,300,600,700)<|/act|>",
                    "action": parse_action_text("<|act|>zoom(200,300,600,700)<|/act|>"),
                    "action_text": "zoom(200,300,600,700)",
                    "compacted": False,
                    "kv_len": 900,
                    "decode_ms": 5.0,
                    "compaction_ms": 0.0,
                    "next_wait_sec": 0.25,
                },
            )()

        def step_zoom(self, bbox, crop_img, timestamp_sec=0.0, ack_id=None, on_token=None):
            assert crop_img.width % 128 == 0 and crop_img.height % 32 == 0
            assert 448 <= (crop_img.width // 32) * (crop_img.height // 32) <= 1024
            self.cum_vis_fed += (crop_img.width // 32) * (crop_img.height // 32)
            gx, gy = map_zoom_to_global(500, 500, bbox)
            return type(
                "R",
                (),
                {
                    "timestamp_sec": timestamp_sec,
                    "mode": "act",
                    "stop_reason": "act_closed",
                    "think": "",
                    "text": "zoom_click(500,500)",
                    "raw_text": "<|act|>zoom_click(500,500)<|/act|>",
                    "action": ActionStep(action_type=ActionType.CLICK.value, x=gx, y=gy),
                    "action_text": "zoom_click(500,500)",
                    "compacted": False,
                    "kv_len": 1180,
                    "decode_ms": 4.0,
                    "compaction_ms": 0.0,
                    "next_wait_sec": 0.25,
                },
            )()

    async def _run_server_and_client() -> None:
        server = SkyDuplexWSServer(
            ServerConfig(engine="transformers", host="127.0.0.1", port=0, transport="stdlib"),
            session_factory=lambda **kw: _FakeSession(),
        )
        async with server:
            url = f"ws://127.0.0.1:{server.bound_port}/ws"

            def _client() -> None:
                wb = WebSocketBackend(url=url, target_size=(1280, 704))
                wb.connect(goal="Click small icon", mode="gui")
                img = _make_retina_quadrant_image(1280, 704)
                t1 = wb.step_frame(img, timestamp_s=0.0)
                assert t1.action is not None and t1.action.action_type == ActionType.ZOOM.value
                assert t1.needs_fresh_frame is False
                crop = crop_norm_bbox(img, t1.action.bbox, target_size=DEFAULT_ZOOM_SIZE)
                t2 = wb.step_zoom(t1.action.bbox, crop, timestamp_s=0.02, ack_id=t1.action_seq)
                assert t2.action is not None and t2.action.action_type == ActionType.CLICK.value
                assert t2.action.x == pytest.approx(0.4)
                assert t2.action.y == pytest.approx(0.5)
                assert t2.needs_fresh_frame is True
                wb.close()

            await asyncio.to_thread(_client)

    asyncio.run(_run_server_and_client())


def test_llamacpp_native_runner_ingest_zoom_observation_and_mrope_strict_order() -> None:
    """Verify LlamaCppSessionRunner + LlamaPositionTracker handle <|image_pad|> zoom ticks with 0 M-RoPE errors."""

    class _MiniTok:
        def __init__(self) -> None:
            self._s2i = {
                "<|vision_start|>": 248053,
                "<|vision_end|>": 248054,
                "<|image_pad|>": IMAGE_TOKEN_ID,
                "<|video_pad|>": VIDEO_TOKEN_ID,
                "<|im_end|>": 248046,
                " ": 220,
            }
            for i, tok in enumerate(
                ("<|say|>", "<|/say|>", "<|act|>", "<|/act|>", "<note>", "</note>", "<|wait|>", "<|sleep|>")
            ):
                self._s2i[tok] = 248077 + i
            self._i2s = {v: k for k, v in self._s2i.items()}

        def get_vocab(self):
            return dict(self._s2i)

        def __len__(self):
            return 248320

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [10 + (ord(c) % 100) for c in text] or [220]

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "".join(self._i2s.get(int(i), "x") for i in ids)

        def convert_ids_to_tokens(self, tid: int) -> str:
            return self._i2s.get(int(tid), "")

    class _FakeEngine:
        def __init__(self) -> None:
            self.tracker = LlamaPositionTracker()
            self.chunks: List[Tuple[int, int]] = []

        def reset(self) -> None:
            self.tracker.reset()

        def forward(self, token_ids, position_ids_4l, visual_embeds=None, **kw) -> np.ndarray:
            plan = self.tracker.plan(token_ids, position_ids_4l, **kw)
            self.chunks.append((plan.num_tokens, plan.num_embd))
            if visual_embeds is not None:
                assert visual_embeds.shape[0] == plan.num_embd
            return np.zeros((248320,), dtype=np.float32)

    tok = _MiniTok()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    eng = _FakeEngine()
    runner = LlamaCppSessionRunner(
        engine=eng,
        tokenizer=tok,
        protocol_tokens=pt,
        config=RunnerConfig(grid_hw=(2, 4)),
    )
    runner.start_session(timestamp_sec=0.0, user_goal="Click tiny icon")
    kf_emb = torch.zeros((2, 4, 16), dtype=torch.float32)
    runner.ingest_frame_embeds(kf_emb, timestamp_sec=0.0, force_keyframe=True)
    belief_before = runner.gate.belief_ref.clone()

    # Ingest isolated Option A zoom observation with non-16:9 grids (4:3 24x32, portrait 28x16, wide 18x48)
    # exceeding global grid_hw=(2, 4) — verifies dynamic cursor.grid_hw widening prevents M-RoPE OOB crash!
    for idx_z, (hz, wz) in enumerate(((4, 4), (6, 2), (2, 8)), start=1):
        zoom_emb = torch.ones((hz, wz, 16), dtype=torch.float32) * 0.75
        runner.ingest_zoom_observation(
            zoom_emb, bbox=(200, 400, 600, 800), timestamp_sec=0.1 * idx_z, ack_id=idx_z
        )
        assert eng.chunks[-1][1] == hz * wz
        assert runner.cursor.grid_hw == (2, 4)

    # Gate belief_ref MUST remain untouched!
    assert torch.equal(runner.gate.belief_ref, belief_before)
    # Deterministic zoom_click remap
    mapped = runner.resolve_action_to_global(parse_action_text("<|act|>zoom_click(500,250)<|/act|>"))
    assert mapped.action_type == ActionType.CLICK.value
    assert mapped.x == pytest.approx(0.4)
    assert mapped.y == pytest.approx(0.5)
    assert runner.active_zoom_bbox is None


def test_mtmd_vit_pixel_pregate_skips_static_and_jitter() -> None:
    """Verify MtmdStaticPairViT conservative pixel pre-gate skips <=2 L_inf jitter and fires on real change."""
    from skydive.mac.llamacpp_native import MtmdStaticPairViT

    class _CountingEngine:
        def __init__(self) -> None:
            self.calls = 0

        def encode_image(self, rgb: np.ndarray) -> np.ndarray:
            self.calls += 1
            return np.full((rgb.shape[0] // 32, rgb.shape[1] // 32, 8), float(self.calls), dtype=np.float32)

    eng = _CountingEngine()
    vit = MtmdStaticPairViT(eng, pixel_pregate_max_diff=2)  # type: ignore[arg-type]
    base = np.full((64, 128, 3), 100, dtype=np.uint8)
    jitter = np.full((64, 128, 3), 102, dtype=np.uint8)  # ±2px codec jitter -> skipped!
    changed = np.full((64, 128, 3), 100, dtype=np.uint8)
    changed[10, 10, 0] = 110  # real change (>2) -> runs ViT!

    e1 = vit.encode_frame(base, target_size=(128, 64))
    e2 = vit.encode_frame(jitter, target_size=(128, 64))
    assert eng.calls == 1 and vit.pregate_skips == 1 and torch.equal(e1, e2)
    e3 = vit.encode_frame(changed, target_size=(128, 64))
    assert eng.calls == 2 and not torch.equal(e1, e3)

