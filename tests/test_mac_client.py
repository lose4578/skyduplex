"""Comprehensive CPU unit & localhost integration tests for skydive.mac and skydive.export_gguf."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest

from skydive.export_gguf import (
    EXPECTED_PROTOCOL_TOKEN_IDS,
    build_gguf_commands,
    export_gguf,
    render_ollama_modelfile,
    validate_hf_dir_for_gguf,
)
from skydive.mac.backends import (
    BackendGuardResult,
    BackendTurn,
    LocalGGUFBackend,
    LocalPyTorchBackend,
    MacAgentBackend,
    OllamaBackend,
    WebSocketBackend,
)
from skydive.mac.capture import GridPixelGate, resize_to_grid
from skydive.mac.client import MacClientConfig, MacDesktopAgent
from skydive.mac.input_control import (
    MACOS_KEYCODES,
    MACOS_MODIFIER_FLAGS,
    MAX_QUARTZ_UNICODE_UTF16_UNITS,
    HumanSafetyMonitor,
    MacInputController,
    chunk_utf16_text,
    is_high_risk_action,
)
from skydive.mac.permissions import (
    DisplayInfo,
    PermissionStatus,
    check_macos_permissions,
    format_doctor_report,
)
from skydive.protocol.ir import ActionStep, ActionType
from skydive.protocol.tokens import PROTOCOL_TOKENS

REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")


# ---------------------------------------------------------------------------
# Helpers: synthetic images, fake Quartz module, mock HTTP & WS servers
# ---------------------------------------------------------------------------


def _make_solid_image(color: Tuple[int, int, int], size: Tuple[int, int] = (1280, 704)) -> Image.Image:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    return Image.fromarray(arr, mode="RGB")


def _paint_box(
    img: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
) -> Image.Image:
    arr = np.array(img, copy=True)
    arr[y0:y1, x0:x1] = color
    return Image.fromarray(arr, mode="RGB")


@dataclass
class _FakeCGEvent:
    kind: str
    ev_type: Optional[int] = None
    point: Optional[Tuple[float, float]] = None
    button: Optional[int] = None
    keycode: Optional[int] = None
    is_down: Optional[bool] = None
    click_state: Optional[int] = None
    flags: int = 0
    unicode_len: Optional[int] = None
    unicode_text: Optional[str] = None
    scroll_unit: Optional[int] = None
    scroll_dy: Optional[int] = None
    scroll_dx: Optional[int] = None


class FakeQuartz:
    """Deterministic in-memory mock of macOS PyObjC Quartz for CPU tests."""

    kCGHIDEventTap = 0
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseUp = 2
    kCGEventRightMouseDown = 3
    kCGEventRightMouseUp = 4
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDragged = 6
    kCGEventOtherMouseDown = 25
    kCGEventOtherMouseUp = 26
    kCGMouseButtonLeft = 0
    kCGMouseButtonRight = 1
    kCGMouseButtonCenter = 2
    kCGMouseEventClickState = 1
    kCGScrollEventUnitPixel = 0

    def __init__(self) -> None:
        self.posted: List[Tuple[int, _FakeCGEvent]] = []
        self.cursor_xy: Tuple[float, float] = (0.0, 0.0)

    def CGEventCreateMouseEvent(
        self,
        _src: Any,
        ev_type: int,
        point: Tuple[float, float],
        button: int,
    ) -> _FakeCGEvent:
        return _FakeCGEvent(kind="mouse", ev_type=ev_type, point=(float(point[0]), float(point[1])), button=button)

    def CGEventSetIntegerValueField(self, ev: _FakeCGEvent, field: int, val: int) -> None:
        if field == self.kCGMouseEventClickState:
            ev.click_state = int(val)

    def CGEventCreateKeyboardEvent(self, _src: Any, keycode: int, is_down: bool) -> _FakeCGEvent:
        return _FakeCGEvent(kind="key", keycode=int(keycode), is_down=bool(is_down))

    def CGEventSetFlags(self, ev: _FakeCGEvent, flags: int) -> None:
        ev.flags = int(flags)

    def CGEventKeyboardSetUnicodeString(self, ev: _FakeCGEvent, length: int, text: str) -> None:
        ev.unicode_len = int(length)
        ev.unicode_text = str(text)

    def CGEventCreateScrollWheelEvent(
        self,
        _src: Any,
        unit: int,
        _wheel_count: int,
        dy: int,
        dx: int,
    ) -> _FakeCGEvent:
        return _FakeCGEvent(kind="scroll", scroll_unit=int(unit), scroll_dy=int(dy), scroll_dx=int(dx))

    def CGEventPost(self, tap: int, ev: _FakeCGEvent) -> None:
        self.posted.append((int(tap), ev))
        if ev.point is not None:
            self.cursor_xy = ev.point

    def CGEventCreate(self, _src: Any) -> Dict[str, Any]:
        return {"loc": self.cursor_xy}

    def CGEventGetLocation(self, _ev: Any) -> Any:
        class _Pt:
            def __init__(self, x: float, y: float) -> None:
                self.x = x
                self.y = y

        return _Pt(*self.cursor_xy)


def _write_minimal_safetensors(path: Path, tensor_names: List[str]) -> None:
    """Write a valid minimal .safetensors file containing tiny float32 tensors (zero torch)."""
    header: Dict[str, Any] = {}
    offset = 0
    for name in tensor_names:
        header[name] = {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [offset, offset + 4],
        }
        offset += 4
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00" * offset)


def _create_fake_standalone_hf_dir(
    root: Path,
    *,
    include_visual: bool = True,
    include_preprocessor: bool = True,
    include_config: bool = True,
    protocol_tokens: Optional[Dict[str, int]] = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if include_config:
        (root / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_5",
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "vision_config": {"patch_size": 16},
                }
            ),
            encoding="utf-8",
        )
    if include_preprocessor:
        (root / "preprocessor_config.json").write_text(
            json.dumps({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}),
            encoding="utf-8",
        )
    tensors = ["model.language_model.embed_tokens.weight", "lm_head.weight"]
    if include_visual:
        tensors.extend(["model.visual.patch_embed.proj.weight", "model.visual.merger.ln_q.weight"])
    _write_minimal_safetensors(root / "model.safetensors", tensors)

    tok_map = EXPECTED_PROTOCOL_TOKEN_IDS if protocol_tokens is None else protocol_tokens
    (root / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [{"id": tid, "content": tok, "special": True} for tok, tid in tok_map.items()],
                "model": {"vocab": {}},
            }
        ),
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. Zero torch / zero transformers import guard (fresh subprocess)
# ---------------------------------------------------------------------------


def test_zero_torch_and_transformers_imports() -> None:
    """Importing skydive.mac and skydive.export_gguf must NEVER import torch or transformers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_SRC
    code = (
        "import sys\n"
        "import skydive.mac\n"
        "import skydive.mac.permissions\n"
        "import skydive.mac.capture\n"
        "import skydive.mac.input_control\n"
        "import skydive.mac.backends\n"
        "import skydive.mac.client\n"
        "import skydive.export_gguf\n"
        "bad = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not bad, f'Forbidden eager imports detected: {bad}'\n"
        "print('OK_ZERO_TORCH')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK_ZERO_TORCH" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Permissions, Retina DisplayInfo logical points, and Doctor report
# ---------------------------------------------------------------------------


def test_display_info_retina_logical_points_no_overshoot() -> None:
    # Main 2x Retina MacBook Pro (1512x982 logical pt, 3024x1964 physical px)
    main = DisplayInfo(
        display_id=1,
        origin_x_pt=0.0,
        origin_y_pt=0.0,
        width_pt=1512.0,
        height_pt=982.0,
        pixel_width=3024,
        pixel_height=1964,
        scale_factor=2.0,
        is_main=True,
    )
    cx, cy = main.norm_to_logical_point(0.5, 0.5)
    assert cx == pytest.approx(756.0)
    assert cy == pytest.approx(491.0)
    # Must NOT overshoot into physical pixel space (1512, 982)
    bx, by = main.norm_to_logical_point(1.0, 1.0)
    assert bx == pytest.approx(1512.0)
    assert by == pytest.approx(982.0)
    # Clamping out-of-range coordinates safely
    assert main.norm_to_logical_point(-0.2, 1.5) == pytest.approx((0.0, 982.0))

    # External display positioned to the LEFT (negative origin_x_pt)
    left_ext = DisplayInfo(
        display_id=2,
        origin_x_pt=-2560.0,
        origin_y_pt=-120.0,
        width_pt=2560.0,
        height_pt=1440.0,
        pixel_width=5120,
        pixel_height=2880,
        scale_factor=2.0,
        is_main=False,
    )
    lx, ly = left_ext.norm_to_logical_point(0.25, 0.5)
    assert lx == pytest.approx(-1920.0)
    assert ly == pytest.approx(600.0)

    # External display positioned to the RIGHT (positive origin_x_pt)
    right_ext = DisplayInfo(
        display_id=3,
        origin_x_pt=1512.0,
        origin_y_pt=100.0,
        width_pt=1920.0,
        height_pt=1080.0,
        pixel_width=3840,
        pixel_height=2160,
        scale_factor=2.0,
        is_main=False,
    )
    rx, ry = right_ext.norm_to_logical_point(0.5, 0.5)
    assert rx == pytest.approx(2472.0)
    assert ry == pytest.approx(640.0)


def test_permissions_non_macos_and_doctor_report() -> None:
    status = check_macos_permissions(prompt=False, platform_override="linux")
    assert status.platform == "linux"
    assert status.screen_recording is None
    assert status.accessibility is None
    assert status.input_monitoring is None
    report_linux = format_doctor_report(status)
    assert "linux" in report_linux
    assert "N/A (non-macOS)" in report_linux

    # Mock macOS TCC + Retina display status
    mac_status = PermissionStatus(
        platform="darwin",
        screen_recording=False,
        accessibility=True,
        input_monitoring=False,
        displays=[
            DisplayInfo(
                display_id=69733248,
                origin_x_pt=0.0,
                origin_y_pt=0.0,
                width_pt=1512.0,
                height_pt=982.0,
                pixel_width=3024,
                pixel_height=1964,
                scale_factor=2.0,
                is_main=True,
            )
        ],
        capture_backend="screencapturekit",
        input_backend="quartz",
        warnings=["Screen Recording permission is DENIED"],
    )
    report_mac = format_doctor_report(mac_status)
    assert "System Settings -> Privacy & Security -> Screen & System Audio Recording" in report_mac
    assert "System Settings -> Privacy & Security -> Accessibility" in report_mac
    assert "Terminal.app" in report_mac
    assert "1512x982 pt" in report_mac
    assert "3024x1964 px" in report_mac
    assert "2x" in report_mac


# ---------------------------------------------------------------------------
# 3. Capture resizing & pure-NumPy GridPixelGate
# ---------------------------------------------------------------------------


def test_grid_pixel_gate_clean_dirty_and_target_guard() -> None:
    gate = GridPixelGate(grid_hw=(22, 40), tau_cell_l1=0.03, tau_target_changed=0.06)

    base = _make_solid_image((30, 30, 30))
    # First frame is always a keyframe
    r1 = gate.update(base)
    assert r1.is_keyframe is True
    assert r1.is_clean is False
    assert r1.dirty_ratio == pytest.approx(1.0)

    # Identical frame -> clean (0 dirty cells -> skip vision!)
    r2 = gate.update(base)
    assert r2.is_clean is True
    assert r2.dirty_cells == []
    assert r2.dirty_ratio == 0.0

    # Modify a single 32x32 cell around (col=10, row=5) -> x in [320, 352), y in [160, 192)
    modified = _paint_box(base, 320, 160, 352, 192, (240, 240, 240))
    r3 = gate.update(modified)
    assert r3.is_clean is False
    assert r3.is_keyframe is False
    assert (5, 10) in r3.dirty_cells
    assert len(r3.dirty_cells) == 1

    # Target guard check:
    # Click at (10.5/40, 5.5/22) hits the modified box -> target_changed = True
    step_hit = ActionStep(action_type=ActionType.CLICK, x=10.5 / 40.0, y=5.5 / 22.0)
    changed_hit, drift_hit = gate.check_target_changed(base, modified, step_hit, tau=0.06)
    assert changed_hit is True
    assert drift_hit > 0.5

    # Click far away at bottom-right (0.9, 0.9) -> target_changed = False
    step_far = ActionStep(action_type=ActionType.CLICK, x=0.9, y=0.9)
    changed_far, drift_far = gate.check_target_changed(base, modified, step_far, tau=0.06)
    assert changed_far is False
    assert drift_far == pytest.approx(0.0)

    # Verify resize_to_grid enforces pure-scale 128x32
    wide_img = _make_solid_image((10, 20, 30), size=(1920, 1080))
    resized = resize_to_grid(wide_img, target_size=(1280, 704))
    assert resized.size == (1280, 704)


# ---------------------------------------------------------------------------
# 4. MacInputController with FakeQuartz & HumanSafetyMonitor
# ---------------------------------------------------------------------------


def test_mac_input_controller_quartz_events_and_dry_run() -> None:
    display = DisplayInfo(
        display_id=1,
        origin_x_pt=100.0,
        origin_y_pt=50.0,
        width_pt=1440.0,
        height_pt=900.0,
        pixel_width=2880,
        pixel_height=1800,
        scale_factor=2.0,
        is_main=True,
    )
    fq = FakeQuartz()

    # Dry-run default MUST post ZERO OS events
    dry_ctrl = MacInputController(display=display, quartz_module=fq)
    assert dry_ctrl.dry_run is True
    dry_res = dry_ctrl.execute(ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5))
    assert dry_res.dry_run is True
    assert dry_res.dispatched is False
    assert dry_res.logical_point == pytest.approx((820.0, 500.0))
    assert len(fq.posted) == 0

    # Live execution with FakeQuartz
    monitor = HumanSafetyMonitor()
    ctrl = MacInputController(
        display=display,
        dry_run=False,
        quartz_module=fq,
        safety_monitor=monitor,
        drag_steps=4,
    )

    # 1. Double-click: clickState 1 -> 2 in logical points (NOT 2x pixels!)
    fq.posted.clear()
    res = ctrl.execute(ActionStep(action_type=ActionType.DOUBLE_CLICK, x=0.5, y=0.5))
    assert res.dispatched is True
    assert res.logical_point == pytest.approx((820.0, 500.0))
    click_states = [ev.click_state for _, ev in fq.posted if ev.click_state is not None]
    assert click_states == [1, 1, 2, 2]
    assert all(ev.point == pytest.approx((820.0, 500.0)) for _, ev in fq.posted)

    # 2. Smooth drag: Move -> LeftDown -> 4x LeftDragged -> LeftUp
    fq.posted.clear()
    ctrl.execute(ActionStep(action_type=ActionType.DRAG, x=0.0, y=0.0, end_x=1.0, end_y=1.0))
    ev_types = [ev.ev_type for _, ev in fq.posted]
    assert ev_types[0] == FakeQuartz.kCGEventMouseMoved
    assert ev_types[1] == FakeQuartz.kCGEventLeftMouseDown
    assert ev_types[2:-1] == [FakeQuartz.kCGEventLeftMouseDragged] * 4
    assert ev_types[-1] == FakeQuartz.kCGEventLeftMouseUp
    assert fq.posted[-1][1].point == pytest.approx((1540.0, 950.0))

    # 3. Scroll event in pixel units
    fq.posted.clear()
    ctrl.execute(ActionStep(action_type=ActionType.SCROLL, x=0.5, y=0.5, params={"dx": 10, "dy": -240}))
    scroll_evs = [ev for _, ev in fq.posted if ev.kind == "scroll"]
    assert len(scroll_evs) == 1
    assert scroll_evs[0].scroll_unit == FakeQuartz.kCGScrollEventUnitPixel
    assert scroll_evs[0].scroll_dy == -240
    assert scroll_evs[0].scroll_dx == 10

    # 4. CJK + Emoji Unicode typing chunked <= 20 UTF-16 units per CGEvent
    fq.posted.clear()
    long_cjk_emoji = "你好世界🚀测试文本输入功能一二三四五六七八九十🎉完成SkyDuplex"
    chunks = chunk_utf16_text(long_cjk_emoji)
    assert len(chunks) >= 2
    assert all(u <= MAX_QUARTZ_UNICODE_UTF16_UNITS for _, u in chunks)
    assert "".join(c for c, _ in chunks) == long_cjk_emoji

    ctrl.execute(ActionStep(action_type=ActionType.TYPE, params={"text": long_cjk_emoji}))
    down_unicode = [ev for _, ev in fq.posted if ev.kind == "key" and ev.is_down]
    assert len(down_unicode) == len(chunks)
    assert all((ev.unicode_len or 0) <= MAX_QUARTZ_UNICODE_UTF16_UNITS for ev in down_unicode)
    assert "".join(ev.unicode_text or "" for ev in down_unicode) == long_cjk_emoji

    # 5. Hotkey cmd+shift+s sets Command | Shift flags + keycode for 's'
    fq.posted.clear()
    ctrl.execute(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "shift", "s"]}))
    assert len(fq.posted) == 2
    expected_flags = MACOS_MODIFIER_FLAGS["cmd"] | MACOS_MODIFIER_FLAGS["shift"]
    assert fq.posted[0][1].keycode == MACOS_KEYCODES["s"]
    assert fq.posted[0][1].flags == expected_flags
    assert fq.posted[0][1].is_down is True
    assert fq.posted[1][1].is_down is False


def test_human_safety_monitor_and_risky_actions() -> None:
    mon = HumanSafetyMonitor(esc_window_s=1.0, mouse_override_threshold_pt=48.0)

    # Esc presses spaced > 1.0s do NOT trigger stop
    assert mon.record_escape_press(now_s=10.0) is False
    assert mon.is_stopped is False
    assert mon.record_escape_press(now_s=11.6) is False
    assert mon.is_stopped is False

    # Esc+Esc within 1.0s triggers immediate stop
    assert mon.record_escape_press(now_s=12.2) is True
    assert mon.is_stopped is True
    assert mon.stop_reason == "esc_double_press"

    # Mouse override detection (> 48pt triggers override; <= 48pt does not)
    mon.reset()
    mon.record_synthetic_cursor(500.0, 500.0)
    assert mon.check_mouse_override(530.0, 520.0) is False  # dist = 36.05 <= 48
    assert mon.user_override_detected is False
    assert mon.check_mouse_override(560.0, 500.0) is True  # dist = 60.0 > 48
    assert mon.user_override_detected is True
    assert mon.consume_user_override() is True
    assert mon.user_override_detected is False

    # High-risk action detection
    assert is_high_risk_action(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "q"]})) is True
    assert is_high_risk_action(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["command", "w"]})) is True
    assert is_high_risk_action(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "backspace"]})) is True
    assert is_high_risk_action(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "c"]})) is False
    assert is_high_risk_action(ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)) is False
    assert is_high_risk_action(ActionStep(action_type=ActionType.TYPE, params={"text": "rm -rf /tmp/demo"})) is True


# ---------------------------------------------------------------------------
# 5. LocalGGUFBackend & OllamaBackend against real local HTTP mock servers
# ---------------------------------------------------------------------------


def _start_mock_http_server(
    handler_fn: Callable[[str, str, Dict[str, Any]], Tuple[int, Dict[str, Any]]]
) -> Tuple[HTTPServer, str, threading.Thread]:
    class _Handler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            body = json.loads(raw.decode("utf-8")) if raw else {}
            code, resp = handler_fn(method, self.path, body)
            out = json.dumps(resp).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


def test_local_gguf_backend_with_mock_llama_server() -> None:
    recorded_completions: List[Dict[str, Any]] = []
    responses = [
        # Tick 1 (changed keyframe): emit action with stripped stopping_word
        {
            "content": "<think>Click submit button</think><|act|>click(500,300)",
            "stopping_word": "<|/act|>",
            "tokens_evaluated": 920,
            "tokens_predicted": 14,
            "timings": {"predicted_ms": 18.5},
        },
        # Tick 2 (unchanged frame -> heartbeat skip): emit <|wait|>
        {
            "content": "",
            "stopping_word": "<|wait|>",
            "tokens_evaluated": 940,
            "tokens_predicted": 1,
            "timings": {"predicted_ms": 4.2},
        },
        # Tick 3 (after estimated tokens exceed 75% watermark -> 5-section compaction): emit <|say|>
        {
            "content": "<|say|>Done!",
            "stopping_word": "<|/say|>",
            "tokens_evaluated": 1100,
            "tokens_predicted": 5,
            "timings": {"predicted_ms": 7.0},
        },
    ]

    def _handler(method: str, path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/completion":
            idx = len(recorded_completions)
            recorded_completions.append(body)
            return 200, responses[min(idx, len(responses) - 1)]
        return 404, {"error": f"Unknown route {method} {path}"}

    server, base_url, thread = _start_mock_http_server(_handler)
    try:
        backend = LocalGGUFBackend(
            llama_url=base_url,
            ctx_size=2000,  # 75% soft watermark = 1500 tokens
            soft_watermark_ratio=0.75,
            tau_target_changed=0.06,
        )
        info = backend.connect(goal="Click the submit button", mode="gui")
        assert info["provider"] == "llama_cpp"

        frame1 = _make_solid_image((40, 40, 40))

        # Tick 1: first frame sends image_data with slot_id=0, cache_prompt=True
        t1 = backend.step_frame(frame1, timestamp_s=0.0)
        assert t1.mode == "act"
        assert t1.stop_reason == "act_closed"
        assert t1.think == "Click submit button"
        assert t1.action is not None
        assert t1.action.action_type == ActionType.CLICK.value
        assert t1.action.x == pytest.approx(0.5)
        assert t1.action.y == pytest.approx(0.3)
        assert t1.compacted is False
        assert t1.vis_tokens_fed == 22 * 40

        req1 = recorded_completions[0]
        assert req1["id_slot"] == 0
        assert req1["cache_prompt"] is True
        assert isinstance(req1["prompt"], dict)
        assert len(req1["prompt"]["multimodal_data"]) == 1
        assert "<__media__>" in req1["prompt"]["prompt_string"]

        # Fresh-Frame Guard: 1) approval on identical fresh frame
        g_ok = backend.verify_action(t1.action, t1.action_seq or 1, frame1, frame1, timestamp_s=0.02)
        assert g_ok.dispatched is True
        assert g_ok.status == "dispatched"

        # Fresh-Frame Guard: 2) rejection when target 3x3 neighborhood changes
        shifted = _paint_box(frame1, 600, 180, 680, 250, (250, 250, 250))
        g_rej = backend.verify_action(t1.action, (t1.action_seq or 1) + 1, frame1, shifted, timestamp_s=0.04)
        assert g_rej.dispatched is False
        assert g_rej.status == "rejected: target_changed"
        assert g_rej.max_target_cos_dist > 0.06

        # Tick 2: unchanged frame -> pure text heartbeat skip (NO new image added to multimodal_data!)
        t2 = backend.step_frame(frame1, timestamp_s=0.5)
        assert t2.mode == "wait"
        assert t2.vis_tokens_fed == 0
        assert t2.next_wait_sec == pytest.approx(0.25)
        req2 = recorded_completions[1]
        assert req2["id_slot"] == 0
        assert req2["cache_prompt"] is True
        assert isinstance(req2["prompt"], dict)
        assert len(req2["prompt"]["multimodal_data"]) == 1  # unchanged prefix image only!
        assert "<0.5 seconds>" in req2["prompt"]["prompt_string"]

        # Tick 3: push estimated tokens past 75% watermark -> triggers 5-section compaction!
        backend._estimated_tokens = 1600
        frame3 = _make_solid_image((80, 80, 120))
        t3 = backend.step_frame(frame3, timestamp_s=1.0)
        assert t3.compacted is True
        assert backend.compaction_count == 1
        assert t3.mode == "say"
        assert t3.text == "Done!"

        req3 = recorded_completions[2]
        assert isinstance(req3["prompt"], dict)
        p3 = req3["prompt"]["prompt_string"]
        assert "[GOAL_STACK]" in p3
        assert "Click the submit button" in p3
        assert "[DIALOGUE_HISTORY]" in p3
        assert "<0.0 seconds> User: Click the submit button" in p3
        assert "[ACTION_LEDGER]" in p3
        assert "[ack #1: dispatched]" in p3
        assert "[ack #2: rejected: target_changed]" in p3
        assert "<note>" in p3
        assert len(req3["prompt"]["multimodal_data"]) == 1  # reset to compacted anchor image only!
        backend.close()
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_ollama_backend_generate_and_heartbeat_skip() -> None:
    calls: List[Dict[str, Any]] = []

    def _handler(method: str, path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if method == "GET" and path == "/api/tags":
            return 200, {"models": [{"name": "skyduplex"}]}
        if method == "POST" and path == "/api/generate":
            calls.append(body)
            if len(calls) == 1:
                return 200, {
                    "response": "<|act|>click(250,750)",
                    "done_reason": "stop",
                    "prompt_eval_count": 900,
                    "eval_count": 10,
                    "eval_duration": 12_000_000,
                }
            return 200, {
                "response": "",
                "done_reason": "stop",
                "prompt_eval_count": 910,
                "eval_count": 1,
                "eval_duration": 3_000_000,
            }
        return 404, {"error": "not found"}

    server, base_url, thread = _start_mock_http_server(_handler)
    try:
        ob = OllamaBackend(model="skyduplex", ollama_url=base_url)
        ob.connect(goal="Test Ollama", mode="gui")
        img = _make_solid_image((20, 40, 60))

        t1 = ob.step_frame(img, timestamp_s=0.0)
        assert t1.action is not None
        assert t1.action.x == pytest.approx(0.25)
        assert t1.action.y == pytest.approx(0.75)
        assert calls[0]["raw"] is True
        assert calls[0]["keep_alive"] == "10m"
        assert "images" in calls[0] and len(calls[0]["images"]) == 1

        # Second identical frame skips image payload
        t2 = ob.step_frame(img, timestamp_s=0.5)
        assert t2.mode == "wait"
        assert "images" not in calls[1]
        ob.close()
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. WebSocketBackend real localhost TCP RFC 6455 handshake & wire test
# ---------------------------------------------------------------------------


def _run_tiny_rfc6455_ws_server(
    received: List[Dict[str, Any]],
    ready_evt: threading.Event,
    port_box: List[int],
    stop_evt: threading.Event,
) -> None:
    """Tiny RFC 6455 TCP echo/protocol server verifying WebSocketBackend wire messages."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(5.0)
    port_box.append(int(srv.getsockname()[1]))
    ready_evt.set()

    def _send_server_text(conn: socket.socket, obj: Dict[str, Any]) -> None:
        payload = json.dumps(obj).encode("utf-8")
        n = len(payload)
        hdr = bytearray([0x81])
        if n < 126:
            hdr.append(n)
        elif n < (1 << 16):
            hdr.append(126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(127)
            hdr.extend(struct.pack("!Q", n))
        conn.sendall(bytes(hdr) + payload)

    def _recv_exact(conn: socket.socket, buf: bytearray, n: int) -> bytes:
        while len(buf) < n:
            chunk = conn.recv(4096)
            if not chunk:
                raise EOFError
            buf.extend(chunk)
        out = bytes(buf[:n])
        del buf[:n]
        return out

    try:
        conn, _ = srv.accept()
        conn.settimeout(5.0)
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            buf.extend(conn.recv(4096))
        idx = buf.find(b"\r\n\r\n")
        hdr_text = bytes(buf[:idx]).decode("iso-8859-1")
        del buf[: idx + 4]

        ws_key = ""
        for line in hdr_text.split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                ws_key = line.split(":", 1)[1].strip()
        accept = base64.b64encode(
            hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        conn.sendall(
            (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
        )

        while not stop_evt.is_set():
            try:
                b1, b2 = _recv_exact(conn, buf, 2)
            except (EOFError, OSError):
                break
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", _recv_exact(conn, buf, 2))[0]
            elif length == 127:
                length = struct.unpack("!Q", _recv_exact(conn, buf, 8))[0]
            mask = _recv_exact(conn, buf, 4) if masked else b""
            payload = _recv_exact(conn, buf, length)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x8:
                break
            msg = json.loads(payload.decode("utf-8"))
            received.append(msg)
            mtype = msg.get("type")
            if mtype == "session_start":
                _send_server_text(
                    conn,
                    {
                        "type": "session_ready",
                        "session_id": "sess-1",
                        "engine": "transformers",
                        "model_family": "qwen3_5",
                        "grid_hw": [22, 40],
                        "recommended_size": [1280, 704],
                        "protocol_version": 1,
                    },
                )
            elif mtype == "frame":
                _send_server_text(conn, {"type": "token", "seq": msg["seq"], "piece": "<|act|>", "mode": "act"})
                _send_server_text(
                    conn,
                    {
                        "type": "turn",
                        "seq": msg["seq"],
                        "timestamp_s": msg["timestamp_s"],
                        "mode": "act",
                        "stop_reason": "act_closed",
                        "think": "click ok",
                        "text": "click(500,500)",
                        "raw_text": "<|act|>click(500,500)<|/act|>",
                        "action": ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5).to_dict(),
                        "action_text": "click(500,500)",
                        "action_seq": 1,
                        "needs_fresh_frame": True,
                        "compacted": False,
                        "vis_tokens_fed": 880,
                        "vis_tokens_dense": 880,
                        "kv_len": 950,
                        "decode_ms": 12.3,
                        "compaction_ms": 0.0,
                        "next_wait_sec": 0.25,
                    },
                )
            elif mtype == "fresh_frame":
                _send_server_text(
                    conn,
                    {
                        "type": "guard_decision",
                        "action_seq": msg["action_seq"],
                        "ack_id": 1,
                        "status": "dispatched",
                        "dispatched": True,
                        "max_target_cos_dist": 0.002,
                    },
                )
            elif mtype == "ping":
                _send_server_text(conn, {"type": "pong", "t": msg["t"]})
            elif mtype == "control" and msg.get("cmd") == "stop":
                break
        conn.close()
    finally:
        srv.close()


def test_websocket_backend_stdlib_rfc6455_roundtrip() -> None:
    received: List[Dict[str, Any]] = []
    ready_evt = threading.Event()
    stop_evt = threading.Event()
    port_box: List[int] = []

    t = threading.Thread(
        target=_run_tiny_rfc6455_ws_server,
        args=(received, ready_evt, port_box, stop_evt),
        daemon=True,
    )
    t.start()
    assert ready_evt.wait(timeout=3.0)

    ws = WebSocketBackend(
        url=f"ws://127.0.0.1:{port_box[0]}/ws",
        api_key="test-token",
        prefer_stdlib_ws=True,
    )
    try:
        ready = ws.connect(goal="Click OK", mode="gui", screen_info={"width_pt": 1440})
        assert ready["session_id"] == "sess-1"

        tokens_seen: List[Tuple[str, str]] = []
        img = _make_solid_image((12, 34, 56))
        turn = ws.step_frame(img, timestamp_s=0.0, on_token=lambda p, m: tokens_seen.append((p, m)))
        assert tokens_seen == [("<|act|>", "act")]
        assert turn.action is not None
        assert turn.action.x == pytest.approx(0.5)
        assert turn.kv_len == 950

        gdec = ws.verify_action(turn.action, 1, img, img, timestamp_s=0.02)
        assert gdec.dispatched is True
        assert gdec.ack_id == 1

        ws.report_action_result(1, 0.03, dispatched=True, error=None)
        ws.send_user_input("Now close the dialog", 0.1)
        rtt = ws.ping()
        assert rtt >= 0.0
    finally:
        ws.close()
        stop_evt.set()
        t.join(timeout=3.0)

    msg_types = [m["type"] for m in received]
    assert msg_types[:6] == [
        "session_start",
        "frame",
        "fresh_frame",
        "action_result",
        "user_input",
        "ping",
    ]


# ---------------------------------------------------------------------------
# 7. MacDesktopAgent end-to-end step loop (mock capturer + mock backend + FakeQuartz)
# ---------------------------------------------------------------------------


class _MockCapturer:
    def __init__(self, frames: List[Image.Image]) -> None:
        self.frames = frames
        self.idx = 0
        self.closed = False

    def capture_frame(self, *, target_size: Tuple[int, int] = (1280, 704)) -> Image.Image:
        img = self.frames[min(self.idx, len(self.frames) - 1)]
        self.idx += 1
        return resize_to_grid(img, target_size=target_size)

    def close(self) -> None:
        self.closed = True


class _MockBackend(MacAgentBackend):
    def __init__(self, turns: List[BackendTurn], guard_decisions: List[BackendGuardResult]) -> None:
        self.turns = turns
        self.guard_decisions = guard_decisions
        self.turn_idx = 0
        self.guard_idx = 0
        self.connected_goal: Optional[str] = None
        self.action_results: List[Dict[str, Any]] = []
        self.closed = False

    def connect(
        self,
        goal: Optional[str],
        mode: str = "gui",
        screen_info: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.connected_goal = goal
        return {"ok": True}

    def step_frame(
        self,
        image: Image.Image,
        timestamp_s: float,
        *,
        force_keyframe: bool = False,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        t = self.turns[min(self.turn_idx, len(self.turns) - 1)]
        self.turn_idx += 1
        return t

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
        g = self.guard_decisions[min(self.guard_idx, len(self.guard_decisions) - 1)]
        self.guard_idx += 1
        return g

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        return

    def report_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
    ) -> None:
        self.action_results.append(
            {"action_seq": action_seq, "dispatched": dispatched, "error": error}
        )

    def compact(self) -> None:
        return

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("step", [
    ActionStep(action_type=ActionType.TYPE, params={"text": "复仇者联盟"}),
    ActionStep(action_type=ActionType.KEY, params={"key": "enter"}),
    ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5),
    ActionStep(action_type=ActionType.SCROLL, x=0.5, y=0.5, params={"dy": -300}),
])
def test_command_does_not_stick_to_the_actions_after_a_hotkey(step: ActionStep) -> None:
    """macOS creates new events with the modifiers of the last posted one, so after cmd+space plain
    text used to go out as Cmd+text and was dropped."""

    class Event:
        def __init__(self, flags: int) -> None:
            self.flags = flags

    class StickyQuartz:
        def __init__(self) -> None:
            self.state = 0
            self.posted: List[int] = []

        def _new(self, *_a: Any) -> Event:
            return Event(self.state)

        CGEventCreateKeyboardEvent = CGEventCreateMouseEvent = CGEventCreateScrollWheelEvent = _new

        def CGEventSetFlags(self, ev: Event, flags: int) -> None:
            ev.flags = flags

        def CGEventKeyboardSetUnicodeString(self, *_a: Any) -> None:
            pass

        CGEventSetIntegerValueField = CGEventKeyboardSetUnicodeString

        def CGEventPost(self, _tap: int, ev: Event) -> None:
            self.state = ev.flags
            self.posted.append(ev.flags)

    q = StickyQuartz()
    ctrl = MacInputController(dry_run=False, quartz_module=q)
    ctrl.execute(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "space"]}))
    assert q.posted == [MACOS_MODIFIER_FLAGS["cmd"]] * 2
    q.posted.clear()
    res = ctrl.execute(step)
    assert res.dispatched, res.error
    assert q.posted and set(q.posted) == {0}


def test_mac_desktop_agent_end_to_end_loop() -> None:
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
    fq = FakeQuartz()
    ctrl = MacInputController(display=display, dry_run=False, quartz_module=fq)

    click_step = ActionStep(action_type=ActionType.CLICK, x=0.25, y=0.5)
    risky_step = ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "q"]})
    term_step = ActionStep(action_type=ActionType.TERMINATE, params={"status": "success"})

    turns = [
        BackendTurn(
            timestamp_s=0.0,
            mode="act",
            stop_reason="act_closed",
            think="Click button",
            text="click(250,500)",
            raw_text="<|act|>click(250,500)<|/act|>",
            action=click_step,
            action_text="click(250,500)",
            action_seq=1,
            needs_fresh_frame=True,
            compacted=False,
            vis_tokens_fed=880,
            vis_tokens_dense=880,
            kv_len=920,
            decode_ms=10.0,
            next_wait_sec=0.25,
        ),
        BackendTurn(
            timestamp_s=0.5,
            mode="act",
            stop_reason="act_closed",
            think="Quit app",
            text='hotkey("cmd+q")',
            raw_text='<|act|>hotkey("cmd+q")<|/act|>',
            action=risky_step,
            action_text='hotkey("cmd+q")',
            action_seq=2,
            needs_fresh_frame=True,
            compacted=False,
            vis_tokens_fed=120,
            vis_tokens_dense=880,
            kv_len=1060,
            decode_ms=9.0,
            next_wait_sec=0.25,
        ),
        BackendTurn(
            timestamp_s=1.0,
            mode="act",
            stop_reason="act_closed",
            think="Done",
            text='terminate("success")',
            raw_text='<|act|>terminate("success")<|/act|>',
            action=term_step,
            action_text='terminate("success")',
            action_seq=3,
            needs_fresh_frame=False,
            compacted=False,
            vis_tokens_fed=0,
            vis_tokens_dense=880,
            kv_len=1080,
            decode_ms=5.0,
            next_wait_sec=0.25,
        ),
    ]
    guards = [
        BackendGuardResult(ack_id=1, status="dispatched", dispatched=True, max_target_cos_dist=0.001),
        BackendGuardResult(ack_id=2, status="dispatched", dispatched=True, max_target_cos_dist=0.001),
    ]

    backend = _MockBackend(turns, guards)
    capturer = _MockCapturer([_make_solid_image((50, 50, 50))])
    sleeps: List[float] = []
    logs: List[str] = []

    cfg = MacClientConfig(
        backend="ws",
        dry_run=False,
        confirm_risky=True,
        fps=2.0,
        enable_global_hotkey_monitor=False,
    )
    agent = MacDesktopAgent(
        cfg,
        backend=backend,
        capturer=capturer,
        controller=ctrl,
        permission_checker=lambda *, prompt=False: PermissionStatus(
            platform="darwin",
            screen_recording=True,
            accessibility=True,
            input_monitoring=True,
            displays=[display],
            capture_backend="screencapturekit",
            input_backend="quartz",
            warnings=[],
        ),
        confirm_callback=lambda step: False,  # Decline cmd+q!
        sleep_fn=sleeps.append,
        log_fn=logs.append,
    )

    history = agent.run(goal="Test end-to-end mac agent", max_ticks=5, interactive_stdin=False)
    assert len(history) == 3
    assert history[0].dispatched is True
    assert history[0].logical_point == pytest.approx((360.0, 450.0))
    # Tick 2 risky cmd+q was declined by confirm_callback
    assert history[1].dispatched is False
    assert history[1].guard_status == "declined_risky"
    # Tick 3 terminated cleanly
    assert history[2].guard_status == "terminate"
    assert backend.closed is True
    assert capturer.closed is True
    # Only the click produced Quartz events (move + down + up = 3); cmd+q produced 0!
    assert len(fq.posted) == 3
    assert fq.posted[1][1].point == pytest.approx((360.0, 450.0))
    assert backend.action_results[1]["error"] == "user_declined_risky_action"


# ---------------------------------------------------------------------------
# 8. GGUF export validation, --dry-run command generation & Ollama Modelfile
# ---------------------------------------------------------------------------


def test_export_gguf_validation_and_dry_run_commands(tmp_path: Path) -> None:
    good_dir = _create_fake_standalone_hf_dir(tmp_path / "SkyDuplex-4B")
    val = validate_hf_dir_for_gguf(good_dir)
    assert val["valid"] is True
    assert val["has_config"] is True
    assert val["has_visual_weights"] is True
    assert val["has_preprocessor_config"] is True
    assert val["protocol_tokens_in_expected_range"] is True
    assert len(val["protocol_tokens"]) == 8

    # Missing visual.* weights fails validation
    no_vis_dir = _create_fake_standalone_hf_dir(tmp_path / "NoVis", include_visual=False)
    val_novis = validate_hf_dir_for_gguf(no_vis_dir)
    assert val_novis["valid"] is False
    assert any("visual.*" in e for e in val_novis["errors"])

    # Missing protocol tokens fails validation
    bad_tok_dir = _create_fake_standalone_hf_dir(
        tmp_path / "BadTok",
        protocol_tokens={PROTOCOL_TOKENS[0]: 248077},
    )
    val_badtok = validate_hf_dir_for_gguf(bad_tok_dir)
    assert val_badtok["valid"] is False
    assert any("Missing bound SkyDuplex protocol tokens" in e for e in val_badtok["errors"])

    # Wrong token ID range fails validation
    wrong_id_dir = _create_fake_standalone_hf_dir(
        tmp_path / "WrongIds",
        protocol_tokens={tok: 100 + i for i, tok in enumerate(PROTOCOL_TOKENS)},
    )
    val_wrong_id = validate_hf_dir_for_gguf(wrong_id_dir)
    assert val_wrong_id["valid"] is False
    assert val_wrong_id["protocol_tokens_in_expected_range"] is False

    # Command plan & dry-run execution
    out_dir = tmp_path / "gguf_out"
    fake_llama = tmp_path / "llama.cpp"
    plan = build_gguf_commands(
        good_dir,
        out_dir,
        llama_cpp_dir=fake_llama,
        outtype="bf16",
        quantize="Q4_K_M",
        mmproj_outtype="f16",
    )
    assert plan["outputs"]["mmproj_gguf"].endswith("mmproj-F16.gguf")
    assert plan["outputs"]["final_gguf"].endswith("SkyDuplex-4B-Q4_K_M.gguf")
    assert "--mmproj" in plan["commands"]["convert_mmproj"]
    assert "Q4_K_M" in plan["commands"]["quantize"]
    assert "llama-server" in plan["commands"]["llama_server"]
    assert "skyduplex" in plan["commands"]["mac_client"]

    # Ollama Modelfile check
    mf = render_ollama_modelfile("SkyDuplex-4B-Q4_K_M.gguf", num_ctx=16384)
    assert "FROM ./SkyDuplex-4B-Q4_K_M.gguf" in mf
    assert "PARAMETER num_ctx 16384" in mf
    assert 'PARAMETER stop "<|/act|>"' in mf
    assert 'PARAMETER stop "<|wait|>"' in mf
    assert 'PARAMETER stop "<|im_end|>"' in mf

    # Dry-run must NOT create output_dir
    res = export_gguf(good_dir, out_dir, llama_cpp_dir=fake_llama, dry_run=True)
    assert res["dry_run"] is True
    assert res["executed_steps"] == []
    assert not out_dir.exists()
    assert "Modelfile" in res["outputs"]["modelfile"]
    assert "PARAMETER num_ctx 16384" in res["modelfile_content"]

    # Dry-run CLI via scripts/export_gguf.py
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_SRC
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_gguf.py"
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--hf-dir",
            str(good_dir),
            "--output-dir",
            str(out_dir),
            "--llama-cpp-dir",
            str(fake_llama),
            "--dry-run",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(cli_proc.stdout)
    assert cli_payload["dry_run"] is True
    assert cli_payload["validation"]["valid"] is True
    assert cli_payload["outputs"]["mmproj_gguf"].endswith("mmproj-F16.gguf")


def test_macos_permission_check_mocked_darwin_and_click_and_type() -> None:
    class _MockDarwinQuartz:
        def CGPreflightScreenCaptureAccess(self) -> bool:
            return True

        def CGPreflightListenEventAccess(self) -> bool:
            return False

        def CGMainDisplayID(self) -> int:
            return 101

        def CGGetActiveDisplayList(self, _max: int, _buf: Any, _cnt: Any) -> Tuple[int, List[int], int]:
            return (0, [101, 202], 2)

        def CGDisplayBounds(self, did: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
            if did == 101:
                return ((0.0, 0.0), (1512.0, 982.0))
            return ((-1920.0, 0.0), (1920.0, 1080.0))

        def CGDisplayCopyDisplayMode(self, did: int) -> Dict[str, int]:
            if did == 101:
                return {"w": 3024, "h": 1964}
            return {"w": 3840, "h": 2160}

        def CGDisplayModeGetPixelWidth(self, mode: Dict[str, int]) -> int:
            return mode["w"]

        def CGDisplayModeGetPixelHeight(self, mode: Dict[str, int]) -> int:
            return mode["h"]

    class _MockAppServices:
        kAXTrustedCheckOptionPrompt = "AXTrustedCheckOptionPrompt"

        def AXIsProcessTrusted(self) -> bool:
            return True

    status = check_macos_permissions(
        prompt=False,
        quartz_module=_MockDarwinQuartz(),
        app_services_module=_MockAppServices(),
        platform_override="darwin",
    )
    assert status.platform == "darwin"
    assert status.screen_recording is True
    assert status.accessibility is True
    assert status.input_monitoring is False
    assert len(status.displays) == 2
    assert status.displays[0].is_main is True
    assert status.displays[0].scale_factor == pytest.approx(2.0)
    assert status.displays[1].origin_x_pt == pytest.approx(-1920.0)

    # Test click_and_type on Quartz uses Cmd+A + Backspace + Unicode string
    fq = FakeQuartz()
    ctrl = MacInputController(display=status.displays[0], dry_run=False, quartz_module=fq)
    res = ctrl.execute(
        ActionStep(action_type=ActionType.CLICK_AND_TYPE, x=0.5, y=0.5, params={"text": "搜索🔍"})
    )
    assert res.dispatched is True
    key_downs = [ev for _, ev in fq.posted if ev.kind == "key" and ev.is_down]
    assert key_downs[0].keycode == MACOS_KEYCODES["a"]
    assert key_downs[0].flags == MACOS_MODIFIER_FLAGS["cmd"]
    assert key_downs[1].keycode == MACOS_KEYCODES["backspace"]
    assert key_downs[2].unicode_text == "搜索🔍"


def test_local_gguf_launch_cmd_and_stale_keyframe_compaction() -> None:
    gguf_b = LocalGGUFBackend(
        gguf_path="/models/skyduplex-Q4_K_M.gguf",
        mmproj_path="/models/mmproj-F16.gguf",
        ctx_size=16384,
        n_gpu_layers=-1,
        host="127.0.0.1",
        port=8091,
    )
    cmd = gguf_b.build_llama_server_command()
    assert cmd == [
        "llama-server",
        "-m",
        "/models/skyduplex-Q4_K_M.gguf",
        "--mmproj",
        "/models/mmproj-F16.gguf",
        "--ctx-size",
        "16384",
        "-ngl",
        "-1",
        "--flash-attn",
        "on",
        "--special",
        "--host",
        "127.0.0.1",
        "--port",
        "8091",
    ]

    # Verify default C2 watermark-only compaction (no stale_keyframes eviction) + verbatim dialogue history,
    # AND backward-compatible C1 stale_keyframes eviction when explicitly requested.
    prompts_seen: List[str] = []
    turn_idx = {"n": 0}

    def _handler(method: str, path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/completion":
            p = body.get("prompt", "")
            prompts_seen.append(str(p.get("prompt_string", "") if isinstance(p, dict) else p))
            idx = turn_idx["n"]
            turn_idx["n"] += 1
            if idx == 0:
                return 200, {
                    "content": "<think>Inspecting</think><|say|>Watching screen.",
                    "stopping_word": "<|/say|>",
                    "tokens_evaluated": 100,
                    "tokens_predicted": 8,
                }
            return 200, {"content": "", "stopping_word": "<|wait|>", "tokens_evaluated": 100, "tokens_predicted": 1}
        return 404, {}

    server, base_url, thread = _start_mock_http_server(_handler)
    try:
        # 1. Default C2 mode: 4 distinct keyframes well below 75% watermark MUST NOT compact!
        b_c2 = LocalGGUFBackend(llama_url=base_url, ctx_size=16384, max_stale_keyframes=2)
        assert b_c2.compaction_mode == "c2_watermark_rich_dialogue"
        b_c2.connect(goal="Watch screen transitions", mode="gui")
        b_c2.step_frame(_make_solid_image((10, 10, 10)), 0.0)
        b_c2.send_user_input("Alert me on error", timestamp_s=0.5)
        b_c2.step_frame(_make_solid_image((200, 10, 10)), 1.0)
        b_c2.step_frame(_make_solid_image((10, 200, 10)), 2.0)
        t4_c2 = b_c2.step_frame(_make_solid_image((10, 10, 200)), 3.0)
        assert t4_c2.compacted is False
        assert b_c2.compaction_count == 0

        # Exceeding 75% watermark triggers C2 compaction and preserves verbatim User + Assistant <|say|>!
        b_c2._estimated_tokens = int(16384 * 0.80)
        t5_c2 = b_c2.step_frame(_make_solid_image((120, 120, 10)), 4.0)
        assert t5_c2.compacted is True
        assert b_c2.compaction_count == 1
        p_c2 = prompts_seen[-1]
        assert "[GOAL_STACK]" in p_c2
        assert "[DIALOGUE_HISTORY]" in p_c2
        assert "<0.0 seconds> User: Watch screen transitions" in p_c2
        assert "<0.0 seconds> Assistant: <|say|>Watching screen.<|/say|>" in p_c2
        assert "<0.5 seconds> User: Alert me on error" in p_c2
        assert "<think>" not in p_c2.split("[DIALOGUE_HISTORY]")[1].split("[/DIALOGUE_HISTORY]")[0]
        assert "[ACTION_LEDGER]" in p_c2
        b_c2.close()

        # 2. Explicit legacy C1 mode: stale_keyframes >= 2 triggers compaction on safe point (<|wait|>)
        b = LocalGGUFBackend(
            llama_url=base_url,
            ctx_size=16384,
            compaction_mode="c1_legacy_stale3",
            max_stale_keyframes=2,
        )
        b.connect(goal="Watch screen transitions", mode="gui")
        # 3 distinct full-screen frames -> 1st anchor, 2nd stale=1, 3rd stale=2 -> post-<|wait|> compacts!
        b.step_frame(_make_solid_image((10, 10, 10)), 0.0)
        b.step_frame(_make_solid_image((200, 10, 10)), 1.0)
        t3 = b.step_frame(_make_solid_image((10, 200, 10)), 2.0)
        assert t3.compacted is True
        assert b.compaction_count == 1
        assert "[GOAL_STACK]" in b._prompt_history
        assert "Watch screen transitions" in b._prompt_history
        assert "[DIALOGUE_HISTORY]" not in b._prompt_history
        assert "</note><2.0 seconds>" in b._prompt_history  # NO extra newline after </note>!
        b.step_frame(_make_solid_image((10, 10, 200)), 3.0)

        # Also check user_input_pending guard rejection
        step = ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)
        img = _make_solid_image((10, 10, 200))
        g_pending = b.verify_action(step, 1, img, img, 3.02, user_input_pending=True)
        assert g_pending.dispatched is False
        assert g_pending.status == "rejected: user_input_pending"
        b.close()
    finally:
        server.shutdown()
        thread.join(timeout=2.0)


def test_local_pytorch_backend_lazy_and_mock_agent() -> None:
    @dataclass
    class _FakeStepRes:
        timestamp_sec: float = 0.0
        mode: str = "say"
        stop_reason: str = "closed_block"
        raw_text: str = "<|say|>hello<|/say|>"
        think: str = ""
        text: str = "hello"
        action: Optional[ActionStep] = None
        action_text: Optional[str] = None
        compacted: bool = False
        decode_ms: float = 4.5
        compaction_ms: float = 0.0
        kv_len: int = 900
        next_wait_sec: float = 0.25

    class _FakeSession:
        cum_vis_fed = 0
        cum_vis_dense = 0
        compact_calls = 0

        def __enter__(self) -> "_FakeSession":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def step(self, frame: Any, timestamp_sec: float = 0.0, **kwargs: Any) -> _FakeStepRes:
            self.cum_vis_fed += 880
            self.cum_vis_dense += 880
            return _FakeStepRes(timestamp_sec=timestamp_sec)

        def push_user_input(self, text: str, timestamp_sec: float = 0.0) -> None:
            return

        def compact(self) -> bool:
            self.compact_calls += 1
            return True

    class _FakeAgent:
        def __init__(self) -> None:
            self.last_session: Optional[_FakeSession] = None

        def session(self, **kwargs: Any) -> _FakeSession:
            self.last_session = _FakeSession()
            return self.last_session

    fake_agent = _FakeAgent()
    lp = LocalPyTorchBackend(agent=fake_agent)
    lp.connect(goal="Say hello", mode="gui")
    turn = lp.step_frame(_make_solid_image((30, 30, 30)), timestamp_s=0.5)
    assert turn.mode == "say"
    assert turn.text == "hello"
    assert turn.vis_tokens_fed == 880
    assert turn.vis_tokens_dense == 880
    lp.compact()
    assert fake_agent.last_session is not None
    assert fake_agent.last_session.compact_calls == 1
    lp.close()


def test_local_pytorch_backend_compact_wires_to_real_stream_session_and_runner() -> None:
    """Regression: LocalPyTorchBackend.compact() actually compacts a real StreamSession / StatefulSessionRunner
    and preserves C2 verbatim dialogue_history across compaction."""
    import torch

    from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
    from skydive.protocol.tokens import (
        DEFAULT_QWEN_VOCAB_SIZE,
        IMAGE_TOKEN_ID,
        VIDEO_TOKEN_ID,
        VISION_END_ID,
        VISION_START_ID,
        bind_protocol_tokens,
    )
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
    from skydive.session import StreamSession

    class _SimpleTok:
        def __init__(self) -> None:
            self._vocab: Dict[str, int] = {
                "<|vision_start|>": VISION_START_ID,
                "<|vision_end|>": VISION_END_ID,
                "<|image_pad|>": IMAGE_TOKEN_ID,
                "<|video_pad|>": VIDEO_TOKEN_ID,
                "<|im_end|>": 151645,
                "<think>": 151667,
                "</think>": 151668,
            }
            self.eos_token_id = 151645
            self._next = 248077
            self._rev: Dict[int, str] = {v: k for k, v in self._vocab.items()}

        def get_vocab(self) -> Dict[str, int]:
            return dict(self._vocab)

        def add_special_tokens(self, d: Dict[str, List[str]]) -> int:
            added = 0
            for t in d.get("additional_special_tokens", []):
                if t not in self._vocab:
                    self._vocab[t] = self._next
                    self._rev[self._next] = t
                    self._next += 1
                    added += 1
            return added

        def __len__(self) -> int:
            return len(self._vocab)

        def convert_tokens_to_ids(self, tok: str) -> Optional[int]:
            return self._vocab.get(tok)

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            del add_special_tokens
            ids: List[int] = []
            i = 0
            specials = sorted(self._vocab.keys(), key=len, reverse=True)
            while i < len(text):
                matched = False
                for sp in specials:
                    if text.startswith(sp, i):
                        ids.append(self._vocab[sp])
                        i += len(sp)
                        matched = True
                        break
                if not matched:
                    ch = text[i]
                    if ch not in self._vocab:
                        tid = 1000 + len(self._vocab)
                        self._vocab[ch] = tid
                        self._rev[tid] = ch
                    ids.append(self._vocab[ch])
                    i += 1
            return ids

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(self._rev.get(int(i), "") for i in ids)

    class _SayThenWaitLM(torch.nn.Module):
        def __init__(self, tok: _SimpleTok, pt: Any) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 16)
            self._seq = tok.encode("<|say|>Ready.<|/say|>", add_special_tokens=False)
            self._pt = pt
            self._ptr = 0
            self._armed = True

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

        def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> Any:
            del attention_mask, kwargs
            if self._armed:
                if inputs_embeds.shape[1] > 1:
                    nxt = self._seq[0]
                    self._ptr = 1
                elif self._ptr < len(self._seq):
                    nxt = self._seq[self._ptr]
                    self._ptr += 1
                    if self._ptr >= len(self._seq):
                        self._armed = False
                else:
                    nxt = self._pt.wait_id
            else:
                nxt = self._pt.wait_id
            logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
            logits[:, -1, nxt] = 10.0

            class _Out:
                pass

            out = _Out()
            out.logits = logits
            out.past_key_values = ("kv",)
            return out

    tok = _SimpleTok()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")
    lm = _SayThenWaitLM(tok, pt)
    runner = StatefulSessionRunner(lm, tok, pt, vit=vit, config=RunnerConfig(grid_hw=(4, 8)))
    assert runner.compactor.config.compaction_mode == "c2_watermark_rich_dialogue"
    session = StreamSession(runner, goal="Check status", target_size=(256, 128))

    class _RealSessionAgent:
        def session(self, **kwargs: Any) -> StreamSession:
            del kwargs
            return session

    lp = LocalPyTorchBackend(agent=_RealSessionAgent(), target_size=(256, 128))
    lp.connect(goal="Check status", mode="gui")
    turn = lp.step_frame(_make_solid_image((50, 70, 90), size=(256, 128)), timestamp_s=0.0)
    assert turn.mode == "say"
    assert session.compaction_count == 0
    assert any("User: Check status" in line for line in runner.dialogue_history)
    assert any("Assistant: <|say|>Ready.<|/say|>" in line for line in runner.dialogue_history)

    lp.compact()
    assert session.compaction_count == 1
    assert runner.compactor.metrics.compaction_count == 1
    lp.close()



def test_token_kwargs_only_when_an_observer_streams_and_the_backend_accepts() -> None:
    class _Backend:
        def with_cb(self, image: Any, ts: float, *, on_token: Any = None) -> None:
            return None

        def with_kwargs(self, image: Any, ts: float, **kw: Any) -> None:
            return None

        def without(self, image: Any, ts: float, *, force_keyframe: bool = False) -> None:
            return None

    class _Streamer:
        def __init__(self) -> None:
            self.got: List[Tuple[str, str]] = []

        def on_token(self, piece: str, kind: str = "text") -> None:
            self.got.append((piece, kind))

    class _Plain:
        def on_tick(self, event: Any) -> None:
            return None

    be = _Backend()
    quiet = MacDesktopAgent(MacClientConfig(backend="ws"), backend=be, observers=[_Plain()], log_fn=lambda m: None)  # type: ignore[arg-type]
    assert quiet._token_kwargs(be.with_cb) == {}  # nobody listens: no per-token callback overhead

    s = _Streamer()
    agent = MacDesktopAgent(MacClientConfig(backend="ws"), backend=be, observers=[_Plain(), s], log_fn=lambda m: None)  # type: ignore[arg-type]
    assert agent._token_kwargs(be.without) == {}  # backend cannot take it: never a TypeError
    assert agent._token_kwargs(len) == {}
    kw = agent._token_kwargs(be.with_cb)
    assert set(kw) == {"on_token"}
    kw["on_token"]("Hel", "think")
    kw["on_token"]("lo")
    assert s.got == [("Hel", "think"), ("lo", "text")]
    assert set(agent._token_kwargs(be.with_kwargs)) == {"on_token"}


def test_key_combo_presses_the_chord_and_never_types_its_name() -> None:
    """Regression (live run 2026-12-23): the model emitted ``key("cmd+space")``; the Quartz path
    did not know ``"cmd+space"`` as a key name and *typed it as text* into the focused chat box,
    and the next Enter sent "cmd+spacewe" to a real contact."""
    display = DisplayInfo(
        display_id=1, origin_x_pt=0.0, origin_y_pt=0.0, width_pt=1470.0, height_pt=956.0,
        pixel_width=2940, pixel_height=1912, scale_factor=2.0,
    )

    fq = FakeQuartz()
    ctrl = MacInputController(display=display, dry_run=False, quartz_module=fq)
    res = ctrl.execute(ActionStep(action_type=ActionType.KEY, params={"key": "cmd+space"}))
    assert res.dispatched is True and res.error is None
    evs = [ev for _, ev in fq.posted if ev.kind == "key"]
    assert [ev.unicode_text for ev in evs if ev.unicode_text] == []
    downs = [ev for ev in evs if ev.is_down]
    assert len(downs) == 1
    assert downs[0].keycode == MACOS_KEYCODES["space"]
    assert downs[0].flags == MACOS_MODIFIER_FLAGS["cmd"]

    # An unknown multi-character key name must fail loudly, not be typed into the focused field.
    fq = FakeQuartz()
    ctrl = MacInputController(display=display, dry_run=False, quartz_module=fq)
    res = ctrl.execute(ActionStep(action_type=ActionType.KEY, params={"key": "notakey"}))
    assert res.dispatched is False and res.error
    assert fq.posted == []

    # Plain named keys still work.
    fq = FakeQuartz()
    ctrl = MacInputController(display=display, dry_run=False, quartz_module=fq)
    assert ctrl.execute(ActionStep(action_type=ActionType.KEY, params={"key": "enter"})).dispatched
    assert [ev.keycode for _, ev in fq.posted if ev.is_down] == [MACOS_KEYCODES["enter"]]


def test_key_combo_goes_through_the_high_risk_hotkey_check() -> None:
    assert is_high_risk_action(ActionStep(action_type=ActionType.KEY, params={"key": "cmd+q"}))
    assert is_high_risk_action(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "q"]}))
    assert not is_high_risk_action(ActionStep(action_type=ActionType.KEY, params={"key": "cmd+space"}))
    assert not is_high_risk_action(ActionStep(action_type=ActionType.KEY, params={"key": "enter"}))
