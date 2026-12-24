"""Console / recorder / overlay adaptation to Option A zoom and refuse (no model, no real input)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest

from skydive.mac.backends import BackendGuardResult, BackendTurn, MacAgentBackend
from skydive.mac.capture import DEFAULT_ZOOM_SIZE, crop_norm_bbox
from skydive.mac.client import MacClientConfig
from skydive.mac.console import ConsoleAgent, ConsoleSafetyMonitor, DispatchGate, GatedController, TaskScopedBackend
from skydive.mac.console_ui import Timeline, outcome_badge
from skydive.mac.permissions import DisplayInfo, PermissionStatus
from skydive.mac.recorder import SessionRecorder, build_replay, load_events
from skydive.mac.visualizer import OverlayState, tick_summary
from skydive.protocol.ir import parse_action_text

TARGET = DisplayInfo(1, 0.0, 0.0, 1470.0, 956.0, 2940, 1912, 2.0, True)
# zoom(200,300,600,700) then zoom_click(500,250) -> global (0.4, 0.4) -> (588, 382.4) pt on TARGET
MAPPED_PT = (588.0, 382.4)


class RecQuartz:
    def __init__(self) -> None:
        self.posted: List[Any] = []

    def CGEventCreateMouseEvent(self, _s: Any, ev_type: int, pt: Tuple[float, float], button: int) -> Tuple[str, int, Tuple[float, float]]:
        return ("mouse", ev_type, (float(pt[0]), float(pt[1])))

    def CGEventSetIntegerValueField(self, *_a: Any) -> None:
        return None

    def CGEventSetFlags(self, *_a: Any) -> None:
        return None

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        self.posted.append(ev)


def _turn(text: str, seq: int, *, think: str = "") -> BackendTurn:
    act = parse_action_text(f"<|act|>{text}<|/act|>")
    return BackendTurn(
        timestamp_s=0.0, mode="act", stop_reason="act_closed", think=think, text=text, raw_text=f"<|act|>{text}<|/act|>",
        action=act, action_text=text, action_seq=seq, needs_fresh_frame=act.action_type not in ("zoom", "refuse"),
        compacted=False, vis_tokens_fed=0, vis_tokens_dense=0, kv_len=100 + seq, decode_ms=1.0, next_wait_sec=0.0,
    )


class ZoomBackend(MacAgentBackend):
    """First step: zoom; zoom follow-up: zoom_click (raw, so the client remaps); then refuse."""

    def __init__(self, script: List[str]) -> None:
        self.script = list(script)
        self.zooms: List[Tuple[Tuple[float, float, float, float], Tuple[int, int]]] = []
        self.verified: List[Any] = []
        self.reports: List[Tuple[int, bool, Optional[str]]] = []
        self.seq = 0

    def connect(self, goal: Optional[str], mode: str = "gui", screen_info: Any = None, reasoning_effort: Any = None) -> Any:
        return {"engine": "zoom-stub"}

    def step_frame(self, image: Image.Image, timestamp_s: float, *, force_keyframe: bool = False, on_token: Any = None) -> BackendTurn:
        self.seq += 1
        return _turn(self.script.pop(0), self.seq)

    def step_zoom(self, bbox: Any, crop_image: Image.Image, timestamp_s: float, *, ack_id: Any = None, on_token: Any = None) -> BackendTurn:
        self.zooms.append((tuple(bbox), crop_image.size))
        self.seq += 1
        return _turn("zoom_click(500,250)", self.seq, think="the Send button is tiny")

    def verify_action(self, action: Any, action_seq: int, pre_image: Any, fresh_image: Any, timestamp_s: float, *, user_input_pending: bool = False) -> BackendGuardResult:
        self.verified.append(action)
        return BackendGuardResult(action_seq, "dispatched", True, 0.0)

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        return None

    def report_action_result(self, action_seq: int, timestamp_s: float, dispatched: bool, error: Optional[str] = None) -> None:
        self.reports.append((action_seq, dispatched, error))

    def compact(self) -> None:
        return None

    def close(self) -> None:
        return None


class RetinaCapturer:
    def __init__(self) -> None:
        arr = np.zeros((1912, 2940, 3), np.uint8)
        arr[:, :1470] = (200, 40, 40)
        arr[:, 1470:] = (40, 40, 200)
        self.raw = Image.fromarray(arr)
        self.last_raw_image: Optional[Image.Image] = None

    def capture_frame(self, *, target_size: Tuple[int, int] = (1280, 704)) -> Image.Image:
        self.last_raw_image = self.raw
        return self.raw.resize(target_size)

    def crop_last_raw(self, bbox: Any, *, fallback_image: Any = None, target_size: Any = DEFAULT_ZOOM_SIZE) -> Image.Image:
        return crop_norm_bbox(self.last_raw_image or fallback_image, bbox, target_size=target_size)

    def close(self) -> None:
        return None


def _perm(**_: Any) -> PermissionStatus:
    return PermissionStatus(platform="test", screen_recording=True, accessibility=True, input_monitoring=True,
                            displays=[TARGET], capture_backend="stub", input_backend="stub", warnings=[])


class Obs:
    def __init__(self) -> None:
        self.ticks: List[Any] = []
        self.end: Optional[str] = None

    def on_tick(self, ev: Any) -> None:
        self.ticks.append(ev)

    def on_session_end(self, history: Any, reason: str) -> None:
        self.end = reason


def _agent(backend: MacAgentBackend, ctl: GatedController, observers: List[Any]) -> ConsoleAgent:
    gate = ctl.gate
    sm = ConsoleSafetyMonitor(gate, target_bounds=(0.0, 0.0, 1470.0, 956.0))
    ctl.safety_monitor = sm
    return ConsoleAgent(
        MacClientConfig(dry_run=False, fps=200.0, fresh_frame_delay_s=0.0, enable_global_hotkey_monitor=False),
        backend=TaskScopedBackend(backend), capturer=RetinaCapturer(), controller=ctl, safety_monitor=sm,
        permission_checker=_perm, sleep_fn=lambda _s: None, log_fn=lambda _m: None, observers=observers,
    )


def test_task_scoped_backend_forwards_step_zoom_and_unknown_attributes() -> None:
    inner = ZoomBackend([])
    inner.extra_helper = lambda: "inner"  # type: ignore[attr-defined]
    wrapped = TaskScopedBackend(inner)
    turn = wrapped.step_zoom((0.2, 0.3, 0.6, 0.7), Image.new("RGB", (512, 512)), 1.0, ack_id=3)
    assert inner.zooms == [((0.2, 0.3, 0.6, 0.7), (512, 512))]
    assert turn.action is not None and turn.action.action_type == "zoom_click"
    assert wrapped.extra_helper() == "inner"  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        wrapped.no_such_thing  # noqa: B018


def test_console_zoom_chain_confirm_dodge_and_recording(tmp_path: Path) -> None:
    """zoom -> crop -> zoom_click remapped -> confirmation / dodge / dispatch all use the global point;
    the zoom itself never reaches the controller; observers and the recorder get the crop."""
    q = RecQuartz()
    ctl = GatedController(TARGET, dry_run=False, gate=DispatchGate(), quartz_module=q)
    ctl.confirm_mode = "each"
    asked: List[Tuple[str, Any]] = []
    ctl.confirm_action = lambda step, why, secs, pt: asked.append((step.action_type, pt)) or True
    dodged: List[Any] = []

    def dodge(pts: List[Tuple[float, float]]) -> Optional[Callable[[], None]]:
        dodged.append(list(pts))
        return None

    ctl.dodge = dodge
    backend = ZoomBackend(["zoom(200,300,600,700)", "refuse(the request is destructive)"])
    obs = Obs()
    rec = SessionRecorder(tmp_path / "run", build_replay_on_end=False)
    agent = _agent(backend, ctl, [obs, rec])

    agent.run(goal="click the tiny send button", max_ticks=5, interactive_stdin=False)

    # backend saw one native-AR 128x32-aligned zoom crop at the model's bbox (not squished 512x512!)
    assert len(backend.zooms) == 1
    assert backend.zooms[0][0] == pytest.approx((0.2, 0.3, 0.6, 0.7))
    zw, zh = backend.zooms[0][1]
    assert zw % 128 == 0 and zh % 32 == 0 and (zw // 32) * (zh // 32) >= 448
    # only the remapped click was confirmed, dodged and posted -- all at the global point
    assert [a for a, _ in asked] == ["click"]
    assert asked[0][1] == pytest.approx(MAPPED_PT)
    assert dodged == [[pytest.approx(MAPPED_PT)]]
    mouse_pts = {ev[2] for ev in q.posted if ev[0] == "mouse"}
    assert mouse_pts and all(p == pytest.approx(MAPPED_PT) for p in mouse_pts)
    # refuse ends the task with its own reason
    assert agent._terminated and agent._refused == "the request is destructive"
    assert obs.end == "refuse"

    # observers: zoom turn (no crop yet), follow-up turn with the crop, refuse turn
    zoom_ev, follow_ev, refuse_ev = obs.ticks
    assert zoom_ev.zoom_crop is None and zoom_ev.telemetry.guard_status == "zoom_ready"
    assert follow_ev.zoom_bbox == pytest.approx((0.2, 0.3, 0.6, 0.7))
    assert follow_ev.zoom_crop is not None and follow_ev.zoom_crop.size == (zw, zh)
    assert follow_ev.telemetry.tick == zoom_ev.telemetry.tick
    assert refuse_ev.telemetry.guard_status == "refuse"

    # recorder: crop saved next to (not over) the tick's frame; replay shows it
    rec.on_session_end([], "refuse")
    ticks = [e for e in load_events(tmp_path / "run") if e["type"] == "tick"]
    assert ticks[0]["action"]["kind"] == "zoom" and ticks[0]["action"]["logical_bbox"] == pytest.approx([294.0, 286.8, 882.0, 669.2])
    zv = ticks[1]["zoom_view"]
    assert zv["bbox"] == pytest.approx([0.2, 0.3, 0.6, 0.7]) and zv["crop"] == "frames/000000-zoom1.jpg"
    assert (tmp_path / "run" / zv["crop"]).is_file() and ticks[1]["frame"] != zv["crop"]
    assert ticks[1]["action"]["type"] == "click" and ticks[1]["action"]["after_zoom"] is True
    assert ticks[2]["outcome"] == "refuse" and ticks[2]["action"]["label"] == "the request is destructive"
    html = build_replay(tmp_path / "run").read_text()
    assert "000000-zoom1.jpg" in html and "Model refused: " in html and "zoomed view the model saw" in html


def test_dry_run_zoom_chain_never_asks_or_dodges() -> None:
    q = RecQuartz()
    ctl = GatedController(TARGET, dry_run=True, gate=DispatchGate(), quartz_module=q)
    ctl.confirm_mode = "each"
    asked: List[Any] = []
    ctl.confirm_action = lambda *a: asked.append(a) or True
    ctl.dodge = lambda pts: asked.append(pts)
    agent = _agent(ZoomBackend(["zoom(200,300,600,700)"]), ctl, [])
    agent.config.dry_run = True
    agent.run_tick(0, 0.0)
    assert asked == [] and q.posted == []


def test_timeline_and_overlay_show_zoom_and_refuse() -> None:
    q = RecQuartz()
    ctl = GatedController(TARGET, dry_run=True, gate=DispatchGate(), quartz_module=q)
    obs = Obs()
    agent = _agent(ZoomBackend(["zoom(200,300,600,700)", "refuse(no)"]), ctl, [obs])
    agent.run(goal="g", max_ticks=5, interactive_stdin=False)
    recs = [tick_summary(ev) for ev in obs.ticks]
    assert recs[1]["zoom_bbox"] == pytest.approx([0.2, 0.3, 0.6, 0.7]) and recs[0]["zoom_bbox"] is None

    tl = Timeline()
    tl.tick(recs[0], thumb=b"frame")
    zoom_card = tl.cards[-1]
    assert zoom_card.badge == "Zoom" and zoom_card.data.get("zoom") and zoom_card.point_norm is None
    tl.tick(recs[1], thumb=b"frame", zoom_thumb=b"crop")
    assert zoom_card.thumb == b"crop" and "viewed" in zoom_card.meta
    click_card = tl.cards[-1]
    assert click_card.data == {} and "after zoom" in click_card.meta
    tl.tick(recs[2])
    assert tl.cards[-1].text == "no" and tl.cards[-1].badge == "Refused"
    assert outcome_badge("zoom", "zoom_depth_limit") == ("Zoom skipped · depth limit", "held")
    assert outcome_badge("zoom", "invalid_zoom_bbox") == ("Zoom skipped · invalid region", "held")

    st = OverlayState()
    for r in recs:
        st.tick(r)
    zoom_m, click_m, refuse_m = list(st.markers)
    assert zoom_m.kind == "zoom" and zoom_m.rect == pytest.approx((294.0, 286.8, 882.0, 669.2))
    assert zoom_m.point == pytest.approx((588.0, 478.0))
    assert click_m.after_zoom is True and click_m.point == pytest.approx(MAPPED_PT)
    assert refuse_m.atype == "refuse" and refuse_m.label == "no"


def test_refuse_texts_translate() -> None:
    from skydive.mac import i18n

    i18n.set_lang("zh")
    try:
        assert i18n.tr("Task 2 refused · 3 ticks · open replay ›") == "任务 2 已拒答 · 3 步 · 打开回放 ›"
        assert i18n.tr("Zoom skipped · depth limit") == "放大已跳过 · 已达放大层数上限"
        assert i18n.tr("#4 · 0.9 s · after zoom") == "#4 · 0.9 s · 放大后点击"
        assert i18n.tr("Refused: x") == "已拒答：x"
    finally:
        i18n.set_lang("en")
