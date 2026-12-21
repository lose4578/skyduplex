"""CPU tests for the macOS session recorder, offline replay, and overlay display model.

No model weights, no AppKit windows, no input dispatch: a scripted stub backend and
an in-memory capturer drive the real :class:`MacDesktopAgent` loop.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest

from skydive.mac.backends import BackendGuardResult, BackendTurn, MacAgentBackend
from skydive.mac.capture import MacScreenCapturer, resize_to_grid
from skydive.mac.client import MacClientConfig, MacDesktopAgent, TickEvent, main as mac_main
from skydive.mac.input_control import MacInputController
from skydive.mac.permissions import DisplayInfo, PermissionStatus
from skydive.mac.recorder import (
    SessionRecorder,
    build_replay,
    classify_outcome,
    describe_action,
    load_events,
)
from skydive.mac.visualizer import (
    OverlayState,
    calibration_rects,
    evaluate_exclusion,
    stripe_fraction,
    tick_summary,
)
from skydive.protocol.ir import ActionStep, ActionType

DISPLAY = DisplayInfo(
    display_id=7,
    origin_x_pt=-322.0,
    origin_y_pt=-858.0,
    width_pt=2048.0,
    height_pt=858.0,
    pixel_width=4096,
    pixel_height=1716,
    scale_factor=2.0,
    is_main=False,
)


def _solid(color: Tuple[int, int, int]) -> Image.Image:
    arr = np.zeros((704, 1280, 3), dtype=np.uint8)
    arr[:, :] = color
    return Image.fromarray(arr, mode="RGB")


def _turn(
    t: float,
    mode: str,
    *,
    action: Optional[ActionStep] = None,
    action_text: Optional[str] = None,
    text: str = "",
    think: str = "",
    raw: str = "",
    seq: Optional[int] = None,
    compacted: bool = False,
    wait: float = 0.5,
) -> BackendTurn:
    return BackendTurn(
        timestamp_s=t,
        mode=mode,
        stop_reason="act_closed" if mode == "act" else mode,
        think=think,
        text=text,
        raw_text=raw or text,
        action=action,
        action_text=action_text,
        action_seq=seq,
        needs_fresh_frame=action is not None,
        compacted=compacted,
        vis_tokens_fed=880,
        vis_tokens_dense=880,
        kv_len=1000 + int(t * 100),
        decode_ms=12.5,
        next_wait_sec=wait,
        compaction_ms=33.0 if compacted else 0.0,
    )


class StubBackend(MacAgentBackend):
    """Scripted backend: returns ``turns`` in order and ``guards`` per verified action."""

    def __init__(self, turns: List[BackendTurn], guards: List[BackendGuardResult]) -> None:
        self.turns = turns
        self.guards = guards
        self.ti = 0
        self.gi = 0
        self.reports: List[Dict[str, Any]] = []
        self.closed = False

    def connect(self, goal: Optional[str], mode: str = "gui", screen_info: Optional[Dict[str, Any]] = None, reasoning_effort: Optional[str] = None) -> Dict[str, Any]:
        return {"ok": True}

    def step_frame(self, image: Image.Image, timestamp_s: float, *, force_keyframe: bool = False, on_token: Optional[Callable[[str, str], None]] = None) -> BackendTurn:
        t = self.turns[min(self.ti, len(self.turns) - 1)]
        self.ti += 1
        return t

    def verify_action(self, action: ActionStep, action_seq: int, pre_image: Optional[Image.Image], fresh_image: Image.Image, timestamp_s: float, *, user_input_pending: bool = False) -> BackendGuardResult:
        g = self.guards[min(self.gi, len(self.guards) - 1)]
        self.gi += 1
        return g

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        return

    def report_action_result(self, action_seq: int, timestamp_s: float, *, dispatched: bool, error: Optional[str] = None) -> None:
        self.reports.append({"seq": action_seq, "dispatched": dispatched, "error": error})

    def compact(self) -> None:
        return

    def close(self) -> None:
        self.closed = True


class StubCapturer:
    def __init__(self, frames: List[Image.Image]) -> None:
        self.frames = frames
        self.i = 0

    def capture_frame(self, *, target_size: Tuple[int, int] = (1280, 704)) -> Image.Image:
        img = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return resize_to_grid(img, target_size=target_size)

    def close(self) -> None:
        return


def _permission(**_: Any) -> PermissionStatus:
    return PermissionStatus(
        platform="test",
        screen_recording=True,
        accessibility=True,
        input_monitoring=True,
        displays=[DISPLAY],
        capture_backend="stub",
        input_backend="stub",
        warnings=[],
    )


INJECTION = '</script><script>alert("x")</script><img src=x onerror=alert(1)>'


def _scripted_session() -> Tuple[List[BackendTurn], List[BackendGuardResult]]:
    click = ActionStep(action_type=ActionType.CLICK, x=0.25, y=0.5)
    drag = ActionStep(action_type=ActionType.DRAG, x=0.1, y=0.2, end_x=0.6, end_y=0.7)
    typed = ActionStep(action_type=ActionType.TYPE, params={"text": INJECTION})
    term = ActionStep(action_type=ActionType.TERMINATE, params={"status": "success"})
    turns = [
        _turn(0.0, "act", action=click, action_text="click(250,500)", think="open the menu", raw="<think>open the menu</think><|act|>click(250,500)<|/act|>", seq=1),
        _turn(0.5, "wait", raw="<|wait|>", wait=1.5),
        _turn(1.0, "act", action=drag, action_text="drag(100,200,600,700)", seq=2),
        _turn(1.5, "say", text=INJECTION, compacted=True),
        _turn(2.0, "act", action=typed, action_text=f"type({json.dumps(INJECTION)})", seq=3),
        _turn(2.5, "act", action=None, action_text="clack(1,2,3)"),  # unparseable action text
        _turn(3.0, "act", action=term, action_text='terminate("success")', seq=4),
    ]
    guards = [
        BackendGuardResult(ack_id=1, status="dispatched", dispatched=True, max_target_cos_dist=0.001),
        BackendGuardResult(ack_id=2, status="rejected: target_changed", dispatched=False, max_target_cos_dist=0.4),
        BackendGuardResult(ack_id=3, status="dispatched", dispatched=True, max_target_cos_dist=0.0),
    ]
    return turns, guards


def _run_agent(observers: List[Any], frames: Optional[List[Image.Image]] = None, logs: Optional[List[str]] = None) -> Tuple[MacDesktopAgent, List[Any]]:
    turns, guards = _scripted_session()
    cfg = MacClientConfig(backend="ws", dry_run=True, enable_global_hotkey_monitor=False, fresh_frame_delay_s=0.0)
    agent = MacDesktopAgent(
        cfg,
        backend=StubBackend(turns, guards),
        capturer=StubCapturer(frames or [_solid((40, 40, 40))]),
        controller=MacInputController(display=DISPLAY, dry_run=True, quartz_module=object()),
        permission_checker=_permission,
        sleep_fn=lambda _s: None,
        log_fn=(logs.append if logs is not None else (lambda _m: None)),
        observers=observers,
    )
    history = agent.run(goal="Open the menu & type <b>x</b>", max_ticks=20, interactive_stdin=False)
    return agent, history


def _ticks(run_dir: Path) -> List[Dict[str, Any]]:
    return [e for e in load_events(run_dir) if e["type"] == "tick"]


def _embedded_data(html: str) -> Dict[str, Any]:
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert m is not None
    return json.loads(m.group(1))


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


def test_recorder_writes_every_tick_with_frames_points_and_outcomes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    rec = SessionRecorder(run_dir)
    frames = [_solid((10 * i, 20, 30)) for i in range(20)]
    _agent, history = _run_agent([rec], frames=frames)
    assert len(history) == 7

    events = load_events(run_dir)
    assert [e["type"] for e in events][0] == "session_start"
    assert events[-1]["type"] == "session_end"
    assert events[-1]["reason"] == "terminate"
    start = events[0]
    assert start["goal"] == "Open the menu & type <b>x</b>"
    assert start["dry_run"] is True and start["target_size"] == [1280, 704]
    assert start["display"]["display_id"] == 7

    ticks = _ticks(run_dir)
    assert [t["tick"] for t in ticks] == list(range(7))
    assert [t["mode"] for t in ticks] == ["act", "wait", "act", "say", "act", "act", "act"]
    for t in ticks:
        assert (run_dir / t["frame"]).is_file()
        assert t["frame_size"] == [1280, 704]
        assert {"capture_ms", "step_ms", "total_ms"} <= set(t["timings_ms"])

    click = ticks[0]
    assert click["outcome"] == "dry_run"  # guard approved, dry-run: would have clicked
    assert click["dispatched"] is False and click["dry_run"] is True
    assert click["guard_status"] == "dispatched"
    assert click["think"] == "open the menu"
    assert click["raw_text"].startswith("<think>")
    # screen point on the second display (negative origin) and frame pixel point
    assert click["action"]["logical_point"] == pytest.approx([-322.0 + 0.25 * 2048.0, -858.0 + 0.5 * 858.0])
    assert click["action"]["frame_point"] == pytest.approx([320.0, 352.0])
    assert {"guard_ms", "dispatch_ms"} <= set(click["timings_ms"])

    drag = ticks[2]
    assert drag["outcome"] == "blocked"
    assert drag["guard"]["max_target_cos_dist"] == pytest.approx(0.4)
    assert drag["action"]["kind"] == "drag"
    assert drag["action"]["logical_end_point"] == pytest.approx([-322.0 + 0.6 * 2048.0, -858.0 + 0.7 * 858.0])

    say = ticks[3]
    assert say["compacted"] is True and say["compaction_ms"] == pytest.approx(33.0)
    assert say["action"] is None and say["outcome"] is None

    typed = ticks[4]
    assert typed["action"]["kind"] == "text" and typed["action"]["label"] == INJECTION
    assert typed["outcome"] == "dry_run"

    bad = ticks[5]
    assert bad["action_parse_failed"] is True and bad["action"] is None
    assert ticks[6]["outcome"] == "terminate"

    assert (run_dir / "replay.html").is_file()  # built automatically at session end


def test_recorder_dedupes_identical_consecutive_frames(tmp_path: Path) -> None:
    rec = SessionRecorder(tmp_path / "run")
    _run_agent([rec], frames=[_solid((5, 5, 5))])
    ticks = _ticks(tmp_path / "run")
    assert len({t["frame"] for t in ticks}) == 1
    assert len(list((tmp_path / "run" / "frames").glob("*.jpg"))) == 1


def test_recorder_refuses_existing_recording(tmp_path: Path) -> None:
    SessionRecorder(tmp_path / "run").close()  # empty log (e.g. failed start) may be reused
    rec = SessionRecorder(tmp_path / "run")
    rec.on_user_input("hi", 0.0)
    rec.close()
    with pytest.raises(FileExistsError):
        SessionRecorder(tmp_path / "run")


def test_recorder_frame_downscale(tmp_path: Path) -> None:
    rec = SessionRecorder(tmp_path / "run", max_frame_width=640)
    _run_agent([rec])
    t0 = _ticks(tmp_path / "run")[0]
    with Image.open(tmp_path / "run" / t0["frame"]) as im:
        assert im.size == (640, 352)
    assert t0["frame_size"] == [1280, 704]  # what the model saw


def test_failing_observer_never_breaks_the_agent(tmp_path: Path) -> None:
    class Boom:
        def on_tick(self, event: TickEvent) -> None:
            raise RuntimeError("observer bug")

    logs: List[str] = []
    rec = SessionRecorder(tmp_path / "run")
    _agent, history = _run_agent([Boom(), rec], logs=logs)
    assert len(history) == 7
    assert any("observer Boom.on_tick failed" in m for m in logs)
    assert len(_ticks(tmp_path / "run")) == 7


def test_observer_receives_exact_model_frame() -> None:
    seen: List[TickEvent] = []

    class Spy:
        def on_tick(self, event: TickEvent) -> None:
            seen.append(event)

    _run_agent([Spy()], frames=[_solid((1, 2, 3))])
    assert seen and seen[0].frame.size == (1280, 704)
    assert seen[0].frame.getpixel((0, 0)) == (1, 2, 3)
    assert seen[0].guard is not None and seen[0].execution is not None
    assert seen[1].guard is None  # wait tick: no guard, no execution


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def test_replay_html_is_self_contained_and_escapes_model_text(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _run_agent([SessionRecorder(run_dir, build_replay_on_end=False)])
    out = build_replay(run_dir)
    html = out.read_text(encoding="utf-8")

    # The only <script> closers are ours: injected model text cannot break out.
    assert html.count("</script>") == 2
    assert "<script>alert" not in html and "<img src=x" not in html
    data = _embedded_data(html)
    assert len(data["ticks"]) == 7
    assert data["ticks"][3]["text"] == INJECTION  # round-trips exactly
    assert data["session"]["goal"] == "Open the menu & type <b>x</b>"
    assert data["end"]["reason"] == "terminate"
    # No external resources: no http(s) src/href, untrusted text never via innerHTML.
    assert not re.search(r'(src|href)\s*=\s*["\']https?:', html)
    assert "innerHTML" not in html
    # Frames are referenced relatively
    assert all(t["frame"].startswith("frames/") for t in data["ticks"])
    assert data["frames"] == {}


def test_replay_embed_frames_produces_single_file(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _run_agent([SessionRecorder(run_dir, build_replay_on_end=False)])
    out = build_replay(run_dir, output=tmp_path / "single.html", embed_frames=True)
    data = _embedded_data(out.read_text(encoding="utf-8"))
    assert data["frames"]
    assert all(v.startswith("data:image/jpeg;base64,") for v in data["frames"].values())
    assert set(data["frames"]) == {t["frame"] for t in data["ticks"]}


def test_replay_tolerates_truncated_log_and_rejects_bad_frame_paths(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _run_agent([SessionRecorder(run_dir, build_replay_on_end=False)])
    events = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    # simulate a crash: drop session_end, cut the last tick mid-line, poison a frame path
    poisoned = json.loads(events[1])
    poisoned["frame"] = "javascript:alert(1)"
    lines = [events[0], json.dumps(poisoned)] + events[2:-2] + [events[-2][: len(events[-2]) // 2]]
    (run_dir / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = _embedded_data(build_replay(run_dir).read_text(encoding="utf-8"))
    assert data["end"] is None
    assert len(data["ticks"]) == 6
    assert data["ticks"][0]["frame"] is None


def test_cli_replay_flag_builds_html(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "run"
    _run_agent([SessionRecorder(run_dir, build_replay_on_end=False)])
    assert mac_main(["--replay", str(run_dir)]) == 0
    assert (run_dir / "replay.html").is_file()
    assert str(run_dir / "replay.html") in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Shared action description + overlay display model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "atype,guard,dispatched,dry,err,expected",
    [
        (None, None, False, True, None, None),
        ("terminate", "terminate", True, True, None, "terminate"),
        ("click", "dispatched", True, False, None, "executed"),
        ("click", "dispatched", False, True, None, "dry_run"),
        ("click", "rejected: target_changed", False, True, None, "blocked"),
        ("click", "rejected: user_input_pending", False, False, None, "blocked"),
        ("hotkey", "declined_risky", False, False, None, "declined"),
        ("click", "dispatched", False, False, "boom", "error"),
    ],
)
def test_classify_outcome(atype: Optional[str], guard: Optional[str], dispatched: bool, dry: bool, err: Optional[str], expected: Optional[str]) -> None:
    assert classify_outcome(atype, guard, dispatched, dry, err) == expected


def test_describe_action_scroll_and_hotkey() -> None:
    sc = describe_action(ActionStep(action_type=ActionType.SCROLL, x=0.5, y=0.5, params={"dy": -300}), DISPLAY)
    assert sc is not None and sc["kind"] == "scroll" and sc["scroll"] == [0.0, -300.0]
    hk = describe_action(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "c"]}), DISPLAY)
    assert hk is not None and hk["kind"] == "text" and hk["label"] == "cmd+c" and "logical_point" not in hk


def test_overlay_state_markers_fade_trail_and_hud() -> None:
    now = [100.0]
    st = OverlayState(clock=lambda: now[0], marker_hold_s=2.0, marker_lifetime_s=4.0, trail_len=3)
    st.session_start(goal="do the thing", backend="gguf", dry_run=True, display_desc="1470×956pt")
    seen: List[TickEvent] = []

    class Spy:
        def on_tick(self, event: TickEvent) -> None:
            seen.append(event)

    _run_agent([Spy()])
    for ev in seen:
        st.tick(tick_summary(ev))
        now[0] += 0.5

    assert st.ticks == 7
    assert st.compactions == 1
    # trail keeps only the last 3 markers (drag, type, terminate)
    assert [m.atype for m in st.markers] == ["drag", "type", "terminate"]
    typed = st.markers[1]
    assert typed.anchored is False and typed.point == st.last_point  # label sits at the last pointer target
    assert st.alpha(st.markers[-1]) == 1.0
    now[0] += 3.0  # past hold, inside fade
    assert 0.0 < st.alpha(st.markers[-1]) < 1.0
    now[0] += 10.0
    assert st.live_markers() == [] and not st.is_animating()

    hud = st.hud_lines()
    text = "\n".join(t for t, _ in hud)
    assert "DRY-RUN" in text and "gguf" in text and "goal: do the thing" in text
    assert "compactions 1" in text and "tick 7" in text
    assert "(unparseable)" in text
    assert "[blocked]" in text  # drag tick
    st.user_input("new goal please")
    assert st.goal == "new goal please"


def test_overlay_state_collapses_waits() -> None:
    st = OverlayState()
    for i in range(4):
        st.tick({"tick": i, "mode": "wait", "next_wait_sec": 1.0, "action": None})
    assert len(st.stream) == 1 and st.stream[0].count == 4


# ---------------------------------------------------------------------------
# Capture exclusion plumbing (no real screen)
# ---------------------------------------------------------------------------


class _FakeApp:
    def __init__(self, pid: int) -> None:
        self._pid = pid

    def processID(self) -> int:
        return self._pid


class _FakeWin:
    def __init__(self, wid: int, pid: int) -> None:
        self._wid, self._app = wid, _FakeApp(pid)

    def windowID(self) -> int:
        return self._wid

    def owningApplication(self) -> _FakeApp:
        return self._app


class _FakeContent:
    def __init__(self, wins: List[_FakeWin]) -> None:
        self._wins = wins

    def windows(self) -> List[_FakeWin]:
        return self._wins


def test_capturer_sck_exclusion_by_window_id_and_own_process() -> None:
    import os

    cap = MacScreenCapturer.__new__(MacScreenCapturer)  # skip backend probing
    cap.excluded_window_ids = set()
    cap.exclude_current_process_windows = False
    content = _FakeContent([_FakeWin(1, 999), _FakeWin(2, os.getpid()), _FakeWin(3, 998)])
    assert cap._sck_excluded_windows(content) == []  # default: nothing excluded (old behaviour)
    cap.excluded_window_ids = {3}
    assert [w.windowID() for w in cap._sck_excluded_windows(content)] == [3]
    cap.exclude_current_process_windows = True
    assert sorted(w.windowID() for w in cap._sck_excluded_windows(content)) == [2, 3]
    assert sorted(cap.last_excluded_window_ids) == [2, 3]


def test_stripe_fraction_and_exclusion_verdicts() -> None:
    arr = np.zeros((704, 1280, 3), dtype=np.uint8)
    arr[100:200, 100:300:2] = (255, 0, 255)
    arr[100:200, 101:300:2] = (0, 255, 0)
    img = Image.fromarray(arr, mode="RGB")
    rect = (100 / 1280, 100 / 704, 300 / 1280, 200 / 704)
    assert stripe_fraction(img, rect) > 0.95
    assert stripe_fraction(_solid((30, 30, 30)), rect) == 0.0

    good = {"a": {"baseline": 0.0, "negative": 0.0, "positive": 0.4, "negative_after": 0.01}}
    assert evaluate_exclusion(good)[0] is True
    leak = {"a": {"baseline": 0.0, "negative": 0.3, "positive": 0.4, "negative_after": 0.0}}
    ok, verdict = evaluate_exclusion(leak)
    assert ok is False and verdict.startswith("LEAK")
    blind = {"a": {"baseline": 0.0, "negative": 0.0, "positive": 0.02, "negative_after": 0.0}}
    ok, verdict = evaluate_exclusion(blind)
    assert ok is False and verdict.startswith("INCONCLUSIVE")
    assert evaluate_exclusion({})[0] is False
    assert len(calibration_rects(1470, 956)) == 4
