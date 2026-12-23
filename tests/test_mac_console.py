"""CPU tests for the resident console core (no AppKit, no model, no real input).

A recording fake Quartz module stands in for the OS: ``posted`` lists every CGEventPost the
controller would have made, so "no input reached the OS" is checked directly.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest

from skydive.mac.backends import BackendGuardResult, BackendTurn, LocalGGUFBackend, LocalPyTorchBackend, MacAgentBackend
from skydive.mac.capture import MacScreenCapturer, resize_to_grid
from skydive.mac.client import MacClientConfig, MacDesktopAgent, build_mac_parser
from skydive.mac.console import (
    ConsoleCore,
    ConsoleSafetyMonitor,
    DispatchGate,
    GatedController,
    TaskScopedBackend,
    end_task_session,
    format_tick_lines,
    goal_with_hint,
)
from skydive.mac.permissions import DisplayInfo, PermissionStatus
from skydive.mac.recorder import load_events
from skydive.protocol.ir import ActionStep, ActionType

TARGET = DisplayInfo(1, 0.0, 0.0, 1470.0, 956.0, 2940, 1912, 2.0, True)


class RecQuartz:
    """Minimal Quartz stand-in that records CGEventPost instead of touching the OS."""

    def __init__(self) -> None:
        self.posted: List[Any] = []

    def CGEventCreateMouseEvent(self, _s: Any, ev_type: int, pt: Tuple[float, float], button: int) -> Tuple[str, int, Tuple[float, float]]:
        return ("mouse", ev_type, (float(pt[0]), float(pt[1])))

    def CGEventSetIntegerValueField(self, *_a: Any) -> None:
        return None

    def CGEventCreateKeyboardEvent(self, _s: Any, code: int, down: bool) -> Tuple[str, int, bool]:
        return ("key", code, down)

    def CGEventKeyboardSetUnicodeString(self, *_a: Any) -> None:
        return None

    def CGEventSetFlags(self, *_a: Any) -> None:
        return None

    def CGEventCreateScrollWheelEvent(self, *_a: Any) -> Tuple[str]:
        return ("scroll",)

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        self.posted.append(ev)


def _turn(action: Optional[ActionStep], seq: int) -> BackendTurn:
    return BackendTurn(
        timestamp_s=0.0, mode="act" if action else "wait", stop_reason="x", think="", text="", raw_text="",
        action=action, action_text=action.render_action_text(wrap_tags=False) if action else None, action_seq=seq,
        needs_fresh_frame=action is not None, compacted=False, vis_tokens_fed=0, vis_tokens_dense=0, kv_len=100 + seq,
        decode_ms=1.0, next_wait_sec=0.0,
    )


class StubBackend(MacAgentBackend):
    """Clicks every tick; honours ``user_input_pending`` like the real guards."""

    def __init__(self, action: Optional[ActionStep] = None, decode_s: float = 0.0) -> None:
        self.action = action or ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)
        self.decode_s = decode_s
        self.connects: List[Optional[str]] = []
        self.inputs: List[str] = []
        self.reports: List[Dict[str, Any]] = []
        self.verify_pending: List[bool] = []
        self.real_closes = 0
        self.seq = 0
        self.step_started = threading.Event()

    def connect(self, goal: Optional[str], mode: str = "gui", screen_info: Optional[Dict[str, Any]] = None, reasoning_effort: Optional[str] = None) -> Dict[str, Any]:
        self.connects.append(goal)
        return {"engine": "stub"}

    def step_frame(self, image: Image.Image, timestamp_s: float, *, force_keyframe: bool = False, on_token: Optional[Callable[[str, str], None]] = None) -> BackendTurn:
        self.step_started.set()
        if self.decode_s:
            time.sleep(self.decode_s)
        self.seq += 1
        return _turn(self.action, self.seq)

    def verify_action(self, action: ActionStep, action_seq: int, pre_image: Optional[Image.Image], fresh_image: Image.Image, timestamp_s: float, *, user_input_pending: bool = False) -> BackendGuardResult:
        self.verify_pending.append(user_input_pending)
        if user_input_pending:
            return BackendGuardResult(action_seq, "rejected: user_input_pending", False, 0.0)
        return BackendGuardResult(action_seq, "dispatched", True, 0.0)

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        self.inputs.append(text)

    def report_action_result(self, action_seq: int, timestamp_s: float, dispatched: bool, error: Optional[str] = None) -> None:
        self.reports.append({"seq": action_seq, "dispatched": dispatched, "error": error})

    def compact(self) -> None:
        return

    def close(self) -> None:
        self.real_closes += 1


class StubCapturer:
    def capture_frame(self, *, target_size: Tuple[int, int] = (1280, 704)) -> Image.Image:
        return resize_to_grid(Image.fromarray(np.full((704, 1280, 3), 60, np.uint8)), target_size=target_size)

    def close(self) -> None:
        return


def _perm(platform: str = "test", **_: Any) -> PermissionStatus:
    return PermissionStatus(platform=platform, screen_recording=True, accessibility=True, input_monitoring=True,
                            displays=[TARGET], capture_backend="stub", input_backend="stub", warnings=[])


def _core(tmp_path: Path, backend: MacAgentBackend, *, max_ticks: int = 3, execute_allowed: bool = True,
          startup_check: Any = None, quartz: Optional[RecQuartz] = None,
          platform: str = "test") -> Tuple[ConsoleCore, RecQuartz, List[Tuple[str, Dict[str, Any]]]]:
    q = quartz if quartz is not None else RecQuartz()
    events: List[Tuple[str, Dict[str, Any]]] = []
    cfg = MacClientConfig(backend="ws", fps=200.0, fresh_frame_delay_s=0.0)
    core = ConsoleCore(cfg, backend, runs_dir=tmp_path / "runs", capturer=StubCapturer(), display=TARGET,
                       execute_allowed=execute_allowed, max_ticks=max_ticks,
                       permission_checker=lambda **kw: _perm(platform=platform, **kw),
                       quartz_module=q, log_fn=lambda m: None, on_event=lambda k, p: events.append((k, p)),
                       startup_check=startup_check)
    return core, q, events


def _wait(cond: Callable[[], bool], timeout: float = 5.0) -> None:
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.01)


def _ended(events: List[Tuple[str, Dict[str, Any]]], n: int = 1) -> Callable[[], bool]:
    return lambda: sum(1 for k, _ in events if k == "task_end") >= n


def test_core_starts_dry_run_and_idle_submit_starts_a_task(tmp_path: Path) -> None:
    be = StubBackend()
    core, q, events = _core(tmp_path, be)
    core.start()
    _wait(lambda: core.state == "idle")
    assert core.controller.dry_run is True  # never starts in Execute
    assert be.connects == [None]  # warm-up connect once at launch
    assert core.submit("Open Calculator") == "task"
    _wait(_ended(events))
    assert be.connects == [None, "Open Calculator"]
    assert q.posted == []  # dry-run: nothing reached the OS
    assert be.real_closes == 0  # backend kept loaded across tasks
    core.quit()
    assert core.join(5)
    assert be.real_closes == 1 and core.state == "closed"


def test_goal_with_hint() -> None:
    assert goal_with_hint("Open Calculator", "") == "Open Calculator"
    assert goal_with_hint("Open Calculator", None) == "Open Calculator"
    assert goal_with_hint("Open Calculator", "   ") == "Open Calculator"
    assert goal_with_hint("Open Calculator", " Use Spotlight. ") == "Open Calculator Use Spotlight."


def test_task_hint_reaches_the_model_but_not_the_displayed_goal(tmp_path: Path) -> None:
    be = StubBackend()
    core, _q, events = _core(tmp_path, be, max_ticks=1)
    assert core.task_hint == ""  # off until the settings hand it over
    core.task_hint = "HINT: use cmd+space."
    core.start()
    _wait(lambda: core.state == "idle")
    assert core.submit("Open Calculator") == "task"
    _wait(_ended(events))
    assert be.connects == [None, "Open Calculator HINT: use cmd+space."]
    assert core.goal == "Open Calculator"
    assert [p.get("goal") for k, p in events if k == "state" and p.get("state") == "running"] == ["Open Calculator"]
    core.task_hint = ""  # "" = off: the next task gets the plain goal
    assert core.submit("Open Notes") == "task"
    _wait(_ended(events, 2))
    assert be.connects[-1] == "Open Notes"
    core.quit()
    assert core.join(5)


def test_composing_pauses_dispatch_blocks_and_acks_then_resume_dispatches(tmp_path: Path) -> None:
    be = StubBackend()
    core, q, events = _core(tmp_path, be, max_ticks=4)
    core.start()
    _wait(lambda: core.state == "idle")
    assert core.set_dry_run(False) is True  # Execute (fake Quartz only)
    core.set_composing(True)  # user focused the input box
    core.new_task("click things")
    _wait(lambda: len(be.reports) >= 1)
    time.sleep(0.3)  # loop must now be held: no new decode, nothing posted
    assert q.posted == []
    assert be.seq == 1
    assert be.verify_pending == [True]
    assert be.reports[0] == {"seq": 1, "dispatched": False, "error": "rejected: user_input_pending"}
    core.resume()  # Send / Esc
    _wait(_ended(events))
    assert be.seq == 4
    assert be.verify_pending == [True, False, False, False]
    assert len(q.posted) > 0 and all(r["dispatched"] for r in be.reports[1:])
    core.quit()
    core.join(5)


def test_pause_that_begins_mid_decode_rejects_the_pending_action(tmp_path: Path) -> None:
    be = StubBackend(decode_s=0.3)
    core, q, events = _core(tmp_path, be, max_ticks=2)
    core.start()
    _wait(lambda: core.state == "idle")
    core.set_dry_run(False)
    core.new_task("x")
    be.step_started.wait(5)
    core.pause()  # explicit Pause while the model is decoding
    _wait(lambda: len(be.reports) >= 1)
    assert be.reports[0]["error"] == "rejected: user_input_pending" and q.posted == []
    core.stop_task()
    _wait(_ended(events))
    assert [p for k, p in events if k == "task_end"][0]["reason"] == "stopped: console_stop"
    assert q.posted == []
    core.quit()
    core.join(5)


def test_live_input_semantics_and_slash_commands(tmp_path: Path) -> None:
    be = StubBackend(action=ActionStep(action_type=ActionType.CLICK, x=0.2, y=0.2), decode_s=0.05)
    core, _q, events = _core(tmp_path, be, max_ticks=0)
    core.start()
    _wait(lambda: core.state == "idle")
    assert core.submit("/pause") == "command" and core.gate.paused  # pause before a task is harmless
    core.submit("/go")
    assert core.submit("first goal") == "task"
    _wait(lambda: core.state == "running" and be.seq >= 2)
    assert core.submit("use the search box instead") == "input"
    _wait(lambda: "use the search box instead" in be.inputs)
    assert core.submit("/pause") == "command" and core.gate.explicit
    n = be.seq
    time.sleep(0.3)
    assert be.seq <= n + 1  # held while paused
    core.submit("/go")
    _wait(lambda: be.seq > n + 2)
    assert core.submit("/bogus") == "ignored"
    core.submit("/stop")
    _wait(_ended(events))
    # each task records into its own run directory
    assert core.submit("/new second goal") == "command"
    _wait(lambda: core.state == "running" and core.task_count == 2)
    core.stop_task()
    _wait(_ended(events, 2))
    ends = [p for k, p in events if k == "task_end"]
    assert ends[0]["reason"] == "stopped: console_stop"
    assert ends[0]["run_dir"] != ends[1]["run_dir"]
    for e in ends:
        types = [ev["type"] for ev in load_events(e["run_dir"])]
        assert types[0] == "session_start" and types[-1] == "session_end"
        assert (Path(e["run_dir"]) / "replay.html").is_file()
    inputs = [ev for ev in load_events(ends[0]["run_dir"]) if ev["type"] == "user_input"]
    assert [i["text"] for i in inputs] == ["use the search box instead"]
    assert be.connects == [None, "first goal", "second goal"]
    core.quit()
    core.join(5)


def test_execute_refused_when_console_shares_target_display(tmp_path: Path) -> None:
    core, _q, _e = _core(tmp_path, StubBackend(), execute_allowed=False)
    assert core.set_dry_run(False) is False
    assert core.controller.dry_run is True


def test_failed_capture_self_test_disables_tasks(tmp_path: Path) -> None:
    be = StubBackend()
    core, _q, _e = _core(tmp_path, be, startup_check=lambda: (False, "LEAK"))
    core.start()
    _wait(lambda: core.state == "error")
    assert be.connects == []  # model not even loaded
    assert core.submit("goal") == "ignored"
    core.quit()
    core.join(5)


def test_gated_controller_blocks_paused_under_console_and_keyboard_focus() -> None:
    gate = DispatchGate()
    q = RecQuartz()
    ctl = GatedController(TARGET, dry_run=False, gate=gate, quartz_module=q)
    click = ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)  # (735, 478)pt
    gate.set_explicit(True)
    res = ctl.execute(click)
    assert res.dispatched is False and res.error == "blocked: paused (paused)" and q.posted == []
    gate.set_explicit(False)
    ctl.console_rect = lambda: (700.0, 450.0, 300.0, 200.0)
    res = ctl.execute(click)
    assert res.error == "blocked: target under the console window" and q.posted == []
    ctl.console_rect = lambda: None
    ctl.console_active = lambda: True
    res = ctl.execute(ActionStep(action_type=ActionType.TYPE, params={"text": "hi"}))
    assert res.error == "blocked: console has keyboard focus" and q.posted == []
    assert ctl.execute(click).dispatched is True and q.posted  # clicks still fine while console is frontmost


def test_console_safety_monitor_ignores_cursor_off_target_and_rebaselines() -> None:
    gate = DispatchGate()
    sm = ConsoleSafetyMonitor(gate, target_bounds=(0.0, 0.0, 1470.0, 956.0))
    sm.rebaseline(dispatching=True, cursor=(100.0, 100.0))
    assert sm.check_mouse_override(-200.0, -400.0) is False  # user is on the console display
    assert sm.consume_user_override() is False
    assert sm.check_mouse_override(600.0, 600.0) is True  # user grabbed the target display
    assert sm.consume_user_override() is True
    sm.rebaseline(dispatching=True, cursor=(600.0, 600.0))
    assert sm.check_mouse_override(610.0, 600.0) is False
    gate.set_composing(True)
    assert sm.consume_user_override() is True
    sm.rebaseline(dispatching=False)  # dry-run: no baseline, so mouse use never latches
    gate.set_composing(False)
    assert sm.check_mouse_override(10.0, 10.0) is False


def test_end_task_session_keeps_loaded_weights() -> None:
    class Sess:
        def __init__(self) -> None:
            self.exited = False

        def __enter__(self) -> "Sess":
            return self

        def __exit__(self, *a: Any) -> None:
            self.exited = True

    class FakeModel:
        def __init__(self) -> None:
            self.sessions: List[Sess] = []

        def session(self, **kw: Any) -> Sess:
            s = Sess()
            self.sessions.append(s)
            return s

    model = FakeModel()
    be = LocalPyTorchBackend(agent=model)
    proxy = TaskScopedBackend(be)
    for goal in ("a", "b"):
        proxy.connect(goal)
        proxy.close()  # what MacDesktopAgent.run() calls at task end
    assert len(model.sessions) == 2 and all(s.exited for s in model.sessions)
    assert be._agent is model  # weights never unloaded / reloaded


def test_gguf_backend_reconnect_does_not_spawn_second_server(monkeypatch: pytest.MonkeyPatch) -> None:
    be = LocalGGUFBackend(gguf_path="/nonexistent/model.gguf")

    class Alive:
        def poll(self) -> None:
            return None

    be._proc = Alive()  # type: ignore[assignment]
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("relaunched")))
    be._maybe_launch_server()  # must be a no-op
    end_task_session(be)  # and ending a task must not kill it
    assert isinstance(be._proc, Alive)


def test_capture_raw_retries_transient_sck_timeouts() -> None:
    cap = MacScreenCapturer.__new__(MacScreenCapturer)
    cap.backend = "screencapturekit"
    cap.capture_retries = 3
    cap.capture_retry_backoff_s = 0.0
    calls = {"n": 0}

    def flaky() -> Image.Image:
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("SCK busy")
        return Image.new("RGB", (8, 8))

    cap._capture_screencapturekit = flaky  # type: ignore[assignment]
    assert cap.capture_raw().size == (8, 8) and calls["n"] == 3

    def dead() -> Image.Image:
        calls["n"] += 1
        raise TimeoutError("SCK gone")

    calls["n"] = 0
    cap._capture_screencapturekit = dead  # type: ignore[assignment]
    with pytest.raises(TimeoutError):
        cap.capture_raw()
    assert calls["n"] == 4


def test_llamacpp_backend_is_selectable_and_lazy() -> None:
    args = build_mac_parser().parse_args(["--backend", "llamacpp", "--gguf", "m.gguf", "--mmproj", "p.gguf", "--console"])
    assert args.backend == "llamacpp" and args.console is True
    cfg = MacClientConfig(backend="llamacpp", gguf_path="m.gguf", mmproj_path="p.gguf")
    be = MacDesktopAgent._build_backend(cfg)
    assert type(be).__name__ == "LlamaCppNativeBackend"
    assert be._agent is None  # nothing loaded until connect() on the worker thread
    with pytest.raises(ValueError):
        MacDesktopAgent._build_backend(MacClientConfig(backend="llamacpp"))


def test_format_tick_lines() -> None:
    lines = format_tick_lines({"tick": 3, "mode": "act", "think": "go", "action_text": "click(1,2)", "outcome": "blocked",
                               "guard_status": "rejected: user_input_pending", "action": {"logical_point": [10.0, 20.0]}})
    assert lines[0] == ("#3    think  go", "think")
    assert "→ blocked (rejected: user_input_pending)" in lines[1][0] and "@(10,20)pt" in lines[1][0]


# ---------------------------------------------------------------------------
# Regressions from the first real Execute session (runs 20261222-013137-002-task)
# ---------------------------------------------------------------------------


class CursorQuartz(RecQuartz):
    """RecQuartz plus a fake physical cursor: posted mouse events warp it, like the real OS."""

    def __init__(self, cursor: Tuple[float, float] = (735.0, 478.0)) -> None:
        super().__init__()
        self.cursor = cursor

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        super().CGEventPost(_tap, ev)
        if isinstance(ev, tuple) and ev and ev[0] == "mouse":
            self.cursor = ev[2]


def _fake_cursor(monkeypatch: pytest.MonkeyPatch, core: ConsoleCore, q: CursorQuartz) -> None:
    import skydive.mac.console as console_mod

    monkeypatch.setattr(console_mod, "current_cursor", lambda: q.cursor)
    sm = core.safety_monitor
    sm.poll_cursor_override = lambda **_kw: sm.check_mouse_override(*q.cursor)  # type: ignore[method-assign]


def test_cursor_parked_on_target_holds_one_action_not_the_whole_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug: after an executed click the user moved the mouse once and left it on the target
    display. The override latch re-fired on every poll (distance to the *last synthetic* click
    never shrinks and nothing re-baselines without a dispatch), so ticks 054-068 were all
    ``rejected: user_input_pending`` until the user pressed Stop."""
    q = CursorQuartz()
    be = StubBackend(action=ActionStep(action_type=ActionType.CLICK, x=0.9, y=0.8))
    moved = threading.Event()
    orig_step = be.step_frame

    def step(*a: Any, **kw: Any) -> BackendTurn:
        if be.seq == 2 and not moved.is_set():
            q.cursor = (200.0, 300.0)  # the user moves the mouse once (on the target display) and lets go
            moved.set()
        return orig_step(*a, **kw)

    be.step_frame = step  # type: ignore[method-assign]
    core, _q, events = _core(tmp_path, be, max_ticks=8, quartz=q, platform="darwin")
    _fake_cursor(monkeypatch, core, q)
    core.start()
    _wait(lambda: core.state == "idle")
    core.set_dry_run(False)
    core.new_task("click the send button")
    _wait(_ended(events))
    assert be.seq == 8
    assert be.verify_pending.count(True) == 1, be.verify_pending  # the move itself holds one action
    assert be.verify_pending[2] is True and not any(be.verify_pending[3:])
    assert sum(r["dispatched"] for r in be.reports) == 7
    core.quit()
    core.join(5)


def test_mouse_override_is_recent_activity_only() -> None:
    gate = DispatchGate()
    sm = ConsoleSafetyMonitor(gate, target_bounds=(0.0, 0.0, 1470.0, 956.0), override_hold_s=0.2)
    sm.rebaseline(dispatching=True, cursor=(100.0, 100.0))
    assert sm.check_mouse_override(600.0, 600.0) is True
    assert sm.check_mouse_override(600.0, 600.0) is False  # parked: no new movement, no new latch
    assert sm.consume_user_override() is True
    assert sm.consume_user_override() is False
    assert sm.check_mouse_override(700.0, 600.0) is True  # moving again
    time.sleep(0.3)
    assert sm.consume_user_override() is False  # stale movement (e.g. during a long wait) does not hold
    assert sm.hold_reason() is None


def test_compose_state_pauses_only_while_really_composing() -> None:
    from skydive.mac.console import compose_state

    t = 100.0
    # text in the focused box (or IME marked text): composing, however long it takes
    assert compose_state(focused=True, has_text=True, esc_released=False, now=t + 300, last_edit_s=t, focus_since_s=t)[0]
    # focused but empty: short grace, then the agent continues
    assert compose_state(focused=True, has_text=False, esc_released=False, now=t + 1, last_edit_s=None, focus_since_s=t)[0]
    on, detail = compose_state(focused=True, has_text=False, esc_released=False, now=t + 60, last_edit_s=None, focus_since_s=t)
    assert not on and detail == "focused_idle"
    # draft left in the box after clicking elsewhere: holds briefly, then auto-resumes (draft kept)
    assert compose_state(focused=False, has_text=True, esc_released=False, now=t + 2, last_edit_s=t, focus_since_s=t)[0]
    on, detail = compose_state(focused=False, has_text=True, esc_released=False, now=t + 60, last_edit_s=t, focus_since_s=t)
    assert not on and detail == "draft_idle"
    # Esc releases a draft immediately
    assert not compose_state(focused=False, has_text=True, esc_released=True, now=t + 1, last_edit_s=t, focus_since_s=t)[0]


def test_keyboard_action_hands_focus_back_before_typing(tmp_path: Path) -> None:
    """Bug: after Send the console stayed frontmost, so click_and_type was blocked at the last
    moment (``console has keyboard focus``) while the model had been told ``dispatched``."""
    be = StubBackend(action=ActionStep(action_type=ActionType.CLICK_AND_TYPE, x=0.5, y=0.7, params={"text": "你好"}))
    core, q, events = _core(tmp_path, be, max_ticks=2)
    state = {"active": True, "reclaims": 0}

    def reclaim() -> bool:
        state["reclaims"] += 1
        state["active"] = False  # handing focus back to the target app worked
        return True

    core.controller.console_active = lambda: state["active"]
    core.controller.reclaim_focus = reclaim
    core.start()
    _wait(lambda: core.state == "idle")
    core.set_dry_run(False)
    core.new_task("say hi")
    _wait(_ended(events))
    assert state["reclaims"] == 1
    assert be.verify_pending == [False, False]
    assert all(r["dispatched"] and r["error"] is None for r in be.reports)
    assert any(ev[0] == "key" for ev in q.posted)
    core.quit()
    core.join(5)


def test_keyboard_action_still_blocked_gets_a_clear_ack_not_a_silent_block(tmp_path: Path) -> None:
    be = StubBackend(action=ActionStep(action_type=ActionType.TYPE, params={"text": "hi"}))
    core, q, events = _core(tmp_path, be, max_ticks=2)
    core.controller.console_active = lambda: True
    core.controller.reclaim_focus = lambda: False  # e.g. the user is clicking around in the console
    core.start()
    _wait(lambda: core.state == "idle")
    core.set_dry_run(False)
    core.new_task("type")
    _wait(_ended(events))
    # rejected through the guard (the model gets "[ack: rejected: user_input_pending]"), never
    # acked as dispatched and then dropped
    assert be.verify_pending == [True, True]
    assert all(r["error"] == "rejected: user_input_pending" for r in be.reports)
    assert q.posted == []
    assert core.controller.last_hold is not None and "keyboard focus" in core.controller.last_hold[1]
    core.quit()
    core.join(5)


def test_dry_run_does_not_block_typing_on_console_focus() -> None:
    gate = DispatchGate()
    ctl = GatedController(TARGET, dry_run=True, gate=gate, quartz_module=RecQuartz())
    ctl.console_active = lambda: True
    assert ctl.block_reason(ActionStep(action_type=ActionType.TYPE, params={"text": "hi"})) is None


def test_wait_status_text_counts_down() -> None:
    from skydive.mac.console import wait_status

    assert wait_status(None, None, now=5.0) == ""
    assert wait_status(10.0, 10.3, now=22.0) == "Waiting 12 s"
    assert wait_status(10.0, 40.0, now=22.0) == "Waiting 12 s · next check in 18 s"


def test_timeline_collapses_waits_and_tracks_delivery() -> None:
    from skydive.mac.console_ui import Timeline, outcome_badge

    clock = [0.0]
    tl = Timeline(clock=lambda: clock[0])
    tl.user("open Feishu", caption="New task")
    hint = tl.user("别等了你倒是动啊", caption="Sent")
    hint.data["pending"] = True
    for i, t in enumerate((1.0, 2.7, 4.4, 6.1)):
        tl.tick({"tick": i, "t": t, "mode": "wait", "next_wait_sec": 0.25})
    waits = [c for c in tl.cards if c.kind == "wait"]
    assert len(waits) == 1 and waits[0].count == 4 and waits[0].live
    tl.delivered("别等了你倒是动啊", 7.5)
    assert "Delivered" in hint.caption and not hint.data["pending"]
    tl.tick({"tick": 4, "t": 26.0, "mode": "act", "think": "the send box is at the bottom",
             "action_text": 'click(553,716);type("你好")', "outcome": "executed", "guard_status": "dispatched",
             "action": {"type": "click_and_type", "norm": [0.553, 0.716]}, "decode_ms": 1136.7, "kv_len": 2845})
    assert not waits[0].live and Timeline.wait_text(waits[0]) == "Waited 25 s · 4 checks"
    kinds = [c.kind for c in tl.cards]
    assert kinds[-2:] == ["think", "action"]
    act = tl.cards[-1]
    assert act.icon == "keyboard" and act.badge == "Executed" and act.meta == "#4 · 1.1 s · kv 2.8k"
    assert act.point_norm == (0.553, 0.716)
    tl.tick({"tick": 5, "t": 27.0, "mode": "wait"})
    tl.end("Task 1 stopped by you · 6 ticks")
    assert not any(c.live for c in tl.cards if c.kind == "wait")
    assert outcome_badge("blocked", "rejected: user_input_pending", None, "mouse") == ("Held · mouse in use", "held")
    assert outcome_badge("blocked", "rejected: target_changed") == ("Skipped · screen changed", "held")
    assert outcome_badge("blocked", "dispatched", "blocked: console has keyboard focus") == ("Blocked · console had focus", "held")
    assert outcome_badge("dry_run", "dispatched") == ("Dry-run", "dry")


def test_status_model_says_why_and_how_to_resume(tmp_path: Path) -> None:
    from skydive.mac.console_ui import status_model

    core, _q, _e = _core(tmp_path, StubBackend())
    core.state = "running"
    now = time.monotonic()
    assert status_model(core, compose_detail="", wait_text="", now=now)[:2] == ("Running", "ok")
    assert status_model(core, compose_detail="", wait_text="Waiting 12 s", now=now)[:2] == ("Waiting 12 s", "wait")
    core.gate.set_composing(True)
    label, key, banner = status_model(core, compose_detail="composing", wait_text="", now=now)
    assert label == "Paused · composing" and "Enter" in banner and "Esc" in banner
    core.gate.set_composing(False)
    core.gate.set_explicit(True)
    assert "/go" in status_model(core, compose_detail="", wait_text="", now=now)[2]
    core.gate.set_explicit(False)
    core.safety_monitor.last_override_s = now
    label, _k, banner = status_model(core, compose_detail="", wait_text="", now=now)
    assert label == "Held · mouse" and "still" in banner


def test_timeline_compaction_note_does_not_split_a_wait_run() -> None:
    from skydive.mac.console_ui import Timeline

    tl = Timeline()
    tl.tick({"tick": 0, "t": 0.0, "mode": "wait"})
    tl.tick({"tick": 1, "t": 1.7, "mode": "wait", "compacted": True, "kv_len": 1993})
    tl.tick({"tick": 2, "t": 3.4, "mode": "wait"})
    assert [c.kind for c in tl.cards] == ["wait", "system"] and tl.cards[0].count == 3
    tl.tick({"tick": 3, "t": 9.0, "mode": "act", "action_text": "click(1,2)", "action": {"type": "click"}, "outcome": "dry_run"})
    assert not tl.cards[0].live and Timeline.wait_text(tl.cards[0]) == "Waited 9.0 s · 3 checks"


# ---------------------------------------------------------------------------
# Overlay (single-screen) mode
# ---------------------------------------------------------------------------

BAR_Q = (425.0, 876.0, 620.0, 56.0)  # input bar on the target display (Quartz, top-left origin)


def test_mouse_resting_on_overlay_bar_is_not_a_takeover() -> None:
    """Overlay mode: the bar lives on the target display. Clicking / typing in it must not latch
    a mouse takeover (that latch is what held ticks 054-068 in the split console); moving the
    mouse on the page still does."""
    gate = DispatchGate()
    sm = ConsoleSafetyMonitor(gate, target_bounds=(0.0, 0.0, 1470.0, 956.0), override_hold_s=0.3)
    sm.exempt_rects = lambda: [BAR_Q]
    sm.rebaseline(dispatching=True, cursor=(100.0, 100.0))
    assert sm.check_mouse_override(700.0, 900.0) is False  # in the bar, far from the last click
    assert sm.consume_user_override() is False and sm.hold_reason() is None
    assert sm.check_mouse_override(720.0, 905.0) is False  # still in the bar
    assert sm.check_mouse_override(700.0, 500.0) is True  # back on the page: takeover
    assert sm.consume_user_override() is True
    sm.rebaseline(dispatching=False)  # dry-run: the bar never creates a baseline
    assert sm.check_mouse_override(700.0, 900.0) is False
    assert sm.check_mouse_override(100.0, 100.0) is False


def test_model_click_under_overlay_bar_moves_it_aside_then_restores() -> None:
    gate = DispatchGate()
    q = RecQuartz()
    ctl = GatedController(TARGET, dry_run=False, gate=gate, quartz_module=q)
    calls: List[Any] = []

    def dodge(pts: List[Tuple[float, float]]) -> Optional[Callable[[], None]]:
        from skydive.mac.console import points_in_rects

        calls.append(list(pts))
        if not points_in_rects(pts, [BAR_Q], margin=10.0):
            return None
        posted_before = len(q.posted)
        return lambda: calls.append(("restored", posted_before, len(q.posted)))

    ctl.dodge = dodge
    under = ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.94)  # (735, 898.6)pt: under the bar
    res = ctl.execute(under)
    assert res.dispatched is True and res.error is None  # not blocked: the bar stepped aside
    assert calls[0] == [(735.0, pytest.approx(898.64))]
    restored = calls[-1]
    assert restored[0] == "restored" and restored[1] == 0 and restored[2] > 0  # restored only after posting
    calls.clear()
    drag = ActionStep(action_type=ActionType.DRAG, x=0.2, y=0.2, end_x=0.5, end_y=0.94)
    assert ctl.execute(drag).dispatched is True
    assert len(calls[0]) == 2 and calls[-1][0] == "restored"  # drag end point counts too
    calls.clear()
    ctl.dry_run = True
    assert ctl.execute(under).dry_run is True and calls == []  # dry-run never touches the UI

    def broken(_pts: Any) -> None:
        raise TimeoutError("main thread busy")

    ctl.dry_run = False
    ctl.dodge = broken
    n = len(q.posted)
    res = ctl.execute(under)
    assert res.dispatched is False and res.error == "blocked: target under the console bar"
    assert len(q.posted) == n  # never clicks into our own UI


def test_pick_ui_mode() -> None:
    from skydive.mac.console import pick_ui_mode

    other = DisplayInfo(2, -322.0, -858.0, 2048.0, 858.0, 4096, 1716, 2.0, False)
    assert pick_ui_mode("auto", [TARGET, other], TARGET)[0] == "split"  # unchanged default with 2 displays
    assert pick_ui_mode("auto", [TARGET], TARGET)[0] == "overlay"
    assert pick_ui_mode(None, [TARGET], TARGET, console_display=0)[0] == "split"
    assert pick_ui_mode("overlay", [TARGET, other], TARGET)[0] == "overlay"
    assert pick_ui_mode("split", [TARGET], TARGET)[0] == "split"
    args = build_mac_parser().parse_args(["--console", "--ui", "overlay"])
    assert args.ui == "overlay" and build_mac_parser().parse_args(["--console"]).ui == "auto"


def test_overlay_focus_hand_back() -> None:
    from skydive.mac.console_overlay import OverlayFocus

    st = {"active": False, "key": True, "drops": 0, "activations": 0}

    def drop() -> None:
        st["drops"] += 1
        st["key"] = False

    def activate() -> bool:
        st["activations"] += 1
        st["active"] = False
        return True

    f = OverlayFocus(app_active=lambda: st["active"], panel_key=lambda: st["key"], drop_panel_key=drop, activate_target=activate)
    # non-activating panel is key while the app is inactive: still "console has focus"
    assert f.console_has_focus() is True
    assert f.hand_back() is True and st == {"active": False, "key": False, "drops": 1, "activations": 0}
    st.update(active=True, key=True)  # e.g. at launch the console activated itself
    assert f.hand_back() is True and st["drops"] == 2 and st["activations"] == 1
    f.activate_target = lambda: False  # the agent's app could not be activated
    st.update(active=True, key=False)
    assert f.hand_back() is False


def test_overlay_typing_waits_for_panel_focus_hand_back(tmp_path: Path) -> None:
    """After Send the non-activating bar can still be key: the model's typing must first hand
    focus back (and is dispatched), never be typed into our own input box."""
    from skydive.mac.console_overlay import OverlayFocus

    be = StubBackend(action=ActionStep(action_type=ActionType.CLICK_AND_TYPE, x=0.5, y=0.3, params={"text": "你好"}))
    core, q, events = _core(tmp_path, be, max_ticks=2)
    st = {"key": True}
    f = OverlayFocus(app_active=lambda: False, panel_key=lambda: st["key"], drop_panel_key=lambda: st.update(key=False), activate_target=lambda: True)
    core.controller.console_active = f.console_has_focus
    core.controller.reclaim_focus = f.hand_back
    core.start()
    _wait(lambda: core.state == "idle")
    core.set_dry_run(False)
    core.new_task("type hello")
    _wait(_ended(events))
    assert st["key"] is False
    assert be.verify_pending == [False, False]
    assert all(r["dispatched"] for r in be.reports)
    assert any(ev[0] == "key" for ev in q.posted)
    core.quit()
    core.join(5)
