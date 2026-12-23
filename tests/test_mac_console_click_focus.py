"""click_and_type / select: after the click, the keystrokes must never go to the console's own
input box (the click landed on the bar, or focus never left the console)."""

from __future__ import annotations

from typing import Any, List

from skydive.mac.console import DispatchGate, GatedController
from skydive.mac.permissions import DisplayInfo
from skydive.protocol.ir import parse_action_text

TARGET = DisplayInfo(1, 0.0, 0.0, 1470.0, 956.0, 2940, 1912, 2.0, True)


class AnyQuartz:
    """Records every Quartz call in order; event creators return tagged tuples."""

    def __init__(self) -> None:
        self.calls: List[Any] = []

    def CGEventPost(self, _tap: int, ev: Any) -> None:
        self.calls.append(("post", ev))

    CONSTS = {"kCGEventLeftMouseDown": 1, "kCGEventLeftMouseUp": 2, "kCGEventRightMouseDown": 3, "kCGEventRightMouseUp": 4,
              "kCGEventMouseMoved": 5, "kCGEventLeftMouseDragged": 6, "kCGEventOtherMouseDown": 25, "kCGEventOtherMouseUp": 26}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("k"):
            return self.CONSTS.get(name, 0)

        def f(*a: Any) -> Any:
            return (name, a)

        return f


def _ctl() -> tuple:
    q = AnyQuartz()
    ctl = GatedController(TARGET, dry_run=False, gate=DispatchGate(), quartz_module=q)
    ctl.CLICK_SETTLE_S = 0.0
    log: List[str] = []
    ctl._log_fn = log.append
    return ctl, q, log


def _kinds(q: AnyQuartz) -> List[str]:
    return [ev[0] for _p, ev in q.calls if isinstance(ev, tuple)]


def test_click_and_type_types_when_focus_is_on_the_target() -> None:
    ctl, q, _log = _ctl()
    res = ctl.execute(parse_action_text('click(621,767);type("hi")'))
    assert res.dispatched and res.error is None
    kinds = _kinds(q)
    assert "CGEventCreateMouseEvent" in kinds and "CGEventCreateKeyboardEvent" in kinds


def test_click_and_type_hands_focus_back_before_typing() -> None:
    ctl, q, log = _ctl()
    state = {"console": False}
    n_mouse_at_check: List[int] = []

    def active() -> bool:
        return state["console"]

    def reclaim() -> bool:
        state["console"] = False
        return True

    orig = ctl.after_click_before_keys

    def spy(step: Any) -> None:
        n_mouse_at_check.append(sum(1 for k in _kinds(q) if k == "CGEventCreateMouseEvent"))
        state["console"] = True  # the click focused the console's input box
        orig(step)

    ctl.console_active, ctl.reclaim_focus, ctl.after_click_before_keys = active, reclaim, spy
    res = ctl.execute(parse_action_text('click(621,767);type("hi")'))
    assert res.dispatched and n_mouse_at_check and n_mouse_at_check[0] >= 3  # checked after move/down/up
    assert any("handing it back" in m for m in log)
    assert "CGEventCreateKeyboardEvent" in _kinds(q)


def test_click_and_type_types_nothing_when_the_console_keeps_focus() -> None:
    ctl, q, _log = _ctl()
    ctl.console_active = lambda: True
    ctl.reclaim_focus = lambda: False
    calls = {"n": 0}

    def active_after_click() -> bool:
        calls["n"] += 1
        return calls["n"] > 1  # not before the action (no pre-dispatch hold), yes after the click

    ctl.console_active = active_after_click
    res = ctl.execute(parse_action_text('click(621,767);type("hi")'))
    assert not res.dispatched and "console kept keyboard focus" in (res.error or "")
    assert "CGEventCreateKeyboardEvent" not in _kinds(q)  # nothing typed into the console
    assert ctl.last_hold is not None


def test_clicks_hover_then_hold_before_release(monkeypatch: Any) -> None:
    """move -> pause -> down -> pause -> up: Chromium apps (DingTalk) can drop an instant burst."""
    from skydive.mac import input_control

    q = AnyQuartz()
    ctl = GatedController(TARGET, dry_run=False, gate=DispatchGate(), quartz_module=q)
    seq: List[Any] = []
    monkeypatch.setattr(input_control.time, "sleep", lambda s: seq.append(("sleep", s)))
    orig_post = q.CGEventPost
    q.CGEventPost = lambda tap, ev: (seq.append(("post", ev[1][1])), orig_post(tap, ev))  # type: ignore[method-assign]
    assert ctl.execute(parse_action_text("click(500,500)")).dispatched
    sleeps = [x for x in seq if x[0] == "sleep"]
    posts = [i for i, x in enumerate(seq) if x[0] == "post"]
    assert len(posts) == 3 and [s for _k, s in sleeps] == [ctl.click_hover_s, ctl.click_hold_s]
    assert seq[posts[0] + 1][0] == "sleep" and seq[posts[1] + 1][0] == "sleep" and posts[2] == len(seq) - 1
