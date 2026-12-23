from types import SimpleNamespace

import numpy as np
from PIL import Image

from skydive.mac.console import TaskScopedBackend, target_pixels_changed
from skydive.mac.console_config import FIELD_BY_KEY, defaults
from skydive.protocol.ir import parse_action_text


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (704, 1280, 3), dtype=np.uint8))


def _patched(img, box, value=255):
    a = np.asarray(img).copy()
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1] = value
    return Image.fromarray(a)


CLICK = parse_action_text("click(143,253)")  # pixel (183, 178): cell row 5, col 5


def test_target_pixels_changed():
    f = _frame()
    assert not target_pixels_changed(CLICK, f, f)
    assert not target_pixels_changed(CLICK, f, _patched(f, (489, 73, 535, 85)))  # far away (nav bar)
    assert target_pixels_changed(CLICK, f, _patched(f, (180, 170, 200, 190)))  # on the target
    assert target_pixels_changed(CLICK, None, f)  # unknown -> strict
    zoom = parse_action_text("zoom(600,600,700,700)")
    assert zoom.bbox is not None
    assert target_pixels_changed(zoom, f, _patched(f, (800, 440, 840, 470)))


class _Guard:
    tau_target_changed = 0.06
    next_ack_id = 7


class _Inner:
    def __init__(self):
        self.guard = _Guard()
        self._session = SimpleNamespace(_runner=SimpleNamespace(guard=self.guard))
        self.seen = []
        self.calls = []

    def verify_action(self, action, seq, pre, fresh, ts, *, user_input_pending=False):
        self.seen.append(self.guard.tau_target_changed)
        self.calls.append(("verify", seq, user_input_pending))
        return "ok"

    def report_action_result(self, seq, ts, dispatched, error=None):
        self.calls.append(("report", seq, dispatched))

    def step_frame(self, image, ts, *, force_keyframe=False, on_token=None):
        self.calls.append(("step", ts))

    def connect(self, goal, mode="gui", screen_info=None, reasoning_effort=None):
        self.calls.append(("connect", goal))


def test_task_scoped_backend_target_guard_modes():
    f = _frame()
    far = _patched(f, (489, 73, 535, 85))
    near = _patched(f, (180, 170, 200, 190))
    inner = _Inner()
    b = TaskScopedBackend(inner)
    assert b.target_guard == "pixel"
    b.target_guard = "off"
    b.verify_action(CLICK, 1, f, near, 1.0)
    b.target_guard = "pixel"
    b.verify_action(CLICK, 2, f, far, 1.0)
    b.verify_action(CLICK, 3, f, near, 1.0)
    b.target_guard = "strict"
    b.verify_action(CLICK, 4, f, far, 1.0)
    assert inner.seen == [float("inf"), float("inf"), 0.06, 0.06]
    assert inner.guard.tau_target_changed == 0.06  # always restored


def test_task_scoped_backend_without_guard_is_untouched():
    class Plain:
        def verify_action(self, *a, **k):
            return "plain"

    b = TaskScopedBackend(Plain())
    assert b.verify_action(CLICK, 1, _frame(), _frame(1), 1.0) == "plain"


def test_target_guard_setting_defaults_pixel():
    f = FIELD_BY_KEY["target_guard"]
    assert f.section == "safety" and f.hot
    assert defaults()["target_guard"] == "pixel"


def test_deferred_guard_clicks_first_then_acks_in_order():
    f = _frame()
    inner = _Inner()
    b = TaskScopedBackend(inner)  # default "pixel": identical frames defer cleanly without ViT stall
    res = b.verify_action(CLICK, 1, f, f, 1.0)
    assert res.dispatched and res.status == "dispatched" and res.ack_id == 7
    assert inner.calls == []  # no encode before the click
    b.report_action_result(1, 1.0, dispatched=True)
    # a dispatched click keeps its guard pending: the ~1 s re-encode must not delay the tick event
    assert inner.calls == [("report", 1, True)] and b._pending_guard is not None
    b.step_frame(f, 2.0)  # ...it runs at the next backend call, before the next frame
    assert inner.calls == [("report", 1, True), ("verify", 1, False), ("step", 2.0)]
    assert inner.seen == [float("inf")] and inner.guard.tau_target_changed == 0.06
    assert b._pending_guard is None

    # Declined/failed dispatch flushes deferred guard at once with user_input_pending=True (never fake dispatched!)
    b.verify_action(CLICK, 2, f, f, 3.0)
    b.report_action_result(2, 3.0, dispatched=False, error="user_declined")
    assert inner.calls[-2:] == [("verify", 2, True), ("report", 2, False)]
    assert b._pending_guard is None


def test_deferred_guard_flushes_before_next_frame_and_drops_on_new_session():
    f = _frame()
    inner = _Inner()
    b = TaskScopedBackend(inner)
    b.verify_action(CLICK, 1, f, f, 1.0)
    b.step_frame(f, 2.0)  # e.g. dispatch raised before report_action_result
    assert inner.calls == [("verify", 1, False), ("step", 2.0)]
    b.verify_action(CLICK, 2, f, f, 3.0)
    b.connect("new task")
    assert inner.calls[-1] == ("connect", "new task") and ("verify", 2, False) not in inner.calls


def test_user_input_pending_and_real_pixel_change_stay_synchronous():
    f = _frame()
    near = _patched(f, (180, 170, 200, 190))
    inner = _Inner()
    b = TaskScopedBackend(inner)
    b.verify_action(CLICK, 1, f, f, 1.0, user_input_pending=True)
    assert inner.calls == [("verify", 1, True)]
    b.target_guard = "pixel"
    b.verify_action(CLICK, 2, f, near, 2.0)
    assert inner.calls[-1] == ("verify", 2, False) and inner.seen[-1] == 0.06


def test_console_agent_run_tick_flushes_pending_guard_before_capture(monkeypatch):
    import time

    from skydive.mac.client import MacClientConfig, MacDesktopAgent
    from skydive.mac.console import ConsoleAgent

    f = _frame()
    inner = _Inner()
    real_verify = inner.verify_action

    def slow_verify(*a, **k):
        time.sleep(0.02)  # stands in for the fresh-frame ViT encode
        return real_verify(*a, **k)

    inner.verify_action = slow_verify
    b = TaskScopedBackend(inner)
    agent = ConsoleAgent(MacClientConfig(backend="ws"), backend=b, capturer=object(), controller=object(), log_fn=lambda m: None)

    def base_tick(self, tick_idx, timestamp_s, **kw):  # the base tick starts with the capture
        inner.calls.append(("capture", tick_idx))

    monkeypatch.setattr(MacDesktopAgent, "run_tick", base_tick)
    b.verify_action(CLICK, 1, f, f, 1.0)
    b.report_action_result(1, 1.0, dispatched=True)
    assert b._pending_guard is not None
    agent.run_tick(2, 2.0)
    assert inner.calls == [("report", 1, True), ("verify", 1, False), ("capture", 2)]
    assert b._pending_guard is None and agent.last_flush_ms >= 15.0
    agent.run_tick(3, 3.0)  # nothing pending: no flush, no time
    assert inner.calls[-1] == ("capture", 3) and agent.last_flush_ms == 0.0
