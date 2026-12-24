from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from skydive.mac.backends import WebSocketBackend, encode_frame_jpeg_b64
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


@pytest.mark.parametrize("feedback_capable", [False, True])
def test_ws_local_pixel_veto_keeps_remote_ack_and_reports_non_dispatch(monkeypatch, feedback_capable):
    from skydive.mac.client import MacClientConfig
    from skydive.mac.console import ConsoleAgent, DispatchGate, GatedController
    from tests.test_mac_console import RecQuartz, TARGET

    ws = WebSocketBackend()
    ws.session_info = {"action_feedback": True} if feedback_capable else {}
    sent = []
    replies = iter([
        {"type": "turn", "mode": "act", "action_seq": 9, "action": CLICK.to_dict()},
        {"type": "guard_decision", "ack_id": 4, "status": "dispatched", "dispatched": True,
         "max_target_cos_dist": 0.02},
    ])
    monkeypatch.setattr(ws, "_send_json", sent.append)
    monkeypatch.setattr(ws, "_recv_json", lambda: next(replies))
    before = Image.new("RGB", (1280, 704))
    fresh = _patched(before, (180, 170, 183, 172))  # exactly six changed pixels
    frames = iter([before, fresh])
    capture = SimpleNamespace(capture_frame=lambda **kw: next(frames))
    quartz = RecQuartz()
    controller = GatedController(TARGET, gate=DispatchGate(), dry_run=False, quartz_module=quartz)
    backend = TaskScopedBackend(ws)
    ticks = []
    agent = ConsoleAgent(
        MacClientConfig(backend="ws", dry_run=False, fresh_frame_delay_s=0, enable_global_hotkey_monitor=False),
        backend=backend, capturer=capture, controller=controller, observers=[SimpleNamespace(on_tick=ticks.append)],
        log_fn=lambda _: None,
    )
    tick = agent.run_tick(0, 1.0)
    assert not tick.dispatched and tick.guard_status == "blocked: local_target_changed"
    assert not quartz.posted and ticks[0].execution is None
    assert ticks[0].guard.ack_id == 4 and ticks[0].guard.max_target_cos_dist == 0.02
    assert backend.last_guard_diagnostics == {
        "action_seq": 9, "mode": "pixel", "remote_status": "dispatched", "remote_dispatched": True,
        "local_changed": True, "changed_pixels": 6, "local_block": True,
    }
    assert [msg["type"] for msg in sent] == ["frame", "fresh_frame", "action_result"]
    assert sent[1]["data_b64"] == encode_frame_jpeg_b64(fresh)
    assert sent[1]["user_input_pending"] is False and sent[1]["action_seq"] == 9
    assert not sent[2]["dispatched"] and sent[2]["action_seq"] == 9
    assert sent[2]["error"] and "feedback" not in sent[2]


@pytest.mark.parametrize("mode", ["pixel", "strict", "off"])
@pytest.mark.parametrize("remote_approved", [False, True])
def test_ws_modes_never_relax_remote_guard(monkeypatch, mode, remote_approved):
    ws = WebSocketBackend()
    backend = TaskScopedBackend(ws)
    backend.target_guard = mode
    sent = []
    status = "dispatched" if remote_approved else "rejected: target_changed"
    monkeypatch.setattr(ws, "_send_json", sent.append)
    monkeypatch.setattr(ws, "_recv_json", lambda: {
        "type": "guard_decision", "ack_id": 5, "status": status, "dispatched": remote_approved,
    })
    before = Image.new("RGB", (1280, 704))
    for i, fresh in enumerate([before, _patched(before, (180, 170, 200, 190))], 1):
        result = backend.verify_action(CLICK, i, before, fresh, float(i))
        local_block = remote_approved and mode == "pixel" and i == 2
        assert result.dispatched == (remote_approved and not local_block)
        assert result.status == ("blocked: local_target_changed" if local_block else status)
        assert backend.last_guard_diagnostics["local_block"] is local_block
    assert len(sent) == 2 and all(m["type"] == "fresh_frame" for m in sent)
    assert backend.deferred_guards == 0
    pending = backend.verify_action(CLICK, 3, before, before, 3.0, user_input_pending=True)
    assert not pending.dispatched and sent[-1]["user_input_pending"]
    assert pending.status == ("blocked: local_user_input_pending" if remote_approved else status)


@pytest.mark.parametrize("extra,stable", [([10], True), ([160, 160], True), ([160, 255], False)])
def test_changed_target_waits_for_bounded_local_samples_then_replans(extra, stable):
    from skydive.mac.backends import BackendGuardResult
    from tests.test_mac_verification import Turns, make_agent

    class Rejected(Turns):
        def verify_action(self, action, action_seq, *args, **kwargs):
            assert action_seq == 1
            return BackendGuardResult(1, "rejected: target_changed", False, 0.12)

        def step_frame(self, image, *args, **kwargs):
            self.last_image = image.getpixel((0, 0))[0]
            return super().step_frame(image, *args, **kwargs)

    b = Rejected("click(100,200)", None)
    ticks = []
    agent, q = make_agent(b, lambda: None, observers=[SimpleNamespace(on_tick=ticks.append)])
    frames = iter(Image.new("RGB", (256, 128), (level, 0, 0)) for level in [0, 20, 10, *extra])
    agent._capturer = SimpleNamespace(capture_frame=lambda **kw: next(frames))
    assert not agent.run_tick(0, 0).dispatched
    assert agent.run_tick(1, 1).mode == "wait"
    assert not q.posted and b.frames == [False, True]
    assert b.last_image == extra[-1]
    assert ticks[-1].verification["settle_samples"] == len(extra)
    assert ticks[-1].verification["target_stable"] is stable
    assert len(b.reports) == 1 and not b.reports[0]["dispatched"]
