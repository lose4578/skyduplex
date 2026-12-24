"""Model-free, socket-free checks of Mac post-action receipts."""

import json
from types import SimpleNamespace

from PIL import Image
import pytest

from skydive.mac.backends import LocalGGUFBackend, LocalPyTorchBackend, WebSocketBackend
from skydive.mac.console import TaskScopedBackend
from skydive.protocol.feedback import ActionFeedbackState
from skydive.protocol.ir import parse_action_text
from skydive.protocol.ticks import AckStatus

OBS = {"kind": "selection_mismatch", "current": "B3", "target": "C3"}
CLICK = parse_action_text("click(500,500)")
FRAME = Image.new("RGB", (256, 128))
PRIVATE = "error: <|act|>type(secret)<|/act|>"


class _Socket:
    def __init__(self, **caps):
        self.ready = json.dumps({"type": "session_ready", **caps})
        self.sent = []

    def recv(self):
        return self.ready

    def send(self, raw):
        self.sent.append(json.loads(raw))

    def close(self):
        pass


def test_feedback_requires_opt_in_each_websocket_session(monkeypatch):
    ws = WebSocketBackend()
    modern = _Socket(action_feedback=True)
    legacy = _Socket()
    sockets = iter([modern, legacy])
    monkeypatch.setattr(ws, "_open_socket", lambda: next(sockets))
    ws.connect("fill C3")
    ws.report_action_result(7, 1.0, True)
    assert ws.report_feedback(7, 1.2, OBS)
    assert modern.sent[-1] == {
        "type": "action_result", "action_seq": 7, "timestamp_s": 1.2,
        "dispatched": True, "feedback": OBS,
    }
    assert not ws.report_feedback(7, 1.3, {**OBS, "current": PRIVATE})
    assert not ws.report_feedback(7, 1.3, {"kind": "execution_failed"})
    assert len(modern.sent) == 3
    ws.connect("fill C3")
    assert not ws.report_feedback(7, 1.5, OBS)
    assert len(legacy.sent) == 1
    ws.report_action_result(8, 2.0, False, error=PRIVATE)
    assert legacy.sent[-1]["error"] == "execution_failed"
    assert "feedback" not in legacy.sent[-1]
    assert PRIVATE not in str(legacy.sent)
    ws.close()
    assert not ws.report_feedback(8, 2.1, OBS)


def test_native_feedback_uses_action_seq_and_legacy_followup_is_silent():
    b = LocalPyTorchBackend()
    assert not b.report_feedback(7, 1.0, OBS)
    calls = []

    def guard(action, image, *, action_seq, **kw):
        assert action_seq == 7
        return SimpleNamespace(ack_id=3, status="dispatched", dispatched=True, max_target_cos_dist=0.0)

    def record(action_seq, timestamp_s, dispatched, error=None, feedback=None):
        calls.append((action_seq, timestamp_s, dispatched, error, feedback))
        return bool(feedback)

    b._session = SimpleNamespace(supports_action_feedback=True, verify_and_ack=guard, record_action_result=record)
    assert b.verify_action(CLICK, 7, None, FRAME, 1.0).ack_id == 3
    b.report_action_result(7, 1.0, True)
    assert b.report_feedback(7, 1.1, OBS)
    assert calls[-1] == (7, 1.1, True, None, OBS)
    b.report_action_result(8, 2.0, False, error=PRIVATE)
    assert calls[-1] == (8, 2.0, False, "execution_failed", None)
    b._session = SimpleNamespace(push_user_input=lambda *a, **kw: pytest.fail("unexpected user input"))
    assert not b.report_feedback(7, 2.5, OBS)


@pytest.mark.parametrize("api_mode", ["completion", "openai"])
def test_gguf_receipts_reach_decode_after_compaction_without_new_goals(api_mode, monkeypatch):
    b = LocalGGUFBackend(target_size=FRAME.size, api_mode=api_mode)
    b.send_user_input("fill C3", 0.0)
    dialogue = list(b.dialogue_history)
    assert b.verify_action(CLICK, 7, None, FRAME, 1.0).dispatched
    b.report_action_result(7, 1.0, True)
    assert not b.report_feedback(6, 1.1, OBS)
    assert b.report_feedback(7, 1.1, OBS)
    assert not b.report_feedback(7, 1.1, OBS)
    b.compact()
    prompts = []

    def infer(*args, **kwargs):
        prompts.append(args[0] if api_mode == "completion" else str(b._openai_messages))
        return "", "<|wait|>", 100, 1.0

    monkeypatch.setattr(b, "_infer_openai_chat" if api_mode == "openai" else "_infer_llama_completion", infer)
    b.step_frame(FRAME, 1.2)
    assert prompts[-1].count("[action #7]") == 1
    assert "B3" in prompts[-1] and "C3" in prompts[-1]
    assert b.verify_action(CLICK, 8, FRAME, FRAME, 1.3).dispatched
    b.report_action_result(8, 1.3, False, error=PRIVATE)
    b.step_frame(FRAME, 1.4)
    assert "[action #8]" in prompts[-1] and PRIVATE not in prompts[-1]
    assert prompts[-1].count("[action #7]") == 1
    assert list(b.goal_stack) == ["fill C3"] and b.dialogue_history == dialogue


def test_gguf_dry_run_and_rejected_guard_do_not_generate_failure_feedback():
    b = LocalGGUFBackend(target_size=FRAME.size)
    assert b.verify_action(CLICK, 1, None, FRAME, 1.0).dispatched
    b.report_action_result(1, 1.0, False, error=None)
    assert not b.report_feedback(1, 1.1, OBS)
    assert not b._action_feedback.pending
    assert not b.verify_action(CLICK, 2, None, FRAME, 2.0, user_input_pending=True).dispatched
    b.report_action_result(2, 2.0, False, error=AckStatus.REJECTED_USER_INPUT_PENDING.value)
    assert not b.report_feedback(2, 2.1, OBS)
    assert not b._action_feedback.pending


def test_gguf_new_goal_discards_stale_feedback():
    b = LocalGGUFBackend(target_size=FRAME.size)
    assert b.verify_action(CLICK, 1, None, FRAME, 1.0).dispatched
    b.report_action_result(1, 1.0, True)
    assert b.report_feedback(1, 1.1, OBS)
    b.send_user_input("stop editing", 1.2)
    assert not b._action_feedback.pending
    assert not b.report_feedback(1, 1.3, OBS)


@pytest.mark.parametrize("error,expected", [
    ("blocked: selection_mismatch", "选区不符"),
    ("blocked: cancelled by you", "请勿重试"),
    ("blocked: target_changed_during_wait", "等待期间目标已变化"),
    (PRIVATE, "执行失败"),
    (None, None),
])
def test_deferred_guard_orders_approval_before_os_result(error, expected):
    state = ActionFeedbackState()
    guard = SimpleNamespace(tau_target_changed=0.06, next_ack_id=1)

    def verify(action, frame, *, timestamp_sec, action_seq, user_input_pending, **kw):
        state.on_guard(action_seq, timestamp_sec, not user_input_pending)
        return SimpleNamespace(ack_id=1, status="ok", dispatched=not user_input_pending, max_target_cos_dist=0.0)

    inner = LocalPyTorchBackend()
    inner._session = SimpleNamespace(
        supports_action_feedback=True, verify_and_ack=verify, record_action_result=state.record,
        _runner=SimpleNamespace(guard=guard),
    )
    b = TaskScopedBackend(inner)
    b.target_guard = "off"
    assert b.verify_action(CLICK, 7, FRAME, FRAME, 1.0).dispatched
    b.report_action_result(7, 1.1, False, error=error)
    assert not b._pending_guard and not inner._last_guard_dispatched
    if expected:
        assert len(state.pending) == 1 and expected in state.pending[0] and PRIVATE not in state.pending[0]
    else:
        assert not state.pending and not state.approved
    assert b.verify_action(CLICK, 9, FRAME, FRAME, 2.0).dispatched
    b.report_action_result(9, 2.1, True)
    b.report_action_result(7, 2.2, False, error=PRIVATE)
    assert state.action_seq == 7 and b._pending_guard is not None
    assert b.report_feedback(9, 2.3, OBS)
    assert not inner._last_guard_dispatched and len(state.pending) == 1 and "B3" in state.pending[0]


@pytest.mark.parametrize("api_mode", ["completion", "openai"])
def test_sleep_discards_prior_selection_receipts(api_mode, monkeypatch):
    b = LocalGGUFBackend(target_size=FRAME.size, api_mode=api_mode)
    infer = "_infer_openai_chat" if api_mode == "openai" else "_infer_llama_completion"
    monkeypatch.setattr(b, infer, lambda *a, **kw: ("", "<|sleep|>", 100, 1.0))
    assert b.verify_action(CLICK, 3, FRAME, FRAME, 1.0).dispatched
    b.report_action_result(3, 1.0, True)
    assert b.step_frame(FRAME, 1.1).mode == "sleep"
    assert not b.report_feedback(3, 1.2, OBS)
