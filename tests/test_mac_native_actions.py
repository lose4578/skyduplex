"""Exercise the actual controller and recorder against in-memory AX and Quartz doubles."""
from dataclasses import replace
import json

import pytest

from skydive.mac import ax_controls, ax_text, native_actions
from skydive.mac.console import DispatchGate, GatedController
from skydive.mac.native_actions import NativeActions
from skydive.mac.recorder import SessionRecorder, load_events
from skydive.protocol.ir import parse_action_text
from tests.test_mac_console import RecQuartz, TARGET
from tests.test_mac_verification import Turns, make_agent

DING = "com.alibaba.DingTalkMac"
CLICK = "click(500,500)"
COMBO = 'click(500,500);type("你好🚀")'
TYPE = 'type("你好🚀")'
SECRET = "本地原稿"


class Field:
    def __init__(self):
        self.value = ""
        self.role = "AXTextArea"
        self.subrole = ""
        self.app = DING
        self.pid = 1
        self.window = 2
        self.element = 3
        self.failure = False
        self.writes = 0
        self.focus = True

    def read(self, expected=None):
        if not self.focus:
            return None
        return ax_text.TextSnapshot(self.app, self.role, self.subrole, self.pid, self.window,
                                    self.element, not self.value, ax_text._digest(self.value))

    def write(self, text, *, replace, fallback, expected, require_snapshot, can_dispatch):
        assert require_snapshot and can_dispatch()
        self.writes += 1
        assert expected == self.read()
        if self.failure:
            return ax_text.TextResult("failed", "AXSelectedText", False, "no_write", None, self.app)
        self.value = text if replace else self.value + text
        return ax_text.TextResult("verified", "AXSelectedText", True, None, self.read(), self.app)

    def control(self, send=False):
        return ax_controls.AXControl(
            self.pid, self.app, self.window, 4 if send else self.element,
            "AXButton" if send else self.role, None, True, send, not send,
            False, False, not send, not send, 735, 478, (1, 2, 3, -1),
        )

    def run(self, action):
        return self.ctl.execute(parse_action_text(action))


@pytest.fixture
def field(monkeypatch):
    f = Field()
    f.quartz = RecQuartz()
    f.ctl = GatedController(
        TARGET, gate=DispatchGate(), dry_run=False, quartz_module=f.quartz, native_actions=NativeActions(),
    )
    f.ctl.click_hover_s = f.ctl.click_hold_s = f.ctl.CLICK_SETTLE_S = 0
    f.hit = f.control()
    monkeypatch.setattr(native_actions, "_front_app", lambda: f.app)
    monkeypatch.setattr(ax_text, "read_text_snapshot", f.read)
    monkeypatch.setattr(ax_text, "write_text", f.write)
    monkeypatch.setattr(ax_controls, "hit_test", lambda *xy: f.hit)
    monkeypatch.setattr(ax_controls, "try_focus", lambda c, **kw: ax_controls.AXAction(True, True))
    monkeypatch.setattr(ax_controls, "is_focused", lambda c: f.focus)
    return f


def test_dry_run_and_declined_prompt_do_not_touch_ax(field, monkeypatch):
    monkeypatch.setattr(ax_controls, "hit_test", lambda *a: pytest.fail("hit in dry run"))
    monkeypatch.setattr(ax_text, "read_text_snapshot", lambda *a: pytest.fail("read in dry run"))
    field.ctl.dry_run = True
    assert field.run(COMBO).dry_run
    field.ctl.dry_run = False
    field.ctl.confirm_mode = "each"
    field.ctl.confirm_action = lambda *a: False
    assert not field.run(TYPE).dispatched
    assert not field.quartz.posted and field.writes == 0


def test_mocks_never_dispatch_native_implicitly():
    c = GatedController(TARGET, gate=DispatchGate(), dry_run=False, quartz_module=RecQuartz())
    assert c.execute(parse_action_text(TYPE)).dispatched
    assert c.native_actions is None


def test_compound_focus_and_repeated_type_are_idempotent(field):
    r = field.run(COMBO)
    assert r.dispatched and r.native == {"focus": "AXFocused", "method": "AXSelectedText", "text_verified": True}
    assert field.run(TYPE).native["method"] == "unchanged"
    assert field.value == "你好🚀" and field.writes == 1
    assert not field.quartz.posted


@pytest.mark.parametrize("app,expected", [
    ("com.apple.Spotlight", True), ("com.apple.campo", True), (DING, False),
])
def test_only_verified_spotlight_search_requests_settling(field, app, expected):
    field.app, field.role, field.subrole = app, "AXTextField", "AXSearchField"
    assert field.run(TYPE).native.get("spotlight_query", False) is expected
    field.failure = True
    assert "spotlight_query" not in field.run(TYPE).native


def test_pointer_evidence_reports_only_events_actually_posted(field):
    assert field.run(CLICK).native["mouse_posted"] == ["move", "leftDown", "leftUp"]
    assert field.run("move(500,500)").native["mouse_posted"] == ["move"]
    def fail_on_press(tap, event):
        if event[1] == 1:
            raise RuntimeError("press failed")
    field.quartz.CGEventPost = fail_on_press
    failed = field.run(CLICK)
    assert not failed.dispatched and failed.native["mouse_posted"] == ["move"]


@pytest.mark.parametrize("missing", ["unknown", "secure", "disabled", "different", "lost_focus"])
def test_never_clear_or_type_into_previous_field(field, missing):
    if missing == "unknown":
        field.hit = None
    elif missing == "secure":
        field.hit = replace(field.hit, is_secure=True, refs=field.hit._refs)
    elif missing == "disabled":
        field.hit = replace(field.hit, enabled=False, refs=field.hit._refs)
    elif missing == "different":
        field.element += 1
    else:
        field.focus = False
    assert not field.run(COMBO).dispatched
    assert not field.quartz.posted and not field.writes


def test_press_timeout_does_not_fall_through_to_mouse(field, monkeypatch):
    field.hit = replace(field.hit, role="AXButton", is_text=False, can_press=True, refs=field.hit._refs)
    monkeypatch.setattr(ax_controls, "try_press", lambda c, **kw: ax_controls.AXAction(True, False, "ax_unverified"))
    assert not field.run(CLICK).dispatched
    assert not field.quartz.posted


def test_pause_during_lookup_stops_approved_input(field, monkeypatch):
    def paused(value, *, can_dispatch, **kwargs):
        assert can_dispatch()
        field.ctl.gate.set_explicit(True)
        assert not can_dispatch()
        return ax_text.TextResult("failed", "none", False, "cancelled", None, DING)

    monkeypatch.setattr(ax_text, "write_text", paused)
    assert field.run(TYPE).error == "blocked: user_override"
    assert not field.writes and not field.quartz.posted


@pytest.mark.parametrize("action", [CLICK, 'key("enter")', 'key("cmd+return")', 'hotkey("ctrl+enter")'])
def test_unverified_or_changed_draft_never_submits(field, action):
    field.value = SECRET
    assert not field.run(TYPE).dispatched
    field.hit = field.control(send=True)
    assert not field.run(action).dispatched
    field.value = ""
    assert field.run(TYPE).dispatched
    field.value = "different"
    assert not field.run(action).dispatched
    assert not field.quartz.posted


def test_no_submission_after_failed_readback(field):
    field.failure = True
    outcome = field.run(TYPE)
    assert not outcome.dispatched and outcome.native["text_error"] == "no_write"
    field.hit = None
    assert not field.run(CLICK).dispatched
    field.hit = field.control(send=True)
    assert not field.run(CLICK).dispatched
    assert not field.run('key("enter")').dispatched
    assert not field.quartz.posted


def test_opaque_click_can_recover_outside_chat(field):
    field.app, field.hit = "sample.editor", None
    assert not field.run(COMBO).dispatched
    assert field.run(CLICK).dispatched
    assert len(field.quartz.posted) == 3


def test_select_only_commits_into_verified_combo(field):
    action = 'select(500,500,"blue")'
    assert not field.run(action).dispatched and not field.writes
    field.app, field.role, field.value = "sample.editor", "AXComboBox", "red"
    field.hit = field.control()
    assert field.run(action).dispatched and field.value == "blue"
    assert len(field.quartz.posted) == 2
    field.hit = field.control(send=True)
    assert not field.run(CLICK).dispatched


def test_timeline_and_text_log_show_verified_method(field):
    from types import SimpleNamespace
    from skydive.mac.console import format_tick_lines
    from skydive.mac.console_ui import Timeline, outcome_badge
    from skydive.mac.visualizer import tick_summary

    records = []
    agent, _ = make_agent(Turns(TYPE), lambda: None, observers=[
        SimpleNamespace(on_tick=lambda event: records.append(tick_summary(event))),
    ])
    agent._controller.native_actions = NativeActions()
    agent.run("test", max_ticks=1, interactive_stdin=False)
    timeline = Timeline()
    timeline.tick(records[0])
    assert "AXSelectedText · text verified" in timeline.cards[-1].meta
    assert "AXSelectedText · text verified" in format_tick_lines(records[0])[0][0]
    assert outcome_badge("blocked", "blocked: draft_changed") == ("Draft changed", "held")


def test_search_never_arms_a_message_and_does_not_block_search_enter(field):
    field.role = "AXTextField"
    field.subrole = "AXSearchField"
    assert field.run(TYPE).dispatched
    field.hit = field.control(send=True)
    assert not field.run(CLICK).dispatched
    assert field.run('key("return")').dispatched


@pytest.mark.parametrize("change", ["window", "pid", "element", "focus", "address", "user_input"])
def test_send_requires_same_verified_control_and_task(field, change, monkeypatch):
    assert field.run(TYPE).dispatched
    field.hit = field.control(send=True)
    if change == "focus":
        field.focus = False
    elif change == "address":
        targets = iter([field.hit, None])
        monkeypatch.setattr(ax_controls, "hit_test", lambda *a: next(targets))
    elif change == "user_input":
        field.ctl.reset_native_actions()
    else:
        setattr(field, change, 99)
    assert not field.run(CLICK).dispatched
    assert not field.quartz.posted


def test_single_send_consumes_consent_even_if_ui_clears_quickly(field):
    assert field.run(TYPE).dispatched
    field.hit = field.control(send=True)
    def post(tap, ev):
        field.quartz.posted.append(ev)
        field.value = ""
    field.quartz.CGEventPost = post
    sent = field.run(CLICK)
    assert sent.dispatched and sent.native == {
        "draft_verified": True, "after_submit": "empty", "mouse_posted": ["move", "leftDown", "leftUp"],
    }
    assert not field.run(CLICK).dispatched
    assert not field.run(TYPE).dispatched
    assert not field.run('key("enter")').dispatched
    assert len(field.quartz.posted) == 3 and field.writes == 1


def test_press_enter_sent_once_even_when_no_ui_update(field):
    assert field.run(TYPE).dispatched
    r = field.run('key("enter")')
    assert r.dispatched and r.native["after_submit"] == "unchanged"
    assert not field.run('key("enter")').dispatched
    assert len(field.quartz.posted) == 2


def test_send_hint_before_enter_can_use_same_verified_draft(field):
    assert field.run(TYPE).dispatched
    field.ctl.native_actions.follow_up("点击发送")
    field.hit = field.control(send=True)
    assert field.run(CLICK).dispatched
    assert not field.run(CLICK).dispatched
    assert len(field.quartz.posted) == 3


def test_default_dingtalk_hint_respects_custom_and_disabled_hints():
    from skydive.mac.console import DEFAULT_TASK_HINT, goal_with_hint

    goal = "用钉钉发条测试消息"
    assert "发送按钮" in goal_with_hint(goal, DEFAULT_TASK_HINT)
    assert "拼音" in goal_with_hint(goal, DEFAULT_TASK_HINT)
    assert goal_with_hint(goal, "") == goal
    assert goal_with_hint(goal, "custom") == goal + " custom"
    assert goal_with_hint("打开计算器", DEFAULT_TASK_HINT) == "打开计算器 " + DEFAULT_TASK_HINT


def _draft_after_enter(field, monkeypatch, *, edit="\n", next_action=CLICK):
    """Replay ticks 9–11 using the real ConsoleAgent and GatedController."""
    class DraftTurns(Turns):
        def step_frame(self, *args, **kwargs):
            turn = super().step_frame(*args, **kwargs)
            return turn if turn.action else replace(turn, mode="sleep", stop_reason="sleep")

    backend = DraftTurns(TYPE, 'key("enter")', None, next_action, CLICK)
    agent, quartz = make_agent(backend, lambda: None)
    agent._controller.native_actions = NativeActions()
    post = quartz.CGEventPost

    def edit_on_release(tap, event):
        post(tap, event)
        if event == ("key", 0x24, False):
            field.value += edit
        elif event[:2] == ("mouse", 2):  # Send clears the editor on left mouse up.
            field.value = ""

    def is_newline_edit(before, after):
        return (before == typed and after == field.read() and field.value.endswith("\n")
                and ax_text.matches_text(before, field.value[:-1]))

    monkeypatch.setattr(quartz, "CGEventPost", edit_on_release)
    monkeypatch.setattr(ax_text, "is_newline_edit", is_newline_edit)
    assert agent.run_tick(9, 9.0).dispatched
    typed = field.read()
    assert field.value == "你好🚀" and field.writes == 1 and not quartz.posted
    assert agent.run_tick(10, 10.0).dispatched
    assert agent.verifier.evidence["native"]["after_submit"] == ("newline" if edit == "\n" else "changed")
    assert agent.run_tick(11, 11.0).mode == "sleep"
    assert backend.frames == [False, False, True]
    assert quartz.posted == [("key", 0x24, True), ("key", 0x24, False)]
    field.hit = field.control(send=True)
    return agent, backend, quartz


def test_console_follow_up_after_newline_allows_one_verified_send_click(field, monkeypatch):
    agent, backend, quartz = _draft_after_enter(field, monkeypatch)
    assert field.value == "你好🚀\n"
    agent.inbox.append(("input", "没法送啊，发送"))
    assert agent.run_tick(12, 12.0).dispatched
    assert backend.inputs == ["没法送啊，发送"] and backend.frames[-1]
    assert agent.verifier.evidence["native"] == {
        "draft_verified": True, "after_submit": "empty", "mouse_posted": ["move", "leftDown", "leftUp"],
    }
    assert field.value == "" and field.writes == 1
    assert not agent.run_tick(13, 13.0).dispatched
    assert [ev[:2] for ev in quartz.posted[2:]] == [("mouse", 5), ("mouse", 1), ("mouse", 2)]


@pytest.mark.parametrize("case", ["other_edit", "modified_later", "other_editor", "cancel", "new_goal", "enter"])
def test_console_follow_up_cannot_reuse_unsafe_or_unrelated_draft(field, monkeypatch, case):
    agent, backend, quartz = _draft_after_enter(
        field, monkeypatch,
        edit="改过的正文\n" if case == "other_edit" else "\n",
        next_action='key("enter")' if case == "enter" else CLICK,
    )
    if case == "modified_later":
        field.value += "改过的正文"
    elif case == "other_editor":
        field.element += 1
    message = {"cancel": "先不要发送", "new_goal": "换个联系人再发送"}.get(case, "没法送啊，发送")
    agent.inbox.append(("input", message))
    kept = field.value
    result = agent.run_tick(12, 12.0)
    reason = {
        "enter": "use_send_button", "modified_later": "draft_changed", "other_editor": "draft_changed",
    }.get(case, "draft_unverified")
    assert not result.dispatched and result.guard_status == f"blocked: {reason}"
    assert backend.inputs == [message] and backend.frames[-1]
    assert field.value == kept and field.writes == 1
    assert quartz.posted == [("key", 0x24, True), ("key", 0x24, False)]


def test_console_holds_and_records_failure_without_ax_data(field, tmp_path):
    field.failure = True
    backend = Turns(TYPE, CLICK)
    agent, quartz = make_agent(backend, lambda: None, observers=[SessionRecorder(tmp_path/'run')])
    agent._controller.native_actions = NativeActions()
    field.hit = field.control(send=True)
    history = agent.run("test", max_ticks=2, interactive_stdin=False)
    assert backend.frames == [False, True] and not quartz.posted
    assert [t.dispatched for t in history] == [False, False]
    ticks = [e for e in load_events(tmp_path/"run") if e['type']=="tick"]
    assert ticks[0]["verification"]["native"]["text_error"] == "no_write"
    assert ticks[1]["verification"]["blocked"] == "draft_unverified"
    assert DING not in json.dumps(ticks) and "digest" not in str(ticks)


@pytest.mark.parametrize("failure", ["target_missing", "disabled", "cancelled"])
def test_failed_replacement_cannot_submit_the_previous_verified_draft(field, failure):
    assert field.run(TYPE).dispatched
    if failure == "target_missing":
        field.hit = None
    elif failure == "disabled":
        field.hit = replace(field.hit, enabled=False, refs=field.hit._refs)
    else:
        field.ctl.confirm_mode = "each"
        field.ctl.confirm_action = lambda *a: False
    assert not field.run('click(500,500);type("新内容")').dispatched
    field.ctl.confirm_mode = "off"
    field.hit = field.control(send=True)
    assert not field.run('key("enter")').dispatched
    assert not field.run(CLICK).dispatched
    assert field.writes == 1 and not field.quartz.posted


@pytest.mark.parametrize("failed", [True, False])
def test_opaque_buttons_cannot_bypass_composer_checks(field, failed):
    field.failure = failed
    assert field.run(TYPE).dispatched is not failed
    button = field.control(send=True)
    field.hit = replace(button, is_send=False, refs=button._refs)
    assert not field.run(CLICK).dispatched
    assert not field.quartz.posted


def test_duplicate_survives_editor_recreation_and_unrelated_search(field):
    assert field.run(TYPE).dispatched
    field.hit = field.control(send=True)
    field.quartz.CGEventPost = lambda *a: setattr(field, "value", "")
    assert field.run(CLICK).dispatched
    field.role, field.subrole, field.element = "AXTextField", "AXSearchField", 55
    assert field.run('type("query")').dispatched
    field.role, field.subrole, field.element, field.value = "AXTextArea", "", 99, ""
    assert field.run(TYPE).error == "blocked: duplicate_draft"
    field.ctl.reset_native_actions()
    assert field.run(TYPE).dispatched


def test_injected_pyautogui_never_uses_real_darwin_dispatch(monkeypatch):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace())
    captured = []
    fake = SimpleNamespace(write=lambda value, **kw: captured.append(value))
    c = GatedController(TARGET, gate=DispatchGate(), dry_run=False, pyautogui_module=fake,
                        platform_override="darwin")
    assert not c.uses_quartz
    assert c.execute(parse_action_text(TYPE)).dispatched
    assert captured == ["你好🚀"] and c.native_actions is None
