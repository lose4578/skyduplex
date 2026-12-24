"""Post-dispatch recovery through the real ConsoleAgent and a recording Quartz."""

import json

import pytest

from skydive.mac.console import ConsoleAgent, DispatchGate, GatedController, TaskScopedBackend
from skydive.mac.client import MacClientConfig
from skydive.mac.recorder import SessionRecorder
from skydive.mac.selection import Selection
from skydive.mac.verification import ActionVerifier, single_write_target
from skydive.protocol.ir import parse_action_text
from tests.test_mac_console import RecQuartz, StubBackend, StubCapturer, TARGET, _perm, _turn


def selected(cell, window="internal-window"):
    return Selection("calc", window, cell, bool(cell))


class Turns(StubBackend):
    def __init__(self, *actions, supports=True):
        super().__init__()
        self.turns = iter(actions)
        self.frames = []
        self.receipts = []
        self.supports = supports

    def step_frame(self, image, timestamp_s, *, force_keyframe=False, on_token=None):
        self.seq += 1
        self.frames.append(force_keyframe)
        action = next(self.turns)
        return _turn(parse_action_text(action) if action else None, self.seq)

    def report_feedback(self, action_seq, timestamp_s, feedback):
        self.receipts.append((action_seq, feedback))
        return self.supports


def make_agent(backend, reader, *, dry=False, observers=()):
    q = RecQuartz()
    ctl = GatedController(TARGET, gate=DispatchGate(), dry_run=dry, quartz_module=q)
    ctl.click_hover_s = ctl.click_hold_s = ctl.CLICK_SETTLE_S = 0.0
    cfg = MacClientConfig(dry_run=dry, fresh_frame_delay_s=0, enable_global_hotkey_monitor=False)
    agent = ConsoleAgent(
        cfg, backend=TaskScopedBackend(backend), capturer=StubCapturer(), controller=ctl,
        permission_checker=_perm, sleep_fn=lambda _: None, log_fn=lambda _: None, observers=observers,
    )
    agent.verifier.reader = reader
    return agent, q


@pytest.mark.parametrize("goal,target", [
    ("把 C4 改成 9", "C4"), ("Set $aa$2 to 4", "AA2"), ("把 A1 和 B2 改成 3", None),
    ("Change A1:B8", None), ("Click C5", None), ("将 C4 单元格改为 9！", "C4"),
    ("Type 3 in Sheet!C4", None), ("Enter XFE1", None), ("Write to A1048577", None),
    ("把 M-303 的 Units 改成 9", None),
    ("Type A1", None), ("Enter =SUM(C4)", None), ("在 C7 中输入公式", "C7"),
    ("Enter 9 in cell B2", "B2"), ("将总件数填入 C7，总金额填入 E7", None),
    ("Set A1 to B2", "A1"), ("Fill A1 to B2", None),
])
def test_single_destination_only(goal, target):
    assert single_write_target(goal) == target


def test_misclick_block_recover_and_record(tmp_path):
    b = Turns("click(100,200)", 'type("47")', 'key("up")', 'type("47")')
    positions = iter([selected("A1"), selected("C5"), selected("C5"), selected("C5"), selected("C4"), selected("C4")])
    out = tmp_path / "run"
    agent, _ = make_agent(b, lambda: next(positions), observers=[SessionRecorder(out)])
    h = agent.run("把 C4 改成 47", max_ticks=4, interactive_stdin=False)
    assert [t.dispatched for t in h] == [True, False, True, True]
    assert h[1].guard_status == "blocked: selection_mismatch"
    assert b.frames == [False, False, True, False]
    assert b.receipts == [
        (1, {"kind": "selection_mismatch", "current": "C5", "target": "C4"}),
        (3, {"kind": "selection_confirmed", "current": "C4", "target": "C4"}),
    ]
    assert not b.inputs
    records = [x for x in map(json.loads, (out / "events.jsonl").read_text().splitlines()) if x["type"] == "tick"]
    assert records[1]["verification"]["source_action_seq"] == records[0]["action_seq"]
    assert records[1]["verification"]["blocked"] == "selection_mismatch"
    assert records[1]["outcome"] == "blocked"
    assert "internal-window" not in str(records)


def test_real_failure_blocks_dependent_input_across_wait_and_forces_one_frame():
    b = Turns("click(10,10)", None, 'type("bad")', "click(40,40)", 'type("ok")')
    agent, q = make_agent(b, lambda: None)
    send = q.CGEventPost

    def fail_once(*args):
        q.CGEventPost = send
        raise RuntimeError("OS dispatch failed")

    q.CGEventPost = fail_once
    h = agent.run("Edit", max_ticks=5, interactive_stdin=False)
    assert b.frames == [False, True, False, True, False]
    assert [t.dispatched for t in h] == [False, False, False, True, True]
    assert b.reports[0]["error"] == "click_failed"
    assert b.reports[1]["error"] == "blocked: input_blocked"


def test_old_server_gets_keyframe_without_fake_user_input():
    b = Turns("click(1,1)", 'type("9")', supports=False)
    agent, _ = make_agent(b, lambda: selected("C5"))
    h = agent.run("Set C4 to 9", max_ticks=2, interactive_stdin=False)
    assert b.frames == [False, True] and not b.inputs and not h[1].dispatched


def test_task_switch_drops_the_old_observation():
    b = Turns("click(100,200)", 'type("9")')
    agent, _ = make_agent(b, lambda: selected("D6"))
    agent.verifier.reset("Set C4 to 3")
    agent.run_tick(0, 0)
    agent.inbox.append(("input", "Set D6 to 9"))
    assert agent.run_tick(1, 1).dispatched
    assert b.inputs == ["Set D6 to 9"] and not b.receipts


def test_guard_rejection_stops_typing_even_if_server_sends_it_again():
    b = Turns("click(10,10)", *(['type("bad")'] * 3))
    agent, q = make_agent(b, lambda: None)
    agent._pending_user_input = True
    for i in range(4):
        assert not agent.run_tick(i, i).dispatched
    assert agent.safety_monitor.stop_reason == "input_unverified"
    assert not q.posted


def test_dry_run_never_reads_ax_or_adds_receipts():
    b = Turns("click(10,10)", 'type("42")')
    agent, q = make_agent(b, lambda: pytest.fail("AX in dry-run"), dry=True)
    agent.run("Set C4 to 42", max_ticks=2, interactive_stdin=False)
    assert b.frames == [False, False] and not b.receipts and not q.posted


@pytest.mark.parametrize("after", [None, selected("C4", "other-sheet"), selected(None), selected("C5")])
def test_focus_changes_during_decode_block_the_write(after):
    b = Turns("click(10,10)", 'type("9")')
    positions = iter([selected("A1"), selected("C4"), after])
    agent, _ = make_agent(b, lambda: next(positions))
    h = agent.run("Set C4 to 9", max_ticks=2, interactive_stdin=False)
    assert b.receipts[0][1]["kind"] == "selection_confirmed" and not h[1].dispatched


def test_no_guess_on_ambiguous_goal():
    b = Turns("click(10,10)", None)
    agent, _ = make_agent(b, lambda: selected("D4"))
    agent.run("把表格的 C4 和 F6 改成 9", max_ticks=2, interactive_stdin=False)
    assert b.receipts == [(1, {"kind": "selection_observed", "current": "D4"})]


def test_guard_blocks_moving_away_and_combined_select_all():
    v = ActionVerifier(lambda: selected("AB11"))
    v.reset("Set AA11 to 9")
    assert v.block_reason(parse_action_text('key("ArrowLeft")')) is None
    for action in ('key("right")', 'key("down")', 'hotkey("cmd+v")', 'click(10,20);type("9")'):
        assert v.block_reason(parse_action_text(action))


def test_click_outside_the_initial_sheet_never_releases_the_keys():
    b = Turns("click(100,200)", 'type("47")')
    positions = iter([selected("C4"), None, None])
    agent, q = make_agent(b, lambda: next(positions))
    h = agent.run("把 C4 改成 47", max_ticks=2, interactive_stdin=False)
    assert h[1].guard_status == "blocked: selection_unknown"
    assert not any(ev[0] == "key" for ev in q.posted)


@pytest.mark.parametrize("current,allowed", [("C8", False), ("C7", True), ("E7", True)])
def test_multi_target_never_writes_outside_an_explicit_set(current, allowed):
    b = Turns("click(10,10)", 'type("47")')
    agent, _ = make_agent(b, lambda: selected(current))
    h = agent.run("将总件数填入 C7，总金额填入 E7", max_ticks=2, interactive_stdin=False)
    assert b.receipts == [(1, {"kind": "selection_observed", "current": current})]
    assert h[1].dispatched is allowed


def test_only_same_editor_can_commit_and_moved_cursor_can_save_but_not_paste():
    cell = Selection("calc", "w", "C4", True, "pane")
    v = ActionVerifier(lambda: cell)
    v.reset("Set C4 to 9")
    write = parse_action_text('type("9")')
    assert not v.block_reason(write)
    v.completed(write, 1, True, None)
    enter = parse_action_text('key("enter")')
    for cell in (None, selected(None), Selection("calc", "w", None, False, "toolbar", True)):
        assert v.block_reason(enter) == "selection_unknown"
    cell = Selection("calc", "w", None, False, "pane", True)
    assert v.block_reason(parse_action_text('key("delete")')) == "selection_unknown"
    assert not v.block_reason(enter)
    v.completed(enter, 2, True, None)
    cell = selected("C5", "w")
    assert not v.block_reason(parse_action_text('hotkey("cmd+s")'))
    for action in ('hotkey("cmd+v")', 'key("cmd+v")', 'key("delete")', 'key("enter")'):
        assert v.block_reason(parse_action_text(action)) == "selection_mismatch"
    cell = selected("C5", "another-sheet")
    assert v.block_reason(parse_action_text('hotkey("cmd+s")')) == "selection_unknown"


def test_dry_run_ui_obstruction_is_not_reported_as_os_failure():
    b = Turns("click(100,200)")
    agent, q = make_agent(b, lambda: pytest.fail("AX in dry-run"), dry=True)
    agent._controller.console_rect = lambda: (0, 0, 1470, 956)
    h = agent.run("Set C4 to 42", max_ticks=1, interactive_stdin=False)
    assert not h[0].dispatched and not q.posted
    assert b.reports == [{"seq": 1, "dispatched": False, "error": None}]
