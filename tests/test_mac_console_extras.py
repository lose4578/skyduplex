"""Console extras: i18n, input history, clear & new task, settings file, confirmation gate,
hotkeys, menu model, environment check (all headless)."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any, Iterator, List, Optional, Tuple

import pytest

from skydive.mac import i18n
from skydive.mac.client import build_mac_parser
from skydive.mac.console import DispatchGate, GatedController
from skydive.mac.console_ui import InputHistory, Timeline, action_desc, confirm_label
from skydive.protocol.ir import ActionStep, ActionType

from tests.test_mac_console import TARGET, RecQuartz

SRC = Path(__file__).resolve().parents[1] / "src" / "skydive" / "mac"


@pytest.fixture
def zh() -> Iterator[None]:
    prev = i18n.get_lang()
    i18n.set_lang("zh")
    yield
    i18n.set_lang(prev)


# ---------------------------------------------------------------------------
# i18n
# ---------------------------------------------------------------------------

# Calls whose string argument reaches the screen (positional index, or keyword name).
SINKS = {
    "system": [0], "note": [0], "end": [0], "push": [0], "set_sticky": [1], "_set_placeholder": [0],
    "_icon_button": [1], "_alert": [0, 1], "setMessageText_": [0], "addButtonWithTitle_": [0],
    "_label": [0], "_button": [0], "MenuEntry": [0], "Field": [4],
}
SINK_KW = {"user": "caption", "_set_icon": "tip", "Field": "help", "MenuEntry": "title"}
WHITELIST = {"SkyDuplex", "中文", "English", "", "-", "⏎"}


def _texts(node: ast.AST) -> Iterator[str]:
    """String constants a sink argument can show: the value itself, both branches of
    ``x if c else y`` and the operands of ``a + b`` (f-strings are covered by explicit samples)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.IfExp):
        yield from _texts(node.body)
        yield from _texts(node.orelse)
    elif isinstance(node, ast.BinOp):
        yield from _texts(node.left)
        yield from _texts(node.right)


def _ui_strings() -> List[Tuple[str, int, str]]:
    out: List[Tuple[str, int, str]] = []
    for name in ("console_ui.py", "console_overlay.py", "console_menubar.py", "console_settings.py", "console_config.py", "console_health.py"):
        tree = ast.parse((SRC / name).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
            args: List[ast.AST] = [node.args[i] for i in SINKS.get(fn, []) if i < len(node.args)]
            kw = SINK_KW.get(fn)
            args += [k.value for k in node.keywords if kw and k.arg == kw]
            for a in args:
                for c in _texts(a):
                    out.append((name, node.lineno, c))
    # tables
    from skydive.mac import console_config, console_health, console_overlay, console_ui, visualizer

    out += [("ORB", 0, v[3]) for v in console_overlay.ORB.values()]
    out += [("HOLD_TEXT", 0, v) for v in console_ui.HOLD_TEXT.values()]
    out += [("OUTCOME_TEXT", 0, v) for v in visualizer.OUTCOME_TEXT.values()]
    out += [("LABELS", 0, v) for v in console_health.LABELS.values()]
    for f in console_config.FIELDS:
        out += [("choices", 0, lbl) for _v, lbl in f.choices]
    return out


def test_every_ui_string_has_a_chinese_translation(zh: None) -> None:
    missing = sorted({f"{n}:{ln}: {s!r}" for n, ln, s in _ui_strings()
                      if s not in WHITELIST and re.search(r"[A-Za-z]{2}", s) and i18n.tr(s) == s
                      and not s.startswith("/") and "{" not in s})
    assert missing == []


def test_status_banners_and_dynamic_sentences(zh: None) -> None:
    from skydive.mac.console_ui import status_model  # noqa: F401  (banners are formatted at runtime)

    cases = {
        "Paused: unsent text in the box. Enter sends it · Esc resumes now · auto-resumes in 7 s.":
            "已暂停：输入框里有未发送的文字。回车发送 · Esc 立即继续 · 7 秒后自动继续。",
        "Paused while the input box is focused. Type a hint and press Enter · Esc resumes · resumes in 5 s if you don't type.":
            "输入框有焦点，已暂停。输入提示后回车 · Esc 继续 · 不打字的话 5 秒后继续。",
        "Waiting for the screen to change… 12 s": "等待屏幕变化… 12 秒",
        "Task 3 started · Execute · recording": "任务 3 已开始 · 执行 · 录制中",
        "Task 3 finished · 12 ticks · open replay ›": "任务 3 已完成 · 12 步 · 打开回放 ›",
        "Task 2 max_ticks (40) · 40 ticks": "任务 2 已达步数上限（40） · 40 步",
        "Context compacted → 1877 tokens": "上下文已压缩 → 1877 tokens",
        "Gave keyboard focus back to Feishu so the agent can type.": "已把键盘焦点还给Feishu，模型可以继续打字。",
        "Gave keyboard focus back to the agent's app so the agent can type.": "已把键盘焦点还给模型正在用的应用，模型可以继续打字。",
        "Not available: RuntimeError('x')": "不可用：RuntimeError('x')",
        "Held · mouse": "暂缓 · 鼠标",
        "Blocked · under the input bar": "已拦截 · 在输入条下面",
        "Skipped · screen changed — click(980,410)": "已跳过 · 屏幕已变化 — click(980,410)",
        "Delivered to the model · t=12.3 s": "已送达模型 · t=12.3 s",
        "Display 1 · 1470×956 · main": "显示器 1 · 1470×956 · 主屏",
    }
    for en, want in cases.items():
        assert i18n.tr(en) == want, en


def test_model_text_is_not_translated(zh: None) -> None:
    for s in ("click(980,410)", "Opening a new note, then I'll type the shopping list.", "好的，我来发送", "type “Send”", ""):
        assert i18n.tr(s) == s


def test_english_is_identity() -> None:
    i18n.set_lang("en")
    for s in ("Paused", "Held · mouse", "Task 1 finished · 3 ticks"):
        assert i18n.tr(s) == s


def test_lang_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert i18n.resolve_lang("zh-Hans") == "zh" and i18n.resolve_lang("en") == "en"
    monkeypatch.setattr(i18n, "system_lang", lambda: "zh")
    assert i18n.resolve_lang("auto") == "zh"


# ---------------------------------------------------------------------------
# input history / clear
# ---------------------------------------------------------------------------


def test_input_history_shell_semantics(tmp_path: Path) -> None:
    p = tmp_path / "h.json"
    h = InputHistory(p, limit=3)
    for t in ("a", "b", "b", "c", "d"):
        h.add(t)
    assert h.items == ["b", "c", "d"]  # consecutive dup dropped, limit kept
    assert h.prev("draft") == "d" and h.prev("d") == "c" and h.prev("c") == "b"
    assert h.prev("b") is None  # oldest
    assert h.next("b") == "c" and h.next("c") == "d"
    assert h.next("d") == "draft" and not h.browsing  # back to the draft
    assert h.next("draft") is None
    assert json.loads(p.read_text()) == ["b", "c", "d"]
    assert InputHistory(p).items == ["b", "c", "d"]  # persisted
    assert InputHistory(None).prev("x") is None


def test_timeline_clear() -> None:
    tl = Timeline()
    tl.system("x")
    tl.user("y")
    n = tl.changed
    tl.clear()
    assert tl.cards == [] and tl.changed == n + 1


def test_toast_clear_keeps_sticky() -> None:
    from skydive.mac.console_overlay import ToastStack

    ts = ToastStack()
    ts.push("a")
    ts.set_sticky("hold", "b", "held", "x")
    ts.clear()
    assert [t.text for t in ts.items] == ["b"]


# ---------------------------------------------------------------------------
# settings file / CLI merge
# ---------------------------------------------------------------------------


def test_config_roundtrip_and_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skydive.mac import console_config as cc

    monkeypatch.setenv(cc.ENV_PATH, str(tmp_path / "console.json"))
    assert not cc.config_exists()
    assert cc.load_config()["backend"] == "llamacpp"  # default: native, never llama-server
    cc.save_config({"backend": "gguf", "gguf": "/m.gguf", "ui": "bogus", "max_ticks": "40", "record": "false", "lang": "zh"})
    cfg = cc.load_config()
    assert cfg["ui"] == "auto" and cfg["max_ticks"] == 40 and cfg["record"] is False and cfg["lang"] == "zh"

    parser = build_mac_parser()
    raw = ["--console", "--ui", "split", "--gguf", "/cli.gguf"]
    args = parser.parse_args(raw)
    explicit = cc.explicit_dests(parser, raw)
    assert {"ui", "gguf", "console"} <= explicit
    cc.merge_into_args(args, cfg, explicit)
    assert args.ui == "split" and args.gguf == "/cli.gguf"  # command line wins
    assert args.backend == "gguf" and args.max_ticks == 40 and args.record is False and args.lang == "zh"
    args2 = parser.parse_args(raw)
    cc.merge_into_args(args2, cfg, explicit, prefer_config=True)  # after "Launch" / "Restart now"
    assert args2.ui == "auto" and args2.gguf == "/m.gguf"


def test_task_hint_setting_roundtrip_and_empty_means_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skydive.mac import console_config as cc
    from skydive.mac import console_settings as cs

    f = cc.FIELD_BY_KEY["task_hint"]
    assert f.kind == "text" and f.hot and f.default == cc.DEFAULT_TASK_HINT and f.description
    assert "task_hint" in cc.CONFIG_ONLY and "task_hint" in cs.visible_keys("general", cc.defaults())
    assert 'hotkey("cmd+space")' in cc.DEFAULT_TASK_HINT and 'key("enter")' in cc.DEFAULT_TASK_HINT
    parser = build_mac_parser()

    def hint_after_merge(cfg: Any) -> Any:
        args = parser.parse_args(["--console"])
        cc.merge_into_args(args, cfg, cc.explicit_dests(parser, ["--console"]))
        return getattr(args, "task_hint", cc.DEFAULT_TASK_HINT) or ""  # as run_console reads it

    monkeypatch.setenv(cc.ENV_PATH, str(tmp_path / "console.json"))
    assert hint_after_merge({}) == cc.DEFAULT_TASK_HINT  # no settings file: default on
    (tmp_path / "console.json").write_text(json.dumps({"lang": "zh"}))  # older file without the key
    assert cc.load_config()["task_hint"] == cc.DEFAULT_TASK_HINT
    assert hint_after_merge(cc.load_config()) == cc.DEFAULT_TASK_HINT
    cc.save_config({**cc.load_config(), "task_hint": "  Use the Dock.  "})
    assert cc.load_config()["task_hint"] == "Use the Dock."
    assert hint_after_merge(cc.load_config()) == "Use the Dock."
    cc.save_config({**cc.load_config(), "task_hint": ""})
    assert json.loads((tmp_path / "console.json").read_text())["task_hint"] == ""  # saved as off ...
    assert cc.load_config()["task_hint"] == ""  # ... not replaced by the default
    assert hint_after_merge(cc.load_config()) == ""
    assert cc.restart_needed(cc.defaults(), dict(cc.defaults(), task_hint="")) == []  # hot


def test_task_hint_hot_apply_reaches_the_core() -> None:
    from types import SimpleNamespace

    from skydive.mac.console_menubar import ConsoleExtras

    core = SimpleNamespace(execute_allowed=True, task_hint="", max_ticks=0, record=True, runs_dir=None, agent=None,
                           controller=SimpleNamespace(dry_run=True))
    ex = ConsoleExtras.__new__(ConsoleExtras)  # no AppKit: only the live-settings half
    ex.core, ex.ui, ex.prefs, ex.base_execute_allowed, ex.hotkeys, ex.log = core, SimpleNamespace(), {}, True, None, print
    ex.apply({"lang": "auto", "task_hint": "HINT"}, initial=True)  # startup
    assert core.task_hint == "HINT"
    ex.apply({"task_hint": ""})  # hot: off
    assert core.task_hint == ""
    ex.apply({"task_hint": None})
    assert core.task_hint == ""
    ex.apply({"task_hint": "NEW"})
    assert core.task_hint == "NEW"


def test_needs_setup_and_restart_keys() -> None:
    from skydive.mac import console_config as cc

    assert cc.needs_setup(set(), has_config=False)
    assert not cc.needs_setup({"gguf"}, has_config=False)
    assert not cc.needs_setup(set(), has_config=True)
    old = cc.defaults()
    new = dict(old, lang="zh", max_ticks=5, backend="local", confirm_mode="each")
    assert cc.restart_needed(old, new) == ["backend"]


def test_validate_model_files(tmp_path: Path) -> None:
    from skydive.mac import console_config as cc

    g = tmp_path / "m.gguf"
    g.write_bytes(b"x")
    probs = cc.validate({"backend": "llamacpp", "gguf": str(g), "mmproj": str(tmp_path / "nope.gguf")})
    assert probs == [("mmproj", "File not found")]


# ---------------------------------------------------------------------------
# sensitive-action confirmation
# ---------------------------------------------------------------------------


def test_sensitive_reason_heuristic() -> None:
    from skydive.mac.console_confirm import confirm_needed, intent_word, sensitive_reason

    enter = ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["cmd", "enter"]})
    assert sensitive_reason(enter) == "presses Enter"
    assert sensitive_reason(ActionStep(action_type=ActionType.KEY, params={"key": "return"})) == "presses Enter"
    assert sensitive_reason(ActionStep(action_type=ActionType.TYPE, params={"text": "hi\n"})) == "presses Enter"
    click = ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)
    assert sensitive_reason(click) is None
    assert sensitive_reason(click, ["Now I'll click Send to send it."]) == "intent “send”"
    assert sensitive_reason(click, ["点击发送按钮"]) == "intent “发送”"
    assert intent_word("the sender field") is None  # whole words only
    assert sensitive_reason(ActionStep(action_type=ActionType.TYPE, params={"text": "hello"}), ["send"]) is None
    assert confirm_needed("countdown", click, ["delete the file"], dry_run=True) is None  # never in Dry-run
    assert confirm_needed("off", enter) is None
    assert confirm_needed("each", click) == "every action"


def _ctl(mode: str, answer: Optional[bool], seconds_seen: List[float]) -> Tuple[GatedController, RecQuartz]:
    q = RecQuartz()
    ctl = GatedController(TARGET, dry_run=False, gate=DispatchGate(), quartz_module=q)
    ctl.confirm_mode = mode

    def ask(step: ActionStep, why: str, secs: float, pt: Any) -> bool:
        seconds_seen.append(secs)
        return bool(answer)

    ctl.confirm_action = ask
    return ctl, q


def test_gate_countdown_cancel_blocks_and_allow_dispatches() -> None:
    seen: List[float] = []
    ctl, q = _ctl("countdown", False, seen)
    send = ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["enter"]})
    res = ctl.execute(send)
    assert res.dispatched is False and res.error == "blocked: cancelled by you" and q.posted == [] and seen == [3.0]
    ctl2, q2 = _ctl("countdown", True, seen)
    assert ctl2.execute(send).dispatched is True and q2.posted
    # an ordinary click does not ask in countdown mode
    seen.clear()
    ctl3, q3 = _ctl("countdown", False, seen)
    assert ctl3.execute(ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)).dispatched is True and seen == []


def test_gate_each_mode_asks_every_action_and_uses_turn_text() -> None:
    seen: List[float] = []
    ctl, q = _ctl("each", True, seen)
    assert ctl.execute(ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)).dispatched is True and seen == [0.0]
    seen.clear()
    ctl2, _ = _ctl("countdown", False, seen)

    class T:
        think, text = "The Send button is bottom right.", ""

    ctl2.note_turn(T())
    assert ctl2.execute(ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5)).error == "blocked: cancelled by you"


def test_gate_dry_run_never_asks() -> None:
    seen: List[float] = []
    ctl, _ = _ctl("each", False, seen)
    ctl.dry_run = True
    ctl.execute(ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["enter"]}))
    assert seen == []


def test_gate_approved_risky_step_not_asked_twice() -> None:
    seen: List[float] = []
    ctl, q = _ctl("countdown", False, seen)
    step = ActionStep(action_type=ActionType.HOTKEY, params={"keys": ["enter"]})
    ctl.approved_step = step
    assert ctl.execute(step).dispatched is True and seen == []


def test_confirm_label_text(zh: None) -> None:
    step = ActionStep(action_type=ActionType.TYPE, params={"text": "你好\n"})
    assert action_desc(step) == "type “你好⏎”"
    assert i18n.tr(confirm_label(step, "presses Enter", 3.0)) == "type “你好⏎” · 会按回车 — Esc 或点击取消"
    assert i18n.tr(confirm_label(step, "every action", 0.0)) == "type “你好⏎” · 每步确认 — 回车允许 · Esc 取消"


# ---------------------------------------------------------------------------
# hotkeys / menu / health
# ---------------------------------------------------------------------------


def test_parse_hotkey() -> None:
    from skydive.mac.console_hotkeys import FLAG_ALT, FLAG_CTRL, format_hotkey, matches, parse_hotkey

    assert parse_hotkey("alt+space") == (0x31, FLAG_ALT)
    assert parse_hotkey("Ctrl+Option+P") == (0x23, FLAG_CTRL | FLAG_ALT)
    assert parse_hotkey("space") is None and parse_hotkey("") is None and parse_hotkey("alt+nokey") is None
    assert format_hotkey("alt+space") == "⌥Space"
    hk = parse_hotkey("alt+space")
    assert matches(hk, 0x31, FLAG_ALT | 0x100)  # device bits ignored
    assert not matches(hk, 0x31, FLAG_ALT | FLAG_CTRL)


def test_menu_model_and_recent_runs(tmp_path: Path) -> None:
    from skydive.mac.console_menubar import menu_model, recent_runs, timeline_markdown

    for name in ("20261222-021123-003-task", "20261222-101500-004-open-notes", "junk"):
        (tmp_path / name).mkdir()
    (tmp_path / "20261222-021123-003-task" / "events.jsonl").write_text("")
    (tmp_path / "20261222-101500-004-open-notes" / "replay.html").write_text("")
    runs = recent_runs(tmp_path)
    assert [r[0] for r in runs] == ["12-22 10:15  open notes", "12-22 02:11  task"]
    m = menu_model(status="Running", goal="g", running=True, paused=True, pending=True, overlay=True, expanded=False,
                   has_replay=False, recent=runs, lang_pref="zh")
    titles = [e.title for e in m]
    assert titles[1] == "Allow the pending action" and "Resume" in titles and "Show timeline" in titles and titles[-1] == "Quit"
    assert "Status panel" not in titles  # only offered when the overlay passes its state
    m2 = menu_model(status="Idle", goal=None, running=False, paused=False, pending=False, overlay=True, expanded=False,
                    has_replay=False, recent=[], lang_pref="auto", stats=True)
    sp = next(e for e in m2 if e.title == "Status panel")
    assert sp.action == "toggleStats:" and sp.checked
    lang = next(e for e in m if e.title == "Language")
    assert [e.checked for e in lang.submenu] == [False, True, False]
    recent = next(e for e in m if e.title == "Recent tasks")
    assert recent.submenu[0].action == "openRun:" and recent.submenu[-1].action == "openRunsDir:"
    tl = Timeline()
    tl.user("open notes", caption="New task")
    tl.end("Task 1 finished · 2 ticks")
    md = timeline_markdown(tl.cards, "open notes")
    assert md.startswith("# open notes") and "**You:** open notes" in md


def test_health_items(tmp_path: Path) -> None:
    from skydive.mac.console_health import app_name_from_path, health_report

    assert app_name_from_path("/x/Herdr Core.app/Contents/MacOS/herdr-core") == "Herdr Core"
    assert app_name_from_path("/usr/bin/python3") == "python3"

    class St:
        screen_recording, accessibility, input_monitoring = True, False, None

    g = tmp_path / "m.gguf"
    g.write_bytes(b"x" * 10)
    items = health_report({"backend": "llamacpp", "gguf": str(g), "mmproj": ""}, checker=lambda prompt=False: St(), app="Herdr Core")
    by = {i.key: i for i in items}
    assert by["screen_recording"].ok is True and by["accessibility"].ok is False and by["input_monitoring"].ok is None
    assert "Herdr Core" in by["accessibility"].detail and by["accessibility"].url.startswith("x-apple.systempreferences:")
    assert by["gguf"].ok is True and by["mmproj"].ok is False and by["mmproj"].detail == "Not set"


def test_setup_trigger_in_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No saved settings and no model flags -> the settings window opens first (cancel = exit 0)."""
    from skydive.mac import client, console_settings
    from skydive.mac import console_config as cc

    monkeypatch.setenv(cc.ENV_PATH, str(tmp_path / "console.json"))
    calls: List[Any] = []
    monkeypatch.setattr(console_settings, "run_setup", lambda values, **kw: calls.append(values))
    assert client.main(["--console"]) == 0
    assert calls and calls[0]["backend"] == "llamacpp"
