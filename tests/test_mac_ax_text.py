"""No live UI, Accessibility permission, keyboard or clipboard required."""

import sys
from types import SimpleNamespace

import pytest

from skydive.mac import ax_text as text


class FakeAX:
    kAXValueCFRangeType = 4

    def __init__(self):
        self.front = "example.chat"
        self.owner = self.front
        self.pid = 12
        self.trusted = True
        self.root = {"AXFrontmost": True, "AXFocusedWindow": "win", "AXFocusedUIElement": "field"}
        self.system = {"AXFocusedUIElement": "field"}
        self.field = dict(AXRole="AXTextArea", AXWindow="win", AXFocused=True, AXValue="", AXSelectedTextRange=(0, 0))
        self.writable = {"AXSelectedText", "AXSelectedTextRange", "AXValue"}
        self.events = []
        self.ranges = []
        self.on_set = None
        self.on_read = None

    def AXIsProcessTrusted(self):
        return self.trusted

    def AXUIElementCreateApplication(self, pid):
        assert pid == self.pid
        return "root"

    def AXUIElementCreateSystemWide(self):
        return "system"

    def AXUIElementGetPid(self, element, _):
        return 0, self.pid

    def AXUIElementSetMessagingTimeout(self, element, seconds):
        assert 0 < seconds <= 0.075 or (element == "system" and seconds == 0)
        return 0

    def AXUIElementCopyAttributeValue(self, element, attr, _):
        self.events.append(("read", attr))
        if self.on_read:
            self.on_read(attr)
        data = getattr(self, element)
        if attr not in data:
            return -25205, None
        return 0, data[attr]

    def AXUIElementIsAttributeSettable(self, element, attr, _):
        return 0, attr in self.writable

    def AXValueGetValue(self, raw, kind, _):
        return True, raw

    def AXValueCreate(self, kind, value):
        return value

    def AXUIElementSetAttributeValue(self, element, attr, value):
        self.events.append(("write", attr))
        if self.on_set:
            return self.on_set(attr, value)
        if attr == "AXSelectedText":
            self.insert(value)
        else:
            self.field[attr] = value
            if attr == "AXSelectedTextRange":
                self.ranges.append(value)
        return 0

    def insert(self, value):
        start, length = self.field.get("AXSelectedTextRange", (0, 0))
        raw = self.field["AXValue"].encode("utf-16-le")
        new = raw[:2 * start] + value.encode("utf-16-le") + raw[2 * (start + length):]
        self.field["AXValue"] = new.decode("utf-16-le")
        self.field["AXSelectedTextRange"] = (start + len(value.encode("utf-16-le")) // 2, 0)

    @property
    def writes(self):
        return [name for op, name in self.events if op == "write"]


@pytest.fixture
def ax(monkeypatch):
    api = FakeAX()
    app = SimpleNamespace(bundleIdentifier=lambda: api.front, processIdentifier=lambda: 12)
    work = SimpleNamespace(frontmostApplication=lambda: app)
    owner = SimpleNamespace(bundleIdentifier=lambda: api.owner)
    appkit = SimpleNamespace(NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: work),
                             NSRunningApplication=SimpleNamespace(runningApplicationWithProcessIdentifier_=lambda pid: owner))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "ApplicationServices", api)
    return api


@pytest.mark.parametrize("span, expected", [((3, 0), "A🌊中文BC"), ((1, 2), "A中文BC"), ((0, 5), "中文")])
def test_utf16_caret_and_partial_selection(ax, span, expected):
    ax.field.update(AXValue="A🌊BC", AXSelectedTextRange=span)
    result = text.write_text("中文")
    assert result.status == "verified" and result.verified and result.error is None
    assert ax.writes == ["AXSelectedText"] and ax.field["AXValue"] == expected
    assert text.matches_text(result.snapshot, expected)
    assert not text.matches_text(result.snapshot, "other")
    assert expected not in repr(result)
    assert text.verify_text_snapshot(result.snapshot)
    ax.field["AXValue"] = ""
    assert not text.verify_text_snapshot(result.snapshot)
    assert text.read_text_snapshot(result.snapshot).empty


def test_replace_search_uses_verified_utf16_range(ax):
    ax.field.update(AXValue="abc😃", AXRole="AXTextField", AXSubrole="AXSearchField")
    result = text.write_text("xyz", replace=True)
    assert ax.ranges == [(0, 5)]
    assert ax.writes == ["AXSelectedTextRange", "AXSelectedText"]
    assert result.snapshot.subrole == "AXSearchField" and result.verified
    assert text.write_text("xyz", replace=True).method == "unchanged"
    assert len(ax.writes) == 2


def test_replace_draft_protected_except_full_selection(ax):
    ax.field.update(AXValue="draft", AXSelectedTextRange=(1, 2))
    result = text.write_text("replace", replace=True)
    assert result.error == "draft_protected" and not ax.writes
    ax.field["AXSelectedTextRange"] = (0, 5)
    assert text.write_text("replace", replace=True).verified
    assert ax.field["AXValue"] == "replace"


def test_ax_value_only_for_whole_control(ax):
    ax.writable = {"AXValue"}
    del ax.field["AXSelectedTextRange"]
    assert text.write_text("ok").method == "AXValue"
    assert ax.field["AXValue"] == "ok"
    assert text.write_text("more").error == "selection_unknown"
    ax.field["AXSelectedTextRange"] = (1, 0)
    assert text.write_text("more").error == "no_write"
    assert ax.writes == ["AXValue"]


def test_disabled_input_never_read_or_written(ax):
    ax.field["AXEnabled"] = False
    assert text.write_text("no").error == "disabled"
    assert not ax.writes and ("read", "AXValue") not in ax.events


@pytest.mark.parametrize("wrong", ["AXSecureTextField", "AXPasswordField", "protected", "large"])
def test_sensitive_and_large_inputs_skipped_before_value(ax, wrong):
    if wrong == "protected":
        ax.field["AXProtectedContent"] = True
    elif wrong == "large":
        ax.field["AXNumberOfCharacters"] = 500_000
    else:
        ax.field["AXSubrole"] = wrong
    assert text.read_text_snapshot() is None
    result = text.write_text("x")
    assert result.error == ("too_large" if wrong == "large" else "secure")
    assert not ax.writes and ("read", "AXValue") not in ax.events


@pytest.mark.parametrize("reason", ["permission", "calc", "button"])
def test_unsupported_when_no_text_target(ax, reason):
    if reason == "permission":
        ax.trusted = False
    if reason == "calc":
        ax.front = "org.libreoffice.script"
    if reason == "button":
        ax.field["AXRole"] = "AXButton"
    assert text.write_text("ok").status == "unsupported"
    assert not ax.writes and ("read", "AXValue") not in ax.events


@pytest.mark.parametrize("failure", ["partial", "timeout", "focus", "error", "accepted"])
def test_never_replay_or_send_to_another_field(ax, failure, monkeypatch):
    def mutate(attr, val):
        if failure == "timeout":
            return -25204
        if failure == "partial":
            ax.field["AXValue"] = val[:1]
        if failure == "focus":
            ax.system["AXFocusedUIElement"] = "other"
        if failure == "error":
            raise RuntimeError("private draft")
        return 0

    monkeypatch.setattr(text, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda delay: None))
    ax.on_set = mutate
    calls = []
    result = text.write_text("private draft", fallback=lambda: calls.append("fallback"))
    assert not calls and ax.writes == ["AXSelectedText"]
    assert not result.verified and result.status == "failed" and result.app == ax.front
    assert result.error == {"partial": "mismatch", "timeout": "timeout", "focus": "focus_changed",
                            "error": "unavailable", "accepted": "no_write"}[failure]
    assert "private" not in repr(result)


@pytest.mark.parametrize("unsupported", [True, False])
def test_verified_quartz_once_and_only_on_definite_nonwrite(ax, unsupported):
    if unsupported:
        ax.on_set = lambda attr, value: -25205
    else:
        ax.writable.clear()
    calls = []

    def fallback():
        calls.append(1)
        ax.insert("hello")

    result = text.write_text("hello", fallback=fallback)
    assert result.verified and result.method == "quartz" and calls == [1]


def test_unsupported_error_after_mutation_is_not_a_safe_retry(ax):
    def mutate(attr, val):
        ax.field["AXValue"] = "partial"
        return -25205

    ax.on_set = mutate
    calls = []
    assert text.write_text("new", fallback=lambda: calls.append(1)).error == "value_changed"
    assert not calls


def test_ignore_failed_range_set_and_changed_input(ax):
    ax.field.update(AXRole="AXTextField", AXValue="old")
    ax.on_set = lambda attr, value: 0
    assert text.write_text("new", replace=True).error == "selection_unknown"
    assert ax.writes == ["AXSelectedTextRange"] and ax.field["AXValue"] == "old"


@pytest.mark.parametrize("change", ["pid", "app", "role", "window", "permission", "value", "element"])
def test_expected_snapshot_pins_the_writer(ax, change):
    snapshot = text.read_text_snapshot()
    ax.events.clear()
    if change == "pid":
        ax.pid = 22
    if change == "app":
        ax.front = "other"
    if change == "role":
        ax.field["AXRole"] = "AXButton"
    if change == "window":
        ax.field["AXWindow"] = "different"
    if change == "permission":
        ax.trusted = False
    if change == "value":
        ax.field["AXValue"] = "user draft"
    if change == "element":
        ax.system["AXFocusedUIElement"] = "other"
    result = text.write_text("new", expected=snapshot)
    assert result.status == "failed" and not ax.writes
    if change != "value":
        assert text.read_text_snapshot(snapshot) is None
        assert ("read", "AXValue") not in ax.events


def test_spotlight_owns_focus_over_another_app(ax):
    ax.pid = 41
    ax.owner = "com.apple.campo"
    ax.root["AXFrontmost"] = False
    ax.field.update(AXRole="AXTextField", AXSubrole="AXSearchField")
    result = text.write_text("query")
    assert result.verified and result.snapshot.pid == 41 and result.app == "com.apple.campo"
    assert result.snapshot.subrole == "AXSearchField"
    ax.owner = "other.overlay"
    assert text.write_text("more").error == "focus_changed"
    assert ax.writes == ["AXSelectedText"]


@pytest.mark.parametrize("value, span", [(None, (0, 0)), ("😃", (1, 0)), ("abc", (2, 5)), ("abc", (-1, 0))])
def test_unknown_or_invalid_range_never_writes(ax, value, span):
    ax.field.update(AXValue=value, AXSelectedTextRange=span)
    assert text.write_text("hello").status == "failed"
    assert not ax.writes


@pytest.mark.parametrize("app", ["com.alibaba.DingTalkMac", "sample.editor"])
def test_missing_initial_snapshot_cannot_target_new_empty_field(ax, app):
    ax.front = app
    result = text.write_text("hello", require_snapshot=True, fallback=lambda: pytest.fail("fallback"))
    assert result.error == "focus_changed" and not ax.writes


def test_dingtalk_requires_snapshot_for_nonempty_composer(ax):
    ax.front = "com.alibaba.DingTalkMac"
    ax.field.update(AXValue="draft", AXSelectedTextRange=(5, 0))
    assert text.write_text("!").error == "draft_protected"
    assert not ax.writes
    before = text.read_text_snapshot()
    assert text.write_text("!", expected=before).verified
    assert ax.field["AXValue"] == "draft!"


def test_user_edit_between_read_and_write_never_gets_overwritten(ax):
    def mutate(attr):
        if attr == "AXSelectedTextRange":
            ax.field["AXValue"] = "user edit"

    ax.on_read = mutate
    assert text.write_text("new").error == "value_changed"
    assert not ax.writes


def test_inconsistent_size_cannot_be_treated_as_empty(ax):
    ax.field["AXNumberOfCharacters"] = 6
    assert text.write_text("hello").error == "value_changed"
    assert not ax.writes


def test_readback_refuses_new_password_field(ax):
    def protect(attr, value):
        ax.field["AXSubrole"] = "AXSecureTextField"
        return 0

    ax.on_set = protect
    assert text.write_text("hello").error == "secure"
    assert ("read", "AXValue") not in ax.events[ax.events.index(("write", "AXSelectedText")):]


def test_delayed_success_never_replayed(ax):
    def pending(attr, value):
        def finish(name):
            if name == "AXValue" and ax.events.count(("read", "AXValue")) == 4:
                ax.field["AXValue"] = value
        ax.on_read = finish
        return 0

    ax.on_set = pending
    calls = []
    result = text.write_text("hello", fallback=lambda: calls.append(1))
    assert result.verified and not calls and ax.writes == ["AXSelectedText"]


def test_noop_callback_cannot_verify_or_retry(ax, monkeypatch):
    monkeypatch.setattr(text, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda delay: None))
    ax.writable.clear()
    calls = []
    result = text.write_text("query", fallback=lambda: calls.append(1))
    assert result.error == "no_write" and calls == [1] and not ax.writes


@pytest.mark.parametrize("path", ["AXSelectedTextRange", "AXSelectedText", "AXValue", "quartz"])
def test_cancel_before_each_mutation(ax, path):
    if path == "AXSelectedTextRange":
        ax.field.update(AXRole="AXTextField", AXValue="old")
    elif path == "AXValue":
        ax.writable = {"AXValue"}
    elif path == "quartz":
        ax.writable.clear()
    calls = []
    result = text.write_text("new", replace=True, fallback=lambda: calls.append(1), can_dispatch=lambda: False)
    assert result.status == "failed" and result.error == "cancelled"
    assert not ax.writes and not calls


@pytest.mark.parametrize("first", ["AXSelectedTextRange", "AXSelectedText"])
def test_cancel_between_selection_and_write_or_before_fallback(ax, first):
    if first == "AXSelectedTextRange":
        ax.field.update(AXRole="AXTextField", AXValue="old")
    else:
        ax.on_set = lambda attr, value: -25205
    original = ax.field["AXValue"]
    calls = []
    result = text.write_text("new", replace=True, fallback=lambda: calls.append(1),
                             can_dispatch=lambda: not ax.writes)
    assert result.error == "cancelled" and not result.verified
    assert ax.writes == [first] and not calls and ax.field["AXValue"] == original


@pytest.mark.parametrize("ending", ["\n", "\r", "\r\n"])
def test_newline_edit_preserves_exact_prior_text(ax, ending):
    ax.field["AXValue"] = "😀 第一行\n正文  "
    before = text.read_text_snapshot()
    ax.field["AXValue"] += ending
    after = text.read_text_snapshot()
    assert text.is_newline_edit(before, after)
    ax.field["AXValue"] += "x"
    assert not text.is_newline_edit(before, after)
    assert not ax.writes


@pytest.mark.parametrize("old,new", [
    ("", "\n"), ("  ", "  \n"), ("abc", ""), ("abc", "abc"), ("abc", "abc\\n"),
    ("abc", "abc\n\n"), ("abc ", "abc\n"), ("abc", "a\nbc"), ("abc", "def\r\n"),
])
def test_newline_edit_rejects_other_changes(ax, old, new):
    ax.field["AXValue"] = old
    before = text.read_text_snapshot()
    ax.field["AXValue"] = new
    assert not text.is_newline_edit(before, text.read_text_snapshot())


def test_newline_edit_requires_same_live_control(ax):
    from dataclasses import replace

    ax.field["AXValue"] = "ok"
    before = text.read_text_snapshot()
    ax.field["AXValue"] += "\n"
    after = text.read_text_snapshot()
    assert not text.is_newline_edit(before, None)
    for attr in ("app", "pid", "window", "element", "role", "subrole"):
        changed = replace(before, **{attr: 0 if attr in ("pid", "window", "element") else "different"})
        assert not text.is_newline_edit(changed, after)
    ax.system["AXFocusedUIElement"] = "other"
    assert not text.is_newline_edit(before, after)
    ax.trusted = False
    assert not text.is_newline_edit(before, after)
    assert not ax.writes
