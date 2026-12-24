"""No AppKit windows, Accessibility access or desktop interaction. All AX objects are doubles."""

from dataclasses import asdict
from types import SimpleNamespace
import sys

import pytest

from skydive.mac import ax_controls as controls


POINT = (-30.5, 75.25)  # logical point on a display to the left of the main display


class _AX:
    def __init__(self):
        self.pid = 24
        self.owner = 24
        self.bundle = "com.example.fixture"
        self.trusted = True
        self.hit = "target"
        self.attr = {
            "app": {"AXFrontmost": True, "AXFocusedWindow": "win", "AXFocusedUIElement": "other"},
            "win": {"AXSubrole": "AXStandardWindow", "AXModal": False},
            "other": {"AXWindow": "win"},
            "target": {"AXWindow": "win", "AXRole": "AXButton", "AXEnabled": True, "AXTitle": "Search"},
        }
        self.points = []
        self.actions = ["AXPress"]
        self.writable = {"AXFocused", "AXValue"}
        self.settable_queries = []
        self.writes = []
        self.status = 0
        self.reads = []
        self.focus_lands = True
        self.front = SimpleNamespace(processIdentifier=lambda: self.pid, bundleIdentifier=lambda: self.bundle)

    def AXIsProcessTrusted(self):
        return self.trusted

    def AXUIElementCreateApplication(self, pid):
        assert pid == self.pid
        return "app"

    def AXUIElementCreateSystemWide(self):
        return "system"

    def AXUIElementCopyElementAtPosition(self, source, x, y, _):
        assert source == "system"
        self.points.append((x, y))
        return 0, self.hit

    def AXUIElementGetPid(self, node, _):
        return 0, self.owner

    def AXUIElementSetMessagingTimeout(self, node, timeout):
        assert node != "system" and 0 < timeout <= 0.12
        return 0

    def AXUIElementCopyAttributeValue(self, node, name, _):
        self.reads.append((node, name))
        if name not in self.attr[node]:
            return -25205, None
        return 0, self.attr[node][name]

    def AXUIElementCopyActionNames(self, node, _):
        return 0, self.actions

    def AXUIElementIsAttributeSettable(self, node, attr, _):
        self.settable_queries.append(attr)
        return 0, attr in self.writable

    def AXUIElementPerformAction(self, node, name):
        self.writes.append((node, name))
        if self.status == "timeout":
            raise TimeoutError("private diagnostics")
        return self.status

    def AXUIElementSetAttributeValue(self, node, attr, value):
        self.writes.append((node, attr, value))
        if self.focus_lands:
            self.attr["app"]["AXFocusedUIElement"] = node
            self.attr[node]["AXFocused"] = value
        return self.status


@pytest.fixture
def ax(monkeypatch):
    api = _AX()
    workspace = SimpleNamespace(frontmostApplication=lambda: api.front)
    appkit = SimpleNamespace(NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setattr(controls.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "ApplicationServices", api)
    yield api
    assert not {attr for _, attr in api.reads} & {"AXValue", "AXSelectedText", "AXChildren", "AXHelp"}
    assert ("win", "AXTitle") not in api.reads


@pytest.mark.parametrize("role", ["AXButton", "AXCheckBox", "AXRadioButton", "AXDisclosureTriangle"])
def test_press_rehits_identical_quartz_coordinates_and_performs_once(ax, role):
    ax.attr["target"].update(AXRole=role, AXTitle="展开")
    ax.attr["icon"] = {"AXRole": "AXImage", "AXWindow": "win", "AXParent": "group"}
    ax.attr["group"] = {"AXRole": "AXGroup", "AXWindow": "win", "AXParent": "target"}
    ax.hit = "icon"
    target = controls.hit_test(*POINT)
    assert target.can_press and target.role == role and not target.is_send
    assert target.window == hash("win") and target.element == hash("target")
    result = controls.try_press(target)
    assert result.succeeded and result.attempted
    assert ax.points == [POINT, POINT] and ax.writes == [("target", "AXPress")]


@pytest.mark.parametrize("label, send", [
    ("Send", True), (" SEND MESSAGE ", True), ("发送", True), ("发送消息", True),
    ("Send later", False), ("Resend", False), ("发送文件", False), ("取消发送", False),
    ("Delete", False), ("提交", False), ("OK", False), ("private draft", False), ("", False),
])
def test_send_gate_matches_only_exact_accessible_labels(ax, label, send):
    ax.attr["target"].update(AXDescription=label, AXTitle="")
    target = controls.hit_test(*POINT)
    assert target.is_send is send and not target.can_press
    assert not controls.try_press(target).attempted and not ax.writes
    assert "private" not in repr(target) and "private" not in str(asdict(target))
    assert "_refs" not in asdict(target)


@pytest.mark.parametrize("change", ["title", "subrole", "disabled", "menu", "unsupported"])
def test_unknown_or_conflicting_intent_never_uses_press(ax, change):
    if change == "title":
        ax.attr["target"]["AXDescription"] = "Delete"
    elif change == "subrole":
        ax.attr["target"]["AXSubrole"] = "AXCloseButton"
    elif change == "disabled":
        ax.attr["target"]["AXEnabled"] = False
    elif change == "menu":
        ax.actions.append("AXShowMenu")
    else:
        ax.actions.clear()
    target = controls.hit_test(*POINT)
    assert not target.can_press and not controls.try_press(target).attempted and not ax.writes


@pytest.mark.parametrize("change", ["owner", "pid", "bundle", "window", "control", "focus", "intent", "role", "dialog"])
def test_identity_drift_cancels_without_mouse_fallback(ax, change):
    target = controls.hit_test(*POINT)
    if change == "owner":
        ax.owner = 28
    elif change == "pid":
        ax.owner = ax.pid = 28
    elif change == "bundle":
        ax.bundle = "com.example.other"
    elif change == "window":
        ax.attr["newWin"] = ax.attr["win"]
        ax.attr["app"]["AXFocusedWindow"] = "newWin"
        ax.attr["target"]["AXWindow"] = ax.attr["other"]["AXWindow"] = "newWin"
    elif change == "control":
        ax.hit = "replacement"
        ax.attr["replacement"] = dict(ax.attr["target"])
    elif change == "focus":
        ax.attr["app"]["AXFocusedUIElement"] = "target"
    elif change == "intent":
        ax.attr["target"]["AXTitle"] = "Expand"
    elif change == "role":
        ax.attr["target"]["AXRole"] = "AXRadioButton"
    else:
        ax.attr["win"]["AXModal"] = True
    result = controls.try_press(target)
    assert not result.attempted and not result.succeeded and result.error
    assert not ax.writes


def test_send_button_must_still_be_enabled_and_have_same_intent(ax):
    ax.attr["target"]["AXTitle"] = "Send"
    target = controls.hit_test(*POINT)
    ax.attr["target"]["AXEnabled"] = False
    assert not controls.same_control(target, controls.hit_test(*POINT))
    ax.attr["target"].update(AXEnabled=True, AXTitle="Delete")
    assert not controls.same_control(target, controls.hit_test(*POINT))
    ax.attr["target"]["AXTitle"] = "Send"
    ax.attr["app"]["AXFocusedUIElement"] = "target"
    assert not controls.same_control(target, controls.hit_test(*POINT))


@pytest.mark.parametrize("focus", [True, False])
@pytest.mark.parametrize("allowed", [True, False])
def test_last_moment_user_override_after_rehit(ax, focus, allowed):
    if focus:
        ax.attr["target"].update(AXRole="AXTextField", AXFocused=False)
    target = controls.hit_test(*POINT)
    checks = []

    def can_dispatch():
        checks.append((len(ax.points), len(ax.writes)))
        return allowed

    action = controls.try_focus if focus else controls.try_press
    outcome = action(target, can_dispatch=can_dispatch)
    assert checks == [(2, 0)]
    if allowed:
        assert outcome == controls.AXAction(True, True) and len(ax.writes) == 1
    else:
        assert outcome == controls.AXAction(error="user_override") and not ax.writes


@pytest.mark.parametrize("status", [-25204, "timeout"])
def test_press_timeout_may_have_acted_and_must_never_fall_back(ax, status):
    ax.status = status
    outcome = controls.try_press(controls.hit_test(*POINT))
    assert outcome.attempted and not outcome.succeeded and outcome.error == "ax_action_failed"
    assert len(ax.writes) == 1 and "private" not in repr(outcome)


@pytest.mark.parametrize("role", ["AXTextField", "AXTextArea"])
def test_text_focus_is_verified_and_idempotent(ax, role):
    ax.attr["target"].update(AXRole=role, AXFocused=False)
    target = controls.hit_test(*POINT)
    assert target.is_text and target.can_focus and not target.focused and not target.is_secure
    assert controls.try_focus(target) == controls.AXAction(True, True)
    assert controls.is_focused(target)
    assert controls.try_focus(controls.hit_test(*POINT)) == controls.AXAction(False, True)
    assert ax.writes == [("target", "AXFocused", True)]
    assert ("target", "AXTitle") not in ax.reads
    ax.attr["app"]["AXFocusedUIElement"] = "other"
    assert not controls.is_focused(target)


@pytest.mark.parametrize("kwargs", [
    {"AXSubrole": "AXSecureTextField"}, {"AXRole": "AXSecureTextField"}, {"AXProtectedContent": True},
])
def test_secure_controls_are_identified_without_probing_text_or_writability(ax, kwargs):
    ax.attr["target"]["AXRole"] = "AXTextField"
    ax.attr["target"].update(**kwargs)
    target = controls.hit_test(*POINT)
    assert target.is_secure and not target.can_focus and not controls.try_focus(target).attempted
    assert not ax.writes and not ax.settable_queries


def test_unverified_or_read_only_focus_never_authorizes_typing(ax):
    ax.attr["target"].update(AXRole="AXTextField", AXFocused=False)
    ax.writable = {"AXFocused"}
    assert not controls.hit_test(*POINT).can_focus
    ax.writable.add("AXSelectedText")
    ax.focus_lands = False
    outcome = controls.try_focus(controls.hit_test(*POINT))
    assert outcome.attempted and not outcome.succeeded and outcome.error == "ax_focus_unverified"
    assert ax.writes == [("target", "AXFocused", True)]


def test_nstextview_missing_enabled_requires_writable_and_focusable(ax):
    del ax.attr["target"]["AXEnabled"]
    assert not controls.hit_test(*POINT).can_press
    ax.attr["target"].update(AXRole="AXTextArea", AXFocused=False)
    ax.writable = {"AXFocused"}
    assert not controls.hit_test(*POINT).enabled
    ax.writable = {"AXSelectedText", "AXValue"}
    assert not controls.hit_test(*POINT).enabled
    ax.writable.add("AXFocused")
    area = controls.hit_test(*POINT)
    assert area.enabled and area.can_focus and controls.try_focus(area).succeeded
    ax.attr["target"]["AXEnabled"] = False
    disabled = controls.hit_test(*POINT)
    assert not disabled.enabled and not disabled.can_focus


def test_no_sheets_untrusted_process_unbounded_walk_or_delayed_observation(ax, monkeypatch):
    ax.bundle = "org.libreoffice.script"
    assert controls.hit_test(*POINT) is None and not ax.reads
    ax.bundle = "com.example.fixture"
    ax.trusted = False
    assert controls.hit_test(*POINT) is None and not ax.reads
    ax.trusted = True
    ax.attr["target"].update(AXRole="AXGroup", AXParent="target")
    assert controls.hit_test(*POINT) is None
    assert ax.reads.count(("target", "AXParent")) == 2
    ticks = iter([0.0, 0.2])
    monkeypatch.setattr(controls, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    ax.reads.clear()
    assert controls.hit_test(*POINT) is None and not ax.reads
