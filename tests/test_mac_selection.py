"""Exercise macOS selection checks without asking for trust or touching the desktop."""

from types import SimpleNamespace
import sys

import pytest

from skydive.mac import selection


class FakeAX:
    def __init__(self):
        self.attrs = {
            "app": {"AXFrontmost": True, "AXFocusedWindow": "window", "AXFocusedUIElement": "cell"},
            "window": {"AXTitle": "Private budget.ods", "AXSubrole": "AXStandardWindow", "AXModal": False},
            "table": {"AXRole": "AXTable", "AXFocused": True, "AXWindow": "window", "AXParent": "pane"},
            "cell": {"AXRole": "AXTextField", "AXTitle": "E2", "AXFocused": True,
                     "AXParent": "table", "AXWindow": "window"},
        }
        self.trusted = True
        self.count = (0, 0)
        self.reads = []

    def AXIsProcessTrusted(self):
        return self.trusted

    def AXUIElementCreateApplication(self, pid):
        assert pid == 17
        return "app"

    def AXUIElementSetMessagingTimeout(self, element, timeout):
        assert 0 < timeout <= 0.05
        return 0

    def AXUIElementCopyAttributeValue(self, element, attr, _):
        self.reads.append((element, attr))
        return 0, self.attrs[element][attr]

    def AXUIElementGetAttributeValueCount(self, element, attr, _):
        assert attr == "AXSelectedChildren"
        return self.count


@pytest.fixture
def ax(monkeypatch):
    api = FakeAX()
    front = SimpleNamespace(bundleIdentifier=lambda: "org.libreoffice.script", processIdentifier=lambda: 17)
    workspace = SimpleNamespace(frontmostApplication=lambda: front)
    appkit = SimpleNamespace(NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setattr(selection.sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "ApplicationServices", api)
    return api


def test_calc_cell_and_identity_do_not_reveal_content(ax):
    result = selection.read_selection()
    assert result.focused and result.cell == "E2" and result.app == "org.libreoffice.script"
    assert "Private" not in repr(result)
    ax.attrs["cell"]["AXTitle"] = "XFD1048576"
    ax.attrs["window"]["AXTitle"] = "Renamed.xlsx"
    moved = selection.read_selection()
    assert moved.cell == "XFD1048576" and moved.window == result.window
    ax.attrs["other"] = ax.attrs["table"].copy()
    ax.attrs["cell"]["AXParent"] = "other"
    assert selection.read_selection().window != result.window
    assert not any(attr in {"AXValue", "AXChildren", "AXSelectedText"} for _, attr in ax.reads)


def test_initial_sheet_has_no_assumed_address(ax):
    identity = selection.read_selection().window
    ax.attrs["app"]["AXFocusedUIElement"] = "table"
    observed = selection.read_selection()
    assert observed.window == identity
    assert not observed.focused and observed.cell is None


def test_editor_shares_pane_but_is_not_a_verified_cell(ax):
    before = selection.read_selection()
    ax.attrs["cell"].update(AXRole="AXTextArea", AXParent="group")
    ax.attrs["group"] = {"AXRole": "AXGroup", "AXParent": "pane"}
    editor = selection.read_selection()
    assert editor.editing and editor.pane == before.pane and editor.pane
    assert editor.cell is None and not editor.focused
    ax.attrs["group"]["AXParent"] = "toolbar"
    assert selection.read_selection().pane != before.pane


@pytest.mark.parametrize("node, attr, value", [
    ("app", "AXFrontmost", False),
    ("window", "AXModal", True),
    ("window", "AXSubrole", "AXDialog"),
    ("cell", "AXRole", "AXTextArea"),  # F2 editor
    ("table", "AXRole", "AXComboBox"),  # address input
    ("table", "AXRole", "AXGroup"),  # formula bar
    ("table", "AXFocused", False),
    ("cell", "AXFocused", False),
    ("cell", "AXWindow", "different"),
    ("cell", "AXTitle", None),
    ("cell", "AXTitle", "A1:B2"),
    ("cell", "AXTitle", "A0"),
    ("cell", "AXTitle", "XFE1"),
    ("cell", "AXTitle", "E1048577"),
])
def test_unverified_focus_fails_closed(ax, node, attr, value):
    ax.attrs[node][attr] = value
    observed = selection.read_selection()
    assert not observed.focused and observed.cell is None


@pytest.mark.parametrize("count", [(0, 2), (0, 1), (-25205, 0)])
def test_range_or_unreadable_selection_rejects_active_cell(ax, count):
    ax.count = count
    assert not selection.read_selection().focused


def test_front_app_filter(ax):
    ax.attrs["window"]["AXTitle"] = "Memo.odt"
    assert selection.read_selection() is None
    assert ("app", "AXFocusedUIElement") not in ax.reads
    ax.reads.clear()
    front = sys.modules["AppKit"].NSWorkspace.sharedWorkspace().frontmostApplication()
    front.bundleIdentifier = lambda: "com.example.unrelated"
    assert selection.read_selection() is None
    assert not ax.reads


def test_stale_focus_or_untrusted_ax(ax, monkeypatch):
    def changed(*args):
        ax.attrs["app"]["AXFocusedUIElement"] = "another-cell"
        return 0, 0

    monkeypatch.setattr(ax, "AXUIElementGetAttributeValueCount", changed)
    assert not selection.read_selection().focused
    ax.trusted = False
    ax.reads.clear()
    assert not selection.read_selection().focused
    assert not ax.reads
    monkeypatch.setitem(sys.modules, "ApplicationServices", None)
    assert not selection.read_selection().focused


def test_observation_deadline(ax, monkeypatch):
    ticks = iter([0.0, 0.01, 0.16])
    monkeypatch.setattr(selection, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    assert not selection.read_selection().focused
    assert ax.reads == [("app", "AXFrontmost")]
