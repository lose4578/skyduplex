"""Narrow, single-attempt macOS Accessibility actions at Quartz global point coordinates."""

from __future__ import annotations

from dataclasses import InitVar, dataclass
import math
import sys
import time
from typing import Any, Callable


_BUTTONS = {"AXButton", "AXCheckBox", "AXRadioButton", "AXDisclosureTriangle"}
_TEXT = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXSecureTextField", "AXSecureTextArea", "AXPasswordField"}
_SHEETS = {"org.libreoffice.script", "com.microsoft.Excel", "com.apple.iWork.Numbers"}
_SEND = {"send", "send message", "发送", "发送消息"}
# Exact names only. An unlabelled control or conflicting accessible names fall back to the
# controller's regular guarded mouse path. Keep only the index of a recognised intent.
_SAFE_NAMES = (
    "search", "搜索", "find", "查找", "expand", "展开", "collapse", "折叠",
    "show details", "显示详情", "hide details", "隐藏详情", "word wrap", "自动换行",
    "show line numbers", "显示行号",
)
_ABSENT = {-25205, -25212}  # kAXErrorAttributeUnsupported, kAXErrorNoValue


@dataclass(frozen=True)
class AXControl:
    """Opaque target and capability snapshot. No input text, titles, or descriptions."""

    pid: int
    app: str
    window: int
    element: int
    role: str
    subrole: str | None
    enabled: bool
    is_send: bool
    is_text: bool
    is_secure: bool
    can_press: bool
    can_focus: bool
    focused: bool
    x: float
    y: float
    refs: InitVar[tuple[Any, Any, Any, int]]

    def __post_init__(self, refs: tuple[Any, Any, Any, int]) -> None:
        # CF equality is stronger than hash equality. Keep native objects out of repr/asdict.
        object.__setattr__(self, "_refs", refs)


@dataclass(frozen=True)
class AXAction:
    """Only (False, False, None) permits a normal mouse fallback."""

    attempted: bool = False
    succeeded: bool = False
    error: str | None = None


def same_control(a: AXControl | None, b: AXControl | None) -> bool:
    """Compare identity and gate flags. Only a text control may gain focus between reads."""
    return bool(
        a and b and a.pid == b.pid and a.app == b.app
        and a.window == b.window and a.element == b.element
        and a.role == b.role and a.subrole == b.subrole
        and a.enabled == b.enabled and a.is_send == b.is_send and a.is_secure == b.is_secure
        and a._refs[:2] == b._refs[:2]
        and (a.is_text or a._refs[2] == b._refs[2])
    )


class _Probe:
    """One short read budget. A timeout invalidates the entire observation."""

    def __init__(self, ax: Any) -> None:
        self.ax = ax
        self.deadline = time.monotonic() + 0.18

    def bounded(self, node: Any) -> Any:
        left = self.deadline - time.monotonic()
        if left <= 0 or self.ax.AXUIElementSetMessagingTimeout(node, min(left, 0.05)):
            raise TimeoutError
        return node

    def read(self, node: Any, attr: str, *, optional: bool = False) -> Any:
        err, value = self.ax.AXUIElementCopyAttributeValue(self.bounded(node), attr, None)
        if optional and (err in _ABSENT or (not err and value is None)):
            return None
        if err or value is None:
            raise ValueError
        return value

    def settable(self, node: Any, attr: str) -> bool:
        err, flag = self.ax.AXUIElementIsAttributeSettable(self.bounded(node), attr, None)
        if err and err not in _ABSENT:
            raise ValueError
        return not err and bool(flag)

    def hit(self, workspace: Any, x: float, y: float) -> AXControl | None:
        front = workspace.frontmostApplication()
        pid = int(front.processIdentifier())
        bundle = str(front.bundleIdentifier() or "")
        if pid <= 0 or bundle in _SHEETS:
            return None  # Calc has its own verified selection and editor path.
        app = self.ax.AXUIElementCreateApplication(pid)
        if not self.read(app, "AXFrontmost"):
            return None
        window = self.read(app, "AXFocusedWindow")
        if self.read(window, "AXSubrole") != "AXStandardWindow" or self.read(window, "AXModal"):
            return None
        focus = self.read(app, "AXFocusedUIElement", optional=True)
        if focus is not None and focus != window and self.read(focus, "AXWindow") != window:
            return None

        # A system-wide hit respects occlusion by other apps. Do not set a messaging timeout
        # on this particular object: doing so would change the whole process's AX timeout.
        system = self.ax.AXUIElementCreateSystemWide()
        err, node = self.ax.AXUIElementCopyElementAtPosition(system, x, y, None)
        if err or node is None:
            return None
        for depth in range(3):
            err, owner = self.ax.AXUIElementGetPid(self.bounded(node), None)
            if err or owner != pid or self.read(node, "AXWindow") != window:
                return None
            role = self.read(node, "AXRole")
            if role in _BUTTONS or (depth == 0 and role in _TEXT):
                break
            if depth == 2 or role not in {"AXStaticText", "AXImage", "AXGroup"}:
                return None
            node = self.read(node, "AXParent")

        subrole = self.read(node, "AXSubrole", optional=True) or None
        is_text = role in _TEXT
        enabled_attr = self.read(node, "AXEnabled", optional=True)
        if enabled_attr not in (None, True, False):
            return None
        enabled = bool(enabled_attr)
        secure = any(key in role or key in (subrole or "") for key in ("Secure", "Password"))
        focused = False
        can_focus = can_press = is_send = False
        intent = -1
        if is_text:
            secure = secure or bool(self.read(node, "AXProtectedContent", optional=True))
            if (enabled or enabled_attr is None) and not secure and subrole in (None, "AXSearchField"):
                focused = focus == node and bool(self.read(node, "AXFocused"))
                can_focus = (focused or self.settable(node, "AXFocused")) and (
                    self.settable(node, "AXValue") or self.settable(node, "AXSelectedText")
                )
                # NSTextView may omit AXEnabled. Require positive evidence of both
                # writability and focusability. An explicit false always takes precedence.
                if enabled_attr is None:
                    enabled = can_focus
        else:
            labels = {
                label.strip().lower()
                for attribute in ("AXTitle", "AXDescription")
                if (label := self.read(node, attribute, optional=True)) and label.strip()
            }
            is_send = role == "AXButton" and bool(labels & _SEND)
            name = next(iter(labels)) if len(labels) == 1 else None
            if enabled and not secure and not subrole and name in _SAFE_NAMES:
                intent = _SAFE_NAMES.index(name)
                err, names = self.ax.AXUIElementCopyActionNames(self.bounded(node), None)
                can_press = not err and "AXPress" in names and "AXShowMenu" not in names

        # Detect changes while the AX calls were in flight, including app-local focus moves.
        if (
            self.read(app, "AXFocusedUIElement", optional=True) != focus
            or self.read(app, "AXFocusedWindow") != window
            or self.read(window, "AXModal")
            or not self.read(app, "AXFrontmost")
            or workspace.frontmostApplication().processIdentifier() != pid
            or time.monotonic() > self.deadline
        ):
            return None
        return AXControl(
            pid, bundle, hash(window), hash(node), role, subrole, enabled, is_send,
            is_text, secure, can_press, can_focus, focused, x, y, (window, node, focus, intent),
        )


def hit_test(x: float, y: float) -> AXControl | None:
    """Resolve only a supported topmost control in a standard foreground window."""
    if sys.platform != "darwin" or not math.isfinite(x) or not math.isfinite(y):
        return None
    try:
        import AppKit
        import ApplicationServices as ax

        if ax.AXIsProcessTrusted():
            return _Probe(ax).hit(AppKit.NSWorkspace.sharedWorkspace(), x, y)
    except Exception:
        pass  # Optional bridge, stale controls, missing attributes, unresponsive apps.
    return None


def is_focused(control: AXControl) -> bool:
    """Verify the original text control is still writable and owns keyboard focus."""
    current = hit_test(control.x, control.y)
    return bool(current and current.can_focus and current.focused and same_control(control, current))


def _attempt(
    control: AXControl, *, focus: bool, can_dispatch: Callable[[], bool] | None = None
) -> AXAction:
    if not control.enabled or control.is_secure:
        return AXAction(error="ax_disabled" if not control.enabled else "ax_secure")
    if not (control.can_focus if focus else control.can_press):
        return AXAction()
    current = hit_test(control.x, control.y)
    if current is None:
        return AXAction(error="ax_unverified")
    if (
        not same_control(control, current) or current._refs[2:] != control._refs[2:]
        or not (current.can_focus if focus else current.can_press)
    ):
        return AXAction(error="ax_target_changed")
    if focus and current.focused:
        return AXAction(succeeded=True)

    attempted = False
    try:
        import ApplicationServices as ax

        node = current._refs[1]
        if ax.AXUIElementSetMessagingTimeout(node, 0.12):
            return AXAction(error="ax_unverified")
        if can_dispatch is not None and not can_dispatch():
            return AXAction(error="user_override")
        # The app may have acted even if it times out or the bridge raises. Never retry.
        attempted = True
        if focus:
            err = ax.AXUIElementSetAttributeValue(node, "AXFocused", True)
        else:
            err = ax.AXUIElementPerformAction(node, "AXPress")
        if err:
            return AXAction(True, False, "ax_action_failed")
        if focus and not is_focused(current):
            return AXAction(True, False, "ax_focus_unverified")
        return AXAction(True, True)
    except Exception:
        return AXAction(attempted, False, "ax_action_failed" if attempted else "ax_unverified")


def try_press(control: AXControl, *, can_dispatch: Callable[[], bool] | None = None) -> AXAction:
    """Offer AXPress only for a single, otherwise approved click on a known simple control."""
    return _attempt(control, focus=False, can_dispatch=can_dispatch)


def try_focus(control: AXControl, *, can_dispatch: Callable[[], bool] | None = None) -> AXAction:
    """Request and verify focus without inspecting or changing the text."""
    return _attempt(control, focus=True, can_dispatch=can_dispatch)
