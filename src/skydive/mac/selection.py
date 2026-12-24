"""Read the front Calc sheet's selection without inspecting cell contents."""

from __future__ import annotations

from dataclasses import dataclass
import re
import sys
import time
from typing import Any


_CALC_BUNDLE = "org.libreoffice.script"
_CALC_WINDOW = re.compile(r"(?:\.(?:ods|ots|xlsx?|xlsm|xlsb|csv|fods)|LibreOffice Calc)$", re.I)


@dataclass(frozen=True)
class Selection:
    """Opaque process/window/sheet identity and a verified single-cell focus, if any."""

    app: str
    window: str
    cell: str | None
    focused: bool
    pane: str | None = None
    editing: bool = False


def _cell_address(title: str) -> str | None:
    match = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", title)
    if not match:
        return None
    column, row = match.groups()
    if (len(column) == 3 and column > "XFD") or int(row) > 1048576:
        return None
    return title


def _observe(ax: Any, pid: int) -> Selection | None:
    # Limit each AX message as well as the complete observation. No polling or
    # recursive AXChildren walk (a spreadsheet can expose millions of cells).
    deadline = time.monotonic() + 0.15
    identity = str(pid)

    def bounded(element: Any) -> Any:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or ax.AXUIElementSetMessagingTimeout(element, min(0.05, remaining)):
            raise TimeoutError
        return element

    def read(element: Any, attr: str) -> Any:
        error, value = ax.AXUIElementCopyAttributeValue(bounded(element), attr, None)
        if error or value is None:
            raise ValueError
        return value

    def unknown() -> Selection:
        return Selection(_CALC_BUNDLE, identity, None, False)

    try:
        if not ax.AXIsProcessTrusted():
            return unknown()
        app = ax.AXUIElementCreateApplication(pid)
        if not read(app, "AXFrontmost"):
            return unknown()
        window = read(app, "AXFocusedWindow")
        identity += f":{hash(window)}"
        if read(window, "AXSubrole") != "AXStandardWindow" or read(window, "AXModal"):
            return unknown()
        # Writer and Calc share a bundle. Never return or log the title.
        if not _CALC_WINDOW.search(read(window, "AXTitle")):
            return None

        focus = read(app, "AXFocusedUIElement")
        if read(focus, "AXWindow") != window or not read(focus, "AXFocused"):
            return unknown()
        role = read(focus, "AXRole")
        if role == "AXTextArea":
            # Calc swaps the table cursor for a sibling editor. Only its shared
            # pane can authorize committing a value whose cursor we already saw.
            group = read(focus, "AXParent")
            if read(group, "AXRole") != "AXGroup":
                return unknown()
            pane = f"{identity}:{hash(read(group, 'AXParent'))}"
            if (read(app, "AXFocusedUIElement") != focus or read(app, "AXFocusedWindow") != window
                    or not read(app, "AXFrontmost") or time.monotonic() > deadline):
                return unknown()
            return Selection(_CALC_BUNDLE, identity, None, False, pane, editing=True)
        if role not in ("AXTextField", "AXTable"):
            return unknown()
        table = focus if role == "AXTable" else read(focus, "AXParent")
        if read(table, "AXRole") != "AXTable" or not read(table, "AXFocused"):
            return unknown()
        pane = f"{identity}:{hash(read(table, 'AXParent'))}"
        identity += f":{hash(table)}"
        if role == "AXTable":
            # On first activation Calc sometimes exposes only the sheet.
            return unknown()
        address = _cell_address(read(focus, "AXTitle"))
        if not address:
            return unknown()
        # Calc represents a plain cursor by zero selected children. A range
        # keeps that same focused cell but additionally exposes its members.
        error, count = ax.AXUIElementGetAttributeValueCount(bounded(table), "AXSelectedChildren", None)
        if error or count != 0:
            return unknown()
        if (read(app, "AXFocusedUIElement") != focus or read(app, "AXFocusedWindow") != window
                or not read(app, "AXFrontmost") or time.monotonic() > deadline):
            return unknown()
        return Selection(_CALC_BUNDLE, identity, address, True, pane)
    except Exception:
        # Unavailable AX attributes, transient stale elements, timeouts, etc.
        return unknown()


def read_selection() -> Selection | None:
    """Return None outside supported contexts, or an unverified result on AX failure."""
    if sys.platform != "darwin":
        return None
    try:
        import AppKit  # type: ignore[import-not-found]

        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None or front.bundleIdentifier() != _CALC_BUNDLE:
            return None
        pid = int(front.processIdentifier())
    except Exception:
        return None
    try:
        import ApplicationServices as ax  # type: ignore[import-not-found]
    except ImportError:
        return Selection(_CALC_BUNDLE, str(pid), None, False)
    return _observe(ax, pid)
