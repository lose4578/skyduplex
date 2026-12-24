"""Bounded, read-after-write text input for the focused macOS AX control.

No clipboard, window titles, tree search or focus changes. Only an unsupported
result permits the caller to use its original input path. A failed transaction
can have changed the field, so it must never be replayed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import secrets
import sys
import time
from typing import Any, Callable, Literal


_MAX_UNITS = 32_768  # A composer or short field, not a document editor.
_DIGEST_KEY = secrets.token_bytes(32)
_UNSUPPORTED = {-25205, -25208}  # attribute unsupported, not implemented
_NO_VALUE = -25212
_CANNOT_COMPLETE = -25204
_SHEETS = {"org.libreoffice.script", "com.microsoft.Excel", "com.apple.iWork.Numbers"}
_SPOTLIGHT = {"com.apple.campo", "com.apple.Spotlight"}
_DINGTALK = "com.alibaba.DingTalkMac"
_TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}


@dataclass(frozen=True)
class TextSnapshot:
    app: str
    role: str
    subrole: str
    pid: int
    window: int
    element: int
    empty: bool
    digest: bytes = field(repr=False)

    @property
    def is_spotlight_query(self) -> bool:
        return self.app in _SPOTLIGHT and self.role in ("AXTextField", "AXSearchField")

    def submission_key(self, value: str | None = None) -> tuple[str, int, int, bytes]:
        """A chat may replace its editor after submitting. Scope deduplication to its window."""
        return self.app, self.pid, self.window, self.digest if value is None else _digest(value)


@dataclass(frozen=True)
class TextResult:
    status: Literal["verified", "unsupported", "failed"]
    method: str
    verified: bool
    error: str | None
    snapshot: TextSnapshot | None
    app: str = ""


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), key=_DIGEST_KEY, digest_size=32).digest()


def matches_text(snapshot: TextSnapshot, text: str) -> bool:
    """Compare within this process without preserving even a short guessable draft."""
    return snapshot.digest == _digest(text)


class _Stop(Exception):
    """Only fixed error labels may leave this module."""


def _check(error: int) -> None:
    if error:
        raise _Stop("timeout" if error == _CANNOT_COMPLETE else "unavailable")


def _utf16(text: str) -> bytes:
    if len(text) > _MAX_UNITS:
        raise _Stop("too_large")
    data = text.encode("utf-16-le")
    if len(data) > 2 * _MAX_UNITS:
        raise _Stop("too_large")
    return data


class _Field:
    def __init__(self, can_dispatch: Callable[[], bool] | None = None) -> None:
        self.can_dispatch = can_dispatch
        self.app = ""
        self.method = "none"
        self.deadline = time.monotonic() + 0.6

    def bounded(self, element: Any) -> Any:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise _Stop("timeout")
        _check(self.ax.AXUIElementSetMessagingTimeout(element, min(remaining, 0.075)))
        return element

    def get(self, element: Any, name: str, *, optional: bool = False) -> Any:
        # The system-wide timeout is process-global. Do not overwrite it.
        handle = element if element is self.system else self.bounded(element)
        error, value = self.ax.AXUIElementCopyAttributeValue(handle, name, None)
        if time.monotonic() >= self.deadline:
            raise _Stop("timeout")
        if optional and (error in _UNSUPPORTED or error == _NO_VALUE):
            return None
        _check(error)
        if value is None and not optional:
            raise _Stop("unavailable")
        return value

    def connect(self, expected: TextSnapshot | None = None) -> None:
        if sys.platform != "darwin":
            raise _Stop("unsupported")
        try:
            import AppKit  # type: ignore[import-not-found]

            front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if front is None:
                raise _Stop("unavailable")
            self.app = str(front.bundleIdentifier() or "")
            self.pid = int(front.processIdentifier())
            import ApplicationServices as ax  # type: ignore[import-not-found]
        except ImportError:
            raise _Stop("unsupported") from None
        if not ax.AXIsProcessTrusted():
            raise _Stop("unsupported")
        self.ax = ax
        # Spotlight can keep the underlying application marked frontmost.
        # Never assume that application's last focused field still has focus.
        self.system = ax.AXUIElementCreateSystemWide()
        self.target = self.get(self.system, "AXFocusedUIElement")
        error, pid = ax.AXUIElementGetPid(self.target, None)
        _check(error)
        if pid != self.pid:
            owner = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            if not owner:
                raise _Stop("focus_changed")
            self.app = str(owner.bundleIdentifier() or "")
            self.pid = int(pid)
            if self.app not in _SPOTLIGHT:
                raise _Stop("focus_changed")
        if expected and (self.app, self.pid) != (expected.app, expected.pid):
            raise _Stop("focus_changed")
        if self.app in _SHEETS:
            raise _Stop("unsupported")
        self.root = ax.AXUIElementCreateApplication(self.pid)
        if self.get(self.root, "AXFocusedUIElement") != self.target:
            raise _Stop("focus_changed")
        self.role = self.get(self.target, "AXRole")
        if "Secure" in self.role or self.role == "AXPasswordField":
            raise _Stop("secure")
        if self.app in _SPOTLIGHT and self.role not in ("AXTextField", "AXSearchField"):
            raise _Stop("focus_changed")
        if self.role not in _TEXT_ROLES:
            raise _Stop("unsupported")
        self.subrole = self.unprotected_subrole()
        self.window = self.get(self.target, "AXWindow")
        if expected and (hash(self.window), hash(self.target), self.role, self.subrole) != (
            expected.window, expected.element, expected.role, expected.subrole
        ):
            raise _Stop("focus_changed")

    def unprotected_subrole(self) -> str:
        subrole = self.get(self.target, "AXSubrole", optional=True) or ""
        if "Secure" in subrole or "Password" in subrole or self.get(self.target, "AXProtectedContent", optional=True):
            raise _Stop("secure")
        enabled = self.get(self.target, "AXEnabled", optional=True)
        if enabled is not None and not enabled:
            raise _Stop("disabled")
        return subrole

    def check_focus(self) -> None:
        if self.app not in _SPOTLIGHT:
            if not self.get(self.root, "AXFrontmost") or self.get(self.root, "AXFocusedWindow") != self.window:
                raise _Stop("focus_changed")
        if (self.get(self.system, "AXFocusedUIElement") != self.target
                or self.get(self.target, "AXWindow") != self.window
                or not self.get(self.target, "AXFocused")):
            raise _Stop("focus_changed")
        if time.monotonic() >= self.deadline:
            raise _Stop("timeout")

    def read(self) -> str:
        self.check_focus()
        size = self.get(self.target, "AXNumberOfCharacters", optional=True)
        if size is not None and size > _MAX_UNITS:
            raise _Stop("too_large")
        # A field can switch into protected-entry mode without changing its
        # AX object. Check again before every value read, including retries.
        if self.unprotected_subrole() != self.subrole:
            raise _Stop("focus_changed")
        value = self.get(self.target, "AXValue")
        if not isinstance(value, str):
            raise _Stop("unavailable")
        length = len(_utf16(value)) // 2
        if size is not None and size != length:
            raise _Stop("value_changed")
        self.check_focus()
        return value

    def snapshot(self, value: str) -> TextSnapshot:
        return TextSnapshot(self.app, self.role, self.subrole, self.pid, hash(self.window),
                            hash(self.target), not value, _digest(value))

    def selection(self, size: int) -> tuple[int, int] | None:
        raw = self.get(self.target, "AXSelectedTextRange", optional=True)
        if raw is None:
            return (0, 0) if size == 0 else None
        ok, pair = self.ax.AXValueGetValue(raw, self.ax.kAXValueCFRangeType, None)
        if not ok:
            raise _Stop("selection_unknown")
        start, length = pair
        if min(start, length) < 0 or start + length > size:
            raise _Stop("selection_unknown")
        return start, length

    def writable(self, name: str) -> bool:
        error, result = self.ax.AXUIElementIsAttributeSettable(self.bounded(self.target), name, None)
        if error in _UNSUPPORTED:
            return False
        _check(error)
        return bool(result)

    def check_dispatch(self) -> None:
        if self.can_dispatch is not None and not self.can_dispatch():
            raise _Stop("cancelled")

    def set(self, name: str, value: Any) -> int:
        self.check_focus()
        target = self.bounded(self.target)
        self.check_dispatch()
        return self.ax.AXUIElementSetAttributeValue(target, name, value)

    def write(self, text: str, replace: bool, fallback: Callable[[], object] | None,
              prior: TextSnapshot | None) -> TextSnapshot:
        if not text or "\x00" in text:
            raise _Stop("invalid_text")
        incoming = _utf16(text)
        original = self.read()
        if prior and self.snapshot(original) != prior:
            raise _Stop("value_changed")
        if self.app == _DINGTALK and self.role == "AXTextArea" and original and not prior:
            raise _Stop("draft_protected")
        data = _utf16(original)
        size = len(data) // 2
        current = self.selection(size)
        full = (0, size)
        if replace and self.role == "AXTextArea" and original and original != text and current != full:
            raise _Stop("draft_protected")
        wanted = full if replace else current
        if wanted is None:
            raise _Stop("selection_unknown")
        start, length = wanted
        try:
            expected = (data[:2 * start] + incoming + data[2 * (start + length):]).decode("utf-16-le")
        except UnicodeDecodeError:
            raise _Stop("selection_unknown") from None
        _utf16(expected)

        def unchanged(selection: tuple[int, int] | None) -> None:
            if self.read() != original:
                raise _Stop("value_changed")
            if self.selection(size) != selection:
                raise _Stop("selection_unknown")
            self.check_focus()

        if expected == original:
            unchanged(current)
            self.method = "unchanged"
            return self.snapshot(original)

        # Never delete then type. Select the exact replacement span, or use
        # AXValue only when the intent is to replace the entire known value.
        selected = self.writable("AXSelectedText")
        can_select = current == wanted or self.writable("AXSelectedTextRange")
        if selected and can_select:
            self.method = "AXSelectedText"
        elif wanted == full and self.writable("AXValue"):
            self.method = "AXValue"
        elif can_select and fallback:
            self.method = "quartz"
        else:
            raise _Stop("no_write")

        unchanged(current)
        if self.method != "AXValue" and current != wanted:
            span = self.ax.AXValueCreate(self.ax.kAXValueCFRangeType, wanted)
            if span is None:
                raise _Stop("selection_unknown")
            _check(self.set("AXSelectedTextRange", span))
            unchanged(wanted)

        if self.method != "quartz":
            error = self.set(self.method, text)
            # Only an explicit unsupported response rules out a pending AX
            # write. Never replay an accepted but delayed write or a timeout.
            if error in _UNSUPPORTED and fallback and (current == wanted or self.method == "AXSelectedText"):
                unchanged(wanted)
                self.method = "quartz"
            elif error:
                raise _Stop("timeout" if error == _CANNOT_COMPLETE else "write_failed")
        if self.method == "quartz":
            assert fallback is not None
            self.check_dispatch()
            try:
                fallback()
            except Exception:
                raise _Stop("write_failed") from None

        for delay in (0, 0.015, 0.035, 0.06):
            if delay:
                if time.monotonic() + delay >= self.deadline:
                    raise _Stop("timeout")
                time.sleep(delay)
            observed = self.read()
            if observed == expected:
                return self.snapshot(observed)
            if observed != original:
                raise _Stop("mismatch")
        raise _Stop("no_write")


def read_text_snapshot(expected: TextSnapshot | None = None) -> TextSnapshot | None:
    """If given a previous snapshot, never read a different control's text."""
    field = _Field()
    try:
        field.connect(expected)
        return field.snapshot(field.read())
    except Exception:
        return None


def verify_text_snapshot(snapshot: TextSnapshot) -> bool:
    return snapshot is not None and read_text_snapshot(snapshot) == snapshot


def is_newline_edit(before: TextSnapshot, after: TextSnapshot | None) -> bool:
    """Confirm that the same focused editor only appended one line ending."""
    if before is None or after is None or before.empty or after.empty:
        return False
    if (before.app, before.pid, before.window, before.element, before.role, before.subrole) != (
        after.app, after.pid, after.window, after.element, after.role, after.subrole
    ):
        return False
    try:
        field = _Field()
        field.connect(after)
        value = field.read()
        if field.snapshot(value) != after or value.isspace():
            return False
        return any(value.endswith(ending) and matches_text(before, value[:-len(ending)])
                   for ending in ("\r\n", "\n", "\r"))
    except Exception:
        return False


def write_text(text: str, *, replace: bool = False,
               fallback: Callable[[], object] | None = None,
               expected: TextSnapshot | None = None,
               require_snapshot: bool = False,
               can_dispatch: Callable[[], bool] | None = None) -> TextResult:
    """Insert at the selection, or replace the field. Fallback must only type text."""
    field = _Field(can_dispatch)
    try:
        field.connect(expected)
        if require_snapshot and expected is None:
            # A new editable field appeared between the initial read and dispatch.
            raise _Stop("focus_changed")
        snapshot = field.write(text, replace, fallback, expected)
        return TextResult("verified", field.method, True, None, snapshot, field.app)
    except _Stop as exc:
        error = str(exc)
    except Exception:
        error = "unavailable"
    if error == "unsupported" and expected is not None:
        error = "focus_changed"
    status = "unsupported" if error == "unsupported" else "failed"
    return TextResult(status, field.method, False, error, None, field.app)
