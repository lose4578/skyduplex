"""Native macOS Quartz CGEvent input control and physical human safety overrides.

Zero ``torch`` / ``transformers`` imports:
- :class:`MacInputController` dispatches all SkyDuplex :class:`ActionType` actions in
  macOS Quartz **logical points** via :meth:`DisplayInfo.norm_to_logical_point`
  (immune to Retina 2x physical-pixel overshoot), prefers verified Accessibility input
  and falls back to bounded Unicode key events for compatible targets. Execution
  defaults strictly to ``dry_run=True`` so no OS input fires unless explicitly enabled.
- :class:`HumanSafetyMonitor` provides ``Esc+Esc`` emergency stop (within 1.0s),
  physical mouse-movement override detection (``> 48 pt``), and high-risk hotkey gating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from skydive.mac.permissions import DisplayInfo
from skydive.protocol.ir import ActionStep, ActionType

# macOS HIToolbox virtual keycodes (US ANSI layout + navigation/function keys)
MACOS_KEYCODES: Dict[str, int] = {
    # Letters
    "a": 0x00,
    "s": 0x01,
    "d": 0x02,
    "f": 0x03,
    "h": 0x04,
    "g": 0x05,
    "z": 0x06,
    "x": 0x07,
    "c": 0x08,
    "v": 0x09,
    "b": 0x0B,
    "q": 0x0C,
    "w": 0x0D,
    "e": 0x0E,
    "r": 0x0F,
    "y": 0x10,
    "t": 0x11,
    "o": 0x1F,
    "u": 0x20,
    "i": 0x22,
    "p": 0x23,
    "l": 0x25,
    "j": 0x26,
    "k": 0x28,
    "n": 0x2D,
    "m": 0x2E,
    # Digits
    "1": 0x12,
    "2": 0x13,
    "3": 0x14,
    "4": 0x15,
    "6": 0x16,
    "5": 0x17,
    "9": 0x19,
    "7": 0x1A,
    "8": 0x1C,
    "0": 0x1D,
    # Punctuation
    "=": 0x18,
    "equal": 0x18,
    "equals": 0x18,
    "plus": 0x18,
    "-": 0x1B,
    "minus": 0x1B,
    "]": 0x1E,
    "rightbracket": 0x1E,
    "[": 0x21,
    "leftbracket": 0x21,
    "'": 0x27,
    "quote": 0x27,
    ";": 0x29,
    "semicolon": 0x29,
    "\\": 0x2A,
    "backslash": 0x2A,
    ",": 0x2B,
    "comma": 0x2B,
    "/": 0x2C,
    "slash": 0x2C,
    ".": 0x2F,
    "period": 0x2F,
    "dot": 0x2F,
    "`": 0x32,
    "grave": 0x32,
    "backtick": 0x32,
    # Control / whitespace / editing
    "return": 0x24,
    "enter": 0x24,
    "tab": 0x30,
    "space": 0x31,
    " ": 0x31,
    "backspace": 0x33,
    "delete": 0x33,
    "escape": 0x35,
    "esc": 0x35,
    "forward_delete": 0x75,
    "forwarddelete": 0x75,
    "del": 0x75,
    "help": 0x72,
    # Navigation
    "home": 0x73,
    "pageup": 0x74,
    "page_up": 0x74,
    "pgup": 0x74,
    "end": 0x77,
    "pagedown": 0x79,
    "page_down": 0x79,
    "pgdn": 0x79,
    "left": 0x7B,
    "arrowleft": 0x7B,
    "right": 0x7C,
    "arrowright": 0x7C,
    "down": 0x7D,
    "arrowdown": 0x7D,
    "up": 0x7E,
    "arrowup": 0x7E,
    # Function keys
    "f1": 0x7A,
    "f2": 0x78,
    "f3": 0x63,
    "f4": 0x76,
    "f5": 0x60,
    "f6": 0x61,
    "f7": 0x62,
    "f8": 0x64,
    "f9": 0x65,
    "f10": 0x6D,
    "f11": 0x67,
    "f12": 0x6F,
    # Modifiers (when pressed standalone)
    "cmd": 0x37,
    "command": 0x37,
    "meta": 0x37,
    "super": 0x37,
    "shift": 0x38,
    "capslock": 0x39,
    "caps_lock": 0x39,
    "alt": 0x3A,
    "option": 0x3A,
    "opt": 0x3A,
    "ctrl": 0x3B,
    "control": 0x3B,
}

# Quartz CGEventFlags bitmasks
_FLAG_SHIFT = 0x00020000
_FLAG_CONTROL = 0x00040000
_FLAG_ALTERNATE = 0x00080000
_FLAG_COMMAND = 0x00100000

MACOS_MODIFIER_FLAGS: Dict[str, int] = {
    "shift": _FLAG_SHIFT,
    "ctrl": _FLAG_CONTROL,
    "control": _FLAG_CONTROL,
    "alt": _FLAG_ALTERNATE,
    "option": _FLAG_ALTERNATE,
    "opt": _FLAG_ALTERNATE,
    "cmd": _FLAG_COMMAND,
    "command": _FLAG_COMMAND,
    "meta": _FLAG_COMMAND,
    "super": _FLAG_COMMAND,
    "win": _FLAG_COMMAND,
}

# Quartz CGEvent constants (with fallback values matching macOS SDK headers)
_K_CG_EVENT_LEFT_MOUSE_DOWN = 1
_K_CG_EVENT_LEFT_MOUSE_UP = 2
_K_CG_EVENT_RIGHT_MOUSE_DOWN = 3
_K_CG_EVENT_RIGHT_MOUSE_UP = 4
_K_CG_EVENT_MOUSE_MOVED = 5
_K_CG_EVENT_LEFT_MOUSE_DRAGGED = 6
_K_CG_EVENT_OTHER_MOUSE_DOWN = 25
_K_CG_EVENT_OTHER_MOUSE_UP = 26

_K_CG_MOUSE_BUTTON_LEFT = 0
_K_CG_MOUSE_BUTTON_RIGHT = 1
_K_CG_MOUSE_BUTTON_CENTER = 2

_K_CG_MOUSE_EVENT_CLICK_STATE = 1
_K_CG_SCROLL_EVENT_UNIT_PIXEL = 0
_K_CG_HID_EVENT_TAP = 0

MAX_QUARTZ_UNICODE_UTF16_UNITS = 20

_HIGH_RISK_HOTKEYS = frozenset(
    {
        frozenset({"cmd", "q"}),
        frozenset({"cmd", "w"}),
        frozenset({"cmd", "backspace"}),
        frozenset({"cmd", "shift", "backspace"}),
        frozenset({"cmd", "alt", "esc"}),
        frozenset({"cmd", "ctrl", "q"}),
        frozenset({"alt", "f4"}),
        frozenset({"ctrl", "alt", "del"}),
        frozenset({"ctrl", "q"}),
        frozenset({"ctrl", "w"}),
    }
)

_HIGH_RISK_TYPE_PATTERNS = (
    "rm -rf",
    "sudo rm ",
    "diskutil erase",
    "mkfs.",
    "dd if=",
    ":(){:|:&};:",
)

_KEY_CANONICAL_ALIAS = {
    "command": "cmd",
    "meta": "cmd",
    "super": "cmd",
    "win": "cmd",
    "control": "ctrl",
    "option": "alt",
    "opt": "alt",
    "delete": "backspace",
    "escape": "esc",
    "forward_delete": "del",
    "forwarddelete": "del",
}


def chunk_utf16_text(
    text: str,
    max_utf16_units: int = MAX_QUARTZ_UNICODE_UTF16_UNITS,
) -> List[Tuple[str, int]]:
    """Split ``text`` into chunks each fitting within ``<= max_utf16_units`` UTF-16 code units.

    Safely handles ASCII (1 unit), CJK (1 unit), and non-BMP emojis (2 units,
    surrogate pair) without ever splitting a Unicode code point in half.
    """
    if max_utf16_units < 2:
        raise ValueError(f"max_utf16_units must be >= 2 to hold surrogate pairs, got {max_utf16_units}")
    if not text:
        return []

    chunks: List[Tuple[str, int]] = []
    cur_chars: List[str] = []
    cur_units = 0

    for ch in text:
        ch_units = len(ch.encode("utf-16-le")) // 2
        if cur_chars and cur_units + ch_units > max_utf16_units:
            chunks.append(("".join(cur_chars), cur_units))
            cur_chars = [ch]
            cur_units = ch_units
        else:
            cur_chars.append(ch)
            cur_units += ch_units

    if cur_chars:
        chunks.append(("".join(cur_chars), cur_units))
    return chunks


def key_combo(step: ActionStep) -> Optional[List[str]]:
    """The chord a ``key`` action really asks for: ``key("cmd+space")`` -> ``["cmd", "space"]``.

    Training data renders hotkeys as ``key("a+b")`` too, so a ``key`` value with ``+`` between
    names is a chord, not a key name (``key("+")`` stays a single key). ``None`` otherwise."""
    if step.action_type != ActionType.KEY.value:
        return None
    raw = str(step.params.get("key", "")).strip()
    if len(raw) < 2 or "+" not in raw:
        return None
    keys = [k.strip() for k in raw.split("+") if k.strip()]
    return keys if len(keys) > 1 else None


def is_high_risk_action(step: ActionStep) -> bool:
    """Return True if ``step`` is a high-risk hotkey, destructive text input, or flagged non-idempotent."""
    if step.is_non_idempotent:
        return True

    combo = key_combo(step)
    if step.action_type == ActionType.HOTKEY.value or combo is not None:
        raw_keys = combo if combo is not None else step.params.get("keys", [])
        if isinstance(raw_keys, str):
            raw_keys = raw_keys.split("+")
        norm = frozenset(
            _KEY_CANONICAL_ALIAS.get(str(k).strip().lower(), str(k).strip().lower())
            for k in raw_keys
            if str(k).strip()
        )
        if norm in _HIGH_RISK_HOTKEYS:
            return True

    if step.action_type in (ActionType.TYPE.value, ActionType.CLICK_AND_TYPE.value):
        typed = str(step.params.get("text", "")).lower()
        if any(pat in typed for pat in _HIGH_RISK_TYPE_PATTERNS):
            return True

    return False


class HumanSafetyMonitor:
    """Physical human-override safety monitor for live desktop control.

    Implements two deterministic physical kill-switches:
    1. ``Esc+Esc`` double-press within ``esc_window_s`` (default ``1.0s``) -> immediate stop.
    2. Physical user mouse displacement ``> mouse_override_threshold_pt`` (default ``48.0 pt``)
       relative to the last synthetic cursor position -> ``user_override_detected = True``.
    """

    def __init__(
        self,
        *,
        esc_window_s: float = 1.0,
        mouse_override_threshold_pt: float = 48.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.esc_window_s = float(esc_window_s)
        self.mouse_override_threshold_pt = float(mouse_override_threshold_pt)
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._stopped: bool = False
        self._stop_reason: Optional[str] = None
        self._last_esc_time: Optional[float] = None
        self._last_synthetic_cursor: Optional[Tuple[float, float]] = None
        self._user_override_detected: bool = False
        self._global_monitors: List[Any] = []

    def record_escape_press(self, now_s: Optional[float] = None) -> bool:
        """Record an ``Esc`` keypress; returns True and triggers stop on ``Esc+Esc`` within ``esc_window_s``."""
        ts = self._clock() if now_s is None else float(now_s)
        with self._lock:
            if self._last_esc_time is not None and (ts - self._last_esc_time) <= self.esc_window_s:
                self._stopped = True
                self._stop_reason = "esc_double_press"
                self._last_esc_time = ts
                return True
            self._last_esc_time = ts
            return False

    def record_synthetic_cursor(self, x_pt: float, y_pt: float) -> None:
        """Record the logical-point coordinates of the most recent synthetic agent mouse event."""
        with self._lock:
            self._last_synthetic_cursor = (float(x_pt), float(y_pt))

    def check_mouse_override(
        self,
        current_x_pt: float,
        current_y_pt: float,
        threshold_pt: Optional[float] = None,
    ) -> bool:
        """Return True and latch ``user_override_detected`` if physical cursor moved beyond threshold."""
        thresh = self.mouse_override_threshold_pt if threshold_pt is None else float(threshold_pt)
        with self._lock:
            if self._last_synthetic_cursor is None:
                return False
            sx, sy = self._last_synthetic_cursor
            dist = math.hypot(float(current_x_pt) - sx, float(current_y_pt) - sy)
            if dist > thresh:
                self._user_override_detected = True
                return True
            return False

    def poll_cursor_override(
        self,
        *,
        quartz_module: Optional[Any] = None,
        threshold_pt: Optional[float] = None,
    ) -> bool:
        """Query the OS cursor location via Quartz (when available) and check for user override."""
        quartz = quartz_module
        if quartz is None and sys.platform == "darwin":
            try:
                import Quartz as _quartz  # type: ignore[import-not-found]

                quartz = _quartz
            except ImportError:
                quartz = None
        if quartz is None:
            return False
        try:
            ev = quartz.CGEventCreate(None)
            loc = quartz.CGEventGetLocation(ev)
            return self.check_mouse_override(float(loc.x), float(loc.y), threshold_pt=threshold_pt)
        except Exception:
            return False

    def start_global_monitor(self) -> bool:
        """Install an optional macOS AppKit global Escape key monitor when available."""
        if sys.platform != "darwin":
            return False
        try:
            import AppKit  # type: ignore[import-not-found]

            mask = getattr(AppKit, "NSEventMaskKeyDown", 1 << 10)
            esc_code = MACOS_KEYCODES["escape"]

            def _handler(event: Any) -> None:
                try:
                    if int(event.keyCode()) == esc_code:
                        self.record_escape_press()
                except Exception:
                    pass

            mon = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(mask, _handler)
            if mon is not None:
                with self._lock:
                    self._global_monitors.append((AppKit, mon))
                return True
        except Exception:
            return False
        return False

    def stop_global_monitor(self) -> None:
        with self._lock:
            monitors = list(self._global_monitors)
            self._global_monitors.clear()
        for appkit, mon in monitors:
            try:
                appkit.NSEvent.removeMonitor_(mon)
            except Exception:
                pass

    def trigger_stop(self, reason: str = "manual") -> None:
        with self._lock:
            self._stopped = True
            self._stop_reason = reason

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def stop_reason(self) -> Optional[str]:
        with self._lock:
            return self._stop_reason

    @property
    def user_override_detected(self) -> bool:
        with self._lock:
            return self._user_override_detected

    def consume_user_override(self) -> bool:
        """Read and clear the latched ``user_override_detected`` flag atomically."""
        with self._lock:
            detected = self._user_override_detected
            self._user_override_detected = False
            return detected

    def reset(self) -> None:
        with self._lock:
            self._stopped = False
            self._stop_reason = None
            self._last_esc_time = None
            self._last_synthetic_cursor = None
            self._user_override_detected = False


@dataclass
class ActionExecutionResult:
    """Outcome of dispatching (or dry-run logging) one :class:`ActionStep`."""

    dispatched: bool
    dry_run: bool
    action_type: str
    logical_point: Optional[Tuple[float, float]] = None
    logical_end_point: Optional[Tuple[float, float]] = None
    description: str = ""
    error: Optional[str] = None
    native: Dict[str, Any] = field(default_factory=dict)


def _default_display() -> DisplayInfo:
    return DisplayInfo(
        display_id=0,
        origin_x_pt=0.0,
        origin_y_pt=0.0,
        width_pt=1440.0,
        height_pt=900.0,
        pixel_width=2880,
        pixel_height=1800,
        scale_factor=2.0,
        is_main=True,
    )


class MacInputController:
    """Dispatches SkyDuplex :class:`ActionStep` commands via macOS Quartz CGEvent or pyautogui.

    Strict safety default: ``dry_run=True`` logs exact logical-point coordinates and
    action details while posting **zero** OS events.
    """

    def __init__(
        self,
        display: Optional[DisplayInfo] = None,
        *,
        dry_run: bool = True,
        quartz_module: Optional[Any] = None,
        pyautogui_module: Optional[Any] = None,
        safety_monitor: Optional[HumanSafetyMonitor] = None,
        platform_override: Optional[str] = None,
        drag_steps: int = 8,
        event_delay_s: float = 0.0,
        log_fn: Optional[Callable[[str], None]] = None,
        native_actions: Optional[Any] = None,
    ) -> None:
        self.display: DisplayInfo = display or _default_display()
        self.dry_run: bool = bool(dry_run)
        self._platform: str = platform_override or sys.platform
        self._quartz: Optional[Any] = quartz_module
        self._pyautogui: Optional[Any] = pyautogui_module
        # Injected input modules are often recording/test devices. Never escape
        # their sandbox by sending real AX actions alongside them.
        self.native_actions = native_actions
        self._auto_native = (quartz_module is None and pyautogui_module is None
                             and self._platform == "darwin" and sys.platform == "darwin")
        self.safety_monitor = safety_monitor
        self.drag_steps = max(2, int(drag_steps))
        self.event_delay_s = max(0.0, float(event_delay_s))
        # Bound only while the agent is dispatching a real action. Run after any console
        # approvals/delays and again between the two halves of click-and-type.
        self.input_guard: Optional[Callable[[ActionStep], Optional[str]]] = None
        # Human-like click timing: let the target see the pointer arrive (hover / tracking areas)
        # before the press, and keep the button down briefly. Chromium/Electron apps (e.g. DingTalk)
        # can drop a move+down+up burst posted in the same instant.
        self.click_hover_s = 0.04
        self.click_hold_s = 0.04
        self._log_fn = log_fn

        if self._quartz is None and self._pyautogui is None and self._platform == "darwin":
            try:
                import Quartz as _quartz  # type: ignore[import-not-found]

                self._quartz = _quartz
            except ImportError:
                self._quartz = None

    @property
    def uses_quartz(self) -> bool:
        return self._quartz is not None

    def _qconst(self, name: str, default: int) -> int:
        assert self._quartz is not None
        return int(getattr(self._quartz, name, default))

    def _post_quartz(self, event: Any, *, flags: int = 0) -> None:
        assert self._quartz is not None
        # Always set the modifiers: a new event starts with those of the last posted one, so after
        # cmd+space or cmd+a plain text would go out as Cmd+text and be dropped.
        self._quartz.CGEventSetFlags(event, int(flags))
        tap = self._qconst("kCGHIDEventTap", _K_CG_HID_EVENT_TAP)
        self._quartz.CGEventPost(tap, event)
        if self.event_delay_s > 0.0:
            time.sleep(self.event_delay_s)

    def _quartz_mouse_event(
        self,
        ev_type: int,
        x_pt: float,
        y_pt: float,
        button: int,
        *,
        click_state: Optional[int] = None,
    ) -> None:
        assert self._quartz is not None
        ev = self._quartz.CGEventCreateMouseEvent(None, ev_type, (float(x_pt), float(y_pt)), button)
        if click_state is not None:
            field = self._qconst("kCGMouseEventClickState", _K_CG_MOUSE_EVENT_CLICK_STATE)
            self._quartz.CGEventSetIntegerValueField(ev, field, int(click_state))
        if self.safety_monitor is not None:
            self.safety_monitor.record_synthetic_cursor(x_pt, y_pt)
        self._post_quartz(ev)
        # Only record completed CGEventPost calls. App receipt is a separate observation.
        if self.native_actions is not None:
            name = {
                _K_CG_EVENT_MOUSE_MOVED: "move",
                _K_CG_EVENT_LEFT_MOUSE_DOWN: "leftDown",
                _K_CG_EVENT_LEFT_MOUSE_UP: "leftUp",
                _K_CG_EVENT_RIGHT_MOUSE_DOWN: "rightDown",
                _K_CG_EVENT_RIGHT_MOUSE_UP: "rightUp",
                _K_CG_EVENT_OTHER_MOUSE_DOWN: "otherDown",
                _K_CG_EVENT_OTHER_MOUSE_UP: "otherUp",
            }.get(ev_type)
            if name:
                self.native_actions.evidence.setdefault("mouse_posted", []).append(name)
        if ev_type == self._qconst("kCGEventMouseMoved", _K_CG_EVENT_MOUSE_MOVED):
            if self.click_hover_s > 0.0:
                time.sleep(self.click_hover_s)
        elif ev_type in (
            self._qconst("kCGEventLeftMouseDown", _K_CG_EVENT_LEFT_MOUSE_DOWN),
            self._qconst("kCGEventRightMouseDown", _K_CG_EVENT_RIGHT_MOUSE_DOWN),
            self._qconst("kCGEventOtherMouseDown", _K_CG_EVENT_OTHER_MOUSE_DOWN),
        ):
            if self.click_hold_s > 0.0:
                time.sleep(self.click_hold_s)

    def _quartz_key_event(self, keycode: int, *, flags: int = 0) -> None:
        assert self._quartz is not None
        for is_down in (True, False):
            ev = self._quartz.CGEventCreateKeyboardEvent(None, int(keycode), is_down)
            self._post_quartz(ev, flags=flags)

    def _quartz_type_unicode(self, text: str) -> None:
        assert self._quartz is not None
        for chunk, utf16_len in chunk_utf16_text(text, MAX_QUARTZ_UNICODE_UTF16_UNITS):
            for is_down in (True, False):
                ev = self._quartz.CGEventCreateKeyboardEvent(None, 0, is_down)
                self._quartz.CGEventKeyboardSetUnicodeString(ev, utf16_len, chunk)
                self._post_quartz(ev)

    def _parse_hotkey(self, keys_param: Any) -> Tuple[int, Optional[int], Optional[str]]:
        if isinstance(keys_param, str):
            raw_keys = [k.strip() for k in keys_param.split("+") if k.strip()]
        elif isinstance(keys_param, (list, tuple)):
            raw_keys = [str(k).strip() for k in keys_param if str(k).strip()]
        else:
            raw_keys = []

        flags = 0
        primary_key: Optional[str] = None
        for raw in raw_keys:
            low = raw.lower()
            if low in MACOS_MODIFIER_FLAGS:
                flags |= MACOS_MODIFIER_FLAGS[low]
            else:
                primary_key = low

        if primary_key is None and raw_keys:
            primary_key = raw_keys[-1].lower()
        keycode = MACOS_KEYCODES.get(primary_key) if primary_key is not None else None
        return flags, keycode, primary_key

    def after_click_before_keys(self, step: ActionStep) -> None:
        """Hook between the click and the keystrokes of ``click_and_type`` / ``select``.

        The base controller does nothing; the console checks here that the click really moved
        keyboard focus to the target (and not onto its own input box). Raising aborts the keys."""
        return None

    def _check_input(self, step: ActionStep) -> None:
        if self.input_guard is not None:
            reason = self.input_guard(step)
            if reason:
                raise RuntimeError(f"blocked: {reason}")

    def reset_native_actions(self) -> None:
        if self.native_actions is not None:
            self.native_actions.reset()

    def note_write_intent(self, step: ActionStep) -> None:
        # A later guard/confirmation can veto the edit before execute() runs.
        if (not self.dry_run and self.native_actions is not None
                and step.action_type in ("type", "click_and_type", "select")):
            self.native_actions.write_failed = True

    def _can_dispatch_native(self) -> bool:
        monitor = self.safety_monitor
        return not self.dry_run and not (monitor and (monitor.is_stopped or monitor.user_override_detected))

    def _execute_native(self, step: ActionStep, pt: Optional[Tuple[float, float]],
                        end_pt: Optional[Tuple[float, float]]) -> None:
        def check_active() -> None:
            if self.dry_run:
                raise RuntimeError("blocked: dry_run")
            if not self._can_dispatch_native():
                raise RuntimeError("blocked: user_override")

        def dispatch(action: ActionStep) -> None:
            check_active()
            self._execute_quartz(action, pt, end_pt)

        def after_focus() -> None:
            self.after_click_before_keys(step)
            check_active()
            self._check_input(step)

        def type_unicode(value: str) -> None:
            check_active()
            self._quartz_type_unicode(value)

        check_active()
        self.native_actions.execute(step, pt, dispatch=dispatch, after_focus=after_focus,
                                    type_unicode=type_unicode, can_dispatch=self._can_dispatch_native)

    def _execute_quartz(
        self,
        step: ActionStep,
        pt: Optional[Tuple[float, float]],
        end_pt: Optional[Tuple[float, float]],
    ) -> None:
        assert self._quartz is not None
        atype = step.action_type

        ev_move = self._qconst("kCGEventMouseMoved", _K_CG_EVENT_MOUSE_MOVED)
        ev_ldown = self._qconst("kCGEventLeftMouseDown", _K_CG_EVENT_LEFT_MOUSE_DOWN)
        ev_lup = self._qconst("kCGEventLeftMouseUp", _K_CG_EVENT_LEFT_MOUSE_UP)
        ev_rdown = self._qconst("kCGEventRightMouseDown", _K_CG_EVENT_RIGHT_MOUSE_DOWN)
        ev_rup = self._qconst("kCGEventRightMouseUp", _K_CG_EVENT_RIGHT_MOUSE_UP)
        ev_mdown = self._qconst("kCGEventOtherMouseDown", _K_CG_EVENT_OTHER_MOUSE_DOWN)
        ev_mup = self._qconst("kCGEventOtherMouseUp", _K_CG_EVENT_OTHER_MOUSE_UP)
        ev_ldrag = self._qconst("kCGEventLeftMouseDragged", _K_CG_EVENT_LEFT_MOUSE_DRAGGED)

        btn_left = self._qconst("kCGMouseButtonLeft", _K_CG_MOUSE_BUTTON_LEFT)
        btn_right = self._qconst("kCGMouseButtonRight", _K_CG_MOUSE_BUTTON_RIGHT)
        btn_center = self._qconst("kCGMouseButtonCenter", _K_CG_MOUSE_BUTTON_CENTER)

        if atype == ActionType.MOVE.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_left)
        elif atype == ActionType.CLICK.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_left)
            self._quartz_mouse_event(ev_ldown, pt[0], pt[1], btn_left, click_state=1)
            self._quartz_mouse_event(ev_lup, pt[0], pt[1], btn_left, click_state=1)
        elif atype == ActionType.DOUBLE_CLICK.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_left)
            self._quartz_mouse_event(ev_ldown, pt[0], pt[1], btn_left, click_state=1)
            self._quartz_mouse_event(ev_lup, pt[0], pt[1], btn_left, click_state=1)
            self._quartz_mouse_event(ev_ldown, pt[0], pt[1], btn_left, click_state=2)
            self._quartz_mouse_event(ev_lup, pt[0], pt[1], btn_left, click_state=2)
        elif atype == ActionType.RIGHT_CLICK.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_right)
            self._quartz_mouse_event(ev_rdown, pt[0], pt[1], btn_right, click_state=1)
            self._quartz_mouse_event(ev_rup, pt[0], pt[1], btn_right, click_state=1)
        elif atype == ActionType.MIDDLE_CLICK.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_center)
            self._quartz_mouse_event(ev_mdown, pt[0], pt[1], btn_center, click_state=1)
            self._quartz_mouse_event(ev_mup, pt[0], pt[1], btn_center, click_state=1)
        elif atype == ActionType.DRAG.value:
            assert pt is not None and end_pt is not None
            sx, sy = pt
            ex, ey = end_pt
            self._quartz_mouse_event(ev_move, sx, sy, btn_left)
            self._quartz_mouse_event(ev_ldown, sx, sy, btn_left, click_state=1)
            for i in range(1, self.drag_steps + 1):
                frac = i / float(self.drag_steps)
                ix = sx + (ex - sx) * frac
                iy = sy + (ey - sy) * frac
                self._quartz_mouse_event(ev_ldrag, ix, iy, btn_left)
            self._quartz_mouse_event(ev_lup, ex, ey, btn_left, click_state=1)
        elif atype == ActionType.SCROLL.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_left)
            dy = int(step.params.get("dy", step.params.get("amount", -300)))
            dx = int(step.params.get("dx", 0))
            unit = self._qconst("kCGScrollEventUnitPixel", _K_CG_SCROLL_EVENT_UNIT_PIXEL)
            ev = self._quartz.CGEventCreateScrollWheelEvent(None, unit, 2, dy, dx)
            self._post_quartz(ev)
        elif atype == ActionType.TYPE.value:
            self._quartz_type_unicode(str(step.params.get("text", "")))
        elif atype == ActionType.KEY.value:
            raw_key = str(step.params.get("key", ""))
            combo = key_combo(step)
            if combo is not None:
                flags, code, primary = self._parse_hotkey(combo)
                if code is None:
                    raise ValueError(f"Unsupported macOS hotkey key: {primary!r}")
                self._quartz_key_event(code, flags=flags)
            else:
                code = MACOS_KEYCODES.get(raw_key.strip().lower())
                if code is not None:
                    self._quartz_key_event(code)
                elif len(raw_key) == 1:
                    self._quartz_type_unicode(raw_key)
                elif raw_key:
                    # Never type an unknown key *name* into whatever field has focus.
                    raise ValueError(f"Unsupported macOS key: {raw_key!r}")
        elif atype == ActionType.HOTKEY.value:
            flags, code, primary = self._parse_hotkey(step.params.get("keys", []))
            if code is None:
                raise ValueError(f"Unsupported macOS hotkey key: {primary!r}")
            self._quartz_key_event(code, flags=flags)
        elif atype == ActionType.CLICK_AND_TYPE.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_left)
            self._quartz_mouse_event(ev_ldown, pt[0], pt[1], btn_left, click_state=1)
            self._quartz_mouse_event(ev_lup, pt[0], pt[1], btn_left, click_state=1)
            self.after_click_before_keys(step)
            self._check_input(step)
            # macOS select-all is Cmd+A, then Backspace, then Unicode text
            self._quartz_key_event(MACOS_KEYCODES["a"], flags=_FLAG_COMMAND)
            self._quartz_key_event(MACOS_KEYCODES["backspace"])
            text = str(step.params.get("text", ""))
            if text:
                self._quartz_type_unicode(text)
        elif atype == ActionType.SELECT.value:
            assert pt is not None
            self._quartz_mouse_event(ev_move, pt[0], pt[1], btn_left)
            self._quartz_mouse_event(ev_ldown, pt[0], pt[1], btn_left, click_state=1)
            self._quartz_mouse_event(ev_lup, pt[0], pt[1], btn_left, click_state=1)
            self.after_click_before_keys(step)
            self._check_input(step)
            val = str(step.params.get("value", step.params.get("text", "")))
            if val:
                self._quartz_type_unicode(val)
                self._quartz_key_event(MACOS_KEYCODES["return"])
        elif atype in (ActionType.TERMINATE.value, ActionType.REFUSE.value, ActionType.ZOOM.value):
            return
        else:
            raise ValueError(f"Unsupported ActionType for Quartz controller: {atype!r}")

    def _get_pyautogui(self) -> Any:
        if self._pyautogui is None:
            try:
                import pyautogui as _pg  # type: ignore[import-not-found]

                self._pyautogui = _pg
            except ImportError as exc:
                raise RuntimeError(
                    "Non-macOS input dispatch requires 'pyautogui' (pip install pyautogui)."
                ) from exc
        return self._pyautogui

    def _execute_pyautogui(
        self,
        step: ActionStep,
        pt: Optional[Tuple[float, float]],
        end_pt: Optional[Tuple[float, float]],
    ) -> None:
        pg = self._get_pyautogui()
        atype = step.action_type

        def _rec(p: Tuple[float, float]) -> Tuple[int, int]:
            if self.safety_monitor is not None:
                self.safety_monitor.record_synthetic_cursor(p[0], p[1])
            return (int(round(p[0])), int(round(p[1])))

        if atype == ActionType.CLICK.value:
            assert pt is not None
            pg.click(*_rec(pt))
        elif atype == ActionType.DOUBLE_CLICK.value:
            assert pt is not None
            pg.doubleClick(*_rec(pt))
        elif atype == ActionType.RIGHT_CLICK.value:
            assert pt is not None
            pg.rightClick(*_rec(pt))
        elif atype == ActionType.MIDDLE_CLICK.value:
            assert pt is not None
            pg.middleClick(*_rec(pt))
        elif atype == ActionType.MOVE.value:
            assert pt is not None
            pg.moveTo(*_rec(pt))
        elif atype == ActionType.DRAG.value:
            assert pt is not None and end_pt is not None
            sx, sy = _rec(pt)
            ex, ey = _rec(end_pt)
            pg.moveTo(sx, sy)
            pg.dragTo(ex, ey, duration=0.2)
        elif atype == ActionType.SCROLL.value:
            assert pt is not None
            pg.moveTo(*_rec(pt))
            pg.scroll(int(step.params.get("dy", step.params.get("amount", -300))))
        elif atype == ActionType.TYPE.value:
            pg.write(str(step.params.get("text", "")), interval=0.01)
        elif atype == ActionType.KEY.value:
            combo = key_combo(step)
            if combo is not None:
                pg.hotkey(*[k.lower() for k in combo])
            else:
                pg.press(str(step.params.get("key", "enter")).lower())
        elif atype == ActionType.HOTKEY.value:
            keys = step.params.get("keys", [])
            if isinstance(keys, str):
                keys = keys.split("+")
            if keys:
                pg.hotkey(*[str(k).strip().lower() for k in keys])
        elif atype == ActionType.CLICK_AND_TYPE.value:
            assert pt is not None
            pg.click(*_rec(pt))
            self.after_click_before_keys(step)
            self._check_input(step)
            select_all_mod = "command" if self._platform == "darwin" else "ctrl"
            pg.hotkey(select_all_mod, "a")
            pg.press("backspace")
            text = str(step.params.get("text", ""))
            if text:
                pg.write(text, interval=0.01)
        elif atype == ActionType.SELECT.value:
            assert pt is not None
            pg.click(*_rec(pt))
            self.after_click_before_keys(step)
            self._check_input(step)
            val = str(step.params.get("value", step.params.get("text", "")))
            if val:
                pg.write(val, interval=0.01)
                pg.press("enter")
        elif atype in (ActionType.TERMINATE.value, ActionType.REFUSE.value, ActionType.ZOOM.value):
            return
        else:
            raise ValueError(f"Unsupported ActionType for pyautogui controller: {atype!r}")

    def execute(self, step: ActionStep) -> ActionExecutionResult:
        """Execute ``step`` (or log its exact logical coordinates when ``dry_run=True``)."""
        self.note_write_intent(step)
        pt: Optional[Tuple[float, float]] = None
        end_pt: Optional[Tuple[float, float]] = None

        if step.has_point:
            assert step.x is not None and step.y is not None
            pt = self.display.norm_to_logical_point(step.x, step.y)
        if step.end_x is not None and step.end_y is not None:
            end_pt = self.display.norm_to_logical_point(step.end_x, step.end_y)

        desc_parts = [step.action_type]
        if pt is not None:
            desc_parts.append(f"@({pt[0]:.1f},{pt[1]:.1f} pt)")
        if end_pt is not None:
            desc_parts.append(f"->({end_pt[0]:.1f},{end_pt[1]:.1f} pt)")
        if step.params:
            desc_parts.append(str(step.params))
        desc = " ".join(desc_parts)

        if self.dry_run:
            if self._log_fn is not None:
                self._log_fn(f"[DRY-RUN] {desc}")
            return ActionExecutionResult(
                dispatched=False,
                dry_run=True,
                action_type=step.action_type,
                logical_point=pt,
                logical_end_point=end_pt,
                description=desc,
            )

        native = None
        try:
            self._check_input(step)
            if self.uses_quartz and self._auto_native and self.native_actions is None:
                from skydive.mac.native_actions import NativeActions

                self.native_actions = NativeActions()
            if self.uses_quartz and self.native_actions is not None:
                native = self.native_actions
                self._execute_native(step, pt, end_pt)
            elif self.uses_quartz:
                self._execute_quartz(step, pt, end_pt)
            else:
                self._execute_pyautogui(step, pt, end_pt)
        except Exception as exc:
            return ActionExecutionResult(
                dispatched=False,
                dry_run=False,
                action_type=step.action_type,
                logical_point=pt,
                logical_end_point=end_pt,
                description=desc,
                error=str(exc) or "execution_failed",
                native=dict(native.evidence) if native is not None else {},
            )

        return ActionExecutionResult(
            dispatched=True,
            dry_run=False,
            action_type=step.action_type,
            logical_point=pt,
            logical_end_point=end_pt,
            description=desc,
            native=dict(native.evidence) if native is not None else {},
        )


__all__ = [
    "ActionExecutionResult",
    "HumanSafetyMonitor",
    "MACOS_KEYCODES",
    "MACOS_MODIFIER_FLAGS",
    "MAX_QUARTZ_UNICODE_UTF16_UNITS",
    "MacInputController",
    "chunk_utf16_text",
    "is_high_risk_action",
    "key_combo",
]
