"""Global hotkeys for the console (focus the input bar, pause / resume, push-to-talk voice input).

``parse_hotkey("alt+space")`` -> ``(keycode, modifier mask)`` is pure. :class:`GlobalHotkeys`
installs a Quartz event tap on the main run loop that *consumes* matching key-downs (so
``⌥Space`` does not also type a non-breaking space into the front app); if the tap cannot be
created it falls back to an ``NSEvent`` global monitor, which only observes (the key then also
reaches the front app). Esc Esc (stop) is handled elsewhere and is unchanged.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from skydive.mac.input_control import MACOS_KEYCODES

# CGEventFlags
FLAG_SHIFT = 0x00020000
FLAG_CTRL = 0x00040000
FLAG_ALT = 0x00080000
FLAG_CMD = 0x00100000
MOD_MASK = FLAG_SHIFT | FLAG_CTRL | FLAG_ALT | FLAG_CMD

_MODS = {
    "shift": FLAG_SHIFT, "⇧": FLAG_SHIFT,
    "ctrl": FLAG_CTRL, "control": FLAG_CTRL, "⌃": FLAG_CTRL,
    "alt": FLAG_ALT, "option": FLAG_ALT, "opt": FLAG_ALT, "⌥": FLAG_ALT,
    "cmd": FLAG_CMD, "command": FLAG_CMD, "⌘": FLAG_CMD,
}


def parse_hotkey(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    """``"alt+space"`` -> ``(0x31, FLAG_ALT)``; empty / invalid -> None. Needs at least one modifier."""
    if not spec or not str(spec).strip():
        return None
    parts = [p.strip().lower() for p in str(spec).replace(" ", "").split("+") if p.strip()]
    mods = 0
    key: Optional[int] = None
    for p in parts:
        if p in _MODS:
            mods |= _MODS[p]
        elif p in MACOS_KEYCODES and key is None:
            key = MACOS_KEYCODES[p]
        else:
            return None
    if key is None or mods == 0:
        return None
    return key, mods


def format_hotkey(spec: Optional[str]) -> str:
    """``"alt+space"`` -> ``"⌥Space"`` (display only)."""
    hk = parse_hotkey(spec)
    if hk is None:
        return ""
    code, mods = hk
    name = next((k for k, v in MACOS_KEYCODES.items() if v == code and len(k) > 0), "?")
    sym = "".join(s for f, s in ((FLAG_CTRL, "⌃"), (FLAG_ALT, "⌥"), (FLAG_SHIFT, "⇧"), (FLAG_CMD, "⌘")) if mods & f)
    return sym + (name.capitalize() if len(name) > 1 else name.upper())


def matches(hk: Optional[Tuple[int, int]], keycode: int, flags: int) -> bool:
    return hk is not None and int(keycode) == hk[0] and (int(flags) & MOD_MASK) == hk[1]


Hold = Tuple[Callable[[], None], Callable[[], None]]  # (on_press, on_release)


class GlobalHotkeys:
    """Main thread. ``set(bindings, holds)``: ``bindings`` = ``{spec: callback}`` fire on key-down;
    ``holds`` = ``{spec: (on_press, on_release)}`` are push-to-talk keys: ``on_press`` on the first
    key-down (auto-repeat ignored), ``on_release`` on that key's key-up (matched by key code alone,
    so letting go of the modifiers first still releases). Callbacks run on the main thread."""

    def __init__(self, log_fn: Callable[[str], None] = print) -> None:
        self._log = log_fn
        self._bindings: List[Tuple[Tuple[int, int], Callable[[], None]]] = []
        self._holds: List[Tuple[Tuple[int, int], Hold]] = []
        self._held: Optional[Tuple[int, Callable[[], None]]] = None  # (keycode, on_release) while a hold key is down
        self._tap: Any = None
        self._source: Any = None
        self._monitor: Any = None
        self.mode = "off"  # tap | monitor | off

    def set(self, bindings: Dict[str, Callable[[], None]], holds: Optional[Dict[str, Hold]] = None) -> List[str]:
        """Replace the bindings; returns the specs that could not be parsed."""
        bad: List[str] = []
        out: List[Tuple[Tuple[int, int], Callable[[], None]]] = []
        for spec, cb in bindings.items():
            if not spec:
                continue
            hk = parse_hotkey(spec)
            if hk is None:
                bad.append(spec)
            else:
                out.append((hk, cb))
        hout: List[Tuple[Tuple[int, int], Hold]] = []
        for spec, pair in (holds or {}).items():
            if not spec:
                continue
            hk = parse_hotkey(spec)
            if hk is None:
                bad.append(spec)
            else:
                hout.append((hk, pair))
        self._bindings = out
        self._holds = hout
        if self._held is not None and not any(hk[0] == self._held[0] for hk, _ in hout):
            self.release_held()  # the held key was unbound: do not leave it "down"
        if (out or hout) and self.mode == "off":
            self._install()
        return bad

    def route(self, kind: str, keycode: int, flags: int, autorepeat: bool = False) -> Tuple[bool, Optional[Callable[[], None]]]:
        """Pure routing of one key event: ``(consume, callback to run on the main thread)``.
        ``kind`` is ``"down"`` or ``"up"``. Updates the held-key state."""
        code = int(keycode)
        if kind == "up":
            if self._held is not None and self._held[0] == code:
                _code, on_release = self._held
                self._held = None
                return True, on_release
            return False, None
        if self._held is not None and self._held[0] == code:
            return True, None  # auto-repeat (or a repeated press) of the held key
        for hk, (on_press, on_release) in self._holds:
            if matches(hk, code, flags):
                if autorepeat:
                    return True, None
                self._held = (code, on_release)
                return True, on_press
        for hk, cb in self._bindings:
            if matches(hk, code, flags):
                return True, None if autorepeat else cb  # a toggle must not flip back while the key is held
        return False, None

    def release_held(self) -> None:
        """Fire the pending release (e.g. the tap was disabled and the key-up may be lost)."""
        held, self._held = self._held, None
        if held is not None:
            self._run(held[1])

    def _run(self, cb: Callable[[], None]) -> None:
        try:
            cb()
        except Exception as exc:  # pragma: no cover
            self._log(f"[console] hotkey handler failed: {exc!r}")

    def _dispatch(self, keycode: int, flags: int) -> bool:
        consume, cb = self.route("down", keycode, flags)
        if cb is not None:
            self._run(cb)
        return consume

    def _install(self) -> None:
        try:
            import Quartz  # type: ignore[import-not-found]

            def cb(_proxy: Any, etype: int, event: Any, _refcon: Any) -> Any:
                if etype in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
                    if self._tap is not None:
                        Quartz.CGEventTapEnable(self._tap, True)
                    if self._held is not None:  # its key-up may have been lost while disabled
                        from PyObjCTools import AppHelper  # type: ignore[import-not-found]

                        AppHelper.callAfter(self.release_held)
                    return event
                if etype not in (Quartz.kCGEventKeyDown, Quartz.kCGEventKeyUp):
                    return event
                code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                flags = Quartz.CGEventGetFlags(event)
                rep = bool(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventAutorepeat))
                consume, fn = self.route("down" if etype == Quartz.kCGEventKeyDown else "up", code, flags, rep)
                if fn is not None:
                    from PyObjCTools import AppHelper  # type: ignore[import-not-found]

                    AppHelper.callAfter(self._run, fn)
                return None if consume else event

            mask = Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown) | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
            tap = Quartz.CGEventTapCreate(Quartz.kCGSessionEventTap, Quartz.kCGHeadInsertEventTap, Quartz.kCGEventTapOptionDefault,
                                          mask, cb, None)
            if tap is None:
                raise RuntimeError("CGEventTapCreate returned NULL (Accessibility / Input Monitoring?)")
            src = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            Quartz.CFRunLoopAddSource(Quartz.CFRunLoopGetMain(), src, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap, True)
            self._tap, self._source, self._cb = tap, src, cb
            self.mode = "tap"
            return
        except Exception as exc:
            self._log(f"[console] global hotkeys: event tap unavailable ({exc}); using an observing monitor")
        try:
            import AppKit  # type: ignore[import-not-found]

            def mon(ev: Any) -> None:
                flags = int(ev.modifierFlags())
                # NSEvent modifier flags share the CGEventFlags bit layout for these four.
                kind = "down" if int(ev.type()) == int(AppKit.NSEventTypeKeyDown) else "up"
                _consume, fn = self.route(kind, int(ev.keyCode()), flags, bool(kind == "down" and ev.isARepeat()))
                if fn is not None:
                    self._run(fn)

            self._monitor = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                AppKit.NSEventMaskKeyDown | AppKit.NSEventMaskKeyUp, mon)
            self.mode = "monitor"
        except Exception as exc:  # pragma: no cover
            self._log(f"[console] global hotkeys unavailable: {exc!r}")

    def close(self) -> None:
        self.release_held()
        try:
            if self._tap is not None:
                import Quartz  # type: ignore[import-not-found]

                Quartz.CGEventTapEnable(self._tap, False)
                Quartz.CFRunLoopRemoveSource(Quartz.CFRunLoopGetMain(), self._source, Quartz.kCFRunLoopCommonModes)
            if self._monitor is not None:
                import AppKit  # type: ignore[import-not-found]

                AppKit.NSEvent.removeMonitor_(self._monitor)
        except Exception:
            pass
        self._tap = self._source = self._monitor = None
        self.mode = "off"


__all__ = ["GlobalHotkeys", "format_hotkey", "matches", "parse_hotkey"]
