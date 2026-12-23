"""Single-screen ("overlay") console UI, Skydive-style (see :mod:`skydive.mac.console`).

``skyduplex mac --console --ui overlay`` (the default with a single display). Everything lives
on the agent's own display and never reaches the model:

* **Actions on the page** -- the click-through marker overlay of :mod:`skydive.mac.visualizer`
  (ripples at clicks, drag arrows, scroll arrows, typed text next to the pointer).
* **Input bar** -- a floating glass capsule (bottom centre, draggable, position remembered):
  a status orb (thinking / acting / waiting / paused / you took over / error), the input box,
  a Dry-run | Execute chip (Execute needs a second click to confirm), pause, stop and a chevron
  that expands the recent timeline above the bar (the same :class:`~skydive.mac.console_ui.Timeline`
  cards as the split console).
* **Top right** -- a click-through status capsule (state, tick, decode time, kv, REC, mode) and
  toasts that fade out: the model's ``say`` text, held / blocked actions, compaction, task end,
  plus a sticky "why paused / how to resume" note while the agent is held.

Overlay-specific safety (on top of the split console's):

* The model cannot see the bar, so its clicks may land under it. :meth:`OverlayConsoleUI.dodge`
  makes the bar / panel transparent and click-through for the duration of a real pointer action
  whose points lie under them (wired into :class:`~skydive.mac.console.GatedController`); if that
  fails the action is blocked, never sent into our own UI.
* The cursor resting on the bar / panel is not a mouse takeover
  (:attr:`~skydive.mac.console.ConsoleSafetyMonitor.exempt_rects`); moving it on the page is.
* The bar is a non-activating panel: clicking it does not activate this process, but the panel
  can still hold keyboard focus. "Console has focus" therefore means *app active or one of our
  panels is key* (:class:`OverlayFocus`); after Send / Esc the panel gives up key status and the
  app the agent works in is re-activated if needed.

Pure helpers (toasts, orb state, bar placement, focus logic) have no AppKit dependency.
``python -m skydive.mac.console_overlay --demo`` shows the UI with scripted ticks (no model,
no input dispatch).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from skydive.mac.console_stats import fmt_elapsed, fmt_ms, fmt_tokens, guard_chip, latency_parts, vision_label
from skydive.mac.console_ui import Card, ConsoleUI, FocusKeeper, _classes, ink_theme, set_ink_theme

if TYPE_CHECKING:  # pragma: no cover
    from skydive.mac.console import ConsoleCore
    from skydive.mac.permissions import DisplayInfo

Rect = Tuple[float, float, float, float]

# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

# orb state -> (inner rgb, outer rgb, breathing period s (0 = steady), label)
ORB: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], float, str]] = {
    "thinking": ((0.16, 0.50, 1.00), (0.42, 0.86, 1.00), 1.5, "Thinking"),
    "acting": ((0.12, 0.74, 0.42), (0.55, 0.96, 0.66), 0.0, "Acting"),
    "waiting": ((0.30, 0.50, 0.86), (0.56, 0.76, 0.98), 3.2, "Watching"),
    "paused": ((1.00, 0.62, 0.12), (1.00, 0.84, 0.44), 0.0, "Paused"),
    "held": ((1.00, 0.62, 0.12), (1.00, 0.84, 0.44), 2.2, "Held"),
    "takeover": ((1.00, 0.56, 0.10), (1.00, 0.82, 0.40), 0.8, "You have the mouse"),
    "stopping": ((0.96, 0.32, 0.30), (1.00, 0.62, 0.52), 0.7, "Stopping"),
    "error": ((0.94, 0.26, 0.26), (1.00, 0.56, 0.50), 0.0, "Error"),
    "loading": ((0.16, 0.50, 1.00), (0.42, 0.86, 1.00), 0.0, "Loading"),
    "idle": ((0.50, 0.56, 0.68), (0.76, 0.82, 0.92), 4.0, "Ready"),
}

ACT_FLASH_S = 0.9


def orb_state(core_state: str, label: str, key: str, *, acted_ago_s: Optional[float] = None) -> str:
    """Orb state from the console state and the :func:`~skydive.mac.console_ui.status_model` pill."""
    if core_state == "error":
        return "error"
    if core_state in ("starting", "selftest", "loading"):
        return "loading"
    if core_state == "stopping":
        return "stopping"
    if core_state != "running":
        return "idle"
    if label.startswith("Done"):
        return "idle"
    if label.startswith("Paused"):
        return "paused"
    if label == "Held · mouse":
        return "takeover"
    if key == "held":
        return "held"
    if acted_ago_s is not None and acted_ago_s < ACT_FLASH_S:
        return "acting"
    if key == "wait":
        return "waiting"
    return "thinking"


def orb_pulse(state: str, t: float) -> float:
    """0..1 breathing phase for ``state`` at time ``t`` (1 = fully bright)."""
    period = ORB.get(state, ORB["idle"])[2]
    if period <= 0.0:
        return 1.0
    return 0.5 + 0.5 * math.sin(2.0 * math.pi * t / period)


@dataclass
class Toast:
    text: str
    key: str  # palette key: say | ok | held | bad | muted | wait | accent
    icon: str
    created: float
    ttl: float
    ident: Optional[str] = None  # sticky toasts (ttl <= 0) are replaced / cleared by ident

    def alpha(self, now: float, fade_in: float = 0.18, fade_out: float = 0.6) -> float:
        age = now - self.created
        a = min(1.0, max(0.0, age / fade_in)) if fade_in > 0 else 1.0
        if self.ttl > 0:
            left = self.ttl - age
            if left <= 0:
                return 0.0
            a = min(a, left / fade_out) if left < fade_out else a
        return max(0.0, min(1.0, a))


class ToastStack:
    """Transient notes (top right). Sticky ones (``ttl <= 0``) stay until cleared, on top."""

    def __init__(self, max_visible: int = 3, clock: Callable[[], float] = time.monotonic) -> None:
        self.items: List[Toast] = []
        self.max_visible = max_visible
        self.clock = clock

    def push(self, text: str, key: str = "muted", icon: str = "info.circle", ttl: float = 4.0) -> Toast:
        t = Toast(" ".join(str(text).split()), key, icon, self.clock(), float(ttl))
        self.items.append(t)
        self._prune(self.clock())
        return t

    def set_sticky(self, ident: str, text: str, key: str, icon: str) -> None:
        text = " ".join(str(text).split())
        for t in self.items:
            if t.ident == ident:
                t.text, t.key, t.icon = text, key, icon
                return
        self.items.append(Toast(text, key, icon, self.clock(), 0.0, ident))

    def clear_sticky(self, ident: str) -> None:
        self.items = [t for t in self.items if t.ident != ident]

    def clear(self) -> None:
        """Drop the transient toasts (sticky hold notes follow the live state and stay)."""
        self.items = [t for t in self.items if t.ttl <= 0]

    def _prune(self, now: float) -> None:
        self.items = [t for t in self.items if t.ttl <= 0 or now - t.created < t.ttl]
        transient = [t for t in self.items if t.ttl > 0]
        if len(transient) > self.max_visible:
            drop = set(id(t) for t in transient[: len(transient) - self.max_visible])
            self.items = [t for t in self.items if id(t) not in drop]

    def live(self, now: Optional[float] = None) -> List[Tuple[Toast, float]]:
        """``(toast, alpha)``, top to bottom: sticky first, then newest transient first."""
        now = self.clock() if now is None else now
        self._prune(now)
        sticky = [t for t in self.items if t.ttl <= 0]
        transient = [t for t in self.items if t.ttl > 0][::-1]
        return [(t, t.alpha(now)) for t in sticky + transient]

    def animating(self, now: Optional[float] = None) -> bool:
        now = self.clock() if now is None else now
        return any(t.ttl > 0 or now - t.created < 0.2 for t in self.items)


def toast_for_card(card: Card) -> Optional[Tuple[str, str, str, float]]:
    """``(text, key, icon, ttl)`` for a new timeline card worth surfacing on the page, else None."""
    k = card.kind
    if k == "say" and card.text:
        return card.text, "accent", "text.bubble.fill", min(30.0, 5.0 + len(card.text) / 10.0)
    if k == "action" and card.badge == "Refused":
        return f"{card.badge} — {card.text}", "bad", "hand.raised.fill", 10.0
    if k == "action" and card.badge_key in ("held", "bad"):
        return f"{card.badge} — {card.text}", card.badge_key, "hand.raised.fill" if card.badge_key == "held" else "xmark.octagon.fill", 4.0
    if k == "note":
        warn = card.level == "warn"
        return card.text, "held" if warn else "muted", "exclamationmark.triangle.fill" if warn else "info.circle.fill", 6.0 if warn else 3.5
    if k == "end":
        if " refused" in card.text:
            return card.text.replace(" · open replay ›", ""), "bad", "hand.raised.fill", 8.0
        return card.text.replace(" · open replay ›", ""), "ok", "checkmark.circle.fill", 8.0
    if k == "system" and card.text:
        if card.text.startswith("Context compacted"):
            return card.text, "muted", "arrow.triangle.2.circlepath", 3.5
        return card.text, "muted", "sparkles", 3.0
    return None


def bar_frame(vf: Rect, size: Tuple[float, float], prefs: Optional[Dict[str, Any]] = None, *, margin: float = 12.0, bottom: float = 26.0) -> Rect:
    """Cocoa frame ``(x, y, w, h)`` of the bar inside the visible frame ``vf`` (Cocoa, bottom-left).

    ``prefs`` holds the remembered position as fractions of the visible frame (``fx`` = centre x,
    ``fy`` = bottom y); default: bottom centre. Always clamped fully inside ``vf``."""
    vx, vy, vw, vh = vf
    w = min(size[0], vw - 2 * margin)
    h = size[1]
    cx = vx + vw / 2.0
    y = vy + bottom
    if prefs:
        try:
            cx = vx + float(prefs["fx"]) * vw
            y = vy + float(prefs["fy"]) * vh
        except (KeyError, TypeError, ValueError):
            pass
    x = min(max(vx + margin, cx - w / 2.0), vx + vw - margin - w)
    y = min(max(vy + margin, y), vy + vh - margin - h)
    return (x, y, w, h)


def bar_prefs(frame: Rect, vf: Rect) -> Dict[str, float]:
    vx, vy, vw, vh = vf
    return {"fx": round((frame[0] + frame[2] / 2.0 - vx) / max(1.0, vw), 4), "fy": round((frame[1] - vy) / max(1.0, vh), 4)}


def _rect_dist(p: Tuple[float, float], r: Rect) -> float:
    """Distance from point ``p`` to rect ``r`` (0 inside)."""
    x, y, w, h = r
    dx = max(x - p[0], 0.0, p[0] - (x + w))
    dy = max(y - p[1], 0.0, p[1] - (y + h))
    return math.hypot(dx, dy)


def avoid_frame(vf: Rect, size: Tuple[float, float], home: Rect, points: Sequence[Tuple[float, float]], *,
                clear: float = 64.0, margin: float = 12.0, bottom: float = 26.0,
                extra: Optional[Callable[[Rect], Optional[Rect]]] = None) -> Rect:
    """Where the bar should sit so it does not cover the agent's recent action ``points``
    (Cocoa coordinates, like ``vf`` / ``home``).

    Candidates, in order: ``home`` (the user's spot), bottom centre, top centre, then the four
    corners. The first one whose rect (plus ``extra(rect)``, e.g. the expanded panel) keeps
    ``clear`` points away from every point wins; if none does, the one farthest from the points."""
    vx, vy, vw, vh = vf
    w = min(size[0], vw - 2 * margin)
    h = size[1]
    left, right, cx = vx + margin, vx + vw - margin - w, vx + (vw - w) / 2.0
    low, high = vy + bottom, vy + vh - margin - h
    cands: List[Rect] = [home, (cx, low, w, h), (cx, high, w, h), (left, low, w, h), (right, low, w, h),
                         (left, high, w, h), (right, high, w, h)]
    if not points:
        return home
    best, best_d = home, -1.0
    for cand in cands:
        rects = [cand] + ([e] if extra is not None and (e := extra(cand)) is not None else [])
        d = min(_rect_dist(p, r) for p in points for r in rects)
        if d >= clear:
            return cand
        if d > best_d:
            best, best_d = cand, d
    return best


def panel_frame(bar: Rect, vf: Rect, height: float, *, gap: float = 10.0, margin: float = 12.0) -> Rect:
    """Expanded panel above the bar (below it if there is no room above), same width."""
    x, y, w, h = bar
    vx, vy, vw, vh = vf
    room_above = (vy + vh - margin) - (y + h + gap)
    room_below = (y - gap) - (vy + margin)
    if room_above >= min(height, 220.0) or room_above >= room_below:
        ph = max(120.0, min(height, room_above))
        return (x, y + h + gap, w, ph)
    ph = max(120.0, min(height, room_below))
    return (x, y - gap - ph, w, ph)


def cocoa_to_quartz(frame: Rect, main_h: float) -> Rect:
    x, y, w, h = frame
    return (x, main_h - (y + h), w, h)


def prefs_path() -> Path:
    env = os.environ.get("SKYDUPLEX_OVERLAY_PREFS")
    if env:
        return Path(env).expanduser()
    return Path("~/.config/skyduplex/console-overlay.json").expanduser()


def load_prefs(path: Optional[Path] = None) -> Dict[str, Any]:
    try:
        data = json.loads((path or prefs_path()).read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_prefs(prefs: Dict[str, Any], path: Optional[Path] = None) -> None:
    p = path or prefs_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(prefs, indent=1))
        tmp.replace(p)
    except Exception:
        pass


class OverlayFocus:
    """Keyboard-focus logic for a non-activating panel (pure; AppKit calls are injected).

    The console "has keyboard focus" when this app is active *or* one of its panels is key
    (a non-activating panel takes keys without activating the app). Handing focus back drops
    the panel's key status and, if this app had become active, re-activates the agent's app."""

    def __init__(
        self,
        *,
        app_active: Callable[[], bool],
        panel_key: Callable[[], bool],
        drop_panel_key: Callable[[], None],
        activate_target: Callable[[], bool],
    ) -> None:
        self.app_active = app_active
        self.panel_key = panel_key
        self.drop_panel_key = drop_panel_key
        self.activate_target = activate_target

    def console_has_focus(self) -> bool:
        return bool(self.app_active() or self.panel_key())

    def hand_back(self) -> bool:
        """True when the console no longer holds keyboard focus afterwards."""
        if self.panel_key():
            self.drop_panel_key()
        if self.app_active():
            self.activate_target()
        return not self.console_has_focus()


# ---------------------------------------------------------------------------
# AppKit
# ---------------------------------------------------------------------------

_OCLASSES: Optional[Dict[str, Any]] = None


def _overlay_classes() -> Dict[str, Any]:
    global _OCLASSES
    if _OCLASSES is not None:
        return _OCLASSES
    import AppKit  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    c = _classes()

    class SkyOverlayPanel(AppKit.NSPanel):  # type: ignore[misc]
        def canBecomeKeyWindow(self) -> bool:
            return bool(getattr(self, "takes_keys", True))

        def canBecomeMainWindow(self) -> bool:
            return False

        def constrainFrameRect_toScreen_(self, rect: Any, _screen: Any) -> Any:
            return rect

    class SkyBarView(AppKit.NSView):  # type: ignore[misc]
        """Flipped painter; clicks not handled by ``on_click`` drag the window."""

        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(SkyBarView, self).initWithFrame_(frame)
            if self is None:
                return None
            self.painter = None
            self.on_click = None
            return self

        def isFlipped(self) -> bool:
            return True

        def acceptsFirstMouse_(self, _e: Any) -> bool:
            return True

        def mouseDownCanMoveWindow(self) -> bool:
            return False

        def drawRect_(self, rect: Any) -> None:
            if self.painter is not None:
                try:
                    self.painter(self, rect)
                except Exception as exc:
                    print(f"[console] draw error: {exc!r}", flush=True)

        def mouseDown_(self, event: Any) -> None:
            p = self.convertPoint_fromView_(event.locationInWindow(), None)
            handled = False
            if self.on_click is not None:
                try:
                    handled = bool(self.on_click(float(p.x), float(p.y)))
                except Exception as exc:
                    print(f"[console] click error: {exc!r}", flush=True)
            if not handled and self.window() is not None:
                self.window().performWindowDragWithEvent_(event)

    class SkyOverlayTarget(c["Target"]):  # type: ignore[misc,valid-type]
        def toggleExpand_(self, _sender: Any) -> None:
            self.ui.toggle_expanded()

        def windowDidMove_(self, note: Any) -> None:
            self.ui.on_window_moved(note.object())

        def windowDidResize_(self, _note: Any) -> None:
            return None

    def rounded_mask(radius: float) -> Any:
        d = radius * 2.0 + 1.0

        def handler(rect: Any) -> bool:
            AppKit.NSColor.blackColor().set()
            AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, radius, radius).fill()
            return True

        img = AppKit.NSImage.imageWithSize_flipped_drawingHandler_((d, d), False, handler)
        img.setCapInsets_(AppKit.NSEdgeInsets(radius, radius, radius, radius))
        img.setResizingMode_(AppKit.NSImageResizingModeStretch)
        return img

    _OCLASSES = {"Panel": SkyOverlayPanel, "Bar": SkyBarView, "Target": SkyOverlayTarget, "rounded_mask": rounded_mask}
    return _OCLASSES


def _rgb(c: Tuple[float, float, float], a: float = 1.0) -> Any:
    import AppKit  # type: ignore[import-not-found]

    return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(c[0], c[1], c[2], a)


class OverlayConsoleUI(ConsoleUI):
    """Overlay console: input bar + expandable timeline panel + status/toast HUD on the target display.

    Reuses :class:`ConsoleUI` for input semantics (compose / send / Esc / pause / stop), the
    timeline model and its card painter, status computation and the agent observer hooks."""

    BAR = (620.0, 56.0)
    PANEL_H = 400.0
    HUD = (460.0, 330.0)
    STATS = (340.0, 600.0)  # top-left status panel (click-through, never captured)
    PAD = 14.0
    MARGIN = 12.0

    def __init__(self, core: "ConsoleCore", *, target_display: "DisplayInfo", overlay: Any = None,
                 theme: str = "auto", prefs_file: Optional[Path] = None) -> None:
        super().__init__(core, console_display=target_display, target_display=target_display, overlay=overlay)
        self.theme_pref = theme
        self.prefs_file = prefs_file
        self.prefs = load_prefs(prefs_file)
        self.expanded = bool(self.prefs.get("expanded", False))
        self.toasts = ToastStack()
        self.oc: Dict[str, Any] = {}
        self.panel: Any = None
        self.hud: Any = None
        self.stats_win: Any = None
        self.stats_view: Any = None
        self._stats_sig: Any = None
        self._stats_painted = 0.0
        self.show_stats = bool(self.prefs.get("stats", True))
        # Keeping out of the way while a task runs: the agent's recent action points (Cocoa), whether
        # the bar has stepped away from the user's spot, and the see-through state of the
        # click-through windows (cursor over them / the agent acting under them).
        self._recent_pts: List[Tuple[float, float]] = []
        self._avoiding = False
        self._main_h = 0.0
        self._peek_until: Dict[str, float] = {}
        self._faded: Dict[str, bool] = {}
        self._hud_content_h = 0.0
        self._stats_card_h = 0.0
        self._windows: List[Any] = []
        self._ui_rects_q: List[Rect] = []
        self._rect_windows: List[Any] = []
        self._dodge_gen = 0
        self._acted_at: Optional[float] = None
        self._orb = "loading"
        self._last_toast_card: Optional[Card] = None
        self._mode_armed_until = 0.0
        self._placeholder_key = ""
        self._calibrating = False
        self._theme_checked = 0.0
        self._hud_sig: Any = None
        self._bar_sig: Any = None
        self._moving = False
        self._focus_cache = False
        self.ofocus: Optional[OverlayFocus] = None

    # -- construction ----------------------------------------------------------------

    def _make_panel(self, frame: Rect, *, interactive: bool, radius: float) -> Tuple[Any, Any, Any]:
        """Borderless non-activating panel with a rounded glass content view; returns (panel, fx, root)."""
        AppKit = self.AppKit
        oc, c = self.oc, self.c
        style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
        win = oc["Panel"].alloc().initWithContentRect_styleMask_backing_defer_(((frame[0], frame[1]), (frame[2], frame[3])), style, AppKit.NSBackingStoreBuffered, False)
        win.takes_keys = interactive
        win.setReleasedWhenClosed_(False)
        win.setOpaque_(False)
        win.setBackgroundColor_(AppKit.NSColor.clearColor())
        win.setHasShadow_(interactive)
        win.setFloatingPanel_(True)
        win.setHidesOnDeactivate_(False)
        win.setBecomesKeyOnlyIfNeeded_(False)
        win.setWorksWhenModal_(True)
        win.setIgnoresMouseEvents_(not interactive)
        win.setLevel_(AppKit.NSStatusWindowLevel)
        win.setSharingType_(AppKit.NSWindowSharingNone)  # never in screen capture (layer 2: SCK filter)
        win.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        bounds = ((0.0, 0.0), (frame[2], frame[3]))
        if radius > 0:
            fx = AppKit.NSVisualEffectView.alloc().initWithFrame_(bounds)
            fx.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
            fx.setState_(AppKit.NSVisualEffectStateActive)
            fx.setMaskImage_(oc["rounded_mask"](radius))
            win.setContentView_(fx)
        else:
            fx = c["Flipped"].alloc().initWithFrame_(bounds)
            win.setContentView_(fx)
        root = oc["Bar"].alloc().initWithFrame_(fx.bounds())
        root.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        fx.addSubview_(root)
        stripes = c["Stripes"].alloc().initWithFrame_(fx.bounds())
        stripes.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        stripes.setHidden_(True)
        fx.addSubview_(stripes)
        win.stripes = stripes
        if interactive:
            win.setDelegate_(self.target)
        self._windows.append(win)
        return win, fx, root

    def _visible_frame(self) -> Rect:
        from skydive.mac.visualizer import _cocoa_frame, _screen_for_display

        scr = _screen_for_display(self.AppKit, self.target_display)
        if scr is not None:
            vf = scr.visibleFrame()
            return (float(vf.origin.x), float(vf.origin.y), float(vf.size.width), float(vf.size.height))
        (x, y), (w, h) = _cocoa_frame(self.AppKit, self.target_display)
        return (float(x), float(y), float(w), float(h))

    def build(self) -> None:
        AppKit = self.AppKit
        c = self.c
        self.oc = _overlay_classes()
        self.target = self.oc["Target"].alloc().init()
        self.target.ui = self
        vf = self._visible_frame()
        bf = bar_frame(vf, self.BAR, self.prefs.get("bar"), margin=self.MARGIN)

        # Bar
        self.window, self.bar_fx, self.bar = self._make_panel(bf, interactive=True, radius=self.BAR[1] / 2.0)
        self.bar.painter = self._paint_bar
        self.bar.on_click = self._on_bar_click
        inp = c["Input"].alloc().initWithFrame_(((0.0, 0.0), (10.0, 22.0)))
        inp.setBezeled_(False)
        inp.setBordered_(False)
        inp.setDrawsBackground_(False)
        inp.setFocusRingType_(AppKit.NSFocusRingTypeNone)
        inp.setFont_(c["sf"](14.5))
        inp.setTextColor_(c["white"](0.95))
        inp.cell().setWraps_(False)
        inp.cell().setScrollable_(True)
        inp.setTarget_(self.target)
        inp.setAction_("send:")
        inp.setDelegate_(self.target)
        inp.on_focus = self.on_input_focus
        self.bar.addSubview_(inp)
        self.input = inp
        self.send_btn = self._icon_button("arrow.up.circle.fill", "Send (Enter)", "send:", 22.0)
        self.pause_btn = self._icon_button("pause.fill", "Pause the agent (/pause)", "pauseResume:", 14.0)
        self.stop_btn = self._icon_button("stop.fill", "Stop the task (Esc Esc, /stop)", "stopTask:", 14.0)
        self.expand_btn = self._icon_button("chevron.up", "Show the timeline", "toggleExpand:", 13.0)
        self.clear_btn = self._icon_button("square.and.pencil", "Clear the history and start a new task", "newTask:", 14.0)
        for b in (self.send_btn, self.clear_btn, self.pause_btn, self.stop_btn, self.expand_btn):
            self.bar.addSubview_(b)

        # Expanded panel (timeline)
        pf = panel_frame(bf, vf, self.PANEL_H)
        self.panel, self.panel_fx, self.panel_root = self._make_panel(pf, interactive=True, radius=18.0)
        self.panel_root.painter = self._paint_panel
        self.panel_root.on_click = self._on_panel_click
        sv = AppKit.NSScrollView.alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        sv.setDrawsBackground_(False)
        sv.setHasVerticalScroller_(True)
        sv.setAutohidesScrollers_(True)
        sv.setScrollerStyle_(AppKit.NSScrollerStyleOverlay)
        sv.setBorderType_(AppKit.NSNoBorder)
        sv.contentView().setDrawsBackground_(False)
        doc = c["Painter"].alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        doc.painter = self._paint_timeline
        doc.on_click = self._on_timeline_click
        sv.setDocumentView_(doc)
        self.panel_root.addSubview_(sv)
        self.scroll, self.doc = sv, doc
        self.replay_btn = self._icon_button("play.rectangle", "Open the replay of the current / last task", "openReplay:", 13.0)
        self.new_btn = self._icon_button("square.and.pencil", "Clear the history and start a new task", "newTask:", 13.0)
        self.collapse_btn = self._icon_button("chevron.down", "Hide the timeline", "toggleExpand:", 12.0)
        for b in (self.replay_btn, self.new_btn, self.collapse_btn):
            self.panel_root.addSubview_(b)

        # HUD (status capsule + toasts): click-through, no glass, top right.
        self.hud, _fx, self.hud_view = self._make_panel(self._hud_frame(vf), interactive=False, radius=0.0)
        self.hud_view.painter = self._paint_hud
        # Status panel (KV cache / vision / latency / live thinking): click-through, top left.
        self.stats_win, _sfx, self.stats_view = self._make_panel(self._stats_frame(vf), interactive=False, radius=0.0)
        self.stats_view.painter = self._paint_stats

        self.ofocus = OverlayFocus(
            app_active=lambda: bool(AppKit.NSApplication.sharedApplication().isActive()),
            panel_key=lambda: any(w is not None and w.isKeyWindow() for w in (self.window, self.panel)),
            drop_panel_key=self._drop_panel_key,
            activate_target=lambda: bool(self.focus.hand_back()) if self.focus is not None else False,
        )
        self.focus = FocusKeeper(AppKit, self.target_display)
        self._apply_theme(force=True)
        self._build_menu()
        self.layout()
        self.window.orderFrontRegardless()
        if self.expanded:
            self.panel.orderFrontRegardless()
        self.hud.orderFrontRegardless()
        if self.show_stats:
            self.stats_win.orderFrontRegardless()
        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(1.0 / 30.0, True, self._on_timer)
        self.timeline.system("Type a goal and press Enter to start · Dry-run by default")
        self.refresh(force=True)

    def focus_input(self) -> None:
        """Main thread: put the caret in the bar (takes keyboard focus; used at launch)."""
        self.window.makeKeyAndOrderFront_(None)
        self.window.makeFirstResponder_(self.input)

    def _hud_frame(self, vf: Rect) -> Rect:
        vx, vy, vw, vh = vf
        # tall enough that a long reply toast is shown in full (the window is click-through)
        w, h = min(self.HUD[0], vw - 2 * self.MARGIN), max(self.HUD[1], min(vh * 0.72, vh - 140.0))
        return (vx + vw - w - self.MARGIN, vy + vh - h - 8.0, w, h)

    def _stats_frame(self, vf: Rect) -> Rect:
        vx, vy, vw, vh = vf
        w, h = min(self.STATS[0], vw * 0.4), min(self.STATS[1], vh - 140.0)
        return (vx + self.MARGIN, vy + vh - h - 8.0, w, h)

    def toggle_stats(self) -> None:
        self.show_stats = not self.show_stats
        self.prefs["stats"] = self.show_stats
        save_prefs(self.prefs, self.prefs_file)
        self._stats_sig = None
        if self.stats_win is not None:
            if self.show_stats:
                self.stats_view.setNeedsDisplay_(True)
                self.stats_win.orderFrontRegardless()
            else:
                self.stats_win.orderOut_(None)

    def _drop_panel_key(self) -> None:
        for w in (self.window, self.panel):
            if w is not None and w.isKeyWindow():
                w.makeFirstResponder_(None)
                visible = bool(w.isVisible())
                w.orderOut_(None)  # the window server gives key focus back to the active app
                if visible:
                    w.orderFrontRegardless()

    # -- theme ------------------------------------------------------------------------

    def _system_theme(self) -> str:
        AppKit = self.AppKit
        try:
            ap = AppKit.NSApplication.sharedApplication().effectiveAppearance()
            name = ap.bestMatchFromAppearancesWithNames_([AppKit.NSAppearanceNameAqua, AppKit.NSAppearanceNameDarkAqua])
            return "dark" if str(name) == str(AppKit.NSAppearanceNameDarkAqua) else "light"
        except Exception:
            return "dark"

    def _apply_theme(self, force: bool = False) -> None:
        want = self.theme_pref if self.theme_pref in ("dark", "light") else self._system_theme()
        if not force and want == ink_theme():
            return
        set_ink_theme(want)
        AppKit = self.AppKit
        name = AppKit.NSAppearanceNameDarkAqua if want == "dark" else AppKit.NSAppearanceNameAqua
        for w in self._windows:
            w.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name))
            fx = w.contentView()
            if fx is not None and fx.isKindOfClass_(AppKit.NSVisualEffectView):
                fx.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow if want == "dark" else AppKit.NSVisualEffectMaterialPopover)
        if getattr(self, "input", None) is not None:
            self.input.setTextColor_(self.c["white"](0.95))
        self._placeholder_key = ""
        self.__dict__.pop("_icon_state", None)
        self._layout_cache.clear()
        self._hud_sig = self._bar_sig = self._stats_sig = None
        for v in ("bar", "panel_root", "doc", "hud_view", "stats_view"):
            view = getattr(self, v, None)
            if view is not None:
                view.setNeedsDisplay_(True)

    def _glass_tint(self) -> Tuple[Any, Any]:
        """(fill, hairline) drawn over the blur so text stays legible over any page."""
        AppKit = self.AppKit
        if ink_theme() == "light":
            return (AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(0.985, 0.985, 0.99, 0.80),
                    AppKit.NSColor.colorWithWhite_alpha_(0.0, 0.10))
        return (AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(0.075, 0.08, 0.10, 0.74),
                AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.13))

    # -- placement / layout -----------------------------------------------------------------

    def place(self) -> None:
        if self.window is None:
            return
        vf = self._visible_frame()
        bf = bar_frame(vf, self.BAR, self.prefs.get("bar"), margin=self.MARGIN)
        self._moving = True
        try:
            self.window.setFrame_display_(((bf[0], bf[1]), (bf[2], bf[3])), True)
            self._place_panel(vf)
            hf = self._hud_frame(vf)
            self.hud.setFrame_display_(((hf[0], hf[1]), (hf[2], hf[3])), True)
            sf_ = self._stats_frame(vf)
            self.stats_win.setFrame_display_(((sf_[0], sf_[1]), (sf_[2], sf_[3])), True)
        finally:
            self._moving = False
        self.window.orderFrontRegardless()
        self.hud.orderFrontRegardless()
        if self.show_stats:
            self.stats_win.orderFrontRegardless()
        if self.expanded:
            self.panel.orderFrontRegardless()
        self.layout()
        self._update_rects()

    def _place_panel(self, vf: Optional[Rect] = None) -> None:
        f = self.window.frame()
        bf = (float(f.origin.x), float(f.origin.y), float(f.size.width), float(f.size.height))
        pf = panel_frame(bf, vf or self._visible_frame(), self.PANEL_H)
        self.panel.setFrame_display_(((pf[0], pf[1]), (pf[2], pf[3])), self.expanded)

    def on_window_moved(self, win: Any) -> None:
        if self._moving or win is not self.window:
            return
        self._place_panel()
        self._avoiding = False  # the user put it here
        f = self.window.frame()
        self.prefs["bar"] = bar_prefs((f.origin.x, f.origin.y, f.size.width, f.size.height), self._visible_frame())
        save_prefs(self.prefs, self.prefs_file)
        self._update_rects()

    def layout(self) -> None:
        if self.window is None:
            return
        b = self.bar.bounds()
        W, H = float(b.size.width), float(b.size.height)
        right = W - 12.0
        self.expand_btn.setFrame_(((right - 28.0, (H - 28.0) / 2.0), (28.0, 28.0)))
        self.stop_btn.setFrame_(((right - 60.0, (H - 28.0) / 2.0), (28.0, 28.0)))
        self.pause_btn.setFrame_(((right - 92.0, (H - 28.0) / 2.0), (28.0, 28.0)))
        self.clear_btn.setFrame_(((right - 124.0, (H - 28.0) / 2.0), (28.0, 28.0)))
        self._chip_rect = (right - 124.0 - 10.0 - 78.0, (H - 26.0) / 2.0, 78.0, 26.0)
        in_x = 54.0
        in_r = self._chip_rect[0] - 14.0
        self.send_btn.setFrame_(((in_r - 30.0, (H - 30.0) / 2.0), (30.0, 30.0)))
        self.input.setFrame_(((in_x, (H - 20.0) / 2.0), (max(60.0, in_r - in_x - 34.0), 20.0)))
        pb = self.panel_root.bounds()
        PW, PH = float(pb.size.width), float(pb.size.height)
        self._panel_header_h = 52.0
        self.collapse_btn.setFrame_(((PW - 12.0 - 26.0, 13.0), (26.0, 26.0)))
        self.replay_btn.setFrame_(((PW - 12.0 - 56.0, 13.0), (26.0, 26.0)))
        self.new_btn.setFrame_(((PW - 12.0 - 86.0, 13.0), (26.0, 26.0)))
        stick = self._at_bottom()
        self.scroll.setFrame_(((0.0, self._panel_header_h), (PW, max(40.0, PH - self._panel_header_h - 6.0))))
        self.bar.setNeedsDisplay_(True)
        self.panel_root.setNeedsDisplay_(True)
        self._relayout_timeline(force=True, stick=stick)

    def toggle_expanded(self) -> None:
        self.expanded = not self.expanded
        self.prefs["expanded"] = self.expanded
        save_prefs(self.prefs, self.prefs_file)
        if self.expanded:
            self._place_panel()
            self.panel.setAlphaValue_(1.0)
            self.panel.orderFrontRegardless()
            self._relayout_timeline(force=True, stick=True)
        else:
            if self.panel.isKeyWindow():
                self._drop_panel_key()
            self.panel.orderOut_(None)
        self._update_rects()
        self.refresh(force=True)

    # -- rects used by the worker (safety monitor / dodge) ---------------------------------------

    def _update_rects(self) -> None:
        AppKit = self.AppKit
        main_h = float(AppKit.NSScreen.screens()[0].frame().size.height)
        self._main_h = main_h
        rects: List[Rect] = []
        wins: List[Any] = []
        for w in (self.window, self.panel):
            if w is not None and w.isVisible():
                f = w.frame()
                rects.append(cocoa_to_quartz((float(f.origin.x), float(f.origin.y), float(f.size.width), float(f.size.height)), main_h))
                wins.append(w)
        self._ui_rects_q = rects
        self._rect_windows = wins

    def exempt_rects(self) -> List[Rect]:
        return list(self._ui_rects_q)

    def console_rect(self) -> Optional[Rect]:
        return None  # overlay: the model's clicks are never blocked by the bar; it steps aside (dodge)

    AVOID_CLEAR = 64.0  # pt kept between the bar (and open panel) and the agent's recent targets
    RECENT_POINTS = 6
    PEEK_S = 2.5  # click-through windows stay see-through this long after the agent acts under them

    def dodge(self, points: List[Tuple[float, float]]) -> Optional[Callable[[], None]]:
        """Worker thread, right before a real pointer action (``points``: global Quartz points).

        - The bar / panel windows under the points turn transparent and click-through for the click.
        - If the agent works near the bar (it will likely type there next), the bar moves to a spot
          clear of its recent targets for the rest of the task (back home when the task ends).
        - The click-through status panel / HUD turn see-through for a moment when the target is under
          them, so the user sees what is being clicked.
        Returns the restore callable (or None)."""
        from skydive.mac.console import points_in_rects
        from skydive.mac.visualizer import OverlayController

        rects, wins = list(self._ui_rects_q), list(self._rect_windows)
        hit = [wins[i] for i in points_in_rects(points, rects, margin=10.0) if i < len(wins)]
        near = bool(points_in_rects(points, rects, margin=self.AVOID_CLEAR))

        def hide() -> int:
            if hit:  # only a dodge that hides windows owns their restore (see restore below)
                self._dodge_gen += 1
            main_h = self._main_h or float(self.AppKit.NSScreen.screens()[0].frame().size.height)
            pts_c = [(float(x), main_h - float(y)) for x, y in points]
            self._recent_pts = (self._recent_pts + pts_c)[-self.RECENT_POINTS:]
            for w in hit:
                w.setIgnoresMouseEvents_(True)
                w.setAlphaValue_(0.0)
                if w is self.window:
                    self.window.makeFirstResponder_(None)  # the input box must not take the agent's keys
            if hit:
                self.core.log(f"[console] agent target under the console UI at {[(round(x), round(y)) for x, y in points]}: "
                              f"made {len(hit)} window(s) click-through")
            if near:
                self._step_aside()
            now = time.monotonic()
            for name, w, h in (("stats", self.stats_win, self._stats_card_h), ("hud", self.hud, self._hud_content_h)):
                r = self._content_rect(w, h)
                if r is not None and any(_rect_dist(p, r) <= 10.0 for p in pts_c):
                    self._peek_until[name] = now + self.PEEK_S
            return self._dodge_gen

        gen = OverlayController.call_on_main(hide, wait=True, timeout=1.0)
        if not hit:
            return None

        def restore() -> None:
            def _back() -> None:
                if self._dodge_gen != gen:
                    return  # a newer dodge owns the windows
                for w in hit:
                    w.setIgnoresMouseEvents_(False)
                    w.animator().setAlphaValue_(1.0)

            from PyObjCTools import AppHelper  # type: ignore[import-not-found]

            # Events posted to the HID tap are routed asynchronously; stay out of the way a moment.
            AppHelper.callLater(0.5, _back)

        return restore

    def _step_aside(self) -> None:
        """Main thread: move the bar (and its panel) clear of the agent's recent targets."""
        if self.window is None:
            return
        vf = self._visible_frame()
        home = bar_frame(vf, self.BAR, self.prefs.get("bar"), margin=self.MARGIN)
        extra = (lambda r: panel_frame(r, vf, self.PANEL_H)) if self.expanded else None
        dest = avoid_frame(vf, self.BAR, home, self._recent_pts, clear=self.AVOID_CLEAR, margin=self.MARGIN, extra=extra)
        f = self.window.frame()
        cur = (float(f.origin.x), float(f.origin.y), float(f.size.width), float(f.size.height))
        if max(abs(a - b) for a, b in zip(dest, cur)) < 1.0:
            return
        self._moving = True
        try:
            self.window.setFrame_display_(((dest[0], dest[1]), (dest[2], dest[3])), True)
            self._place_panel(vf)
        finally:
            self._moving = False
        self._avoiding = dest != home
        self._update_rects()

    def _go_home(self) -> None:
        """Main thread, task over: forget the targets and put the bar back on the user's spot."""
        self._recent_pts = []
        self._peek_until.clear()
        if self._avoiding:
            self._avoiding = False
            self.place()

    def on_session_end(self, history: Sequence[Any], reason: str) -> None:
        super().on_session_end(history, reason)
        self._post(self._go_home)

    def _content_rect(self, win: Any, content_h: float) -> Optional[Rect]:
        """Cocoa rect of what a click-through window actually paints (its top ``content_h`` points)."""
        if win is None or not win.isVisible() or content_h <= 0:
            return None
        f = win.frame()
        h = min(float(f.size.height), content_h)
        return (float(f.origin.x), float(f.origin.y + f.size.height) - h, float(f.size.width), h)

    SEE_THROUGH_ALPHA = 0.12

    def _update_see_through(self, now: float) -> None:
        """Main thread (timer): the status panel / HUD fade out while the cursor is over what they
        paint, or right after the agent acted under them; they never take clicks either way."""
        if self._calibrating:
            return
        loc = self.AppKit.NSEvent.mouseLocation()
        cur = (float(loc.x), float(loc.y))
        for name, w, h in (("stats", self.stats_win, self._stats_card_h), ("hud", self.hud, self._hud_content_h)):
            r = self._content_rect(w, h)
            if r is None:
                continue
            fade = _rect_dist(cur, r) <= 6.0 or now < self._peek_until.get(name, 0.0)
            if fade != self._faded.get(name, False):
                self._faded[name] = fade
                w.animator().setAlphaValue_(self.SEE_THROUGH_ALPHA if fade else 1.0)

    # -- self-test ------------------------------------------------------------------------

    REGION_NAMES = ("console-bar", "console-panel", "console-hud", "console-stats")

    def required_probe_names(self) -> Tuple[str, ...]:
        return self.REGION_NAMES

    def probe_regions(self) -> Dict[str, Tuple[float, float, float, float]]:
        """Main thread: normalized rects of every UI window on the target display (self-test)."""
        from skydive.mac.visualizer import window_norm_rect

        out: Dict[str, Tuple[float, float, float, float]] = {}
        self._place_panel()
        for name, w in zip(self.REGION_NAMES, (self.window, self.panel, self.hud, self.stats_win)):
            if w is None:
                continue
            r = window_norm_rect(self.AppKit, w.frame(), self.target_display)
            if r is not None:
                out[name] = r
        return out

    def set_calibration(self, on: bool) -> None:
        self._calibrating = bool(on)
        for w in self._windows:
            w.stripes.setHidden_(not on)
            w.stripes.setNeedsDisplay_(True)
        if on:
            self.panel.setAlphaValue_(1.0)
            self.panel.orderFrontRegardless()
        elif not self.expanded:
            self.panel.orderOut_(None)
        if on:  # the self-test probes need every window fully drawn
            for w in (self.stats_win, self.hud):
                if w is not None:
                    w.setAlphaValue_(1.0)
            self._faded.clear()
        if self.stats_win is not None:
            if on:
                self.stats_win.orderFrontRegardless()
            elif not self.show_stats:
                self.stats_win.orderOut_(None)
            self._stats_sig = None

    def set_shareable(self, shareable: bool) -> None:
        AppKit = self.AppKit
        for w in self._windows:
            w.setSharingType_(AppKit.NSWindowSharingReadOnly if shareable else AppKit.NSWindowSharingNone)

    def window_ids(self) -> List[int]:
        return [int(w.windowNumber()) for w in self._windows]

    def close(self) -> None:
        super().close()  # timer, key monitors, focus keeper, bar window
        for w in self._windows:
            try:
                w.setDelegate_(None)
                w.orderOut_(None)
                w.close()
            except Exception:
                pass
        self._windows = []
        self.panel = self.hud = self.stats_win = self.stats_view = None

    # -- focus ----------------------------------------------------------------------------

    def console_active(self) -> bool:
        from skydive.mac.visualizer import OverlayController

        if self.ofocus is None:
            return False
        if threading.current_thread() is threading.main_thread():
            return self.ofocus.console_has_focus()
        try:
            return bool(OverlayController.call_on_main(self.ofocus.console_has_focus, wait=True, timeout=0.5))
        except Exception:
            return self._focus_cache

    def reclaim_focus(self) -> bool:
        """Worker thread: give keyboard focus back to the agent's app; True once we no longer hold it."""
        from skydive.mac.visualizer import OverlayController

        if self.ofocus is None:
            return False
        try:
            OverlayController.call_on_main(self.ofocus.hand_back, wait=True, timeout=1.0)
        except Exception:
            return False
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            if not self.console_active():
                self._post(self.timeline.note, "Gave keyboard focus back to the page so the agent can type.", "info")
                return True
            time.sleep(0.03)
        return False

    def _release_input(self) -> None:
        self.window.makeFirstResponder_(None)
        self._focus_since_s = None
        self.core.set_composing(False)
        if self.ofocus is not None:
            self.ofocus.hand_back()

    def on_new_task(self) -> None:
        text = str(self.input.stringValue() or "").strip()
        if text:
            return super().on_new_task()
        super().on_new_task()
        self.window.makeKeyWindow()
        self.window.makeFirstResponder_(self.input)

    def on_approval_changed(self) -> None:
        a = self._approval
        if a is not None:
            icon = "timer" if a["seconds"] > 0 else "hand.raised.fill"
            self.toasts.set_sticky("confirm", a["label"], "held", icon)
        else:
            self.toasts.clear_sticky("confirm")
        self._placeholder_key = ""
        self._bar_sig = self._hud_sig = None
        self.refresh(force=True)

    def clear_history(self) -> None:
        super().clear_history()
        self.toasts.clear()
        self._last_toast_card = None
        self._hud_sig = None
        hv = getattr(self, "hud_view", None)
        if hv is not None:
            hv.setNeedsDisplay_(True)

    def relocalize(self) -> None:
        self._placeholder_key = ""
        self._bar_sig = self._hud_sig = self._stats_sig = None
        super().relocalize()
        for v in (getattr(self, n, None) for n in ("bar", "panel_root", "hud_view", "stats_view")):
            if v is not None:
                v.setNeedsDisplay_(True)

    def on_send(self) -> None:
        text = str(self.input.stringValue() or "").strip()
        if text.lower() in ("/replay", "/timeline", "/expand", "/stats"):
            self.history.add(text)
            self.input.setStringValue_("")
            if text.lower() == "/replay":
                self.on_open_replay()
            elif text.lower() == "/stats":
                self.toggle_stats()
            else:
                self.toggle_expanded()
            self._release_input()
            return
        super().on_send()

    # -- Dry-run / Execute chip ------------------------------------------------------------

    def toggle_mode(self) -> None:
        if not self.core.controller.dry_run:
            self.core.set_dry_run(True)
            self._mode_armed_until = 0.0
        elif not self.core.execute_allowed:
            self.toasts.push("Execute is disabled for this console.", "bad", "nosign")
        elif time.monotonic() < self._mode_armed_until:
            self._mode_armed_until = 0.0
            self.core.set_dry_run(False)
        else:
            self._mode_armed_until = time.monotonic() + 4.0
            self.toasts.push("Click Execute again to send real clicks and typing to this screen. Esc Esc stops.", "held", "exclamationmark.triangle.fill", 4.0)
        self._bar_sig = None
        self.bar.setNeedsDisplay_(True)

    def _alert(self, title: str, text: str) -> None:
        self.toasts.push(f"{title}: {text}", "bad", "exclamationmark.octagon.fill", 8.0)

    # -- clicks ---------------------------------------------------------------------------------

    def _on_bar_click(self, x: float, y: float) -> bool:
        cx, cy, cw, ch = getattr(self, "_chip_rect", (0.0, 0.0, 0.0, 0.0))
        if cx - 4 <= x <= cx + cw + 4 and cy - 6 <= y <= cy + ch + 6:
            if self._approval is not None:  # the chip reads "Allow ⏎" while an action waits
                self.answer_approval(True)
                return True
            self.toggle_mode()
            return True
        if x >= 54.0 and x <= cx - 14.0:  # empty part of the input area: focus the box
            self.window.makeKeyWindow()
            self.window.makeFirstResponder_(self.input)
            return True
        return False

    def _on_panel_click(self, x: float, y: float) -> bool:
        return True  # the panel stays anchored to the bar (drag the bar to move both)

    # -- painting -------------------------------------------------------------------------------

    def _paint_glass(self, view: Any, radius: float) -> None:
        c = self.c
        b = view.bounds()
        fill, hair = self._glass_tint()
        w, h = float(b.size.width), float(b.size.height)
        c["rrect"]((0.0, 0.0, w, h), radius, fill=fill)
        c["rrect"]((0.5, 0.5, w - 1.0, h - 1.0), max(0.0, radius - 0.5), stroke=hair, width=1.0)

    def _paint_orb(self, center: Tuple[float, float], r: float, state: str, now: float) -> None:
        AppKit = self.AppKit
        inner, outer, _period, _label = ORB.get(state, ORB["idle"])
        k = orb_pulse(state, now)
        cx, cy = center
        # soft halo
        halo_r = r + 3.0 + 4.0 * k
        for i, a in enumerate((0.10, 0.18)):
            rr = halo_r - i * 2.5
            _rgb(outer, a * (0.45 + 0.55 * k)).setFill()
            AppKit.NSBezierPath.bezierPathWithOvalInRect_(((cx - rr, cy - rr), (2 * rr, 2 * rr))).fill()
        path = AppKit.NSBezierPath.bezierPathWithOvalInRect_(((cx - r, cy - r), (2 * r, 2 * r)))
        grad = AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(_rgb(outer, 1.0), _rgb(inner, 1.0))
        grad.drawInBezierPath_relativeCenterPosition_(path, (-0.35, 0.40))
        # glossy highlight
        AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.35).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(((cx - r * 0.45, cy - r * 0.72), (r * 0.7, r * 0.42))).fill()
        if state == "loading":
            ang = (now * 300.0) % 360.0
            arc = AppKit.NSBezierPath.bezierPath()
            arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_((cx, cy), r + 3.5, ang, ang + 110.0, False)
            arc.setLineWidth_(2.0)
            arc.setLineCapStyle_(AppKit.NSLineCapStyleRound)
            _rgb(outer, 0.95).setStroke()
            arc.stroke()
        elif state in ("paused", "takeover", "held"):
            sym = {"paused": "pause.fill", "takeover": "hand.raised.fill", "held": "hand.raised.fill"}[state]
            self.c["draw_symbol"](sym, r * 0.85, AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.95), (cx, cy), "bold")
        elif state == "error":
            self.c["draw_symbol"]("exclamationmark", r * 0.9, AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.95), (cx, cy), "bold")

    def _paint_bar(self, view: Any, _rect: Any) -> None:
        c = self.c
        b = view.bounds()
        W, H = float(b.size.width), float(b.size.height)
        if self._calibrating:
            return
        self._paint_glass(view, H / 2.0)
        if self._input_focused():
            c["rrect"]((1.0, 1.0, W - 2.0, H - 2.0), H / 2.0 - 1.0, stroke=c["col"]("accent", 0.85), width=1.6)
        self._paint_orb((30.0, H / 2.0), 10.5, self._orb, time.monotonic())
        # divider before the controls
        cx, cy, cw, ch = getattr(self, "_chip_rect", (W - 190.0, 15.0, 78.0, 26.0))
        c["rrect"]((cx - 10.0, H / 2.0 - 12.0, 1.0, 24.0), 0.5, fill=c["white"](1.0, 0.12))
        dry = self.core.controller.dry_run
        armed = time.monotonic() < self._mode_armed_until
        if self._approval is not None:
            c["rrect"]((cx, cy, cw, ch), ch / 2.0, fill=c["col"]("accent", 0.95))
            s = c["attr"]("Allow ⏎" if self._approval.get("seconds", 0.0) <= 0 else "Go now ⏎", c["sf"](11.5, "bold"), c["on_accent"](1.0), wrap=False, align=1)
        elif armed:
            c["rrect"]((cx, cy, cw, ch), ch / 2.0, fill=c["col"]("exec", 0.16), stroke=c["col"]("exec", 0.9), width=1.2)
            s = c["attr"]("Confirm?", c["sf"](11.5, "bold"), c["col"]("exec", 1.0), wrap=False, align=1)
        elif dry:
            c["rrect"]((cx, cy, cw, ch), ch / 2.0, fill=c["white"](1.0, 0.08), stroke=c["white"](1.0, 0.14))
            s = c["attr"]("Dry-run", c["sf"](11.5, "semibold"), c["white"](0.78), wrap=False, align=1)
        else:
            c["rrect"]((cx, cy, cw, ch), ch / 2.0, fill=c["col"]("exec", 0.95))
            s = c["attr"]("● Execute", c["sf"](11.5, "bold"), c["on_accent"](1.0), wrap=False, align=1)
        c["draw"](s, (cx, cy + (ch - 15.0) / 2.0, cw, 16.0))

    def _paint_panel(self, view: Any, _rect: Any) -> None:
        c = self.c
        b = view.bounds()
        W = float(b.size.width)
        if self._calibrating:
            return
        self._paint_glass(view, 18.0)
        P = self.PAD + 2.0
        label, key, _banner = self._status
        goal = self.core.goal or "No task yet"
        c["draw"](c["attr"]("TASK", c["sf"](9.5, "semibold"), c["white"](0.42), wrap=False), (P, 10.0, 80.0, 12.0))
        c["draw"](c["attr"](goal, c["sf"](13.0, "semibold"), c["white"](0.93 if self.core.goal else 0.5), wrap=False),
                  (P, 24.0, W - 2 * P - 100.0, 18.0))
        c["rrect"]((P, self._panel_header_h - 1.0, W - 2 * P, 1.0), 0.5, fill=c["white"](1.0, 0.08))

    def _hud_capsule(self) -> Tuple[str, str, str]:
        label, key, _ = self._status
        return label or "…", key or "muted", self._metrics

    def _paint_hud(self, view: Any, _rect: Any) -> None:
        AppKit = self.AppKit
        c = self.c
        b = view.bounds()
        W = float(b.size.width)
        AppKit.NSColor.clearColor().set()
        AppKit.NSRectFill(b)
        if self._calibrating:
            return
        shadowed = self._kit_shadowed()
        fill, hair = self._glass_tint()
        now = time.monotonic()
        # -- status capsule (right aligned) --
        label, key, metrics = self._hud_capsule()
        rec = self.core.current_run_dir is not None
        dry = self.core.controller.dry_run
        ls = c["attr"](ORB.get(self._orb, ORB["idle"])[3] if self.core.running and label in ("Running",) else label,
                       c["sf"](12.5, "semibold"), c["white"](0.94), wrap=False)
        ms = c["attr"](metrics, c["sf"](11.0, mono=True), c["white"](0.52), wrap=False) if metrics and self.core.running else None
        mode_s = c["attr"]("DRY" if dry else "EXEC", c["sf"](9.5, "bold"), c["white"](0.72) if dry else c["on_accent"](1.0), wrap=False, align=1)
        lw = c["measure"](ls, 400.0)[0]
        mw = c["measure"](ms, 300.0)[0] if ms is not None else 0.0
        chip_w = 40.0
        h = 32.0
        w = 12.0 + 16.0 + 8.0 + lw + (10.0 + mw if ms is not None else 0.0) + (34.0 if rec else 0.0) + 10.0 + chip_w + 6.0
        w = min(w, W - 4.0)
        x, y = W - w - 2.0, 4.0

        def cap() -> None:
            c["rrect"]((x, y, w, h), h / 2.0, fill=fill)

        shadowed(cap, 14.0, 0.28)
        c["rrect"]((x + 0.5, y + 0.5, w - 1.0, h - 1.0), h / 2.0, stroke=hair)
        self._paint_orb((x + 20.0, y + h / 2.0), 6.0, self._orb, now)
        tx = x + 36.0
        c["draw"](ls, (tx, y + (h - 16.0) / 2.0, lw + 1.0, 16.0))
        tx += lw + 10.0
        if ms is not None:
            c["draw"](ms, (tx, y + (h - 14.0) / 2.0 + 0.5, mw + 1.0, 14.0))
            tx += mw + 10.0
        if rec:
            c["rrect"]((tx, y + h / 2.0 - 3.5, 7.0, 7.0), 3.5, fill=c["col"]("bad", 0.55 + 0.45 * orb_pulse("held", now)))
            c["draw"](c["attr"]("REC", c["sf"](9.5, "bold"), c["white"](0.6), wrap=False), (tx + 10.0, y + (h - 12.0) / 2.0, 24.0, 12.0))
        cx = x + w - chip_w - 6.0
        c["rrect"]((cx, y + 6.0, chip_w, h - 12.0), (h - 12.0) / 2.0, fill=c["white"](1.0, 0.10) if dry else c["col"]("exec", 0.95))
        c["draw"](mode_s, (cx, y + (h - 12.0) / 2.0, chip_w, 12.0))
        # -- toasts --
        ty = y + h + 10.0
        maxw = min(440.0, W - 4.0)
        for toast, a in self.toasts.live(now):
            ts = c["attr"](toast.text, c["sf"](13.0), c["white"](0.94, a), line=1.5)
            tw, th = c["measure"](ts, maxw - 52.0)  # full text: replies are never cut off
            bw = min(maxw, tw + 52.0)
            bh = max(40.0, th + 20.0)
            if ty + bh > float(b.size.height) - 4.0:
                break
            bx = W - bw - 2.0 + (1.0 - a) * 16.0

            def bg(bx: float = bx, ty: float = ty, bw: float = bw, bh: float = bh, a: float = a) -> None:
                fill.colorWithAlphaComponent_(fill.alphaComponent() * a + (0.12 if ink_theme() == "dark" else 0.1) * a).setFill()
                AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((bx, ty), (bw, bh)), 14.0, 14.0).fill()

            shadowed(bg, 16.0, 0.30 * a)
            c["rrect"]((bx + 0.5, ty + 0.5, bw - 1.0, bh - 1.0), 13.5, stroke=hair.colorWithAlphaComponent_(hair.alphaComponent() * a))
            if toast.ttl <= 0:  # sticky: coloured edge
                c["rrect"]((bx + 6.0, ty + 9.0, 3.0, bh - 18.0), 1.5, fill=c["col"](toast.key, 0.9 * a))
            c["draw_symbol"](toast.icon, 13.0, c["col"](toast.key, a), (bx + 26.0, ty + bh / 2.0), "semibold")
            c["draw"](ts, (bx + 42.0, ty + (bh - th) / 2.0, bw - 54.0, th))
            ty += bh + 8.0
        self._hud_content_h = ty

    # -- status panel (top left) ------------------------------------------------------------------

    _STATS_MODE_KEY = {"act": "exec", "say": "accent", "wait": "muted", "zoom": "ok", "refuse": "bad", "done": "ok"}
    _STATS_MODES = (("act", "Act"), ("say", "Say"), ("zoom", "Zoom"), ("wait", "Wait"))
    _STATS_SPARK_N = 36
    # latency split colours (dark ink, light ink): distinct hues in both themes
    _LAT_RGB: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
        "Capture": ((0.64, 0.66, 0.72), (0.52, 0.54, 0.60)),
        "Vision + prefill": ((0.30, 0.80, 0.84), (0.02, 0.58, 0.64)),
        "Decode": ((0.32, 0.58, 1.00), (0.10, 0.42, 0.95)),
        "Guard": ((1.00, 0.76, 0.30), (0.86, 0.56, 0.02)),
        "Dispatch": ((0.98, 0.46, 0.30), (0.90, 0.33, 0.12)),
        "Ack encode": ((0.72, 0.58, 1.00), (0.52, 0.36, 0.92)),
    }

    def _lat_color(self, name: str, a: float = 1.0) -> Any:
        dark, light = self._LAT_RGB.get(name, ((0.62, 0.64, 0.68), (0.42, 0.44, 0.48)))
        return _rgb(light if ink_theme() == "light" else dark, a)

    def _paint_stats(self, view: Any, _rect: Any) -> None:
        """Top-left telemetry card: state, KV cache vs. compaction watermarks, vision feed, latency
        split of the last tick, recent ticks, last action + guard and the live / last thought."""
        AppKit = self.AppKit
        c = self.c
        b = view.bounds()
        W, Hmax = float(b.size.width), float(b.size.height)
        AppKit.NSColor.clearColor().set()
        AppKit.NSRectFill(b)
        if self._calibrating:
            return
        attr, sf, white, col, draw, rrect, measure = c["attr"], c["sf"], c["white"], c["col"], c["draw"], c["rrect"], c["measure"]
        st = self.stats.snapshot()
        now = time.monotonic()
        P = 14.0
        IW = W - 2 * P
        fill, hair = self._glass_tint()
        ops: List[Callable[[], None]] = []  # deferred draws, so the glass card can be sized first
        started = st.get("tick") is not None

        def width(s: Any) -> float:
            return float(measure(s, 2000.0)[0])

        def put(s: Any, rect: Rect) -> None:
            ops.append(lambda: draw(s, rect))

        def label(text: str, yy: float, x: float = P) -> float:
            s = attr(text, sf(9.5, "semibold"), white(0.46), wrap=False)
            w = width(s)
            put(s, (x, yy, w + 1.0, 12.0))
            return w

        def mono(text: str, size: float = 11.0, alpha: float = 0.86, weight: str = "regular") -> Any:
            return attr(text, sf(size, weight, mono=True), white(alpha), wrap=False)

        def right(s: Any, yy: float, xr: float = P + IW, h: float = 14.0) -> float:
            """Draw ``s`` right-aligned at ``xr``; returns its left edge."""
            w = width(s)
            put(s, (xr - w, yy, w + 1.0, h))
            return xr - w

        def pill(text: str, key: str, x: float, yy: float, *, align_right: bool = False) -> float:
            s = attr(text, sf(9.5, "semibold"), col(key, 1.0), wrap=False)
            w = width(s) + 12.0
            px = x - w if align_right else x
            ops.append(lambda: rrect((px, yy - 2.0, w, 15.0), 7.5, fill=col(key, 0.16)))
            put(s, (px + 6.0, yy, w - 11.0, 12.0))
            return w

        def divider(yy: float) -> None:
            ops.append(lambda: rrect((P, yy, IW, 1.0), 0.5, fill=white(1.0, 0.08)))

        # -- header: orb · state · tick · elapsed · DRY/EXEC
        y = 12.0
        hy = y
        dry = self.core.controller.dry_run
        chip_w = 40.0
        chip_x = P + IW - chip_w

        def chip() -> None:
            rrect((chip_x, hy + 1.0, chip_w, 17.0), 8.5, fill=white(1.0, 0.10) if dry else col("exec", 0.95))
            draw(attr("DRY" if dry else "EXEC", sf(9.5, "bold"), white(0.72) if dry else c["on_accent"](1.0), wrap=False, align=1),
                 (chip_x, hy + 3.5, chip_w, 12.0))

        ops.append(lambda: self._paint_orb((P + 7.0, hy + 9.5), 6.5, self._orb, now))
        ops.append(chip)
        meta_x = chip_x - 8.0
        if started:
            meta = f"#{st['tick']}" + (f" · {fmt_elapsed(st['elapsed_s'])}" if self.core.running else "")
            meta_x = right(mono(meta, 11.0, 0.52), hy + 2.5, xr=chip_x - 8.0) - 8.0
        state_s = attr(ORB.get(self._orb, ORB["idle"])[3], sf(13.0, "semibold"), white(0.94), wrap=False)
        put(state_s, (P + 22.0, hy + 1.0, max(40.0, meta_x - P - 22.0), 17.0))
        y += 29.0
        divider(y)
        y += 11.0

        # -- KV cache against the compaction watermarks
        kv, ctx, soft, hard = int(st["kv"]), int(st["ctx"]), int(st["soft"]), int(st["hard"])
        frac = min(1.0, kv / ctx) if ctx else 0.0
        kkey = "bad" if hard and kv >= hard else ("held" if soft and kv >= soft else "accent")
        label("KV cache", y)
        if ctx:
            pct = attr(f"{kv / ctx * 100:.0f}%", sf(11.0, "semibold", mono=True), white(0.92) if kkey == "accent" else col(kkey, 1.0), wrap=False)
            xr = right(pct, y - 1.5)
            right(mono(f"{fmt_tokens(kv)} / {fmt_tokens(ctx)}", alpha=0.62), y - 1.5, xr=xr - 8.0)
        else:
            right(mono(fmt_tokens(kv) if started else "—", alpha=0.62), y - 1.5)
        y += 17.0
        bar_y = y

        def kv_bar() -> None:
            rrect((P, bar_y, IW, 6.0), 3.0, fill=white(1.0, 0.10))
            if frac > 0:
                rrect((P, bar_y, max(6.0, IW * frac), 6.0), 3.0, fill=col(kkey, 0.95))
            for mark, mk in ((soft, "held"), (hard, "bad")):
                if ctx and mark:
                    mx = P + IW * min(1.0, mark / ctx)
                    rrect((mx - 0.75, bar_y - 3.0, 1.5, 12.0), 0.75, fill=col(mk, 0.95))

        ops.append(kv_bar)
        y += 14.0
        # watermark legend (left) · compactions (right); nothing to show before the first session
        show_wm = bool(ctx or started)
        x = P
        for name, mark, mk in (("Soft", soft, "held"), ("Hard", hard, "bad")):
            if not (ctx and mark):
                continue
            ops.append(lambda x=x, yy=y, mk=mk: rrect((x, yy + 2.0, 1.5, 9.0), 0.75, fill=col(mk, 0.95)))
            x += 5.0 + label(name, y, x + 5.0) + 4.0
            vs = mono(fmt_tokens(mark), 9.5, 0.55)
            put(vs, (x, y, width(vs) + 1.0, 12.0))
            x += width(vs) + 12.0
        comp = int(st["compactions"])
        if show_wm:
            cv = mono(f"{comp}" + (f" · {fmt_ms(st['last_compaction_ms'])}" if comp and st["last_compaction_ms"] else ""), 9.5, 0.70)
            cl = attr("Compactions", sf(9.5, "semibold"), white(0.46), wrap=False)
            right(cl, y, xr=right(cv, y, h=12.0) - 5.0, h=12.0)
            y += 24.0
        else:
            y += 6.0

        # -- vision feed of the last tick
        fed, dense = int(st["vis_fed"]), int(st["vis_dense"])
        vlw = label("Vision", y)
        vl = vision_label(fed, dense) if started else ""
        gh, gw = st["grid"]
        if vl:
            pill(vl.capitalize(), {"keyframe": "accent", "sparse": "ok"}.get(vl, "muted"), P + vlw + 8.0, y)
            vtxt = (f"{fed}/{dense}" if dense else f"{fed}") + (f" · {gh}×{gw}" if gh and gw else "")
        else:
            vtxt = "—"
        right(mono(vtxt, alpha=0.62), y - 1.5)
        y += 24.0

        # -- latency split of the last tick
        parts = [(n, ms) for n, ms in latency_parts(st["timings"]) if ms > 0.5]
        total = sum(ms for _n, ms in parts)
        label("Last tick", y)
        right(mono(fmt_ms(total), weight="semibold", alpha=0.92) if parts else mono("—", alpha=0.62), y - 1.5)
        y += 17.0
        if parts:
            lat_y = y

            def lat_bar() -> None:
                AppKit.NSGraphicsContext.saveGraphicsState()
                AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((P, lat_y), (IW, 6.0)), 3.0, 3.0).addClip()
                xx = P
                for i, (n, ms) in enumerate(parts):
                    w = IW * ms / total if total else 0.0
                    gap = 1.0 if i < len(parts) - 1 else 0.0
                    self._lat_color(n, 0.95).setFill()
                    AppKit.NSRectFill(((xx, lat_y), (max(0.5, w - gap), 6.0)))
                    xx += w
                AppKit.NSGraphicsContext.restoreGraphicsState()

            ops.append(lat_bar)
            y += 13.0
            rows = (len(parts) + 1) // 2
            colw = (IW - 14.0) / 2.0
            for i, (n, ms) in enumerate(parts):
                cx = P + (i // rows) * (colw + 14.0)
                yy = y + (i % rows) * 16.0
                ops.append(lambda cx=cx, yy=yy, n=n: (self._lat_color(n, 0.95).setFill(),
                                                      AppKit.NSBezierPath.bezierPathWithOvalInRect_(((cx + 1.0, yy + 4.0), (6.0, 6.0))).fill()))
                vx = right(mono(fmt_ms(ms), 10.5, 0.80), yy - 0.5, xr=cx + colw)
                put(attr(n, sf(10.5), white(0.68), wrap=False), (cx + 12.0, yy - 0.5, max(20.0, vx - cx - 16.0), 14.0))
            y += rows * 16.0 + 8.0

        # -- recent ticks: bar height = wall time, colour = mode (newest on the right)
        samples = st["samples"][-self._STATS_SPARK_N:]
        if samples:
            label("Recent ticks", y)
            peak = max(1.0, max(smp.total_ms for smp in samples))
            right(attr("Peak", sf(9.5, "semibold"), white(0.46), wrap=False), y, xr=right(mono(fmt_ms(peak), 9.5, 0.62), y, h=12.0) - 5.0, h=12.0)
            y += 17.0
            sy, sh = y, 28.0
            bw = IW / float(self._STATS_SPARK_N)

            def spark() -> None:
                rrect((P, sy + sh, IW, 1.0), 0.5, fill=white(1.0, 0.08))
                x0 = P + IW - len(samples) * bw
                for i, smp in enumerate(samples):
                    h = max(2.0, sh * smp.total_ms / peak)
                    rrect((x0 + i * bw + 0.75, sy + sh - h, max(1.0, bw - 1.5), h), 1.0,
                          fill=col(self._STATS_MODE_KEY.get(smp.mode, "muted"), 0.88 if smp.mode != "wait" else 0.45))

            ops.append(spark)
            y += sh + 7.0
            counts = st["counts"]
            x = P
            for mode, name in self._STATS_MODES:
                n = int(counts.get(mode, 0))
                if not n:
                    continue
                key = self._STATS_MODE_KEY[mode]
                ops.append(lambda x=x, yy=y, key=key, mode=mode: rrect((x, yy + 3.0, 6.0, 6.0), 1.5,
                                                                       fill=col(key, 0.88 if mode != "wait" else 0.45)))
                ns = attr(name, sf(9.5, "medium"), white(0.55), wrap=False)
                put(ns, (x + 10.0, y, width(ns) + 1.0, 12.0))
                x += 10.0 + width(ns) + 4.0
                vs = mono(str(n), 9.5, 0.80)
                put(vs, (x, y, width(vs) + 1.0, 12.0))
                x += width(vs) + 12.0
            y += 19.0

        # -- last action + guard verdict
        if st["last_act"]:
            divider(y)
            y += 11.0
            label("Last action", y)
            gl, gk = guard_chip(st["last_guard"])
            if gl:
                pill(gl, gk, P + IW, y, align_right=True)
            y += 18.0
            act_s = attr(st["last_act"], sf(11.5, mono=True), white(0.90))
            ah = min(measure(act_s, IW)[1], 32.0)
            put(act_s, (P, y, IW, ah))
            y += ah + 9.0

        # -- thinking: streamed while decoding, else the last thought (never folded; the tail is kept)
        live = st["live"]
        decoding = bool(st["decoding"])
        sections: List[Tuple[str, str, str]] = []
        if decoding:
            phase = live["phase"]
            if live["think"] or phase in ("", "thinking"):
                sections.append(("Thinking…" if phase in ("", "thinking") else "Thought", live["think"] or "…", "accent"))
            if live["say"]:
                sections.append(("Replying…" if phase == "saying" else "Reply", live["say"], "accent"))
            if live["act"]:
                sections.append(("Acting…" if phase == "acting" else "Action", live["act"], "exec"))
        elif st["last_think"]:
            sections.append(("Last thought", st["last_think"], "muted"))
        body_font = sf(12.0)
        body_col = white(0.86 if decoding else 0.70)
        needs = [measure(attr(t, body_font, body_col, line=1.5), IW)[1] for _ti, t, _k in sections]
        for i, (title, text, k) in enumerate(sections):
            divider(y)
            y += 11.0
            ops.append(lambda yy=y, k=k: rrect((P, yy + 1.5, 3.0, 9.0), 1.5, fill=col(k, 0.95)))
            label(title, y, P + 9.0)
            if decoding and i == 0:
                right(mono(f"{st['decode_s']:.1f} s", 9.5, 0.46), y, h=12.0)
            y += 17.0
            reserve = sum(min(nh, 70.0) + 34.0 for nh in needs[i + 1:])
            room = max(30.0, Hmax - y - 12.0 - reserve)
            body, bh = self._fit_tail(text, body_font, body_col, IW, room)
            put(body, (P, y, IW, bh))
            y += bh + 6.0

        H = min(Hmax - 2.0, y + 6.0)
        self._stats_card_h = H + 2.0

        def card() -> None:
            rrect((1.0, 1.0, W - 2.0, H), 16.0, fill=fill)

        self._kit_shadowed()(card, 14.0, 0.26)
        rrect((1.5, 1.5, W - 3.0, H - 1.0), 15.5, stroke=hair)
        for op in ops:
            op()

    def _fit_tail(self, text: str, font: Any, color: Any, width: float, room: float) -> Tuple[Any, float]:
        """Attributed ``text`` that fits ``room`` points: the whole text, else the longest tail
        (cut at a word boundary) behind '…'."""
        c = self.c
        s = c["attr"](text, font, color, line=1.5)
        h = c["measure"](s, width)[1]
        if h <= room:
            return s, h

        def tail(keep: int) -> str:
            t = text[-keep:]
            prev = text[-keep - 1] if keep < len(text) else " "
            if prev.isascii() and prev.isalnum():  # mid-word: start at the next word
                i = 0
                while i < len(t) and i < 24 and t[i].isascii() and t[i].isalnum():
                    i += 1
                t = t[i:]
            return "…" + t.lstrip(" \t\n,.;:!?，。；：、！？")

        lo, hi = 1, len(text)  # longest tail that fits
        best: Optional[Tuple[Any, float]] = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = c["attr"](tail(mid), font, color, line=1.5)
            ch = c["measure"](cand, width)[1]
            if ch <= room:
                best, lo = (cand, ch), mid + 1
            else:
                hi = mid - 1
        if best is None:
            best = (c["attr"](tail(min(len(text), 40)), font, color, line=1.5), room)
        return best[0], min(best[1], room)

    def _kit_shadowed(self) -> Callable[..., None]:
        from skydive.mac.visualizer import _appkit_classes

        return _appkit_classes()["shadowed"]

    # -- timer / refresh -----------------------------------------------------------------------

    def _on_timer(self, _t: Any) -> None:
        try:
            now = time.monotonic()
            self._update_compose()
            if now - self._theme_checked > 1.0:
                self._theme_checked = now
                self._apply_theme()
            if self.ofocus is not None:
                self._focus_cache = self.ofocus.console_has_focus()
            self._update_rects()
            self._update_see_through(now)
            self.refresh()
        except Exception as exc:  # pragma: no cover
            self.core.log(f"[console] timer error: {exc!r}")

    def _set_placeholder(self, text: str) -> None:
        self._placeholder_key = ""  # the placeholder follows the console state (see refresh)

    def _placeholder_for_state(self) -> Tuple[str, str]:
        st = self.core.state
        if self._approval is not None:
            if self._approval.get("seconds", 0.0) > 0:
                return "countdown", "Esc or click cancels · Enter: go now"
            return "approval", "Enter allows · Esc cancels"
        if self._new_task_mode:
            return "new", "New task goal… (Enter starts it)"
        if st in ("starting", "selftest"):
            return st, "Checking that the model can't see this bar…"
        if st == "loading":
            return st, "Loading the model…"
        if st == "error":
            return st, f"Not available: {self.core.error or 'error'}"
        if self.core.running:
            return "running", "Message the agent · typing pauses it"
        return "idle", "Ask SkyDuplex to do something on this screen…"

    def _toast_new_cards(self) -> None:
        cards = self.timeline.cards
        if not cards:
            return
        start = 0
        last = self._last_toast_card
        if last is not None:
            for i in range(len(cards) - 1, -1, -1):
                if cards[i] is last:
                    start = i + 1
                    break
            else:
                start = len(cards) - 1
        for card in cards[start:]:
            t = toast_for_card(card)
            if t is not None:
                self.toasts.push(t[0], t[1], t[2], t[3])
        self._last_toast_card = cards[-1]

    def refresh(self, force: bool = False) -> None:
        core = self.core
        now = time.monotonic()
        status = self._compute_status(now)
        self._status = status
        label, key, banner = status
        acted = (now - self._acted_at) if self._acted_at is not None else None
        self._orb = orb_state(core.state, label, key, acted_ago_s=acted)
        speaking = self._voice[0] != "idle"
        if banner and (core.running or speaking):
            icon = "mic.fill" if speaking else "pause.circle.fill" if label.startswith("Paused") else "hand.raised.fill"
            self.toasts.set_sticky("hold", banner, "held", icon)
        elif core.state == "error" and core.error:
            self.toasts.set_sticky("hold", core.error, "bad", "exclamationmark.octagon.fill")
        else:
            self.toasts.clear_sticky("hold")
        self._toast_new_cards()
        pk, ptxt = self._placeholder_for_state()
        if pk != self._placeholder_key:
            self._placeholder_key = pk
            c = self.c
            self.input.setPlaceholderAttributedString_(c["attr"](ptxt, c["sf"](14.5), c["white"](0.45), wrap=False))
        running = core.running
        paused = core.gate.paused and running
        self._set_icon(self.pause_btn, "play.fill" if paused else "pause.fill", 14.0, tip="Resume (Esc, /go)" if paused else "Pause the agent (/pause)")
        self.pause_btn.setEnabled_(running)
        self._set_icon(self.stop_btn, "stop.fill", 14.0, color=self.c["col"]("bad", 0.95) if running else self.c["white"](0.30))
        self.stop_btn.setEnabled_(running)
        self._set_icon(self.expand_btn, "chevron.down" if self.expanded else "chevron.up", 13.0,
                       tip="Hide the timeline" if self.expanded else "Show the timeline")
        has_text = bool(str(self.input.stringValue() or "").strip())
        self.send_btn.setHidden_(not has_text)
        self._set_icon(self.send_btn, "arrow.up.circle.fill", 22.0, palette=(self.c["on_accent"](1.0), self.c["col"]("accent", 1.0)))
        ready = core.state in ("idle", "running", "stopping")
        for btn, sym, size in ((self.replay_btn, "play.rectangle", 13.0), (self.new_btn, "square.and.pencil", 13.0), (self.collapse_btn, "chevron.down", 12.0)):
            self._set_icon(btn, sym, size)  # follows the ink theme
        self.new_btn.setEnabled_(ready)
        self._set_icon(self.clear_btn, "square.and.pencil", 14.0)
        self.clear_btn.setEnabled_(ready)
        self.replay_btn.setEnabled_(bool(core.current_run_dir or core.last_run_dir))
        # repaint only what changed (orb animation runs at 30 Hz on the small bar)
        self._frame_n = getattr(self, "_frame_n", 0) + 1
        animating = ORB.get(self._orb, ORB["idle"])[2] > 0 or self._orb == "loading"
        bar_sig = (self._orb, self._input_focused(), core.controller.dry_run, now < self._mode_armed_until, self._approval is not None)
        if force or bar_sig != self._bar_sig:
            self._bar_sig = bar_sig
            self.bar.setNeedsDisplay_(True)
        elif animating:
            self.bar.setNeedsDisplayInRect_(((4.0, 4.0), (54.0, float(self.bar.bounds().size.height) - 8.0)))  # orb only
        hud_sig = (status, self._metrics, self._orb, core.controller.dry_run, core.current_run_dir is not None,
                   tuple((t.text, round(a, 2)) for t, a in self.toasts.live(now)))
        if force or hud_sig != self._hud_sig or ((animating or core.current_run_dir is not None) and self._frame_n % 2 == 0):
            self._hud_sig = hud_sig
            self.hud_view.setNeedsDisplay_(True)
        if self.show_stats and self.stats_view is not None:
            st = self.stats
            sig = (st.version, status, self._orb, core.controller.dry_run, core.running, ink_theme())
            # the "thinking… 1.2 s" clock, the breathing orb and the elapsed time (1 Hz)
            since = now - self._stats_painted
            live_tick = ((st.decoding or animating) and since > (0.2 if st.decoding else 0.1)) or (core.running and since > 1.0)
            if force or sig != self._stats_sig or live_tick:
                self._stats_sig = sig
                self._stats_painted = now
                self.stats_view.setNeedsDisplay_(True)
        if self.expanded:
            self.panel_root.setNeedsDisplay_(force)
            self._relayout_timeline()
            if any(cd.kind == "wait" and cd.live for cd in self.timeline.cards[-2:]):
                self.doc.setNeedsDisplay_(True)

    # -- observer hooks ---------------------------------------------------------------------------

    def _after_tick(self, rec: Dict[str, Any]) -> None:
        if rec.get("action") is not None and rec.get("outcome") in ("executed", "dry_run"):
            self._acted_at = time.monotonic()
        if self.expanded:
            self.panel_root.setNeedsDisplay_(True)

    def feed_demo(self, rec: Dict[str, Any], *, hold: Optional[str] = None, error: Optional[str] = None) -> None:
        """Main thread, demos only: apply a plain tick summary like :meth:`on_tick` would."""
        if rec.get("kv_len"):
            self._metrics = f"#{rec.get('tick')} · {float(rec.get('decode_ms') or 0) / 1000:.2f} s · kv {int(rec['kv_len']) / 1000:.1f}k"
        self.timeline.tick(rec, hold=hold, error=error)
        self._after_tick(rec)
        if self.overlay is not None:
            self.overlay.feed_tick(rec)


# ---------------------------------------------------------------------------
# Demo (no model, no input dispatch)
# ---------------------------------------------------------------------------


def _demo_script(display: "DisplayInfo") -> List[Tuple[float, Dict[str, Any]]]:
    def pt(nx: float, ny: float) -> List[float]:
        return list(display.norm_to_logical_point(nx, ny))

    def act(tick: int, text: str, outcome: str, action: Dict[str, Any], guard: str = "dispatched", think: str = "") -> Dict[str, Any]:
        return {"tick": tick, "t": tick * 1.6, "mode": "act", "think": think, "action_text": text, "outcome": outcome, "guard_status": guard,
                "action": action, "kv_len": 3800 + tick * 76, "decode_ms": 1180 + (tick % 3) * 210}

    return [
        (0.6, {"tick": 1, "t": 1.2, "mode": "think", "think": "Notes is open. I need a new note before typing the list.", "kv_len": 3800, "decode_ms": 1320}),
        (1.2, act(2, "click(512,88)", "dry_run", {"type": "click", "kind": "point", "label": "", "logical_point": pt(0.35, 0.09), "norm": [0.35, 0.09]},
                  think="The compose button is in the toolbar.")),
        (1.4, {"tick": 3, "t": 4.8, "mode": "say", "text": "Opening a new note, then I'll type the shopping list.", "kv_len": 3990, "decode_ms": 980}),
        (1.2, act(4, 'click_and_type(640,300,"Shopping list")', "dry_run",
                  {"type": "click_and_type", "kind": "text", "label": "Shopping list", "logical_point": pt(0.44, 0.31), "norm": [0.44, 0.31]})),
        (1.2, act(5, "scroll(700,520,0,-240)", "dry_run",
                  {"type": "scroll", "kind": "scroll", "label": "dy=-240", "logical_point": pt(0.48, 0.55), "scroll": [0, -240], "norm": [0.48, 0.55]})),
        (1.0, act(6, "drag(420,600,760,640)", "dry_run",
                  {"type": "drag", "kind": "drag", "label": "", "logical_point": pt(0.29, 0.63), "logical_end_point": pt(0.52, 0.67), "norm": [0.29, 0.63]})),
        (1.2, act(7, "click(980,410)", "blocked", {"type": "click", "kind": "point", "label": "", "logical_point": pt(0.67, 0.43), "norm": [0.67, 0.43]},
                  guard="rejected: target_changed")),
        (1.0, {"tick": 8, "t": 12.8, "mode": "wait", "next_wait_sec": 2.0, "kv_len": 4410, "decode_ms": 640}),
        (1.0, {"tick": 9, "t": 14.8, "mode": "wait", "next_wait_sec": 2.0, "kv_len": 4420, "decode_ms": 610}),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m skydive.mac.console_overlay --demo``: show the overlay console with scripted ticks.

    Loads no model and never dispatches input (the core is never started; Dry-run)."""
    from skydive.mac.client import MacClientConfig, _select_display
    from skydive.mac.console import ConsoleCore
    from skydive.mac.backends import MacAgentBackend
    from skydive.mac.permissions import check_macos_permissions
    from skydive.mac.visualizer import OverlayController, _appkit_classes, _stop_app

    p = argparse.ArgumentParser(prog="python -m skydive.mac.console_overlay", description=main.__doc__)
    p.add_argument("--demo", action="store_true", help="Run the scripted demo (required).")
    p.add_argument("--display", type=int, default=0)
    p.add_argument("--theme", choices=("auto", "dark", "light"), default="auto")
    p.add_argument("--seconds", type=float, default=20.0, help="How long to keep the demo on screen after the script.")
    p.add_argument("--expanded", action="store_true", help="Open the timeline panel.")
    p.add_argument("--shareable", action="store_true", help="Make the windows capturable (for screenshots of the demo).")
    p.add_argument("--state", choices=("running", "paused", "idle"), default="running", help="State to end the demo in.")
    p.add_argument("--speed", type=float, default=1.0, help="Scale the scripted delays (e.g. 0.15 for a quick screenshot).")
    p.add_argument("--lang", choices=("auto", "zh", "en"), default="auto", help="UI language.")
    p.add_argument("--confirm", choices=("none", "countdown", "each"), default="none", help="End with a pending sensitive-action confirmation.")
    p.add_argument("--snapshot-cmd", default=None, help="Shell command run after the script (e.g. screencapture); {ids} = window ids.")
    args = p.parse_args(list(argv) if argv is not None else None)
    if not args.demo:
        p.error("pass --demo")

    from skydive.mac.i18n import set_lang

    set_lang(args.lang)
    status = check_macos_permissions(prompt=False)
    display = _select_display(status, args.display)

    class _NoBackend(MacAgentBackend):  # the demo never starts the core, so none of these run
        def connect(self, *a: Any, **k: Any) -> Dict[str, Any]:
            return {}

        def step_frame(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("demo")

        def verify_action(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("demo")

        def send_user_input(self, *a: Any, **k: Any) -> None:
            return None

        def report_action_result(self, *a: Any, **k: Any) -> None:
            return None

        def compact(self) -> None:
            return None

        def close(self) -> None:
            return None

    kit = _appkit_classes()
    AppKit = kit["AppKit"]
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    core = ConsoleCore(MacClientConfig(backend="ws"), _NoBackend(), runs_dir="/tmp/skyduplex-overlay-demo", display=display, log_fn=lambda m: None)
    overlay = OverlayController(display, show_hud=False, log_fn=lambda m: None)
    prefs = Path("/tmp/skyduplex-overlay-demo/prefs.json")
    ui = OverlayConsoleUI(core, target_display=display, overlay=overlay, theme=args.theme, prefs_file=prefs)
    ui.expanded = bool(args.expanded)
    overlay.create_windows()
    ui.build()
    if args.shareable:
        overlay.set_shareable(True)
        ui.set_shareable(True)

    def script() -> None:
        def on_main(fn: Callable[..., Any], *a: Any) -> Any:
            return OverlayController.call_on_main(fn, *a)

        core.state = "loading"
        time.sleep(1.2 * args.speed)
        core.goal = "Make a shopping list in Notes: milk, eggs, coffee"
        core.state = "running"
        core.current_run_dir = Path("/tmp/skyduplex-overlay-demo/run")
        on_main(lambda: (ui.timeline.user(core.goal or "", caption="New task"), ui.timeline.system("Task 1 started · Dry-run · recording")))
        for delay, rec in _demo_script(display):
            time.sleep(delay * args.speed)
            on_main(ui.feed_demo, rec)
        if args.state == "paused":
            core.gate.set_explicit(True)
        elif args.state == "idle":
            core.state = "idle"
            core.current_run_dir = None
            core.last_end_reason = "terminate"
            on_main(ui.timeline.end, "Task 1 finished · 9 ticks · open replay ›")
        if args.confirm != "none":
            from skydive.protocol.ir import ActionStep

            step = ActionStep(action_type="hotkey", params={"keys": ["cmd", "enter"]})
            secs = 3.0 if args.confirm == "countdown" else 0.0
            why = "presses Enter" if secs else "every action"
            pt = display.norm_to_logical_point(0.62, 0.55)
            threading.Thread(target=ui.confirm_action, args=(step, why, secs, pt), daemon=True).start()
            time.sleep(0.4)
        time.sleep(1.0)
        if args.snapshot_cmd:
            import subprocess

            ids = ",".join(str(i) for i in on_main(lambda: overlay.window_ids() + ui.window_ids()))
            subprocess.run(args.snapshot_cmd.format(ids=ids), shell=True, check=False)
        time.sleep(max(0.0, args.seconds))
        on_main(lambda: _stop_app(AppKit))

    threading.Thread(target=script, daemon=True).start()
    app.run()
    ui.close()
    overlay.close()
    return 0


__all__ = [
    "ORB",
    "OverlayConsoleUI",
    "OverlayFocus",
    "Toast",
    "ToastStack",
    "bar_frame",
    "bar_prefs",
    "cocoa_to_quartz",
    "load_prefs",
    "orb_pulse",
    "orb_state",
    "panel_frame",
    "save_prefs",
    "toast_for_card",
]


if __name__ == "__main__":
    raise SystemExit(main())
