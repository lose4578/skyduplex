"""AppKit window for the SkyDuplex console (see :mod:`skydive.mac.console` for the core).

Layout (top to bottom): a transparent title bar with the app name, Open-replay and the
Dry-run / Execute pill; a status pill (Running / Waiting N s / Paused · composing / Held /
Stopped) and small metrics; the goal; a "why paused / how to resume" banner when the agent is
held; a chat-like timeline of cards; and the input box with icon buttons and Send.

The timeline is a pure-Python :class:`Timeline` (headless-testable) drawn by one flipped
NSView. The window is dark translucent material (``NSVisualEffectView``), never shared with
screen capture (``NSWindowSharingNone`` + the capturer's process-window exclusion), and the
startup self-test paints calibration stripes over the whole window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from skydive.mac.console_stats import LiveStats, guard_chip, native_detail
from skydive.mac.fonts import ui_font
from skydive.mac.i18n import tr

if TYPE_CHECKING:  # pragma: no cover
    from skydive.mac.client import MacDesktopAgent, TickEvent, TickTelemetry
    from skydive.mac.console import ConsoleCore
    from skydive.mac.permissions import DisplayInfo


# ---------------------------------------------------------------------------
# Pure timeline model
# ---------------------------------------------------------------------------

ACTION_ICONS = {
    "click": "cursorarrow.click",
    "left_click": "cursorarrow.click",
    "double_click": "cursorarrow.click.2",
    "right_click": "cursorarrow.click",
    "move": "cursorarrow",
    "drag": "hand.draw",
    "scroll": "arrow.up.arrow.down",
    "type": "keyboard",
    "click_and_type": "keyboard",
    "key": "command",
    "hotkey": "command",
    "select": "character.cursor.ibeam",
    "terminate": "checkmark.circle",
    "refuse": "hand.raised",
    "zoom": "magnifyingglass",
    "zoom_click": "cursorarrow.click",
    "zoom_double_click": "cursorarrow.click.2",
    "zoom_right_click": "cursorarrow.click",
}

HOLD_TEXT = {
    "composing": "you were typing",
    "focused": "input box focused",
    "draft": "draft in the box",
    "paused": "paused",
    "input": "new message",
    "mouse": "mouse in use",
    "console has keyboard focus": "console had focus",
    "target under the console window": "under the console",
    "target under the console bar": "under the input bar",
}


def outcome_badge(outcome: Optional[str], guard: Optional[str], error: Optional[str] = None, hold: Optional[str] = None) -> Tuple[str, str]:
    """``(badge text, color key)`` for an action row."""
    if outcome == "executed":
        return "Executed", "ok"
    if outcome == "dry_run":
        return "Dry-run", "dry"
    if outcome == "terminate":
        return "Done", "ok"
    if outcome == "refuse":
        return "Refused", "bad"
    if outcome == "zoom":
        if guard == "zoom_depth_limit":
            return "Zoom skipped · depth limit", "held"
        if guard == "invalid_zoom_bbox":
            return "Zoom skipped · invalid region", "held"
        return "Zoom", "dry"
    if outcome == "declined":
        return "Declined", "bad"
    if outcome == "error":
        return "Failed", "bad"
    g = guard or ""
    if g == "rejected: target_changed":
        return "Skipped · screen changed", "held"
    if g == "rejected: invalid_action":
        return "Not executed · incomplete or invalid action", "bad"
    if g == "rejected: user_input_pending":
        why = HOLD_TEXT.get(hold or "", "")
        return (f"Held · {why}" if why else "Held"), "held"
    if g.startswith("blocked: ") and guard_chip(g)[1] == "held":
        return guard_chip(g)
    if error and error.startswith("blocked: "):
        reason = error[len("blocked: "):]
        if reason.startswith("paused"):
            reason = "paused"
        return f"Blocked · {HOLD_TEXT.get(reason, reason)}", "held"
    if outcome == "blocked":
        return "Blocked", "held"
    return (outcome or "—"), "muted"


def _k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


@dataclass
class Card:
    kind: str  # system | user | think | say | action | wait | note | end
    text: str = ""
    caption: str = ""
    tick: Optional[int] = None
    icon: str = ""
    badge: str = ""
    badge_key: str = ""
    meta: str = ""
    level: str = "info"  # note: info | warn
    collapsed: bool = True
    thumb: Any = None
    point_norm: Optional[Tuple[float, float]] = None
    # wait runs
    count: int = 0
    t0: Optional[float] = None
    t1: Optional[float] = None
    mono0: Optional[float] = None
    live: bool = False
    version: int = 0
    data: Dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.version += 1


class Timeline:
    """Chat-like transcript: user goal/hints (right bubbles), model think (collapsible) / say
    (bubbles) / actions (rows with outcome badges); consecutive waits collapse into one row."""

    def __init__(self, max_cards: int = 600, clock: Callable[[], float] = time.monotonic) -> None:
        self.cards: List[Card] = []
        self.max_cards = max_cards
        self.clock = clock
        self.changed = 0

    def _add(self, card: Card) -> Card:
        self.cards.append(card)
        if len(self.cards) > self.max_cards:
            del self.cards[: len(self.cards) - self.max_cards]
        self.changed += 1
        return card

    def _last(self) -> Optional[Card]:
        return self.cards[-1] if self.cards else None

    def _close_wait(self, t_end: Optional[float]) -> None:
        c = next((x for x in reversed(self.cards) if x.kind != "system"), None)
        if c is not None and c.kind == "wait" and c.live:
            c.live = False
            if t_end is not None:
                c.t1 = t_end
            c.touch()
            self.changed += 1

    def system(self, text: str) -> Card:
        self._close_wait(None)
        return self._add(Card("system", text))

    def clear(self) -> None:
        """Drop every card (the \"clear & new task\" button, ``/clear``)."""
        self.cards = []
        self.changed += 1

    def note(self, text: str, level: str = "info") -> Card:
        return self._add(Card("note", text, level=level))

    def user(self, text: str, caption: str = "") -> Card:
        self._close_wait(None)
        return self._add(Card("user", text, caption=caption))

    def delivered(self, text: str, t: float) -> None:
        for c in reversed(self.cards):
            if c.kind == "user" and c.text == text and c.data.get("pending"):
                c.data["pending"] = False
                c.caption = f"Delivered to the model · t={t:.1f} s"
                c.touch()
                self.changed += 1
                return

    def end(self, text: str) -> Card:
        self._close_wait(None)
        for c in self.cards:
            if c.kind == "wait" and c.live:
                c.live = False
                c.touch()
        return self._add(Card("end", text))

    def zoom_viewed(self, tick: Any, zoom_thumb: Any = None) -> Optional[Card]:
        """A zoom follow-up turn arrived: show the crop the model saw on the zoom card of that tick."""
        for c in reversed(self.cards):
            if c.kind == "action" and c.data.get("zoom") and c.tick == tick:
                if zoom_thumb is not None:
                    c.thumb = zoom_thumb
                    c.data.pop("nsimage", None)
                c.data["zoom_viewed"] = True
                if "viewed" not in c.meta:
                    c.meta = (c.meta + " · " if c.meta else "") + "viewed"
                c.touch()
                self.changed += 1
                return c
        return None

    def tick(self, rec: Dict[str, Any], *, thumb: Any = None, hold: Optional[str] = None, error: Optional[str] = None,
             zoom_thumb: Any = None) -> None:
        n = rec.get("tick")
        t = float(rec.get("t") or 0.0)
        mode = str(rec.get("mode") or "")
        if rec.get("zoom_bbox") is not None:
            self.zoom_viewed(n, zoom_thumb)
        if mode not in ("wait", "sleep"):
            self._close_wait(t)
        if rec.get("compacted"):
            self._add(Card("system", f"Context compacted → {_k(int(rec.get('kv_len') or 0))} tokens"))
        think = " ".join(str(rec.get("think") or "").split())
        if think:
            self._add(Card("think", think, tick=n, collapsed=False))
        if mode in ("wait", "sleep"):
            # the latest non-system card (a compaction note in between does not end a wait run)
            last = next((c for c in reversed(self.cards) if c.kind != "system"), None)
            if last is not None and last.kind == "wait" and last.live:
                last.count += 1
                last.t1 = t
                last.data["next_wait"] = rec.get("next_wait_sec")
                last.data["mode"] = mode
                last.touch()
                self.changed += 1
            else:
                self._add(Card("wait", tick=n, count=1, t0=t, t1=t, mono0=self.clock(), live=True,
                               data={"next_wait": rec.get("next_wait_sec"), "mode": mode}))
        elif mode == "act" or rec.get("action") is not None or rec.get("action_text"):
            a = rec.get("action") or {}
            txt = str(rec.get("action_text") or a.get("type") or "")
            if rec.get("action") is None and txt:
                txt += "  (unparseable)"
            badge, key = outcome_badge(rec.get("outcome"), rec.get("guard_status"), error, hold)
            atype = str(a.get("type") or "")
            data: Dict[str, Any] = {}
            if atype == "refuse":
                txt = str(a.get("label") or txt)  # show the model's reason, not refuse("...")
            elif atype == "zoom":
                data["zoom"] = True
                if a.get("norm_bbox"):
                    data["bbox_norm"] = [float(v) for v in a["norm_bbox"]]
            meta = [f"#{n}"]
            if detail := native_detail(rec):
                meta.append(detail)
            if a.get("after_zoom"):
                meta.append("after zoom")
            if rec.get("decode_ms"):
                meta.append(f"{float(rec['decode_ms']) / 1000:.1f} s")
            if rec.get("kv_len"):
                meta.append(f"kv {_k(int(rec['kv_len']))}")
            norm = a.get("norm") if atype != "zoom" else None
            self._add(Card("action", txt, tick=n, icon=ACTION_ICONS.get(atype, "sparkles"),
                           badge=badge, badge_key=key, meta=" · ".join(meta), thumb=thumb,
                           point_norm=(float(norm[0]), float(norm[1])) if norm else None, data=data))
        elif mode == "say" and rec.get("text"):
            self._add(Card("say", " ".join(str(rec["text"]).split()), tick=n))
        elif rec.get("text") and mode not in ("think",):
            self._add(Card("say", " ".join(str(rec["text"]).split()), tick=n, caption=mode))

    @staticmethod
    def wait_text(c: Card, now_mono: Optional[float] = None) -> str:
        if c.live and c.mono0 is not None and now_mono is not None:
            secs = max(0.0, now_mono - c.mono0)
            return f"Waiting for the screen to change… {secs:.0f} s"
        secs = max(0.0, (c.t1 or 0.0) - (c.t0 or 0.0))
        checks = f" · {c.count} checks" if c.count > 1 else ""
        if secs >= 10.0:
            return f"Waited {secs:.0f} s{checks}"
        return f"Waited {secs:.1f} s{checks}" if secs >= 0.1 else f"Waited briefly{checks}"


class InputHistory:
    """Shell-style history for the input box (Up / Down), persisted as a JSON list.

    ``prev(current)`` on the first Up saves ``current`` as the draft and returns the newest entry;
    ``next(current)`` walks forward and returns the saved draft after the newest entry. ``add``
    resets the cursor, drops consecutive duplicates and keeps the last ``limit`` entries."""

    def __init__(self, path: Optional[Any] = None, limit: int = 100) -> None:
        self.path = path
        self.limit = int(limit)
        self.items: List[str] = []
        self._pos: Optional[int] = None  # index into items while browsing, None = editing the draft
        self._draft = ""
        if path is not None:
            self._load()

    def _load(self) -> None:
        import json
        from pathlib import Path

        try:
            data = json.loads(Path(self.path).expanduser().read_text())
            if isinstance(data, list):
                self.items = [str(x) for x in data if isinstance(x, str) and x.strip()][-self.limit:]
        except Exception:
            self.items = []

    def _save(self) -> None:
        if self.path is None:
            return
        import json
        from pathlib import Path

        try:
            p = Path(self.path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.items[-self.limit:], ensure_ascii=False, indent=0))
            tmp.replace(p)
        except Exception:
            pass

    @property
    def browsing(self) -> bool:
        return self._pos is not None

    def add(self, text: str) -> None:
        text = (text or "").strip()
        self._pos = None
        self._draft = ""
        if not text:
            return
        if not self.items or self.items[-1] != text:
            self.items.append(text)
            del self.items[: max(0, len(self.items) - self.limit)]
            self._save()

    def prev(self, current: str) -> Optional[str]:
        if not self.items:
            return None
        if self._pos is None:
            self._draft = current
            self._pos = len(self.items) - 1
        elif self._pos > 0:
            self._pos -= 1
        else:
            return None  # already at the oldest entry
        return self.items[self._pos]

    def next(self, current: str) -> Optional[str]:
        if self._pos is None:
            return None
        if self._pos < len(self.items) - 1:
            self._pos += 1
            return self.items[self._pos]
        self._pos = None
        return self._draft

    def reset(self) -> None:
        self._pos = None
        self._draft = ""


def action_desc(step: Any) -> str:
    """Short text for an action awaiting confirmation: ``hotkey cmd+enter``, ``type “hi⏎”``."""
    t = str(getattr(step, "action_type", "") or "action")
    p = getattr(step, "params", {}) or {}
    if p.get("keys"):
        keys = p["keys"]
        return f"{t} {'+'.join(map(str, keys)) if isinstance(keys, (list, tuple)) else keys}"
    if p.get("key"):
        return f"{t} {p['key']}"
    if p.get("text"):
        txt = str(p["text"]).replace("\n", "⏎").replace("\r", "⏎")
        return f"{t} “{txt[:40]}{'…' if len(txt) > 40 else ''}”"
    name = getattr(step, "name", None)
    return f"{t} “{name}”" if name else t


def confirm_label(step: Any, why: str, seconds: float) -> str:
    """English label (translated at render time) for a pending confirmation."""
    tail = "Esc or click cancels" if seconds > 0 else "Enter allows · Esc cancels"
    return f"{action_desc(step)} · {why} — {tail}"


def history_path() -> Any:
    from pathlib import Path

    env = os.environ.get("SKYDUPLEX_INPUT_HISTORY")
    if env:
        return Path(env).expanduser()
    return Path("~/.config/skyduplex/input-history.json").expanduser()


def status_model(core: "ConsoleCore", *, compose_detail: str, wait_text: str, now: float,
                 voice: Tuple[str, str] = ("idle", "")) -> Tuple[str, str, str]:
    """``(pill text, color key, banner text)``. The banner says why the agent is held and how to resume.
    ``voice`` = ``(state, partial transcript)`` of :class:`skydive.mac.voice.VoiceInput`."""
    st = core.state
    sm = core.safety_monitor
    if st == "error":
        return "Error", "bad", f"{core.error or 'error'}"
    if st in ("starting", "selftest", "loading"):
        return {"starting": "Starting…", "selftest": "Checking capture…", "loading": "Loading model…"}[st], "muted", ""
    if st == "stopping":
        return "Stopping…", "bad", ""
    if st in ("closing", "closed"):
        return "Closing…", "muted", ""
    vstate, vtext = voice
    if vstate == "listening":
        return "Listening", "held", (f"“{vtext}” · Esc cancels" if vtext else "Speak now · Esc cancels")
    if vstate == "recognizing":
        return "Recognizing…", "held", (f"“{vtext}” · Esc cancels" if vtext else "Recognizing what you said · Esc cancels")
    if st != "running":
        reason = core.last_end_reason or ""
        if reason:
            return {"terminate": "Done", "sleep": "Done", "refuse": "Refused"}.get(reason, "Stopped"), ("bad" if reason == "refuse" else "muted"), ""
        return "Idle", "muted", ""
    if getattr(core.agent, "is_sleeping", False):
        return "Done · Sleeping", "ok", "Task complete — sleeping at 0 FPS. Type a follow-up task to wake, or click Stop."
    gate = core.gate
    if gate.paused and gate.reason == "composing":
        if compose_detail == "draft":
            return "Paused · draft", "held", "Paused: unsent text in the box. Enter sends it · Esc resumes now · auto-resumes in {left} s."
        if compose_detail == "focused":
            return "Paused · composing", "held", "Paused while the input box is focused. Type a hint and press Enter · Esc resumes · resumes in {left} s if you don't type."
        return "Paused · composing", "held", "Paused while you type. Enter sends it to the model · Esc resumes without sending."
    if gate.paused:
        return "Paused", "held", "Paused by you. Click ▶ (Resume) or type /go to continue."
    if sm.mouse_recent(now):
        return "Held · mouse", "held", "Held: you moved the mouse on the agent's screen. Resumes as soon as the mouse is still."
    hold = core.controller.last_hold
    if hold is not None and now - hold[0] < 4.0 and hold[1] == "console has keyboard focus":
        return "Held · console focus", "held", "Typing held: the console has keyboard focus. Click the app the agent works in, or press Esc."
    if wait_text:
        return wait_text, "wait", ""
    return "Running", "ok", ""


# ---------------------------------------------------------------------------
# AppKit
# ---------------------------------------------------------------------------

_CLASSES: Optional[Dict[str, Any]] = None

# RGB (0..1)
PALETTE: Dict[str, Tuple[float, float, float]] = {
    "ok": (0.27, 0.84, 0.50),
    "dry": (0.42, 0.68, 1.00),
    "held": (1.00, 0.72, 0.30),
    "bad": (1.00, 0.42, 0.38),
    "wait": (0.45, 0.72, 1.00),
    "muted": (0.62, 0.64, 0.68),
    "accent": (0.04, 0.52, 1.00),
    "exec": (0.96, 0.40, 0.22),
}
# Darker variants for the light ink theme (text and badges on light glass).
PALETTE_LIGHT: Dict[str, Tuple[float, float, float]] = {
    "ok": (0.10, 0.60, 0.30),
    "dry": (0.13, 0.45, 0.90),
    "held": (0.82, 0.48, 0.00),
    "bad": (0.86, 0.22, 0.20),
    "wait": (0.16, 0.46, 0.88),
    "muted": (0.42, 0.44, 0.48),
    "accent": (0.04, 0.48, 0.98),
    "exec": (0.90, 0.33, 0.12),
}
# "dark": light ink on dark glass (the split console always). "light": dark ink on light glass;
# ``white(w, a)`` then means "foreground ink of strength w", so painters work in both themes.
_INK = {"theme": "dark"}


def set_ink_theme(theme: str) -> None:
    _INK["theme"] = "light" if theme == "light" else "dark"


def ink_theme() -> str:
    return _INK["theme"]


def _classes() -> Dict[str, Any]:
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    import AppKit  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    from skydive.mac.visualizer import _appkit_classes

    kit = _appkit_classes()

    def col(key: str, a: float = 1.0) -> Any:
        pal = PALETTE_LIGHT if _INK["theme"] == "light" else PALETTE
        r, g, b = pal.get(key, pal["muted"])
        return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(r, g, b, a)

    def white(w: float, a: float = 1.0) -> Any:
        if _INK["theme"] == "light":
            return AppKit.NSColor.colorWithWhite_alpha_(max(0.0, 1.0 - 0.9 * w), a)
        return AppKit.NSColor.colorWithWhite_alpha_(w, a)

    def on_accent(a: float = 1.0) -> Any:
        """Text on a solid accent / status fill: white in both themes."""
        return AppKit.NSColor.colorWithWhite_alpha_(1.0, a)

    def sf(size: float, weight: str = "regular", mono: bool = False) -> Any:
        return ui_font(size, weight, mono=mono, AppKit=AppKit)

    def attr(text: str, font: Any, color: Any, *, wrap: bool = True, align: int = 0, line: float = 0.0) -> Any:
        text = tr(text)  # UI strings are English in code; rendered in the --lang language
        para = AppKit.NSMutableParagraphStyle.alloc().init()
        para.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping if wrap else AppKit.NSLineBreakByTruncatingTail)
        para.setAlignment_(align)
        if line:
            para.setLineSpacing_(line)
        return AppKit.NSAttributedString.alloc().initWithString_attributes_(
            text, {AppKit.NSFontAttributeName: font, AppKit.NSForegroundColorAttributeName: color, AppKit.NSParagraphStyleAttributeName: para}
        )

    OPTS = AppKit.NSStringDrawingUsesLineFragmentOrigin | AppKit.NSStringDrawingUsesFontLeading

    def measure(s: Any, width: float) -> Tuple[float, float]:
        r = s.boundingRectWithSize_options_((max(1.0, width), 1.0e6), OPTS)
        return (float(r.size.width) + 1.0, float(r.size.height) + 1.0)

    def draw(s: Any, rect: Tuple[float, float, float, float]) -> None:
        s.drawWithRect_options_(((rect[0], rect[1]), (rect[2], rect[3])), OPTS | AppKit.NSStringDrawingTruncatesLastVisibleLine)

    def rrect(rect: Tuple[float, float, float, float], radius: float, fill: Any = None, stroke: Any = None, width: float = 1.0) -> None:
        x, y, w, h = rect
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x, y), (w, h)), radius, radius)
        if fill is not None:
            fill.setFill()
            path.fill()
        if stroke is not None:
            stroke.setStroke()
            path.setLineWidth_(width)
            path.stroke()

    _sym_cache: Dict[Tuple[str, float, str, float], Any] = {}

    def symbol(name: str, size: float, color: Any, weight: str = "regular", palette: Any = None) -> Any:
        """SF Symbol tinted hierarchically with ``color`` (or with explicit ``palette`` colours per layer)."""
        key = (name, size, str(color), {"regular": 0, "medium": 1, "semibold": 2, "bold": 3}[weight], str(palette))
        img = _sym_cache.get(key)
        if img is None:
            base = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
            if base is None:
                base = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_("circle", None)
            wt = {"regular": AppKit.NSFontWeightRegular, "medium": AppKit.NSFontWeightMedium,
                  "semibold": AppKit.NSFontWeightSemibold, "bold": AppKit.NSFontWeightBold}[weight]
            conf = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(size, wt)
            try:
                tint = (AppKit.NSImageSymbolConfiguration.configurationWithPaletteColors_(list(palette)) if palette
                        else AppKit.NSImageSymbolConfiguration.configurationWithHierarchicalColor_(color))
                conf = conf.configurationByApplyingConfiguration_(tint)
            except Exception:
                pass
            img = base.imageWithSymbolConfiguration_(conf) or base
            _sym_cache[key] = img
        return img

    def draw_image(img: Any, rect: Tuple[float, float, float, float], alpha: float = 1.0) -> None:
        x, y, w, h = rect
        img.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(((x, y), (w, h)), AppKit.NSZeroRect, AppKit.NSCompositingOperationSourceOver, alpha, True, None)

    def draw_symbol(name: str, size: float, color: Any, center: Tuple[float, float], weight: str = "regular", palette: Any = None) -> None:
        img = symbol(name, size, color, weight, palette)
        s = img.size()
        draw_image(img, (center[0] - s.width / 2.0, center[1] - s.height / 2.0, s.width, s.height))

    class SkyFlippedView(AppKit.NSView):  # type: ignore[misc]
        def isFlipped(self) -> bool:
            return True

    class SkyPainterView(AppKit.NSView):  # type: ignore[misc]
        """Flipped view that delegates drawing / clicks to Python callables."""

        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(SkyPainterView, self).initWithFrame_(frame)
            if self is None:
                return None
            self.painter = None
            self.on_click = None
            return self

        def isFlipped(self) -> bool:
            return True

        def acceptsFirstMouse_(self, _e: Any) -> bool:
            return True

        def drawRect_(self, rect: Any) -> None:
            if self.painter is not None:
                try:
                    self.painter(self, rect)
                except Exception as exc:  # never let drawing kill the app
                    print(f"[console] draw error: {exc!r}", flush=True)

        def mouseDown_(self, event: Any) -> None:
            if self.on_click is not None:
                p = self.convertPoint_fromView_(event.locationInWindow(), None)
                try:
                    self.on_click(float(p.x), float(p.y))
                except Exception as exc:
                    print(f"[console] click error: {exc!r}", flush=True)
            else:
                objc.super(SkyPainterView, self).mouseDown_(event)

    class SkyConsoleInput(AppKit.NSTextField):  # type: ignore[misc]
        def becomeFirstResponder(self) -> bool:
            ok = objc.super(SkyConsoleInput, self).becomeFirstResponder()
            cb = getattr(self, "on_focus", None)
            if ok and cb is not None:
                cb()
            return ok

    class SkyConsoleTarget(AppKit.NSObject):  # type: ignore[misc]
        """Target/action + delegate trampoline into the Python ConsoleUI."""

        def send_(self, _sender: Any) -> None:
            self.ui.on_send()

        def pauseResume_(self, _sender: Any) -> None:
            self.ui.on_pause_resume()

        def stopTask_(self, _sender: Any) -> None:
            self.ui.on_stop()

        def newTask_(self, _sender: Any) -> None:
            self.ui.on_new_task()

        def openReplay_(self, _sender: Any) -> None:
            self.ui.on_open_replay()

        def quitConsole_(self, _sender: Any) -> None:
            self.ui.core.quit()

        def controlTextDidChange_(self, _note: Any) -> None:
            self.ui.on_text_changed()

        def control_textView_doCommandBySelector_(self, _control: Any, tv: Any, sel: Any) -> bool:
            name = str(sel)
            if name == "cancelOperation:":
                self.ui.on_escape()
                return True
            if name in ("moveUp:", "moveDown:"):
                try:
                    if tv is not None and tv.hasMarkedText():
                        return False  # IME candidate navigation
                except Exception:
                    pass
                return bool(self.ui.on_history(-1 if name == "moveUp:" else 1))
            return False

        def clearNewTask_(self, _sender: Any) -> None:
            self.ui.on_new_task()

        def windowShouldClose_(self, _win: Any) -> bool:
            self.ui.core.quit()
            return False

        def windowDidResize_(self, _note: Any) -> None:
            self.ui.layout()

    class SkyConsoleWindow(AppKit.NSWindow):  # type: ignore[misc]
        def constrainFrameRect_toScreen_(self, rect: Any, _screen: Any) -> Any:
            # Keep the console where we put it (on the console display); AppKit would otherwise
            # pull it onto the main (= agent's) screen at launch or when a display sleeps.
            return rect

        def canBecomeKeyWindow(self) -> bool:
            return True

    class SkyStripeView(AppKit.NSView):  # type: ignore[misc]
        def drawRect_(self, _r: Any) -> None:
            b = self.bounds()
            kit["paint_stripes"](((0.0, 0.0), (b.size.width, b.size.height)))

    _CLASSES = {
        "AppKit": AppKit, "kit": kit, "col": col, "white": white, "on_accent": on_accent, "sf": sf, "attr": attr, "measure": measure,
        "draw": draw, "rrect": rrect, "symbol": symbol, "draw_image": draw_image, "draw_symbol": draw_symbol,
        "Flipped": SkyFlippedView, "Painter": SkyPainterView, "Input": SkyConsoleInput, "Target": SkyConsoleTarget,
        "Window": SkyConsoleWindow, "Stripes": SkyStripeView,
    }
    return _CLASSES


class FocusKeeper:
    """Gives keyboard focus back to the app the agent works in (main thread).

    Prefers the owner of the frontmost normal window on the target display (what the model
    sees on top), else the last other app that was active."""

    def __init__(self, AppKit: Any, target_display: "DisplayInfo") -> None:
        self.AppKit = AppKit
        self.target = target_display
        self.pid = os.getpid()
        self.prev_app: Any = None
        ws = AppKit.NSWorkspace.sharedWorkspace()
        fa = ws.frontmostApplication()
        if fa is not None and int(fa.processIdentifier()) != self.pid:
            self.prev_app = fa
        self._obs = ws.notificationCenter().addObserverForName_object_queue_usingBlock_(
            AppKit.NSWorkspaceDidActivateApplicationNotification, None, AppKit.NSOperationQueue.mainQueue(), self._on_activate
        )
        self.last_handback: Optional[Tuple[float, str, bool]] = None  # (monotonic, app name, ok)

    def _on_activate(self, note: Any) -> None:
        try:
            app = note.userInfo().objectForKey_(self.AppKit.NSWorkspaceApplicationKey)
            if app is not None and int(app.processIdentifier()) != self.pid:
                self.prev_app = app
        except Exception:
            pass

    @staticmethod
    def console_active() -> bool:
        import AppKit  # type: ignore[import-not-found]

        return bool(AppKit.NSRunningApplication.currentApplication().isActive())

    def target_app(self) -> Any:
        AppKit = self.AppKit
        try:
            import Quartz  # type: ignore[import-not-found]

            infos = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements, Quartz.kCGNullWindowID
            ) or []
            d = self.target
            for info in infos:
                if int(info.get("kCGWindowLayer", 1)) != 0:
                    continue
                pid = int(info.get("kCGWindowOwnerPID", 0))
                if pid == self.pid or pid <= 0:
                    continue
                b = info.get("kCGWindowBounds") or {}
                x, y, w, h = float(b.get("X", 0)), float(b.get("Y", 0)), float(b.get("Width", 0)), float(b.get("Height", 0))
                if w < 40 or h < 40:
                    continue
                cx, cy = x + w / 2.0, y + h / 2.0
                if d.origin_x_pt <= cx <= d.origin_x_pt + d.width_pt and d.origin_y_pt <= cy <= d.origin_y_pt + d.height_pt:
                    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                    if app is not None:
                        return app
        except Exception:
            pass
        app = self.prev_app
        if app is not None and not app.isTerminated():
            return app
        return None

    def hand_back(self) -> bool:
        """Main thread. Returns True once the console is (being) deactivated."""
        AppKit = self.AppKit
        nsapp = AppKit.NSApplication.sharedApplication()
        if not nsapp.isActive():
            return True
        app = self.target_app()
        ok = False
        name = "another app"
        if app is not None:
            name = str(app.localizedName() or name)
            try:
                if nsapp.respondsToSelector_("yieldActivationToApplication:"):
                    nsapp.yieldActivationToApplication_(app)
                if app.respondsToSelector_("activateFromApplication:options:"):
                    ok = bool(app.activateFromApplication_options_(AppKit.NSRunningApplication.currentApplication(), 0))
                if not ok:
                    ok = bool(app.activateWithOptions_(0))
            except Exception:
                ok = False
        if not ok:
            nsapp.deactivate()
        self.last_handback = (time.monotonic(), name, ok)
        return ok

    def close(self) -> None:
        if self._obs is not None:
            self.AppKit.NSWorkspace.sharedWorkspace().notificationCenter().removeObserver_(self._obs)
            self._obs = None


def _thumb_from_frame(frame: Any, width: int = 176, bbox: Optional[Sequence[float]] = None) -> Optional[bytes]:
    """JPEG bytes of a small thumbnail of the frame the model saw (worker thread).

    ``bbox`` (normalized x1, y1, x2, y2) outlines a zoom region on the thumbnail."""
    try:
        w, h = frame.size
        th = max(1, int(round(h * width / float(w))))
        img = frame.convert("RGB").resize((width, th))
        if bbox is not None and len(bbox) == 4:
            from PIL import ImageDraw

            x1, y1, x2, y2 = (float(v) for v in bbox)
            ImageDraw.Draw(img).rectangle((x1 * width, y1 * th, x2 * width, y2 * th), outline=(90, 217, 250), width=2)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=72)
        return buf.getvalue()
    except Exception:
        return None


class ConsoleUI:
    """The console window (main thread only, except the observer hooks which marshal)."""

    SIZE = (500.0, 780.0)
    PAD = 16.0
    INPUT_H = 92.0

    def __init__(self, core: "ConsoleCore", *, console_display: "DisplayInfo", target_display: "DisplayInfo", overlay: Any = None) -> None:
        self.core = core
        self.console_display = console_display
        self.target_display = target_display
        self.overlay = overlay
        self.c = _classes()
        self.AppKit = self.c["AppKit"]
        self.window: Any = None
        self.timeline = Timeline()
        self.history = InputHistory(history_path())
        self._approval: Optional[Dict[str, Any]] = None  # pending sensitive-action confirmation
        self._esc_released = False
        self._last_edit_s: Optional[float] = None
        self._focus_since_s: Optional[float] = None
        self._compose_detail = ""
        self._new_task_mode = False
        self.voice: Any = None  # skydive.mac.voice.VoiceInput, set up by ConsoleExtras when a voice hotkey is on
        self._voice: Tuple[str, str] = ("idle", "")
        self._metrics = ""
        self._console_rect_q: Optional[Tuple[float, float, float, float]] = None
        self._app_active = False
        self._timer: Any = None
        self._monitors: List[Any] = []
        self._moved_warned = False
        self._wait_since: Optional[float] = None
        self._next_check: Optional[float] = None
        self._status: Tuple[str, str, str] = ("", "", "")
        self._layout_cache: Dict[int, Tuple[int, float, float]] = {}
        self._frames: List[Tuple[float, float, float, float]] = []
        self._doc_h = 0.0
        self._laid_changed = -1
        self._laid_width = -1.0
        self.focus: Optional[FocusKeeper] = None
        self.stats = LiveStats()

    # -- construction ----------------------------------------------------------------

    def _icon_button(self, symbol: str, tip: str, action: str, size: float = 15.0) -> Any:
        AppKit = self.AppKit
        b = AppKit.NSButton.alloc().initWithFrame_(((0.0, 0.0), (28.0, 28.0)))
        b.setBordered_(False)
        b.setImagePosition_(AppKit.NSImageOnly)
        b.setImage_(self.c["symbol"](symbol, size, self.c["white"](0.78), "medium"))
        b.setToolTip_(tr(tip))
        self.__dict__.setdefault("_tips", {})[id(b)] = (b, tip)
        b.setTarget_(self.target)
        b.setAction_(action)
        return b

    def _set_icon(self, button: Any, symbol: str, size: float = 15.0, color: Any = None, tip: Optional[str] = None, palette: Any = None) -> None:
        key = (symbol, size, str(color), tip, str(palette))
        cache = self.__dict__.setdefault("_icon_state", {})
        if cache.get(id(button)) == key:
            return
        cache[id(button)] = key
        button.setImage_(self.c["symbol"](symbol, size, color or self.c["white"](0.78), "medium", palette))
        if tip:
            button.setToolTip_(tr(tip))
            self.__dict__.setdefault("_tips", {})[id(button)] = (button, tip)

    def build(self) -> None:
        AppKit = self.AppKit
        c = self.c
        self.target = c["Target"].alloc().init()
        self.target.ui = self
        frame = self._home_rect()
        style = (AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable | AppKit.NSWindowStyleMaskMiniaturizable
                 | AppKit.NSWindowStyleMaskResizable | AppKit.NSWindowStyleMaskFullSizeContentView)
        win = c["Window"].alloc().initWithContentRect_styleMask_backing_defer_(frame, style, AppKit.NSBackingStoreBuffered, False)
        win.setReleasedWhenClosed_(False)
        win.setTitle_("SkyDuplex")
        win.setTitlebarAppearsTransparent_(True)
        win.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        win.setMovableByWindowBackground_(True)
        win.setOpaque_(False)
        win.setBackgroundColor_(AppKit.NSColor.clearColor())
        win.setHasShadow_(True)
        win.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        win.setLevel_(AppKit.NSFloatingWindowLevel)
        win.setSharingType_(AppKit.NSWindowSharingNone)  # never in screen capture
        win.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary)
        win.setMinSize_((420.0, 520.0))
        win.setDelegate_(self.target)
        self.window = win

        fx = AppKit.NSVisualEffectView.alloc().initWithFrame_(((0.0, 0.0), frame[1]))
        fx.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        fx.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        fx.setState_(AppKit.NSVisualEffectStateActive)
        win.setContentView_(fx)
        root = c["Painter"].alloc().initWithFrame_(fx.bounds())
        root.painter = self._paint_root  # dark tint keeps text legible over bright desktops
        root.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        fx.addSubview_(root)
        self.root = root

        P = c["Painter"]
        self.header = P.alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        self.header.painter = self._paint_header
        self.header.on_click = self._on_header_click
        root.addSubview_(self.header)
        self.replay_btn = self._icon_button("play.rectangle", "Open the replay of the current / last task", "openReplay:", 14.0)
        root.addSubview_(self.replay_btn)

        sv = AppKit.NSScrollView.alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        sv.setDrawsBackground_(False)
        sv.setHasVerticalScroller_(True)
        sv.setAutohidesScrollers_(True)
        sv.setScrollerStyle_(AppKit.NSScrollerStyleOverlay)
        sv.setBorderType_(AppKit.NSNoBorder)
        sv.contentView().setDrawsBackground_(False)
        doc = P.alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        doc.painter = self._paint_timeline
        doc.on_click = self._on_timeline_click
        sv.setDocumentView_(doc)
        root.addSubview_(sv)
        self.scroll, self.doc = sv, doc

        self.box = P.alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        self.box.painter = self._paint_box
        root.addSubview_(self.box)
        inp = c["Input"].alloc().initWithFrame_(((0.0, 0.0), (10.0, 24.0)))
        inp.setBezeled_(False)
        inp.setBordered_(False)
        inp.setDrawsBackground_(False)
        inp.setFocusRingType_(AppKit.NSFocusRingTypeNone)
        inp.setFont_(c["sf"](14.0))
        inp.setTextColor_(c["white"](0.95))
        inp.cell().setWraps_(False)
        inp.cell().setScrollable_(True)
        inp.setTarget_(self.target)
        inp.setAction_("send:")
        inp.setDelegate_(self.target)
        inp.on_focus = self.on_input_focus
        root.addSubview_(inp)
        self.input = inp
        self._set_placeholder("Describe a task for the agent…")
        self.pause_btn = self._icon_button("pause.fill", "Pause the agent (/pause)", "pauseResume:")
        self.stop_btn = self._icon_button("stop.fill", "Stop the task (Esc Esc, /stop)", "stopTask:")
        self.new_btn = self._icon_button("square.and.pencil", "Clear the history and start a new task", "newTask:")
        for b in (self.pause_btn, self.stop_btn, self.new_btn):
            root.addSubview_(b)
        self.send_btn = self._icon_button("arrow.up.circle.fill", "Send (Enter)", "send:", 24.0)
        root.addSubview_(self.send_btn)
        self.hint = P.alloc().initWithFrame_(((0.0, 0.0), (10.0, 10.0)))
        self.hint.painter = self._paint_hint
        root.addSubview_(self.hint)

        self.stripes = c["Stripes"].alloc().initWithFrame_(fx.bounds())
        self.stripes.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        self.stripes.setHidden_(True)
        fx.addSubview_(self.stripes)

        self.focus = FocusKeeper(AppKit, self.target_display)
        self._build_menu()
        self.layout()
        win.makeKeyAndOrderFront_(None)
        win.makeFirstResponder_(self.input)
        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.05, True, self._on_timer)
        self.timeline.system("Type a goal and press Enter to start · Dry-run by default")
        self.timeline.system("While a task runs, typing pauses the agent · Enter sends · Esc resumes · Esc Esc stops")
        self.refresh(force=True)

    def _set_placeholder(self, text: str) -> None:
        c = self.c
        self._placeholder_text = text
        self.input.setPlaceholderAttributedString_(c["attr"](text, c["sf"](14.0), c["white"](0.42), wrap=False))

    def _home_rect(self) -> Any:
        """Content rect near the top-right of the console display's visible area."""
        from skydive.mac.visualizer import _cocoa_frame, _screen_for_display

        AppKit = self.AppKit
        scr = _screen_for_display(AppKit, self.console_display)
        if scr is not None:
            vf = scr.visibleFrame()
            vx, vy, vw, vh = vf.origin.x, vf.origin.y, vf.size.width, vf.size.height
        else:
            (vx, vy), (vw, vh) = _cocoa_frame(AppKit, self.console_display)
        W = min(self.SIZE[0], vw - 40.0)
        H = min(self.SIZE[1], vh - 60.0)
        return ((vx + vw - W - 24.0, vy + vh - H - 24.0), (W, H))

    def place(self) -> None:
        """(Re)put the window on the console display once the app has finished launching."""
        if self.window is not None:
            fr = self.window.frameRectForContentRect_(self._home_rect())
            self.window.setFrame_display_(fr, True)
            self.window.orderOut_(None)
            self.window.orderFrontRegardless()
            self.layout()

    def _build_menu(self) -> None:
        AppKit = self.AppKit
        bar = AppKit.NSMenu.alloc().init()
        app_item = AppKit.NSMenuItem.alloc().init()
        bar.addItem_(app_item)
        app_menu = AppKit.NSMenu.alloc().init()
        q = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(tr("Quit SkyDuplex Console"), "quitConsole:", "q")
        q.setTarget_(self.target)
        app_menu.addItem_(q)
        app_item.setSubmenu_(app_menu)
        edit_item = AppKit.NSMenuItem.alloc().init()
        bar.addItem_(edit_item)
        edit = AppKit.NSMenu.alloc().initWithTitle_(tr("Edit"))
        for title, sel, key in (("Undo", "undo:", "z"), ("Cut", "cut:", "x"), ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")):
            edit.addItem_(AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(tr(title), sel, key))
        edit_item.setSubmenu_(edit)
        AppKit.NSApplication.sharedApplication().setMainMenu_(bar)

    # -- layout --------------------------------------------------------------------------

    def _header_height(self, W: float) -> float:
        c = self.c
        goal = self.core.goal or "No task yet"
        gh = min(c["measure"](c["attr"](goal, c["sf"](14.0, "semibold"), c["white"](1.0), line=2.0), W - 2 * self.PAD)[1], 44.0)
        h = 30.0 + 32.0 + 18.0 + gh + 10.0
        banner = self._status[2]
        if banner:
            bh = c["measure"](c["attr"](banner, c["sf"](12.0, "medium"), c["white"](1.0)), W - 2 * self.PAD - 44.0)[1]
            h += max(34.0, bh + 16.0) + 10.0
        return h

    def layout(self) -> None:
        if self.window is None:
            return
        b = self.root.bounds()
        W, H = float(b.size.width), float(b.size.height)
        P = self.PAD
        hh = self._header_height(W)
        self.header.setFrame_(((0.0, 0.0), (W, hh)))
        self.replay_btn.setFrame_(((W - P - 28.0 - self._mode_pill_w() - 8.0, 4.0), (28.0, 24.0)))
        ib = H - P - self.INPUT_H
        self.box.setFrame_(((P, ib), (W - 2 * P, self.INPUT_H)))
        self.input.setFrame_(((P + 14.0, ib + 14.0), (W - 2 * P - 28.0, 22.0)))
        by = ib + self.INPUT_H - 38.0
        for i, btn in enumerate((self.pause_btn, self.stop_btn, self.new_btn)):
            btn.setFrame_(((P + 8.0 + i * 32.0, by), (28.0, 28.0)))
        self.hint.setFrame_(((P + 8.0 + 3 * 32.0 + 4.0, by), (W - 2 * P - 150.0, 28.0)))
        self.send_btn.setFrame_(((W - P - 40.0, by - 2.0), (32.0, 32.0)))
        stick = self._at_bottom()
        self.scroll.setFrame_(((0.0, hh), (W, max(40.0, ib - hh - 8.0))))
        self.header.setNeedsDisplay_(True)
        self.box.setNeedsDisplay_(True)
        self._relayout_timeline(force=True, stick=stick)

    def _at_bottom(self) -> bool:
        cb = self.scroll.contentView().bounds()
        return cb.origin.y + cb.size.height >= self._doc_h - 40.0

    def _mode_pill_w(self) -> float:
        return 92.0

    # -- timeline drawing ---------------------------------------------------------------

    def _card_size(self, card: Card, width: float) -> float:
        """Height of a card for the doc width (cached by card version)."""
        cached = self._layout_cache.get(id(card))
        if cached is not None and cached[0] == card.version and cached[1] == width:
            return cached[2]
        c = self.c
        m = c["measure"]
        inner = width - 2 * self.PAD
        bubble = inner * 0.84
        k = card.kind
        if k == "user":
            h = m(c["attr"](card.text, c["sf"](13.0), c["white"](1.0), line=2.0), bubble - 24.0)[1] + 18.0
            h += 16.0 if card.caption else 0.0
        elif k == "say":
            h = m(c["attr"](card.text, c["sf"](13.0), c["white"](1.0), line=2.0), bubble - 24.0)[1] + 18.0
        elif k == "think":
            if card.collapsed:
                h = 32.0
            else:
                h = 30.0 + m(c["attr"](card.text, c["sf"](12.0), c["white"](1.0), line=2.0), inner - 24.0)[1] + 10.0
        elif k == "action":
            th = 44.0 if card.thumb is not None else 0.0
            tw = inner - 12.0 - 30.0 - 10.0 - (th * 16 / 9 + 10.0 if th else 0.0) - 8.0
            title_h = m(c["attr"](card.text, c["sf"](12.0, mono=True), c["white"](1.0)), tw)[1]
            h = max(title_h + 30.0, th + 16.0, 50.0)
        elif k == "note":
            h = m(c["attr"](card.text, c["sf"](12.0), c["white"](1.0)), inner - 40.0)[1] + 14.0
        else:  # system / end / wait
            h = 22.0 if k != "end" else 34.0
        self._layout_cache[id(card)] = (card.version, width, h)
        return h

    def _relayout_timeline(self, force: bool = False, stick: Optional[bool] = None) -> None:
        if self.window is None:
            return
        clip = self.scroll.contentView()
        cb = clip.bounds()
        width = float(cb.size.width)
        if not force and self._laid_changed == self.timeline.changed and self._laid_width == width:
            return
        at_bottom = self._at_bottom() if stick is None else stick
        y = 10.0
        frames = []
        for card in self.timeline.cards:
            h = self._card_size(card, width)
            gap = 12.0 if card.kind in ("user", "end") else 8.0
            frames.append((0.0, y, width, h))
            y += h + gap
        self._frames = frames
        self._doc_h = max(y + 6.0, float(cb.size.height))
        self.doc.setFrame_(((0.0, 0.0), (width, self._doc_h)))
        self._laid_changed = self.timeline.changed
        self._laid_width = width
        if at_bottom:
            clip.scrollToPoint_((0.0, max(0.0, self._doc_h - cb.size.height)))
            self.scroll.reflectScrolledClipView_(clip)
        self.doc.setNeedsDisplay_(True)

    def _paint_timeline(self, view: Any, rect: Any) -> None:
        c = self.c
        white, col, attr, draw, rrect, sf = c["white"], c["col"], c["attr"], c["draw"], c["rrect"], c["sf"]
        ry0, ry1 = float(rect.origin.y), float(rect.origin.y + rect.size.height)
        P = self.PAD
        now = time.monotonic()
        for card, (x, y, w, h) in zip(self.timeline.cards, self._frames):
            if y + h < ry0 or y > ry1:
                continue
            inner = w - 2 * P
            bubble = inner * 0.84
            k = card.kind
            if k == "user":
                s = attr(card.text, sf(13.0), c["on_accent"](1.0), line=2.0)
                tw, th = c["measure"](s, bubble - 24.0)
                bw = min(bubble, tw + 24.0)
                bx = x + w - P - bw
                rrect((bx, y, bw, th + 16.0), 14.0, fill=col("accent", 0.92))
                draw(s, (bx + 12.0, y + 8.0, bw - 24.0, th))
                if card.caption:
                    cs = attr(card.caption, sf(10.5), white(0.48), wrap=False, align=2)
                    draw(cs, (x + P, y + th + 20.0, inner, 14.0))
            elif k == "say":
                s = attr(card.text, sf(13.0), white(0.94), line=2.0)
                tw, th = c["measure"](s, bubble - 24.0)
                bw = min(bubble, tw + 24.0)
                rrect((x + P, y, bw, th + 16.0), 14.0, fill=white(1.0, 0.09), stroke=white(1.0, 0.07))
                draw(s, (x + P + 12.0, y + 8.0, bw - 24.0, th))
            elif k == "think":
                rrect((x + P, y, inner, h), 10.0, fill=white(1.0, 0.035), stroke=white(1.0, 0.06))
                c["draw_symbol"]("chevron.right" if card.collapsed else "chevron.down", 9.0, white(0.5), (x + P + 14.0, y + 16.0), "semibold")
                draw(attr("Thinking", sf(11.5, "semibold"), white(0.55), wrap=False), (x + P + 26.0, y + 8.0, 70.0, 16.0))
                if card.collapsed:
                    draw(attr(card.text, sf(12.0), white(0.42), wrap=False), (x + P + 92.0, y + 8.0, inner - 104.0, 16.0))
                else:
                    s = attr(card.text, sf(12.0), white(0.62), line=2.0)
                    draw(s, (x + P + 12.0, y + 28.0, inner - 24.0, h - 34.0))
            elif k == "action":
                key = card.badge_key or "muted"
                rrect((x + P, y, inner, h), 12.0, fill=white(1.0, 0.045), stroke=white(1.0, 0.06))
                cy = y + h / 2.0
                rrect((x + P + 10.0, cy - 15.0, 30.0, 30.0), 15.0, fill=col(key, 0.16))
                c["draw_symbol"](card.icon or "sparkles", 14.0, col(key, 1.0), (x + P + 25.0, cy), "semibold", palette=(col(key, 1.0), col(key, 0.8)))
                th = 44.0 if card.thumb is not None else 0.0
                tw_img = th * 16 / 9 if th else 0.0
                tx = x + P + 50.0
                tw = inner - 50.0 - (tw_img + 12.0 if th else 0.0) - 8.0
                ts = attr(card.text, sf(12.0, mono=True), white(0.93))
                tth = c["measure"](ts, tw)[1]
                top = y + (h - (tth + 22.0)) / 2.0
                draw(ts, (tx, top, tw, tth))
                bs = attr(card.badge, sf(10.5, "semibold"), col(key, 1.0), wrap=False)
                bw = min(c["measure"](bs, 400.0)[0] + 14.0, tw)
                by = top + tth + 4.0
                rrect((tx, by, bw, 17.0), 8.5, fill=col(key, 0.16))
                draw(bs, (tx + 7.0, by + 1.5, bw - 12.0, 14.0))
                draw(attr(card.meta, sf(10.5), white(0.40), wrap=False), (tx + bw + 8.0, by + 1.5, max(10.0, tw - bw - 8.0), 14.0))
                if th:
                    ix = x + w - P - 8.0 - tw_img
                    iy = y + (h - th) / 2.0
                    img = self._thumb_image(card)
                    if img is not None:
                        clip_path = self.AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((ix, iy), (tw_img, th)), 6.0, 6.0)
                        self.AppKit.NSGraphicsContext.saveGraphicsState()
                        clip_path.addClip()
                        c["draw_image"](img, (ix, iy, tw_img, th))
                        self.AppKit.NSGraphicsContext.restoreGraphicsState()
                        rrect((ix, iy, tw_img, th), 6.0, stroke=white(1.0, 0.12))
                        if card.point_norm is not None:
                            px, py = ix + card.point_norm[0] * tw_img, iy + card.point_norm[1] * th
                            rrect((px - 4.0, py - 4.0, 8.0, 8.0), 4.0, fill=col(key, 1.0), stroke=white(1.0, 0.9), width=1.2)
            elif k == "wait":
                txt = Timeline.wait_text(card, now)
                live = card.live and self.core.running
                color = col("wait", 0.9) if live else white(0.42)
                c["draw_symbol"]("hourglass", 10.0, color, (x + P + 10.0, y + 11.0))
                draw(attr(txt, sf(11.5, "medium" if live else "regular"), color, wrap=False), (x + P + 22.0, y + 3.0, inner - 22.0, 16.0))
            elif k == "note":
                key = "held" if card.level == "warn" else "muted"
                rrect((x + P, y, inner, h), 10.0, fill=col(key, 0.10), stroke=col(key, 0.22))
                c["draw_symbol"]("exclamationmark.triangle.fill" if card.level == "warn" else "info.circle", 11.0, col(key, 0.95), (x + P + 16.0, y + 15.0))
                draw(attr(card.text, sf(12.0), white(0.86)), (x + P + 32.0, y + 7.0, inner - 40.0, h - 12.0))
            elif k == "end":
                s = attr(card.text, sf(11.5, "medium"), white(0.55), wrap=False, align=1)
                tw = min(c["measure"](s, inner)[0] + 28.0, inner)
                bx = x + (w - tw) / 2.0
                rrect((bx, y + 5.0, tw, 24.0), 12.0, fill=white(1.0, 0.06), stroke=white(1.0, 0.08))
                draw(s, (bx + 14.0, y + 9.5, tw - 28.0, 16.0))
            else:  # system
                s = attr(card.text, sf(11.0), white(0.45), wrap=False, align=1)
                draw(s, (x + P, y + 3.0, inner, 16.0))

    def _thumb_image(self, card: Card) -> Any:
        img = card.data.get("nsimage")
        if img is None and isinstance(card.thumb, (bytes, bytearray)):
            AppKit = self.AppKit
            data = AppKit.NSData.dataWithBytes_length_(bytes(card.thumb), len(card.thumb))
            img = AppKit.NSImage.alloc().initWithData_(data)
            card.data["nsimage"] = img
        return img

    def _on_timeline_click(self, x: float, y: float) -> None:
        for card, (fx, fy, fw, fh) in zip(self.timeline.cards, self._frames):
            if fy <= y <= fy + fh:
                if card.kind == "think":
                    card.collapsed = not card.collapsed
                    card.touch()
                    self.timeline.changed += 1
                    self._relayout_timeline()
                elif card.kind == "end":
                    self.on_open_replay()
                return

    # -- header / input drawing ---------------------------------------------------------

    def _pill(self, text: str, key: str, x: float, y: float, *, dot: bool = True, solid: bool = False, h: float = 24.0, right: bool = False) -> float:
        c = self.c
        fg = c["white"](1.0) if solid else c["col"](key, 1.0)
        s = c["attr"](text, c["sf"](12.0, "semibold"), fg, wrap=False)
        tw = c["measure"](s, 600.0)[0]
        w = tw + (30.0 if dot else 20.0)
        if right:
            x -= w
        c["rrect"]((x, y, w, h), h / 2.0, fill=c["col"](key, 0.92 if solid else 0.16), stroke=None if solid else c["col"](key, 0.28))
        tx = x + 10.0
        if dot:
            c["rrect"]((x + 10.0, y + h / 2.0 - 3.5, 7.0, 7.0), 3.5, fill=fg)
            tx += 12.0
        c["draw"](s, (tx, y + (h - 16.0) / 2.0, tw + 2.0, 16.0))
        return w

    def _paint_header(self, view: Any, _rect: Any) -> None:
        c = self.c
        b = view.bounds()
        W = float(b.size.width)
        P = self.PAD
        white, attr, sf, draw = c["white"], c["attr"], c["sf"], c["draw"]
        draw(attr("SkyDuplex", sf(13.0, "semibold"), white(0.88), wrap=False), (80.0, 7.0, 120.0, 18.0))
        dry = self.core.controller.dry_run
        self._mode_rect = (W - P - self._mode_pill_w(), 5.0, self._mode_pill_w(), 22.0)
        mx, my, mw, mh = self._mode_rect
        if dry:
            c["rrect"]((mx, my, mw, mh), mh / 2.0, fill=white(1.0, 0.10), stroke=white(1.0, 0.16))
            s = attr("Dry-run", sf(11.5, "semibold"), white(0.86), wrap=False, align=1)
        else:
            c["rrect"]((mx, my, mw, mh), mh / 2.0, fill=c["col"]("exec", 0.95))
            s = attr("● Execute", sf(11.5, "bold"), white(1.0), wrap=False, align=1)
        draw(s, (mx, my + 3.0, mw, 16.0))
        label, key, banner = self._status
        y = 34.0
        self._pill(label or "…", key or "muted", P, y)
        if self._metrics:
            draw(attr(self._metrics, sf(10.5, mono=True), white(0.40), wrap=False, align=2), (P + 200.0, y + 5.0, W - 2 * P - 200.0, 14.0))
        y += 32.0
        draw(attr("GOAL", sf(10.0, "semibold"), white(0.40), wrap=False), (P, y, 100.0, 14.0))
        y += 16.0
        goal = self.core.goal or "No task yet — type one below"
        gs = attr(goal, sf(14.0, "semibold"), white(0.95 if self.core.goal else 0.5), line=2.0)
        gh = min(c["measure"](gs, W - 2 * P)[1], 44.0)
        draw(gs, (P, y, W - 2 * P, gh))
        y += gh + 10.0
        if banner:
            bkey = "bad" if key == "bad" else "held"
            bs = attr(banner, sf(12.0, "medium"), white(0.92))
            bh = max(34.0, c["measure"](bs, W - 2 * P - 44.0)[1] + 16.0)
            c["rrect"]((P, y, W - 2 * P, bh), 10.0, fill=c["col"](bkey, 0.14), stroke=c["col"](bkey, 0.32))
            icon = "pause.circle.fill" if "Paused" in label else ("exclamationmark.octagon.fill" if bkey == "bad" else "hand.raised.fill")
            c["draw_symbol"](icon, 15.0, c["col"](bkey, 1.0), (P + 18.0, y + bh / 2.0), palette=(c["white"](0.08), c["col"](bkey, 1.0)))
            draw(bs, (P + 34.0, y + 8.0, W - 2 * P - 44.0, bh - 12.0))
            self._banner_rect = (P, y, W - 2 * P, bh)
            y += bh + 10.0
        else:
            self._banner_rect = None
        hair = self.AppKit.NSBezierPath.bezierPath()
        hair.moveToPoint_((0.0, float(b.size.height) - 0.5))
        hair.lineToPoint_((W, float(b.size.height) - 0.5))
        white(1.0, 0.08).setStroke()
        hair.setLineWidth_(1.0)
        hair.stroke()

    def _paint_root(self, view: Any, _rect: Any) -> None:
        self.c["rrect"]((0.0, 0.0, float(view.bounds().size.width), float(view.bounds().size.height)), 0.0,
                        fill=self.AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(0.075, 0.08, 0.095, 0.80))

    def _on_header_click(self, x: float, y: float) -> None:
        mx, my, mw, mh = getattr(self, "_mode_rect", (0, 0, 0, 0))
        if mx <= x <= mx + mw and my <= y <= my + mh:
            self.toggle_mode()
            return
        br = getattr(self, "_banner_rect", None)
        if br is not None and br[1] <= y <= br[1] + br[3] and self.core.gate.paused:
            self.on_escape()

    def _paint_box(self, view: Any, _rect: Any) -> None:
        c = self.c
        b = view.bounds()
        focused = self._input_focused()
        c["rrect"]((0.5, 0.5, float(b.size.width) - 1.0, float(b.size.height) - 1.0), 14.0,
                   fill=c["white"](1.0, 0.07), stroke=c["col"]("accent", 0.75) if focused else c["white"](1.0, 0.12), width=1.2 if focused else 1.0)

    def _paint_hint(self, view: Any, _rect: Any) -> None:
        c = self.c
        b = view.bounds()
        if self._new_task_mode:
            txt = "Enter starts a new task"
        elif self.core.running:
            txt = "Enter sends to the model · Esc resumes"
        else:
            txt = "Enter starts the task"
        c["draw"](c["attr"](txt, c["sf"](11.0), c["white"](0.38), wrap=False), (0.0, 7.0, float(b.size.width), 14.0))

    # -- shutdown / self-test --------------------------------------------------------------

    def install_key_monitors(self) -> None:
        """Esc+Esc: global monitor (other apps focused) + local monitor (console focused)."""
        AppKit = self.AppKit
        from skydive.mac.input_control import MACOS_KEYCODES

        esc = MACOS_KEYCODES["escape"]
        sm = self.core.safety_monitor

        def _on_global(ev: Any) -> None:
            try:
                if int(ev.keyCode()) == esc:
                    self.cancel_voice()
                    if self._approval is not None:
                        self.answer_approval(False)
                    if self.core.running:
                        sm.record_escape_press()
            except Exception:
                pass

        def _on_local(ev: Any) -> Any:
            spoke = False
            try:
                if int(ev.keyCode()) == esc:
                    spoke = self.cancel_voice()
                    if self._approval is not None:
                        self.answer_approval(False)
                    if self.core.running:
                        sm.record_escape_press()
            except Exception:
                pass
            return None if spoke else ev  # else the input box's own Esc would also resume the agent

        def _on_global_click(_ev: Any) -> None:
            # a click anywhere else cancels a countdown (approval waits for Enter / the Allow chip)
            if self._approval is not None and self._approval.get("seconds", 0.0) > 0:
                self.answer_approval(False)

        self._monitors.append(AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(AppKit.NSEventMaskKeyDown, _on_global))
        self._monitors.append(AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(AppKit.NSEventMaskKeyDown, _on_local))
        self._monitors.append(AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            AppKit.NSEventMaskLeftMouseDown | AppKit.NSEventMaskRightMouseDown, _on_global_click))

    def close(self) -> None:
        self.cancel_voice()
        AppKit = self.AppKit
        if self._timer is not None:
            self._timer.invalidate()
            self._timer = None
        for m in self._monitors:
            if m is not None:
                AppKit.NSEvent.removeMonitor_(m)
        self._monitors.clear()
        if self.focus is not None:
            self.focus.close()
        if self.window is not None:
            self.window.setDelegate_(None)
            self.window.orderOut_(None)
            self.window.close()
            self.window = None

    def window_id(self) -> Optional[int]:
        return int(self.window.windowNumber()) if self.window is not None else None

    def window_ids(self) -> List[int]:
        """Every window of this UI (all are dropped from the model's capture)."""
        wid = self.window_id()
        return [wid] if wid is not None else []

    # Overlay-mode hooks; the split console never sits under the model's clicks (blocked instead).
    def dodge(self, points: List[Tuple[float, float]]) -> Optional[Callable[[], None]]:
        return None

    def exempt_rects(self) -> List[Tuple[float, float, float, float]]:
        return []

    def set_calibration(self, on: bool) -> None:
        self.stripes.setHidden_(not on)
        self.stripes.setNeedsDisplay_(True)

    def set_shareable(self, shareable: bool) -> None:
        AppKit = self.AppKit
        self.window.setSharingType_(AppKit.NSWindowSharingReadOnly if shareable else AppKit.NSWindowSharingNone)

    # -- composing / state polling (main thread, 20 Hz) ----------------------------------------------

    def _field_editor(self) -> Any:
        win = self.window
        if win is None or not win.isKeyWindow():
            return None
        fr = win.firstResponder()
        if fr is None:
            return None
        try:
            if fr.isKindOfClass_(self.AppKit.NSTextView) and fr.delegate() == self.input:
                return fr
        except Exception:
            return None
        return None

    def _input_focused(self) -> bool:
        win = self.window
        if win is None or not win.isKeyWindow():
            return False
        return win.firstResponder() == self.input or self._field_editor() is not None

    def _has_text(self) -> bool:
        if str(self.input.stringValue() or "").strip():
            return True
        fe = self._field_editor()
        try:
            return bool(fe is not None and (fe.hasMarkedText() or str(fe.string() or "").strip()))
        except Exception:
            return False

    def compose(self, now: Optional[float] = None) -> Tuple[bool, str]:
        from skydive.mac.console import compose_state

        return compose_state(
            focused=self._input_focused(),
            has_text=self._has_text(),
            esc_released=self._esc_released,
            now=time.monotonic() if now is None else now,
            last_edit_s=self._last_edit_s,
            focus_since_s=self._focus_since_s,
        )

    def _update_compose(self) -> None:
        composing, detail = self.compose()
        self._compose_detail = detail
        self.core.set_composing(composing)

    def _on_timer(self, _t: Any) -> None:
        AppKit = self.AppKit
        try:
            self._update_compose()
            if self.voice is not None:
                self.voice.check_timeout()
            self._app_active = bool(AppKit.NSApplication.sharedApplication().isActive())
            f = self.window.frame()
            main_h = AppKit.NSScreen.screens()[0].frame().size.height
            self._console_rect_q = (f.origin.x, main_h - (f.origin.y + f.size.height), f.size.width, f.size.height)
            self._guard_console_position()
            self.refresh()
        except Exception as exc:  # pragma: no cover
            self.core.log(f"[console] timer error: {exc!r}")

    def _guard_console_position(self) -> None:
        r = self._console_rect_q
        d = self.target_display
        if r is None:
            return
        overlap = not (r[0] + r[2] <= d.origin_x_pt or r[0] >= d.origin_x_pt + d.width_pt or r[1] + r[3] <= d.origin_y_pt or r[1] >= d.origin_y_pt + d.height_pt)
        if overlap and not self.core.controller.dry_run and not self.core.execute_allowed:
            self.core.set_dry_run(True)
            self.timeline.note("The console moved onto the agent's display: switched to Dry-run.", "warn")
        if overlap and not self._moved_warned:
            self._moved_warned = True
            self.timeline.note("The console overlaps the agent's display; actions aimed under it are blocked.", "warn")
        if not overlap:
            self._moved_warned = False

    def console_rect(self) -> Optional[Tuple[float, float, float, float]]:
        return self._console_rect_q

    def console_active(self) -> bool:
        return FocusKeeper.console_active()

    def reclaim_focus(self) -> bool:
        """Worker thread: hand keyboard focus back to the agent's app; True once the console is inactive."""
        from skydive.mac.visualizer import OverlayController

        if self.focus is None:
            return False
        if threading.current_thread() is threading.main_thread():
            self.focus.hand_back()
        else:
            try:
                OverlayController.call_on_main(self.focus.hand_back, wait=True, timeout=1.0)
            except Exception:
                return False
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            if not FocusKeeper.console_active():
                hb = self.focus.last_handback
                name = hb[1] if hb else "the agent's app"
                self._post(self.timeline.note, f"Gave keyboard focus back to {name} so the agent can type.", "info")
                return True
            time.sleep(0.03)
        return False

    def _compute_status(self, now: float) -> Tuple[str, str, str]:
        """``(pill text, color key, banner)`` right now (see :func:`status_model`), countdown filled in."""
        from skydive.mac.console import wait_status

        core = self.core
        wt = wait_status(self._wait_since, self._next_check, now=now) if core.running else ""
        status = status_model(core, compose_detail=self._compose_detail, wait_text=wt, now=now, voice=self._voice)
        if self._compose_detail in ("draft", "focused") and status[2]:
            from skydive.mac.console import COMPOSE_FOCUS_GRACE_S, DRAFT_IDLE_S

            ref = self._last_edit_s if self._compose_detail == "draft" else max(x for x in (self._last_edit_s, self._focus_since_s, 0.0) if x is not None)
            left = (DRAFT_IDLE_S if self._compose_detail == "draft" else COMPOSE_FOCUS_GRACE_S) - (now - (ref or now))
            status = (status[0], status[1], status[2].replace("{left}", f"{max(0.0, left):.0f}"))
        return status

    def refresh(self, force: bool = False) -> None:
        core = self.core
        now = time.monotonic()
        status = self._compute_status(now)
        relayout = status[2] != self._status[2] or force
        if status != self._status or force:
            self._status = status
            self.header.setNeedsDisplay_(True)
        if relayout:
            self.layout()
        self._relayout_timeline()
        if any(cd.kind == "wait" and cd.live for cd in self.timeline.cards[-2:]):
            self.doc.setNeedsDisplay_(True)
        running = core.running
        paused = core.gate.paused and running
        self._set_icon(self.pause_btn, "play.fill" if paused else "pause.fill", tip="Resume (Esc, /go)" if paused else "Pause the agent (/pause)")
        self.pause_btn.setEnabled_(running)
        self.stop_btn.setEnabled_(running)
        ready = core.state in ("idle", "running", "stopping")
        self.new_btn.setEnabled_(ready)
        has_text = bool(str(self.input.stringValue() or "").strip())
        on = ready and has_text
        self._set_icon(self.send_btn, "arrow.up.circle.fill", 24.0,
                       palette=(self.c["white"](1.0 if on else 0.45), self.c["col"]("accent", 1.0) if on else self.c["white"](0.16)))
        self.send_btn.setEnabled_(ready)
        self.replay_btn.setEnabled_(bool(core.current_run_dir or core.last_run_dir))
        self.box.setNeedsDisplay_(True)
        self.hint.setNeedsDisplay_(True)
        if self.overlay is not None:
            label, key, _b = self._status
            if paused or label.startswith("Held"):
                short = {
                    "Paused · composing": "Paused · typing in the console",
                    "Paused · draft": "Paused · draft in the console",
                    "Paused": "Paused from the console",
                    "Held · mouse": "Held · mouse in use",
                    "Held · console focus": "Held · console has keyboard focus",
                }.get(label, label)
                self.overlay.set_banner(short, "paused")
            elif core.state == "stopping":
                self.overlay.set_banner("Stopping…", "blocked")
            else:
                self.overlay.set_banner("")

    # -- UI actions (main thread) ----------------------------------------------------------------

    def on_input_focus(self) -> None:
        self._esc_released = False
        self._focus_since_s = time.monotonic()
        if self.core.running:
            self.core.set_composing(True)  # immediate, without waiting for the timer

    def on_text_changed(self) -> None:
        self._esc_released = False
        self._last_edit_s = time.monotonic()
        if self.core.running:
            self.core.set_composing(True)

    def _release_input(self) -> None:
        self.window.makeFirstResponder_(None)
        self._focus_since_s = None
        self.core.set_composing(False)
        if self.core.running and self.focus is not None:
            # hand keyboard focus back to the app the agent is working in
            self.focus.hand_back()

    def on_send(self) -> None:
        text = str(self.input.stringValue() or "").strip()
        if not text and self._approval is not None:
            self.answer_approval(True)
            return
        if not text:
            self.on_escape()
            return
        if text.split()[0].lower() in ("/stop", "/quit", "/exit"):
            self.cancel_voice()
        self.history.add(text)
        if text.lower() == "/clear":
            self.input.setStringValue_("")
            self.clear_history()
            self._release_input()
            return
        if self._new_task_mode and not text.startswith("/"):
            kind = "task" if self.core.new_task(text) else "ignored"
        else:
            kind = self.core.submit(text)
        if kind == "input":
            card = self.timeline.user(text, caption="Sent · waiting for the next tick")
            card.data["pending"] = True
        elif kind == "task":
            self.timeline.user(text, caption="New task")
        elif kind == "command":
            self.timeline.system(f"{text}")
        elif kind == "ignored" and not text.startswith("/"):
            self.timeline.note("Not ready yet (model still loading, or the console is in an error state).", "warn")
            return
        self._new_task_mode = False
        self._set_placeholder("Message the agent…" if self.core.running or kind == "task" else "Describe a task for the agent…")
        self.input.setStringValue_("")
        self._esc_released = False
        self._last_edit_s = None
        self._release_input()
        if kind == "input":
            self.core.resume()
        self._relayout_timeline()

    # -- sensitive-action confirmation (worker thread asks, main thread answers) ------------------

    def confirm_action(self, step: Any, why: str, seconds: float, point: Optional[Tuple[float, float]]) -> bool:
        """Worker thread (``GatedController.confirm_action``): countdown (``seconds > 0``; runs out =
        go ahead) or approval (``0``; Enter / Allow = go, Esc = cancel). Stop / quit cancels."""
        ev = threading.Event()
        box: Dict[str, Any] = {"ok": None}
        label = confirm_label(step, why, seconds)
        if point is None:
            from skydive.mac.console import current_cursor

            point = current_cursor()

        def show() -> None:
            self._approval = {"ev": ev, "box": box, "seconds": float(seconds), "label": label, "t0": time.monotonic()}
            if self.overlay is not None:
                try:
                    self.overlay.set_countdown(point, seconds, tr(label))
                except Exception:
                    pass
            self.on_approval_changed()

        self._post(show)
        deadline = time.monotonic() + seconds if seconds > 0 else None
        while not ev.wait(0.05):
            if self.core.safety_monitor.is_stopped or getattr(self.core, "_quitting", False):
                box["ok"] = False
                break
            if deadline is not None and time.monotonic() >= deadline:
                box["ok"] = True
                break

        def hide() -> None:
            self._approval = None
            if self.overlay is not None:
                try:
                    self.overlay.clear_countdown()
                except Exception:
                    pass
            self.on_approval_changed()

        self._post(hide)
        ok = bool(box["ok"])
        self.core.log(f"[console] confirmation ({why}): {'allowed' if ok else 'cancelled'}")
        return ok

    def answer_approval(self, ok: bool) -> None:
        a = self._approval
        if a is None:
            return
        if a["box"]["ok"] is None:
            a["box"]["ok"] = bool(ok)
        a["ev"].set()

    def on_approval_changed(self) -> None:
        """Main thread: show / hide the pending confirmation (the overlay UI adds a toast + chip)."""
        a = self._approval
        if a is not None:
            self.timeline.note(a["label"], "warn")
            if a["seconds"] <= 0:
                self._set_placeholder("Enter allows · Esc cancels")
        else:
            self._set_placeholder("Message the agent…" if self.core.running else "Describe a task for the agent…")
        self.refresh(force=True)

    def on_escape(self) -> None:
        if self.cancel_voice():
            return
        if self._approval is not None:
            self.answer_approval(False)
        self._esc_released = True
        self._release_input()
        self.core.resume()

    # -- voice input (skydive.mac.voice.VoiceInput sink; main thread) ------------------------------

    def cancel_voice(self) -> bool:
        """Esc while speaking: drop the utterance. True if there was one."""
        if self.voice is not None and self.voice.active:
            self.voice.cancel()
            return True
        return False

    def on_voice_state(self, state: str, text: str) -> None:
        self._voice = (state, text)
        self.refresh()

    def on_voice_final(self, text: str) -> None:
        """Send the transcript exactly like typing it and pressing Enter (a draft in the box is kept
        in front of it). Runs before the voice hold is cleared, so the agent resumes with it queued."""
        text = (text or "").strip()
        if not text:
            return
        draft = str(self.input.stringValue() or "").strip()
        self.input.setStringValue_(f"{draft} {text}" if draft else text)
        self.on_send()

    def on_voice_error(self, message: str) -> None:
        self.timeline.note(message, "warn")
        self._relayout_timeline()
        self.refresh()

    def on_pause_resume(self) -> None:
        gate = self.core.gate
        if gate.dictating:  # toggle only the user's own pause; the utterance goes on
            if gate.explicit:
                self.core.resume()
            else:
                self.core.pause()
        elif gate.paused:
            self.on_escape()
        else:
            self.core.pause()

    def on_stop(self) -> None:
        self.cancel_voice()  # a late transcript must not start a new task
        self.core.stop_task("console_stop")

    def on_new_task(self) -> None:
        """\"Clear & new task\": wipe the timeline; start the typed goal (stopping the running task,
        each task gets a fresh model session) or wait for one in new-task mode."""
        text = str(self.input.stringValue() or "").strip()
        if text and not text.startswith("/"):
            if self.core.new_task(text):
                self.history.add(text)
                self.clear_history()
                self.timeline.user(text, caption="New task")
                self.input.setStringValue_("")
                self._new_task_mode = False
                self._release_input()
            return
        self.clear_history()
        self.timeline.system("Timeline cleared — type the new task")
        self._new_task_mode = True
        self._set_placeholder("New task goal… (Enter starts it)")
        self.window.makeFirstResponder_(self.input)

    def clear_history(self) -> None:
        """Drop the timeline cards (``/clear``); the model's own context is per task."""
        self.timeline.clear()
        self._layout_cache.clear()
        self._wait_since = self._next_check = None
        self._relayout_timeline(force=True, stick=True)

    def on_history(self, step: int) -> bool:
        """Up (``-1``) / Down (``+1``) in the input box: walk the sent-message history."""
        cur = str(self.input.stringValue() or "")
        val = self.history.prev(cur) if step < 0 else self.history.next(cur)
        if val is None:
            return step < 0 and bool(self.history.items)  # swallow Up at the oldest entry
        self.input.setStringValue_(val)
        ed = self.input.currentEditor()
        if ed is not None:
            ed.setSelectedRange_((len(val), 0))
        self._last_edit_s = time.monotonic()
        self._esc_released = False
        return True

    def relocalize(self) -> None:
        """Main thread: re-apply translated tooltips / placeholder / menus after a language switch."""
        for b, tip in list(self.__dict__.get("_tips", {}).values()):
            b.setToolTip_(tr(tip))
        if getattr(self, "_placeholder_text", None):
            self._set_placeholder(self._placeholder_text)
        self._layout_cache.clear()
        self._build_menu()
        try:
            self.layout()
        except Exception:
            pass
        self.refresh(force=True)
        for v in (getattr(self, n, None) for n in ("header", "root", "doc", "hint", "box")):
            if v is not None:
                v.setNeedsDisplay_(True)

    def toggle_mode(self) -> None:
        AppKit = self.AppKit
        if not self.core.controller.dry_run:
            self.core.set_dry_run(True)
            self.header.setNeedsDisplay_(True)
            return
        if not self.core.execute_allowed:
            self._alert("Execute is disabled", "The console has to share the agent's display (only one display). "
                        "Model clicks could land on the console. Relaunch with --allow-console-on-target to override.")
            return
        alert = AppKit.NSAlert.alloc().init()
        alert.setMessageText_(tr("Switch to Execute?"))
        alert.setInformativeText_(tr(
            f"The model's clicks and typing will be sent to the display "
            f"{self.target_display.width_pt:.0f}×{self.target_display.height_pt:.0f} pt. "
            "Typing in the console pauses it; Esc Esc stops the task."
        ))
        alert.addButtonWithTitle_(tr("Execute"))
        alert.addButtonWithTitle_(tr("Cancel"))
        alert.window().setSharingType_(AppKit.NSWindowSharingNone)

        def done(resp: int) -> None:
            if resp == AppKit.NSAlertFirstButtonReturn:
                self.core.set_dry_run(False)
            self.header.setNeedsDisplay_(True)

        alert.beginSheetModalForWindow_completionHandler_(self.window, done)

    def _alert(self, title: str, text: str) -> None:
        a = self.AppKit.NSAlert.alloc().init()
        a.setMessageText_(tr(title))
        a.setInformativeText_(tr(text))
        a.window().setSharingType_(self.AppKit.NSWindowSharingNone)
        a.beginSheetModalForWindow_completionHandler_(self.window, None)

    def on_open_replay(self) -> None:
        from skydive.mac.recorder import build_replay, open_in_browser

        run_dir = self.core.current_run_dir or self.core.last_run_dir
        if run_dir is None:
            return
        try:
            out = build_replay(run_dir)
            open_in_browser(out)
            self.timeline.system(f"Replay opened · {os.path.basename(str(run_dir))}")
        except Exception as exc:
            self.timeline.note(f"Could not build the replay: {exc!r}", "warn")

    # -- agent observer hooks (worker thread -> main) -------------------------------------------------

    def _post(self, fn: Callable[..., None], *args: Any) -> None:
        from PyObjCTools import AppHelper  # type: ignore[import-not-found]

        AppHelper.callAfter(fn, *args)

    def on_log(self, msg: str) -> None:
        """Surface the few log lines the user should see (any thread)."""
        if msg.startswith("[console] mode ->"):
            dry = "DRY-RUN" in msg
            self._post(self.timeline.system, "Mode → Dry-run (nothing is sent to the OS)" if dry else "Mode → Execute (real clicks and typing)")
        elif msg.startswith("[GUARD] holding") and "keyboard focus" in msg:
            self._post(self.timeline.note, "Typing held: the console still had keyboard focus. Click the app the agent works in, or press Esc.", "warn")
        elif msg.startswith("[console]") and ("failed" in msg or "refused" in msg or "error" in msg):
            self._post(self.timeline.note, msg[len("[console] "):], "warn")

    def _kv_limits(self) -> Tuple[int, int, int]:
        """(context window, soft, hard watermark) of the live session, 0 when unknown."""
        try:
            backend = getattr(self.core.agent, "backend", None)
            inner = getattr(backend, "wrapped_backend", backend)
            runner = getattr(getattr(inner, "_session", None), "_runner", None)
            cfg = runner.compactor.config  # type: ignore[union-attr]
            return int(cfg.context_window), int(cfg.soft_watermark_tokens), int(cfg.hard_watermark_tokens)
        except Exception:
            ctx = int(getattr(getattr(self.core.agent, "backend", None), "ctx_size", 0) or 0)
            return ctx, int(ctx * 0.75), int(ctx * 0.95)

    def on_token(self, piece: str, kind: str = "text") -> None:
        """Worker thread, once per decoded piece: feeds the live think / say text."""
        self.stats.on_token(piece)

    def on_session_start(self, agent: "MacDesktopAgent", goal: str) -> None:
        dry = agent._controller.dry_run if agent._controller is not None else True
        n = self.core.task_count
        self.stats.reset(n)
        self.stats.set_limits(*self._kv_limits())
        hinted = bool(str(getattr(self.core, "task_hint", "") or "").strip())  # settings: "Task hint"

        def _apply() -> None:
            self._wait_since = self._next_check = None
            self.timeline.system(f"Task {n} started · {'Dry-run' if dry else 'Execute'}" + (" · recording" if self.core.record else "")
                                 + (" · app-launch hint on" if hinted else ""))
            self._set_placeholder("Message the agent…")
            self.layout()

        self._post(_apply)

    def on_user_input(self, text: str, timestamp_s: float) -> None:
        self._post(self.timeline.delivered, text, timestamp_s)

    def on_tick(self, event: "TickEvent") -> None:
        from skydive.mac.visualizer import tick_summary

        rec = tick_summary(event)
        tel = event.telemetry
        act = rec.get("action") or {}
        thumb = (_thumb_from_frame(event.frame, bbox=act.get("norm_bbox") if act.get("type") == "zoom" else None)
                 if rec.get("action") is not None and event.frame is not None else None)
        zcrop = getattr(event, "zoom_crop", None)
        zoom_thumb = _thumb_from_frame(zcrop) if zcrop is not None else None
        hold = None
        sm_hold = self.core.safety_monitor.last_hold
        if tel.guard_status == "rejected: user_input_pending":
            ctl_hold = self.core.controller.last_hold
            cands = [h for h in (sm_hold, ctl_hold) if h is not None and time.monotonic() - h[0] < 5.0]
            if cands:
                hold = max(cands)[1]
        error = event.execution.error if event.execution is not None else None
        try:
            wait_s = float(self.core.agent.compute_sleep_interval(tel))
        except Exception:
            wait_s = float(tel.next_wait_sec or 0.0)
        metrics = f"#{tel.tick} · {tel.decode_ms / 1000:.2f} s · kv {_k(int(tel.kv_len))}"
        turn = getattr(event, "turn", None)
        try:
            backend = getattr(self.core.agent, "backend", None)
            grid = getattr(getattr(getattr(backend, "wrapped_backend", backend), "_session", None), "_runner", None)
            grid = tuple(grid.cursor.grid_hw) if grid is not None else None
        except Exception:
            grid = None
        if not self.stats.ctx:
            self.stats.set_limits(*self._kv_limits())
        self.stats.on_tick(
            {**rec, "raw_text": getattr(turn, "raw_text", "") or "", "think": tel.think, "text": tel.text},
            timings=getattr(event, "timings_ms", None) or {},
            vis_fed=getattr(turn, "vis_tokens_fed", None), vis_dense=getattr(turn, "vis_tokens_dense", None),
            compaction_ms=float(getattr(turn, "compaction_ms", 0.0) or 0.0),
            flush_ms=float(getattr(self.core.agent, "last_flush_ms", 0.0) or 0.0), grid=grid,
        )

        def _apply() -> None:
            self._metrics = metrics
            now = time.monotonic()
            if tel.mode == "wait":
                if self._wait_since is None:
                    self._wait_since = now
                self._next_check = now + wait_s if wait_s < 1e9 else None
            else:
                self._wait_since = self._next_check = None
            self.timeline.tick(rec, thumb=thumb, hold=hold, error=error, zoom_thumb=zoom_thumb)
            self._after_tick(rec)

        self._post(_apply)

    def _after_tick(self, rec: Dict[str, Any]) -> None:
        self.header.setNeedsDisplay_(True)

    def on_session_end(self, history: Sequence["TickTelemetry"], reason: str) -> None:
        n = self.core.task_count
        nice = {"terminate": "finished", "sleep": "finished", "refuse": "refused", "stopped: console_stop": "stopped by you", "stopped: esc_double_press": "stopped (Esc Esc)",
                "stopped: new_task": "replaced by a new task", "stopped: quit": "console closed"}.get(reason, reason)

        def _apply() -> None:
            self._wait_since = self._next_check = None
            self.timeline.end(f"Task {n} {nice} · {len(history)} ticks" + (" · open replay ›" if self.core.record else ""))
            self._set_placeholder("Describe a task for the agent…")

        self._post(_apply)


__all__ = ["Card", "ConsoleUI", "FocusKeeper", "Timeline", "ink_theme", "outcome_badge", "set_ink_theme", "status_model"]
