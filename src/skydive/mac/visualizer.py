"""Live, capture-excluded macOS overlay showing what the desktop agent is doing.

Two click-through, always-on-top AppKit windows (pyobjc):

* a transparent full-display **marker overlay** on the agent's target display:
  crosshair + ripple at each action's screen point, start→end arrows for drag,
  direction arrows for scroll, text labels for type/key/hotkey, with distinct
  styles for executed (green, solid), dry-run (amber, dashed: "would have
  clicked") and guard-blocked / declined actions (red, crossed). Markers fade
  after a few seconds and leave a short trail.
* a compact **HUD**: goal, tick counter, mode stream (act/say/think/wait/sleep with
  recent text), last action, guard status, decode latency, KV length, compactions.

The overlay must never reach the model. Both windows use ``NSWindowSharingNone``
*and* are excluded in the ScreenCaptureKit content filter of the agent's own
:class:`MacScreenCapturer`. Before the agent starts, :func:`verify_capture_exclusion`
measures it: it paints a calibration pattern into the overlay, captures through the
agent's capturer, and requires the pattern to be absent, with a positive control
(overlay temporarily made capturable) proving the measurement can see it. If that
check fails, the agent is not started.

AppKit runs on the main thread; the agent loop runs on a worker thread. Esc+Esc
(global key monitor, installed on the main thread) and Ctrl+C (first press: stop
after the current tick; second press: force quit) keep working.

The pure-Python :class:`OverlayState` holds all display logic and has no AppKit
dependency, so it can be unit-tested headless.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skydive.mac.fonts import ui_font as _ui_font
from skydive.mac.recorder import classify_outcome, describe_action

if TYPE_CHECKING:  # pragma: no cover
    from skydive.mac.client import MacDesktopAgent, TickEvent, TickTelemetry
    from skydive.mac.permissions import DisplayInfo

# RGB in [0, 1]
COLORS: Dict[str, Tuple[float, float, float]] = {
    "executed": (0.27, 0.84, 0.50),
    "dry_run": (0.42, 0.68, 1.00),
    "blocked": (1.00, 0.45, 0.40),
    "declined": (1.00, 0.58, 0.36),
    "error": (1.00, 0.45, 0.40),
    "paused": (1.00, 0.74, 0.32),
    "terminate": (0.70, 0.53, 1.00),
    "refuse": (1.00, 0.58, 0.36),
    "zoom": (0.35, 0.85, 0.98),
    "act": (0.24, 0.81, 0.43),
    "say": (0.21, 0.76, 0.88),
    "think": (0.70, 0.62, 0.86),
    "wait": (0.84, 0.71, 0.29),
    "sleep": (0.42, 0.56, 0.75),
    "text": (0.79, 0.81, 0.84),
    "note": (0.88, 0.64, 0.78),
    "user": (0.40, 0.85, 1.00),
    "info": (0.79, 0.81, 0.84),
    "muted": (0.55, 0.58, 0.64),
    "title": (1.00, 1.00, 1.00),
    "warn": (1.00, 0.30, 0.30),
}
OUTCOME_TEXT = {
    "executed": "executed",
    "dry_run": "dry-run",
    "blocked": "blocked",
    "declined": "declined",
    "error": "dispatch error",
    "terminate": "terminate",
    "refuse": "refused",
    "zoom": "zoom",
}

CALIBRATION_STRIPE_PT = 12.0
_MAGENTA = np.array([255, 0, 255])
_GREEN = np.array([0, 255, 0])


def _one_line(text: str, limit: int = 160) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Pure display model (no AppKit)
# ---------------------------------------------------------------------------


@dataclass
class Marker:
    tick: int
    created_s: float
    outcome: Optional[str]
    action_text: str
    kind: str
    atype: str
    label: str
    point: Optional[Tuple[float, float]]  # logical points (global Quartz space)
    end_point: Optional[Tuple[float, float]] = None
    scroll: Optional[Tuple[float, float]] = None
    anchored: bool = True  # False when the label has no real screen point
    rect: Optional[Tuple[float, float, float, float]] = None  # zoom region (logical x1, y1, x2, y2)
    after_zoom: bool = False  # a click chosen on a zoom crop (zoom_*click), remapped to the screen


@dataclass
class StreamLine:
    tick: int
    mode: str
    text: str
    count: int = 1


@dataclass
class OverlayState:
    """Everything the overlay and HUD draw, fed by agent observer events."""

    marker_lifetime_s: float = 6.0
    marker_hold_s: float = 2.5
    trail_len: int = 8
    stream_len: int = 10
    clock: Callable[[], float] = time.monotonic

    goal: str = ""
    backend: str = ""
    dry_run: bool = True
    display_desc: str = ""
    ticks: int = 0
    last_tick: Optional[int] = None
    last_t: float = 0.0
    last_mode: str = ""
    last_decode_ms: float = 0.0
    last_kv: int = 0
    compactions: int = 0
    last_action_text: str = ""
    last_outcome: Optional[str] = None
    last_point: Optional[Tuple[float, float]] = None
    last_action_point: Optional[Tuple[float, float]] = None
    last_guard: Optional[str] = None
    status: str = "starting"
    calibration: bool = False
    banner: str = ""  # e.g. "PAUSED: composing in console"; drawn top-centre on the overlay
    banner_key: str = "paused"
    markers: Deque[Marker] = field(default_factory=deque)
    stream: Deque[StreamLine] = field(default_factory=deque)

    # -- inputs ---------------------------------------------------------------

    def session_start(self, *, goal: str, backend: str, dry_run: bool, display_desc: str = "") -> None:
        self.goal = goal
        self.backend = backend
        self.dry_run = dry_run
        self.display_desc = display_desc
        self.status = "running"

    def user_input(self, text: str) -> None:
        self.goal = text
        self._push(StreamLine(self.last_tick or 0, "user", _one_line(text)))

    def session_end(self, reason: str) -> None:
        self.status = f"ended ({reason})"

    def tick(self, rec: Dict[str, Any]) -> None:
        """Consume a plain-dict tick summary (see :func:`tick_summary`)."""
        self.ticks += 1
        n = int(rec.get("tick", self.ticks - 1))
        self.last_tick = n
        self.last_t = float(rec.get("t") or 0.0)
        mode = str(rec.get("mode") or "")
        self.last_mode = mode
        self.last_decode_ms = float(rec.get("decode_ms") or 0.0)
        self.last_kv = int(rec.get("kv_len") or 0)
        if rec.get("compacted"):
            self.compactions += 1
            self._push(StreamLine(n, "info", f"KV compacted → {self.last_kv}"))
        think = rec.get("think") or ""
        if think:
            self._push(StreamLine(n, "think", _one_line(think)))
        if mode in ("wait", "sleep"):
            last = self.stream[-1] if self.stream else None
            if last is not None and last.mode == mode:
                last.count += 1
                last.tick = n
            else:
                wait_s = rec.get("next_wait_sec")
                self._push(StreamLine(n, mode, f"{mode} {wait_s:g}s" if isinstance(wait_s, (int, float)) and wait_s else mode))
        elif mode == "act":
            outcome = rec.get("outcome")
            txt = rec.get("action_text") or ""
            if rec.get("action") is None and txt:
                txt += "  (unparseable)"
            self._push(StreamLine(n, "act", _one_line(f"{txt}  [{OUTCOME_TEXT.get(outcome or '', outcome or '-')}]")))
        elif rec.get("text"):
            self._push(StreamLine(n, mode if mode in COLORS else "text", _one_line(rec.get("text") or "")))

        action = rec.get("action")
        self.last_guard = rec.get("guard_status")
        if action is not None or rec.get("action_text"):
            self.last_action_text = str(rec.get("action_text") or "")
            self.last_outcome = rec.get("outcome")
            lp = (action or {}).get("logical_point")
            self.last_action_point = (float(lp[0]), float(lp[1])) if lp else None
        if action is not None:
            self._add_marker(n, rec, action)

    # -- derived --------------------------------------------------------------

    def _push(self, line: StreamLine) -> None:
        self.stream.append(line)
        while len(self.stream) > self.stream_len:
            self.stream.popleft()

    def _add_marker(self, n: int, rec: Dict[str, Any], action: Dict[str, Any]) -> None:
        pt = action.get("logical_point")
        point = (float(pt[0]), float(pt[1])) if pt else None
        anchored = point is not None
        if point is None:
            point = self.last_point  # keyboard input lands where the last pointer action was
        else:
            self.last_point = point
        end = action.get("logical_end_point")
        scroll = action.get("scroll")
        lb = action.get("logical_bbox")
        rect = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3])) if lb and len(lb) == 4 else None
        if rect is not None and str(action.get("kind")) == "zoom":
            point = ((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0)
            anchored = True
        label = str(action.get("label") or "")
        if str(action.get("type")) == "refuse":
            label = label or "refused"
        self.markers.append(
            Marker(
                tick=n,
                created_s=self.clock(),
                outcome=rec.get("outcome"),
                action_text=str(rec.get("action_text") or ""),
                kind=str(action.get("kind") or "other"),
                atype=str(action.get("type") or ""),
                label=label,
                point=point,
                end_point=(float(end[0]), float(end[1])) if end else None,
                scroll=(float(scroll[0]), float(scroll[1])) if scroll else None,
                anchored=anchored,
                rect=rect,
                after_zoom=bool(action.get("after_zoom")),
            )
        )
        while len(self.markers) > self.trail_len:
            self.markers.popleft()

    def alpha(self, marker: Marker, now: Optional[float] = None) -> float:
        age = (self.clock() if now is None else now) - marker.created_s
        if age <= self.marker_hold_s:
            return 1.0
        span = max(1e-3, self.marker_lifetime_s - self.marker_hold_s)
        return max(0.0, 1.0 - (age - self.marker_hold_s) / span)

    def live_markers(self, now: Optional[float] = None) -> List[Tuple[Marker, float, float]]:
        """``(marker, alpha, age_s)`` for markers that are still visible, oldest first."""
        t = self.clock() if now is None else now
        out = []
        for m in self.markers:
            a = self.alpha(m, t)
            if a > 0.0:
                out.append((m, a, t - m.created_s))
        return out

    def is_animating(self, now: Optional[float] = None) -> bool:
        return self.calibration or bool(self.live_markers(now))

    def hud_lines(self) -> List[Tuple[str, str]]:
        """``(text, color_key)`` lines for the HUD panel, top to bottom."""
        mode_label = "DRY-RUN" if self.dry_run else "EXECUTE"
        lines: List[Tuple[str, str]] = [
            (f"SkyDuplex  {mode_label}  {self.backend}  {self.display_desc}".rstrip(), "title"),
            (
                f"tick {self.ticks}   t={self.last_t:.1f}s   mode {self.last_mode.upper() or '-'}",
                self.last_mode if self.last_mode in COLORS else "info",
            ),
            (f"goal: {_one_line(self.goal, 300) or '-'}", "info"),
            (
                f"decode {self.last_decode_ms:.0f} ms   kv {self.last_kv:,}   compactions {self.compactions}",
                "muted",
            ),
        ]
        if self.last_action_text:
            lp = self.last_action_point
            pt = f" @({lp[0]:.0f},{lp[1]:.0f})pt" if lp else ""
            outcome = OUTCOME_TEXT.get(self.last_outcome or "", self.last_outcome or "")
            lines.append((f"last act: {_one_line(self.last_action_text, 80)}{pt} → {outcome}", self.last_outcome or "info"))
        lines.append((f"guard: {self.last_guard or '-'}", "warn" if (self.last_guard or "").startswith("rejected") else "muted"))
        lines.append(("─" * 60, "muted"))
        for sl in list(self.stream)[::-1]:
            suffix = f" ×{sl.count}" if sl.count > 1 else ""
            lines.append((f"#{sl.tick:<4} {sl.mode:<5} {sl.text}{suffix}", sl.mode if sl.mode in COLORS else "text"))
        lines.append((f"status: {self.status}", "warn" if self.status.startswith("STOP") else "muted"))
        return lines


def tick_summary(event: "TickEvent") -> Dict[str, Any]:
    """Thread-safe plain-dict snapshot of a tick for the main-thread overlay (no images)."""
    tel = event.telemetry
    turn = event.turn
    action = describe_action(turn.action, event.display)
    exec_res = event.execution
    if exec_res is not None and action is not None:
        if exec_res.logical_point is not None:
            action["logical_point"] = list(exec_res.logical_point)
        if exec_res.logical_end_point is not None:
            action["logical_end_point"] = list(exec_res.logical_end_point)
    return {
        "tick": tel.tick,
        "t": tel.timestamp_s,
        "mode": tel.mode,
        "think": tel.think,
        "text": tel.text,
        "action_text": tel.action_text,
        "action": action,
        "outcome": classify_outcome(
            turn.action.action_type if turn.action is not None else None,
            tel.guard_status,
            tel.dispatched,
            tel.dry_run,
            exec_res.error if exec_res is not None else None,
        ),
        "guard_status": tel.guard_status,
        "verification": dict(getattr(event, "verification", None) or {}),
        "kv_len": tel.kv_len,
        "decode_ms": tel.decode_ms,
        "compacted": tel.compacted,
        "next_wait_sec": tel.next_wait_sec,
        # zoom follow-up turn: the normalized region whose high-res crop the model just saw
        "zoom_bbox": [float(v) for v in event.zoom_bbox] if getattr(event, "zoom_bbox", None) is not None else None,
    }


# ---------------------------------------------------------------------------
# Capture-exclusion measurement helpers (pure numpy)
# ---------------------------------------------------------------------------


def calibration_rects(width_pt: float, height_pt: float) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    """Display-relative ``(name, (x, y, w, h))`` patches (points) painted during the self-test."""
    pw, ph = 168.0, 96.0
    out = []
    for name, fx, fy in (("upper-left", 0.12, 0.22), ("upper-mid", 0.45, 0.22), ("lower-left", 0.12, 0.68), ("lower-mid", 0.45, 0.68)):
        out.append((name, (round(fx * width_pt), round(fy * height_pt), pw, ph)))
    return out


def stripe_fraction(image: Any, norm_rect: Tuple[float, float, float, float], *, inset: float = 0.12) -> float:
    """Fraction of pixels in ``norm_rect`` (x0, y0, x1, y1 in [0,1]) that are calibration magenta/green."""
    arr = np.asarray(image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image)
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = norm_rect
    dx, dy = (x1 - x0) * inset, (y1 - y0) * inset
    c0, c1 = int((x0 + dx) * w), int((x1 - dx) * w)
    r0, r1 = int((y0 + dy) * h), int((y1 - dy) * h)
    if c1 <= c0 or r1 <= r0:
        return 0.0
    patch = arr[r0:r1, c0:c1].astype(np.int32)
    near_m = np.abs(patch - _MAGENTA).sum(-1) < 90
    near_g = np.abs(patch - _GREEN).sum(-1) < 90
    return float((near_m | near_g).mean())


@dataclass
class ExclusionReport:
    ok: bool
    verdict: str
    capture_backend: str
    excluded_window_ids: List[int]
    regions: Dict[str, Dict[str, float]]

    def format(self) -> str:
        rows = [f"capture-exclusion self-test: {self.verdict}  (backend={self.capture_backend}, SCK-excluded windows={self.excluded_window_ids})"]
        rows.append("  region                  baseline  shown(excluded)  positive-control(capturable)  re-excluded")
        for name, r in self.regions.items():
            rows.append(
                f"  {name:<22}  {r['baseline']:.3f}     {r['negative']:.3f}            {r['positive']:.3f}                         {r['negative_after']:.3f}"
            )
        return "\n".join(rows)


def evaluate_exclusion(
    regions: Dict[str, Dict[str, float]],
    *,
    detect_delta: float = 0.15,
    leak_delta: float = 0.05,
) -> Tuple[bool, str]:
    """Decide pass/fail from per-region stripe fractions (baseline/negative/positive/negative_after)."""
    if not regions:
        return False, "INCONCLUSIVE: no calibration region on the captured display"
    leaked = [n for n, r in regions.items() if max(r["negative"], r["negative_after"]) - r["baseline"] > leak_delta]
    if leaked:
        return False, f"LEAK: overlay pattern visible in captured frames ({', '.join(leaked)})"
    blind = [n for n, r in regions.items() if r["positive"] - r["baseline"] < detect_delta]
    if blind:
        return False, f"INCONCLUSIVE: positive control not detected ({', '.join(blind)}); cannot prove exclusion"
    return True, "PASS: overlay absent from captured frames; positive control detected"


# ---------------------------------------------------------------------------
# AppKit layer
# ---------------------------------------------------------------------------

_APPKIT_CLASSES: Optional[Dict[str, Any]] = None


def _appkit_classes() -> Dict[str, Any]:
    """Define the NSView subclasses once per process (lazy: keeps headless import working)."""
    global _APPKIT_CLASSES
    if _APPKIT_CLASSES is not None:
        return _APPKIT_CLASSES
    import AppKit  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    def rgba(key: str, a: float = 1.0) -> Any:
        r, g, b = COLORS.get(key, COLORS["info"])
        return AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, a)

    def stroke_line(p0: Tuple[float, float], p1: Tuple[float, float], width: float, dash: bool = False) -> None:
        path = AppKit.NSBezierPath.bezierPath()
        path.moveToPoint_(p0)
        path.lineToPoint_(p1)
        path.setLineWidth_(width)
        path.setLineCapStyle_(AppKit.NSLineCapStyleRound)
        if dash:
            path.setLineDash_count_phase_([7.0, 5.0], 2, 0.0)
        path.stroke()

    def ring(c: Tuple[float, float], r: float, width: float, dash: bool = False) -> None:
        path = AppKit.NSBezierPath.bezierPathWithOvalInRect_(((c[0] - r, c[1] - r), (2 * r, 2 * r)))
        path.setLineWidth_(width)
        if dash:
            path.setLineDash_count_phase_([6.0, 4.0], 2, 0.0)
        path.stroke()

    def dot(c: Tuple[float, float], r: float) -> None:
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(((c[0] - r, c[1] - r), (2 * r, 2 * r))).fill()

    def arrow(p0: Tuple[float, float], p1: Tuple[float, float], width: float) -> None:
        import math

        stroke_line(p0, p1, width)
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        s = 13.0
        path = AppKit.NSBezierPath.bezierPath()
        path.moveToPoint_(p1)
        path.lineToPoint_((p1[0] - s * math.cos(ang - 0.42), p1[1] - s * math.sin(ang - 0.42)))
        path.lineToPoint_((p1[0] - s * math.cos(ang + 0.42), p1[1] - s * math.sin(ang + 0.42)))
        path.closePath()
        path.fill()

    def font(size: float, bold: bool = False) -> Any:
        return _ui_font(size, "semibold" if bold else "regular", mono=True, AppKit=AppKit)

    para = AppKit.NSMutableParagraphStyle.alloc().init()
    para.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)

    def text_attrs(color: Any, size: float, bold: bool = False) -> Dict[Any, Any]:
        return {
            AppKit.NSFontAttributeName: font(size, bold),
            AppKit.NSForegroundColorAttributeName: color,
            AppKit.NSParagraphStyleAttributeName: para,
        }

    def pill(text: str, at: Tuple[float, float], key: str, alpha: float, bounds_w: float) -> None:
        s = AppKit.NSAttributedString.alloc().initWithString_attributes_(
            text, text_attrs(AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, alpha), 12.0, True)
        )
        size = s.size()
        w = min(size.width + 14.0, 520.0)
        h = size.height + 6.0
        x = min(max(4.0, at[0]), max(4.0, bounds_w - w - 4.0))
        y = max(4.0, at[1])
        bg = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x, y), (w, h)), h / 2, h / 2)
        AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.0, 0.78 * alpha).setFill()
        bg.fill()
        rgba(key, alpha).setStroke()
        bg.setLineWidth_(1.5)
        bg.stroke()
        s.drawInRect_(((x + 7.0, y + 3.0), (w - 14.0, size.height)))

    def paint_stripes(rect: Tuple[Tuple[float, float], Tuple[float, float]]) -> None:
        (x, y), (w, h) = rect
        i = 0
        cx = x
        while cx < x + w:
            (AppKit.NSColor.magentaColor() if i % 2 == 0 else AppKit.NSColor.greenColor()).setFill()
            AppKit.NSBezierPath.fillRect_(((cx, y), (min(CALIBRATION_STRIPE_PT, x + w - cx), h)))
            cx += CALIBRATION_STRIPE_PT
            i += 1

    class SkyOverlayView(AppKit.NSView):  # type: ignore[misc]
        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(SkyOverlayView, self).initWithFrame_(frame)
            if self is None:
                return None
            self.controller = None
            return self

        def isFlipped(self) -> bool:
            return True

        def drawRect_(self, _rect: Any) -> None:
            ctrl = self.controller
            if ctrl is None:
                return
            try:
                ctrl._draw_overlay(self)
            except Exception as exc:  # never let a drawing bug kill the app
                ctrl._log(f"[viz] overlay draw error: {exc!r}")

    class SkyHudView(AppKit.NSView):  # type: ignore[misc]
        def initWithFrame_(self, frame: Any) -> Any:
            self = objc.super(SkyHudView, self).initWithFrame_(frame)
            if self is None:
                return None
            self.controller = None
            return self

        def isFlipped(self) -> bool:
            return True

        def drawRect_(self, _rect: Any) -> None:
            ctrl = self.controller
            if ctrl is None:
                return
            try:
                ctrl._draw_hud(self)
            except Exception as exc:
                ctrl._log(f"[viz] HUD draw error: {exc!r}")

    def ui_font(size: float, weight: Any = None) -> Any:
        return _ui_font(size, "medium" if weight is None else weight, AppKit=AppKit)

    def shadowed(fn: Callable[[], None], blur: float = 10.0, alpha: float = 0.45) -> None:
        AppKit.NSGraphicsContext.saveGraphicsState()
        sh = AppKit.NSShadow.alloc().init()
        sh.setShadowBlurRadius_(blur)
        sh.setShadowOffset_((0.0, -1.5))
        sh.setShadowColor_(AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.0, alpha))
        sh.set()
        try:
            fn()
        finally:
            AppKit.NSGraphicsContext.restoreGraphicsState()

    def label_pill(body: str, tag: str, at: Tuple[float, float], key: str, alpha: float, bounds_w: float, left: bool = False) -> None:
        """Dark translucent capsule: coloured dot, action text, outcome tag (in the outcome colour)."""
        b = AppKit.NSAttributedString.alloc().initWithString_attributes_(body, {
            AppKit.NSFontAttributeName: ui_font(12.5),
            AppKit.NSForegroundColorAttributeName: AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.95 * alpha),
            AppKit.NSParagraphStyleAttributeName: para,
        })
        from skydive.mac.i18n import tr

        t = AppKit.NSAttributedString.alloc().initWithString_attributes_(tr(tag), {
            AppKit.NSFontAttributeName: ui_font(11.5, AppKit.NSFontWeightSemibold),
            AppKit.NSForegroundColorAttributeName: rgba(key, alpha),
        })
        bw = min(b.size().width, 360.0)
        tw = t.size().width
        h = 26.0
        w = 14.0 + 8.0 + 8.0 + bw + 10.0 + tw + 12.0
        x = at[0] - w if left else at[0]
        x = min(max(6.0, x), max(6.0, bounds_w - w - 6.0))
        y = max(6.0, at[1] - h / 2.0)
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x, y), (w, h)), h / 2.0, h / 2.0)

        def bg() -> None:
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.09, 0.10, 0.12, 0.86 * alpha).setFill()
            path.fill()

        shadowed(bg, 12.0, 0.35 * alpha)
        AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.12 * alpha).setStroke()
        path.setLineWidth_(1.0)
        path.stroke()
        rgba(key, alpha).setFill()
        dot((x + 14.0, y + h / 2.0), 4.0)
        b.drawInRect_(((x + 26.0, y + (h - b.size().height) / 2.0), (bw, b.size().height)))
        t.drawInRect_(((x + 26.0 + bw + 10.0, y + (h - t.size().height) / 2.0), (tw + 2.0, t.size().height)))

    def banner(text: str, key: str, bounds_w: float) -> None:
        """Top-centre status capsule (paused / held / stopping)."""
        from skydive.mac.i18n import tr

        s = AppKit.NSAttributedString.alloc().initWithString_attributes_(tr(text), {
            AppKit.NSFontAttributeName: ui_font(13.5, AppKit.NSFontWeightSemibold),
            AppKit.NSForegroundColorAttributeName: AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.95),
        })
        size = s.size()
        h = 34.0
        w = min(size.width + 58.0, bounds_w - 40.0)
        x, y = (bounds_w - w) / 2.0, 18.0
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x, y), (w, h)), h / 2.0, h / 2.0)

        def bg() -> None:
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.09, 0.10, 0.12, 0.88).setFill()
            path.fill()

        shadowed(bg, 16.0, 0.4)
        rgba(key, 0.45).setStroke()
        path.setLineWidth_(1.0)
        path.stroke()
        rgba(key, 1.0).setFill()
        cx, cy = x + 22.0, y + h / 2.0
        if key == "paused":  # pause glyph
            AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((cx - 5.0, cy - 6.0), (3.5, 12.0)), 1.2, 1.2).fill()
            AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((cx + 1.5, cy - 6.0), (3.5, 12.0)), 1.2, 1.2).fill()
        else:
            dot((cx, cy), 5.0)
        s.drawInRect_(((x + 38.0, y + (h - size.height) / 2.0), (w - 50.0, size.height)))

    _APPKIT_CLASSES = {
        "banner": banner,
        "label_pill": label_pill,
        "shadowed": shadowed,
        "AppKit": AppKit,
        "OverlayView": SkyOverlayView,
        "HudView": SkyHudView,
        "rgba": rgba,
        "stroke_line": stroke_line,
        "ring": ring,
        "dot": dot,
        "arrow": arrow,
        "pill": pill,
        "text_attrs": text_attrs,
        "paint_stripes": paint_stripes,
    }
    return _APPKIT_CLASSES


def _screen_for_display(AppKit: Any, display: "DisplayInfo") -> Any:
    for scr in AppKit.NSScreen.screens() or []:
        try:
            if int(scr.deviceDescription()["NSScreenNumber"]) == int(display.display_id):
                return scr
        except Exception:
            continue
    return None


def _cocoa_frame(AppKit: Any, display: "DisplayInfo") -> Tuple[Tuple[float, float], Tuple[float, float]]:
    scr = _screen_for_display(AppKit, display)
    if scr is not None:
        f = scr.frame()
        return ((f.origin.x, f.origin.y), (f.size.width, f.size.height))
    main_h = AppKit.NSScreen.screens()[0].frame().size.height
    return (
        (display.origin_x_pt, main_h - (display.origin_y_pt + display.height_pt)),
        (display.width_pt, display.height_pt),
    )


class OverlayController:
    """Owns the overlay + HUD windows. Observer hooks may be called from any thread;
    every AppKit touch is marshalled onto the main thread."""

    HUD_SIZE = (460.0, 330.0)

    def __init__(
        self,
        display: "DisplayInfo",
        *,
        hud_display: Optional["DisplayInfo"] = None,
        state: Optional[OverlayState] = None,
        log_fn: Callable[[str], None] = print,
        show_hud: bool = True,
    ) -> None:
        self.show_hud = bool(show_hud)
        self.display = display
        self.hud_display = hud_display or display
        self.state = state or OverlayState()
        self._log = log_fn
        self._kit = _appkit_classes()
        self._AppKit = self._kit["AppKit"]
        self.overlay_window: Any = None
        self.hud_window: Any = None
        self.overlay_view: Any = None
        self.hud_view: Any = None
        self._timer: Any = None
        self._hud_dirty = True
        self._status_probe: Optional[Callable[[], Optional[str]]] = None
        self._calib_hud = False
        self._had_markers = False
        # sensitive-action countdown / approval ring: (logical point, t0, t_end (0 = until answered), label)
        self.countdown: Optional[Tuple[Tuple[float, float], float, float, str]] = None

    def set_countdown(self, point: Optional[Tuple[float, float]], seconds: float, label: str) -> None:
        """Main thread: ring at ``point`` (logical pt; None = screen centre) that empties over
        ``seconds`` (``0`` = static ring, waiting for approval), with ``label`` next to it."""
        if point is None:
            point = (self.display.origin_x_pt + self.display.width_pt / 2.0, self.display.origin_y_pt + self.display.height_pt * 0.42)
        now = time.monotonic()
        self.countdown = (point, now, now + seconds if seconds > 0 else 0.0, label)
        self._redraw()

    def clear_countdown(self) -> None:
        self.countdown = None
        self._redraw()

    # -- main-thread helpers ---------------------------------------------------

    @staticmethod
    def call_on_main(fn: Callable[..., Any], *args: Any, wait: bool = True, timeout: float = 5.0) -> Any:
        """Run ``fn`` on the AppKit main thread (synchronously by default)."""
        if threading.current_thread() is threading.main_thread():
            return fn(*args)
        from PyObjCTools import AppHelper  # type: ignore[import-not-found]

        if not wait:
            AppHelper.callAfter(fn, *args)
            return None
        done = threading.Event()
        box: Dict[str, Any] = {}

        def _run() -> None:
            try:
                box["value"] = fn(*args)
            except BaseException as exc:  # pragma: no cover - surfaced to caller
                box["error"] = exc
            finally:
                done.set()

        AppHelper.callAfter(_run)
        if not done.wait(timeout):
            raise TimeoutError("AppKit main thread did not respond (is the run loop running?)")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _make_window(self, frame: Any, view_cls: Any, level_offset: int = 0) -> Tuple[Any, Any]:
        AppKit = self._AppKit
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame, AppKit.NSWindowStyleMaskBorderless, AppKit.NSBackingStoreBuffered, False
        )
        win.setReleasedWhenClosed_(False)
        win.setOpaque_(False)
        win.setBackgroundColor_(AppKit.NSColor.clearColor())
        win.setHasShadow_(False)
        win.setIgnoresMouseEvents_(True)
        # Layer 1 of 2 keeping the overlay out of the model's input (layer 2: SCK filter).
        win.setSharingType_(AppKit.NSWindowSharingNone)
        win.setLevel_(AppKit.NSScreenSaverWindowLevel + level_offset)
        win.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        view = view_cls.alloc().initWithFrame_(((0.0, 0.0), frame[1]))
        view.controller = self
        win.setContentView_(view)
        win.orderFrontRegardless()
        return win, view

    def create_windows(self) -> None:
        """Create both windows (main thread)."""
        AppKit = self._AppKit
        ov_frame = _cocoa_frame(AppKit, self.display)
        # Markers sit one level above the HUD so the HUD never hides a click target.
        self.overlay_window, self.overlay_view = self._make_window(ov_frame, self._kit["OverlayView"], 1)

        if self.show_hud:
            self._create_hud()
        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(1.0 / 30.0, True, self._on_timer)

    def _create_hud(self) -> None:
        AppKit = self._AppKit
        hud_scr = _screen_for_display(AppKit, self.hud_display)
        if hud_scr is not None:
            vf = hud_scr.visibleFrame()
            vx, vy, vw, vh = vf.origin.x, vf.origin.y, vf.size.width, vf.size.height
        else:
            (vx, vy), (vw, vh) = _cocoa_frame(AppKit, self.hud_display)
        hw, hh = self.HUD_SIZE
        hud_frame = ((vx + vw - hw - 12.0, vy + vh - hh - 12.0), (hw, hh))
        self.hud_window, self.hud_view = self._make_window(hud_frame, self._kit["HudView"])

    def window_ids(self) -> List[int]:
        return [int(w.windowNumber()) for w in (self.overlay_window, self.hud_window) if w is not None]

    def set_status_probe(self, probe: Callable[[], Optional[str]]) -> None:
        self._status_probe = probe

    def set_calibration(self, on: bool) -> None:
        self.state.calibration = bool(on)
        self._calib_hud = bool(on)
        self._redraw()

    def set_banner(self, text: str, key: str = "paused") -> None:
        """Main thread: show (or clear with ``""``) a large status banner on the overlay."""
        if text != self.state.banner or key != self.state.banner_key:
            self.state.banner = text
            self.state.banner_key = key
            self._redraw()

    def set_visible(self, visible: bool) -> None:
        for w in (self.overlay_window, self.hud_window):
            if w is not None:
                if visible:
                    w.orderFrontRegardless()
                else:
                    w.orderOut_(None)

    def set_shareable(self, shareable: bool) -> None:
        AppKit = self._AppKit
        st = AppKit.NSWindowSharingReadOnly if shareable else AppKit.NSWindowSharingNone
        for w in (self.overlay_window, self.hud_window):
            if w is not None:
                w.setSharingType_(st)

    def _redraw(self) -> None:
        if self.overlay_view is not None:
            self.overlay_view.setNeedsDisplay_(True)
        if self.hud_view is not None:
            self.hud_view.setNeedsDisplay_(True)

    def _on_timer(self, _timer: Any) -> None:
        # Runs Python on the main thread ~30x/s, which also lets SIGINT handlers fire.
        if self._status_probe is not None:
            try:
                st = self._status_probe()
            except Exception:
                st = None
            if st and st != self.state.status:
                self.state.status = st
                self._hud_dirty = True
        if self.countdown is not None:
            if self.overlay_view is not None:
                self.overlay_view.setNeedsDisplay_(True)
            self._had_markers = True
        elif self.state.is_animating() or self._had_markers:
            if self.overlay_view is not None:
                self.overlay_view.setNeedsDisplay_(True)
            self._had_markers = self.state.is_animating()
        if self._hud_dirty and self.hud_view is not None:
            self.hud_view.setNeedsDisplay_(True)
            self._hud_dirty = False

    def close(self) -> None:
        if self._timer is not None:
            self._timer.invalidate()
            self._timer = None
        for w in (self.overlay_window, self.hud_window):
            if w is not None:
                w.orderOut_(None)
                w.close()
        self.overlay_window = self.hud_window = None
        self.overlay_view = self.hud_view = None

    # -- drawing (main thread) ---------------------------------------------------

    def _to_view(self, p: Tuple[float, float]) -> Tuple[float, float]:
        return (p[0] - self.display.origin_x_pt, p[1] - self.display.origin_y_pt)

    def _draw_overlay(self, view: Any) -> None:
        from skydive.mac.i18n import tr

        k = self._kit
        AppKit = self._AppKit
        bounds = view.bounds()
        AppKit.NSColor.clearColor().set()
        AppKit.NSRectFill(bounds)
        if self.state.calibration:
            for _name, (x, y, w, h) in calibration_rects(self.display.width_pt, self.display.height_pt):
                k["paint_stripes"](((x, y), (w, h)))
            return

        live = self.state.live_markers()
        import math

        # Trail: a faint line through recent anchored markers, older segments fainter.
        pts = [(self._to_view(m.point), a) for m, a, _ in live if m.point is not None and m.anchored]
        for i, ((p0, a0), (p1, a1)) in enumerate(zip(pts, pts[1:])):
            age_w = (i + 1) / max(1, len(pts) - 1)
            AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.22 * min(a0, a1) * age_w).setStroke()
            k["stroke_line"](p0, p1, 2.0)

        for idx, (m, a, age) in enumerate(live):
            newest = idx == len(live) - 1
            key = m.outcome or "info"
            dashed = m.outcome == "dry_run"
            bad = m.outcome in ("blocked", "declined", "error")
            p = self._to_view(m.point) if m.point is not None else (bounds.size.width / 2.0, 80.0)
            if m.anchored and m.kind in ("point", "drag", "scroll"):
                # ripple: two soft rings expanding (ease-out) for fresh markers
                for delay in (0.0, 0.25):
                    t = (age - delay) / 0.9
                    if 0.0 <= t < 1.0:
                        e = 1.0 - (1.0 - t) ** 3
                        k["rgba"](key, a * 0.55 * (1.0 - t)).setStroke()
                        k["ring"](p, 10.0 + 34.0 * e, 2.0)
                ring_r = 13.0 if newest else 8.0

                def core_marks(p: Tuple[float, float] = p, ring_r: float = ring_r, newest: bool = newest) -> None:
                    k["rgba"](key, a * (0.95 if newest else 0.6)).setStroke()
                    k["ring"](p, ring_r, 2.0 if newest else 1.5, dash=dashed)
                    AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, a).setFill()
                    k["dot"](p, 5.5 if newest else 4.0)
                    k["rgba"](key, a).setFill()
                    k["dot"](p, 4.0 if newest else 2.8)

                k["shadowed"](core_marks, 6.0, 0.35 * a)
                if m.atype == "double_click":
                    k["rgba"](key, a * 0.6).setStroke()
                    k["ring"](p, ring_r + 5.0, 1.2, dash=dashed)
                if bad:  # small coral "x" badge on the ring
                    bx, by = p[0] + ring_r * 0.75, p[1] - ring_r * 0.75

                    def x_badge(bx: float = bx, by: float = by) -> None:
                        k["rgba"](key, a).setFill()
                        k["dot"]((bx, by), 6.5)
                        AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, a).setStroke()
                        k["stroke_line"]((bx - 2.6, by - 2.6), (bx + 2.6, by + 2.6), 1.6)
                        k["stroke_line"]((bx + 2.6, by - 2.6), (bx - 2.6, by + 2.6), 1.6)

                    k["shadowed"](x_badge, 4.0, 0.3 * a)
            if m.kind == "drag" and m.end_point is not None and m.point is not None:
                k["rgba"](key, a * 0.85).setStroke()
                k["rgba"](key, a * 0.85).setFill()
                k["arrow"](p, self._to_view(m.end_point), 2.2)
                k["ring"](self._to_view(m.end_point), 6.0, 1.8, dash=dashed)
            if m.kind == "scroll" and m.scroll is not None:
                dx, dy = m.scroll
                n = math.hypot(dx, dy) or 1.0
                length = min(80.0, max(34.0, 34.0 + math.log1p(n) * 6.0))
                k["rgba"](key, a * 0.85).setStroke()
                k["rgba"](key, a * 0.85).setFill()
                # Quartz wheel: negative dy scrolls the view down, positive dx scrolls left.
                k["arrow"]((p[0], p[1]), (p[0] - dx / n * length, p[1] - dy / n * length), 2.4)
            if m.kind == "zoom" and m.rect is not None:
                self._draw_zoom_rect(m, key, a, newest, float(bounds.size.width))
                continue
            if newest or m.kind == "text" or not m.anchored:
                tag = OUTCOME_TEXT.get(m.outcome or "", m.outcome or "")
                body = m.action_text or m.atype
                if m.kind == "text" and m.label:
                    body = f"{m.atype}  “{m.label}”"
                if m.atype == "refuse":
                    body = f"{tr('Refused')}: {m.label}"
                    p = (bounds.size.width / 2.0 - 160.0, 70.0)
                elif m.after_zoom:
                    body = f"{body} · {tr('after zoom')}"
                left = p[0] > bounds.size.width - 420.0
                at = (p[0] - 24.0, p[1]) if left else (p[0] + 24.0, p[1])
                k["label_pill"](_one_line(body, 60 if m.atype != "refuse" else 90), tag, at, key, a, bounds.size.width, left)

        if self.state.banner:
            k["banner"](self.state.banner, self.state.banner_key, bounds.size.width)
        if self.countdown is not None:
            self._draw_countdown(bounds)

    def _draw_zoom_rect(self, m: Marker, key: str, a: float, newest: bool, bounds_w: float) -> None:
        """Zoom region: soft fill, outline with corner brackets and a magnifier tag at the top-left."""
        k = self._kit
        AppKit = self._AppKit
        assert m.rect is not None
        p1 = self._to_view((m.rect[0], m.rect[1]))
        p2 = self._to_view((m.rect[2], m.rect[3]))
        x, y = min(p1[0], p2[0]), min(p1[1], p2[1])
        w, h = abs(p2[0] - p1[0]), abs(p2[1] - p1[1])
        if w < 2.0 or h < 2.0:
            return
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x, y), (w, h)), 6.0, 6.0)
        k["rgba"](key, a * 0.10).setFill()
        path.fill()
        k["rgba"](key, a * (0.9 if newest else 0.55)).setStroke()
        path.setLineWidth_(2.0 if newest else 1.4)
        path.stroke()
        c = min(18.0, w / 3.0, h / 3.0)  # corner brackets
        k["rgba"](key, a).setStroke()
        for (cx, cy, sx, sy) in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            k["stroke_line"]((cx, cy + sy * c), (cx, cy), 3.0)
            k["stroke_line"]((cx, cy), (cx + sx * c, cy), 3.0)
        if newest:
            tag = OUTCOME_TEXT.get(m.outcome or "", m.outcome or "")
            k["label_pill"]("🔍 " + _one_line(m.label or m.action_text, 40), tag, (x, max(16.0, y - 18.0)), key, a, bounds_w, False)

    def _draw_countdown(self, bounds: Any) -> None:
        import math

        k = self._kit
        AppKit = self._AppKit
        point, t0, t_end, label = self.countdown  # type: ignore[misc]
        now = time.monotonic()
        p = self._to_view(point)
        r = 30.0
        k["rgba"]("blocked", 0.20).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(((p[0] - r, p[1] - r), (2 * r, 2 * r))).fill()
        AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.25).setStroke()
        k["ring"](p, r, 4.0)
        if t_end > 0:
            frac = max(0.0, min(1.0, (t_end - now) / max(0.01, t_end - t0)))
            secs = f"{max(0.0, t_end - now):.0f}" if t_end - now > 0.05 else "0"
        else:
            frac = 0.5 + 0.5 * math.sin(now * 3.0)
            secs = "⏎"
        arc = AppKit.NSBezierPath.bezierPath()
        # flipped view: clockwise from 12 o'clock
        arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_(p, r, -90.0, -90.0 + 360.0 * frac, False)
        arc.setLineWidth_(4.0)
        arc.setLineCapStyle_(AppKit.NSLineCapStyleRound)
        k["rgba"]("blocked", 0.95).setStroke()
        arc.stroke()
        s = AppKit.NSAttributedString.alloc().initWithString_attributes_(secs, {
            AppKit.NSFontAttributeName: _ui_font(20.0, "bold", AppKit=AppKit),
            AppKit.NSForegroundColorAttributeName: AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.98),
        })
        sz = s.size()
        s.drawAtPoint_((p[0] - sz.width / 2.0, p[1] - sz.height / 2.0))
        left = p[0] > bounds.size.width - 460.0
        at = (p[0] - r - 10.0, p[1]) if left else (p[0] + r + 10.0, p[1])
        k["label_pill"](_one_line(label, 70), "", at, "blocked", 1.0, bounds.size.width, left)

    def _draw_hud(self, view: Any) -> None:
        k = self._kit
        AppKit = self._AppKit
        b = view.bounds()
        AppKit.NSColor.clearColor().set()
        AppKit.NSRectFill(b)
        if self._calib_hud:
            k["paint_stripes"](((0.0, 0.0), (b.size.width, b.size.height)))
            return
        bg = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(b, 10.0, 10.0)
        AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.06, 0.78).setFill()
        bg.fill()
        y = 10.0
        lh = 15.0
        for i, (text, key) in enumerate(self.state.hud_lines()):
            if y + lh > b.size.height - 6.0:
                break
            size = 12.0 if i == 0 else 11.0
            attrs = k["text_attrs"](k["rgba"](key, 1.0), size, bold=(i in (0, 1)))
            s = AppKit.NSAttributedString.alloc().initWithString_attributes_(text, attrs)
            s.drawInRect_(((12.0, y), (b.size.width - 24.0, lh + 2.0)))
            y += lh + (3.0 if i == 0 else 0.0)

    # -- observer hooks (any thread) -------------------------------------------------

    def feed_tick(self, rec: Dict[str, Any]) -> None:
        """Main-thread: apply one tick summary and refresh both windows."""
        self.state.tick(rec)
        self._hud_dirty = True
        self._redraw()

    def _post(self, fn: Callable[..., None], *args: Any) -> None:
        def _apply() -> None:
            fn(*args)
            self._hud_dirty = True
            if self.overlay_view is not None:
                self.overlay_view.setNeedsDisplay_(True)

        try:
            self.call_on_main(_apply, wait=False)
        except Exception as exc:  # pragma: no cover
            self._log(f"[viz] post failed: {exc!r}")

    def on_session_start(self, agent: "MacDesktopAgent", goal: str) -> None:
        d = agent.display
        self._post(
            lambda: self.state.session_start(
                goal=goal,
                backend=str(agent.config.backend),
                dry_run=bool(getattr(agent._controller, "dry_run", agent.config.dry_run)),
                display_desc=f"{d.width_pt:.0f}×{d.height_pt:.0f}pt",
            )
        )

    def on_user_input(self, text: str, timestamp_s: float) -> None:
        self._post(self.state.user_input, text)

    def on_tick(self, event: "TickEvent") -> None:
        self._post(self.state.tick, tick_summary(event))

    def on_session_end(self, history: Sequence["TickTelemetry"], reason: str) -> None:
        self._post(self.state.session_end, reason)


# ---------------------------------------------------------------------------
# Capture-exclusion self-test (call from a worker thread while the run loop runs)
# ---------------------------------------------------------------------------


@dataclass
class CaptureProbe:
    """One capturer (= one display) and the normalized regions where our windows are painted."""

    label: str
    capturer: Any
    regions: Dict[str, Tuple[float, float, float, float]]
    target_size: Optional[Tuple[int, int]] = None


def window_norm_rect(AppKit: Any, frame: Any, display: "DisplayInfo") -> Optional[Tuple[float, float, float, float]]:
    """Cocoa window ``frame`` -> display-normalized ``(x0, y0, x1, y1)`` (top-left origin), clipped; None if off-display."""
    (dx, dy), (dw, dh) = _cocoa_frame(AppKit, display)
    x0 = (frame.origin.x - dx) / dw
    x1 = (frame.origin.x + frame.size.width - dx) / dw
    y0 = 1.0 - (frame.origin.y + frame.size.height - dy) / dh
    y1 = 1.0 - (frame.origin.y - dy) / dh
    x0, x1, y0, y1 = max(0.0, x0), min(1.0, x1), max(0.0, y0), min(1.0, y1)
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return None
    return (x0, y0, x1, y1)


def verify_exclusion_multi(
    probes: Sequence[CaptureProbe],
    *,
    set_calibration: Callable[[bool], None],
    set_shareable: Callable[[bool], None],
    settle_s: float = 0.5,
    evidence_dir: Optional[str | Path] = None,
) -> ExclusionReport:
    """Measure that our windows never show up in any probe's capturer frames.

    ``set_calibration`` / ``set_shareable`` must marshal to the main thread themselves.
    1. baseline; 2. calibration stripes painted (must be absent); 3. positive control:
    windows capturable and SCK exclusion off (must be present); 4. exclusion restored
    (must be absent).
    """
    probes = [p for p in probes if p.regions]

    def measure() -> Tuple[Dict[str, float], Dict[str, Any]]:
        vals: Dict[str, float] = {}
        imgs: Dict[str, Any] = {}
        for p in probes:
            img = p.capturer.capture_frame(target_size=p.target_size) if p.target_size else p.capturer.capture_frame()
            imgs[p.label] = img
            for n, r in p.regions.items():
                vals[f"{p.label}:{n}"] = stripe_fraction(img, r)
        return vals, imgs

    saved = [
        (p.capturer, set(getattr(p.capturer, "excluded_window_ids", set())), bool(getattr(p.capturer, "exclude_current_process_windows", False)))
        for p in probes
    ]
    excluded_seen: List[int] = []
    try:
        base, _ = measure()
        set_calibration(True)
        time.sleep(settle_s)
        neg, img_neg = measure()
        for p in probes:
            excluded_seen.extend(int(w) for w in (getattr(p.capturer, "last_excluded_window_ids", []) or []))
        for cap, _ids, _own in saved:
            if hasattr(cap, "excluded_window_ids"):
                cap.excluded_window_ids = set()
                cap.exclude_current_process_windows = False
        set_shareable(True)
        time.sleep(settle_s)
        pos, img_pos = measure()
    finally:
        set_shareable(False)
        for cap, ids, own in saved:
            if hasattr(cap, "excluded_window_ids"):
                cap.excluded_window_ids = ids
                cap.exclude_current_process_windows = own
    try:
        time.sleep(settle_s)
        neg2, img_neg2 = measure()
    finally:
        set_calibration(False)

    if evidence_dir is not None:
        ev = Path(evidence_dir)
        ev.mkdir(parents=True, exist_ok=True)
        for label in img_neg:
            img_neg[label].save(ev / f"{label}_shown_excluded.png")
            img_pos[label].save(ev / f"{label}_positive_control_capturable.png")
            img_neg2[label].save(ev / f"{label}_shown_reexcluded.png")

    regions = {n: {"baseline": base[n], "negative": neg[n], "positive": pos[n], "negative_after": neg2[n]} for n in base}
    ok, verdict = evaluate_exclusion(regions)
    backends = sorted({str(getattr(p.capturer, "backend", type(p.capturer).__name__)) for p in probes})
    return ExclusionReport(
        ok=ok,
        verdict=verdict,
        capture_backend=",".join(backends),
        excluded_window_ids=sorted(set(excluded_seen)),
        regions=regions,
    )


def overlay_probe_regions(ctrl: "OverlayController") -> Dict[str, Tuple[float, float, float, float]]:
    """Calibration patches of the marker overlay (+ HUD if it is on the same display)."""
    disp = ctrl.display
    regions: Dict[str, Tuple[float, float, float, float]] = {}
    for name, (x, y, w, h) in calibration_rects(disp.width_pt, disp.height_pt):
        regions[name] = (x / disp.width_pt, y / disp.height_pt, (x + w) / disp.width_pt, (y + h) / disp.height_pt)
    if ctrl.hud_window is not None and ctrl.hud_display.display_id == disp.display_id:
        r = window_norm_rect(ctrl._AppKit, ctrl.call_on_main(lambda: ctrl.hud_window.frame()), disp)
        if r is not None:
            regions["hud"] = r
    return regions


def verify_capture_exclusion(
    ctrl: OverlayController,
    capturer: Any,
    *,
    target_size: Optional[Tuple[int, int]] = None,
    settle_s: float = 0.5,
    evidence_dir: Optional[str | Path] = None,
) -> ExclusionReport:
    """Self-test for the overlay (+ HUD) on the agent's display through ``capturer``."""
    probe = CaptureProbe("target", capturer, overlay_probe_regions(ctrl), target_size)
    return verify_exclusion_multi(
        [probe],
        set_calibration=lambda on: ctrl.call_on_main(ctrl.set_calibration, on),
        set_shareable=lambda on: ctrl.call_on_main(ctrl.set_shareable, on),
        settle_s=settle_s,
        evidence_dir=evidence_dir,
    )


# ---------------------------------------------------------------------------
# Runner: AppKit on the main thread, agent on a worker thread
# ---------------------------------------------------------------------------


def _stop_app(AppKit: Any) -> None:
    app = AppKit.NSApplication.sharedApplication()
    app.stop_(None)
    # stop_ only takes effect after the next event; post a no-op one.
    ev = AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
        AppKit.NSEventTypeApplicationDefined, (0.0, 0.0), 0, 0.0, 0, None, 0, 0, 0
    )
    app.postEvent_atStart_(ev, True)


def _install_esc_monitor(AppKit: Any, safety_monitor: Any) -> Any:
    from skydive.mac.input_control import MACOS_KEYCODES

    esc = MACOS_KEYCODES["escape"]

    def _handler(event: Any) -> None:
        try:
            if int(event.keyCode()) == esc:
                safety_monitor.record_escape_press()
        except Exception:
            pass

    return AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(AppKit.NSEventMaskKeyDown, _handler)


def run_with_overlay(
    agent: "MacDesktopAgent",
    goal: str,
    *,
    max_ticks: int = 0,
    interactive_stdin: bool = True,
    hud_display_index: Optional[int] = None,
    selftest_evidence_dir: Optional[str] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> int:
    """Run ``agent`` with the live overlay. Returns a process exit code."""
    if sys.platform != "darwin":
        raise RuntimeError("--viz requires macOS (AppKit).")
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("run_with_overlay must be called from the main thread (AppKit).")
    log = log_fn or agent._log
    kit = _appkit_classes()
    AppKit = kit["AppKit"]

    status = agent._preflight()  # resolves display, builds capturer/controller
    capturer = agent._capturer
    hud_display = agent.display
    if hud_display_index is not None and status.displays:
        hud_display = status.displays[min(max(0, int(hud_display_index)), len(status.displays) - 1)]

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    ctrl = OverlayController(agent.display, hud_display=hud_display, log_fn=log)
    ctrl.create_windows()
    # Layer 2: drop our windows (and anything else this process draws) from the SCK filter.
    if hasattr(capturer, "excluded_window_ids"):
        capturer.excluded_window_ids = set(ctrl.window_ids())
        capturer.exclude_current_process_windows = True
    elif getattr(capturer, "backend", None) is not None:
        log("[viz] capturer has no window-exclusion support; relying on NSWindowSharingNone (verified below).")

    sm = agent.safety_monitor
    ctrl.set_status_probe(lambda: f"STOPPING ({sm.stop_reason})" if sm.is_stopped and not ctrl.state.status.startswith("ended") else None)

    # Esc+Esc: the global monitor needs the main run loop, so install it here.
    want_esc = bool(agent.config.enable_global_hotkey_monitor)
    agent.config.enable_global_hotkey_monitor = False
    esc_monitor = _install_esc_monitor(AppKit, sm) if want_esc else None

    agent.observers.append(ctrl)
    outcome: Dict[str, Any] = {"code": 0}
    sigint_count = {"n": 0}

    def _on_sigint(_signum: int, _frame: Any) -> None:
        sigint_count["n"] += 1
        if sigint_count["n"] == 1:
            sm.trigger_stop("ctrl_c")
            log("Ctrl+C: stopping after the current tick (press Ctrl+C again to force quit).")
        else:
            log("Ctrl+C again: forcing shutdown.")
            outcome["forced"] = True
            _stop_app(AppKit)

    prev_sigint = signal.signal(signal.SIGINT, _on_sigint)

    def _worker() -> None:
        try:
            report = verify_capture_exclusion(
                ctrl, capturer, target_size=agent.config.target_size, evidence_dir=selftest_evidence_dir
            )
            log(report.format())
            if not report.ok:
                log("[viz] refusing to start: the overlay could leak into the model's input. Run without --viz.")
                outcome["code"] = 3
                return
            if sm.is_stopped:
                log(f"Stopped before start ({sm.stop_reason}).")
                return
            agent.run(goal=goal, max_ticks=max_ticks, interactive_stdin=interactive_stdin)
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            try:
                ctrl.call_on_main(lambda: _stop_app(AppKit), wait=False)
            except Exception:
                pass

    worker = threading.Thread(target=_worker, name="skyduplex-agent", daemon=True)
    worker.start()
    try:
        app.run()
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if esc_monitor is not None:
            AppKit.NSEvent.removeMonitor_(esc_monitor)
        if outcome.get("forced") and worker.is_alive():
            # Unblock a worker stuck in a long decode by closing the backend.
            threading.Thread(target=lambda: _safe_close(agent.backend), daemon=True).start()
        worker.join(timeout=3.0 if outcome.get("forced") else None)
        if ctrl in agent.observers:
            agent.observers.remove(ctrl)
        ctrl.close()
    if "error" in outcome:
        raise outcome["error"]
    if outcome.get("forced"):
        return 130
    return int(outcome["code"])


def _safe_close(backend: Any) -> None:
    try:
        backend.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Standalone demo / self-test (no model, no input dispatch)
# ---------------------------------------------------------------------------


def _demo_ticks(display: "DisplayInfo") -> List[Dict[str, Any]]:
    def pt(nx: float, ny: float) -> List[float]:
        return list(display.norm_to_logical_point(nx, ny))

    return [
        {"tick": 0, "mode": "think", "think": "Find the search field first.", "text": "", "action": None, "action_text": None},
        {"tick": 1, "mode": "act", "action_text": "click(300,200)", "outcome": "dry_run", "guard_status": "dispatched",
         "action": {"type": "click", "kind": "point", "label": "", "logical_point": pt(0.30, 0.20)}},
        {"tick": 2, "mode": "act", "action_text": 'type("hello")', "outcome": "dry_run", "guard_status": "dispatched",
         "action": {"type": "type", "kind": "text", "label": "hello"}},
        {"tick": 3, "mode": "act", "action_text": "drag(500,500,700,600)", "outcome": "executed", "guard_status": "dispatched",
         "action": {"type": "drag", "kind": "drag", "label": "", "logical_point": pt(0.5, 0.5), "logical_end_point": pt(0.7, 0.6)}},
        {"tick": 4, "mode": "act", "action_text": "scroll(400,700,-300)", "outcome": "dry_run", "guard_status": "dispatched",
         "action": {"type": "scroll", "kind": "scroll", "label": "dx=0 dy=-300", "logical_point": pt(0.4, 0.7), "scroll": [0, -300]}},
        {"tick": 5, "mode": "act", "action_text": "click(800,300)", "outcome": "blocked", "guard_status": "rejected: target_changed",
         "action": {"type": "click", "kind": "point", "label": "", "logical_point": pt(0.8, 0.3)}},
        {"tick": 6, "mode": "say", "text": "Done with the demo.", "action": None},
        {"tick": 7, "mode": "wait", "next_wait_sec": 1.0, "action": None},
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m skydive.mac.visualizer [--display N] [--evidence DIR] [--demo-seconds S]``.

    Shows the overlay with demo markers on the chosen display, runs the
    capture-exclusion self-test through :class:`MacScreenCapturer`, prints the
    measurement, and exits. Never dispatches input and loads no model.
    """
    from skydive.mac.capture import MacScreenCapturer
    from skydive.mac.client import _select_display
    from skydive.mac.permissions import check_macos_permissions

    p = argparse.ArgumentParser(prog="skyduplex-viz-selftest", description=main.__doc__)
    p.add_argument("--display", type=int, default=0)
    p.add_argument("--hud-display", type=int, default=None)
    p.add_argument("--capture-backend", default="auto")
    p.add_argument("--evidence", default=None, help="Directory to save the captured frames used as evidence.")
    p.add_argument("--demo-seconds", type=float, default=3.0, help="How long to show demo markers after the test.")
    args = p.parse_args(list(argv) if argv is not None else None)

    status = check_macos_permissions(prompt=False)
    display = _select_display(status, args.display)
    hud_display = display if args.hud_display is None else _select_display(status, args.hud_display)
    capturer = MacScreenCapturer(backend=args.capture_backend, display_index=args.display, display_id=display.display_id)

    kit = _appkit_classes()
    AppKit = kit["AppKit"]
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    ctrl = OverlayController(display, hud_display=hud_display)
    ctrl.create_windows()
    capturer.excluded_window_ids = set(ctrl.window_ids())
    capturer.exclude_current_process_windows = True
    result: Dict[str, Any] = {}

    def _marker_diff(a: Any, b: Any, pts: List[List[float]]) -> List[float]:
        """Mean abs RGB difference in a 70x70pt box around each marker point."""
        A = np.asarray(a).astype(np.int32)
        B = np.asarray(b).astype(np.int32)
        h, w = A.shape[:2]
        out = []
        for lx, ly in pts:
            nx, ny = display.logical_point_to_norm(lx, ly)
            rx, ry = 35.0 / display.width_pt * w, 35.0 / display.height_pt * h
            c0, c1 = int(max(0, nx * w - rx)), int(min(w, nx * w + rx))
            r0, r1 = int(max(0, ny * h - ry)), int(min(h, ny * h + ry))
            out.append(float(np.abs(A[r0:r1, c0:c1] - B[r0:r1, c0:c1]).mean()))
        return out

    def _worker() -> None:
        try:
            ctrl.call_on_main(
                lambda: ctrl.state.session_start(
                    goal="(visualizer self-test: demo markers, no model, no input)",
                    backend="demo",
                    dry_run=True,
                    display_desc=f"{display.width_pt:.0f}x{display.height_pt:.0f}pt",
                )
            )
            time.sleep(0.3)
            result["report"] = verify_capture_exclusion(ctrl, capturer, evidence_dir=args.evidence)

            # Second measurement with the real markers + HUD (not the stripe pattern).
            demo = _demo_ticks(display)
            pts = [r["action"]["logical_point"] for r in demo if r.get("action") and r["action"].get("logical_point")]
            for rec in demo:
                ctrl.call_on_main(ctrl.feed_tick, rec)
            time.sleep(0.5)
            shown_excluded = capturer.capture_frame()
            capturer.excluded_window_ids = set()
            capturer.exclude_current_process_windows = False
            ctrl.call_on_main(ctrl.set_shareable, True)
            time.sleep(0.5)
            try:
                shown_capturable = capturer.capture_frame()
            finally:
                ctrl.call_on_main(ctrl.set_shareable, False)
                capturer.excluded_window_ids = set(ctrl.window_ids())
                capturer.exclude_current_process_windows = True
            ctrl.call_on_main(ctrl.set_visible, False)
            time.sleep(0.5)
            hidden = capturer.capture_frame()
            ctrl.call_on_main(ctrl.set_visible, True)
            result["marker_diff_excluded"] = _marker_diff(shown_excluded, hidden, pts)
            result["marker_diff_capturable"] = _marker_diff(shown_capturable, hidden, pts)
            if args.evidence:
                ev = Path(args.evidence)
                shown_excluded.save(ev / "demo_markers_excluded.png")
                shown_capturable.save(ev / "demo_markers_capturable.png")
                hidden.save(ev / "demo_overlay_hidden.png")
            time.sleep(max(0.0, args.demo_seconds))
        except BaseException as exc:
            result["error"] = exc
        finally:
            ctrl.call_on_main(lambda: _stop_app(AppKit), wait=False)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    app.run()
    t.join(timeout=5)
    ctrl.close()
    capturer.close()
    if "error" in result:
        raise result["error"]
    report = result["report"]
    print(report.format())
    exc_d = result.get("marker_diff_excluded", [])
    cap_d = result.get("marker_diff_capturable", [])
    print("demo-marker check (mean |RGB diff| vs. overlay hidden, 70pt box per marker):")
    print("  excluded (as the model sees it): " + ", ".join(f"{v:.2f}" for v in exc_d))
    print("  capturable (positive control):   " + ", ".join(f"{v:.2f}" for v in cap_d))
    markers_ok = bool(exc_d) and max(exc_d) < 2.0 and min(cap_d) > 5.0
    print(f"  -> {'PASS' if markers_ok else 'FAIL/INCONCLUSIVE'}")
    return 0 if (report.ok and markers_ok) else 3


__all__ = [
    "CaptureProbe",
    "ExclusionReport",
    "Marker",
    "OverlayController",
    "OverlayState",
    "calibration_rects",
    "evaluate_exclusion",
    "run_with_overlay",
    "stripe_fraction",
    "tick_summary",
    "verify_capture_exclusion",
    "verify_exclusion_multi",
    "window_norm_rect",
]


if __name__ == "__main__":
    raise SystemExit(main())
