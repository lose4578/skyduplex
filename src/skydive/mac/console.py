"""Resident SkyDuplex console: a foreground window to command the desktop agent across tasks.

Launch: ``skyduplex mac --console --gguf M.gguf --mmproj mmproj.gguf`` (or
``python -m skydive.mac.console ...``). Two layouts (``--ui``):

* ``split`` (default with a second display): a console window on a display other than the
  agent's target display (:mod:`skydive.mac.console_ui`), described below.
* ``overlay`` (default with a single display): Skydive-style, everything floats on the agent's
  display -- actions drawn on the page, a floating input bar with a status orb, an expandable
  timeline above it, a status capsule and toasts top right (:mod:`skydive.mac.console_overlay`).
  The bar steps aside (transparent + click-through) for the model's clicks under it
  (:attr:`GatedController.dodge`) and the cursor resting on it is not a mouse takeover
  (:attr:`ConsoleSafetyMonitor.exempt_rects`).

The split console window offers:

* a chat-like timeline (goal and hints, think / say / actions with outcome badges and the
  frame the model saw, collapsed waits), a status pill (Running / Waiting N s / Paused / Held)
  and a banner that says why the agent is held and how to resume;
* an input box (IME-capable ``NSTextField``): with a task running, text is live user input
  (``backend.send_user_input``); with no task running, it starts a new task with that goal;
  slash commands ``/stop /pause /go /new <goal> /dry /compact /quit``;
* Send, Pause/Resume, Stop task, New task, a Dry-run | Execute switch (Dry-run by default,
  Execute asks for confirmation), Open replay.

Safety model
------------
* **Auto-pause while composing** (:func:`compose_state`). While the user types in the focused
  box (incl. IME marked text), action dispatch is paused; an empty focused box or a draft left
  behind only holds briefly (8 s / 15 s). While paused: the in-flight action is rejected through the normal guard path
  (``verify_action(user_input_pending=True)`` -> ``report_action_result(dispatched=False)``), a
  last-moment :class:`GatedController` check blocks anything that slips past the guard, and the
  loop then holds (no new decode) until Send / Esc / Resume.
* **Mouse takeover** on the target display holds only the action right after a move
  (movement-based, :class:`ConsoleSafetyMonitor`), never every later action.
* **Keyboard focus.** After Send / Esc the console hands focus back to the app on the target
  display; a keyboard action while the console is still active first retries that hand-back and
  otherwise is rejected through the guard (the model gets ``rejected: user_input_pending``).
* **Placement.** The console is interactive, so it never sits on the target display unless
  there is no other display. In that case Execute is refused unless
  ``--allow-console-on-target``; even then any action whose point lies under the console window
  is blocked.
* **Never seen by the model.** Console, overlay and alerts use ``NSWindowSharingNone`` and are
  dropped from the ScreenCaptureKit filter (by window id and by this process). A startup
  self-test paints calibration stripes into every window, captures each involved display
  through :class:`MacScreenCapturer`, and requires them to be absent with a positive control.
  If it fails, no task can start.
* Esc+Esc (global + local key monitors) stops the running task; Ctrl+C in the terminal stops
  the task and quits (twice: force quit).

Backend lifecycle: the backend is created and warmed up once (weights loaded / server reached)
on the worker thread and reused for every task. Per task only the session is reset:
``connect(goal=...)`` again; between tasks :func:`end_task_session` ends the session without
unloading weights. All backend calls run on the single worker thread (AppKit owns the main
thread), which also keeps the in-process llama.cpp backend off the AppKit thread.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import queue
import re
import signal
import os
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from skydive.mac.backends import (
    BackendGuardResult,
    BackendTurn,
    LocalGGUFBackend,
    LocalPyTorchBackend,
    MacAgentBackend,
    WebSocketBackend,
)
from skydive.mac.client import MacClientConfig, MacDesktopAgent, TickEvent, TickTelemetry, _select_display
from skydive.mac.console_config import DEFAULT_TASK_HINT
from skydive.mac.input_control import ActionExecutionResult, HumanSafetyMonitor, MacInputController
from skydive.mac.permissions import DisplayInfo, PermissionStatus, check_macos_permissions
from skydive.mac.recorder import SessionRecorder, build_replay, open_in_browser
from skydive.protocol.ir import ActionStep

KEYBOARD_ACTIONS = {"type", "key", "hotkey", "click_and_type", "select"}

# ---------------------------------------------------------------------------
# Thread-safe core (no AppKit; unit-testable)
# ---------------------------------------------------------------------------


class DispatchGate:
    """Pause state shared by the UI (main thread) and the agent loop (worker thread)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._explicit = False
        self._composing = False
        self._dictating = False  # voice input: from hotkey press until the transcript is sent / fails

    @property
    def paused(self) -> bool:
        with self._cond:
            return self._explicit or self._composing or self._dictating

    @property
    def reason(self) -> Optional[str]:
        with self._cond:
            if self._dictating:
                return "dictating"
            if self._composing:
                return "composing"
            if self._explicit:
                return "paused"
            return None

    @property
    def explicit(self) -> bool:
        with self._cond:
            return self._explicit

    @property
    def composing(self) -> bool:
        with self._cond:
            return self._composing

    @property
    def dictating(self) -> bool:
        with self._cond:
            return self._dictating

    def set_explicit(self, on: bool) -> None:
        with self._cond:
            self._explicit = bool(on)
            self._cond.notify_all()

    def set_composing(self, on: bool) -> None:
        with self._cond:
            self._composing = bool(on)
            self._cond.notify_all()

    def set_dictating(self, on: bool) -> None:
        """Voice input owns this flag (:class:`skydive.mac.voice.VoiceInput`): set on the hotkey
        press, cleared by an event (transcript sent, error, cancel) -- never by a timer."""
        with self._cond:
            self._dictating = bool(on)
            self._cond.notify_all()

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def wait_for_wake(self, predicate: Callable[[], bool], abort: Callable[[], bool]) -> bool:
        """Block at 0% CPU / 0 FPS until ``predicate()`` becomes True or ``abort()`` fires."""
        with self._cond:
            while not abort():
                if predicate():
                    return True
                self._cond.wait(0.1)
            return False

    def sleep(self, seconds: float, abort: Callable[[], bool]) -> None:
        """Sleep ``seconds``, then keep holding while paused; returns early once ``abort()``."""
        deadline = time.monotonic() + max(0.0, float(seconds))
        with self._cond:
            while not abort():
                now = time.monotonic()
                if now < deadline:
                    self._cond.wait(min(deadline - now, 0.1))
                elif self._explicit or self._composing or self._dictating:
                    self._cond.wait(0.1)
                else:
                    return


def _point_in_rect(p: Tuple[float, float], rect: Tuple[float, float, float, float], margin: float = 0.0) -> bool:
    x, y, w, h = rect
    return (x - margin) <= p[0] <= (x + w + margin) and (y - margin) <= p[1] <= (y + h + margin)


Rect = Tuple[float, float, float, float]


def points_in_rects(points: Sequence[Tuple[float, float]], rects: Sequence[Rect], margin: float = 0.0) -> List[int]:
    """Indices of ``rects`` (global Quartz points, top-left origin) that contain any of ``points``."""
    return [i for i, r in enumerate(rects) if any(_point_in_rect(p, r, margin) for p in points)]


def step_points(display: DisplayInfo, step: ActionStep) -> List[Tuple[float, float]]:
    """Global logical points an action touches (its point and, for drag, its end point)."""
    pts: List[Tuple[float, float]] = []
    if step.has_point:
        pts.append(display.norm_to_logical_point(step.x, step.y))  # type: ignore[arg-type]
    if step.end_x is not None and step.end_y is not None:
        pts.append(display.norm_to_logical_point(step.end_x, step.end_y))
    return pts


class ConsoleSafetyMonitor(HumanSafetyMonitor):
    """:class:`HumanSafetyMonitor` that also reports console pause / queued input as user input.

    ``consume_user_override`` is read by the agent right before the fresh-frame guard, so
    returning True there rejects the pending action as ``user_input_pending`` (normal ack path).

    Mouse takeover is *recent movement* on the target display, not "cursor is far from the last
    synthetic click": each detected move re-baselines to where the cursor now is, and a move only
    holds actions for ``override_hold_s``. (The base class latches on distance to the last
    synthetic cursor, which only moves on a dispatch; once the user had moved the mouse and left
    it on the target display, every later action was rejected and nothing ever re-baselined.)
    Cursor positions outside the target display (e.g. the user working in the console on
    another screen) and inside ``exempt_rects()`` (the overlay console's input bar / panel on the
    target display) do not count.
    """

    def __init__(
        self,
        gate: DispatchGate,
        *,
        target_bounds: Optional[Tuple[float, float, float, float]] = None,
        override_hold_s: float = 2.0,
        **kw: Any,
    ) -> None:
        super().__init__(**kw)
        self.gate = gate
        self.target_bounds = target_bounds
        self.override_hold_s = float(override_hold_s)
        self.extra_pending: Callable[[], bool] = lambda: False
        # Interactive console UI on the target display (overlay mode: input bar, expanded panel).
        # The cursor resting there is the user talking to the agent, not taking over the screen.
        self.exempt_rects: Callable[[], Sequence[Rect]] = lambda: ()
        self.last_override_s: Optional[float] = None
        self.last_hold: Optional[Tuple[float, str]] = None  # (monotonic, reason) of the last held action

    def check_mouse_override(self, current_x_pt: float, current_y_pt: float, threshold_pt: Optional[float] = None) -> bool:
        if self.target_bounds is not None and not _point_in_rect((current_x_pt, current_y_pt), self.target_bounds):
            return False
        try:
            rects = list(self.exempt_rects() or ())
        except Exception:
            rects = []
        if points_in_rects([(current_x_pt, current_y_pt)], rects, margin=6.0):
            # On the console UI: not a takeover. Re-baseline (only if there is a baseline, i.e. Execute)
            # so that moving from the console back onto the page later still counts as a move.
            with self._lock:
                if self._last_synthetic_cursor is not None:
                    self._last_synthetic_cursor = (float(current_x_pt), float(current_y_pt))
            return False
        hit = super().check_mouse_override(current_x_pt, current_y_pt, threshold_pt=threshold_pt)
        if hit:
            self.last_override_s = time.monotonic()
            self.record_synthetic_cursor(current_x_pt, current_y_pt)  # movement-based: re-baseline here
        return hit

    def poll_cursor_override(self, *, quartz_module: Optional[Any] = None, threshold_pt: Optional[float] = None) -> bool:
        cur = current_cursor()
        if cur is None:
            return False
        return self.check_mouse_override(cur[0], cur[1], threshold_pt=threshold_pt)

    def mouse_recent(self, now: Optional[float] = None) -> bool:
        t = self.last_override_s
        return t is not None and ((time.monotonic() if now is None else now) - t) <= self.override_hold_s

    def hold_reason(self) -> Optional[str]:
        """Why an action would be held right now: ``dictating`` / ``composing`` / ``paused`` / ``input`` / ``mouse`` / None."""
        if self.gate.paused:
            return self.gate.reason
        if self.extra_pending():
            return "input"
        if self.mouse_recent():
            return "mouse"
        return None

    def consume_user_override(self) -> bool:
        """True (= hold the pending action) while paused / composing, with queued console input,
        or when the mouse moved on the target display since the last check and recently."""
        latched = super().consume_user_override()
        reason: Optional[str] = self.gate.reason if self.gate.paused else None
        if reason is None and self.extra_pending():
            reason = "input"
        if reason is None and latched and self.mouse_recent():
            reason = "mouse"
        if reason is not None:
            self.last_hold = (time.monotonic(), reason)
        return reason is not None

    def rebaseline(self, *, dispatching: bool, cursor: Optional[Tuple[float, float]] = None) -> None:
        """Forget earlier mouse use. With real dispatch, the current cursor becomes the new baseline."""
        with self._lock:
            self._user_override_detected = False
            self._last_synthetic_cursor = None
        self.last_override_s = None
        if dispatching:
            if cursor is None:
                cursor = current_cursor()
            if cursor is not None:
                self.record_synthetic_cursor(cursor[0], cursor[1])


def current_cursor() -> Optional[Tuple[float, float]]:
    try:
        import Quartz  # type: ignore[import-not-found]

        loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return (float(loc.x), float(loc.y))
    except Exception:
        return None


class GatedController(MacInputController):
    """Last-moment dispatch gate. Blocked actions return an error, which the agent reports via
    ``report_action_result(dispatched=False, error="blocked: ...")``. Applied in dry-run too, so a
    dry-run shows what Execute would do (except the keyboard-focus rule, which only matters
    when keys are really posted).

    Keyboard actions while the console is the active app: :meth:`pre_dispatch_block_reason`
    (called by the agent *before* the fresh-frame guard) first hands focus back to the app the
    agent works in (``reclaim_focus``); if the console still has focus, the action is held via the
    guard, so the model gets ``rejected: user_input_pending`` before any attempt to type.
    """

    def __init__(self, *args: Any, gate: DispatchGate, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.gate = gate
        self.console_rect: Callable[[], Optional[Tuple[float, float, float, float]]] = lambda: None
        self.console_active: Callable[[], bool] = lambda: False
        self.reclaim_focus: Callable[[], bool] = lambda: False  # UI: give focus back; True = console inactive now
        # Overlay mode: move our interactive windows out of the way of a real pointer action whose
        # points lie under them. Returns a restore callable (or None if nothing was in the way);
        # raising means "could not get out of the way" and blocks the action.
        self.dodge: Callable[[List[Tuple[float, float]]], Optional[Callable[[], None]]] = lambda pts: None
        self.last_hold: Optional[Tuple[float, str]] = None  # (monotonic, reason)
        # Sensitive-action confirmation (Execute only; see skydive.mac.console_confirm).
        self.confirm_mode = "off"
        self.confirm_seconds = 3.0
        # UI: (step, why, seconds (0 = wait for approval), logical point or None) -> True = go ahead.
        # Called on the worker thread; blocks until answered / the countdown ran out.
        self.confirm_action: Callable[[ActionStep, str, float, Optional[Tuple[float, float]]], bool] = lambda *a: True
        self._turn_text: Tuple[str, ...] = ()
        self.approved_step: Optional[ActionStep] = None
        self.post_wait_guard: Optional[Callable[[ActionStep], Optional[str]]] = None
        self.pre_action_delay_s = 0.0  # "slow" action pace: pause before each real action

    def note_turn(self, turn: Any) -> None:
        """Agent hook (before dispatch): remember the model's think / say text of this turn."""
        self._turn_text = tuple(str(x) for x in (getattr(turn, "think", None), getattr(turn, "text", None)) if x)

    def confirm_reason(self, step: ActionStep) -> Optional[str]:
        from skydive.mac.console_confirm import confirm_needed

        return confirm_needed(self.confirm_mode, step, self._turn_text, dry_run=self.dry_run)

    def _hold(self, reason: str) -> str:
        self.last_hold = (time.monotonic(), reason)
        return reason

    def focus_block_reason(self, step: ActionStep, *, reclaim: bool = True) -> Optional[str]:
        if self.dry_run or step.action_type not in KEYBOARD_ACTIONS or self.gate.paused:
            return None
        if not self.console_active():
            return None
        if reclaim:
            try:
                if self.reclaim_focus() and not self.console_active():
                    return None
            except Exception as exc:  # pragma: no cover
                if self._log_fn is not None:
                    self._log_fn(f"[CONSOLE] focus hand-back failed: {exc!r}")
        return self._hold("console has keyboard focus")

    CLICK_SETTLE_S = 0.12  # let the click land (and move keyboard focus) before typing

    def after_click_before_keys(self, step: ActionStep) -> None:
        """``click_and_type`` / ``select``: after the click, before any keystroke. If the console
        holds keyboard focus now (the click landed on its input box, or focus never left it), the
        text would be typed into the console: hand focus back, and type nothing if that fails."""
        time.sleep(self.CLICK_SETTLE_S)
        try:
            active = bool(self.console_active())
        except Exception:
            active = False
        if not active:
            return
        if self._log_fn is not None:
            self._log_fn(f"[CONSOLE] {step.action_type}: the console has keyboard focus after the click; handing it back")
        try:
            if self.reclaim_focus() and not self.console_active():
                return
        except Exception as exc:  # pragma: no cover
            if self._log_fn is not None:
                self._log_fn(f"[CONSOLE] focus hand-back failed: {exc!r}")
        raise RuntimeError(self._hold("clicked, but the console kept keyboard focus; text not typed"))

    def pre_dispatch_block_reason(self, step: ActionStep) -> Optional[str]:
        """Agent hook, called before the fresh-frame guard (see :meth:`MacDesktopAgent.run_tick`)."""
        return self.focus_block_reason(step)

    def block_reason(self, step: ActionStep) -> Optional[str]:
        if self.gate.paused:
            return self._hold(f"paused ({self.gate.reason})")
        rect = self.console_rect()
        if rect is not None and points_in_rects(step_points(self.display, step), [rect], margin=8.0):
            return self._hold("target under the console window")
        return self.focus_block_reason(step)

    def _can_dispatch_native(self) -> bool:
        # The user can pause or queue a new instruction during an AX lookup.
        if self.gate.paused or not super()._can_dispatch_native():
            return False
        monitor = self.safety_monitor
        return not (isinstance(monitor, ConsoleSafetyMonitor) and monitor.extra_pending())

    def execute(self, step: ActionStep) -> ActionExecutionResult:
        self.note_write_intent(step)
        reason = self.block_reason(step)
        if reason is None:
            pts = step_points(self.display, step) if not self.dry_run else []
            why = None if step is self.approved_step else self.confirm_reason(step)
            self.approved_step = None
            if why is not None:  # before dodging: the user may need the bar to approve
                secs = 0.0 if self.confirm_mode == "each" else float(self.confirm_seconds)
                try:
                    ok = bool(self.confirm_action(step, why, secs, pts[0] if pts else None))
                except Exception as exc:  # pragma: no cover - never dispatch on a broken prompt
                    ok = False
                    if self._log_fn is not None:
                        self._log_fn(f"[CONSOLE] confirmation failed: {exc!r}")
                if not ok:
                    reason = "cancelled by you"
                elif step.action_type in KEYBOARD_ACTIONS and self.console_active():
                    try:
                        self.reclaim_focus()
                    except Exception:  # pragma: no cover
                        pass
            restore: Optional[Callable[[], None]] = None
            if reason is None and pts:
                try:
                    restore = self.dodge(pts)
                except Exception as exc:
                    if self._log_fn is not None:
                        self._log_fn(f"[CONSOLE] could not move the console UI aside: {exc!r}")
                    reason = self._hold("target under the console bar")
            if reason is None:
                did_wait = why is not None
                if self.pre_action_delay_s > 0 and not self.dry_run:
                    time.sleep(self.pre_action_delay_s)
                    did_wait = True
                if did_wait and not self.dry_run and self.post_wait_guard is not None:
                    try:
                        guard_reason = self.post_wait_guard(step)
                    except Exception as exc:
                        guard_reason = f"post-wait target check failed: {exc}"
                    if guard_reason:
                        reason = str(guard_reason)
                if reason is None and self.gate.dictating:  # the user began speaking during the wait above
                    reason = self._hold("paused (dictating)")
                if reason is None:
                    try:
                        return super().execute(step)
                    finally:
                        if restore is not None:
                            try:
                                restore()
                            except Exception:  # pragma: no cover
                                pass
                elif restore is not None:
                    try:
                        restore()
                    except Exception:  # pragma: no cover
                        pass
        pt = self.display.norm_to_logical_point(step.x, step.y) if step.has_point else None  # type: ignore[arg-type]
        if self._log_fn is not None:
            self._log_fn(f"[CONSOLE] blocked {step.action_type}: {reason}")
        return ActionExecutionResult(
            dispatched=False,
            dry_run=self.dry_run,
            action_type=step.action_type,
            logical_point=pt,
            description=step.action_type,
            error=f"blocked: {reason}",
        )


# Composing detection (UI calls this ~20x/s; pure so it can be tested headless)
COMPOSE_FOCUS_GRACE_S = 8.0  # focused but empty input box: hold this long, then let the agent go on
DRAFT_IDLE_S = 15.0  # unsent draft left in the box after clicking elsewhere: hold this long


def compose_state(
    *,
    focused: bool,
    has_text: bool,
    esc_released: bool,
    now: float,
    last_edit_s: Optional[float],
    focus_since_s: Optional[float],
) -> Tuple[bool, str]:
    """``(composing, detail)``. ``detail``: ``composing`` (typing in the box), ``focused`` (box just
    focused, empty), ``focused_idle`` (focused, empty, grace over: not paused), ``draft`` (unsent
    text, box not focused, recently edited), ``draft_idle`` (draft kept, no longer pausing) or ``""``.

    A pause lasts only while the user is really composing: text (incl. IME marked text) in the
    focused box. An empty focused box or a draft left behind only holds the agent briefly."""
    if focused and has_text:
        return True, "composing"
    if focused:
        ref = max(x for x in (last_edit_s, focus_since_s, -1e18) if x is not None)
        return (True, "focused") if now - ref < COMPOSE_FOCUS_GRACE_S else (False, "focused_idle")
    if has_text and not esc_released:
        if last_edit_s is not None and now - last_edit_s < DRAFT_IDLE_S:
            return True, "draft"
        return False, "draft_idle"
    return False, ""


def wait_status(wait_since_s: Optional[float], next_check_s: Optional[float], *, now: float) -> str:
    """Display-only text for a run of model waits: ``Waiting 12 s · next check in 18 s``."""
    if wait_since_s is None:
        return ""
    txt = f"Waiting {max(0.0, now - wait_since_s):.0f} s"
    if next_check_s is not None and next_check_s - now >= 1.0:
        txt += f" · next check in {next_check_s - now:.0f} s"
    return txt


def end_task_session(backend: MacAgentBackend) -> None:
    """End the current session but keep weights / server / engine loaded for the next task.

    * ``LocalPyTorchBackend`` and ``LlamaCppNativeBackend``: exit the StreamSession only
      (``LocalPyTorchBackend.close``); the loaded model / llama.cpp engine stays.
    * ``WebSocketBackend``: close the socket (``connect`` reopens it; cheap).
    * ``LocalGGUFBackend`` / Ollama: nothing; ``connect`` resets the prompt state and reuses the
      running server (``close`` would kill a server it launched).
    """
    if isinstance(backend, LocalPyTorchBackend):
        LocalPyTorchBackend.close(backend)
    elif isinstance(backend, WebSocketBackend):
        backend.close()


TARGET_GUARD_MODES = ("off", "pixel", "strict")
TARGET_PIXEL_DIFF = 32  # per-pixel max RGB channel abs change that counts as "changed"
TARGET_PIXEL_MIN = 6  # this many changed pixels in the target neighbourhood = target changed
KEYBOARD_SCREEN_CHANGE_RATIO = 0.15  # >=15% screen shift during wait/confirm = true modal/window change


def target_pixels_changed(
    action: ActionStep,
    pre_image: Optional[Image.Image],
    fresh_image: Optional[Image.Image],
    *,
    cell: int = 32,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> bool:
    """Did the pixels around the action target really change between the decision frame and the
    fresh frame? Uses full RGB max-channel diff (catching isoluminant red->green shifts), checks
    both endpoints of ``drag`` actions, and detects >=15% true modal/window shifts for keyboard
    actions (avoiding false blocks on 2-4% background animations/spinners).
    Missing images count as changed (fail-closed). Diagnostics count pixels in the
    tested region, using the larger count for the two endpoints of a drag."""
    if diagnostics is not None:
        diagnostics["changed_pixels"] = None
    if pre_image is None or fresh_image is None:
        return True
    import numpy as np

    w, h = fresh_image.size
    pre_rgb = pre_image.convert("RGB")
    if pre_rgb.size != (w, h):
        pre_rgb = pre_rgb.resize((w, h))
    a = np.asarray(pre_rgb, dtype=np.int16)
    b = np.asarray(fresh_image.convert("RGB"), dtype=np.int16)
    diff = np.abs(a - b).max(axis=-1)
    rows, cols = max(1, h // cell), max(1, w // cell)

    def _count(region: Any) -> int:
        count = int(np.count_nonzero(region > TARGET_PIXEL_DIFF))
        if diagnostics is not None:
            diagnostics["changed_pixels"] = max(count, diagnostics.get("changed_pixels") or 0)
        return count

    def _point_changed(nx: float, ny: float) -> bool:
        cr = min(rows - 1, max(0, int(ny * rows)))
        cc = min(cols - 1, max(0, int(nx * cols)))
        r0, r1 = max(0, cr - 1), min(rows - 1, cr + 1)
        c0, c1 = max(0, cc - 1), min(cols - 1, cc + 1)
        region = (slice(r0 * cell, (r1 + 1) * cell), slice(c0 * cell, (c1 + 1) * cell))
        return _count(diff[region]) >= TARGET_PIXEL_MIN

    if action.bbox is not None:
        x1, y1, x2, y2 = action.bbox
        r0, r1 = int(y1 * rows), min(rows - 1, int(y2 * rows))
        c0, c1 = int(x1 * cols), min(cols - 1, int(x2 * cols))
        region = (slice(r0 * cell, (r1 + 1) * cell), slice(c0 * cell, (c1 + 1) * cell))
        return _count(diff[region]) >= TARGET_PIXEL_MIN
    if action.x is not None and action.y is not None:
        changed = _point_changed(float(action.x), float(action.y))
        params = action.params or {}
        end_x = getattr(action, "end_x", None)
        if end_x is None:
            end_x = params.get("end_x", params.get("x2"))
        end_y = getattr(action, "end_y", None)
        if end_y is None:
            end_y = params.get("end_y", params.get("y2"))
        if end_x is not None and end_y is not None:
            ex, ey = float(end_x), float(end_y)
            if max(abs(ex), abs(ey)) > 1.0:
                ex, ey = ex / 1000.0, ey / 1000.0
            if _point_changed(ex, ey):
                return True
        return changed
    # Non-coordinate keyboard actions (`type`, `key`, `hotkey`): ignore blinking carets and small
    # 2-4% background animations; reject only when a true modal / window switch shifts >= 15% of screen pixels.
    changed_ratio = _count(diff) / diff.size
    return changed_ratio >= KEYBOARD_SCREEN_CHANGE_RATIO


class TaskScopedBackend(MacAgentBackend):
    """Delegating backend whose ``close()`` only ends the task's session (see :func:`end_task_session`).

    Only local backends exposing a runner guard can relax its ViT check. They use
    ``"strict"`` for the model's own check, ``"pixel"`` for target pixel changes, and
    ``"off"`` to disable target change detection. Pending user input always rejects.
    WebSocket always runs the remote guard. In pixel mode the console additionally
    blocks changed targets locally, reporting a failed dispatch after a remote approval.

    On local runners in ``"off"`` / ``"pixel"`` mode the decision needs no ViT features, so the guard's
    fresh-frame encode (~1-1.5 s on Apple GPUs) is deferred: :meth:`verify_action` returns
    "dispatched" at once, the click goes out, and the real ``verify_action`` (encode + ack into
    the model's context) runs on the next backend call -- in the console that is
    :meth:`ConsoleAgent.run_tick`, right before the next capture. Feedback-aware sessions receive
    the guard decision before the OS receipt, even on failure, so the model's context
    gets the same ack and fresh frame before the next frame, just after the click (and after the
    tick event that draws it) instead of before it."""

    target_guard: str = "pixel"

    def __init__(self, inner: MacAgentBackend) -> None:
        self.wrapped_backend = inner
        self._pending_guard: Optional[Tuple[ActionStep, int, Optional[Image.Image], Image.Image, float]] = None
        self._pending_success: Optional[float] = None
        self.deferred_guards = 0
        self.last_guard_diagnostics: Dict[str, Any] = {}

    @property
    def external_event_pending(self) -> Optional[Callable[[], bool]]:
        return getattr(self.wrapped_backend, "external_event_pending", None)

    @external_event_pending.setter
    def external_event_pending(self, hook: Optional[Callable[[], bool]]) -> None:
        if hasattr(self.wrapped_backend, "external_event_pending"):
            self.wrapped_backend.external_event_pending = hook

    def _runner_guard(self) -> Any:
        sess = getattr(self.wrapped_backend, "_session", None)
        runner = getattr(sess, "_runner", None)
        guard = getattr(runner, "guard", None)
        return guard if hasattr(guard, "tau_target_changed") and hasattr(guard, "next_ack_id") else None

    def flush_guard(self, *, force_reject: bool = False) -> None:
        """Run a deferred guard (encode the fresh frame, ingest the ack into model context)."""
        pending, self._pending_guard = self._pending_guard, None
        success_ts, self._pending_success = self._pending_success, None
        if pending is None:
            return
        action, seq, pre, fresh, ts = pending
        guard = self._runner_guard()
        if guard is None:  # session gone (task ended): nothing left to ack into
            return
        saved = guard.tau_target_changed
        guard.tau_target_changed = float("inf")
        try:
            self.wrapped_backend.verify_action(
                action, seq, pre, fresh, ts, user_input_pending=bool(force_reject)
            )
        finally:
            guard.tau_target_changed = saved
        if success_ts is not None:
            self.wrapped_backend.report_action_result(seq, success_ts, dispatched=True)

    def connect(self, goal: Optional[str], mode: str = "gui", screen_info: Optional[Dict[str, Any]] = None, reasoning_effort: Optional[str] = None) -> Dict[str, Any]:
        self._pending_guard = None  # a new session: the old ack has nowhere to go
        self._pending_success = None
        self.last_guard_diagnostics = {}
        return self.wrapped_backend.connect(goal, mode=mode, screen_info=screen_info, reasoning_effort=reasoning_effort)

    def step_frame(self, image: Image.Image, timestamp_s: float, *, force_keyframe: bool = False, on_token: Optional[Callable[[str, str], None]] = None) -> BackendTurn:
        self.flush_guard()
        return self.wrapped_backend.step_frame(image, timestamp_s, force_keyframe=force_keyframe, on_token=on_token)

    def verify_action(self, action: ActionStep, action_seq: int, pre_image: Optional[Image.Image], fresh_image: Image.Image, timestamp_s: float, *, user_input_pending: bool = False) -> BackendGuardResult:
        self.flush_guard()
        mode = self.target_guard if self.target_guard in TARGET_GUARD_MODES else "strict"
        self.last_guard_diagnostics = {}
        if isinstance(self.wrapped_backend, WebSocketBackend):
            # Preserve the real fresh frame and the server's ACK, even for a local veto.
            info = self.last_guard_diagnostics
            info.update(action_seq=action_seq, mode=mode, changed_pixels=None)
            changed = (
                target_pixels_changed(action, pre_image, fresh_image, diagnostics=info) if mode == "pixel" else None
            )
            remote = self.wrapped_backend.verify_action(
                action, action_seq, pre_image, fresh_image, timestamp_s, user_input_pending=user_input_pending,
            )
            block = remote.dispatched and bool(user_input_pending or changed)
            info.update(
                remote_status=remote.status, remote_dispatched=remote.dispatched,
                local_changed=changed, local_block=block,
            )
            if not block:
                return remote
            # This is an OS-side hold, never a fabricated server rejection. The caller
            # sends the normal failed action_result for this action_seq exactly once.
            return BackendGuardResult(
                ack_id=remote.ack_id,
                status="blocked: local_user_input_pending" if user_input_pending else "blocked: local_target_changed",
                dispatched=False,
                max_target_cos_dist=remote.max_target_cos_dist,
            )
        guard = self._runner_guard() if mode != "strict" else None
        px_changed = mode == "pixel" and target_pixels_changed(action, pre_image, fresh_image)
        if guard is None or user_input_pending or px_changed:
            # strict / no relaxable guard / user input (always rejects) / real pixel change:
            # run synchronously and pass pixel_changed_override=True when pixel mode escalated
            # (so RGB shifts, drag endpoints, & keyboard focus changes reject cleanly in guard!).
            if px_changed:
                try:
                    import inspect

                    if "pixel_changed_override" in inspect.signature(self.wrapped_backend.verify_action).parameters:
                        return self.wrapped_backend.verify_action(
                            action, action_seq, pre_image, fresh_image, timestamp_s,
                            user_input_pending=user_input_pending,
                            pixel_changed_override=True,
                        )
                except (TypeError, ValueError):
                    pass
            return self.wrapped_backend.verify_action(action, action_seq, pre_image, fresh_image, timestamp_s, user_input_pending=user_input_pending)
        self._pending_guard = (action, action_seq, pre_image, fresh_image, timestamp_s)
        self.deferred_guards += 1
        return BackendGuardResult(ack_id=int(guard.next_ack_id), status="dispatched", dispatched=True, max_target_cos_dist=0.0)

    def step_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        crop_image: Image.Image,
        timestamp_s: float,
        *,
        ack_id: Optional[int] = None,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> BackendTurn:
        self.flush_guard()
        return self.wrapped_backend.step_zoom(bbox, crop_image, timestamp_s, ack_id=ack_id, on_token=on_token)

    def send_user_input(self, text: str, timestamp_s: float) -> None:
        self.flush_guard()
        self.wrapped_backend.send_user_input(text, timestamp_s)

    def __getattr__(self, name: str) -> Any:
        # Anything not part of MacAgentBackend's explicit surface (backend-specific helpers added
        # later) goes to the wrapped backend instead of silently hitting a base-class stub.
        if name in ("wrapped_backend", "_pending_guard"):
            raise AttributeError(name)
        return getattr(self.wrapped_backend, name)

    def report_action_result(self, action_seq: int, timestamp_s: float, dispatched: bool, error: Optional[str] = None) -> None:
        # A dispatched click keeps its deferred guard pending: it is flushed by the next backend
        # call or, in the console, right before the next capture (ConsoleAgent.run_tick), so the
        # ~1 s re-encode no longer delays the tick event that draws the click on screen.
        pending = self._pending_guard
        if pending is not None and pending[1] != action_seq:
            return  # A stale receipt must not flush or cancel another action.
        session = getattr(self.wrapped_backend, "_session", None)
        if pending is not None and getattr(session, "supports_action_feedback", False) is True:
            if self._pending_success is not None:
                return
            if dispatched:
                self._pending_success = timestamp_s
                return
            # Approval at the decision boundary and failure at the OS are separate facts.
            # A dry run or a safety stop, however, must not be encoded as a real action.
            self.flush_guard(force_reject=not error or error.startswith("rejected:") or error == "dispatched")
        elif not dispatched:
            self.flush_guard(force_reject=True)
        self.wrapped_backend.report_action_result(action_seq, timestamp_s, dispatched=dispatched, error=error)

    def report_feedback(self, action_seq: int, timestamp_s: float, feedback: Dict[str, Any]) -> bool:
        self.flush_guard()
        report = getattr(self.wrapped_backend, "report_feedback", None)
        return bool(report and report(action_seq, timestamp_s, feedback))

    def compact(self) -> None:
        self.flush_guard()
        self.wrapped_backend.compact()

    def close(self) -> None:
        self.flush_guard()
        end_task_session(self.wrapped_backend)


class ConsoleAgent(MacDesktopAgent):
    """:class:`MacDesktopAgent` with a thread-safe inbox for console input.

    Input queued before a tick is sent to the backend at the start of that tick (the model sees
    it before deciding); input that arrives during a decode makes the pending action count as
    ``user_input_pending`` (via :class:`ConsoleSafetyMonitor`)."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.inbox: Deque[Tuple[str, str]] = deque()
        if isinstance(self.safety_monitor, ConsoleSafetyMonitor):
            self.safety_monitor.extra_pending = lambda: bool(self.inbox)
        if hasattr(self.backend, "external_event_pending"):
            try:
                self.backend.external_event_pending = (
                    lambda: bool(self.inbox) or self.safety_monitor.is_stopped
                )
            except Exception:
                pass

    def _wait_for_wake(self, *, interactive_stdin: bool) -> bool:
        """Hibernate at 0 FPS / 0 LLM calls until new console input enters ``self.inbox`` or stop fires."""
        del interactive_stdin
        gate = getattr(self.safety_monitor, "gate", None)
        if isinstance(gate, DispatchGate):
            return gate.wait_for_wake(
                predicate=lambda: bool(self.inbox),
                abort=lambda: self.safety_monitor.is_stopped,
            )
        return False

    def run_tick(self, tick_idx: int, timestamp_s: float, *, interactive_stdin: bool = False, force_keyframe: bool = False) -> TickTelemetry:
        flush = getattr(self.backend, "flush_guard", None)
        if callable(flush) and getattr(self.backend, "_pending_guard", None) is not None:
            # ingest the last click's ack (fresh-frame encode) before this tick's capture, so the
            # model's context order is unchanged and the new frame is not stale
            t0 = time.perf_counter()
            flush()
            self.last_flush_ms = (time.perf_counter() - t0) * 1000.0
        else:
            self.last_flush_ms = 0.0
        while self.inbox:
            kind, text = self.inbox.popleft()
            if kind == "compact":
                self._log("[CMD] compacting context")
                self.backend.compact()
                continue
            self._log(f"[USER t={timestamp_s:.1f}s] {text}")
            self._notify("on_user_input", text, timestamp_s)
            self._reset_verification(text, follow_up=True)
            force_keyframe = True
            self.backend.send_user_input(text, timestamp_s)
        return super().run_tick(tick_idx, timestamp_s, interactive_stdin=interactive_stdin, force_keyframe=force_keyframe)


def goal_with_hint(goal: str, hint: Optional[str]) -> str:
    """The goal the model sees: the user's goal plus the (visible, configurable) task hint."""
    hint = (hint or "").strip()
    if hint == DEFAULT_TASK_HINT and re.search(r"钉钉|DingTalk", goal, re.IGNORECASE):
        hint += (
            "钉钉中直接输入中文原文，避免用拼音模拟输入法。"
            "只有用户要求发送时，核对联系人和正文后点击发送按钮。回车可能只换行。"
        )
    return f"{goal} {hint}" if hint else goal


def _slug(text: str, n: int = 32) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return (s[:n].strip("-") or "task")


class ConsoleCore:
    """Task lifecycle + input semantics, independent of the UI toolkit.

    One worker thread owns the backend and runs tasks sequentially. UI code calls
    :meth:`submit`, :meth:`new_task`, :meth:`stop_task`, :meth:`pause`, :meth:`resume`,
    :meth:`set_composing`, :meth:`set_dry_run`, :meth:`quit` from any thread.
    """

    def __init__(
        self,
        cfg: MacClientConfig,
        backend: MacAgentBackend,
        *,
        runs_dir: str | Path,
        capturer: Optional[Any] = None,
        display: Optional[DisplayInfo] = None,
        execute_allowed: bool = True,
        max_ticks: int = 0,
        permission_checker: Callable[..., PermissionStatus] = check_macos_permissions,
        quartz_module: Optional[Any] = None,
        log_fn: Callable[[str], None] = print,
        observers: Sequence[Any] = (),
        on_event: Callable[[str, Dict[str, Any]], None] = lambda kind, payload: None,
        startup_check: Optional[Callable[[], Tuple[bool, str]]] = None,
    ) -> None:
        cfg.dry_run = True  # Execute is only ever enabled explicitly via set_dry_run(False)
        cfg.enable_global_hotkey_monitor = False  # installed by the UI on the main thread
        self.cfg = cfg
        self.backend = backend
        self.runs_dir = Path(runs_dir).expanduser()
        self.execute_allowed = bool(execute_allowed)
        self.max_ticks = int(max_ticks)
        self.log = log_fn
        self.on_event = on_event
        self.startup_check = startup_check
        self.observers: List[Any] = list(observers)
        self.gate = DispatchGate()
        disp = display or DisplayInfo(0, 0.0, 0.0, 1440.0, 900.0, 2880, 1800, 2.0, True)
        self.display = disp
        self.safety_monitor = ConsoleSafetyMonitor(
            self.gate,
            target_bounds=(disp.origin_x_pt, disp.origin_y_pt, disp.width_pt, disp.height_pt),
            esc_window_s=cfg.esc_window_s,
            mouse_override_threshold_pt=cfg.mouse_override_threshold_pt,
        )
        self.controller = GatedController(
            disp, dry_run=True, gate=self.gate, safety_monitor=self.safety_monitor, log_fn=log_fn, quartz_module=quartz_module
        )
        self.agent = ConsoleAgent(
            cfg,
            backend=TaskScopedBackend(backend),
            capturer=capturer,
            controller=self.controller,
            safety_monitor=self.safety_monitor,
            permission_checker=permission_checker,
            sleep_fn=lambda s: self.gate.sleep(s, abort=lambda: self.safety_monitor.is_stopped),
            log_fn=log_fn,
            # high-risk hotkeys / text: ask in the console (the client default reads stdin)
            confirm_callback=self._confirm_risky,
        )
        self.record = True  # one SessionRecorder (frames + replay.html) per task
        self.task_hint = ""  # appended to each new task goal the model sees (settings: "Task hint")
        self.state = "starting"  # starting | loading | idle | running | stopping | error | closed
        self.error: Optional[str] = None
        self.goal: Optional[str] = None
        self.task_count = 0
        self.current_run_dir: Optional[Path] = None
        self.last_run_dir: Optional[Path] = None
        self.last_end_reason: Optional[str] = None
        self._q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._quitting = False

    def _confirm_risky(self, step: ActionStep) -> bool:
        ok = bool(self.controller.confirm_action(step, "high-risk keys or text", 0.0, None))
        if ok:
            self.controller.approved_step = step  # don't ask again at the dispatch gate
        return ok

    # -- lifecycle -------------------------------------------------------------------

    def start(self) -> None:
        self._worker = threading.Thread(target=self._loop, name="skyduplex-console-worker", daemon=True)
        self._worker.start()
        self._q.put(("startup", None))

    def join(self, timeout: Optional[float] = None) -> bool:
        if self._worker is None:
            return True
        self._worker.join(timeout)
        return not self._worker.is_alive()

    @property
    def running(self) -> bool:
        return self.state in ("running", "stopping")

    def _set_state(self, st: str, **payload: Any) -> None:
        self.state = st
        self._emit("state", state=st, **payload)

    def _emit(self, kind: str, **payload: Any) -> None:
        try:
            self.on_event(kind, payload)
        except Exception as exc:  # pragma: no cover
            self.log(f"[console] event handler failed: {exc!r}")

    def _loop(self) -> None:
        while True:
            cmd, arg = self._q.get()
            if cmd == "quit":
                self._set_state("closing")
                try:
                    self.backend.close()  # real close: unload weights / stop launched server
                except Exception as exc:
                    self.log(f"[console] backend close failed: {exc!r}")
                self._set_state("closed")
                return
            if self.state == "error":
                continue
            try:
                if cmd == "startup":
                    self._startup()
                elif cmd == "task":
                    self._run_task(arg)
            except Exception as exc:
                self.error = repr(exc)
                self.log(f"[console] {cmd} failed: {exc!r}")
                if cmd == "startup":
                    self._set_state("error", error=self.error)
                else:
                    self._set_state("idle")

    def _startup(self) -> None:
        if self.startup_check is not None:
            self._set_state("selftest")
            ok, msg = self.startup_check()
            self.log(msg)
            if not ok:
                self.error = "capture-exclusion self-test failed; tasks are disabled"
                self._set_state("error", error=self.error)
                return
        self._set_state("loading")
        t0 = time.perf_counter()
        info = self.backend.connect(goal=None, mode=self.cfg.mode, screen_info=self.display.to_dict(), reasoning_effort=self.cfg.reasoning_effort)
        end_task_session(self.backend)
        self.log(f"[console] backend ready ({type(self.backend).__name__}, warm-up {time.perf_counter() - t0:.1f}s): {_short_info(info)}")
        self._set_state("idle")

    def _run_task(self, goal: str) -> None:
        self.task_count += 1
        self.goal = goal
        self.safety_monitor.reset()
        self.gate.set_explicit(False)
        self.safety_monitor.rebaseline(dispatching=not self.controller.dry_run)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir: Optional[Path] = self.runs_dir / f"{stamp}-{self.task_count:03d}-{_slug(goal)}"
        recorder: Optional[SessionRecorder] = None
        if self.record:
            while run_dir.exists():  # type: ignore[union-attr]
                run_dir = run_dir.with_name(run_dir.name + "x")  # type: ignore[union-attr]
            recorder = SessionRecorder(run_dir, log_fn=self.log)
        else:
            run_dir = None
        self.current_run_dir = run_dir
        self.agent.observers = [*self.observers, *([recorder] if recorder is not None else [])]
        self.agent.inbox.clear()
        self._set_state("running", goal=goal, run_dir=str(run_dir) if run_dir else "", task=self.task_count)
        reason = "error"
        try:
            history = self.agent.run(
                goal=goal_with_hint(goal, self.task_hint),
                verification_goal=goal,
                max_ticks=self.max_ticks,
                interactive_stdin=False,
                hibernate_on_sleep=True,
            )
            if self.agent._terminated:
                reason = "refuse" if getattr(self.agent, "_refused", None) is not None else "terminate"
            elif self.safety_monitor.is_stopped:
                reason = f"stopped: {self.safety_monitor.stop_reason}"
            elif history and history[-1].mode == "sleep":
                reason = "sleep"
            else:
                reason = f"max_ticks ({len(history)})"
        finally:
            if recorder is not None:
                recorder.close()
                self.last_run_dir = run_dir
            self.current_run_dir = None
            self.last_end_reason = reason
            self.agent.inbox.clear()
            self.gate.set_explicit(False)
            self._emit("task_end", reason=reason, run_dir=str(run_dir) if run_dir else "", task=self.task_count)
            self._set_state("idle")

    # -- commands (any thread) --------------------------------------------------------------

    def submit(self, text: str) -> str:
        """Input-box semantics. Returns ``"input"``, ``"task"``, ``"command"`` or ``"ignored"``."""
        text = (text or "").strip()
        if not text:
            return "ignored"
        if text.startswith("/"):
            return self._command(text)
        if self.running:
            self.agent.inbox.append(("input", text))
            self.resume()
            self.gate.wake()
            return "input"
        return "task" if self.new_task(text) else "ignored"

    def _command(self, text: str) -> str:
        cmd, _, rest = text.partition(" ")
        cmd = cmd.lower()
        if cmd == "/stop":
            self.stop_task("console_stop")
        elif cmd == "/pause":
            self.pause()
        elif cmd in ("/go", "/resume"):
            self.resume()
        elif cmd == "/new":
            self.new_task(rest.strip())
        elif cmd == "/dry":
            self.set_dry_run(True)
        elif cmd == "/compact":
            if self.running:
                self.agent.inbox.append(("compact", ""))
        elif cmd in ("/quit", "/exit"):
            self.quit()
        else:
            self.log(f"[console] unknown command {cmd!r} (use /stop /pause /go /new <goal> /dry /compact /quit)")
            return "ignored"
        return "command"

    def new_task(self, goal: str) -> bool:
        goal = (goal or "").strip()
        if not goal or self._quitting or self.state in ("error", "closed", "closing"):
            return False
        if self.running:
            self.stop_task("new_task")
        self._q.put(("task", goal))
        return True

    def stop_task(self, reason: str = "console_stop") -> None:
        if self.running:
            self.safety_monitor.trigger_stop(reason)
            self.gate.wake()
            self._set_state("stopping", reason=reason)

    def pause(self) -> None:
        self.gate.set_explicit(True)

    def resume(self) -> None:
        """Clear explicit + compose pause and re-baseline the mouse-override monitor."""
        self.gate.set_explicit(False)
        self.gate.set_composing(False)
        self.safety_monitor.rebaseline(dispatching=not self.controller.dry_run)

    def set_composing(self, on: bool) -> None:
        if on != self.gate.composing:
            self.gate.set_composing(on)

    def set_dictating(self, on: bool) -> None:
        """Hold the agent while the user speaks (voice input). Not touched by :meth:`resume`: only
        the voice input's own events (sent / failed / cancelled) clear it."""
        self.gate.set_dictating(on)
        if not on:
            self.safety_monitor.rebaseline(dispatching=not self.controller.dry_run)

    def set_dry_run(self, dry: bool) -> bool:
        if not dry and not self.execute_allowed:
            self.log("[console] Execute refused: the console shares the agent's display (pass --allow-console-on-target to override).")
            return False
        self.controller.dry_run = bool(dry)
        self.cfg.dry_run = bool(dry)
        if dry:
            self.controller.reset_native_actions()
            self.safety_monitor.rebaseline(dispatching=False)
        else:
            self.safety_monitor.rebaseline(dispatching=True)
        self.log(f"[console] mode -> {'DRY-RUN' if dry else 'EXECUTE (real input on the target display)'}")
        self._emit("mode", dry_run=bool(dry))
        return True

    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.stop_task("quit")
        self._q.put(("quit", None))


def _short_info(info: Any) -> str:
    if not isinstance(info, dict):
        return ""
    keys = ("engine", "provider", "api_mode", "base_url", "ctx_size", "recommended_size")
    return ", ".join(f"{k}={info[k]}" for k in keys if k in info)


# ---------------------------------------------------------------------------
# Stream formatting (shared by the AppKit view; pure)
# ---------------------------------------------------------------------------


def format_tick_lines(rec: Dict[str, Any]) -> List[Tuple[str, str]]:
    """``(text, color_key)`` lines for one tick summary (see :func:`skydive.mac.visualizer.tick_summary`)."""
    from skydive.mac.console_stats import native_detail
    from skydive.mac.visualizer import OUTCOME_TEXT

    n = rec.get("tick", 0)
    mode = str(rec.get("mode") or "")
    out: List[Tuple[str, str]] = []
    think = " ".join(str(rec.get("think") or "").split())
    if think:
        out.append((f"#{n:<4} think  {think[:400]}", "think"))
    if mode == "act":
        txt = rec.get("action_text") or ""
        if rec.get("action") is None and txt:
            txt += "  (unparseable)"
        a = rec.get("action") or {}
        pt = a.get("logical_point")
        where = f" @({pt[0]:.0f},{pt[1]:.0f})pt" if pt else ""
        outcome = rec.get("outcome")
        guard = rec.get("guard_status") or ""
        tag = OUTCOME_TEXT.get(outcome or "", outcome or "-")
        if outcome == "blocked" and guard and guard != "dispatched":
            tag += f" ({guard})"
        if detail := native_detail(rec):
            tag += f" · {detail}"
        out.append((f"#{n:<4} act    {txt}{where}  → {tag}", outcome or "act"))
    elif mode in ("wait", "sleep"):
        w = rec.get("next_wait_sec")
        out.append((f"#{n:<4} {mode:<6} {w:g}s" if isinstance(w, (int, float)) and w else f"#{n:<4} {mode}", mode))
    elif rec.get("text"):
        out.append((f"#{n:<4} {mode:<6} {' '.join(str(rec['text']).split())[:600]}", mode if mode else "text"))
    if rec.get("compacted"):
        out.append((f"#{n:<4} ⟲ KV compacted → {rec.get('kv_len')}", "info"))
    return out


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------


def pick_ui_mode(requested: Optional[str], displays: Sequence[DisplayInfo], target: DisplayInfo, console_display: Optional[int] = None) -> Tuple[str, str]:
    """``(mode, why)`` with mode ``split`` or ``overlay``.

    ``auto``: an explicit ``--console-display`` or another display -> split (the console window
    keeps the full timeline off the agent's screen); a single display -> overlay (everything floats
    on the agent's screen and gets out of the way of the model's clicks)."""
    req = (requested or "auto").lower()
    if req in ("split", "overlay"):
        return req, f"--ui {req}"
    if console_display is not None:
        return "split", "--console-display given"
    others = [d for d in displays if d.display_id != target.display_id]
    if others:
        return "split", f"{len(others)} other display(s) for the console window"
    return "overlay", "only one display: the console floats on the agent's screen (use --ui split to force the window)"


def _pick_console_display(displays: List[DisplayInfo], target: DisplayInfo, requested: Optional[int]) -> DisplayInfo:
    if requested is not None and displays:
        return displays[min(max(0, int(requested)), len(displays) - 1)]
    others = [d for d in displays if d.display_id != target.display_id]
    return others[0] if others else target


def run_console(
    args: argparse.Namespace,
    *,
    backend_explicit: bool = True,
    activate: bool = True,
    on_ready: Optional[Callable[["ConsoleCore", Any], None]] = None,
) -> int:
    """Entry point for ``skyduplex mac --console`` (``args`` from :func:`build_mac_parser`).

    ``activate=False`` / ``on_ready`` exist for scripted checks (drive the UI from a thread
    without taking keyboard focus).
    """
    if sys.platform != "darwin":
        raise SystemExit("--console requires macOS.")
    from skydive.mac.i18n import set_lang

    lang = set_lang(getattr(args, "lang", "auto"))
    print(f"[console] UI language: {lang}", flush=True)
    from skydive.mac.capture import MacScreenCapturer
    from skydive.mac.console_ui import ConsoleUI
    from skydive.mac.visualizer import (
        CaptureProbe,
        OverlayController,
        _appkit_classes,
        _stop_app,
        overlay_probe_regions,
        verify_exclusion_multi,
        window_norm_rect,
    )

    backend_name = args.backend
    if not backend_explicit:
        # Default: in-process llama.cpp (native token stream); fall back to llama-server if only a URL is given.
        backend_name = "gguf" if (args.llama_url and not (args.gguf and args.mmproj)) else "llamacpp"
    if backend_name == "llamacpp" and not (args.gguf and args.mmproj):
        raise SystemExit(
            "The console defaults to the in-process llama.cpp backend: pass --gguf MODEL.gguf --mmproj MMPROJ.gguf "
            "(or --backend gguf --llama-url http://127.0.0.1:8080)."
        )
    if args.execute:
        print("[console] --execute is ignored: the console starts in Dry-run; switch to Execute in the window.", flush=True)

    status = check_macos_permissions(prompt=False)
    target = _select_display(status, args.display)
    ui_mode, ui_why = pick_ui_mode(getattr(args, "ui", "auto"), list(status.displays), target, args.console_display)
    overlay_mode = ui_mode == "overlay"
    if overlay_mode:
        # Everything floats on the agent's display; model clicks under the bar / panel move them aside.
        console_display = target
        same = True
        execute_allowed = True
        print(f"[console] UI: overlay ({ui_why}). Actions are drawn on the page; the input bar steps aside for the model's clicks.", flush=True)
    else:
        console_display = _pick_console_display(list(status.displays), target, args.console_display)
        same = console_display.display_id == target.display_id
        execute_allowed = (not same) or bool(args.allow_console_on_target)
        print(f"[console] UI: split ({ui_why}).", flush=True)
    if same and not overlay_mode:
        print(
            "[console] Only the agent's display is available for the console: "
            + ("Execute allowed by --allow-console-on-target (actions under the console window stay blocked)."
               if execute_allowed else "Execute is disabled (pass --allow-console-on-target to override)."),
            flush=True,
        )

    cfg = MacClientConfig(
        backend=backend_name,
        mode=args.mode,
        fps=args.fps,
        max_wait_s=args.max_wait,
        capture_backend=args.capture_backend,
        display_index=args.display,
        dry_run=True,
        confirm_risky=not bool(args.no_confirm_risky),
        reasoning_effort=args.effort,
        temperature=args.temperature,
        ws_url=args.ws_url,
        api_key=args.api_key,
        gguf_provider="ollama" if backend_name == "ollama" else "llama_cpp",
        llama_url=args.llama_url,
        gguf_path=args.gguf,
        mmproj_path=args.mmproj,
        ollama_model=args.ollama_model,
        ctx_size=args.ctx_size,
        n_gpu_layers=args.ngl,
        model_path=args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
    )
    backend = MacDesktopAgent._build_backend(cfg)  # constructed here, loaded on the worker thread

    capturer = MacScreenCapturer(backend=args.capture_backend, display_index=args.display, display_id=target.display_id, target_size=cfg.target_size)
    console_capturer = None
    if not same:
        idx = next((i for i, d in enumerate(status.displays) if d.display_id == console_display.display_id), 0)
        console_capturer = MacScreenCapturer(backend=args.capture_backend, display_index=idx, display_id=console_display.display_id, target_size=cfg.target_size)

    kit = _appkit_classes()
    AppKit = kit["AppKit"]
    app = AppKit.NSApplication.sharedApplication()
    # Accessory (agent-style) app: only such apps can put a window over another app's full-screen
    # Space on the console display. The window still takes keyboard focus when clicked.
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    holder: Dict[str, Any] = {}

    def log(msg: str) -> None:
        print(msg, flush=True)
        ui_ = holder.get("ui")
        if ui_ is not None and ui_.window is not None:
            ui_.on_log(msg)

    def on_event(kind: str, payload: Dict[str, Any]) -> None:
        from PyObjCTools import AppHelper  # type: ignore[import-not-found]

        if kind == "state" and payload.get("state") == "closed":
            AppHelper.callAfter(_stop_app, AppKit)
        elif kind == "state" and payload.get("state") == "idle" and not holder.get("ready"):
            holder["ready"] = True
            if getattr(args, "start_mode", "dry") == "execute" and core.execute_allowed:
                core.set_dry_run(False)
        elif kind == "task_end" and holder.get("extras") is not None:
            AppHelper.callAfter(holder["extras"].on_task_end, str(payload.get("reason") or ""), str(payload.get("run_dir") or ""), int(payload.get("task") or 0))

    overlay = OverlayController(target, show_hud=False, log_fn=log)

    def startup_check() -> Tuple[bool, str]:
        ui = holder["ui"]
        if overlay_mode:
            regions = overlay_probe_regions(overlay)
            ui_regions = OverlayController.call_on_main(lambda: ui.probe_regions())
            regions.update(ui_regions)

            def calib_o(on: bool) -> None:
                OverlayController.call_on_main(lambda: (overlay.set_calibration(on), ui.set_calibration(on)))

            def share_o(on: bool) -> None:
                OverlayController.call_on_main(lambda: (overlay.set_shareable(on), ui.set_shareable(on)))

            rep_o = verify_exclusion_multi([CaptureProbe("target", capturer, regions, cfg.target_size)], set_calibration=calib_o, set_shareable=share_o)
            missing = [n for n in ui.required_probe_names() if not any(k.endswith(":" + n) for k in rep_o.regions)]
            msg = rep_o.format() + (f"\n  missing console regions: {', '.join(missing)}" if missing else "")
            return rep_o.ok and not missing, msg
        probes = [CaptureProbe("target", capturer, overlay_probe_regions(overlay), cfg.target_size)]
        con_frame = OverlayController.call_on_main(lambda: ui.window.frame())
        r = window_norm_rect(AppKit, con_frame, target)
        if r is not None:
            probes[0].regions["console"] = r
        if console_capturer is not None:
            r2 = window_norm_rect(AppKit, con_frame, console_display)
            if r2 is not None:
                probes.append(CaptureProbe("console-display", console_capturer, {"console": r2}, cfg.target_size))

        def calib(on: bool) -> None:
            OverlayController.call_on_main(lambda: (overlay.set_calibration(on), ui.set_calibration(on)))

        def share(on: bool) -> None:
            OverlayController.call_on_main(lambda: (overlay.set_shareable(on), ui.set_shareable(on)))

        rep = verify_exclusion_multi(probes, set_calibration=calib, set_shareable=share)
        return rep.ok and any("console" in k for k in rep.regions), rep.format()

    core = ConsoleCore(
        cfg,
        backend,
        runs_dir=args.runs_dir,
        capturer=capturer,
        display=target,
        execute_allowed=execute_allowed,
        max_ticks=args.max_ticks,
        log_fn=log,
        on_event=on_event,
        startup_check=startup_check,
    )
    if overlay_mode:
        from skydive.mac.console_overlay import OverlayConsoleUI

        ui: Any = OverlayConsoleUI(core, target_display=target, overlay=overlay)
    else:
        ui = ConsoleUI(core, console_display=console_display, target_display=target, overlay=overlay)
    holder["ui"] = ui
    core.record = bool(getattr(args, "record", True))
    overlay.create_windows()
    ui.build()
    core.controller.confirm_action = ui.confirm_action
    try:  # environment check: say what is missing (and where to grant it) instead of failing later
        from skydive.mac.console_health import permission_items

        for it in permission_items():
            if it.ok is False:
                ui.timeline.note(f"{it.label} · Not granted — {it.detail}", "warn")
                log(f"[console] {it.label}: not granted. {it.detail}")
    except Exception:
        pass
    from skydive.mac.console_menubar import ConsoleExtras

    def _restart() -> None:
        holder["restart"] = True
        core.quit()

    extras = ConsoleExtras(
        core, ui, overlay_mode=overlay_mode, base_execute_allowed=execute_allowed, displays=list(status.displays), log_fn=log,
        request_restart=_restart,
        prefs={
            "lang": getattr(args, "lang", "auto") or "auto",
            "allow_execute": getattr(args, "allow_execute", True),
            "confirm_mode": getattr(args, "confirm_mode", None) or "countdown",
            "confirm_seconds": getattr(args, "confirm_seconds", None) or 3,
            "hotkey_focus": getattr(args, "hotkey_focus", "alt+space"),
            "hotkey_pause": getattr(args, "hotkey_pause", "ctrl+alt+p"),
            "voice_hotkey": getattr(args, "voice_hotkey", "ctrl+alt+space"),
            "voice_mode": getattr(args, "voice_mode", None) or "hold",
            "voice_provider": getattr(args, "voice_provider", None) or "dashscope",
            "voice_fallback": getattr(args, "voice_fallback", None) or "gemini",
            "voice_hotwords": getattr(args, "voice_hotwords", None) or "",
            "voice_dashscope_model": getattr(args, "voice_dashscope_model", None) or "",
            "voice_gemini_model": getattr(args, "voice_gemini_model", None) or "",
            "notify": getattr(args, "notify", True),
            "action_speed": getattr(args, "action_speed", "normal") or "normal",
            "target_guard": getattr(args, "target_guard", None) or "pixel",
            "notify_sound": getattr(args, "notify_sound", True),
            # "" (saved as off) arrives as None from merge_into_args; no saved settings -> the default
            "task_hint": getattr(args, "task_hint", DEFAULT_TASK_HINT) or "",
            "dock_icon": bool(getattr(args, "dock_icon", False)),
            "max_ticks": args.max_ticks,
            "record": core.record,
            "runs_dir": args.runs_dir,
        },
    )
    extras.install()
    holder["extras"] = extras
    core.controller.console_rect = ui.console_rect
    core.controller.console_active = ui.console_active
    core.controller.reclaim_focus = ui.reclaim_focus
    core.controller.dodge = ui.dodge
    core.safety_monitor.exempt_rects = ui.exempt_rects
    core.observers = [overlay, ui]
    ids = set(overlay.window_ids())
    ids.update(int(w) for w in ui.window_ids())
    ids.update(extras.window_ids())
    for cap in (capturer, console_capturer):
        if cap is not None:
            cap.excluded_window_ids = set(ids)
            cap.exclude_current_process_windows = True
    if args.goal:
        ui.input.setStringValue_(args.goal)
        ui._esc_released = True  # a pre-filled goal is not "composing"
    ui.install_key_monitors()
    if activate:
        app.activateIgnoringOtherApps_(True)
        if overlay_mode:
            ui.focus_input()

    forced = {"n": 0}

    def _on_sigint(_s: int, _f: Any) -> None:
        forced["n"] += 1
        if forced["n"] == 1:
            log("Ctrl+C: stopping the task and quitting (press again to force).")
            core.quit()
        else:
            log("Ctrl+C again: forcing shutdown.")
            _stop_app(AppKit)

    prev = signal.signal(signal.SIGINT, _on_sigint)
    from PyObjCTools import AppHelper  # type: ignore[import-not-found]

    AppHelper.callAfter(ui.place)  # runs first once app.run() starts, before the worker's self-test reads the frame
    core.start()
    if on_ready is not None:
        threading.Thread(target=on_ready, args=(core, ui), daemon=True).start()
    log(
        f"[console] target display {target.width_pt:.0f}x{target.height_pt:.0f}pt @({target.origin_x_pt:.0f},{target.origin_y_pt:.0f}); "
        + ("console UI floats on it (overlay); " if overlay_mode else
           f"console on {console_display.width_pt:.0f}x{console_display.height_pt:.0f}pt @({console_display.origin_x_pt:.0f},{console_display.origin_y_pt:.0f}); ")
        + f"backend={backend_name}; runs → {core.runs_dir}"
    )
    try:
        app.run()
    finally:
        signal.signal(signal.SIGINT, prev)
        if forced["n"] >= 2:
            threading.Thread(target=lambda: _safe(backend.close), daemon=True).start()
            core.join(timeout=3.0)
        else:
            core.join(timeout=30.0)
        extras.close()
        ui.close()
        overlay.close()
        for cap in (capturer, console_capturer):
            if cap is not None:
                cap.close()
    if holder.get("restart") and forced["n"] < 2:
        from skydive.mac.console_config import ENV_PREFER

        log("[console] restarting with the saved settings…")
        os.environ[ENV_PREFER] = "1"
        argv = list(getattr(sys, "orig_argv", []) or [sys.executable, *sys.argv])
        os.execv(sys.executable, [sys.executable, *argv[1:]])
    if core.state == "error":
        return 3
    return 130 if forced["n"] >= 2 else 0


def _safe(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m skydive.mac.console [skyduplex mac flags]`` (``--console`` implied)."""
    from skydive.mac.client import build_mac_parser

    parser = build_mac_parser()
    parser.prog = "python -m skydive.mac.console"
    raw = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw)
    return run_console(args, backend_explicit=any(a == "--backend" or a.startswith("--backend=") for a in raw))


__all__ = [
    "ConsoleAgent",
    "ConsoleCore",
    "ConsoleSafetyMonitor",
    "DEFAULT_TASK_HINT",
    "DispatchGate",
    "GatedController",
    "TaskScopedBackend",
    "end_task_session",
    "format_tick_lines",
    "goal_with_hint",
    "main",
    "pick_ui_mode",
    "points_in_rects",
    "run_console",
    "step_points",
]


if __name__ == "__main__":
    raise SystemExit(main())
