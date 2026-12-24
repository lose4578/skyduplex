"""Menu-bar icon (always), optional Dock icon, task-end notifications, global hotkeys and
the live side of the settings window for the running console.

The status item shows a small orb in the console's state colour; its menu (rebuilt each time it
opens, see :func:`menu_model`) has the current state, pause / resume, stop, clear & new task,
show / hide the timeline, recent tasks (replays), copy the timeline as Markdown, settings,
language and quit. Quit goes through ``ConsoleCore.quit`` (recording closed, backend shut down).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from skydive.mac.i18n import get_lang, set_lang, tr

# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


@dataclass
class MenuEntry:
    title: str  # English (translated when built)
    action: str = ""  # selector on the menu target; "" = disabled info line
    enabled: bool = True
    checked: bool = False
    key: str = ""
    submenu: Optional[List["MenuEntry"]] = None
    tag: int = 0


SEP = MenuEntry("-")


def menu_model(*, status: str, goal: Optional[str], running: bool, paused: bool, pending: bool, overlay: bool,
               expanded: bool, has_replay: bool, recent: Sequence[Tuple[str, str]], lang_pref: str,
               stats: Optional[bool] = None) -> List[MenuEntry]:
    """The status-item menu for the current console state (``recent``: ``[(label, path)]``)."""
    head = status if not goal else f"{status} · {goal[:40]}{'…' if len(goal) > 40 else ''}"
    items: List[MenuEntry] = [MenuEntry(head, "", enabled=False)]
    if pending:
        items.append(MenuEntry("Allow the pending action", "allowPending:"))
    items += [
        SEP,
        MenuEntry("Resume" if paused else "Pause", "pauseResume:", enabled=running),
        MenuEntry("Stop task", "stopTask:", enabled=running),
        MenuEntry("Clear & new task", "clearNew:"),
        MenuEntry(("Hide timeline" if expanded else "Show timeline") if overlay else "Show console", "toggleTimeline:"),
    ]
    if stats is not None:  # overlay only: the top-left status panel (KV cache, latency, thinking)
        items.append(MenuEntry("Status panel", "toggleStats:", checked=stats))
    items += [
        MenuEntry("Open replay", "openReplay:", enabled=has_replay),
        MenuEntry("Recent tasks", submenu=[MenuEntry(lbl, "openRun:", tag=i) for i, (lbl, _p) in enumerate(recent)]
                  + ([SEP] if recent else [MenuEntry("No recordings yet", "", enabled=False), SEP])
                  + [MenuEntry("Open runs folder", "openRunsDir:")]),
        MenuEntry("Copy timeline as Markdown", "copyTimeline:"),
        SEP,
        MenuEntry("Settings…", "openSettings:", key=","),
        MenuEntry("Language", submenu=[MenuEntry(t, "setLang:", checked=lang_pref == v, tag=i)
                                       for i, (v, t) in enumerate(LANG_ITEMS)]),
        SEP,
        MenuEntry("Quit", "quitConsole:", key="q"),
    ]
    return items


LANG_ITEMS = (("auto", "Auto (system)"), ("zh", "中文"), ("en", "English"))


def recent_runs(runs_dir: Any, limit: int = 10) -> List[Tuple[str, str]]:
    """Newest task recordings: ``[(label, run dir)]``; label = ``MM-DD HH:MM  goal-slug``."""
    try:
        root = Path(runs_dir).expanduser()
        dirs = [d for d in root.iterdir() if d.is_dir() and ((d / "events.jsonl").exists() or (d / "replay.html").exists())]
    except Exception:
        return []
    dirs.sort(key=lambda d: d.name, reverse=True)
    out: List[Tuple[str, str]] = []
    for d in dirs[:limit]:
        name = d.name
        parts = name.split("-", 3)  # YYYYMMDD-HHMMSS-NNN-slug
        if len(parts) >= 3 and len(parts[0]) == 8 and len(parts[1]) == 6:
            stamp = f"{parts[0][4:6]}-{parts[0][6:8]} {parts[1][:2]}:{parts[1][2:4]}"
            slug = parts[3] if len(parts) > 3 else ""
            out.append((f"{stamp}  {slug.replace('-', ' ')}".strip(), str(d)))
        else:
            out.append((name, str(d)))
    return out


def timeline_markdown(cards: Sequence[Any], goal: Optional[str] = None) -> str:
    """The timeline as Markdown (user / model text / actions / notes), for copy or export."""
    lines: List[str] = [f"# {goal}" if goal else "# SkyDuplex task", ""]
    for c in cards:
        k = getattr(c, "kind", "")
        text = str(getattr(c, "text", "") or "")
        tick = getattr(c, "tick", None)
        pre = f"`#{tick}` " if tick is not None else ""
        if k == "user":
            lines.append(f"- **You:** {text}" + (f" _({getattr(c, 'caption', '')})_" if getattr(c, "caption", "") else ""))
        elif k == "say":
            lines.append(f"- {pre}**Model:** {text}")
        elif k == "think":
            lines.append(f"- {pre}_think:_ {text}")
        elif k == "action":
            badge = getattr(c, "badge", "")
            lines.append(f"- {pre}`{text}`" + (f" — {badge}" if badge else ""))
        elif k == "wait":
            lines.append(f"- {pre}_{text or 'wait'}_")
        elif k in ("note", "system", "end"):
            lines.append(f"- _{text}_")
    return "\n".join(lines).rstrip() + "\n"


def notify(title: str, body: str, *, sound: bool = True, banner: bool = True) -> None:
    """macOS notification (``osascript``; clicking it can't open the replay -- no app bundle) + sound."""
    if banner:
        def q(s: str) -> str:
            return s.replace("\\", "\\\\").replace('"', '\\"')

        try:
            subprocess.Popen(["osascript", "-e", f'display notification "{q(body)}" with title "{q(title)}"'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
    if sound:
        try:
            import AppKit  # type: ignore[import-not-found]

            snd = AppKit.NSSound.soundNamed_("Glass")
            if snd is not None:
                snd.play()
        except Exception:
            pass


def end_title(reason: str) -> str:
    if reason in ("terminate", "sleep"):
        return "Task finished"
    if reason == "refuse":
        return "Task refused"
    if reason.startswith("stopped"):
        return "Task stopped"
    if reason == "error":
        return "Task error"
    return "Task finished"


# ---------------------------------------------------------------------------
# AppKit side
# ---------------------------------------------------------------------------

_CLS: Dict[str, Any] = {}


def _classes() -> Dict[str, Any]:
    if _CLS:
        return _CLS
    import AppKit  # type: ignore[import-not-found]

    class SkyMenuTarget(AppKit.NSObject):  # type: ignore[misc]
        def menuNeedsUpdate_(self, menu: Any) -> None:
            self.owner.rebuild(menu)

        def allowPending_(self, _s: Any) -> None:
            self.owner.ui.answer_approval(True)

        def pauseResume_(self, _s: Any) -> None:
            self.owner.ui.on_pause_resume()

        def stopTask_(self, _s: Any) -> None:
            self.owner.ui.on_stop()

        def clearNew_(self, _s: Any) -> None:
            self.owner.clear_new()

        def toggleTimeline_(self, _s: Any) -> None:
            self.owner.toggle_timeline()

        def toggleStats_(self, _s: Any) -> None:
            toggle = getattr(self.owner.ui, "toggle_stats", None)
            if callable(toggle):
                toggle()

        def openReplay_(self, _s: Any) -> None:
            self.owner.ui.on_open_replay()

        def openRun_(self, s: Any) -> None:
            self.owner.open_run(int(s.tag()))

        def openRunsDir_(self, _s: Any) -> None:
            self.owner.open_runs_dir()

        def copyTimeline_(self, _s: Any) -> None:
            self.owner.copy_timeline()

        def openSettings_(self, _s: Any) -> None:
            self.owner.open_settings()

        def setLang_(self, s: Any) -> None:
            self.owner.set_language(LANG_ITEMS[int(s.tag())][0])

        def quitConsole_(self, _s: Any) -> None:
            self.owner.core.quit()

        # NSApplication delegate (Dock icon)
        def applicationDockMenu_(self, _app: Any) -> Any:
            m = AppKit.NSMenu.alloc().init()
            m.setAutoenablesItems_(False)
            self.owner.rebuild(m, dock=True)
            return m

        def applicationShouldHandleReopen_hasVisibleWindows_(self, _app: Any, _vis: bool) -> bool:
            self.owner.toggle_timeline(show=True)
            return False

        def applicationShouldTerminate_(self, _app: Any) -> int:
            if self.owner.core.state == "closed":
                return AppKit.NSTerminateNow
            self.owner.core.quit()
            return AppKit.NSTerminateCancel

    _CLS.update(AppKit=AppKit, Target=SkyMenuTarget)
    return _CLS


class ConsoleExtras:
    """Main thread. Owns the status item, the Dock delegate, hotkeys, notifications and the
    running-mode settings window. ``prefs`` holds the live settings (console_config keys)."""

    def __init__(self, core: Any, ui: Any, *, overlay_mode: bool, prefs: Dict[str, Any], base_execute_allowed: bool,
                 displays: Sequence[Any] = (), log_fn: Callable[[str], None] = print,
                 request_restart: Callable[[], None] = lambda: None) -> None:
        self.core, self.ui = core, ui
        self.overlay_mode = overlay_mode
        self.prefs = dict(prefs)
        self.base_execute_allowed = bool(base_execute_allowed)
        self.displays = list(displays)
        self.log = log_fn
        self.request_restart = request_restart
        self.c = _classes()
        self.item: Any = None
        self.target: Any = None
        self.hotkeys: Any = None
        self.settings: Any = None
        self._timer: Any = None
        self._img_key: Any = None
        self._recent: List[Tuple[str, str]] = []

    # -- setup -----------------------------------------------------------------

    def install(self) -> None:
        AppKit = self.c["AppKit"]
        self.target = self.c["Target"].alloc().init()
        self.target.owner = self
        bar = AppKit.NSStatusBar.systemStatusBar()
        self.item = bar.statusItemWithLength_(AppKit.NSSquareStatusItemLength)
        menu = AppKit.NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)
        menu.setDelegate_(self.target)
        self.item.setMenu_(menu)
        self._update_icon(force=True)
        app = AppKit.NSApplication.sharedApplication()
        app.setDelegate_(self.target)  # Dock menu / reopen / Cmd-Q from anywhere -> core.quit()
        if self.prefs.get("dock_icon"):
            app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
            app.setApplicationIconImage_(self._orb_image(128.0, "idle"))
        from skydive.mac.console_hotkeys import GlobalHotkeys

        self.hotkeys = GlobalHotkeys(log_fn=self.log)
        self.apply(self.prefs, initial=True)
        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.5, True, lambda _t: self._update_icon())

    def window_ids(self) -> List[int]:
        try:
            w = self.item.button().window()
            return [int(w.windowNumber())] if w is not None else []
        except Exception:
            return []

    # -- icon ------------------------------------------------------------------

    def _state_key(self) -> str:
        from skydive.mac.console_overlay import orb_state

        label, key, _ = getattr(self.ui, "_status", ("", "", ""))
        if getattr(self.ui, "_approval", None) is not None:
            return "held"
        return orb_state(self.core.state, label or "", key or "")

    def _orb_image(self, size: float, state: str) -> Any:
        from skydive.mac.console_overlay import ORB

        AppKit = self.c["AppKit"]
        inner, outer, _p, _l = ORB.get(state, ORB["idle"])
        img = AppKit.NSImage.alloc().initWithSize_((size, size))
        img.lockFocus()
        r = size * 0.36
        cx = cy = size / 2.0
        path = AppKit.NSBezierPath.bezierPathWithOvalInRect_(((cx - r, cy - r), (2 * r, 2 * r)))
        grad = AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(
            AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*outer, 1.0), AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(*inner, 1.0))
        grad.drawInBezierPath_relativeCenterPosition_(path, (-0.35, 0.40))
        AppKit.NSColor.colorWithWhite_alpha_(1.0, 0.35).setFill()
        AppKit.NSBezierPath.bezierPathWithOvalInRect_(((cx - r * 0.45, cy + r * 0.25), (r * 0.7, r * 0.42))).fill()
        img.unlockFocus()
        return img

    def _update_icon(self, force: bool = False) -> None:
        try:
            st = self._state_key()
            if force or st != self._img_key:
                self._img_key = st
                btn = self.item.button()
                btn.setImage_(self._orb_image(18.0, st))
                label = getattr(self.ui, "_status", ("",))[0] or st
                btn.setToolTip_(f"SkyDuplex · {tr(label)}")
        except Exception:
            pass

    # -- menu ------------------------------------------------------------------

    def rebuild(self, menu: Any, dock: bool = False) -> None:
        AppKit = self.c["AppKit"]
        menu.removeAllItems()
        core, ui = self.core, self.ui
        label = getattr(ui, "_status", ("",))[0] or core.state
        self._recent = recent_runs(core.runs_dir)
        model = menu_model(
            status=label, goal=core.goal, running=core.running, paused=bool(core.gate.paused and core.running),
            pending=getattr(ui, "_approval", None) is not None, overlay=self.overlay_mode,
            expanded=bool(getattr(ui, "expanded", False)), has_replay=bool(core.current_run_dir or core.last_run_dir),
            recent=self._recent, lang_pref=str(self.prefs.get("lang") or "auto"),
            stats=bool(getattr(ui, "show_stats", False)) if self.overlay_mode and hasattr(ui, "toggle_stats") else None,
        )
        if dock:
            model = [e for e in model if e.action != "quitConsole:"]  # the Dock adds its own Quit
        self._fill(menu, model)

    def _fill(self, menu: Any, entries: Sequence[MenuEntry]) -> None:
        AppKit = self.c["AppKit"]
        for e in entries:
            if e.title == "-":
                menu.addItem_(AppKit.NSMenuItem.separatorItem())
                continue
            it = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(tr(e.title), e.action or None, e.key)
            it.setTarget_(self.target)
            it.setEnabled_(bool(e.enabled and (e.action or e.submenu)))
            it.setTag_(e.tag)
            if e.checked:
                it.setState_(AppKit.NSControlStateValueOn)
            if e.submenu is not None:
                sub = AppKit.NSMenu.alloc().init()
                sub.setAutoenablesItems_(False)
                self._fill(sub, e.submenu)
                it.setSubmenu_(sub)
            menu.addItem_(it)

    # -- actions ---------------------------------------------------------------

    def clear_new(self) -> None:
        if self.overlay_mode and not getattr(self.ui, "expanded", True):
            pass
        self.ui.on_new_task()

    def toggle_timeline(self, show: bool = False) -> None:
        if self.overlay_mode:
            if show and self.ui.expanded:
                return
            self.ui.toggle_expanded()
        else:
            self.ui.window.orderFrontRegardless()

    def open_run(self, idx: int) -> None:
        if 0 <= idx < len(self._recent):
            from skydive.mac.recorder import build_replay, open_in_browser

            try:
                open_in_browser(build_replay(self._recent[idx][1]))
            except Exception as exc:
                self.ui.timeline.note(f"Could not build the replay: {exc!r}", "warn")

    def open_runs_dir(self) -> None:
        d = Path(self.core.runs_dir).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["open", str(d)])

    def copy_timeline(self) -> None:
        AppKit = self.c["AppKit"]
        md = timeline_markdown(self.ui.timeline.cards, self.core.goal)
        pb = AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(md, AppKit.NSPasteboardTypeString)
        self.ui.timeline.system("Timeline copied as Markdown")

    def set_language(self, pref: str) -> None:
        from skydive.mac.console_config import load_config, save_config

        self.prefs["lang"] = pref
        try:
            cfg = load_config()
            cfg["lang"] = pref
            save_config(cfg)
        except Exception:
            pass
        set_lang(pref)
        self.ui.relocalize()
        self._update_icon(force=True)

    def open_settings(self) -> None:
        from skydive.mac.console_config import load_config, save_config
        from skydive.mac.console_health import health_report
        from skydive.mac.console_settings import SettingsWindow

        if self.settings is not None and self.settings.window is not None:
            self.settings.window.makeKeyAndOrderFront_(None)
            return
        cur = dict(load_config())
        cur.update({k: v for k, v in self.prefs.items() if k in cur})

        def on_save(v: Dict[str, Any]) -> None:
            save_config(v)
            self.apply(v)

        def on_restart(v: Dict[str, Any]) -> None:
            save_config(v)
            self.request_restart()

        def on_cancel() -> None:
            self.settings = None

        self.settings = SettingsWindow(cur, mode="running", displays=self.displays, on_save=on_save, on_primary=on_restart,
                                       on_cancel=on_cancel, health=lambda v: health_report(v))
        self.settings.show(activate=True)

    # -- live settings ---------------------------------------------------------

    def apply(self, v: Dict[str, Any], initial: bool = False) -> None:
        """Apply the hot settings to the running console."""
        core, ui = self.core, self.ui
        self.prefs.update(v)
        p = self.prefs
        if not initial and (p.get("lang") or "auto") != getattr(self, "_lang_pref", None):
            set_lang(p.get("lang"))
            ui.relocalize()
        self._lang_pref = p.get("lang") or "auto"
        core.execute_allowed = self.base_execute_allowed and bool(p.get("allow_execute", True))
        if not core.execute_allowed and not core.controller.dry_run:
            core.set_dry_run(True)
        core.controller.confirm_mode = str(p.get("confirm_mode") or "off")
        core.controller.confirm_seconds = float(max(1, int(p.get("confirm_seconds") or 3)))
        backend = getattr(getattr(core, "agent", None), "backend", None)
        if backend is not None and hasattr(backend, "target_guard"):
            backend.target_guard = str(p.get("target_guard") or "pixel")
        if "task_hint" in p:  # used from the next task on; "" / None = off
            core.task_hint = str(p.get("task_hint") or "")
        slow = p.get("action_speed") == "slow"
        core.controller.pre_action_delay_s = 0.6 if slow else 0.0
        core.controller.event_delay_s = 0.05 if slow else 0.0
        if not initial:
            core.max_ticks = int(p.get("max_ticks") or 0)
            core.record = bool(p.get("record", True))
            if p.get("runs_dir"):
                core.runs_dir = Path(str(p["runs_dir"])).expanduser()
        if self.hotkeys is not None:
            bindings: Dict[str, Callable[[], None]] = {}
            holds: Dict[str, Tuple[Callable[[], None], Callable[[], None]]] = {}
            if p.get("hotkey_focus"):
                bindings[str(p["hotkey_focus"])] = self.focus_input
            if p.get("hotkey_pause"):
                bindings[str(p["hotkey_pause"])] = ui.on_pause_resume
            voice = self._voice_input(p)
            if voice is not None:
                spec = str(p["voice_hotkey"])
                if (p.get("voice_mode") or "hold") == "toggle":
                    bindings[spec] = voice.toggle
                else:
                    holds[spec] = (voice.press, voice.release)
            bad = self.hotkeys.set(bindings, holds)
            for spec in bad:
                self.log(f"[console] ignoring hotkey {spec!r} (use e.g. alt+space, ctrl+alt+p)")

    def _voice_input(self, p: Dict[str, Any]) -> Any:
        """The UI's :class:`~skydive.mac.voice.VoiceInput` (created on first use), or None when the
        voice hotkey is off. Speech services and models are read from the settings at each press."""
        ui = self.ui
        if not p.get("voice_hotkey"):
            if getattr(ui, "voice", None) is not None:
                ui.voice.cancel()
                ui.voice = None
            return None
        if getattr(ui, "voice", None) is None:
            from PyObjCTools import AppHelper  # type: ignore[import-not-found]

            from skydive.mac.voice import VoiceInput, providers_from_env

            def providers() -> Any:
                q = self.prefs
                return providers_from_env(str(q.get("voice_provider") or "dashscope"), str(q.get("voice_fallback") or "gemini"),
                                          dashscope_model=str(q.get("voice_dashscope_model") or ""),
                                          gemini_model=str(q.get("voice_gemini_model") or ""),
                                          hotwords=str(q.get("voice_hotwords") or ""))

            ui.voice = VoiceInput(providers=providers, sink=ui, set_hold=self.core.set_dictating,
                                  post=lambda fn: AppHelper.callAfter(fn), log=self.log)
        return ui.voice

    def focus_input(self) -> None:
        """Global hotkey: bring up the input bar / console and put the caret in it."""
        ui = self.ui
        if self.overlay_mode:
            ui.window.orderFrontRegardless()
            ui.focus_input()
        else:
            AppKit = self.c["AppKit"]
            AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            ui.window.makeKeyAndOrderFront_(None)
            ui.window.makeFirstResponder_(ui.input)

    # -- task end --------------------------------------------------------------

    def on_task_end(self, reason: str, run_dir: str, task: int) -> None:
        AppKit = self.c["AppKit"]
        try:
            front = bool(AppKit.NSApplication.sharedApplication().isActive())
        except Exception:
            front = False
        if front or not (self.prefs.get("notify") or self.prefs.get("notify_sound")):
            return
        body = (self.core.goal or "")[:80]
        if run_dir:
            body += " — " + tr("Replay: menu bar → Recent tasks")
        notify(f"SkyDuplex · {tr(end_title(reason))}", body, sound=bool(self.prefs.get("notify_sound")), banner=bool(self.prefs.get("notify")))

    def close(self) -> None:
        try:
            if self._timer is not None:
                self._timer.invalidate()
            if self.hotkeys is not None:
                self.hotkeys.close()
            if self.settings is not None:
                self.settings.close()
            if self.item is not None:
                self.c["AppKit"].NSStatusBar.systemStatusBar().removeStatusItem_(self.item)
        except Exception:
            pass
        self.item = None


__all__ = ["ConsoleExtras", "LANG_ITEMS", "MenuEntry", "end_title", "menu_model", "notify", "recent_runs", "timeline_markdown"]
