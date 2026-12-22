"""Console settings window (also the ``--setup`` launcher) + environment check.

One native window, dark like the console: the saved settings of
:mod:`skydive.mac.console_config` on the left, the permission / model-file check of
:mod:`skydive.mac.console_health` on the right. Used two ways:

* ``skyduplex mac --console --setup`` / ``skyduplex console`` without saved settings:
  :func:`run_setup` shows it before anything else; "Launch" saves and returns the settings.
* menu bar "Settings…" while the console runs: "Save" applies what can change live
  (language, Execute permission, confirmation, hotkeys, notifications, max ticks, recording) and
  says which changes need a restart; "Restart now" saves and relaunches the console.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from skydive.mac.console_config import FIELDS, Field, coerce, normalise, restart_needed
from skydive.mac.i18n import tr

Values = Dict[str, Any]

LEFT_W = 520.0
RIGHT_W = 360.0
ROW_H = 30.0
LABEL_W = 190.0


def display_choices(displays: Sequence[Any]) -> List[Tuple[Any, str]]:
    """``[(None, "Auto"), (0, "Display 0 · 1470×956"), …]`` for the console-display popup."""
    out: List[Tuple[Any, str]] = [(None, "Auto")]
    for i, d in enumerate(displays or ()):
        out.append((i, f"Display {i} · {float(getattr(d, 'width_pt', 0)):.0f}×{float(getattr(d, 'height_pt', 0)):.0f}" + (" · main" if getattr(d, "is_main", False) else "")))
    return out


def field_choices(f: Field, displays: Sequence[Any] = ()) -> List[Tuple[Any, str]]:
    if f.kind == "display":
        return display_choices(displays)
    return list(f.choices)


def save_message(old: Values, new: Values) -> Tuple[str, List[str]]:
    """Status text after Save while running + the keys that need a restart."""
    keys = restart_needed(old, new)
    return ("Saved. Some changes apply after a restart." if keys else "Saved."), keys


_CLASSES: Dict[str, Any] = {}


def _classes() -> Dict[str, Any]:
    if _CLASSES:
        return _CLASSES
    import AppKit  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    class SkySettingsFlipped(AppKit.NSView):  # type: ignore[misc]
        def isFlipped(self) -> bool:
            return True

    class SkySettingsTarget(AppKit.NSObject):  # type: ignore[misc]
        def choose_(self, sender: Any) -> None:
            self.owner._choose(int(sender.tag()))

        def openPane_(self, sender: Any) -> None:
            self.owner._open_pane(int(sender.tag()))

        def recheck_(self, _sender: Any) -> None:
            self.owner.refresh_health()

        def save_(self, _sender: Any) -> None:
            self.owner._on_save()

        def primary_(self, _sender: Any) -> None:
            self.owner._on_primary()

        def cancel_(self, _sender: Any) -> None:
            self.owner._on_cancel()

        def changed_(self, _sender: Any) -> None:
            self.owner._on_changed()

        def windowWillClose_(self, _note: Any) -> None:
            self.owner._on_closed()

    _CLASSES.update(AppKit=AppKit, objc=objc, Flipped=SkySettingsFlipped, Target=SkySettingsTarget)
    return _CLASSES


class SettingsWindow:
    """Main thread only. ``mode``: ``setup`` (primary button = Launch) or ``running`` (Restart now)."""

    def __init__(
        self,
        values: Values,
        *,
        mode: str = "running",
        displays: Sequence[Any] = (),
        on_save: Optional[Callable[[Values], None]] = None,
        on_primary: Optional[Callable[[Values], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        health: Optional[Callable[[Values], List[Any]]] = None,
    ) -> None:
        self.values = normalise(values)
        self.saved = dict(self.values)
        self.mode = mode
        self.displays = list(displays)
        self.on_save = on_save
        self.on_primary_cb = on_primary
        self.on_cancel = on_cancel
        self.health_fn = health
        self.window: Any = None
        self.controls: Dict[str, Any] = {}
        self._choice_vals: Dict[str, List[Any]] = {}
        self._health_items: List[Any] = []
        self._done = False

    # -- build -----------------------------------------------------------------

    def _label(self, text: str, frame: Any, *, size: float = 12.5, bold: bool = False, align: int = 2, alpha: float = 0.78, wrap: bool = False) -> Any:
        AppKit = self.c["AppKit"]
        t = AppKit.NSTextField.labelWithString_(tr(text))
        t.setFrame_(frame)
        t.setFont_(AppKit.NSFont.systemFontOfSize_weight_(size, AppKit.NSFontWeightSemibold if bold else AppKit.NSFontWeightRegular))
        t.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(1.0, alpha))
        t.setAlignment_(align)
        if wrap:
            t.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
            t.cell().setWraps_(True)
        else:
            t.setLineBreakMode_(AppKit.NSLineBreakByTruncatingMiddle)
        return t

    def _button(self, title: str, action: str, frame: Any, tag: int = 0, key: str = "") -> Any:
        AppKit = self.c["AppKit"]
        b = AppKit.NSButton.buttonWithTitle_target_action_(tr(title), self.target, action)
        b.setFrame_(frame)
        b.setTag_(tag)
        b.setBezelStyle_(AppKit.NSBezelStyleRounded)
        if key:
            b.setKeyEquivalent_(key)
        return b

    def build(self) -> None:
        c = self.c = _classes()
        AppKit = c["AppKit"]
        self.target = c["Target"].alloc().init()
        self.target.owner = self
        W, H = LEFT_W + RIGHT_W + 40.0, 640.0
        scr = AppKit.NSScreen.mainScreen().visibleFrame()
        H = min(H, float(scr.size.height) - 40.0)
        x = float(scr.origin.x) + (float(scr.size.width) - W) / 2.0
        y = float(scr.origin.y) + (float(scr.size.height) - H) / 2.0
        style = AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable | AppKit.NSWindowStyleMaskFullSizeContentView
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(((x, y), (W, H)), style, AppKit.NSBackingStoreBuffered, False)
        win.setReleasedWhenClosed_(False)
        win.setTitle_(tr("SkyDuplex Console Settings"))
        win.setTitlebarAppearsTransparent_(True)
        win.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        win.setSharingType_(AppKit.NSWindowSharingNone)
        win.setLevel_(AppKit.NSFloatingWindowLevel)
        win.setDelegate_(self.target)
        fx = AppKit.NSVisualEffectView.alloc().initWithFrame_(((0.0, 0.0), (W, H)))
        fx.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        fx.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        fx.setState_(AppKit.NSVisualEffectStateActive)
        win.setContentView_(fx)
        root = c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (W, H)))
        root.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        fx.addSubview_(root)
        self.window, self.root = win, root

        top = 38.0
        root.addSubview_(self._label("Settings", ((20.0, top), (300.0, 20.0)), size=15.0, bold=True, align=0, alpha=0.95))
        root.addSubview_(self._label("Command-line flags override these settings.", ((20.0, top + 22.0), (LEFT_W, 16.0)), size=11.0, align=0, alpha=0.5))
        # form in a scroll view
        form_top = top + 48.0
        form_h = H - form_top - 64.0
        sv = AppKit.NSScrollView.alloc().initWithFrame_(((10.0, form_top), (LEFT_W + 10.0, form_h)))
        sv.setDrawsBackground_(False)
        sv.setHasVerticalScroller_(True)
        sv.setAutohidesScrollers_(True)
        sv.setBorderType_(AppKit.NSNoBorder)
        doc_h = len(FIELDS) * ROW_H + 12.0
        doc = c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (LEFT_W, doc_h)))
        sv.setDocumentView_(doc)
        root.addSubview_(sv)
        for i, f in enumerate(FIELDS):
            self._build_row(doc, f, i, 6.0 + i * ROW_H)

        # health panel
        hx = LEFT_W + 30.0
        sep = AppKit.NSBox.alloc().initWithFrame_(((hx - 10.0, top), (1.0, H - top - 64.0)))
        sep.setBoxType_(AppKit.NSBoxSeparator)
        root.addSubview_(sep)
        root.addSubview_(self._label("Environment check", ((hx, top), (220.0, 20.0)), size=15.0, bold=True, align=0, alpha=0.95))
        root.addSubview_(self._button("Re-check", "recheck:", ((hx + RIGHT_W - 100.0, top - 4.0), (96.0, 28.0))))
        self.health_view = c["Flipped"].alloc().initWithFrame_(((hx, top + 34.0), (RIGHT_W, H - top - 100.0)))
        root.addSubview_(self.health_view)

        # buttons
        by = H - 48.0
        self.status = self._label("", ((20.0, by + 6.0), (LEFT_W - 40.0, 18.0)), size=11.5, align=0, alpha=0.65)
        root.addSubview_(self.status)
        primary = "Launch" if self.mode == "setup" else "Restart now"
        self.primary_btn = self._button(primary, "primary:", ((W - 20.0 - 130.0, by), (130.0, 32.0)), key="\r")
        root.addSubview_(self.primary_btn)
        if self.mode == "running":
            root.addSubview_(self._button("Save", "save:", ((W - 20.0 - 130.0 - 100.0, by), (96.0, 32.0))))
        root.addSubview_(self._button("Cancel", "cancel:", ((W - 20.0 - 130.0 - (200.0 if self.mode == "running" else 100.0), by), (96.0, 32.0)), key="\x1b"))
        self.refresh_health()

    def _build_row(self, doc: Any, f: Field, idx: int, y: float) -> None:
        AppKit = self.c["AppKit"]
        doc.addSubview_(self._label(f.label, ((0.0, y + 5.0), (LABEL_W, 18.0))))
        x = LABEL_W + 12.0
        w = LEFT_W - x - 8.0
        val = self.values.get(f.key)
        ctl: Any
        if f.kind in ("choice", "display"):
            ctl = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(((x, y), (w, 26.0)), False)
            choices = field_choices(f, self.displays)
            self._choice_vals[f.key] = [v for v, _ in choices]
            for _v, label in choices:
                ctl.addItemWithTitle_(tr(label))
            try:
                ctl.selectItemAtIndex_(self._choice_vals[f.key].index(val))
            except ValueError:
                ctl.selectItemAtIndex_(0)
            ctl.setTarget_(self.target)
            ctl.setAction_("changed:")
        elif f.kind == "bool":
            ctl = AppKit.NSButton.checkboxWithTitle_target_action_(tr(f.help or ""), self.target, "changed:")
            ctl.setFrame_(((x, y + 2.0), (w, 22.0)))
            ctl.setState_(AppKit.NSControlStateValueOn if val else AppKit.NSControlStateValueOff)
        else:
            has_pick = f.kind in ("path", "dir")
            ctl = AppKit.NSTextField.alloc().initWithFrame_(((x, y + 1.0), (w - (86.0 if has_pick else 0.0), 24.0)))
            ctl.setStringValue_("" if val is None else str(val))
            ctl.setPlaceholderString_(tr(f.help) if f.help else "")
            ctl.cell().setLineBreakMode_(AppKit.NSLineBreakByTruncatingHead)
            ctl.setTarget_(self.target)
            ctl.setAction_("changed:")
            if has_pick:
                doc.addSubview_(self._button("Choose…", "choose:", ((x + w - 82.0, y - 1.0), (84.0, 28.0)), tag=idx))
        if f.help and f.kind not in ("bool", "text"):
            ctl.setToolTip_(tr(f.help))
        doc.addSubview_(ctl)
        self.controls[f.key] = ctl

    # -- values ----------------------------------------------------------------

    def read(self) -> Values:
        AppKit = self.c["AppKit"]
        out = dict(self.values)
        for f in FIELDS:
            ctl = self.controls.get(f.key)
            if ctl is None:
                continue
            if f.kind in ("choice", "display"):
                vals = self._choice_vals.get(f.key, [])
                i = int(ctl.indexOfSelectedItem())
                out[f.key] = vals[i] if 0 <= i < len(vals) else f.default
            elif f.kind == "bool":
                out[f.key] = int(ctl.state()) == int(AppKit.NSControlStateValueOn)
            else:
                out[f.key] = coerce(f, str(ctl.stringValue() or ""))
        return normalise(out)

    def _choose(self, idx: int) -> None:
        AppKit = self.c["AppKit"]
        f = FIELDS[idx]
        panel = AppKit.NSOpenPanel.openPanel()
        panel.setCanChooseFiles_(f.kind == "path")
        panel.setCanChooseDirectories_(f.kind == "dir")
        panel.setAllowsMultipleSelection_(False)
        cur = str(self.controls[f.key].stringValue() or "")
        if cur:
            from pathlib import Path

            p = Path(cur).expanduser()
            d = p if p.is_dir() else p.parent
            if d.is_dir():
                panel.setDirectoryURL_(AppKit.NSURL.fileURLWithPath_(str(d)))
        if panel.runModal() == AppKit.NSModalResponseOK and panel.URLs():
            self.controls[f.key].setStringValue_(str(panel.URLs()[0].path()))
            self._on_changed()

    def _on_changed(self) -> None:
        self.refresh_health()

    # -- health ----------------------------------------------------------------

    def refresh_health(self) -> None:
        AppKit = self.c["AppKit"]
        view = self.health_view
        for sub in list(view.subviews()):
            sub.removeFromSuperview()
        items = self.health_fn(self.read()) if self.health_fn is not None else []
        self._health_items = list(items)
        y = 0.0
        for i, it in enumerate(items):
            ok = it.ok
            dot = "●"
            color = (AppKit.NSColor.systemGreenColor() if ok else AppKit.NSColor.systemRedColor() if ok is False else AppKit.NSColor.systemYellowColor())
            d = self._label(dot, ((0.0, y + 1.0), (16.0, 18.0)), size=12.0, align=0, alpha=1.0)
            d.setTextColor_(color)
            view.addSubview_(d)
            state = "Granted" if ok else ("Not granted" if ok is False else "Unknown")
            if it.key in ("gguf", "mmproj", "model"):
                state = "OK" if ok else ""
            view.addSubview_(self._label(f"{tr(it.label)}", ((20.0, y), (170.0, 18.0)), size=12.5, align=0, alpha=0.92))
            if state:
                view.addSubview_(self._label(state, ((190.0, y), (RIGHT_W - 190.0 - (92.0 if it.url and not ok else 0.0), 18.0)), size=12.0, align=0, alpha=0.6))
            if it.url and not ok:
                view.addSubview_(self._button("Open System Settings", "openPane:", ((RIGHT_W - 160.0, y - 5.0), (160.0, 26.0)), tag=i))
            y += 22.0
            if it.detail:
                h = 32.0 if len(tr(it.detail)) > 44 else 16.0
                view.addSubview_(self._label(it.detail, ((20.0, y), (RIGHT_W - 24.0, h)), size=11.0, align=0, alpha=0.5, wrap=True))
                y += h + 2.0
            y += 10.0
        bad = [i for i in items if i.ok is False]
        if hasattr(self, "status") and self.mode == "setup":
            self.status.setStringValue_(tr("Fix the red items before launching.") if bad else "")

    def _open_pane(self, idx: int) -> None:
        from skydive.mac.console_health import open_pane

        if 0 <= idx < len(self._health_items):
            open_pane(self._health_items[idx].url)

    # -- buttons ---------------------------------------------------------------

    def _on_save(self) -> None:
        new = self.read()
        msg, _keys = save_message(self.saved, new)
        if self.on_save is not None:
            self.on_save(new)
        self.saved = dict(new)
        self.status.setStringValue_(tr(msg))

    def _on_primary(self) -> None:
        new = self.read()
        self._done = True
        if self.on_primary_cb is not None:
            self.on_primary_cb(new)
        self.close()

    def _on_cancel(self) -> None:
        self._done = True
        self.close()
        if self.on_cancel is not None:
            self.on_cancel()

    def _on_closed(self) -> None:
        if not self._done:
            self._done = True
            if self.on_cancel is not None:
                self.on_cancel()

    def show(self, activate: bool = True) -> None:
        if self.window is None:
            self.build()
        if activate:
            self.c["AppKit"].NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            self.window.makeKeyAndOrderFront_(None)
        else:
            self.window.orderFrontRegardless()

    def close(self) -> None:
        if self.window is not None:
            self.window.setDelegate_(None)
            self.window.orderOut_(None)
            self.window.close()
            self.window = None


def run_setup(values: Values, *, lang: Optional[str] = None, activate: bool = True) -> Optional[Values]:
    """Show the settings window before launch; returns the saved settings or None (cancelled)."""
    from skydive.mac.console_config import save_config
    from skydive.mac.console_health import health_report
    from skydive.mac.i18n import set_lang
    from skydive.mac.visualizer import _stop_app

    c = _classes()
    AppKit = c["AppKit"]
    set_lang(lang or values.get("lang"))
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    try:
        from skydive.mac.permissions import check_macos_permissions

        displays = list(check_macos_permissions(prompt=False).displays)
    except Exception:
        displays = []
    box: Dict[str, Any] = {}

    def launch(v: Values) -> None:
        save_config(v)
        box["values"] = v
        _stop_app(AppKit)

    win = SettingsWindow(values, mode="setup", displays=displays, on_primary=launch,
                         on_cancel=lambda: _stop_app(AppKit), health=lambda v: health_report(v))
    win.show(activate=activate)
    app.run()
    win.close()
    return box.get("values")


__all__ = ["SettingsWindow", "display_choices", "field_choices", "run_setup", "save_message"]
