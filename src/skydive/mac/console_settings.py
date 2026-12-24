"""Console settings window (also the ``--setup`` launcher) + environment check.

System-Settings-style window: a sidebar of sections (General, Model, Safety, Shortcuts &
Notifications, Recording, Permissions & Environment) with red badges where something needs
attention, the selected section's grouped cards on the right, and a fixed footer with a one-line
health summary and the buttons. The fields and their load / save come from
:mod:`skydive.mac.console_config` (``Field.section`` / ``Field.description``); the checks from
:mod:`skydive.mac.console_health`. Used two ways:

* ``skyduplex mac --console --setup`` / ``skyduplex console`` without saved settings:
  :func:`run_setup` shows it before anything else; "Launch" saves and returns the settings.
* menu bar "Settings…" while the console runs: "Save" applies what can change live
  (language, Execute permission, confirmation, hotkeys, notifications, max ticks, recording);
  rows that only apply after a restart say so, and "Restart now" saves and relaunches the console.

Everything above :func:`_classes` is pure (no AppKit) and unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from skydive.mac.console_config import FIELD_BY_KEY, FIELDS, Field, coerce, normalise, restart_needed
from skydive.mac.fonts import ui_font
from skydive.mac.i18n import get_lang, tr

Values = Dict[str, Any]


# ---------------------------------------------------------------------------
# Page model (pure)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    id: str
    title: str  # English, translated at render time
    symbol: str  # SF Symbol
    color: str  # NSColor class method for the sidebar tile


SECTIONS: Tuple[Section, ...] = (
    Section("general", "General", "gearshape.fill", "systemGrayColor"),
    Section("model", "Model", "cpu.fill", "systemPurpleColor"),
    Section("safety", "Safety", "hand.raised.fill", "systemOrangeColor"),
    Section("shortcuts", "Shortcuts & Alerts", "keyboard.fill", "systemBlueColor"),
    Section("recording", "Recording", "record.circle.fill", "systemRedColor"),
    Section("permissions", "Permissions & Setup", "lock.shield.fill", "systemGreenColor"),
)
SECTION_BY_ID: Dict[str, Section] = {s.id: s for s in SECTIONS}

# Cards on each page: (group title, field keys in display order). Every field is in exactly one
# group, on the page of its ``Field.section``; the permissions page shows the health check.
PAGE_GROUPS: Dict[str, Tuple[Tuple[str, Tuple[str, ...]], ...]] = {
    "general": (("Console", ("ui", "lang", "console_display")), ("When launching", ("start_mode", "allow_execute")),
                ("Model instructions", ("task_hint",))),
    "model": (("Inference backend", ("backend",)), ("Model location", ("llama_url", "gguf", "mmproj", "model"))),
    "safety": (("Confirmation", ("confirm_mode", "confirm_seconds")), ("Before clicking", ("target_guard",)),
               ("Pace & limits", ("action_speed", "max_ticks"))),
    "shortcuts": (("Keyboard shortcuts", ("hotkey_focus", "hotkey_pause")),
                  ("Voice input", ("voice_hotkey", "voice_mode", "voice_provider", "voice_fallback", "voice_hotwords", "voice_dashscope_model", "voice_gemini_model")),
                  ("Notifications", ("notify", "notify_sound")),
                  ("App icon", ("dock_icon",))),
    "recording": (("Task recordings", ("record", "runs_dir")),),
    "permissions": (),
}
GROUP_NOTES: Dict[str, str] = {
    "Confirmation": "Applies in Execute mode only; risky actions are spotted by keywords.",
}

# Short segment titles where the field's choice label is long.
SEGMENT_LABELS: Dict[Tuple[str, Any], str] = {
    ("ui", "split"): "Two windows",
    ("ui", "overlay"): "Single screen",
    ("lang", "auto"): "Auto",
    ("confirm_mode", "each"): "Every action",
    ("action_speed", "slow"): "Slow",
    ("target_guard", "pixel"): "Pixels changed",
    ("target_guard", "strict"): "Strict",
    ("voice_mode", "hold"): "Hold to talk",
    ("voice_mode", "toggle"): "Press twice",
    ("voice_provider", "dashscope"): "Alibaba Cloud",
    ("voice_provider", "gemini"): "Google Gemini",
    ("voice_fallback", "dashscope"): "Alibaba Cloud",
    ("voice_fallback", "gemini"): "Google Gemini",
}
# One line under a segmented control explaining the selected choice.
CHOICE_NOTES: Dict[Tuple[str, Any], str] = {
    ("ui", "auto"): "Two windows when a second display is connected, otherwise single screen.",
    ("ui", "split"): "A console window with the full timeline, on another display.",
    ("ui", "overlay"): "One screen: actions drawn on the page, a floating input bar and status capsule.",
    ("confirm_mode", "off"): "Actions run without asking.",
    ("confirm_mode", "countdown"): "Enter / send / delete-like actions wait a few seconds; Esc or a click cancels.",
    ("confirm_mode", "each"): "Every action waits for your OK.",
    ("action_speed", "normal"): "Actions run as soon as the model decides.",
    ("action_speed", "slow"): "Pauses briefly before each action so you can follow along.",
    ("target_guard", "off"): "Clicks even if the target changed while the model was deciding. Fastest.",
    ("target_guard", "pixel"): "Holds a click only when the pixels around its target really changed.",
    ("target_guard", "strict"): "The model's own check; can hold clicks over changes elsewhere on the page.",
    ("voice_mode", "hold"): "Speak while holding the key; releasing it sends the text.",
    ("voice_mode", "toggle"): "Press once to start speaking, press again to send.",
    ("voice_fallback", "none"): "If the speech service fails, nothing is sent.",
}
# Backend option cards: (value, title, tag, tag colour, description).
BACKENDS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("llamacpp", "llama.cpp (native)", "Recommended", "systemGreenColor",
     "Runs in-process with the same input as training. Needs the GGUF model and mmproj."),
    ("gguf", "llama-server (HTTP)", "Compat mode, differs from training", "systemOrangeColor",
     "Talks to llama-server over HTTP. Its input differs from training, so results can be worse."),
    ("local", "PyTorch (local)", "", "",
     "Loads a PyTorch checkpoint (folder or Hugging Face repo id). Slow on a Mac; mainly for development."),
    ("ws", "WebSocket server", "", "",
     "Uses the server address supplied by the app launcher or --ws-url."),
)
# Second half of the path chip: (field kind, path_state) -> note.
PATH_NOTES: Dict[Tuple[str, str], str] = {
    ("path", "missing"): "File not found",
    ("dir", "missing"): "Not found",
    ("dir", "new"): "Created on first recording",
}
PLACEHOLDERS: Dict[str, str] = {"llama_url": "http://127.0.0.1:8080"}
WRAPPED_TEXT = ("task_hint",)  # text fields holding a sentence: wider, multi-line box
INT_RANGES: Dict[str, Tuple[int, int, int]] = {"max_ticks": (0, 10000, 10), "confirm_seconds": (1, 30, 1)}  # min, max, step
# Health items that are about the model (the rest are permissions).
MODEL_HEALTH_KEYS = ("gguf", "mmproj", "model")


def section_fields(section: str) -> List[Field]:
    """Fields on a page, in display order."""
    return [FIELD_BY_KEY[k] for _title, keys in PAGE_GROUPS.get(section, ()) for k in keys]


def field_visible(key: str, values: Values) -> bool:
    """Only what the current choices need: model files for the backend, seconds for countdown."""
    backend = values.get("backend")
    if key in ("gguf", "mmproj"):
        return backend == "llamacpp" or (backend == "gguf" and not values.get("llama_url"))
    if key == "llama_url":
        return backend == "gguf"
    if key == "model":
        return backend == "local"
    if key == "confirm_seconds":
        return values.get("confirm_mode") == "countdown"
    return True


def visible_keys(section: str, values: Values) -> List[str]:
    return [f.key for f in section_fields(section) if field_visible(f.key, values)]


def segment_label(key: str, value: Any, label: str) -> str:
    return SEGMENT_LABELS.get((key, value), label)


def health_section(item: Any) -> str:
    return "model" if getattr(item, "key", "") in MODEL_HEALTH_KEYS else "permissions"


def section_badges(items: Sequence[Any]) -> Dict[str, int]:
    """Problem count per sidebar section (``ok is False`` only; unknown is not a problem)."""
    out: Dict[str, int] = {}
    for it in items:
        if it.ok is False:
            s = health_section(it)
            out[s] = out.get(s, 0) + 1
    return out


def first_problem_section(items: Sequence[Any]) -> Optional[str]:
    """Where "Fix…" goes: model problems first (nothing works without it), then permissions."""
    bad = [health_section(i) for i in items if i.ok is False]
    for sid in ("model", "permissions"):
        if sid in bad:
            return sid
    return None


def summary_text(items: Sequence[Any]) -> str:
    """Footer line (English; translated by :func:`tr`)."""
    n = sum(1 for i in items if i.ok is False)
    if n == 0:
        return "All set"
    return "1 item needs attention" if n == 1 else f"{n} items need attention"


def issue_text(item: Any) -> str:
    """``GGUF model: Not set`` / ``辅助功能：未授权`` (translated)."""
    state = tr(item.detail) if item.key in MODEL_HEALTH_KEYS and item.detail else tr("Not granted")
    return f"{tr(item.label)}：{state}" if get_lang() == "zh" else f"{tr(item.label)}: {state}"


def readiness(items: Sequence[Any]) -> Tuple[bool, str, str, Optional[str]]:
    """``(ok, title, detail, section to fix)`` for the General page status card (translated)."""
    bad = [i for i in items if i.ok is False]
    if not bad:
        return True, tr("Ready to go"), tr("The model files and permissions are all set."), None
    sep = "；" if get_lang() == "zh" else " · "
    return False, tr(summary_text(items)), sep.join(issue_text(i) for i in bad[:3]), first_problem_section(items)


def path_state(f: Field, value: str) -> str:
    """``empty`` | ``ok`` | ``missing`` | ``repo`` (a Hugging Face id) | ``new`` (created on first use)."""
    val = str(value or "").strip()
    if not val:
        return "empty"
    p = Path(val).expanduser()
    if (f.kind == "path" and p.is_file()) or (f.kind == "dir" and p.is_dir()):
        return "ok"
    if f.key == "model" and "/" in val and not val.startswith(("/", "~", ".")):
        return "repo"
    if f.key == "runs_dir":
        return "new"
    return "missing"


def path_parts(value: str) -> Tuple[str, str]:
    """``(file name, parent dir with ~)`` for the path chip."""
    val = str(value or "").strip()
    if not val:
        return "", ""
    p = Path(val).expanduser()
    parent = str(p.parent)
    home = str(Path.home())
    if parent == home or parent.startswith(home + "/"):
        parent = "~" + parent[len(home):]
    return p.name or val, parent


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


def page_strings() -> List[str]:
    """Every fixed English string the window can show from the tables above (i18n test)."""
    out = [s.title for s in SECTIONS]
    out += [t for groups in PAGE_GROUPS.values() for t, _k in groups]
    out += list(GROUP_NOTES.values()) + list(SEGMENT_LABELS.values()) + list(CHOICE_NOTES.values()) + list(PATH_NOTES.values())
    for _v, title, tag, _c, desc in BACKENDS:
        out += [title, desc] + ([tag] if tag else [])
    for f in FIELDS:
        out += [f.label] + ([f.description] if f.description else []) + ([f.help] if f.help else [])
    return out


# ---------------------------------------------------------------------------
# AppKit
# ---------------------------------------------------------------------------

WIN_W, WIN_H = 760.0, 520.0
SIDEBAR_W = 220.0
HEADER_H = 50.0
FOOTER_H = 54.0
MARGIN = 24.0
PAD = 14.0

_CLASSES: Dict[str, Any] = {}


def _is_dark(view: Any) -> bool:
    import AppKit  # type: ignore[import-not-found]

    try:
        name = view.effectiveAppearance().bestMatchFromAppearancesWithNames_([AppKit.NSAppearanceNameAqua, AppKit.NSAppearanceNameDarkAqua])
        return str(name) == str(AppKit.NSAppearanceNameDarkAqua)
    except Exception:
        return False


def _classes() -> Dict[str, Any]:
    if _CLASSES:
        return _CLASSES
    import AppKit  # type: ignore[import-not-found]
    import objc  # type: ignore[import-not-found]

    def grey(white: float, alpha: float) -> Any:
        return AppKit.NSColor.colorWithWhite_alpha_(white, alpha)

    # (light, dark) fill / stroke per style
    STYLES = {
        "card": ((grey(1.0, 0.92), grey(1.0, 0.055)), (grey(0.0, 0.07), grey(1.0, 0.07))),
        "chip": ((grey(0.0, 0.04), grey(1.0, 0.05)), (None, None)),
        "selected": ((grey(0.0, 0.09), grey(1.0, 0.11)), (None, None)),
        "hairline": ((grey(0.0, 0.09), grey(0.0, 0.45)), (None, None)),
        "none": ((None, None), (None, None)),
    }
    SEP = (grey(0.0, 0.07), grey(1.0, 0.07))

    class SkySettingsFlipped(AppKit.NSView):  # type: ignore[misc]
        def isFlipped(self) -> bool:
            return True

    class SkySettingsFill(AppKit.NSView):  # type: ignore[misc]
        """Rounded fill (+ hairline stroke, + row separators); colours resolved per appearance."""

        def isFlipped(self) -> bool:
            return True

        def drawRect_(self, _rect: Any) -> None:
            dark = _is_dark(self)
            style = getattr(self, "style", "card")
            radius = float(getattr(self, "radius", 10.0))
            b = self.bounds()
            if style == "tint":
                fill, stroke = getattr(self, "tint", None), None
            else:
                fills, strokes = STYLES.get(style, STYLES["card"])
                fill, stroke = fills[1 if dark else 0], strokes[1 if dark else 0]
            path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(AppKit.NSInsetRect(b, 0.5, 0.5), radius, radius)
            if fill is not None:
                fill.set()
                path.fill()
            if stroke is not None:
                stroke.set()
                path.setLineWidth_(1.0)
                path.stroke()
            seps = getattr(self, "seps", None) or ()
            if seps:
                SEP[1 if dark else 0].set()
                w = float(b.size.width)
                for y in seps:
                    AppKit.NSBezierPath.fillRect_(((PAD, float(y)), (w - 2 * PAD, 1.0)))

    class SkySettingsRow(SkySettingsFill):  # type: ignore[misc]
        """Sidebar entry: click selects its section."""

        def acceptsFirstMouse_(self, _event: Any) -> bool:
            return True

        def mouseDown_(self, _event: Any) -> None:
            self.owner.select(self.section_id)

    class SkySettingsTarget(AppKit.NSObject):  # type: ignore[misc]
        def segment_(self, sender: Any) -> None:
            self.owner._on_segment(sender)

        def switch_(self, sender: Any) -> None:
            self.owner._on_switch(sender)

        def popup_(self, sender: Any) -> None:
            self.owner._on_popup(sender)

        def radio_(self, sender: Any) -> None:
            self.owner._on_radio(sender)

        def stepper_(self, sender: Any) -> None:
            self.owner._on_stepper(sender)

        def choose_(self, sender: Any) -> None:
            self.owner._choose(int(sender.tag()))

        def jump_(self, sender: Any) -> None:
            self.owner.select(SECTIONS[int(sender.tag())].id)

        def summary_(self, _sender: Any) -> None:
            self.owner.select(first_problem_section(self.owner._health_items) or "permissions")

        def openPane_(self, sender: Any) -> None:
            self.owner._open_pane(int(sender.tag()))

        def openRuns_(self, _sender: Any) -> None:
            self.owner._open_runs()

        def recheck_(self, _sender: Any) -> None:
            self.owner.refresh_health()

        def save_(self, _sender: Any) -> None:
            self.owner._on_save()

        def primary_(self, _sender: Any) -> None:
            self.owner._on_primary()

        def cancel_(self, _sender: Any) -> None:
            self.owner._on_cancel()

        def controlTextDidChange_(self, note: Any) -> None:
            self.owner._on_text(note.object(), final=False)

        def controlTextDidEndEditing_(self, note: Any) -> None:
            self.owner._on_text(note.object(), final=True)

        def windowDidResize_(self, _note: Any) -> None:
            self.owner._layout()

        def windowDidBecomeKey_(self, _note: Any) -> None:
            if self.owner.section == "permissions" and self.owner.window is not None:
                self.owner.refresh_health()

        def windowWillClose_(self, _note: Any) -> None:
            self.owner._on_closed()

    _CLASSES.update(AppKit=AppKit, objc=objc, Flipped=SkySettingsFlipped, Fill=SkySettingsFill, Row=SkySettingsRow,
                    Target=SkySettingsTarget)
    return _CLASSES


class SettingsWindow:
    """Main thread only. ``mode``: ``setup`` (primary button = Launch) or ``running`` (Save; Restart now)."""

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
        self.running = dict(self.values)  # what the running console was started with
        self.mode = mode
        self.displays = list(displays)
        self.on_save = on_save
        self.on_primary_cb = on_primary
        self.on_cancel = on_cancel
        self.health_fn = health
        self.window: Any = None
        self.section = "general"
        self.controls: Dict[str, Any] = {}
        self._steppers: Dict[str, Any] = {}
        self._choice_vals: Dict[str, List[Any]] = {}
        self._health_items: List[Any] = []
        self._status_text = ""
        self._done = False

    # -- small view helpers ----------------------------------------------------

    def _color(self, name: str) -> Any:
        return getattr(self.c["AppKit"].NSColor, name)()

    def _label(self, text: str, frame: Any = ((0.0, 0.0), (10.0, 10.0)), *, size: float = 13.0, weight: str = "regular",
               color: str = "labelColor", align: int = 0, wrap: bool = False) -> Any:
        AppKit = self.c["AppKit"]
        t = AppKit.NSTextField.labelWithString_(tr(text))
        t.setFrame_(frame)
        w = {"regular": AppKit.NSFontWeightRegular, "medium": AppKit.NSFontWeightMedium, "semibold": AppKit.NSFontWeightSemibold,
             "bold": AppKit.NSFontWeightBold}[weight]
        t.setFont_(ui_font(size, w, AppKit=AppKit))
        t.setTextColor_(self._color(color))
        t.setAlignment_(align)
        if wrap:
            t.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
            t.cell().setWraps_(True)
            t.setMaximumNumberOfLines_(0)
        else:
            t.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        return t

    def _text_h(self, t: Any, width: float) -> float:
        return float(t.cell().cellSizeForBounds_(((0.0, 0.0), (width, 2000.0))).height)

    def _button(self, title: str, action: str, frame: Any = None, tag: int = 0, key: str = "", small: bool = False) -> Any:
        AppKit = self.c["AppKit"]
        b = AppKit.NSButton.buttonWithTitle_target_action_(tr(title), self.target, action)
        b.setTag_(tag)
        b.setBezelStyle_(AppKit.NSBezelStyleRounded)
        if small:
            b.setControlSize_(AppKit.NSControlSizeSmall)
        b.setFont_(ui_font(11.0 if small else 13.0, AppKit=AppKit))
        b.sizeToFit()
        if frame is not None:
            b.setFrame_(frame)
        if key:
            b.setKeyEquivalent_(key)
        return b

    def _symbol(self, name: str, size: float, color: Optional[str] = None, weight: Any = None) -> Any:
        AppKit = self.c["AppKit"]
        img = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
        if img is None and name.endswith(".fill"):
            img = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name[: -len(".fill")], None)
        if img is None:
            return None
        cfg = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(size, weight if weight is not None else AppKit.NSFontWeightRegular)
        img = img.imageWithSymbolConfiguration_(cfg)
        return img

    def _icon(self, name: str, frame: Any, size: float, color: str) -> Any:
        AppKit = self.c["AppKit"]
        iv = AppKit.NSImageView.alloc().initWithFrame_(frame)
        img = self._symbol(name, size)
        if img is not None:
            iv.setImage_(img)
        iv.setContentTintColor_(self._color(color))
        iv.setImageScaling_(AppKit.NSImageScaleProportionallyDown)
        return iv

    def _fill(self, frame: Any, style: str = "card", radius: float = 10.0, tint: Any = None) -> Any:
        v = self.c["Fill"].alloc().initWithFrame_(frame)
        v.style, v.radius, v.tint, v.seps = style, radius, tint, []
        v.setAutoresizesSubviews_(False)
        return v

    def _status_icon(self, ok: Optional[bool], frame: Any) -> Any:
        name, color = ("checkmark.circle.fill", "systemGreenColor") if ok else (
            ("xmark.circle.fill", "systemRedColor") if ok is False else ("questionmark.circle.fill", "systemYellowColor"))
        return self._icon(name, frame, 14.0, color)

    # -- build -----------------------------------------------------------------

    def build(self, appearance: Optional[str] = None) -> None:
        """Create the window (not shown). ``appearance``: ``dark`` / ``light`` / None (follow the system)."""
        c = self.c = _classes()
        AppKit = c["AppKit"]
        self.target = c["Target"].alloc().init()
        self.target.owner = self
        W, H = WIN_W, WIN_H
        scr = AppKit.NSScreen.mainScreen()
        if scr is not None:
            vf = scr.visibleFrame()
            H = min(H, float(vf.size.height) - 40.0)
            x = float(vf.origin.x) + (float(vf.size.width) - W) / 2.0
            y = float(vf.origin.y) + (float(vf.size.height) - H) / 2.0
        else:
            x = y = 100.0
        style = (AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable | AppKit.NSWindowStyleMaskResizable
                 | AppKit.NSWindowStyleMaskFullSizeContentView)
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(((x, y), (W, H)), style, AppKit.NSBackingStoreBuffered, True)
        win.setReleasedWhenClosed_(False)
        win.setTitle_(tr("SkyDuplex Console Settings"))
        win.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        win.setTitlebarAppearsTransparent_(True)
        win.setContentMinSize_((640.0, 420.0))
        if appearance in ("dark", "light"):
            win.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua if appearance == "dark" else AppKit.NSAppearanceNameAqua))
        win.setSharingType_(AppKit.NSWindowSharingNone)  # the model never sees it
        win.setLevel_(AppKit.NSFloatingWindowLevel)
        win.setDelegate_(self.target)
        root = c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (W, H)))
        win.setContentView_(root)

        side = AppKit.NSVisualEffectView.alloc().initWithFrame_(((0.0, 0.0), (SIDEBAR_W, H)))
        side.setMaterial_(AppKit.NSVisualEffectMaterialSidebar)
        side.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        side.setState_(AppKit.NSVisualEffectStateFollowsWindowActiveState)
        main = AppKit.NSVisualEffectView.alloc().initWithFrame_(((SIDEBAR_W, 0.0), (W - SIDEBAR_W, H)))
        main.setMaterial_(AppKit.NSVisualEffectMaterialWindowBackground)
        main.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        main.setState_(AppKit.NSVisualEffectStateActive)
        root.addSubview_(side)
        root.addSubview_(main)
        self.side_list = c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (SIDEBAR_W, H)))
        side.addSubview_(self.side_list)
        self.divider = self._fill(((SIDEBAR_W - 1.0, 0.0), (1.0, H)), style="hairline", radius=0.0)
        root.addSubview_(self.divider)
        self.main = c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (W - SIDEBAR_W, H)))
        main.addSubview_(self.main)

        self.title_label = self._label("", ((MARGIN, 16.0), (W - SIDEBAR_W - 2 * MARGIN, 22.0)), size=15.0, weight="semibold")
        self.main.addSubview_(self.title_label)
        sv = AppKit.NSScrollView.alloc().initWithFrame_(((0.0, HEADER_H), (W - SIDEBAR_W, H - HEADER_H - FOOTER_H)))
        sv.setDrawsBackground_(False)
        sv.setHasVerticalScroller_(True)
        sv.setAutohidesScrollers_(True)
        sv.setBorderType_(AppKit.NSNoBorder)
        self.main.addSubview_(sv)
        self.scroll = sv
        self.footer = c["Flipped"].alloc().initWithFrame_(((0.0, H - FOOTER_H), (W - SIDEBAR_W, FOOTER_H)))
        self.main.addSubview_(self.footer)
        self.window, self.root, self.side_view, self.main_fx = win, root, side, main
        self.status = self._label("", size=11.0, color="secondaryLabelColor")
        self.refresh_health()

    def _layout(self) -> None:
        """Size the panes to the window, then redraw the sidebar, the page and the footer."""
        if self.window is None:
            return
        b = self.root.bounds()
        W, H = float(b.size.width), float(b.size.height)
        self.side_view.setFrame_(((0.0, 0.0), (SIDEBAR_W, H)))
        self.side_list.setFrame_(((0.0, 0.0), (SIDEBAR_W, H)))
        self.divider.setFrame_(((SIDEBAR_W - 1.0, 0.0), (1.0, H)))
        self.main_fx.setFrame_(((SIDEBAR_W, 0.0), (W - SIDEBAR_W, H)))
        self.main.setFrame_(((0.0, 0.0), (W - SIDEBAR_W, H)))
        self.title_label.setFrame_(((MARGIN, 16.0), (W - SIDEBAR_W - 2 * MARGIN, 22.0)))
        self.scroll.setFrame_(((0.0, HEADER_H), (W - SIDEBAR_W, H - HEADER_H - FOOTER_H)))
        self.footer.setFrame_(((0.0, H - FOOTER_H), (W - SIDEBAR_W, FOOTER_H)))
        self._render_sidebar()
        self._render_page()
        self._render_footer()

    def _render_sidebar(self) -> None:
        AppKit = self.c["AppKit"]
        view = self.side_list
        for sub in list(view.subviews()):
            sub.removeFromSuperview()
        badges = section_badges(self._health_items)
        y = 52.0
        for i, s in enumerate(SECTIONS):
            row = self.c["Row"].alloc().initWithFrame_(((10.0, y), (SIDEBAR_W - 20.0, 30.0)))
            row.style, row.radius, row.tint, row.seps = ("selected" if s.id == self.section else "none"), 7.0, None, []
            row.owner, row.section_id = self, s.id
            tile = self._fill(((8.0, 5.0), (20.0, 20.0)), style="tint", radius=5.5, tint=self._color(s.color))
            ic = self._icon(s.symbol, ((2.0, 2.0), (16.0, 16.0)), 10.5, "whiteColor")
            tile.addSubview_(ic)
            row.addSubview_(tile)
            n = badges.get(s.id, 0)
            bw = 0.0
            if n:
                bw = max(18.0, 9.0 + 7.0 * len(str(n)))
                badge = self._fill(((SIDEBAR_W - 20.0 - 8.0 - bw, 7.0), (bw, 16.0)), style="tint", radius=8.0, tint=self._color("systemRedColor"))
                num = self._label(str(n), ((0.0, 0.5), (bw, 14.0)), size=10.0, weight="bold", color="whiteColor", align=AppKit.NSTextAlignmentCenter)
                badge.addSubview_(num)
                row.addSubview_(badge)
            title = self._label(s.title, ((36.0, 6.5), (SIDEBAR_W - 20.0 - 36.0 - 8.0 - bw - 4.0, 17.0)), size=13.0,
                                weight="medium" if s.id == self.section else "regular")
            row.addSubview_(title)
            row.setToolTip_(tr(s.title))
            view.addSubview_(row)
            y += 32.0

    def _render_footer(self) -> None:
        AppKit = self.c["AppKit"]
        view = self.footer
        for sub in list(view.subviews()):
            sub.removeFromSuperview()
        w = float(view.frame().size.width)
        view.addSubview_(self._fill(((0.0, 0.0), (w, 1.0)), style="hairline", radius=0.0))
        bad = [i for i in self._health_items if i.ok is False]
        # right: buttons
        x = w - MARGIN
        by = 13.0

        def put(btn: Any) -> None:
            nonlocal x
            bw = max(84.0, float(btn.frame().size.width) + 12.0)
            x -= bw
            btn.setFrame_(((x, by), (bw, 28.0)))
            view.addSubview_(btn)
            x -= 10.0

        if self.mode == "setup":
            put(self._button("Launch", "primary:", key="\r"))
            put(self._button("Cancel", "cancel:", key="\x1b"))
        else:
            put(self._button("Save", "save:", key="\r"))
            put(self._button("Cancel", "cancel:", key="\x1b"))
            if restart_needed(self.running, self.read()):
                put(self._button("Restart now", "primary:"))
        # left: health summary (click → the section to fix) + save status
        ok = not bad
        summary = AppKit.NSButton.buttonWithTitle_target_action_(tr(summary_text(self._health_items)), self.target, "summary:")
        summary.setBordered_(False)
        img = self._symbol("checkmark.circle.fill" if ok else "exclamationmark.circle.fill", 13.0)
        if img is not None:
            summary.setImage_(img)
            summary.setImagePosition_(AppKit.NSImageLeft)
            summary.setContentTintColor_(self._color("systemGreenColor" if ok else "systemRedColor"))
        summary.setAttributedTitle_(AppKit.NSAttributedString.alloc().initWithString_attributes_(
            " " + tr(summary_text(self._health_items)),
            {AppKit.NSFontAttributeName: ui_font(11.0, "medium", AppKit=AppKit),
             AppKit.NSForegroundColorAttributeName: self._color("labelColor" if ok else "systemRedColor")}))
        summary.setToolTip_(tr("Show the environment check") if ok else tr("Go to the first item that needs attention"))
        summary.sizeToFit()
        # with "Restart now" showing, the button says the rest of "Saved. Some changes apply after a restart."
        restart_shown = self.mode == "running" and bool(restart_needed(self.running, self.read()))
        self.status.setStringValue_(tr("Saved." if restart_shown and self._status_text else self._status_text))
        self.status.sizeToFit()
        need = float(self.status.frame().size.width) + 4.0 if self._status_text else 0.0
        sw = float(summary.frame().size.width) + 6.0
        if need and MARGIN + sw + 12.0 + need > x:  # tight: the summary keeps its icon, its text moves to the tooltip
            summary.setToolTip_(tr(summary_text(self._health_items)))
            summary.setTitle_("")
            summary.setImagePosition_(AppKit.NSImageOnly)
            sw = 22.0
        summary.setFrame_(((MARGIN - 2.0, by + 4.0), (sw, 20.0)))
        view.addSubview_(summary)
        sx = MARGIN + sw + 12.0
        self.status.setFrame_(((sx, by + 6.0), (max(0.0, x - sx), 16.0)))
        self.status.setToolTip_(tr(self._status_text))
        view.addSubview_(self.status)

    # -- pages -----------------------------------------------------------------

    def _render_page(self) -> None:
        c = self.c
        sv = self.scroll
        if self.window is not None and self.window.firstResponder() is not self.window:
            self.window.makeFirstResponder_(None)  # commit the field being edited before its view goes away
        width = float(sv.contentSize().width)
        doc = c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (width, 100.0)))
        self.controls, self._steppers = {}, {}
        self.title_label.setStringValue_(tr(SECTION_BY_ID[self.section].title))
        cw = width - 2 * MARGIN
        y = 4.0
        if self.section == "general":
            y = self._readiness_card(doc, y, cw)
        if self.section == "permissions":
            y = self._health_page(doc, y, cw)
        for title, keys in PAGE_GROUPS.get(self.section, ()):
            keys = tuple(k for k in keys if field_visible(k, self.values))
            if not keys:
                continue
            y = self._group(doc, y, cw, title, keys)
        if self.section == "general":
            note = self._label("Command-line flags override these settings.", size=11.0, color="tertiaryLabelColor")
            note.setFrame_(((MARGIN + 2.0, y - 6.0), (cw, 15.0)))
            doc.addSubview_(note)
            y += 14.0
        doc.setFrameSize_((width, max(y + 8.0, float(sv.contentSize().height))))
        sv.setDocumentView_(doc)
        sv.contentView().scrollToPoint_((0.0, 0.0))
        sv.reflectScrolledClipView_(sv.contentView())

    def _header(self, doc: Any, y: float, cw: float, title: str) -> float:
        doc.addSubview_(self._label(title, ((MARGIN + 2.0, y), (cw, 18.0)), size=11.0, weight="semibold", color="secondaryLabelColor"))
        return y + 22.0

    def _group(self, doc: Any, y: float, cw: float, title: str, keys: Tuple[str, ...]) -> float:
        y = self._header(doc, y, cw, title)
        card = self._fill(((MARGIN, y), (cw, 10.0)))
        ry = 0.0
        for i, k in enumerate(keys):
            if i:
                card.seps.append(ry)
            ry += self._backend_rows(card, ry, cw) if k == "backend" else self._field_row(card, ry, cw, FIELD_BY_KEY[k])
        card.setFrameSize_((cw, ry))
        doc.addSubview_(card)
        y += ry + 8.0
        note = GROUP_NOTES.get(title)
        if note:
            t = self._label(note, size=11.0, color="tertiaryLabelColor", wrap=True)
            h = self._text_h(t, cw - 4.0)
            t.setFrame_(((MARGIN + 2.0, y), (cw - 4.0, h)))
            doc.addSubview_(t)
            y += h + 4.0
        return y + 14.0

    def _row_text(self, card: Any, y: float, text_w: float, label: str, desc: str, *, restart: bool = False,
                  min_h: float = 40.0, x: float = PAD) -> Tuple[float, float]:
        """Label (+ description, + "applies after restart") at the left; returns (row height, text top)."""
        lab = self._label(label, size=13.0)
        lines: List[Tuple[Any, float]] = [(lab, 17.0)]
        if desc:
            d = self._label(desc, size=11.0, color="secondaryLabelColor", wrap=True)
            lines.append((d, self._text_h(d, text_w)))
        if restart:
            lines.append((self._label("Applies after restart", size=11.0, weight="medium", color="systemOrangeColor"), 14.0))
        text_h = sum(h for _t, h in lines) + 2.0 * (len(lines) - 1)
        row_h = max(min_h, text_h + 20.0)
        ty = y + (row_h - text_h) / 2.0
        top = ty
        for t, h in lines:
            t.setFrame_(((x, ty), (text_w, h)))
            card.addSubview_(t)
            ty += h + 2.0
        return row_h, top

    def _field_row(self, card: Any, y: float, cw: float, f: Field) -> float:
        AppKit = self.c["AppKit"]
        idx = FIELDS.index(f)
        val = self.values.get(f.key)
        restart = self.mode == "running" and f.key in restart_needed(self.running, self.read())
        if f.kind in ("path", "dir"):
            return self._path_row(card, y, cw, f, idx, restart)
        ctl: Any
        desc = f.description
        if f.kind == "choice":
            choices = field_choices(f)
            self._choice_vals[f.key] = [v for v, _ in choices]
            labels = [tr(segment_label(f.key, v, lbl)) for v, lbl in choices]
            ctl = AppKit.NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
                labels, AppKit.NSSegmentSwitchTrackingSelectOne, self.target, "segment:")
            try:
                ctl.setSelectedSegment_(self._choice_vals[f.key].index(val))
            except ValueError:
                ctl.setSelectedSegment_(0)
            ctl.setFont_(ui_font(13.0, AppKit=AppKit))
            ctl.sizeToFit()
            desc = CHOICE_NOTES.get((f.key, val), desc)
        elif f.kind == "display":
            choices = field_choices(f, self.displays)
            self._choice_vals[f.key] = [v for v, _ in choices]
            ctl = AppKit.NSPopUpButton.alloc().initWithFrame_pullsDown_(((0.0, 0.0), (200.0, 26.0)), False)
            for _v, label in choices:
                ctl.addItemWithTitle_(tr(label))
            try:
                ctl.selectItemAtIndex_(self._choice_vals[f.key].index(val))
            except ValueError:
                ctl.selectItemAtIndex_(0)
            ctl.setTarget_(self.target)
            ctl.setAction_("popup:")
            ctl.setFont_(ui_font(13.0, AppKit=AppKit))
            ctl.sizeToFit()
            ctl.setFrameSize_((min(210.0, max(150.0, float(ctl.frame().size.width))), 26.0))
        elif f.kind == "bool":
            ctl = AppKit.NSSwitch.alloc().initWithFrame_(((0.0, 0.0), (40.0, 22.0)))
            ctl.setState_(AppKit.NSControlStateValueOn if val else AppKit.NSControlStateValueOff)
            ctl.setTarget_(self.target)
            ctl.setAction_("switch:")
            ctl.setFrameSize_(ctl.fittingSize())
        elif f.kind == "int":
            lo, hi, step = INT_RANGES.get(f.key, (0, 100000, 1))
            box = self.c["Flipped"].alloc().initWithFrame_(((0.0, 0.0), (84.0, 24.0)))
            tf = AppKit.NSTextField.alloc().initWithFrame_(((0.0, 1.0), (60.0, 22.0)))
            tf.setFont_(ui_font(13.0, AppKit=AppKit))
            tf.setStringValue_(str(val if val is not None else ""))
            tf.setAlignment_(AppKit.NSTextAlignmentRight)
            tf.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
            tf.setDelegate_(self.target)
            tf.setTag_(idx)
            st = AppKit.NSStepper.alloc().initWithFrame_(((64.0, 0.0), (19.0, 24.0)))
            st.setMinValue_(float(lo))
            st.setMaxValue_(float(hi))
            st.setIncrement_(float(step))
            st.setValueWraps_(False)
            try:
                st.setIntegerValue_(int(val or 0))
            except (TypeError, ValueError):
                st.setIntegerValue_(lo)
            st.setTag_(idx)
            st.setTarget_(self.target)
            st.setAction_("stepper:")
            box.addSubview_(tf)
            box.addSubview_(st)
            self.controls[f.key], self._steppers[f.key] = tf, st
            return self._place(card, y, cw, f, box, desc, restart)
        else:  # text
            wide = f.key in WRAPPED_TEXT
            w = max(220.0, cw * 0.5) if wide else (220.0 if f.key == "llama_url" else 170.0)
            ctl = AppKit.NSTextField.alloc().initWithFrame_(((0.0, 0.0), (w, 76.0 if wide else 22.0)))
            ctl.setFont_(ui_font(13.0, AppKit=AppKit))
            ctl.setStringValue_("" if val is None else str(val))
            ctl.setPlaceholderString_(PLACEHOLDERS.get(f.key) or tr(f.help))
            ctl.setBezelStyle_(AppKit.NSTextFieldSquareBezel if wide else AppKit.NSTextFieldRoundedBezel)
            if wide:  # a sentence, not a token: wrap it in a taller box
                ctl.setUsesSingleLineMode_(False)
                ctl.cell().setWraps_(True)
                ctl.cell().setScrollable_(False)
                ctl.cell().setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
            else:
                ctl.cell().setLineBreakMode_(AppKit.NSLineBreakByTruncatingHead)
            ctl.setDelegate_(self.target)
        ctl.setTag_(idx)
        self.controls[f.key] = ctl
        return self._place(card, y, cw, f, ctl, desc, restart)

    def _place(self, card: Any, y: float, cw: float, f: Field, ctl: Any, desc: str, restart: bool) -> float:
        cwid, chei = float(ctl.frame().size.width), float(ctl.frame().size.height)
        text_w = cw - 2 * PAD - cwid - 16.0
        row_h, _top = self._row_text(card, y, text_w, f.label, desc, restart=restart, min_h=max(40.0, chei + 16.0))
        ctl.setFrameOrigin_((cw - PAD - cwid, y + (row_h - chei) / 2.0))
        card.addSubview_(ctl)
        return row_h

    def _path_row(self, card: Any, y: float, cw: float, f: Field, idx: int, restart: bool) -> float:
        """Label + buttons on top, then a chip with the existence mark, the file name and its folder."""
        AppKit = self.c["AppKit"]
        val = str(self.values.get(f.key) or "")
        btns = [self._button("Choose…", "choose:", tag=idx, small=True)]
        if f.key == "runs_dir":
            btns.insert(0, self._button("Open folder", "openRuns:", small=True))
        bx = cw - PAD
        for b in reversed(btns):
            bw = float(b.frame().size.width) + 8.0
            bx -= bw
            b.setFrame_(((bx, y + 12.0), (bw, 22.0)))
            card.addSubview_(b)
            bx -= 6.0
        head_h, _top = self._row_text(card, y, bx - PAD - 8.0, f.label, f.description, restart=restart, min_h=44.0)
        cy = y + head_h - 4.0
        chip = self._fill(((PAD, cy), (cw - 2 * PAD, 30.0)), style="chip", radius=6.0)
        state = path_state(f, val)
        icon, color = {"ok": ("checkmark.circle.fill", "systemGreenColor"), "missing": ("xmark.circle.fill", "systemRedColor"),
                       "repo": ("cloud.fill", "systemBlueColor"), "new": ("folder.badge.plus", "secondaryLabelColor")}.get(
                           state, ("exclamationmark.circle.fill", "systemOrangeColor"))
        chip.addSubview_(self._icon(icon, ((8.0, 7.0), (16.0, 16.0)), 13.0, color))
        name, parent = path_parts(val)
        if not val:
            chip.addSubview_(self._label("Not set — choose a file" if f.kind == "path" else "Not set — choose a folder",
                                         ((30.0, 7.0), (cw - 2 * PAD - 40.0, 16.0)), size=13.0, color="tertiaryLabelColor"))
        else:
            n = self._label("", ((30.0, 7.0), (10.0, 16.0)), size=13.0)
            n.setStringValue_(name)
            n.sizeToFit()
            nw = min(float(n.frame().size.width) + 2.0, (cw - 2 * PAD) * 0.6)
            n.setFrame_(((30.0, 6.5), (nw, 17.0)))
            chip.addSubview_(n)
            px = 30.0 + nw + 8.0
            extra = PATH_NOTES.get((f.kind, state), "")
            ptext = parent + ("  ·  " + tr(extra) if extra else "")
            p = self._label("", ((px, 7.5), (max(20.0, cw - 2 * PAD - px - 10.0), 15.0)), size=11.0,
                            color="systemRedColor" if state == "missing" else "secondaryLabelColor")
            p.setStringValue_(ptext)
            p.setLineBreakMode_(AppKit.NSLineBreakByTruncatingHead)
            chip.addSubview_(p)
            chip.setToolTip_(val)
        card.addSubview_(chip)
        return head_h + 30.0 + 8.0

    def _backend_rows(self, card: Any, y: float, cw: float) -> float:
        """Backend radio rows with a tag and a one-line explanation."""
        AppKit = self.c["AppKit"]
        idx = FIELDS.index(FIELD_BY_KEY["backend"])
        cur = self.values.get("backend")
        restart = self.mode == "running" and "backend" in restart_needed(self.running, self.read())
        y0 = y
        for i, (value, title, tag, tag_color, desc) in enumerate(BACKENDS):
            if i:
                card.seps.append(y)
            r = AppKit.NSButton.radioButtonWithTitle_target_action_(tr(title), self.target, "radio:")
            r.setTag_(idx * 10 + i)
            r.setState_(AppKit.NSControlStateValueOn if value == cur else AppKit.NSControlStateValueOff)
            r.setFont_(ui_font(13.0, AppKit=AppKit))
            r.sizeToFit()
            rw = float(r.frame().size.width)
            r.setFrameOrigin_((PAD, y + 11.0))
            card.addSubview_(r)
            if tag:
                t = self._label(tag, size=11.0, weight="medium", color=tag_color)
                t.sizeToFit()
                tw = float(t.frame().size.width) + 12.0
                capsule = self._fill(((PAD + rw + 8.0, y + 12.0), (tw, 17.0)), style="tint", radius=8.5,
                                     tint=self._color(tag_color).colorWithAlphaComponent_(0.16))
                t.setFrame_(((6.0, 1.5), (tw - 12.0, 14.0)))
                capsule.addSubview_(t)
                card.addSubview_(capsule)
            d = self._label(desc, size=11.0, color="secondaryLabelColor", wrap=True)
            dw = cw - 2 * PAD - 22.0
            dh = self._text_h(d, dw)
            d.setFrame_(((PAD + 22.0, y + 32.0), (dw, dh)))
            card.addSubview_(d)
            y += 32.0 + dh + 10.0
        if restart:
            card.seps.append(y)
            t = self._label("Applies after restart", ((PAD, y + 8.0), (cw - 2 * PAD, 14.0)), size=11.0, weight="medium", color="systemOrangeColor")
            card.addSubview_(t)
            y += 30.0
        return y - y0

    def _readiness_card(self, doc: Any, y: float, cw: float) -> float:
        ok, title, detail, target = readiness(self._health_items)
        card = self._fill(((MARGIN, y), (cw, 10.0)))
        btn = None
        bw = 0.0
        if not ok and target:
            btn = self._button("Fix…", "jump:", tag=[s.id for s in SECTIONS].index(target))
            bw = max(80.0, float(btn.frame().size.width) + 12.0)
        text_w = cw - 2 * PAD - 44.0 - (bw + 12.0 if btn is not None else 0.0)
        t = self._label("", size=13.0, weight="semibold")
        t.setStringValue_(title)
        d = self._label("", size=11.0, color="secondaryLabelColor", wrap=True)
        d.setStringValue_(detail)
        dh = self._text_h(d, text_w)
        h = max(64.0, 18.0 + 2.0 + dh + 28.0)
        ty = (h - 20.0 - dh) / 2.0
        t.setFrame_(((PAD + 44.0, ty), (text_w, 18.0)))
        d.setFrame_(((PAD + 44.0, ty + 20.0), (text_w, dh)))
        card.addSubview_(self._icon("checkmark.seal.fill" if ok else "exclamationmark.triangle.fill", ((PAD, (h - 32.0) / 2.0), (32.0, 32.0)),
                                    24.0, "systemGreenColor" if ok else "systemOrangeColor"))
        card.addSubview_(t)
        card.addSubview_(d)
        if btn is not None:
            btn.setFrame_(((cw - PAD - bw, (h - 28.0) / 2.0), (bw, 28.0)))
            card.addSubview_(btn)
        card.setFrameSize_((cw, h))
        doc.addSubview_(card)
        return y + h + 22.0

    def _health_page(self, doc: Any, y: float, cw: float) -> float:
        perms = [(i, it) for i, it in enumerate(self._health_items) if health_section(it) == "permissions"]
        models = [(i, it) for i, it in enumerate(self._health_items) if health_section(it) == "model"]
        rc = self._button("Re-check", "recheck:", small=True)
        rw = float(rc.frame().size.width) + 8.0
        rc.setFrame_(((MARGIN + cw - rw, y - 3.0), (rw, 22.0)))
        doc.addSubview_(rc)
        for title, rows in (("Permissions", perms), ("Model files", models)):
            if not rows:
                continue
            y = self._header(doc, y, cw, title)
            card = self._fill(((MARGIN, y), (cw, 10.0)))
            ry = 0.0
            for n, (i, it) in enumerate(rows):
                if n:
                    card.seps.append(ry)
                ry += self._health_row(card, ry, cw, i, it)
            card.setFrameSize_((cw, ry))
            doc.addSubview_(card)
            y += ry + 22.0
        return y

    def _health_row(self, card: Any, y: float, cw: float, idx: int, it: Any) -> float:
        is_model = health_section(it) == "model"
        ctl: Any = None
        if is_model and it.ok is not True:
            ctl = self._button("Show", "jump:", tag=[s.id for s in SECTIONS].index("model"), small=True)
        elif not is_model and it.url and not it.ok:
            ctl = self._button("Open System Settings", "openPane:", tag=idx, small=True)
        if ctl is not None:
            ctl.setFrameSize_((float(ctl.frame().size.width) + 8.0, 22.0))
        state = ""
        if not is_model and ctl is None:
            state = "Granted" if it.ok else ("Not granted" if it.ok is False else "Unknown")
        elif not is_model and it.ok is None:
            state = "Unknown"
        elif it.ok:
            state = it.detail  # file size
        sl = None
        if state:
            sl = self._label(state, size=11.0, color="secondaryLabelColor", align=2)
            sl.sizeToFit()
        right_w = (float(ctl.frame().size.width) if ctl is not None else 0.0) + (float(sl.frame().size.width) + 10.0 if sl is not None else 0.0)
        text_x = PAD + 24.0
        text_w = cw - text_x - PAD - right_w - 12.0
        detail = "" if (it.ok and is_model) else it.detail
        row_h, top = self._row_text(card, y, text_w, it.label, detail, x=text_x)
        card.addSubview_(self._status_icon(it.ok, ((PAD, top + 1.0), (16.0, 16.0))))
        rx = cw - PAD
        if ctl is not None:
            rx -= float(ctl.frame().size.width)
            ctl.setFrameOrigin_((rx, y + (row_h - 22.0) / 2.0))
            card.addSubview_(ctl)
            rx -= 10.0
        if sl is not None:
            sw = float(sl.frame().size.width)
            sl.setFrame_(((rx - sw, y + (row_h - 16.0) / 2.0), (sw, 16.0)))
            card.addSubview_(sl)
        return row_h

    # -- values ----------------------------------------------------------------

    def read(self) -> Values:
        return normalise(dict(self.values))

    def select(self, section: str) -> None:
        if section not in SECTION_BY_ID:
            return
        if self.window is not None:
            self.window.makeFirstResponder_(None)  # commit a text field being edited
        self.section = section
        if self.window is not None:
            if section == "permissions":
                self.refresh_health()
                return
            self._render_sidebar()
            self._render_page()

    def _set(self, key: str, value: Any, *, health: bool = False) -> None:
        self.values[key] = value
        self._status_text = ""
        if health:
            self.refresh_health()
        else:
            self._render_page()
            self._render_footer()

    def _on_segment(self, sender: Any) -> None:
        f = FIELDS[int(sender.tag())]
        vals = self._choice_vals.get(f.key, [])
        i = int(sender.selectedSegment())
        if 0 <= i < len(vals):
            self._set(f.key, vals[i])

    def _on_popup(self, sender: Any) -> None:
        f = FIELDS[int(sender.tag())] if int(sender.tag()) < len(FIELDS) else None
        if f is None:
            return
        vals = self._choice_vals.get(f.key, [])
        i = int(sender.indexOfSelectedItem())
        self._set(f.key, vals[i] if 0 <= i < len(vals) else f.default)

    def _on_switch(self, sender: Any) -> None:
        AppKit = self.c["AppKit"]
        f = FIELDS[int(sender.tag())]
        self._set(f.key, int(sender.state()) == int(AppKit.NSControlStateValueOn))

    def _on_radio(self, sender: Any) -> None:
        i = int(sender.tag()) % 10
        self._set("backend", BACKENDS[i][0], health=True)

    def _on_stepper(self, sender: Any) -> None:
        f = FIELDS[int(sender.tag())]
        v = int(sender.integerValue())
        tf = self.controls.get(f.key)
        if tf is not None:
            tf.setStringValue_(str(v))
        self.values[f.key] = v
        self._status_text = ""
        self._render_footer()

    def _on_text(self, ctl: Any, *, final: bool) -> None:
        tag = int(ctl.tag())
        if not 0 <= tag < len(FIELDS):
            return
        f = FIELDS[tag]
        raw = str(ctl.stringValue() or "")
        self.values[f.key] = coerce(f, raw) if f.kind == "int" else raw
        st = self._steppers.get(f.key)
        if st is not None and f.kind == "int":
            st.setIntegerValue_(int(self.values[f.key] or 0))
        if final:
            # the URL decides whether GGUF files are needed; anything else just refreshes tags / footer
            if f.key == "llama_url":
                self.refresh_health()
            elif self.mode == "running" and not f.hot:
                self._render_page()
                self._render_footer()
            else:
                self._render_footer()

    def _choose(self, idx: int) -> None:
        AppKit = self.c["AppKit"]
        f = FIELDS[idx]
        panel = AppKit.NSOpenPanel.openPanel()
        panel.setCanChooseFiles_(f.kind == "path")
        panel.setCanChooseDirectories_(f.kind == "dir")
        panel.setCanCreateDirectories_(f.kind == "dir")
        panel.setAllowsMultipleSelection_(False)
        cur = str(self.values.get(f.key) or "")
        if cur:
            p = Path(cur).expanduser()
            d = p if p.is_dir() else p.parent
            if d.is_dir():
                panel.setDirectoryURL_(AppKit.NSURL.fileURLWithPath_(str(d)))
        if panel.runModal() == AppKit.NSModalResponseOK and panel.URLs():
            self._set(f.key, str(panel.URLs()[0].path()), health=True)

    def _open_runs(self) -> None:
        import subprocess

        p = Path(str(self.values.get("runs_dir") or FIELD_BY_KEY["runs_dir"].default)).expanduser()
        try:
            p.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["open", str(p)])
        except Exception:
            pass

    # -- health ----------------------------------------------------------------

    def refresh_health(self) -> None:
        items = self.health_fn(self.read()) if self.health_fn is not None else []
        self._health_items = list(items)
        if self.window is not None:
            self._layout()

    def _open_pane(self, idx: int) -> None:
        from skydive.mac.console_health import open_pane

        if 0 <= idx < len(self._health_items):
            open_pane(self._health_items[idx].url)

    # -- buttons ---------------------------------------------------------------

    def _on_save(self) -> None:
        if self.window is not None:
            self.window.makeFirstResponder_(None)
        new = self.read()
        msg, _keys = save_message(self.saved, new)
        if self.on_save is not None:
            self.on_save(new)
        self.saved = dict(new)
        self._status_text = msg
        if self.window is not None:
            self._render_footer()

    def _on_primary(self) -> None:
        if self.window is not None:
            self.window.makeFirstResponder_(None)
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


__all__ = [
    "BACKENDS", "CHOICE_NOTES", "PAGE_GROUPS", "SECTIONS", "Section", "SettingsWindow", "display_choices", "field_choices",
    "field_visible", "first_problem_section", "issue_text", "path_parts", "path_state", "readiness", "run_setup", "save_message",
    "section_badges", "section_fields", "summary_text", "visible_keys",
]
