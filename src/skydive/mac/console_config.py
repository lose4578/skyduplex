"""Saved console settings (``~/.config/skyduplex/console.json``), edited by the settings window.

The file supplies defaults for ``skyduplex mac --console``; flags given on the command line win
(except right after the settings window's "Launch" / "Restart now", where the saved settings
are what the user just chose). Pure module: no AppKit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ENV_PATH = "SKYDUPLEX_CONSOLE_CONFIG"
ENV_PREFER = "SKYDUPLEX_CONSOLE_PREFER_CONFIG"

# Appended to every new task goal the model sees (setting "Task hint"; "" = off). Without it the
# model rarely thinks of Spotlight for apps that are not on screen (probe: hotkey first on 0/6
# open-app goals without it, 5/6 with it; 0/4 misfires when the app is already visible).
DEFAULT_TASK_HINT = (
    "提示：要打开屏幕上看不到的应用时，按 hotkey(\"cmd+space\") 打开聚焦搜索并输入应用名。"
    "聚焦搜索里单击只选中，确认选中的是目标应用后按 key(\"enter\") 打开。"
    "屏幕上已有的应用直接操作。"
)


@dataclass(frozen=True)
class Field:
    key: str  # key in console.json
    dest: str  # argparse dest it feeds
    kind: str  # choice | path | dir | text | int | bool | display
    default: Any
    label: str  # English label (translated at render time)
    choices: Tuple[Tuple[Any, str], ...] = ()
    hot: bool = False  # applied to a running console without restart
    help: str = ""  # placeholder / tooltip
    section: str = "general"  # settings-window section (see console_settings.SECTIONS)
    description: str = ""  # one-line explanation under the label in the settings window


FIELDS: Tuple[Field, ...] = (
    Field("ui", "ui", "choice", "auto", "Layout",
          (("auto", "Auto"), ("split", "Two windows (split)"), ("overlay", "Single screen (overlay)"))),
    Field("lang", "lang", "choice", "auto", "Language", (("auto", "Auto (system)"), ("zh", "中文"), ("en", "English")), hot=True),
    Field("backend", "backend", "choice", "llamacpp", "Backend",
          (("llamacpp", "llama.cpp in-process (native, matches training; recommended)"), ("gguf", "llama-server — compat mode (input differs from training; not recommended)"), ("local", "PyTorch (local)"), ("ws", "WebSocket server")),
          section="model"),
    Field("gguf", "gguf", "path", "", "GGUF model", section="model", description="Language model weights (.gguf)"),
    Field("mmproj", "mmproj", "path", "", "mmproj", section="model", description="Vision projector (.gguf)"),
    Field("llama_url", "llama_url", "text", "", "llama-server URL", section="model",
          description="Address of a running llama-server; empty = use the GGUF files."),
    Field("model", "model", "dir", "", "PyTorch model dir", section="model", description="Local folder or Hugging Face repo id"),
    Field("start_mode", "start_mode", "choice", "dry", "Start in", (("dry", "Dry-run"), ("execute", "Execute")),
          description="Dry-run shows what the agent would do without clicking or typing."),
    Field("allow_execute", "allow_execute", "bool", True, "Allow Execute", hot=True,
          description="Off keeps the console in Dry-run: nothing is sent to your Mac."),
    Field("task_hint", "task_hint", "text", DEFAULT_TASK_HINT, "Task hint", hot=True, help="empty = off",
          description="Added after every new task you type, so the model knows to open apps with Spotlight "
                      "(cmd+space, type the name, Enter). Applies from the next task. Empty = off."),
    Field("max_ticks", "max_ticks", "int", 0, "Max ticks (0 = no limit)", hot=True, section="safety",
          description="A task stops after this many steps."),
    Field("record", "record", "bool", True, "Record each task", hot=True, section="recording",
          description="Saves screenshots and actions of every task for replay."),
    Field("runs_dir", "runs_dir", "dir", "~/skyduplex-runs/console", "Runs dir", hot=True, section="recording"),
    Field("console_display", "console_display", "display", None, "Console display",
          description="Where the console window goes in the two-window layout."),
    Field("dock_icon", "dock_icon", "bool", False, "Dock icon", help="Show a Dock icon while running", section="shortcuts",
          description="Show a Dock icon while running"),
    Field("confirm_mode", "confirm_mode", "choice", "countdown", "Sensitive actions",
          (("off", "Off"), ("countdown", "Countdown"), ("each", "Confirm every action")), hot=True,
          help="Execute only. Countdown: Enter / send / delete-like actions wait a few seconds (Esc or a click cancels; keyword heuristic).",
          section="safety"),
    Field("confirm_seconds", "confirm_seconds", "int", 3, "Countdown seconds", hot=True, section="safety"),
    Field("hotkey_focus", "hotkey_focus", "text", "alt+space", "Focus input hotkey", hot=True, help="e.g. alt+space, ctrl+alt+k; empty = off",
          section="shortcuts", description="Brings up the input bar from any app. Empty = off."),
    Field("hotkey_pause", "hotkey_pause", "text", "ctrl+alt+p", "Pause / resume hotkey", hot=True, help="empty = off",
          section="shortcuts", description="Pauses or resumes the running task. Empty = off."),
    Field("action_speed", "action_speed", "choice", "normal", "Action pace",
          (("normal", "Normal"), ("slow", "Slow (pause before each action)")), hot=True, section="safety"),
    Field("target_guard", "target_guard", "choice", "pixel", "Target-change check",
          (("off", "Off"), ("pixel", "Only if the target's pixels changed"), ("strict", "Strict (model features)")), hot=True, section="safety"),
    Field("notify", "notify", "bool", True, "Notify when a task ends", hot=True, section="shortcuts"),
    Field("notify_sound", "notify_sound", "bool", True, "Play a sound when a task ends", hot=True, section="shortcuts"),
    # Voice input (skydive.mac.voice). Keys come from the environment only (never saved here):
    # DASHSCOPE_API_KEY + DASHSCOPE_WORKSPACE (+ DASHSCOPE_REGION), GEMINI_API_KEY.
    Field("voice_hotkey", "voice_hotkey", "text", "ctrl+alt+space", "Voice input hotkey", hot=True, help="e.g. ctrl+alt+space; empty = off",
          section="shortcuts", description="Hold to speak, release to send what you said. The agent pauses while you speak."),
    Field("voice_mode", "voice_mode", "choice", "hold", "Voice hotkey behaviour",
          (("hold", "Hold to talk"), ("toggle", "Press to start, press again to send")), hot=True, section="shortcuts"),
    Field("voice_provider", "voice_provider", "choice", "dashscope", "Speech service",
          (("dashscope", "Alibaba Cloud Model Studio (DashScope)"), ("gemini", "Google Gemini Live")), hot=True, section="shortcuts",
          description="Needs DASHSCOPE_API_KEY and DASHSCOPE_WORKSPACE, or GEMINI_API_KEY, in the environment."),
    Field("voice_fallback", "voice_fallback", "choice", "gemini", "Fallback speech service",
          (("gemini", "Google Gemini Live"), ("dashscope", "Alibaba Cloud Model Studio (DashScope)"), ("none", "None")), hot=True,
          section="shortcuts", description="Gets the same recording if the first service fails."),
    Field("voice_hotwords", "voice_hotwords", "text", "SkyDuplex", "Hot words", hot=True, section="shortcuts",
          help="names, apps, terms; comma-separated",
          description="Names and terms the Alibaba Cloud service should spell exactly like this."),
    Field("voice_dashscope_model", "voice_dashscope_model", "text", "qwen-audio-3.1-asr-flash", "DashScope model", hot=True,
          section="shortcuts", help="qwen-audio-3.1-asr-flash, fun-asr-realtime, …"),
    Field("voice_gemini_model", "voice_gemini_model", "text", "gemini-transcribe-live-1", "Gemini model", hot=True, section="shortcuts"),
)

FIELD_BY_KEY: Dict[str, Field] = {f.key: f for f in FIELDS}
# keys with no command-line flag: always taken from the file (or the default)
CONFIG_ONLY = ("action_speed", "target_guard", "start_mode", "allow_execute", "record", "confirm_mode", "confirm_seconds", "hotkey_focus", "hotkey_pause", "notify", "notify_sound", "task_hint",
               "voice_hotkey", "voice_mode", "voice_provider", "voice_fallback", "voice_hotwords", "voice_dashscope_model", "voice_gemini_model")


def config_path() -> Path:
    env = os.environ.get(ENV_PATH)
    if env:
        return Path(env).expanduser()
    return Path("~/.config/skyduplex/console.json").expanduser()


def config_exists(path: Optional[Path] = None) -> bool:
    return (path or config_path()).is_file()


def defaults() -> Dict[str, Any]:
    return {f.key: f.default for f in FIELDS}


def coerce(field: Field, value: Any) -> Any:
    """Normalise one value from the file / the form; falls back to the field default."""
    try:
        if field.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if field.kind == "int":
            return max(0, int(value))
        if field.kind == "display":
            if value in (None, "", "auto"):
                return None
            return max(0, int(value))
        if field.kind == "choice":
            ok = [c[0] for c in field.choices]
            return value if value in ok else field.default
        return "" if value is None else str(value).strip()
    except (TypeError, ValueError):
        return field.default


def normalise(data: Dict[str, Any]) -> Dict[str, Any]:
    out = defaults()
    for k, v in (data or {}).items():
        f = FIELD_BY_KEY.get(k)
        if f is not None:
            out[k] = coerce(f, v)
    return out


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Saved settings merged over the defaults (missing / broken file -> defaults)."""
    try:
        data = json.loads((path or config_path()).read_text())
    except Exception:
        data = {}
    return normalise(data if isinstance(data, dict) else {})


def save_config(cfg: Dict[str, Any], path: Optional[Path] = None) -> Path:
    p = path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(normalise(cfg), ensure_ascii=False, indent=1))
    tmp.replace(p)
    return p


def explicit_dests(parser: argparse.ArgumentParser, argv: Sequence[str]) -> Set[str]:
    """argparse dests whose option appeared on the command line."""
    by_opt: Dict[str, str] = {}
    for act in parser._actions:  # noqa: SLF001 - argparse has no public accessor
        for opt in act.option_strings:
            by_opt[opt] = act.dest
    out: Set[str] = set()
    for tok in argv:
        if not tok.startswith("--"):
            continue
        name = tok.split("=", 1)[0]
        if name in by_opt:
            out.add(by_opt[name])
    return out


MODEL_DESTS = ("backend", "gguf", "mmproj", "llama_url", "model")


def needs_setup(explicit: Iterable[str], has_config: bool) -> bool:
    """Open the settings window first: no saved settings and no model flags on the command line."""
    return not has_config and not any(d in MODEL_DESTS for d in explicit)


def effective(args: argparse.Namespace, cfg: Dict[str, Any], explicit: Set[str]) -> Dict[str, Any]:
    """The values the console will use: command-line flags over the saved settings."""
    out = dict(cfg)
    for f in FIELDS:
        if f.dest in explicit and hasattr(args, f.dest):
            out[f.key] = coerce(f, getattr(args, f.dest))
    return out


def merge_into_args(args: argparse.Namespace, cfg: Dict[str, Any], explicit: Set[str], *, prefer_config: bool = False) -> List[str]:
    """Fill ``args`` from ``cfg`` for every dest not given on the command line (all of them when
    ``prefer_config``). Returns the dests taken from the settings file."""
    taken: List[str] = []
    for f in FIELDS:
        if f.key not in cfg:
            continue
        if f.dest in explicit and not prefer_config and f.key not in CONFIG_ONLY:
            continue
        val = coerce(f, cfg[f.key])
        if f.kind in ("path", "dir", "text") and val == "":
            if f.dest in explicit and not prefer_config:
                continue
            val = None if f.key != "runs_dir" else f.default
        setattr(args, f.dest, val)
        taken.append(f.dest)
    return taken


def restart_needed(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    """Keys that changed and only take effect after a restart."""
    return [f.key for f in FIELDS if not f.hot and normalise(old).get(f.key) != normalise(new).get(f.key)]


def validate(cfg: Dict[str, Any]) -> List[Tuple[str, str]]:
    """``[(key, problem)]`` -- missing model files for the chosen backend (English, translated in the UI)."""
    c = normalise(cfg)
    probs: List[Tuple[str, str]] = []
    if c["backend"] == "llamacpp":
        for k in ("gguf", "mmproj"):
            if not c[k]:
                probs.append((k, "Not set"))
            elif not Path(c[k]).expanduser().is_file():
                probs.append((k, "File not found"))
    elif c["backend"] == "gguf":
        if not c["llama_url"] and not c["gguf"]:
            probs.append(("gguf", "Not set"))
    elif c["backend"] == "local":
        if not c["model"]:
            probs.append(("model", "Not set"))
    return probs


__all__ = [
    "CONFIG_ONLY", "DEFAULT_TASK_HINT", "ENV_PATH", "ENV_PREFER", "FIELDS", "FIELD_BY_KEY", "Field", "coerce", "config_exists", "config_path",
    "defaults", "effective", "explicit_dests", "load_config", "merge_into_args", "needs_setup", "normalise",
    "restart_needed", "save_config", "validate",
]
