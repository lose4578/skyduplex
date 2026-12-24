"""Permission / environment check for the console (settings window and startup).

macOS records Screen Recording / Accessibility / Input Monitoring grants against the
*responsible* app (the terminal or host app that launched Python -- e.g. Terminal, iTerm,
Herdr Core), not against ``python``. :func:`responsible_app` names it so the hint says what to
grant. Everything here returns data; nothing raises.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PANES = {
    "screen_recording": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "input_monitoring": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
}
LABELS = {
    "screen_recording": "Screen Recording",
    "accessibility": "Accessibility",
    "input_monitoring": "Input Monitoring",
}


@dataclass
class HealthItem:
    key: str
    label: str  # English, translated at render time
    ok: Optional[bool]  # None = unknown
    detail: str = ""  # English hint (translated) or a path
    url: str = ""  # "open System Settings" target


def responsible_app(pid: Optional[int] = None) -> str:
    """Name of the app macOS attributes this process's permissions to (``Herdr Core``, ``Terminal`` …)."""
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        f = libc.responsibility_get_pid_responsible_for_pid
        f.restype, f.argtypes = ctypes.c_int, [ctypes.c_int]
        rpid = int(f(int(pid or os.getpid())))
        buf = ctypes.create_string_buffer(4096)
        lp = ctypes.CDLL("/usr/lib/libproc.dylib")
        if lp.proc_pidpath(rpid, buf, 4096) <= 0:
            return ""
        path = buf.value.decode("utf-8", "replace")
        return app_name_from_path(path)
    except Exception:
        return ""


def app_name_from_path(path: str) -> str:
    """``/Applications/iTerm.app/Contents/MacOS/iTerm2`` -> ``iTerm``; a bare binary -> its name."""
    parts = Path(path).parts
    apps = [p for p in parts if p.endswith(".app")]
    if apps:
        return apps[0][: -len(".app")]
    return Path(path).name


def model_items(cfg: Dict[str, Any]) -> List[HealthItem]:
    """Model files for the chosen backend: present and readable."""
    out: List[HealthItem] = []
    backend = cfg.get("backend") or "llamacpp"
    keys = {"llamacpp": ("gguf", "mmproj"), "gguf": ("gguf", "mmproj") if not cfg.get("llama_url") else (), "local": ()}.get(backend, ())
    names = {"gguf": "GGUF model", "mmproj": "mmproj"}
    for k in keys:
        val = str(cfg.get(k) or "")
        if not val:
            out.append(HealthItem(k, names[k], False, "Not set"))
            continue
        p = Path(val).expanduser()
        if not p.is_file():
            out.append(HealthItem(k, names[k], False, "File not found"))
        elif not os.access(p, os.R_OK):
            out.append(HealthItem(k, names[k], False, "Not readable"))
        else:
            out.append(HealthItem(k, names[k], True, f"{p.stat().st_size / 1e9:.1f} GB"))
    if backend == "local":
        val = str(cfg.get("model") or "")
        ok = bool(val) and (Path(val).expanduser().is_dir() or "/" in val)  # a local dir or an HF repo id
        out.append(HealthItem("model", "PyTorch model dir", ok if val else False, val and ("" if ok else "Not found") or "Not set"))
    return out


def permission_items(checker: Optional[Callable[..., Any]] = None, app: Optional[str] = None) -> List[HealthItem]:
    try:
        if checker is None:
            from skydive.mac.permissions import check_macos_permissions as checker  # type: ignore[no-redef]
        st = checker(prompt=False)
    except Exception:
        st = None
    host = responsible_app() if app is None else app
    out: List[HealthItem] = []
    for k in ("screen_recording", "accessibility", "input_monitoring"):
        val = getattr(st, k, None) if st is not None else None
        hint = "" if val else (f"Grant it to “{host}” (the app that launched SkyDuplex), then restart it" if host else "Grant it in System Settings, then restart the app that launched SkyDuplex")
        if host == "SkyDuplex" and k == "accessibility" and val is False:
            hint = "Enable SkyDuplex. If already enabled, remove it with −, add the installed SkyDuplex.app again, then quit and reopen it."
        out.append(HealthItem(k, LABELS[k], val, hint, PANES[k]))
    return out


def health_report(cfg: Dict[str, Any], checker: Optional[Callable[..., Any]] = None, app: Optional[str] = None) -> List[HealthItem]:
    return permission_items(checker, app) + model_items(cfg)


def problems(items: List[HealthItem]) -> List[HealthItem]:
    return [i for i in items if i.ok is False]


def open_pane(url: str) -> None:
    import subprocess

    try:
        subprocess.Popen(["open", url])
    except Exception:
        pass


__all__ = ["HealthItem", "LABELS", "PANES", "app_name_from_path", "health_report", "model_items", "open_pane", "permission_items", "problems", "responsible_app"]
