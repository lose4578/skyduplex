"""macOS TCC permission diagnostics and Retina display logical-point geometry.

Zero ``torch`` / ``transformers`` imports: safe to import in a minimal 30 MB
macOS thin-client virtualenv as well as on Linux/Windows for cross-platform tests.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import importlib.util
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class DisplayInfo:
    """Geometry for a single physical display in macOS Quartz logical points and pixels.

    macOS ``CGEvent`` mouse coordinates operate in **logical points** (the global
    CoreGraphics display coordinate space), NOT physical Retina pixels. Mapping
    normalized ``[0, 1]`` model predictions through :meth:`norm_to_logical_point`
    eliminates Retina 2x physical-pixel overshoot and handles multi-display
    negative/positive origins accurately.
    """

    display_id: int
    origin_x_pt: float
    origin_y_pt: float
    width_pt: float
    height_pt: float
    pixel_width: int
    pixel_height: int
    scale_factor: float
    is_main: bool = True

    def norm_to_logical_point(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Map normalized ``[0, 1]`` model coordinates to macOS Quartz logical points."""
        cx = min(1.0, max(0.0, float(norm_x)))
        cy = min(1.0, max(0.0, float(norm_y)))
        return (
            float(self.origin_x_pt) + cx * float(self.width_pt),
            float(self.origin_y_pt) + cy * float(self.height_pt),
        )

    def logical_point_to_norm(self, x_pt: float, y_pt: float) -> Tuple[float, float]:
        """Map a macOS Quartz logical point back to clamped normalized ``[0, 1]`` coords."""
        nx = (float(x_pt) - float(self.origin_x_pt)) / max(float(self.width_pt), 1e-6)
        ny = (float(y_pt) - float(self.origin_y_pt)) / max(float(self.height_pt), 1e-6)
        return (min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PermissionStatus:
    """Aggregated macOS TCC permission, backend availability, and display report."""

    platform: str
    screen_recording: Optional[bool]
    accessibility: Optional[bool]
    input_monitoring: Optional[bool]
    displays: List[DisplayInfo] = field(default_factory=list)
    capture_backend: str = "unavailable"
    input_backend: str = "unavailable"
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "platform": self.platform,
            "screen_recording": self.screen_recording,
            "accessibility": self.accessibility,
            "input_monitoring": self.input_monitoring,
            "displays": [d.to_dict() for d in self.displays],
            "capture_backend": self.capture_backend,
            "input_backend": self.input_backend,
            "warnings": list(self.warnings),
        }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _detect_capture_backend(plat: str, *, has_quartz: bool) -> str:
    if plat == "darwin":
        if _module_available("ScreenCaptureKit") and has_quartz:
            return "screencapturekit"
        if os.path.isfile("/usr/sbin/screencapture") or shutil.which("screencapture"):
            return "screencapture"
    if _module_available("mss"):
        return "mss"
    return "unavailable"


def _detect_input_backend(plat: str, *, has_quartz: bool) -> str:
    if plat == "darwin" and has_quartz:
        return "quartz"
    if _module_available("pyautogui"):
        return "pyautogui"
    return "unavailable"


def _ctypes_check_accessibility(*, prompt: bool = False) -> Optional[bool]:
    """Fallback Accessibility check via macOS ApplicationServices framework using ctypes."""
    fw_path = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
    cf_path = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    try:
        app_services = ctypes.CDLL(fw_path)
    except OSError:
        return None

    if prompt:
        try:
            cf = ctypes.CDLL(cf_path)
            app_services.AXIsProcessTrustedWithOptions.argtypes = [ctypes.c_void_p]
            app_services.AXIsProcessTrustedWithOptions.restype = ctypes.c_bool

            cf.CFDictionaryCreate.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            cf.CFDictionaryCreate.restype = ctypes.c_void_p
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            key_ptr = ctypes.c_void_p.in_dll(app_services, "kAXTrustedCheckOptionPrompt")
            val_ptr = ctypes.c_void_p.in_dll(cf, "kCFBooleanTrue")
            keys = (ctypes.c_void_p * 1)(key_ptr)
            vals = (ctypes.c_void_p * 1)(val_ptr)
            opts = cf.CFDictionaryCreate(None, keys, vals, 1, None, None)
            try:
                return bool(app_services.AXIsProcessTrustedWithOptions(opts))
            finally:
                if opts:
                    cf.CFRelease(opts)
        except Exception:
            pass

    try:
        app_services.AXIsProcessTrusted.argtypes = []
        app_services.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(app_services.AXIsProcessTrusted())
    except Exception:
        return None


def _ctypes_check_coregraphics_bool(fn_name: str) -> Optional[bool]:
    fw_path = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
    try:
        cg = ctypes.CDLL(fw_path)
        fn = getattr(cg, fn_name)
        fn.argtypes = []
        fn.restype = ctypes.c_bool
        return bool(fn())
    except Exception:
        return None


def _extract_rect(bounds: Any) -> Tuple[float, float, float, float]:
    """Extract ``(x, y, width, height)`` from a PyObjC CGRect, tuple, or mock rect."""
    if hasattr(bounds, "origin") and hasattr(bounds, "size"):
        return (
            float(bounds.origin.x),
            float(bounds.origin.y),
            float(bounds.size.width),
            float(bounds.size.height),
        )
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        (ox, oy), (w, h) = bounds
        return (float(ox), float(oy), float(w), float(h))
    if isinstance(bounds, (tuple, list)) and len(bounds) == 4:
        return (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    raise TypeError(f"Unsupported CGDisplayBounds object: {bounds!r}")


def _enumerate_quartz_displays(quartz: Any) -> List[DisplayInfo]:
    """Enumerate active displays via Quartz with exact logical points and Retina scale factor."""
    displays: List[DisplayInfo] = []
    main_id: Optional[int] = None
    if hasattr(quartz, "CGMainDisplayID"):
        try:
            main_id = int(quartz.CGMainDisplayID())
        except Exception:
            main_id = None

    raw_ids: List[int] = []
    # Asleep displays (e.g. screen locked) drop out of the *active* list; fall back to *online*.
    for fn_name in ("CGGetActiveDisplayList", "CGGetOnlineDisplayList"):
        if raw_ids or not hasattr(quartz, fn_name):
            continue
        try:
            res = getattr(quartz, fn_name)(32, None, None)
            if isinstance(res, tuple):
                # Standard PyObjC return: (err, display_ids, count)
                if len(res) >= 2 and res[1] is not None:
                    raw_ids = [int(d) for d in res[1]]
            elif isinstance(res, (list, set)):
                raw_ids = [int(d) for d in res]
        except Exception:
            raw_ids = []

    if not raw_ids and main_id is not None:
        raw_ids = [main_id]

    for idx, did in enumerate(raw_ids):
        try:
            bounds = quartz.CGDisplayBounds(did)
            ox, oy, w_pt, h_pt = _extract_rect(bounds)
        except Exception:
            continue

        px_w: Optional[int] = None
        px_h: Optional[int] = None
        if hasattr(quartz, "CGDisplayCopyDisplayMode"):
            try:
                mode = quartz.CGDisplayCopyDisplayMode(did)
                if mode is not None:
                    if hasattr(quartz, "CGDisplayModeGetPixelWidth"):
                        px_w = int(quartz.CGDisplayModeGetPixelWidth(mode))
                    if hasattr(quartz, "CGDisplayModeGetPixelHeight"):
                        px_h = int(quartz.CGDisplayModeGetPixelHeight(mode))
            except Exception:
                px_w = None
                px_h = None

        if px_w is None or px_w <= 0:
            if hasattr(quartz, "CGDisplayPixelsWide"):
                try:
                    px_w = int(quartz.CGDisplayPixelsWide(did))
                except Exception:
                    px_w = int(round(w_pt))
            else:
                px_w = int(round(w_pt))

        if px_h is None or px_h <= 0:
            if hasattr(quartz, "CGDisplayPixelsHigh"):
                try:
                    px_h = int(quartz.CGDisplayPixelsHigh(did))
                except Exception:
                    px_h = int(round(h_pt))
            else:
                px_h = int(round(h_pt))

        scale = round(px_w / w_pt, 4) if w_pt > 0 else 1.0
        is_main = (did == main_id) if main_id is not None else (idx == 0)
        displays.append(
            DisplayInfo(
                display_id=did,
                origin_x_pt=ox,
                origin_y_pt=oy,
                width_pt=w_pt,
                height_pt=h_pt,
                pixel_width=px_w,
                pixel_height=px_h,
                scale_factor=scale,
                is_main=is_main,
            )
        )

    displays.sort(key=lambda d: (not d.is_main, d.display_id))
    return displays


def _enumerate_mss_displays() -> List[DisplayInfo]:
    """Best-effort display discovery via ``mss`` on non-macOS systems."""
    try:
        import mss  # type: ignore[import-not-found]
    except ImportError:
        return []
    displays: List[DisplayInfo] = []
    try:
        with mss.mss() as sct:
            # monitors[0] is the virtual bounding box across all screens; 1..N are physical monitors
            for idx, mon in enumerate(sct.monitors[1:], start=1):
                w = float(mon["width"])
                h = float(mon["height"])
                displays.append(
                    DisplayInfo(
                        display_id=idx,
                        origin_x_pt=float(mon["left"]),
                        origin_y_pt=float(mon["top"]),
                        width_pt=w,
                        height_pt=h,
                        pixel_width=int(w),
                        pixel_height=int(h),
                        scale_factor=1.0,
                        is_main=(idx == 1),
                    )
                )
    except Exception:
        return []
    return displays


def check_macos_permissions(
    *,
    prompt: bool = False,
    quartz_module: Optional[Any] = None,
    app_services_module: Optional[Any] = None,
    platform_override: Optional[str] = None,
) -> PermissionStatus:
    """Inspect macOS TCC permissions, Retina display geometry, and available desktop backends.

    On non-macOS platforms (Linux/Windows), returns a graceful non-macOS status
    without crashing so unit tests and cross-platform development work seamlessly.
    """
    plat = platform_override or sys.platform
    warnings: List[str] = []

    if plat != "darwin":
        displays = _enumerate_mss_displays()
        cap_backend = _detect_capture_backend(plat, has_quartz=False)
        inp_backend = _detect_input_backend(plat, has_quartz=False)
        warnings.append(
            f"Running on {plat!r}; macOS TCC permission checks are skipped (only applicable on macOS)."
        )
        return PermissionStatus(
            platform=plat,
            screen_recording=None,
            accessibility=None,
            input_monitoring=None,
            displays=displays,
            capture_backend=cap_backend,
            input_backend=inp_backend,
            warnings=warnings,
        )

    # macOS path: resolve Quartz & ApplicationServices
    quartz = quartz_module
    if quartz is None:
        try:
            import Quartz as _quartz  # type: ignore[import-not-found]

            quartz = _quartz
        except ImportError:
            quartz = None

    app_services = app_services_module
    if app_services is None:
        try:
            import ApplicationServices as _app_services  # type: ignore[import-not-found]

            app_services = _app_services
        except ImportError:
            app_services = None

    # 1. Screen Recording permission
    screen_recording: Optional[bool] = None
    if quartz is not None and hasattr(quartz, "CGPreflightScreenCaptureAccess"):
        try:
            screen_recording = bool(quartz.CGPreflightScreenCaptureAccess())
            if prompt and not screen_recording and hasattr(quartz, "CGRequestScreenCaptureAccess"):
                screen_recording = bool(quartz.CGRequestScreenCaptureAccess())
        except Exception as exc:
            warnings.append(f"Failed to query Screen Recording via Quartz: {exc}")
    else:
        screen_recording = _ctypes_check_coregraphics_bool("CGPreflightScreenCaptureAccess")
        if prompt and screen_recording is False:
            req = _ctypes_check_coregraphics_bool("CGRequestScreenCaptureAccess")
            if req is not None:
                screen_recording = req

    # 2. Accessibility permission
    accessibility: Optional[bool] = None
    if app_services is not None:
        try:
            if prompt and hasattr(app_services, "AXIsProcessTrustedWithOptions"):
                opt_key = getattr(
                    app_services,
                    "kAXTrustedCheckOptionPrompt",
                    "AXTrustedCheckOptionPrompt",
                )
                accessibility = bool(app_services.AXIsProcessTrustedWithOptions({opt_key: True}))
            elif hasattr(app_services, "AXIsProcessTrusted"):
                accessibility = bool(app_services.AXIsProcessTrusted())
        except Exception as exc:
            warnings.append(f"Failed to query Accessibility via ApplicationServices: {exc}")
    if accessibility is None:
        accessibility = _ctypes_check_accessibility(prompt=prompt)

    # 3. Input Monitoring permission (for global Esc+Esc / mouse override listener)
    input_monitoring: Optional[bool] = None
    if quartz is not None and hasattr(quartz, "CGPreflightListenEventAccess"):
        try:
            input_monitoring = bool(quartz.CGPreflightListenEventAccess())
            if prompt and not input_monitoring and hasattr(quartz, "CGRequestListenEventAccess"):
                input_monitoring = bool(quartz.CGRequestListenEventAccess())
        except Exception as exc:
            warnings.append(f"Failed to query Input Monitoring via Quartz: {exc}")
    else:
        input_monitoring = _ctypes_check_coregraphics_bool("CGPreflightListenEventAccess")
        if prompt and input_monitoring is False:
            req = _ctypes_check_coregraphics_bool("CGRequestListenEventAccess")
            if req is not None:
                input_monitoring = req

    # 4. Enumerate displays via Quartz
    displays = _enumerate_quartz_displays(quartz) if quartz is not None else []

    has_quartz = quartz is not None
    cap_backend = _detect_capture_backend(plat, has_quartz=has_quartz)
    inp_backend = _detect_input_backend(plat, has_quartz=has_quartz)

    if not has_quartz:
        warnings.append(
            "PyObjC Quartz is not installed; install 'pyobjc-framework-Quartz' "
            "and 'pyobjc-framework-ScreenCaptureKit' for native macOS capture and input control."
        )
    if screen_recording is False:
        warnings.append(
            "Screen Recording permission is DENIED; screenshots will show only wallpaper/empty windows."
        )
    if accessibility is False:
        warnings.append(
            "Accessibility permission is DENIED; live mouse/keyboard control (--execute) will be blocked by macOS."
        )
    if input_monitoring is False:
        warnings.append(
            "Input Monitoring permission is DENIED; global Esc+Esc kill-switch listener may not receive key events."
        )

    return PermissionStatus(
        platform=plat,
        screen_recording=screen_recording,
        accessibility=accessibility,
        input_monitoring=input_monitoring,
        displays=displays,
        capture_backend=cap_backend,
        input_backend=inp_backend,
        warnings=warnings,
    )


def _fmt_perm(val: Optional[bool], *, is_macos: bool) -> str:
    if val is True:
        return "GRANTED"
    if val is False:
        return "DENIED"
    return "UNKNOWN" if is_macos else "N/A (non-macOS)"


def format_doctor_report(status: PermissionStatus) -> str:
    """Format a clear, actionable diagnostic report for ``skyduplex mac --doctor``."""
    is_macos = status.platform == "darwin"
    lines: List[str] = [
        "SkyDuplex macOS Client Doctor",
        "=============================",
        f"Platform         : {status.platform}",
        f"Capture backend  : {status.capture_backend}",
        f"Input backend    : {status.input_backend}",
        "",
        "Permissions:",
        f"  Screen Recording : {_fmt_perm(status.screen_recording, is_macos=is_macos)}",
        f"  Accessibility    : {_fmt_perm(status.accessibility, is_macos=is_macos)}",
        f"  Input Monitoring : {_fmt_perm(status.input_monitoring, is_macos=is_macos)}",
    ]

    if is_macos:
        lines.extend(
            [
                "",
                "macOS System Settings paths:",
                "  - Screen Recording : System Settings -> Privacy & Security -> Screen & System Audio Recording",
                "  - Accessibility    : System Settings -> Privacy & Security -> Accessibility",
                "  - Input Monitoring : System Settings -> Privacy & Security -> Input Monitoring",
                "",
                "IMPORTANT (macOS TCC Permission Ownership):",
                "  macOS grants TCC permissions to the HOST application (Terminal.app, iTerm2,",
                "  Visual Studio Code, Cursor, Warp, etc.) that launches Python — NOT to the",
                "  virtualenv python binary itself. Enable the toggle for your Terminal/IDE app",
                "  and fully quit + relaunch that app after granting permissions.",
            ]
        )

    lines.append("")
    if status.displays:
        lines.append(f"Displays ({len(status.displays)} detected; coordinates map in logical points):")
        for idx, d in enumerate(status.displays):
            main_tag = " [MAIN]" if d.is_main else ""
            lines.append(
                f"  [{idx}] id={d.display_id}{main_tag} | "
                f"logical={d.width_pt:.0f}x{d.height_pt:.0f} pt @ ({d.origin_x_pt:.0f}, {d.origin_y_pt:.0f}) | "
                f"physical={d.pixel_width}x{d.pixel_height} px | scale={d.scale_factor:g}x"
            )
    else:
        lines.append("Displays: none detected.")

    if status.warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in status.warnings:
            lines.append(f"  - {w}")

    return "\n".join(lines)


__all__ = [
    "DisplayInfo",
    "PermissionStatus",
    "check_macos_permissions",
    "format_doctor_report",
]
