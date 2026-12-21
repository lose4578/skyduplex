"""Unified lightweight macOS desktop client package for SkyDuplex.

Strictly ZERO ``torch`` / ZERO ``transformers`` imports at package import time
(``LocalPyTorchBackend`` lazily imports ``skydive.session`` only inside ``connect()``).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from skydive.mac.backends import (
    BACKOFF_SCHEDULE_SEC,
    GUI_SYSTEM_PROMPT,
    SKYDUPLEX_STOP_SEQUENCES,
    VIDEO_SYSTEM_PROMPT,
    BackendGuardResult,
    BackendTurn,
    LocalGGUFBackend,
    LocalPyTorchBackend,
    MacAgentBackend,
    OllamaBackend,
    WebSocketBackend,
    encode_frame_jpeg_b64,
)
from skydive.mac.capture import (
    DEFAULT_TARGET_SIZE,
    MERGED_PATCH_PIXELS,
    QUAD_WIDTH_PIXELS,
    GridPixelGate,
    MacScreenCapturer,
    PixelGateResult,
    resize_to_grid,
    validate_target_size,
)
from skydive.mac.input_control import (
    MACOS_KEYCODES,
    MACOS_MODIFIER_FLAGS,
    MAX_QUARTZ_UNICODE_UTF16_UNITS,
    ActionExecutionResult,
    HumanSafetyMonitor,
    MacInputController,
    chunk_utf16_text,
    is_high_risk_action,
)
from skydive.mac.permissions import (
    DisplayInfo,
    PermissionStatus,
    check_macos_permissions,
    format_doctor_report,
)

if TYPE_CHECKING:
    from skydive.mac.client import (
        MacClientConfig,
        MacDesktopAgent,
        TickTelemetry,
        build_mac_parser,
        main,
    )

_CLIENT_EXPORTS = frozenset(
    {
        "MacClientConfig",
        "MacDesktopAgent",
        "TickTelemetry",
        "build_mac_parser",
        "main",
    }
)


def __getattr__(name: str) -> Any:
    if name in _CLIENT_EXPORTS:
        mod = importlib.import_module("skydive.mac.client")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ActionExecutionResult",
    "BACKOFF_SCHEDULE_SEC",
    "BackendGuardResult",
    "BackendTurn",
    "DEFAULT_TARGET_SIZE",
    "DisplayInfo",
    "GUI_SYSTEM_PROMPT",
    "GridPixelGate",
    "HumanSafetyMonitor",
    "LocalGGUFBackend",
    "LocalPyTorchBackend",
    "MACOS_KEYCODES",
    "MACOS_MODIFIER_FLAGS",
    "MAX_QUARTZ_UNICODE_UTF16_UNITS",
    "MERGED_PATCH_PIXELS",
    "MacAgentBackend",
    "MacClientConfig",
    "MacDesktopAgent",
    "MacInputController",
    "MacScreenCapturer",
    "OllamaBackend",
    "PermissionStatus",
    "PixelGateResult",
    "QUAD_WIDTH_PIXELS",
    "SKYDUPLEX_STOP_SEQUENCES",
    "TickTelemetry",
    "VIDEO_SYSTEM_PROMPT",
    "WebSocketBackend",
    "build_mac_parser",
    "check_macos_permissions",
    "chunk_utf16_text",
    "encode_frame_jpeg_b64",
    "format_doctor_report",
    "is_high_risk_action",
    "main",
    "resize_to_grid",
    "validate_target_size",
]
