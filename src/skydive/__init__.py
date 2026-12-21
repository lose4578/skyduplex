"""Skydive real-time full-duplex multimodal streaming package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Tuple

from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    FORBIDDEN_TOKENS,
    IMAGE_TOKEN_ID,
    NOTE_END,
    NOTE_START,
    PROTOCOL_TOKENS,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    WAIT_TOKEN,
    ProtocolTokens,
    bind_protocol_tokens,
)

if TYPE_CHECKING:
    from skydive.model_loader import (
        LoadedSkyDuplex,
        SkyDuplexMetadata,
        detect_kernel_backends,
        load_skyduplex_model,
    )
    from skydive.perception.gate import DualKeyGateConfig
    from skydive.runner import CompactionConfig, RunnerConfig, StatefulSessionRunner
    from skydive.session import SkyDuplex, StepResult, StreamSession, VideoEvent

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "SkyDuplex": ("skydive.session", "SkyDuplex"),
    "StreamSession": ("skydive.session", "StreamSession"),
    "StepResult": ("skydive.session", "StepResult"),
    "VideoEvent": ("skydive.session", "VideoEvent"),
    "SkyDuplexMetadata": ("skydive.model_loader", "SkyDuplexMetadata"),
    "LoadedSkyDuplex": ("skydive.model_loader", "LoadedSkyDuplex"),
    "load_skyduplex_model": ("skydive.model_loader", "load_skyduplex_model"),
    "detect_kernel_backends": ("skydive.model_loader", "detect_kernel_backends"),
    "StatefulSessionRunner": ("skydive.runner", "StatefulSessionRunner"),
    "RunnerConfig": ("skydive.runner", "RunnerConfig"),
    "DualKeyGateConfig": ("skydive.perception.gate", "DualKeyGateConfig"),
    "CompactionConfig": ("skydive.runner", "CompactionConfig"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    val = getattr(module, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__))


__all__ = [
    # Protocol token exports (lightweight, zero eager torch import)
    "ACT_END",
    "ACT_START",
    "FORBIDDEN_TOKENS",
    "IMAGE_TOKEN_ID",
    "NOTE_END",
    "NOTE_START",
    "PROTOCOL_TOKENS",
    "SAY_END",
    "SAY_START",
    "SLEEP_TOKEN",
    "VIDEO_TOKEN_ID",
    "VISION_END_ID",
    "VISION_START_ID",
    "WAIT_TOKEN",
    "ProtocolTokens",
    "bind_protocol_tokens",
    # Lazy SDK / loader / runner exports (PEP 562)
    "SkyDuplex",
    "StreamSession",
    "StepResult",
    "VideoEvent",
    "SkyDuplexMetadata",
    "LoadedSkyDuplex",
    "load_skyduplex_model",
    "detect_kernel_backends",
    "StatefulSessionRunner",
    "RunnerConfig",
    "DualKeyGateConfig",
    "CompactionConfig",
]
