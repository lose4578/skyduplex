"""SkyDuplex WebSocket streaming inference server & shared wire protocol (zero eager `torch`)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Tuple

from skydive.server.protocol import (
    ActionResultMessage,
    ControlMessage,
    ErrorMessage,
    FrameMessage,
    FreshFrameMessage,
    GuardDecisionMessage,
    PROTOCOL_VERSION,
    PingMessage,
    PongMessage,
    ProtocolError,
    SessionReadyMessage,
    SessionStartMessage,
    StatusMessage,
    TokenMessage,
    TurnMessage,
    UserInputMessage,
    decode_frame_b64,
    decode_message,
    encode_frame_jpeg_b64,
    encode_message,
)

if TYPE_CHECKING:
    from skydive.server.sglang_engine import (
        SGLangConfig,
        SGLangGuardDecision,
        SGLangSessionEngine,
        SGLangStepResult,
        build_sglang_launch_command,
    )
    from skydive.server.ws_server import (
        ServerConfig,
        SkyDuplexWSServer,
        StdlibWSConnection,
        StdlibWSServer,
        WSConnectionClosed,
        WSHandshakeError,
        main,
        run_server,
        stdlib_ws_connect,
    )

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "SGLangConfig": ("skydive.server.sglang_engine", "SGLangConfig"),
    "SGLangGuardDecision": ("skydive.server.sglang_engine", "SGLangGuardDecision"),
    "SGLangSessionEngine": ("skydive.server.sglang_engine", "SGLangSessionEngine"),
    "SGLangStepResult": ("skydive.server.sglang_engine", "SGLangStepResult"),
    "build_sglang_launch_command": ("skydive.server.sglang_engine", "build_sglang_launch_command"),
    "ServerConfig": ("skydive.server.ws_server", "ServerConfig"),
    "SkyDuplexWSServer": ("skydive.server.ws_server", "SkyDuplexWSServer"),
    "StdlibWSConnection": ("skydive.server.ws_server", "StdlibWSConnection"),
    "StdlibWSServer": ("skydive.server.ws_server", "StdlibWSServer"),
    "WSConnectionClosed": ("skydive.server.ws_server", "WSConnectionClosed"),
    "WSHandshakeError": ("skydive.server.ws_server", "WSHandshakeError"),
    "main": ("skydive.server.ws_server", "main"),
    "run_server": ("skydive.server.ws_server", "run_server"),
    "stdlib_ws_connect": ("skydive.server.ws_server", "stdlib_ws_connect"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__))


__all__ = [
    # protocol
    "ActionResultMessage",
    "ControlMessage",
    "ErrorMessage",
    "FrameMessage",
    "FreshFrameMessage",
    "GuardDecisionMessage",
    "PROTOCOL_VERSION",
    "PingMessage",
    "PongMessage",
    "ProtocolError",
    "SessionReadyMessage",
    "SessionStartMessage",
    "StatusMessage",
    "TokenMessage",
    "TurnMessage",
    "UserInputMessage",
    "decode_frame_b64",
    "decode_message",
    "encode_frame_jpeg_b64",
    "encode_message",
    # sglang (lazy)
    "SGLangConfig",
    "SGLangGuardDecision",
    "SGLangSessionEngine",
    "SGLangStepResult",
    "build_sglang_launch_command",
    # ws server (lazy)
    "ServerConfig",
    "SkyDuplexWSServer",
    "StdlibWSConnection",
    "StdlibWSServer",
    "WSConnectionClosed",
    "WSHandshakeError",
    "main",
    "run_server",
    "stdlib_ws_connect",
]
