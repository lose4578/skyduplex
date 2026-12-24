"""Credential resolution for both CLI and Console, with no environment reads or sockets."""

import os

import pytest

from skydive.mac import backends
from skydive.mac.client import MacClientConfig, MacDesktopAgent


@pytest.mark.parametrize("url,explicit,env,expected,read_env", [
    ("wss://server.invalid/ws", None, "mock-key", "mock-key", True),
    ("WSS://server.invalid:443/ws", None, "mock-key", "mock-key", True),
    ("wss://server.invalid/ws", None, None, None, True),
    ("wss://server.invalid/ws", None, "", None, True),
    ("wss://server.invalid/ws", "explicit", "mock-key", "explicit", False),
    ("ws://server.invalid/ws", None, "mock-key", None, False),
    ("ws://127.0.0.1:8765/ws", "explicit", "mock-key", "explicit", False),
    ("ws://server.invalid/ws?next=wss://other.invalid", None, "mock-key", None, False),
    ("wss:///ws", None, "mock-key", None, False),
])
def test_ws_key_reaches_only_expected_authorization_header(monkeypatch, url, explicit, env, expected, read_env):
    reads = []

    def getenv(name):
        reads.append(name)
        return env

    monkeypatch.setattr(os, "getenv", getenv)
    monkeypatch.setattr(backends, "_StdlibSyncWebSocketClient", lambda url, **kw: (url, kw["headers"]))
    cfg = MacClientConfig(backend="ws", ws_url=url, api_key=explicit)
    backend = MacDesktopAgent._build_backend(cfg)
    backend.prefer_stdlib_ws = True
    assert backend._open_socket() == (url, {"Authorization": f"Bearer {expected}"} if expected else {})
    assert reads == (["SKYDUPLEX_API_KEY"] if read_env else [])
    assert cfg.api_key == explicit


@pytest.mark.parametrize("bad_key", ["mock-key\r\nX-Test: bad", "mock-key extra", "mock-key\t", "mock-key非ASCII"])
def test_invalid_env_credentials_fail_without_echoing_secret(monkeypatch, bad_key):
    monkeypatch.setattr(os, "getenv", lambda name: bad_key)
    with pytest.raises(ValueError, match="SKYDUPLEX_API_KEY") as err:
        MacDesktopAgent._build_backend(MacClientConfig(ws_url="wss://server.invalid/ws"))
    assert "mock-key" not in str(err.value)
