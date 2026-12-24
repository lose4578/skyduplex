"""Offline app bundle and supervisor checks. No live GUI or network."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Unix process supervisor")
SOURCE = Path(__file__).resolve().parents[1] / "scripts/mac"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SOURCE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def launcher():
    return load("launcher")


def test_init_preserves_both_profiles(tmp_path, launcher):
    installer = load("install_app")
    previous = tmp_path / "console.json"
    previous.write_text("cli profile")
    directory = tmp_path / "app"
    installer.initialize(directory)
    profile = directory / "console.json"
    data = json.loads(profile.read_text())
    assert data["start_mode"] == "dry" and data["allow_execute"]
    assert data["voice_provider"] == "dashscope"
    assert data["backend"] == "ws"
    assert launcher.settings(directory) == (launcher.DEFAULT_ENDPOINT, "", "")
    profile.write_text("edited")
    (directory / "launcher.conf").write_text("ssh_host=\n")
    installer.initialize(directory)
    assert profile.read_text() == "edited" and previous.read_text() == "cli profile"
    assert launcher.settings(directory)[1] == ""


@pytest.mark.parametrize("entry", ["endpoint=ws://example.org/ws", "endpoint=https://example.org",
                                    "endpoint=wss://name:secret@example.org/ws", "endpoint=wss://example.org/ws?secret",
                                    "ssh_host=demo\nendpoint=wss://example.org/ws", "ssh_host=-T", "ssh_host=host other", "api_key=secret",
                                    "ssh_host=demo\nfallback_endpoint=ws://example.org/ws",
                                    "ssh_host=demo\nfallback_endpoint=wss://example.org/ws?secret",
                                    "ssh_host=\nfallback_endpoint=wss://example.org/ws"])
def test_settings_reject_unsafe_arguments(launcher, tmp_path, entry):
    (tmp_path / "launcher.conf").write_text(entry)
    with pytest.raises(ValueError):
        launcher.settings(tmp_path)


def test_environment_defaults_and_literal_voice_settings(tmp_path, launcher, monkeypatch):
    for name in ("SKYDUPLEX_API_KEY", "SKYDUPLEX_CONSOLE_PREFER_CONFIG", "PYTHONHOME", "PYTHONPATH"):
        monkeypatch.setenv(name, "do-not-inherit")
    (tmp_path / "dashscope.env").write_text(
        "export DASHSCOPE_API_KEY='voice-key'\nDASHSCOPE_WORKSPACE=ws-test\n"
        "DASHSCOPE_REGION=cn-beijing\nSKYDUPLEX_API_KEY=not-for-local\n"
        "SOME_UNKNOWN_VALUE=$(false)\n"
    )
    directory = tmp_path / "app"
    env = launcher.environment(directory, launcher.DEFAULT_ENDPOINT)
    assert not any(env.get(k) == "do-not-inherit" for k in ("PYTHONHOME", "PYTHONPATH"))
    assert "SKYDUPLEX_API_KEY" not in env and "SKYDUPLEX_CONSOLE_PREFER_CONFIG" not in env
    assert env["SKYDUPLEX_CONSOLE_CONFIG"] == str(directory / "console.json")
    assert env["DASHSCOPE_API_KEY"] == "voice-key" and env["DASHSCOPE_WORKSPACE"] == "ws-test"
    assert env["DASHSCOPE_REGION"] == "cn-beijing" and "SOME_UNKNOWN_VALUE" not in env


def test_api_key_requires_single_line_owned_regular_0600(launcher, tmp_path):
    key = tmp_path / "api-key"
    key.write_text("example-token\n")
    key.chmod(0o600)
    assert launcher.api_key(key) == "example-token"
    link = tmp_path / "alias"
    link.symlink_to(key)
    with pytest.raises(OSError):
        launcher.api_key(link)
    key.chmod(0o644)
    with pytest.raises(ValueError):
        launcher.api_key(key)
    key.chmod(0o600)
    for value in ("", "one\ntwo", "two words", "header\rinject"):
        key.write_text(value)
        with pytest.raises(ValueError):
            launcher.api_key(key)


@pytest.mark.parametrize("status,body,ready", [
    (200, b'{"status":"ok","engine":"transformers"}', True),
    (503, b'{"status":"ok","engine":"transformers"}', False),
    (200, b'{"status":"ok"}', False),
    (200, b"unrelated response", False),
])
def test_tunnel_health_needs_a_model_service(launcher, monkeypatch, status, body, ready):
    from unittest.mock import MagicMock
    client = MagicMock()
    response = client.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = body
    monkeypatch.setattr(launcher.http.client, "HTTPConnection", client)
    assert launcher.listening(19001) is ready
    client.return_value.request.assert_called_once_with("GET", "/health")
    client.return_value.close.assert_called_once()


@pytest.mark.parametrize("mode", ["existing", "new", "wss", "failed", "fallback"])
def test_supervisor_lifecycle(launcher, tmp_path, monkeypatch, mode):
    calls = []
    directory = tmp_path / "app"
    directory.mkdir()
    monkeypatch.setenv("SKYDUPLEX_API_KEY", "ambient-key")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "ambient-voice")
    public = mode in ("wss", "fallback")
    local = "ws://127.0.0.1:19001/ws"
    config = f"endpoint={local}\nssh_host=test-host\n"
    if mode == "wss":
        config = "endpoint=wss://test.invalid/ws"
    elif mode == "fallback":
        config += "fallback_endpoint=wss://test.invalid/ws"
    (directory / "launcher.conf").write_text(config)
    if public:
        key = directory / "api-key"
        key.write_text("test-key")
        key.chmod(0o600)

    class Child:
        pid = 1234

        def __init__(self, command, **kwargs):
            self.command, self.env = command, kwargs["env"]
            self.returncode = None if command[0] == "/usr/bin/ssh" and mode == "new" else 0
            self.stopped = False
            calls.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            assert self.stopped

    def available(port):
        assert port == 19001
        assert mode != "wss"
        return mode == "existing" or (mode == "new" and calls)

    monkeypatch.setattr(launcher.signal, "signal", lambda *_: None)
    monkeypatch.setattr(launcher.subprocess, "Popen", Child)
    monkeypatch.setattr(launcher, "listening", available)
    result = launcher.run(directory)
    if mode == "failed":
        assert result == 12 and len(calls) == 1
        return
    assert result == 0
    if mode in ("new", "fallback"):
        ssh, console = calls
        assert ssh.stopped == (mode == "new")
        assert "127.0.0.1:19001:127.0.0.1:8765" in ssh.command
        assert "DASHSCOPE_API_KEY" not in ssh.env and "SKYDUPLEX_API_KEY" not in ssh.env
    else:
        (console,) = calls
    assert console.command[1:8] == ["console", "--backend", "ws", "--ui", "overlay", "--lang", "zh"]
    assert "--no-stdin" in console.command
    assert "--execute" not in console.command and "test-key" not in " ".join(console.command)
    assert console.command[-1] == ("wss://test.invalid/ws" if public else local)
    assert console.env.get("SKYDUPLEX_API_KEY") == ("test-key" if public else None)


@pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS bundle")
def test_build_only_is_signed_and_repeatable(tmp_path, monkeypatch):
    installer = load("install_app")
    monkeypatch.delenv("SKYDUPLEX_CODESIGN_IDENTITY", raising=False)
    app = installer.build(tmp_path)
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == "org.skyduplex.console"
    assert info["NSMicrophoneUsageDescription"] and info["LSMultipleInstancesProhibited"]
    assert (app / "Contents/Resources/SkyDuplex.icns").read_bytes()[:4] == b"icns"
    binary = app / "Contents/MacOS/SkyDuplex"
    assert os.access(binary, os.X_OK)
    stamp = binary.stat().st_ino
    assert installer.build(tmp_path) == app and binary.stat().st_ino == stamp
    monkeypatch.setattr(installer, "ROOT", tmp_path / "moved")
    with pytest.raises(SystemExit, match="--rebuild"):
        installer.build(tmp_path)
    assert binary.stat().st_ino == stamp
    installer.build(tmp_path, rebuild=True)
    assert plistlib.loads((app / "Contents/Info.plist").read_bytes())["SkyDuplexRoot"] == str(installer.ROOT)
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", app], check=True)
