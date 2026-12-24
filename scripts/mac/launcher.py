"""Supervisor for the signed app. Never send configuration or credentials to logs."""
from __future__ import annotations

import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import subprocess
import sys
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENDPOINT = "ws://127.0.0.1:8765/ws"
ASR = {"DASHSCOPE_API_KEY", "DASHSCOPE_WORKSPACE", "DASHSCOPE_REGION"}


def settings(directory: Path) -> tuple[str, str, str]:
    """The only configurable command argument is a validated SSH host alias."""
    options = {"endpoint": DEFAULT_ENDPOINT, "ssh_host": "", "fallback_endpoint": ""}
    path = directory / "launcher.conf"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            if not sep or key.strip() not in options:
                raise ValueError("launcher.conf")
            options[key.strip()] = value.strip()
    endpoint, host = options["endpoint"], options["ssh_host"]
    url = urlsplit(endpoint)
    if (url.scheme not in ("ws", "wss") or not url.hostname or url.username is not None
            or url.query or url.fragment or url.port == 0 or any(c.isspace() for c in endpoint)
            or (url.scheme == "ws" and url.hostname not in {"127.0.0.1", "::1", "localhost"})):
        raise ValueError("endpoint")
    if host and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", host):
        raise ValueError("ssh_host")
    if host and (url.scheme != "ws" or url.hostname != "127.0.0.1" or not url.port or url.path != "/ws"):
        raise ValueError("SSH requires a local ws://127.0.0.1:PORT/ws endpoint")
    fallback = options["fallback_endpoint"]
    if fallback:
        alt = urlsplit(fallback)
        if (not host or alt.scheme != "wss" or not alt.hostname
                or alt.username is not None or alt.query or alt.fragment or alt.port == 0
                or any(c.isspace() for c in fallback)):
            raise ValueError("fallback_endpoint")
    return endpoint, host, fallback


def api_key(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 8192):
            raise ValueError("api-key")
        value = handle.read(8193).decode("ascii").removesuffix("\n").removesuffix("\r")
        if not value or any(not 33 <= ord(c) <= 126 for c in value):
            raise ValueError("api-key")
        return value


def environment(directory: Path, endpoint: str) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("SKYDUPLEX_API_KEY", "SKYDUPLEX_CONSOLE_PREFER_CONFIG", "PYTHONHOME", "PYTHONPATH"):
        env.pop(name, None)
    env["SKYDUPLEX_CONSOLE_CONFIG"] = str(directory / "console.json")
    env["SKYDUPLEX_INPUT_HISTORY"] = str(directory / "input-history.json")
    env["SKYDUPLEX_OVERLAY_PREFS"] = str(directory / "console-overlay.json")
    env["PATH"] = f"{ROOT}/.venv/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    voice = directory.parent / "dashscope.env"
    if voice.is_file():
        for line in voice.read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip() in ASR:
                # Parse literal assignments only. Never source a shell script.
                parts = shlex.split(value, comments=True)
                if len(parts) == 1:
                    env[key.strip()] = parts[0]
    if urlsplit(endpoint).scheme == "wss":
        env["SKYDUPLEX_API_KEY"] = api_key(directory / "api-key")
    return env


def listening(port: int) -> bool:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        data = json.loads(response.read(4096))
        return response.status == 200 and isinstance(data, dict) and data.get("status") == "ok" and bool(data.get("engine"))
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def stop(child: subprocess.Popen | None) -> None:
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run(directory: Path) -> int:
    # Only the child PID goes to the native host. CLI output may contain private text.
    parent = os.getppid()
    quitting = False

    def cancel(*_):
        nonlocal quitting
        quitting = True

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (directory / "launcher.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    try:
        endpoint, host, fallback = settings(directory)
    except (OSError, ValueError):
        return 10
    try:
        env = environment(directory, endpoint)
    except (OSError, ValueError):
        return 11
    tunnel = console = None
    quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port = urlsplit(endpoint).port
        if host and port and not listening(port):
            ssh_env = {k: v for k, v in os.environ.items() if k not in ASR | {"SKYDUPLEX_API_KEY"}}
            tunnel = subprocess.Popen([
                "/usr/bin/ssh", "-NT", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                "-o", "ControlPath=none", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=20",
                "-o", "ServerAliveCountMax=3", "-L", f"127.0.0.1:{port}:127.0.0.1:8765", host,
            ], env=ssh_env, **quiet)
            deadline = time.monotonic() + 15
            while tunnel.poll() is None and not listening(port):
                if quitting or os.getppid() != parent:
                    return 0
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.15)
            if tunnel.poll() is not None or time.monotonic() >= deadline:
                if not fallback:
                    return 12
                stop(tunnel)
                tunnel = None
                endpoint = fallback
                try:
                    env = environment(directory, endpoint)
                except (OSError, ValueError):
                    return 11
        if quitting or os.getppid() != parent:
            return 0
        console = subprocess.Popen([
            str(ROOT / ".venv/bin/skyduplex"), "console", "--backend", "ws",
            "--ui", "overlay", "--lang", "zh", "--no-stdin", "--ws-url", endpoint,
        ], cwd=ROOT, env=env, **quiet)
        print(console.pid, flush=True)
        while not quitting and os.getppid() == parent:
            if console.poll() is not None:
                return 0 if console.returncode == 0 else 13
            if tunnel and tunnel.poll() is not None:
                return 12
            time.sleep(0.3)
        return 0
    finally:
        stop(console)
        stop(tunnel)
        lock.close()


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(run(Path.home() / ".config/skyduplex/app"))
