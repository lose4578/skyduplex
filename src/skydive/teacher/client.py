"""Async + sync OpenAI-compatible Muze teacher client.

Features:
- Reads `.env.local` (MUZE_BASE_URL, MUZE_API_KEYS, MUZE_MODEL, MUZE_REASONING_EFFORT) without ever logging keys.
- 2-key (N-key) round-robin load balancer with per-key AIMD adaptive concurrency & cooldown.
- Exponential backoff with jitter on 429 / 5xx / network timeouts (respecting Retry-After).
- Deterministic SQLite WAL response cache keyed by SHA256(canonical prompt + image bytes SHA256).
- Live token & estimated cost tracking via CostTracker.
- Uses `httpx` when installed (default in `skydive-sft`) with stdlib `urllib` fallback for zero-dep smoke tests.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cost_tracker import CostTracker

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover - fallback for bare stdlib envs
    httpx = None  # type: ignore

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_env_file() -> Path:
    env_override = os.environ.get("SKYDIVE_ENV_FILE", "").strip()
    if env_override:
        return Path(env_override)
    repo_env = _REPO_ROOT / ".env.local"
    if repo_env.is_file():
        return repo_env
    cwd_env = Path.cwd() / ".env.local"
    return cwd_env if cwd_env.is_file() else repo_env


def _default_cache_path() -> Path:
    cache_override = os.environ.get("SKYDIVE_TEACHER_CACHE_PATH", "").strip()
    if cache_override:
        return Path(cache_override)
    oss_data = Path(os.environ.get("SKY_OSS_DATA", "./data"))
    return oss_data / "raw" / "muze_cache" / "entries"


DEFAULT_ENV_FILE = _default_env_file()
DEFAULT_CACHE_PATH = _default_cache_path()
RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class MuzeAPIError(RuntimeError):
    """Sanitized API error (never contains raw API keys)."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def load_env_file(path: str | Path = DEFAULT_ENV_FILE) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from `.env.local` without mutating global env or printing secrets."""
    p = Path(path)
    if not p.exists():
        return {}
    result: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        if key:
            result[key] = val
    return result


def encode_image_bytes(image_bytes: bytes, mime_type: str = "image/png", detail: str = "auto") -> dict[str, Any]:
    """Encode raw image bytes as an OpenAI-compatible vision content block."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{b64}", "detail": detail},
    }


def encode_image_path(path: str | Path, detail: str = "auto") -> dict[str, Any]:
    """Read an image file and encode as an OpenAI-compatible vision content block."""
    p = Path(path)
    ext = p.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")
    return encode_image_bytes(p.read_bytes(), mime_type=mime, detail=detail)


def _canonicalize_content_for_hash(obj: Any) -> Any:
    """Replace large base64 data URLs with their SHA256 digest before hashing cache keys."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "url" and isinstance(v, str) and v.startswith("data:") and ";base64," in v:
                header, b64_data = v.split(";base64,", 1)
                raw = base64.b64decode(b64_data)
                digest = hashlib.sha256(raw).hexdigest()
                out[k] = f"{header};sha256:{digest}"
            else:
                out[k] = _canonicalize_content_for_hash(v)
        return out
    if isinstance(obj, list):
        return [_canonicalize_content_for_hash(x) for x in obj]
    return obj


def compute_cache_key(
    *,
    model: str,
    reasoning_effort: str | None,
    reasoning_param_mode: str = "reasoning_effort",
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None,
    cache_namespace: str,
) -> str:
    norm_effort = None if reasoning_param_mode == "none" else reasoning_effort
    canonical = {
        "ns": cache_namespace,
        "model": model,
        "reasoning_effort": norm_effort,
        "reasoning_param_mode": reasoning_param_mode,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": response_format,
        "messages": _canonicalize_content_for_hash(messages),
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract first JSON object from model text (handles fenced ```json blocks)."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(s[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from teacher response: {text[:240]!r}")


def _parse_usage(raw: dict[str, Any]) -> tuple[int, int, int, int]:
    usage = raw.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_prompt = int(prompt_details.get("cached_tokens") or 0)
    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)
    return prompt_tokens, cached_prompt, completion_tokens, reasoning_tokens


def _extract_text(raw: dict[str, Any]) -> str:
    choices = raw.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


class ResponseCache:
    """Deterministic disk cache keyed by prompt+image SHA256.

    Two backends:
    - **Directory mode (DEFAULT, 100% safe on `fuse.ossfs2` & multi-node NFS)**:
      Immutable content-addressed JSON files `<path>/<key[:2]>/<key>.json` written
      via atomic temp file + `os.replace`.
    - **SQLite mode (only when path ends with `.sqlite`/`.db` on local POSIX disk)**:
      Uses `PRAGMA journal_mode=DELETE` (no WAL shared-memory mmap dependency).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._is_sqlite = self.path.suffix.lower() in (".sqlite", ".sqlite3", ".db")
        if self._is_sqlite:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn: sqlite3.Connection | None = sqlite3.connect(
                str(self.path), timeout=30.0, check_same_thread=False
            )
            self._conn.execute("PRAGMA journal_mode=DELETE;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()
        else:
            self.path.mkdir(parents=True, exist_ok=True)
            self._conn = None

    def _entry_path(self, cache_key: str) -> Path:
        return self.path / cache_key[:2] / f"{cache_key}.json"

    def get(self, cache_key: str) -> dict[str, Any] | None:
        if self._is_sqlite:
            assert self._conn is not None
            with self._lock:
                row = self._conn.execute(
                    "SELECT response_json FROM responses WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
            return json.loads(row[0]) if row is not None else None
        ep = self._entry_path(cache_key)
        if not ep.exists():
            return None
        try:
            wrapper = json.loads(ep.read_text(encoding="utf-8"))
            if isinstance(wrapper, dict) and "response" in wrapper:
                return wrapper["response"]
            return wrapper if isinstance(wrapper, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def put(
        self,
        cache_key: str,
        *,
        model: str,
        namespace: str,
        response: dict[str, Any],
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        if self._is_sqlite:
            assert self._conn is not None
            payload = json.dumps(response, ensure_ascii=False)
            with self._lock:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO responses
                    (cache_key, model, namespace, response_json, prompt_tokens, completion_tokens, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cache_key, model, namespace, payload, int(prompt_tokens), int(completion_tokens), time.time()),
                )
                self._conn.commit()
            return

        ep = self._entry_path(cache_key)
        ep.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "cache_key": cache_key,
            "model": model,
            "namespace": namespace,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "created_at": time.time(),
            "response": response,
        }
        tmp_path = ep.with_name(f".{cache_key}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, ep)

    def delete(self, cache_key: str) -> None:
        if self._is_sqlite:
            assert self._conn is not None
            with self._lock:
                self._conn.execute("DELETE FROM responses WHERE cache_key = ?", (cache_key,))
                self._conn.commit()
            return
        ep = self._entry_path(cache_key)
        try:
            ep.unlink(missing_ok=True)
        except OSError:
            pass

    def count(self) -> int:
        if self._is_sqlite:
            assert self._conn is not None
            with self._lock:
                row = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()
                return int(row[0]) if row else 0
        return sum(1 for _ in self.path.glob("*/*.json"))

    def close(self) -> None:
        if self._conn is not None:
            with self._lock:
                self._conn.close()
                self._conn = None


@dataclass
class _KeyState:
    """Per-key adaptive concurrency and cooldown state (does NOT expose key value in repr)."""

    index: int
    api_key: str
    concurrency_limit: int
    in_flight: int = 0
    consecutive_ok: int = 0
    cooldown_until: float = 0.0

    def __repr__(self) -> str:
        return (
            f"_KeyState(index={self.index}, limit={self.concurrency_limit}, "
            f"in_flight={self.in_flight}, cooldown_in={max(0.0, self.cooldown_until - time.monotonic()):.2f}s)"
        )


class _KeyPool:
    """Round-robin N-key load balancer with per-key AIMD adaptive concurrency."""

    def __init__(
        self,
        api_keys: list[str],
        initial_concurrency: int = 4,
        min_concurrency: int = 1,
        max_concurrency: int = 16,
    ) -> None:
        if not api_keys:
            raise ValueError("At least one Muze API key is required.")
        self._states = [
            _KeyState(index=i, api_key=k, concurrency_limit=max(min_concurrency, initial_concurrency))
            for i, k in enumerate(api_keys)
        ]
        self._min = max(1, min_concurrency)
        self._max = max(self._min, max_concurrency)
        self._cursor = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._states)

    def try_acquire(self) -> tuple[int, str, float]:
        """Return (key_index, api_key, 0.0) if a slot is available, else (-1, '', wait_s)."""
        now = time.monotonic()
        with self._lock:
            n = len(self._states)
            for offset in range(n):
                idx = (self._cursor + offset) % n
                st = self._states[idx]
                if st.cooldown_until <= now and st.in_flight < st.concurrency_limit:
                    st.in_flight += 1
                    self._cursor = (idx + 1) % n
                    return idx, st.api_key, 0.0
            # Compute earliest wakeup time.
            waits = []
            for st in self._states:
                if st.cooldown_until > now:
                    waits.append(st.cooldown_until - now)
                else:
                    waits.append(0.05)
            return -1, "", min(waits) if waits else 0.05

    def release(
        self,
        key_index: int,
        *,
        ok: bool,
        rate_limited: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        with self._lock:
            st = self._states[key_index]
            st.in_flight = max(0, st.in_flight - 1)
            if ok:
                st.consecutive_ok += 1
                if st.consecutive_ok >= 8 and st.concurrency_limit < self._max:
                    st.concurrency_limit += 1
                    st.consecutive_ok = 0
            else:
                st.consecutive_ok = 0
                if rate_limited:
                    st.concurrency_limit = max(self._min, st.concurrency_limit // 2)
                    cooldown = retry_after_s if (retry_after_s is not None and retry_after_s > 0) else 2.0
                    st.cooldown_until = max(st.cooldown_until, time.monotonic() + min(cooldown, 60.0))
                else:
                    st.concurrency_limit = max(self._min, st.concurrency_limit - 1)

    def snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            return [
                {
                    "key_index": st.index,
                    "concurrency_limit": st.concurrency_limit,
                    "in_flight": st.in_flight,
                    "cooldown_remaining_s": round(max(0.0, st.cooldown_until - now), 3),
                }
                for st in self._states
            ]


@dataclass(frozen=True)
class TeacherResponse:
    text: str
    raw_response: dict[str, Any]
    model: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cache_hit: bool
    key_index: int
    latency_ms: float
    cache_key: str


class MuzeTeacherClient:
    """Async + sync OpenAI-compatible teacher client."""

    def __init__(
        self,
        *,
        env_file: str | Path | None = DEFAULT_ENV_FILE,
        base_url: str | None = None,
        api_keys: list[str] | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        endpoint_path: str = "/v1/chat/completions",
        reasoning_param_mode: str = "reasoning_effort",  # "reasoning_effort" | "model_suffix" | "none"
        cache_path: str | Path | None = DEFAULT_CACHE_PATH,
        cost_tracker: CostTracker | None = None,
        max_retries: int = 6,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 32.0,
        timeout_s: float = 120.0,
        initial_concurrency_per_key: int = 4,
        min_concurrency_per_key: int = 1,
        max_concurrency_per_key: int = 16,
        trust_env_proxy: bool = False,
        transport: Any = None,  # Optional httpx transport for deterministic tests
        disable_cache: bool = False,
    ) -> None:
        env_map: dict[str, str] = {}
        if env_file is not None:
            env_map = load_env_file(env_file)

        def _get(name: str, default: str = "") -> str:
            return os.environ.get(name) or env_map.get(name) or default

        resolved_base = (
            base_url
            or _get("MUZE_BASE_URL")
            or _get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        if resolved_base.endswith("/v1") and endpoint_path.startswith("/v1/"):
            endpoint_path = endpoint_path[3:]
        self.base_url = resolved_base
        self.endpoint_path = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
        self.url = f"{self.base_url}{self.endpoint_path}"

        if api_keys is None:
            raw_keys = _get("MUZE_API_KEYS", "") or _get("MUZE_API_KEY", "") or _get("OPENAI_API_KEY", "")
            api_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        self._raw_keys: tuple[str, ...] = tuple(api_keys)
        self._key_pool = _KeyPool(
            api_keys=list(api_keys),
            initial_concurrency=initial_concurrency_per_key,
            min_concurrency=min_concurrency_per_key,
            max_concurrency=max_concurrency_per_key,
        )

        self.model = model or _get("MUZE_MODEL") or _get("OPENAI_MODEL") or "gpt-4o"
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else (_get("MUZE_REASONING_EFFORT", "medium") or None)
        self.reasoning_param_mode = reasoning_param_mode
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self.timeout_s = timeout_s
        self.trust_env_proxy = trust_env_proxy
        self._transport = transport

        self.cost_tracker = cost_tracker if cost_tracker is not None else CostTracker()
        self.cache: ResponseCache | None = None
        if not disable_cache and cache_path is not None:
            self.cache = ResponseCache(cache_path)

        self._sync_client: Any = None
        self._async_client: Any = None

    def __repr__(self) -> str:
        return (
            f"MuzeTeacherClient(url={self.url!r}, model={self.model!r}, "
            f"reasoning_effort={self.reasoning_effort!r}, num_keys={len(self._key_pool)}, "
            f"cache={'on' if self.cache else 'off'})"
        )

    def _get_sync_httpx(self) -> Any:
        if httpx is None:
            return None
        if self._sync_client is None:
            self._sync_client = httpx.Client(
                timeout=self.timeout_s,
                trust_env=self.trust_env_proxy,
                transport=self._transport,
            )
        return self._sync_client

    def _get_async_httpx(self) -> Any:
        if httpx is None:
            return None
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=self.timeout_s,
                trust_env=self.trust_env_proxy,
                transport=self._transport,
            )
        return self._async_client

    def close(self) -> None:
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None
        if self.cache is not None:
            self.cache.close()

    async def aclose(self) -> None:
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None
        if self.cache is not None:
            self.cache.close()

    def __enter__(self) -> "MuzeTeacherClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    async def __aenter__(self) -> "MuzeTeacherClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    def _redact_secrets(self, text: str) -> str:
        redacted = text
        for k in self._raw_keys:
            if k:
                redacted = redacted.replace(k, "[REDACTED]")
        return redacted

    @staticmethod
    def _validate_completion_payload(data: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "Non-dict JSON response"
        if data.get("error"):
            return False, f"Gateway error field in HTTP 200 body: {str(data.get('error'))[:200]}"
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) == 0:
            return False, "Missing or empty 'choices' in HTTP 200 response"
        return True, ""

    def _compute_key(
        self,
        *,
        model: str,
        reasoning_effort: str | None,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
        cache_namespace: str,
    ) -> str:
        return compute_cache_key(
            model=model,
            reasoning_effort=reasoning_effort,
            reasoning_param_mode=self.reasoning_param_mode,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            cache_namespace=cache_namespace,
        )

    def _build_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str,
        reasoning_effort: str | None,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> dict[str, Any]:
        req_model = model
        if self.reasoning_param_mode == "model_suffix" and reasoning_effort:
            req_model = f"{model} {reasoning_effort}"
        payload: dict[str, Any] = {
            "model": req_model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if self.reasoning_param_mode == "reasoning_effort" and reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if response_format is not None:
            payload["response_format"] = response_format
        return payload

    def _make_response(
        self,
        raw: dict[str, Any],
        *,
        model: str,
        cache_key: str,
        cache_hit: bool,
        key_index: int,
        latency_ms: float,
        namespace: str,
        retries: int,
    ) -> TeacherResponse:
        pt, cpt, ct, rt = _parse_usage(raw)
        self.cost_tracker.record(
            model=model,
            namespace=namespace,
            key_index=key_index,
            cache_hit=cache_hit,
            prompt_tokens=pt,
            cached_prompt_tokens=cpt,
            completion_tokens=ct,
            reasoning_tokens=rt,
            latency_ms=latency_ms,
            retries=retries,
        )
        return TeacherResponse(
            text=_extract_text(raw),
            raw_response=raw,
            model=str(raw.get("model") or model),
            prompt_tokens=pt,
            cached_prompt_tokens=cpt,
            completion_tokens=ct,
            reasoning_tokens=rt,
            total_tokens=pt + ct,
            cache_hit=cache_hit,
            key_index=key_index,
            latency_ms=latency_ms,
            cache_key=cache_key,
        )

    def _backoff_delay(self, attempt: int, retry_after_s: float | None = None) -> float:
        if retry_after_s is not None and retry_after_s > 0:
            return min(retry_after_s, self.max_backoff_s)
        exp = min(self.max_backoff_s, self.base_backoff_s * (2.0 ** attempt))
        return exp * (0.75 + 0.5 * random.random())

    @staticmethod
    def _parse_retry_after(header_val: str | None) -> float | None:
        if not header_val:
            return None
        try:
            return max(0.0, float(header_val.strip()))
        except ValueError:
            return None

    def _post_sync_raw(self, payload: dict[str, Any], api_key: str) -> tuple[int, dict[str, Any] | None, str, float | None]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_sync_httpx()
        if client is not None:
            resp = client.post(self.url, json=payload, headers=headers)
            retry_after = self._parse_retry_after(resp.headers.get("retry-after"))
            if 200 <= resp.status_code < 300:
                return resp.status_code, resp.json(), "", retry_after
            return resp.status_code, None, resp.text[:400], retry_after

        # Stdlib fallback (honors trust_env_proxy=False via empty ProxyHandler).
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener() if self.trust_env_proxy else urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.timeout_s) as r:
                raw_bytes = r.read()
                return r.status, json.loads(raw_bytes.decode("utf-8")), "", None
        except urllib.error.HTTPError as exc:
            retry_after = self._parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            return exc.code, None, err_body, retry_after

    async def _post_async_raw(self, payload: dict[str, Any], api_key: str) -> tuple[int, dict[str, Any] | None, str, float | None]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_async_httpx()
        if client is not None:
            resp = await client.post(self.url, json=payload, headers=headers)
            retry_after = self._parse_retry_after(resp.headers.get("retry-after"))
            if 200 <= resp.status_code < 300:
                return resp.status_code, resp.json(), "", retry_after
            return resp.status_code, None, resp.text[:400], retry_after
        return await asyncio.to_thread(self._post_sync_raw, payload, api_key)

    def chat_sync(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
        cache_namespace: str = "default",
        bypass_cache: bool = False,
    ) -> TeacherResponse:
        req_model = model or self.model
        req_effort = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        cache_key = self._compute_key(
            model=req_model,
            reasoning_effort=req_effort,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            cache_namespace=cache_namespace,
        )
        if not bypass_cache and self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                ok_cached, _ = self._validate_completion_payload(cached)
                if ok_cached:
                    return self._make_response(
                        cached,
                        model=req_model,
                        cache_key=cache_key,
                        cache_hit=True,
                        key_index=-1,
                        latency_ms=0.0,
                        namespace=cache_namespace,
                        retries=0,
                    )
                self.cache.delete(cache_key)

        payload = self._build_payload(
            messages=messages,
            model=req_model,
            reasoning_effort=req_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            while True:
                key_idx, api_key, wait_s = self._key_pool.try_acquire()
                if key_idx >= 0:
                    break
                time.sleep(min(wait_s, 1.0))

            t0 = time.monotonic()
            try:
                status, data, err_text, retry_after = self._post_sync_raw(payload, api_key)
                latency_ms = (time.monotonic() - t0) * 1000.0
                if status == 200 or (data is not None and 200 <= status < 300):
                    ok_body, body_err = self._validate_completion_payload(data or {})
                    if not ok_body:
                        self._key_pool.release(key_idx, ok=False)
                        last_err = MuzeAPIError(
                            self._redact_secrets(f"Muze invalid HTTP {status} body (key_{key_idx}, attempt={attempt + 1}): {body_err}"),
                            status_code=status,
                            retryable=True,
                        )
                        if attempt >= self.max_retries:
                            self.cost_tracker.record_error(retries=attempt)
                            raise last_err
                        time.sleep(self._backoff_delay(attempt))
                        continue
                    self._key_pool.release(key_idx, ok=True)
                    assert data is not None
                    if not bypass_cache and self.cache is not None:
                        pt, _, ct, _ = _parse_usage(data)
                        self.cache.put(
                            cache_key,
                            model=req_model,
                            namespace=cache_namespace,
                            response=data,
                            prompt_tokens=pt,
                            completion_tokens=ct,
                        )
                    return self._make_response(
                        data,
                        model=req_model,
                        cache_key=cache_key,
                        cache_hit=False,
                        key_index=key_idx,
                        latency_ms=latency_ms,
                        namespace=cache_namespace,
                        retries=attempt,
                    )

                retryable = status in RETRYABLE_STATUS_CODES
                self._key_pool.release(
                    key_idx,
                    ok=False,
                    rate_limited=(status == 429),
                    retry_after_s=retry_after,
                )
                last_err = MuzeAPIError(
                    self._redact_secrets(f"Muze HTTP {status} (key_{key_idx}, attempt={attempt + 1}): {err_text}"),
                    status_code=status,
                    retryable=retryable,
                )
                if not retryable or attempt >= self.max_retries:
                    self.cost_tracker.record_error(retries=attempt)
                    raise last_err
                time.sleep(self._backoff_delay(attempt, retry_after))
            except MuzeAPIError:
                raise
            except Exception as exc:
                self._key_pool.release(key_idx, ok=False)
                last_err = MuzeAPIError(
                    self._redact_secrets(f"Muze transport error (key_{key_idx}, attempt={attempt + 1}): {type(exc).__name__}: {exc}"),
                    status_code=None,
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    self.cost_tracker.record_error(retries=attempt)
                    raise last_err from exc
                time.sleep(self._backoff_delay(attempt))

        self.cost_tracker.record_error(retries=self.max_retries)
        raise last_err or MuzeAPIError("Exhausted retries without response.")

    async def chat_async(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
        cache_namespace: str = "default",
        bypass_cache: bool = False,
    ) -> TeacherResponse:
        req_model = model or self.model
        req_effort = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        cache_key = self._compute_key(
            model=req_model,
            reasoning_effort=req_effort,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            cache_namespace=cache_namespace,
        )
        if not bypass_cache and self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                ok_cached, _ = self._validate_completion_payload(cached)
                if ok_cached:
                    return self._make_response(
                        cached,
                        model=req_model,
                        cache_key=cache_key,
                        cache_hit=True,
                        key_index=-1,
                        latency_ms=0.0,
                        namespace=cache_namespace,
                        retries=0,
                    )
                self.cache.delete(cache_key)

        payload = self._build_payload(
            messages=messages,
            model=req_model,
            reasoning_effort=req_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            while True:
                key_idx, api_key, wait_s = self._key_pool.try_acquire()
                if key_idx >= 0:
                    break
                await asyncio.sleep(min(wait_s, 1.0))

            t0 = time.monotonic()
            try:
                status, data, err_text, retry_after = await self._post_async_raw(payload, api_key)
                latency_ms = (time.monotonic() - t0) * 1000.0
                if status == 200 or (data is not None and 200 <= status < 300):
                    ok_body, body_err = self._validate_completion_payload(data or {})
                    if not ok_body:
                        self._key_pool.release(key_idx, ok=False)
                        last_err = MuzeAPIError(
                            self._redact_secrets(f"Muze invalid HTTP {status} body (key_{key_idx}, attempt={attempt + 1}): {body_err}"),
                            status_code=status,
                            retryable=True,
                        )
                        if attempt >= self.max_retries:
                            self.cost_tracker.record_error(retries=attempt)
                            raise last_err
                        await asyncio.sleep(self._backoff_delay(attempt))
                        continue
                    self._key_pool.release(key_idx, ok=True)
                    assert data is not None
                    if not bypass_cache and self.cache is not None:
                        pt, _, ct, _ = _parse_usage(data)
                        self.cache.put(
                            cache_key,
                            model=req_model,
                            namespace=cache_namespace,
                            response=data,
                            prompt_tokens=pt,
                            completion_tokens=ct,
                        )
                    return self._make_response(
                        data,
                        model=req_model,
                        cache_key=cache_key,
                        cache_hit=False,
                        key_index=key_idx,
                        latency_ms=latency_ms,
                        namespace=cache_namespace,
                        retries=attempt,
                    )

                retryable = status in RETRYABLE_STATUS_CODES
                self._key_pool.release(
                    key_idx,
                    ok=False,
                    rate_limited=(status == 429),
                    retry_after_s=retry_after,
                )
                last_err = MuzeAPIError(
                    self._redact_secrets(f"Muze HTTP {status} (key_{key_idx}, attempt={attempt + 1}): {err_text}"),
                    status_code=status,
                    retryable=retryable,
                )
                if not retryable or attempt >= self.max_retries:
                    self.cost_tracker.record_error(retries=attempt)
                    raise last_err
                await asyncio.sleep(self._backoff_delay(attempt, retry_after))
            except MuzeAPIError:
                raise
            except Exception as exc:
                self._key_pool.release(key_idx, ok=False)
                last_err = MuzeAPIError(
                    self._redact_secrets(f"Muze transport error (key_{key_idx}, attempt={attempt + 1}): {type(exc).__name__}: {exc}"),
                    status_code=None,
                    retryable=True,
                )
                if attempt >= self.max_retries:
                    self.cost_tracker.record_error(retries=attempt)
                    raise last_err from exc
                await asyncio.sleep(self._backoff_delay(attempt))

        self.cost_tracker.record_error(retries=self.max_retries)
        raise last_err or MuzeAPIError("Exhausted retries without response.")

    def _make_vision_messages(
        self,
        prompt: str,
        images: list[bytes | str | Path],
        system_prompt: str | None = None,
        detail: str = "auto",
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            if isinstance(img, bytes):
                content.append(encode_image_bytes(img, detail=detail))
            else:
                content.append(encode_image_path(img, detail=detail))
        msgs: list[dict[str, Any]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": content})
        return msgs

    def chat_vision_sync(
        self,
        prompt: str,
        images: list[bytes | str | Path],
        *,
        system_prompt: str | None = None,
        detail: str = "auto",
        **kwargs: Any,
    ) -> TeacherResponse:
        msgs = self._make_vision_messages(prompt, images, system_prompt=system_prompt, detail=detail)
        return self.chat_sync(msgs, **kwargs)

    async def chat_vision_async(
        self,
        prompt: str,
        images: list[bytes | str | Path],
        *,
        system_prompt: str | None = None,
        detail: str = "auto",
        **kwargs: Any,
    ) -> TeacherResponse:
        msgs = self._make_vision_messages(prompt, images, system_prompt=system_prompt, detail=detail)
        return await self.chat_async(msgs, **kwargs)

    def chat_json_sync(self, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[dict[str, Any], TeacherResponse]:
        resp = self.chat_sync(messages, **kwargs)
        try:
            parsed = _extract_json_object(resp.text)
        except Exception:
            if self.cache is not None:
                self.cache.delete(resp.cache_key)
            raise
        return parsed, resp

    async def chat_json_async(self, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[dict[str, Any], TeacherResponse]:
        resp = await self.chat_async(messages, **kwargs)
        try:
            parsed = _extract_json_object(resp.text)
        except Exception:
            if self.cache is not None:
                self.cache.delete(resp.cache_key)
            raise
        return parsed, resp

    async def batch_async(
        self,
        requests: list[dict[str, Any]],
        max_concurrency: int | None = None,
    ) -> list[TeacherResponse]:
        """Run a batch of chat_async kwargs dicts with bounded concurrency."""
        limit = max_concurrency or (len(self._key_pool) * 4)
        sem = asyncio.Semaphore(max(1, limit))

        async def _run_one(req: dict[str, Any]) -> TeacherResponse:
            async with sem:
                return await self.chat_async(**req)

        return await asyncio.gather(*(_run_one(r) for r in requests))

    def key_pool_status(self) -> list[dict[str, Any]]:
        return self._key_pool.snapshot()

    def cost_summary(self) -> dict[str, Any]:
        return self.cost_tracker.summary().to_dict()
