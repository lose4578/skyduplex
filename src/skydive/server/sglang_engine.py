"""Pure-Python / NumPy / Pillow SGLang stateful streaming gateway for SkyDuplex.

Design invariants:
- ZERO `torch` or `transformers` imports so the SGLang gateway runs in a lightweight
  CPU/network process alongside a remote or local `sglang.launch_server` GPU backend.
- Maintains verbatim `goal_stack`, structured `[Action Receipt Ledger]`, `session_id`
  (rotated cleanly on 16K compaction to release stale SGLang radix leaves), `grid_hw`
  (`(22, 40)` GUI / `(11, 20)` video), `coord_config`, `reasoning_effort`, and
  `DualSilenceController` (`250ms -> 30s` exponential backoff).
- Lightweight `128x32` grid RGB normalized-difference gating:
  - Clean frame (no tiles above threshold) -> emits pure `<t.t seconds>` wait-heartbeat
    text only (ZERO new images sent, maximizing SGLang `MambaRadixCache` prefix reuse).
  - Changed frame -> pure-scale `128x32` bicubic resize (ZERO letterbox/crop, e.g.
    `1280x704` or `640x352`), appends changed keyframe to session history, and calls
    SGLang `/generate` (or OpenAI `/v1/chat/completions` when `api_mode="openai"`).
- Note on Stage A vs Stage B (Blueprint §7.3):
  Vanilla SGLang `/generate` sends full `128x32`-aligned changed keyframes via
  `MambaRadixCache` prefix reuse (not custom `1x4` sparse M-RoPE quads). Set
  `SGLangConfig(sparse_mrope_extension=True)` to attach `grid_hw` / `dirty_quads`
  metadata hooks for custom Stage B SGLang sparse 3D M-RoPE kernel forks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np
from PIL import Image

from skydive.perception.resize import (
    MERGED_PATCH_PIXELS,
    QUAD_WIDTH_PIXELS,
    smart_resize_128x32,
)
from skydive.protocol.effort import (
    ReasoningEffort,
    infer_model_family,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.feedback import ActionFeedbackState, sanitize_action_error
from skydive.protocol.ir import ActionStep, CoordConfig, parse_action_text
from skydive.protocol.rendering import (
    DEFAULT_GUI_SYSTEM_PROMPT,
    DEFAULT_PROACTIVE_SYSTEM_PROMPT,
    render_compaction_prefix_text,
    render_system_prefix,
)
from skydive.protocol.ticks import AckStatus, format_ack_text, format_timestamp
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    IMAGE_PAD_TOKEN,
    NOTE_END,
    NOTE_START,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
    WAIT_TOKEN,
)
from skydive.runner.compaction import CompactionConfig, SyncCompactor
from skydive.runner.guard import (
    BACKOFF_SCHEDULE_SEC,
    ActionLedgerEntry,
    DualSilenceController,
    SilenceTransition,
    ledger_excerpt,
    say_expects_user_reply,
)
from skydive.server.protocol import encode_frame_jpeg_b64

try:
    import httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback tested explicitly
    httpx = None

# Canonical system prompts shared with training & StatefulSessionRunner.
GUI_SYSTEM_PROMPT: str = DEFAULT_GUI_SYSTEM_PROMPT
VIDEO_SYSTEM_PROMPT: str = DEFAULT_PROACTIVE_SYSTEM_PROMPT

# Exact SkyDuplex micro-turn stop strings for SGLang / OpenAI sampling_params.
SKYDIV_STOP_STRINGS: Tuple[str, ...] = (
    ACT_END,
    SAY_END,
    WAIT_TOKEN,
    SLEEP_TOKEN,
    NOTE_END,
    "<|im_end|>",
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SAY_RE = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)
_ACT_RE = re.compile(r"<\|act\|>(.*?)<\|/act\|>", re.DOTALL)
_NOTE_RE = re.compile(r"<note>(.*?)</note>", re.DOTALL)
_PROTOCOL_TAG_RE = re.compile(
    "|".join(
        re.escape(tok)
        for tok in (
            THINK_START_TOKEN,
            THINK_END_TOKEN,
            SAY_START,
            SAY_END,
            ACT_START,
            ACT_END,
            NOTE_START,
            NOTE_END,
            WAIT_TOKEN,
            SLEEP_TOKEN,
            "<|im_end|>",
        )
    )
)


def build_sglang_launch_command(
    model_path: str,
    *,
    host: str = "0.0.0.0",
    port: int = 30000,
    tp: int = 1,
    mamba_radix_cache_strategy: str = "extra_buffer",
    page_size: int = 64,
    context_length: int = 16384,
    trust_remote_code: bool = False,
) -> List[str]:
    """Return the recommended `python -m sglang.launch_server ...` command for Qwen3.5 / Qwen4.

    Configures SGLang's hybrid Gated DeltaNet + `MambaRadixCache` serving with
    `--mamba-radix-cache-strategy extra_buffer`, `--page-size 64` (aligned to FLA chunk size),
    FP32 recurrent state (`--mamba-ssm-dtype float32`), and `16K` session context length.
    """
    if not str(model_path).strip():
        raise ValueError("model_path must be a non-empty model ID or local path")
    if int(port) <= 0 or int(port) > 65535:
        raise ValueError(f"port must be in 1..65535, got {port}")
    if int(tp) < 1:
        raise ValueError(f"tp must be >= 1, got {tp}")
    if int(page_size) < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}")
    if int(context_length) < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")
    if not str(mamba_radix_cache_strategy).strip():
        raise ValueError("mamba_radix_cache_strategy must be non-empty")

    cmd: List[str] = [
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model_path),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--tp",
        str(int(tp)),
        "--context-length",
        str(int(context_length)),
        "--page-size",
        str(int(page_size)),
        "--mamba-radix-cache-strategy",
        str(mamba_radix_cache_strategy),
        "--mamba-ssm-dtype",
        "float32",
    ]
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    return cmd


def _to_pil_rgb(frame: Union[Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    arr = np.asarray(frame)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image array [H, W, C], got shape {arr.shape}")
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.shape[2] != 3:
        raise ValueError(f"Expected 3 RGB channels, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _target_grid_cells(step: ActionStep, grid_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Return target bbox cells if present, else `3x3` grid neighborhood around `(x, y)`."""
    h_dim, w_dim = grid_hw
    cells: set[Tuple[int, int]] = set()
    if step.bbox is not None:
        x1, y1, x2, y2 = step.bbox
        r_lo = max(0, int(y1 * h_dim))
        r_hi = min(h_dim - 1, int(y2 * h_dim))
        c_lo = max(0, int(x1 * w_dim))
        c_hi = min(w_dim - 1, int(x2 * w_dim))
        for r in range(r_lo, r_hi + 1):
            for c in range(c_lo, c_hi + 1):
                cells.add((r, c))
    elif step.has_point:
        assert step.x is not None and step.y is not None
        cr = min(h_dim - 1, max(0, int(step.y * h_dim)))
        cc = min(w_dim - 1, max(0, int(step.x * w_dim)))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h_dim and 0 <= nc < w_dim:
                    cells.add((nr, nc))
    return sorted(cells)


@dataclass
class SGLangGuardDecision:
    """Outcome of the `+16.7ms` pixel-patch fresh-frame pre-dispatch guard."""

    ack_id: int
    status: AckStatus
    dispatched: bool
    max_target_cos_dist: float
    target_cells: List[Tuple[int, int]]
    ack_text: str


@dataclass
class SGLangStepResult:
    """Structured micro-turn result returned by `SGLangSessionEngine.step()`."""

    timestamp_s: float
    mode: str
    stop_reason: str
    think: str
    text: str
    raw_text: str
    action: Optional[ActionStep]
    action_text: Optional[str]
    compacted: bool
    vis_tokens_fed: int
    vis_tokens_dense: int
    kv_len: int
    decode_ms: float
    compaction_ms: float
    next_wait_sec: float
    sent_image: bool
    session_id: str
    dirty_quad_count: int = 0


@dataclass
class SGLangConfig:
    """Configuration for `SGLangSessionEngine`."""

    base_url: str = "http://127.0.0.1:30000"
    api_mode: Literal["generate", "openai"] = "generate"
    model_name: Optional[str] = None
    api_key: Optional[str] = None
    mode: Literal["gui", "video"] = "gui"
    system_prompt: Optional[str] = None
    model_family: str = "qwen3_5"
    grid_hw: Optional[Tuple[int, int]] = None
    coord_config: CoordConfig = field(default_factory=CoordConfig)
    reasoning_effort: Optional[ReasoningEffort] = None
    temperature: float = 0.0
    max_new_tokens: int = 128
    timeout_s: float = 60.0
    jpeg_quality: int = 85
    tile_diff_threshold: float = 0.035
    min_dirty_tiles: int = 1
    tau_target_changed: float = 0.06
    compaction_mode: Literal[
        "c1_legacy_stale3",
        "c2_watermark_rich_dialogue",
        "c3_watermark_model_note",
    ] = "c2_watermark_rich_dialogue"
    context_window: int = 16384
    soft_watermark_ratio: float = 0.75
    hard_watermark_ratio: float = 0.95
    max_stale_keyframes: int = 3
    max_note_tokens: int = 150
    max_ledger_entries: int = 32
    max_dialogue_entries: int = 32
    sparse_mrope_extension: bool = False
    prefer_httpx: bool = True
    allow_autonomous_sleep: bool = True
    sleep_token_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.mode not in ("gui", "video"):
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'gui' or 'video'")
        if self.api_mode not in ("generate", "openai"):
            raise ValueError(f"Unsupported api_mode {self.api_mode!r}; expected 'generate' or 'openai'")
        self.base_url = self.base_url.rstrip("/")
        if self.reasoning_effort is not None:
            self.reasoning_effort = validate_effort_for_model_family(
                self.reasoning_effort, self.model_family
            )
        if self.grid_hw is None:
            self.grid_hw = (22, 40) if self.mode == "gui" else (11, 20)
        else:
            gh, gw = int(self.grid_hw[0]), int(self.grid_hw[1])
            if gh <= 0 or gw <= 0 or gw % 4 != 0:
                raise ValueError(f"grid_hw=({gh}, {gw}) must be positive with W % 4 == 0")
            self.grid_hw = (gh, gw)
        if self.system_prompt is None:
            self.system_prompt = GUI_SYSTEM_PROMPT if self.mode == "gui" else VIDEO_SYSTEM_PROMPT

    @property
    def soft_watermark_tokens(self) -> int:
        return int(self.context_window * self.soft_watermark_ratio)

    @property
    def preserves_dialogue_history(self) -> bool:
        return self.compaction_mode in ("c2_watermark_rich_dialogue", "c3_watermark_model_note")

    @property
    def target_pixel_size(self) -> Tuple[int, int]:
        assert self.grid_hw is not None
        return (self.grid_hw[1] * MERGED_PATCH_PIXELS, self.grid_hw[0] * MERGED_PATCH_PIXELS)


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


class _SimpleHTTPClient:
    """Thin HTTP JSON client using `httpx` when installed, else stdlib `urllib.request`."""

    def __init__(
        self,
        *,
        base_url: str = "",
        timeout_s: float = 60.0,
        api_key: Optional[str] = None,
        prefer_httpx: bool = True,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.api_key = api_key
        self._bypass_proxy = _is_loopback_url(base_url)
        self._httpx_client = (
            httpx.Client(timeout=self.timeout_s, trust_env=not self._bypass_proxy)
            if (prefer_httpx and httpx is not None)
            else None
        )
        self._urllib_opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if self._bypass_proxy
            else urllib.request.build_opener()
        )

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def get(self, url: str, extra_headers: Optional[Dict[str, str]] = None) -> Tuple[int, bytes]:
        hdrs = self._headers(extra_headers)
        if self._httpx_client is not None:
            resp = self._httpx_client.get(url, headers=hdrs)
            return int(resp.status_code), bytes(resp.content)
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        try:
            with self._urllib_opener.open(req, timeout=self.timeout_s) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()

    def post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, bytes]:
        hdrs = self._headers(extra_headers)
        hdrs["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self._httpx_client is not None:
            resp = self._httpx_client.post(url, content=body, headers=hdrs)
            return int(resp.status_code), bytes(resp.content)
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        try:
            with self._urllib_opener.open(req, timeout=self.timeout_s) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()

    def close(self) -> None:
        if self._httpx_client is not None:
            self._httpx_client.close()
            self._httpx_client = None


def _parse_model_output(
    raw_text: str,
    *,
    width: int,
    height: int,
    coord_config: CoordConfig,
    matched_stop: Optional[str] = None,
) -> Tuple[str, str, str, str, Optional[ActionStep], Optional[str], Optional[str]]:
    """Parse raw model output into `(mode, stop_reason, think, text, action, action_text, note_body)`."""
    raw = raw_text or ""
    if matched_stop and matched_stop in SKYDIV_STOP_STRINGS and not raw.endswith(matched_stop):
        raw = raw + matched_stop

    # Extract <think>...</think>
    m_think = _THINK_RE.search(raw)
    if m_think is not None:
        think = m_think.group(1).strip()
        without_think = _THINK_RE.sub("", raw)
    elif THINK_START_TOKEN in raw:
        before, after = raw.split(THINK_START_TOKEN, 1)
        think = after.strip()
        without_think = before
    else:
        think = ""
        without_think = raw

    stripped_body = without_think.strip()
    note_body: Optional[str] = None

    # 1. Silence tokens (<|wait|> / <|sleep|>)
    if WAIT_TOKEN in without_think and ACT_START not in without_think and SAY_START not in without_think:
        return ("wait", "wait", think, "", None, None, None)
    if SLEEP_TOKEN in without_think and ACT_START not in without_think and SAY_START not in without_think:
        return ("sleep", "sleep", think, "", None, None, None)

    # 2. Atomic action block (<|act|>...<|/act|>)
    action: Optional[ActionStep] = None
    action_text: Optional[str] = None
    m_act = _ACT_RE.search(without_think)
    if m_act is not None:
        action_text = m_act.group(1).strip()
        try:
            action = parse_action_text(
                action_text,
                width=width,
                height=height,
                coord_config=coord_config,
            )
        except ValueError:
            action = None
        return ("act", "act_closed", think, action_text, action, action_text, None)
    if ACT_START in without_think:
        action_text = without_think.split(ACT_START, 1)[1].replace(ACT_END, "").strip()
        try:
            action = parse_action_text(
                action_text,
                width=width,
                height=height,
                coord_config=coord_config,
            )
        except ValueError:
            action = None
        return ("act", "act_hard_cap", think, action_text, action, action_text, None)

    # 3. Speech block (<|say|>...<|/say|>)
    m_say = _SAY_RE.search(without_think)
    if m_say is not None:
        return ("say", "closed_block", think, m_say.group(1).strip(), None, None, None)
    if SAY_START in without_think:
        say_txt = without_think.split(SAY_START, 1)[1].replace(SAY_END, "").strip()
        return ("say", "max_tokens", think, say_txt, None, None, None)

    # 4. Progress note (<note>...</note>)
    m_note = _NOTE_RE.search(without_think)
    if m_note is not None:
        note_body = m_note.group(1).strip()
        return ("note", "closed_block", think, note_body, None, None, note_body)
    if NOTE_START in without_think:
        note_body = without_think.split(NOTE_START, 1)[1].replace(NOTE_END, "").strip()
        return ("note", "max_tokens", think, note_body, None, None, note_body)

    # 5. Plain text / think-only fallback
    clean = _PROTOCOL_TAG_RE.sub("", stripped_body).strip()
    if not clean and think:
        return ("think", "max_tokens", think, "", None, None, None)
    return ("text", "eos" if matched_stop == "<|im_end|>" else "max_tokens", think, clean, None, None, None)


class SGLangSessionEngine:
    """Stateful pure-Python / NumPy / Pillow streaming engine backed by an SGLang HTTP server.

    Note on vanilla SGLang vs custom Stage B kernels (Blueprint §7.3):
    - By default (`sparse_mrope_extension=False`), this gateway uses vanilla SGLang
      `/generate` (or `/v1/chat/completions`), sending full `128x32`-aligned changed
      keyframes and pure `<t.t seconds>` text heartbeats on static frames so SGLang's
      `MambaRadixCache` reuses the cached prefix KV + Gated DeltaNet recurrent state.
    - When `sparse_mrope_extension=True`, dirty `1x4` quad coordinates and `grid_hw` are
      attached under `skydive_sparse_mrope` in the `/generate` JSON payload for custom
      Stage B SGLang kernel forks.
    """

    supports_action_feedback = True

    def __init__(self, config: Optional[SGLangConfig] = None) -> None:
        self.config = config or SGLangConfig()
        self._http = _SimpleHTTPClient(
            base_url=self.config.base_url,
            timeout_s=self.config.timeout_s,
            api_key=self.config.api_key,
            prefer_httpx=self.config.prefer_httpx,
        )
        self.grid_hw: Tuple[int, int] = tuple(self.config.grid_hw)  # type: ignore[arg-type]
        self.model_family: str = self.config.model_family
        self.model_name: str = self.config.model_name or "skyduplex"

        self.session_id: str = uuid.uuid4().hex
        self.silence = DualSilenceController(
            allow_autonomous_sleep=self.config.allow_autonomous_sleep
        )
        self.compactor = SyncCompactor(
            CompactionConfig(
                compaction_mode=self.config.compaction_mode,
                context_window=self.config.context_window,
                soft_watermark_ratio=self.config.soft_watermark_ratio,
                hard_watermark_ratio=self.config.hard_watermark_ratio,
                max_stale_keyframes=self.config.max_stale_keyframes,
                max_note_tokens=self.config.max_note_tokens,
                max_ledger_entries=self.config.max_ledger_entries,
                max_dialogue_entries=self.config.max_dialogue_entries,
            )
        )
        self.action_ledger: List[ActionLedgerEntry] = []
        self.completed_goals: List[str] = []
        self.dialogue_history: List[str] = []
        self._next_ack_id: int = 1
        self.last_note: str = ""
        self.compaction_count: int = 0
        self._pending_compacted: bool = False
        self._pending_compaction_ms: float = 0.0
        self.kv_len: int = 0
        self.stale_keyframes: int = 0
        self.has_active_keyframe: bool = False
        self.last_timestamp_s: float = 0.0

        self.cum_vis_fed: int = 0
        self.cum_vis_dense: int = 0

        # Cumulative prefix state for `/generate` and `/v1/chat/completions`
        self._prompt_text: str = ""
        self._images_b64: List[str] = []
        self._chat_messages: List[Dict[str, Any]] = []
        self._started: bool = False
        self._just_said: bool = False
        self._awaiting_user_reply_after_say: bool = False

        # Lightweight RGB grid reference for 128x32 frame gating & +16.7ms FreshFrameGuard
        self._ref_tile_means: Optional[np.ndarray] = None  # [H_grid, W_grid, 3] float32 in [0, 1]
        self._pre_act_rgb: Optional[np.ndarray] = None  # [H_px, W_px, 3] float32 in [0, 1]
        self._latest_frame_rgb: Optional[np.ndarray] = None
        self._latest_frame_b64: Optional[str] = None
        self._last_action_results: List[Dict[str, Any]] = []
        self._action_feedback = ActionFeedbackState()

    def __enter__(self) -> "SGLangSessionEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        self._http.close()

    @property
    def goal_stack(self) -> List[str]:
        return self.silence.goal_stack

    def clear_goals(self) -> None:
        """Mark all active goals complete and move them into ``completed_goals``."""
        self._action_feedback.invalidate()
        self.completed_goals.extend(self.silence.goal_stack)
        self.silence.clear_goals()
        self.silence.mode = "sleep"

    @property
    def next_wait_sec(self) -> float:
        return self.silence.next_wait_delay_sec

    @property
    def recommended_size(self) -> Tuple[int, int]:
        return (self.grid_hw[1] * MERGED_PATCH_PIXELS, self.grid_hw[0] * MERGED_PATCH_PIXELS)

    # ------------------------------------------------------------------
    # Server discovery & health checks
    # ------------------------------------------------------------------

    def check_health(self) -> Dict[str, Any]:
        """Probe SGLang `/health` (falling back gracefully to `/health_generate` or `/v1/models`)."""
        endpoints = ("/health", "/health_generate", "/v1/models")
        last_err: Optional[str] = None
        for ep in endpoints:
            url = f"{self.config.base_url}{ep}"
            try:
                status, body = self._http.get(url)
                if 200 <= status < 300:
                    payload: Any = None
                    if body:
                        try:
                            payload = json.loads(body.decode("utf-8"))
                        except Exception:
                            payload = body.decode("utf-8", errors="replace").strip()
                    return {
                        "healthy": True,
                        "status_code": status,
                        "endpoint": ep,
                        "detail": payload,
                    }
                last_err = f"HTTP {status} from {ep}"
            except Exception as exc:
                last_err = f"{ep}: {exc}"
        return {"healthy": False, "status_code": 0, "endpoint": None, "error": last_err}

    def get_model_info(self) -> Dict[str, Any]:
        """Query SGLang `/get_model_info` (gracefully handling older `/v1/models` endpoints)."""
        for ep in ("/get_model_info", "/v1/models"):
            url = f"{self.config.base_url}{ep}"
            try:
                status, body = self._http.get(url)
                if 200 <= status < 300 and body:
                    data = json.loads(body.decode("utf-8"))
                    if isinstance(data, dict):
                        model_path = data.get("model_path") or data.get("served_model_name")
                        if not model_path and isinstance(data.get("data"), list) and data["data"]:
                            first = data["data"][0]
                            if isinstance(first, dict):
                                model_path = first.get("id")
                        if isinstance(model_path, str) and model_path:
                            if self.config.model_name is None:
                                self.model_name = model_path
                            self.model_family = infer_model_family(model_path)
                        return data
            except Exception:
                continue
        return {}

    # ------------------------------------------------------------------
    # Session lifecycle, 128x32 gating, and 5-section compaction
    # ------------------------------------------------------------------

    def start_session(
        self,
        goal: Optional[str] = None,
        *,
        timestamp_s: float = 0.0,
    ) -> str:
        """Reset state and initialize a new SGLang session with system prefix and optional goal."""
        self.session_id = uuid.uuid4().hex
        self.silence.reset()
        self.compactor.metrics.reset()
        self.action_ledger.clear()
        self.completed_goals.clear()
        self.dialogue_history.clear()
        self._next_ack_id = 1
        self.last_note = ""
        self.compaction_count = 0
        self._pending_compacted = False
        self._pending_compaction_ms = 0.0
        self.kv_len = 0
        self.stale_keyframes = 0
        self.has_active_keyframe = False
        self.last_timestamp_s = float(timestamp_s)
        self.cum_vis_fed = 0
        self.cum_vis_dense = 0
        self._ref_tile_means = None
        self._pre_act_rgb = None
        self._latest_frame_rgb = None
        self._latest_frame_b64 = None
        self._last_action_results.clear()
        self._action_feedback = ActionFeedbackState()

        sys_prefix = render_system_prefix(
            self.config.system_prompt or GUI_SYSTEM_PROMPT,
            reasoning_effort=self.config.reasoning_effort,
            model_family=self.model_family,
        )
        self._prompt_text = sys_prefix
        self._images_b64 = []
        self._chat_messages = [{"role": "system", "content": sys_prefix.strip()}]

        if goal:
            self.silence.push_goal(goal)
            ts_str = format_timestamp(float(timestamp_s))
            self.dialogue_history.append(f"{ts_str} User: {goal}")
            self._prompt_text += f"{ts_str}{goal}\n"
            self._chat_messages.append({"role": "user", "content": f"{ts_str}{goal}"})

        self.kv_len = self._estimate_tokens()
        self._started = True
        self._just_said = False
        self._awaiting_user_reply_after_say = False
        return self.session_id

    def push_user_input(self, text: str, timestamp_s: Optional[float] = None) -> None:
        """Append a streaming user input onto the verbatim goal stack and session history."""
        self._just_said = False
        self._action_feedback.invalidate()
        self._awaiting_user_reply_after_say = False
        ts = self.last_timestamp_s if timestamp_s is None else max(float(timestamp_s), self.last_timestamp_s)
        self.last_timestamp_s = ts
        if not self._started:
            self.start_session(goal=text, timestamp_s=ts)
            return
        had_prior_goal = len(self.silence.goal_stack) > 0
        if had_prior_goal and self._latest_frame_b64 is not None:
            should_comp, comp_reason = self._should_compact(incoming_keyframe=False, goal_switched=True)
            if should_comp:
                comp_ok, comp_ms = self.compact(
                    latest_frame_b64=self._latest_frame_b64,
                    timestamp_s=ts,
                    reason=comp_reason,
                )
                if comp_ok:
                    self._pending_compacted = True
                    self._pending_compaction_ms += comp_ms
        self.silence.push_goal(text)
        ts_str = format_timestamp(ts)
        self.dialogue_history.append(f"{ts_str} User: {text}")
        self._prompt_text += f"{ts_str}{text}\n"
        self._chat_messages.append({"role": "user", "content": f"{ts_str}{text}"})
        self.kv_len = self._estimate_tokens()

    def record_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
        feedback: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Keep bounded receipt diagnostics and queue verified feedback for the next inference."""
        self._last_action_results.append(
            {
                "action_seq": int(action_seq),
                "timestamp_s": float(timestamp_s),
                "dispatched": bool(dispatched),
                "error": sanitize_action_error(error),
            }
        )
        del self._last_action_results[:-max(1, self.config.max_ledger_entries)]
        return self._action_feedback.record(action_seq, timestamp_s, dispatched, error, feedback)

    def _estimate_tokens(self) -> int:
        grid_tokens = self.grid_hw[0] * self.grid_hw[1]
        text_tokens = max(1, len(self._prompt_text) // 4)
        return text_tokens + len(self._images_b64) * grid_tokens

    def _resize_to_locked_grid(self, frame: Union[Image.Image, np.ndarray]) -> Tuple[Image.Image, np.ndarray]:
        """Pure-scale `128x32` bicubic resize to locked `(grid_w*32, grid_h*32)` (ZERO letterbox/crop)."""
        pil_img = _to_pil_rgb(frame)
        target_w, target_h = self.recommended_size
        out_w, out_h = smart_resize_128x32(
            pil_img.width,
            pil_img.height,
            target_size=(target_w, target_h),
        )
        if pil_img.size != (out_w, out_h):
            pil_img = pil_img.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)
        rgb = np.asarray(pil_img, dtype=np.float32) / 255.0
        return pil_img, rgb

    def _compute_tile_means(self, rgb: np.ndarray) -> np.ndarray:
        """Downsample `[H_px, W_px, 3]` into `[H_grid, W_grid, 3]` tile RGB means."""
        h_grid, w_grid = self.grid_hw
        reshaped = rgb.reshape(h_grid, MERGED_PATCH_PIXELS, w_grid, MERGED_PATCH_PIXELS, 3)
        return reshaped.mean(axis=(1, 3))

    def _gate_frame_tiles(
        self,
        tile_means: np.ndarray,
        *,
        force_keyframe: bool = False,
        is_gop_keyframe: bool = False,
    ) -> Tuple[bool, List[Tuple[int, int]]]:
        """Lightweight `128x32` RGB normalized-difference gate returning `(changed, dirty_quads)`."""
        h_grid, w_grid = self.grid_hw
        if self._ref_tile_means is None or force_keyframe or is_gop_keyframe:
            all_quads = [(r, c0) for r in range(h_grid) for c0 in range(0, w_grid, 4)]
            return True, all_quads

        tile_diff = np.abs(tile_means - self._ref_tile_means).mean(axis=-1)  # [H_grid, W_grid]
        dirty_mask = tile_diff > float(self.config.tile_diff_threshold)
        dirty_count = int(dirty_mask.sum())
        if dirty_count < int(self.config.min_dirty_tiles):
            return False, []

        # Group dirty 32x32 tiles into 1x4 horizontal quads (matching Qwen's 128x32 quad topology).
        dirty_quads: List[Tuple[int, int]] = []
        for r in range(h_grid):
            for c0 in range(0, w_grid, 4):
                if bool(dirty_mask[r, c0 : c0 + 4].any()):
                    dirty_quads.append((r, c0))
        return True, dirty_quads

    def _should_compact(
        self,
        *,
        incoming_keyframe: bool = False,
        goal_switched: bool = False,
    ) -> Tuple[bool, str]:
        est_tokens = max(self.kv_len, self._estimate_tokens())
        return self.compactor.should_compact(
            seq_len=est_tokens,
            is_safe_point=True,
            incoming_keyframe=incoming_keyframe,
            stale_keyframes=self.stale_keyframes,
            is_qwen4=(self.model_family == "qwen4"),
            goal_switched=goal_switched,
        )

    def compact(
        self,
        *,
        latest_frame_b64: Optional[str] = None,
        latest_tile_means: Optional[np.ndarray] = None,
        timestamp_s: Optional[float] = None,
        reason: str = "manual_compact",
    ) -> Tuple[bool, float]:
        """Rebuild the 5-section prefix with latest keyframe and rotate `session_id` to clear radix leaf."""
        del reason
        t0 = time.perf_counter()
        img_b64 = latest_frame_b64 if latest_frame_b64 is not None else self._latest_frame_b64
        if img_b64 is None:
            return False, 0.0

        ts = self.last_timestamp_s if timestamp_s is None else float(timestamp_s)

        # Rotate session_id cleanly so SGLang opens a fresh MambaRadixCache branch.
        self.session_id = uuid.uuid4().hex

        ledger_lines = [e.format_line() for e in self.action_ledger]
        kept_dialogue = self.dialogue_history if self.compactor.config.preserves_dialogue_history else ()
        prefix_before_vis = render_compaction_prefix_text(
            system_prompt=self.config.system_prompt or GUI_SYSTEM_PROMPT,
            goal_stack=self.silence.goal_stack,
            ledger_lines=ledger_lines,
            note_text=self.last_note,
            reasoning_effort=self.config.reasoning_effort,
            model_family=self.model_family,
            max_ledger_entries=self.compactor.config.max_ledger_entries,
            max_note_tokens=self.compactor.config.max_note_tokens,
            completed_goals=self.completed_goals,
            dialogue_lines=kept_dialogue,
            max_dialogue_entries=self.compactor.config.max_dialogue_entries,
        )

        # Section 5: Latest full-screen keyframe anchor
        ts_str = format_timestamp(ts)
        sec5 = f"{ts_str}{VISION_START_TOKEN}{IMAGE_PAD_TOKEN}{VISION_END_TOKEN}"

        self._prompt_text = prefix_before_vis + sec5
        self._images_b64 = [img_b64]

        data_uri = f"data:image/jpeg;base64,{img_b64}"
        self._chat_messages = [
            {"role": "system", "content": prefix_before_vis.strip()},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ts_str},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]

        if latest_tile_means is not None:
            self._ref_tile_means = latest_tile_means.copy()
        self.has_active_keyframe = True
        self.stale_keyframes = 0
        self.compaction_count += 1
        self.kv_len = self._estimate_tokens()
        compaction_ms = (time.perf_counter() - t0) * 1000.0
        self.compactor.metrics.record_compaction(self.kv_len, compaction_ms=compaction_ms)
        return True, compaction_ms

    # ------------------------------------------------------------------
    # HTTP Inference Calls (`/generate` and `/v1/chat/completions`)
    # ------------------------------------------------------------------

    def _call_sglang_generate(
        self,
        *,
        temperature: float,
        dirty_quads: Sequence[Tuple[int, int]],
        is_keyframe: bool,
    ) -> Tuple[str, Optional[str], Optional[int]]:
        url = f"{self.config.base_url}/generate"
        sampling_params: Dict[str, Any] = {
            "temperature": float(temperature),
            "max_new_tokens": int(self.config.max_new_tokens),
            "stop": list(SKYDIV_STOP_STRINGS),
            "no_stop_trim": False,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
        if (
            self.silence.forbids_initial_sleep
            and not self._awaiting_user_reply_after_say
            and self.config.sleep_token_id is not None
        ):
            sampling_params["logit_bias"] = {str(self.config.sleep_token_id): -100}
        payload: Dict[str, Any] = {
            "text": self._prompt_text,
            "sampling_params": sampling_params,
            "session_id": self.session_id,
        }
        if self._images_b64:
            payload["image_data"] = list(self._images_b64)
        if self.config.sparse_mrope_extension:
            payload["skydive_sparse_mrope"] = {
                "grid_hw": [int(self.grid_hw[0]), int(self.grid_hw[1])],
                "dirty_quads": [[int(r), int(c)] for r, c in dirty_quads],
                "is_keyframe": bool(is_keyframe),
            }

        extra_headers = {
            "X-Session-Id": self.session_id,
            "X-SMG-Routing-Key": self.session_id,
        }
        status, body = self._http.post_json(url, payload, extra_headers=extra_headers)
        if not (200 <= status < 300):
            err_msg = body.decode("utf-8", errors="replace")[:512]
            raise RuntimeError(f"SGLang /generate failed with HTTP {status}: {err_msg}")

        data = json.loads(body.decode("utf-8"))
        raw_text = str(data.get("text", ""))
        meta = data.get("meta_info") if isinstance(data.get("meta_info"), dict) else {}

        matched_stop: Optional[str] = None
        finish_reason = meta.get("finish_reason")
        if isinstance(finish_reason, dict):
            matched = finish_reason.get("matched")
            if isinstance(matched, str):
                matched_stop = matched
        if matched_stop is None and isinstance(data.get("matched_stop"), str):
            matched_stop = data["matched_stop"]

        total_tokens: Optional[int] = None
        if isinstance(meta.get("prompt_tokens"), int):
            total_tokens = int(meta["prompt_tokens"]) + int(meta.get("completion_tokens", 0) or 0)
        return raw_text, matched_stop, total_tokens

    def _call_sglang_openai(
        self,
        *,
        temperature: float,
    ) -> Tuple[str, Optional[str], Optional[int]]:
        url = f"{self.config.base_url}/v1/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": list(self._chat_messages),
            "temperature": float(temperature),
            "max_tokens": int(self.config.max_new_tokens),
            "stop": list(SKYDIV_STOP_STRINGS),
            "session_id": self.session_id,
        }
        if (
            self.silence.forbids_initial_sleep
            and not self._awaiting_user_reply_after_say
            and self.config.sleep_token_id is not None
        ):
            payload["logit_bias"] = {str(self.config.sleep_token_id): -100}
        extra_headers = {
            "X-Session-Id": self.session_id,
            "X-SMG-Routing-Key": self.session_id,
        }
        status, body = self._http.post_json(url, payload, extra_headers=extra_headers)
        if not (200 <= status < 300):
            err_msg = body.decode("utf-8", errors="replace")[:512]
            raise RuntimeError(f"SGLang /v1/chat/completions failed with HTTP {status}: {err_msg}")

        data = json.loads(body.decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return "", None, None
        choice0 = choices[0]
        msg = choice0.get("message") or {}
        raw_text = str(msg.get("content") or "")
        matched_stop = choice0.get("matched_stop") or choice0.get("stop_reason")
        if not isinstance(matched_stop, str):
            matched_stop = None

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        total_tokens = usage.get("total_tokens")
        if total_tokens is None and isinstance(usage.get("prompt_tokens"), int):
            total_tokens = int(usage["prompt_tokens"]) + int(usage.get("completion_tokens", 0) or 0)
        return raw_text, matched_stop, int(total_tokens) if total_tokens is not None else None

    # ------------------------------------------------------------------
    # Streaming micro-turn step & Fresh-Frame Guard
    # ------------------------------------------------------------------

    def step(
        self,
        frame: Union[Image.Image, np.ndarray],
        timestamp_s: float,
        *,
        force_keyframe: bool = False,
        is_gop_keyframe: bool = False,
        temperature: Optional[float] = None,
        on_token: Optional[Callable[[str, str], None]] = None,
    ) -> SGLangStepResult:
        """Process one incoming frame, gate via `128x32` RGB diff, call SGLang, and parse micro-turn."""
        ts = max(float(timestamp_s), self.last_timestamp_s) if self._started else float(timestamp_s)
        if not self._started:
            self.start_session(goal=None, timestamp_s=ts)
        self.last_timestamp_s = ts

        dense_tokens = self.grid_hw[0] * self.grid_hw[1]
        just_said_continue = (
            self._just_said and not force_keyframe and not is_gop_keyframe and not self._action_feedback.pending
        )
        self._just_said = False

        compacted = self._pending_compacted
        compaction_ms = self._pending_compaction_ms
        self._pending_compacted = False
        self._pending_compaction_ms = 0.0
        sent_image = False
        tile_means: Optional[np.ndarray] = None
        dirty_quads: List[Tuple[int, int]] = []

        if just_said_continue:
            # Zero-delay continuation right after `<|/say|>`: decode follow-up (`<|sleep|>` or
            # `<think><|act|>`) directly without injecting a spurious `<t.t seconds>` / visual tick.
            vis_tokens_fed = 0
        else:
            pil_resized, rgb = self._resize_to_locked_grid(frame)
            tile_means = self._compute_tile_means(rgb)
            changed, dirty_quads = self._gate_frame_tiles(
                tile_means,
                force_keyframe=force_keyframe,
                is_gop_keyframe=is_gop_keyframe,
            )

            if changed:
                frame_b64 = encode_frame_jpeg_b64(pil_resized, quality=self.config.jpeg_quality)
                self._latest_frame_rgb = rgb
                self._latest_frame_b64 = frame_b64
                self.silence.on_real_event()

                # Check proactive 5-section compaction before appending another full keyframe.
                should_comp, comp_reason = self._should_compact(incoming_keyframe=True)
                if should_comp and self.has_active_keyframe:
                    pre_ok, pre_ms = self.compact(
                        latest_frame_b64=frame_b64,
                        latest_tile_means=tile_means,
                        timestamp_s=ts,
                        reason=comp_reason,
                    )
                    if pre_ok:
                        compacted = True
                        compaction_ms += pre_ms
                else:
                    ts_str = format_timestamp(ts)
                    self._prompt_text += f"{ts_str}{VISION_START_TOKEN}{IMAGE_PAD_TOKEN}{VISION_END_TOKEN}"
                    self._images_b64.append(frame_b64)
                    self._chat_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": ts_str},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"},
                                },
                            ],
                        }
                    )
                    self._ref_tile_means = tile_means.copy()
                    if self.has_active_keyframe:
                        self.stale_keyframes += 1
                    else:
                        self.has_active_keyframe = True

                sent_image = True
                vis_tokens_fed = dense_tokens
            else:
                # Clean frame: append pure `<t.t seconds>` wait-heartbeat text only (0 new images!).
                self._latest_frame_rgb = rgb
                ts_str = format_timestamp(ts)
                self._prompt_text += ts_str
                self._chat_messages.append({"role": "user", "content": ts_str})
                vis_tokens_fed = 0

            # Snapshot pre-action pixels immediately before decoding for +16.7ms FreshFrameGuard.
            self._pre_act_rgb = rgb.copy()

        self.cum_vis_dense += 0 if just_said_continue else dense_tokens
        self.cum_vis_fed += vis_tokens_fed

        # Attach to the visual/heartbeat observation after any prefix rebuild. This is not dialogue.
        for text in self._action_feedback.pending:
            line = f"{format_timestamp(ts)}{text}\n"
            self._prompt_text += line
            observation = self._chat_messages[-1]
            if isinstance(observation["content"], list):
                observation["content"].append({"type": "text", "text": line})
            else:
                observation["content"] += line
            self.silence.on_real_event()
        self._action_feedback.pending.clear()

        eff_temp = self.config.temperature if temperature is None else float(temperature)
        t_dec = time.perf_counter()
        if self.config.api_mode == "openai":
            raw_text, matched_stop, reported_tokens = self._call_sglang_openai(temperature=eff_temp)
        else:
            raw_text, matched_stop, reported_tokens = self._call_sglang_generate(
                temperature=eff_temp,
                dirty_quads=dirty_quads,
                is_keyframe=sent_image,
            )
        decode_ms = (time.perf_counter() - t_dec) * 1000.0

        # Re-attach trimmed stop token if SGLang stripped it (`no_stop_trim=False`).
        if matched_stop and matched_stop in SKYDIV_STOP_STRINGS and not raw_text.endswith(matched_stop):
            full_raw = raw_text + matched_stop
        else:
            full_raw = raw_text

        target_w, target_h = self.recommended_size
        mode, stop_reason, think, text, action, action_text, note_body = _parse_model_output(
            full_raw,
            width=target_w,
            height=target_h,
            coord_config=self.config.coord_config,
            matched_stop=matched_stop,
        )

        if on_token is not None and full_raw:
            on_token(full_raw, mode)

        # Persist assistant turn into cumulative prefix for RadixCache reuse.
        self._prompt_text += full_raw
        self._chat_messages.append({"role": "assistant", "content": full_raw})

        if note_body is not None:
            self.last_note = note_body
        if SAY_START in full_raw:
            say_idx = full_raw.find(SAY_START)
            say_span = full_raw[say_idx:].strip()
            if say_span:
                self.dialogue_history.append(f"{format_timestamp(ts)} Assistant: {say_span}")

        # Update DualSilenceController (autonomous sleep moves active goal_stack -> completed_goals).
        next_wait_sec = self.silence.next_wait_delay_sec
        if mode == "wait":
            trans = self.silence.on_wait_emitted()
            mode = trans.effective_mode
            next_wait_sec = float(trans.next_heartbeat_delay_sec or 0.0)
        elif mode == "sleep":
            eff_awaiting = bool(self._awaiting_user_reply_after_say)
            self._awaiting_user_reply_after_say = False
            trans = self.silence.on_sleep_emitted(awaiting_user_reply=eff_awaiting)
            if trans.completed_goals:
                self.completed_goals.extend(trans.completed_goals)
            mode = trans.effective_mode
            next_wait_sec = (
                0.0
                if trans.next_heartbeat_delay_sec is None
                else float(trans.next_heartbeat_delay_sec)
            )
        else:
            if action is not None and action.action_type in ("terminate", "refuse"):
                self.silence.on_model_action_or_say()
                self.clear_goals()
                next_wait_sec = 0.0
            elif mode in ("act", "say") or action is not None:
                self.silence.on_model_action_or_say()
                next_wait_sec = self.silence.next_wait_delay_sec
            else:
                self.silence.on_real_event()
                next_wait_sec = self.silence.next_wait_delay_sec

        self._just_said = (stop_reason == "closed_block" and mode == "say")
        if self._just_said:
            self._awaiting_user_reply_after_say = say_expects_user_reply(text)
        elif stop_reason != "sleep":
            self._awaiting_user_reply_after_say = False

        self.kv_len = reported_tokens if reported_tokens is not None else self._estimate_tokens()
        if mode in ("act", "sleep") or action is not None:
            self._action_feedback.invalidate()
        if mode == "act" and action is None:
            self._reject_invalid_action(full_raw, action_text or "", ts)

        # Post-turn safe-point compaction check on silence turns.
        if not compacted and stop_reason in ("wait", "sleep"):
            should_post, post_reason = self._should_compact(incoming_keyframe=False)
            if should_post and self._latest_frame_b64 is not None:
                comp_ok, post_ms = self.compact(
                    latest_frame_b64=self._latest_frame_b64,
                    latest_tile_means=tile_means,
                    timestamp_s=ts,
                    reason=post_reason,
                )
                if comp_ok:
                    compacted = True
                    compaction_ms += post_ms

        return SGLangStepResult(
            timestamp_s=ts,
            mode=mode,
            stop_reason=stop_reason,
            think=think,
            text=text,
            raw_text=full_raw,
            action=action,
            action_text=action_text,
            compacted=compacted,
            vis_tokens_fed=vis_tokens_fed,
            vis_tokens_dense=dense_tokens,
            kv_len=self.kv_len,
            decode_ms=decode_ms,
            compaction_ms=compaction_ms,
            next_wait_sec=next_wait_sec,
            sent_image=sent_image,
            session_id=self.session_id,
            dirty_quad_count=len(dirty_quads),
        )

    def _record_ack(self, ack_id: int, status: AckStatus, action_text: str, ts: float) -> None:
        self.action_ledger.append(
            ActionLedgerEntry(
                ack_id=ack_id,
                timestamp_sec=ts,
                action_text=action_text,
                status=status,
            )
        )
        if len(self.action_ledger) > self.config.max_ledger_entries:
            self.action_ledger = self.action_ledger[-self.config.max_ledger_entries :]

    def _reject_invalid_action(self, full_raw: str, action_text: str, ts: float) -> None:
        """Tell the model its cut-off or unparseable action was not executed (closing the block first)."""
        if ACT_END not in full_raw:
            self._prompt_text += ACT_END
            self._chat_messages[-1]["content"] += ACT_END
        ack_id = self._next_ack_id
        self._next_ack_id += 1
        status = AckStatus.REJECTED_INVALID_ACTION
        self._record_ack(ack_id, status, ledger_excerpt(action_text), ts)
        line = f"{format_timestamp(ts)}{format_ack_text(ack_id, status)}"
        self._prompt_text += f"{line}\n"
        self._chat_messages.append({"role": "user", "content": line})
        self.silence.on_real_event()

    def verify_and_ack(
        self,
        action: ActionStep,
        fresh_frame: Optional[Union[Image.Image, np.ndarray]],
        timestamp_s: Optional[float] = None,
        *,
        user_input_pending: bool = False,
        action_seq: Optional[int] = None,
    ) -> SGLangGuardDecision:
        """Run `+16.7ms` pixel-patch `FreshFrameGuard` on target `3x3` grid neighborhood and ingest ack."""
        ts = self.last_timestamp_s if timestamp_s is None else max(float(timestamp_s), self.last_timestamp_s)
        self.last_timestamp_s = ts

        ack_id = self._next_ack_id
        self._next_ack_id += 1
        action_text = action.render_action_text(self.config.coord_config, wrap_tags=False)

        fresh_pil: Optional[Image.Image] = None
        fresh_rgb: Optional[np.ndarray] = None
        if fresh_frame is not None:
            fresh_pil, fresh_rgb = self._resize_to_locked_grid(fresh_frame)

        target_cells: List[Tuple[int, int]] = []
        max_dist = 0.0

        if user_input_pending:
            status = AckStatus.REJECTED_USER_INPUT_PENDING
        elif action.action_type in ("zoom_click", "zoom_double_click", "zoom_right_click"):
            status = AckStatus.REJECTED_NO_ACTIVE_ZOOM
        else:
            target_changed = False
            if (action.has_point or action.bbox is not None) and self._pre_act_rgb is not None and fresh_rgb is not None:
                target_cells = _target_grid_cells(action, self.grid_hw)
                for r, c in target_cells:
                    y0, y1 = r * MERGED_PATCH_PIXELS, (r + 1) * MERGED_PATCH_PIXELS
                    x0, x1 = c * MERGED_PATCH_PIXELS, (c + 1) * MERGED_PATCH_PIXELS
                    p_pre = self._pre_act_rgb[y0:y1, x0:x1, :].reshape(-1)
                    p_fresh = fresh_rgb[y0:y1, x0:x1, :].reshape(-1)

                    l1_dist = float(np.abs(p_pre - p_fresh).mean())
                    norm_pre = float(np.linalg.norm(p_pre))
                    norm_fresh = float(np.linalg.norm(p_fresh))
                    if norm_pre > 1e-8 and norm_fresh > 1e-8:
                        cos_sim = float(np.dot(p_pre, p_fresh) / (norm_pre * norm_fresh))
                        cos_dist = max(0.0, 1.0 - cos_sim)
                    else:
                        cos_dist = 0.0 if (norm_pre <= 1e-8 and norm_fresh <= 1e-8) else 1.0

                    cell_dist = max(l1_dist, cos_dist)
                    if cell_dist > max_dist:
                        max_dist = cell_dist
                if max_dist > float(self.config.tau_target_changed):
                    target_changed = True
            status = AckStatus.REJECTED_TARGET_CHANGED if target_changed else AckStatus.DISPATCHED

        ack_text = format_ack_text(ack_id, status)
        dispatched = status == AckStatus.DISPATCHED
        self._record_ack(ack_id, status, action_text, ts)
        self._action_feedback.on_guard(ack_id if action_seq is None else action_seq, ts, dispatched)

        self.silence.on_real_event()
        ts_str = format_timestamp(ts)

        if not dispatched and fresh_pil is not None and fresh_rgb is not None:
            # On rejection, attach the fresh frame so the model immediately sees the new UI state!
            fresh_b64 = encode_frame_jpeg_b64(fresh_pil, quality=self.config.jpeg_quality)
            self._prompt_text += f"{ts_str}{ack_text}{ts_str}{VISION_START_TOKEN}{IMAGE_PAD_TOKEN}{VISION_END_TOKEN}"
            self._images_b64.append(fresh_b64)
            self._chat_messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{ts_str}{ack_text}"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{fresh_b64}"},
                        },
                    ],
                }
            )
            self._ref_tile_means = self._compute_tile_means(fresh_rgb)
            self._pre_act_rgb = fresh_rgb.copy()
            self._latest_frame_rgb = fresh_rgb
            self._latest_frame_b64 = fresh_b64
            self.stale_keyframes += 1
        else:
            self._prompt_text += f"{ts_str}{ack_text}\n"
            self._chat_messages.append({"role": "user", "content": f"{ts_str}{ack_text}"})
            if fresh_rgb is not None:
                self._pre_act_rgb = fresh_rgb.copy()
                self._latest_frame_rgb = fresh_rgb

        self.kv_len = self._estimate_tokens()
        return SGLangGuardDecision(
            ack_id=ack_id,
            status=status,
            dispatched=dispatched,
            max_target_cos_dist=max_dist,
            target_cells=target_cells,
            ack_text=ack_text,
        )


__all__ = [
    "ActionLedgerEntry",
    "BACKOFF_SCHEDULE_SEC",
    "DualSilenceController",
    "GUI_SYSTEM_PROMPT",
    "SGLangConfig",
    "SGLangGuardDecision",
    "SGLangSessionEngine",
    "SGLangStepResult",
    "SKYDIV_STOP_STRINGS",
    "SilenceTransition",
    "VIDEO_SYSTEM_PROMPT",
    "build_sglang_launch_command",
]
