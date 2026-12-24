"""Live telemetry for the console's status panel (pure Python, no AppKit).

:class:`LiveStats` is fed from the agent's worker thread (``on_token`` per decoded piece,
``on_tick`` per finished turn) and read by the overlay's top-left status panel on the main thread:
KV-cache fill against the C2 watermarks, the vision feed (keyframe / sparse / skipped), the
latency split of the last tick, a short history for sparklines, and the model's live
``<think>`` / ``<|say|>`` text while it is still decoding.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

_TAG_RE = re.compile(r"<\|[a-z_/]+\|>|</?think>|</?note>")


def parse_live(raw: str) -> Dict[str, str]:
    """Split a (possibly unfinished) decoded turn into ``think`` / ``say`` / ``act`` text and the
    current ``phase`` (``thinking`` | ``saying`` | ``acting`` | ``waiting`` | ``""``)."""
    out = {"think": "", "say": "", "act": "", "phase": ""}
    if not raw:
        return out
    s = raw
    if "<think>" not in s and "</think>" in s:  # the opening tag was part of the prompt
        s = "<think>" + s
    if "<think>" in s:
        body = s.split("<think>", 1)[1]
        if "</think>" in body:
            out["think"], s = body.split("</think>", 1)
        else:
            out["think"], s = body, ""
            out["phase"] = "thinking"
    out["think"] = out["think"].strip()
    if "<|say|>" in s:
        body = s.split("<|say|>", 1)[1]
        out["say"] = _TAG_RE.sub("", body.split("<|/say|>", 1)[0]).strip()
        if "<|/say|>" not in body:
            out["phase"] = "saying"
    if "<|act|>" in s:
        body = s.split("<|act|>", 1)[1]
        out["act"] = _TAG_RE.sub("", body.split("<|/act|>", 1)[0]).strip()
        if "<|/act|>" not in body:
            out["phase"] = "acting"
    if not out["phase"]:
        if "<|wait|>" in s or "<|sleep|>" in s:
            out["phase"] = "waiting"
        elif out["think"] and not (out["say"] or out["act"]):
            out["phase"] = "thinking"
    return out


@dataclass
class TickSample:
    tick: int
    mode: str
    kv: int
    vis_fed: int
    vis_dense: int
    total_ms: float
    decode_ms: float


@dataclass
class LiveStats:
    """Thread-safe snapshot holder; every public read returns plain values."""

    history_len: int = 48
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    task: int = 0
    started_mono: Optional[float] = None
    tick: Optional[int] = None
    mode: str = ""
    kv: int = 0
    ctx: int = 0
    soft: int = 0
    hard: int = 0
    compactions: int = 0
    last_compaction_ms: float = 0.0
    vis_fed: int = 0
    vis_dense: int = 0
    grid: Tuple[int, int] = (0, 0)
    timings: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    last_think: str = ""
    last_say: str = ""
    last_act: str = ""
    last_guard: str = ""
    raw: str = ""
    decoding: bool = False
    decode_t0: Optional[float] = None
    version: int = 0
    samples: Deque[TickSample] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.samples = deque(self.samples, maxlen=self.history_len)

    def reset(self, task: int = 0) -> None:
        with self._lock:
            self.task = task
            self.started_mono = time.monotonic()
            self.tick = None
            self.mode = ""
            self.kv = self.compactions = self.vis_fed = self.vis_dense = 0
            self.last_compaction_ms = 0.0
            self.timings = {}
            self.counts = {}
            self.last_think = self.last_say = self.last_act = self.last_guard = ""
            self.raw = ""
            self.decoding = False
            self.decode_t0 = None
            self.samples = deque(maxlen=self.history_len)
            self.version += 1

    def set_limits(self, ctx: int, soft: int, hard: int) -> None:
        with self._lock:
            self.ctx, self.soft, self.hard = int(ctx or 0), int(soft or 0), int(hard or 0)
            self.version += 1

    def on_token(self, piece: str) -> None:
        with self._lock:
            if not self.decoding:
                self.decoding = True
                self.decode_t0 = time.monotonic()
                self.raw = ""
            self.raw += piece
            self.version += 1

    def on_tick(self, rec: Dict[str, Any], *, timings: Optional[Dict[str, float]] = None, vis_fed: Optional[int] = None,
                vis_dense: Optional[int] = None, compaction_ms: float = 0.0, flush_ms: float = 0.0,
                grid: Optional[Tuple[int, int]] = None) -> None:
        mode = str(rec.get("mode") or "")
        live = parse_live(str(rec.get("raw_text") or ""))
        with self._lock:
            if self.started_mono is None:
                self.started_mono = time.monotonic()
            self.tick = rec.get("tick")
            self.mode = mode
            self.kv = int(rec.get("kv_len") or 0)
            if rec.get("compacted"):
                self.compactions += 1
                self.last_compaction_ms = float(compaction_ms or 0.0)
            if vis_fed is not None:
                self.vis_fed = int(vis_fed)
            if vis_dense is not None:
                self.vis_dense = int(vis_dense)
            if grid:
                self.grid = (int(grid[0]), int(grid[1]))
            tm = dict(timings or {})
            tm["decode_ms"] = float(rec.get("decode_ms") or 0.0)
            tm["flush_ms"] = float(flush_ms or 0.0)
            self.timings = tm
            self.counts[mode] = self.counts.get(mode, 0) + 1
            think = " ".join(str(rec.get("think") or live["think"] or "").split())
            if think:
                self.last_think = think
            say = " ".join(str(rec.get("text") or "").split()) if mode == "say" else live["say"]
            if say:
                self.last_say = say
            if rec.get("action_text"):
                self.last_act = str(rec["action_text"])
                self.last_guard = str(rec.get("guard_status") or "")
            self.raw = ""
            self.decoding = False
            self.decode_t0 = None
            self.samples.append(TickSample(int(rec.get("tick") or 0), mode, self.kv, self.vis_fed, self.vis_dense,
                                           float(tm.get("total_ms", 0.0)) + float(flush_ms or 0.0), tm["decode_ms"]))
            self.version += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            live = parse_live(self.raw) if self.decoding else {"think": "", "say": "", "act": "", "phase": ""}
            return {
                "task": self.task, "tick": self.tick, "mode": self.mode, "kv": self.kv, "ctx": self.ctx, "soft": self.soft,
                "hard": self.hard, "compactions": self.compactions, "last_compaction_ms": self.last_compaction_ms,
                "vis_fed": self.vis_fed, "vis_dense": self.vis_dense, "grid": self.grid, "timings": dict(self.timings),
                "counts": dict(self.counts), "last_think": self.last_think, "last_say": self.last_say,
                "last_act": self.last_act, "last_guard": self.last_guard, "decoding": self.decoding,
                "decode_s": (time.monotonic() - self.decode_t0) if self.decode_t0 is not None else 0.0,
                "live": live, "elapsed_s": (time.monotonic() - self.started_mono) if self.started_mono is not None else 0.0,
                "samples": list(self.samples), "version": self.version,
            }


def vision_label(fed: int, dense: int) -> str:
    """``keyframe`` / ``sparse`` / ``skipped`` for the last tick's vision feed."""
    if dense > 0 and fed >= dense:
        return "keyframe"
    if fed > 0:
        return "sparse"
    return "skipped"


# guard_status values that reach the console (AckStatus + MacDesktopAgent's own outcomes)
_GUARD_CHIPS: Dict[str, Tuple[str, str]] = {
    "dispatched": ("Guard passed", "ok"),
    "rejected: target_changed": ("Screen changed", "held"),
    "rejected_target_changed": ("Screen changed", "held"),
    "blocked: local_target_changed": ("Local target changed", "held"),
    "blocked: local_user_input_pending": ("User input", "held"),
    "blocked: text_unverified": ("Text not verified", "held"),
    "blocked: draft_unverified": ("Check draft", "held"),
    "blocked: use_send_button": ("Return added a line. Use Send", "held"),
    "blocked: draft_protected": ("Existing draft", "held"),
    "blocked: draft_changed": ("Draft changed", "held"),
    "blocked: duplicate_draft": ("Duplicate message", "held"),
    "blocked: ax_target_changed": ("Control changed", "held"),
    "blocked: ax_unverified": ("Control not verified", "held"),
    "blocked: ax_action_failed": ("Control action failed", "held"),
    "blocked: ax_focus_unverified": ("Focus not verified", "held"),
    "blocked: unsafe_submit": ("Unsafe submit", "held"),
    "blocked: user_override": ("User control", "held"),
    "blocked: ax_disabled": ("Control disabled", "held"),
    "blocked: secure": ("Protected field", "held"),
    "rejected: user_input_pending": ("User input", "held"),
    "rejected: invalid_action": ("Not executed", "bad"),
    "declined_risky": ("Declined", "bad"),
    "refuse": ("Refused", "bad"),
    "terminate": ("Done", "ok"),
    "zoom_ready": ("Zoom", "dry"),
    "invalid_zoom_bbox": ("Invalid zoom", "held"),
    "zoom_depth_limit": ("Zoom limit", "held"),
}


def native_detail(rec: Dict[str, Any]) -> str:
    """Short execution details shared by the timeline and text log."""
    native = (rec.get("verification") or {}).get("native") or {}
    parts = []
    if native.get("method") and native["method"] != "none":
        parts.append(native["method"])
    if native.get("text_verified"):
        parts.append("text verified")
    if native.get("after_submit") == "newline":
        parts.append("Return added a line · draft still present")
    elif native.get("after_submit"):
        parts.append(f"field {native['after_submit']}")
    return " · ".join(parts)


def guard_chip(status: str) -> Tuple[str, str]:
    """``(label, colour key)`` for the last action's ``guard_status`` (``""`` -> ``("", "muted")``)."""
    s = str(status or "").strip()
    if not s:
        return "", "muted"
    hit = _GUARD_CHIPS.get(s)
    if hit is not None:
        return hit
    low = s.lower()
    if "reject" in low or "declin" in low or "block" in low or "error" in low:
        return s, "bad"
    return s, "muted"


def latency_parts(t: Dict[str, float]) -> List[Tuple[str, float]]:
    """Ordered ``(label, ms)`` parts of the last tick: capture, vision+prefill, decode, guard,
    dispatch, ack re-encode (deferred guard, runs before the next capture)."""
    step = float(t.get("step_ms", 0.0))
    dec = float(t.get("decode_ms", 0.0))
    parts = [("Capture", float(t.get("capture_ms", 0.0))), ("Vision + prefill", max(0.0, step - dec)), ("Decode", dec)]
    if "guard_ms" in t:
        parts.append(("Guard", float(t.get("guard_ms", 0.0))))
    if "dispatch_ms" in t:
        parts.append(("Dispatch", float(t.get("dispatch_ms", 0.0))))
    if t.get("flush_ms"):
        parts.append(("Ack encode", float(t["flush_ms"])))
    return parts


def fmt_tokens(n: int) -> str:
    """``864`` / ``12.3k`` / ``16k``."""
    n = int(n or 0)
    if n < 1000:
        return str(n)
    k = n / 1000.0
    return f"{k:.0f}k" if k >= 100 or abs(k - round(k)) < 0.05 else f"{k:.1f}k"


def fmt_ms(ms: float) -> str:
    """``85 ms`` / ``1.24 s``."""
    ms = float(ms or 0.0)
    return f"{ms:.0f} ms" if ms < 1000.0 else f"{ms / 1000.0:.2f} s"


def fmt_elapsed(s: float) -> str:
    """``42 s`` / ``3:07`` / ``1:02:09``."""
    s = int(max(0.0, float(s or 0.0)))
    if s < 60:
        return f"{s} s"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


__all__ = ["LiveStats", "TickSample", "fmt_elapsed", "fmt_ms", "fmt_tokens", "guard_chip", "latency_parts", "parse_live", "vision_label"]
