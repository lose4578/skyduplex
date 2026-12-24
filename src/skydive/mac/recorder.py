"""Per-tick session recorder and self-contained offline HTML replay for the macOS agent.

Zero AppKit / torch imports. :class:`SessionRecorder` is a :class:`MacDesktopAgent`
observer that writes, for every tick, the exact frame the backend received (JPEG),
the raw model output, the parsed action with its screen/frame coordinates, the
guard decision, dispatch flags and timings into a run directory::

    RUN_DIR/
      events.jsonl     one JSON object per line: session_start / user_input / tick / session_end
      frames/000012.jpg
      replay.html      written on session end (or via ``skyduplex mac --replay RUN_DIR``)

:func:`build_replay` turns a run directory into a single HTML file that works from
``file://`` with no server. Model text is only ever inserted with ``textContent``.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover
    from skydive.mac.client import MacDesktopAgent, TickEvent, TickTelemetry
    from skydive.mac.permissions import DisplayInfo
    from skydive.protocol.ir import ActionStep

EVENTS_FILE = "events.jsonl"
FRAMES_DIR = "frames"
REPLAY_FILE = "replay.html"
RECORD_FORMAT_VERSION = 1

_POINT_ACTIONS = {
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "move",
    "select",
    "click_and_type",
    "zoom_click",
    "zoom_double_click",
    "zoom_right_click",
}
_TEXT_ACTIONS = {"type", "key", "hotkey"}
_FRAME_PATH_RE = re.compile(r"^frames/[A-Za-z0-9_.-]+\.jpg$")


# ---------------------------------------------------------------------------
# Shared action description (used by the recorder and the live overlay)
# ---------------------------------------------------------------------------


def classify_outcome(
    action_type: Optional[str],
    guard_status: Optional[str],
    dispatched: bool,
    dry_run: bool,
    execution_error: Optional[str] = None,
) -> Optional[str]:
    """Map one tick's dispatch facts to an overlay/replay outcome label.

    Returns ``None`` (no action emitted), ``"terminate"``, ``"executed"``, ``"dry_run"``
    (guard approved, would have been dispatched), ``"declined"`` (user declined a
    risky action), ``"error"`` (dispatch raised) or ``"blocked"`` (guard rejected,
    or the safety monitor stopped the session before dispatch).
    """
    if not action_type:
        # An action the model emitted but that was cut off or unparseable never ran.
        return "blocked" if guard_status == "rejected: invalid_action" else None
    if action_type == "terminate":
        return "terminate"
    if action_type == "refuse":
        return "refuse"
    if action_type == "zoom":
        return "zoom"
    if guard_status == "declined_risky":
        return "declined"
    if dispatched:
        return "executed"
    if execution_error and str(execution_error).startswith("blocked"):
        return "blocked"  # e.g. console auto-pause / point under the console window
    if execution_error:
        return "error"
    if dry_run and guard_status == "dispatched":
        return "dry_run"
    return "blocked"


def describe_action(
    action: Optional["ActionStep"],
    display: Optional["DisplayInfo"],
    *,
    frame_size: Optional[Tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Geometry + label for one parsed action: normalized, logical-point and frame-pixel coords."""
    if action is None:
        return None
    atype = str(action.action_type)
    if atype in ("drag",):
        kind = "drag"
    elif atype == "scroll":
        kind = "scroll"
    elif atype == "zoom":
        kind = "zoom"
    elif atype in _POINT_ACTIONS:
        kind = "point"
    elif atype in _TEXT_ACTIONS:
        kind = "text"
    else:
        kind = "other"

    params = dict(action.params or {})
    label = ""
    if atype in ("type", "click_and_type"):
        label = str(params.get("text", ""))
    elif atype == "key":
        label = str(params.get("key", ""))
    elif atype == "hotkey":
        keys = params.get("keys", [])
        label = "+".join(str(k) for k in keys) if isinstance(keys, (list, tuple)) else str(keys)
    elif atype == "select":
        label = str(params.get("value", params.get("text", "")))
    elif atype == "scroll":
        label = f"dx={params.get('dx', 0)} dy={params.get('dy', params.get('amount', -300))}"
    elif atype == "terminate":
        label = str(params.get("status", "success"))
    elif atype == "refuse":
        label = str(params.get("reason", "refused"))
    elif atype == "zoom" and action.bbox is not None:
        x1, y1, x2, y2 = [int(round(v * 1000.0)) for v in action.bbox]
        label = f"({x1},{y1},{x2},{y2})"

    out: Dict[str, Any] = {"type": atype, "kind": kind, "label": label, "params": params}
    if action.x is not None and action.y is not None:
        out["norm"] = [float(action.x), float(action.y)]
        if display is not None:
            out["logical_point"] = list(display.norm_to_logical_point(action.x, action.y))
        if frame_size is not None:
            out["frame_point"] = [float(action.x) * frame_size[0], float(action.y) * frame_size[1]]
    if action.end_x is not None and action.end_y is not None:
        out["norm_end"] = [float(action.end_x), float(action.end_y)]
        if display is not None:
            out["logical_end_point"] = list(display.norm_to_logical_point(action.end_x, action.end_y))
        if frame_size is not None:
            out["frame_end_point"] = [float(action.end_x) * frame_size[0], float(action.end_y) * frame_size[1]]
    if action.bbox is not None:
        out["norm_bbox"] = [float(v) for v in action.bbox]
        if display is not None:
            x1, y1 = display.norm_to_logical_point(action.bbox[0], action.bbox[1])
            x2, y2 = display.norm_to_logical_point(action.bbox[2], action.bbox[3])
            out["logical_bbox"] = [float(x1), float(y1), float(x2), float(y2)]
        if frame_size is not None:
            out["frame_bbox"] = [float(action.bbox[0]) * frame_size[0], float(action.bbox[1]) * frame_size[1],
                                 float(action.bbox[2]) * frame_size[0], float(action.bbox[3]) * frame_size[1]]
    if params.get("mapped_from"):
        # zoom_*click(u, v) chosen on a zoom crop, already remapped to global coordinates
        out["after_zoom"] = True
        zb = params.get("zoom_bbox")
        if isinstance(zb, (list, tuple)) and len(zb) == 4:
            out["zoom_bbox"] = [float(v) for v in zb]
    if atype == "scroll":
        try:
            out["scroll"] = [
                float(params.get("dx", 0) or 0),
                float(params.get("dy", params.get("amount", -300)) or 0),
            ]
        except (TypeError, ValueError):
            out["scroll"] = [0.0, 0.0]
    return out


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _round(v: Optional[float], nd: int = 2) -> Optional[float]:
    return None if v is None else round(float(v), nd)


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


class SessionRecorder:
    """:class:`MacDesktopAgent` observer that writes a replayable run directory.

    Refuses to write into a directory that already holds a recording. Identical
    consecutive frames are stored once and referenced by later ticks.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        jpeg_quality: int = 80,
        max_frame_width: Optional[int] = None,
        build_replay_on_end: bool = True,
        log_fn: Optional[Any] = None,
    ) -> None:
        self.run_dir = Path(run_dir).expanduser()
        self.jpeg_quality = int(jpeg_quality)
        self.max_frame_width = int(max_frame_width) if max_frame_width else None
        self.build_replay_on_end = bool(build_replay_on_end)
        self._log = log_fn
        existing = self.run_dir / EVENTS_FILE
        if existing.exists() and existing.stat().st_size > 0:
            raise FileExistsError(
                f"{self.run_dir} already contains a recording ({EVENTS_FILE}); choose a new --record directory."
            )
        (self.run_dir / FRAMES_DIR).mkdir(parents=True, exist_ok=True)
        self._fh = open(self.run_dir / EVENTS_FILE, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._last_frame_digest: Optional[str] = None
        self._last_frame_path: Optional[str] = None
        self._zoom_crops = 0
        self.ticks_written = 0
        self.closed = False

    # -- low level -----------------------------------------------------------

    def _write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            if self.closed:
                return
            self._fh.write(line + "\n")
            self._fh.flush()

    def _save_frame(self, tick: int, frame: Any) -> Tuple[Optional[str], Optional[List[int]]]:
        if frame is None:
            return None, None
        img = frame.convert("RGB") if getattr(frame, "mode", "RGB") != "RGB" else frame
        model_size = [int(img.size[0]), int(img.size[1])]
        digest = hashlib.blake2b(img.tobytes(), digest_size=16).hexdigest()
        if digest == self._last_frame_digest and self._last_frame_path is not None:
            return self._last_frame_path, model_size
        if self.max_frame_width and img.size[0] > self.max_frame_width:
            scale = self.max_frame_width / float(img.size[0])
            img = img.resize((self.max_frame_width, max(1, int(round(img.size[1] * scale)))))
        rel = f"{FRAMES_DIR}/{tick:06d}.jpg"
        img.save(self.run_dir / rel, format="JPEG", quality=self.jpeg_quality)
        self._last_frame_digest = digest
        self._last_frame_path = rel
        return rel, model_size

    def _save_zoom_crop(self, tick: int, crop: Any) -> Tuple[Optional[str], Optional[List[int]]]:
        """Save the high-res zoom crop the model saw (own file; never replaces the tick's frame)."""
        if crop is None:
            return None, None
        img = crop.convert("RGB") if getattr(crop, "mode", "RGB") != "RGB" else crop
        self._zoom_crops += 1
        rel = f"{FRAMES_DIR}/{tick:06d}-zoom{self._zoom_crops}.jpg"
        img.save(self.run_dir / rel, format="JPEG", quality=self.jpeg_quality)
        return rel, [int(img.size[0]), int(img.size[1])]

    # -- observer hooks ------------------------------------------------------

    def on_session_start(self, agent: "MacDesktopAgent", goal: str) -> None:
        cfg = agent.config
        capturer = getattr(agent, "_capturer", None)
        self._write(
            {
                "type": "session_start",
                "format_version": RECORD_FORMAT_VERSION,
                "wall_time": _utc_now(),
                "goal": goal,
                "backend": cfg.backend,
                "backend_class": type(getattr(agent.backend, "wrapped_backend", agent.backend)).__name__,
                "session_mode": cfg.mode,
                "dry_run": bool(cfg.dry_run),
                "fps": cfg.fps,
                "target_size": list(cfg.target_size) if cfg.target_size is not None else None,
                "capture_backend": getattr(capturer, "backend", None),
                "display": agent.display.to_dict(),
            }
        )

    def on_user_input(self, text: str, timestamp_s: float) -> None:
        self._write({"type": "user_input", "wall_time": _utc_now(), "t": _round(timestamp_s, 3), "text": text})

    def on_tick(self, event: "TickEvent") -> None:
        tel = event.telemetry
        turn = event.turn
        frame_rel, model_size = self._save_frame(tel.tick, event.frame)
        action = describe_action(
            turn.action,
            event.display,
            frame_size=tuple(model_size) if model_size else None,  # type: ignore[arg-type]
        )
        exec_res = event.execution
        if exec_res is not None and action is not None:
            if exec_res.logical_point is not None:
                action["logical_point"] = list(exec_res.logical_point)
            if exec_res.logical_end_point is not None:
                action["logical_end_point"] = list(exec_res.logical_end_point)
        guard = event.guard
        outcome = classify_outcome(
            turn.action.action_type if turn.action is not None else None,
            tel.guard_status,
            tel.dispatched,
            tel.dry_run,
            exec_res.error if exec_res is not None else None,
        )
        record: Dict[str, Any] = {
            "type": "tick",
            "wall_time": _utc_now(),
            "tick": tel.tick,
            "t": _round(tel.timestamp_s, 3),
            "mode": tel.mode,
            "stop_reason": tel.stop_reason,
            "think": tel.think,
            "text": tel.text,
            "raw_text": turn.raw_text,
            "action_text": tel.action_text,
            "action_seq": (getattr(turn, "action_seq", None) or tel.tick + 1) if turn.action else None,
            "action_parse_failed": bool(tel.action_text and turn.action is None),
            "action": action,
            "outcome": outcome,
            "guard_status": tel.guard_status,
            "guard": (
                {
                    "ack_id": guard.ack_id,
                    "status": guard.status,
                    "dispatched": guard.dispatched,
                    "max_target_cos_dist": _round(guard.max_target_cos_dist, 5),
                }
                if guard is not None
                else None
            ),
            "dispatched": tel.dispatched,
            "dry_run": tel.dry_run,
            "execution_error": exec_res.error if exec_res is not None else None,
            "kv_len": tel.kv_len,
            "decode_ms": _round(tel.decode_ms),
            "compacted": tel.compacted,
            "compaction_ms": _round(getattr(turn, "compaction_ms", 0.0)),
            "vis_tokens_fed": turn.vis_tokens_fed,
            "vis_tokens_dense": turn.vis_tokens_dense,
            "next_wait_sec": _round(tel.next_wait_sec, 3),
            "timings_ms": {k: _round(v) for k, v in (event.timings_ms or {}).items()},
            "frame": frame_rel,
            "frame_size": model_size,
        }
        if getattr(event, "verification", None):
            record["verification"] = event.verification
        zbbox = getattr(event, "zoom_bbox", None)
        zcrop = getattr(event, "zoom_crop", None)
        if zbbox is not None or zcrop is not None:
            crop_rel, crop_size = self._save_zoom_crop(tel.tick, zcrop)
            record["zoom_view"] = {
                "bbox": [float(v) for v in zbbox] if zbbox is not None else None,
                "crop": crop_rel,
                "crop_size": crop_size,
            }
        self._write(record)
        self.ticks_written += 1

    def on_session_end(self, history: Sequence["TickTelemetry"], reason: str) -> None:
        self._write({"type": "session_end", "wall_time": _utc_now(), "reason": reason, "ticks": len(history)})
        self.close()
        if self.build_replay_on_end:
            try:
                out = build_replay(self.run_dir)
                if self._log is not None:
                    self._log(f"[record] replay written to {out}")
            except Exception as exc:  # pragma: no cover - best effort
                if self._log is not None:
                    self._log(f"[record] failed to build replay: {exc!r}")

    def close(self) -> None:
        with self._lock:
            if not self.closed:
                self.closed = True
                self._fh.close()


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def load_events(run_dir: str | Path) -> List[Dict[str, Any]]:
    """Read ``events.jsonl``, skipping a truncated/corrupt trailing line (crash-safe)."""
    path = Path(run_dir) / EVENTS_FILE
    events: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("type"), str):
                events.append(obj)
    return events


def _json_for_script(data: Any) -> str:
    # Escape '<', '>' and '&' so model text can never close the <script> element.
    return (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def build_replay(
    run_dir: str | Path,
    *,
    output: Optional[str | Path] = None,
    embed_frames: bool = False,
) -> Path:
    """Write a self-contained ``replay.html`` for ``run_dir`` and return its path.

    Frames are referenced relatively (``frames/…``) so the HTML must stay next to
    them, unless ``embed_frames=True`` inlines them as base64 data URIs.
    """
    run_path = Path(run_dir).expanduser()
    events = load_events(run_path)
    session: Dict[str, Any] = {}
    ticks: List[Dict[str, Any]] = []
    inputs: List[Dict[str, Any]] = []
    end: Optional[Dict[str, Any]] = None
    frames: Dict[str, str] = {}
    for ev in events:
        etype = ev.get("type")
        if etype == "session_start" and not session:
            session = ev
        elif etype == "user_input":
            inputs.append(ev)
        elif etype == "session_end":
            end = ev
        elif etype == "tick":
            frame = ev.get("frame")
            if not (isinstance(frame, str) and _FRAME_PATH_RE.match(frame)):
                ev["frame"] = None
            elif embed_frames and frame not in frames:
                fp = run_path / frame
                if fp.is_file():
                    frames[frame] = "data:image/jpeg;base64," + base64.b64encode(fp.read_bytes()).decode("ascii")
                else:
                    ev["frame"] = None
            zv = ev.get("zoom_view")
            if isinstance(zv, dict):
                crop = zv.get("crop")
                if not (isinstance(crop, str) and _FRAME_PATH_RE.match(crop)):
                    zv["crop"] = None
                elif embed_frames and crop not in frames:
                    cp = run_path / crop
                    if cp.is_file():
                        frames[crop] = "data:image/jpeg;base64," + base64.b64encode(cp.read_bytes()).decode("ascii")
                    else:
                        zv["crop"] = None
            elif zv is not None:
                ev["zoom_view"] = None
            ticks.append(ev)
    data = {
        "session": session,
        "ticks": ticks,
        "inputs": inputs,
        "end": end,
        "frames": frames,
        "run_dir": str(run_path),
    }
    html = _REPLAY_TEMPLATE.replace("/*__DATA__*/", _json_for_script(data))
    out = Path(output).expanduser() if output else run_path / REPLAY_FILE
    out.write_text(html, encoding="utf-8")
    return out


_REPLAY_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SkyDuplex replay</title>
<style>
:root {
  --bg:#111418; --panel:#1a1f26; --panel2:#222831; --fg:#e6e9ee; --muted:#8a94a3; --line:#2d3440;
  --act:#3ccf6e; --say:#36c2e0; --think:#b39ddb; --wait:#d7b54a; --sleep:#6c8fbf; --text:#c9ced6; --note:#e0a3c8;
  --executed:#3ccf6e; --dry:#ffb800; --blocked:#ff4d4d; --declined:#ff7a45; --terminate:#b388ff; --error:#ff4d4d; --refuse:#ff9459; --zoom:#5ad9fa;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
header { padding:10px 16px; border-bottom:1px solid var(--line); display:flex; gap:16px; flex-wrap:wrap; align-items:baseline; }
header h1 { font-size:15px; margin:0; }
header .goal { color:var(--fg); font-weight:600; }
.meta { color:var(--muted); }
main { display:grid; grid-template-columns:minmax(0,1fr) 420px; gap:12px; padding:12px 16px; }
@media (max-width: 1100px) { main { grid-template-columns:minmax(0,1fr); } }
.stage { position:relative; background:#000; border:1px solid var(--line); border-radius:6px; overflow:hidden; }
.stage img, .stage canvas { display:block; width:100%; height:auto; }
.stage canvas { position:absolute; inset:0; height:100%; }
.refuse { background:rgba(255,148,89,.14); border:1px solid var(--refuse); color:var(--fg); border-radius:6px; padding:8px 10px; margin:0 0 8px; font-weight:600; }
.zoomimg { display:block; max-width:100%; border:1px solid var(--zoom); border-radius:6px; margin:4px 0 8px; cursor:zoom-in; }
.stage canvas { cursor:default; }
.stage .noframe { padding:80px 0; text-align:center; color:var(--muted); }
.controls { display:flex; gap:8px; align-items:center; margin:10px 0 6px; flex-wrap:wrap; }
.controls input[type=range] { flex:1; min-width:200px; }
button, select { background:var(--panel2); color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:4px 10px; font:inherit; cursor:pointer; }
button:hover { border-color:var(--muted); }
.filters { display:flex; gap:12px; flex-wrap:wrap; color:var(--muted); margin-bottom:6px; }
.filters label { cursor:pointer; user-select:none; }
#strip { display:flex; height:22px; gap:1px; background:var(--panel); border:1px solid var(--line); border-radius:4px; padding:2px; overflow:hidden; }
#strip div { flex:1 1 0; min-width:1px; border-radius:1px; cursor:pointer; opacity:.55; position:relative; }
#strip div.on { opacity:1; }
#strip div.cur { outline:2px solid #fff; z-index:1; }
#strip div.blk::after { content:""; position:absolute; left:0; right:0; bottom:0; height:4px; background:var(--blocked); }
#strip div.off { opacity:.12; }
aside { display:flex; flex-direction:column; gap:10px; min-width:0; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px 12px; }
.card h2 { font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 6px; }
pre { white-space:pre-wrap; word-break:break-word; margin:0; font:12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; }
.badge { display:inline-block; padding:1px 8px; border-radius:10px; font-size:11px; font-weight:600; color:#111; }
table.kv { width:100%; border-collapse:collapse; font-size:12px; }
table.kv td { padding:2px 0; vertical-align:top; }
table.kv td:first-child { color:var(--muted); width:42%; }
details summary { cursor:pointer; color:var(--muted); }
.mode { font-weight:700; text-transform:uppercase; }
.legend { display:flex; gap:10px; flex-wrap:wrap; color:var(--muted); font-size:11px; }
.legend span::before { content:""; display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:4px; background:var(--c); vertical-align:middle; }
.input { color:var(--say); }
</style>
</head>
<body>
<header>
  <h1>SkyDuplex replay</h1>
  <span class="goal" id="goal"></span>
  <span class="meta" id="meta"></span>
</header>
<main>
  <section>
    <div class="stage" id="stage"><img id="frame" alt=""><canvas id="overlay"></canvas><div class="noframe" id="noframe" hidden>no frame recorded for this tick</div></div>
    <div class="controls">
      <button id="prev" title="Previous (←)">◀</button>
      <button id="play" title="Play/pause (space)">▶ play</button>
      <button id="next" title="Next (→)">▶</button>
      <select id="speed" title="Playback speed">
        <option value="0">real time</option>
        <option value="1000">1 tick/s</option>
        <option value="333" selected>3 ticks/s</option>
        <option value="100">10 ticks/s</option>
      </select>
      <input type="range" id="scrub" min="0" max="0" value="0">
      <span id="pos" class="meta"></span>
    </div>
    <div class="filters" id="filters"></div>
    <div id="strip"></div>
    <div class="legend" style="margin-top:6px">
      <span style="--c:var(--executed)">executed</span>
      <span style="--c:var(--dry)">dry-run (would act)</span>
      <span style="--c:var(--blocked)">guard-blocked</span>
      <span style="--c:var(--declined)">declined</span>
      <span style="--c:var(--terminate)">terminate</span>
    </div>
  </section>
  <aside>
    <div class="card"><h2>Tick</h2><div id="tickhead"></div></div>
    <div class="card"><h2>Action</h2><div id="action"></div></div>
    <div class="card"><h2>Model output</h2><div id="output"></div></div>
    <div class="card"><h2>Timing</h2><table class="kv" id="timing"></table></div>
  </aside>
</main>
<script type="application/json" id="data">/*__DATA__*/</script>
<script>
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("data").textContent);
  const S = D.session || {}, T = D.ticks || [], INPUTS = D.inputs || [];
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const MODES = ["act", "say", "think", "wait", "sleep", "text", "note"];
  const OUTCOME_VAR = { executed: "--executed", dry_run: "--dry", blocked: "--blocked", declined: "--declined", terminate: "--terminate", error: "--error", refuse: "--refuse", zoom: "--zoom" };
  const OUTCOME_LABEL = { executed: "executed", dry_run: "dry-run: would have acted", blocked: "guard-blocked", declined: "declined (risky)", terminate: "terminate", error: "dispatch error", refuse: "refused", zoom: "zoom" };
  const $ = (id) => document.getElementById(id);
  const el = (tag, props, kids) => { const e = document.createElement(tag); if (props) Object.assign(e, props); (kids || []).forEach((k) => e.append(k)); return e; };
  const modeColor = (m) => css("--" + (MODES.includes(m) ? m : "text"));

  // Header (textContent only: everything below is untrusted model / user text)
  $("goal").textContent = S.goal ? "Goal: " + S.goal : "";
  const nModes = {}; T.forEach((t) => { nModes[t.mode] = (nModes[t.mode] || 0) + 1; });
  const disp = S.display || {};
  $("meta").textContent = [
    S.backend ? "backend " + S.backend + (S.backend_class ? " (" + S.backend_class + ")" : "") : null,
    S.dry_run === undefined ? null : (S.dry_run ? "DRY-RUN" : "EXECUTE"),
    disp.width_pt ? "display " + disp.width_pt + "×" + disp.height_pt + "pt" : null,
    S.wall_time ? "started " + S.wall_time : null,
    T.length + " ticks (" + Object.entries(nModes).map(([k, v]) => k + " " + v).join(", ") + ")",
    D.end ? "ended: " + D.end.reason : "no session_end (crashed or still running?)",
  ].filter(Boolean).join(" · ");

  // Filters
  const filt = {}; const fbox = $("filters");
  MODES.forEach((m) => { if (nModes[m]) filt[m] = true; });
  Object.keys(nModes).forEach((m) => { if (!(m in filt)) filt[m] = true; });
  const extra = { onlyAction: false, onlyBlocked: false };
  Object.keys(filt).forEach((m) => {
    const cb = el("input", { type: "checkbox", checked: true });
    cb.addEventListener("change", () => { filt[m] = cb.checked; refilter(); });
    const lab = el("label", {}, [cb, " " + m + " (" + nModes[m] + ")"]); lab.style.color = modeColor(m); fbox.append(lab);
  });
  [["onlyAction", "only ticks with an action"], ["onlyBlocked", "only blocked / declined"]].forEach(([k, txt]) => {
    const cb = el("input", { type: "checkbox" });
    cb.addEventListener("change", () => { extra[k] = cb.checked; refilter(); });
    fbox.append(el("label", {}, [cb, " " + txt]));
  });

  // Timeline strip
  const strip = $("strip"); const cells = [];
  T.forEach((t, i) => {
    const c = el("div"); c.style.background = modeColor(t.mode);
    c.title = "#" + t.tick + " " + t.mode + (t.action_text ? " " + t.action_text : "");
    if (t.outcome === "blocked" || t.outcome === "declined" || t.outcome === "error") c.classList.add("blk");
    c.addEventListener("click", () => { if (!visible(t)) return; show(view.indexOf(i)); });
    strip.append(c); cells.push(c);
  });

  let view = [], cur = 0, timer = null;
  function visible(t) {
    if (filt[t.mode] === false) return false;
    if (extra.onlyAction && !t.action) return false;
    if (extra.onlyBlocked && !["blocked", "declined", "error"].includes(t.outcome)) return false;
    return true;
  }
  function refilter() {
    const curTick = view.length ? view[cur] : 0;
    view = []; T.forEach((t, i) => { const v = visible(t); cells[i].classList.toggle("off", !v); if (v) view.push(i); });
    $("scrub").max = Math.max(0, view.length - 1);
    let k = view.findIndex((i) => i >= curTick); if (k < 0) k = view.length - 1;
    show(Math.max(0, k));
  }

  // Frame + marker
  const img = $("frame"), cvs = $("overlay");
  img.addEventListener("load", draw);
  cvs.addEventListener("click", () => {
    const t = view.length ? T[view[cur]] : null;
    if (t && t.zoom_view && t.zoom_view.crop) window.open(D.frames[t.zoom_view.crop] || t.zoom_view.crop, "_blank");
  });
  window.addEventListener("resize", draw);
  function frameSrc(t) { if (!t.frame) return null; return D.frames[t.frame] || t.frame; }
  function draw() {
    const t = view.length ? T[view[cur]] : null;
    const w = img.clientWidth, h = img.clientHeight; if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    cvs.width = w * dpr; cvs.height = h * dpr; cvs.style.width = w + "px"; cvs.style.height = h + "px";
    const g = cvs.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    if (t && t.zoom_view && t.zoom_view.bbox) {  // follow-up turn: the model is looking at this region, zoomed
      const [x1, y1, x2, y2] = t.zoom_view.bbox; const zc = css("--zoom");
      g.lineWidth = 2.5; g.strokeStyle = zc; g.setLineDash([8, 5]);
      g.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h); g.setLineDash([]);
      pill(g, "🔍 zoomed view (click to open)", x1 * w, Math.max(4, y1 * h - 28), zc, w);
    }
    if (!t || !t.action) return;
    const a = t.action; const col = css(OUTCOME_VAR[t.outcome] || "--text");
    const P = (n) => [n[0] * w, n[1] * h];
    g.lineWidth = 2.5; g.strokeStyle = col; g.fillStyle = col;
    g.setLineDash(t.outcome === "dry_run" ? [6, 4] : []);
    if (a.norm_bbox) { const [x1, y1, x2, y2] = a.norm_bbox; g.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h); }
    let anchor = a.norm ? P(a.norm) : [w / 2, 40];
    if (a.kind === "zoom" && a.norm_bbox) {  // a zoom request: the region box above is the marker
      pill(g, "🔍 zoom " + (a.label || ""), a.norm_bbox[0] * w, Math.max(4, a.norm_bbox[1] * h - 28), col, w);
      return;
    }
    if (a.type === "refuse") {
      const txt = "refused: " + (a.label || "");
      pill(g, txt.length > 90 ? txt.slice(0, 89) + "…" : txt, w / 2 - 160, 16, col, w);
      return;
    }
    if (a.norm) {
      const [x, y] = anchor;
      g.beginPath(); g.arc(x, y, 14, 0, Math.PI * 2); g.stroke();
      g.setLineDash([]);
      g.beginPath(); g.moveTo(x - 24, y); g.lineTo(x - 6, y); g.moveTo(x + 6, y); g.lineTo(x + 24, y);
      g.moveTo(x, y - 24); g.lineTo(x, y - 6); g.moveTo(x, y + 6); g.lineTo(x, y + 24); g.stroke();
      g.beginPath(); g.arc(x, y, 2.5, 0, Math.PI * 2); g.fill();
      if (t.outcome === "blocked" || t.outcome === "declined" || t.outcome === "error") {
        g.lineWidth = 3; g.beginPath(); g.moveTo(x - 10, y - 10); g.lineTo(x + 10, y + 10); g.moveTo(x + 10, y - 10); g.lineTo(x - 10, y + 10); g.stroke();
      }
    }
    if (a.norm && a.norm_end) arrow(g, anchor, P(a.norm_end));
    if (a.kind === "scroll" && a.norm && a.scroll) {
      const [dx, dy] = a.scroll; const len = Math.hypot(dx, dy) || 1; const L = 60;
      // Quartz wheel convention: positive dy scrolls content up (wheel up), negative scrolls down.
      arrow(g, anchor, [anchor[0] - dx / len * L, anchor[1] - dy / len * L]);
    }
    const lbl = (a.type || "") + (a.label ? "  " + a.label : "") + (a.after_zoom ? "  · after zoom" : "");
    pill(g, lbl.length > 80 ? lbl.slice(0, 79) + "…" : lbl, anchor[0] + 20, anchor[1] - 30, col, w);
  }
  function arrow(g, [x0, y0], [x1, y1]) {
    g.setLineDash([]); g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    const ang = Math.atan2(y1 - y0, x1 - x0), s = 12;
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 - s * Math.cos(ang - 0.4), y1 - s * Math.sin(ang - 0.4));
    g.lineTo(x1 - s * Math.cos(ang + 0.4), y1 - s * Math.sin(ang + 0.4)); g.closePath(); g.fill();
    g.beginPath(); g.arc(x1, y1, 5, 0, Math.PI * 2); g.stroke();
  }
  function pill(g, text, x, y, col, w) {
    g.font = "600 12px -apple-system, sans-serif"; const tw = g.measureText(text).width + 14;
    if (x + tw > w - 4) x = Math.max(4, w - 4 - tw); if (y < 4) y = 4;
    g.setLineDash([]); g.fillStyle = "rgba(0,0,0,.78)"; g.strokeStyle = col; g.lineWidth = 1.5;
    g.beginPath(); g.roundRect ? g.roundRect(x, y, tw, 22, 11) : g.rect(x, y, tw, 22); g.fill(); g.stroke();
    g.fillStyle = "#fff"; g.fillText(text, x + 7, y + 15);
  }

  // Side panels
  function kvRows(tbl, rows) {
    tbl.replaceChildren(...rows.filter((r) => r[1] !== undefined && r[1] !== null && r[1] !== "").map(([k, v]) => el("tr", {}, [el("td", { textContent: k }), el("td", { textContent: String(v) })])));
  }
  const fmtPt = (p) => p ? "(" + p.map((v) => v.toFixed(1)).join(", ") + ")" : null;
  function show(k) {
    if (!view.length) { $("pos").textContent = "no ticks match the filters"; img.removeAttribute("src"); draw(); return; }
    cur = Math.min(Math.max(0, k), view.length - 1); const i = view[cur]; const t = T[i];
    $("scrub").value = cur; $("pos").textContent = (cur + 1) + " / " + view.length + "  (tick #" + t.tick + ", t=" + (t.t ?? 0).toFixed(1) + "s)";
    cells.forEach((c) => c.classList.remove("cur")); cells[i].classList.add("cur");
    const src = frameSrc(t);
    $("noframe").hidden = !!src; img.hidden = !src;
    if (src) { if (img.getAttribute("src") !== src) img.src = src; else draw(); } else draw();

    const head = $("tickhead"); head.replaceChildren();
    const m = el("span", { className: "mode", textContent: t.mode }); m.style.color = modeColor(t.mode);
    head.append(m, el("span", { className: "meta", textContent: "  #" + t.tick + "  t=" + (t.t ?? 0).toFixed(2) + "s  " + (t.wall_time || "") + "  stop=" + (t.stop_reason || "") }));
    const prevT = cur > 0 ? T[view[cur - 1]].t : -Infinity;
    INPUTS.filter((u) => u.t !== undefined && u.t > prevT && u.t <= t.t).forEach((u) => head.append(el("div", { className: "input", textContent: "user @" + u.t + "s: " + u.text })));

    const act = $("action"); act.replaceChildren();
    if (t.outcome === "refuse") {
      const r = el("div", { className: "refuse", textContent: "Model refused: " + ((t.action && t.action.label) || "") });
      act.append(r);
    }
    if (t.zoom_view) {
      const zv = t.zoom_view; const zsrc = zv.crop ? (D.frames[zv.crop] || zv.crop) : null;
      act.append(el("div", { className: "meta", textContent: "zoomed view the model saw" + (zv.bbox ? "  bbox " + zv.bbox.map((v) => Math.round(v * 1000)).join(",") : "") + (zv.crop_size ? "  (" + zv.crop_size.join("×") + ")" : "") }));
      if (zsrc) act.append(el("a", { href: zsrc, target: "_blank" }, [el("img", { src: zsrc, className: "zoomimg", alt: "zoom crop" })]));
    }
    if (t.action_text || t.action) {
      if (t.outcome) { const b = el("span", { className: "badge", textContent: OUTCOME_LABEL[t.outcome] || t.outcome }); b.style.background = css(OUTCOME_VAR[t.outcome] || "--text"); act.append(b, " "); }
      act.append(el("pre", { textContent: t.action_text || "" }));
      const tb = el("table", { className: "kv" }); const a = t.action || {};
      kvRows(tb, [
        ["action #", t.action_seq], ["type", a.type], ["label", a.label], ["normalized", a.norm ? a.norm.map((v) => v.toFixed(4)).join(", ") : null],
        ["screen point (pt)", fmtPt(a.logical_point)], ["screen end (pt)", fmtPt(a.logical_end_point)],
        ["frame point (px)", fmtPt(a.frame_point)], ["guard", t.guard_status], ["guard cos dist", t.guard ? t.guard.max_target_cos_dist : null],
        ["zoom region", a.norm_bbox ? a.norm_bbox.map((v) => Math.round(v * 1000)).join(", ") : null],
        ["mapped from", a.after_zoom ? (a.params && a.params.mapped_from) + " on zoom " + (a.zoom_bbox || []).map((v) => Math.round(v * 1000)).join(",") : null],
        ["dispatched", t.dispatched], ["dry run", t.dry_run], ["error", t.execution_error], ["parse failed", t.action_parse_failed ? "yes (action text not parseable)" : null],
      ]); act.append(tb);
    } else act.append(el("span", { className: "meta", textContent: "no action this tick" }));
    if (t.verification) {
      const v = t.verification, tb = el("table", { className: "kv" });
      const describe = (o) => o && [o.kind, o.current && "current " + o.current, o.target && "target " + o.target].filter(Boolean).join(" · ");
      kvRows(tb, [
        ["previous action #", v.source_action_seq], ["observation", describe(v.observation)],
        ["feedback sent", v.sent], ["full frame requested", v.force_keyframe],
        ["before input", describe(v.pre_input)], ["editor verified", v.editor_verified],
        ["input method", v.native?.method], ["focus method", v.native?.focus],
        ["mouse events posted", v.native?.mouse_posted?.join(" → ")],
        ["Spotlight input", v.native?.spotlight_query],
        ["text verified", v.native?.text_verified], ["text error", v.native?.text_error],
        ["draft verified", v.native?.draft_verified], ["after submit", v.native?.after_submit],
        ["remote guard", v.guard?.remote_status],
        ["local target changed", v.guard?.local_changed], ["local block", v.guard?.local_block],
        ["changed pixels", v.guard?.changed_pixels], ["frame interval (ms)", v.guard?.frame_interval_ms],
        ["extra samples", v.settle_samples], ["target stable", v.target_stable],
        ["blocked", v.blocked], ["failure", v.failure],
      ]);
      act.append(tb);
    }

    const out = $("output"); out.replaceChildren();
    if (t.think) out.append(el("div", { className: "meta", textContent: "think" }), el("pre", { textContent: t.think }));
    if (t.text && t.mode !== "act") out.append(el("div", { className: "meta", textContent: t.mode }), el("pre", { textContent: t.text }));
    if (!t.think && !(t.text && t.mode !== "act")) out.append(el("span", { className: "meta", textContent: t.mode === "wait" ? "<|wait|> (next wait " + t.next_wait_sec + "s)" : "(no text)" }));
    const det = el("details", {}, [el("summary", { textContent: "raw model output" }), el("pre", { textContent: t.raw_text || "" })]); out.append(det);

    const tm = t.timings_ms || {};
    kvRows($("timing"), [
      ["decode (backend)", t.decode_ms != null ? t.decode_ms + " ms" : null], ["capture", tm.capture_ms != null ? tm.capture_ms + " ms" : null],
      ["step_frame wall", tm.step_ms != null ? tm.step_ms + " ms" : null], ["fresh-frame guard", tm.guard_ms != null ? tm.guard_ms + " ms" : null],
      ["dispatch", tm.dispatch_ms != null ? tm.dispatch_ms + " ms" : null], ["tick total", tm.total_ms != null ? tm.total_ms + " ms" : null],
      ["kv length", t.kv_len], ["vision tokens fed / dense", t.vis_tokens_fed != null ? t.vis_tokens_fed + " / " + t.vis_tokens_dense : null],
      ["compacted", t.compacted ? "yes (" + t.compaction_ms + " ms)" : "no"], ["next wait", t.next_wait_sec != null ? t.next_wait_sec + " s" : null],
    ]);
  }

  // Controls
  $("scrub").addEventListener("input", (e) => show(+e.target.value));
  $("prev").addEventListener("click", () => show(cur - 1));
  $("next").addEventListener("click", () => show(cur + 1));
  function stop() { clearTimeout(timer); timer = null; $("play").textContent = "▶ play"; }
  function step() {
    if (cur >= view.length - 1) { stop(); return; }
    const sp = +$("speed").value; let dt = sp;
    if (!sp) { const a = T[view[cur]].t || 0, b = T[view[cur + 1]].t || 0; dt = Math.min(5000, Math.max(50, (b - a) * 1000)); }
    timer = setTimeout(() => { show(cur + 1); step(); }, dt);
  }
  $("play").addEventListener("click", () => { if (timer) stop(); else { if (cur >= view.length - 1) show(0); $("play").textContent = "❚❚ pause"; step(); } });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
    if (e.key === "ArrowLeft") { show(cur - 1); e.preventDefault(); }
    else if (e.key === "ArrowRight") { show(cur + 1); e.preventDefault(); }
    else if (e.key === " ") { $("play").click(); e.preventDefault(); }
  });
  refilter();
  // Deep link: replay.html#tick=42
  const mh = /tick=(\d+)/.exec(location.hash || "");
  if (mh) { const k = view.findIndex((i) => T[i].tick === +mh[1]); if (k >= 0) show(k); }
})();
</script>
</body>
</html>
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m skydive.mac.recorder RUN_DIR [--open] [--embed-frames] [-o OUT]``."""
    parser = argparse.ArgumentParser(prog="skyduplex-mac-replay", description="Build an offline HTML replay for a recorded run.")
    parser.add_argument("run_dir", help="Run directory written by `skyduplex mac --record DIR`.")
    parser.add_argument("-o", "--output", default=None, help="Output HTML path (default: RUN_DIR/replay.html).")
    parser.add_argument("--embed-frames", action="store_true", help="Inline frames as base64 so the HTML is a single portable file.")
    parser.add_argument("--open", action="store_true", help="Open the replay in the default browser.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = build_replay(args.run_dir, output=args.output, embed_frames=args.embed_frames)
    print(out)
    if args.open:
        open_in_browser(out)
    return 0


def open_in_browser(path: str | Path) -> None:
    import webbrowser

    webbrowser.open(Path(path).resolve().as_uri())


__all__ = [
    "SessionRecorder",
    "build_replay",
    "classify_outcome",
    "describe_action",
    "load_events",
    "main",
    "open_in_browser",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
