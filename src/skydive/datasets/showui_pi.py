"""Priority 1 — ShowUI-pi-data (Bucket 4 smoke, research_only/bucket4_showui/).

Reads ModelScope ``showlab/ShowUI-pi-data`` LeRobot v3.0 parquet shards
(embedded ``[576x1024x3]`` frames, 10 FPS) and converts continuous drag/GUI
episodes into:
  - Coordinate-Agnostic IR (normalized ``[0, 1]`` float coordinates, original
    pixel ``width`` / ``height``, action type & params, ``t_feasible_ms``,
    ``t_exec_ms``).
  - ``t_feasible``-retimed streaming sequences with exponential-backoff
    ``<|wait|>`` schedules for Phase 2 ``ms-swift`` smoke training.

Physical isolation: outputs strictly under ``research_only/bucket4_showui/``.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from .dedup import (
    DEFAULT_DATASET_ROOT,
    assert_isolated_path,
    make_wait_schedule_ms,
    smart_resize_128x32,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_SHOWUI_RAW_DIR = DEFAULT_DATASET_ROOT / "raw" / "showui_pi"
DEFAULT_SHOWUI_OUT_DIR = DEFAULT_DATASET_ROOT / "research_only" / "bucket4_showui"
DEFAULT_FPS = 10.0
DEFAULT_FRAME_SIZE = (1024, 576)  # (width, height) of embedded frames
DEFAULT_ACTION_ORIG_SIZE = (1920, 1080)  # verified across all 5 domains in chunk-000/001


@dataclass
class ShowUIStepIR:
    """Coordinate-Agnostic IR step produced from a ShowUI-pi continuous episode."""

    step_idx: int
    action_type: str
    norm_x: float
    norm_y: float
    norm_end_x: float | None
    norm_end_y: float | None
    width: int
    height: int
    resized_width: int
    resized_height: int
    t_start_ms: int
    t_end_ms: int
    t_feasible_ms: int
    t_exec_ms: int
    wait_ticks_ms: list[int]
    params: dict[str, Any]
    frame_indices: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_frame_to_array(raw: Any) -> np.ndarray | None:
    """Decode embedded LeRobot v3.0 frame (bytes dict, PIL, ndarray, or nested list)."""
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        arr = raw
    elif isinstance(raw, Image.Image):
        arr = np.asarray(raw.convert("RGB"))
    elif isinstance(raw, dict):
        if raw.get("bytes") is not None:
            with Image.open(io.BytesIO(raw["bytes"])) as im:
                arr = np.asarray(im.convert("RGB"))
        elif raw.get("array") is not None:
            arr = np.asarray(raw["array"])
        elif raw.get("path") and Path(raw["path"]).exists():
            with Image.open(raw["path"]) as im:
                arr = np.asarray(im.convert("RGB"))
        else:
            return None
    elif isinstance(raw, (bytes, bytearray)):
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("RGB"))
    elif isinstance(raw, list):
        arr = np.asarray(raw)
    else:
        return None

    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3:
        return None
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def _find_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    low_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    for col in columns:
        cl = col.lower()
        for cand in candidates:
            if cand.lower() in cl:
                return col
    return None


def _parse_action_vector(
    action: Any,
    *,
    action_format: str = "auto",
    orig_action_size: tuple[int, int] = DEFAULT_ACTION_ORIG_SIZE,
) -> tuple[float, float, float, str]:
    """Normalize ShowUI-pi action vector into ``(nx, ny, button_down, hint)``.

    Verified real ``showlab/ShowUI-pi-data`` LeRobot v3.0 schema (``meta/info.json``):
      - ``action`` = ``[btn, x, y]`` where ``btn`` in ``{0.0, 1.0}`` and ``(x, y)``
        are original screen pixel coordinates in ``1920x1080`` (while embedded
        ``observation.images.screen`` frames are downscaled to ``1024x576``).
    Also supports legacy synthetic/test layout ``[x, y, btn]`` when ``action_format="xy_btn"``
    or auto-detected (element 0 is float coord in (0, 1) or > 1.5).
    """
    if isinstance(action, Mapping):
        x = float(action.get("x", 0.5))
        y = float(action.get("y", 0.5))
        btn = float(action.get("btn", action.get("button", action.get("click", action.get("drag", 0.0)))))
        hint = str(action.get("action_type") or "")
        if max(abs(x), abs(y)) > 1.5:
            x /= float(orig_action_size[0])
            y /= float(orig_action_size[1])
        return _clamp01(x), _clamp01(y), btn, hint

    arr = np.asarray(action, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.5, 0.5, 0.0, ""

    is_btn_x_y = False
    if action_format == "btn_xy":
        is_btn_x_y = True
    elif action_format == "xy_btn":
        is_btn_x_y = False
    elif arr.size >= 3:
        # Auto-detect official ShowUI-pi [btn, x, y]: btn is exact 0/1 and x or y > 1.5.
        if arr[0] in (0.0, 1.0) and max(abs(arr[1]), abs(arr[2])) > 1.5:
            is_btn_x_y = True

    if is_btn_x_y:
        btn = float(arr[0])
        x = float(arr[1])
        y = float(arr[2])
    else:
        x = float(arr[0]) if arr.size >= 1 else 0.5
        y = float(arr[1]) if arr.size >= 2 else 0.5
        btn = float(arr[2]) if arr.size >= 3 else 0.0

    if max(abs(x), abs(y)) > 1.5:
        x = x / float(orig_action_size[0])
        y = y / float(orig_action_size[1])
    return _clamp01(x), _clamp01(y), btn, ""


def _clamp01(v: float) -> float:
    return float(max(0.0, min(1.0, v)))


def _compute_frame_diffs(frames: Sequence[np.ndarray]) -> list[float]:
    """Compute mean absolute RGB difference between consecutive frames."""
    if len(frames) <= 1:
        return [0.0] * len(frames)
    diffs = [0.0]
    for i in range(1, len(frames)):
        a = frames[i - 1].astype(np.float32)
        b = frames[i].astype(np.float32)
        if a.shape != b.shape:
            diffs.append(255.0)
        else:
            diffs.append(float(np.mean(np.abs(b - a))))
    return diffs


def _compute_t_feasible_ms(
    timestamps_ms: Sequence[int],
    frame_diffs: Sequence[float],
    seg_start_idx: int,
    causal_lower_bound_ms: int,
    *,
    fps: float = DEFAULT_FPS,
    stable_diff_threshold: float = 2.0,
) -> int:
    """Compute ``t_feasible = max(enable_edge, info_edge, causal_lower_bound) + 1 tick``."""
    tick_ms = int(round(1000.0 / max(1.0, fps)))
    enable_edge_ms = timestamps_ms[seg_start_idx]
    info_edge_ms = timestamps_ms[0]

    # Walk backwards from segment start (inclusive!) to find last significant
    # visual change (information edge) and when frame becomes stable (enable edge).
    if seg_start_idx > 0 and len(frame_diffs) > seg_start_idx:
        last_change_idx = 0
        for idx in range(seg_start_idx, -1, -1):
            if frame_diffs[idx] > stable_diff_threshold:
                last_change_idx = idx
                break
        info_edge_ms = timestamps_ms[last_change_idx]
        # Enable edge: first stable frame at/after last_change_idx.
        stable_idx = min(seg_start_idx, last_change_idx + 1)
        enable_edge_ms = timestamps_ms[stable_idx]

    return int(max(enable_edge_ms, info_edge_ms, causal_lower_bound_ms) + tick_ms)


def _segment_episode_actions(
    actions: Sequence[tuple[float, float, float, str]],
    timestamps_ms: Sequence[int],
    frame_diffs: Sequence[float],
    width: int,
    height: int,
    *,
    fps: float = DEFAULT_FPS,
    drag_distance_threshold: float = 0.015,
) -> list[ShowUIStepIR]:
    """Segment continuous 10 FPS cursor/button samples into atomic IR steps."""
    n = len(actions)
    if n == 0:
        return []
    resized_w, resized_h = smart_resize_128x32(width, height)
    steps: list[ShowUIStepIR] = []
    tick_ms = int(round(1000.0 / max(1.0, fps)))

    # Group contiguous button-down frames into drag (or click) segments.
    i = 0
    causal_lb = timestamps_ms[0]
    while i < n:
        x0, y0, btn0, hint0 = actions[i]
        is_down = btn0 > 0.5 or "drag" in hint0.lower() or "press" in hint0.lower()
        if not is_down:
            i += 1
            continue
        j = i
        while j + 1 < n:
            _, _, btn_n, hint_n = actions[j + 1]
            if btn_n > 0.5 or "drag" in hint_n.lower():
                j += 1
            else:
                break
        x1, y1, _, _ = actions[j]
        dist = float(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        action_type = "drag" if (j > i and dist >= drag_distance_threshold) else "click"
        t_start = int(timestamps_ms[i])
        t_end = int(timestamps_ms[j])
        t_feas = _compute_t_feasible_ms(
            timestamps_ms, frame_diffs, i, causal_lb, fps=fps
        )
        # Ensure t_exec is never earlier than t_feasible.
        t_exec = max(t_start, t_feas)
        wait_ticks = make_wait_schedule_ms(causal_lb, t_feas)

        # Subsample drag path waypoints (up to 16 points) in normalized [0, 1].
        frame_idxs = list(range(i, j + 1))
        if action_type == "drag":
            stride = max(1, len(frame_idxs) // 16)
            waypoints = [
                [round(actions[k][0], 5), round(actions[k][1], 5)]
                for k in frame_idxs[::stride]
            ]
            if waypoints[-1] != [round(x1, 5), round(y1, 5)]:
                waypoints.append([round(x1, 5), round(y1, 5)])
            params: dict[str, Any] = {
                "start": [round(x0, 5), round(y0, 5)],
                "end": [round(x1, 5), round(y1, 5)],
                "waypoints": waypoints,
                "duration_ms": max(tick_ms, t_end - t_start),
            }
            end_x: float | None = round(x1, 6)
            end_y: float | None = round(y1, 6)
        else:
            params = {"point": [round(x0, 5), round(y0, 5)], "button": "left"}
            end_x, end_y = None, None

        steps.append(
            ShowUIStepIR(
                step_idx=len(steps),
                action_type=action_type,
                norm_x=round(x0, 6),
                norm_y=round(y0, 6),
                norm_end_x=end_x,
                norm_end_y=end_y,
                width=width,
                height=height,
                resized_width=resized_w,
                resized_height=resized_h,
                t_start_ms=t_start,
                t_end_ms=t_end,
                t_feasible_ms=t_feas,
                t_exec_ms=t_exec,
                wait_ticks_ms=wait_ticks,
                params=params,
                frame_indices=frame_idxs,
            )
        )
        causal_lb = max(t_end + tick_ms, t_exec + tick_ms)
        i = j + 1

    # Fallback: if no button flag was set (some continuous-trajectory shards omit it),
    # treat the entire trajectory from first meaningful movement to last frame as 1 drag.
    if not steps and n >= 2:
        x0, y0, _, _ = actions[0]
        x1, y1, _, _ = actions[-1]
        dist = float(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        action_type = "drag" if dist >= drag_distance_threshold else "click"
        t_start = int(timestamps_ms[0])
        t_end = int(timestamps_ms[-1])
        t_feas = _compute_t_feasible_ms(
            timestamps_ms, frame_diffs, 0, timestamps_ms[0], fps=fps
        )
        t_exec = max(t_start, t_feas)
        stride = max(1, n // 16)
        waypoints = [[round(actions[k][0], 5), round(actions[k][1], 5)] for k in range(0, n, stride)]
        if waypoints[-1] != [round(x1, 5), round(y1, 5)]:
            waypoints.append([round(x1, 5), round(y1, 5)])
        steps.append(
            ShowUIStepIR(
                step_idx=0,
                action_type=action_type,
                norm_x=round(x0, 6),
                norm_y=round(y0, 6),
                norm_end_x=round(x1, 6) if action_type == "drag" else None,
                norm_end_y=round(y1, 6) if action_type == "drag" else None,
                width=width,
                height=height,
                resized_width=resized_w,
                resized_height=resized_h,
                t_start_ms=t_start,
                t_end_ms=t_end,
                t_feasible_ms=t_feas,
                t_exec_ms=t_exec,
                wait_ticks_ms=make_wait_schedule_ms(timestamps_ms[0], t_feas),
                params=(
                    {
                        "start": [round(x0, 5), round(y0, 5)],
                        "end": [round(x1, 5), round(y1, 5)],
                        "waypoints": waypoints,
                        "duration_ms": max(tick_ms, t_end - t_start),
                    }
                    if action_type == "drag"
                    else {"point": [round(x0, 5), round(y0, 5)], "button": "left"}
                ),
                frame_indices=list(range(n)),
            )
        )
    return steps


def format_coord(nx: float, ny: float, fmt: str, width: int, height: int) -> tuple[Any, Any]:
    """Render normalized ``[0, 1]`` coordinates into target native representation."""
    cx, cy = _clamp01(nx), _clamp01(ny)
    if fmt == "0-1000":
        return int(round(cx * 1000.0)), int(round(cy * 1000.0))
    if fmt == "0-999":
        return int(round(cx * 999.0)), int(round(cy * 999.0))
    if fmt == "pixel":
        return int(round(cx * width)), int(round(cy * height))
    if fmt == "0-1":
        return round(cx, 4), round(cy, 4)
    raise ValueError(f"Unsupported coord format: {fmt!r}")


def render_streaming_events(
    instruction: str,
    steps: Sequence[ShowUIStepIR],
    *,
    coord_format: str = "0-1000",
) -> list[dict[str, Any]]:
    """Build retimed streaming event sequence (user start, ``<|wait|>``, ``<|act|>``)."""
    events: list[dict[str, Any]] = [
        {"t_ms": 0, "kind": "user", "text": instruction}
    ]
    for step in steps:
        for wt in step.wait_ticks_ms:
            events.append({"t_ms": wt, "kind": "wait", "text": "<|wait|>"})
        sx, sy = format_coord(step.norm_x, step.norm_y, coord_format, step.width, step.height)
        if step.action_type == "drag" and step.norm_end_x is not None and step.norm_end_y is not None:
            ex, ey = format_coord(
                step.norm_end_x, step.norm_end_y, coord_format, step.width, step.height
            )
            act_text = f"<|act|>drag({sx}, {sy}, {ex}, {ey})<|/act|>"
        else:
            act_text = f"<|act|>click({sx}, {sy})<|/act|>"
        events.append(
            {
                "t_ms": step.t_feasible_ms,
                "kind": "action",
                "action_type": step.action_type,
                "text": act_text,
                "t_exec_orig_ms": step.t_exec_ms,
            }
        )
    events.sort(key=lambda e: (e["t_ms"], 0 if e["kind"] == "user" else 1))
    return events


def convert_episode_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    shard_name: str,
    episode_id: str | int,
    fps: float = DEFAULT_FPS,
    coord_format: str = "0-1000",
    save_frames_dir: Path | None = None,
    decode_frames: bool = True,
    task_map: Mapping[int, str] | None = None,
    domain_map: Mapping[int, str] | None = None,
    action_format: str = "auto",
) -> dict[str, Any]:
    """Convert one LeRobot v3.0 episode's rows into a Coordinate-Agnostic IR record."""
    if not rows:
        raise ValueError(f"Empty episode rows for {shard_name}:{episode_id}")
    cols = list(rows[0].keys())
    col_img = _find_column(
        cols, ("observation.images.screen", "observation.images.image", "observation.image", "image", "frame")
    )
    col_act = _find_column(cols, ("action", "actions", "pointer_action"))
    col_ts = _find_column(cols, ("timestamp", "time_s", "ts"))
    col_fidx = _find_column(cols, ("frame_index", "frame_idx", "step_index"))
    col_task = _find_column(cols, ("task", "instruction", "language_instruction", "prompt", "goal"))
    if col_task and col_task.lower() == "task_index":
        col_task = None
    col_tidx = _find_column(cols, ("task_index",))

    timestamps_ms: list[int] = []
    actions: list[tuple[float, float, float, str]] = []
    frames: list[np.ndarray] = []
    frame_paths: list[str] = []
    width, height = DEFAULT_FRAME_SIZE

    for idx, row in enumerate(rows):
        if col_ts and row.get(col_ts) is not None:
            t_val = float(row[col_ts])
            t_ms = int(round(t_val * 1000.0)) if t_val < 1e4 else int(round(t_val))
        else:
            t_ms = int(round(idx * (1000.0 / max(1.0, fps))))
        timestamps_ms.append(t_ms)

        act_raw = row.get(col_act) if col_act else None
        actions.append(_parse_action_vector(act_raw, action_format=action_format))

        if decode_frames and col_img and row.get(col_img) is not None:
            arr = _decode_frame_to_array(row[col_img])
            if arr is not None:
                height, width = int(arr.shape[0]), int(arr.shape[1])
                frames.append(arr)
                if save_frames_dir is not None:
                    rw, rh = smart_resize_128x32(width, height)
                    ep_dir = save_frames_dir / f"{Path(shard_name).stem}_ep{episode_id}"
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    out_fp = ep_dir / f"frame_{idx:05d}.jpg"
                    im = Image.fromarray(arr)
                    if (width, height) != (rw, rh):
                        im = im.resize((rw, rh), resample=Image.Resampling.BICUBIC)
                    im.save(out_fp, format="JPEG", quality=95)
                    frame_paths.append(str(out_fp))

    frame_diffs = _compute_frame_diffs(frames) if frames else [0.0] * len(rows)
    instruction = ""
    if col_task:
        for row in rows:
            val = row.get(col_task)
            if val:
                instruction = str(val).strip()
                break
    if not instruction and col_tidx and task_map:
        for row in rows:
            tidx = row.get(col_tidx)
            if tidx is not None and int(tidx) in task_map:
                instruction = str(task_map[int(tidx)]).strip()
                break
    if not instruction:
        instruction = "Complete the continuous UI drag interaction."

    domain = ""
    if domain_map is not None:
        try:
            domain = str(domain_map.get(int(episode_id), ""))
        except (TypeError, ValueError):
            domain = ""

    steps = _segment_episode_actions(
        actions, timestamps_ms, frame_diffs, width, height, fps=fps
    )
    resized_w, resized_h = smart_resize_128x32(width, height)
    events = render_streaming_events(instruction, steps, coord_format=coord_format)

    return {
        "id": f"showui_pi:{Path(shard_name).stem}:ep{episode_id}",
        "bucket": "bucket4_showui",
        "license_tier": "research_only",
        "commercial_clean": False,
        "source": "showlab/ShowUI-pi-data",
        "domain": domain,
        "shard_name": shard_name,
        "episode_id": str(episode_id),
        "fps": fps,
        "num_frames": len(rows),
        "orig_width": width,
        "orig_height": height,
        "resized_width": resized_w,
        "resized_height": resized_h,
        "frame_index_col": col_fidx,
        "frame_paths": frame_paths,
        "instruction": instruction,
        "duration_ms": int(timestamps_ms[-1] - timestamps_ms[0]) if len(timestamps_ms) > 1 else 0,
        "steps_ir": [s.to_dict() for s in steps],
        "streaming_events": events,
    }


def _load_showui_meta(raw_path: Path) -> tuple[dict[int, str], dict[int, str], float]:
    """Load official LeRobot v3.0 ``meta/tasks.parquet``, ``domain_map.parquet``, ``info.json``."""
    import pyarrow.parquet as pq

    task_map: dict[int, str] = {}
    domain_map: dict[int, str] = {}
    fps = DEFAULT_FPS
    meta_dir = raw_path / "meta"
    if not meta_dir.exists():
        return task_map, domain_map, fps
    info_p = meta_dir / "info.json"
    if info_p.exists():
        try:
            fps = float(json.loads(info_p.read_text(encoding="utf-8")).get("fps", fps))
        except Exception:
            pass
    tasks_p = meta_dir / "tasks.parquet"
    if tasks_p.exists():
        t = pq.read_table(tasks_p)
        d = t.to_pydict()
        for tidx, txt in zip(d.get("task_index", []), d.get("task", [])):
            if tidx is not None and txt is not None:
                task_map[int(tidx)] = str(txt)
    dom_p = meta_dir / "domain_map.parquet"
    if dom_p.exists():
        t = pq.read_table(dom_p)
        d = t.to_pydict()
        for eidx, dom in zip(d.get("episode_index", []), d.get("domain", [])):
            if eidx is not None and dom is not None:
                domain_map[int(eidx)] = str(dom)
    return task_map, domain_map, fps


def convert_showui_pi_shards(
    raw_dir: str | Path = DEFAULT_SHOWUI_RAW_DIR,
    output_dir: str | Path = DEFAULT_SHOWUI_OUT_DIR,
    *,
    max_shards: int = 2,
    max_episodes: int | None = None,
    fps: float | None = None,
    coord_format: str = "0-1000",
    export_frames: bool = False,
) -> dict[str, Any]:
    """Convert up to ``max_shards`` ShowUI-pi LeRobot v3.0 data parquet files."""
    import pyarrow.parquet as pq  # imported lazily for lightweight unit testing

    out_dir = assert_isolated_path(output_dir, "research_only")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = (out_dir / "frames") if export_frames else None

    raw_path = Path(raw_dir)
    task_map, domain_map, meta_fps = _load_showui_meta(raw_path)
    use_fps = float(fps if fps is not None else meta_fps)

    # Strictly read data/*.parquet (skip meta/*.parquet!).
    data_root = raw_path / "data" if (raw_path / "data").exists() else raw_path
    parquets = sorted(p for p in data_root.rglob("*.parquet") if "meta" not in p.relative_to(raw_path).parts)
    if not parquets:
        raise FileNotFoundError(f"No data parquet shards found under {raw_path}")
    selected = parquets[:max_shards] if max_shards > 0 else parquets

    out_jsonl = out_dir / f"showui_pi_smoke_{len(selected)}shards.jsonl"
    stats: dict[str, Any] = {
        "shards_processed": [],
        "episodes_written": 0,
        "total_frames": 0,
        "total_steps": 0,
        "total_wait_ticks": 0,
        "drag_steps": 0,
        "click_steps": 0,
        "domain_counts": {},
        "fps": use_fps,
        "output_jsonl": str(out_jsonl),
        "license_tier": "research_only",
        "commercial_clean": False,
    }

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for pq_path in selected:
            table = pq.read_table(pq_path)
            pydict = table.to_pydict()
            n_rows = table.num_rows
            if n_rows == 0:
                continue
            cols = list(pydict.keys())
            ep_col = _find_column(cols, ("episode_index", "episode_id", "ep_idx"))

            # Group row indices by episode_index in order.
            ep_groups: dict[str, list[int]] = {}
            if ep_col:
                for r_idx, ep_val in enumerate(pydict[ep_col]):
                    ep_groups.setdefault(str(ep_val), []).append(r_idx)
            else:
                ep_groups["0"] = list(range(n_rows))

            rel_shard = pq_path.relative_to(raw_path).as_posix()
            stats["shards_processed"].append(rel_shard)
            for ep_id, r_indices in ep_groups.items():
                if max_episodes is not None and stats["episodes_written"] >= max_episodes:
                    break
                ep_rows = [{c: pydict[c][r] for c in cols} for r in r_indices]
                rec = convert_episode_rows(
                    ep_rows,
                    shard_name=rel_shard,
                    episode_id=ep_id,
                    fps=use_fps,
                    coord_format=coord_format,
                    save_frames_dir=frames_dir,
                    decode_frames=True,
                    task_map=task_map,
                    domain_map=domain_map,
                    action_format="btn_xy" if "observation.images.screen" in cols else "auto",
                )
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["episodes_written"] += 1
                stats["total_frames"] += rec["num_frames"]
                dom = rec.get("domain") or "unknown"
                stats["domain_counts"][dom] = stats["domain_counts"].get(dom, 0) + 1
                for s in rec["steps_ir"]:
                    stats["total_steps"] += 1
                    stats["total_wait_ticks"] += len(s["wait_ticks_ms"])
                    if s["action_type"] == "drag":
                        stats["drag_steps"] += 1
                    else:
                        stats["click_steps"] += 1
            if max_episodes is not None and stats["episodes_written"] >= max_episodes:
                break

    stats_path = out_dir / "showui_pi_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def _main() -> None:
    parser = argparse.ArgumentParser(description="Convert ShowUI-pi-data shards to IR.")
    parser.add_argument("--raw-dir", default=str(DEFAULT_SHOWUI_RAW_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_SHOWUI_OUT_DIR))
    parser.add_argument("--max-shards", type=int, default=2)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--coord-format", default="0-1000")
    parser.add_argument("--export-frames", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    res = convert_showui_pi_shards(
        args.raw_dir,
        args.out_dir,
        max_shards=args.max_shards,
        max_episodes=args.max_episodes,
        fps=args.fps,
        coord_format=args.coord_format,
        export_frames=args.export_frames,
    )
    LOGGER.info("ShowUI-pi conversion finished: %s", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    _main()
