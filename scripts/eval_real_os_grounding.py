#!/usr/bin/env python3
"""Mandatory Real-OS Grounding Evaluation Gate `G1` (`ScreenSpot-Pro` & `OSWorld-G`).

Evaluates ANY Qwen3.5-4B or Qwen4-35B-A3B checkpoint (SFT dropped-ViT, full, LoRA, or official base)
across 3 controlled modes on identical native-AR (`smart_resize_128x32`) visual features:
  1. `static_tool_call`: Non-streaming `<|image_pad|>` + `<tool_call>` baseline (native B0 format
     for SFT checkpoints, or standard Qwen `computer_use` tool prompt for base pretrained models).
  2. `streaming_act`: Live `StatefulSessionRunner` (`grid_hw=None` native AR, `<0.0 seconds>`,
     `<|video_pad|>`, `<|act|>click(x,y)<|/act|>`) with Option A `zoom()` disabled.
  3. `streaming_zoom`: Live `StatefulSessionRunner` with Option A `zoom(x1,y1,x2,y2)` enabled
     (native full-resolution crop -> `smart_resize_128x32` ViT -> `ingest_zoom_observation` ->
     `zoom_click(u,v)` -> deterministic global coordinate mapping).

Reports:
  - Point-in-bbox / point-in-polygon hit rate overall, grounding-only, refusal accuracy,
    by OS (`macos` / `linux` / `windows`), by UI type (`text` / `icon` / `refusal`),
    `tiny_icons`, and benchmark `group` / category.
  - Parse rate, `<|wait|>` Tick-0 rate & stall rate, mean pixel L2 error.
  - Zoom trigger rate, zoom bbox hit rate, single-shot vs post-zoom hit rate, net zoom gain.
  - Gate `G1` headline relative delta: `streaming - static` and `streaming_zoom - static`.

Supports deterministic stratified `--max-samples`, data-parallel `--shard-index`/`--num-shards`,
and `--merge-shards` to aggregate multi-GPU shard outputs into one canonical JSON + Markdown report.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import io
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from PIL import Image
import torch

from skydive.eval.batch0_eval import (
    _crop_image_for_zoom,
    checkpoint_has_visual_weights,
    detect_checkpoint_corner_anchors,
    detect_model_family,
    load_eval_model_and_vit,
    make_g3_gate_config,
    resolve_eval_model_family_and_effort,
)
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    format_effort_system_header,
    validate_effort_for_model_family,
)
from skydive.protocol.ir import ActionType, CoordConfig, CoordFormat, CoordOrder
from skydive.protocol.mrope import MRoPECursor
from skydive.protocol.rendering import DEFAULT_GUI_SYSTEM_PROMPT
from skydive.protocol.ticks import AckStatus, build_static_image_tokens
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    ProtocolTokens,
    VIDEO_TOKEN_ID,
)
from skydive.runner.compaction import CompactionConfig
from skydive.runner.guard import GuardDecision
from skydive.runner.stateful_runner import (
    RunnerConfig,
    StatefulSessionRunner,
    _forward_lm_with_embeds,
    _sample_next_token,
    _scatter_visual_embeds,
)

EvalMode = Literal["static_tool_call", "streaming_act", "streaming_zoom"]
StaticPromptStyle = Literal["auto", "b0_trained", "qwen_computer_use"]

ALL_EVAL_MODES: Tuple[EvalMode, ...] = ("static_tool_call", "streaming_act", "streaming_zoom")

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_PAIR_FALLBACK_RE = re.compile(r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]")
_SAY_RE = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)
_CLICK_PREFIX_RE = re.compile(
    r"^(click|tap|hover|select|press|open|close|toggle|switch|double[- ]click|right[- ]click|middle[- ]click)\b",
    re.IGNORECASE,
)
_REFUSAL_TEXT_RE = re.compile(
    r"(\b(cannot find|can't find|unable to find|not found|not visible|not present|"
    r"does not exist|doesn't exist|no such|cannot locate|can't locate|cannot see|"
    r"can't see|refuse|infeasible|not on (the )?screen|isn't on (the )?screen|"
    r"is not on (the )?screen|unavailable)\b|"
    r"(找不到|没有找到|未找到|不存在|看不到|不在屏幕上|无法找到|无法定位|无法执行|拒绝))",
    re.IGNORECASE,
)

QWEN_COMPUTER_USE_SYSTEM_PROMPT = (
    "You are a GUI grounding assistant. Locate the requested UI element on the screenshot.\n"
    "Coordinates are integers normalized to [0, 1000] where (0, 0) is top-left and (1000, 1000) is bottom-right.\n"
    "Respond ONLY with a single <tool_call> JSON block:\n"
    '- If the element is visible: <tool_call>{"name": "computer_use", "arguments": {"action": "click", "coordinate": [x, y]}}</tool_call>\n'
    '- If the element is NOT present on screen: <tool_call>{"name": "computer_use", "arguments": {"action": "refuse", "reason": "target_not_found"}}</tool_call>'
)


# ---------------------------------------------------------------------------
# Data Model & Geometry
# ---------------------------------------------------------------------------


@dataclass
class RealOSGroundingSample:
    """Normalized benchmark item shared across ScreenSpot-Pro and OSWorld-G."""

    sample_id: str
    benchmark: str  # "screenspot_pro" | "osworld_g" | "osworld_g_orig"
    instruction: str
    orig_width: int
    orig_height: int
    os_platform: str  # "macos" | "linux" | "windows" | "unknown"
    ui_type: str  # "text" | "icon" | "refusal" | "other"
    group: str = ""
    application: str = ""
    is_refusal: bool = False
    is_icon: bool = False
    is_tiny_icon: bool = False
    bbox_norm: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2) in [0, 1]
    polygon_norm: Optional[List[Tuple[float, float]]] = None
    bbox_area_frac: Optional[float] = None
    image_bytes: Optional[bytes] = field(default=None, repr=False)
    image_path: Optional[str] = None
    parquet_path: Optional[str] = None
    parquet_row_idx: Optional[int] = None
    image: Optional[Image.Image] = field(default=None, repr=False)

    def load_image(self) -> Image.Image:
        if self.image is not None:
            return self.image.convert("RGB")
        if self.image_bytes is not None:
            return Image.open(io.BytesIO(self.image_bytes)).convert("RGB")
        if self.parquet_path is not None and self.parquet_row_idx is not None:
            img_bytes = _read_parquet_image_bytes(self.parquet_path, self.parquet_row_idx)
            return Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if self.image_path:
            return Image.open(self.image_path).convert("RGB")
        raise ValueError(f"Sample {self.sample_id} has no image, image_bytes, parquet_path, or image_path")


_PARQUET_IMG_CACHE: Dict[str, Tuple[Any, List[int]]] = {}
_PARQUET_RG_CACHE: Dict[Tuple[str, int], Any] = {}


def _read_parquet_image_bytes(parquet_path: str, row_idx: int) -> bytes:
    """Single-pass cached row-group image reader (`<=1` row group in RAM at a time)."""
    import pyarrow.parquet as pq

    cached = _PARQUET_IMG_CACHE.get(parquet_path)
    if cached is None:
        pf = pq.ParquetFile(parquet_path)
        rg_starts: List[int] = []
        acc = 0
        for rg_i in range(pf.num_row_groups):
            rg_starts.append(acc)
            acc += pf.metadata.row_group(rg_i).num_rows
        cached = (pf, rg_starts)
        if len(_PARQUET_IMG_CACHE) >= 2:
            _PARQUET_IMG_CACHE.clear()
        _PARQUET_IMG_CACHE[parquet_path] = cached

    pf, rg_starts = cached
    rg_idx = 0
    for i, start in enumerate(rg_starts):
        if start <= row_idx:
            rg_idx = i
        else:
            break
    local_idx = row_idx - rg_starts[rg_idx]
    rg_key = (parquet_path, rg_idx)
    img_col = _PARQUET_RG_CACHE.get(rg_key)
    if img_col is None:
        _PARQUET_RG_CACHE.clear()
        img_col = pf.read_row_group(rg_idx, columns=["image"]).column("image")
        _PARQUET_RG_CACHE[rg_key] = img_col
    cell = img_col[local_idx].as_py()
    img_bytes, _ = _extract_image_bytes(cell)
    if img_bytes is None:
        raise ValueError(f"Empty image bytes at {parquet_path}[{row_idx}]")
    return img_bytes


def point_in_polygon(x: float, y: float, polygon: Sequence[Tuple[float, float]], eps: float = 1e-6) -> bool:
    """Exact 2D ray-casting point-in-polygon test with inclusive segment-boundary check."""
    n = len(polygon)
    if n < 3:
        return False

    # Boundary inclusion check
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= eps * eps:
            if math.hypot(x - x1, y - y1) <= eps:
                return True
            continue
        t = ((x - x1) * dx + (y - y1) * dy) / seg_len_sq
        if -eps <= t <= 1.0 + eps:
            proj_x = x1 + max(0.0, min(1.0, t)) * dx
            proj_y = y1 + max(0.0, min(1.0, t)) * dy
            if math.hypot(x - proj_x, y - proj_y) <= eps:
                return True

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj != yi) else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def check_point_hit(
    sample: RealOSGroundingSample,
    pred_xy: Optional[Tuple[float, float]],
    eps: float = 1e-6,
) -> bool:
    """Check strict point-in-bbox / point-in-polygon hit for a non-refusal grounding sample."""
    if sample.is_refusal or pred_xy is None:
        return False
    px, py = float(pred_xy[0]), float(pred_xy[1])
    if sample.polygon_norm is not None and len(sample.polygon_norm) >= 3:
        return point_in_polygon(px, py, sample.polygon_norm, eps=eps)
    if sample.bbox_norm is None:
        return False
    x1, y1, x2, y2 = sample.bbox_norm
    return (x1 - eps) <= px <= (x2 + eps) and (y1 - eps) <= py <= (y2 + eps)


def compute_center_l2(
    sample: RealOSGroundingSample,
    pred_xy: Optional[Tuple[float, float]],
) -> Tuple[Optional[float], Optional[float]]:
    """Return `(l2_norm, l2_px)` from predicted point to target bbox center."""
    if sample.is_refusal or pred_xy is None or sample.bbox_norm is None:
        return (None, None)
    x1, y1, x2, y2 = sample.bbox_norm
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    dx = float(pred_xy[0]) - cx
    dy = float(pred_xy[1]) - cy
    return (
        math.hypot(dx, dy),
        math.hypot(dx * float(sample.orig_width), dy * float(sample.orig_height)),
    )


def _normalize_platform(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if s in ("macos", "mac", "darwin", "osx", "os x"):
        return "macos"
    if s in ("linux", "ubuntu", "debian", "fedora"):
        return "linux"
    if s in ("windows", "win", "win32", "win10", "win11"):
        return "windows"
    return "unknown"


def _compute_tiny_icon(
    *,
    is_icon: bool,
    is_refusal: bool,
    bbox_norm: Optional[Tuple[float, float, float, float]],
    orig_w: int,
    orig_h: int,
) -> Tuple[Optional[float], bool]:
    if is_refusal or bbox_norm is None:
        return (None, False)
    bw_n = max(0.0, bbox_norm[2] - bbox_norm[0])
    bh_n = max(0.0, bbox_norm[3] - bbox_norm[1])
    area = bw_n * bh_n
    bw_px = bw_n * float(orig_w)
    bh_px = bh_n * float(orig_h)
    is_tiny = bool(is_icon and (area <= 0.0015 or (bw_px <= 48.0 and bh_px <= 48.0)))
    return (area, is_tiny)


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


# ---------------------------------------------------------------------------
# Benchmark Loaders (`ScreenSpot-Pro` & `OSWorld-G`)
# ---------------------------------------------------------------------------


def _extract_image_bytes(img_field: Any) -> Tuple[Optional[bytes], Optional[str]]:
    if isinstance(img_field, dict):
        return (img_field.get("bytes"), img_field.get("path"))
    if isinstance(img_field, (bytes, bytearray)):
        return (bytes(img_field), None)
    return (None, None)


def _resolve_image_size(
    raw_size: Any,
    img_bytes: Optional[bytes],
    img_path: Optional[Path] = None,
) -> Tuple[int, int]:
    if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2:
        w, h = int(raw_size[0]), int(raw_size[1])
        if w > 0 and h > 0:
            return (w, h)
    if img_bytes is not None:
        with Image.open(io.BytesIO(img_bytes)) as im:
            return im.size
    if img_path is not None and img_path.is_file():
        with Image.open(img_path) as im:
            return im.size
    raise ValueError("Unable to determine image dimensions")


def load_screenspot_pro(root_dir: Path) -> List[RealOSGroundingSample]:
    """Load `lmms-lab/ScreenSpot-Pro` (`1,581` samples) from HF parquet or annotation JSONs."""
    parquets = sorted((root_dir / "data").glob("*.parquet"))
    if not parquets:
        parquets = sorted(root_dir.glob("*.parquet"))
    samples: List[RealOSGroundingSample] = []

    if parquets:
        import pyarrow.parquet as pq

        for pq_path in parquets:
            pf = pq.ParquetFile(pq_path)
            meta_cols = [c for c in pf.schema_arrow.names if c != "image"]
            table = pq.read_table(pq_path, columns=meta_cols)
            for idx, row in enumerate(table.to_pylist()):
                raw_size = row.get("img_size")
                if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2 and int(raw_size[0]) > 0 and int(raw_size[1]) > 0:
                    w, h = int(raw_size[0]), int(raw_size[1])
                else:
                    w, h = _resolve_image_size(None, _read_parquet_image_bytes(str(pq_path), idx))
                raw_bbox = row.get("bbox")
                if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                    continue
                bx0, by0, bx1, by1 = (float(c) for c in raw_bbox)
                # ScreenSpot-Pro official format is pixel [x1, y1, x2, y2] (or [0,1] normalized).
                if max(abs(bx0), abs(by0), abs(bx1), abs(by1)) <= 1.0 + 1e-6:
                    x1, y1, x2, y2 = bx0, by0, bx1, by1
                else:
                    if bx1 < bx0 or by1 < by0:
                        # Defensive guard if any row stores [x, y, w, h]
                        x1, y1, x2, y2 = bx0 / w, by0 / h, (bx0 + bx1) / w, (by0 + by1) / h
                    else:
                        x1, y1, x2, y2 = bx0 / w, by0 / h, bx1 / w, by1 / h
                bbox_norm = (_clamp01(x1), _clamp01(y1), _clamp01(x2), _clamp01(y2))
                ui_type = str(row.get("ui_type") or "other").strip().lower()
                is_icon = ui_type == "icon"
                area, is_tiny = _compute_tiny_icon(
                    is_icon=is_icon, is_refusal=False, bbox_norm=bbox_norm, orig_w=w, orig_h=h
                )
                sid = str(row.get("id") or f"ssp_{pq_path.stem}_{idx:05d}")
                samples.append(
                    RealOSGroundingSample(
                        sample_id=sid,
                        benchmark="screenspot_pro",
                        instruction=str(row.get("instruction") or "").strip(),
                        orig_width=w,
                        orig_height=h,
                        os_platform=_normalize_platform(row.get("platform")),
                        ui_type=ui_type if ui_type in ("text", "icon") else "other",
                        group=str(row.get("group") or "").strip(),
                        application=str(row.get("application") or "").strip(),
                        is_refusal=False,
                        is_icon=is_icon,
                        is_tiny_icon=is_tiny,
                        bbox_norm=bbox_norm,
                        bbox_area_frac=area,
                        parquet_path=str(pq_path),
                        parquet_row_idx=idx,
                    )
                )
        return samples

    # Fallback: raw ScreenSpot-Pro annotations/*.json + images/
    ann_dir = root_dir / "annotations"
    img_root = root_dir / "images"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"No parquet files or annotations/ dir found in {root_dir}")
    for jf in sorted(ann_dir.glob("*.json")):
        rows = json.loads(jf.read_text(encoding="utf-8"))
        for idx, row in enumerate(rows):
            rel = str(row.get("img_filename") or "")
            img_p = img_root / rel
            w, h = _resolve_image_size(row.get("img_size"), None, img_p)
            bx0, by0, bx1, by1 = (float(c) for c in row["bbox"])
            bbox_norm = (_clamp01(bx0 / w), _clamp01(by0 / h), _clamp01(bx1 / w), _clamp01(by1 / h))
            ui_type = str(row.get("ui_type") or "other").strip().lower()
            is_icon = ui_type == "icon"
            area, is_tiny = _compute_tiny_icon(
                is_icon=is_icon, is_refusal=False, bbox_norm=bbox_norm, orig_w=w, orig_h=h
            )
            samples.append(
                RealOSGroundingSample(
                    sample_id=str(row.get("id") or f"ssp_{jf.stem}_{idx:05d}"),
                    benchmark="screenspot_pro",
                    instruction=str(row.get("instruction") or "").strip(),
                    orig_width=w,
                    orig_height=h,
                    os_platform=_normalize_platform(row.get("platform")),
                    ui_type=ui_type if ui_type in ("text", "icon") else "other",
                    group=str(row.get("group") or "").strip(),
                    application=str(row.get("application") or "").strip(),
                    is_refusal=False,
                    is_icon=is_icon,
                    is_tiny_icon=is_tiny,
                    bbox_norm=bbox_norm,
                    bbox_area_frac=area,
                    image_path=str(img_p),
                )
            )
    return samples


def load_osworld_g(root_dir: Path, *, benchmark_name: str = "osworld_g") -> List[RealOSGroundingSample]:
    """Load `OSWorld-G` (`refined` 564 rows incl. 54 refusals, or `orig` 510 rows) from HF parquet.

    Exact coordinate conventions (verified directly on parquet schema):
      - `box_type == "bbox"`: `box_coordinates = [x, y, w, h]` in pixels (`x2 = x + w, y2 = y + h`).
      - `box_type == "polygon"`:
          * `len >= 6` (even): pixel vertex list `[x0, y0, x1, y1, ...]` (refined).
          * `len == 4`: pixel `[x1, y1, x2, y2]` bounding box (orig).
      - `box_type == "refusal"`: target absent (`is_refusal=True`, `bbox_norm=None`).
    """
    import pyarrow.parquet as pq

    parquets = sorted((root_dir / "data").glob("*.parquet"))
    if not parquets:
        parquets = sorted(root_dir.glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files found in {root_dir}")

    samples: List[RealOSGroundingSample] = []
    for pq_path in parquets:
        pf = pq.ParquetFile(pq_path)
        meta_cols = [c for c in pf.schema_arrow.names if c != "image"]
        table = pq.read_table(pq_path, columns=meta_cols)
        for idx, row in enumerate(table.to_pylist()):
            raw_size = row.get("image_size")
            if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2 and int(raw_size[0]) > 0 and int(raw_size[1]) > 0:
                w, h = int(raw_size[0]), int(raw_size[1])
            else:
                w, h = _resolve_image_size(None, _read_parquet_image_bytes(str(pq_path), idx))
            box_type = str(row.get("box_type") or "bbox").strip().lower()
            coords = [float(c) for c in (row.get("box_coordinates") or [])]
            gui_types = [str(g) for g in (row.get("GUI_types") or [])]
            gui_types_low = {g.lower() for g in gui_types}
            is_refusal = box_type == "refusal"

            bbox_norm: Optional[Tuple[float, float, float, float]] = None
            polygon_norm: Optional[List[Tuple[float, float]]] = None

            if not is_refusal:
                if box_type == "bbox":
                    if len(coords) != 4:
                        continue
                    x, y, bw, bh = coords
                    bbox_norm = (
                        _clamp01(x / w),
                        _clamp01(y / h),
                        _clamp01((x + bw) / w),
                        _clamp01((y + bh) / h),
                    )
                elif box_type == "polygon":
                    if len(coords) >= 6 and len(coords) % 2 == 0:
                        pts = [
                            (_clamp01(coords[k] / w), _clamp01(coords[k + 1] / h))
                            for k in range(0, len(coords), 2)
                        ]
                        polygon_norm = pts
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        bbox_norm = (min(xs), min(ys), max(xs), max(ys))
                    elif len(coords) == 4:
                        # `osworld_g/orig` polygon stores pixel [x1, y1, x2, y2]
                        x1, y1, x2, y2 = coords
                        if x2 < x1:
                            x1, x2 = x2, x1
                        if y2 < y1:
                            y1, y2 = y2, y1
                        bbox_norm = (_clamp01(x1 / w), _clamp01(y1 / h), _clamp01(x2 / w), _clamp01(y2 / h))
                    else:
                        continue
                else:
                    continue

            is_icon = (not is_refusal) and ("icon" in gui_types_low)
            if is_refusal:
                ui_type = "refusal"
            elif is_icon:
                ui_type = "icon"
            else:
                ui_type = "text"

            area, is_tiny = _compute_tiny_icon(
                is_icon=is_icon, is_refusal=is_refusal, bbox_norm=bbox_norm, orig_w=w, orig_h=h
            )
            group = str(row.get("classification_result") or (gui_types[0] if gui_types else "")).strip()
            samples.append(
                RealOSGroundingSample(
                    sample_id=str(row.get("id") or f"{benchmark_name}_{idx:05d}"),
                    benchmark=benchmark_name,
                    instruction=str(row.get("instruction") or "").strip(),
                    orig_width=w,
                    orig_height=h,
                    os_platform="linux",
                    ui_type=ui_type,
                    group=group,
                    application="ubuntu_desktop",
                    is_refusal=is_refusal,
                    is_icon=is_icon,
                    is_tiny_icon=is_tiny,
                    bbox_norm=bbox_norm,
                    polygon_norm=polygon_norm,
                    bbox_area_frac=area,
                    parquet_path=str(pq_path),
                    parquet_row_idx=idx,
                )
            )
    return samples


def stratified_subsample(
    samples: Sequence[RealOSGroundingSample],
    max_samples: int,
    seed: int = 42,
) -> List[RealOSGroundingSample]:
    """Deterministically subsample preserving `(os_platform, ui_type, is_refusal)` proportions."""
    if max_samples <= 0 or len(samples) <= max_samples:
        return list(samples)
    buckets: Dict[Tuple[str, str, bool], List[RealOSGroundingSample]] = {}
    for s in samples:
        key = (s.os_platform, s.ui_type, s.is_refusal)
        buckets.setdefault(key, []).append(s)

    rng = random.Random(seed)
    total = len(samples)
    picked: List[RealOSGroundingSample] = []
    remainders: List[Tuple[float, Tuple[str, str, bool], List[RealOSGroundingSample]]] = []

    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        rng.shuffle(group)
        exact = max_samples * (len(group) / float(total))
        k = int(math.floor(exact))
        if k == 0 and len(group) > 0 and max_samples >= len(buckets):
            k = 1
        k = min(k, len(group))
        picked.extend(group[:k])
        remainders.append((exact - k, key, group[k:]))

    # Fill or trim to exact `max_samples`
    if len(picked) < max_samples:
        remainders.sort(key=lambda t: (-t[0], t[1]))
        for _, _, rest in remainders:
            for item in rest:
                if len(picked) >= max_samples:
                    break
                picked.append(item)
            if len(picked) >= max_samples:
                break
    elif len(picked) > max_samples:
        rng.shuffle(picked)
        picked = picked[:max_samples]

    picked.sort(key=lambda s: s.sample_id)
    return picked


def shard_samples(
    samples: Sequence[RealOSGroundingSample],
    shard_index: int,
    num_shards: int,
) -> List[RealOSGroundingSample]:
    """Deterministic round-robin sharding so every shard has balanced platforms & difficulty."""
    if num_shards <= 1:
        return list(samples)
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard_index={shard_index} for num_shards={num_shards}")
    return [s for i, s in enumerate(samples) if (i % num_shards) == shard_index]


# ---------------------------------------------------------------------------
# Prompting & Response Parsers
# ---------------------------------------------------------------------------


def format_grounding_goal(instruction: str) -> str:
    """Format canonical single-click grounding instruction shared across static & streaming."""
    txt = str(instruction or "").strip()
    if not txt:
        return txt
    if _CLICK_PREFIX_RE.match(txt):
        return txt
    return f"Click on: {txt}"


def encode_untrusted_text(tokenizer: Any, text: str) -> List[int]:
    """Encode untrusted benchmark strings with `split_special_tokens=True` (`C-P1-13`)."""
    if not text:
        return []
    try:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)]
    except TypeError:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def encode_protocol_text(tokenizer: Any, text: str) -> List[int]:
    """Encode trusted protocol/template framing strings with special tokens enabled."""
    if not text:
        return []
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def detect_static_prompt_style(checkpoint_path: str | Path, style: StaticPromptStyle) -> Literal["b0_trained", "qwen_computer_use"]:
    """Resolve `auto` static prompt style: SFT checkpoints -> `b0_trained`, base pretrained -> `qwen_computer_use`."""
    if style != "auto":
        return style
    ckpt = Path(checkpoint_path)
    is_sft = (
        (ckpt / "sft_config.json").is_file()
        or (ckpt / "run_provenance.json").is_file()
        or (ckpt.parent / "sft_config.json").is_file()
        or (ckpt.parent / "run_provenance.json").is_file()
        or (ckpt / "adapter_config.json").is_file()
        or (not checkpoint_has_visual_weights(ckpt))
    )
    return "b0_trained" if is_sft else "qwen_computer_use"


@dataclass
class ParsedStaticPrediction:
    parsed: bool
    strict_tool_call: bool
    is_refusal: bool
    pred_xy: Optional[Tuple[float, float]]
    action_type: Optional[str]


def parse_static_tool_call(
    text: str,
    width: int,
    height: int,
    coord_config: CoordConfig = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY),
) -> ParsedStaticPrediction:
    """Parse native B0 `<tool_call>{...}</tool_call>` JSON (flat or nested `arguments`) or refusal."""
    raw = str(text or "").strip()
    # Strip leading `<think>...</think>` if model emitted one
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1].strip()

    tc_match = _TOOL_CALL_BLOCK_RE.search(raw)
    json_blob: Optional[str] = tc_match.group(1).strip() if tc_match else None
    strict_tc = tc_match is not None

    if json_blob is None:
        m_obj = _JSON_OBJ_RE.search(raw)
        if m_obj:
            json_blob = m_obj.group(0)

    if json_blob is not None:
        try:
            obj = json.loads(json_blob)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
            act = str(args.get("action") or obj.get("action") or "").strip().lower()
            if act in ("refuse", "target_not_found", "not_found", "infeasible", "none"):
                return ParsedStaticPrediction(
                    parsed=True,
                    strict_tool_call=strict_tc,
                    is_refusal=True,
                    pred_xy=None,
                    action_type="refuse",
                )
            coord = args.get("coordinate") or args.get("point") or args.get("pos")
            if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                try:
                    c0, c1 = float(coord[0]), float(coord[1])
                    nx, ny = coord_config.parse_point(c0, c1, width, height)
                    return ParsedStaticPrediction(
                        parsed=True,
                        strict_tool_call=strict_tc,
                        is_refusal=False,
                        pred_xy=(nx, ny),
                        action_type=act or "click",
                    )
                except (TypeError, ValueError):
                    pass
            # Support bbox-style [x1, y1, x2, y2] if emitted under `bbox` / `bbox_2d`
            bbox = args.get("bbox") or args.get("bbox_2d")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                try:
                    x1, y1 = coord_config.parse_point(float(bbox[0]), float(bbox[1]), width, height)
                    x2, y2 = coord_config.parse_point(float(bbox[2]), float(bbox[3]), width, height)
                    return ParsedStaticPrediction(
                        parsed=True,
                        strict_tool_call=strict_tc,
                        is_refusal=False,
                        pred_xy=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                        action_type=act or "click",
                    )
                except (TypeError, ValueError):
                    pass

    # Explicit textual refusal with zero coordinates
    if _REFUSAL_TEXT_RE.search(raw) and _PAIR_FALLBACK_RE.search(raw) is None:
        return ParsedStaticPrediction(
            parsed=False,
            strict_tool_call=False,
            is_refusal=True,
            pred_xy=None,
            action_type="refuse_text",
        )

    return ParsedStaticPrediction(
        parsed=False,
        strict_tool_call=False,
        is_refusal=False,
        pred_xy=None,
        action_type=None,
    )


# ---------------------------------------------------------------------------
# Mode 1: Static `<tool_call>` Evaluator (Native B0 / Base Zero-Shot)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_sample_static_tool_call(
    model: torch.nn.Module,
    tokenizer: Any,
    pt: ProtocolTokens,
    sample: RealOSGroundingSample,
    frame_embeds: torch.Tensor,
    *,
    model_family: ModelFamily,
    static_effort: Optional[ReasoningEffort],
    prompt_style: Literal["b0_trained", "qwen_computer_use"],
    coord_config: CoordConfig = CoordConfig(),
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Run Mode 1 (`static_tool_call`) using exact `<|image_pad|>` + `[4, 1, L]` M-RoPE."""
    t0 = time.perf_counter()
    h_m, w_m, d_llm = frame_embeds.shape
    vis_tok_ids, vis_coords = build_static_image_tokens(h_m, w_m)

    prompt_ids: List[int] = []
    if model_family == "qwen4" and static_effort is not None:
        prompt_ids.extend(encode_protocol_text(tokenizer, format_effort_system_header(static_effort)))
    if prompt_style == "qwen_computer_use":
        prompt_ids.extend(
            encode_protocol_text(tokenizer, f"<|im_start|>system\n{QWEN_COMPUTER_USE_SYSTEM_PROMPT}<|im_end|>\n")
        )

    goal_text = format_grounding_goal(sample.instruction)
    prompt_ids.extend(encode_protocol_text(tokenizer, "<|im_start|>user\n"))
    prompt_ids.extend(vis_tok_ids)
    prompt_ids.extend(encode_protocol_text(tokenizer, "\n"))
    prompt_ids.extend(encode_untrusted_text(tokenizer, goal_text))
    prompt_ids.extend(encode_protocol_text(tokenizer, "<|im_end|>\n<|im_start|>assistant\n"))

    if prompt_style == "qwen_computer_use":
        if model_family == "qwen4":
            prompt_ids.extend(encode_protocol_text(tokenizer, "<think></think>"))
        else:
            prompt_ids.extend(encode_protocol_text(tokenizer, "<think>\n\n</think>\n\n"))
    elif model_family == "qwen4" and static_effort == "off":
        prompt_ids.extend(encode_protocol_text(tokenizer, "<think></think>"))

    embed_layer = model.get_input_embeddings()
    embed_dev = next(embed_layer.parameters()).device
    cursor = MRoPECursor(
        grid_hw=(h_m, w_m),
        mode="full_canvas",
        video_token_id=pt.video_token_id,
        image_token_id=pt.image_token_id,
    )
    mres = cursor.step(prompt_ids, visual_coords=vis_coords)
    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=embed_dev)
    flat_vis = frame_embeds.reshape(h_m * w_m, d_llm).detach()
    inputs_embeds = _scatter_visual_embeds(
        embed_layer,
        ids_t,
        flat_vis,
        video_token_id=pt.video_token_id,
        image_token_id=pt.image_token_id,
    )
    seq_len = len(prompt_ids)
    logits, cache = _forward_lm_with_embeds(
        model=model,
        inputs_embeds=inputs_embeds,
        attention_mask=torch.ones((1, seq_len), dtype=torch.long, device=embed_dev),
        position_ids=mres.position_ids.unsqueeze(1).to(embed_dev),
        ple_input_ids=mres.ple_input_ids.unsqueeze(0).to(embed_dev),
        cache=None,
        use_cache=True,
        last_token_only=True,
    )

    eos_ids = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    im_end_enc = encode_protocol_text(tokenizer, "<|im_end|>")
    if len(im_end_enc) == 1:
        eos_ids.add(im_end_enc[0])

    gen_ids: List[int] = []
    gen_text = ""
    for _ in range(max_new_tokens):
        nxt = _sample_next_token(logits[0, -1, :], temperature=0.0)
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        if "</tool_call>" in gen_text or "<|im_end|>" in gen_text:
            break
        r1 = cursor.step([nxt])
        seq_len += 1
        step_ids = torch.tensor([[nxt]], dtype=torch.long, device=embed_dev)
        step_emb = embed_layer(step_ids)
        logits, cache = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=step_emb,
            attention_mask=torch.ones((1, seq_len), dtype=torch.long, device=embed_dev),
            position_ids=r1.position_ids.unsqueeze(1).to(embed_dev),
            ple_input_ids=r1.ple_input_ids.unsqueeze(0).to(embed_dev),
            cache=cache,
            use_cache=True,
            last_token_only=True,
        )

    parsed = parse_static_tool_call(gen_text, sample.orig_width, sample.orig_height, coord_config)
    if sample.is_refusal:
        hit = bool(parsed.is_refusal and parsed.pred_xy is None)
        false_click = parsed.pred_xy is not None
    else:
        hit = check_point_hit(sample, parsed.pred_xy)
        false_click = False

    l2_norm, l2_px = compute_center_l2(sample, parsed.pred_xy)
    return {
        "sample_id": sample.sample_id,
        "benchmark": sample.benchmark,
        "mode": "static_tool_call",
        "os_platform": sample.os_platform,
        "ui_type": sample.ui_type,
        "group": sample.group,
        "is_refusal": sample.is_refusal,
        "is_icon": sample.is_icon,
        "is_tiny_icon": sample.is_tiny_icon,
        "hit": hit,
        "parsed": parsed.parsed,
        "strict_tool_call": parsed.strict_tool_call,
        "predicted_refusal": parsed.is_refusal,
        "refusal_false_click": false_click,
        "pred_xy": [round(parsed.pred_xy[0], 4), round(parsed.pred_xy[1], 4)] if parsed.pred_xy else None,
        "l2_norm": round(l2_norm, 4) if l2_norm is not None else None,
        "l2_px": round(l2_px, 2) if l2_px is not None else None,
        "wait_tick0": False,
        "wait_stall": False,
        "wait_ticks": 0,
        "zoom_called": False,
        "zoom_attempted": False,
        "zoom_bbox_hit": False,
        "zoom_click_used": False,
        "raw_output": gen_text[:220],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Modes 2 & 3: Live Streaming `<|act|>` & Option A `zoom()` Evaluator
# ---------------------------------------------------------------------------


def _bbox_contains_target(
    zoom_bbox: Tuple[float, float, float, float],
    target_bbox: Optional[Tuple[float, float, float, float]],
    margin: float = 0.02,
) -> bool:
    if target_bbox is None:
        return False
    cx = 0.5 * (target_bbox[0] + target_bbox[2])
    cy = 0.5 * (target_bbox[1] + target_bbox[3])
    return (
        (zoom_bbox[0] - margin) <= cx <= (zoom_bbox[2] + margin)
        and (zoom_bbox[1] - margin) <= cy <= (zoom_bbox[3] + margin)
    )


def evaluate_sample_streaming(
    model: torch.nn.Module,
    tokenizer: Any,
    pt: ProtocolTokens,
    vit: FrozenStaticPairViT,
    sample: RealOSGroundingSample,
    orig_img: Image.Image,
    frame_embeds: torch.Tensor,
    *,
    allow_zoom: bool,
    model_family: ModelFamily,
    reasoning_effort: Optional[ReasoningEffort],
    force_corner_anchors: bool,
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
    max_stream_ticks: int = 3,
    max_zoom_rounds: int = 2,
    max_uninterrupted_tokens: int = 96,
) -> Dict[str, Any]:
    """Run Mode 2 (`allow_zoom=False`) or Mode 3 (`allow_zoom=True`) via `StatefulSessionRunner` (`grid_hw=None`)."""
    t0 = time.perf_counter()
    mode_name: EvalMode = "streaming_zoom" if allow_zoom else "streaming_act"

    cfg = RunnerConfig(
        grid_hw=None,  # Dynamic native aspect ratio via smart_resize_128x32
        gate_config=make_g3_gate_config(force_corner_anchors=force_corner_anchors),
        compaction_config=CompactionConfig(compaction_mode="c2_watermark_rich_dialogue"),
        system_prompt=system_prompt,
        max_uninterrupted_tokens=max_uninterrupted_tokens,
        model_family=model_family,
        reasoning_effort=reasoning_effort,
        temperature=0.0,
    )
    runner = StatefulSessionRunner(
        model=model,
        tokenizer=tokenizer,
        protocol_tokens=pt,
        vit=vit,
        config=cfg,
    )
    goal_text = format_grounding_goal(sample.instruction)
    runner.start_session(
        initial_frame_embeds=frame_embeds,
        timestamp_sec=0.0,
        user_goal=goal_text,
    )

    wait_ticks = 0
    wait_tick0 = False
    zoom_called = False
    zoom_attempted = False
    zoom_bbox_hit = False
    zoom_click_used = False
    zoom_rounds_used = 0
    pred_xy: Optional[Tuple[float, float]] = None
    predicted_refusal = False
    parsed = False
    raw_outputs: List[str] = []
    say_outputs: List[str] = []

    max_iters = max(1, max_stream_ticks) + (max_zoom_rounds if allow_zoom else 1) + 1
    non_zoom_ticks = 0

    for step_idx in range(max_iters):
        out = runner.decode_micro_turn(external_event_pending=lambda: False)
        raw_outputs.append(out.generated_text[:200])
        for m in _SAY_RE.finditer(out.generated_text):
            say_outputs.append(m.group(1).strip())

        if out.mode == "wait" or out.stop_reason == "wait":
            if step_idx == 0:
                wait_tick0 = True
            wait_ticks += 1
            non_zoom_ticks += 1
            if non_zoom_ticks >= max_stream_ticks:
                break
            runner.ingest_wait_heartbeat(0.5 * wait_ticks)
            continue

        if out.mode == "sleep" or out.stop_reason == "sleep":
            if say_outputs and any(_REFUSAL_TEXT_RE.search(s) for s in say_outputs):
                predicted_refusal = True
                parsed = True
            break

        if out.stop_reason == "act_closed" and out.parsed_action is not None:
            raw_act = out.parsed_action
            atype = raw_act.action_type

            if atype == ActionType.ZOOM.value and raw_act.bbox is not None:
                zoom_attempted = True
                if allow_zoom and zoom_rounds_used < max_zoom_rounds:
                    zoom_called = True
                    zoom_rounds_used += 1
                    if _bbox_contains_target(raw_act.bbox, sample.bbox_norm):
                        zoom_bbox_hit = True
                    crop_img = _crop_image_for_zoom(orig_img, raw_act.bbox)
                    zoom_emb = vit.encode_frame(crop_img, target_size=None)
                    runner.ingest_zoom_observation(
                        zoom_embeds=zoom_emb,
                        bbox=raw_act.bbox,
                        timestamp_sec=0.5 * (zoom_rounds_used + wait_ticks),
                    )
                    continue
                # Mode 2 (`allow_zoom=False`) or zoom budget exhausted -> reject zoom & ask for global action
                ack_id = len(runner.guard.ledger) + 1
                rej_dec = GuardDecision(
                    ack_id=ack_id,
                    status=AckStatus.REJECTED_TARGET_CHANGED,
                    dispatched=False,
                    max_target_cos_dist=1.0,
                    target_cells=[],
                    ack_text=f"[ack #{ack_id}: rejected: zoom_unavailable]",
                )
                runner.ingest_action_ack(0.5 * (step_idx + 1), rej_dec)
                non_zoom_ticks += 1
                if non_zoom_ticks >= max_stream_ticks:
                    break
                continue

            if atype == ActionType.REFUSE.value:
                predicted_refusal = True
                parsed = True
                break

            if atype in (
                ActionType.ZOOM_CLICK.value,
                ActionType.ZOOM_DOUBLE_CLICK.value,
                ActionType.ZOOM_RIGHT_CLICK.value,
            ):
                zoom_click_used = True
                try:
                    resolved = runner.resolve_action_to_global(raw_act)
                except RuntimeError:
                    resolved = raw_act
                if resolved.x is not None and resolved.y is not None:
                    pred_xy = (float(resolved.x), float(resolved.y))
                    parsed = True
                break

            if raw_act.x is not None and raw_act.y is not None:
                pred_xy = (float(raw_act.x), float(raw_act.y))
                parsed = True
                break

            # Non-point action (e.g., key/type/terminate) on a click task
            parsed = True
            break

        if out.mode == "say" or (out.stop_reason == "closed_block" and say_outputs):
            if any(_REFUSAL_TEXT_RE.search(s) for s in say_outputs):
                predicted_refusal = True
                parsed = True
                break
            # Allow follow-up micro-turn in case of intent narration (`<|say|>...<|/say|>` -> `<|act|>`)
            non_zoom_ticks += 1
            if non_zoom_ticks >= max_stream_ticks:
                break
            continue

        # EOS / max_tokens / unparseable act
        break

    wait_stall = (not parsed) and (wait_ticks > 0) and (pred_xy is None) and (not predicted_refusal)
    if sample.is_refusal:
        hit = bool(predicted_refusal and pred_xy is None)
        false_click = pred_xy is not None
    else:
        hit = check_point_hit(sample, pred_xy)
        false_click = False

    l2_norm, l2_px = compute_center_l2(sample, pred_xy)
    return {
        "sample_id": sample.sample_id,
        "benchmark": sample.benchmark,
        "mode": mode_name,
        "os_platform": sample.os_platform,
        "ui_type": sample.ui_type,
        "group": sample.group,
        "is_refusal": sample.is_refusal,
        "is_icon": sample.is_icon,
        "is_tiny_icon": sample.is_tiny_icon,
        "hit": hit,
        "parsed": parsed,
        "predicted_refusal": predicted_refusal,
        "refusal_false_click": false_click,
        "pred_xy": [round(pred_xy[0], 4), round(pred_xy[1], 4)] if pred_xy else None,
        "l2_norm": round(l2_norm, 4) if l2_norm is not None else None,
        "l2_px": round(l2_px, 2) if l2_px is not None else None,
        "wait_tick0": wait_tick0,
        "wait_stall": wait_stall,
        "wait_ticks": wait_ticks,
        "zoom_called": zoom_called,
        "zoom_attempted": zoom_attempted,
        "zoom_bbox_hit": zoom_bbox_hit,
        "zoom_click_used": zoom_click_used,
        "say_outputs": say_outputs[:2],
        "raw_output": " || ".join(raw_outputs[:4])[:300],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Aggregation & Report Formatting
# ---------------------------------------------------------------------------


def _subset_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "total": 0,
            "hits": 0,
            "hit_rate": None,
            "parse_rate": None,
            "wait_rate_tick0": None,
            "wait_stall_rate": None,
            "zoom_trigger_rate": None,
        }
    hits = sum(1 for r in rows if r["hit"])
    parsed = sum(1 for r in rows if r["parsed"])
    w0 = sum(1 for r in rows if r["wait_tick0"])
    ws = sum(1 for r in rows if r["wait_stall"])
    zc = sum(1 for r in rows if r["zoom_called"])
    l2s = [float(r["l2_px"]) for r in rows if r.get("l2_px") is not None]
    return {
        "total": n,
        "hits": hits,
        "hit_rate": round(hits / float(n), 4),
        "parse_rate": round(parsed / float(n), 4),
        "wait_rate_tick0": round(w0 / float(n), 4),
        "wait_stall_rate": round(ws / float(n), 4),
        "zoom_trigger_rate": round(zc / float(n), 4),
        "mean_l2_px": round(sum(l2s) / float(len(l2s)), 2) if l2s else None,
    }


def summarize_mode_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute full Gate G1 metrics for one mode over a set of sample result rows."""
    n = len(rows)
    grounding_rows = [r for r in rows if not r["is_refusal"]]
    refusal_rows = [r for r in rows if r["is_refusal"]]
    tiny_icon_rows = [r for r in rows if r["is_tiny_icon"]]
    zoomed_rows = [r for r in rows if r["zoom_called"]]
    non_zoom_rows = [r for r in rows if not r["zoom_called"]]

    overall = _subset_metrics(rows)
    grounding = _subset_metrics(grounding_rows)
    refusal = _subset_metrics(refusal_rows)
    tiny_icons = _subset_metrics(tiny_icon_rows)

    by_os: Dict[str, Dict[str, Any]] = {}
    for os_name in ("macos", "linux", "windows", "unknown"):
        sub = [r for r in rows if r["os_platform"] == os_name]
        if sub:
            by_os[os_name] = _subset_metrics(sub)

    by_ui_type: Dict[str, Dict[str, Any]] = {}
    for ut in ("text", "icon", "refusal", "other"):
        sub = [r for r in rows if r["ui_type"] == ut]
        if sub:
            by_ui_type[ut] = _subset_metrics(sub)

    by_group: Dict[str, Dict[str, Any]] = {}
    for g in sorted({str(r.get("group") or "") for r in rows if r.get("group")}):
        sub = [r for r in rows if r.get("group") == g]
        if sub:
            by_group[g] = _subset_metrics(sub)

    refusal_false_clicks = sum(1 for r in refusal_rows if r.get("refusal_false_click"))
    zoom_bbox_hits = sum(1 for r in zoomed_rows if r.get("zoom_bbox_hit"))
    zoom_click_cnt = sum(1 for r in rows if r.get("zoom_click_used"))
    zoom_attempted_cnt = sum(1 for r in rows if r.get("zoom_attempted"))

    return {
        "num_samples": n,
        "num_grounding": len(grounding_rows),
        "num_refusal": len(refusal_rows),
        "overall_hit_rate": overall["hit_rate"],
        "overall_hits": overall["hits"],
        "grounding_hit_rate": grounding["hit_rate"],
        "grounding_hits": grounding["hits"],
        "refusal_accuracy": refusal["hit_rate"],
        "refusal_hits": refusal["hits"],
        "refusal_false_click_rate": (
            round(refusal_false_clicks / float(len(refusal_rows)), 4) if refusal_rows else None
        ),
        "parse_rate": overall["parse_rate"],
        "wait_rate_tick0": overall["wait_rate_tick0"],
        "wait_stall_rate": overall["wait_stall_rate"],
        "mean_l2_px": overall["mean_l2_px"],
        "tiny_icons": tiny_icons,
        "by_os": by_os,
        "by_ui_type": by_ui_type,
        "by_group": by_group,
        "zoom": {
            "zoom_attempted_rate": round(zoom_attempted_cnt / float(max(n, 1)), 4) if n else None,
            "zoom_trigger_count": len(zoomed_rows),
            "zoom_trigger_rate": round(len(zoomed_rows) / float(max(n, 1)), 4) if n else None,
            "zoom_bbox_hit_rate": (
                round(zoom_bbox_hits / float(len(zoomed_rows)), 4) if zoomed_rows else None
            ),
            "zoom_click_rate": round(zoom_click_cnt / float(max(n, 1)), 4) if n else None,
            "single_shot_subset_hit_rate": _subset_metrics(non_zoom_rows)["hit_rate"],
            "post_zoom_subset_hit_rate": _subset_metrics(zoomed_rows)["hit_rate"],
            "tiny_icon_zoom_trigger_rate": tiny_icons["zoom_trigger_rate"],
        },
    }


def _safe_delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(a - b, 4)


def compute_relative_deltas(modes_summary: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Gate G1 relative deltas (`streaming - static`, `streaming_zoom - static`, `zoom gain`)."""
    out: Dict[str, Any] = {}
    st = modes_summary.get("static_tool_call")
    sa = modes_summary.get("streaming_act")
    sz = modes_summary.get("streaming_zoom")

    def _pair_delta(target: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
        by_os_delta: Dict[str, Optional[float]] = {}
        for os_k in sorted(set(target.get("by_os", {}).keys()) | set(base.get("by_os", {}).keys())):
            by_os_delta[os_k] = _safe_delta(
                target.get("by_os", {}).get(os_k, {}).get("hit_rate"),
                base.get("by_os", {}).get(os_k, {}).get("hit_rate"),
            )
        return {
            "overall_hit_delta": _safe_delta(target.get("overall_hit_rate"), base.get("overall_hit_rate")),
            "grounding_hit_delta": _safe_delta(target.get("grounding_hit_rate"), base.get("grounding_hit_rate")),
            "refusal_acc_delta": _safe_delta(target.get("refusal_accuracy"), base.get("refusal_accuracy")),
            "tiny_icons_hit_delta": _safe_delta(
                target.get("tiny_icons", {}).get("hit_rate"),
                base.get("tiny_icons", {}).get("hit_rate"),
            ),
            "by_os_hit_delta": by_os_delta,
        }

    if sa and st:
        out["streaming_minus_static"] = _pair_delta(sa, st)
    if sz and st:
        out["streaming_zoom_minus_static"] = _pair_delta(sz, st)
    if sz and sa:
        out["zoom_net_gain_vs_streaming"] = _pair_delta(sz, sa)
    return out


def aggregate_all_results(
    rows_by_mode: Dict[str, List[Dict[str, Any]]],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Build complete structured Gate G1 report across each benchmark and overall combined."""
    benchmarks = sorted({r["benchmark"] for rows in rows_by_mode.values() for r in rows})
    by_benchmark: Dict[str, Any] = {}
    for bm in benchmarks:
        bm_modes: Dict[str, Dict[str, Any]] = {}
        for mode, rows in rows_by_mode.items():
            sub = [r for r in rows if r["benchmark"] == bm]
            if sub:
                bm_modes[mode] = summarize_mode_rows(sub)
        by_benchmark[bm] = {
            "modes": bm_modes,
            "deltas": compute_relative_deltas(bm_modes),
        }

    combined_modes = {mode: summarize_mode_rows(rows) for mode, rows in rows_by_mode.items() if rows}
    return {
        "suite": "eval_real_os_grounding_g1",
        **metadata,
        "by_benchmark": by_benchmark,
        "combined": {
            "modes": combined_modes,
            "deltas": compute_relative_deltas(combined_modes),
        },
    }


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def _fmt_delta(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:+.2f}pp"


def format_report_markdown(report: Dict[str, Any]) -> str:
    """Render concise Markdown Gate G1 summary table."""
    lines = [
        "# Real-OS Grounding Gate G1 Evaluation Report",
        f"- **Checkpoint**: `{report.get('checkpoint', '')}`",
        f"- **Model Family / Effort**: `{report.get('model_family')}` / streaming=`{report.get('streaming_reasoning_effort')}` static=`{report.get('static_reasoning_effort')}`",
        f"- **Static Prompt Style**: `{report.get('static_prompt_style')}` | **Corner Anchors**: `{report.get('force_corner_anchors')}`",
        "",
    ]

    sections = [(bm, report["by_benchmark"][bm]) for bm in sorted(report.get("by_benchmark", {}).keys())]
    if len(sections) > 1:
        sections.append(("COMBINED", report["combined"]))

    for title, sec in sections:
        lines.append(f"## {title}")
        lines.append(
            "| Mode | Overall | Grounding | Refusal | Tiny Icons | macOS | Linux | Windows | Parse | Wait@0 | Zoom Trig |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mode in ALL_EVAL_MODES:
            m = sec.get("modes", {}).get(mode)
            if not m:
                continue
            by_os = m.get("by_os", {})
            lines.append(
                f"| `{mode}` | {_fmt_pct(m['overall_hit_rate'])} ({m['overall_hits']}/{m['num_samples']}) "
                f"| {_fmt_pct(m['grounding_hit_rate'])} "
                f"| {_fmt_pct(m['refusal_accuracy'])} "
                f"| {_fmt_pct(m['tiny_icons']['hit_rate'])} "
                f"| {_fmt_pct(by_os.get('macos', {}).get('hit_rate'))} "
                f"| {_fmt_pct(by_os.get('linux', {}).get('hit_rate'))} "
                f"| {_fmt_pct(by_os.get('windows', {}).get('hit_rate'))} "
                f"| {_fmt_pct(m['parse_rate'])} "
                f"| {_fmt_pct(m['wait_rate_tick0'])} "
                f"| {_fmt_pct(m['zoom']['zoom_trigger_rate'])} |"
            )
        deltas = sec.get("deltas", {})
        if deltas:
            lines.append("")
            for dk, dv in deltas.items():
                lines.append(
                    f"- **{dk}**: overall `{_fmt_delta(dv.get('overall_hit_delta'))}`, "
                    f"grounding `{_fmt_delta(dv.get('grounding_hit_delta'))}`, "
                    f"tiny_icons `{_fmt_delta(dv.get('tiny_icons_hit_delta'))}`, "
                    f"refusal `{_fmt_delta(dv.get('refusal_acc_delta'))}`"
                )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Runner & Shard Merger
# ---------------------------------------------------------------------------


def run_evaluation(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    pt: ProtocolTokens,
    vit: FrozenStaticPairViT,
    samples: Sequence[RealOSGroundingSample],
    modes: Sequence[EvalMode],
    model_family: ModelFamily,
    streaming_effort: Optional[ReasoningEffort],
    static_effort: Optional[ReasoningEffort],
    static_prompt_style: Literal["b0_trained", "qwen_computer_use"],
    force_corner_anchors: bool,
    max_stream_ticks: int = 3,
    max_zoom_rounds: int = 2,
    max_static_tokens: int = 96,
    max_stream_tokens: int = 96,
    share_non_zoom_greedy: bool = True,
    progress_every: int = 50,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run all selected modes over `samples`, encoding each native-AR frame ONCE per sample."""
    rows_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
    run_static = "static_tool_call" in modes
    run_stream = "streaming_act" in modes
    run_zoom = "streaming_zoom" in modes
    t_start = time.perf_counter()

    for idx, sample in enumerate(samples):
        orig_img = sample.load_image()
        frame_emb = vit.encode_frame(orig_img, target_size=None)

        if run_static:
            r_static = evaluate_sample_static_tool_call(
                model=model,
                tokenizer=tokenizer,
                pt=pt,
                sample=sample,
                frame_embeds=frame_emb,
                model_family=model_family,
                static_effort=static_effort,
                prompt_style=static_prompt_style,
                max_new_tokens=max_static_tokens,
            )
            rows_by_mode["static_tool_call"].append(r_static)

        r_stream: Optional[Dict[str, Any]] = None
        if run_stream:
            r_stream = evaluate_sample_streaming(
                model=model,
                tokenizer=tokenizer,
                pt=pt,
                vit=vit,
                sample=sample,
                orig_img=orig_img,
                frame_embeds=frame_emb,
                allow_zoom=False,
                model_family=model_family,
                reasoning_effort=streaming_effort,
                force_corner_anchors=force_corner_anchors,
                max_stream_ticks=max_stream_ticks,
                max_zoom_rounds=max_zoom_rounds,
                max_uninterrupted_tokens=max_stream_tokens,
            )
            rows_by_mode["streaming_act"].append(r_stream)

        if run_zoom:
            # Under greedy temperature=0.0, if Mode 2 never emitted `zoom()`, Mode 3's trajectory is bit-identical.
            if share_non_zoom_greedy and r_stream is not None and not r_stream["zoom_attempted"]:
                r_zoom = dict(r_stream)
                r_zoom["mode"] = "streaming_zoom"
            else:
                r_zoom = evaluate_sample_streaming(
                    model=model,
                    tokenizer=tokenizer,
                    pt=pt,
                    vit=vit,
                    sample=sample,
                    orig_img=orig_img,
                    frame_embeds=frame_emb,
                    allow_zoom=True,
                    model_family=model_family,
                    reasoning_effort=streaming_effort,
                    force_corner_anchors=force_corner_anchors,
                    max_stream_ticks=max_stream_ticks,
                    max_zoom_rounds=max_zoom_rounds,
                    max_uninterrupted_tokens=max_stream_tokens,
                )
            rows_by_mode["streaming_zoom"].append(r_zoom)

        if progress_every > 0 and ((idx + 1) % progress_every == 0 or (idx + 1) == len(samples)):
            elapsed = time.perf_counter() - t_start
            rate = (idx + 1) / max(elapsed, 1e-6)
            stat_parts = []
            for m in modes:
                m_rows = rows_by_mode[m]
                hr = sum(1 for r in m_rows if r["hit"]) / float(max(len(m_rows), 1))
                stat_parts.append(f"{m}={hr:.3f}")
            print(
                f"[eval_real_os_grounding] {idx + 1}/{len(samples)} ({rate:.2f} samp/s) | "
                + " | ".join(stat_parts),
                flush=True,
            )

    return rows_by_mode


def merge_shard_predictions(
    shard_json_paths: Sequence[Path],
    output_json: Path,
    output_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """Merge multi-GPU shard outputs (`predictions_by_mode`) into one canonical Gate G1 report."""
    rows_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    seen_keys: set[Tuple[str, str, str]] = set()
    meta: Dict[str, Any] = {}

    for p in shard_json_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not meta:
            meta = {
                k: v
                for k, v in data.items()
                if k not in ("by_benchmark", "combined", "predictions_by_mode", "shard_index", "num_shards")
            }
        preds = data.get("predictions_by_mode") or {}
        for mode, rows in preds.items():
            for row in rows:
                uniq = (str(mode), str(row["benchmark"]), str(row["sample_id"]))
                if uniq in seen_keys:
                    continue
                seen_keys.add(uniq)
                rows_by_mode.setdefault(mode, []).append(row)

    for mode in rows_by_mode:
        rows_by_mode[mode].sort(key=lambda r: (r["benchmark"], r["sample_id"]))

    meta["merged_from_shards"] = [str(p) for p in shard_json_paths]
    report = aggregate_all_results(rows_by_mode, meta)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = format_report_markdown(report)
    md_path = output_md or output_json.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    print(md, flush=True)
    return report


def load_requested_benchmarks(
    benchmarks: Sequence[str],
    benchmarks_root: Path,
    *,
    max_samples: int = 0,
    seed: int = 42,
) -> List[RealOSGroundingSample]:
    """Load requested benchmarks with optional per-benchmark stratified subsampling."""
    all_samples: List[RealOSGroundingSample] = []
    for bm in benchmarks:
        if bm == "screenspot_pro":
            loaded = load_screenspot_pro(benchmarks_root / "screenspot_pro")
        elif bm == "osworld_g":
            refined_dir = benchmarks_root / "osworld_g" / "refined"
            orig_dir = benchmarks_root / "osworld_g" / "orig"
            target_dir = refined_dir if refined_dir.is_dir() else orig_dir
            loaded = load_osworld_g(target_dir, benchmark_name="osworld_g")
        elif bm == "osworld_g_orig":
            loaded = load_osworld_g(benchmarks_root / "osworld_g" / "orig", benchmark_name="osworld_g_orig")
        else:
            raise ValueError(f"Unknown benchmark {bm!r}; expected screenspot_pro, osworld_g, or osworld_g_orig")
        if max_samples > 0:
            loaded = stratified_subsample(loaded, max_samples=max_samples, seed=seed)
        all_samples.extend(loaded)
    return all_samples


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Skydive Mandatory Real-OS Grounding Gate G1 (ScreenSpot-Pro & OSWorld-G)")
    parser.add_argument("--checkpoint", help="Checkpoint path (SFT or base Qwen3.5/Qwen4)")
    parser.add_argument(
        "--base-model",
        default=os.path.join(os.environ.get("SKY_OSS_CKPT", "./ckpt"), "models", "Qwen3.5-4B"),
        help="Base model supplying frozen ViT when checkpoint dropped model.visual",
    )
    parser.add_argument(
        "--benchmarks",
        default="screenspot_pro,osworld_g",
        help="Comma-separated benchmarks: screenspot_pro,osworld_g,osworld_g_orig",
    )
    parser.add_argument(
        "--benchmarks-root",
        type=Path,
        default=Path(os.environ.get("SKY_OSS_DATA", "./data")) / "eval_benchmarks",
    )
    parser.add_argument(
        "--modes",
        default="static_tool_call,streaming_act,streaming_zoom",
        help="Comma-separated modes: static_tool_call,streaming_act,streaming_zoom",
    )
    parser.add_argument(
        "--static-prompt-style",
        default="auto",
        choices=["auto", "b0_trained", "qwen_computer_use"],
    )
    parser.add_argument("--device-map", default="cuda:0", help="cuda:0 (4B) or auto (multi-GPU Qwen4-35B-A3B)")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument(
        "--static-reasoning-effort",
        default=None,
        choices=["off", "low", "high", "xhigh"],
        help="Optional override for static_tool_call reasoning effort on Qwen4 (defaults to 'off' matching static B0 training).",
    )
    parser.add_argument(
        "--force-corner-anchors",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override 2-corner anchor auto-detection from checkpoint sft_config.json",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Stratified cap per benchmark (0 = full)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-stream-ticks", type=int, default=3)
    parser.add_argument("--max-zoom-rounds", type=int, default=2)
    parser.add_argument("--max-static-tokens", type=int, default=None)
    parser.add_argument("--max-stream-tokens", type=int, default=None)
    parser.add_argument("--no-share-non-zoom", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--save-predictions", action="store_true", help="Include per-sample predictions in output JSON")
    parser.add_argument("--merge-shards", nargs="+", type=Path, default=None, help="Merge shard JSON files and exit")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.merge_shards:
        merge_shard_predictions(args.merge_shards, args.output_json, args.output_md)
        return

    if not args.checkpoint:
        parser.error("--checkpoint is required unless --merge-shards is used")

    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    modes: List[EvalMode] = [m.strip() for m in args.modes.split(",") if m.strip()]  # type: ignore[misc]
    for m in modes:
        if m not in ALL_EVAL_MODES:
            parser.error(f"Unknown mode {m!r}; expected subset of {ALL_EVAL_MODES}")

    samples = load_requested_benchmarks(
        benchmarks,
        args.benchmarks_root,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    samples = shard_samples(samples, args.shard_index, args.num_shards)
    print(
        f"[eval_real_os_grounding] loaded {len(samples)} samples "
        f"(benchmarks={benchmarks}, shard={args.shard_index}/{args.num_shards}, modes={modes})",
        flush=True,
    )

    model, tokenizer, pt, vit = load_eval_model_and_vit(
        args.checkpoint,
        base_model_path=args.base_model,
        device=args.device_map,
        max_memory_gib=args.max_memory_gib,
    )
    from skydive.eval.batch0_eval import default_eval_max_tokens

    fam, stream_eff = resolve_eval_model_family_and_effort(model, reasoning_effort=args.reasoning_effort)
    static_eff: Optional[ReasoningEffort] = None
    if fam == "qwen4":
        static_eff = args.static_reasoning_effort or "off"
        validate_effort_for_model_family(static_eff, fam)
    elif args.static_reasoning_effort is not None:
        validate_effort_for_model_family(args.static_reasoning_effort, fam)
    use_corners = (
        bool(args.force_corner_anchors)
        if args.force_corner_anchors is not None
        else detect_checkpoint_corner_anchors(args.checkpoint, model=model)
    )
    max_static_tokens = (
        int(args.max_static_tokens)
        if args.max_static_tokens is not None
        else default_eval_max_tokens(fam, static_eff)
    )
    max_stream_tokens = (
        int(args.max_stream_tokens)
        if args.max_stream_tokens is not None
        else default_eval_max_tokens(fam, stream_eff)
    )
    prompt_style = detect_static_prompt_style(args.checkpoint, args.static_prompt_style)
    print(
        f"[eval_real_os_grounding] checkpoint={args.checkpoint} family={fam} "
        f"stream_effort={stream_eff} static_effort={static_eff} "
        f"max_static_tokens={max_static_tokens} max_stream_tokens={max_stream_tokens} "
        f"static_prompt_style={prompt_style} force_corner_anchors={use_corners}",
        flush=True,
    )

    rows_by_mode = run_evaluation(
        model=model,
        tokenizer=tokenizer,
        pt=pt,
        vit=vit,
        samples=samples,
        modes=modes,
        model_family=fam,
        streaming_effort=stream_eff,
        static_effort=static_eff,
        static_prompt_style=prompt_style,
        force_corner_anchors=use_corners,
        max_stream_ticks=args.max_stream_ticks,
        max_zoom_rounds=args.max_zoom_rounds,
        max_static_tokens=max_static_tokens,
        max_stream_tokens=max_stream_tokens,
        share_non_zoom_greedy=not args.no_share_non_zoom,
    )

    metadata: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": args.checkpoint,
        "base_model": args.base_model,
        "model_family": fam,
        "streaming_reasoning_effort": stream_eff,
        "static_reasoning_effort": static_eff,
        "static_prompt_style": prompt_style,
        "force_corner_anchors": use_corners,
        "benchmarks": benchmarks,
        "modes_evaluated": list(modes),
        "max_samples_per_benchmark": args.max_samples,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
    }
    report = aggregate_all_results(rows_by_mode, metadata)
    if args.save_predictions or args.num_shards > 1:
        report["predictions_by_mode"] = rows_by_mode

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = format_report_markdown(report)
    md_path = args.output_md or args.output_json.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
