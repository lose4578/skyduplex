"""G1 OS-Atlas Desktop cleaner (non-streaming single-turn tool-call, Bucket 3).

Converts OS-Copilot/OS-Atlas-data desktop_domain/{linux,macos,windows} into
Coordinate-Agnostic IR [0,1] -> non-streaming `<tool_call>{"action":"click","coordinate":[x,y]}</tool_call>`
with `image_token_id = 248056`, `is_streaming = False`, OSWorld 368-task dedup
on Linux, G5 holdout overlap guard, and 256-bucket `images_s/{00..ff}/` layout.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping

from .agentnet import assert_non_streaming_isolated, format_tool_call_response
from .dedup import (
    IMAGE_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    smart_resize_128x32,
)


def bbox_center_norm(bbox: Any) -> tuple[float, float] | None:
    """Return normalized (cx, cy) in [0, 1] from an OS-Atlas [x1, y1, x2, y2] bbox.

    Rejects malformed bboxes and bboxes whose center lies outside [0, 1].
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError):
        return None
    if x2 < x1 or y2 < y1:
        return None
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None
    return (cx, cy)


def hash_subdir(name: str) -> str:
    """Deterministic 256-bucket hex subdir for lock-free ossfs2 image trees."""
    import hashlib

    return hashlib.sha1(name.encode("utf-8", errors="ignore")).hexdigest()[:2]


def build_os_atlas_sample(
    *,
    sample_id: str,
    os_platform: str,
    instruction: str,
    image_relpath: str,
    width: int,
    height: int,
    norm_x: float,
    norm_y: float,
    element_type: str = "",
    coord_format: str = "0-1000",
) -> dict[str, Any]:
    """Build one strict non-streaming single-turn OS-Atlas Desktop sample."""
    rw, rh = smart_resize_128x32(width, height)
    action_ir = {
        "action_type": "click",
        "norm_x": float(norm_x),
        "norm_y": float(norm_y),
        "params": {},
    }
    user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\nClick on: {instruction.strip()}"
    asst_txt = format_tool_call_response(action_ir, coord_format=coord_format, width=width, height=height)
    rec = {
        "id": sample_id,
        "bucket": "tier_b_os_atlas",
        "source": "OS-Copilot/OS-Atlas-data",
        "os_platform": os_platform,
        "element_type": element_type,
        "license": "apache-2.0",
        "license_tier": "clean",
        "commercial_clean": True,
        "is_streaming": False,
        "format": "non_streaming_single_turn_tool_call",
        "has_timestamps": False,
        "has_ledger": False,
        "vision_start_id": VISION_START_ID,
        "vision_end_id": VISION_END_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "image_path": image_relpath,
        "orig_width": int(width),
        "orig_height": int(height),
        "resized_width": int(rw),
        "resized_height": int(rh),
        "ir": {
            "action_type": "click",
            "norm_x": round(float(norm_x), 6),
            "norm_y": round(float(norm_y), 6),
            "width": int(width),
            "height": int(height),
            "params": {},
        },
        "messages": [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ],
    }
    assert_non_streaming_isolated(rec)
    return rec


def build_os_atlas_multiturn_sample(
    *,
    sample_id: str,
    os_platform: str,
    elements: list[tuple[str, float, float, str]],
    image_relpath: str,
    width: int,
    height: int,
    coord_format: str = "0-1000",
) -> dict[str, Any]:
    """Build one multi-turn non-streaming OS-Atlas Desktop sample (1 image -> <=6 QA turns)."""
    if not elements:
        raise ValueError("elements must be non-empty")
    rw, rh = smart_resize_128x32(width, height)
    messages: list[dict[str, str]] = []
    ir_turns: list[dict[str, Any]] = []
    for t_idx, (instr, nx, ny, etype) in enumerate(elements):
        action_ir = {"action_type": "click", "norm_x": float(nx), "norm_y": float(ny), "params": {}}
        q = f"Click on: {instr.strip()}"
        user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\n{q}" if t_idx == 0 else q
        asst_txt = format_tool_call_response(action_ir, coord_format=coord_format, width=width, height=height)
        messages.append({"role": "user", "content": user_txt})
        messages.append({"role": "assistant", "content": asst_txt})
        ir_turns.append({
            "action_type": "click",
            "norm_x": round(float(nx), 6),
            "norm_y": round(float(ny), 6),
            "element_type": etype,
            "width": int(width),
            "height": int(height),
            "params": {},
        })
    rec = {
        "id": sample_id,
        "bucket": "tier_b_os_atlas",
        "source": "OS-Copilot/OS-Atlas-data",
        "os_platform": os_platform,
        "num_turns": len(ir_turns),
        "license": "apache-2.0",
        "license_tier": "clean",
        "commercial_clean": True,
        "is_streaming": False,
        "format": "non_streaming_multiturn_tool_call",
        "has_timestamps": False,
        "has_ledger": False,
        "vision_start_id": VISION_START_ID,
        "vision_end_id": VISION_END_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "image_path": image_relpath,
        "orig_width": int(width),
        "orig_height": int(height),
        "resized_width": int(rw),
        "resized_height": int(rh),
        "ir": ir_turns[0],
        "ir_turns": ir_turns,
        "messages": messages,
    }
    assert_non_streaming_isolated(rec)
    return rec


def select_elements_per_image(
    elements: list[Mapping[str, Any]],
    *,
    max_per_image: int = 3,
    rng: random.Random | None = None,
) -> list[tuple[str, float, float, str]]:
    """Filter valid elements on one screenshot and sample up to ``max_per_image``."""
    valid: list[tuple[str, float, float, str]] = []
    seen_instr: set[str] = set()
    for el in elements:
        instr = str(el.get("instruction") or "").strip()
        if not instr or instr.lower() in seen_instr:
            continue
        ctr = bbox_center_norm(el.get("bbox"))
        if ctr is None:
            continue
        seen_instr.add(instr.lower())
        valid.append((instr, ctr[0], ctr[1], str(el.get("data_type") or "")))
    if max_per_image > 0 and len(valid) > max_per_image:
        r = rng or random.Random(42)
        valid = r.sample(valid, max_per_image)
    return valid


def iter_os_atlas_json(json_path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {json_path}, got {type(data)}")
    return data
