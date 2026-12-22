"""G3a UGround-V1 cleaner (non-streaming single-turn tool-call, research_only/).

Verified coordinate convention (probe #397 + 2/2 visual lime-crosshair checks):
  UGround-V1 GPT answers are `(x, y)` normalized on `[0, 1000]`.
  (Note: `cc-by-nc-sa-4.0`, stored under `research_only/tier_b_uground_v1/` per #309.)
"""
from __future__ import annotations

import json
import re
from typing import Any

from .agentnet import assert_non_streaming_isolated, format_tool_call_response
from .dedup import (
    IMAGE_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    smart_resize_128x32,
)

_DESC_RE = re.compile(r"Description:\s*(.+?)(?:\n\s*Answer:\s*$|$)", re.I | re.S)
_COORD_PAIR_RE = re.compile(r"\(?\s*(\d{1,4}(?:\.\d+)?)\s*,\s*(\d{1,4}(?:\.\d+)?)\s*\)?")


def extract_uground_description(human_text: str) -> str:
    txt = str(human_text or "")
    m = _DESC_RE.search(txt)
    if m:
        return m.group(1).strip()
    return txt.replace("<image>", "").strip()


def parse_uground_coord_norm(gpt_text: str) -> tuple[float, float] | None:
    """Parse UGround-V1 `(x, y)` in `[0, 1000]` -> normalized `(nx, ny)` in `[0, 1]`."""
    m = _COORD_PAIR_RE.search(str(gpt_text or ""))
    if not m:
        return None
    try:
        x, y = float(m.group(1)), float(m.group(2))
    except ValueError:
        return None
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        return None
    return (x / 1000.0, y / 1000.0)


def build_uground_sample(
    *,
    sample_id: str,
    subset: str,
    description: str,
    image_relpath: str,
    width: int,
    height: int,
    norm_x: float,
    norm_y: float,
    coord_format: str = "0-1000",
) -> dict[str, Any]:
    """Build one strict non-streaming single-turn UGround-V1 sample."""
    rw, rh = smart_resize_128x32(width, height)
    action_ir = {
        "action_type": "click",
        "norm_x": float(norm_x),
        "norm_y": float(norm_y),
        "params": {},
    }
    user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\nClick on: {description.strip()}"
    asst_txt = format_tool_call_response(action_ir, coord_format=coord_format, width=width, height=height)
    rec = {
        "id": sample_id,
        "bucket": "tier_b_uground_v1",
        "source": "osunlp/UGround-V1-Data",
        "subset": subset,
        "license": "cc-by-nc-sa-4.0",
        "license_tier": "research_only",
        "commercial_clean": False,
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


def build_uground_multiturn_sample(
    *,
    sample_id: str,
    subset: str,
    pairs: list[tuple[str, float, float]],
    image_relpath: str,
    width: int,
    height: int,
    coord_format: str = "0-1000",
) -> dict[str, Any]:
    """Build one multi-turn non-streaming UGround-V1 sample (1 image -> <=6 QA turns)."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    rw, rh = smart_resize_128x32(width, height)
    messages: list[dict[str, str]] = []
    ir_turns: list[dict[str, Any]] = []
    for t_idx, (desc, nx, ny) in enumerate(pairs):
        action_ir = {"action_type": "click", "norm_x": float(nx), "norm_y": float(ny), "params": {}}
        q = f"Click on: {desc.strip()}"
        user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\n{q}" if t_idx == 0 else q
        asst_txt = format_tool_call_response(action_ir, coord_format=coord_format, width=width, height=height)
        messages.append({"role": "user", "content": user_txt})
        messages.append({"role": "assistant", "content": asst_txt})
        ir_turns.append({
            "action_type": "click",
            "norm_x": round(float(nx), 6),
            "norm_y": round(float(ny), 6),
            "width": int(width),
            "height": int(height),
            "params": {},
        })
    rec = {
        "id": sample_id,
        "bucket": "tier_b_uground_v1",
        "source": "osunlp/UGround-V1-Data",
        "subset": subset,
        "num_turns": len(ir_turns),
        "license": "cc-by-nc-sa-4.0",
        "license_tier": "research_only",
        "commercial_clean": False,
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


def iter_uground_qa_pairs(conv_json: str) -> list[tuple[str, float, float]]:
    """Extract all valid `(description, nx, ny)` pairs from a UGround-V1 `conversations` JSON string."""
    try:
        conv = json.loads(conv_json)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(conv, list):
        return []
    pairs: list[tuple[str, float, float]] = []
    i = 0
    while i + 1 < len(conv):
        hm, gm = conv[i], conv[i + 1]
        if isinstance(hm, dict) and isinstance(gm, dict) and hm.get("from") == "human" and gm.get("from") != "human":
            desc = extract_uground_description(hm.get("value", ""))
            pt = parse_uground_coord_norm(gm.get("value", ""))
            if desc and pt is not None:
                pairs.append((desc, pt[0], pt[1]))
            i += 2
        else:
            i += 1
    return pairs
