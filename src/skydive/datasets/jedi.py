"""G2 xlangai/Jedi cleaner (grounding + refusal, non-streaming single-turn).

Verified coordinate convention (README + 3/3 visual overlay checks in #397):
  Jedi coordinates are pixel coordinates on the image resized with Qwen2.5-VL
  `smart_resize(w, h, factor=28, min_pixels=4*28*28, max_pixels=2700*28*28)`.
  Converting to Coordinate-Agnostic IR [0, 1] simply divides by `(q25_rw, q25_rh)`.

Refusal mapping (keeps Bucket 3 non-streaming isolation pure — NO streaming `<|wait|>` tag!):
  Jedi encodes absent/unreachable targets as `{"action": "wait", "time": 10}`.
  By default we map this to `<tool_call>{"action": "refuse", "reason": "target_not_found"}</tool_call>`
  (configurable via `refusal_action_name`).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

from .agentnet import assert_non_streaming_isolated, format_tool_call_response
from .dedup import (
    IMAGE_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    smart_resize_128x32,
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_INSTR_LINE_RE = re.compile(r"Instruction:\s*(.+)", re.I | re.S)
_BOX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"x\s*=\s*([\d.]+)\s*y\s*=\s*([\d.]+)\s*w\s*=\s*([\d.]+)\s*h\s*=\s*([\d.]+)", re.I),
    re.compile(r"x\s*,\s*y\s*,\s*w\s*,\s*h\s*:\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)", re.I),
    re.compile(r"^\s*\(?\s*([\d.]+)\s*[, ]\s*([\d.]+)\s*[, ]\s*([\d.]+)\s*[, ]\s*([\d.]+)\s*\)?\s*$"),
)


def qwen25_smart_resize(
    w: int,
    h: int,
    *,
    factor: int = 28,
    min_pixels: int = 4 * 28 * 28,
    max_pixels: int = 2700 * 28 * 28,
) -> tuple[int, int]:
    """Exact Qwen2.5-VL smart_resize matching xlangai/Jedi coordinate preprocessing."""
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return int(w_bar), int(h_bar)


def clean_jedi_instruction(human_text: str) -> str:
    """Strip `<image>` + boilerplate wrapper to isolate the clean UI instruction."""
    txt = str(human_text or "").replace("<image>", "").strip()
    m = _INSTR_LINE_RE.search(txt)
    if m:
        return m.group(1).strip()
    txt = re.sub(r"^Please generate the next move according to the UI screenshot and instruction\.?\s*", "", txt, flags=re.I)
    return txt.strip()


_CLICK_PREFIX_RE = re.compile(r"^(click|tap|hover|select|press|double[- ]click|right[- ]click|middle[- ]click)\b", re.I)


def _ensure_click_prefix(instruction: str) -> str:
    txt = str(instruction or "").strip()
    if not txt:
        return txt
    if _CLICK_PREFIX_RE.match(txt):
        return txt
    return f"Click on: {txt}"


def parse_jedi_action(
    gpt_text: str,
    orig_w: int,
    orig_h: int,
    *,
    is_refusal_subset: bool = False,
    refusal_action_name: str = "refuse",
) -> dict[str, Any] | None:
    """Parse Jedi GPT response into Coordinate-Agnostic IR `[0, 1]` or refusal (`P1-10`).

    Unknown actions return ``None`` (never silently coerced to ``click``);
    ``wait`` is mapped to ``refusal_action_name`` ONLY when ``is_refusal_subset=True``.
    """
    s = str(gpt_text or "").strip()
    if not s:
        return None
    q25_w, q25_h = qwen25_smart_resize(orig_w, orig_h)

    # 1. Standard `<tool_call>{...}</tool_call>` format (component / icon / aguvis++ / refusal)
    tc_match = _TOOL_CALL_RE.search(s)
    if tc_match:
        try:
            obj = json.loads(tc_match.group(1))
        except json.JSONDecodeError:
            return None
        args = obj.get("arguments") if isinstance(obj.get("arguments"), Mapping) else obj
        act = str(args.get("action") or "").strip().lower()
        if is_refusal_subset or (act in {"refuse", "target_not_found"}):
            return {"action_type": refusal_action_name, "norm_x": None, "norm_y": None, "params": {"reason": "target_not_found"}}
        if act == "wait":
            # Only non-refusal packs reject bare `wait` instead of silently coercing to refusal.
            return None
        coord = args.get("coordinate")
        if isinstance(coord, (list, tuple)) and len(coord) == 2:
            try:
                cx, cy = float(coord[0]), float(coord[1])
            except (TypeError, ValueError):
                return None
            nx, ny = cx / max(1.0, float(q25_w)), cy / max(1.0, float(q25_h))
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                return None
            mapped = {
                "left_click": "click",
                "click": "click",
                "double_click": "double_click",
                "right_click": "right_click",
                "middle_click": "click",
                "mouse_move": "hover",
            }.get(act)
            if mapped is None:
                return None
            return {"action_type": mapped, "norm_x": nx, "norm_y": ny, "params": {}}
        return None

    # 2. Layout grounding `x,y,w,h` box format -> click center normalized by q25 size
    if is_refusal_subset:
        return {"action_type": refusal_action_name, "norm_x": None, "norm_y": None, "params": {"reason": "target_not_found"}}
    for pat in _BOX_PATTERNS:
        m = pat.match(s)
        if m:
            try:
                x, y, bw, bh = (float(m.group(i)) for i in range(1, 5))
            except ValueError:
                continue
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            nx, ny = cx / max(1.0, float(q25_w)), cy / max(1.0, float(q25_h))
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                return {"action_type": "click", "norm_x": nx, "norm_y": ny, "params": {}}
    return None


def build_jedi_sample(
    *,
    sample_id: str,
    subset: str,
    instruction: str,
    image_relpath: str,
    width: int,
    height: int,
    action_ir: Mapping[str, Any],
    coord_format: str = "0-1000",
    refusal_action_name: str = "refuse",
) -> dict[str, Any]:
    """Build one strict non-streaming single-turn Jedi sample."""
    rw, rh = smart_resize_128x32(width, height)
    is_refusal = action_ir.get("action_type") == refusal_action_name
    if is_refusal:
        asst_txt = f'<tool_call>{json.dumps({"action": refusal_action_name, "reason": "target_not_found"}, ensure_ascii=False)}</tool_call>'
    else:
        asst_txt = format_tool_call_response(action_ir, coord_format=coord_format, width=width, height=height)
    user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\n{_ensure_click_prefix(instruction)}"
    rec = {
        "id": sample_id,
        "bucket": "tier_b_jedi",
        "source": "xlangai/Jedi",
        "subset": subset,
        "is_refusal": is_refusal,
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
            "action_type": str(action_ir["action_type"]),
            "norm_x": None if action_ir.get("norm_x") is None else round(float(action_ir["norm_x"]), 6),
            "norm_y": None if action_ir.get("norm_y") is None else round(float(action_ir["norm_y"]), 6),
            "width": int(width),
            "height": int(height),
            "params": dict(action_ir.get("params") or {}),
        },
        "messages": [
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ],
    }
    assert_non_streaming_isolated(rec)
    return rec


def build_jedi_multiturn_sample(
    *,
    sample_id: str,
    subset: str,
    turns: list[tuple[str, Mapping[str, Any]]],
    image_relpath: str,
    width: int,
    height: int,
    coord_format: str = "0-1000",
    refusal_action_name: str = "refuse",
) -> dict[str, Any]:
    """Build one multi-turn non-streaming Jedi sample (1 image -> <=6 QA/refusal turns)."""
    if not turns:
        raise ValueError("turns must be non-empty")
    rw, rh = smart_resize_128x32(width, height)
    messages: list[dict[str, str]] = []
    ir_turns: list[dict[str, Any]] = []
    has_refusal = False
    all_refusal = True
    for t_idx, (instr, action_ir) in enumerate(turns):
        is_ref = action_ir.get("action_type") == refusal_action_name
        has_refusal = has_refusal or is_ref
        all_refusal = all_refusal and is_ref
        if is_ref:
            asst_txt = f'<tool_call>{json.dumps({"action": refusal_action_name, "reason": "target_not_found"}, ensure_ascii=False)}</tool_call>'
        else:
            asst_txt = format_tool_call_response(action_ir, coord_format=coord_format, width=width, height=height)
        q = _ensure_click_prefix(instr)
        user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\n{q}" if t_idx == 0 else q
        messages.append({"role": "user", "content": user_txt})
        messages.append({"role": "assistant", "content": asst_txt})
        ir_turns.append({
            "action_type": str(action_ir["action_type"]),
            "norm_x": None if action_ir.get("norm_x") is None else round(float(action_ir["norm_x"]), 6),
            "norm_y": None if action_ir.get("norm_y") is None else round(float(action_ir["norm_y"]), 6),
            "width": int(width),
            "height": int(height),
            "params": dict(action_ir.get("params") or {}),
        })
    rec = {
        "id": sample_id,
        "bucket": "tier_b_jedi",
        "source": "xlangai/Jedi",
        "subset": subset,
        "is_refusal": all_refusal,
        "has_refusal": has_refusal,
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
