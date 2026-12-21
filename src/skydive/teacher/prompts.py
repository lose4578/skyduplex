"""Prompt builders for Phase 1 teacher scripts, Phase 3 pixel-only CoT rewrite, S4 notes, and OneStreamer onset."""

from __future__ import annotations

import json
from typing import Any

from .client import encode_image_bytes

# Standardized S3 interruption pivot words forbidden at the start of regular non-S3 thoughts.
S3_PIVOT_EN = "Wait"
S3_PIVOT_ZH = "等等"

PHASE1_SYSTEM_PROMPT = """You are a precise GUI automation teacher operating a local deterministic web app.
You receive:
1. A viewport screenshot (1280x704 or specified dimensions).
2. A STRICTLY viewport-visible, unoccluded DOM/accessibility element list (with selector, role, name, text, normalized bbox [x1,y1,x2,y2], and enabled/value state).
3. The user goal and recent action history.

Return ONLY a single JSON object describing the next action:
{
  "action_type": "click" | "double_click" | "type" | "select" | "scroll" | "key" | "wait" | "done",
  "selector": "<CSS/data-testid selector from visible list, or null>",
  "a11y_id": "<element id from visible list, or null>",
  "role": "<role or null>",
  "name": "<accessible name or null>",
  "point_norm": [x, y],   // normalized [0, 1] target center
  "text": "<text to type or option value, or null>",
  "scroll_dy": 0,         // pixels (+ down, - up)
  "key": "<key name e.g. Enter/Escape, or null>",
  "is_idempotent": true,  // false for send/submit/delete/checkout/pay/save-overwrite
  "reason": "<brief internal reason>"
}
Rules:
- Only interact with elements present in the visible unoccluded list.
- If a modal or confirmation dialog blocks the goal, handle it appropriately.
- Never repeat non-idempotent actions (send, delete, submit order, save) without first verifying state.
- Output "done" only when the requested task is visibly complete in the app state."""

PHASE3_REWRITER_SYSTEM_PROMPT = """You are a pixel-only reasoning writer for a real-time GUI agent.
You ONLY see rendered video frame screenshot(s) and the user goal plus the action about to be taken (as normalized coordinates / action type).
You DO NOT have DOM, HTML, CSS selectors, accessibility trees, or backend state.

Write a concise, strictly pixel-grounded <think> reasoning trace (15 to 35 words/tokens).
HARD RULES:
1. Ground every claim ONLY in visible pixels (labels, colors, layout, positions, visible numbers, open dialogs, button text).
2. NEVER mention HTML tags, CSS selectors, data-testid, DOM, aria-label, a11y, backend IDs, database fields, API responses, or hidden attributes.
3. For regular (non-interruption) steps, DO NOT start your thought with "Wait" or "等等".
4. Only for scheduled S3 interruption steps (flagged is_s3_interrupt=true), begin the pivoted clause after the unexpected visual frame with "Wait" (English) or "等等" (Chinese).

Return ONLY JSON:
{"think": "<15-35 token pixel-grounded reasoning>", "should_drop": false}"""

PHASE3_REPRODUCER_SYSTEM_PROMPT = """You are an independent pixel-only action verifier.
Given ONLY a rendered screenshot, the user goal, and a candidate reasoning trace (<think>), predict the exact next action and normalized target point [x, y] in [0, 1].
You have NO DOM, selectors, or backend information.

Return ONLY JSON:
{
  "action_type": "click" | "double_click" | "type" | "select" | "scroll" | "key" | "wait" | "done",
  "point_norm": [x, y],
  "confidence": 0.0
}"""

S4_NOTE_SYSTEM_PROMPT = """You are writing a compact past-tense progress summary (<note>) for a long-running GUI agent at a 16K KV compaction boundary.
You ONLY see events strictly BEFORE the compaction timestamp.
HARD RULES:
1. Strictly past tense only — describe completed steps and observed visible facts.
2. NEVER mention or speculate about future events, upcoming steps, or anything not in the provided history.
3. Maximum 150 words. Keep critical values (IDs, names, counts, statuses) exact.
Return ONLY JSON: {"note": "<past-tense summary <=150 words>"}"""


def build_phase1_step_messages(
    *,
    screenshot_png: bytes,
    visible_elements: list[dict[str, Any]],
    goal: str,
    history: list[dict[str, Any]],
    width: int = 1280,
    height: int = 704,
) -> list[dict[str, Any]]:
    payload_text = (
        f"Goal: {goal}\n"
        f"Viewport: {width}x{height}\n"
        f"Recent actions ({len(history)}): {json.dumps(history[-8:], ensure_ascii=False)}\n"
        f"Visible unoccluded elements ({len(visible_elements)}):\n"
        f"{json.dumps(visible_elements, ensure_ascii=False)}"
    )
    return [
        {"role": "system", "content": PHASE1_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": payload_text},
                encode_image_bytes(screenshot_png, mime_type="image/png"),
            ],
        },
    ]


def build_phase3_rewrite_messages(
    *,
    frame_png: bytes,
    goal: str,
    action_type: str,
    point_norm: list[float] | None,
    action_text: str | None = None,
    is_s3_interrupt: bool = False,
    prev_frame_png: bytes | None = None,
    language: str = "en",
) -> list[dict[str, Any]]:
    # STRICT PRIVILEGE BOUNDARY: zero DOM/a11y/selector fields ever enter this prompt!
    pivot_hint = ""
    if is_s3_interrupt:
        pivot = S3_PIVOT_ZH if language == "zh" else S3_PIVOT_EN
        pivot_hint = f'This is an S3 interruption step. Begin the pivot clause with "{pivot}".\n'
    desc = (
        f"Goal: {goal}\n"
        f"Action: {action_type}, target_norm={point_norm}"
        + (f", text={action_text!r}" if action_text else "")
        + f"\nis_s3_interrupt={str(is_s3_interrupt).lower()}\n"
        + pivot_hint
        + "Write a 15-35 token pixel-grounded <think>."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": desc}]
    if prev_frame_png is not None:
        content.append({"type": "text", "text": "Previous frame:"})
        content.append(encode_image_bytes(prev_frame_png, mime_type="image/png"))
        content.append({"type": "text", "text": "Current frame:"})
    content.append(encode_image_bytes(frame_png, mime_type="image/png"))
    return [
        {"role": "system", "content": PHASE3_REWRITER_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_phase3_reproducer_messages(
    *,
    frame_png: bytes,
    goal: str,
    think_text: str,
) -> list[dict[str, Any]]:
    # STRICT PRIVILEGE BOUNDARY: only pixels + goal + rewritten think.
    return [
        {"role": "system", "content": PHASE3_REPRODUCER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Goal: {goal}\nCandidate <think>: {think_text}\nPredict the exact action and [x, y].",
                },
                encode_image_bytes(frame_png, mime_type="image/png"),
            ],
        },
    ]


def build_s4_note_messages(
    *,
    goal_stack: list[str],
    past_receipts: list[dict[str, Any]],
    past_observations: list[str],
) -> list[dict[str, Any]]:
    text = (
        f"Active goal stack (verbatim): {json.dumps(goal_stack, ensure_ascii=False)}\n"
        f"Past action receipts: {json.dumps(past_receipts, ensure_ascii=False)}\n"
        f"Past visible observations: {json.dumps(past_observations, ensure_ascii=False)}\n"
        "Write the past-tense <note> (<=150 words)."
    )
    return [
        {"role": "system", "content": S4_NOTE_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def build_onestreamer_onset_messages(
    *,
    frame_png: bytes,
    event_description: str,
    timestamp_s: float,
) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": (
                "You judge whether a target event is currently visible in a single video frame. "
                "Use ONLY visible pixels (no audio/subtitles/assumptions). "
                'Return JSON only: {"visible": true|false, "confidence": 0.0-1.0, "evidence": "<short>"}'
            ),
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Target event: {event_description}\nFrame time: {timestamp_s:.3f}s\nIs the event visibly occurring/started in this exact frame?",
                },
                encode_image_bytes(frame_png, mime_type="image/png"),
            ],
        },
    ]


def build_onestreamer_predictability_messages(
    *,
    frame_png: bytes,
    event_description: str,
) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": (
                "Classify whether the described event has ALREADY visibly occurred in this image. "
                'Return JSON only: {"status": "not_yet"|"occurred"|"unclear", "evidence": "<short>"}'
            ),
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Event: {event_description}"},
                encode_image_bytes(frame_png, mime_type="image/png"),
            ],
        },
    ]
