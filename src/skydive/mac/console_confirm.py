"""Sensitive-action confirmation policy for Execute mode (pure; no AppKit).

``off``: no extra step. ``countdown``: actions that *look* consequential get a short countdown
on the page (Esc or a click cancels). ``each``: every real action waits for the user's OK.

What counts as "looks consequential" is a deliberately conservative **heuristic** -- we cannot
read the button under the click, only the action and the model's own words this turn:

* Enter / Return as a key or in a hotkey (``cmd+enter`` …), or typed text ending in a newline;
* the high-risk hotkeys / typed patterns of :func:`skydive.mac.input_control.is_high_risk_action`;
* a click (or click-and-type) while the action's target name or the model's think / say text of
  this turn mentions an intent word (send / delete / submit / pay … and the Chinese equivalents).

The gate is wired into :class:`skydive.mac.console.GatedController` (the console's existing
last-moment dispatch gate), so blocked actions are reported to the model like any other block.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

from skydive.mac.input_control import is_high_risk_action
from skydive.protocol.ir import ActionStep

CONFIRM_MODES = ("off", "countdown", "each")

INTENT_WORDS_EN = ("send", "delete", "remove", "submit", "post", "publish", "pay", "purchase", "buy", "transfer", "erase", "discard")
INTENT_WORDS_ZH = ("发送", "删除", "移除", "提交", "发布", "支付", "付款", "购买", "转账", "清空", "撤回")
ENTER_KEYS = {"enter", "return", "kp_enter", "keypad_enter", "\n", "\r"}
CLICK_ACTIONS = {"click", "left_click", "double_click", "right_click", "click_and_type"}

_EN_RE = re.compile(r"\b(" + "|".join(INTENT_WORDS_EN) + r")(s|es|ed|ing)?\b", re.I)


def intent_word(text: Optional[str]) -> Optional[str]:
    """The first intent word in ``text`` (English as a whole word, Chinese as a substring)."""
    if not text:
        return None
    m = _EN_RE.search(text)
    if m:
        return m.group(1).lower()
    for w in INTENT_WORDS_ZH:
        if w in text:
            return w
    return None


def _keys(step: ActionStep) -> List[str]:
    raw = step.params.get("keys", step.params.get("key", []))
    if isinstance(raw, str):
        raw = raw.split("+") if len(raw) > 1 else [raw]
    return [str(k).strip().lower() for k in raw if str(k)]


def sensitive_reason(step: ActionStep, context: Iterable[Optional[str]] = ()) -> Optional[str]:
    """Why ``step`` should be confirmed (English, translated in the UI), or None. Heuristic."""
    t = step.action_type
    if t in ("key", "hotkey") and any(k in ENTER_KEYS for k in _keys(step)):
        return "presses Enter"
    if t in ("type", "click_and_type"):
        typed = str(step.params.get("text", ""))
        if typed.endswith("\n") or typed.endswith("\r"):
            return "presses Enter"
    if is_high_risk_action(step):
        return "high-risk keys or text"
    if t in CLICK_ACTIONS:
        for src in (step.name, step.think, *context):
            w = intent_word(src)
            if w:
                return f"intent “{w}”"
    return None


def confirm_needed(mode: str, step: ActionStep, context: Iterable[Optional[str]] = (), *, dry_run: bool = False) -> Optional[str]:
    """``None`` (go ahead) or the reason to confirm under ``mode`` (never in Dry-run)."""
    if dry_run or mode not in ("countdown", "each"):
        return None
    why = sensitive_reason(step, context)
    if mode == "each":
        return why or "every action"
    return why


__all__ = ["CONFIRM_MODES", "INTENT_WORDS_EN", "INTENT_WORDS_ZH", "confirm_needed", "intent_word", "sensitive_reason"]
