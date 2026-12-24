"""Bounded, non-dialogue feedback about the outcome of a guarded GUI action."""

from __future__ import annotations

import math
import re

from skydive.protocol.ticks import AckStatus

_CELL = re.compile(r"([A-Za-z]{1,3})([1-9][0-9]{0,6})")
_KINDS = frozenset({
    "selection_mismatch", "selection_confirmed", "selection_unknown", "selection_observed",
    "input_blocked", "execution_failed",
})
_FAILURES = frozenset({"input_blocked", "execution_failed"})
_REJECTIONS = frozenset(s.value for s in AckStatus if s != AckStatus.DISPATCHED)
_DECLINED = frozenset({"user_declined", "user_declined_risky_action"})
_KNOWN_ERRORS = _REJECTIONS | _DECLINED | {
    "target_changed_during_confirm", "target_changed_during_wait", "missing_zoom_bbox", "zoom_depth_limit", "click_failed",
    "blocked: selection_mismatch", "blocked: selection_unknown", "input_blocked", "execution_failed",
}


def sanitize_action_error(error: object) -> str | None:
    """Keep fixed reason codes only. OS errors can contain private text or protocol tags."""
    if not isinstance(error, str) or not error:
        return None
    if error == "blocked: cancelled by you":
        return "user_declined"
    if error in {"blocked: target_changed_during_wait", "blocked: local_target_changed", "blocked: ax_target_changed"}:
        return "target_changed_during_wait"
    if error in _KNOWN_ERRORS:
        return error
    return "input_blocked" if error.startswith("blocked:") else "execution_failed"


def sanitize_action_feedback(feedback: object) -> dict[str, str] | None:
    """Validate the complete observation. Never stringify or copy extra fields."""
    if not isinstance(feedback, dict) or feedback.keys() - {"kind", "current", "target"}:
        return None
    kind = feedback.get("kind")
    if not isinstance(kind, str) or kind not in _KINDS:
        return None
    result = {"kind": kind}
    for field in ("current", "target"):
        if field in feedback:
            cell = feedback[field]
            match = _CELL.fullmatch(cell) if isinstance(cell, str) else None
            if not match:
                return None
            col, row = match.groups()
            if (len(col) == 3 and col.upper() > "XFD") or int(row) > 1048576:
                return None
            result[field] = cell.upper()
    if kind == "selection_observed" and ("current" not in result or "target" in result):
        return None
    if kind == "selection_unknown" and "current" in result:
        return None
    if kind in _FAILURES and len(result) != 1:
        return None
    if kind in {"selection_confirmed", "selection_mismatch"}:
        if "current" not in result or "target" not in result:
            return None
        same = result["current"] == result["target"]
        if (same and kind == "selection_mismatch") or (not same and kind == "selection_confirmed"):
            return None
    return result


def format_action_feedback(
    action_seq: int,
    dispatched: bool,
    error: str | None = None,
    feedback: dict[str, str] | None = None,
) -> str | None:
    """Describe an OS failure or explicit observation. Ordinary successes and Guard acks stay silent."""
    if type(action_seq) is not int or not 0 < action_seq < 2**63 or not isinstance(dispatched, bool):
        return None
    code = sanitize_action_error(error)
    if code in _REJECTIONS:
        return None
    observation = sanitize_action_feedback(feedback) or {}
    kind = observation.get("kind")
    if kind and (kind in _FAILURES) != (not dispatched):
        return None
    if dispatched and code:
        return None
    if not dispatched and code in _DECLINED:
        return f"[action #{action_seq} aborted before OS dispatch: {code}] 用户已拒绝，请勿重试。"
    if not kind and (dispatched or not code):  # Includes the Mac dry run (False, None).
        return None
    if not dispatched and not kind:
        kind = {
            "blocked: selection_mismatch": "selection_mismatch",
            "blocked: selection_unknown": "selection_unknown",
            "input_blocked": "input_blocked",
        }.get(code, "execution_failed")

    cells = "".join(
        f"，{label} {observation[key]}"
        for key, label in (("current", "当前"), ("target", "目标"))
        if key in observation
    )
    if kind == "selection_mismatch":
        detail = f"选区不符{cells}。若只差一格请用方向键纠正，核验后再输入。"
    elif kind == "selection_unknown":
        detail = f"无法确认选区{cells}。请重新观察，核验后再输入。"
    elif kind == "selection_confirmed":
        detail = f"已确认选区{cells}。"
    elif kind == "selection_observed":
        detail = f"当前选区 {observation['current']}。请核对本步目标，不符时先纠正再输入。"
    elif kind == "input_blocked":
        detail = f"输入已被阻止{cells}。请重新观察并核验目标，不要重复被阻止的操作。"
    elif code in ("target_changed_during_confirm", "target_changed_during_wait"):
        detail = "等待期间目标已变化，请重新观察后再决定下一步。"
    elif code == "click_failed":
        detail = "点击执行失败，请先检查实际画面。若目标仍未选中，先用 zoom 放大，再用 zoom_click 重新选中，核验后再输入。"
    else:
        detail = "执行失败，请先检查屏幕上的实际结果，避免重复操作。"
    prefix = "" if dispatched else "操作未完成。"
    return f"[action #{action_seq}] {prefix}{detail}"


class ActionFeedbackState:
    """Match receipts to the latest approved action, independently of the Guard's ack counter."""

    def __init__(self) -> None:
        self.action_seq = 0
        self.approved = False
        self.timestamp_s = 0.0
        self._succeeded = False
        self.pending: list[str] = []

    def invalidate(self) -> None:
        """A new goal or action supersedes earlier observations, even before the next Guard."""
        self.approved = False
        self.pending.clear()

    def on_guard(self, action_seq: int, timestamp_s: float, dispatched: bool) -> None:
        if action_seq <= self.action_seq:
            return
        self.invalidate()
        self.action_seq = action_seq
        self.approved = dispatched
        self.timestamp_s = timestamp_s
        self._succeeded = False

    def record(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: str | None = None,
        feedback: dict[str, str] | None = None,
    ) -> bool:
        if (
            not self.approved or action_seq != self.action_seq
            or not math.isfinite(timestamp_s) or timestamp_s < self.timestamp_s
            or (self._succeeded and (not dispatched or feedback is None))
        ):
            return False
        text = format_action_feedback(action_seq, dispatched, error, feedback)
        if not dispatched and text is None:
            self.invalidate()  # A dry run or rejected action never reached the OS.
        elif dispatched and feedback is None and not error:
            # An ordinary success is silent and allows one subsequent observation.
            self._succeeded = True
            self.timestamp_s = timestamp_s
        if text is None:
            return False
        # A failure or a verified selection is terminal. A replay cannot supersede either one.
        self.approved = False
        self.timestamp_s = timestamp_s
        self.pending.append(text)
        return True
