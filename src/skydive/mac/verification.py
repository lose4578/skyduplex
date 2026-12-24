"""Post-dispatch checks. A guard approval is not evidence of a successful write."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

from skydive.protocol.ir import ActionStep

if TYPE_CHECKING:
    from skydive.mac.backends import MacAgentBackend
    from skydive.mac.selection import Selection


_CELL = re.compile(r"(?<![A-Za-z0-9_])\$?([A-Za-z]{1,3})\$?([1-9][0-9]{0,6})(?![A-Za-z0-9_])")
_POINT = {"click", "double_click", "drag", "right_click", "middle_click"}
_COMBINED = {"click_and_type", "select"}
_KEYS = {"type", "key", "hotkey"} | _COMBINED
_ARROWS = {"left", "right", "up", "down"}
_WRITE = re.compile(
    r"写入|输入|填入|填上|填写|改为|改成|修改|设为|设置|更新|替换|录入|"
    r"\b(?:write|enter|put|change|set|type|fill|update|replace)\b", re.I,
)
_SHEET = re.compile(r"单元格|表格|工作表|订单表|\b(?:calc|spreadsheet|worksheet|cell)\b", re.I)
_DEST_BEFORE = re.compile(
    r"(?:填入|写入到?|输入到|填到|填在|写到|写在|录入到?|在|到|单元格|"
    r"\b(?:into|in|at|to|set|change|update|fill|cell))\s*$", re.I,
)
_DEST_AFTER = re.compile(
    r"^\s*(?:单元格\s*)?(?:改为|改成|设为|设置为|填入|写入|输入|填写|更新为|替换为|中输入|中写入|\bto\b)", re.I,
)
_COMMIT = {"enter", "return", "tab", "shift+tab"}
_SAVE = {"cmd+s", "command+s", "ctrl+s", "control+s"}


def _write_targets(goal: str) -> set[str]:
    """Require explicit destinations for every reference. Leave ambiguous tasks unbound."""
    if not _WRITE.search(goal) or re.search(r"[!:]\s*\$?[A-Za-z]+\$?\d|\d\s*:\s*\$?[A-Za-z]", goal):
        return set()
    cells = set()
    previous = None
    for match in _CELL.finditer(goal):
        col, row = match[1].upper(), match[2]
        if int(row) > 1048576 or (len(col) == 3 and col > "XFD"):
            return set()
        if previous is not None and goal[previous:match.start()].strip().lower() == "to":
            # "Set A1 to B2" uses B2 as a value. "Fill A1 to B2" may describe a range.
            if not re.search(r"\b(?:set|change|update)\s+\$?[a-z]+\$?\d+$", goal[:previous], re.I):
                return set()
            previous = match.end()
            continue
        if not (_DEST_BEFORE.search(goal[:match.start()]) or _DEST_AFTER.match(goal[match.end():])):
            return set()
        cells.add(col + row)
        previous = match.end()
    return cells


def single_write_target(goal: str) -> str | None:
    cells = _write_targets(goal)
    return next(iter(cells)) if len(cells) == 1 else None


def _key(step: ActionStep) -> str:
    if step.action_type == "hotkey":
        keys = step.params.get("keys", [])
        if isinstance(keys, str):
            keys = keys.split("+")
        return "+".join(str(k).strip().lower() for k in keys)
    if step.action_type != "key":
        return ""
    return str(step.params.get("key", "")).strip().lower().removeprefix("arrow")


def _coordinates(address: str) -> tuple[int, int]:
    match = _CELL.fullmatch(address)
    assert match is not None
    letters, row = match.groups()
    col = 0
    for letter in letters:
        col = col * 26 + ord(letter) - ord("A") + 1
    return col, int(row)


class ActionVerifier:
    """Task-local input interlock. It never dispatches, retries or fabricates user input."""

    def __init__(self, reader: Callable[[], Selection | None] | None = None) -> None:
        self.reader = reader
        self.reset("")

    def reset(self, goal: str) -> None:
        self._targets = _write_targets(goal)
        self.target = next(iter(self._targets)) if len(self._targets) == 1 else None
        self._watch = bool(self._targets or (_WRITE.search(goal) and _SHEET.search(goal)))
        self._seen_sheet = False
        self._editing = False
        self._committed = False
        self._pane: str | None = None
        self._window: tuple[str, str] | None = None
        self._pending: int | None = None
        self.failed = False
        self.force_frame = False
        self.holds = 0
        self.evidence: dict = {}

    def _read(self) -> Selection | None:
        if not self._watch:
            return None
        try:
            if self.reader is None:
                from skydive.mac.selection import read_selection

                self.reader = read_selection
            return self.reader()
        except Exception:
            # Once a spreadsheet is in scope, AX timeouts must never release a pending write.
            return None

    def _observe(self, selected: Selection | None) -> dict | None:
        if selected is None and not self._seen_sheet:
            return None
        self._seen_sheet = True
        current = None
        if selected and selected.focused and selected.cell and selected.window:
            identity = (selected.app, selected.window)
            if self._window is None:
                self._window = identity
            if self._window == identity and re.fullmatch("[A-Z]{1,3}[1-9][0-9]{0,6}", selected.cell):
                current = selected.cell
                self._pane = selected.pane
        if not self.target:
            if current:
                return {"kind": "selection_observed", "current": current}
            return {"kind": "selection_unknown"}
        if current is None:
            return {"kind": "selection_unknown", "target": self.target}
        kind = "selection_confirmed" if current == self.target else "selection_mismatch"
        return {"kind": kind, "current": current, "target": self.target}

    def prepare(self, backend: MacAgentBackend, timestamp_s: float) -> bool:
        """Deliver the preceding action's observation once, before decoding the new frame."""
        self.evidence = {}
        seq, self._pending = self._pending, None
        force, self.force_frame = self.force_frame, False
        if seq is not None:
            obs = self._observe(self._read())
            if obs:
                send = getattr(backend, "report_feedback", None)
                sent = bool(send and send(seq, timestamp_s, obs))
                self.evidence.update(source_action_seq=seq, observation=obs, sent=sent)
                mismatch = bool(self._targets and obs.get("current") not in self._targets)
                force |= obs["kind"] == "selection_unknown" or (not sent and mismatch)
        if force:
            self.evidence["force_keyframe"] = True
        return force

    def block_reason(self, step: ActionStep) -> str | None:
        """Re-read at dispatch, including after a slow decode or confirmation dialog."""
        if step.action_type in _POINT and self._watch and self._window is None:
            # Bind before the first click. A click can move focus out of Calc entirely.
            self._observe(self._read())
        key = _key(step)
        if step.action_type not in _KEYS or key in {"esc", "escape"}:
            return None
        if self.failed:
            return "input_blocked"
        selected = self._read()
        if (self._editing and key in _COMMIT | _SAVE and selected and selected.editing
                and self._window and selected.app == self._window[0]
                and self._pane and selected.pane == self._pane):
            self.evidence["editor_verified"] = True
            return None
        obs = self._observe(selected)
        if not obs:
            return None
        self.evidence["pre_input"] = obs
        if step.action_type in _COMBINED:
            # In Calc click_and_type uses Cmd+A, which can select the whole sheet.
            return "input_blocked"
        if self._committed and key in _SAVE and obs.get("current"):
            # Enter often moves one row down. Only saving the bound sheet may bypass the target.
            return None
        current = obs.get("current")
        if current is None:
            return "selection_unknown"
        if not self._targets or current in self._targets:
            return None
        if step.action_type == "key" and key in _ARROWS:
            x, y = _coordinates(current)
            for destination in self._targets:
                tx, ty = _coordinates(destination)
                if {"up": y > ty, "down": y < ty, "left": x > tx, "right": x < tx}[key]:
                    return None
        return "selection_mismatch"

    def completed(self, step: ActionStep, seq: int, dispatched: bool, error: str | None) -> None:
        """Track pointer failures across waits/zooms and request one full observation."""
        kind = step.action_type
        if self.evidence.get("native", {}).get("after_submit") in {"newline", "unchanged", "changed", "unknown"}:
            self.force_frame = True
        if not dispatched:
            if kind in _POINT | _COMBINED or error:
                self.force_frame = True
                if self.evidence.get("native", {}).get("blocked") or error in {
                    "blocked: input_blocked", "blocked: selection_mismatch", "blocked: selection_unknown",
                }:
                    self.holds += 1
                    self.evidence["blocked"] = self.evidence.get("native", {}).get("blocked") or (
                        error or "input_blocked"
                    ).removeprefix("blocked: ")
                else:
                    self.failed = True
                    self.evidence["failure"] = "execution_failed" if error else "guard_rejected"
            return
        if kind in {"click", "double_click", "drag"}:
            self.failed = False
        key = _key(step)
        if self._editing and key in _COMMIT | _SAVE:
            self._editing = False
            self._committed = True
        if kind in _POINT or key in _ARROWS | {"esc", "escape"}:
            self._editing = False
            self._committed = False
            self._pending = seq if self._watch else None
        if kind in {"type", "click_and_type", "select"}:
            self.holds = 0
            self._editing = self._seen_sheet
            self._committed = False
