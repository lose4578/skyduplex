"""Local macOS actions, inside the existing approval and fresh-frame boundary.

Keep control handles, field contents and snapshot digests out of the event stream.
A successful OS call alone never arms a message submission.
"""

from __future__ import annotations

import re
import time
from typing import Callable, NoReturn

from skydive.mac import ax_controls as controls
from skydive.mac import ax_text as text
from skydive.protocol.ir import ActionStep


_DING = "com.alibaba.DingTalkMac"
_POINTER = {"click", "double_click", "click_and_type", "select"}


def _front_app() -> str:
    try:
        import AppKit
    except ImportError:
        return ""

    front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    return str(front.bundleIdentifier() or "") if front else ""


def _enter(step: ActionStep) -> bool:
    if step.action_type == "key":
        keys = str(step.params.get("key", "")).split("+")
    elif step.action_type == "hotkey":
        keys = step.params.get("keys", [])
        if isinstance(keys, str):
            keys = keys.split("+")
    else:
        return False
    keys = [str(k).lower().strip() for k in keys]
    return any(k in ("enter", "return", "numpadenter") for k in keys) and "shift" not in keys


def _composer(field: text.TextSnapshot | None) -> bool:
    return bool(field and field.app == _DING and field.role == "AXTextArea")


def _continue_send(message: str) -> bool:
    """A narrow continuation of an existing draft, never permission to dispatch."""
    return bool(re.fullmatch(
        r"(?:(?:还)?(?:没|未)(?:有|能|法)?(?:发|发送|送)(?:出|出去|成功)?(?:啊|呀|呢)?[，,。！!\s]*)?"
        r"(?:请|帮我)?(?:继续|现在|直接)?(?:点击|点一下|点)?发送(?:按钮|出去|吧)?[。！!]*"
        r"|(?:please )?(?:click )?send(?: it| now)?[.!]*",
        message.strip(), re.IGNORECASE,
    ))


class NativeActions:
    """One instance per real Mac input controller. Reset on each new task."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.draft: text.TextSnapshot | None = None
        self.button_only = False
        self.write_failed = False
        self.submitted: text.TextSnapshot | None = None
        self.attempts: set[tuple[str, int, int, bytes]] = set()
        self.evidence: dict = {}

    def follow_up(self, message: str) -> None:
        # Keep the deduplication history for this task. A new task calls reset().
        # Focus can temporarily belong to the Console while the user speaks or types.
        # The actual submit must revalidate the live editor and the send button.
        if _composer(self.draft) and not self.write_failed and _continue_send(message):
            self.button_only = True
        else:
            self.draft = None
            self.button_only = False
        self.evidence = {}

    def _block(self, reason: str) -> NoReturn:
        if reason in {"draft_protected", "draft_changed", "ax_target_changed", "ax_focus_unverified"}:
            self.write_failed = True
        self.evidence["blocked"] = reason
        raise RuntimeError("blocked: " + reason)

    def _submit(self, step: ActionStep, target: controls.AXControl | None, dispatch: Callable) -> None:
        proof = self.draft
        if self.button_only and target is None:
            self._block("use_send_button")
        if (self.submitted or self.write_failed or not proof or proof.empty
                or proof.subrole == "AXSearchField" or proof.role == "AXSearchField"
                or (proof.app == _DING and not _composer(proof))):
            self._block("draft_unverified")
        if target and (target.pid, target.window) != (proof.pid, proof.window):
            self._block("draft_changed")
        receipt = proof.submission_key()
        if receipt in self.attempts:
            self._block("duplicate_draft")
        if not text.verify_text_snapshot(proof):
            self._block("draft_changed")
        if target and not controls.same_control(target, controls.hit_test(target.x, target.y)):
            self._block("ax_target_changed")
        # Consume before the call. A late OS error must not trigger a second send.
        self.draft = None
        self.button_only = False
        self.submitted = proof
        self.attempts.add(receipt)
        self.evidence["draft_verified"] = True
        dispatch(step)
        # Record only what can actually be observed. A cleared field is not a
        # delivery receipt, and a slow UI must never cause an automatic resend.
        for delay in (0, .05, .12):
            if delay:
                time.sleep(delay)
            current = text.read_text_snapshot(proof)
            if current != proof:
                break
        self.evidence["after_submit"] = (
            "unknown" if current is None else "empty" if current.empty
            else "unchanged" if current == proof else "changed"
        )
        if (target is None and _composer(proof) and current and current != proof
                and text.is_newline_edit(proof, current)):
            # Return just appended a newline in this editor. Leave the original
            # fingerprint consumed, and allow only a separately requested click.
            self.submitted = None
            self.draft = current
            self.button_only = True
            self.evidence["after_submit"] = "newline"

    def _write(self, step: ActionStep, target: controls.AXControl | None,
               type_unicode: Callable[[str], None], can_dispatch: Callable[[], bool]) -> None:
        value = str(step.params.get("value", step.params.get("text", "")))
        before = text.read_text_snapshot()
        replace = step.action_type in ("click_and_type", "select")
        if (before and self.attempts and before.role == "AXTextArea"
                and before.submission_key(value) in self.attempts):
            self._block("duplicate_draft")
        if target and target.is_text:
            if (not before or (target.pid, target.window, target.element)
                    != (before.pid, before.window, before.element)):
                self._block("ax_target_changed")
        if _composer(before):
            if not before.empty and before != self.draft:
                self._block("draft_protected")
            if before == self.draft and text.matches_text(before, value):
                self.write_failed = False
                self.evidence.update(method="unchanged", text_verified=True)
                return
        self.draft = None
        self.button_only = False
        result = text.write_text(value, replace=replace, fallback=lambda: type_unicode(value),
                                 expected=before, require_snapshot=True, can_dispatch=can_dispatch)
        self.evidence.update(method=result.method, text_verified=result.verified)
        if result.status == "unsupported" and not before and result.app != _DING and not replace:
            # Canvas editors and Calc have their own input model. Never select-all
            # and erase a document to emulate an unsupported replacement.
            self.evidence["method"] = "quartz_unverified"
            type_unicode(value)
            self.write_failed = False
            return
        if not result.verified or result.snapshot is None:
            self.evidence["text_error"] = result.error
            self._block("user_override" if result.error == "cancelled" else "text_unverified")
        self.write_failed = False
        self.submitted = None
        self.draft = result.snapshot
        if self.draft.is_spotlight_query:
            self.evidence["spotlight_query"] = True

    def execute(
        self, step: ActionStep, point: tuple[float, float] | None, *,
        dispatch: Callable[[ActionStep], None], after_focus: Callable[[], None],
        type_unicode: Callable[[str], None], can_dispatch: Callable[[], bool],
    ) -> None:
        self.evidence = {}
        kind = step.action_type
        if kind in ("type", "click_and_type", "select"):
            # Even a failed focus request invalidates permission to submit the old draft.
            self.write_failed = True
        target = controls.hit_test(*point) if point and kind in _POINTER else None
        if target:
            if not target.enabled:
                self._block("ax_disabled")
            if target.is_secure and kind in ("click_and_type", "select"):
                self._block("secure")
            if target.is_send:
                if kind != "click":
                    self._block("unsafe_submit")
                self._submit(step, target, dispatch)
                return

        if _enter(step):
            if self.write_failed:
                self._block("text_unverified")
            if _composer(self.draft) or _front_app() == _DING:
                current = text.read_text_snapshot()
                if not current:
                    self._block("draft_unverified")
                if _composer(self.draft) or _composer(current):
                    self._submit(step, None, dispatch)
                    return

        if kind in ("type", "click_and_type", "select"):
            if kind != "type":
                # Never replace whatever was focused before a coordinate-only
                # click. Ask for a separate click and input on opaque widgets.
                if not target or not target.is_text:
                    self._block("ax_unverified")
                if kind == "select" and target.role != "AXComboBox":
                    self._block("ax_unverified")
                if target.can_focus:
                    result = controls.try_focus(target, can_dispatch=can_dispatch)
                    if result.error or (result.attempted and not result.succeeded):
                        self._block(result.error or "ax_unverified")
                    focused = result.succeeded
                else:
                    focused = False
                if not focused:
                    dispatch(ActionStep(action_type="click", x=step.x, y=step.y))
                self.evidence["focus"] = "AXFocused" if focused else "quartz"
                after_focus()
                if not controls.is_focused(target):
                    self._block("ax_target_changed")
            self._write(step, target, type_unicode, can_dispatch)
            if kind == "select":
                # Select includes Return. Only commit to the same verified combo box.
                proof, self.draft = self.draft, None
                if not proof or proof.role != "AXComboBox" or not text.verify_text_snapshot(proof):
                    self._block("ax_target_changed")
                dispatch(ActionStep(action_type="key", params={"key": "return"}))
            return

        if kind in ("click", "double_click"):
            if ((self.write_failed or _composer(self.draft) or _composer(self.submitted))
                    and (not target or (not target.is_text and not target.can_press))
                    and (target.app if target else _front_app()) in ("", _DING)):
                # An opaque chat view cannot distinguish a Send button from
                # other controls. Avoid unverified and repeated submission.
                self._block("ax_unverified")
            if kind == "click" and target and target.can_press and not step.is_non_idempotent:
                result = controls.try_press(target, can_dispatch=can_dispatch)
                if result.error or (result.attempted and not result.succeeded):
                    self._block(result.error or "ax_unverified")
                if result.succeeded:
                    self.evidence["method"] = "AXPress"
                    return
        dispatch(step)
