"""`+16.7ms` fresh-frame dispatch guard, action ack ledger, and dual-silence state machine.

Blueprint §4.3 exact invariants:
1. `+16.7 ms` Fresh-Frame Guard (eliminating blind-window misclicks):
   - Upon `<|/act|>` closure, wait for the 1st fresh 30-FPS frame captured AFTER close timestamp
     (mean +16.7ms, max +33.3ms).
   - Check 1: If user input arrived during the atomic window -> REJECT with
     `AckStatus.REJECTED_USER_INPUT_PENDING` (`[ack #k: rejected: user_input_pending]`).
   - Check 2: If action has screen coords/bbox, compare target bbox (or 3x3 grid neighborhood)
     in `fresh_embeds` vs `pre_act_embeds` (last frame seen before `<|act|>` started). If cosine
     distance exceeds `tau_target_changed` -> REJECT with `AckStatus.REJECTED_TARGET_CHANGED`
     (`[ack #k: rejected: target_changed]`).
   - Check 3: Otherwise -> APPROVE (`AckStatus.DISPATCHED`, `[ack #k: dispatched]`).
   - Compound open-loop 2-step actions (`click_and_type`) increment `#k` sequentially per step.
2. Dual-Silence State Machine (`<|wait|>` vs `<|sleep|>`):
   - `<|wait|>`: exponential backoff heartbeat schedule
     `250ms -> 500ms -> 1s -> 2s -> 4s -> 8s -> 16s -> 30s (cap)`.
     Reset immediately to `250ms` upon any real event (visual delta, user input, ack) or
     non-`<|wait|>` model output.
   - `<|sleep|>`: zero-KV hibernation ONLY when the external user goal stack is empty (or waiting
     for user reply). Engine-level anti-deadlock override: if `goal_stack` is non-empty and the
     model mistakenly emits `<|sleep|>`, override and run as `30s`-capped `<|wait|>`!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from skydive.protocol.ir import ActionStep, ActionType, CoordConfig
from skydive.protocol.ticks import AckStatus, format_ack_text

# Blueprint §4.3 exact exponential backoff wait heartbeat schedule (seconds).
BACKOFF_SCHEDULE_SEC: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0)


@dataclass
class ActionLedgerEntry:
    """Engine-maintained action ack record preserved verbatim across 16K compaction."""

    ack_id: int
    timestamp_sec: float
    action_text: str
    status: AckStatus

    def format_line(self) -> str:
        return (
            f"{format_ack_text(self.ack_id, self.status)} "
            f"t={self.timestamp_sec * 1000.0:.0f}ms {self.action_text}"
        )


@dataclass
class GuardDecision:
    """Outcome of the `+16.7ms` fresh-frame pre-dispatch guard."""

    ack_id: int
    status: AckStatus
    dispatched: bool
    max_target_cos_dist: float
    target_cells: List[Tuple[int, int]]
    ack_text: str


def _target_grid_cells(
    step: ActionStep,
    grid_hw: Tuple[int, int],
) -> List[Tuple[int, int]]:
    """Return target bbox cells if bbox is present, else `3x3` neighborhood around `(x, y)`."""
    h_dim, w_dim = grid_hw
    cells: set[Tuple[int, int]] = set()
    if step.bbox is not None:
        x1, y1, x2, y2 = step.bbox
        r_lo = max(0, int(y1 * h_dim))
        r_hi = min(h_dim - 1, int(y2 * h_dim))
        c_lo = max(0, int(x1 * w_dim))
        c_hi = min(w_dim - 1, int(x2 * w_dim))
        for r in range(r_lo, r_hi + 1):
            for c in range(c_lo, c_hi + 1):
                cells.add((r, c))
    elif step.has_point:
        assert step.x is not None and step.y is not None
        cr = min(h_dim - 1, max(0, int(step.y * h_dim)))
        cc = min(w_dim - 1, max(0, int(step.x * w_dim)))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h_dim and 0 <= nc < w_dim:
                    cells.add((nr, nc))
    return sorted(cells)


class FreshFrameGuard:
    """Deterministic `+16.7ms` fresh-frame pre-dispatch verifier and ack ledger."""

    def __init__(
        self,
        tau_target_changed: float = 0.06,
        max_ledger_entries: int = 32,
        coord_config: CoordConfig = CoordConfig(),
    ) -> None:
        self.tau_target_changed = float(tau_target_changed)
        self.max_ledger_entries = int(max_ledger_entries)
        self.coord_config = coord_config
        self._next_ack_id: int = 1
        self.ledger: List[ActionLedgerEntry] = []

    @property
    def next_ack_id(self) -> int:
        return self._next_ack_id

    def reset(self) -> None:
        """Reset ack ID sequence counter and clear action receipt ledger for a new session."""
        self._next_ack_id = 1
        self.ledger.clear()

    def evaluate(
        self,
        step: ActionStep,
        timestamp_sec: float,
        pre_act_embeds: Optional[torch.Tensor],
        fresh_embeds: Optional[torch.Tensor],
        user_input_pending: bool = False,
        pixel_changed_override: Optional[bool] = None,
    ) -> GuardDecision:
        """Verify fresh post-`<|/act|>` frame before OS/browser injection.

        This is the training-aligned 1-ack-per-`<|act|>` default (matching Bucket 1
        online/offline guard receipts, including compound `click_and_type` actions).

        Args:
            step: Parsed `ActionStep` from the closed `<|act|>...<|/act|>` block.
            timestamp_sec: Fresh-frame timestamp in seconds (strictly after `<|/act|>` close).
            pre_act_embeds: `[H_merged, W_merged, D]` embeddings from last frame seen BEFORE `<|act|>`.
            fresh_embeds: `[H_merged, W_merged, D]` embeddings of the fresh post-close 30-FPS frame.
            user_input_pending: True if new user input arrived during the atomic action window.
            pixel_changed_override: Optional direct pixel-diff detector boolean if ViT embeds unavailable.
        """
        ack_id = self._next_ack_id
        self._next_ack_id += 1
        action_text = step.render_action_text(self.coord_config, wrap_tags=False)

        target_cells: List[Tuple[int, int]] = []
        max_cos_dist = 0.0

        # Priority 1: Pending user input always preempts dispatch.
        if user_input_pending:
            status = AckStatus.REJECTED_USER_INPUT_PENDING
        else:
            # Priority 2: Target region visual stability check for coordinate-bearing actions.
            target_changed = False
            if step.has_point or step.bbox is not None:
                if pre_act_embeds is not None and fresh_embeds is not None:
                    h_dim, w_dim, _ = fresh_embeds.shape
                    target_cells = _target_grid_cells(step, (h_dim, w_dim))
                    if target_cells:
                        rows = torch.tensor([r for r, _ in target_cells], device=fresh_embeds.device)
                        cols = torch.tensor([c for _, c in target_cells], device=fresh_embeds.device)
                        v_pre = pre_act_embeds[rows, cols].float()
                        v_fresh = fresh_embeds[rows, cols].float()
                        cos_dists = (1.0 - F.cosine_similarity(v_pre, v_fresh, dim=-1, eps=1e-8)).clamp(min=0.0)
                        max_cos_dist = float(cos_dists.max().item())
                        if max_cos_dist > self.tau_target_changed:
                            target_changed = True
                if pixel_changed_override is True:
                    target_changed = True
            status = AckStatus.REJECTED_TARGET_CHANGED if target_changed else AckStatus.DISPATCHED

        ack_text = format_ack_text(ack_id, status)
        self.ledger.append(
            ActionLedgerEntry(
                ack_id=ack_id,
                timestamp_sec=timestamp_sec,
                action_text=action_text,
                status=status,
            )
        )
        if len(self.ledger) > self.max_ledger_entries:
            self.ledger = self.ledger[-self.max_ledger_entries :]

        return GuardDecision(
            ack_id=ack_id,
            status=status,
            dispatched=(status == AckStatus.DISPATCHED),
            max_target_cos_dist=max_cos_dist,
            target_cells=target_cells,
            ack_text=ack_text,
        )

    def evaluate_compound(
        self,
        step: ActionStep,
        timestamp_sec: float,
        pre_act_embeds: Optional[torch.Tensor],
        fresh_embeds: Optional[torch.Tensor],
        user_input_pending: bool = False,
    ) -> List[GuardDecision]:
        """Backward-compatible helper splitting `click_and_type` into 2 sequential acks.

        Note: Online inference and Bucket 1 training use `evaluate()` (1 ack per `<|act|>` block)
        as the canonical default. Keep this method only for legacy callers/tests expecting split acks.
        """
        if step.action_type != ActionType.CLICK_AND_TYPE.value:
            return [
                self.evaluate(
                    step=step,
                    timestamp_sec=timestamp_sec,
                    pre_act_embeds=pre_act_embeds,
                    fresh_embeds=fresh_embeds,
                    user_input_pending=user_input_pending,
                )
            ]

        click_sub = ActionStep(
            action_type=ActionType.CLICK,
            width=step.width,
            height=step.height,
            x=step.x,
            y=step.y,
            bbox=step.bbox,
        )
        d_click = self.evaluate(
            step=click_sub,
            timestamp_sec=timestamp_sec,
            pre_act_embeds=pre_act_embeds,
            fresh_embeds=fresh_embeds,
            user_input_pending=user_input_pending,
        )
        if not d_click.dispatched:
            return [d_click]

        type_sub = ActionStep(
            action_type=ActionType.TYPE,
            width=step.width,
            height=step.height,
            params={"text": step.params.get("text", "")},
        )
        d_type = self.evaluate(
            step=type_sub,
            timestamp_sec=timestamp_sec,
            pre_act_embeds=fresh_embeds,
            fresh_embeds=fresh_embeds,
            user_input_pending=user_input_pending,
        )
        return [d_click, d_type]

    def recent_ledger_text(self, limit: Optional[int] = None) -> str:
        entries = self.ledger if limit is None else self.ledger[-limit:]
        return "\n".join(e.format_line() for e in entries)


@dataclass
class SilenceTransition:
    """State transition result from `DualSilenceController`."""

    effective_mode: str  # "wait" | "sleep" | "active"
    next_heartbeat_delay_sec: Optional[float]  # None iff sleeping
    overridden_sleep_to_wait: bool = False


class DualSilenceController:
    """Exponential-backoff `<|wait|>` (`250ms->30s`) + goal-stack-guarded `<|sleep|>` controller."""

    def __init__(self, schedule_sec: Sequence[float] = BACKOFF_SCHEDULE_SEC) -> None:
        if not schedule_sec:
            raise ValueError("schedule_sec must be non-empty")
        self.schedule_sec: Tuple[float, ...] = tuple(float(x) for x in schedule_sec)
        self._backoff_idx: int = 0
        self.mode: str = "active"  # "active" | "wait" | "sleep"
        self.goal_stack: List[str] = []

    def reset(self) -> None:
        """Reset backoff schedule, silence mode, and goal stack for a new session."""
        self._backoff_idx = 0
        self.mode = "active"
        self.goal_stack.clear()

    @property
    def next_wait_delay_sec(self) -> float:
        """Current scheduled `<|wait|>` backoff interval in seconds."""
        return float(self.schedule_sec[self._backoff_idx])

    def push_goal(self, user_goal: str) -> None:
        """Record a verbatim user goal on the external goal stack and wake from sleep."""
        self.goal_stack.append(user_goal)
        self.on_real_event()

    def clear_goals(self) -> None:
        """Mark all active user goals complete."""
        self.goal_stack.clear()

    def pop_goal(self) -> Optional[str]:
        return self.goal_stack.pop() if self.goal_stack else None

    @property
    def has_active_goals(self) -> bool:
        return len(self.goal_stack) > 0

    def on_real_event(self) -> None:
        """Reset backoff to 250ms on any visual delta, user input, ack, or non-wait output."""
        self._backoff_idx = 0
        self.mode = "active"

    def on_wait_emitted(self) -> SilenceTransition:
        """Handle model emitting `<|wait|>`: return current backoff interval and advance schedule."""
        delay = self.schedule_sec[self._backoff_idx]
        if self._backoff_idx < len(self.schedule_sec) - 1:
            self._backoff_idx += 1
        self.mode = "wait"
        return SilenceTransition(
            effective_mode="wait",
            next_heartbeat_delay_sec=delay,
            overridden_sleep_to_wait=False,
        )

    def on_sleep_emitted(self, awaiting_user_reply: bool = False) -> SilenceTransition:
        """Handle model emitting `<|sleep|>`.

        Blueprint §4.3 anti-deadlock rule:
        - Allowed ONLY when external `goal_stack` is empty OR `awaiting_user_reply=True`.
        - If active goals remain, override to `30s`-capped `<|wait|>`!
        """
        if self.has_active_goals and not awaiting_user_reply:
            self.mode = "wait"
            self._backoff_idx = len(self.schedule_sec) - 1
            return SilenceTransition(
                effective_mode="wait",
                next_heartbeat_delay_sec=self.schedule_sec[-1],
                overridden_sleep_to_wait=True,
            )
        self.mode = "sleep"
        self._backoff_idx = 0
        return SilenceTransition(
            effective_mode="sleep",
            next_heartbeat_delay_sec=None,
            overridden_sleep_to_wait=False,
        )
