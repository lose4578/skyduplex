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
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

from skydive.protocol.ir import ActionStep, ActionType, CoordConfig
from skydive.protocol.ticks import AckStatus, format_ack_text

if TYPE_CHECKING:
    import torch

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
    """Return target bbox cells if bbox is present, else `3x3` neighborhood around `(x, y)` (and drag `(end_x, end_y)`)."""
    h_dim, w_dim = grid_hw
    cells: set[Tuple[int, int]] = set()

    def _add_point_neighborhood(nx: float, ny: float) -> None:
        cr = min(h_dim - 1, max(0, int(ny * h_dim)))
        cc = min(w_dim - 1, max(0, int(nx * w_dim)))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h_dim and 0 <= nc < w_dim:
                    cells.add((nr, nc))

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
        _add_point_neighborhood(float(step.x), float(step.y))
        end_x = getattr(step, "end_x", None)
        end_y = getattr(step, "end_y", None)
        if end_x is not None and end_y is not None:
            ex, ey = float(end_x), float(end_y)
            if max(abs(ex), abs(ey)) > 1.0:
                ex, ey = ex / 1000.0, ey / 1000.0
            _add_point_neighborhood(ex, ey)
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

    def allocate_ack_id(self, explicit_id: Optional[int] = None) -> int:
        """Allocate a strictly monotonic unique ack ID across both clicks and zoom observations."""
        if explicit_id is not None:
            ack_id = max(int(explicit_id), self._next_ack_id)
            self._next_ack_id = ack_id + 1
            return ack_id
        ack_id = self._next_ack_id
        self._next_ack_id += 1
        return ack_id

    def reset(self) -> None:
        """Reset ack ID sequence counter and clear action receipt ledger for a new session."""
        self._next_ack_id = 1
        self.ledger.clear()

    def evaluate(
        self,
        step: ActionStep,
        timestamp_sec: float,
        pre_act_embeds: Optional["torch.Tensor"],
        fresh_embeds: Optional["torch.Tensor"],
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
        elif step.action_type in (
            ActionType.ZOOM_CLICK.value,
            ActionType.ZOOM_DOUBLE_CLICK.value,
            ActionType.ZOOM_RIGHT_CLICK.value,
        ):
            # Unmapped local zoom_*click without an active zoom observation must NEVER dispatch.
            status = AckStatus.REJECTED_NO_ACTIVE_ZOOM
        else:
            # Priority 2: Target region visual stability check (point/bbox/drag-end ViT check +
            # explicit pixel_changed_override covering RGB shifts, drag endpoints, & keyboard focus).
            target_changed = bool(pixel_changed_override is True)
            if step.has_point or step.bbox is not None:
                if pre_act_embeds is not None and fresh_embeds is not None:
                    import torch
                    import torch.nn.functional as F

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

    def reject_no_active_zoom(self, step: ActionStep, timestamp_sec: float) -> GuardDecision:
        """Deterministically reject a `zoom_*click` emitted when no active zoom crop exists."""
        action_text = step.render_action_text(self.coord_config, wrap_tags=False)
        return self._reject(action_text, AckStatus.REJECTED_NO_ACTIVE_ZOOM, timestamp_sec)

    def reject_invalid_action(self, action_text: str, timestamp_sec: float) -> GuardDecision:
        """Reject an `<|act|>` block that was cut off or does not parse, so nothing was executed."""
        return self._reject(ledger_excerpt(action_text), AckStatus.REJECTED_INVALID_ACTION, timestamp_sec)

    def _reject(self, action_text: str, status: AckStatus, timestamp_sec: float) -> GuardDecision:
        ack_id = self.allocate_ack_id()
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
            dispatched=False,
            max_target_cos_dist=0.0,
            target_cells=[],
            ack_text=ack_text,
        )


    def recent_ledger_text(self, limit: Optional[int] = None) -> str:
        entries = self.ledger if limit is None else self.ledger[-limit:]
        return "\n".join(e.format_line() for e in entries)


def ledger_excerpt(action_text: str, limit: int = 80) -> str:
    """One-line excerpt of a broken action for the ledger (it may be hundreds of tokens of junk)."""
    s = " ".join(str(action_text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def say_expects_user_reply(text: str) -> bool:
    """Return True when a closed `<|say|>` utterance asks the user a question (`?` / `？`)."""
    cleaned = (text or "").strip().rstrip("\"'”’）)]】")
    return bool(cleaned) and cleaned[-1] in ("?", "？")


@dataclass
class SilenceTransition:
    """State transition result from `DualSilenceController`."""

    effective_mode: str  # "wait" | "sleep" | "active"
    next_heartbeat_delay_sec: Optional[float]  # None iff sleeping
    overridden_sleep_to_wait: bool = False
    completed_goals: Tuple[str, ...] = ()


class DualSilenceController:
    """Exponential-backoff `<|wait|>` (`250ms->30s`) + autonomous or externally-verified `<|sleep|>` controller."""

    def __init__(
        self,
        schedule_sec: Sequence[float] = BACKOFF_SCHEDULE_SEC,
        *,
        allow_autonomous_sleep: bool = True,
    ) -> None:
        if not schedule_sec:
            raise ValueError("schedule_sec must be non-empty")
        self.schedule_sec: Tuple[float, ...] = tuple(float(x) for x in schedule_sec)
        self.allow_autonomous_sleep: bool = bool(allow_autonomous_sleep)
        self._backoff_idx: int = 0
        self.mode: str = "active"  # "active" | "wait" | "sleep"
        self.goal_stack: List[str] = []
        self._acted_or_said_since_user_input: bool = False

    def reset(self) -> None:
        """Reset backoff schedule, silence mode, and goal stack for a new session."""
        self._backoff_idx = 0
        self.mode = "active"
        self.goal_stack.clear()
        self._acted_or_said_since_user_input = False

    @property
    def next_wait_delay_sec(self) -> float:
        """Current scheduled `<|wait|>` backoff interval in seconds."""
        return float(self.schedule_sec[self._backoff_idx])

    @property
    def acted_or_said_since_user_input(self) -> bool:
        """True once the model has emitted at least one `<|act|>` or `<|say|>` since the latest user goal."""
        return self._acted_or_said_since_user_input

    @property
    def forbids_initial_sleep(self) -> bool:
        """True while live autonomous mode has an active user goal with zero `<|act|>`/`<|say|>` emitted yet."""
        return (
            self.allow_autonomous_sleep
            and self.has_active_goals
            and not self._acted_or_said_since_user_input
        )

    def push_goal(self, user_goal: str) -> None:
        """Record a verbatim user goal on the external goal stack, arm first-turn sleep guard, and wake."""
        self.goal_stack.append(user_goal)
        self._acted_or_said_since_user_input = False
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

    def on_model_action_or_say(self) -> None:
        """Record substantive `<|act|>` or `<|say|>` emission since the latest user input and reset backoff."""
        self._acted_or_said_since_user_input = True
        self.on_real_event()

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

        - External-verifier harness mode (`allow_autonomous_sleep=False`): keeps the
          Blueprint §4.3 anti-deadlock override (`<|sleep|>` -> 30s-capped `<|wait|>`) while
          external `goal_stack` is non-empty and `not awaiting_user_reply`.
        - Live autonomous mode (`allow_autonomous_sleep=True`, default):
          - First-turn-after-user-input guard: if `has_active_goals` and `not awaiting_user_reply`
            and `not acted_or_said_since_user_input`, NEVER silently complete/swallow the brand-new
            goal or hibernate — override to a short `schedule_sec[0]` (`250ms`) `<|wait|>` retry
            keeping `goal_stack` intact.
          - Otherwise genuinely enters zero-KV `"sleep"` (`next_heartbeat_delay_sec=None`); when
            `not awaiting_user_reply`, moves active `goal_stack` into `completed_goals` and clears
            `goal_stack` so stale completed goals never pollute subsequent tasks or compaction.
        """
        if (not self.allow_autonomous_sleep) and self.has_active_goals and not awaiting_user_reply:
            self.mode = "wait"
            self._backoff_idx = len(self.schedule_sec) - 1
            return SilenceTransition(
                effective_mode="wait",
                next_heartbeat_delay_sec=self.schedule_sec[-1],
                overridden_sleep_to_wait=True,
            )
        if self.forbids_initial_sleep and not awaiting_user_reply:
            delay = self.schedule_sec[self._backoff_idx]
            if self._backoff_idx < len(self.schedule_sec) - 1:
                self._backoff_idx += 1
            self.mode = "wait"
            return SilenceTransition(
                effective_mode="wait",
                next_heartbeat_delay_sec=delay,
                overridden_sleep_to_wait=True,
                completed_goals=(),
            )
        completed: Tuple[str, ...] = ()
        if self.allow_autonomous_sleep and not awaiting_user_reply and self.has_active_goals:
            completed = tuple(self.goal_stack)
            self.goal_stack.clear()
        self.mode = "sleep"
        self._backoff_idx = 0
        return SilenceTransition(
            effective_mode="sleep",
            next_heartbeat_delay_sec=None,
            overridden_sleep_to_wait=False,
            completed_goals=completed,
        )
