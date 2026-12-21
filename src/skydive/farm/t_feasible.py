"""4-step `t_feasible` retiming and exponential backoff `<|wait|>` schedule (Blueprint §4.3 & §6.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Blueprint §4.3 exponential backoff schedule in milliseconds (capped at 30s).
BACKOFF_SCHEDULE_MS: tuple[int, ...] = (250, 500, 1000, 2000, 4000, 8000, 16000, 30000)


@dataclass(frozen=True)
class StepTimingInputs:
    """Observed millisecond timestamps (guest monotonic clock) for one action step."""

    step_idx: int
    # Step 1 (enable edge): when target became interactive in a11y/DOM AND pixels stabilized
    target_enabled_ms: float
    target_pixel_stable_ms: float
    # Step 2 (info edge): last semantic non-volatile visual change after previous dispatch
    last_info_change_ms: float
    # Step 3 (causal lower bound): previous action effect settled & user instruction complete
    prev_effect_settled_ms: float
    user_instruction_done_ms: float = 0.0
    # Frame/tick duration (30 FPS = 33.333 ms)
    tick_ms: float = 1000.0 / 30.0
    # Optional original observed execution time for logging
    observed_exec_ms: float | None = None


@dataclass(frozen=True)
class FeasibleTimingResult:
    step_idx: int
    enable_edge_ms: float
    info_edge_ms: float
    causal_lower_bound_ms: float
    t_feasible_ms: float
    wait_ticks_ms: tuple[float, ...]
    tick_ms: float


def compute_backoff_waits(start_ms: float, end_ms: float) -> tuple[float, ...]:
    """Generate deterministic exponential backoff `<|wait|>` tick timestamps between start_ms and end_ms."""
    if end_ms <= start_ms:
        return ()
    ticks: list[float] = []
    cur = start_ms
    idx = 0
    while cur < end_ms:
        step = BACKOFF_SCHEDULE_MS[min(idx, len(BACKOFF_SCHEDULE_MS) - 1)]
        nxt = cur + step
        if nxt >= end_ms:
            break
        ticks.append(round(nxt, 3))
        cur = nxt
        idx += 1
    return tuple(ticks)


def compute_t_feasible(inputs: StepTimingInputs) -> FeasibleTimingResult:
    """Blueprint §6.1 4-step automatic retiming:

    1. enable_edge = max(target_enabled_ms, target_pixel_stable_ms)
    2. info_edge   = last_info_change_ms
    3. causal_lb   = max(prev_effect_settled_ms, user_instruction_done_ms)
    4. t_feasible  = max(enable_edge, info_edge, causal_lb) + 1 tick
    """
    enable_edge = max(float(inputs.target_enabled_ms), float(inputs.target_pixel_stable_ms))
    info_edge = float(inputs.last_info_change_ms)
    causal_lb = max(float(inputs.prev_effect_settled_ms), float(inputs.user_instruction_done_ms))
    tick = max(1.0, float(inputs.tick_ms))
    t_feas = max(enable_edge, info_edge, causal_lb) + tick
    wait_start = max(float(inputs.prev_effect_settled_ms), float(inputs.user_instruction_done_ms))
    wait_ticks = compute_backoff_waits(wait_start, t_feas)
    return FeasibleTimingResult(
        step_idx=inputs.step_idx,
        enable_edge_ms=round(enable_edge, 3),
        info_edge_ms=round(info_edge, 3),
        causal_lower_bound_ms=round(causal_lb, 3),
        t_feasible_ms=round(t_feas, 3),
        wait_ticks_ms=wait_ticks,
        tick_ms=round(tick, 3),
    )


def retime_script_steps(
    step_events: list[dict[str, Any]],
    *,
    tick_ms: float = 1000.0 / 30.0,
) -> list[FeasibleTimingResult]:
    """Compute `t_feasible` across a list of recorded step timing dicts."""
    results: list[FeasibleTimingResult] = []
    for i, ev in enumerate(step_events):
        inp = StepTimingInputs(
            step_idx=int(ev.get("step_idx", i)),
            target_enabled_ms=float(ev.get("target_enabled_ms", ev.get("prev_effect_settled_ms", 0.0))),
            target_pixel_stable_ms=float(ev.get("target_pixel_stable_ms", ev.get("target_enabled_ms", 0.0))),
            last_info_change_ms=float(ev.get("last_info_change_ms", ev.get("target_pixel_stable_ms", 0.0))),
            prev_effect_settled_ms=float(ev.get("prev_effect_settled_ms", 0.0)),
            user_instruction_done_ms=float(ev.get("user_instruction_done_ms", 0.0)),
            tick_ms=tick_ms,
            observed_exec_ms=ev.get("observed_exec_ms"),
        )
        results.append(compute_t_feasible(inp))
    return results
