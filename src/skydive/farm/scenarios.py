"""Exact 6-scenario mix, S1/S2/S3/S4/S5/User-Interrupt planners, and S4 5-section prefix builder."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .apps.registry import (
    EVAL_MODAL_TEMPLATES,
    S3ModalTemplate,
    TRAIN_MODAL_TEMPLATES,
)

# Exact Blueprint §5.2 scenario mix (sums to 1.00).
SCENARIO_MIX: dict[str, float] = {
    "regular_s2": 0.48,     # Includes natural ~1.5% no-op click & ~8% slow-load tail
    "s1": 0.08,             # Pre-dispatch target race / layout shift / modal
    "s3": 0.08,             # Mid-think/mid-say unexpected modal vs twin benign corner micro-change
    "s4_chained": 0.06,     # Cross-boundary 3-4 chained tasks crossing 16K compaction
    "s5": 0.20,             # Statistically independent distractors (530ms cursor, 3-8 phase spinner, >40% scroll storm)
    "user_interrupt": 0.10, # Mid-say / mid-think / mid-act / <|sleep|> user interruption
}

S2_NOOP_CLICK_PROB = 0.015
S2_SLOW_LOAD_PROB = 0.08
S3_OVERSAMPLE_FACTOR = 5
S3_FORK_LOSS_WEIGHT = 1.0 / S3_OVERSAMPLE_FACTOR  # 0.20 strictly on 1st fork token
S4_PREFIX_RATE_TARGET = 0.72  # Blueprint requires >= 70% of all renders to start with s=0 5-section prefix

# Standardized S3 pivot words (Blueprint §5.2: used ONLY on S3 unexpected-change pivots).
S3_PIVOT_EN = "Wait"
S3_PIVOT_ZH = "等等"


@dataclass(frozen=True)
class DistractorEvent:
    """One statistically-independent S5 distractor event scheduled on guest monotonic clock."""

    t_ms: float
    kind: str  # "spinner_start" | "spinner_stop" | "cursor_start" | "cursor_stop" | "scroll_storm" | "benign_corner"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioPlan:
    scenario: str  # one of SCENARIO_MIX keys
    s4_start_prefix: bool
    is_s3_positive: bool = False  # True = unexpected modal, False = twin benign corner micro-change
    s3_modal_template: S3ModalTemplate | None = None
    s3_inject_offset_ms: float | None = None
    s3_pivot_word: str = S3_PIVOT_EN
    s1_shift_before_step: int | None = None
    s1_benign_neighbor_only: bool = False
    s2_noop_prob: float = S2_NOOP_CLICK_PROB
    s2_slow_spike_ms: int = 0
    s5_distractors: tuple[DistractorEvent, ...] = ()
    interrupt_phase: str | None = None  # "say" | "think" | "act" | "sleep"
    chained_count: int = 1
    oversample_copies: int = 1
    s3_fork_loss_weight: float = 1.0


def sample_scenario_name(rng: random.Random) -> str:
    keys = list(SCENARIO_MIX.keys())
    weights = [SCENARIO_MIX[k] for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def sample_s3_modal_template(rng: random.Random, *, eval_only: bool = False) -> S3ModalTemplate:
    pool = EVAL_MODAL_TEMPLATES if eval_only else TRAIN_MODAL_TEMPLATES
    return rng.choice(pool)


def build_independent_s5_distractors(
    rng: random.Random,
    *,
    duration_ms: float = 35000.0,
    density: str = "high",
) -> tuple[DistractorEvent, ...]:
    """Generate S5 distractors strictly INDEPENDENT of action timestamps (Blueprint §5.2 iron rule)."""
    dur = max(4000.0, float(duration_ms))
    n_spinners = rng.randint(2, 4) if density == "high" else rng.randint(0, 1)
    n_scrolls = rng.randint(2, 4) if density == "high" else 0
    n_corners = rng.randint(3, 6) if density == "high" else rng.randint(0, 2)

    events: list[DistractorEvent] = []
    # Independent uniform draws across [400, dur-400] ms (never conditioned on action timing!)
    for _ in range(n_spinners):
        t_start = rng.uniform(400.0, max(500.0, dur - 2200.0))
        spin_dur = rng.uniform(600.0, 2400.0)
        events.append(
            DistractorEvent(
                t_ms=round(t_start, 1),
                kind="spinner_start",
                params={"phases": rng.randint(3, 8), "freq_hz": rng.randint(5, 10)},
            )
        )
        events.append(DistractorEvent(t_ms=round(min(dur - 100.0, t_start + spin_dur), 1), kind="spinner_stop"))

    for _ in range(n_scrolls):
        t_sc = rng.uniform(600.0, max(700.0, dur - 1000.0))
        events.append(
            DistractorEvent(
                t_ms=round(t_sc, 1),
                kind="scroll_storm",
                params={"delta_px": rng.choice([260, 340, 420, 520])},
            )
        )

    for i in range(n_corners):
        t_c = rng.uniform(300.0, dur - 300.0)
        events.append(
            DistractorEvent(
                t_ms=round(t_c, 1),
                kind="benign_corner",
                params={"text": f"Synced {i + 1}s"},
            )
        )

    # Also toggle 530ms cursor blink periodically
    if density == "high":
        t_off = rng.uniform(1000.0, dur * 0.6)
        events.append(DistractorEvent(t_ms=round(t_off, 1), kind="cursor_stop"))
        events.append(DistractorEvent(t_ms=round(min(dur - 200.0, t_off + rng.uniform(800.0, 2500.0)), 1), kind="cursor_start", params={"period_ms": 530}))

    events.sort(key=lambda e: e.t_ms)
    return tuple(events)


def plan_scenario(
    rng: random.Random,
    *,
    scenario: str | None = None,
    estimated_duration_ms: float = 35000.0,
    num_steps: int = 1,
    s4_prefix_rate: float = S4_PREFIX_RATE_TARGET,
    eval_only_modal: bool = False,
    language: str = "en",
) -> ScenarioPlan:
    name = scenario or sample_scenario_name(rng)
    s4_prefix = (rng.random() < s4_prefix_rate) if name != "s4_chained" else True
    slow_spike = rng.randint(900, 3200) if rng.random() < S2_SLOW_LOAD_PROB else 0
    pivot = S3_PIVOT_ZH if language == "zh" else S3_PIVOT_EN

    if name == "regular_s2":
        return ScenarioPlan(
            scenario=name,
            s4_start_prefix=s4_prefix,
            s2_noop_prob=S2_NOOP_CLICK_PROB,
            s2_slow_spike_ms=slow_spike,
            s5_distractors=build_independent_s5_distractors(rng, duration_ms=estimated_duration_ms, density="light"),
        )
    if name == "s1":
        target_step = rng.randint(0, max(0, num_steps - 1))
        return ScenarioPlan(
            scenario=name,
            s4_start_prefix=s4_prefix,
            s1_shift_before_step=target_step,
            s1_benign_neighbor_only=(rng.random() < 0.30),  # Paired negative where unrelated corner shifts
            s2_slow_spike_ms=slow_spike,
        )
    if name == "s3":
        is_pos = rng.random() < 0.50  # 50/50 positive unexpected modal vs twin benign micro-change
        tpl = sample_s3_modal_template(rng, eval_only=eval_only_modal) if is_pos else None
        return ScenarioPlan(
            scenario=name,
            s4_start_prefix=s4_prefix,
            is_s3_positive=is_pos,
            s3_modal_template=tpl,
            s3_inject_offset_ms=round(rng.uniform(40.0, 180.0), 1),
            s3_pivot_word=pivot,
            s2_slow_spike_ms=slow_spike,
            oversample_copies=S3_OVERSAMPLE_FACTOR,
            s3_fork_loss_weight=S3_FORK_LOSS_WEIGHT,
        )
    if name == "s4_chained":
        return ScenarioPlan(
            scenario=name,
            s4_start_prefix=True,
            chained_count=rng.randint(3, 4),
            s2_slow_spike_ms=slow_spike,
        )
    if name == "s5":
        return ScenarioPlan(
            scenario=name,
            s4_start_prefix=s4_prefix,
            s2_slow_spike_ms=slow_spike,
            s5_distractors=build_independent_s5_distractors(rng, duration_ms=estimated_duration_ms, density="high"),
        )
    if name == "user_interrupt":
        return ScenarioPlan(
            scenario=name,
            s4_start_prefix=s4_prefix,
            interrupt_phase=rng.choice(["say", "think", "act", "sleep"]),
            s2_slow_spike_ms=slow_spike,
        )
    raise ValueError(f"Unknown scenario={name!r}")


def decide_s2_recovery(*, is_idempotent: bool) -> str:
    """Blueprint §5.2 no-oracle recovery rule after latency-percentile wait expires."""
    if is_idempotent:
        return "retry_action"
    return "verify_state_before_retry"


def build_s4_five_section_prefix(
    *,
    system_prompt: str,
    goal_stack: list[str],
    receipts: list[dict[str, Any]],
    past_note: str,
    keyframe_placeholder: str = "<0.0 seconds><|vision_start|><|video_pad|><|vision_end|>",
) -> dict[str, Any]:
    """Deterministic Blueprint §4.4 five-section `s=0` compaction prefix."""
    goal_lines = "\n".join(f"- {g}" for g in goal_stack) if goal_stack else "- (none)"
    ledger_lines = (
        "\n".join(
            f"[ack #{r.get('seq', i + 1)}: {r.get('status', 'dispatched')}] "
            f"t={r.get('t_ms', 0.0):.0f}ms {r.get('action', '')}"
            for i, r in enumerate(receipts[-20:])
        )
        if receipts
        else "(no prior actions)"
    )
    note_clean = " ".join(past_note.strip().split()[:150])
    sections = {
        "section1_system": system_prompt.strip(),
        "section2_goal_stack": f"[Goal Stack (verbatim)]\n{goal_lines}",
        "section3_ack_ledger": f"[Action Receipt Ledger]\n{ledger_lines}",
        "section4_note": f"<note>{note_clean}</note>",
        "section5_keyframe": keyframe_placeholder,
    }
    return {
        "cursor_reset_s": 0,
        "sections": sections,
        "text": "\n".join(
            [
                sections["section1_system"],
                sections["section2_goal_stack"],
                sections["section3_ack_ledger"],
                sections["section4_note"],
                sections["section5_keyframe"],
            ]
        ),
    }


def allocate_exact_scenario_schedule(total_renders: int, *, seed: int = 42) -> list[str]:
    """Allocate an exact deterministic list of scenario labels matching SCENARIO_MIX."""
    if total_renders <= 0:
        return []
    keys = list(SCENARIO_MIX.keys())
    raw = {k: SCENARIO_MIX[k] * total_renders for k in keys}
    counts = {k: int(v) for k, v in raw.items()}
    rem = total_renders - sum(counts.values())
    by_frac = sorted(keys, key=lambda k: raw[k] - counts[k], reverse=True)
    for k in by_frac[:rem]:
        counts[k] += 1
    out: list[str] = []
    for k in keys:
        out.extend([k] * counts[k])
    rng = random.Random(f"schedule:{seed}:{total_renders}")
    rng.shuffle(out)
    return out
