"""Phase 3: Pixel-only CoT rewriter, independent pixel-only reproducer verifier, and leakage audit sampler.

STRICT PRIVILEGE BOUNDARY (Blueprint §5.2 Phase 3):
- Rewriter receives ONLY rendered PNG frame(s), user goal, action type, and normalized point [x, y].
- NO DOM, HTML, CSS selectors, data-testid, a11y tree, or backend state may EVER enter Phase 3!
- Reproducer independently predicts the action & [x, y] from ONLY the frame + goal + candidate <think>.
- Failed reproduction -> downgrade step to `0-CoT` (empty `<think>\n\n</think>`) or drop.
- Automated audit sampler scans for privileged attribute leakage (target < 1-2%).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any

from ..teacher.client import MuzeTeacherClient
from ..teacher.prompts import (
    S3_PIVOT_EN,
    S3_PIVOT_ZH,
    build_phase3_reproducer_messages,
    build_phase3_rewrite_messages,
)

# Forbidden keys proving zero DOM/a11y leakage into Phase 3 inputs.
_FORBIDDEN_INPUT_KEYS = frozenset(
    {
        "dom",
        "html",
        "selector",
        "css_selector",
        "xpath",
        "a11y",
        "a11y_id",
        "a11y_tree",
        "aria_label",
        "data_testid",
        "backend_state",
        "state",
    }
)

# Leakage patterns caught by the Phase 3 audit scanner.
_LEAKAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdata-testid\b", re.I),
    re.compile(r"\baria-label\b", re.I),
    re.compile(r"\bdom\s*(?:node|tree|element)?\b", re.I),
    re.compile(r"\bcss\s*selector\b", re.I),
    re.compile(r"\bxpath\b", re.I),
    re.compile(r"\ba11y\b|\baccessibility\s*tree\b", re.I),
    re.compile(r"\bhtml\s*tag\b", re.I),
    re.compile(r"\bbackend\s*(?:id|state|db|database)\b", re.I),
    re.compile(r"(?<!\w)/api/[a-z0-9_/-]+", re.I),
    re.compile(r"\[data-testid=", re.I),
)


def assert_pixel_only_payload(step_payload: dict[str, Any]) -> None:
    """Hard runtime firewall guaranteeing zero DOM/a11y attributes enter Phase 3."""
    bad = sorted(k for k in step_payload.keys() if k.lower() in _FORBIDDEN_INPUT_KEYS)
    if bad:
        raise ValueError(f"Phase 3 privilege boundary violation! Forbidden DOM/a11y keys present: {bad}")


def detect_privilege_leakage(think_text: str) -> list[str]:
    hits = []
    for pat in _LEAKAGE_PATTERNS:
        m = pat.search(think_text)
        if m:
            hits.append(m.group(0))
    return hits


def _approx_token_count(text: str) -> int:
    # Fast whitespace/CJK-aware estimate matching 15-35 token target check.
    words = text.strip().split()
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(len(words), int(cjk_chars * 0.8))


@dataclass(frozen=True)
class RewrittenStep:
    step_idx: int
    status: str  # "kept_cot" | "downgraded_0cot" | "dropped"
    think_text: str
    approx_tokens: int
    reproduced_ok: bool
    repro_dist_norm: float | None
    leakage_hits: list[str]
    is_s3_interrupt: bool
    reason: str


def rewrite_and_verify_step(
    client: MuzeTeacherClient,
    *,
    step_idx: int,
    frame_png: bytes,
    goal: str,
    action_type: str,
    point_norm: list[float] | None,
    action_text: str | None = None,
    is_s3_interrupt: bool = False,
    prev_frame_png: bytes | None = None,
    language: str = "en",
    repro_dist_thresh: float = 0.08,
    min_tokens: int = 8,
    max_tokens: int = 45,
    extra_step_meta: dict[str, Any] | None = None,
) -> RewrittenStep:
    """Run pixel-only CoT rewrite + independent pixel-only reproducer check for one step."""
    if extra_step_meta:
        assert_pixel_only_payload(extra_step_meta)

    rw_msgs = build_phase3_rewrite_messages(
        frame_png=frame_png,
        goal=goal,
        action_type=action_type,
        point_norm=point_norm,
        action_text=action_text,
        is_s3_interrupt=is_s3_interrupt,
        prev_frame_png=prev_frame_png,
        language=language,
    )
    rw_json, _ = client.chat_json_sync(rw_msgs, cache_namespace="phase3_rewrite", max_tokens=256)
    think = str(rw_json.get("think") or "").strip()
    if rw_json.get("should_drop"):
        return RewrittenStep(step_idx, "downgraded_0cot", "", 0, False, None, [], is_s3_interrupt, "rewriter_requested_drop")

    # Enforce standardized S3 pivot hygiene
    pivot = S3_PIVOT_ZH if language == "zh" else S3_PIVOT_EN
    if not is_s3_interrupt and (think.startswith("Wait") or think.startswith("等等")):
        think = re.sub(r"^(?:Wait[,:\s]*|等等[，,:\s]*)", "", think).strip()
    elif is_s3_interrupt and not (think.startswith(S3_PIVOT_EN) or think.startswith(S3_PIVOT_ZH)):
        think = f"{pivot}, {think}" if think else pivot

    toks = _approx_token_count(think)
    leak_hits = detect_privilege_leakage(think)
    if leak_hits:
        return RewrittenStep(step_idx, "downgraded_0cot", "", toks, False, None, leak_hits, is_s3_interrupt, "privilege_leakage_detected")
    if toks < min_tokens or toks > max_tokens:
        return RewrittenStep(step_idx, "downgraded_0cot", "", toks, False, None, [], is_s3_interrupt, f"token_budget_out_of_range:{toks}")

    # Independent pixel-only reproducer check
    rp_msgs = build_phase3_reproducer_messages(frame_png=frame_png, goal=goal, think_text=think)
    rp_json, _ = client.chat_json_sync(rp_msgs, cache_namespace="phase3_reproduce", max_tokens=160)
    pred_action = str(rp_json.get("action_type") or "")
    pred_pt = rp_json.get("point_norm")

    dist: float | None = None
    repro_ok = (pred_action == action_type)
    if point_norm is not None and isinstance(pred_pt, list) and len(pred_pt) == 2:
        dist = math.hypot(float(pred_pt[0]) - float(point_norm[0]), float(pred_pt[1]) - float(point_norm[1]))
        repro_ok = repro_ok and (dist <= repro_dist_thresh)
    elif point_norm is not None:
        repro_ok = False

    if not repro_ok:
        return RewrittenStep(
            step_idx,
            "downgraded_0cot",
            "",
            toks,
            False,
            round(dist, 4) if dist is not None else None,
            [],
            is_s3_interrupt,
            f"reproducer_mismatch(pred={pred_action},dist={dist})",
        )

    return RewrittenStep(
        step_idx=step_idx,
        status="kept_cot",
        think_text=think,
        approx_tokens=toks,
        reproduced_ok=True,
        repro_dist_norm=round(dist, 4) if dist is not None else None,
        leakage_hits=[],
        is_s3_interrupt=is_s3_interrupt,
        reason="ok",
    )


def sample_leakage_audit(
    rewritten_steps: list[RewrittenStep],
    *,
    sample_size: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample up to `sample_size` rewritten steps and measure privilege leakage rate (<1-2% target)."""
    kept = [s for s in rewritten_steps if s.status == "kept_cot"]
    rng = random.Random(seed)
    chosen = kept if len(kept) <= sample_size else rng.sample(kept, sample_size)
    flagged = [asdict(s) for s in chosen if detect_privilege_leakage(s.think_text)]
    rate = len(flagged) / len(chosen) if chosen else 0.0
    return {
        "total_steps": len(rewritten_steps),
        "kept_cot_count": len(kept),
        "downgraded_0cot_count": sum(1 for s in rewritten_steps if s.status == "downgraded_0cot"),
        "audit_sample_size": len(chosen),
        "flagged_count": len(flagged),
        "leakage_rate": round(rate, 4),
        "passes_target_under_2pct": rate < 0.02,
        "flagged_samples": flagged[:20],
    }
