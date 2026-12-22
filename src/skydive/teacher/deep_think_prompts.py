"""Forward-looking visual deep-thinking prompt builders & strict quality filters (`#418`).

Guarantees ZERO privileged DOM/CSS/selector/coordinate leakage:
- Teachers ONLY see rendered screenshot(s), verbatim user goal(s), plain-language step history
  with `[ack]` receipts, and high-level semantic step intent (NEVER raw click coordinates,
  bounding boxes, CSS selectors, `data-testid`, `a11y_id`, or `/api/` endpoints!).
- Rejects post-hoc coordinate-parroting boilerplate ("the click lands on...", "lands above...")
  and enforces target depth tiers:
    * `medium_plan`: target 45–95 words (allowed 45–120 effective words)
    * `deep_reason`: target 100–220 words (allowed 95–250 effective words)
"""

from __future__ import annotations

import base64
import re
from typing import Any

# Hard forbidden leakage patterns (DOM / CSS / HTML / API / coordinate leakage)
FORBIDDEN_LEAK_RE = re.compile(
    r"(?i)("
    r"data-testid|a11y_id|aria-label|queryselector|getelementbyid|xpath|outerhtml|innerhtml|"
    r"point_norm|bbox_norm|bounding_box|bounding box|pixel coordinates|normalized coordinates|"
    r"css selector|dom tree|dom element|dom node|accessibility tree|"
    r"(?<!\w)/api/[a-z0-9_/-]+|"
    r"#[a-z]+-[a-z0-9_-]{3,}|"
    r"\b(?:0\.\d{2,}\s*,\s*0\.\d{2,})\b|"
    r"\(\s*\d{2,4}\s*,\s*\d{2,4}\s*\)|"
    r"\b(?:x|y)\s*=\s*\d+(?:\.\d+)?\b"
    r")"
)

# Forbidden post-hoc / coordinate-parroting phrasing ("the click lands on...", etc.)
FORBIDDEN_BOILERPLATE_RE = re.compile(
    r"(?i)("
    r"click\s+lands\s+(?:on|above|below|near|inside|at|within|directly)|"
    r"the\s+cursor\s+(?:lands|is\s+placed)\s+(?:on|above|below|at)|"
    r"action\s+lands\s+(?:on|at)|"
    r"at\s+(?:normalized\s+)?(?:coordinates?|position|point)\s*[\[(]?|"
    r"target\s+coordinates?|specified\s+coordinates?|given\s+coordinates?|"
    r"点击落在|光标落在|坐标位于|归一化坐标"
    r")"
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def count_effective_words(text: str) -> dict[str, int]:
    """Return raw English word count, CJK char count, and unified effective word count.

    For mixed/Chinese reasoning, ~1.5 CJK chars ≈ 1 English word so length bounds
    are directly comparable across English and Chinese outputs.
    """
    s = (text or "").strip()
    cjk_chars = len(CJK_RE.findall(s))
    non_cjk = CJK_RE.sub(" ", s)
    en_words = len([w for w in non_cjk.split() if any(ch.isalnum() for ch in w)])
    eff_words = int(round(en_words + cjk_chars / 1.5))
    return {
        "raw_en_words": en_words,
        "cjk_chars": cjk_chars,
        "char_count": len(s),
        "word_count": eff_words,
    }


def validate_deep_think(
    think_text: str,
    *,
    tier: str,
    is_s3_interrupt: bool = False,
    lang: str = "en",
) -> dict[str, Any]:
    """Validate a generated `<think>` block for length, zero leakage, zero boilerplate, and pivot hygiene."""
    t = (think_text or "").strip()
    # Strip accidental wrapper tags if the model included them
    t = re.sub(r"</?think>", "", t).strip()
    counts = count_effective_words(t)
    w = counts["word_count"]

    leakage_hits = sorted({m.group(0)[:60] for m in FORBIDDEN_LEAK_RE.finditer(t)})
    boilerplate_hits = sorted({m.group(0)[:60] for m in FORBIDDEN_BOILERPLATE_RE.finditer(t)})
    reasons: list[str] = []

    if tier == "medium_plan":
        lo, hi = 50, 125
    elif tier == "deep_reason":
        lo, hi = 105, 260
    else:
        lo, hi = 45, 260

    if w < lo:
        reasons.append(f"too_short:{w}<{lo}")
    if w > hi:
        reasons.append(f"too_long:{w}>{hi}")
    if leakage_hits:
        reasons.append("dom_or_coord_leak")
    if boilerplate_hits:
        reasons.append("posthoc_boilerplate")

    # Reject traces claiming the target modal/dialog isn't visibly present in the frame
    if re.search(
        r"(?i)("
        r"can['’]t\s+read\s+any\s+dialog|no\s+readable\s+dialog|"
        r"(?:not|isn['’]t|aren['’]t)\s+visible\s+in\s+(?:the\s+|this\s+)?(?:current\s+)?(?:screenshot|frame|image)|"
        r"已不在屏幕上|看不到弹窗|未在当前截图中显示|无法看到对话框"
        r")",
        t,
    ):
        reasons.append("modal_not_visible_in_frame")

    # S3 pivot hygiene: MUST begin with Wait / 等等 when is_s3_interrupt=True, MUST NOT panic-start otherwise
    low = t.lower()
    starts_pivot = low.startswith("wait") or t.startswith("等等") or t.startswith("稍等")
    if is_s3_interrupt and not starts_pivot:
        reasons.append("missing_s3_wait_pivot")
    if not is_s3_interrupt and starts_pivot:
        reasons.append("unexpected_wait_pivot")

    # Reject empty / meta-commentary like "As an AI..."
    if re.search(r"(?i)\b(as an ai|as a language model|cannot view the image|i don't see an image)\b", t):
        reasons.append("meta_refusal")

    # Basic language check
    if lang == "zh" and counts["cjk_chars"] < 25:
        reasons.append("expected_chinese")
    if lang == "en" and counts["cjk_chars"] > 10:
        reasons.append("unexpected_chinese")

    return {
        "think_text": t,
        **counts,
        "leakage_hits": leakage_hits,
        "boilerplate_hits": boilerplate_hits,
        "reasons": reasons,
        "passed": len(reasons) == 0,
    }


def _to_data_url(img_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_deep_think_messages(
    *,
    frame_bytes_list: list[bytes],
    frame_mime: str = "image/jpeg",
    tier: str,
    subtype: str,
    goal: str,
    goal_events: list[dict[str, Any]] | None,
    step_history: list[str],
    receipts_summary: list[str],
    semantic_intent: str,
    is_s3_interrupt: bool = False,
    lang: str = "en",
    extra_context: str = "",
) -> list[dict[str, Any]]:
    """Build pixel-only forward-looking deep-thinking messages (ZERO selectors/coords!)."""
    if tier == "medium_plan":
        len_rule = (
            "Write 65–95 English words (single cohesive paragraph or 3–4 crisp sentences)."
            if lang == "en"
            else "请用简体中文写约 100–145 个汉字（自然连贯的 3–4 句话）。"
        )
    else:
        len_rule = (
            "Write 140–205 English words (thorough, analytical forward-looking internal monologue; 5–8 crisp sentences covering what is visible, alternatives considered, risks/trade-offs, and exact plan)."
            if lang == "en"
            else "请用简体中文写约 215–315 个汉字（结构清晰、分析深入的前瞻式内部思考；5–7 句自然连贯表达，涵盖画面观察、选项权衡、风险与下一步计划）。"
        )

    pivot_rule = (
        ("Start immediately with 'Wait,' because a sudden blocking modal interrupted the active task."
         if lang == "en"
         else "因为任务执行过程中突然弹出了阻塞对话框，请务必以“等等，”开头。")
        if is_s3_interrupt
        else ("Do NOT start with 'Wait' or '等等'."
              if lang == "en"
              else "不要以“等等”或“Wait”开头。")
    )

    subtype_guidance = {
        "medium_plan": (
            "Focus on: (1) breaking down the user's goal into immediate vs remaining steps; "
            "(2) visually scanning the current screen and disambiguating matching rows, tabs, cards, or inputs; "
            "(3) checking preconditions (current tab/status/fields) before committing to the next action."
        ),
        "r1_modal_first": (
            "Focus on: (1) noticing at the start of the turn that a blocking modal with a dimmed backdrop covers the workspace; "
            "(2) reading what the dialog says and comparing its primary vs secondary button trade-offs; "
            "(3) explicitly preserving the user's suspended goal in mind; "
            "(4) deciding cleanly which dialog button to dismiss first so the workspace becomes accessible."
        ),
        "r2_backdrop_noop": (
            "You are given TWO screenshots: BEFORE the previous click (Image 1) and AFTER the previous click (Image 2). "
            "Focus on: (1) noting that the system receipt says the previous click was dispatched yet comparing Image 1 and Image 2 shows ZERO visible UI change; "
            "(2) self-diagnosing WHY it was a no-op (the click missed the dialog and hit the translucent grey backdrop overlay); "
            "(3) verifying the blocking modal is still open and reading its button options; "
            "(4) preserving the user's original goal and deciding to directly click the appropriate button inside the modal to unblock the workspace."
        ),
        "r3_chained": (
            "Focus on: (1) tracking the multi-goal session state (what earlier goals are already finished vs the current active goal); "
            "(2) interpreting the live follow-up request or mid-session blocking modal shown on screen; "
            "(3) carefully checking which view/tab/panel is currently open and whether a dialog must be cleared first; "
            "(4) sequencing the immediate next step without losing track of the active user goal."
        ),
        "s3_interrupt": (
            "You are given TWO screenshots (if available): prior task progress (Image 1) and the sudden blocking modal interrupt (Image 2). "
            "Focus on: (1) immediately recognizing the unexpected modal that interrupted the task in progress; "
            "(2) reading its notice and assessing whether the primary or secondary button is safer without losing unsaved work; "
            "(3) explicitly remembering the suspended task goal you will resume right after dismissal; "
            "(4) committing to dismissing the modal first."
        ),
        "s1_guard_shift": (
            "You are given TWO screenshots (if available): before the layout shift (Image 1) and after the shift/rejection (Image 2). "
            "Focus on: (1) noting the runtime guard rejected the previous action because the target area changed just before dispatch; "
            "(2) visually diagnosing what caused the shift (e.g., an announcement banner pushed controls downward, or the view re-rendered); "
            "(3) re-scanning the current screenshot to locate where the intended control sits now and confirming it is visible and safe; "
            "(4) deciding to re-execute the intended action cleanly now that the UI has stabilized."
        ),
        "hard_multi": (
            "Focus on: (1) analyzing the multi-step workflow state and what remains to satisfy the user's goal; "
            "(2) inspecting visible labels, statuses, field values, or competing rows/cards to avoid mistakes or duplicate non-idempotent actions; "
            "(3) reasoning through the exact preconditions and expected visual outcome of the next step; "
            "(4) planning how to verify success once the action executes."
        ),
    }.get(subtype, "Reason forward from the visible UI state, preconditions, and user goal before deciding the next action.")

    sys_prompt = (
        "You are an expert GUI agent internal-reasoning author creating authentic, forward-looking `<think>` traces "
        "for a real-time full-duplex desktop agent.\n"
        "Strict rules:\n"
        "1. Think strictly in FIRST PERSON, BEFORE executing the next action (never retrospectively!).\n"
        "2. Ground EVERY claim strictly in what is visibly shown in the screenshot(s), the user's goal(s), and the execution receipts.\n"
        "3. NEVER mention coordinates, pixel numbers, normalized points, bounding boxes, CSS selectors, HTML tags, DOM, `data-testid`, `a11y_id`, or `/api/` paths.\n"
        "4. NEVER say 'the click lands on', 'lands above', 'the cursor lands', or describe a click position post-hoc.\n"
        "5. Output ONLY a JSON object: {\"think\": \"<your internal reasoning text>\"} (no markdown fences, no <think> tags)."
    )

    hist_block = "\n".join(f"  - {h}" for h in (step_history or ["(session start — no actions taken yet)"]))
    rcpt_block = "\n".join(f"  - {r}" for r in (receipts_summary or ["(none yet)"]))
    goal_block = f"Primary Goal: {goal}"
    if goal_events and len(goal_events) > 1:
        ev_lines = [f"  - Goal #{g.get('goal_idx')}: {g.get('goal')} ({g.get('mode', 'followup')})" for g in goal_events]
        goal_block += "\nSession Goal Stack:\n" + "\n".join(ev_lines)

    user_text = (
        f"Reasoning Tier: {tier} | Scenario: {subtype}\n"
        f"{goal_block}\n"
        f"Recent Step History:\n{hist_block}\n"
        f"Recent Execution Receipts:\n{rcpt_block}\n"
        f"Intended Next Action (semantic goal only, NO coordinates): {semantic_intent}\n"
        + (f"Additional Visible Context: {extra_context}\n" if extra_context else "")
        + f"\nTask Instructions:\n"
        f"- {subtype_guidance}\n"
        f"- {len_rule}\n"
        f"- {pivot_rule}\n"
        f"- Return JSON strictly as {{\"think\": \"...\"}}."
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for idx, fb in enumerate(frame_bytes_list):
        if len(frame_bytes_list) > 1:
            label = "Image 1 (earlier state before event):" if idx == 0 else f"Image {idx + 1} (current state right now):"
            content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": _to_data_url(fb, frame_mime)}})

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]
