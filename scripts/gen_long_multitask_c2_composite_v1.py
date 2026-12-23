#!/usr/bin/env python3
"""Generate & 0-GPU Splice `long_multitask_c2_composite_v1` (Wave-3 Pack C — Long-Context Multi-Task + C2 Compaction + Complex Composite).

Directly cures Q1 ("上下文稍微一长/任务一多就不行，缺少复杂组合交互"), Q2 ("任务完成后不知道停下来"),
and Q3 ("思考太频繁导致操作不连续") from `#246`/`#249`/`#251`/`#252`:
- Teacher: Configured strictly via `.env.local` (`MUZE_MODEL` + `MUZE_REASONING_EFFORT="high"`) through
  `MuzeTeacherClient`. NEVER uses Qwen models, NEVER hardcodes private endpoints or aliases.
- Scale & Length: `1,200` episodes (`600` ZH / `600` EN), **100% in `[8,000, 15,800]` tokens** (`<= 16,384`),
  **`8–16` supervised actions per episode**, **`2–4` sequential user goals** per episode!
- Complex Composite & Real-OS Mastery: Chains real pre-extracted 4B ↔ Qwen4 parity trajectories from
  `b1_composite_ops_v1` (`hotkey`, `drag`, `scroll`, `double_click`, `right_click`, `click;type`),
  `b1_recovery` (R1/R2 modal recovery + S1 layout shift recovery), `arm_c_causal_agentnet` (real-OS desktop
  multi-step trajectories), and `zoom_foveation_pack_v1` (`zoom() -> zoom_click()`).
- Two Balanced Regimes:
    1. `c1_multitask_chained_composite` (600): 2–4 sequential real GUI subtasks chained end-to-end with
       strictly monotonic timestamps & `[ack #k]` numbering, ZERO pre-roll `<|wait|>` ticks, each subtask
       closing with `<|say|>{concise_completion}<|/say|><|sleep|>` + settled `stay_sleep` frame -> `<|sleep|>`,
       then waking cleanly on the next user goal!
    2. `c2_compacted_multitask_composite` (600): Starts with canonical `render_compaction_prefix_before_visual()`
       (`[GOAL_STACK]` containing ONLY active Task K — zero stale completed goals!, `[DIALOGUE_HISTORY]`
       verbatim prior User/Assistant `<|say|>` turns, `[ACTION_LEDGER]` real completed `[ack #1..#M: dispatched]`,
       and `<note>Completed goals: ...</note>`), followed by 2–3 live subtasks reaching `8K–15.8K` tokens & `8–16`
       actions, each closing with `<|say|>...<|/say|><|sleep|>` + `stay_sleep` frames!
- Fast `0-CoT` Continuity (`#252`):
    * **~65–70% strict `0-CoT`** on routine clicks/types/hotkeys (`<think>\\n\\n</think>` on 4B; `<think></think>` on Qwen4).
    * Non-empty `<think>` (**strictly `<= 25` tokens** on BOTH tokenizers, ZERO meta-prompt leaks!) reserved ONLY
      for genuinely non-trivial transitions (C2 compaction resume, `zoom()` localization, modal/shift recovery,
      complex subtask onset).
- Dual-Format Outputs:
    * Canonical text JSONLs (`long_multitask_c2_composite_v1_{qwen35,qwen4_4tier}_native.jsonl`).
    * 0-GPU spliced 1:1 streaming ViT caches for BOTH 4B (`d_llm=2560`) & Qwen4 (`d_llm=2048`) with exact
      4B↔Qwen4 sample-ID parity, 100% `CachedSample.validate(strict_s3_weights=True)` & `lint_sample() == []`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lint_training_caches import lint_sample  # type: ignore
from skydive.cache.extractor import build_static_image_tokens
from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    resolve_bucket_cache_dir,
)
from skydive.eval.eval_behavior_probe import build_behavior_probe_cases
from skydive.eval.eval_zoom_20 import build_zoom_20_tasks
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    format_think_block,
    normalize_reasoning_effort,
)
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.rendering import (
    DEFAULT_GUI_SYSTEM_PROMPT,
    build_deterministic_progress_note,
    render_compaction_prefix_before_visual,
    render_system_prefix,
)
from skydive.protocol.ticks import (
    build_user_input_tick,
    build_visual_tick,
    encode_untrusted_text,
    format_timestamp,
    full_grid_quad_coords,
)
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    ProtocolTokens,
    bind_protocol_tokens,
)
from skydive.teacher import CostTracker, MuzeTeacherClient
from skydive.teacher.client import load_env_file

# ---------------------------------------------------------------------------
# Paths & Constants (100% env-driven, zero private literals)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "long_multitask_c2_composite_v1_r1"
BUCKET_NAME = "ablation_c_s4_c2"
MAX_THINK_TOKENS = 25
MIN_TARGET_SEQ_LEN = 8000
MAX_TARGET_SEQ_LEN = 15800
MAX_OUT_SEQ_LEN = 16384

_DATA_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_WORK_DIR = _DATA_ROOT / "clean" / "long_multitask_c2_composite_v1" / "v1"
MUZE_CACHE_DIR = _DATA_ROOT / "raw" / "muze_cache" / "entries"

DST_ROOT_4B = _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "long_multitask_c2_composite_v1"
DST_ROOT_Q4 = _DATA_ROOT / "vit_cache_qwen4_corners" / "long_multitask_c2_composite_v1"

TOK_PATH_4B = str(_CKPT_ROOT / "models" / "Qwen3.5-4B")
TOK_PATH_Q4 = str(_CKPT_ROOT / "models" / "Qwen4-35B-A3B")

POOL_Z1_PATH = _DATA_ROOT / "clean" / "zoom_foveation_pack_v1" / "meta" / "pool_z1_small_click.jsonl"

SRC_CACHES: Dict[str, Dict[str, Path]] = {
    "composite": {
        "qwen3_5": _DATA_ROOT / "vit_cache_tier_b_pp_wave1_clean" / "clean" / "b1_composite_ops_v1" / "3ba2c7e3ceb0191a",
        "qwen4": _DATA_ROOT / "vit_cache_qwen4_wave1_clean" / "clean" / "b1_composite_ops_v1" / "916df7f3f17f50b4",
    },
    "recovery": {
        "qwen3_5": _DATA_ROOT / "vit_cache_tier_b_pp_wave1_clean" / "b1_recovery" / "clean" / "bucket1_farm" / "3ba2c7e3ceb0191a",
        "qwen4": _DATA_ROOT / "vit_cache_qwen4_wave1_clean" / "b1_recovery" / "clean" / "bucket1_farm" / "916df7f3f17f50b4",
    },
    "armc": {
        "qwen3_5": _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "arm_c_causal_agentnet" / "clean" / "real_os_streaming_agentnet" / "c7ba3c2b08fd8524",
        "qwen4": _DATA_ROOT / "vit_cache_qwen4_corners" / "arm_c_causal_agentnet" / "clean" / "real_os_streaming_agentnet" / "0af0727ceff0b931",
    },
    "zoom": {
        "qwen3_5": _DATA_ROOT / "vit_cache_tier_b_pp_wave1_clean" / "clean" / "zoom_foveation_pack_v1" / "a308a7d56f34aa43",
        "qwen4": _DATA_ROOT
        / "vit_cache_qwen4_wave1_clean"
        / "clean"
        / "zoom_foveation_pack_v1_clean_think"
        / "clean"
        / "zoom_foveation_pack_v1"
        / "8842beb815fad39f",
    },
}

THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
PROTO_DISPLAY = {
    248077: "<|say|>",
    248078: "<|/say|>",
    248079: "<|act|>",
    248080: "<|/act|>",
    248081: "<note>",
    248082: "</note>",
    248083: "<|wait|>",
    248084: "<|sleep|>",
}

_EVAL_APPS = frozenset({"file_manager", "code_review"})
_COMPLEX_OP_RE = re.compile(r"\b(?:hotkey|drag|scroll|double_click|right_click|middle_click|zoom)\b|;\s*type\(", re.I)
_TS_RE = re.compile(r"<(\d+(?:\.\d+)?)\s*seconds>")
_ACK_NUM_RE = re.compile(r"\[ack\s+#\d+:\s*([^\]]+)\]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_COORD_PAIR_RE = re.compile(r"\(\s*\d{2,4}\s*,\s*\d{2,4}(?:\s*,\s*\d{2,4}\s*,\s*\d{2,4})?\s*\)")
_PROTO_TAG_RE = re.compile(r"<\|(?:act|/act|say|/say|wait|sleep|vision_start|vision_end|image_pad|video_pad|im_start|im_end)\|>|</?(?:think|note|tool_call)>", re.I)

_META_THINK_LEAK_RE = re.compile(
    r"(?:"
    r"thinking\s+process\s*:|思考过程\s*[:：]|"
    r"first[- ]person\s+(?:thought|reasoning|thinking|monologue|perspective)|"
    r"think\s+in\s+first[- ]person|用第一人称|第一人称思考|"
    r"(?:write|provide|output|generate|craft|formulate|draft)\s+(?:a\s+|1\s+|one\s+)?"
    r"(?:brief|short|concise|natural|internal|first[- ]person)?\s*"
    r"(?:first[- ]person\s+|internal\s+)?(?:thought|monologue|reasoning|sentence)|"
    r"no\s+(?:coordinates?|numbers?|tags?|json|meta[- ]instructions?|action\s+tags?)|"
    r"不要(?:写|包含|输出|提及)?(?:坐标|标签|动作标签|元指令|json)|"
    r"plain\s+text\s+only|2\s*[-–~]\s*4\s*(?:sentences?|句)|纯文本|"
    r"(?:let\s+me\s+draft|draft\s*:|final\s+thought\s*:|草稿\s*[:：])|"
    r"the\s+user\s+(?:wants|asks|is\s+asking|requested)|用户(?:要求|想|让我|请求)|"
    r"直接输出|只输出|不要编造|我需要解释|i\s+need\s+to\s+(?:explain|reply|answer|clarify)|"
    r"\bxpath\b|\bcss\s+selector\b|queryselector|data-testid|aria-label|"
    r"(?:^|\n)\s*(?:1\.|2\.|3\.|\*\s|\-\s|\*\*)"
    r")",
    re.I,
)

_EVAL_PROBE_NORM = {re.sub(r"\s+", " ", c.prompt.strip().lower()) for c in build_behavior_probe_cases()}
_EVAL_ZOOM_FORBIDDEN = {t.target_label.lower() for t in build_zoom_20_tasks() if t.target_label}


def resolve_teacher_config() -> Tuple[str, str]:
    env_file = load_env_file()
    model = (os.environ.get("MUZE_MODEL") or env_file.get("MUZE_MODEL") or "").strip()
    effort = (os.environ.get("MUZE_REASONING_EFFORT") or env_file.get("MUZE_REASONING_EFFORT") or "high").strip()
    if not model:
        raise RuntimeError("MUZE_MODEL must be set in environment or .env.local (never hardcoded).")
    if "qwen" in model.lower():
        raise RuntimeError(f"Qwen teacher models are strictly forbidden; got MUZE_MODEL={model!r}")
    return model, effort


def _clean_text(text: Any) -> str:
    s = str(text or "").strip()
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _has_eval_collision(text: str) -> bool:
    low = re.sub(r"\s+", " ", text.strip().lower())
    if low in _EVAL_PROBE_NORM:
        return True
    for tok in _EVAL_ZOOM_FORBIDDEN:
        if len(tok) >= 4 and tok in low:
            return True
    return False


class DualTokBudget:
    def __init__(self) -> None:
        self.tok4 = AutoTokenizer.from_pretrained(TOK_PATH_4B, trust_remote_code=True, local_files_only=True)
        self.tokq = AutoTokenizer.from_pretrained(TOK_PATH_Q4, trust_remote_code=True, local_files_only=True)
        self._lock = threading.Lock()

    def max_tokens(self, text: str) -> int:
        if not text:
            return 0
        with self._lock:
            n4 = len(encode_untrusted_text(self.tok4, text))
            nq = len(encode_untrusted_text(self.tokq, text))
        return max(n4, nq)


def validate_think_text(text: str, lang: str, budget: DualTokBudget, *, max_tok: int = MAX_THINK_TOKENS) -> Optional[str]:
    if not text:
        return "empty_think"
    if _PROTO_TAG_RE.search(text):
        return "proto_tag_in_think"
    if _META_THINK_LEAK_RE.search(text):
        return "meta_leak_in_think"
    if _COORD_PAIR_RE.search(text):
        return "raw_coords_in_think"
    if "\n" in text:
        return "multiline_think"
    nt = budget.max_tokens(text)
    if nt > max_tok:
        return f"think_too_long:{nt}>{max_tok}"
    n_cjk = len(_CJK_RE.findall(text))
    n_en = len(_LATIN_WORD_RE.findall(text))
    if lang == "zh":
        if n_cjk < 4:
            return "think_not_zh"
        if n_en > n_cjk:
            return "think_en_dominant_in_zh"
    else:
        if n_cjk > 0:
            return "think_has_cjk_in_en"
        if n_en < 3:
            return "think_too_short_en"
    return None


def validate_prose_text(
    text: str,
    lang: str,
    *,
    min_zh: int = 4,
    max_zh: int = 120,
    min_en_words: int = 3,
    max_en_words: int = 45,
    field: str = "text",
) -> Optional[str]:
    if not text:
        return f"empty_{field}"
    if _PROTO_TAG_RE.search(text):
        return f"proto_tag_in_{field}"
    if _META_THINK_LEAK_RE.search(text):
        return f"meta_leak_in_{field}"
    if _has_eval_collision(text):
        return f"eval_collision_{field}"
    n_cjk = len(_CJK_RE.findall(text))
    words = _LATIN_WORD_RE.findall(text)
    if lang == "zh":
        if n_cjk < min_zh:
            return f"too_short_zh_{field}"
        if len(text) > max_zh:
            return f"too_long_zh_{field}"
    else:
        if n_cjk > 2:
            return f"cjk_in_en_{field}"
        if len(words) < min_en_words:
            return f"too_short_en_{field}"
        if len(words) > max_en_words:
            return f"too_long_en_{field}"
    return None


# ---------------------------------------------------------------------------
# Fast Lossless Subtask Parser (Parses ANY Wave-1 Cached Sample -> Clean Events)
# ---------------------------------------------------------------------------

@dataclass
class ParsedEvent:
    kind: str  # "vis_video" | "vis_image" | "ack" | "act"
    t_rel: float
    text: str = ""
    quad_coords: Optional[List[Tuple[int, int]]] = None
    grid_hw: Optional[Tuple[int, int]] = None
    vis_embeds: Optional[torch.Tensor] = None
    vis_len: int = 0
    is_keyframe: bool = False
    supervised: bool = True
    is_target_changed: bool = False


@dataclass
class ParsedSubtask:
    source_kind: str
    sample_id: str
    goal_orig: str
    grid_hw: Tuple[int, int]
    events: List[ParsedEvent]
    actions_summary: List[str]
    num_acts: int
    has_complex_op: bool
    est_tokens: int


def _parse_cached_subtask(
    sample: CachedSample,
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    source_kind: str,
    max_acts: Optional[int] = None,
    metadata_only: bool = False,
) -> ParsedSubtask:
    """Extract clean, pre-roll-wait-free, strictly causal events + exact BF16 visual slices from a cached sample."""
    ids = sample.input_ids.tolist()
    lw = sample.loss_weights.tolist()
    pos = sample.position_ids
    vis = None if metadata_only else sample.visual_embeds
    qcoords = sample.quad_coords.tolist() if int(sample.quad_coords.numel()) > 0 else []
    n = len(ids)

    # Extract goal from prefix before first <|vision_start|> (prefer [GOAL_STACK] item if S4-prefixed!)
    first_vs = ids.index(VISION_START_ID) if VISION_START_ID in ids else min(n, 200)
    pfx_txt = tokenizer.decode(ids[:first_vs], skip_special_tokens=False)
    m_gs = re.search(r"\[GOAL_STACK\]\s*(.*?)\s*\[/GOAL_STACK\]", pfx_txt, flags=re.DOTALL)
    if m_gs:
        gs_lines = [ln.lstrip("- ").strip() for ln in m_gs.group(1).splitlines() if ln.strip() and ln.strip() != "(none)"]
        goal_txt = gs_lines[-1] if gs_lines else ""
    else:
        goal_txt = re.sub(r"^<\|im_start\|>system\nReasoning effort is set to [a-z]+\.<\|im_end\|>\n", "", pfx_txt)
        goal_txt = re.sub(r"^You are (?:Skydive, )?a real-time full-duplex GUI agent\.\n", "", goal_txt)
        goal_txt = re.sub(r"\[ACTION_LEDGER\].*?\[/ACTION_LEDGER\]\n?", "", goal_txt, flags=re.DOTALL)
        goal_txt = re.sub(r"<note>.*?</note>", "", goal_txt, flags=re.DOTALL)
        goal_txt = _TS_RE.sub("", goal_txt)
        goal_txt = re.sub(r"^\s*User:\s*", "", goal_txt.strip()).strip()
    if len(goal_txt) > 220:
        goal_txt = goal_txt[:220].strip()

    raw_events: List[ParsedEvent] = []
    v_off = 0
    q_off = 0
    cur_t = 0.0
    grid_hw = (22, 40)
    i = first_vs

    while i < n:
        tid = ids[i]
        if tid == VISION_START_ID and i + 1 < n and ids[i + 1] in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID):
            vtok = ids[i + 1]
            st = i + 1
            j = st
            while j < n and ids[j] == vtok:
                j += 1
            span_len = j - st
            chunk = None if vis is None else vis[v_off : v_off + span_len].contiguous()
            v_off += span_len
            if vtok == VIDEO_TOKEN_ID:
                n_quads = span_len // 4
                qc = [(int(q[0]), int(q[1])) for q in qcoords[q_off : q_off + n_quads]]
                q_off += n_quads
                if qc:
                    max_h = max(q[0] for q in qc) + 1
                    max_w = max(q[1] for q in qc) + 4
                    if max_h * max_w == span_len and max_h >= 12:
                        grid_hw = (max_h, max_w)
                is_kf = len(qc) == (grid_hw[0] * (grid_hw[1] // 4))
                raw_events.append(
                    ParsedEvent(
                        kind="vis_video",
                        t_rel=cur_t,
                        quad_coords=qc,
                        vis_embeds=chunk,
                        vis_len=span_len,
                        is_keyframe=is_kf,
                    )
                )
            else:
                hs = pos[2, st:j] - pos[1, st:j]
                ws = pos[3, st:j] - pos[1, st:j]
                hk = int(hs.max().item()) + 1
                wk = int(ws.max().item()) + 1
                raw_events.append(
                    ParsedEvent(
                        kind="vis_image",
                        t_rel=cur_t,
                        grid_hw=(hk, wk),
                        vis_embeds=None if chunk is None else chunk.reshape(hk, wk, -1),
                        vis_len=span_len,
                    )
                )
            i = j + 1 if (j < n and ids[j] == VISION_END_ID) else j
            continue

        if tid == THINK_OPEN_ID:
            k = i + 1
            while k < n and ids[k] != THINK_CLOSE_ID:
                k += 1
            i = k + 1 if k < n else n
            continue

        if tid == pt.act_start_id:
            k = i + 1
            while k < n and ids[k] != pt.act_end_id:
                k += 1
            act_body = tokenizer.decode(ids[i + 1 : k], skip_special_tokens=False).strip()
            sup = any(lw[p] > 0.0 for p in range(i, min(k + 1, n)))
            raw_events.append(ParsedEvent(kind="act", t_rel=cur_t, text=act_body, supervised=sup))
            i = k + 1 if k < n else n
            continue

        if tid == pt.say_start_id:
            k = i + 1
            while k < n and ids[k] != pt.say_end_id:
                k += 1
            i = k + 1 if k < n else n
            continue

        if tid in (pt.wait_id, pt.sleep_id, pt.note_start_id, pt.note_end_id):
            if tid == pt.note_start_id:
                k = i + 1
                while k < n and ids[k] != pt.note_end_id:
                    k += 1
                i = k + 1 if k < n else n
            else:
                i += 1
            continue

        # Collect plain environment / timestamp / ack span
        j = i
        while j < n and ids[j] not in (
            VISION_START_ID,
            THINK_OPEN_ID,
            pt.act_start_id,
            pt.say_start_id,
            pt.wait_id,
            pt.sleep_id,
            pt.note_start_id,
        ):
            j += 1
        seg_txt = tokenizer.decode(ids[i:j], skip_special_tokens=False)
        for m_ts in _TS_RE.finditer(seg_txt):
            cur_t = max(cur_t, float(m_ts.group(1)))
        for m_ack in _ACK_NUM_RE.finditer(seg_txt):
            status_str = m_ack.group(1).strip()
            raw_events.append(
                ParsedEvent(
                    kind="ack",
                    t_rel=cur_t,
                    text=status_str,
                    is_target_changed=("rejected: target_changed" in status_str),
                )
            )
        i = j

    # Clean event stream:
    # 1. Drop empty pre-roll deltas between initial keyframe and first action (zero pre-roll stall!)
    # 2. Respect optional `max_acts` (stop right after ack+next frame of act #max_acts)
    # 3. Guarantee INV5: never supervise a `target_changed` rejected act or 0-vis blind retry!
    cleaned: List[ParsedEvent] = []
    seen_first_act = False
    act_count = 0
    actions_summary: List[str] = []
    pending_tc_needs_vis = False

    for idx_e, ev in enumerate(raw_events):
        if not seen_first_act:
            if ev.kind == "vis_video":
                if not cleaned:
                    cleaned.append(ev)  # keep Frame 0 keyframe
                elif ev.is_keyframe:
                    cleaned[0] = ev  # latest clean keyframe before first action
                continue
            if ev.kind == "act":
                seen_first_act = True
        if ev.kind == "vis_video" or ev.kind == "vis_image":
            pending_tc_needs_vis = False
            cleaned.append(ev)
        elif ev.kind == "ack":
            if ev.is_target_changed:
                pending_tc_needs_vis = True
            cleaned.append(ev)
        elif ev.kind == "act":
            # Look ahead to immediate ack
            next_is_tc = False
            for nxt in raw_events[idx_e + 1 :]:
                if nxt.kind == "ack":
                    next_is_tc = nxt.is_target_changed
                    break
                if nxt.kind == "act":
                    break
            ev_sup = ev.supervised and (not next_is_tc) and (not pending_tc_needs_vis)
            ev.supervised = ev_sup
            cleaned.append(ev)
            if ev_sup:
                act_count += 1
                actions_summary.append(ev.text)
            if max_acts is not None and act_count >= max_acts:
                # Include immediate ack + 1 post-action visual tick if present
                for nxt in raw_events[idx_e + 1 : idx_e + 4]:
                    if nxt.kind in ("ack", "vis_video"):
                        cleaned.append(nxt)
                        if nxt.kind == "vis_video":
                            break
                    elif nxt.kind == "act":
                        break
                break

    est_tok = sum(
        (e.vis_len + 16) if e.vis_len > 0 else (24 if e.kind == "act" else 12)
        for e in cleaned
    ) + 90
    has_cplx = any(bool(_COMPLEX_OP_RE.search(a)) for a in actions_summary)
    return ParsedSubtask(
        source_kind=source_kind,
        sample_id=sample.meta.sample_id,
        goal_orig=goal_txt,
        grid_hw=grid_hw,
        events=cleaned,
        actions_summary=actions_summary,
        num_acts=act_count,
        has_complex_op=has_cplx,
        est_tokens=est_tok,
    )


# ---------------------------------------------------------------------------
# Fast Candidate Catalog & Pack C Chain Assembly (100% 4B ∩ Qwen4 Parity!)
# ---------------------------------------------------------------------------

def _index_subtask_catalog(max_per_kind: int = 1200) -> Dict[str, List[Dict[str, Any]]]:
    """Scan 4B index+safetensors (bounded low-RAM) for clean 4B∩Q4 subtask metadata & exact action/token counts."""
    tok4 = AutoTokenizer.from_pretrained(TOK_PATH_4B, trust_remote_code=True, local_files_only=True)
    pt4 = bind_protocol_tokens(tok4)

    z1_meta: Dict[str, Dict[str, Any]] = {}
    if POOL_Z1_PATH.exists():
        z1_cnt: Counter[str] = Counter()
        tmp_z1: Dict[str, Dict[str, Any]] = {}
        for ln in POOL_Z1_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                z1_cnt[r["id"]] += 1
                tmp_z1[r["id"]] = r
        z1_meta = {k: v for k, v in tmp_z1.items() if z1_cnt[k] == 1}

    catalog: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for kind in ("composite", "recovery", "armc"):
        dir4 = SRC_CACHES[kind]["qwen3_5"]
        dirq = SRC_CACHES[kind]["qwen4"]
        mf4 = json.loads((dir4 / "manifest.json").read_text(encoding="utf-8"))
        mfq = json.loads((dirq / "manifest.json").read_text(encoding="utf-8"))
        q_ids = {
            str(json.loads(l)["sample_id"])
            for sh in mfq["shards"]
            for l in (dirq / sh["index_file"]).read_text(encoding="utf-8").splitlines()
            if l.strip()
        }

        for sh in mf4["shards"]:
            if len(catalog[kind]) >= max_per_kind:
                break
            metas: List[CacheSampleMeta] = []
            for ln in (dir4 / sh["index_file"]).read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                d = json.loads(ln)
                sid = str(d["sample_id"])
                if sid not in q_ids:
                    continue
                if bool(d.get("is_s3_fork")) or "s3" in str(d.get("scenario_type") or "").lower():
                    continue
                app_id = str((d.get("extra") or {}).get("app_id") or "").lower()
                if app_id in _EVAL_APPS:
                    continue
                metas.append(CacheSampleMeta.from_dict(d))
            if not metas:
                continue
            with safe_open(str(dir4 / sh["shard_file"]), framework="pt", device="cpu") as h:
                for m in metas:
                    if len(catalog[kind]) >= max_per_kind:
                        break
                    p = m.tensor_prefix
                    rec = CachedSample(
                        visual_embeds=torch.empty((0, 1), dtype=torch.bfloat16),
                        quad_coords=h.get_tensor(f"{p}.quad_coords"),
                        input_ids=h.get_tensor(f"{p}.input_ids"),
                        position_ids=h.get_tensor(f"{p}.position_ids"),
                        loss_weights=h.get_tensor(f"{p}.loss_weights"),
                        ple_input_ids=torch.empty((0,), dtype=torch.int64),
                        meta=m,
                    )
                    max_a = 5 if kind == "armc" else (6 if kind == "recovery" else None)
                    ps = _parse_cached_subtask(rec, tok4, pt4, source_kind=kind, max_acts=max_a, metadata_only=True)
                    # Enforce uniform (22, 40) canvas grid & genuine non-empty goal & pure VIDEO_TOKEN_ID stream!
                    if ps.grid_hw != (22, 40):
                        continue
                    if any(e.kind == "vis_image" for e in ps.events):
                        continue
                    if len(ps.goal_orig) < 8:
                        continue
                    if ps.num_acts < 2:
                        continue
                    if ps.est_tokens > 6800 or ps.est_tokens < 1400:
                        continue
                    if _has_eval_collision(ps.goal_orig):
                        continue
                    catalog[kind].append(
                        {
                            "source_kind": kind,
                            "sample_id": ps.sample_id,
                            "goal_orig": ps.goal_orig,
                            "actions_summary": ps.actions_summary[:8],
                            "num_acts": ps.num_acts,
                            "has_complex_op": ps.has_complex_op,
                            "est_tokens": ps.est_tokens,
                            "max_acts": max_a,
                            "scenario_orig": m.scenario_type,
                        }
                    )
    print(
        "[catalog pack_c]",
        {k: (len(v), round(sum(x["est_tokens"] for x in v) / max(1, len(v))), sum(1 for x in v if x["has_complex_op"])) for k, v in catalog.items()},
        flush=True,
    )
    return catalog


def build_candidates(
    out_path: Path,
    *,
    n_c1_chained: int = 600,
    n_c2_compacted: int = 600,
) -> List[Dict[str, Any]]:
    cat = _index_subtask_catalog(max_per_kind=1400)
    rng = random.Random(20261225)
    for k in cat:
        rng.shuffle(cat[k])

    comp_pool = cat["composite"]
    rec_pool = cat["recovery"]
    armc_pool = cat["armc"]
    zoom_pool = cat["zoom"]
    if not comp_pool or not rec_pool:
        raise RuntimeError(f"Empty source catalogs for Pack C: { {k: len(v) for k, v in cat.items()} }")

    def _pick_chain(idx: int, *, is_c2: bool) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Build a 2–4 subtask chain strictly landing in [8,200, 15,200] est tokens & >= 8 supervised acts,
        heavily featuring complex composite ops (`hotkey/drag/scroll/dblclick/rightclick`) + `zoom` + real-OS!"""
        prior_tasks: List[Dict[str, Any]] = []
        if is_c2:
            # 1–2 real completed prior tasks summarized into canonical C2 prefix!
            p1 = comp_pool[(idx * 3) % len(comp_pool)]
            prior_tasks.append(p1)
            if idx % 2 == 0 and rec_pool:
                p2 = rec_pool[(idx * 5) % len(rec_pool)]
                if p2["sample_id"] != p1["sample_id"]:
                    prior_tasks.append(p2)

        used_sids = {p["sample_id"] for p in prior_tasks}
        live: List[Dict[str, Any]] = []
        tot_tok = 420 if is_c2 else 120
        tot_acts = 0

        # Deterministic diverse recipe per episode (100% uniform 22x40 VIDEO_TOKEN_ID real trajectories!)
        recipes = [
            ("composite", "armc", "composite"),
            ("composite", "recovery", "composite"),
            ("armc", "composite", "composite"),
            ("composite", "composite", "recovery"),
            ("recovery", "composite", "armc"),
            ("composite", "composite", "composite", "recovery"),
        ]
        recipe = recipes[idx % len(recipes)]
        pools_by_k = {"composite": comp_pool, "recovery": rec_pool, "armc": armc_pool or comp_pool}

        for slot_i, skind in enumerate(recipe):
            pool = pools_by_k[skind]
            for probe in range(len(pool)):
                cand = pool[(idx * 7 + slot_i * 13 + probe) % len(pool)]
                if cand["sample_id"] in used_sids:
                    continue
                if tot_tok + cand["est_tokens"] + 260 <= 15200:
                    live.append(cand)
                    used_sids.add(cand["sample_id"])
                    tot_tok += cand["est_tokens"] + 220
                    tot_acts += cand["num_acts"]
                    break
            if tot_tok >= 9600 and tot_acts >= 9 and len(live) >= 2:
                break

        # Top-up to guarantee >= 8,400 est tokens & >= 8 acts without exceeding 15,200!
        fallback_pool = comp_pool + rec_pool + armc_pool
        for probe in range(len(fallback_pool)):
            if tot_tok >= 8600 and tot_acts >= 8 and len(live) >= 2:
                break
            cand = fallback_pool[(idx * 11 + probe) % len(fallback_pool)]
            if cand["sample_id"] in used_sids:
                continue
            if tot_tok + cand["est_tokens"] + 260 <= 15200:
                live.append(cand)
                used_sids.add(cand["sample_id"])
                tot_tok += cand["est_tokens"] + 220
                tot_acts += cand["num_acts"]
        return prior_tasks, live

    cands: List[Dict[str, Any]] = []

    def _assign_effort(i: int, sc_key: str) -> Tuple[ReasoningEffort, bool]:
        # Preserve Qwen4 4-tier native distribution while keeping routine steps fast 0-CoT!
        r = hashlib.sha256(f"{sc_key}:{i}".encode("utf-8")).digest()[0] % 20
        if r < 4:
            return "off", True
        if r < 15:
            return "low", (r in (4, 5))
        if r < 19:
            return "high", False
        return "xhigh", False

    total = n_c1_chained + n_c2_compacted
    for i in range(total):
        is_c2 = i >= n_c1_chained
        sc = "c2_compacted_multitask_composite" if is_c2 else "c1_multitask_chained_composite"
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, sc)
        prior_tasks, live_tasks = _pick_chain(i, is_c2=is_c2)
        if len(live_tasks) < 2:
            continue
        eid = f"lmc2_{'c2' if is_c2 else 'c1'}_{i:04d}"
        ev_hash = hashlib.sha256(
            json.dumps(
                {
                    "eid": eid,
                    "sc": sc,
                    "lang": lang,
                    "prior": [p["sample_id"] for p in prior_tasks],
                    "live": [t["sample_id"] for t in live_tasks],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        cands.append(
            {
                "episode_id": eid,
                "schema_version": SCHEMA_VERSION,
                "scenario_type": sc,
                "is_c2_compacted": is_c2,
                "lang": lang,
                "q4_target_effort": q4_eff,
                "q35_empty_think": q35_empty,
                "prior_tasks": prior_tasks,
                "live_tasks": live_tasks,
                "est_total_tokens": sum(t["est_tokens"] for t in live_tasks) + (420 if is_c2 else 120) + 220 * len(live_tasks),
                "est_total_acts": sum(t["num_acts"] for t in live_tasks),
                "evidence_hash": ev_hash,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in cands) + "\n", encoding="utf-8")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "total_candidates": len(cands),
        "by_scenario": dict(Counter(c["scenario_type"] for c in cands)),
        "by_lang": dict(Counter(c["lang"] for c in cands)),
        "est_tokens_min": min(c["est_total_tokens"] for c in cands),
        "est_tokens_mean": round(sum(c["est_total_tokens"] for c in cands) / len(cands)),
        "est_tokens_max": max(c["est_total_tokens"] for c in cands),
        "est_acts_mean": round(sum(c["est_total_acts"] for c in cands) / len(cands), 2),
    }
    (out_path.parent / "candidates_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[prepare pack_c]", json.dumps(summary, indent=2), flush=True)
    return cands


def select_stratified_pilot(cands: List[Dict[str, Any]], n: int = 20) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in cands:
        buckets[(c["scenario_type"], c["lang"])].append(c)
    keys = sorted(buckets.keys())
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < n and any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop(0))
        idx += 1
    return out[:n]


# ---------------------------------------------------------------------------
# Teacher Generation (Strict Concise <=25 tok <think>, Grounded Completions)
# ---------------------------------------------------------------------------

_SYS_PACKC_TEACHER = (
    "You author concise, strictly grounded multi-task GUI execution narration & compaction metadata in JSON.\n"
    "CRITICAL RULES:\n"
    "- Every `think` string MUST be a single ultra-short first-person clause (<= 13 English words or <= 18 Chinese chars).\n"
    "- NEVER include meta-commentary ('Thinking Process', 'The user wants', 'I need to', 'JSON', markdown, numbered lists, coordinates, or protocol tags).\n"
    "- Every `completion_say` must be 1 concise factual past-tense sentence confirming the specific subtask is done.\n"
    "- Match the requested target language strictly (Simplified Chinese for zh, English for en)."
)


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    s = str(raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _generate_one(
    client: MuzeTeacherClient,
    cand: Dict[str, Any],
    budget: DualTokBudget,
    teacher_model: str,
    teacher_effort: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lang = cand["lang"]
    lang_name = "Simplified Chinese (简体中文)" if lang == "zh" else "English"
    is_c2 = bool(cand["is_c2_compacted"])
    prior_tasks = cand["prior_tasks"]
    live_tasks = cand["live_tasks"]
    last_err = "unknown"

    prior_desc = [
        {"idx": i, "goal_orig": p["goal_orig"], "actions": p["actions_summary"][:6]}
        for i, p in enumerate(prior_tasks)
    ]
    live_desc = [
        {"idx": i, "kind": t["source_kind"], "goal_orig": t["goal_orig"], "actions": t["actions_summary"][:6]}
        for i, t in enumerate(live_tasks)
    ]

    for attempt in range(3):
        retry_hint = f"\nPrevious output failed validation ({last_err}). Fix strictly." if attempt > 0 else ""
        prompt = (
            f"Target language: {lang_name}.\n"
            f"Is C2 compacted continuation: {is_c2}.\n"
            f"Completed prior tasks (before compaction, if any): {json.dumps(prior_desc, ensure_ascii=False)}\n"
            f"Live sequential subtasks to execute: {json.dumps(live_desc, ensure_ascii=False)}\n"
            f"Return JSON with:\n"
            f"- prior_dialogue: array of objects (1 per completed prior task, empty if none) with keys `goal` (natural goal in {lang_name}) and `completion_say` (1 concise factual past-tense confirmation in {lang_name}).\n"
            f"- live_turns: array of {len(live_tasks)} objects (1 per live subtask in order) with keys:\n"
            f"  * `goal`: natural user goal in {lang_name} preserving all literal names/IDs/strings from goal_orig.\n"
            f"  * `onset_think`: 1 ultra-short thought (<= 13 English words or <= 18 Chinese chars, NO coordinates, NO meta-phrases) for starting that subtask (for live subtask 0 under C2, briefly note continuing cleanly after prior completed task).\n"
            f"  * `completion_say`: 1 concise factual past-tense sentence in {lang_name} confirming that subtask is complete.{retry_hint}"
        )
        msgs = [
            {"role": "system", "content": _SYS_PACKC_TEACHER},
            {"role": "user", "content": prompt},
        ]
        try:
            resp = client.chat_sync(
                messages=msgs,
                response_format={"type": "json_object"},
                cache_namespace=f"{SCHEMA_VERSION}:{cand['scenario_type']}:a{attempt}",
                temperature=0.4 if attempt == 0 else 0.7,
                max_tokens=2048,
            )
        except Exception as exc:
            last_err = f"api_err:{type(exc).__name__}:{str(exc)[:80]}"
            continue

        parsed = _extract_json_obj(resp.text)
        if not parsed:
            last_err = "json_parse_fail"
            continue

        p_dlg = parsed.get("prior_dialogue") or []
        l_turns = parsed.get("live_turns") or []
        if not isinstance(p_dlg, list) or len(p_dlg) != len(prior_tasks):
            last_err = f"prior_len_mismatch:{len(p_dlg)}!={len(prior_tasks)}"
            continue
        if not isinstance(l_turns, list) or len(l_turns) != len(live_tasks):
            last_err = f"live_len_mismatch:{len(l_turns)}!={len(live_tasks)}"
            continue

        err: Optional[str] = None
        clean_prior: List[Dict[str, str]] = []
        for pd in p_dlg:
            g = _clean_text((pd or {}).get("goal"))
            s = _clean_text((pd or {}).get("completion_say"))
            err = (
                validate_prose_text(g, lang, min_zh=2, max_zh=180, min_en_words=2, max_en_words=55, field="p_goal")
                or validate_prose_text(s, lang, min_zh=5, max_zh=140, min_en_words=3, max_en_words=45, field="p_say")
            )
            if err:
                break
            clean_prior.append({"goal": g, "completion_say": s})
        if err:
            last_err = err
            continue

        clean_live: List[Dict[str, str]] = []
        th_lens: List[int] = []
        for lt in l_turns:
            g = _clean_text((lt or {}).get("goal"))
            th = _clean_text((lt or {}).get("onset_think"))
            cs = _clean_text((lt or {}).get("completion_say"))
            err = (
                validate_prose_text(g, lang, min_zh=2, max_zh=180, min_en_words=2, max_en_words=55, field="l_goal")
                or validate_think_text(th, lang, budget)
                or validate_prose_text(cs, lang, min_zh=5, max_zh=140, min_en_words=3, max_en_words=45, field="l_say")
            )
            if err:
                break
            th_lens.append(budget.max_tokens(th))
            clean_live.append({"goal": g, "onset_think": th, "completion_say": cs})
        if err:
            last_err = err
            continue

        return {
            **cand,
            "quality_passed": True,
            "fail_reason": "ok",
            "max_think_tokens_dual": max(th_lens) if th_lens else 0,
            "teacher_model": teacher_model,
            "teacher_reasoning_effort": teacher_effort,
            "cache_hit": bool(resp.cache_hit),
            "latency_s": round(time.perf_counter() - t0, 2),
            "teacher_output": {"prior_dialogue": clean_prior, "live_turns": clean_live},
        }

    return {
        **cand,
        "quality_passed": False,
        "fail_reason": last_err,
        "teacher_model": teacher_model,
        "teacher_reasoning_effort": teacher_effort,
        "latency_s": round(time.perf_counter() - t0, 2),
    }


def run_generate(
    candidates: List[Dict[str, Any]],
    out_jsonl: Path,
    cost_dir: Path,
    *,
    workers: int = 16,
    overwrite: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    teacher_model, teacher_effort = resolve_teacher_config()
    budget = DualTokBudget()

    done_keys: set[Tuple[str, str, str]] = set()
    existing: List[Dict[str, Any]] = []
    if (not overwrite) and out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("quality_passed") and r.get("schema_version") == SCHEMA_VERSION:
                k = (str(r.get("episode_id")), str(r.get("schema_version")), str(r.get("evidence_hash")))
                if k not in done_keys:
                    done_keys.add(k)
                    existing.append(r)

    todo = [c for c in candidates if (c["episode_id"], c["schema_version"], c["evidence_hash"]) not in done_keys]
    print(
        f"[generate {SCHEMA_VERSION}] teacher={teacher_model} effort={teacher_effort} | "
        f"total={len(candidates)} done={len(done_keys)} todo={len(todo)} workers={workers}",
        flush=True,
    )
    if not todo:
        return existing, {"elapsed_s": 0.0, "todo": 0, "total_passed": len(existing), "estimated_cost_usd": 0.0}

    cost_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tracker = CostTracker(log_path=cost_dir / f"{out_jsonl.stem}_cost.jsonl")
    client = MuzeTeacherClient(
        model=teacher_model,
        reasoning_effort=teacher_effort,
        cache_path=MUZE_CACHE_DIR,
        cost_tracker=tracker,
        max_retries=10,
        base_backoff_s=1.0,
        max_backoff_s=30.0,
        timeout_s=180.0,
        initial_concurrency_per_key=min(12, max(4, workers // 2)),
        max_concurrency_per_key=16,
        trust_env_proxy=False,
    )

    t0 = time.monotonic()
    lock = threading.Lock()
    new_results: List[Dict[str, Any]] = []
    ok_n = 0
    fails: Counter[str] = Counter()
    mode = "w" if overwrite else "a"

    try:
        with out_jsonl.open(mode, encoding="utf-8") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = [ex.submit(_generate_one, client, c, budget, teacher_model, teacher_effort) for c in todo]
                for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    with lock:
                        new_results.append(rec)
                        if rec.get("quality_passed"):
                            ok_n += 1
                        else:
                            fails[str(rec.get("fail_reason") or "err")] += 1
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                    if i % 25 == 0 or i == len(todo):
                        el = time.monotonic() - t0
                        cs = client.cost_summary()
                        print(
                            f"[generate pack_c] {i}/{len(todo)} | pass={ok_n}/{i} ({100.0*ok_n/i:.1f}%) | "
                            f"elapsed={el:.1f}s | cost=${cs.get('estimated_cost_usd', 0):.4f}",
                            flush=True,
                        )
    finally:
        el = time.monotonic() - t0
        cs = client.cost_summary()
        (cost_dir / f"{out_jsonl.stem}_cost.json").write_text(json.dumps(cs, indent=2), encoding="utf-8")
        client.close()

    all_passed = existing + [r for r in new_results if r.get("quality_passed")]
    stats = {
        "schema_version": SCHEMA_VERSION,
        "teacher_model": teacher_model,
        "teacher_reasoning_effort": teacher_effort,
        "todo": len(todo),
        "new_passed": ok_n,
        "total_passed": len(all_passed),
        "fail_counts": dict(fails),
        "elapsed_s": round(el, 2),
        "eps_per_min": round(len(todo) / max(el / 60.0, 1e-6), 2),
        "estimated_cost_usd": round(float(cs.get("estimated_cost_usd", 0.0)), 4),
        "max_think_tokens_dual": max((int(r.get("max_think_tokens_dual", 0)) for r in all_passed), default=0),
    }
    return all_passed, stats


# ---------------------------------------------------------------------------
# 0-GPU Multi-Task Chained / C2-Compacted Streaming Splice
# ---------------------------------------------------------------------------

def _enc_proto(tok: Any, text: str) -> List[int]:
    return [int(i) for i in tok.encode(text, add_special_tokens=False)]


def _corner_delta_from_vis_event(ev: ParsedEvent, grid_hw: Tuple[int, int]) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
    h, w = grid_hw
    assert ev.vis_embeds is not None
    if ev.is_keyframe and int(ev.vis_embeds.shape[0]) == h * w:
        emb = ev.vis_embeds.reshape(h, w, -1)
        quads = [(0, 0), (h - 1, w - 4)]
        chunk = torch.cat([emb[0, 0:4, :], emb[h - 1, w - 4 : w, :]], dim=0).to(dtype=torch.bfloat16).contiguous()
        return quads, chunk
    # Fallback: use first and last quad from ev.quad_coords
    assert ev.quad_coords and len(ev.quad_coords) >= 1
    if len(ev.quad_coords) == 1:
        return [ev.quad_coords[0]], ev.vis_embeds[:4].to(dtype=torch.bfloat16).contiguous()
    return [ev.quad_coords[0], ev.quad_coords[-1]], torch.cat(
        [ev.vis_embeds[:4], ev.vis_embeds[-4:]], dim=0
    ).to(dtype=torch.bfloat16).contiguous()


def _splice_one_pack_c_sample(
    rec: Dict[str, Any],
    parsed_subtasks: Dict[Tuple[str, str], ParsedSubtask],
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
) -> Tuple[CachedSample, Dict[str, Any]]:
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    force_empty_all = (model_family == "qwen4" and eff == "off") or (
        model_family == "qwen3_5" and bool(rec.get("q35_empty_think"))
    )
    tout = rec["teacher_output"]
    is_c2 = bool(rec["is_c2_compacted"])
    live_specs = rec["live_tasks"]
    live_turns = tout["live_turns"]

    out_ids: List[int] = []
    out_lw: List[float] = []
    out_vis_coords: List[Tuple[int, int]] = []
    out_quad_coords: List[Tuple[int, int]] = []
    out_vis_chunks: List[torch.Tensor] = []
    think_spans: List[ThinkSpan] = []

    step_idx = 0
    ack_counter = 0
    n_sup_acts = 0
    n_zero_cot_acts = 0
    n_nonempty_cot_acts = 0
    n_complex_acts = 0
    n_sleep_toks = 0
    grid_hw = (22, 40)

    def _unsup(tids: Sequence[int]) -> None:
        out_ids.extend(int(x) for x in tids)
        out_lw.extend([0.0] * len(tids))

    def _emit_user(t_sec: float, text: str) -> None:
        _unsup(build_user_input_tick(t_sec, text, tokenizer).token_ids)

    def _emit_ack(t_sec: float, status: str) -> None:
        nonlocal ack_counter
        ack_counter += 1
        _unsup(_enc_proto(tokenizer, f"{format_timestamp(t_sec)}[ack #{ack_counter}: {status}]"))

    def _emit_video(t_sec: float, quads: List[Tuple[int, int]], chunk: torch.Tensor, is_kf: bool) -> None:
        seg = build_visual_tick(
            l_before=len(out_ids),
            timestamp_sec=t_sec,
            quad_coords=quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=is_kf,
        )
        _unsup(seg.token_ids)
        out_vis_coords.extend(seg.visual_coords)
        out_quad_coords.extend(quads)
        out_vis_chunks.append(chunk.to(dtype=torch.bfloat16).contiguous())

    def _emit_zoom_img(t_sec: float, status_ack: str, emb_crop: torch.Tensor) -> None:
        nonlocal ack_counter
        ack_counter += 1
        hz, wz, dz = int(emb_crop.shape[0]), int(emb_crop.shape[1]), int(emb_crop.shape[2])
        hdr = _enc_proto(tokenizer, f"{format_timestamp(t_sec)}[ack #{ack_counter}: {status_ack}]")
        z_ids, z_coords = build_static_image_tokens(hz, wz)
        _unsup(hdr + z_ids)
        out_vis_coords.extend(z_coords)
        out_vis_chunks.append(emb_crop.reshape(hz * wz, dz).to(dtype=torch.bfloat16).contiguous())

    def _encode_think(th_text: str, *, supervised: bool) -> Tuple[List[int], List[float]]:
        th = "" if force_empty_all else th_text.strip()
        w = 1.0 if supervised else 0.0
        base = len(out_ids)
        if model_family == "qwen4":
            if th:
                o, b, c = [THINK_OPEN_ID], encode_untrusted_text(tokenizer, th), [THINK_CLOSE_ID]
                tids = o + b + c
                if supervised:
                    think_spans.append(ThinkSpan(base, base + len(tids), step_idx, False, base + len(o), base + len(o) + len(b)))
            else:
                tids = [THINK_OPEN_ID, THINK_CLOSE_ID]
        else:
            if th:
                o = _enc_proto(tokenizer, f"{THINK_START_TOKEN}\n")
                b = encode_untrusted_text(tokenizer, th)
                c = _enc_proto(tokenizer, f"\n{THINK_END_TOKEN}")
                tids = o + b + c
                if supervised:
                    think_spans.append(ThinkSpan(base, base + len(tids), step_idx, False, base + len(o), base + len(o) + len(b)))
            else:
                tids = _enc_proto(tokenizer, f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}")
        return tids, [w] * len(tids)

    def _emit_act(th_text: str, act_body: str, *, supervised: bool) -> None:
        nonlocal step_idx, n_sup_acts, n_zero_cot_acts, n_nonempty_cot_acts, n_complex_acts
        tids, tlws = _encode_think(th_text, supervised=supervised)
        a_ids = [pt.act_start_id] + _enc_proto(tokenizer, act_body) + [pt.act_end_id]
        w = 1.0 if supervised else 0.0
        out_ids.extend(tids + a_ids)
        out_lw.extend(tlws + [w] * len(a_ids))
        step_idx += 1
        if supervised:
            n_sup_acts += 1
            if (not force_empty_all) and th_text.strip():
                n_nonempty_cot_acts += 1
            else:
                n_zero_cot_acts += 1
            if _COMPLEX_OP_RE.search(act_body):
                n_complex_acts += 1

    def _emit_completion_say_sleep(say_text: str) -> None:
        nonlocal step_idx, n_sleep_toks
        tids, tlws = _encode_think("", supervised=True)
        s_ids = [pt.say_start_id] + encode_untrusted_text(tokenizer, say_text.strip()) + [pt.say_end_id, pt.sleep_id]
        out_ids.extend(tids + s_ids)
        out_lw.extend(tlws + [1.0] * len(s_ids))
        step_idx += 1
        n_sleep_toks += 1

    # Section 1: Either canonical C2 compaction prefix OR clean session prefix
    t_clock = 0.0
    if is_c2:
        completed_goals: List[str] = []
        dlg_lines: List[str] = []
        ledger_lines: List[str] = []
        t_prior = 0.0
        for p_spec, p_dlg in zip(rec["prior_tasks"], tout["prior_dialogue"]):
            completed_goals.append(p_dlg["goal"])
            dlg_lines.append(f"{format_timestamp(t_prior)} User: {p_dlg['goal']}")
            for a_txt in p_spec["actions_summary"][:6]:
                ack_counter += 1
                t_prior = round(t_prior + 1.2, 1)
                ledger_lines.append(f"{format_timestamp(t_prior)} [ack #{ack_counter}: dispatched] {a_txt}")
            t_prior = round(t_prior + 0.8, 1)
            dlg_lines.append(f"{format_timestamp(t_prior)} Assistant: <|say|>{p_dlg['completion_say']}<|/say|>")
            t_prior = round(t_prior + 2.0, 1)

        active_goal_0 = live_turns[0]["goal"]
        note_txt = build_deterministic_progress_note(completed_goals=completed_goals, ledger_lines=ledger_lines)
        c2_ids, _ = render_compaction_prefix_before_visual(
            system_prompt=DEFAULT_GUI_SYSTEM_PROMPT,
            goal_stack=[active_goal_0],  # STRICTLY active goal ONLY — zero stale completed goals!
            ledger_lines=ledger_lines,
            note_text=note_txt,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            reasoning_effort=eff,
            model_family=model_family,
            completed_goals=completed_goals,
            dialogue_lines=dlg_lines,
        )
        _unsup(c2_ids)
        t_clock = round(t_prior + 1.0, 1)
    else:
        sys_pfx = render_system_prefix(DEFAULT_GUI_SYSTEM_PROMPT, reasoning_effort=eff, model_family=model_family)
        _unsup(_enc_proto(tokenizer, sys_pfx))

    # Append each live subtask cleanly (preserving strictly monotonic timestamps & staying <= MAX_TARGET_SEQ_LEN)
    last_kf_ev: Optional[ParsedEvent] = None
    subtasks_emitted = 0

    for st_i, (spec, lturn) in enumerate(zip(live_specs, live_turns)):
        ps = parsed_subtasks[(spec["source_kind"], spec["sample_id"])]
        if subtasks_emitted >= 2 and (len(out_ids) + ps.est_tokens + 240 > MAX_TARGET_SEQ_LEN):
            break
        grid_hw = ps.grid_hw

        # Under C2, subtask 0's goal is already inside [GOAL_STACK]; emit user tick for all non-C2 subtask 0 and all subtask >= 1!
        if (not is_c2) or st_i > 0:
            _emit_user(t_clock, lturn["goal"])

        sub_t0: Optional[float] = None
        sub_last_t = t_clock
        pending_zoom_ack: Optional[str] = None
        sub_sup_act_idx = 0

        for ev in ps.events:
            if sub_t0 is None:
                sub_t0 = ev.t_rel
            dt = max(0.0, ev.t_rel - sub_t0)
            ev_t = round(max(sub_last_t, t_clock + dt), 1)
            sub_last_t = ev_t

            if ev.kind == "vis_video":
                assert ev.quad_coords is not None and ev.vis_embeds is not None
                _emit_video(ev_t, ev.quad_coords, ev.vis_embeds, ev.is_keyframe)
                if ev.is_keyframe:
                    last_kf_ev = ev
            elif ev.kind == "ack":
                if "zoom_ready" in ev.text:
                    pending_zoom_ack = ev.text
                else:
                    _emit_ack(ev_t, ev.text)
            elif ev.kind == "vis_image":
                assert ev.vis_embeds is not None
                z_ack = pending_zoom_ack or "zoom_ready bbox=(0,0,1000,1000)"
                pending_zoom_ack = None
                _emit_zoom_img(ev_t, z_ack, ev.vis_embeds)
            elif ev.kind == "act":
                # Fast ~70% 0-CoT continuity: non-empty concise <=25 tok <think> ONLY on step 0 of each subtask!
                use_th = lturn["onset_think"] if (ev.supervised and sub_sup_act_idx == 0) else ""
                _emit_act(use_th, ev.text, supervised=ev.supervised)
                if ev.supervised:
                    sub_sup_act_idx += 1

        # Guarantee final dispatched ack + completion `<|say|>...<|/say|><|sleep|>` + stay-sleep settled frame!
        if last_kf_ev is not None:
            t_done = round(sub_last_t + 0.5, 1)
            # If last event was a supervised act (e.g. zoom_click without trailing ack), emit dispatched ack first
            if ps.events and ps.events[-1].kind == "act":
                _emit_ack(t_done, "dispatched")
                t_done = round(t_done + 0.4, 1)
            cq, cc = _corner_delta_from_vis_event(last_kf_ev, grid_hw)
            _emit_video(t_done, cq, cc, False)
            _emit_completion_say_sleep(lturn["completion_say"])
            # Stay-sleep tick(s): 1 between subtasks, 2 at final subtask end (`gui_stay_sleep >= 2`!)
            is_last_sub = (st_i == len(live_specs) - 1) or (len(out_ids) + 2500 > MAX_TARGET_SEQ_LEN)
            n_stay = 2 if is_last_sub else 1
            t_cur = t_done
            for sk in range(n_stay):
                t_cur = round(t_cur + (1.4 if sk == 0 else 2.0), 1)
                _emit_video(t_cur, cq, cc, False)
                out_ids.append(pt.sleep_id)
                out_lw.append(1.0)
                n_sleep_toks += 1
            t_clock = round(t_cur + 1.8, 1)
        else:
            _emit_completion_say_sleep(lturn["completion_say"])
            t_clock = round(sub_last_t + 2.0, 1)
        subtasks_emitted += 1

    mrope = compute_sparse_mrope_positions(
        input_ids=out_ids,
        visual_coords=out_vis_coords,
        grid_hw=grid_hw,
        mode="full_canvas",
    )
    extra: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_hash": rec["evidence_hash"],
        "lang": rec["lang"],
        "model_family": model_family,
        "force_corner_anchors": True,
        "streaming_protocol_v2": True,
        "is_c2_compacted": is_c2,
        "num_subtasks": subtasks_emitted,
        "num_sup_acts": n_sup_acts,
        "num_complex_acts": n_complex_acts,
        "zero_cot_acts": n_zero_cot_acts,
        "nonempty_cot_acts": n_nonempty_cot_acts,
        "num_sleep_tokens": n_sleep_toks,
        "max_think_tokens_dual": rec.get("max_think_tokens_dual", 0),
        "teacher_model": rec.get("teacher_model", ""),
    }
    if eff is not None:
        extra["reasoning_effort"] = eff

    meta = CacheSampleMeta(
        sample_id=f"{rec['episode_id']}_{model_family}",
        bucket=BUCKET_NAME,
        scenario_type=rec["scenario_type"],
        is_s3_fork=False,
        think_spans=think_spans,
        script_id=rec["episode_id"],
        variant_id=f"{rec['scenario_type']}_{rec['lang']}",
        visual_token_id=VIDEO_TOKEN_ID,
        s3_fork_token_indices=[],
        extra=extra,
    )
    sample = CachedSample(
        visual_embeds=torch.cat(out_vis_chunks, dim=0).to(dtype=torch.bfloat16).contiguous(),
        quad_coords=torch.tensor(out_quad_coords, dtype=torch.int32),
        input_ids=torch.tensor(out_ids, dtype=torch.int64),
        position_ids=mrope.position_ids.to(dtype=torch.int64),
        loss_weights=torch.tensor(out_lw, dtype=torch.float32),
        ple_input_ids=mrope.ple_input_ids.to(dtype=torch.int64),
        meta=meta,
    )
    sample.validate(strict_s3_weights=True)
    viols = lint_sample(
        sample.input_ids.tolist(),
        sample.loss_weights.tolist(),
        int(sample.visual_embeds.shape[0]),
        sample.meta,
        tokenizer,
        model_family=model_family,
        max_seq_len=MAX_OUT_SEQ_LEN,
    )
    if viols:
        raise AssertionError(f"{sample.meta.sample_id}: lint violations {viols}")

    jsonl_meta = {
        "id": sample.meta.sample_id,
        "episode_id": rec["episode_id"],
        "bucket": BUCKET_NAME,
        "scenario_type": rec["scenario_type"],
        "lang": rec["lang"],
        "model_family": model_family,
        "reasoning_effort": eff,
        "seq_len": len(out_ids),
        "num_subtasks": subtasks_emitted,
        "num_sup_acts": n_sup_acts,
        "num_complex_acts": n_complex_acts,
        "zero_cot_ratio": round(n_zero_cot_acts / max(1, n_sup_acts), 3),
        "num_sleep_tokens": n_sleep_toks,
        "is_c2_compacted": is_c2,
        "prior_dialogue": tout["prior_dialogue"],
        "live_turns": tout["live_turns"],
        "live_source_refs": [{"kind": s["source_kind"], "sample_id": s["sample_id"]} for s in live_specs[:subtasks_emitted]],
    }
    return sample, jsonl_meta


def _load_needed_subtasks(
    kind: str,
    needed_specs: Dict[str, Optional[int]],
    *,
    model_family: ModelFamily,
    tokenizer: Any,
    pt: ProtocolTokens,
) -> Dict[Tuple[str, str], ParsedSubtask]:
    if not needed_specs:
        return {}
    src_dir = SRC_CACHES[kind][model_family]
    mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    out: Dict[Tuple[str, str], ParsedSubtask] = {}

    def _read_shard(sh: Dict[str, Any]) -> List[Tuple[str, ParsedSubtask]]:
        metas: List[CacheSampleMeta] = []
        for ln in (src_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("sample_id") in needed_specs:
                metas.append(CacheSampleMeta.from_dict(d))
        if not metas:
            return []
        local: List[Tuple[str, ParsedSubtask]] = []
        with safe_open(str(src_dir / sh["shard_file"]), framework="pt", device="cpu") as h:
            for m in metas:
                p = m.tensor_prefix
                rec = CachedSample(
                    visual_embeds=h.get_tensor(f"{p}.visual_embeds"),
                    quad_coords=h.get_tensor(f"{p}.quad_coords"),
                    input_ids=h.get_tensor(f"{p}.input_ids"),
                    position_ids=h.get_tensor(f"{p}.position_ids"),
                    loss_weights=h.get_tensor(f"{p}.loss_weights"),
                    ple_input_ids=h.get_tensor(f"{p}.ple_input_ids"),
                    meta=m,
                )
                ps = _parse_cached_subtask(rec, tokenizer, pt, source_kind=kind, max_acts=needed_specs[m.sample_id])
                local.append((m.sample_id, ps))
        return local

    shards = list(mf["shards"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        it = iter(shards)
        inflight: List[concurrent.futures.Future] = []
        for _ in range(3):
            sh0 = next(it, None)
            if sh0 is not None:
                inflight.append(ex.submit(_read_shard, sh0))
        while inflight:
            fut = inflight.pop(0)
            nxt = next(it, None)
            if nxt is not None:
                inflight.append(ex.submit(_read_shard, nxt))
            for sid, ps in fut.result():
                out[(kind, sid)] = ps
    return out


def format_decoded_head_tail(sample: CachedSample, tokenizer: Any) -> str:
    ids = sample.input_ids.tolist()
    lw = sample.loss_weights.tolist()
    parts: List[str] = []
    i, n = 0, len(ids)
    while i < n:
        tid = ids[i]
        if tid in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID):
            tag = "VID" if tid == VIDEO_TOKEN_ID else "IMG"
            j = i
            while j < n and ids[j] == tid:
                j += 1
            parts.append(f"<{tag}x{j-i}@{i}>")
            i = j
        elif tid in PROTO_DISPLAY:
            parts.append(f"[{int(round(lw[i]))}]{PROTO_DISPLAY[tid]}")
            i += 1
        else:
            j = i
            w0 = int(round(lw[i]))
            while j < n and ids[j] not in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID) and ids[j] not in PROTO_DISPLAY and int(round(lw[j])) == w0:
                j += 1
            parts.append(f"[{w0}]{tokenizer.decode(ids[i:j], skip_special_tokens=False)}")
            i = j
    full = "".join(parts)
    if len(full) <= 1400:
        return full
    return full[:750] + "\n  ... [middle omitted] ...\n" + full[-650:]


def export_and_splice(
    passed_rows: List[Dict[str, Any]],
    *,
    model_family: ModelFamily,
    jsonl_out_path: Path,
    dst_cache_root: Path,
    dump_decoded: int = 2,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tok_path = TOK_PATH_4B if model_family == "qwen3_5" else TOK_PATH_Q4
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)
    pt = bind_protocol_tokens(tokenizer)

    ref_mf = json.loads((SRC_CACHES["composite"][model_family] / "manifest.json").read_text(encoding="utf-8"))
    ref_ck = ref_mf["cache_key"]
    out_ck = CacheKeySpec(
        vit_model_id=str(ref_ck["vit_model_id"]),
        grid_hw=(int(ref_ck["grid_hw"][0]), int(ref_ck["grid_hw"][1])),
        bitrate_tier=f"streaming_{SCHEMA_VERSION}",
        gate_params_hash=hashlib.sha256(f"{ref_ck['gate_params_hash']}:{SCHEMA_VERSION}".encode("utf-8")).hexdigest()[:16],
    )
    out_dir = resolve_bucket_cache_dir(dst_cache_root, BUCKET_NAME, out_ck.cache_key_hash())
    if out_dir.exists():
        shutil.rmtree(out_dir)

    writer = CacheShardWriter(cache_root=dst_cache_root, bucket=BUCKET_NAME, cache_key=out_ck)
    scen_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    seq_lens: List[int] = []
    tot_acts = 0
    tot_z_acts = 0
    tot_cplx_acts = 0
    tot_sleeps = 0
    dumped: List[Tuple[str, str, str]] = []
    dumped_scens: set[str] = set()

    # Low-RAM chunked splicing (100 episodes/chunk -> <3 GB peak RSS on 14 GiB login node!)
    import gc
    chunk_size = 100
    jsonl_out_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_out_path.open("w", encoding="utf-8") as jfh:
        for ch_start in range(0, len(passed_rows), chunk_size):
            chunk_rows = passed_rows[ch_start : ch_start + chunk_size]
            need_by_kind: Dict[str, Dict[str, Optional[int]]] = defaultdict(dict)
            for r in chunk_rows:
                for st in r["live_tasks"]:
                    need_by_kind[st["source_kind"]][st["sample_id"]] = st.get("max_acts")

            parsed_map: Dict[Tuple[str, str], ParsedSubtask] = {}
            for kind, id_map in need_by_kind.items():
                parsed_map.update(_load_needed_subtasks(kind, id_map, model_family=model_family, tokenizer=tokenizer, pt=pt))

            for r in chunk_rows:
                try:
                    s, jmeta = _splice_one_pack_c_sample(r, parsed_map, tokenizer, pt, model_family=model_family)
                    writer.add(s)
                    jfh.write(json.dumps(jmeta, ensure_ascii=False) + "\n")
                    scen_counts[s.meta.scenario_type] += 1
                    lang_counts[r["lang"]] += 1
                    seq_lens.append(int(s.input_ids.numel()))
                    tot_acts += int(s.meta.extra["num_sup_acts"])
                    tot_z_acts += int(s.meta.extra["zero_cot_acts"])
                    tot_cplx_acts += int(s.meta.extra["num_complex_acts"])
                    tot_sleeps += int(s.meta.extra["num_sleep_tokens"])
                    if len(dumped) < dump_decoded and (s.meta.scenario_type not in dumped_scens or len(dumped_scens) >= 2):
                        dumped.append((s.meta.sample_id, s.meta.scenario_type, format_decoded_head_tail(s, tokenizer)))
                        dumped_scens.add(s.meta.scenario_type)
                except Exception as exc:
                    failed[f"{type(exc).__name__}:{str(exc)[:100]}"] += 1
            del parsed_map
            gc.collect()

    mf_out = writer.close()

    summary = {
        "schema_version": SCHEMA_VERSION,
        "model_family": model_family,
        "jsonl_path": str(jsonl_out_path),
        "out_dir": str(out_dir),
        "cache_key_hash": out_ck.cache_key_hash(),
        "vit_model_id": out_ck.vit_model_id,
        "d_llm": mf_out.d_llm,
        "total_samples": mf_out.total_samples,
        "total_tokens": mf_out.total_tokens,
        "total_tokens_B": round(mf_out.total_tokens / 1e9, 6),
        "total_valid_tokens": mf_out.total_valid_tokens,
        "total_valid_tokens_B": round(mf_out.total_valid_tokens / 1e9, 6),
        "shards": len(mf_out.shards),
        "seq_len_min": min(seq_lens) if seq_lens else 0,
        "seq_len_mean": round(sum(seq_lens) / max(1, len(seq_lens))) if seq_lens else 0,
        "seq_len_max": max(seq_lens) if seq_lens else 0,
        "pct_over_8k": round(100.0 * sum(1 for x in seq_lens if x >= 8000) / max(1, len(seq_lens)), 1),
        "mean_acts_per_ep": round(tot_acts / max(1, len(seq_lens)), 2),
        "zero_cot_act_ratio": round(tot_z_acts / max(1, tot_acts), 3),
        "complex_act_ratio": round(tot_cplx_acts / max(1, tot_acts), 3),
        "mean_sleep_tokens_per_ep": round(tot_sleeps / max(1, len(seq_lens)), 2),
        "scenario_counts": dict(scen_counts),
        "lang_counts": dict(lang_counts),
        "failed_splice": dict(failed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "splice_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[splice pack_c {model_family}]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if dumped:
        print(f"\n=== DECODED PACK_C ({model_family}, n={len(dumped)}) ===", flush=True)
        for sid, sc, txt in dumped:
            print(f"\n--- {sid} [{sc}] ---\n{txt}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & 0-GPU Splice long_multitask_c2_composite_v1 (8K-15.8K tok)")
    ap.add_argument("--mode", choices=["prepare", "pilot", "generate", "splice"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model-family", choices=["qwen3_5", "qwen4", "both"], default="both")
    ap.add_argument("--dump-decoded", type=int, default=2)
    ap.add_argument("--n-c1", type=int, default=600)
    ap.add_argument("--n-c2", type=int, default=600)
    args = ap.parse_args()

    cand_path = args.work_dir / "candidates.jsonl"

    if args.mode == "prepare":
        build_candidates(cand_path, n_c1_chained=args.n_c1, n_c2_compacted=args.n_c2)
        return

    if args.mode == "pilot":
        pilot_dir = args.work_dir / "pilot_20"
        pilot_dir.mkdir(parents=True, exist_ok=True)
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(cand_path, n_c1_chained=args.n_c1, n_c2_compacted=args.n_c2)
        )
        pilot_cands = select_stratified_pilot(cands, n=args.pilot_n)
        (pilot_dir / "pilot_candidates.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in pilot_cands) + "\n", encoding="utf-8"
        )
        passed_rows, gen_stats = run_generate(
            pilot_cands, pilot_dir / "pilot_generated.jsonl", pilot_dir / "costs", workers=min(args.workers, args.pilot_n), overwrite=True
        )
        sum_4b = export_and_splice(
            passed_rows,
            model_family="qwen3_5",
            jsonl_out_path=pilot_dir / "long_multitask_c2_composite_v1_pilot_qwen35_native.jsonl",
            dst_cache_root=pilot_dir / "cache_4b",
            dump_decoded=args.dump_decoded,
        )
        sum_q4 = export_and_splice(
            passed_rows,
            model_family="qwen4",
            jsonl_out_path=pilot_dir / "long_multitask_c2_composite_v1_pilot_qwen4_4tier_native.jsonl",
            dst_cache_root=pilot_dir / "cache_q4",
            dump_decoded=args.dump_decoded,
        )
        proj_n = args.n_c1 + args.n_c2
        est_cost = round(float(gen_stats["estimated_cost_usd"]) * (proj_n / max(args.pilot_n, 1)), 2)
        report = {
            "schema_version": SCHEMA_VERSION,
            "pilot_gen_stats": gen_stats,
            "pilot_4b": sum_4b,
            "pilot_q4": sum_q4,
            "full_scale_projection": {
                "target_samples": proj_n,
                "est_api_cost_usd": est_cost,
                "est_wall_min": round(proj_n / max(float(gen_stats.get("eps_per_min", 1.0)), 0.1), 1),
            },
        }
        (pilot_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n[PACK_C PILOT PROJECTION]", json.dumps(report["full_scale_projection"], indent=2), flush=True)
        return

    if args.mode == "generate":
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(cand_path, n_c1_chained=args.n_c1, n_c2_compacted=args.n_c2)
        )
        passed_rows, stats = run_generate(
            cands, args.work_dir / "generated_all.jsonl", args.work_dir / "costs", workers=args.workers, overwrite=False
        )
        (args.work_dir / "generation_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[generate pack_c DONE]", json.dumps(stats, indent=2), flush=True)
        return

    if args.mode == "splice":
        gen_p = args.work_dir / "generated_all.jsonl"
        passed_rows = [
            json.loads(l)
            for l in gen_p.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("quality_passed") and json.loads(l).get("schema_version") == SCHEMA_VERSION
        ]
        if args.model_family in ("qwen3_5", "both"):
            export_and_splice(
                passed_rows,
                model_family="qwen3_5",
                jsonl_out_path=args.work_dir / "long_multitask_c2_composite_v1_qwen35_native.jsonl",
                dst_cache_root=DST_ROOT_4B,
                dump_decoded=args.dump_decoded,
            )
        if args.model_family in ("qwen4", "both"):
            export_and_splice(
                passed_rows,
                model_family="qwen4",
                jsonl_out_path=args.work_dir / "long_multitask_c2_composite_v1_qwen4_4tier_native.jsonl",
                dst_cache_root=DST_ROOT_Q4,
                dump_decoded=args.dump_decoded,
            )


if __name__ == "__main__":
    main()
