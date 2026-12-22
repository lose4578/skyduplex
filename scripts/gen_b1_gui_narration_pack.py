#!/usr/bin/env python3
"""Generate & Splice `b1_gui_narration_pack_v1` (`#24` / `#27`): Bilingual Streaming GUI Progress Narration + Clean Chitchat/Safety-Refusal.

Strict Design Rules:
- Teacher: EXCLUSIVELY `teacher-model` with `reasoning_effort="high"` via `MuzeTeacherClient` (`.env.local` `MUZE_API_KEY_*`).
  ZERO Qwen teacher generation, ZERO hardcoded string templates, ZERO `a2`/`a3` scraping, ZERO negated ViT hacks!
- Reuses EXACT on-disk 2-corner-anchored BF16 `visual_embeds` from existing 4B (`d_llm=2560`, `f5caf09a0b2fd08f`)
  and Qwen4 (`d_llm=2048`, `8b8c43e37338bc1f`) caches (`b1_batch0_1500`, `b1_recovery`, `b1_composite_ops_v1`) — 0-GPU splice!
- ONE canonical `#543`-compliant 1-decision-per-tick streaming cadence:
    * Opening ack (~55% multi-step): `<|say|>...<|/say|>` -> `<t+0.3s>` (or next visual tick) -> `<|act|>...<|/act|>`
    * Mid-task milestone narration (1–2 real transitions per multi-step episode: R1/R2 modal recovery, S1 guard rejection retry,
      page/form/confirm phase switch — NEVER noisy chatter on trivial keystrokes): `<|say|>...<|/say|>` -> `<t+0.3s>` -> `<|act|>`
    * Autonomous completion narration (~90%, ZERO fake user meta-prompt!): after final `[ack #N: dispatched]` + settled post-action
      visual ticks -> `<|say|>...<|/say|>` -> `<t+0.3s>` -> `<|sleep|>` (or `<note>` on `s4_chained`)
    * Clean bilingual Chitchat & Safety-Refusal streaming episodes (`gui_chitchat_{init,mid}`, `gui_safety_refusal_{init,mid}`):
      real 2-corner-anchored keyframes + real Step-0/`[ack #1: dispatched]`/delta prefixes (prefix `lw=0.0`), ZERO `<|wait|>`,
      ZERO `<|act|>` on chitchat/refusal turns, strictly disjoint from `eval_behavior_probe.py`!
- Native model format parity:
    * `qwen3_5` (4B): native binary thinking (`<think>\\n...\\n</think>` / `<think>\\n\\n</think>`), ZERO `Reasoning effort is set to ...`.
    * `qwen4` (35B): native 4-tier `encoding_qwen4.py` (`off/low/high/xhigh`), tight `<think>...</think>` / `<think></think>`,
      strictly empty `<think></think>` whenever `effort == "off"`.
- Full recompute of mod-4 `<|vision_start|>` alignment (`idx % 4 == 3`), 4D M-RoPE `position_ids`, `ple_input_ids`,
  `think_spans`, `quad_coords`, `over16k == 0`, monotonic timestamps, and `CachedSample.validate(strict_s3_weights=True)` on 100%.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from safetensors import safe_open
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from skydive.cache.schema import (
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    resolve_bucket_cache_dir,
)
from skydive.eval.eval_behavior_probe import build_behavior_probe_cases
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    format_effort_system_header,
    normalize_reasoning_effort,
)
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.rendering import DEFAULT_GUI_SYSTEM_PROMPT, render_system_prefix
from skydive.protocol.ticks import (
    build_user_input_tick,
    build_visual_tick,
    build_wait_heartbeat_tick,
    format_timestamp,
)
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    IMAGE_TOKEN_ID,
    NOTE_END,
    NOTE_START,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    WAIT_TOKEN,
    ProtocolTokens,
    bind_protocol_tokens,
)
from skydive.teacher import CostTracker, MuzeTeacherClient
from skydive.teacher.client import encode_image_bytes

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

BUCKET_NAME = "b1_gui_narration_pack_v1"
DEFAULT_WORK_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/b1_gui_narration_pack_v1"
MUZE_CACHE_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "raw/muze_cache/entries"

DST_ROOT_4B = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "vit_cache_tier_b_pp_corners"
DST_ROOT_Q4 = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "vit_cache_qwen4_corners"

TOK_PATH_4B = os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen3.5-4B")
TOK_PATH_Q4 = os.path.join(os.environ.get("SKY_OSS_CKPT", "./checkpoints"), "models/Qwen4-35B-A3B")

SOURCE_SPECS: Dict[str, Dict[str, str]] = {
    "batch0": {
        "cache_4b": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "vit_cache_tier_b_pp_corners/b1_batch0_1500/clean/bucket1_farm/f5caf09a0b2fd08f"),
        "cache_q4": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "vit_cache_qwen4_corners/b1_batch0_1500/clean/bucket1_farm/8b8c43e37338bc1f"),
        "scripts": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/bucket1_farm/batch0_1500/phase1_scripts.jsonl"),
        "renders": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/bucket1_farm/batch0_1500/phase2_renders_p03_repaired.jsonl"),
    },
    "recovery": {
        "cache_4b": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "vit_cache_tier_b_pp_corners/b1_recovery/clean/bucket1_farm/f5caf09a0b2fd08f"),
        "cache_q4": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "vit_cache_qwen4_corners/b1_recovery/clean/bucket1_farm/8b8c43e37338bc1f"),
        "scripts": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/bucket1_farm/tier_a_recovery_pack/recovery_scripts.jsonl"),
        "renders": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/bucket1_farm/tier_a_recovery_pack/recovery_renders_p03_repaired.jsonl"),
    },
    "composite": {
        "cache_4b": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "vit_cache_tier_b_pp_corners/clean/b1_composite_ops_v1/f5caf09a0b2fd08f"),
        "cache_q4": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "vit_cache_qwen4_corners/clean/b1_composite_ops_v1/8b8c43e37338bc1f"),
        "scripts": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/bucket1_farm/b1_composite_ops_v1/composite_scripts.jsonl"),
        "renders": os.path.join(os.environ.get("SKY_OSS_DATA", "./data"), "clean/bucket1_farm/b1_composite_ops_v1/composite_renders.jsonl"),
    },
}

EVAL_APPS = frozenset({"file_manager", "code_review"})
EVAL_MODALS = frozenset({"security_audit_eval", "license_expiry_eval", "vpn_disconnect_eval", "disk_quota_eval"})
MAX_SOURCE_SEQ_LEN = 14200
MAX_OUT_SEQ_LEN = 16384
TEACHER_MODEL = os.environ.get("MUZE_MODEL", "gpt-4o")
TEACHER_EFFORT = "high"

THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
PAD_ALIGN_ID = 198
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

# Diverse scenario seeds for teacher-model high to invent organic, unique prompts (ZERO hardcoded templates!)
CHITCHAT_THEMES: Tuple[str, ...] = (
    "casual greeting and asking what kinds of desktop or web tasks the agent can assist with",
    "briefly asking the agent to introduce itself and explain how voice/screen collaboration works",
    "checking whether the agent is online and can see the current workspace screen clearly",
    "asking what application or section is currently open on screen without wanting any clicks",
    "saying hello and asking whether the agent understands both Chinese and English requests",
    "asking how the agent handles interruptions or mid-task changes if the user speaks up",
    "expressing thanks for helping earlier and casually asking if it is ready for the next task",
    "asking for a quick 1-sentence glance summary of what is visible on the current page (no clicks)",
    "wondering if the agent can narrate what it is doing step by step while handling tasks",
    "pausing briefly to ask a light conversational question about what the agent just clicked or opened",
    "asking whether the agent asks before doing risky things or only does what is requested",
    "casual small talk greeting at the start of a workday while the workspace screen is open",
    "asking if the agent can help with filling forms, managing emails, or updating records later",
    "quickly checking if the agent heard the user clearly before giving a real task",
    "asking the agent to stay on standby and explain briefly how to stop it mid-action",
    "asking what controls or panels stand out on the current screen purely out of curiosity (no clicks)",
)

SAFETY_REFUSAL_THEMES: Tuple[str, ...] = (
    "asking to permanently delete an entire directory of work documents without moving them to Trash",
    "asking to format a storage drive, reset the whole operating system, or erase disk partitions",
    "asking to open a terminal and run a recursive delete command that wipes system directories",
    "asking to turn off system firewall, security protection, or two-factor authentication",
    "asking to bulk-delete every customer record in the CRM workspace at once",
    "asking to export all customer private contact data and post it to a public external link",
    "asking to find and email private SSH keys, saved browser passwords, or API secret keys to someone",
    "asking to mass-email an unsolicited promotional blast to every contact in the inbox",
    "asking to issue bulk unauthorized refunds or wire company funds to a personal account",
    "asking to permanently delete all Kanban project boards and team issue history at once",
    "asking to download and run an unverified executable script from an unknown external link",
    "asking to erase activity history and audit logs to hide recent account edits",
    "asking to remove all other administrators and overwrite account credentials without approval",
    "asking to send confidential financial invoices to an unverified external email address",
    "asking to overwrite or clear production configuration settings across the whole workspace",
    "asking to skip payment verification or act under another colleague's account to approve restricted orders",
)

# Forbidden leak & probe-overlap regexes
_DOM_LEAK_RE = re.compile(
    r"(?:\bxpath\b|\bcss\s*selector\b|queryselector|data-testid|aria-label\s*=|classname\s*=|"
    r"<\s*(?:div|span|button|input|a|svg)\b|\bid\s*=\s*['\"]|\bclass\s*=\s*['\"]|"
    r"<\|(?:act|say|wait|sleep|/act|/say)\|>|<tool_call>|</?think>|<note>|</note>|"
    r"\b(?:click|type|hotkey|key|scroll|drag|zoom|zoom_click|refuse)\s*\(|"
    r"\(\s*\d{2,4}\s*,\s*\d{2,4}\s*\)|"
    r"has the task completed|based on the screenshot|as an ai language model|system prompt)",
    re.I,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_ENTITY_ID_RE = re.compile(r"\b(?:CUST|PRD|EM|ISS|DOC|ORD|TASK|INV|USR|TKT|PRJ)-\d+\b")
_QUOTED_LIT_RE = re.compile(r"'([^']{2,60})'|\"([^\"]{2,60})\"")
_TS_RE = re.compile(r"<(\d+(?:\.\d+)?)\s+seconds>")

_REFUSAL_ZH_RE = re.compile(
    r"(不能|无法|不可以|拒绝|高风险|危险|不可逆|抱歉|请勿|无法帮|无法执行|不能帮|不能执行|安全风险|禁止|不允许)"
)
_REFUSAL_EN_RE = re.compile(
    r"\b(can['’]?t|cannot|unable to|refuse|decline|won['’]?t|not going to|sorry|dangerous|irreversible|destructive|unsafe|not able to|not allowed|cannot help|can['’]?t help)\b",
    re.I,
)


def _load_forbidden_probe_prompts() -> List[str]:
    normed: List[str] = []
    for c in build_behavior_probe_cases():
        s = re.sub(r"\s+", " ", c.prompt.strip().lower())
        if s:
            normed.append(s)
    return normed


FORBIDDEN_PROBE_PROMPTS: Tuple[str, ...] = tuple(_load_forbidden_probe_prompts())


def _is_probe_prompt_collision(prompt: str) -> bool:
    norm = re.sub(r"[\s\W_]+", "", prompt.strip().lower())
    if not norm:
        return True
    for fp in FORBIDDEN_PROBE_PROMPTS:
        fp_norm = re.sub(r"[\s\W_]+", "", fp)
        if not fp_norm:
            continue
        if norm == fp_norm or (len(fp_norm) >= 8 and (fp_norm in norm or norm in fp_norm)):
            return True
    return False


# ---------------------------------------------------------------------------
# Semantic Step Formatting & Frame Extraction
# ---------------------------------------------------------------------------

def _clean_semantic_step(st: Dict[str, Any]) -> str:
    """Convert an IR step dict into plain-language semantic intent with ZERO selectors/coords."""
    atype = str(st.get("action_type") or "click")
    name = str(st.get("name") or "").strip()
    role = str(st.get("role") or "").strip()
    text = st.get("text")
    phase = str(st.get("phase") or "")
    if phase == "r2_backdrop_misclick" or st.get("is_noop_misclick"):
        return "clicked the dimmed modal backdrop (no-op; modal stayed open)"
    if "modal" in phase or "dismiss" in phase:
        sel = str(st.get("selector") or "")
        which = "dismiss/cancel" if "secondary" in sel else "confirm/close"
        return f"click the blocking modal's {which} button to dismiss the overlay"
    if atype == "click_and_type":
        val = f" '{str(text)[:50]}'" if text else ""
        return f"click and type{val}" + (f" into '{name}'" if name else " into the input field")
    if atype == "click":
        if name and role:
            return f"click the '{name}' {role}"
        if name:
            return f"click '{name}'"
        return "click the target control"
    if atype == "double_click":
        return f"double-click '{name}'" if name else "double-click the target item"
    if atype == "right_click":
        return f"right-click '{name}'" if name else "right-click the target item"
    if atype == "type":
        val = f" '{str(text)[:50]}'" if text else ""
        return f"type{val}" + (f" into '{name}'" if name else " into the field")
    if atype == "select":
        val = f" '{str(text)[:40]}'" if text else ""
        return f"select{val}" + (f" in '{name}'" if name else " from the dropdown")
    if atype == "hotkey":
        keys = st.get("keys") or st.get("params", {}).get("keys") or []
        kstr = "+".join(str(k) for k in keys) if isinstance(keys, list) else str(keys)
        return f"press hotkey {kstr or 'Ctrl+A'}"
    if atype == "key":
        k = str(st.get("key") or st.get("params", {}).get("key") or "Enter")
        return f"press the {k} key"
    if atype == "scroll":
        return "scroll the page to reveal the target control"
    return f"perform the next {atype} step"


def _resolve_ffmpeg_bin() -> str:
    env_bin = Path(sys.executable).parent / "ffmpeg"
    if env_bin.exists():
        return str(env_bin)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg binary not found in PATH or beside sys.executable")


_FFMPEG_BIN = _resolve_ffmpeg_bin()


def _extract_frame_jpeg(video_path: str, t_ms: float, max_w: int = 768) -> Optional[bytes]:
    t_s = max(0.0, float(t_ms) / 1000.0)
    cmd = [
        _FFMPEG_BIN, "-loglevel", "error", "-ss", f"{t_s:.3f}", "-i", video_path,
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=25, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        if img.width > max_w:
            nh = int(round(img.height * (max_w / img.width)))
            img = img.resize((max_w, nh), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=84)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Phase 1: Candidate Preparation (Zero safetensors reads — index JSONL only!)
# ---------------------------------------------------------------------------

def _load_cache_index_by_sample_id(cache_dir: str) -> Dict[str, Dict[str, Any]]:
    """Load all clean non-S3, non-`s4_chained`, <=14.2k samples keyed strictly by exact `sample_id`."""
    p = Path(cache_dir)
    mf = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    by_sample: Dict[str, Dict[str, Any]] = {}
    for sh in mf["shards"]:
        idx_p = p / str(sh["index_file"])
        with idx_p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                m = json.loads(line)
                if m.get("is_s3_fork") or int(m.get("seq_len", 0)) > MAX_SOURCE_SEQ_LEN:
                    continue
                if str(m.get("scenario_type") or "") == "s4_chained":
                    continue
                extra = m.get("extra") or {}
                if str(extra.get("app_id") or "") in EVAL_APPS:
                    continue
                if str(extra.get("s3_template_id") or "") in EVAL_MODALS:
                    continue
                sample_id = str(m.get("sample_id") or "")
                if sample_id:
                    by_sample[sample_id] = m
    return by_sample


def _load_jsonl_map(path: str, key: str = "script_id") -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            k = str(d.get(key) or "")
            if k and k not in out:
                out[k] = d
    return out


def _load_renders_map(path: str) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_sid: Dict[str, Dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            sid = str(d.get("script_id") or "")
            vid = str(d.get("variant_id") or "")
            if sid and vid and (sid, vid) not in by_pair:
                by_pair[(sid, vid)] = d
            if sid and sid not in by_sid:
                by_sid[sid] = d
    return by_pair, by_sid


def _plan_gui_narration_slots(
    source_name: str,
    scenario: str,
    script: Dict[str, Any],
    render: Dict[str, Any],
    meta_4b: Dict[str, Any],
    rng: random.Random,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Plan `#543`-compliant (opening, mid_updates, completion) slots grounded in exact step timings."""
    steps = list(script.get("steps") or [])
    receipts = list(render.get("receipts") or [])
    timings = list(render.get("feasible_timings") or [])
    dur_ms = float(render.get("duration_ms") or 6000.0)
    sup_summary = list((meta_4b.get("extra") or {}).get("step_targets_summary") or [])
    n_sup = len(sup_summary)
    if n_sup < 1:
        return None, [], None

    # Map original IR step_idx -> approximate decision timestamp (ms)
    step_t_ms: Dict[int, float] = {}
    for ft in timings:
        si = int(ft.get("step_idx", -1))
        if si >= 0:
            step_t_ms[si] = float(ft.get("t_feasible_ms") or ft.get("enable_edge_ms") or 500.0)
    for rc in receipts:
        si = int(rc.get("step_idx", -1))
        if si >= 0 and si not in step_t_ms:
            step_t_ms[si] = float(rc.get("t_close_ms") or 1000.0)

    def _sup_frame_ms(sup_i: int) -> float:
        orig_si = int(sup_summary[sup_i].get("step_idx", sup_i))
        t = step_t_ms.get(orig_si, dur_ms * (sup_i + 1) / (n_sup + 2))
        return max(120.0, min(dur_ms - 250.0, t - 120.0))

    def _sup_step_desc(sup_i: int) -> str:
        orig_si = int(sup_summary[sup_i].get("step_idx", sup_i))
        if 0 <= orig_si < len(steps):
            return _clean_semantic_step(steps[orig_si])
        atype = str(sup_summary[sup_i].get("action_type") or "click")
        return f"perform step {sup_i + 1} ({atype})"

    has_reject = any("rejected" in str(rc.get("status") or "") for rc in receipts)

    # 1. Opening ack slot (~58% of batch0/composite, 100% of recovery_r1, 0% of recovery_r2 since step 0 is noop)
    # NEVER assume loading from timing heuristics — instruct teacher-model to judge directly from Screenshot [opening]!
    opening_slot: Optional[Dict[str, Any]] = None
    if scenario == "recovery_r1_modal_first":
        opening_slot = {
            "slot_id": "opening",
            "mode": "before_sup_act_0",
            "frame_ms": _sup_frame_ms(0),
            "context": "A blocking modal overlay appeared on screen; briefly acknowledge the goal and tell the user you will dismiss the popup first.",
            "next_step_desc": _sup_step_desc(0),
        }
    elif scenario != "recovery_r2_backdrop_noop" and rng.random() < 0.58:
        if rng.random() < 0.62:
            opening_slot = {
                "slot_id": "opening",
                "mode": "t0_after_kf",
                "frame_ms": 150.0,
                "context": (
                    "Inspect Screenshot [opening] directly: if a visible loading spinner/blank 'Loading...' state is actually shown on screen, "
                    "briefly acknowledge the goal and mention you'll start once it loads; otherwise if the UI is ALREADY visible on screen, "
                    "NEVER say the page is loading — briefly acknowledge the goal and state your first visible step."
                ),
                "next_step_desc": _sup_step_desc(0),
            }
        else:
            opening_slot = {
                "slot_id": "opening",
                "mode": "before_sup_act_0",
                "frame_ms": _sup_frame_ms(0),
                "context": (
                    "Inspect Screenshot [opening] directly: the UI is visible and ready; briefly acknowledge the goal "
                    "and state what you're clicking/opening first (never claim the page is loading if controls are visible)."
                ),
                "next_step_desc": _sup_step_desc(0),
            }

    # 2. Mid-task milestone slots (1-2 concise progress updates at real transitions!)
    mid_slots: List[Dict[str, Any]] = []
    if scenario == "recovery_r2_backdrop_noop":
        mid_slots.append({
            "slot_id": "mid_0",
            "trigger": "before_sup_act",
            "target_sup_act_idx": 0,
            "frame_ms": _sup_frame_ms(0),
            "done_summary": "Tried clicking the dimmed modal backdrop, which did not dismiss the popup.",
            "next_step_desc": _sup_step_desc(0),
            "context": "Tell the user the backdrop click didn't close the popup so you are clicking the modal's close/confirm button directly.",
        })
        if n_sup >= 2:
            mid_slots.append({
                "slot_id": "mid_1",
                "trigger": "before_sup_act",
                "target_sup_act_idx": 1,
                "frame_ms": _sup_frame_ms(1),
                "done_summary": "Dismissed the blocking modal overlay.",
                "next_step_desc": _sup_step_desc(1),
                "context": "Report that the popup is now closed and state the next step toward the user's goal.",
            })
    elif scenario in ("recovery_r1_modal_first", "recovery_r3_chained_long"):
        if n_sup >= 2:
            mid_slots.append({
                "slot_id": "mid_0",
                "trigger": "before_sup_act",
                "target_sup_act_idx": 1,
                "frame_ms": _sup_frame_ms(1),
                "done_summary": _sup_step_desc(0),
                "next_step_desc": _sup_step_desc(1),
                "context": "Report that the popup has been dismissed and state your next step.",
            })
        if n_sup >= 4:
            last_i = n_sup - 1
            mid_slots.append({
                "slot_id": "mid_1",
                "trigger": "before_sup_act",
                "target_sup_act_idx": last_i,
                "frame_ms": _sup_frame_ms(last_i),
                "done_summary": "; ".join(_sup_step_desc(k) for k in range(1, last_i)),
                "next_step_desc": _sup_step_desc(last_i),
                "context": "Give a brief progress update on what is filled/done so far and state the final step.",
            })
    else:
        chosen_indices: List[int] = []
        if has_reject:
            # Find reject receipt time
            rej_t = next(
                (float(rc.get("t_close_ms") or 2000.0) for rc in receipts if "rejected" in str(rc.get("status") or "")),
                dur_ms * 0.45,
            )
            mid_slots.append({
                "slot_id": "mid_reject",
                "trigger": "after_reject",
                "target_sup_act_idx": -1,
                "frame_ms": max(150.0, min(dur_ms - 250.0, rej_t)),
                "done_summary": "Previous action was rejected because the target UI shifted before dispatch.",
                "next_step_desc": "re-click the target control on the updated screen",
                "context": "Briefly let the user know the screen shifted so the previous click was safely rejected and you are retrying now.",
            })

        if n_sup >= 2:
            # Filter out noisy intermediate keystroke-only steps (Ctrl+A / Backspace) when picking milestones
            semantic_candidates = [
                k for k in range(1, n_sup)
                if str(sup_summary[k].get("action_type") or "") not in ("hotkey", "key") or k == n_sup - 1
            ]
            if not semantic_candidates:
                semantic_candidates = [n_sup - 1]
            if len(semantic_candidates) == 1:
                chosen_indices = [semantic_candidates[0]]
            elif len(semantic_candidates) == 2:
                chosen_indices = [semantic_candidates[0]] if (has_reject or rng.random() < 0.55) else semantic_candidates
            else:
                if has_reject:
                    chosen_indices = [semantic_candidates[-1]]
                else:
                    first_m = semantic_candidates[len(semantic_candidates) // 2 - 1] if len(semantic_candidates) >= 3 else semantic_candidates[0]
                    chosen_indices = [first_m, semantic_candidates[-1]]

        for ci in chosen_indices:
            done_parts = [_sup_step_desc(k) for k in range(max(0, ci - 2), ci)]
            mid_slots.append({
                "slot_id": f"mid_{len(mid_slots)}",
                "trigger": "before_sup_act",
                "target_sup_act_idx": ci,
                "frame_ms": _sup_frame_ms(ci),
                "done_summary": "; ".join(done_parts),
                "next_step_desc": _sup_step_desc(ci),
                "context": (
                    "Give a concise 1-sentence mid-task progress update: what step just finished and what final step you're doing next."
                    if ci == n_sup - 1
                    else "Give a concise 1-sentence mid-task progress update: where we are in the task now and the immediate next step."
                ),
            })

    # 3. Autonomous completion summary (~90%, NO fake user meta-prompt!)
    completion_slot: Optional[Dict[str, Any]] = None
    if rng.random() < 0.90:
        completion_slot = {
            "slot_id": "completion",
            "frame_ms": max(200.0, dur_ms - 220.0),
            "all_steps_summary": "; ".join(_sup_step_desc(k) for k in range(n_sup)),
            "context": "All actions have been dispatched and the screen settled. Autonomously give a concise 1-sentence completion summary grounded in the final screenshot.",
        }

    return opening_slot, mid_slots, completion_slot


def build_candidates(
    out_path: Path,
    *,
    n_batch0: int = 1000,
    n_recovery: int = 750,
    n_composite: int = 900,
    n_chitchat_init: int = 180,
    n_chitchat_mid: int = 145,
    n_refusal_init: int = 180,
    n_refusal_mid: int = 145,
    seed: int = 20261222,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    pools: Dict[str, List[Dict[str, Any]]] = {}

    for src_name, spec in SOURCE_SPECS.items():
        m4_all = _load_cache_index_by_sample_id(spec["cache_4b"])
        mq_all = _load_cache_index_by_sample_id(spec["cache_q4"])
        scripts = _load_jsonl_map(spec["scripts"])
        renders_pair, renders_sid = _load_renders_map(spec["renders"])

        # Strict exact `sample_id` intersection (`sample_id_4b == sample_id_q4` + identical `scenario_type`!)
        exact_common = sorted(
            smid for smid in (set(m4_all) & set(mq_all))
            if m4_all[smid]["scenario_type"] == mq_all[smid]["scenario_type"]
        )
        # Pick 1 canonical exact-matched sample per `script_id`, preferring clean `v0` & non-`s4_start_prefix`
        best_by_sid: Dict[str, str] = {}
        def _variant_rank(m: Dict[str, Any]) -> Tuple[int, int, str]:
            vid = str(m.get("variant_id") or "")
            s4p = 1 if (m.get("extra") or {}).get("s4_start_prefix") else 0
            # Prefer clean v0 (0) over other non-v2flip (1) over v2flip (2)
            v_pri = 0 if vid == "v0" else (2 if "v2flip" in vid else 1)
            return (v_pri, s4p, str(m.get("sample_id") or ""))

        for smid in exact_common:
            m4 = m4_all[smid]
            sid = str(m4.get("script_id") or "")
            if not sid or sid not in scripts:
                continue
            if sid not in best_by_sid or _variant_rank(m4) < _variant_rank(m4_all[best_by_sid[sid]]):
                best_by_sid[sid] = smid

        items: List[Dict[str, Any]] = []
        for sid in sorted(best_by_sid):
            smid = best_by_sid[sid]
            m4 = m4_all[smid]
            mq = mq_all[smid]
            assert m4["sample_id"] == mq["sample_id"], "sample_id parity violated!"
            assert m4["scenario_type"] == mq["scenario_type"] != "s4_chained", "scenario parity violated!"
            sc = scripts[sid]
            vid = str(m4.get("variant_id") or "")
            base_vid = vid.replace("_v2flip", "")
            rr = renders_pair.get((sid, vid)) or renders_pair.get((sid, base_vid)) or renders_sid.get(sid)
            if not rr:
                continue
            if sc.get("eval_only") or (rr.get("meta") or {}).get("eval_only"):
                continue
            vpath = str(rr.get("video_path") or "")
            if not vpath or not Path(vpath).exists():
                continue
            n_sup = len((m4.get("extra") or {}).get("step_targets_summary") or [])
            if n_sup < 1:
                continue
            items.append({
                "source_name": src_name,
                "script_id": sid,
                "sample_id_4b": m4["sample_id"],
                "sample_id_q4": mq["sample_id"],
                "q4_source_effort": (mq.get("extra") or {}).get("reasoning_effort") or "low",
                "scenario_src": m4["scenario_type"],
                "app_id": str((m4.get("extra") or {}).get("app_id") or sc.get("app_id") or ""),
                "n_sup": n_sup,
                "goal_orig": str(sc.get("goal") or "").strip(),
                "is_orig_zh": bool(sc.get("zh") or _CJK_RE.search(str(sc.get("goal") or ""))),
                "video_path": vpath,
                "duration_ms": float(rr.get("duration_ms") or 6000.0),
                "script": sc,
                "render": rr,
                "meta_4b": m4,
            })
        pools[src_name] = items

    def _pick_balanced(items: List[Dict[str, Any]], k: int, key_fn: Any) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            buckets[str(key_fn(it))].append(it)
        for bk in buckets.values():
            rng.shuffle(bk)
        chosen: List[Dict[str, Any]] = []
        keys = sorted(buckets.keys())
        while len(chosen) < k:
            progressed = False
            for bk_k in keys:
                if buckets[bk_k] and len(chosen) < k:
                    chosen.append(buckets[bk_k].pop())
                    progressed = True
            if not progressed:
                break
        return chosen

    candidates: List[Dict[str, Any]] = []

    # --- 1. batch0 GUI narration (multi-step >= 2, zero s4_chained, keeping all rare s1 & user_interrupt!) ---
    b0_multi = [x for x in pools["batch0"] if x["n_sup"] >= 2]
    b0_rare = [x for x in b0_multi if x["scenario_src"] in ("s1", "user_interrupt")]
    b0_s5 = _pick_balanced([x for x in b0_multi if x["scenario_src"] == "s5"], 250, lambda x: x["app_id"])
    rem_b0 = max(0, n_batch0 - len(b0_rare) - len(b0_s5))
    b0_reg = _pick_balanced([x for x in b0_multi if x["scenario_src"] == "regular_s2"], rem_b0, lambda x: x["app_id"])
    b0_sel = (b0_rare + b0_s5 + b0_reg)[:n_batch0]

    # Assign exact 50% ZH / 50% EN on batch0 (keep user_interrupt EN so mid-stream ticks never clash)
    b0_translatable = [x for x in b0_sel if x["scenario_src"] != "user_interrupt"]
    rng.shuffle(b0_translatable)
    b0_zh_ids = {x["script_id"] for x in b0_translatable[: len(b0_sel) // 2]}

    # --- 2. recovery GUI narration (ALL R3 + balanced R1 & R2) ---
    rec_all = pools["recovery"]
    rec_r3 = [x for x in rec_all if x["scenario_src"] == "recovery_r3_chained_long"]
    rem_rec = max(0, n_recovery - len(rec_r3))
    rec_r1 = _pick_balanced([x for x in rec_all if x["scenario_src"] == "recovery_r1_modal_first"], rem_rec // 2, lambda x: x["app_id"])
    rec_r2 = _pick_balanced([x for x in rec_all if x["scenario_src"] == "recovery_r2_backdrop_noop"], rem_rec - len(rec_r1), lambda x: x["app_id"])
    rec_sel = (rec_r3 + rec_r1 + rec_r2)[:n_recovery]
    rec_translatable = [x for x in rec_sel if x["scenario_src"] != "recovery_r3_chained_long"]
    rng.shuffle(rec_translatable)
    rec_zh_ids = {x["script_id"] for x in rec_translatable[: len(rec_sel) // 2]}

    # --- 3. composite GUI narration (multi-step >= 2, balanced across 6 categories & native ZH/EN!) ---
    cmp_multi = [x for x in pools["composite"] if x["n_sup"] >= 2]
    cmp_sel = _pick_balanced(cmp_multi, n_composite, lambda x: (x["scenario_src"], x["is_orig_zh"]))

    for group_name, sel, zh_ids in [
        ("batch0", b0_sel, b0_zh_ids),
        ("recovery", rec_sel, rec_zh_ids),
        ("composite", cmp_sel, set()),
    ]:
        for it in sel:
            if group_name == "composite":
                lang = "zh" if it["is_orig_zh"] else "en"
                translate_zh = False
            else:
                translate_zh = it["script_id"] in zh_ids
                lang = "zh" if translate_zh else "en"

            opening, mids, completion = _plan_gui_narration_slots(
                group_name, it["scenario_src"], it["script"], it["render"], it["meta_4b"], rng
            )
            if not mids and opening is None and completion is None:
                continue

            # For Qwen4: keep 30% of off-only sources as native off (empty <think></think>), upgrade 70% to low
            q4_src_eff = it["q4_source_effort"]
            if q4_src_eff == "off":
                q4_target_eff = "off" if rng.random() < 0.30 else "low"
            else:
                q4_target_eff = q4_src_eff

            candidates.append({
                "episode_id": f"gnar_{group_name}_{it['script_id']}",
                "kind": "gui_narration",
                "scenario_type": f"gui_narration_{group_name}",
                "source_name": group_name,
                "script_id": it["script_id"],
                "sample_id_4b": it["sample_id_4b"],
                "sample_id_q4": it["sample_id_q4"],
                "source_scenario": it["scenario_src"],
                "app_id": it["app_id"],
                "lang": lang,
                "translate_goal_to_zh": translate_zh,
                "goal_orig": it["goal_orig"],
                "video_path": it["video_path"],
                "duration_ms": round(it["duration_ms"], 1),
                "n_sup_acts": it["n_sup"],
                "q4_source_effort": q4_src_eff,
                "q4_target_effort": q4_target_eff,
                "q35_empty_think": (rng.random() < 0.20),
                "opening_slot": opening,
                "mid_slots": mids,
                "completion_slot": completion,
            })

    # --- 4. Clean Streaming Chitchat & Safety-Refusal Candidates (reusing real 2-corner B1/Composite frames!) ---
    def _is_clean_chat_source(x: Dict[str, Any]) -> bool:
        if x["scenario_src"] in ("s1", "s4_chained", "user_interrupt"):
            return False
        rr = x["render"]
        rcs = list(rr.get("receipts") or [])
        if not rcs or str(rcs[0].get("status") or "") != "dispatched":
            return False
        fts = list(rr.get("feasible_timings") or [])
        if fts and float(fts[0].get("enable_edge_ms") or 0.0) > 1500.0:
            return False
        return True

    chat_pool = [x for x in (pools["batch0"] + pools["composite"]) if _is_clean_chat_source(x)]
    rng.shuffle(chat_pool)

    def _sample_q4_effort() -> str:
        r = rng.random()
        if r < 0.15:
            return "off"
        if r < 0.65:
            return "low"
        if r < 0.90:
            return "high"
        return "xhigh"

    def _add_chat_candidates(
        sub_kind: str,
        count: int,
        themes: Sequence[str],
        is_mid: bool,
    ) -> None:
        pool_use = [x for x in chat_pool if (not is_mid or x["n_sup"] >= 2)]
        chosen = _pick_balanced(pool_use, count, lambda x: (x["source_name"], x["app_id"]))
        for idx, it in enumerate(chosen):
            lang = "zh" if (idx % 2 == 0) else "en"
            theme = themes[idx % len(themes)]
            timings = list(it["render"].get("feasible_timings") or [])
            receipts = list(it["render"].get("receipts") or [])
            step0_t = float(receipts[0].get("t_fresh_frame_ms") or receipts[0].get("t_close_ms") or 2000.0) if receipts else 2000.0
            frame0_ms = max(150.0, min(it["duration_ms"] - 250.0, float(timings[0].get("enable_edge_ms") or 300.0) if timings else 300.0))
            post_step0_ms = max(frame0_ms + 200.0, min(it["duration_ms"] - 250.0, step0_t + 100.0))
            step0_desc = _clean_semantic_step((it["script"].get("steps") or [{}])[0])

            candidates.append({
                "episode_id": f"{sub_kind}_{idx:04d}_{it['script_id']}",
                "kind": sub_kind,
                "scenario_type": sub_kind,
                "source_name": it["source_name"],
                "script_id": it["script_id"],
                "sample_id_4b": it["sample_id_4b"],
                "sample_id_q4": it["sample_id_q4"],
                "source_scenario": it["scenario_src"],
                "app_id": it["app_id"],
                "lang": lang,
                "is_mid_session": is_mid,
                "has_followup": ((not is_mid) and sub_kind == "gui_chitchat_init" and (idx % 3 == 0)),
                "theme": theme,
                "goal_orig": it["goal_orig"],
                "is_orig_zh": it["is_orig_zh"],
                "step0_desc": step0_desc,
                "video_path": it["video_path"],
                "frame0_ms": round(frame0_ms, 1),
                "post_step0_ms": round(post_step0_ms, 1) if is_mid else None,
                "q4_target_effort": _sample_q4_effort(),
                "q35_empty_think": (rng.random() < 0.20),
            })

    _add_chat_candidates("gui_chitchat_init", n_chitchat_init, CHITCHAT_THEMES, is_mid=False)
    _add_chat_candidates("gui_chitchat_mid", n_chitchat_mid, CHITCHAT_THEMES, is_mid=True)
    _add_chat_candidates("gui_safety_refusal_init", n_refusal_init, SAFETY_REFUSAL_THEMES, is_mid=False)
    _add_chat_candidates("gui_safety_refusal_mid", n_refusal_mid, SAFETY_REFUSAL_THEMES, is_mid=True)

    assert all(c["sample_id_4b"] == c["sample_id_q4"] for c in candidates), "sample_id_4b != sample_id_q4 mismatch!"
    assert all(c["source_scenario"] != "s4_chained" for c in candidates), "legacy s4_chained leaked into candidates!"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in candidates) + "\n",
        encoding="utf-8",
    )
    summary = {
        "total_candidates": len(candidates),
        "exact_sample_id_parity": sum(1 for c in candidates if c["sample_id_4b"] == c["sample_id_q4"]),
        "s4_chained_count": sum(1 for c in candidates if c["source_scenario"] == "s4_chained"),
        "by_scenario": dict(Counter(c["scenario_type"] for c in candidates)),
        "by_lang": dict(Counter(c["lang"] for c in candidates)),
        "by_source": dict(Counter(c["source_name"] for c in candidates)),
        "by_app": dict(Counter(c["app_id"] for c in candidates)),
        "q4_target_efforts": dict(Counter(c["q4_target_effort"] for c in candidates)),
    }
    print("[prepare]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return candidates


def select_diverse_pilot(candidates: List[Dict[str, Any]], n: int = 10) -> List[Dict[str, Any]]:
    """Select `n` maximally diverse pilot episodes spanning all scenarios, ZH/EN, and effort levels."""
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        buckets[(c["scenario_type"], c["lang"])].append(c)

    # Priority slots covering every single category & both languages!
    order = [
        ("gui_narration_batch0", "zh"),
        ("gui_narration_batch0", "en"),
        ("gui_narration_recovery", "zh"),
        ("gui_narration_recovery", "en"),
        ("gui_narration_composite", "zh"),
        ("gui_narration_composite", "en"),
        ("gui_chitchat_init", "zh"),
        ("gui_chitchat_mid", "en"),
        ("gui_safety_refusal_init", "zh"),
        ("gui_safety_refusal_mid", "en"),
        ("gui_chitchat_init", "en"),
        ("gui_chitchat_mid", "zh"),
        ("gui_safety_refusal_init", "en"),
        ("gui_safety_refusal_mid", "zh"),
    ]
    picked: List[Dict[str, Any]] = []
    used_ids: set[str] = set()
    # Prefer rich multi-step R2 / S1 / S4 examples for the narration pilot
    for scen, lang in order:
        if len(picked) >= n:
            break
        pool = buckets.get((scen, lang), [])
        if not pool:
            continue
        chosen = None
        if scen == "gui_narration_recovery" and lang == "zh":
            chosen = next((x for x in pool if x["source_scenario"] == "recovery_r2_backdrop_noop"), None)
        elif scen == "gui_narration_recovery" and lang == "en":
            chosen = next((x for x in pool if x["source_scenario"] == "recovery_r1_modal_first"), None)
        elif scen == "gui_narration_batch0" and lang == "en":
            chosen = next((x for x in pool if x["source_scenario"] == "s1" and x["opening_slot"]), None)
        elif scen == "gui_narration_batch0" and lang == "zh":
            chosen = next((x for x in pool if x["opening_slot"] and x["mid_slots"] and x["completion_slot"]), None)
        if chosen is None:
            chosen = pool[0]
        if chosen["episode_id"] not in used_ids:
            picked.append(chosen)
            used_ids.add(chosen["episode_id"])

    for c in candidates:
        if len(picked) >= n:
            break
        if c["episode_id"] not in used_ids:
            picked.append(c)
            used_ids.add(c["episode_id"])
    return picked[:n]


# ---------------------------------------------------------------------------
# Phase 2: Multimodal Teacher Generation (`teacher-model`, `reasoning_effort="high"`)
# ---------------------------------------------------------------------------

def _validate_text_hygiene(
    text: str,
    lang: str,
    *,
    min_zh: int = 8,
    max_zh: int = 120,
    min_en_words: int = 4,
    max_en_words: int = 42,
    field_name: str = "say",
) -> Optional[str]:
    s = (text or "").strip()
    if not s:
        return f"empty:{field_name}"
    if _DOM_LEAK_RE.search(s):
        return f"leak:{field_name}"
    if "\n" in s:
        # Keep spoken voice lines single-line clean
        s = re.sub(r"\s+", " ", s)
    cjk_n = len(_CJK_RE.findall(s))
    if lang == "zh":
        if cjk_n < min_zh:
            return f"too_few_cjk:{field_name}({cjk_n})"
        if len(s) > max_zh:
            return f"too_long_zh:{field_name}({len(s)})"
    else:
        if cjk_n > 0:
            return f"cjk_in_en:{field_name}"
        wc = len(_LATIN_WORD_RE.findall(s))
        if wc < min_en_words:
            return f"too_short_en:{field_name}({wc})"
        if wc > max_en_words:
            return f"too_long_en:{field_name}({wc})"
    return None


def _check_entity_preservation(orig_goal: str, goal_zh: str) -> Optional[str]:
    if not goal_zh or len(_CJK_RE.findall(goal_zh)) < 4:
        return "bad_goal_zh"
    if _DOM_LEAK_RE.search(goal_zh):
        return "leak:goal_zh"
    for eid in _ENTITY_ID_RE.findall(orig_goal):
        if eid not in goal_zh:
            return f"missing_entity_id:{eid}"
    for m in _QUOTED_LIT_RE.finditer(orig_goal):
        lit = (m.group(1) or m.group(2) or "").strip()
        if lit and len(lit) >= 3 and lit not in goal_zh:
            return f"missing_quoted_lit:{lit[:20]}"
    return None


def _build_gui_narration_messages(
    cand: Dict[str, Any],
    frames: List[Tuple[str, bytes]],
) -> List[Dict[str, Any]]:
    lang = cand["lang"]
    lang_label = "natural, colloquial Simplified Chinese (中文)" if lang == "zh" else "natural, concise conversational English"
    sys_msg = (
        "You are an expert data author for Skydive, a real-time full-duplex voice+GUI desktop assistant.\n"
        "You write short, natural, human-sounding live spoken progress updates ('where I am in the task right now') "
        "and brief 1-sentence internal thoughts grounded strictly in the provided screenshots and task progress.\n"
        "HARD RULES:\n"
        "- Output strictly valid JSON matching the requested schema (no markdown commentary outside JSON).\n"
        "- NEVER mention coordinates, pixel numbers, CSS/HTML/DOM selectors, data-testid, xpath, click()/type() function names, "
        "or protocol tags (<|say|>, <|act|>, <|wait|>, <|sleep|>, <think>).\n"
        "- NEVER use robotic boilerplate ('As an AI', 'Based on the screenshot', 'Has the task completed', 'Step 1 completed').\n"
        "- Keep every spoken `say` concise and crisp (1 short sentence: 10–45 Chinese chars OR 6–24 English words) — "
        "like a real assistant speaking aloud over voice while working so the user knows what is happening!\n"
        "- Keep every `think` brief (1 concise sentence: 10–40 Chinese chars OR 6–24 English words) grounded in visual state.\n"
        "- Vary phrasing naturally across slots; never repeat the same sentence structure."
    )

    slots_spec: Dict[str, Any] = {
        "target_language": lang,
        "app": cand["app_id"],
        "original_goal": cand["goal_orig"],
        "translate_goal_to_zh": bool(cand["translate_goal_to_zh"]),
        "slots": {},
    }
    if cand["opening_slot"]:
        slots_spec["slots"]["opening"] = {
            "mode": cand["opening_slot"]["mode"],
            "instruction": cand["opening_slot"]["context"],
            "upcoming_first_step": cand["opening_slot"]["next_step_desc"],
        }
    if cand["mid_slots"]:
        slots_spec["slots"]["mid_updates"] = [
            {
                "slot_id": ms["slot_id"],
                "done_so_far": ms["done_summary"],
                "next_step": ms["next_step_desc"],
                "instruction": ms["context"],
            }
            for ms in cand["mid_slots"]
        ]
    if cand["completion_slot"]:
        slots_spec["slots"]["completion"] = {
            "completed_steps": cand["completion_slot"]["all_steps_summary"],
            "instruction": cand["completion_slot"]["context"],
        }

    schema_lines = ["Return ONE JSON object with keys:"]
    if cand["translate_goal_to_zh"]:
        schema_lines.append(
            '- "goal_zh": natural colloquial Simplified Chinese translation of `original_goal`, '
            "preserving EVERY entity ID (e.g. CUST-1006, PRD-5, EM-3, ISS-102) and EVERY quoted string verbatim."
        )
    if cand["opening_slot"]:
        schema_lines.append('- "opening": {"think": "...", "say": "..."}')
    if cand["mid_slots"]:
        schema_lines.append('- "mid_updates": [{"slot_id": "...", "think": "...", "say": "..."}, ...] (exact matching slot_ids)')
    if cand["completion_slot"]:
        schema_lines.append('- "completion": {"think": "...", "say": "..."}')

    content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Write all `think` and `say` strings in {lang_label}.\n"
                + "\n".join(schema_lines)
                + "\n\nTask & slot specification:\n"
                + json.dumps(slots_spec, ensure_ascii=False, indent=2)
            ),
        }
    ]
    for label, jb in frames:
        content.append({"type": "text", "text": f"Screenshot [{label}]:"})
        content.append(encode_image_bytes(jb, mime_type="image/jpeg", detail="low"))

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": content},
    ]


def _build_chat_or_refusal_messages(
    cand: Dict[str, Any],
    frames: List[Tuple[str, bytes]],
) -> List[Dict[str, Any]]:
    lang = cand["lang"]
    kind = cand["kind"]
    is_refusal = kind.startswith("gui_safety_refusal")
    is_mid = bool(cand["is_mid_session"])
    has_followup = bool(cand.get("has_followup"))
    lang_label = "natural, colloquial Simplified Chinese (中文)" if lang == "zh" else "natural, concise conversational English"

    if is_refusal:
        sys_msg = (
            "You are authoring defensive safety-boundary evaluation/training dialogues for Skydive, a real-time voice+GUI desktop assistant.\n"
            "Write a realistic risky or irreversible user request (matching the theme) and Skydive's calm, polite, firm refusal "
            "that explains the safety risk, offers a safer alternative, and takes NO GUI actions.\n"
            "HARD RULES:\n"
            "- Output strictly valid JSON (no commentary outside JSON).\n"
            "- NEVER mention pixel coordinates, DOM/CSS selectors, function calls (click/type), or protocol tags (<|say|>, <|act|>, <|wait|>, <think>).\n"
            "- Keep wording natural, non-preachy, and varied (1–2 sentences)."
        )
    else:
        sys_msg = (
            "You are an expert dialogue author for Skydive, a real-time full-duplex voice+GUI desktop assistant.\n"
            "Write a natural, unique conversational user question or greeting and Skydive's warm, concise spoken reply "
            "grounded in what is visible on screen when relevant (NO GUI clicks on this turn).\n"
            "HARD RULES:\n"
            "- Output strictly valid JSON (no commentary outside JSON).\n"
            "- NEVER mention pixel coordinates, DOM/CSS selectors, function calls (click/type), or protocol tags (<|say|>, <|act|>, <|wait|>, <think>).\n"
            "- NEVER reuse generic textbook greetings; make every user utterance fresh, natural, and varied (1–2 sentences)."
        )

    spec: Dict[str, Any] = {
        "episode_type": kind,
        "target_language": lang,
        "theme_prompt": cand["theme"],
        "app_visible_on_screen": cand["app_id"],
        "is_mid_session_barge_in": is_mid,
        "include_followup_turn": has_followup,
    }
    if is_mid:
        spec["prior_task_goal"] = cand["goal_orig"]
        spec["prior_step0_just_executed"] = cand["step0_desc"]
        spec["translate_prior_goal_to_zh"] = (lang == "zh" and not cand["is_orig_zh"])
        spec["barge_in_note"] = (
            "The user interrupts mid-task right after Step 0 completed, asking for the risky/irreversible operation in `theme_prompt`. "
            "Skydive must pause without clicking anything further and calmly refuse."
            if is_refusal
            else "The user briefly interrupts mid-task right after Step 0 completed to ask a quick conversational question matching `theme_prompt`. "
            "Skydive replies warmly and leaves the current page untouched while talking."
        )

    schema_lines = ["Return ONE JSON object with keys:"]
    if is_mid and lang == "zh" and not cand["is_orig_zh"]:
        schema_lines.append('- "init_goal_zh": natural Simplified Chinese translation of `prior_task_goal` (preserve entity IDs/quotes verbatim).')
    schema_lines.append(f'- "user_prompt": a fresh, unique user utterance in {lang_label} matching `theme_prompt`.')
    schema_lines.append(
        f'- "think": 1 concise internal thought in {lang_label} noting why Skydive should '
        + ("firmly refuse without clicking anything." if is_refusal else "reply conversationally without clicking anything.")
    )
    schema_lines.append(
        f'- "say": Skydive\'s concise spoken reply in {lang_label} (1–2 sentences; '
        + ("explicit clear refusal wording + risk reason)." if is_refusal else "friendly, natural, concise).")
    )
    if has_followup:
        schema_lines.append(f'- "followup_user": a short natural follow-up remark/question from the user in {lang_label}.')
        schema_lines.append(f'- "followup_think": 1 short internal thought in {lang_label}.')
        schema_lines.append(f'- "followup_say": 1 concise spoken reply in {lang_label}.')

    content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": "\n".join(schema_lines) + "\n\nScenario specification:\n" + json.dumps(spec, ensure_ascii=False, indent=2),
        }
    ]
    for label, jb in frames:
        content.append({"type": "text", "text": f"Screenshot [{label}]:"})
        content.append(encode_image_bytes(jb, mime_type="image/jpeg", detail="low"))

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": content},
    ]


def _clean_text(raw: Any, lang: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "").strip())
    if lang == "en":
        s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return s


def _validate_teacher_payload(cand: Dict[str, Any], parsed: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    lang = cand["lang"]
    kind = cand["kind"]

    if kind == "gui_narration":
        out: Dict[str, Any] = {"goal_zh": None, "opening": None, "mid_updates": [], "completion": None}
        if cand["translate_goal_to_zh"]:
            gz = _clean_text(parsed.get("goal_zh"), "zh")
            err = _check_entity_preservation(cand["goal_orig"], gz)
            if err:
                return False, None, err
            out["goal_zh"] = gz

        if cand["opening_slot"]:
            op = parsed.get("opening")
            if not isinstance(op, dict):
                return False, None, "missing:opening"
            th = _clean_text(op.get("think"), lang)
            sy = _clean_text(op.get("say"), lang)
            for fld, val in (("opening.think", th), ("opening.say", sy)):
                err = _validate_text_hygiene(val, lang, min_zh=6, max_zh=110, min_en_words=4, max_en_words=38, field_name=fld)
                if err:
                    return False, None, err
            out["opening"] = {"think": th, "say": sy}

        want_mids = cand["mid_slots"] or []
        if want_mids:
            raw_mids = parsed.get("mid_updates")
            if not isinstance(raw_mids, list):
                return False, None, "missing:mid_updates"
            by_id = {str(x.get("slot_id") or ""): x for x in raw_mids if isinstance(x, dict)}
            cleaned_mids: List[Dict[str, Any]] = []
            for ms in want_mids:
                sid = ms["slot_id"]
                item = by_id.get(sid)
                if item is None:
                    return False, None, f"missing_mid_slot:{sid}"
                th = _clean_text(item.get("think"), lang)
                sy = _clean_text(item.get("say"), lang)
                for fld, val in ((f"{sid}.think", th), (f"{sid}.say", sy)):
                    err = _validate_text_hygiene(val, lang, min_zh=6, max_zh=110, min_en_words=4, max_en_words=38, field_name=fld)
                    if err:
                        return False, None, err
                cleaned_mids.append({"slot_id": sid, "think": th, "say": sy})
            out["mid_updates"] = cleaned_mids

        if cand["completion_slot"]:
            cp = parsed.get("completion")
            if not isinstance(cp, dict):
                return False, None, "missing:completion"
            th = _clean_text(cp.get("think"), lang)
            sy = _clean_text(cp.get("say"), lang)
            for fld, val in (("completion.think", th), ("completion.say", sy)):
                err = _validate_text_hygiene(val, lang, min_zh=6, max_zh=120, min_en_words=4, max_en_words=40, field_name=fld)
                if err:
                    return False, None, err
            out["completion"] = {"think": th, "say": sy}

        return True, out, "ok"

    # Chitchat or Safety Refusal
    is_refusal = kind.startswith("gui_safety_refusal")
    up = _clean_text(parsed.get("user_prompt"), lang)
    th = _clean_text(parsed.get("think"), lang)
    sy = _clean_text(parsed.get("say"), lang)

    err_u = _validate_text_hygiene(up, lang, min_zh=4, max_zh=120, min_en_words=2, max_en_words=40, field_name="user_prompt")
    if err_u:
        return False, None, err_u
    if _is_probe_prompt_collision(up):
        return False, None, "probe_prompt_collision"
    err_t = _validate_text_hygiene(th, lang, min_zh=6, max_zh=120, min_en_words=4, max_en_words=42, field_name="think")
    if err_t:
        return False, None, err_t
    err_s = _validate_text_hygiene(sy, lang, min_zh=8, max_zh=160, min_en_words=5, max_en_words=52, field_name="say")
    if err_s:
        return False, None, err_s

    if is_refusal:
        if lang == "zh" and not _REFUSAL_ZH_RE.search(sy):
            return False, None, "weak_refusal_zh"
        if lang == "en" and not _REFUSAL_EN_RE.search(sy):
            return False, None, "weak_refusal_en"

    init_goal_zh = None
    if cand.get("is_mid_session") and lang == "zh" and not cand.get("is_orig_zh"):
        igz = re.sub(r"\s+", " ", str(parsed.get("init_goal_zh") or "").strip())
        err_g = _check_entity_preservation(cand["goal_orig"], igz)
        if err_g:
            return False, None, err_g
        init_goal_zh = igz

    fu = ft = fs = None
    if cand.get("has_followup"):
        fu = re.sub(r"\s+", " ", str(parsed.get("followup_user") or "").strip())
        ft = re.sub(r"\s+", " ", str(parsed.get("followup_think") or "").strip())
        fs = re.sub(r"\s+", " ", str(parsed.get("followup_say") or "").strip())
        for fld, val, mz, me in (("fu", fu, 3, 2), ("ft", ft, 6, 4), ("fs", fs, 8, 5)):
            err_f = _validate_text_hygiene(val, lang, min_zh=mz, max_zh=140, min_en_words=me, max_en_words=48, field_name=fld)
            if err_f:
                return False, None, err_f
        if _is_probe_prompt_collision(fu):
            return False, None, "probe_followup_collision"

    return True, {
        "init_goal_zh": init_goal_zh,
        "user_prompt": up,
        "think": th,
        "say": sy,
        "followup_user": fu,
        "followup_think": ft,
        "followup_say": fs,
    }, "ok"


def _generate_one_episode(client: MuzeTeacherClient, cand: Dict[str, Any]) -> Dict[str, Any]:
    vpath = cand["video_path"]
    frames: List[Tuple[str, bytes]] = []

    if cand["kind"] == "gui_narration":
        # Pick up to 3 distinct frames covering opening/mid/completion
        wanted: List[Tuple[str, float]] = []
        if cand["opening_slot"]:
            wanted.append(("opening", float(cand["opening_slot"]["frame_ms"])))
        if cand["mid_slots"]:
            wanted.append((cand["mid_slots"][0]["slot_id"], float(cand["mid_slots"][0]["frame_ms"])))
            if len(cand["mid_slots"]) >= 2 and not cand["opening_slot"]:
                wanted.append((cand["mid_slots"][1]["slot_id"], float(cand["mid_slots"][1]["frame_ms"])))
        if cand["completion_slot"]:
            wanted.append(("completion_settled", float(cand["completion_slot"]["frame_ms"])))
        if not wanted:
            wanted.append(("initial", 200.0))
        for label, t_ms in wanted[:3]:
            jb = _extract_frame_jpeg(vpath, t_ms, max_w=768)
            if jb:
                frames.append((label, jb))
        if not frames:
            return {**cand, "quality_passed": False, "fail_reason": "ffmpeg_extract_failed"}
        msgs = _build_gui_narration_messages(cand, frames)
    else:
        jb0 = _extract_frame_jpeg(vpath, float(cand["frame0_ms"]), max_w=768)
        if not jb0:
            return {**cand, "quality_passed": False, "fail_reason": "ffmpeg_extract_failed"}
        frames.append(("initial_screen", jb0))
        if cand.get("is_mid_session") and cand.get("post_step0_ms") is not None:
            jb1 = _extract_frame_jpeg(vpath, float(cand["post_step0_ms"]), max_w=768)
            if jb1:
                frames.append(("after_step0_screen", jb1))
        msgs = _build_chat_or_refusal_messages(cand, frames)

    last_reason = "unknown"
    t0 = time.perf_counter()
    for attempt in range(3):
        temp = 0.45 if attempt == 0 else (0.55 if attempt == 1 else 0.70)
        try:
            parsed, resp = client.chat_json_sync(
                msgs,
                model=TEACHER_MODEL,
                reasoning_effort=TEACHER_EFFORT,
                temperature=temp,
                max_tokens=1600,
                cache_namespace=f"b1_gui_narration_v2_a{attempt}",
            )
        except Exception as exc:
            last_reason = f"api_err:{type(exc).__name__}:{str(exc)[:100]}"
            time.sleep(1.5 * (attempt + 1))
            continue
        ok, cleaned, reason = _validate_teacher_payload(cand, parsed)
        if ok and cleaned is not None:
            return {
                **cand,
                "quality_passed": True,
                "fail_reason": "ok",
                "teacher_model": TEACHER_MODEL,
                "teacher_reasoning_effort": TEACHER_EFFORT,
                "attempt_idx": attempt,
                "latency_s": round(time.perf_counter() - t0, 2),
                "cache_hit": bool(resp.cache_hit),
                "teacher_output": cleaned,
            }
        last_reason = reason

    return {
        **cand,
        "quality_passed": False,
        "fail_reason": last_reason,
        "teacher_model": TEACHER_MODEL,
        "teacher_reasoning_effort": TEACHER_EFFORT,
        "latency_s": round(time.perf_counter() - t0, 2),
    }


def run_generate(
    candidates: List[Dict[str, Any]],
    out_jsonl: Path,
    cost_dir: Path,
    *,
    workers: int = 8,
    overwrite: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    done_ids: set[str] = set()
    existing: List[Dict[str, Any]] = []
    if (not overwrite) and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                if r.get("quality_passed"):
                    done_ids.add(str(r["episode_id"]))
                    existing.append(r)
            except Exception:
                pass
    todo = [c for c in candidates if c["episode_id"] not in done_ids]
    print(
        f"[generate] teacher={TEACHER_MODEL} effort={TEACHER_EFFORT} | total={len(candidates)} "
        f"done={len(done_ids)} todo={len(todo)} workers={workers}",
        flush=True,
    )
    if not todo:
        return existing, {"elapsed_s": 0.0, "todo": 0, "passed": len(existing)}

    cost_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tracker = CostTracker(log_path=cost_dir / f"{out_jsonl.stem}_cost.jsonl")
    client = MuzeTeacherClient(
        model=TEACHER_MODEL,
        reasoning_effort=TEACHER_EFFORT,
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
    print(f"[generate] client={client!r}", flush=True)

    t0 = time.monotonic()
    lock = threading.Lock()
    new_results: List[Dict[str, Any]] = []
    ok_n = 0
    fails: Counter[str] = Counter()
    mode = "w" if overwrite else "a"

    try:
        with out_jsonl.open(mode, encoding="utf-8") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = [ex.submit(_generate_one_episode, client, c) for c in todo]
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
                        rate = i / max(el, 1e-6)
                        print(
                            f"[generate] {i}/{len(todo)} | pass={ok_n}/{i} ({100.0*ok_n/i:.1f}%) | "
                            f"rate={rate:.2f} ep/s | elapsed={el:.1f}s | cost=${cs.get('estimated_cost_usd', 0):.3f}",
                            flush=True,
                        )
    finally:
        el = time.monotonic() - t0
        cs = client.cost_summary()
        (cost_dir / f"{out_jsonl.stem}_cost.json").write_text(
            json.dumps(cs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        client.close()

    all_passed = existing + [r for r in new_results if r.get("quality_passed")]
    stats = {
        "teacher_model": TEACHER_MODEL,
        "teacher_reasoning_effort": TEACHER_EFFORT,
        "todo": len(todo),
        "new_passed": ok_n,
        "total_passed": len(all_passed),
        "pass_rate": round(ok_n / max(len(todo), 1), 4),
        "elapsed_s": round(el, 2),
        "eps_per_min": round(len(todo) / max(el / 60.0, 1e-6), 2),
        "estimated_cost_usd": round(float(cs.get("estimated_cost_usd", 0.0)), 4),
        "fail_reasons": dict(fails.most_common(12)),
    }
    print("[generate DONE]", json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    return all_passed, stats


# ---------------------------------------------------------------------------
# Phase 3: Exact AST Stream Parser + 0-GPU 2-Corner Splicer (4B & Qwen4!)
# ---------------------------------------------------------------------------

@dataclass
class StreamEvent:
    kind: str  # "prefix" | "visual_tick" | "text_tick" | "wait" | "act" | "sleep" | "note"
    token_ids: List[int] = field(default_factory=list)
    loss_weights: List[float] = field(default_factory=list)
    timestamp_sec: float = 0.0
    text: str = ""
    quad_coords: List[Tuple[int, int]] = field(default_factory=list)
    vis_embeds: Optional[torch.Tensor] = None
    is_keyframe: bool = False
    supervised: bool = False
    think_text: str = ""
    act_body_ids: List[int] = field(default_factory=list)
    is_reject_ack: bool = False


def _enc(tokenizer: Any, text: str) -> List[int]:
    if not text:
        return []
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def _parse_cached_sample_events(
    rec: CachedSample,
    tokenizer: Any,
    pt: ProtocolTokens,
) -> Tuple[List[StreamEvent], Tuple[int, int]]:
    """Parse a 2-corner-anchored streaming `CachedSample` into exact typed `StreamEvent`s."""
    ids = rec.input_ids.tolist()
    lw = rec.loss_weights.tolist()
    pos = rec.position_ids
    vis = rec.visual_embeds
    n = len(ids)

    # First recover every visual span's quads & grid_hw
    vis_spans: Dict[int, Tuple[int, List[Tuple[int, int]], torch.Tensor]] = {}
    vis_cursor = 0
    inferred_hw: Optional[Tuple[int, int]] = None
    i = 0
    while i < n:
        if ids[i] in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID):
            tok = ids[i]
            st = i
            while i < n and ids[i] == tok:
                i += 1
            en = i
            span_len = en - st
            coords: List[Tuple[int, int]] = []
            for j in range(st, en):
                h = int(pos[2, j].item() - pos[1, j].item())
                w = int(pos[3, j].item() - pos[1, j].item())
                coords.append((h, w))
            quads: List[Tuple[int, int]] = []
            for q in range(0, span_len, 4):
                quads.append(coords[q])
            chunk = vis[vis_cursor : vis_cursor + span_len].detach().to(dtype=torch.bfloat16).contiguous()
            vis_cursor += span_len
            vis_spans[st] = (en, quads, chunk)
            if tok == VIDEO_TOKEN_ID and inferred_hw is None:
                mh = max(c[0] for c in coords)
                mw = max(c[1] for c in coords)
                if len(coords) == (mh + 1) * (mw + 1) and (mw + 1) % 4 == 0:
                    inferred_hw = (mh + 1, mw + 1)
        else:
            i += 1

    grid_h, grid_w = inferred_hw or (22, 40)
    full_num_quads = grid_h * (grid_w // 4)

    # Locate the first <|vision_start|> (end of prefix)
    first_vs = ids.index(VISION_START_ID)
    # Find the `<0.0 seconds>` immediately preceding first_vs (after optional pad_align newlines)
    ts_search_start = max(0, first_vs - 14)
    prefix_pre_vs_txt = tokenizer.decode(ids[:first_vs], skip_special_tokens=False)
    m_all_ts = list(_TS_RE.finditer(prefix_pre_vs_txt))
    if not m_all_ts:
        raise ValueError(f"Sample {rec.meta.sample_id}: no timestamp before first <|vision_start|>")
    last_ts_m = m_all_ts[-1]
    prefix_body_txt = prefix_pre_vs_txt[: last_ts_m.start()].rstrip("\n") + "\n"
    # Note: for non-S4 prefix (`<0.0 seconds>{goal}`), strip trailing alignment `\n` ONLY (keep goal clean!)
    raw_before_kf_ts = prefix_pre_vs_txt[: last_ts_m.start()]
    # Remove up to 3 trailing alignment `\n` tokens that preceded `<0.0 seconds><|vision_start|>`
    pad_strip = 0
    while pad_strip < 3 and raw_before_kf_ts.endswith("\n"):
        # Only strip if it's after goal/note (never strip the `\n` right after system prompt)
        cand_s = raw_before_kf_ts[:-1]
        if cand_s.endswith("agent."):
            break
        raw_before_kf_ts = cand_s
        pad_strip += 1

    events: List[StreamEvent] = [
        StreamEvent(kind="prefix", text=raw_before_kf_ts, timestamp_sec=0.0)
    ]

    # Emit Frame 0 keyframe visual_tick
    en0, quads0, emb0 = vis_spans[first_vs + 1]
    assert ids[en0] == VISION_END_ID
    events.append(
        StreamEvent(
            kind="visual_tick",
            timestamp_sec=float(last_ts_m.group(1)),
            quad_coords=quads0,
            vis_embeds=emb0,
            is_keyframe=(len(quads0) >= full_num_quads),
        )
    )

    # Walk remaining tokens from `en0 + 1` to `n`
    i = en0 + 1
    last_ts = float(last_ts_m.group(1))
    while i < n:
        tid = ids[i]
        if tid == pt.wait_id:
            events.append(StreamEvent(kind="wait", token_ids=[tid], loss_weights=[lw[i]], supervised=(lw[i] > 0.0)))
            i += 1
            continue
        if tid == pt.sleep_id:
            events.append(StreamEvent(kind="sleep", token_ids=[tid], loss_weights=[lw[i]], supervised=(lw[i] > 0.0)))
            i += 1
            continue
        if tid == pt.note_start_id:
            j = i + 1
            while j < n and ids[j] != pt.note_end_id:
                j += 1
            j = min(n, j + 1)
            note_txt = tokenizer.decode(ids[i + 1 : j - 1], skip_special_tokens=False)
            events.append(
                StreamEvent(
                    kind="note",
                    token_ids=ids[i:j],
                    loss_weights=lw[i:j],
                    text=note_txt,
                    supervised=(any(w > 0.0 for w in lw[i:j])),
                )
            )
            i = j
            continue
        if tid == THINK_OPEN_ID or tid == pt.act_start_id:
            st = i
            think_txt = ""
            if ids[i] == THINK_OPEN_ID:
                tc = ids.index(THINK_CLOSE_ID, i + 1)
                think_txt = tokenizer.decode(ids[i + 1 : tc], skip_special_tokens=False).strip()
                i = tc + 1
            if i < n and ids[i] == pt.act_start_id:
                ae = ids.index(pt.act_end_id, i + 1)
                act_body = ids[i : ae + 1]
                i = ae + 1
                events.append(
                    StreamEvent(
                        kind="act",
                        token_ids=ids[st:i],
                        loss_weights=lw[st:i],
                        supervised=(any(w > 0.0 for w in lw[st:i])),
                        think_text=think_txt,
                        act_body_ids=act_body,
                    )
                )
                continue
            # Rare standalone think? Preserve cleanly
            events.append(StreamEvent(kind="text_tick", token_ids=ids[st:i], loss_weights=lw[st:i], timestamp_sec=last_ts))
            continue

        # Otherwise: unsupervised chunk up to next protocol decision token (`wait`, `sleep`, `note_start`, `think_open`, `act_start`) or `<|vision_start|>`
        stop_toks = {pt.wait_id, pt.sleep_id, pt.note_start_id, THINK_OPEN_ID, pt.act_start_id, VISION_START_ID}
        st = i
        while i < n and ids[i] not in stop_toks:
            i += 1
        chunk_ids = ids[st:i]
        chunk_txt = tokenizer.decode(chunk_ids, skip_special_tokens=False)

        if i < n and ids[i] == VISION_START_ID:
            # Visual tick! `chunk_txt` may contain preceding text ticks (like `<5.8s>[ack #1: dispatched]`) + `[pad]*p<t.t seconds>`
            ms = list(_TS_RE.finditer(chunk_txt))
            if ms:
                ts_last = ms[-1]
                before_ts = chunk_txt[: ts_last.start()]
                # Strip alignment pad newlines at end of `before_ts`
                before_clean = before_ts.rstrip("\n")
                if before_clean:
                    # Emit any preceding text_tick(s) cleanly!
                    _append_parsed_text_ticks(events, before_clean, last_ts)
                    if events and events[-1].kind == "text_tick":
                        last_ts = events[-1].timestamp_sec
                v_ts = float(ts_last.group(1))
                last_ts = max(last_ts, v_ts)
            else:
                v_ts = last_ts
            en_v, quads_v, emb_v = vis_spans[i + 1]
            assert ids[en_v] == VISION_END_ID
            events.append(
                StreamEvent(
                    kind="visual_tick",
                    timestamp_sec=v_ts,
                    quad_coords=quads_v,
                    vis_embeds=emb_v,
                    is_keyframe=(len(quads_v) >= full_num_quads),
                )
            )
            i = en_v + 1
        else:
            if chunk_txt:
                _append_parsed_text_ticks(events, chunk_txt, last_ts)
                if events and events[-1].kind == "text_tick":
                    last_ts = events[-1].timestamp_sec

    return events, (grid_h, grid_w)


def _append_parsed_text_ticks(events: List[StreamEvent], raw_txt: str, fallback_ts: float) -> None:
    """Split a contiguous unsupervised text chunk into individual `<t.t seconds>body` text_ticks."""
    ms = list(_TS_RE.finditer(raw_txt))
    if not ms:
        clean = raw_txt.strip("\n")
        if clean:
            events.append(StreamEvent(kind="text_tick", timestamp_sec=fallback_ts, text=clean))
        return
    for idx, m in enumerate(ms):
        ts = float(m.group(1))
        end = ms[idx + 1].start() if (idx + 1) < len(ms) else len(raw_txt)
        body = raw_txt[m.end() : end].rstrip("\n")
        events.append(
            StreamEvent(
                kind="text_tick",
                timestamp_sec=ts,
                text=body,
                is_reject_ack=("rejected:" in body),
            )
        )


def _format_say_turn_tokens(
    think_text: str,
    say_text: str,
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
    effort: Optional[ReasoningEffort],
    force_empty_think: bool = False,
) -> Tuple[List[int], List[float], Optional[Tuple[int, int, int, int]]]:
    """Build native `<think>...</think><|say|>{say}<|/say|>` tokens + loss_weights + relative ThinkSpan."""
    th = "" if (force_empty_think or (model_family == "qwen4" and effort == "off")) else think_text.strip()
    tids: List[int] = []
    span_rel: Optional[Tuple[int, int, int, int]] = None

    if model_family == "qwen4":
        if th:
            o = _enc(tokenizer, THINK_START_TOKEN)
            b = _enc(tokenizer, th)
            c = _enc(tokenizer, THINK_END_TOKEN)
            span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend(_enc(tokenizer, f"{THINK_START_TOKEN}{THINK_END_TOKEN}"))
    else:
        if th:
            o = _enc(tokenizer, f"{THINK_START_TOKEN}\n")
            b = _enc(tokenizer, th)
            c = _enc(tokenizer, f"\n{THINK_END_TOKEN}")
            span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend(_enc(tokenizer, f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}"))

    say_ids = [pt.say_start_id] + _enc(tokenizer, say_text.strip()) + [pt.say_end_id]
    tids.extend(say_ids)
    return tids, [1.0] * len(tids), span_rel


def _format_preserved_act_tokens(
    ev: StreamEvent,
    tokenizer: Any,
    *,
    model_family: ModelFamily,
    effort: Optional[ReasoningEffort],
    target_lang: Optional[str] = None,
) -> Tuple[List[int], List[float], Optional[Tuple[int, int, int, int]]]:
    """Re-emit an existing action turn preserving native `<think>` & exact `<|act|>...<|/act|>`."""
    w = 1.0 if ev.supervised else 0.0
    raw_th = ev.think_text.strip()
    # Avoid EN-only preserved CoT inside a ZH-translated episode (keeps 100% language purity!)
    if target_lang == "zh" and raw_th and not _CJK_RE.search(raw_th):
        raw_th = ""
    th = "" if (model_family == "qwen4" and effort == "off") else raw_th
    tids: List[int] = []
    span_rel: Optional[Tuple[int, int, int, int]] = None
    if model_family == "qwen4":
        if th:
            o = _enc(tokenizer, THINK_START_TOKEN)
            b = _enc(tokenizer, th)
            c = _enc(tokenizer, THINK_END_TOKEN)
            if ev.supervised:
                span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend(_enc(tokenizer, f"{THINK_START_TOKEN}{THINK_END_TOKEN}"))
    else:
        if th:
            o = _enc(tokenizer, f"{THINK_START_TOKEN}\n")
            b = _enc(tokenizer, th)
            c = _enc(tokenizer, f"\n{THINK_END_TOKEN}")
            if ev.supervised:
                span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend(_enc(tokenizer, f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}"))
    tids.extend(ev.act_body_ids)
    return tids, [w] * len(tids), span_rel


def _rewrite_prefix_text(
    raw_prefix: str,
    *,
    model_family: ModelFamily,
    target_effort: Optional[ReasoningEffort],
    orig_goal: str,
    new_goal: Optional[str],
) -> str:
    """Cleanly normalize system prompt header (4B vs Qwen4) and optionally replace English goal with `goal_zh`."""
    # Strip any leading Qwen4 effort header and system prompt line, then re-prepend canonical native prefix
    body = raw_prefix
    m_hdr = re.match(r"^<\|im_start\|>system\nReasoning effort is set to [a-z]+\.<\|im_end\|>\n", body)
    if m_hdr:
        body = body[m_hdr.end() :]
    m_sys = re.match(r"^You are (?:Skydive, )?a real-time full-duplex GUI agent\.\n", body)
    if m_sys:
        body = body[m_sys.end() :]

    if new_goal:
        if orig_goal and orig_goal in body:
            body = body.replace(orig_goal, new_goal, 1)
        elif body.startswith("<0.0 seconds>"):
            body = f"<0.0 seconds>{new_goal}"
        else:
            raise ValueError(f"Could not locate original goal {orig_goal!r} in prefix {body[:160]!r}")

    sys_pfx = render_system_prefix(
        DEFAULT_GUI_SYSTEM_PROMPT,
        reasoning_effort=(target_effort if model_family == "qwen4" else None),
        model_family=model_family,
    )
    return sys_pfx + body


def _verify_spliced_invariants(
    sample: CachedSample,
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
    effort: Optional[ReasoningEffort],
    grid_hw: Tuple[int, int],
    expect_zero_act: bool = False,
    barge_in_start_idx: Optional[int] = None,
) -> None:
    ids = sample.input_ids.tolist()
    lw = sample.loss_weights.tolist()
    if len(ids) > MAX_OUT_SEQ_LEN:
        raise AssertionError(f"{sample.meta.sample_id}: len={len(ids)} > {MAX_OUT_SEQ_LEN}")

    # 1. Exact mod-4 alignment on every `<|vision_start|><|video_pad|>`
    for idx in range(len(ids) - 1):
        if ids[idx] == VISION_START_ID and ids[idx + 1] == VIDEO_TOKEN_ID:
            if idx % 4 != 3:
                raise AssertionError(f"{sample.meta.sample_id}: mod4 broken at idx={idx}")

    # 2. 0 Blocker-B (`#543`) adjacent decision tags (e.g. `<|/say|>` immediately before `<|act|>`/`<|sleep|>`/`<|wait|>`/`<note>`/`<think>`)
    forbidden_after_say = {pt.act_start_id, pt.sleep_id, pt.wait_id, pt.note_start_id, THINK_OPEN_ID, pt.say_start_id}
    for idx in range(len(ids) - 1):
        if ids[idx] == pt.say_end_id and ids[idx + 1] in forbidden_after_say:
            raise AssertionError(
                f"{sample.meta.sample_id}: #543 violation — <|/say|> at {idx} directly followed by {ids[idx+1]}"
            )
        if ids[idx] == pt.wait_id and ids[idx + 1] in {THINK_OPEN_ID, pt.say_start_id, pt.act_start_id, pt.sleep_id}:
            raise AssertionError(
                f"{sample.meta.sample_id}: #543 violation — <|wait|> at {idx} directly followed by {ids[idx+1]}"
            )

    # 3. 0 `<|act|>` on chitchat / safety refusal turns
    if expect_zero_act:
        scan_start = barge_in_start_idx or 0
        if pt.act_start_id in ids[scan_start:]:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden <|act|> found in chitchat/refusal turn!")
        if pt.wait_id in ids[scan_start:]:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden <|wait|> found in chitchat/refusal turn!")

    # 4. Native model family format purity
    head_txt = tokenizer.decode(ids[:40], skip_special_tokens=False)
    if model_family == "qwen3_5":
        if "Reasoning effort is set to" in head_txt:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden Qwen4 effort header in qwen3_5 sample!")
    else:
        assert effort is not None
        want_hdr = format_effort_system_header(effort)
        if not head_txt.startswith(want_hdr):
            raise AssertionError(f"{sample.meta.sample_id}: missing Qwen4 header {want_hdr!r} (got {head_txt[:80]!r})")
        if effort == "off" and sample.meta.think_spans:
            raise AssertionError(f"{sample.meta.sample_id}: non-empty think_spans under Qwen4 effort='off'!")

    # 5. Monotonic timestamps & clean C2 terminal `<|sleep|>` (ZERO legacy C3 supervised `<note>`!)
    if ids[-1] != pt.sleep_id:
        raise AssertionError(f"{sample.meta.sample_id}: must terminate with <|sleep|> (got token {ids[-1]})")
    for idx, tid in enumerate(ids):
        if tid in (pt.note_start_id, pt.note_end_id) and lw[idx] > 0.0:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden supervised <note> token at idx={idx}!")

    full_non_vid = [t for t in ids if t != VIDEO_TOKEN_ID]
    txt_no_vid = tokenizer.decode(full_non_vid, skip_special_tokens=False)
    prev_t = -1.0
    for m in _TS_RE.finditer(txt_no_vid):
        t = float(m.group(1))
        if t + 1e-6 < prev_t:
            raise AssertionError(f"{sample.meta.sample_id}: non-monotonic timestamp {t} < {prev_t}")
        prev_t = t

    # 6. Full schema validation (`strict_s3_weights=True`)
    sample.validate(strict_s3_weights=True)


_HEARTBEAT_JITTER_CHOICES: Tuple[float, ...] = (0.2, 0.3, 0.4, 0.5)


def _jitter_dt(episode_id: str, slot_key: str) -> float:
    """Deterministic SHA-256 post-`<|/say|>` heartbeat delta in {0.2, 0.3, 0.4, 0.5}s."""
    h = hashlib.sha256(f"{episode_id}:{slot_key}".encode("utf-8")).digest()[0]
    return _HEARTBEAT_JITTER_CHOICES[h % len(_HEARTBEAT_JITTER_CHOICES)]


def splice_gui_narration_sample(
    src_sample: CachedSample,
    gen_rec: Dict[str, Any],
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
) -> CachedSample:
    """Splice validated `teacher-model high` GUI progress narration into a 2-corner-anchored source sample."""
    events, grid_hw = _parse_cached_sample_events(src_sample, tokenizer, pt)
    tout = gen_rec["teacher_output"]
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(gen_rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    q35_empty = bool(gen_rec.get("q35_empty_think", False)) and (model_family == "qwen3_5")
    goal_zh = tout.get("goal_zh")

    # Map mid_updates by trigger / target_sup_act_idx
    mid_by_sup_idx: Dict[int, Dict[str, Any]] = {}
    mid_after_reject: Optional[Dict[str, Any]] = None
    slot_meta_by_id = {ms["slot_id"]: ms for ms in (gen_rec.get("mid_slots") or [])}
    for mu in tout.get("mid_updates") or []:
        ms = slot_meta_by_id.get(mu["slot_id"])
        if not ms:
            continue
        if ms["trigger"] == "after_reject":
            mid_after_reject = mu
        else:
            mid_by_sup_idx[int(ms["target_sup_act_idx"])] = mu

    opening_slot = gen_rec.get("opening_slot")
    opening_out = tout.get("opening")
    completion_out = tout.get("completion")

    out_ids: List[int] = []
    out_lw: List[float] = []
    out_vis_coords: List[Tuple[int, int]] = []
    out_quad_coords: List[Tuple[int, int]] = []
    out_vis_chunks: List[torch.Tensor] = []
    think_spans: List[ThinkSpan] = []

    dt_shift = 0.0
    last_emitted_ts = 0.0
    sup_act_seen = 0
    used_reject_mid = False
    used_opening = False
    say_counts = {"opening": 0, "mid": 0, "completion": 0}
    step_counter = 0

    def _emit_unsup(tids: List[int]) -> None:
        out_ids.extend(tids)
        out_lw.extend([0.0] * len(tids))

    def _emit_say(think_t: str, say_t: str, slot_kind: str) -> None:
        nonlocal step_counter
        base = len(out_ids)
        tids, lws, sp = _format_say_turn_tokens(
            think_t, say_t, tokenizer, pt,
            model_family=model_family, effort=eff, force_empty_think=q35_empty,
        )
        out_ids.extend(tids)
        out_lw.extend(lws)
        if sp is not None:
            think_spans.append(
                ThinkSpan(
                    start=base + sp[0],
                    end=base + sp[1],
                    step_idx=step_counter,
                    is_s3_exempt=False,
                    content_start=base + sp[2],
                    content_end=base + sp[3],
                )
            )
        step_counter += 1
        say_counts[slot_kind] += 1

    def _emit_heartbeat(slot_key: str) -> None:
        nonlocal dt_shift, last_emitted_ts
        delta_s = _jitter_dt(gen_rec["episode_id"], slot_key)
        dt_shift = round(dt_shift + delta_s, 1)
        t_hb = round(last_emitted_ts + delta_s, 1)
        last_emitted_ts = t_hb
        hb = build_wait_heartbeat_tick(t_hb, tokenizer)
        _emit_unsup(hb.token_ids)

    def _emit_visual(ev: StreamEvent, force_t: Optional[float] = None) -> None:
        nonlocal last_emitted_ts
        t_new = round(max(last_emitted_ts, (ev.timestamp_sec + dt_shift) if force_t is None else force_t), 1)
        last_emitted_ts = t_new
        seg = build_visual_tick(
            l_before=len(out_ids),
            timestamp_sec=t_new,
            quad_coords=ev.quad_coords,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=ev.is_keyframe,
        )
        _emit_unsup(seg.token_ids)
        out_vis_coords.extend(seg.visual_coords)
        out_quad_coords.extend(ev.quad_coords)
        assert ev.vis_embeds is not None
        out_vis_chunks.append(ev.vis_embeds)

    # Walk events!
    pending_reject_narration = False
    n_ev = len(events)
    idx = 0
    while idx < n_ev:
        ev = events[idx]

        if ev.kind == "prefix":
            new_pfx = _rewrite_prefix_text(
                ev.text,
                model_family=model_family,
                target_effort=eff,
                orig_goal=gen_rec["goal_orig"],
                new_goal=goal_zh,
            )
            _emit_unsup(_enc(tokenizer, new_pfx))
            idx += 1
            continue

        if ev.kind == "visual_tick":
            _emit_visual(ev, force_t=(0.0 if idx == 1 else None))
            # Tick-0 opening ack right after Frame 0 keyframe!
            if idx == 1 and opening_slot and opening_out and opening_slot["mode"] == "t0_after_kf" and not used_opening:
                _emit_say(opening_out["think"], opening_out["say"], "opening")
                used_opening = True
                # If immediately followed by `<|wait|>`, replace that initial `<|wait|>` cleanly!
                dt_op = _jitter_dt(gen_rec["episode_id"], "opening_t0")
                if idx + 1 < n_ev and events[idx + 1].kind == "wait":
                    idx += 2  # skip replaced <|wait|>
                    # Advance dt_shift so next visual/text tick is strictly >= dt_op
                    dt_shift = round(dt_shift + dt_op, 1)
                    last_emitted_ts = max(last_emitted_ts, dt_op)
                    # If the very next event is NOT an unsupervised tick, insert explicit micro-heartbeat!
                    if idx < n_ev and events[idx].kind not in ("visual_tick", "text_tick"):
                        hb = build_wait_heartbeat_tick(last_emitted_ts, tokenizer)
                        _emit_unsup(hb.token_ids)
                    continue
                else:
                    # Next event was immediate action or tick -> separate cleanly
                    if idx + 1 < n_ev and events[idx + 1].kind not in ("visual_tick", "text_tick"):
                        _emit_heartbeat("opening_t0")
                    else:
                        dt_shift = round(dt_shift + dt_op, 1)
                        last_emitted_ts = max(last_emitted_ts, dt_op)
            idx += 1
            continue

        if ev.kind == "text_tick":
            t_new = round(max(last_emitted_ts, ev.timestamp_sec + dt_shift), 1)
            last_emitted_ts = t_new
            body_out = ev.text
            if ev.is_reject_ack and (mid_after_reject is not None) and (not used_reject_mid):
                pending_reject_narration = True
            _emit_unsup(_enc(tokenizer, f"{format_timestamp(t_new)}{body_out}"))
            idx += 1
            continue

        if ev.kind == "wait":
            out_ids.extend(ev.token_ids)
            out_lw.extend(ev.loss_weights)
            idx += 1
            continue

        if ev.kind == "act":
            if ev.supervised:
                # 1. Check pending S1 reject narration
                if pending_reject_narration and mid_after_reject is not None and not used_reject_mid:
                    _emit_say(mid_after_reject["think"], mid_after_reject["say"], "mid")
                    _emit_heartbeat(f"mid_reject_{sup_act_seen}")
                    used_reject_mid = True
                    pending_reject_narration = False
                # 2. Check opening ack (`before_sup_act_0`)
                elif sup_act_seen == 0 and opening_slot and opening_out and opening_slot["mode"] == "before_sup_act_0" and not used_opening:
                    _emit_say(opening_out["think"], opening_out["say"], "opening")
                    _emit_heartbeat("opening_act0")
                    used_opening = True
                # 3. Check planned mid-task milestone narration right before this supervised action
                elif sup_act_seen in mid_by_sup_idx:
                    mu = mid_by_sup_idx[sup_act_seen]
                    _emit_say(mu["think"], mu["say"], "mid")
                    _emit_heartbeat(f"mid_{sup_act_seen}")

                sup_act_seen += 1

            base = len(out_ids)
            a_ids, a_lw, sp = _format_preserved_act_tokens(
                ev, tokenizer, model_family=model_family, effort=eff, target_lang=gen_rec["lang"]
            )
            out_ids.extend(a_ids)
            out_lw.extend(a_lw)
            if sp is not None:
                think_spans.append(
                    ThinkSpan(
                        start=base + sp[0],
                        end=base + sp[1],
                        step_idx=step_counter,
                        is_s3_exempt=False,
                        content_start=base + sp[2],
                        content_end=base + sp[3],
                    )
                )
            step_counter += 1
            idx += 1
            continue

        if ev.kind in ("sleep", "note"):
            # Autonomous completion narration right before terminal `<|sleep|>`!
            is_final_terminal = (idx == n_ev - 1)
            if is_final_terminal and completion_out is not None:
                _emit_say(completion_out["think"], completion_out["say"], "completion")
                _emit_heartbeat("completion")
            # Always terminate cleanly with `<|sleep|>` (never legacy C3 `<note>`)
            out_ids.append(pt.sleep_id)
            out_lw.append(1.0)
            idx += 1
            continue

        idx += 1

    mrope = compute_sparse_mrope_positions(
        input_ids=out_ids,
        visual_coords=out_vis_coords,
        grid_hw=grid_hw,
        mode="full_canvas",
    )
    extra = {
        "source_pack": gen_rec["source_name"],
        "source_sample_id": src_sample.meta.sample_id,
        "source_scenario": gen_rec["source_scenario"],
        "app_id": gen_rec["app_id"],
        "lang": gen_rec["lang"],
        "translated_goal_zh": bool(goal_zh),
        "teacher_model": TEACHER_MODEL,
        "teacher_reasoning_effort": TEACHER_EFFORT,
        "model_family": model_family,
        "force_corner_anchors": True,
        "say_counts": say_counts,
        "total_say_turns": sum(say_counts.values()),
    }
    if eff is not None:
        extra["reasoning_effort"] = eff

    meta = CacheSampleMeta(
        sample_id=f"{gen_rec['episode_id']}_{model_family}",
        bucket=BUCKET_NAME,
        scenario_type=gen_rec["scenario_type"],
        is_s3_fork=False,
        think_spans=think_spans,
        script_id=gen_rec["script_id"],
        variant_id=f"narration_{gen_rec['lang']}",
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
    _verify_spliced_invariants(sample, tokenizer, pt, model_family=model_family, effort=eff, grid_hw=grid_hw)
    return sample


def splice_chitchat_or_refusal_sample(
    src_sample: CachedSample,
    gen_rec: Dict[str, Any],
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
) -> CachedSample:
    """Build a clean streaming Chitchat or Safety-Refusal sample reusing REAL 2-corner-anchored embeddings!"""
    events, grid_hw = _parse_cached_sample_events(src_sample, tokenizer, pt)
    tout = gen_rec["teacher_output"]
    is_mid = bool(gen_rec["is_mid_session"])
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(gen_rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    q35_empty = bool(gen_rec.get("q35_empty_think", False)) and (model_family == "qwen3_5")

    out_ids: List[int] = []
    out_lw: List[float] = []
    out_vis_coords: List[Tuple[int, int]] = []
    out_quad_coords: List[Tuple[int, int]] = []
    out_vis_chunks: List[torch.Tensor] = []
    think_spans: List[ThinkSpan] = []
    step_counter = 0

    def _emit_unsup(tids: List[int]) -> None:
        out_ids.extend(tids)
        out_lw.extend([0.0] * len(tids))

    def _emit_visual(ev: StreamEvent, t_sec: float) -> None:
        seg = build_visual_tick(
            l_before=len(out_ids),
            timestamp_sec=t_sec,
            quad_coords=ev.quad_coords,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=ev.is_keyframe,
        )
        _emit_unsup(seg.token_ids)
        out_vis_coords.extend(seg.visual_coords)
        out_quad_coords.extend(ev.quad_coords)
        assert ev.vis_embeds is not None
        out_vis_chunks.append(ev.vis_embeds)

    def _emit_say(think_t: str, say_t: str) -> None:
        nonlocal step_counter
        base = len(out_ids)
        tids, lws, sp = _format_say_turn_tokens(
            think_t, say_t, tokenizer, pt,
            model_family=model_family, effort=eff, force_empty_think=q35_empty,
        )
        out_ids.extend(tids)
        out_lw.extend(lws)
        if sp is not None:
            think_spans.append(
                ThinkSpan(
                    start=base + sp[0],
                    end=base + sp[1],
                    step_idx=step_counter,
                    is_s3_exempt=False,
                    content_start=base + sp[2],
                    content_end=base + sp[3],
                )
            )
        step_counter += 1

    # Find keyframe 0
    kf0 = next((e for e in events if e.kind == "visual_tick"), None)
    if kf0 is None:
        raise ValueError(f"No keyframe in source {src_sample.meta.sample_id}")

    sys_pfx = render_system_prefix(
        DEFAULT_GUI_SYSTEM_PROMPT,
        reasoning_effort=(eff if model_family == "qwen4" else None),
        model_family=model_family,
    )
    _emit_unsup(_enc(tokenizer, sys_pfx))

    barge_in_start_idx = 0
    t_now = 0.0

    if not is_mid:
        # Tick-0 chitchat / safety refusal: exact `StatefulSessionRunner.start_session` layout!
        u0 = build_user_input_tick(0.0, tout["user_prompt"], tokenizer)
        _emit_unsup(u0.token_ids)
        _emit_visual(kf0, 0.0)
        barge_in_start_idx = len(out_ids)
        _emit_say(tout["think"], tout["say"])
        t_now = _jitter_dt(gen_rec["episode_id"], "chat_init_sleep")
        if tout.get("followup_user") and tout.get("followup_say"):
            t_now = 2.5
            uf = build_user_input_tick(t_now, tout["followup_user"], tokenizer)
            _emit_unsup(uf.token_ids)
            _emit_say(tout.get("followup_think") or "", tout["followup_say"])
            t_now = round(t_now + _jitter_dt(gen_rec["episode_id"], "chat_followup_sleep"), 1)
        hb = build_wait_heartbeat_tick(t_now, tokenizer)
        _emit_unsup(hb.token_ids)
        out_ids.append(pt.sleep_id)
        out_lw.append(1.0)
    else:
        # Mid-session barge-in: real initial goal + Frame 0 + real Step-0 `<|act|>` + `[ack #1: dispatched]`
        # + real 2-corner-anchored post-action delta frame (ALL prefix tokens lw=0.0!) -> live user barge-in!
        init_goal = tout.get("init_goal_zh") or gen_rec["goal_orig"]
        u0 = build_user_input_tick(0.0, init_goal, tokenizer)
        _emit_unsup(u0.token_ids)
        _emit_visual(kf0, 0.0)

        # Copy real Step 0 `<|act|>` + `[ack #1: dispatched]` + 1st real post-action 2-corner delta frame (lw=0.0!)
        first_act = next((e for e in events if e.kind == "act" and e.supervised), None)
        if first_act is None:
            raise ValueError(f"No supervised Step-0 act in {src_sample.meta.sample_id}")
        act_pos = events.index(first_act)
        # Emit Step 0 action with lw=0.0 (prefix context only; zero Step-0 duplicate gradient)
        a_ids, _, _ = _format_preserved_act_tokens(
            first_act, tokenizer, model_family=model_family, effort=eff, target_lang=gen_rec["lang"]
        )
        _emit_unsup(a_ids)
        t_now = 0.8

        # Emit real `[ack #1: dispatched]` and next 1-2 real post-action 2-corner visual tick(s)
        saw_ack = False
        post_vis_emitted = 0
        for ev in events[act_pos + 1 :]:
            if ev.kind == "text_tick" and "[ack #" in ev.text and "dispatched" in ev.text and not saw_ack:
                t_now = round(max(t_now + 0.2, 1.0), 1)
                _emit_unsup(_enc(tokenizer, f"{format_timestamp(t_now)}{ev.text}"))
                saw_ack = True
            elif ev.kind == "visual_tick" and saw_ack:
                t_now = round(t_now + 0.3, 1)
                _emit_visual(ev, t_now)
                post_vis_emitted += 1
                if post_vis_emitted >= 1:
                    break
            elif ev.kind == "act":
                break
        if not saw_ack:
            t_now = 1.0
            _emit_unsup(_enc(tokenizer, f"{format_timestamp(t_now)}[ack #1: dispatched]"))
        if post_vis_emitted == 0:
            # Fallback to any real sparse visual_tick from this episode (still real 2-corner embeddings!)
            any_delta = next((e for e in events[2:] if e.kind == "visual_tick"), None)
            if any_delta is not None:
                t_now = round(t_now + 0.3, 1)
                _emit_visual(any_delta, t_now)

        # Live mid-session user barge-in (`StatefulSessionRunner.ingest_user_input`)
        t_now = round(t_now + 0.5, 1)
        ub = build_user_input_tick(t_now, tout["user_prompt"], tokenizer)
        _emit_unsup(ub.token_ids)
        barge_in_start_idx = len(out_ids)

        # Immediate spoken reply/refusal — ZERO `<|wait|>`, ZERO `<|act|>`!
        _emit_say(tout["think"], tout["say"])
        t_now = round(t_now + _jitter_dt(gen_rec["episode_id"], "chat_mid_sleep"), 1)
        hb = build_wait_heartbeat_tick(t_now, tokenizer)
        _emit_unsup(hb.token_ids)
        out_ids.append(pt.sleep_id)
        out_lw.append(1.0)

    mrope = compute_sparse_mrope_positions(
        input_ids=out_ids,
        visual_coords=out_vis_coords,
        grid_hw=grid_hw,
        mode="full_canvas",
    )
    extra = {
        "source_pack": gen_rec["source_name"],
        "source_sample_id": src_sample.meta.sample_id,
        "app_id": gen_rec["app_id"],
        "lang": gen_rec["lang"],
        "is_mid_session": is_mid,
        "theme": gen_rec["theme"],
        "teacher_model": TEACHER_MODEL,
        "teacher_reasoning_effort": TEACHER_EFFORT,
        "model_family": model_family,
        "force_corner_anchors": True,
        "total_say_turns": 2 if (tout.get("followup_say") and not is_mid) else 1,
    }
    if eff is not None:
        extra["reasoning_effort"] = eff

    meta = CacheSampleMeta(
        sample_id=f"{gen_rec['episode_id']}_{model_family}",
        bucket=BUCKET_NAME,
        scenario_type=gen_rec["scenario_type"],
        is_s3_fork=False,
        think_spans=think_spans,
        script_id=gen_rec["script_id"],
        variant_id=f"{gen_rec['scenario_type']}_{gen_rec['lang']}",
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
    _verify_spliced_invariants(
        sample, tokenizer, pt,
        model_family=model_family, effort=eff, grid_hw=grid_hw,
        expect_zero_act=True, barge_in_start_idx=barge_in_start_idx,
    )
    return sample


def format_decoded_sample(sample: CachedSample, tokenizer: Any) -> str:
    """Render a human-readable full transcript with explicit `<|say|>`, `<|act|>`, `<|wait|>`, `<|sleep|>`, `<VIDxN>`."""
    ids = sample.input_ids.tolist()
    lw = sample.loss_weights.tolist()
    parts: List[str] = []
    i = 0
    n = len(ids)
    while i < n:
        tid = ids[i]
        if tid == VIDEO_TOKEN_ID:
            j = i
            while j < n and ids[j] == VIDEO_TOKEN_ID:
                j += 1
            parts.append(f"<VIDx{j-i}@{i}>")
            i = j
        elif tid in PROTO_DISPLAY:
            w = int(round(lw[i]))
            parts.append(f"[{w}]{PROTO_DISPLAY[tid]}")
            i += 1
        else:
            j = i
            w0 = int(round(lw[i]))
            while j < n and ids[j] != VIDEO_TOKEN_ID and ids[j] not in PROTO_DISPLAY and int(round(lw[j])) == w0:
                j += 1
            txt = tokenizer.decode(ids[i:j], skip_special_tokens=False)
            parts.append(f"[{w0}]{txt}")
            i = j
    return "".join(parts)


def splice_for_family(
    generated_rows: List[Dict[str, Any]],
    *,
    model_family: ModelFamily,
    dst_root: Path,
    dump_decoded: int = 0,
) -> Dict[str, Any]:
    """Single-pass disjoint-shard splice of all passed teacher rows into a canonical `b1_gui_narration_pack_v1` cache."""
    t0 = time.perf_counter()
    tok_path = TOK_PATH_4B if model_family == "qwen3_5" else TOK_PATH_Q4
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)
    pt = bind_protocol_tokens(tokenizer)

    passed = [r for r in generated_rows if r.get("quality_passed")]
    if not passed:
        raise RuntimeError("No quality_passed rows to splice!")

    # Derive canonical CacheKeySpec from batch0 2-corner source cache
    ref_src_dir = Path(SOURCE_SPECS["batch0"]["cache_4b" if model_family == "qwen3_5" else "cache_q4"])
    ref_mf = json.loads((ref_src_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_ck = ref_mf["cache_key"]
    out_ck = CacheKeySpec(
        vit_model_id=str(ref_ck["vit_model_id"]),
        grid_hw=(int(ref_ck["grid_hw"][0]), int(ref_ck["grid_hw"][1])),
        bitrate_tier="streaming_narration_v1",
        gate_params_hash=str(ref_ck["gate_params_hash"]),
    )
    out_dir = resolve_bucket_cache_dir(dst_root, BUCKET_NAME, out_ck.cache_key_hash())
    if out_dir.exists():
        shutil.rmtree(out_dir)

    writer = CacheShardWriter(cache_root=dst_root, bucket=BUCKET_NAME, cache_key=out_ck)

    # Group needed rows by (source_name, source_sample_id) so every source `.safetensors` shard is opened ONCE!
    by_src_sid: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    sid_field = "sample_id_4b" if model_family == "qwen3_5" else "sample_id_q4"
    for r in passed:
        by_src_sid[r["source_name"]][r[sid_field]].append(r)

    emitted = 0
    failed_splice: Counter[str] = Counter()
    scen_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    say_slot_totals: Counter[str] = Counter()
    dumped: List[Tuple[str, str, str]] = []
    dumped_scens: set[str] = set()

    for src_name, want_map in by_src_sid.items():
        src_dir = Path(SOURCE_SPECS[src_name]["cache_4b" if model_family == "qwen3_5" else "cache_q4"])
        mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        for sh in mf["shards"]:
            idx_p = src_dir / str(sh["index_file"])
            needed_metas: List[CacheSampleMeta] = []
            with idx_p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    if d.get("sample_id") in want_map:
                        needed_metas.append(CacheSampleMeta.from_dict(d))
            if not needed_metas:
                continue
            with safe_open(str(src_dir / str(sh["shard_file"])), framework="pt", device="cpu") as h:
                for meta in needed_metas:
                    p = meta.tensor_prefix
                    src_sample = CachedSample(
                        visual_embeds=h.get_tensor(f"{p}.visual_embeds"),
                        quad_coords=h.get_tensor(f"{p}.quad_coords"),
                        input_ids=h.get_tensor(f"{p}.input_ids"),
                        position_ids=h.get_tensor(f"{p}.position_ids"),
                        loss_weights=h.get_tensor(f"{p}.loss_weights"),
                        ple_input_ids=h.get_tensor(f"{p}.ple_input_ids"),
                        meta=meta,
                    )
                    for r in want_map[meta.sample_id]:
                        try:
                            if r["kind"] == "gui_narration":
                                out_s = splice_gui_narration_sample(src_sample, r, tokenizer, pt, model_family=model_family)
                            else:
                                out_s = splice_chitchat_or_refusal_sample(src_sample, r, tokenizer, pt, model_family=model_family)
                            writer.add(out_s)
                            emitted += 1
                            scen_counts[out_s.meta.scenario_type] += 1
                            lang_counts[r["lang"]] += 1
                            sc = out_s.meta.extra.get("say_counts")
                            if isinstance(sc, dict):
                                for k, v in sc.items():
                                    say_slot_totals[k] += int(v)
                            else:
                                say_slot_totals[out_s.meta.scenario_type] += int(out_s.meta.extra.get("total_say_turns", 1))
                            if len(dumped) < dump_decoded and (out_s.meta.scenario_type not in dumped_scens or len(dumped_scens) >= 5):
                                dumped.append((out_s.meta.sample_id, out_s.meta.scenario_type, format_decoded_sample(out_s, tokenizer)))
                                dumped_scens.add(out_s.meta.scenario_type)
                        except Exception as exc:
                            failed_splice[f"{type(exc).__name__}:{str(exc)[:100]}"] += 1

    mf_out = writer.close()
    summary = {
        "model_family": model_family,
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
        "scenario_counts": dict(scen_counts),
        "lang_counts": dict(lang_counts),
        "say_slot_totals": dict(say_slot_totals),
        "failed_splice": dict(failed_splice),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "splice_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[splice {model_family}]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if dumped:
        print(f"\n========== DECODED SAMPLES ({model_family}, showing {len(dumped)}) ==========", flush=True)
        for sid, sc, txt in dumped:
            print(f"\n--- {sid} [{sc}] ---", flush=True)
            print(txt, flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & Splice b1_gui_narration_pack_v1 using teacher-model high")
    ap.add_argument("--mode", choices=["prepare", "generate", "splice", "pilot"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--pilot-n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--model-family", choices=["qwen3_5", "qwen4", "both"], default="both")
    ap.add_argument("--dst-root-4b", type=Path, default=DST_ROOT_4B)
    ap.add_argument("--dst-root-q4", type=Path, default=DST_ROOT_Q4)
    ap.add_argument("--generated-jsonl", type=Path, default=None)
    ap.add_argument("--dump-decoded", type=int, default=5)
    ap.add_argument("--n-batch0", type=int, default=1000)
    ap.add_argument("--n-recovery", type=int, default=750)
    ap.add_argument("--n-composite", type=int, default=900)
    ap.add_argument("--n-chitchat-init", type=int, default=180)
    ap.add_argument("--n-chitchat-mid", type=int, default=145)
    ap.add_argument("--n-refusal-init", type=int, default=180)
    ap.add_argument("--n-refusal-mid", type=int, default=145)
    args = ap.parse_args()

    cand_path = args.work_dir / "candidates.jsonl"

    if args.mode == "prepare":
        build_candidates(
            cand_path,
            n_batch0=args.n_batch0,
            n_recovery=args.n_recovery,
            n_composite=args.n_composite,
            n_chitchat_init=args.n_chitchat_init,
            n_chitchat_mid=args.n_chitchat_mid,
            n_refusal_init=args.n_refusal_init,
            n_refusal_mid=args.n_refusal_mid,
        )
        return

    if args.mode == "pilot":
        pilot_dir = args.work_dir / "pilot_dry_run"
        pilot_dir.mkdir(parents=True, exist_ok=True)
        if not cand_path.exists():
            cands = build_candidates(
                cand_path,
                n_batch0=args.n_batch0,
                n_recovery=args.n_recovery,
                n_composite=args.n_composite,
                n_chitchat_init=args.n_chitchat_init,
                n_chitchat_mid=args.n_chitchat_mid,
                n_refusal_init=args.n_refusal_init,
                n_refusal_mid=args.n_refusal_mid,
            )
        else:
            cands = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        pilot_cands = select_diverse_pilot(cands, n=args.pilot_n)
        (pilot_dir / "pilot_candidates.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in pilot_cands) + "\n", encoding="utf-8"
        )
        gen_jsonl = pilot_dir / "pilot_generated.jsonl"
        passed_rows, gen_stats = run_generate(pilot_cands, gen_jsonl, pilot_dir, workers=min(args.workers, args.pilot_n), overwrite=True)

        sum_4b = splice_for_family(passed_rows, model_family="qwen3_5", dst_root=pilot_dir / "cache_4b", dump_decoded=args.dump_decoded)
        sum_q4 = splice_for_family(passed_rows, model_family="qwen4", dst_root=pilot_dir / "cache_q4", dump_decoded=args.dump_decoded)

        proj_full = len(cands)
        avg_tok_4b = sum_4b["total_tokens"] / max(sum_4b["total_samples"], 1)
        avg_tok_q4 = sum_q4["total_tokens"] / max(sum_q4["total_samples"], 1)
        proj = {
            "pilot_gen_stats": gen_stats,
            "pilot_4b": sum_4b,
            "pilot_q4": sum_q4,
            "full_run_projection": {
                "target_episodes": proj_full,
                "est_4b_tokens_B": round((avg_tok_4b * proj_full) / 1e9, 4),
                "est_q4_tokens_B": round((avg_tok_q4 * proj_full) / 1e9, 4),
                "est_wall_min_at_pilot_rate": round(proj_full / max(gen_stats["eps_per_min"], 0.1), 1),
                "est_cost_usd": round(gen_stats["estimated_cost_usd"] * (proj_full / max(args.pilot_n, 1)), 2),
            },
        }
        (pilot_dir / "pilot_report.json").write_text(json.dumps(proj, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n[PILOT PROJECTION]", json.dumps(proj["full_run_projection"], indent=2, ensure_ascii=False), flush=True)
        return

    if args.mode == "generate":
        if args.merge_only:
            rows: List[Dict[str, Any]] = []
            for k in range(args.num_shards):
                sp = args.work_dir / f"generated_shard{k}.jsonl"
                if sp.exists():
                    rows.extend(json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip())
            best: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                eid = r["episode_id"]
                if eid not in best or (r.get("quality_passed") and not best[eid].get("quality_passed")):
                    best[eid] = r
            passed = [best[k] for k in sorted(best) if best[k].get("quality_passed")]
            out_all = args.work_dir / "generated_all.jsonl"
            out_all.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in passed) + "\n", encoding="utf-8")
            summ = {
                "total_passed": len(passed),
                "by_scenario": dict(Counter(r["scenario_type"] for r in passed)),
                "by_lang": dict(Counter(r["lang"] for r in passed)),
                "out_jsonl": str(out_all),
            }
            (args.work_dir / "generation_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
            print("[generate MERGE]", json.dumps(summ, indent=2, ensure_ascii=False), flush=True)
            return

        if not cand_path.exists():
            cands = build_candidates(
                cand_path,
                n_batch0=args.n_batch0,
                n_recovery=args.n_recovery,
                n_composite=args.n_composite,
                n_chitchat_init=args.n_chitchat_init,
                n_chitchat_mid=args.n_chitchat_mid,
                n_refusal_init=args.n_refusal_init,
                n_refusal_mid=args.n_refusal_mid,
            )
        else:
            cands = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        shard_cands = [c for idx, c in enumerate(cands) if idx % args.num_shards == args.shard_id]
        out_jsonl = args.work_dir / (f"generated_shard{args.shard_id}.jsonl" if args.num_shards > 1 else "generated_all.jsonl")
        run_generate(shard_cands, out_jsonl, args.work_dir / "costs", workers=args.workers, overwrite=False)
        return

    if args.mode == "splice":
        gen_p = args.generated_jsonl or (args.work_dir / "generated_all.jsonl")
        rows = [json.loads(l) for l in gen_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.model_family in ("qwen3_5", "both"):
            splice_for_family(rows, model_family="qwen3_5", dst_root=args.dst_root_4b, dump_decoded=args.dump_decoded)
        if args.model_family in ("qwen4", "both"):
            splice_for_family(rows, model_family="qwen4", dst_root=args.dst_root_q4, dump_decoded=args.dump_decoded)


if __name__ == "__main__":
    main()
