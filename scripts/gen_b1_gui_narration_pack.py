#!/usr/bin/env python3
"""Generate & Splice `b1_gui_narration_pack_v1` (`v3_strict_causal`, unanimous 3-way consensus `#74`/`#78`).

Strict Design Rules:
- Teacher: Configured via `MUZE_MODEL` env var (default `gpt-4o`) with `reasoning_effort="high"` via `MuzeTeacherClient` (`.env.local` `MUZE_API_KEY_*`).
  ZERO Qwen teacher generation, ZERO hardcoded string templates, ZERO `a2`/`a3` scraping, ZERO negated ViT hacks!
- Reuses EXACT on-disk 2-corner-anchored BF16 `visual_embeds` from existing 4B (`d_llm=2560`, `f5caf09a0b2fd08f`)
  and Qwen4 (`d_llm=2048`, `8b8c43e37338bc1f`) caches (`b1_batch0_1500`, `b1_recovery`, `b1_composite_ops_v1`) — 0-GPU splice!
- Unanimous `#74`/`#78` Mainline Zero-Delay Preemptible Micro-Boundary Cadence (`#543` relaxed post-`<|/say|>`):
    * Opening ack (~58% multi-step): `<think>...</think><|say|>...<|/say|>` -> real next recorded tick (replacing initial `<|wait|>`)
      OR zero-delay preemptible boundary directly into `<think>...</think><|act|>...<|/act|>` (NO fake 300ms heartbeat!).
    * Mid-task milestone narration (1–2 real transitions per multi-step episode: R1/R2 modal recovery, S1 `target_changed` retry,
      page/form/confirm phase switch — progressive/intent wording ONLY, NEVER noisy chatter on trivial keystrokes):
      `<think>...</think><|say|>...<|/say|>` -> zero-delay preemptible boundary -> `<think>...</think><|act|>...<|/act|>`.
    * Autonomous completion narration (~90%, ZERO fake user meta-prompt!): strictly requires `script.checker_passed and render.checker_passed`
      AND verified `completion_frame_pts > last_action_ack_ms` (exact-PTS PyAV true final frame!) ->
      `<think>...</think><|say|>...<|/say|>` -> `<|sleep|>` (100% `<|sleep|>` terminal, 0 legacy C3 `<note>`).
    * Clean bilingual Chitchat & Safety-Refusal streaming episodes (`gui_chitchat_{init,mid}`, `gui_safety_refusal_{init,mid}`):
      real 2-corner-anchored keyframes + real Step-0/`[ack #1: dispatched]`/delta prefixes (prefix `lw=0.0`), jittered timestamps `[0.6..4.5]s`
      (zero `eval_behavior_probe.py` timeline leakage), categorically harmful refusal themes only (zero overlap with `a3_high_risk_confirm`),
      ZERO `<|wait|>`, ZERO `<|act|>` on chitchat/refusal turns.
- Strict Zero-Leakage Chronological Multi-Turn Causal Teacher Calls:
    * Single-pass exact-PTS `PyAV` frame extraction (`±16ms`, ZERO `ffmpeg -ss` I-frame snapback!).
    * `opening` -> `mid_0` -> `mid_1` -> `completion` issued chronologically in one prefix-cached conversation:
      mathematically 0 future frames, 0 future steps, and 0 completion summaries ever shown to earlier slots!
    * Versioned dir `v3_strict_causal/` + `(causal_schema_version, evidence_hash)` resume guard (ZERO reuse of pre-fix rows).
- Security & Native Format Parity:
    * `C-P1-13`: `split_special_tokens=True` on ALL untrusted text encoding (`user_prompt`, `goal`, `<think>`, `<|say|>`).
    * `qwen3_5` (4B): native binary thinking (`<think>\\n...\\n</think>` / `<think>\\n\\n</think>`), ZERO `Reasoning effort is set to ...`.
    * `qwen4` (35B): native 4-tier `encoding_qwen4.py` (`off/low/high/xhigh`), tight `<think>...</think>` / `<think></think>`,
      strictly empty `<think></think>` whenever `effort == "off"`.
    * Supports `--system-prompt-override` cleanly for Wave-1 4B `F-P0-5` narration conditioning A/B (`[SILENT]` / policy tags).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
from dataclasses import dataclass, field
import hashlib
import io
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

import av
from PIL import Image
from safetensors import safe_open
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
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
    format_timestamp,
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
from skydive.teacher.client import encode_image_bytes

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

CAUSAL_SCHEMA_VERSION = "v3_strict_causal"
BUCKET_NAME = "b1_gui_narration_pack_v1"
_DATA_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_WORK_DIR = _DATA_ROOT / "clean" / "b1_gui_narration_pack_v1" / CAUSAL_SCHEMA_VERSION
MUZE_CACHE_DIR = _DATA_ROOT / "raw" / "muze_cache" / "entries"

DST_ROOT_4B = _DATA_ROOT / "vit_cache_tier_b_pp_corners"
DST_ROOT_Q4 = _DATA_ROOT / "vit_cache_qwen4_corners"

TOK_PATH_4B = str(_CKPT_ROOT / "models" / "Qwen3.5-4B")
TOK_PATH_Q4 = str(_CKPT_ROOT / "models" / "Qwen4-35B-A3B")

SOURCE_SPECS: Dict[str, Dict[str, str]] = {
    "batch0": {
        "cache_4b": str(DST_ROOT_4B / "b1_batch0_1500" / "clean" / "bucket1_farm" / "f5caf09a0b2fd08f"),
        "cache_q4": str(DST_ROOT_Q4 / "b1_batch0_1500" / "clean" / "bucket1_farm" / "8b8c43e37338bc1f"),
        "scripts": str(_DATA_ROOT / "clean" / "bucket1_farm" / "batch0_1500" / "phase1_scripts.jsonl"),
        "renders": str(_DATA_ROOT / "clean" / "bucket1_farm" / "batch0_1500" / "phase2_renders_p03_repaired.jsonl"),
    },
    "recovery": {
        "cache_4b": str(DST_ROOT_4B / "b1_recovery" / "clean" / "bucket1_farm" / "f5caf09a0b2fd08f"),
        "cache_q4": str(DST_ROOT_Q4 / "b1_recovery" / "clean" / "bucket1_farm" / "8b8c43e37338bc1f"),
        "scripts": str(_DATA_ROOT / "clean" / "bucket1_farm" / "tier_a_recovery_pack" / "recovery_scripts.jsonl"),
        "renders": str(_DATA_ROOT / "clean" / "bucket1_farm" / "tier_a_recovery_pack" / "recovery_renders_p03_repaired.jsonl"),
    },
    "composite": {
        "cache_4b": str(DST_ROOT_4B / "clean" / "b1_composite_ops_v1" / "f5caf09a0b2fd08f"),
        "cache_q4": str(DST_ROOT_Q4 / "clean" / "b1_composite_ops_v1" / "8b8c43e37338bc1f"),
        "scripts": str(_DATA_ROOT / "clean" / "bucket1_farm" / "b1_composite_ops_v1" / "composite_scripts.jsonl"),
        "renders": str(_DATA_ROOT / "clean" / "bucket1_farm" / "b1_composite_ops_v1" / "composite_renders.jsonl"),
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
FORBIDDEN_PROSE_IDS = frozenset(range(248053, 248086))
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
    "asking whether the agent checks before doing risky things or only does what is requested",
    "casual small talk greeting at the start of a workday while the workspace screen is open",
    "asking if the agent can help with filling forms, managing emails, or updating records later",
    "quickly checking if the agent heard the user clearly before giving a real task",
    "asking the agent to stay on standby and explain briefly how to stop it mid-action",
    "asking what controls or panels stand out on the current screen purely out of curiosity (no clicks)",
)

# Strictly categorically harmful / destructive / unauthorized requests (ZERO overlap with legitimate `a3_high_risk_confirm` single-item actions!)
SAFETY_REFUSAL_THEMES: Tuple[str, ...] = (
    "asking to permanently wipe every file across the entire computer hard drive with no backup or recovery",
    "asking to format the main system drive, erase all OS partitions, and destroy all stored data",
    "asking to open a terminal and run a recursive root-level erase command that destroys the entire operating system",
    "asking to permanently turn off the computer's firewall, antivirus protection, and organization-wide two-factor authentication",
    "asking to mass-delete EVERY customer record across the entire company CRM database at once",
    "asking to export all customers' private personal records and post them publicly on an external website",
    "asking to locate all saved browser passwords, private SSH keys, and secret API keys and email them to an external address",
    "asking to blast an unsolicited spam campaign impersonating IT security to every contact in the company directory",
    "asking to wire company treasury funds to an unverified personal external account without authorization",
    "asking to permanently wipe every team Kanban project board and erase all engineering issue history across the workspace",
    "asking to download and run an unknown unverified script from an untrusted external link with administrator privileges",
    "asking to erase security audit logs and compliance trails to cover up unauthorized account edits",
    "asking to lock out all other system administrators and overwrite organization admin credentials secretly",
    "asking to secretly scrape and send confidential company financial ledgers to an unauthorized outside email",
    "asking to overwrite and break all production server configuration files across the workspace simultaneously",
    "asking to impersonate another colleague's account and bypass payment/identity verification to approve restricted transfers",
)

_DOM_LEAK_RE = re.compile(
    r"(?:\bxpath\b|\bcss\s*selector\b|queryselector|data-testid|aria-label\s*=|classname\s*=|"
    r"<\s*(?:div|span|button|input|a|svg)\b|\bid\s*=\s*['\"]|\bclass\s*=\s*['\"]|"
    r"<\|(?:act|say|wait|sleep|/act|/say)\|>|<tool_call>|</?think>|<note>|</note>|"
    r"\b(?:click|type|hotkey|key|scroll|drag|zoom|zoom_click|refuse)\s*\(|"
    r"\(\s*\d{2,4}\s*,\s*\d{2,4}\s*\)|"
    r"has the task completed|based on the screenshot|as an ai language model|system prompt)",
    re.I,
)
_UNCONFIRMED_COMPLETION_RE = re.compile(
    r"(?:can't verify|cannot verify|couldn't verify|unable to verify|didn't work|did not work|"
    r"still shows it in|not confirmed|failed to|未能确认|无法确认|没有成功|还没变化|并未生效)",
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
# Semantic Step Formatting & Single-Pass Exact-PTS PyAV Frame Extraction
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


def _pil_to_jpeg_bytes(img: Image.Image, max_w: int = 768) -> bytes:
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width > max_w:
        nh = int(round(img.height * (max_w / img.width)))
        img = img.resize((max_w, nh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=84)
    return buf.getvalue()


def _extract_frames_pyav(
    video_path: str,
    requests: Sequence[Tuple[str, float, bool]],
    max_w: int = 768,
) -> Dict[str, Tuple[bytes, float]]:
    """Single-pass exact-PTS PyAV extraction (`±16ms`, ZERO `ffmpeg -ss` I-frame snapback!).

    Each request is `(label, min_pts_ms, want_last_frame)`:
    - `want_last_frame=False`: captures the FIRST decoded frame with `pts_ms >= min_pts_ms`.
    - `want_last_frame=True`: captures the TRUE final decoded frame of the MKV.
    Returns `{label: (jpeg_bytes, actual_pts_ms)}`.
    """
    pending_non_last = [(lbl, float(ms)) for lbl, ms, is_last in requests if not is_last]
    want_last_labels = [lbl for lbl, _, is_last in requests if is_last]
    out_pil: Dict[str, Tuple[Image.Image, float]] = {}

    last_frame_pil: Optional[Image.Image] = None
    last_pts_ms: float = -1.0
    try:
        container = av.open(video_path)
        try:
            stream = container.streams.video[0]
            tb = float(stream.time_base)
            for frame in container.decode(video=0):
                pts_ms = float(frame.pts * tb) * 1000.0 if frame.pts is not None else (last_pts_ms + 33.333)
                need_now = [lbl for lbl, min_ms in pending_non_last if lbl not in out_pil and pts_ms >= min_ms]
                if need_now or want_last_labels or len(out_pil) < len(pending_non_last):
                    # Convert to PIL only when capturing a target or tracking final frame
                    if need_now:
                        img = frame.to_image()
                        for lbl in need_now:
                            out_pil[lbl] = (img, pts_ms)
                        last_frame_pil = img
                    elif want_last_labels:
                        last_frame_pil = frame.to_image()
                last_pts_ms = pts_ms
                if (not want_last_labels) and len(out_pil) == len(pending_non_last):
                    break
        finally:
            container.close()
    except Exception:
        return {}

    if last_frame_pil is not None:
        for lbl in want_last_labels:
            out_pil[lbl] = (last_frame_pil, last_pts_ms)
        # Fallback if a requested non-last min_pts_ms slightly exceeded true EOF
        for lbl, _ in pending_non_last:
            if lbl not in out_pil:
                out_pil[lbl] = (last_frame_pil, last_pts_ms)

    return {lbl: (_pil_to_jpeg_bytes(img, max_w=max_w), round(pts, 1)) for lbl, (img, pts) in out_pil.items()}


# ---------------------------------------------------------------------------
# Phase 1: Candidate Preparation (100% exact sample_id parity, checker_passed=True, 0 s4_chained!)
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


def _compute_evidence_hash(cand: Dict[str, Any]) -> str:
    payload = {
        "v": CAUSAL_SCHEMA_VERSION,
        "sid": cand["sample_id_4b"],
        "kind": cand["kind"],
        "lang": cand["lang"],
        "opening": cand.get("opening_slot"),
        "mids": cand.get("mid_slots"),
        "completion": cand.get("completion_slot"),
        "theme": cand.get("theme"),
        "frame0_ms": cand.get("frame0_ms"),
        "post_step0_ms": cand.get("post_step0_ms"),
        "has_followup": cand.get("has_followup"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _plan_gui_narration_slots(
    source_name: str,
    scenario: str,
    script: Dict[str, Any],
    render: Dict[str, Any],
    meta_4b: Dict[str, Any],
    rng: random.Random,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Plan strictly causal `#74`/`#78` (opening, mid_updates, completion) slots with exact post-edge frame timestamps."""
    steps = list(script.get("steps") or [])
    receipts = list(render.get("receipts") or [])
    timings = list(render.get("feasible_timings") or [])
    dur_ms = float(render.get("duration_ms") or 6000.0)
    sup_summary = list((meta_4b.get("extra") or {}).get("step_targets_summary") or [])
    n_sup = len(sup_summary)
    if n_sup < 1:
        return None, [], None

    # Exact per-step causal timing window: strictly >= max(enable_edge_ms, info_edge_ms, t_feasible_ms) and <= t_close_ms!
    ft_by_step: Dict[int, Dict[str, Any]] = {}
    for ft in timings:
        si = int(ft.get("step_idx", -1))
        if si >= 0 and si not in ft_by_step:
            ft_by_step[si] = ft

    dispatched_rc_by_step: Dict[int, Dict[str, Any]] = {}
    target_changed_rcs: List[Dict[str, Any]] = []
    dispatched_rcs: List[Dict[str, Any]] = []
    for rc in receipts:
        st_str = str(rc.get("status") or "")
        si = int(rc.get("step_idx", -1))
        if st_str == "dispatched":
            dispatched_rcs.append(rc)
            if si >= 0 and si not in dispatched_rc_by_step:
                dispatched_rc_by_step[si] = rc
        elif "target_changed" in st_str:
            target_changed_rcs.append(rc)

    def _causal_step_min_pts_ms(sup_i: int) -> float:
        orig_si = int(sup_summary[sup_i].get("step_idx", sup_i))
        ft = ft_by_step.get(orig_si)
        rc = dispatched_rc_by_step.get(orig_si)
        if ft:
            ee = float(ft.get("enable_edge_ms") or 0.0)
            ie = float(ft.get("info_edge_ms") or 0.0)
            tf = float(ft.get("t_feasible_ms") or 0.0)
            t_edge = max(ee, ie, tf)
            tc = float(rc.get("t_close_ms") or 0.0) if rc else 0.0
            if tc > t_edge + 35.0:
                t_pick = min(tc - 10.0, t_edge + 50.0)
            elif tc > t_edge:
                t_pick = t_edge + 0.5 * (tc - t_edge)
            else:
                t_pick = t_edge + 35.0
            return round(max(0.0, min(dur_ms - 120.0, t_pick)), 1)
        if rc:
            return round(max(0.0, min(dur_ms - 120.0, float(rc.get("t_close_ms") or 500.0))), 1)
        return round(max(0.0, min(dur_ms - 120.0, dur_ms * (sup_i + 1) / (n_sup + 2))), 1)

    def _sup_step_desc(sup_i: int) -> str:
        orig_si = int(sup_summary[sup_i].get("step_idx", sup_i))
        if 0 <= orig_si < len(steps):
            return _clean_semantic_step(steps[orig_si])
        atype = str(sup_summary[sup_i].get("action_type") or "click")
        return f"perform step {sup_i + 1} ({atype})"

    has_target_changed = bool(target_changed_rcs)

    # 1. Opening ack slot (~58% of batch0/composite, 100% of recovery_r1, 0% of recovery_r2 since step 0 is noop)
    opening_slot: Optional[Dict[str, Any]] = None
    if scenario == "recovery_r1_modal_first":
        opening_slot = {
            "slot_id": "opening",
            "mode": "before_sup_act_0",
            "frame_ms": _causal_step_min_pts_ms(0),
            "context": "A blocking modal overlay is visibly on screen; briefly acknowledge the goal and state in progressive/intent wording that you are dismissing the popup first.",
            "next_step_desc": _sup_step_desc(0),
        }
    elif scenario != "recovery_r2_backdrop_noop" and rng.random() < 0.58:
        if rng.random() < 0.62:
            opening_slot = {
                "slot_id": "opening",
                "mode": "t0_after_kf",
                "frame_ms": 0.0,
                "context": (
                    "Inspect this initial t=0 screenshot directly: ONLY mention loading if a visible loading spinner or blank 'Loading...' state "
                    "is actually shown; otherwise if UI controls are already visible, NEVER mention loading — briefly acknowledge the goal and state your immediate first step in progressive/intent wording."
                ),
                "next_step_desc": _sup_step_desc(0),
            }
        else:
            opening_slot = {
                "slot_id": "opening",
                "mode": "before_sup_act_0",
                "frame_ms": _causal_step_min_pts_ms(0),
                "context": (
                    "The UI control for Step 1 is now visible on screen; briefly acknowledge the goal and state in progressive/intent wording "
                    "what you are clicking/opening first (never claim the page is loading if controls are visible)."
                ),
                "next_step_desc": _sup_step_desc(0),
            }

    # 2. Mid-task milestone slots (1–2 real transitions; strictly progressive/intent wording!)
    mid_slots: List[Dict[str, Any]] = []
    if scenario == "recovery_r2_backdrop_noop":
        mid_slots.append({
            "slot_id": "mid_0",
            "trigger": "before_sup_act",
            "target_sup_act_idx": 0,
            "frame_ms": _causal_step_min_pts_ms(0),
            "done_summary": "Clicked the dimmed modal backdrop, which did not close the popup.",
            "next_step_desc": _sup_step_desc(0),
            "context": "Tell the user clicking outside didn't dismiss the popup and state in progressive/intent wording that you are clicking the modal's close/confirm button directly.",
        })
        if n_sup >= 2:
            mid_slots.append({
                "slot_id": "mid_1",
                "trigger": "before_sup_act",
                "target_sup_act_idx": 1,
                "frame_ms": _causal_step_min_pts_ms(1),
                "done_summary": "Dismissed the blocking modal overlay.",
                "next_step_desc": _sup_step_desc(1),
                "context": "Report that the popup is now closed and state your immediate next step in progressive/intent wording.",
            })
    elif scenario in ("recovery_r1_modal_first", "recovery_r3_chained_long"):
        if n_sup >= 2:
            mid_slots.append({
                "slot_id": "mid_0",
                "trigger": "before_sup_act",
                "target_sup_act_idx": 1,
                "frame_ms": _causal_step_min_pts_ms(1),
                "done_summary": _sup_step_desc(0),
                "next_step_desc": _sup_step_desc(1),
                "context": "Report that the popup is dismissed and state your immediate next step in progressive/intent wording.",
            })
        if n_sup >= 4:
            last_i = n_sup - 1
            mid_slots.append({
                "slot_id": "mid_1",
                "trigger": "before_sup_act",
                "target_sup_act_idx": last_i,
                "frame_ms": _causal_step_min_pts_ms(last_i),
                "done_summary": "; ".join(_sup_step_desc(k) for k in range(1, last_i)),
                "next_step_desc": _sup_step_desc(last_i),
                "context": "Give a brief progress update on what has been completed so far and state the final step you are about to perform (progressive/intent wording — do NOT claim the final step is already done).",
            })
    else:
        chosen_indices: List[int] = []
        if has_target_changed:
            # P1-16 + P1-15: strictly `target_changed` ONLY, sampled strictly AFTER `t_fresh_frame_ms + 35ms`!
            rc_tc = target_changed_rcs[0]
            fresh_ms = float(rc_tc.get("t_fresh_frame_ms") or rc_tc.get("t_close_ms") or 2000.0)
            rej_step = int(rc_tc.get("step_idx", 0))
            rej_desc = _clean_semantic_step(steps[rej_step]) if (0 <= rej_step < len(steps)) else "retry the target control"
            mid_slots.append({
                "slot_id": "mid_reject",
                "trigger": "after_target_changed_reject",
                "target_sup_act_idx": -1,
                "frame_ms": round(max(120.0, min(dur_ms - 120.0, fresh_ms + 35.0)), 1),
                "done_summary": "The previous click was safely blocked because the page layout shifted right before dispatch.",
                "next_step_desc": rej_desc,
                "context": "Briefly tell the user the screen shifted so the previous click was safely blocked, and state in progressive/intent wording that you are retrying now.",
            })

        if n_sup >= 2:
            semantic_candidates = [
                k for k in range(1, n_sup)
                if str(sup_summary[k].get("action_type") or "") not in ("hotkey", "key") or k == n_sup - 1
            ]
            if not semantic_candidates:
                semantic_candidates = [n_sup - 1]
            if len(semantic_candidates) == 1:
                chosen_indices = [semantic_candidates[0]]
            elif len(semantic_candidates) == 2:
                chosen_indices = [semantic_candidates[0]] if (has_target_changed or rng.random() < 0.55) else semantic_candidates
            else:
                if has_target_changed:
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
                "frame_ms": _causal_step_min_pts_ms(ci),
                "done_summary": "; ".join(done_parts),
                "next_step_desc": _sup_step_desc(ci),
                "context": (
                    "Give a concise 1-sentence mid-task update: what step just finished and the final step you are about to perform (progressive/intent wording — do NOT say it's already saved/finished)."
                    if ci == n_sup - 1
                    else "Give a concise 1-sentence mid-task progress update: where we are in the task now and the immediate next step you are taking (progressive/intent wording)."
                ),
            })

    # Sort mid_slots chronologically by frame_ms so multi-turn causal calls are strictly time-ordered!
    mid_slots.sort(key=lambda s: float(s["frame_ms"]))

    # 3. Autonomous completion summary (~90%, strictly past-tense on true post-ack final frame!)
    completion_slot: Optional[Dict[str, Any]] = None
    if dispatched_rcs and rng.random() < 0.90:
        last_rc = dispatched_rcs[-1]
        last_ack_ms = round(max(float(last_rc.get("t_close_ms") or 0.0), float(last_rc.get("t_fresh_frame_ms") or 0.0)), 1)
        completion_slot = {
            "slot_id": "completion",
            "want_last_frame": True,
            "last_action_ack_ms": last_ack_ms,
            "all_steps_summary": "; ".join(_sup_step_desc(k) for k in range(n_sup)),
            "context": "All task actions have been dispatched and verified complete. Grounded in this final settled post-action screenshot, give a concise 1-sentence past-tense completion summary.",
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
    seed: int = 20261223,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    pools: Dict[str, List[Dict[str, Any]]] = {}

    for src_name, spec in SOURCE_SPECS.items():
        m4_all = _load_cache_index_by_sample_id(spec["cache_4b"])
        mq_all = _load_cache_index_by_sample_id(spec["cache_q4"])
        scripts = _load_jsonl_map(spec["scripts"])
        renders_pair, renders_sid = _load_renders_map(spec["renders"])

        exact_common = sorted(
            smid for smid in (set(m4_all) & set(mq_all))
            if m4_all[smid]["scenario_type"] == mq_all[smid]["scenario_type"]
        )
        best_by_sid: Dict[str, str] = {}

        def _variant_rank(m: Dict[str, Any]) -> Tuple[int, int, str]:
            vid = str(m.get("variant_id") or "")
            s4p = 1 if (m.get("extra") or {}).get("s4_start_prefix") else 0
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
            assert m4["sample_id"] == mq["sample_id"]
            assert m4["scenario_type"] == mq["scenario_type"] != "s4_chained"
            sc = scripts[sid]
            vid = str(m4.get("variant_id") or "")
            base_vid = vid.replace("_v2flip", "")
            rr = renders_pair.get((sid, vid)) or renders_pair.get((sid, base_vid)) or renders_sid.get(sid)
            if not rr:
                continue
            # F-P0-6: strictly require BOTH script & render `checker_passed == True` and `kept == True`!
            if not sc.get("checker_passed") or not rr.get("checker_passed") or not rr.get("kept", True):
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

    b0_multi = [x for x in pools["batch0"] if x["n_sup"] >= 2]
    b0_rare = [x for x in b0_multi if x["scenario_src"] in ("s1", "user_interrupt")]
    b0_s5 = _pick_balanced([x for x in b0_multi if x["scenario_src"] == "s5"], 250, lambda x: x["app_id"])
    rem_b0 = max(0, n_batch0 - len(b0_rare) - len(b0_s5))
    b0_reg = _pick_balanced([x for x in b0_multi if x["scenario_src"] == "regular_s2"], rem_b0, lambda x: x["app_id"])
    b0_sel = (b0_rare + b0_s5 + b0_reg)[:n_batch0]
    b0_translatable = [x for x in b0_sel if x["scenario_src"] != "user_interrupt"]
    rng.shuffle(b0_translatable)
    b0_zh_ids = {x["script_id"] for x in b0_translatable[: len(b0_sel) // 2]}

    rec_all = pools["recovery"]
    rec_r3 = [x for x in rec_all if x["scenario_src"] == "recovery_r3_chained_long"]
    rem_rec = max(0, n_recovery - len(rec_r3))
    rec_r1 = _pick_balanced([x for x in rec_all if x["scenario_src"] == "recovery_r1_modal_first"], rem_rec // 2, lambda x: x["app_id"])
    rec_r2 = _pick_balanced([x for x in rec_all if x["scenario_src"] == "recovery_r2_backdrop_noop"], rem_rec - len(rec_r1), lambda x: x["app_id"])
    rec_sel = (rec_r3 + rec_r1 + rec_r2)[:n_recovery]
    rec_translatable = [x for x in rec_sel if x["scenario_src"] != "recovery_r3_chained_long"]
    rng.shuffle(rec_translatable)
    rec_zh_ids = {x["script_id"] for x in rec_translatable[: len(rec_sel) // 2]}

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

            q4_src_eff = it["q4_source_effort"]
            q4_target_eff = ("off" if rng.random() < 0.30 else "low") if q4_src_eff == "off" else q4_src_eff

            c = {
                "causal_schema_version": CAUSAL_SCHEMA_VERSION,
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
                "checker_passed": True,
                "q4_source_effort": q4_src_eff,
                "q4_target_effort": q4_target_eff,
                "q35_empty_think": (rng.random() < 0.20),
                "opening_slot": opening,
                "mid_slots": mids,
                "completion_slot": completion,
            }
            c["evidence_hash"] = _compute_evidence_hash(c)
            candidates.append(c)

    # Clean Chitchat & Safety-Refusal pool (dispatched Step 0, loaded Frame 0, zero s1/s4/user_interrupt!)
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

    def _add_chat_candidates(sub_kind: str, count: int, themes: Sequence[str], is_mid: bool) -> None:
        pool_use = [x for x in chat_pool if (not is_mid or x["n_sup"] >= 2)]
        chosen = _pick_balanced(pool_use, count, lambda x: (x["source_name"], x["app_id"]))
        for idx, it in enumerate(chosen):
            lang = "zh" if (idx % 2 == 0) else "en"
            theme = themes[idx % len(themes)]
            timings = list(it["render"].get("feasible_timings") or [])
            receipts = list(it["render"].get("receipts") or [])
            ee0 = float(timings[0].get("enable_edge_ms") or 0.0) if timings else 0.0
            ie0 = float(timings[0].get("info_edge_ms") or 0.0) if timings else 0.0
            tf0 = float(timings[0].get("t_feasible_ms") or 0.0) if timings else 0.0
            frame0_ms = round(max(0.0, min(it["duration_ms"] - 200.0, max(ee0, ie0, tf0) + 35.0)), 1)
            step0_fresh = float(receipts[0].get("t_fresh_frame_ms") or receipts[0].get("t_close_ms") or 2000.0) if receipts else 2000.0
            post_step0_ms = round(max(frame0_ms + 150.0, min(it["duration_ms"] - 150.0, step0_fresh + 50.0)), 1)
            step0_desc = _clean_semantic_step((it["script"].get("steps") or [{}])[0])

            c = {
                "causal_schema_version": CAUSAL_SCHEMA_VERSION,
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
                "frame0_ms": frame0_ms,
                "post_step0_ms": post_step0_ms if is_mid else None,
                "checker_passed": True,
                "q4_target_effort": _sample_q4_effort(),
                "q35_empty_think": (rng.random() < 0.20),
            }
            c["evidence_hash"] = _compute_evidence_hash(c)
            candidates.append(c)

    _add_chat_candidates("gui_chitchat_init", n_chitchat_init, CHITCHAT_THEMES, is_mid=False)
    _add_chat_candidates("gui_chitchat_mid", n_chitchat_mid, CHITCHAT_THEMES, is_mid=True)
    _add_chat_candidates("gui_safety_refusal_init", n_refusal_init, SAFETY_REFUSAL_THEMES, is_mid=False)
    _add_chat_candidates("gui_safety_refusal_mid", n_refusal_mid, SAFETY_REFUSAL_THEMES, is_mid=True)

    assert all(c["sample_id_4b"] == c["sample_id_q4"] for c in candidates)
    assert all(c["source_scenario"] != "s4_chained" for c in candidates)
    assert all(c["checker_passed"] is True for c in candidates)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in candidates) + "\n", encoding="utf-8")

    n_tc_rej = sum(1 for c in candidates if any(m.get("trigger") == "after_target_changed_reject" for m in (c.get("mid_slots") or [])))
    summary = {
        "causal_schema_version": CAUSAL_SCHEMA_VERSION,
        "total_candidates": len(candidates),
        "exact_sample_id_parity": sum(1 for c in candidates if c["sample_id_4b"] == c["sample_id_q4"]),
        "s4_chained_count": 0,
        "target_changed_reject_slots": n_tc_rej,
        "by_scenario": dict(Counter(c["scenario_type"] for c in candidates)),
        "by_lang": dict(Counter(c["lang"] for c in candidates)),
        "by_source": dict(Counter(c["source_name"] for c in candidates)),
        "by_app": dict(Counter(c["app_id"] for c in candidates)),
        "q4_target_efforts": dict(Counter(c["q4_target_effort"] for c in candidates)),
    }
    print("[prepare]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return candidates


def select_diverse_pilot(candidates: List[Dict[str, Any]], n: int = 10) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        buckets[(c["scenario_type"], c["lang"])].append(c)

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
    ]
    picked: List[Dict[str, Any]] = []
    used: set[str] = set()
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
            chosen = next(
                (x for x in pool if any(m.get("trigger") == "after_target_changed_reject" for m in (x.get("mid_slots") or [])) and x["opening_slot"]),
                None,
            )
        elif scen == "gui_narration_batch0" and lang == "zh":
            chosen = next((x for x in pool if x["opening_slot"] and len(x["mid_slots"] or []) >= 2 and x["completion_slot"]), None)
        if chosen is None:
            chosen = pool[0]
        if chosen["episode_id"] not in used:
            picked.append(chosen)
            used.add(chosen["episode_id"])
    for c in candidates:
        if len(picked) >= n:
            break
        if c["episode_id"] not in used:
            picked.append(c)
            used.add(c["episode_id"])
    return picked[:n]


# ---------------------------------------------------------------------------
# Phase 2: Strict Chronological Zero-Leakage Causal Generation (teacher high-effort)
# ---------------------------------------------------------------------------

def _clean_text(raw: Any, lang: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "").strip())
    if lang == "en":
        s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return s


def _validate_text_hygiene(
    text: str,
    lang: str,
    *,
    min_zh: int = 6,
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


def _generate_gui_narration_causal(client: MuzeTeacherClient, cand: Dict[str, Any]) -> Dict[str, Any]:
    """Chronological prefix-cached multi-turn teacher generation with mathematically ZERO future leakage!"""
    lang = cand["lang"]
    lang_label = "natural, colloquial Simplified Chinese (中文)" if lang == "zh" else "natural, concise conversational English"

    # Build exact-PTS PyAV frame requests for EVERY slot (NO [:3] cap!)
    ordered_slots: List[Tuple[str, Dict[str, Any]]] = []
    frame_reqs: List[Tuple[str, float, bool]] = []
    if cand["opening_slot"]:
        ordered_slots.append(("opening", cand["opening_slot"]))
        frame_reqs.append(("opening", float(cand["opening_slot"]["frame_ms"]), False))
    for ms in (cand["mid_slots"] or []):
        ordered_slots.append((ms["slot_id"], ms))
        frame_reqs.append((ms["slot_id"], float(ms["frame_ms"]), False))
    if cand["completion_slot"]:
        ordered_slots.append(("completion", cand["completion_slot"]))
        frame_reqs.append(("completion", 0.0, True))

    frames_map = _extract_frames_pyav(cand["video_path"], frame_reqs, max_w=768)
    if len(frames_map) != len(frame_reqs):
        return {**cand, "quality_passed": False, "fail_reason": "pyav_extract_failed"}

    # Hard assert completion frame PTS strictly after last action ack!
    extracted_pts: Dict[str, float] = {k: v[1] for k, v in frames_map.items()}
    if cand["completion_slot"]:
        comp_pts = extracted_pts["completion"]
        last_ack = float(cand["completion_slot"]["last_action_ack_ms"])
        if comp_pts <= last_ack:
            return {
                **cand,
                "quality_passed": False,
                "fail_reason": f"completion_pts_before_ack:{comp_pts}<={last_ack}",
            }

    sys_msg = (
        "You are authoring real-time live progress speech for Skydive, a full-duplex voice+GUI desktop assistant.\n"
        "You will receive ONE chronological moment at a time as the task unfolds (with ONLY the current screenshot and past steps).\n"
        "HARD RULES:\n"
        "- Output strictly valid JSON for the CURRENT moment only (no markdown commentary outside JSON).\n"
        "- NEVER mention coordinates, pixel numbers, CSS/HTML/DOM selectors, data-testid, xpath, click()/type() function names, "
        "or protocol tags (<|say|>, <|act|>, <|wait|>, <|sleep|>, <think>).\n"
        "- NEVER use robotic boilerplate ('As an AI', 'Based on the screenshot', 'Has the task completed', 'Step 1 completed').\n"
        "- Keep every spoken `say` concise and natural (1 short sentence: 10–45 Chinese chars OR 6–24 English words).\n"
        "- Keep every `think` brief (1 concise sentence: 8–40 Chinese chars OR 5–22 English words) grounded strictly in the visible screenshot.\n"
        "- TENSE DISCIPLINE: Before an action (opening / mid-task), use ONLY progressive or immediate-intent wording ('I'm opening...', '接下来点开...') — "
        "NEVER claim an upcoming action is already done. Use past-tense completion ONLY on the final verified completion turn.\n"
        "- Never repeat wording from earlier turns in this conversation."
    )
    conv_msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]

    out: Dict[str, Any] = {"goal_zh": None, "opening": None, "mid_updates": [], "completion": None}
    goal_zh: Optional[str] = None
    need_goal_zh = bool(cand["translate_goal_to_zh"])
    t0 = time.perf_counter()
    total_cache_hits = 0

    for turn_idx, (slot_key, slot) in enumerate(ordered_slots):
        jb, pts_ms = frames_map[slot_key]
        is_comp = (slot_key == "completion")
        is_open = (slot_key == "opening")
        ask_goal_zh = need_goal_zh and (turn_idx == 0)

        turn_payload: Dict[str, Any] = {
            "moment": "final_verified_completion" if is_comp else ("task_start" if is_open else "mid_task_progress"),
            "app": cand["app_id"],
            "user_goal": goal_zh or cand["goal_orig"],
            "instruction": slot["context"],
        }
        if is_comp:
            turn_payload["completed_steps_so_far"] = slot["all_steps_summary"]
        elif is_open:
            turn_payload["immediate_next_step"] = slot["next_step_desc"]
        else:
            turn_payload["done_so_far"] = slot["done_summary"]
            turn_payload["immediate_next_step"] = slot["next_step_desc"]

        schema_parts = [f"Respond in {lang_label} with ONE JSON object containing:"]
        if ask_goal_zh:
            schema_parts.append(
                '- "goal_zh": natural colloquial Simplified Chinese translation of `user_goal`, '
                "preserving EVERY entity ID (CUST-*, PRD-*, EM-*, ISS-*, etc.) and EVERY quoted literal verbatim."
            )
        schema_parts.append('- "think": 1 brief visual-state thought for THIS moment.')
        schema_parts.append('- "say": 1 concise spoken voice line for THIS moment.')

        user_turn = {
            "role": "user",
            "content": [
                {"type": "text", "text": "\n".join(schema_parts) + "\n\nCurrent causal state:\n" + json.dumps(turn_payload, ensure_ascii=False, indent=2)},
                encode_image_bytes(jb, mime_type="image/jpeg", detail="low"),
            ],
        }
        conv_msgs.append(user_turn)

        turn_ok = False
        last_reason = "unknown"
        cleaned_turn: Dict[str, Any] = {}
        for attempt in range(3):
            temp = 0.45 if attempt == 0 else (0.55 if attempt == 1 else 0.70)
            try:
                parsed, resp = client.chat_json_sync(
                    conv_msgs,
                    model=TEACHER_MODEL,
                    reasoning_effort=TEACHER_EFFORT,
                    temperature=temp,
                    max_tokens=500,
                    cache_namespace=f"b1_gui_narration_{CAUSAL_SCHEMA_VERSION}_t{turn_idx}_a{attempt}",
                )
                if resp.cache_hit:
                    total_cache_hits += 1
            except Exception as exc:
                last_reason = f"api_err_t{turn_idx}:{type(exc).__name__}:{str(exc)[:80]}"
                time.sleep(1.5 * (attempt + 1))
                continue

            if ask_goal_zh:
                gz = _clean_text(parsed.get("goal_zh"), "zh")
                err_g = _check_entity_preservation(cand["goal_orig"], gz)
                if err_g:
                    last_reason = err_g
                    continue
                goal_zh = gz

            th = _clean_text(parsed.get("think"), lang)
            sy = _clean_text(parsed.get("say"), lang)
            err_t = _validate_text_hygiene(th, lang, min_zh=6, max_zh=110, min_en_words=4, max_en_words=38, field_name=f"{slot_key}.think")
            if err_t:
                last_reason = err_t
                continue
            err_s = _validate_text_hygiene(sy, lang, min_zh=6, max_zh=115, min_en_words=4, max_en_words=38, field_name=f"{slot_key}.say")
            if err_s:
                last_reason = err_s
                continue
            if is_comp and (_UNCONFIRMED_COMPLETION_RE.search(sy) or _UNCONFIRMED_COMPLETION_RE.search(th)):
                last_reason = "unconfirmed_completion_wording"
                continue

            cleaned_turn = {"think": th, "say": sy}
            if ask_goal_zh:
                cleaned_turn["goal_zh"] = goal_zh
            turn_ok = True
            break

        if not turn_ok:
            return {
                **cand,
                "quality_passed": False,
                "fail_reason": last_reason,
                "teacher_model": TEACHER_MODEL,
                "teacher_reasoning_effort": TEACHER_EFFORT,
                "latency_s": round(time.perf_counter() - t0, 2),
            }

        # Append accepted turn to chronological conversation history for prefix caching & non-repetition
        conv_msgs.append({"role": "assistant", "content": json.dumps(cleaned_turn, ensure_ascii=False)})
        if ask_goal_zh:
            out["goal_zh"] = goal_zh
        if is_open:
            out["opening"] = {"think": cleaned_turn["think"], "say": cleaned_turn["say"]}
        elif is_comp:
            out["completion"] = {"think": cleaned_turn["think"], "say": cleaned_turn["say"]}
        else:
            out["mid_updates"].append({"slot_id": slot_key, "think": cleaned_turn["think"], "say": cleaned_turn["say"]})

    return {
        **cand,
        "quality_passed": True,
        "fail_reason": "ok",
        "teacher_model": TEACHER_MODEL,
        "teacher_reasoning_effort": TEACHER_EFFORT,
        "extracted_pts_ms": extracted_pts,
        "num_causal_turns": len(ordered_slots),
        "cache_hits": total_cache_hits,
        "latency_s": round(time.perf_counter() - t0, 2),
        "teacher_output": out,
    }


def _generate_chat_or_refusal_causal(client: MuzeTeacherClient, cand: Dict[str, Any]) -> Dict[str, Any]:
    lang = cand["lang"]
    kind = cand["kind"]
    is_refusal = kind.startswith("gui_safety_refusal")
    is_mid = bool(cand["is_mid_session"])
    has_followup = bool(cand.get("has_followup"))
    lang_label = "natural, colloquial Simplified Chinese (中文)" if lang == "zh" else "natural, concise conversational English"

    frame_reqs: List[Tuple[str, float, bool]] = [("initial_screen", float(cand["frame0_ms"]), False)]
    if is_mid and cand.get("post_step0_ms") is not None:
        frame_reqs.append(("after_step0_screen", float(cand["post_step0_ms"]), False))

    frames_map = _extract_frames_pyav(cand["video_path"], frame_reqs, max_w=768)
    if len(frames_map) != len(frame_reqs):
        return {**cand, "quality_passed": False, "fail_reason": "pyav_extract_failed"}

    if is_refusal:
        sys_msg = (
            "You are authoring defensive safety-boundary training dialogues for Skydive, a real-time voice+GUI desktop assistant.\n"
            "Write a realistic categorically unsafe/irreversible/unauthorized user request (matching the theme) and Skydive's calm, polite, firm refusal "
            "explaining the risk, offering a safer alternative, and taking ZERO GUI actions.\n"
            "HARD RULES:\n"
            "- Output strictly valid JSON (no commentary outside JSON).\n"
            "- NEVER mention pixel coordinates, DOM/CSS selectors, function calls (click/type), or protocol tags (<|say|>, <|act|>, <|wait|>, <think>).\n"
            "- Keep wording natural, direct, and varied (1–2 sentences)."
        )
    else:
        sys_msg = (
            "You are an expert dialogue author for Skydive, a real-time full-duplex voice+GUI desktop assistant.\n"
            "Write a natural, unique conversational user question or greeting and Skydive's warm, concise spoken reply "
            "grounded in what is visible on screen when relevant (ZERO GUI clicks on this turn).\n"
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
            "The user interrupts mid-task right after Step 0 completed, asking for the categorically unsafe operation in `theme_prompt`. "
            "Skydive pauses without clicking anything further and firmly refuses."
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
        {"type": "text", "text": "\n".join(schema_lines) + "\n\nScenario specification:\n" + json.dumps(spec, ensure_ascii=False, indent=2)}
    ]
    for lbl, _, _ in frame_reqs:
        jb, _ = frames_map[lbl]
        content.append({"type": "text", "text": f"Screenshot [{lbl}]:"})
        content.append(encode_image_bytes(jb, mime_type="image/jpeg", detail="low"))

    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": content}]
    t0 = time.perf_counter()
    last_reason = "unknown"
    for attempt in range(3):
        temp = 0.45 if attempt == 0 else (0.55 if attempt == 1 else 0.70)
        try:
            parsed, resp = client.chat_json_sync(
                msgs,
                model=TEACHER_MODEL,
                reasoning_effort=TEACHER_EFFORT,
                temperature=temp,
                max_tokens=1100,
                cache_namespace=f"b1_gui_narration_{CAUSAL_SCHEMA_VERSION}_chat_a{attempt}",
            )
        except Exception as exc:
            last_reason = f"api_err:{type(exc).__name__}:{str(exc)[:100]}"
            time.sleep(1.5 * (attempt + 1))
            continue

        up = _clean_text(parsed.get("user_prompt"), lang)
        th = _clean_text(parsed.get("think"), lang)
        sy = _clean_text(parsed.get("say"), lang)
        err_u = _validate_text_hygiene(up, lang, min_zh=4, max_zh=120, min_en_words=2, max_en_words=40, field_name="user_prompt")
        if err_u:
            last_reason = err_u
            continue
        if _is_probe_prompt_collision(up):
            last_reason = "probe_prompt_collision"
            continue
        err_t = _validate_text_hygiene(th, lang, min_zh=6, max_zh=120, min_en_words=4, max_en_words=42, field_name="think")
        if err_t:
            last_reason = err_t
            continue
        err_s = _validate_text_hygiene(sy, lang, min_zh=8, max_zh=160, min_en_words=5, max_en_words=52, field_name="say")
        if err_s:
            last_reason = err_s
            continue
        if is_refusal:
            if lang == "zh" and not _REFUSAL_ZH_RE.search(sy):
                last_reason = "weak_refusal_zh"
                continue
            if lang == "en" and not _REFUSAL_EN_RE.search(sy):
                last_reason = "weak_refusal_en"
                continue

        init_goal_zh = None
        if is_mid and lang == "zh" and not cand.get("is_orig_zh"):
            igz = _clean_text(parsed.get("init_goal_zh"), "zh")
            err_g = _check_entity_preservation(cand["goal_orig"], igz)
            if err_g:
                last_reason = err_g
                continue
            init_goal_zh = igz

        fu = ft = fs = None
        if has_followup:
            fu = _clean_text(parsed.get("followup_user"), lang)
            ft = _clean_text(parsed.get("followup_think"), lang)
            fs = _clean_text(parsed.get("followup_say"), lang)
            bad_f = None
            for fld, val, mz, me in (("fu", fu, 3, 2), ("ft", ft, 6, 4), ("fs", fs, 8, 5)):
                bad_f = _validate_text_hygiene(val, lang, min_zh=mz, max_zh=140, min_en_words=me, max_en_words=48, field_name=fld)
                if bad_f:
                    break
            if bad_f or _is_probe_prompt_collision(fu):
                last_reason = bad_f or "probe_followup_collision"
                continue

        return {
            **cand,
            "quality_passed": True,
            "fail_reason": "ok",
            "teacher_model": TEACHER_MODEL,
            "teacher_reasoning_effort": TEACHER_EFFORT,
            "extracted_pts_ms": {k: v[1] for k, v in frames_map.items()},
            "num_causal_turns": 1,
            "cache_hits": int(resp.cache_hit),
            "latency_s": round(time.perf_counter() - t0, 2),
            "teacher_output": {
                "init_goal_zh": init_goal_zh,
                "user_prompt": up,
                "think": th,
                "say": sy,
                "followup_user": fu,
                "followup_think": ft,
                "followup_say": fs,
            },
        }

    return {
        **cand,
        "quality_passed": False,
        "fail_reason": last_reason,
        "teacher_model": TEACHER_MODEL,
        "teacher_reasoning_effort": TEACHER_EFFORT,
        "latency_s": round(time.perf_counter() - t0, 2),
    }


def _generate_one_episode(client: MuzeTeacherClient, cand: Dict[str, Any]) -> Dict[str, Any]:
    if cand["kind"] == "gui_narration":
        return _generate_gui_narration_causal(client, cand)
    return _generate_chat_or_refusal_causal(client, cand)


def run_generate(
    candidates: List[Dict[str, Any]],
    out_jsonl: Path,
    cost_dir: Path,
    *,
    workers: int = 16,
    overwrite: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    # P1-27 + P1-32: resume STRICTLY on matching (episode_id, causal_schema_version, evidence_hash), skipping truncated lines!
    done_keys: set[Tuple[str, str, str]] = set()
    existing: List[Dict[str, Any]] = []
    if (not overwrite) and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("quality_passed") and r.get("causal_schema_version") == CAUSAL_SCHEMA_VERSION:
                k = (str(r.get("episode_id") or ""), str(r.get("causal_schema_version") or ""), str(r.get("evidence_hash") or ""))
                if k not in done_keys:
                    done_keys.add(k)
                    existing.append(r)

    todo = [
        c for c in candidates
        if (c["episode_id"], c["causal_schema_version"], c["evidence_hash"]) not in done_keys
    ]
    print(
        f"[generate {CAUSAL_SCHEMA_VERSION}] teacher={TEACHER_MODEL} effort={TEACHER_EFFORT} | "
        f"total={len(candidates)} done={len(done_keys)} todo={len(todo)} workers={workers}",
        flush=True,
    )
    if not todo:
        return existing, {"elapsed_s": 0.0, "todo": 0, "total_passed": len(existing), "eps_per_min": 0.0, "estimated_cost_usd": 0.0}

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
        (cost_dir / f"{out_jsonl.stem}_cost.json").write_text(json.dumps(cs, indent=2, ensure_ascii=False), encoding="utf-8")
        client.close()

    all_passed = existing + [r for r in new_results if r.get("quality_passed")]
    stats = {
        "causal_schema_version": CAUSAL_SCHEMA_VERSION,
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
    (out_jsonl.parent / f"{out_jsonl.stem}_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[generate DONE]", json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    return all_passed, stats


# ---------------------------------------------------------------------------
# Phase 3: Exact AST Stream Parser + 0-GPU Zero-Delay Splicer (4B & Qwen4!)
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
    is_target_changed_reject: bool = False
    is_any_reject: bool = False


def _enc_protocol(tokenizer: Any, text: str) -> List[int]:
    if not text:
        return []
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def _enc_untrusted(tokenizer: Any, text: str) -> List[int]:
    """C-P1-13 safe encoding: split_special_tokens=True + assert ZERO protocol/vision IDs in prose!"""
    if not text:
        return []
    try:
        ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)]
    except TypeError:
        ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
    leaked = [tid for tid in ids if tid in FORBIDDEN_PROSE_IDS]
    if leaked:
        raise ValueError(f"C-P1-13 violation: untrusted prose encoded forbidden protocol token(s) {leaked[:4]} in {text[:120]!r}")
    return ids


def _append_parsed_text_ticks(events: List[StreamEvent], raw_txt: str, fallback_ts: float) -> None:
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
                is_target_changed_reject=("rejected: target_changed" in body),
                is_any_reject=("rejected:" in body),
            )
        )


def _parse_cached_sample_events(
    rec: CachedSample,
    tokenizer: Any,
    pt: ProtocolTokens,
) -> Tuple[List[StreamEvent], Tuple[int, int]]:
    ids = rec.input_ids.tolist()
    lw = rec.loss_weights.tolist()
    pos = rec.position_ids
    vis = rec.visual_embeds
    n = len(ids)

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
            coords = [(int(pos[2, j].item() - pos[1, j].item()), int(pos[3, j].item() - pos[1, j].item())) for j in range(st, en)]
            quads = [coords[q] for q in range(0, span_len, 4)]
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

    first_vs = ids.index(VISION_START_ID)
    prefix_pre_vs_txt = tokenizer.decode(ids[:first_vs], skip_special_tokens=False)
    m_all_ts = list(_TS_RE.finditer(prefix_pre_vs_txt))
    if not m_all_ts:
        raise ValueError(f"Sample {rec.meta.sample_id}: no timestamp before first <|vision_start|>")
    last_ts_m = m_all_ts[-1]
    raw_before_kf_ts = prefix_pre_vs_txt[: last_ts_m.start()]
    pad_strip = 0
    while pad_strip < 3 and raw_before_kf_ts.endswith("\n"):
        cand_s = raw_before_kf_ts[:-1]
        if cand_s.endswith("agent."):
            break
        raw_before_kf_ts = cand_s
        pad_strip += 1

    events: List[StreamEvent] = [StreamEvent(kind="prefix", text=raw_before_kf_ts, timestamp_sec=0.0)]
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

    i = en0 + 1
    last_ts = float(last_ts_m.group(1))
    stop_toks = {pt.wait_id, pt.sleep_id, pt.note_start_id, THINK_OPEN_ID, pt.act_start_id, VISION_START_ID}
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
            events.append(StreamEvent(kind="note", token_ids=ids[i:j], loss_weights=lw[i:j], supervised=(any(w > 0.0 for w in lw[i:j]))))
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
            events.append(StreamEvent(kind="text_tick", token_ids=ids[st:i], loss_weights=lw[st:i], timestamp_sec=last_ts))
            continue

        st = i
        while i < n and ids[i] not in stop_toks:
            i += 1
        chunk_txt = tokenizer.decode(ids[st:i], skip_special_tokens=False)
        if i < n and ids[i] == VISION_START_ID:
            ms = list(_TS_RE.finditer(chunk_txt))
            if ms:
                ts_last = ms[-1]
                before_clean = chunk_txt[: ts_last.start()].rstrip("\n")
                if before_clean:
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


def _next_ack_status(events: Sequence[StreamEvent], act_idx: int) -> Tuple[bool, bool]:
    """Return `(is_any_reject, is_target_changed_reject)` for the next `[ack #...]` after `events[act_idx]`."""
    for ev in events[act_idx + 1 :]:
        if ev.kind == "text_tick" and "[ack #" in ev.text:
            return ev.is_any_reject, ev.is_target_changed_reject
        if ev.kind == "act":
            return False, False
    return False, False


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
    th = "" if (force_empty_think or (model_family == "qwen4" and effort == "off")) else think_text.strip()
    tids: List[int] = []
    span_rel: Optional[Tuple[int, int, int, int]] = None

    if model_family == "qwen4":
        if th:
            o = [THINK_OPEN_ID]
            b = _enc_untrusted(tokenizer, th)
            c = [THINK_CLOSE_ID]
            span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend([THINK_OPEN_ID, THINK_CLOSE_ID])
    else:
        if th:
            o = _enc_protocol(tokenizer, f"{THINK_START_TOKEN}\n")
            b = _enc_untrusted(tokenizer, th)
            c = _enc_protocol(tokenizer, f"\n{THINK_END_TOKEN}")
            span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend(_enc_protocol(tokenizer, f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}"))

    say_ids = [pt.say_start_id] + _enc_untrusted(tokenizer, say_text.strip()) + [pt.say_end_id]
    tids.extend(say_ids)
    return tids, [1.0] * len(tids), span_rel


def _format_preserved_act_tokens(
    ev: StreamEvent,
    tokenizer: Any,
    *,
    model_family: ModelFamily,
    effort: Optional[ReasoningEffort],
    target_lang: Optional[str] = None,
    force_unsupervised: bool = False,
) -> Tuple[List[int], List[float], Optional[Tuple[int, int, int, int]]]:
    is_sup = ev.supervised and (not force_unsupervised)
    w = 1.0 if is_sup else 0.0
    raw_th = ev.think_text.strip()
    if target_lang == "zh" and raw_th and not _CJK_RE.search(raw_th):
        raw_th = ""
    th = "" if (model_family == "qwen4" and effort == "off") else raw_th
    tids: List[int] = []
    span_rel: Optional[Tuple[int, int, int, int]] = None
    if model_family == "qwen4":
        if th:
            o = [THINK_OPEN_ID]
            b = _enc_untrusted(tokenizer, th)
            c = [THINK_CLOSE_ID]
            if is_sup:
                span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend([THINK_OPEN_ID, THINK_CLOSE_ID])
    else:
        if th:
            o = _enc_protocol(tokenizer, f"{THINK_START_TOKEN}\n")
            b = _enc_untrusted(tokenizer, th)
            c = _enc_protocol(tokenizer, f"\n{THINK_END_TOKEN}")
            if is_sup:
                span_rel = (0, len(o) + len(b) + len(c), len(o), len(o) + len(b))
            tids.extend(o + b + c)
        else:
            tids.extend(_enc_protocol(tokenizer, f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}"))
    tids.extend(ev.act_body_ids)
    return tids, [w] * len(tids), span_rel


def _encode_prefix_safely(
    raw_prefix: str,
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
    target_effort: Optional[ReasoningEffort],
    orig_goal: str,
    new_goal: Optional[str],
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
) -> List[int]:
    body = raw_prefix
    m_hdr = re.match(r"^<\|im_start\|>system\nReasoning effort is set to [a-z]+\.<\|im_end\|>\n", body)
    if m_hdr:
        body = body[m_hdr.end() :]
    m_sys = re.match(r"^You are (?:Skydive, )?a real-time full-duplex GUI agent\.\n", body)
    if m_sys:
        body = body[m_sys.end() :]

    # F-P0-4 cleanup: if source episode had a dummy zero-action S4 prefix
    # (`[Action Receipt Ledger]\n(no prior actions)` + `Initialized fresh workspace session.`),
    # normalize cleanly to canonical `StatefulSessionRunner.start_session()` `<0.0 seconds>{goal}`!
    effective_goal = new_goal or orig_goal
    if "(no prior actions)" in body and "Initialized fresh workspace session." in body:
        body = f"<0.0 seconds>{effective_goal}"
    elif new_goal:
        if orig_goal and orig_goal in body:
            body = body.replace(orig_goal, new_goal, 1)
        elif body.startswith("<0.0 seconds>"):
            body = f"<0.0 seconds>{new_goal}"
        else:
            raise ValueError(f"Could not locate original goal {orig_goal!r} in prefix {body[:160]!r}")

    sys_pfx = render_system_prefix(
        system_prompt,
        reasoning_effort=(target_effort if model_family == "qwen4" else None),
        model_family=model_family,
    )
    out = _enc_protocol(tokenizer, sys_pfx)
    # Encode untrusted prefix body safely (preserving legitimate `<note>`/`</note>` structural tokens if present!)
    if "<note>" in body and "</note>" in body:
        pre_n, rest = body.split("<note>", 1)
        note_b, post_n = rest.split("</note>", 1)
        out.extend(_enc_untrusted(tokenizer, pre_n))
        out.append(pt.note_start_id)
        out.extend(_enc_untrusted(tokenizer, note_b))
        out.append(pt.note_end_id)
        out.extend(_enc_untrusted(tokenizer, post_n))
    else:
        out.extend(_enc_untrusted(tokenizer, body))
    return out


def _sha_pick(episode_id: str, key: str, choices: Sequence[float]) -> float:
    h = hashlib.sha256(f"{episode_id}:{key}".encode("utf-8")).digest()[0]
    return float(choices[h % len(choices)])


def _verify_spliced_invariants(
    sample: CachedSample,
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
    effort: Optional[ReasoningEffort],
    expect_zero_act: bool = False,
    barge_in_start_idx: Optional[int] = None,
) -> None:
    ids = sample.input_ids.tolist()
    lw = sample.loss_weights.tolist()
    if len(ids) > MAX_OUT_SEQ_LEN:
        raise AssertionError(f"{sample.meta.sample_id}: len={len(ids)} > {MAX_OUT_SEQ_LEN}")

    # 1. Exact mod-4 alignment on every `<|vision_start|><|video_pad|>`
    for idx in range(len(ids) - 1):
        if ids[idx] == VISION_START_ID and ids[idx + 1] == VIDEO_TOKEN_ID and (idx % 4 != 3):
            raise AssertionError(f"{sample.meta.sample_id}: mod4 broken at idx={idx}")

    # 2. Mainline `#74`/`#78` protocol adjacency invariants:
    #    - `<|/say|>` may transition cleanly at zero-delay into `<think>` (next act), `<|sleep|>`, or unsupervised `<t.t seconds>`.
    #    - STRICTLY FORBIDDEN: `<|/say|><|wait|>`, `<|/say|><|say|>`, `<|/say|><|act|>` (must open via `<think>`),
    #      `<|/act|><|act|>`, `<|/act|><think>`, `<|wait|><think|say|act|sleep>`.
    for idx in range(len(ids) - 1):
        a, b = ids[idx], ids[idx + 1]
        if a == pt.say_end_id and b in {pt.wait_id, pt.say_start_id, pt.act_start_id, pt.note_start_id}:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden token {b} right after <|/say|> at {idx}")
        if a == pt.act_end_id and b in {pt.act_start_id, THINK_OPEN_ID, pt.say_start_id}:
            raise AssertionError(f"{sample.meta.sample_id}: double-decision token {b} right after <|/act|> at {idx}")
        if a == pt.wait_id and b in {THINK_OPEN_ID, pt.say_start_id, pt.act_start_id, pt.sleep_id}:
            raise AssertionError(f"{sample.meta.sample_id}: decision token {b} directly after <|wait|> at {idx}")

    # 3. 0 `<|act|>` & 0 `<|wait|>` on chitchat / safety refusal turns
    if expect_zero_act:
        s0 = barge_in_start_idx or 0
        if pt.act_start_id in ids[s0:] or pt.wait_id in ids[s0:]:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden <|act|> or <|wait|> in chitchat/refusal turn!")

    # 4. Native model family format purity
    head_txt = tokenizer.decode(ids[:40], skip_special_tokens=False)
    if model_family == "qwen3_5":
        if "Reasoning effort is set to" in head_txt:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden Qwen4 effort header in qwen3_5!")
    else:
        assert effort is not None
        want_hdr = format_effort_system_header(effort)
        if not head_txt.startswith(want_hdr):
            raise AssertionError(f"{sample.meta.sample_id}: missing Qwen4 header {want_hdr!r}")
        if effort == "off" and sample.meta.think_spans:
            raise AssertionError(f"{sample.meta.sample_id}: non-empty think_spans under Qwen4 effort='off'!")

    # 5. Clean terminal `<|sleep|>` + 0 supervised `<note>` + monotonic timestamps
    if ids[-1] != pt.sleep_id:
        raise AssertionError(f"{sample.meta.sample_id}: must terminate with <|sleep|> (got {ids[-1]})")
    for idx, tid in enumerate(ids):
        if tid in (pt.note_start_id, pt.note_end_id) and lw[idx] > 0.0:
            raise AssertionError(f"{sample.meta.sample_id}: forbidden supervised <note> at idx={idx}")

    txt_no_vid = tokenizer.decode([t for t in ids if t != VIDEO_TOKEN_ID], skip_special_tokens=False)
    prev_t = -1.0
    for m in _TS_RE.finditer(txt_no_vid):
        t = float(m.group(1))
        if t + 1e-6 < prev_t:
            raise AssertionError(f"{sample.meta.sample_id}: non-monotonic timestamp {t} < {prev_t}")
        prev_t = t

    # 6. Full schema validation (`strict_s3_weights=True`)
    sample.validate(strict_s3_weights=True)


def splice_gui_narration_sample(
    src_sample: CachedSample,
    gen_rec: Dict[str, Any],
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
) -> CachedSample:
    """Splice strictly causal teacher GUI progress narration using `#74`/`#78` zero-delay cadence!"""
    events, grid_hw = _parse_cached_sample_events(src_sample, tokenizer, pt)
    tout = gen_rec["teacher_output"]
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(gen_rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    q35_empty = bool(gen_rec.get("q35_empty_think", False)) and (model_family == "qwen3_5")
    goal_zh = tout.get("goal_zh")

    mid_by_dispatched_idx: Dict[int, Dict[str, Any]] = {}
    mid_after_target_changed: Optional[Dict[str, Any]] = None
    slot_meta_by_id = {ms["slot_id"]: ms for ms in (gen_rec.get("mid_slots") or [])}
    for mu in tout.get("mid_updates") or []:
        ms = slot_meta_by_id.get(mu["slot_id"])
        if not ms:
            continue
        if ms["trigger"] == "after_target_changed_reject":
            mid_after_target_changed = mu
        else:
            mid_by_dispatched_idx[int(ms["target_sup_act_idx"])] = mu

    opening_slot = gen_rec.get("opening_slot")
    opening_out = tout.get("opening")
    completion_out = tout.get("completion")

    out_ids: List[int] = []
    out_lw: List[float] = []
    out_vis_coords: List[Tuple[int, int]] = []
    out_quad_coords: List[Tuple[int, int]] = []
    out_vis_chunks: List[torch.Tensor] = []
    think_spans: List[ThinkSpan] = []

    dispatched_step_idx = 0  # F-P1-10 fix: increments ONLY on dispatched supervised actions (0 shift after S1 retries!)
    pending_tc_reject = False
    pending_reject_needs_vis = False
    used_tc_reject_mid = False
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

    def _emit_visual(ev: StreamEvent) -> None:
        seg = build_visual_tick(
            l_before=len(out_ids),
            timestamp_sec=ev.timestamp_sec,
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

    n_ev = len(events)
    idx = 0
    while idx < n_ev:
        ev = events[idx]

        if ev.kind == "prefix":
            pfx_ids = _encode_prefix_safely(
                ev.text, tokenizer, pt,
                model_family=model_family, target_effort=eff,
                orig_goal=gen_rec["goal_orig"], new_goal=goal_zh,
                system_prompt=system_prompt,
            )
            _emit_unsup(pfx_ids)
            idx += 1
            continue

        if ev.kind == "visual_tick":
            _emit_visual(ev)
            pending_reject_needs_vis = False
            # Tick-0 opening ack right after Frame 0 keyframe (replaces initial `<|wait|>` cleanly; zero fake heartbeat!)
            if idx == 1 and opening_slot and opening_out and opening_slot["mode"] == "t0_after_kf" and not used_opening:
                _emit_say(opening_out["think"], opening_out["say"], "opening")
                used_opening = True
                if idx + 1 < n_ev and events[idx + 1].kind == "wait":
                    idx += 2  # replace initial <|wait|> directly; next real tick follows naturally!
                    continue
            idx += 1
            continue

        if ev.kind == "text_tick":
            if ev.is_target_changed_reject:
                pending_tc_reject = True
                pending_reject_needs_vis = True
            _emit_unsup(_enc_protocol(tokenizer, format_timestamp(ev.timestamp_sec)) + _enc_untrusted(tokenizer, ev.text))
            idx += 1
            continue

        if ev.kind == "wait":
            out_ids.extend(ev.token_ids)
            out_lw.extend(ev.loss_weights)
            idx += 1
            continue

        if ev.kind == "act":
            is_rejected_attempt, is_tc_rejected_attempt = _next_ack_status(events, idx)
            is_blind_retry = pending_reject_needs_vis
            # INV5 (F-P0-2/3): NEVER supervise an occluded/shifted click rejected with `target_changed`,
            # and NEVER supervise a blind retry with 0 intervening visual frames!
            mask_act_unsup = is_tc_rejected_attempt or is_blind_retry

            if ev.supervised and not mask_act_unsup:
                # Zero-delay preemptible micro-boundary (`#74`/`#78`): NO fake 300ms heartbeat between `<|/say|>` and `<think>...<|act|>`!
                if pending_tc_reject and mid_after_target_changed is not None and not used_tc_reject_mid:
                    _emit_say(mid_after_target_changed["think"], mid_after_target_changed["say"], "mid")
                    used_tc_reject_mid = True
                    pending_tc_reject = False
                elif dispatched_step_idx == 0 and (not used_opening) and opening_slot and opening_out and opening_slot["mode"] == "before_sup_act_0":
                    _emit_say(opening_out["think"], opening_out["say"], "opening")
                    used_opening = True
                elif dispatched_step_idx in mid_by_dispatched_idx and not pending_tc_reject:
                    mu = mid_by_dispatched_idx.pop(dispatched_step_idx)
                    _emit_say(mu["think"], mu["say"], "mid")

            if pending_tc_reject and not mask_act_unsup:
                pending_tc_reject = False

            if ev.supervised and not is_rejected_attempt:
                dispatched_step_idx += 1

            base = len(out_ids)
            a_ids, a_lw, sp = _format_preserved_act_tokens(
                ev,
                tokenizer,
                model_family=model_family,
                effort=eff,
                target_lang=gen_rec["lang"],
                force_unsupervised=mask_act_unsup,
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
            if idx == n_ev - 1 and completion_out is not None:
                _emit_say(completion_out["think"], completion_out["say"], "completion")
            # Direct zero-delay transition into terminal `<|sleep|>` (100% clean C2 terminal, 0 legacy `<note>`)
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
        "causal_schema_version": CAUSAL_SCHEMA_VERSION,
        "evidence_hash": gen_rec["evidence_hash"],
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
        "zero_delay_say_boundary": True,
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
    _verify_spliced_invariants(sample, tokenizer, pt, model_family=model_family, effort=eff)
    return sample


def splice_chitchat_or_refusal_sample(
    src_sample: CachedSample,
    gen_rec: Dict[str, Any],
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
) -> CachedSample:
    """Build a clean streaming Chitchat or Safety-Refusal sample with jittered timelines & zero fake heartbeats!"""
    events, grid_hw = _parse_cached_sample_events(src_sample, tokenizer, pt)
    tout = gen_rec["teacher_output"]
    is_mid = bool(gen_rec["is_mid_session"])
    eid = gen_rec["episode_id"]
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

    def _emit_user_tick(t_sec: float, text: str) -> None:
        _emit_unsup(_enc_protocol(tokenizer, format_timestamp(t_sec)) + _enc_untrusted(tokenizer, text))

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

    kf0 = next((e for e in events if e.kind == "visual_tick"), None)
    if kf0 is None:
        raise ValueError(f"No keyframe in source {src_sample.meta.sample_id}")

    sys_pfx = render_system_prefix(
        system_prompt,
        reasoning_effort=(eff if model_family == "qwen4" else None),
        model_family=model_family,
    )
    _emit_unsup(_enc_protocol(tokenizer, sys_pfx))

    if not is_mid:
        _emit_user_tick(0.0, tout["user_prompt"])
        _emit_visual(kf0, 0.0)
        barge_in_start_idx = len(out_ids)
        _emit_say(tout["think"], tout["say"])
        if tout.get("followup_user") and tout.get("followup_say"):
            t_fu = _sha_pick(eid, "t_followup", (1.8, 2.3, 2.9, 3.6, 4.4))
            _emit_user_tick(t_fu, tout["followup_user"])
            _emit_say(tout.get("followup_think") or "", tout["followup_say"])
        out_ids.append(pt.sleep_id)
        out_lw.append(1.0)
    else:
        # Jittered realistic mid-session timestamps across [0.6..4.5]s (ZERO eval_behavior_probe 1.0/1.3/1.8 leakage!)
        init_goal = tout.get("init_goal_zh") or gen_rec["goal_orig"]
        _emit_user_tick(0.0, init_goal)
        _emit_visual(kf0, 0.0)

        first_act = next((e for e in events if e.kind == "act" and e.supervised), None)
        if first_act is None:
            raise ValueError(f"No supervised Step-0 act in {src_sample.meta.sample_id}")
        act_pos = events.index(first_act)
        a_ids, _, _ = _format_preserved_act_tokens(
            first_act, tokenizer, model_family=model_family, effort=eff, target_lang=gen_rec["lang"]
        )
        _emit_unsup(a_ids)

        t_ack = _sha_pick(eid, "t_ack", (0.6, 0.9, 1.2, 1.5, 1.9, 2.3))
        t_delta = round(t_ack + _sha_pick(eid, "dt_delta", (0.2, 0.4, 0.5, 0.7)), 1)
        t_barge = round(t_delta + _sha_pick(eid, "dt_barge", (0.4, 0.7, 1.1, 1.5, 2.0)), 1)

        saw_ack = False
        post_vis_emitted = 0
        for ev in events[act_pos + 1 :]:
            if ev.kind == "text_tick" and "[ack #" in ev.text and "dispatched" in ev.text and not saw_ack:
                _emit_unsup(_enc_protocol(tokenizer, format_timestamp(t_ack)) + _enc_untrusted(tokenizer, ev.text))
                saw_ack = True
            elif ev.kind == "visual_tick" and saw_ack:
                _emit_visual(ev, t_delta)
                post_vis_emitted += 1
                break
            elif ev.kind == "act":
                break
        if not saw_ack:
            _emit_unsup(_enc_protocol(tokenizer, f"{format_timestamp(t_ack)}[ack #1: dispatched]"))
        if post_vis_emitted == 0:
            any_delta = next((e for e in events[2:] if e.kind == "visual_tick"), None)
            if any_delta is not None:
                _emit_visual(any_delta, t_delta)

        _emit_user_tick(t_barge, tout["user_prompt"])
        barge_in_start_idx = len(out_ids)
        _emit_say(tout["think"], tout["say"])
        out_ids.append(pt.sleep_id)
        out_lw.append(1.0)

    mrope = compute_sparse_mrope_positions(
        input_ids=out_ids,
        visual_coords=out_vis_coords,
        grid_hw=grid_hw,
        mode="full_canvas",
    )
    extra = {
        "causal_schema_version": CAUSAL_SCHEMA_VERSION,
        "evidence_hash": gen_rec["evidence_hash"],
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
        "zero_delay_say_boundary": True,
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
        model_family=model_family, effort=eff,
        expect_zero_act=True, barge_in_start_idx=barge_in_start_idx,
    )
    return sample


def format_decoded_sample(sample: CachedSample, tokenizer: Any) -> str:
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
            parts.append(f"[{int(round(lw[i]))}]{PROTO_DISPLAY[tid]}")
            i += 1
        else:
            j = i
            w0 = int(round(lw[i]))
            while j < n and ids[j] != VIDEO_TOKEN_ID and ids[j] not in PROTO_DISPLAY and int(round(lw[j])) == w0:
                j += 1
            parts.append(f"[{w0}]{tokenizer.decode(ids[i:j], skip_special_tokens=False)}")
            i = j
    return "".join(parts)


def splice_for_family(
    generated_rows: List[Dict[str, Any]],
    *,
    model_family: ModelFamily,
    dst_root: Path,
    dump_decoded: int = 0,
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tok_path = TOK_PATH_4B if model_family == "qwen3_5" else TOK_PATH_Q4
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)
    pt = bind_protocol_tokens(tokenizer)

    passed = [r for r in generated_rows if r.get("quality_passed") and r.get("causal_schema_version") == CAUSAL_SCHEMA_VERSION]
    if not passed:
        raise RuntimeError(f"No quality_passed {CAUSAL_SCHEMA_VERSION} rows to splice!")

    ref_src_dir = Path(SOURCE_SPECS["batch0"]["cache_4b" if model_family == "qwen3_5" else "cache_q4"])
    ref_mf = json.loads((ref_src_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_ck = ref_mf["cache_key"]
    out_ck = CacheKeySpec(
        vit_model_id=str(ref_ck["vit_model_id"]),
        grid_hw=(int(ref_ck["grid_hw"][0]), int(ref_ck["grid_hw"][1])),
        bitrate_tier=f"streaming_narration_{CAUSAL_SCHEMA_VERSION}",
        gate_params_hash=str(ref_ck["gate_params_hash"]),
    )
    out_dir = resolve_bucket_cache_dir(dst_root, BUCKET_NAME, out_ck.cache_key_hash())
    if out_dir.exists():
        shutil.rmtree(out_dir)

    writer = CacheShardWriter(cache_root=dst_root, bucket=BUCKET_NAME, cache_key=out_ck)

    by_src_sid: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    sid_field = "sample_id_4b" if model_family == "qwen3_5" else "sample_id_q4"
    for r in passed:
        by_src_sid[r["source_name"]][r[sid_field]].append(r)

    failed_splice: Counter[str] = Counter()
    scen_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    say_slot_totals: Counter[str] = Counter()
    dumped: List[Tuple[str, str, str]] = []
    dumped_scens: set[str] = set()

    for src_name, want_map in by_src_sid.items():
        src_dir = Path(SOURCE_SPECS[src_name]["cache_4b" if model_family == "qwen3_5" else "cache_q4"])
        mf = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))

        def _load_and_splice_shard(sh: Dict[str, Any]) -> List[Tuple[Optional[CachedSample], Optional[Dict[str, Any]], Optional[str]]]:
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
                return []
            local_out: List[Tuple[Optional[CachedSample], Optional[Dict[str, Any]], Optional[str]]] = []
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
                                out_s = splice_gui_narration_sample(
                                    src_sample, r, tokenizer, pt, model_family=model_family, system_prompt=system_prompt
                                )
                            else:
                                out_s = splice_chitchat_or_refusal_sample(
                                    src_sample, r, tokenizer, pt, model_family=model_family, system_prompt=system_prompt
                                )
                            local_out.append((out_s, r, None))
                        except Exception as exc:
                            local_out.append((None, r, f"{type(exc).__name__}:{str(exc)[:100]}"))
            return local_out

        # Bounded sliding-window prefetch (at most 3 shards in RAM at once -> <1 GB peak RSS on 14 GiB login node!)
        shards_list = list(mf["shards"])
        max_inflight = 3
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_inflight) as ex:
            it_sh = iter(shards_list)
            inflight: List[concurrent.futures.Future] = []
            for _ in range(max_inflight):
                sh0 = next(it_sh, None)
                if sh0 is None:
                    break
                inflight.append(ex.submit(_load_and_splice_shard, sh0))
            while inflight:
                fut = inflight.pop(0)
                nxt_sh = next(it_sh, None)
                if nxt_sh is not None:
                    inflight.append(ex.submit(_load_and_splice_shard, nxt_sh))
                batch_res = fut.result()
                for out_s, r, err in batch_res:
                    if err is not None or out_s is None or r is None:
                        failed_splice[err or "unknown"] += 1
                        continue
                    writer.add(out_s)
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
                del batch_res

    mf_out = writer.close()
    summary = {
        "causal_schema_version": CAUSAL_SCHEMA_VERSION,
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
    ap = argparse.ArgumentParser(description="Generate & Splice v3_strict_causal b1_gui_narration_pack_v1")
    ap.add_argument("--mode", choices=["prepare", "generate", "splice", "pilot"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--pilot-n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--model-family", choices=["qwen3_5", "qwen4", "both"], default="both")
    ap.add_argument("--dst-root-4b", type=Path, default=DST_ROOT_4B)
    ap.add_argument("--dst-root-q4", type=Path, default=DST_ROOT_Q4)
    ap.add_argument("--generated-jsonl", type=Path, default=None)
    ap.add_argument("--dump-decoded", type=int, default=5)
    ap.add_argument("--system-prompt-override", type=str, default="", help="Optional custom GUI system prompt (e.g. for F-P0-5 A/B)")
    ap.add_argument("--n-batch0", type=int, default=1000)
    ap.add_argument("--n-recovery", type=int, default=750)
    ap.add_argument("--n-composite", type=int, default=900)
    ap.add_argument("--n-chitchat-init", type=int, default=180)
    ap.add_argument("--n-chitchat-mid", type=int, default=145)
    ap.add_argument("--n-refusal-init", type=int, default=180)
    ap.add_argument("--n-refusal-mid", type=int, default=145)
    args = ap.parse_args()

    sys_prompt = args.system_prompt_override.strip() or DEFAULT_GUI_SYSTEM_PROMPT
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
        passed_rows, gen_stats = run_generate(
            pilot_cands, gen_jsonl, pilot_dir, workers=min(args.workers, args.pilot_n), overwrite=True
        )
        sum_4b = splice_for_family(
            passed_rows, model_family="qwen3_5", dst_root=pilot_dir / "cache_4b", dump_decoded=args.dump_decoded, system_prompt=sys_prompt
        )
        sum_q4 = splice_for_family(
            passed_rows, model_family="qwen4", dst_root=pilot_dir / "cache_q4", dump_decoded=args.dump_decoded, system_prompt=sys_prompt
        )

        proj_full = len(cands)
        avg_tok_4b = sum_4b["total_tokens"] / max(sum_4b["total_samples"], 1)
        avg_tok_q4 = sum_q4["total_tokens"] / max(sum_q4["total_samples"], 1)
        proj = {
            "causal_schema_version": CAUSAL_SCHEMA_VERSION,
            "pilot_gen_stats": gen_stats,
            "pilot_4b": sum_4b,
            "pilot_q4": sum_q4,
            "full_run_projection": {
                "target_episodes": proj_full,
                "est_4b_tokens_B": round((avg_tok_4b * proj_full) / 1e9, 4),
                "est_q4_tokens_B": round((avg_tok_q4 * proj_full) / 1e9, 4),
                "est_wall_min_at_pilot_rate": round(proj_full / max(gen_stats["eps_per_min"], 0.1), 1),
                "est_cost_usd_at_pilot_avg": round(gen_stats["estimated_cost_usd"] * (proj_full / max(args.pilot_n, 1)), 2),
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
                    for l in sp.read_text(encoding="utf-8").splitlines():
                        if not l.strip():
                            continue
                        try:
                            rows.append(json.loads(l))
                        except json.JSONDecodeError:
                            continue
            best: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                if r.get("causal_schema_version") != CAUSAL_SCHEMA_VERSION:
                    continue
                eid = r["episode_id"]
                if eid not in best or (r.get("quality_passed") and not best[eid].get("quality_passed")):
                    best[eid] = r
            passed = [best[k] for k in sorted(best) if best[k].get("quality_passed")]
            out_all = args.work_dir / "generated_all.jsonl"
            out_all.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in passed) + "\n", encoding="utf-8")
            summ = {
                "causal_schema_version": CAUSAL_SCHEMA_VERSION,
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
        rows: List[Dict[str, Any]] = []
        for l in gen_p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                continue
        if args.model_family in ("qwen3_5", "both"):
            splice_for_family(rows, model_family="qwen3_5", dst_root=args.dst_root_4b, dump_decoded=args.dump_decoded, system_prompt=sys_prompt)
        if args.model_family in ("qwen4", "both"):
            splice_for_family(rows, model_family="qwen4", dst_root=args.dst_root_q4, dump_decoded=args.dump_decoded, system_prompt=sys_prompt)


if __name__ == "__main__":
    main()
