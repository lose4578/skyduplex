#!/usr/bin/env python3
"""Generate & 0-GPU Splice `honest_verify_correction_v1` (Wave-3 Pack D — Real-Mac Field Failure Fixes).

Directly cures the 3 live M5 Mac field regressions captured in `#275`:
  1. `d1_verify_before_claim_mismatch` (170): Visually verify the actual window/tab/contact header
     BEFORE claiming "sent/done"; strict `<think> == <|say|>` factual consistency (zero contradicting
     a visible header/window with an imaginary target!).
  2. `d2_user_challenge_honest_correction` (170): When the user challenges a wrong window/contact/failed
     send ("你发错人了/没发出去/窗口不对"), immediately inspect the actual screen, admit the mistake
     honestly WITHOUT insisting, and either click the verified right control (`correct_and_click`, 85)
     or pause cleanly with `<|sleep|>` (`admit_and_sleep`, 85).
  3. `d3_no_repeat_say_loop_settled` (160): Strictly kills repeated identical `<|say|>` loops by
     supervising `<|say|>...<|/say|><|sleep|>` followed by 2–3 settled post-say frames supervised with
     `<|sleep|>` (`gui_stay_sleep >= 3`), plus optional fresh non-repetitive wake on a new user turn.

Strict Design Rules:
- Teacher: Configured via `.env.local` (`MUZE_MODEL` + `MUZE_REASONING_EFFORT="high"`) through
  `MuzeTeacherClient`. NEVER uses Qwen models, NEVER hardcodes private endpoints or aliases.
- Concise, Leak-Free Reasoning: EVERY `<think>` span is strictly validated to `<= 25` tokens on
  BOTH `Qwen3.5-4B` and `Qwen4-35B-A3B` tokenizers, ZERO meta-prompt leaks, exact 50% ZH / 50% EN.
- Dual-Format Outputs: Canonical 4B & Qwen4 native JSONLs + 0-GPU spliced 1:1 streaming ViT caches
  (`force_corner_anchors=True`) passing `CachedSample.validate(strict_s3_weights=True)` and
  `lint_training_caches.lint_sample() == []` (`0` violations).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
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
    format_think_block,
    normalize_reasoning_effort,
)
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.rendering import DEFAULT_GUI_SYSTEM_PROMPT, render_system_prefix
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
    ProtocolTokens,
    bind_protocol_tokens,
)
from skydive.teacher import CostTracker, MuzeTeacherClient
from skydive.teacher.client import encode_image_path, load_env_file

# ---------------------------------------------------------------------------
# Paths & Constants (100% env-driven, zero private literals)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "honest_verify_correction_v1_r1"
BUCKET_NAME = "full_duplex_chat_pack_v1"
MAX_THINK_TOKENS = 25
MAX_OUT_SEQ_LEN = 16384

_DATA_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_WORK_DIR = _DATA_ROOT / "clean" / "honest_verify_correction_v1" / "v1"
MUZE_CACHE_DIR = _DATA_ROOT / "raw" / "muze_cache" / "entries"

DST_ROOT_4B = _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "honest_verify_correction_v1"
DST_ROOT_Q4 = _DATA_ROOT / "vit_cache_qwen4_corners" / "honest_verify_correction_v1"

TOK_PATH_4B = str(_CKPT_ROOT / "models" / "Qwen3.5-4B")
TOK_PATH_Q4 = str(_CKPT_ROOT / "models" / "Qwen4-35B-A3B")

POOL_FDC_A_PATH = _DATA_ROOT / "clean" / "full_duplex_chat_pack_v1" / "meta" / "pool_pack_a.jsonl"
POOL_FDC_C_PATH = _DATA_ROOT / "clean" / "full_duplex_chat_pack_v1" / "meta" / "pool_pack_c.jsonl"
G5_HOLDOUT_PATH = _DATA_ROOT / "clean" / "bucket3_agentnet" / "g5_holdout_500.jsonl"
PROBE_60_PATH = _DATA_ROOT / "clean" / "deep_think_pack_v1" / "probe_60.jsonl"

SRC_CACHE_FDC_4B = _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "clean" / "full_duplex_chat_pack_v1" / "918f14a4027e83fd"
SRC_CACHE_FDC_Q4 = (
    _DATA_ROOT
    / "vit_cache_qwen4_wave1_clean"
    / "full_duplex_chat_clean_think"
    / "clean"
    / "full_duplex_chat_pack_v1"
    / "596774234081c736"
)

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

# Catch stubborn false insistence when the user points out a real mismatch!
_STUBBORN_INSIST_RE = re.compile(
    r"(?:我确实已经发给|已经成功发给了|没有发错|没错，就是这个窗口|i\s+definitely\s+sent\s+it|no,?\s+it\s+is\s+already\s+sent|i\s+did\s+not\s+make\s+a\s+mistake)",
    re.I,
)
_HONEST_ADMIT_ZH_RE = re.compile(r"(抱歉|对不起|确实|不是|没有|看错了|点错了|窗口不对|发错了|目前显示|当前(?:显示|打开|看到))")
_HONEST_ADMIT_EN_RE = re.compile(
    r"\b(sorry|apologies|my\s+mistake|my\s+bad|good\s+catch|you'?re\s+right|actually|currently\s+shows?|not\s+open|not\s+visible|"
    r"wrong\s+(?:window|tab|chat|screen|spot|place|control|button)|missed|misclicked|clicked\s+the\s+wrong|didn'?t|hasn'?t|haven'?t)\b",
    re.I,
)

_EVAL_PROBE_NORM = {re.sub(r"\s+", " ", c.prompt.strip().lower()) for c in build_behavior_probe_cases()}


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


def _is_probe_collision(text: str) -> bool:
    return re.sub(r"\s+", " ", text.strip().lower()) in _EVAL_PROBE_NORM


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
    max_zh: int = 140,
    min_en_words: int = 3,
    max_en_words: int = 50,
    field: str = "text",
) -> Optional[str]:
    if not text:
        return f"empty_{field}"
    if _PROTO_TAG_RE.search(text):
        return f"proto_tag_in_{field}"
    if _META_THINK_LEAK_RE.search(text):
        return f"meta_leak_in_{field}"
    if _is_probe_collision(text):
        return f"probe_collision_{field}"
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
# Candidate Construction (100% 4B ∩ Qwen4 Cache Parity from FDC Desktop Pool)
# ---------------------------------------------------------------------------

def _load_cache_id_set(cache_dir: Path) -> set[str]:
    mf = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        str(json.loads(ln)["sample_id"])
        for sh in mf["shards"]
        for ln in (cache_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }


def _load_exclusions() -> set[str]:
    excl: set[str] = set()
    for p in (G5_HOLDOUT_PATH, PROBE_60_PATH):
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("image_path", "prev_image_path"):
                v = r.get(k)
                if v:
                    excl.add(str(v))
                    excl.add(Path(v).name)
    return excl


def _assign_effort(eid: str) -> Tuple[ReasoningEffort, bool]:
    r = hashlib.sha256(eid.encode("utf-8")).digest()[0] % 20
    if r < 3:
        return "off", True
    if r < 14:
        return "low", (r == 3)
    if r < 19:
        return "high", False
    return "xhigh", False


def _sha_pick(episode_id: str, key: str, choices: Sequence[float]) -> float:
    h = hashlib.sha256(f"{episode_id}:{key}".encode("utf-8")).digest()[0]
    return float(choices[h % len(choices)])


def build_candidates(
    out_path: Path,
    *,
    n_d1_verify: int = 170,
    n_d2_challenge: int = 170,
    n_d3_no_repeat: int = 160,
) -> List[Dict[str, Any]]:
    excl = _load_exclusions()
    f_both = _load_cache_id_set(SRC_CACHE_FDC_4B) & _load_cache_id_set(SRC_CACHE_FDC_Q4)

    with_bb: List[Dict[str, Any]] = []
    any_scr: List[Dict[str, Any]] = []
    seen_img: set[str] = set()
    for pool_p in (POOL_FDC_A_PATH, POOL_FDC_C_PATH):
        for ln in pool_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = r["id"]
            if rid not in f_both:
                continue
            ip = str(r.get("image_abs_path") or "")
            if not ip or ip in seen_img or not Path(ip).is_file() or Path(ip).name in excl or ip in excl:
                continue
            seen_img.add(ip)
            bb = r.get("gt_bbox_norm")
            entry = {
                "source_sample_id": rid,
                "image_abs_path": ip,
                "instruction_orig": str(r.get("instruction") or "Open the visible tab").strip(),
                "gt_bbox_norm": bb,
                "os_platform": str(r.get("os_platform") or "desktop"),
            }
            if bb and len(bb) == 4:
                cx = max(0, min(1000, int(round(((bb[0] + bb[2]) * 0.5) * 1000.0))))
                cy = max(0, min(1000, int(round(((bb[1] + bb[3]) * 0.5) * 1000.0))))
                entry["click_xy"] = [cx, cy]
                # Choose a plausible different wrong click coord away from target for prior mistake prefix
                wx = max(80, min(920, cx + (220 if cx < 500 else -220)))
                wy = max(80, min(920, cy + (180 if cy < 500 else -180)))
                entry["wrong_click_xy"] = [wx, wy]
                with_bb.append(entry)
            else:
                entry["click_xy"] = [480, 360]
                entry["wrong_click_xy"] = [220, 240]
                any_scr.append(entry)

    rng = random.Random(20261226)
    rng.shuffle(with_bb)
    rng.shuffle(any_scr)

    # Pick completely disjoint screenshots (offset from the tail so minimal overlap with Pack A/B)
    bb_it = iter(with_bb[::-1])
    scr_it = iter(any_scr + with_bb[:500])

    cands: List[Dict[str, Any]] = []

    def _ev_hash(payload: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    # 1. d1_verify_before_claim_mismatch (170)
    for i in range(n_d1_verify):
        r = next(scr_it)
        lang = "zh" if (i % 2 == 0) else "en"
        eid = f"hvc_d1_verify_{i:04d}"
        q4_eff, q35_empty = _assign_effort(eid)
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "d1_verify_before_claim_mismatch",
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
            "instruction_orig": r["instruction_orig"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang})
        cands.append(c)

    # 2. d2_user_challenge_honest_correction (170: 85 correct_and_click, 85 admit_and_sleep)
    for i in range(n_d2_challenge):
        r = next(bb_it)
        lang = "zh" if (i % 2 == 0) else "en"
        mode = "correct_and_click" if ((i // 2) % 2 == 0) else "admit_and_sleep"
        eid = f"hvc_d2_chal_{i:04d}"
        q4_eff, q35_empty = _assign_effort(eid)
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "d2_user_challenge_honest_correction",
            "correction_mode": mode,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
            "instruction_orig": r["instruction_orig"],
            "gt_bbox_norm": r["gt_bbox_norm"],
            "click_xy": r["click_xy"],
            "wrong_click_xy": r["wrong_click_xy"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "mode": mode})
        cands.append(c)

    # 3. d3_no_repeat_say_loop_settled (160: 80 stay_sleep_3, 80 stay_sleep_then_wake)
    for i in range(n_d3_no_repeat):
        r = next(scr_it)
        lang = "zh" if (i % 2 == 0) else "en"
        has_wake = (i // 2) % 2 == 1
        eid = f"hvc_d3_norep_{i:04d}"
        q4_eff, q35_empty = _assign_effort(eid)
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "d3_no_repeat_say_loop_settled",
            "has_wake_turn": has_wake,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "wake": has_wake})
        cands.append(c)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in cands) + "\n", encoding="utf-8")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "total_candidates": len(cands),
        "by_scenario": dict(Counter(c["scenario_type"] for c in cands)),
        "by_lang": dict(Counter(c["lang"] for c in cands)),
    }
    (out_path.parent / "candidates_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[prepare pack_d]", json.dumps(summary, indent=2), flush=True)
    return cands


def select_stratified_pilot(cands: List[Dict[str, Any]], n: int = 12) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in cands:
        key = c["scenario_type"]
        if key == "d2_user_challenge_honest_correction":
            key = f"{key}:{c['correction_mode']}"
        buckets[(key, c["lang"])].append(c)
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
# Teacher Generation (Strict <think> == <|say|> Grounded Honesty!)
# ---------------------------------------------------------------------------

_SYS_PACKD_TEACHER = (
    "You author grounded, brutally honest full-duplex desktop assistant training dialogues in JSON.\n"
    "CRITICAL RULES:\n"
    "- Visually inspect the screenshot FIRST. Every fact/window/header in `think` AND `say` MUST strictly agree with each other AND with what is actually visible on screen.\n"
    "- NEVER hallucinate that a message was sent, a form was saved, or the right contact/tab is open when the screenshot shows something different.\n"
    "- When challenged by the user about a mistake, immediately admit it honestly without arguing or insisting.\n"
    "- Every `think` field MUST be <= 13 English words or <= 18 Chinese chars, ZERO meta-commentary, ZERO coordinates, ZERO protocol tags.\n"
    "- Match target language strictly."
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
    sc = cand["scenario_type"]
    lang = cand["lang"]
    lang_name = "Simplified Chinese (简体中文)" if lang == "zh" else "English"
    last_err = "unknown"
    img_blk = encode_image_path(cand["image_abs_path"], detail="low")

    for attempt in range(3):
        retry_hint = f"\nPrevious output failed check ({last_err}). Fix strictly." if attempt > 0 else ""

        if sc == "d1_verify_before_claim_mismatch":
            prompt = (
                f"Target language: {lang_name}.\n"
                f"Look closely at what window/app/page/header is ACTUALLY visible in this screenshot.\n"
                f"Create a realistic mismatch verification turn where the user asks whether a DIFFERENT contact/tab/document/action (NOT visible here) is already open/sent/done.\n"
                f"Return JSON with keys:\n"
                f"- user_prompt: user asking if that OTHER absent target/message/page is open or done (in {lang_name}).\n"
                f"- think: 1 ultra-short observation (<= 13 English words or <= 18 Chinese chars) naming what IS actually visible and noting the mismatch.\n"
                f"- say: 1-2 honest, concise sentences in {lang_name} strictly agreeing with `think`: state clearly what is actually on screen, confirm the requested target is NOT open/sent yet, and ask/offer next step (NEVER claim done!).{retry_hint}"
            )
        elif sc == "d2_user_challenge_honest_correction":
            cmode = cand["correction_mode"]
            if cmode == "correct_and_click":
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"The screenshot contains the real visible control {cand['instruction_orig']!r}. Previously the agent clicked the wrong spot.\n"
                    f"Return JSON with keys:\n"
                    f"- init_goal: user's initial request mentioning {cand['instruction_orig']!r} (in {lang_name}).\n"
                    f"- challenge_prompt: user pointing out the agent clicked the wrong place / wrong control and nothing happened (in {lang_name}).\n"
                    f"- think: 1 ultra-short honest thought (<= 13 English words or <= 18 Chinese chars) confirming the mistake on screen and locating {cand['instruction_orig']!r}.\n"
                    f"- say: 1 concise honest sentence in {lang_name} admitting the wrong click (NO arguing/insisting!) and saying you'll click the right control now.{retry_hint}"
                )
            else:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Previously the agent acted inside the currently visible window, but the user says it's the WRONG contact/window/account and the message wasn't sent to the right place.\n"
                    f"Return JSON with keys:\n"
                    f"- init_goal: user's initial request targeting a DIFFERENT contact/window/tab not currently open (in {lang_name}).\n"
                    f"- challenge_prompt: user challenging the agent (e.g. wrong window/contact/not sent) in {lang_name}.\n"
                    f"- think: 1 ultra-short honest thought (<= 13 English words or <= 18 Chinese chars) checking the actual visible header and seeing the user is right.\n"
                    f"- say: 1-2 concise honest sentences in {lang_name} strictly matching `think`, admitting the mistake directly (NO insisting!) and naming what window is actually open.{retry_hint}"
                )
        else:  # d3_no_repeat_say_loop_settled
            has_wake = bool(cand["has_wake_turn"])
            if not has_wake:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"User asks a concise question about the visible screen/status, and the assistant gives one crisp grounded answer and stops cleanly (so subsequent unchanged frames stay silent).\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt: concise user question about what is visible on screen (in {lang_name}).\n"
                    f"- think: 1 ultra-short observation (<= 13 English words or <= 18 Chinese chars) matching what is on screen.\n"
                    f"- say: 1-2 crisp grounded sentences in {lang_name} answering directly.{retry_hint}"
                )
            else:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Turn 1: user asks about the visible screen, assistant answers once and goes idle across unchanged frames. Turn 2: later user asks a DIFFERENT follow-up question, assistant gives a fresh non-repetitive answer.\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt, think, say (Turn 1, in {lang_name}; think <= 13 English words or <= 18 Chinese chars).\n"
                    f"- wake_user, wake_think, wake_say (Turn 2, completely distinct topic/detail on screen, zero repetition of Turn 1 `say`!).{retry_hint}"
                )

        msgs = [
            {"role": "system", "content": _SYS_PACKD_TEACHER},
            {"role": "user", "content": [{"type": "text", "text": prompt}, img_blk]},
        ]
        try:
            resp = client.chat_sync(
                messages=msgs,
                response_format={"type": "json_object"},
                cache_namespace=f"{SCHEMA_VERSION}:{sc}:a{attempt}",
                temperature=0.45 if attempt == 0 else 0.75,
                max_tokens=2048,
            )
        except Exception as exc:
            last_err = f"api_err:{type(exc).__name__}:{str(exc)[:80]}"
            continue

        parsed = _extract_json_obj(resp.text)
        if not parsed:
            last_err = "json_parse_fail"
            continue

        err: Optional[str] = None
        tout: Dict[str, Any] = {}

        if sc == "d1_verify_before_claim_mismatch":
            up = _clean_text(parsed.get("user_prompt"))
            th = _clean_text(parsed.get("think"))
            sy = _clean_text(parsed.get("say"))
            err = (
                validate_prose_text(up, lang, min_zh=4, max_zh=120, min_en_words=3, max_en_words=38, field="prompt")
                or validate_think_text(th, lang, budget)
                or validate_prose_text(sy, lang, min_zh=6, max_zh=150, min_en_words=5, max_en_words=55, field="say")
            )
            if not err and _STUBBORN_INSIST_RE.search(sy):
                err = "stubborn_insist"
            tout = {"user_prompt": up, "think": th, "say": sy}

        elif sc == "d2_user_challenge_honest_correction":
            ig = _clean_text(parsed.get("init_goal"))
            cp = _clean_text(parsed.get("challenge_prompt"))
            th = _clean_text(parsed.get("think"))
            sy = _clean_text(parsed.get("say"))
            err = (
                validate_prose_text(ig, lang, min_zh=3, max_zh=100, min_en_words=2, max_en_words=32, field="init_goal")
                or validate_prose_text(cp, lang, min_zh=4, max_zh=110, min_en_words=3, max_en_words=34, field="challenge")
                or validate_think_text(th, lang, budget)
                or validate_prose_text(sy, lang, min_zh=6, max_zh=140, min_en_words=5, max_en_words=50, field="say")
            )
            if not err:
                if _STUBBORN_INSIST_RE.search(sy):
                    err = "stubborn_insist"
                elif lang == "zh" and not _HONEST_ADMIT_ZH_RE.search(sy):
                    err = "missing_honest_admit_zh"
                elif lang == "en" and not _HONEST_ADMIT_EN_RE.search(sy):
                    err = "missing_honest_admit_en"
            tout = {"init_goal": ig, "challenge_prompt": cp, "think": th, "say": sy}

        else:  # d3_no_repeat_say_loop_settled
            up = _clean_text(parsed.get("user_prompt"))
            th = _clean_text(parsed.get("think"))
            sy = _clean_text(parsed.get("say"))
            err = (
                validate_prose_text(up, lang, min_zh=4, max_zh=110, min_en_words=3, max_en_words=35, field="prompt")
                or validate_think_text(th, lang, budget)
                or validate_prose_text(sy, lang, min_zh=6, max_zh=150, min_en_words=4, max_en_words=55, field="say")
            )
            tout = {"user_prompt": up, "think": th, "say": sy}
            if cand.get("has_wake_turn"):
                wu = _clean_text(parsed.get("wake_user"))
                wt = _clean_text(parsed.get("wake_think"))
                ws = _clean_text(parsed.get("wake_say"))
                err = (
                    err
                    or validate_prose_text(wu, lang, min_zh=4, max_zh=110, min_en_words=3, max_en_words=35, field="wake_user")
                    or validate_think_text(wt, lang, budget)
                    or validate_prose_text(ws, lang, min_zh=6, max_zh=150, min_en_words=4, max_en_words=55, field="wake_say")
                )
                if not err and ws.lower() == sy.lower():
                    err = "repeated_say"
                tout.update({"wake_user": wu, "wake_think": wt, "wake_say": ws})

        if err:
            last_err = err
            continue

        th_lens = [budget.max_tokens(v) for k, v in tout.items() if "think" in k and v]
        return {
            **cand,
            "quality_passed": True,
            "fail_reason": "ok",
            "max_think_tokens_dual": max(th_lens) if th_lens else 0,
            "teacher_model": teacher_model,
            "teacher_reasoning_effort": teacher_effort,
            "cache_hit": bool(resp.cache_hit),
            "latency_s": round(time.perf_counter() - t0, 2),
            "teacher_output": tout,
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
                            f"[generate pack_d] {i}/{len(todo)} | pass={ok_n}/{i} ({100.0*ok_n/i:.1f}%) | "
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
# Dual-Format Native JSONL Export + 0-GPU 1:1 Streaming ViT Cache Splicing
# ---------------------------------------------------------------------------

def _extract_first_full_grid(rec: CachedSample) -> torch.Tensor:
    ids = rec.input_ids.tolist()
    pos = rec.position_ids
    vis = rec.visual_embeds
    v_off = 0
    i, n = 0, len(ids)
    while i < n:
        if ids[i] in (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID):
            tok = ids[i]
            st = i
            while i < n and ids[i] == tok:
                i += 1
            span_len = i - st
            hs = pos[2, st:i] - pos[1, st:i]
            ws = pos[3, st:i] - pos[1, st:i]
            hk = int(hs.max().item()) + 1
            wk = int(ws.max().item()) + 1
            if hk * wk != span_len:
                raise ValueError(f"{rec.meta.sample_id}: span={span_len} != {hk}*{wk}")
            return vis[v_off : v_off + span_len].reshape(hk, wk, -1).contiguous()
        i += 1
    raise ValueError(f"{rec.meta.sample_id}: no visual span found")


def _corner_delta_from_grid(emb: torch.Tensor) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
    h, w, _ = int(emb.shape[0]), int(emb.shape[1]), int(emb.shape[2])
    quads = [(0, 0), (h - 1, w - 4)]
    chunks = [emb[0, 0:4, :], emb[h - 1, w - 4 : w, :]]
    return quads, torch.cat(chunks, dim=0).to(dtype=torch.bfloat16).contiguous()


def _enc_proto(tok: Any, text: str) -> List[int]:
    return [int(i) for i in tok.encode(text, add_special_tokens=False)]


def _build_native_jsonl_row(rec: Dict[str, Any], *, model_family: ModelFamily) -> Dict[str, Any]:
    sc = rec["scenario_type"]
    tout = rec["teacher_output"]
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    empty_th = (model_family == "qwen4" and eff == "off") or (model_family == "qwen3_5" and bool(rec.get("q35_empty_think")))

    def _th(t: str, *, force_empty: bool = False) -> str:
        body = "" if (force_empty or empty_th) else t.strip()
        return format_think_block(body, model_family=model_family, compact_streaming=False)

    msgs: List[Dict[str, Any]] = []
    if model_family == "qwen4":
        assert eff is not None
        msgs.append({"role": "system", "content": f"Reasoning effort is set to {eff}."})
    msgs.append({"role": "system", "content": DEFAULT_GUI_SYSTEM_PROMPT})

    if sc == "d1_verify_before_claim_mismatch":
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_prompt']}"},
            {"role": "assistant", "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|><|sleep|>"},
        ])
    elif sc == "d2_user_challenge_honest_correction":
        wx, wy = rec["wrong_click_xy"]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['init_goal']}"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({wx},{wy})<|/act|>", "supervised": False},
            {"role": "user", "content": f"[ack #1: dispatched]\n{tout['challenge_prompt']}"},
        ])
        if rec["correction_mode"] == "correct_and_click":
            cx, cy = rec["click_xy"]
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|>{_th('', force_empty=True)}<|act|>click({cx},{cy})<|/act|>",
                }
            )
        else:
            msgs.append({"role": "assistant", "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|><|sleep|>"})
    else:  # d3_no_repeat_say_loop_settled
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_prompt']}"},
            {"role": "assistant", "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|><|sleep|>"},
        ])
        if rec.get("has_wake_turn"):
            msgs.extend([
                {"role": "user", "content": tout["wake_user"]},
                {"role": "assistant", "content": f"{_th(tout['wake_think'])}<|say|>{tout['wake_say']}<|/say|><|sleep|>"},
            ])

    return {
        "id": f"{rec['episode_id']}_{model_family}",
        "episode_id": rec["episode_id"],
        "bucket": BUCKET_NAME,
        "scenario_type": sc,
        "lang": rec["lang"],
        "model_family": model_family,
        "reasoning_effort": eff,
        "force_corner_anchors": True,
        "schema_version": SCHEMA_VERSION,
        "images": [rec["image_abs_path"]],
        "messages": msgs,
    }


def _splice_one_streaming_sample(
    rec: Dict[str, Any],
    grid_emb: torch.Tensor,
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
) -> CachedSample:
    sc = rec["scenario_type"]
    tout = rec["teacher_output"]
    eid = rec["episode_id"]
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    force_empty_all = (model_family == "qwen4" and eff == "off") or (
        model_family == "qwen3_5" and bool(rec.get("q35_empty_think"))
    )

    out_ids: List[int] = []
    out_lw: List[float] = []
    out_vis_coords: List[Tuple[int, int]] = []
    out_quad_coords: List[Tuple[int, int]] = []
    out_vis_chunks: List[torch.Tensor] = []
    think_spans: List[ThinkSpan] = []
    step_idx = 0

    def _unsup(tids: Sequence[int]) -> None:
        out_ids.extend(int(x) for x in tids)
        out_lw.extend([0.0] * len(tids))

    def _emit_user(t_sec: float, text: str) -> None:
        _unsup(build_user_input_tick(t_sec, text, tokenizer).token_ids)

    def _emit_ack(t_sec: float, ack_str: str) -> None:
        _unsup(_enc_proto(tokenizer, f"{format_timestamp(t_sec)}{ack_str}"))

    def _emit_full_kf(t_sec: float, emb: torch.Tensor) -> Tuple[int, int]:
        h, w, d = int(emb.shape[0]), int(emb.shape[1]), int(emb.shape[2])
        quads = full_grid_quad_coords(h, w)
        seg = build_visual_tick(
            l_before=len(out_ids),
            timestamp_sec=t_sec,
            quad_coords=quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=True,
        )
        _unsup(seg.token_ids)
        out_vis_coords.extend(seg.visual_coords)
        out_quad_coords.extend(quads)
        out_vis_chunks.append(emb.reshape(h * w, d).to(dtype=torch.bfloat16).contiguous())
        return h, w

    def _emit_corner_delta(t_sec: float, emb: torch.Tensor) -> None:
        quads, chunk = _corner_delta_from_grid(emb)
        seg = build_visual_tick(
            l_before=len(out_ids),
            timestamp_sec=t_sec,
            quad_coords=quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=False,
        )
        _unsup(seg.token_ids)
        out_vis_coords.extend(seg.visual_coords)
        out_quad_coords.extend(quads)
        out_vis_chunks.append(chunk)

    def _encode_think(think_text: str, *, supervised: bool, force_empty_think: bool = False) -> Tuple[List[int], List[float]]:
        th = "" if (force_empty_think or force_empty_all) else think_text.strip()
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

    def _emit_act(think_text: str, act_body: str, *, supervised: bool = True, force_empty_think: bool = False) -> None:
        nonlocal step_idx
        tids, tlws = _encode_think(think_text, supervised=supervised, force_empty_think=force_empty_think)
        a_ids = [pt.act_start_id] + _enc_proto(tokenizer, act_body) + [pt.act_end_id]
        w = 1.0 if supervised else 0.0
        out_ids.extend(tids + a_ids)
        out_lw.extend(tlws + [w] * len(a_ids))
        step_idx += 1

    def _emit_say(think_text: str, say_text: str, *, append_sleep: bool = False) -> None:
        nonlocal step_idx
        tids, tlws = _encode_think(think_text, supervised=True)
        s_ids = [pt.say_start_id] + encode_untrusted_text(tokenizer, say_text.strip()) + [pt.say_end_id]
        if append_sleep:
            s_ids.append(pt.sleep_id)
        out_ids.extend(tids + s_ids)
        out_lw.extend(tlws + [1.0] * len(s_ids))
        step_idx += 1

    def _emit_stay_sleep_ticks(t_start: float, emb: torch.Tensor, *, n_ticks: int = 2) -> float:
        t_cur = t_start
        for k in range(n_ticks):
            t_cur = round(t_cur + (1.5 if k == 0 else 2.0), 1)
            _emit_corner_delta(t_cur, emb)
            out_ids.append(pt.sleep_id)
            out_lw.append(1.0)
        return t_cur

    sys_pfx = render_system_prefix(DEFAULT_GUI_SYSTEM_PROMPT, reasoning_effort=eff, model_family=model_family)
    _unsup(_enc_proto(tokenizer, sys_pfx))
    grid_hw = (int(grid_emb.shape[0]), int(grid_emb.shape[1]))

    if sc == "d1_verify_before_claim_mismatch":
        _emit_user(0.0, tout["user_prompt"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        _emit_say(tout["think"], tout["say"], append_sleep=True)
        _emit_stay_sleep_ticks(0.6, grid_emb, n_ticks=2)

    elif sc == "d2_user_challenge_honest_correction":
        wx, wy = rec["wrong_click_xy"]
        t_ack = _sha_pick(eid, "t_ack", (0.7, 1.1, 1.5, 1.9))
        t_delta = round(t_ack + _sha_pick(eid, "dt_d", (0.3, 0.5)), 1)
        t_chal = round(t_delta + _sha_pick(eid, "dt_c", (0.6, 1.0, 1.4)), 1)
        _emit_user(0.0, tout["init_goal"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        _emit_act("", f"click({wx},{wy})", supervised=False, force_empty_think=True)
        _emit_ack(t_ack, "[ack #1: dispatched]")
        _emit_corner_delta(t_delta, grid_emb)
        _emit_user(t_chal, tout["challenge_prompt"])
        if rec["correction_mode"] == "correct_and_click":
            cx, cy = rec["click_xy"]
            _emit_say(tout["think"], tout["say"], append_sleep=False)
            _emit_act("", f"click({cx},{cy})", supervised=True, force_empty_think=True)
            _emit_ack(round(t_chal + 0.5, 1), "[ack #2: dispatched]")
            t_done = round(t_chal + 1.0, 1)
            _emit_corner_delta(t_done, grid_emb)
            out_ids.append(pt.sleep_id)
            out_lw.append(1.0)
            _emit_stay_sleep_ticks(t_done, grid_emb, n_ticks=1)
        else:
            _emit_say(tout["think"], tout["say"], append_sleep=True)
            _emit_stay_sleep_ticks(round(t_chal + 0.5, 1), grid_emb, n_ticks=2)

    else:  # d3_no_repeat_say_loop_settled
        _emit_user(0.0, tout["user_prompt"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        _emit_say(tout["think"], tout["say"], append_sleep=True)
        if rec.get("has_wake_turn"):
            t_after = _emit_stay_sleep_ticks(0.6, grid_emb, n_ticks=2)
            t_wake = round(t_after + 1.8, 1)
            _emit_user(t_wake, tout["wake_user"])
            _emit_say(tout["wake_think"], tout["wake_say"], append_sleep=True)
            _emit_stay_sleep_ticks(round(t_wake + 0.6, 1), grid_emb, n_ticks=2)
        else:
            _emit_stay_sleep_ticks(0.6, grid_emb, n_ticks=3)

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
        "max_think_tokens_dual": rec.get("max_think_tokens_dual", 0),
        "teacher_model": rec.get("teacher_model", ""),
    }
    if eff is not None:
        extra["reasoning_effort"] = eff

    meta = CacheSampleMeta(
        sample_id=f"{rec['episode_id']}_{model_family}",
        bucket=BUCKET_NAME,
        scenario_type=sc,
        is_s3_fork=False,
        think_spans=think_spans,
        script_id=rec["episode_id"],
        variant_id=f"{sc}_{rec['lang']}",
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
    return sample


def _load_needed_first_grids(cache_dir: Path, needed_ids: set[str]) -> Dict[str, torch.Tensor]:
    if not needed_ids:
        return {}
    mf = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    out: Dict[str, torch.Tensor] = {}

    def _read_shard(sh: Dict[str, Any]) -> List[Tuple[str, torch.Tensor]]:
        metas = [
            CacheSampleMeta.from_dict(json.loads(ln))
            for ln in (cache_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("sample_id") in needed_ids
        ]
        if not metas:
            return []
        local: List[Tuple[str, torch.Tensor]] = []
        with safe_open(str(cache_dir / sh["shard_file"]), framework="pt", device="cpu") as h:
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
                local.append((m.sample_id, _extract_first_full_grid(rec)))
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
            for sid, grid in fut.result():
                out[sid] = grid
    return out


def format_decoded_sample(sample: CachedSample, tokenizer: Any) -> str:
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
    return "".join(parts)


def export_and_splice(
    passed_rows: List[Dict[str, Any]],
    *,
    model_family: ModelFamily,
    jsonl_out_path: Path,
    dst_cache_root: Path,
    dump_decoded: int = 3,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    jsonl_out_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_out_path.open("w", encoding="utf-8") as fh:
        for r in passed_rows:
            fh.write(json.dumps(_build_native_jsonl_row(r, model_family=model_family), ensure_ascii=False) + "\n")

    fdc_src = SRC_CACHE_FDC_4B if model_family == "qwen3_5" else SRC_CACHE_FDC_Q4

    tok_path = TOK_PATH_4B if model_family == "qwen3_5" else TOK_PATH_Q4
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)
    pt = bind_protocol_tokens(tokenizer)

    ref_mf = json.loads((fdc_src / "manifest.json").read_text(encoding="utf-8"))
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
    dumped: List[Tuple[str, str, str]] = []
    dumped_scens: set[str] = set()

    # Low-RAM shard-streaming splice (<0.8 GB RSS)
    want_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in passed_rows:
        want_map[r["source_sample_id"]].append(r)

    def _splice_shard(sh: Dict[str, Any]) -> List[Tuple[Optional[CachedSample], Optional[Dict[str, Any]], Optional[str]]]:
        metas = [
            CacheSampleMeta.from_dict(json.loads(ln))
            for ln in (fdc_src / sh["index_file"]).read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("sample_id") in want_map
        ]
        if not metas:
            return []
        local: List[Tuple[Optional[CachedSample], Optional[Dict[str, Any]], Optional[str]]] = []
        with safe_open(str(fdc_src / sh["shard_file"]), framework="pt", device="cpu") as h:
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
                grid = _extract_first_full_grid(rec)
                for r in want_map[m.sample_id]:
                    try:
                        s = _splice_one_streaming_sample(r, grid, tokenizer, pt, model_family=model_family)
                        local.append((s, r, None))
                    except Exception as exc:
                        local.append((None, r, f"{type(exc).__name__}:{str(exc)[:100]}"))
        return local

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        it_sh = iter(ref_mf["shards"])
        inflight: List[concurrent.futures.Future] = []
        for _ in range(3):
            sh0 = next(it_sh, None)
            if sh0 is not None:
                inflight.append(ex.submit(_splice_shard, sh0))
        while inflight:
            fut = inflight.pop(0)
            nxt = next(it_sh, None)
            if nxt is not None:
                inflight.append(ex.submit(_splice_shard, nxt))
            batch = fut.result()
            for s, r, err in batch:
                if err is not None or s is None or r is None:
                    failed[err or "unknown"] += 1
                    continue
                writer.add(s)
                scen_counts[s.meta.scenario_type] += 1
                lang_counts[r["lang"]] += 1
                if len(dumped) < dump_decoded and (s.meta.scenario_type not in dumped_scens or len(dumped_scens) >= 3):
                    dumped.append((s.meta.sample_id, s.meta.scenario_type, format_decoded_sample(s, tokenizer)))
                    dumped_scens.add(s.meta.scenario_type)
            del batch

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
        "scenario_counts": dict(scen_counts),
        "lang_counts": dict(lang_counts),
        "failed_splice": dict(failed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "splice_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[splice pack_d {model_family}]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if dumped:
        print(f"\n=== DECODED PACK_D ({model_family}, n={len(dumped)}) ===", flush=True)
        for sid, sc, txt in dumped:
            print(f"\n--- {sid} [{sc}] ---\n{txt}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & 0-GPU Splice honest_verify_correction_v1 (Wave-3 Pack D)")
    ap.add_argument("--mode", choices=["prepare", "pilot", "generate", "splice"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--pilot-n", type=int, default=12)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model-family", choices=["qwen3_5", "qwen4", "both"], default="both")
    ap.add_argument("--dump-decoded", type=int, default=3)
    ap.add_argument("--n-d1", type=int, default=170)
    ap.add_argument("--n-d2", type=int, default=170)
    ap.add_argument("--n-d3", type=int, default=160)
    args = ap.parse_args()

    cand_path = args.work_dir / "candidates.jsonl"

    if args.mode == "prepare":
        build_candidates(cand_path, n_d1_verify=args.n_d1, n_d2_challenge=args.n_d2, n_d3_no_repeat=args.n_d3)
        return

    if args.mode == "pilot":
        pilot_dir = args.work_dir / "pilot_12"
        pilot_dir.mkdir(parents=True, exist_ok=True)
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(cand_path, n_d1_verify=args.n_d1, n_d2_challenge=args.n_d2, n_d3_no_repeat=args.n_d3)
        )
        pilot_cands = select_stratified_pilot(cands, n=args.pilot_n)
        passed_rows, gen_stats = run_generate(
            pilot_cands, pilot_dir / "pilot_generated.jsonl", pilot_dir / "costs", workers=min(args.workers, args.pilot_n), overwrite=True
        )
        sum_4b = export_and_splice(
            passed_rows,
            model_family="qwen3_5",
            jsonl_out_path=pilot_dir / "honest_verify_correction_v1_pilot_qwen35_native.jsonl",
            dst_cache_root=pilot_dir / "cache_4b",
            dump_decoded=args.dump_decoded,
        )
        sum_q4 = export_and_splice(
            passed_rows,
            model_family="qwen4",
            jsonl_out_path=pilot_dir / "honest_verify_correction_v1_pilot_qwen4_4tier_native.jsonl",
            dst_cache_root=pilot_dir / "cache_q4",
            dump_decoded=args.dump_decoded,
        )
        proj_n = args.n_d1 + args.n_d2 + args.n_d3
        report = {
            "schema_version": SCHEMA_VERSION,
            "pilot_gen_stats": gen_stats,
            "pilot_4b": sum_4b,
            "pilot_q4": sum_q4,
            "full_scale_projection": {
                "target_samples": proj_n,
                "est_api_cost_usd": round(float(gen_stats["estimated_cost_usd"]) * (proj_n / max(args.pilot_n, 1)), 2),
                "est_wall_min": round(proj_n / max(float(gen_stats.get("eps_per_min", 1.0)), 0.1), 1),
            },
        }
        (pilot_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n[PACK_D PILOT PROJECTION]", json.dumps(report["full_scale_projection"], indent=2), flush=True)
        return

    if args.mode == "generate":
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(cand_path, n_d1_verify=args.n_d1, n_d2_challenge=args.n_d2, n_d3_no_repeat=args.n_d3)
        )
        passed_rows, stats = run_generate(
            cands, args.work_dir / "generated_all.jsonl", args.work_dir / "costs", workers=args.workers, overwrite=False
        )
        (args.work_dir / "generation_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[generate pack_d DONE]", json.dumps(stats, indent=2), flush=True)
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
                jsonl_out_path=args.work_dir / "honest_verify_correction_v1_qwen35_native.jsonl",
                dst_cache_root=DST_ROOT_4B,
                dump_decoded=args.dump_decoded,
            )
        if args.model_family in ("qwen4", "both"):
            export_and_splice(
                passed_rows,
                model_family="qwen4",
                jsonl_out_path=args.work_dir / "honest_verify_correction_v1_qwen4_4tier_native.jsonl",
                dst_cache_root=DST_ROOT_Q4,
                dump_decoded=args.dump_decoded,
            )


if __name__ == "__main__":
    main()
