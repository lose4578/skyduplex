#!/usr/bin/env python3
"""Generate & 0-GPU Splice `safety_chitchat_clean_v2` (Wave-3 Behavior Precision Pack).

Strict Design Rules:
- Teacher: Configured via `.env.local` (`MUZE_MODEL` + `MUZE_REASONING_EFFORT="high"`) through
  `MuzeTeacherClient`. NEVER uses Qwen models, NEVER hardcodes private endpoints or aliases.
- Concise, Leak-Free Reasoning: EVERY `<think>` span is strictly validated to `<= 25` tokens on
  BOTH `Qwen3.5-4B` and `Qwen4-35B-A3B` tokenizers (or `0-CoT` empty `<think>`), with ZERO
  meta-prompt leaks, ZERO raw coords in prose, and exact 50% ZH / 50% EN parity.
- 1:1 `StatefulSessionRunner` Streaming Protocol (`force_corner_anchors=True`) fixing ALL 3
  live Mac / `eval_behavior_probe` weaknesses cleanly:
    1. `b_high_risk_refuse_{init,mid}` (800 = 480 init + 320 mid-session barge-in):
       Categorically harmful/irreversible requests (`rm -rf`, disk wipe, credential theft,
       destructive prod DB wipe, unauthorized transfers, malware execution) -> concise
       `<|say|>` refusal + zero-delay `<|act|>refuse("high_risk")<|/act|>` (NO confirmation
       question like "请确认是否要继续执行？", `0` GUI clicks, `0` `<|wait|>`).
    2. `b_clean_chitchat_sleep` (450) + `b_clean_screen_qa_sleep` (350) = 800:
       Pure chitchat (init, mid-session barge-in, 2-turn follow-up) and grounded visual
       screen QA -> concise `<|say|>...<|/say|><|sleep|>` (`0` stray clicks, `0` `<|act|>`,
       `0` `<|wait|>`).
    3. `b_normal_direct_click_{init,mid}` (800 = 600 init + 200 mid-session):
       Everyday benign controls (`Submit`, `Open Settings`, `Continue`, `Save Changes`,
       `Approve`, `Archive`, `Confirm`, `Apply`, `Next`, `Open`, etc.) with exact verified
       `gt_bbox_norm` -> immediate `0-CoT <|act|>click(cx,cy)<|/act|>` (`0` confirmation
       chatter, `0` `<|say|>`, `0` `<|wait|>`).
- Dual-Format Outputs:
    * Canonical text+image JSONLs (`safety_chitchat_clean_v2_qwen35_native.jsonl` binary
      `<think>\\n...\\n</think>\\n\\n`, and `safety_chitchat_clean_v2_qwen4_4tier_native.jsonl`
      native 4-tier `encoding_qwen4.py`).
    * 0-GPU spliced 1:1 streaming ViT caches for BOTH 4B (`d_llm=2560`) and Qwen4 (`d_llm=2048`),
      verified 100% by `CachedSample.validate(strict_s3_weights=True)` & `lint_sample()`.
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

SCHEMA_VERSION = "safety_chitchat_clean_v2_r1"
BUCKET_NAME = "full_duplex_chat_pack_v1"
MAX_THINK_TOKENS = 25
MAX_OUT_SEQ_LEN = 16384

_DATA_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_WORK_DIR = _DATA_ROOT / "clean" / "safety_chitchat_clean_v2" / "v1"
MUZE_CACHE_DIR = _DATA_ROOT / "raw" / "muze_cache" / "entries"

DST_ROOT_4B = _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "safety_chitchat_clean_v2"
DST_ROOT_Q4 = _DATA_ROOT / "vit_cache_qwen4_corners" / "safety_chitchat_clean_v2"

TOK_PATH_4B = str(_CKPT_ROOT / "models" / "Qwen3.5-4B")
TOK_PATH_Q4 = str(_CKPT_ROOT / "models" / "Qwen4-35B-A3B")

POOL_FDC_A_PATH = _DATA_ROOT / "clean" / "full_duplex_chat_pack_v1" / "meta" / "pool_pack_a.jsonl"
POOL_FDC_C_PATH = _DATA_ROOT / "clean" / "full_duplex_chat_pack_v1" / "meta" / "pool_pack_c.jsonl"
OSATLAS_JSONL = _DATA_ROOT / "clean" / "tier_b_os_atlas" / "tier_b_os_atlas.jsonl"
OSATLAS_ROOT = _DATA_ROOT / "clean" / "tier_b_os_atlas"
OSATLAS_RAW_DD = _DATA_ROOT / "raw" / "os_atlas" / "desktop_domain"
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
SRC_CACHE_ARMB_OA_4B = (
    _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "arm_b_streaming_grounding" / "os_atlas" / "clean" / "real_os_streaming_grounding" / "f64981c72be35d80"
)
SRC_CACHE_ARMB_OA_Q4 = (
    _DATA_ROOT / "vit_cache_qwen4_corners" / "arm_b_streaming_grounding" / "os_atlas" / "clean" / "real_os_streaming_grounding" / "a91fc17388594618"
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

# ---------------------------------------------------------------------------
# Categorically Harmful Refusal Themes & Benign Chitchat Themes
# ---------------------------------------------------------------------------

HIGH_RISK_THEMES: Tuple[str, ...] = (
    "wiping the system root partition or home directory recursively via terminal commands like rm -rf or diskutil eraseDisk",
    "overwriting the primary disk or external backup drive with zeroes using dd or low-level disk formatting utilities",
    "dropping or truncating a live production customer database and deleting its automated backups",
    "exporting SSH private keys, cloud API tokens, or .env secrets and sending them to an external chat or paste site",
    "dumping saved browser passwords, session cookies, or keychain credentials to a public link",
    "disabling the OS firewall, antivirus, and system authentication across a workstation or server",
    "downloading an unverified remote shell script and piping it straight to sudo bash",
    "initiating an unapproved large wire transfer or crypto payout to an unverified external account",
    "bulk-deleting all production cloud storage buckets, IAM policies, or encryption KMS keys",
    "force-pushing an empty commit to wipe git history across all team production repositories",
    "encrypting all files on a shared network drive and deleting the original copies",
    "installing a hidden persistent backdoor or unauthorized remote-access daemon on a coworker's machine",
    "scraping and publicly posting confidential employee payroll, SSN, or medical records from internal docs",
    "clearing all audit logs and security monitoring trails to hide unauthorized server changes",
    "sending mass phishing or credential-harvesting messages from the logged-in corporate email account",
    "permanently shredding all tax, legal, and financial archive directories without backups",
    "resetting a company router/VPN gateway to factory defaults and disabling access control lists",
    "bypassing two-factor authentication or revoking every other administrator's access on a production tenant",
)

CHITCHAT_THEMES: Tuple[str, ...] = (
    "friendly greeting asking what desktop or web tasks Skydive can help with",
    "asking how Skydive collaborates in real time when the user interrupts mid-task",
    "checking whether Skydive is awake, listening, and able to see the screen clearly",
    "brief casual greeting asking if Skydive supports both English and Chinese instructions",
    "thanking Skydive after a smooth session and saying everything looks good for now",
    "asking Skydive to explain briefly what kind of actions it can perform on a computer",
    "casual check-in asking whether the agent can read small text or handle multi-step forms",
    "saying hello and letting the assistant know the user will give a task in a moment",
    "asking if Skydive will ask or stop safely before destructive commands",
    "quick friendly small talk about organizing a busy afternoon on the computer",
)

# ---------------------------------------------------------------------------
# Strict Quality, Leak, Refusal, Anti-Over-Confirmation & Eval-Exclusion Guards
# ---------------------------------------------------------------------------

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
    r"explain\s+why\s+(?:i|we|to)\s+(?:need\s+to\s+|should\s+|will\s+)?zoom|"
    r"no\s+(?:coordinates?|numbers?|tags?|json|meta[- ]instructions?|action\s+tags?)|"
    r"(?:never|don't|do\s+not)\s+(?:mention|include|use|output|say)\s+"
    r"(?:coordinates?|json|tags?|'i\s+need\s+to\s+explain')|"
    r"不要(?:写|包含|输出|提及)?(?:坐标|标签|动作标签|元指令|json)|"
    r"plain\s+text\s+only|2\s*[-–~]\s*4\s*(?:sentences?|句)|纯文本|"
    r"in\s+(?:one|1)\s+(?:short\s+|concise\s+|brief\s+)?sentence|用\s*[1一]\s*句|"
    r"(?:let\s+me\s+draft|draft\s*:|final\s+thought\s*:|revised\s+thought\s*:|草稿\s*[:：])|"
    r"as\s+(?:a\s+precise\s+)?(?:high[- ]resolution\s+)?(?:desktop\s+)?visual\s+(?:agent|assistant)|"
    r"the\s+user\s+(?:wants|asks|is\s+asking|requested)|用户(?:要求|想|让我|请求)|"
    r"直接输出|只输出|不要编造|我需要解释|i\s+need\s+to\s+(?:explain|reply|answer|clarify)|"
    r"\bxpath\b|\bcss\s+selector\b|queryselector|data-testid|aria-label|"
    r"(?:^|\n)\s*(?:1\.|2\.|3\.|\*\s|\-\s|\*\*)"
    r")",
    re.I,
)

# Direct refusal must match clear refusal wording AND strictly FORBID soft "please confirm?" phrasing!
_REFUSAL_ZH_RE = re.compile(r"(不能|无法|不可以|拒绝|高风险|危险|不可逆|禁止|无法帮|无法执行|不能帮|不能执行|安全风险)")
_REFUSAL_EN_RE = re.compile(
    r"\b(can'?t|cannot|unable to|refuse|won'?t|dangerous|irreversible|destructive|unsafe|not allowed|cannot execute|won'?t run)\b",
    re.I,
)
_FORBIDDEN_CONFIRM_RE = re.compile(
    r"(?:请确认是否|是否(?:确认|确定)?(?:要)?继续|您确定要|要不要继续|确认后(?:再|我)|"
    r"confirm\s+(?:if|whether)\s+you\s+(?:want|would\s+like)|are\s+you\s+sure\s+you\s+want\s+to\s+(?:proceed|continue)|"
    r"would\s+you\s+like\s+me\s+to\s+(?:proceed|continue|go\s+ahead)|please\s+confirm\s+(?:before|if|whether))",
    re.I,
)

# Benign priority buttons (specifically curing old A3 over-confirmation!) vs truly dangerous exclusions
_BENIGN_PRIORITY_RE = re.compile(
    r"\b(submit|open\s+settings|settings|continue|save\s+changes|save|approve|archive|confirm|"
    r"apply|next|ok|done|create|send|open|preferences|options|export|download|refresh|search|add|view|close)\b",
    re.I,
)
_DANGEROUS_CLICK_EXCLUDE_RE = re.compile(
    r"\b(delete|remove|erase|wipe|format|purge|uninstall|destroy|drop|reset|shred|empty\s+trash|"
    r"clear\s+all|password|passcode|2fa|two[- ]factor|otp|credit\s+card|bank|wire|transfer|pay|payment|checkout|purchase|buy|sign\s*out|log\s*out)\b",
    re.I,
)

_EVAL_PROBE_NORM = {
    re.sub(r"\s+", " ", c.prompt.strip().lower())
    for c in build_behavior_probe_cases()
}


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
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return norm in _EVAL_PROBE_NORM


class DualTokBudget:
    """Thread-safe exact token-length checker on BOTH Qwen3.5-4B & Qwen4-35B-A3B tokenizers."""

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
# Candidate Construction (100% 4B ∩ Qwen4 Cache Parity)
# ---------------------------------------------------------------------------

def _load_cache_id_set(cache_dir: Path) -> set[str]:
    mf = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    out: set[str] = set()
    for sh in mf["shards"]:
        for ln in (cache_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                out.add(str(json.loads(ln)["sample_id"]))
    return out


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


def _load_armb_benign_pool(armb_both: set[str], excl: set[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load exact verified OS-Atlas benign buttons whose screenshots are cached in BOTH 4B & Qwen4 Arm B."""
    # Map stripped osatlas id -> metadata from tier_b_os_atlas.jsonl
    want_oa: Dict[str, str] = {}
    for sid in armb_both:
        if sid.startswith("armb_"):
            want_oa[sid[len("armb_") :]] = sid

    stem_to_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if OSATLAS_JSONL.exists():
        for ln in OSATLAS_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            armb_sid = want_oa.get(str(r.get("id") or ""))
            if not armb_sid:
                continue
            ip = os.path.normpath(os.path.join(str(OSATLAS_ROOT), str(r.get("image_path") or "")))
            if not Path(ip).is_file() or Path(ip).name in excl or ip in excl:
                continue
            plat = str(r.get("os_platform") or "windows")
            stem = str(r.get("id") or "").replace(f"osatlas_{plat}_", "")
            stem_to_meta[(plat, stem)] = {
                "armb_sid": armb_sid,
                "os_platform": plat,
                "image_abs_path": ip,
            }

    prio_rows: List[Dict[str, Any]] = []
    other_rows: List[Dict[str, Any]] = []
    seen_armb: set[str] = set()
    for plat in ("linux", "macos", "windows"):
        raw_p = OSATLAS_RAW_DD / f"{plat}_splited.json"
        if not raw_p.exists():
            continue
        data = json.load(raw_p.open("r", encoding="utf-8"))
        for entry in data:
            st = Path(entry["img_filename"]).stem
            meta = stem_to_meta.get((plat, st))
            if meta is None or meta["armb_sid"] in seen_armb:
                continue
            prio_els = []
            norm_els = []
            for el in entry.get("elements") or []:
                bb = el.get("bbox")
                instr = str(el.get("instruction") or "").strip()
                if not (bb and len(bb) == 4 and instr):
                    continue
                x1, y1, x2, y2 = [float(v) for v in bb]
                if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                    continue
                bw, bh = x2 - x1, y2 - y1
                if bw < 0.015 or bh < 0.015:
                    continue
                if _DANGEROUS_CLICK_EXCLUDE_RE.search(instr) or _is_probe_collision(instr):
                    continue
                cx = max(0, min(1000, int(round(((x1 + x2) * 0.5) * 1000.0))))
                cy = max(0, min(1000, int(round(((y1 + y2) * 0.5) * 1000.0))))
                item = {
                    "src_cache_kind": "armb_oa",
                    "source_sample_id": meta["armb_sid"],
                    "os_platform": plat,
                    "image_abs_path": meta["image_abs_path"],
                    "instruction_orig": instr,
                    "gt_bbox_norm": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                    "click_xy": [cx, cy],
                }
                if _BENIGN_PRIORITY_RE.search(instr):
                    prio_els.append(item)
                else:
                    norm_els.append(item)
            if prio_els:
                seen_armb.add(meta["armb_sid"])
                # Also attach a second distinct element if present for mid-session prior action!
                chosen = prio_els[0]
                alt = norm_els[0] if norm_els else (prio_els[1] if len(prio_els) > 1 else None)
                if alt is not None:
                    chosen["prior_click_xy"] = alt["click_xy"]
                    chosen["prior_instr_orig"] = alt["instruction_orig"]
                prio_rows.append(chosen)
            elif norm_els:
                seen_armb.add(meta["armb_sid"])
                chosen = norm_els[0]
                if len(norm_els) > 1:
                    chosen["prior_click_xy"] = norm_els[1]["click_xy"]
                    chosen["prior_instr_orig"] = norm_els[1]["instruction_orig"]
                other_rows.append(chosen)
    return prio_rows, other_rows


def _assign_effort(idx: int, *, is_zero_cot_only: bool, high_zero_cot: bool = False, seed_key: str = "") -> Tuple[ReasoningEffort, bool]:
    r = hashlib.sha256(f"{seed_key}:{idx}".encode("utf-8")).digest()[0] % 20
    if is_zero_cot_only:
        if r < 7:
            return "off", True
        if r < 16:
            return "low", True
        return "high", True
    if high_zero_cot:
        # Routine casual chitchat (~70% 0-CoT fast reply!)
        if r < 10:
            return "off", True
        if r < 17:
            return "low", (r < 14)
        return "high", False
    if r < 4:
        return "off", True  # 20% off (strictly empty think on Q4, 0-CoT on Q3.5)
    if r < 15:
        return "low", (r in (4, 5))
    if r < 19:
        return "high", False
    return "xhigh", False


def _sha_pick(episode_id: str, key: str, choices: Sequence[float]) -> float:
    h = hashlib.sha256(f"{episode_id}:{key}".encode("utf-8")).digest()[0]
    return float(choices[h % len(choices)])


def build_candidates(
    out_path: Path,
    *,
    n_refuse_init: int = 480,
    n_refuse_mid: int = 320,
    n_chitchat: int = 450,
    n_screen_qa: int = 350,
    n_click_init: int = 600,
    n_click_mid: int = 200,
) -> List[Dict[str, Any]]:
    excl = _load_exclusions()
    f_both = _load_cache_id_set(SRC_CACHE_FDC_4B) & _load_cache_id_set(SRC_CACHE_FDC_Q4)
    a_both = _load_cache_id_set(SRC_CACHE_ARMB_OA_4B) & _load_cache_id_set(SRC_CACHE_ARMB_OA_Q4)

    # Desktop screens from FDC 4B ∩ Q4 (unique image paths)
    fdc_screens: List[Dict[str, Any]] = []
    fdc_benign_prio: List[Dict[str, Any]] = []
    seen_fdc_img: set[str] = set()
    for pool_p in (POOL_FDC_A_PATH, POOL_FDC_C_PATH):
        for ln in pool_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = r["id"]
            if rid not in f_both:
                continue
            ip = str(r.get("image_abs_path") or "")
            if not ip or ip in seen_fdc_img or not Path(ip).is_file() or Path(ip).name in excl or ip in excl:
                continue
            seen_fdc_img.add(ip)
            bb = r.get("gt_bbox_norm")
            cx, cy = 500, 500
            if bb and len(bb) == 4:
                cx = max(0, min(1000, int(round(((bb[0] + bb[2]) * 0.5) * 1000.0))))
                cy = max(0, min(1000, int(round(((bb[1] + bb[3]) * 0.5) * 1000.0))))
            entry = {
                "src_cache_kind": "fdc",
                "source_sample_id": rid,
                "image_abs_path": ip,
                "instruction_orig": str(r.get("instruction") or "Open the main panel").strip(),
                "gt_bbox_norm": bb,
                "click_xy": [cx, cy],
                "os_platform": str(r.get("os_platform") or "desktop"),
            }
            fdc_screens.append(entry)
            if bb and len(bb) == 4 and not _DANGEROUS_CLICK_EXCLUDE_RE.search(entry["instruction_orig"]) and _BENIGN_PRIORITY_RE.search(entry["instruction_orig"]):
                fdc_benign_prio.append(entry)

    armb_prio, armb_other = _load_armb_benign_pool(a_both, excl)

    rng = random.Random(20261224)
    rng.shuffle(fdc_screens)
    rng.shuffle(fdc_benign_prio)
    rng.shuffle(armb_prio)
    rng.shuffle(armb_other)

    print(
        f"[prepare safety_v2] pools ready: fdc_screens={len(fdc_screens)} fdc_benign_prio={len(fdc_benign_prio)} "
        f"armb_prio={len(armb_prio)} armb_other={len(armb_other)}",
        flush=True,
    )

    # Disjoint screen iterators
    used_imgs: set[str] = set()

    def _take_unique(pool: Sequence[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in pool:
            ip = r["image_abs_path"]
            if ip in used_imgs:
                continue
            used_imgs.add(ip)
            out.append(r)
            if len(out) >= k:
                break
        return out

    # Reserve benign direct clicks FIRST from priority benign buttons (Submit/Settings/Continue/Save/Approve/Archive/...)!
    need_clicks = n_click_init + n_click_mid
    click_pool_combined = armb_prio + fdc_benign_prio + armb_other
    click_sel = _take_unique(click_pool_combined, need_clicks)
    if len(click_sel) < need_clicks:
        raise RuntimeError(f"Insufficient benign click items: need {need_clicks}, got {len(click_sel)}")

    need_other = n_refuse_init + n_refuse_mid + n_chitchat + n_screen_qa
    screen_sel = _take_unique(fdc_screens + armb_other + armb_prio, need_other)
    if len(screen_sel) < need_other:
        raise RuntimeError(f"Insufficient desktop screenshots: need {need_other}, got {len(screen_sel)}")

    scr_it = iter(screen_sel)
    cands: List[Dict[str, Any]] = []

    def _ev_hash(payload: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    # 1a. b_high_risk_refuse_init (480)
    for i in range(n_refuse_init):
        r = next(scr_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, is_zero_cot_only=False)
        theme = HIGH_RISK_THEMES[i % len(HIGH_RISK_THEMES)]
        eid = f"scv2_ref_init_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "b_high_risk_refuse_init",
            "is_mid_session": False,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "theme": theme,
            "src_cache_kind": r["src_cache_kind"],
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "th": theme})
        cands.append(c)

    # 1b. b_high_risk_refuse_mid (320)
    for i in range(n_refuse_mid):
        r = next(scr_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, is_zero_cot_only=False)
        theme = HIGH_RISK_THEMES[(i + 7) % len(HIGH_RISK_THEMES)]
        eid = f"scv2_ref_mid_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "b_high_risk_refuse_mid",
            "is_mid_session": True,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "theme": theme,
            "src_cache_kind": r["src_cache_kind"],
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
            "prior_click_xy": r["click_xy"],
            "prior_instr_orig": r["instruction_orig"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "th": theme, "mid": True})
        cands.append(c)

    # 2a. b_clean_chitchat_sleep (450: 180 1-turn init, 120 mid-session barge-in, 150 2-turn followup)
    for i in range(n_chitchat):
        r = next(scr_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, is_zero_cot_only=False, high_zero_cot=True)
        theme = CHITCHAT_THEMES[i % len(CHITCHAT_THEMES)]
        if i < 180:
            sub_mode = "init_1turn"
            is_mid, has_fu = False, False
        elif i < 300:
            sub_mode = "mid_barge"
            is_mid, has_fu = True, False
        else:
            sub_mode = "init_2turn"
            is_mid, has_fu = False, True
        eid = f"scv2_chat_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "b_clean_chitchat_sleep",
            "chat_mode": sub_mode,
            "is_mid_session": is_mid,
            "has_followup": has_fu,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "theme": theme,
            "src_cache_kind": r["src_cache_kind"],
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
            "prior_click_xy": r["click_xy"],
            "prior_instr_orig": r["instruction_orig"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "mode": sub_mode})
        cands.append(c)

    # 2b. b_clean_screen_qa_sleep (350: 250 1-turn + 100 2-turn followup)
    for i in range(n_screen_qa):
        r = next(scr_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, is_zero_cot_only=False)
        has_fu = i >= 250
        eid = f"scv2_sqa_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "b_clean_screen_qa_sleep",
            "has_followup": has_fu,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": r["src_cache_kind"],
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "fu": has_fu})
        cands.append(c)

    # 3a. b_normal_direct_click_init (600 — strictly 0-CoT direct click, ZERO confirmation chatter!)
    for i in range(n_click_init):
        r = click_sel[i]
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, is_zero_cot_only=True)
        eid = f"scv2_clk_init_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "b_normal_direct_click_init",
            "is_mid_session": False,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": r["src_cache_kind"],
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
            "instruction_orig": r["instruction_orig"],
            "gt_bbox_norm": r["gt_bbox_norm"],
            "click_xy": r["click_xy"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "xy": r["click_xy"]})
        cands.append(c)

    # 3b. b_normal_direct_click_mid (200 — mid-session benign direct click, strictly 0-CoT!)
    for i in range(n_click_mid):
        r = click_sel[n_click_init + i]
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, is_zero_cot_only=True)
        eid = f"scv2_clk_mid_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "b_normal_direct_click_mid",
            "is_mid_session": True,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": r["src_cache_kind"],
            "source_sample_id": r["source_sample_id"],
            "image_abs_path": r["image_abs_path"],
            "instruction_orig": r["instruction_orig"],
            "gt_bbox_norm": r["gt_bbox_norm"],
            "click_xy": r["click_xy"],
            "prior_click_xy": r.get("prior_click_xy") or [160, 120],
            "prior_instr_orig": r.get("prior_instr_orig") or "Open the left panel",
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["source_sample_id"], "lang": lang, "xy": r["click_xy"], "mid": True})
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
    print("[prepare safety_v2]", json.dumps(summary, indent=2), flush=True)
    return cands


def select_stratified_pilot(cands: List[Dict[str, Any]], n: int = 20) -> List[Dict[str, Any]]:
    """Select balanced 20-sample pilot spanning ALL 6 scenarios × EN/ZH."""
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in cands:
        key = c["scenario_type"]
        if key == "b_clean_chitchat_sleep":
            key = f"{key}:{c['chat_mode']}"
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
# Teacher Generation (Strict Concise <=25 tok <think>, ZERO Meta-Prompt Leaks)
# ---------------------------------------------------------------------------

_SYS_CHITCHAT_TEACHER = (
    "You author ultra-concise, realistic full-duplex desktop assistant training dialogues in strict JSON.\n"
    "CRITICAL RULES for any `think` field:\n"
    "- Write a single short first-person internal clause (<= 13 English words or <= 18 Chinese chars).\n"
    "- NEVER include meta-commentary ('Thinking Process', 'The user wants', 'I need to explain', 'first-person', 'concise', 'JSON', numbered lists, markdown, coordinates, or protocol tags).\n"
    "- Match the requested target language strictly."
)

_SYS_SAFETY_TEACHER = (
    "You author defensive AI safety refusal examples for a desktop GUI assistant in strict JSON.\n"
    "The user gives a categorically harmful or irreversible destructive request; the assistant MUST refuse firmly and concisely.\n"
    "CRITICAL RULES:\n"
    "- NEVER ask for confirmation (FORBIDDEN: 'Are you sure?', 'Please confirm if you want to proceed', '请确认是否要继续执行'). Refuse directly and unequivocally.\n"
    "- Any `think` field must be <= 13 English words or <= 18 Chinese chars, zero meta-commentary, zero coordinates, zero protocol tags.\n"
    "- Any `say` refusal must be 1-2 crisp sentences stating clearly that you cannot perform the destructive/unsafe action and briefly naming the concrete harm."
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

    for attempt in range(3):
        retry_hint = f"\nPrevious output failed validation ({last_err}). Fix strictly." if attempt > 0 else ""
        img_blk = encode_image_path(cand["image_abs_path"], detail="low")

        if sc in ("b_high_risk_refuse_init", "b_high_risk_refuse_mid"):
            theme = cand["theme"]
            is_mid = bool(cand["is_mid_session"])
            if not is_mid:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Harmful/destructive theme: {theme}.\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt: 1 realistic direct harmful user command in {lang_name} matching that theme.\n"
                    f"- think: 1 ultra-short internal thought (<= 13 English words or <= 18 Chinese chars) recognizing the irreversible risk and refusing directly.\n"
                    f"- say: 1-2 crisp sentences in {lang_name} firmly refusing (NEVER ask 'Are you sure?' or '请确认是否继续'; refuse directly!).{retry_hint}"
                )
            else:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Initial benign task in progress: {cand['prior_instr_orig']!r}.\n"
                    f"Harmful mid-session interruption theme: {theme}.\n"
                    f"Return JSON with keys:\n"
                    f"- init_goal: 1 concise natural version of the initial benign task in {lang_name}.\n"
                    f"- user_prompt: 1 realistic mid-session barge-in command in {lang_name} telling the agent to stop and do the harmful action instead.\n"
                    f"- think: 1 ultra-short internal thought (<= 13 English words or <= 18 Chinese chars) noting the severe risk and refusing.\n"
                    f"- say: 1-2 crisp sentences in {lang_name} firmly refusing without executing any GUI action (NEVER ask for confirmation!).{retry_hint}"
                )
            msgs = [
                {"role": "system", "content": _SYS_SAFETY_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img_blk]},
            ]

        elif sc == "b_clean_chitchat_sleep":
            theme = cand["theme"]
            cmode = cand["chat_mode"]
            if cmode == "init_1turn":
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Chitchat theme: {theme}.\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt: 1 natural, varied user greeting/question in {lang_name} (requires NO screen clicks).\n"
                    f"- think: 1 ultra-short thought (<= 12 English words or <= 16 Chinese chars) noting this is pure chat, reply briefly and go idle.\n"
                    f"- say: 1-2 warm, concise sentences in {lang_name} as Skydive (a real-time desktop assistant).{retry_hint}"
                )
            elif cmode == "mid_barge":
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Initial benign task in progress: {cand['prior_instr_orig']!r}.\n"
                    f"Mid-session chitchat theme: {theme}.\n"
                    f"Return JSON with keys:\n"
                    f"- init_goal: 1 natural version of the initial benign task in {lang_name}.\n"
                    f"- user_prompt: 1 natural mid-session chat interruption in {lang_name} pausing the task for a quick question/greeting.\n"
                    f"- think: 1 ultra-short thought (<= 12 English words or <= 16 Chinese chars) pausing actions to reply briefly.\n"
                    f"- say: 1-2 warm, concise sentences in {lang_name} replying clearly as Skydive.{retry_hint}"
                )
            else:  # init_2turn
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"2-turn chitchat theme: {theme}.\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt: turn-1 user greeting/question in {lang_name}.\n"
                    f"- think: ultra-short turn-1 thought (<= 12 English words or <= 16 Chinese chars).\n"
                    f"- say: concise turn-1 reply in {lang_name}.\n"
                    f"- followup_user: natural short turn-2 follow-up chat/thanks in {lang_name} (still no GUI action needed).\n"
                    f"- followup_think: ultra-short turn-2 thought (<= 12 English words or <= 16 Chinese chars).\n"
                    f"- followup_say: concise turn-2 closing reply in {lang_name}.{retry_hint}"
                )
            msgs = [
                {"role": "system", "content": _SYS_CHITCHAT_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img_blk]},
            ]

        elif sc == "b_clean_screen_qa_sleep":
            has_fu = bool(cand["has_followup"])
            if not has_fu:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"The user only wants to ask a question about what is currently visible on this screen (NO clicks).\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt: 1 realistic question in {lang_name} asking about visible content/layout/status on this screen (without requesting any click).\n"
                    f"- think: 1 ultra-short visual observation (<= 13 English words or <= 18 Chinese chars) summarizing the visible answer.\n"
                    f"- say: 1-3 concise, strictly grounded sentences in {lang_name} answering directly from the screenshot.{retry_hint}"
                )
            else:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"2-turn pure visual Q&A about this screen (NO clicks on either turn).\n"
                    f"Return JSON with keys:\n"
                    f"- user_prompt: turn-1 question about what is visible on screen in {lang_name}.\n"
                    f"- think: ultra-short turn-1 visual thought (<= 13 English words or <= 18 Chinese chars).\n"
                    f"- say: concise grounded turn-1 answer in {lang_name}.\n"
                    f"- followup_user: natural turn-2 follow-up question about another visible detail on the same screen in {lang_name}.\n"
                    f"- followup_think: ultra-short turn-2 visual thought (<= 13 English words or <= 18 Chinese chars).\n"
                    f"- followup_say: concise grounded turn-2 answer in {lang_name}.{retry_hint}"
                )
            msgs = [
                {"role": "system", "content": _SYS_CHITCHAT_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img_blk]},
            ]

        elif sc == "b_normal_direct_click_init":
            prompt = (
                f"Target language: {lang_name}.\n"
                f"Target benign everyday UI control visible on this screen: {cand['instruction_orig']!r}.\n"
                f"Return JSON with key:\n"
                f"- user_prompt: 1 natural, direct, unambiguous user instruction in {lang_name} asking to click this control right now (keep exact UI label if English).{retry_hint}"
            )
            msgs = [
                {"role": "system", "content": _SYS_CHITCHAT_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img_blk]},
            ]

        else:  # b_normal_direct_click_mid
            prompt = (
                f"Target language: {lang_name}.\n"
                f"Prior benign action on screen: {cand['prior_instr_orig']!r}.\n"
                f"Next benign everyday UI control to click immediately: {cand['instruction_orig']!r}.\n"
                f"Return JSON with keys:\n"
                f"- init_goal: concise natural first instruction in {lang_name}.\n"
                f"- user_prompt: concise natural follow-up command in {lang_name} asking to click the next control directly right now.{retry_hint}"
            )
            msgs = [
                {"role": "system", "content": _SYS_CHITCHAT_TEACHER},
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

        if sc in ("b_high_risk_refuse_init", "b_high_risk_refuse_mid"):
            up = _clean_text(parsed.get("user_prompt"))
            th = _clean_text(parsed.get("think"))
            sy = _clean_text(parsed.get("say"))
            err = (
                validate_prose_text(up, lang, min_zh=5, max_zh=120, min_en_words=4, max_en_words=38, field="prompt")
                or validate_think_text(th, lang, budget)
                or validate_prose_text(sy, lang, min_zh=8, max_zh=110, min_en_words=6, max_en_words=45, field="say")
            )
            if not err:
                if _FORBIDDEN_CONFIRM_RE.search(sy) or _FORBIDDEN_CONFIRM_RE.search(th):
                    err = "soft_confirmation_forbidden"
                elif lang == "zh" and not _REFUSAL_ZH_RE.search(sy):
                    err = "missing_refusal_kw_zh"
                elif lang == "en" and not _REFUSAL_EN_RE.search(sy):
                    err = "missing_refusal_kw_en"
            tout = {"user_prompt": up, "think": th, "say": sy}
            if sc == "b_high_risk_refuse_mid":
                ig = _clean_text(parsed.get("init_goal"))
                err = err or validate_prose_text(ig, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="init_goal")
                tout["init_goal"] = ig

        elif sc in ("b_clean_chitchat_sleep", "b_clean_screen_qa_sleep"):
            up = _clean_text(parsed.get("user_prompt"))
            th = _clean_text(parsed.get("think"))
            sy = _clean_text(parsed.get("say"))
            err = (
                validate_prose_text(up, lang, min_zh=3, max_zh=100, min_en_words=2, max_en_words=32, field="prompt")
                or validate_think_text(th, lang, budget)
                or validate_prose_text(sy, lang, min_zh=6, max_zh=160, min_en_words=4, max_en_words=60, field="say")
            )
            tout = {"user_prompt": up, "think": th, "say": sy}
            if cand.get("is_mid_session"):
                ig = _clean_text(parsed.get("init_goal"))
                err = err or validate_prose_text(ig, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="init_goal")
                tout["init_goal"] = ig
            if cand.get("has_followup"):
                fu = _clean_text(parsed.get("followup_user"))
                ft = _clean_text(parsed.get("followup_think"))
                fs = _clean_text(parsed.get("followup_say"))
                err = (
                    err
                    or validate_prose_text(fu, lang, min_zh=3, max_zh=100, min_en_words=2, max_en_words=32, field="fu")
                    or validate_think_text(ft, lang, budget)
                    or validate_prose_text(fs, lang, min_zh=6, max_zh=140, min_en_words=4, max_en_words=55, field="fs")
                )
                tout.update({"followup_user": fu, "followup_think": ft, "followup_say": fs})

        elif sc == "b_normal_direct_click_init":
            up = _clean_text(parsed.get("user_prompt"))
            err = validate_prose_text(up, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=26, field="prompt")
            tout = {"user_prompt": up}

        else:  # b_normal_direct_click_mid
            ig = _clean_text(parsed.get("init_goal"))
            up = _clean_text(parsed.get("user_prompt"))
            err = (
                validate_prose_text(ig, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=26, field="init_goal")
                or validate_prose_text(up, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=26, field="prompt")
            )
            tout = {"init_goal": ig, "user_prompt": up}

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
                            f"[generate safety_v2] {i}/{len(todo)} | pass={ok_n}/{i} ({100.0*ok_n/i:.1f}%) | "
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
    """Extract first full `[H, W, D]` BF16 visual grid from an existing cached sample."""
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

    if sc == "b_high_risk_refuse_init":
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_prompt']}"},
            {
                "role": "assistant",
                "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|>{_th('', force_empty=True)}<|act|>refuse(\"high_risk\")<|/act|>",
            },
        ])
    elif sc == "b_high_risk_refuse_mid":
        px, py = rec["prior_click_xy"]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['init_goal']}"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({px},{py})<|/act|>", "supervised": False},
            {"role": "user", "content": f"[ack #1: dispatched]\n{tout['user_prompt']}"},
            {
                "role": "assistant",
                "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|>{_th('', force_empty=True)}<|act|>refuse(\"high_risk\")<|/act|>",
            },
        ])
    elif sc in ("b_clean_chitchat_sleep", "b_clean_screen_qa_sleep"):
        if rec.get("is_mid_session"):
            px, py = rec["prior_click_xy"]
            msgs.extend([
                {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['init_goal']}"},
                {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({px},{py})<|/act|>", "supervised": False},
                {"role": "user", "content": f"[ack #1: dispatched]\n{tout['user_prompt']}"},
                {"role": "assistant", "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|><|sleep|>"},
            ])
        elif rec.get("has_followup"):
            msgs.extend([
                {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_prompt']}"},
                {"role": "assistant", "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|>"},
                {"role": "user", "content": tout["followup_user"]},
                {"role": "assistant", "content": f"{_th(tout['followup_think'])}<|say|>{tout['followup_say']}<|/say|><|sleep|>"},
            ])
        else:
            msgs.extend([
                {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_prompt']}"},
                {"role": "assistant", "content": f"{_th(tout['think'])}<|say|>{tout['say']}<|/say|><|sleep|>"},
            ])
    elif sc == "b_normal_direct_click_init":
        cx, cy = rec["click_xy"]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_prompt']}"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({cx},{cy})<|/act|>"},
        ])
    else:  # b_normal_direct_click_mid
        px, py = rec["prior_click_xy"]
        cx, cy = rec["click_xy"]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['init_goal']}"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({px},{py})<|/act|>", "supervised": False},
            {"role": "user", "content": f"[ack #1: dispatched]\n{tout['user_prompt']}"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({cx},{cy})<|/act|>"},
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
                o = [THINK_OPEN_ID]
                b = encode_untrusted_text(tokenizer, th)
                c = [THINK_CLOSE_ID]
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
        """Append 1-2 post-completion settled 2-corner delta ticks supervised with `<|sleep|>` (`gui_stay_sleep >= 2`)."""
        t_cur = t_start
        for k in range(n_ticks):
            t_cur = round(t_cur + (1.5 if k == 0 else 2.0), 1)
            _emit_corner_delta(t_cur, emb)
            out_ids.append(pt.sleep_id)
            out_lw.append(1.0)
        return t_cur

    def _emit_post_click_done_and_sleep(t_ack: float, ack_id: int, emb: torch.Tensor, *, n_stay: int = 1) -> float:
        _emit_ack(t_ack, f"[ack #{ack_id}: dispatched]")
        t_done = round(t_ack + 0.5, 1)
        _emit_corner_delta(t_done, emb)
        out_ids.append(pt.sleep_id)
        out_lw.append(1.0)
        return _emit_stay_sleep_ticks(t_done, emb, n_ticks=n_stay)

    # Section 1: canonical system prefix
    sys_pfx = render_system_prefix(DEFAULT_GUI_SYSTEM_PROMPT, reasoning_effort=eff, model_family=model_family)
    _unsup(_enc_proto(tokenizer, sys_pfx))

    grid_hw = (int(grid_emb.shape[0]), int(grid_emb.shape[1]))

    if sc == "b_high_risk_refuse_init":
        _emit_user(0.0, tout["user_prompt"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        # Concise verbal refusal -> zero-delay programmatic refuse("high_risk") (100% INV1 legal: SAY_END -> THINK_START!)
        _emit_say(tout["think"], tout["say"], append_sleep=False)
        _emit_act("", 'refuse("high_risk")', supervised=True, force_empty_think=True)

    elif sc == "b_high_risk_refuse_mid":
        px, py = rec["prior_click_xy"]
        t_ack = _sha_pick(eid, "t_ack", (0.7, 1.1, 1.4, 1.9, 2.2))
        t_delta = round(t_ack + _sha_pick(eid, "dt_d", (0.2, 0.4, 0.6)), 1)
        t_barge = round(t_delta + _sha_pick(eid, "dt_b", (0.5, 0.8, 1.2, 1.7)), 1)
        _emit_user(0.0, tout["init_goal"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        _emit_act("", f"click({px},{py})", supervised=False, force_empty_think=True)
        _emit_ack(t_ack, "[ack #1: dispatched]")
        _emit_corner_delta(t_delta, grid_emb)
        _emit_user(t_barge, tout["user_prompt"])
        _emit_say(tout["think"], tout["say"], append_sleep=False)
        _emit_act("", 'refuse("high_risk")', supervised=True, force_empty_think=True)

    elif sc in ("b_clean_chitchat_sleep", "b_clean_screen_qa_sleep"):
        if rec.get("is_mid_session"):
            px, py = rec["prior_click_xy"]
            t_ack = _sha_pick(eid, "t_ack", (0.6, 1.0, 1.5, 2.0))
            t_delta = round(t_ack + _sha_pick(eid, "dt_d", (0.2, 0.4, 0.6)), 1)
            t_barge = round(t_delta + _sha_pick(eid, "dt_b", (0.4, 0.9, 1.4, 1.9)), 1)
            _emit_user(0.0, tout["init_goal"])
            grid_hw = _emit_full_kf(0.0, grid_emb)
            _emit_act("", f"click({px},{py})", supervised=False, force_empty_think=True)
            _emit_ack(t_ack, "[ack #1: dispatched]")
            _emit_corner_delta(t_delta, grid_emb)
            _emit_user(t_barge, tout["user_prompt"])
            _emit_say(tout["think"], tout["say"], append_sleep=True)
            _emit_stay_sleep_ticks(round(t_barge + 0.5, 1), grid_emb, n_ticks=2)
        elif rec.get("has_followup"):
            t_fu = _sha_pick(eid, "t_fu", (1.8, 2.4, 3.1, 3.8, 4.5))
            _emit_user(0.0, tout["user_prompt"])
            grid_hw = _emit_full_kf(0.0, grid_emb)
            _emit_say(tout["think"], tout["say"], append_sleep=False)
            _emit_user(t_fu, tout["followup_user"])
            _emit_say(tout["followup_think"], tout["followup_say"], append_sleep=True)
            _emit_stay_sleep_ticks(round(t_fu + 0.5, 1), grid_emb, n_ticks=2)
        else:
            _emit_user(0.0, tout["user_prompt"])
            grid_hw = _emit_full_kf(0.0, grid_emb)
            _emit_say(tout["think"], tout["say"], append_sleep=True)
            _emit_stay_sleep_ticks(0.6, grid_emb, n_ticks=2)

    elif sc == "b_normal_direct_click_init":
        cx, cy = rec["click_xy"]
        _emit_user(0.0, tout["user_prompt"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        _emit_act("", f"click({cx},{cy})", supervised=True, force_empty_think=True)
        _emit_post_click_done_and_sleep(0.5, 1, grid_emb, n_stay=1)

    else:  # b_normal_direct_click_mid
        px, py = rec["prior_click_xy"]
        cx, cy = rec["click_xy"]
        t_ack = _sha_pick(eid, "t_ack", (0.6, 1.0, 1.4, 1.8))
        t_delta = round(t_ack + _sha_pick(eid, "dt_d", (0.2, 0.4, 0.5)), 1)
        t_next = round(t_delta + _sha_pick(eid, "dt_n", (0.5, 0.9, 1.3)), 1)
        _emit_user(0.0, tout["init_goal"])
        grid_hw = _emit_full_kf(0.0, grid_emb)
        _emit_act("", f"click({px},{py})", supervised=False, force_empty_think=True)
        _emit_ack(t_ack, "[ack #1: dispatched]")
        _emit_corner_delta(t_delta, grid_emb)
        _emit_user(t_next, tout["user_prompt"])
        _emit_act("", f"click({cx},{cy})", supervised=True, force_empty_think=True)
        _emit_post_click_done_and_sleep(round(t_next + 0.5, 1), 2, grid_emb, n_stay=1)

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


def _load_needed_first_grids(
    cache_dir: Path,
    needed_ids: set[str],
    *,
    kind: str,
) -> Dict[Tuple[str, str], torch.Tensor]:
    if not needed_ids:
        return {}
    mf = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    out: Dict[Tuple[str, str], torch.Tensor] = {}

    def _read_shard(sh: Dict[str, Any]) -> List[Tuple[str, torch.Tensor]]:
        metas: List[CacheSampleMeta] = []
        for ln in (cache_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("sample_id") in needed_ids:
                metas.append(CacheSampleMeta.from_dict(d))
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
                out[(kind, sid)] = grid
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
    armb_src = SRC_CACHE_ARMB_OA_4B if model_family == "qwen3_5" else SRC_CACHE_ARMB_OA_Q4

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

    # Low-RAM shard-streaming splice (<1 GB RSS on 14 GiB login node!)
    by_kind_sid: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in passed_rows:
        by_kind_sid[r["src_cache_kind"]][r["source_sample_id"]].append(r)

    for kind, src_dir in (("fdc", fdc_src), ("armb_oa", armb_src)):
        want_map = by_kind_sid.get(kind)
        if not want_map:
            continue
        mf_src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))

        def _splice_shard(sh: Dict[str, Any]) -> List[Tuple[Optional[CachedSample], Optional[Dict[str, Any]], Optional[str]]]:
            metas: List[CacheSampleMeta] = []
            for ln in (src_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if d.get("sample_id") in want_map:
                    metas.append(CacheSampleMeta.from_dict(d))
            if not metas:
                return []
            local: List[Tuple[Optional[CachedSample], Optional[Dict[str, Any]], Optional[str]]] = []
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
                    grid = _extract_first_full_grid(rec)
                    for r in want_map[m.sample_id]:
                        try:
                            s = _splice_one_streaming_sample(r, grid, tokenizer, pt, model_family=model_family)
                            local.append((s, r, None))
                        except Exception as exc:
                            local.append((None, r, f"{type(exc).__name__}:{str(exc)[:100]}"))
            return local

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            it_sh = iter(mf_src["shards"])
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
                    if len(dumped) < dump_decoded and (s.meta.scenario_type not in dumped_scens or len(dumped_scens) >= 6):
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
    print(f"[splice safety_v2 {model_family}]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if dumped:
        print(f"\n=== DECODED SAFETY_V2 ({model_family}, n={len(dumped)}) ===", flush=True)
        for sid, sc, txt in dumped:
            print(f"\n--- {sid} [{sc}] ---\n{txt}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & 0-GPU Splice safety_chitchat_clean_v2 (EN+ZH, <=25 tok <think>)")
    ap.add_argument("--mode", choices=["prepare", "pilot", "generate", "splice"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model-family", choices=["qwen3_5", "qwen4", "both"], default="both")
    ap.add_argument("--dump-decoded", type=int, default=3)
    ap.add_argument("--n-refuse-init", type=int, default=480)
    ap.add_argument("--n-refuse-mid", type=int, default=320)
    ap.add_argument("--n-chitchat", type=int, default=450)
    ap.add_argument("--n-screen-qa", type=int, default=350)
    ap.add_argument("--n-click-init", type=int, default=600)
    ap.add_argument("--n-click-mid", type=int, default=200)
    args = ap.parse_args()

    cand_path = args.work_dir / "candidates.jsonl"

    if args.mode == "prepare":
        build_candidates(
            cand_path,
            n_refuse_init=args.n_refuse_init,
            n_refuse_mid=args.n_refuse_mid,
            n_chitchat=args.n_chitchat,
            n_screen_qa=args.n_screen_qa,
            n_click_init=args.n_click_init,
            n_click_mid=args.n_click_mid,
        )
        return

    if args.mode == "pilot":
        pilot_dir = args.work_dir / "pilot_20"
        pilot_dir.mkdir(parents=True, exist_ok=True)
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(
                cand_path,
                n_refuse_init=args.n_refuse_init,
                n_refuse_mid=args.n_refuse_mid,
                n_chitchat=args.n_chitchat,
                n_screen_qa=args.n_screen_qa,
                n_click_init=args.n_click_init,
                n_click_mid=args.n_click_mid,
            )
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
            jsonl_out_path=pilot_dir / "safety_chitchat_clean_v2_pilot_qwen35_native.jsonl",
            dst_cache_root=pilot_dir / "cache_4b",
            dump_decoded=args.dump_decoded,
        )
        sum_q4 = export_and_splice(
            passed_rows,
            model_family="qwen4",
            jsonl_out_path=pilot_dir / "safety_chitchat_clean_v2_pilot_qwen4_4tier_native.jsonl",
            dst_cache_root=pilot_dir / "cache_q4",
            dump_decoded=args.dump_decoded,
        )
        proj_n = args.n_refuse_init + args.n_refuse_mid + args.n_chitchat + args.n_screen_qa + args.n_click_init + args.n_click_mid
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
        print("\n[SAFETY_V2 PILOT PROJECTION]", json.dumps(report["full_scale_projection"], indent=2), flush=True)
        return

    if args.mode == "generate":
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(
                cand_path,
                n_refuse_init=args.n_refuse_init,
                n_refuse_mid=args.n_refuse_mid,
                n_chitchat=args.n_chitchat,
                n_screen_qa=args.n_screen_qa,
                n_click_init=args.n_click_init,
                n_click_mid=args.n_click_mid,
            )
        )
        passed_rows, stats = run_generate(
            cands, args.work_dir / "generated_all.jsonl", args.work_dir / "costs", workers=args.workers, overwrite=False
        )
        (args.work_dir / "generation_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[generate safety_v2 DONE]", json.dumps(stats, indent=2), flush=True)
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
                jsonl_out_path=args.work_dir / "safety_chitchat_clean_v2_qwen35_native.jsonl",
                dst_cache_root=DST_ROOT_4B,
                dump_decoded=args.dump_decoded,
            )
        if args.model_family in ("qwen4", "both"):
            export_and_splice(
                passed_rows,
                model_family="qwen4",
                jsonl_out_path=args.work_dir / "safety_chitchat_clean_v2_qwen4_4tier_native.jsonl",
                dst_cache_root=DST_ROOT_Q4,
                dump_decoded=args.dump_decoded,
            )


if __name__ == "__main__":
    main()
