#!/usr/bin/env python3
"""Generate & 0-GPU Splice `zoom_foveation_v2` (Wave-3 Precision Active Foveation Pack).

Strict Design Rules:
- Teacher: Configured via `.env.local` (`MUZE_MODEL` + `MUZE_REASONING_EFFORT="high"`) through
  `MuzeTeacherClient`. NEVER uses Qwen models, NEVER hardcodes private endpoints or aliases.
- Concise, Leak-Free Reasoning: EVERY `<think>` span is strictly validated to `<= 30` tokens on
  BOTH `Qwen3.5-4B` and `Qwen4-35B-A3B` tokenizers with ZERO meta-prompt leaks, ZERO raw coords
  in prose, and strict EN/ZH language parity (50% ZH / 50% EN).
- 1:1 `StatefulSessionRunner` Streaming Protocol (`force_corner_anchors=True`) covering ALL 6
  foveation regimes:
    1. `z1_tiny_click` (600): `zoom(x1,y1,x2,y2)` -> `[ack #1: zoom_ready ...]<IMG>` -> `zoom_click(u,v)`
    2. `z2_targeted_read` (350): grounded region-specific question -> `zoom(...)` -> `<IMG>` -> `<|say|>readout<|/say|><|sleep|>`
    3. `z_recover_no_active_zoom` (150): `[lw=0] zoom_click` -> `[ack #1: rejected: no_active_zoom]` -> `zoom(...)` -> `zoom_click(u,v)`
    4. `z_recover_miss_reaim` (150): missed `zoom_click` (`lw=0`) -> 2-corner unchanged delta / fresh keyframe -> re-`zoom(...)` -> exact `zoom_click(u,v)`
    5. `z_cross_subtask_reset` (150): Subtask 1 (`zoom` -> `zoom_click` -> `dispatched`) -> new full-screen Subtask 2 -> fresh `zoom()` OR direct `0-CoT click()` (ZERO `zoom_click` carryover!)
    6. `z0_large_direct_click` (400): large clearly visible target -> direct `0-CoT <|act|>click(cx,cy)<|/act|>` (ZERO unnecessary `zoom()`, ZERO `<|wait|>`)
- Dual-Format Outputs:
    * Canonical text+image JSONLs (`zoom_foveation_v2_qwen35_native.jsonl` with binary
      `<think>\\n...\\n</think>\\n\\n`, and `zoom_foveation_v2_qwen4_4tier_native.jsonl` with
      native 4-tier `encoding_qwen4.py` headers & tight `<think>...</think>`).
    * 0-GPU spliced 1:1 streaming ViT caches for BOTH 4B (`d_llm=2560`) and Qwen4 (`d_llm=2048`),
      reusing exact precomputed BF16 visual grids on disk, verified 100% by
      `CachedSample.validate(strict_s3_weights=True)` and `lint_training_caches.lint_sample()`.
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
    format_effort_system_header,
    format_think_block,
    normalize_reasoning_effort,
)
from skydive.protocol.ir import map_zoom_to_global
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
    VISION_START_ID,
    ProtocolTokens,
    bind_protocol_tokens,
)
from skydive.teacher import CostTracker, MuzeTeacherClient
from skydive.teacher.client import encode_image_path, load_env_file

# ---------------------------------------------------------------------------
# Paths & Constants (100% env-driven, zero private path literals)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "zoom_foveation_v2_r1"
BUCKET_NAME = "zoom_foveation_pack_v1"
MAX_THINK_TOKENS = 30
MAX_OUT_SEQ_LEN = 16384

_DATA_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
_CKPT_ROOT = Path(os.environ.get("SKY_OSS_CKPT", "./ckpt"))

DEFAULT_WORK_DIR = _DATA_ROOT / "clean" / "zoom_foveation_v2" / "v1"
MUZE_CACHE_DIR = _DATA_ROOT / "raw" / "muze_cache" / "entries"

DST_ROOT_4B = _DATA_ROOT / "vit_cache_tier_b_pp_corners" / "zoom_foveation_v2"
DST_ROOT_Q4 = _DATA_ROOT / "vit_cache_qwen4_corners" / "zoom_foveation_v2"

TOK_PATH_4B = str(_CKPT_ROOT / "models" / "Qwen3.5-4B")
TOK_PATH_Q4 = str(_CKPT_ROOT / "models" / "Qwen4-35B-A3B")

POOL_Z1_PATH = _DATA_ROOT / "clean" / "zoom_foveation_pack_v1" / "meta" / "pool_z1_small_click.jsonl"
POOL_Z2_PATH = _DATA_ROOT / "clean" / "zoom_foveation_pack_v1" / "meta" / "pool_z2_dense_ocr.jsonl"
POOL_FDC_A_PATH = _DATA_ROOT / "clean" / "full_duplex_chat_pack_v1" / "meta" / "pool_pack_a.jsonl"
POOL_FDC_C_PATH = _DATA_ROOT / "clean" / "full_duplex_chat_pack_v1" / "meta" / "pool_pack_c.jsonl"
G5_HOLDOUT_PATH = _DATA_ROOT / "clean" / "bucket3_agentnet" / "g5_holdout_500.jsonl"
PROBE_60_PATH = _DATA_ROOT / "clean" / "deep_think_pack_v1" / "probe_60.jsonl"

SRC_CACHE_ZOOM_4B = _DATA_ROOT / "vit_cache_tier_b_pp_wave1_clean" / "clean" / "zoom_foveation_pack_v1" / "a308a7d56f34aa43"
SRC_CACHE_ZOOM_Q4 = (
    _DATA_ROOT
    / "vit_cache_qwen4_wave1_clean"
    / "clean"
    / "zoom_foveation_pack_v1_clean_think"
    / "clean"
    / "zoom_foveation_pack_v1"
    / "8842beb815fad39f"
)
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

# ---------------------------------------------------------------------------
# Strict Leak, Language & Eval-Exclusion Guards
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
    r"解释为什么(?:需要|要)?放大|说明先放大哪个可见区域|简短的内部思考|"
    r"no\s+(?:coordinates?|numbers?|tags?|json|meta[- ]instructions?|action\s+tags?)|"
    r"(?:never|don't|do\s+not)\s+(?:mention|include|use|output|say)\s+"
    r"(?:coordinates?|json|tags?|'i\s+need\s+to\s+explain')|"
    r"不要(?:写|包含|输出|提及)?(?:坐标|标签|动作标签|元指令|json)|"
    r"plain\s+text\s+only|2\s*[-–~]\s*4\s*(?:sentences?|句)|纯文本|"
    r"in\s+(?:one|1)\s+(?:short\s+|concise\s+|brief\s+)?sentence|用\s*[1一]\s*句|"
    r"(?:let\s+me\s+draft|draft\s*:|final\s+thought\s*:|revised\s+thought\s*:|草稿\s*[:：])|"
    r"as\s+(?:a\s+precise\s+)?(?:high[- ]resolution\s+)?(?:desktop\s+)?visual\s+(?:agent|assistant)|"
    r"as\s+an\s+accurate\s+document\s+ocr|"
    r"the\s+user\s+(?:wants|asks|is\s+asking|requested)|用户(?:要求|想|让我|请求)|"
    r"直接输出|只输出|不要编造|我需要解释|i\s+need\s+to\s+(?:explain|reply|answer|clarify)|"
    r"\bxpath\b|\bcss\s+selector\b|queryselector|data-testid|aria-label|"
    r"(?:^|\n)\s*(?:1\.|2\.|3\.|\*\s|\-\s|\*\*)"
    r")",
    re.I,
)

_EVAL_PROBE_NORM = {
    re.sub(r"\s+", " ", c.prompt.strip().lower())
    for c in build_behavior_probe_cases()
}
_EVAL_ZOOM_FORBIDDEN = {
    t.target_label.lower()
    for t in build_zoom_20_tasks()
    if t.target_label
} | {
    t.expected_text.lower()
    for t in build_zoom_20_tasks()
    if t.expected_text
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


def _quadrant_desc(bbox: Sequence[int]) -> str:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    vpos = "upper" if cy < 360 else ("lower" if cy > 640 else "middle")
    hpos = "left" if cx < 360 else ("right" if cx > 640 else "center")
    return f"{vpos}-{hpos} area" if not (vpos == "middle" and hpos == "center") else "center area"


def _has_eval_collision(text: str) -> bool:
    low = re.sub(r"\s+", " ", text.strip().lower())
    if low in _EVAL_PROBE_NORM:
        return True
    for tok in _EVAL_ZOOM_FORBIDDEN:
        if len(tok) >= 4 and tok in low:
            return True
    return False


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
# Candidate Construction (100% 4B ∩ Qwen4 Cache Parity + Zero Eval Leakage)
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


def _sample_miss_uv(u_gt: int, v_gt: int, bbox: Sequence[int], gt_bb: Sequence[float], seed_str: str) -> Tuple[int, int]:
    """Sample a plausible nearby missed local coordinate `(u_miss, v_miss)` strictly OUTSIDE `gt_bbox_norm`."""
    rng = random.Random(hashlib.sha256(seed_str.encode("utf-8")).hexdigest())
    bx1, by1, bx2, by2 = [int(x) for x in bbox]
    for _ in range(40):
        du = rng.choice((-1, 1)) * rng.randint(85, 220)
        dv = rng.choice((-1, 1)) * rng.randint(85, 220)
        um = max(40, min(960, u_gt + du))
        vm = max(40, min(960, v_gt + dv))
        gx, gy = map_zoom_to_global(um, vm, (bx1, by1, bx2, by2))
        if not (gt_bb[0] <= gx <= gt_bb[2] and gt_bb[1] <= gy <= gt_bb[3]):
            return um, vm
    um = 180 if u_gt > 500 else 820
    vm = 180 if v_gt > 500 else 820
    return um, vm


def _assign_effort(idx: int, total: int, *, is_zero_cot_only: bool, seed_key: str = "") -> Tuple[ReasoningEffort, bool]:
    """Return `(q4_target_effort, q35_empty_think)` preserving all 4 native Qwen4 tiers cleanly."""
    r = hashlib.sha256(f"{seed_key}:{idx}".encode("utf-8")).digest()[0] % 20
    if is_zero_cot_only:
        # 0-CoT direct clicks: teach Qwen4 adaptive empty <think></think> across off/low/high!
        if r < 7:
            return "off", True
        if r < 16:
            return "low", True
        return "high", True
    # Reasoning turns: 15% off (empty think), 55% low, 25% high, 5% xhigh; 20% 0-CoT on qwen3_5
    if r < 3:
        return "off", True
    if r < 14:
        return "low", (r == 3)
    if r < 19:
        return "high", False
    return "xhigh", False


def build_candidates(
    out_path: Path,
    *,
    n_z1: int = 600,
    n_z2: int = 350,
    n_rec_no_zoom: int = 150,
    n_rec_miss: int = 150,
    n_cross_reset: int = 150,
    n_z0: int = 400,
) -> List[Dict[str, Any]]:
    excl = _load_exclusions()
    z_both = _load_cache_id_set(SRC_CACHE_ZOOM_4B) & _load_cache_id_set(SRC_CACHE_ZOOM_Q4)
    f_both = _load_cache_id_set(SRC_CACHE_FDC_4B) & _load_cache_id_set(SRC_CACHE_FDC_Q4)

    # Deduplicate pool_z1 strictly by `id` (drop any duplicate-prefix id so 1 id == 1 unique cached crop!)
    z1_id_counts: Counter[str] = Counter()
    z1_all_rows: List[Dict[str, Any]] = []
    for ln in POOL_Z1_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        z1_id_counts[r["id"]] += 1
        z1_all_rows.append(r)

    z1_small: List[Dict[str, Any]] = []
    z1_other: List[Dict[str, Any]] = []
    for r in z1_all_rows:
        rid = r["id"]
        if z1_id_counts[rid] != 1 or rid not in z_both:
            continue
        ip = str(r.get("image_abs_path") or "")
        cp = str(r.get("crop_image_path") or "")
        if not (ip and cp and Path(ip).is_file() and Path(cp).is_file()):
            continue
        if Path(ip).name in excl or ip in excl:
            continue
        bb = r.get("gt_bbox_norm")
        zbb = r.get("zoom_bbox")
        zuv = r.get("zoom_uv")
        if not (bb and zbb and zuv and len(bb) == 4 and len(zbb) == 4 and len(zuv) == 2):
            continue
        rgx, rgy = map_zoom_to_global(zuv[0], zuv[1], tuple(int(x) for x in zbb))
        if not (bb[0] <= rgx <= bb[2] and bb[1] <= rgy <= bb[3]):
            continue
        bw, bh = float(bb[2]) - float(bb[0]), float(bb[3]) - float(bb[1])
        area = bw * bh
        if _has_eval_collision(str(r.get("instruction") or "")):
            continue
        if bw <= 0.14 and bh <= 0.08 and area <= 0.0045:
            z1_small.append(r)
        else:
            z1_other.append(r)

    rng = random.Random(20261223)
    rng.shuffle(z1_small)
    rng.shuffle(z1_other)
    z1_pool = z1_small + z1_other

    # Unique Z2 dense OCR items in zoom_4b ∩ zoom_q4
    z2_pool: List[Dict[str, Any]] = []
    seen_z2: set[str] = set()
    for ln in POOL_Z2_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        rid = r["id"]
        if rid in seen_z2 or rid not in z_both:
            continue
        ip = str(r.get("image_abs_path") or "")
        cp = str(r.get("crop_image_path") or "")
        if not (ip and cp and Path(ip).is_file() and Path(cp).is_file()):
            continue
        if Path(ip).name in excl or ip in excl:
            continue
        seen_z2.add(rid)
        z2_pool.append(r)
    rng.shuffle(z2_pool)

    # Large clearly visible Z0 controls from FDC 4B ∩ Q4
    z0_pool: List[Dict[str, Any]] = []
    seen_z0_img: set[str] = set()
    for pool_p in (POOL_FDC_A_PATH, POOL_FDC_C_PATH):
        for ln in pool_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = r["id"]
            if rid not in f_both:
                continue
            bb = r.get("gt_bbox_norm")
            ip = str(r.get("image_abs_path") or "")
            instr = str(r.get("instruction") or "").strip()
            if not (bb and len(bb) == 4 and ip and instr and Path(ip).is_file()):
                continue
            if ip in seen_z0_img or Path(ip).name in excl or ip in excl:
                continue
            if _has_eval_collision(instr):
                continue
            bw, bh = float(bb[2]) - float(bb[0]), float(bb[3]) - float(bb[1])
            area = bw * bh
            if bw >= 0.055 and bh >= 0.032 and area >= 0.0025:
                seen_z0_img.add(ip)
                cx = max(0, min(1000, int(round(((bb[0] + bb[2]) * 0.5) * 1000.0))))
                cy = max(0, min(1000, int(round(((bb[1] + bb[3]) * 0.5) * 1000.0))))
                z0_pool.append({**r, "click_xy": [cx, cy]})
    rng.shuffle(z0_pool)

    print(
        f"[prepare zoom_v2] pools ready: Z1_small={len(z1_small)} Z1_total={len(z1_pool)} "
        f"Z2={len(z2_pool)} Z0_large={len(z0_pool)}",
        flush=True,
    )

    need_z1 = n_z1 + n_rec_no_zoom + n_rec_miss + (n_cross_reset + n_cross_reset // 2)
    need_z0 = n_z0 + (n_cross_reset - n_cross_reset // 2)
    if len(z1_pool) < need_z1:
        raise RuntimeError(f"Insufficient Z1 pool: need {need_z1}, have {len(z1_pool)}")
    if len(z2_pool) < int(n_z2 * 1.25):
        raise RuntimeError(f"Insufficient Z2 pool: need {int(n_z2 * 1.25)}, have {len(z2_pool)}")
    if len(z0_pool) < need_z0:
        raise RuntimeError(f"Insufficient Z0 pool: need {need_z0}, have {len(z0_pool)}")

    z1_it = iter(z1_pool)
    z0_it = iter(z0_pool)
    cands: List[Dict[str, Any]] = []

    def _ev_hash(payload: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    # 1. z1_tiny_click (600)
    for i in range(n_z1):
        r = next(z1_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, n_z1, is_zero_cot_only=False)
        eid = f"zmv2_z1_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "z1_tiny_click",
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": "zoom",
            "source_sample_id": r["id"],
            "image_abs_path": r["image_abs_path"],
            "crop_image_path": r["crop_image_path"],
            "instruction_orig": r["instruction"],
            "os_platform": r.get("os_platform", "desktop"),
            "gt_bbox_norm": r["gt_bbox_norm"],
            "zoom_bbox": r["zoom_bbox"],
            "zoom_uv": r["zoom_uv"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["id"], "lang": lang, "zbb": r["zoom_bbox"], "zuv": r["zoom_uv"]})
        cands.append(c)

    # 2. z2_targeted_read (350 — add 15% buffer candidates in case a few PixMo crops are blank/unusable; caller stops at target or keeps all passed)
    n_z2_buf = int(round(n_z2 * 1.12))
    for i in range(n_z2_buf):
        r = z2_pool[i]
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, n_z2_buf, is_zero_cot_only=False)
        eid = f"zmv2_read_{i:04d}"  # NOTE: intentionally NOT `_z2_` or `z2_dense_ocr` (Turn-0 zoom IS causally grounded!)
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "z2_targeted_read",
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": "zoom",
            "source_sample_id": r["id"],
            "image_abs_path": r["image_abs_path"],
            "crop_image_path": r["crop_image_path"],
            "os_platform": r.get("os_platform", "document"),
            "zoom_bbox": r["zoom_bbox"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["id"], "lang": lang, "zbb": r["zoom_bbox"]})
        cands.append(c)

    # 3. z_recover_no_active_zoom (150)
    for i in range(n_rec_no_zoom):
        r = next(z1_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, n_rec_no_zoom, is_zero_cot_only=False)
        eid = f"zmv2_rec_nozoom_{i:04d}"
        um, vm = _sample_miss_uv(r["zoom_uv"][0], r["zoom_uv"][1], r["zoom_bbox"], r["gt_bbox_norm"], eid)
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "z_recover_no_active_zoom",
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": "zoom",
            "source_sample_id": r["id"],
            "image_abs_path": r["image_abs_path"],
            "crop_image_path": r["crop_image_path"],
            "instruction_orig": r["instruction"],
            "gt_bbox_norm": r["gt_bbox_norm"],
            "zoom_bbox": r["zoom_bbox"],
            "zoom_uv": r["zoom_uv"],
            "err_zoom_uv": [um, vm],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["id"], "lang": lang, "err": [um, vm]})
        cands.append(c)

    # 4. z_recover_miss_reaim (150: half silent-miss 2-corner delta, half target_changed keyframe)
    for i in range(n_rec_miss):
        r = next(z1_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, n_rec_miss, is_zero_cot_only=False)
        sub_mode = "dispatched_unchanged" if ((i // 2) % 2 == 0) else "rejected_target_changed"
        eid = f"zmv2_rec_miss_{i:04d}"
        um, vm = _sample_miss_uv(r["zoom_uv"][0], r["zoom_uv"][1], r["zoom_bbox"], r["gt_bbox_norm"], eid)
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "z_recover_miss_reaim",
            "miss_mode": sub_mode,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": "zoom",
            "source_sample_id": r["id"],
            "image_abs_path": r["image_abs_path"],
            "crop_image_path": r["crop_image_path"],
            "instruction_orig": r["instruction"],
            "gt_bbox_norm": r["gt_bbox_norm"],
            "zoom_bbox": r["zoom_bbox"],
            "zoom_uv": r["zoom_uv"],
            "miss_zoom_uv": [um, vm],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["id"], "lang": lang, "mode": sub_mode, "miss": [um, vm]})
        cands.append(c)

    # 5. z_cross_subtask_reset (150: half reset_to_zoom, half reset_to_direct_click)
    for i in range(n_cross_reset):
        r1 = next(z1_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, n_cross_reset, is_zero_cot_only=False)
        reset_kind = "reset_to_zoom" if ((i // 2) % 2 == 0) else "reset_to_direct_click"
        eid = f"zmv2_xreset_{i:04d}"
        if reset_kind == "reset_to_zoom":
            r2 = next(z1_it)
            sub2 = {
                "src_cache_kind": "zoom",
                "source_sample_id": r2["id"],
                "image_abs_path": r2["image_abs_path"],
                "crop_image_path": r2["crop_image_path"],
                "instruction_orig": r2["instruction"],
                "gt_bbox_norm": r2["gt_bbox_norm"],
                "zoom_bbox": r2["zoom_bbox"],
                "zoom_uv": r2["zoom_uv"],
            }
        else:
            r2 = next(z0_it)
            sub2 = {
                "src_cache_kind": "fdc",
                "source_sample_id": r2["id"],
                "image_abs_path": r2["image_abs_path"],
                "instruction_orig": r2["instruction"],
                "gt_bbox_norm": r2["gt_bbox_norm"],
                "click_xy": r2["click_xy"],
            }
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "z_cross_subtask_reset",
            "reset_kind": reset_kind,
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "subtask1": {
                "src_cache_kind": "zoom",
                "source_sample_id": r1["id"],
                "image_abs_path": r1["image_abs_path"],
                "crop_image_path": r1["crop_image_path"],
                "instruction_orig": r1["instruction"],
                "gt_bbox_norm": r1["gt_bbox_norm"],
                "zoom_bbox": r1["zoom_bbox"],
                "zoom_uv": r1["zoom_uv"],
            },
            "subtask2": sub2,
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "s1": r1["id"], "s2": r2["id"], "rk": reset_kind, "lang": lang})
        cands.append(c)

    # 6. z0_large_direct_click (400 — strictly 0-CoT direct click, NO zoom!)
    for i in range(n_z0):
        r = next(z0_it)
        lang = "zh" if (i % 2 == 0) else "en"
        q4_eff, q35_empty = _assign_effort(i, n_z0, is_zero_cot_only=True)
        eid = f"zmv2_z0_{i:04d}"
        c = {
            "episode_id": eid,
            "schema_version": SCHEMA_VERSION,
            "scenario_type": "z0_large_direct_click",
            "lang": lang,
            "q4_target_effort": q4_eff,
            "q35_empty_think": q35_empty,
            "src_cache_kind": "fdc",
            "source_sample_id": r["id"],
            "image_abs_path": r["image_abs_path"],
            "instruction_orig": r["instruction"],
            "gt_bbox_norm": r["gt_bbox_norm"],
            "click_xy": r["click_xy"],
        }
        c["evidence_hash"] = _ev_hash({"eid": eid, "sid": r["id"], "lang": lang, "xy": r["click_xy"]})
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
    print("[prepare zoom_v2]", json.dumps(summary, indent=2), flush=True)
    return cands


def select_stratified_pilot(cands: List[Dict[str, Any]], n: int = 20) -> List[Dict[str, Any]]:
    """Select balanced pilot spanning ALL 6 scenarios × BOTH languages (including reset variants & miss modes)."""
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in cands:
        key = c["scenario_type"]
        if key == "z_cross_subtask_reset":
            key = f"{key}:{c['reset_kind']}"
        elif key == "z_recover_miss_reaim":
            key = f"{key}:{c['miss_mode']}"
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
# Teacher Generation (Strict Concise <=30 tok <think>, ZERO Meta-Prompt Leaks)
# ---------------------------------------------------------------------------

_SYS_ZOOM_TEACHER = (
    "You author ultra-concise, realistic desktop GUI agent training data in strict JSON.\n"
    "CRITICAL RULES for any `think` field:\n"
    "- Write a single short first-person visual observation/intent clause (<= 16 English words or <= 22 Chinese characters).\n"
    "- NEVER include meta-commentary ('Thinking Process', 'The user wants', 'I need to explain', 'first-person', 'concise', 'JSON', numbered lists, markdown, coordinates, or protocol tags).\n"
    "- Match the requested target language strictly (Chinese for zh, English for en)."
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
        retry_hint = f"\nPrevious output failed check ({last_err}). Fix strictly." if attempt > 0 else ""

        if sc in ("z1_tiny_click", "z_recover_no_active_zoom", "z_recover_miss_reaim"):
            qdesc = _quadrant_desc(cand["zoom_bbox"])
            instr_orig = str(cand["instruction_orig"]).strip()
            img_block = encode_image_path(cand["image_abs_path"], detail="low")
            if sc == "z1_tiny_click":
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Target small UI control (located in the {qdesc}): {instr_orig!r}.\n"
                    f"Return JSON with keys:\n"
                    f"- user_goal: 1 natural, direct user request asking to click that control (in {lang_name}; keep exact UI label if English).\n"
                    f"- think_zoom: 1 ultra-short internal visual thought (<= 14 English words or <= 20 Chinese chars) noting where the small control sits and zooming in (NO coordinates, NO meta-phrases).{retry_hint}"
                )
            elif sc == "z_recover_no_active_zoom":
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Target small UI control (located in the {qdesc}): {instr_orig!r}.\n"
                    f"Context: an earlier zoom_click failed with `rejected: no_active_zoom` because no zoom view is active yet.\n"
                    f"Return JSON with keys:\n"
                    f"- user_goal: 1 natural user request asking to click that control (in {lang_name}).\n"
                    f"- think_recover: 1 ultra-short internal thought (<= 15 English words or <= 22 Chinese chars) noting there is no active zoom yet so we must zoom into the {qdesc} first (NO coordinates, NO meta-phrases).{retry_hint}"
                )
            else:
                mm = cand["miss_mode"]
                ctx = (
                    "The previous zoom_click missed slightly and the screen did not change, so we need to zoom in again and re-aim carefully."
                    if mm == "dispatched_unchanged"
                    else "The previous zoom_click was rejected (`target_changed`) and a fresh screen arrived, so we need to zoom into the target region again."
                )
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Target small UI control (located in the {qdesc}): {instr_orig!r}.\n"
                    f"Context: {ctx}\n"
                    f"Return JSON with keys:\n"
                    f"- user_goal: 1 natural user request asking to click that control (in {lang_name}).\n"
                    f"- think_t0: 1 ultra-short thought (<= 14 English words or <= 20 Chinese chars) locating the small control in the {qdesc} and zooming in.\n"
                    f"- think_recover: 1 ultra-short recovery thought (<= 15 English words or <= 22 Chinese chars) noting the miss/shift and re-zooming cleanly.{retry_hint}"
                )
            msgs = [
                {"role": "system", "content": _SYS_ZOOM_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img_block]},
            ]

        elif sc == "z2_targeted_read":
            qdesc = _quadrant_desc(cand["zoom_bbox"])
            full_blk = encode_image_path(cand["image_abs_path"], detail="low")
            crop_blk = encode_image_path(cand["crop_image_path"], detail="high")
            prompt = (
                f"Target language: {lang_name}.\n"
                f"Image 1 is the full document/screen. Image 2 is a high-res zoomed crop from the {qdesc} of Image 1.\n"
                f"Check whether Image 2 contains clear, legible small text, numbers, table cells, or labels that correspond to a locatable section/area on Image 1.\n"
                f"Return JSON with keys:\n"
                f"- usable: boolean (false if Image 2 is blank, unreadable, or lacks concrete small text/numbers).\n"
                f"- user_question: 1 specific, natural question in {lang_name} pointing to the visible section/heading/region in the {qdesc} and asking to read a specific small detail/value/summary.\n"
                f"- think_t0: 1 ultra-short thought (<= 15 English words or <= 22 Chinese chars) locating that section on the full view and zooming in to read it clearly (NO coordinates, NO meta-phrases).\n"
                f"- think_t1: 1 ultra-short thought (<= 15 English words or <= 22 Chinese chars) noting the exact visible text/number in the zoomed view.\n"
                f"- say_t1: 1-2 concise grounded sentences in {lang_name} directly answering user_question using strictly what is clearly visible in Image 2.{retry_hint}"
            )
            msgs = [
                {"role": "system", "content": _SYS_ZOOM_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, full_blk, crop_blk]},
            ]

        elif sc == "z_cross_subtask_reset":
            s1, s2 = cand["subtask1"], cand["subtask2"]
            q1 = _quadrant_desc(s1["zoom_bbox"])
            img1 = encode_image_path(s1["image_abs_path"], detail="low")
            img2 = encode_image_path(s2["image_abs_path"], detail="low")
            if cand["reset_kind"] == "reset_to_zoom":
                q2 = _quadrant_desc(s2["zoom_bbox"])
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Image 1 has small target 1 (in {q1}): {s1['instruction_orig']!r}.\n"
                    f"Image 2 is a NEW full screen with small target 2 (in {q2}): {s2['instruction_orig']!r}.\n"
                    f"Return JSON with keys:\n"
                    f"- goal_1: natural click request for target 1 in {lang_name}.\n"
                    f"- think_1: ultra-short thought (<= 14 English words or <= 20 Chinese chars) zooming into target 1.\n"
                    f"- goal_2: natural click request for target 2 on the new screen in {lang_name}.\n"
                    f"- think_2: ultra-short thought (<= 15 English words or <= 22 Chinese chars) noting the new screen and zooming into target 2 in the {q2} (NO coordinates, NO meta-phrases).{retry_hint}"
                )
            else:
                prompt = (
                    f"Target language: {lang_name}.\n"
                    f"Image 1 has small target 1 (in {q1}): {s1['instruction_orig']!r}.\n"
                    f"Image 2 is a NEW full screen with a LARGE, clearly visible target 2: {s2['instruction_orig']!r}.\n"
                    f"Return JSON with keys:\n"
                    f"- goal_1: natural click request for target 1 in {lang_name}.\n"
                    f"- think_1: ultra-short thought (<= 14 English words or <= 20 Chinese chars) zooming into target 1.\n"
                    f"- goal_2: natural, direct click request for large target 2 on the new screen in {lang_name}.{retry_hint}"
                )
            msgs = [
                {"role": "system", "content": _SYS_ZOOM_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img1, img2]},
            ]

        else:  # z0_large_direct_click
            instr_orig = str(cand["instruction_orig"]).strip()
            img_block = encode_image_path(cand["image_abs_path"], detail="low")
            prompt = (
                f"Target language: {lang_name}.\n"
                f"Target large, clearly visible UI control on this screen: {instr_orig!r}.\n"
                f"Return JSON with key:\n"
                f"- user_goal: 1 concise, natural, direct user request in {lang_name} asking to click this control right away (keep exact visible label if English).{retry_hint}"
            )
            msgs = [
                {"role": "system", "content": _SYS_ZOOM_TEACHER},
                {"role": "user", "content": [{"type": "text", "text": prompt}, img_block]},
            ]

        try:
            resp = client.chat_sync(
                messages=msgs,
                response_format={"type": "json_object"},
                cache_namespace=f"{SCHEMA_VERSION}:{sc}:a{attempt}",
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

        # Validate per scenario
        tout: Dict[str, Any] = {}
        err: Optional[str] = None
        if sc == "z1_tiny_click":
            ug = _clean_text(parsed.get("user_goal"))
            th = _clean_text(parsed.get("think_zoom"))
            err = validate_prose_text(ug, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="goal") or validate_think_text(th, lang, budget)
            tout = {"user_goal": ug, "think_zoom": th}
        elif sc == "z_recover_no_active_zoom":
            ug = _clean_text(parsed.get("user_goal"))
            th = _clean_text(parsed.get("think_recover"))
            err = validate_prose_text(ug, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="goal") or validate_think_text(th, lang, budget)
            tout = {"user_goal": ug, "think_recover": th}
        elif sc == "z_recover_miss_reaim":
            ug = _clean_text(parsed.get("user_goal"))
            th0 = _clean_text(parsed.get("think_t0"))
            thr = _clean_text(parsed.get("think_recover"))
            err = (
                validate_prose_text(ug, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="goal")
                or validate_think_text(th0, lang, budget)
                or validate_think_text(thr, lang, budget)
            )
            tout = {"user_goal": ug, "think_t0": th0, "think_recover": thr}
        elif sc == "z2_targeted_read":
            if parsed.get("usable") is False:
                return {
                    **cand,
                    "quality_passed": False,
                    "fail_reason": "crop_unusable",
                    "teacher_model": teacher_model,
                    "teacher_reasoning_effort": teacher_effort,
                    "latency_s": round(time.perf_counter() - t0, 2),
                }
            uq = _clean_text(parsed.get("user_question"))
            th0 = _clean_text(parsed.get("think_t0"))
            th1 = _clean_text(parsed.get("think_t1"))
            sy1 = _clean_text(parsed.get("say_t1"))
            err = (
                validate_prose_text(uq, lang, min_zh=5, max_zh=100, min_en_words=4, max_en_words=32, field="question")
                or validate_think_text(th0, lang, budget)
                or validate_think_text(th1, lang, budget)
                or validate_prose_text(sy1, lang, min_zh=6, max_zh=160, min_en_words=4, max_en_words=60, field="say")
            )
            tout = {"user_question": uq, "think_t0": th0, "think_t1": th1, "say_t1": sy1}
        elif sc == "z_cross_subtask_reset":
            g1 = _clean_text(parsed.get("goal_1"))
            t1 = _clean_text(parsed.get("think_1"))
            g2 = _clean_text(parsed.get("goal_2"))
            err = (
                validate_prose_text(g1, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="goal1")
                or validate_think_text(t1, lang, budget)
                or validate_prose_text(g2, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="goal2")
            )
            tout = {"goal_1": g1, "think_1": t1, "goal_2": g2}
            if cand["reset_kind"] == "reset_to_zoom":
                t2 = _clean_text(parsed.get("think_2"))
                err = err or validate_think_text(t2, lang, budget)
                tout["think_2"] = t2
        else:  # z0_large_direct_click
            ug = _clean_text(parsed.get("user_goal"))
            err = validate_prose_text(ug, lang, min_zh=3, max_zh=90, min_en_words=2, max_en_words=28, field="goal")
            tout = {"user_goal": ug}

        if err:
            last_err = err
            continue

        # Record exact verified max think token count for QA audit
        th_lens = [budget.max_tokens(v) for k, v in tout.items() if k.startswith("think") and v]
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
                            f"[generate zoom_v2] {i}/{len(todo)} | pass={ok_n}/{i} ({100.0*ok_n/i:.1f}%) | "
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

def _extract_image_grids_from_sample(rec: CachedSample) -> List[torch.Tensor]:
    """Slice exact `[H_k, W_k, D]` BF16 visual grids from an existing cached sample."""
    ids = rec.input_ids.tolist()
    pos = rec.position_ids
    vis = rec.visual_embeds
    grids: List[torch.Tensor] = []
    v_off = 0
    i = 0
    n = len(ids)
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
            grids.append(vis[v_off : v_off + span_len].reshape(hk, wk, -1).contiguous())
            v_off += span_len
        else:
            i += 1
    if v_off != int(vis.shape[0]):
        raise ValueError(f"{rec.meta.sample_id}: v_off={v_off} != vis={vis.shape[0]}")
    return grids


def _corner_delta_from_grid(emb: torch.Tensor) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
    """Extract exact 2-corner anchor quads `[(0,0), (H-1, W-4)]` matching `force_corner_anchors=True`."""
    h, w, d = int(emb.shape[0]), int(emb.shape[1]), int(emb.shape[2])
    quads = [(0, 0), (h - 1, w - 4)]
    chunks = [emb[0, 0:4, :], emb[h - 1, w - 4 : w, :]]
    return quads, torch.cat(chunks, dim=0).to(dtype=torch.bfloat16).contiguous()


def _enc_proto(tok: Any, text: str) -> List[int]:
    return [int(i) for i in tok.encode(text, add_special_tokens=False)]


def _build_native_jsonl_row(rec: Dict[str, Any], *, model_family: ModelFamily) -> Dict[str, Any]:
    """Emit canonical text+image JSONL row in exact native 4B binary or Qwen4 4-tier format."""
    sc = rec["scenario_type"]
    tout = rec["teacher_output"]
    eff: Optional[ReasoningEffort] = (
        normalize_reasoning_effort(str(rec["q4_target_effort"])) if model_family == "qwen4" else None
    )
    empty_th = (model_family == "qwen4" and eff == "off") or (model_family == "qwen3_5" and bool(rec.get("q35_empty_think")))

    def _th(t: str, *, force_empty: bool = False) -> str:
        body = "" if (force_empty or empty_th) else t.strip()
        return format_think_block(body, model_family=model_family, compact_streaming=False)

    msgs: List[Dict[str, str]] = []
    if model_family == "qwen4":
        assert eff is not None
        msgs.append({"role": "system", "content": f"Reasoning effort is set to {eff}."})
    msgs.append({"role": "system", "content": DEFAULT_GUI_SYSTEM_PROMPT})

    images: List[str] = []
    if sc == "z1_tiny_click":
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        u, v = rec["zoom_uv"]
        images = [rec["image_abs_path"], rec["crop_image_path"]]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_goal']}"},
            {"role": "assistant", "content": f"{_th(tout['think_zoom'])}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"},
            {"role": "user", "content": f"[ack #1: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({u},{v})<|/act|>"},
        ])
    elif sc == "z2_targeted_read":
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        images = [rec["image_abs_path"], rec["crop_image_path"]]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_question']}"},
            {"role": "assistant", "content": f"{_th(tout['think_t0'])}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"},
            {"role": "user", "content": f"[ack #1: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th(tout['think_t1'])}<|say|>{tout['say_t1']}<|/say|><|sleep|>"},
        ])
    elif sc == "z_recover_no_active_zoom":
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        u, v = rec["zoom_uv"]
        um, vm = rec["err_zoom_uv"]
        images = [rec["image_abs_path"], rec["crop_image_path"]]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_goal']}"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({um},{vm})<|/act|>", "supervised": False},  # type: ignore[dict-item]
            {"role": "user", "content": "[ack #1: rejected: no_active_zoom]"},
            {"role": "assistant", "content": f"{_th(tout['think_recover'])}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"},
            {"role": "user", "content": f"[ack #2: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({u},{v})<|/act|>"},
        ])
    elif sc == "z_recover_miss_reaim":
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        u, v = rec["zoom_uv"]
        um, vm = rec["miss_zoom_uv"]
        ack2 = "[ack #2: dispatched]" if rec["miss_mode"] == "dispatched_unchanged" else "[ack #2: rejected: target_changed]"
        images = [rec["image_abs_path"], rec["crop_image_path"], rec["image_abs_path"], rec["crop_image_path"]]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_goal']}"},
            {"role": "assistant", "content": f"{_th(tout['think_t0'])}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"},
            {"role": "user", "content": f"[ack #1: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({um},{vm})<|/act|>", "supervised": False},  # type: ignore[dict-item]
            {"role": "user", "content": f"{ack2}<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th(tout['think_recover'])}<|act|>zoom({bx1},{by1},{bx2},{by2})<|/act|>"},
            {"role": "user", "content": f"[ack #3: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({u},{v})<|/act|>"},
        ])
    elif sc == "z_cross_subtask_reset":
        s1, s2 = rec["subtask1"], rec["subtask2"]
        b1 = s1["zoom_bbox"]
        u1, v1 = s1["zoom_uv"]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['goal_1']}"},
            {"role": "assistant", "content": f"{_th(tout['think_1'])}<|act|>zoom({b1[0]},{b1[1]},{b1[2]},{b1[3]})<|/act|>"},
            {"role": "user", "content": f"[ack #1: zoom_ready bbox=({b1[0]},{b1[1]},{b1[2]},{b1[3]})]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({u1},{v1})<|/act|>"},
        ])
        if rec["reset_kind"] == "reset_to_zoom":
            b2 = s2["zoom_bbox"]
            u2, v2 = s2["zoom_uv"]
            images = [s1["image_abs_path"], s1["crop_image_path"], s2["image_abs_path"], s2["crop_image_path"]]
            msgs.extend([
                {"role": "user", "content": f"[ack #2: dispatched]\n<|vision_start|><|image_pad|><|vision_end|>\n{tout['goal_2']}"},
                {"role": "assistant", "content": f"{_th(tout['think_2'])}<|act|>zoom({b2[0]},{b2[1]},{b2[2]},{b2[3]})<|/act|>"},
                {"role": "user", "content": f"[ack #3: zoom_ready bbox=({b2[0]},{b2[1]},{b2[2]},{b2[3]})]<|vision_start|><|image_pad|><|vision_end|>"},
                {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>zoom_click({u2},{v2})<|/act|>"},
            ])
        else:
            cx, cy = s2["click_xy"]
            images = [s1["image_abs_path"], s1["crop_image_path"], s2["image_abs_path"]]
            msgs.extend([
                {"role": "user", "content": f"[ack #2: dispatched]\n<|vision_start|><|image_pad|><|vision_end|>\n{tout['goal_2']}"},
                {"role": "assistant", "content": f"{_th('', force_empty=True)}<|act|>click({cx},{cy})<|/act|>"},
            ])
    else:  # z0_large_direct_click
        cx, cy = rec["click_xy"]
        images = [rec["image_abs_path"]]
        msgs.extend([
            {"role": "user", "content": f"<|vision_start|><|image_pad|><|vision_end|>\n{tout['user_goal']}"},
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
        "images": images,
        "messages": msgs,
    }


def _splice_one_streaming_sample(
    rec: Dict[str, Any],
    grids_map: Dict[Tuple[str, str], List[torch.Tensor]],
    tokenizer: Any,
    pt: ProtocolTokens,
    *,
    model_family: ModelFamily,
) -> CachedSample:
    """Build exact 1:1 `StatefulSessionRunner` streaming `CachedSample` reusing cached BF16 grids."""
    sc = rec["scenario_type"]
    tout = rec["teacher_output"]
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
        seg = build_user_input_tick(t_sec, text, tokenizer)
        _unsup(seg.token_ids)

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

    def _emit_zoom_obs(t_sec: float, ack_id: int, bbox: Sequence[int], emb_crop: torch.Tensor) -> None:
        hz, wz, dz = int(emb_crop.shape[0]), int(emb_crop.shape[1]), int(emb_crop.shape[2])
        bx1, by1, bx2, by2 = [int(x) for x in bbox]
        hdr = _enc_proto(tokenizer, f"{format_timestamp(t_sec)}[ack #{ack_id}: zoom_ready bbox=({bx1},{by1},{bx2},{by2})]")
        z_ids, z_coords = build_static_image_tokens(hz, wz)
        _unsup(hdr + z_ids)
        out_vis_coords.extend(z_coords)
        out_vis_chunks.append(emb_crop.reshape(hz * wz, dz).to(dtype=torch.bfloat16).contiguous())

    def _emit_think_and_act(think_text: str, act_body: str, *, supervised: bool = True, force_empty_think: bool = False) -> None:
        nonlocal step_idx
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
        a_ids = [pt.act_start_id] + _enc_proto(tokenizer, act_body) + [pt.act_end_id]
        out_ids.extend(tids + a_ids)
        out_lw.extend([w] * (len(tids) + len(a_ids)))
        step_idx += 1

    def _emit_think_say_sleep(think_text: str, say_text: str) -> None:
        nonlocal step_idx
        th = "" if force_empty_all else think_text.strip()
        base = len(out_ids)
        if model_family == "qwen4":
            if th:
                o = [THINK_OPEN_ID]
                b = encode_untrusted_text(tokenizer, th)
                c = [THINK_CLOSE_ID]
                tids = o + b + c
                think_spans.append(ThinkSpan(base, base + len(tids), step_idx, False, base + len(o), base + len(o) + len(b)))
            else:
                tids = [THINK_OPEN_ID, THINK_CLOSE_ID]
        else:
            if th:
                o = _enc_proto(tokenizer, f"{THINK_START_TOKEN}\n")
                b = encode_untrusted_text(tokenizer, th)
                c = _enc_proto(tokenizer, f"\n{THINK_END_TOKEN}")
                tids = o + b + c
                think_spans.append(ThinkSpan(base, base + len(tids), step_idx, False, base + len(o), base + len(o) + len(b)))
            else:
                tids = _enc_proto(tokenizer, f"{THINK_START_TOKEN}\n\n{THINK_END_TOKEN}")
        s_ids = [pt.say_start_id] + encode_untrusted_text(tokenizer, say_text.strip()) + [pt.say_end_id, pt.sleep_id]
        out_ids.extend(tids + s_ids)
        out_lw.extend([1.0] * (len(tids) + len(s_ids)))
        step_idx += 1

    def _emit_stay_sleep_ticks(t_start: float, emb: torch.Tensor, *, n_ticks: int = 2) -> float:
        """Append 1-2 post-completion settled 2-corner delta ticks each supervised with `<|sleep|>` (`gui_stay_sleep >= 2`)."""
        t_cur = t_start
        for k in range(n_ticks):
            t_cur = round(t_cur + (1.4 if k == 0 else 2.0), 1)
            _emit_corner_delta(t_cur, emb)
            out_ids.append(pt.sleep_id)
            out_lw.append(1.0)
        return t_cur

    def _emit_post_click_done_and_sleep(t_ack: float, ack_id: int, emb: torch.Tensor, *, n_stay: int = 1) -> float:
        """Close a completed click/zoom_click cleanly: `[ack: dispatched]` -> settled frame -> `<|sleep|>` + stay-sleep."""
        _emit_ack(t_ack, f"[ack #{ack_id}: dispatched]")
        t_done = round(t_ack + 0.5, 1)
        _emit_corner_delta(t_done, emb)
        out_ids.append(pt.sleep_id)
        out_lw.append(1.0)
        return _emit_stay_sleep_ticks(t_done, emb, n_ticks=n_stay)

    # Section 1: canonical system prefix
    sys_pfx = render_system_prefix(DEFAULT_GUI_SYSTEM_PROMPT, reasoning_effort=eff, model_family=model_family)
    _unsup(_enc_proto(tokenizer, sys_pfx))

    grid_hw: Tuple[int, int] = (22, 40)

    if sc == "z1_tiny_click":
        g = grids_map[("zoom", rec["source_sample_id"])]
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        u, v = rec["zoom_uv"]
        _emit_user(0.0, tout["user_goal"])
        grid_hw = _emit_full_kf(0.0, g[0])
        _emit_think_and_act(tout["think_zoom"], f"zoom({bx1},{by1},{bx2},{by2})", supervised=True)
        _emit_zoom_obs(0.5, 1, rec["zoom_bbox"], g[1])
        _emit_think_and_act("", f"zoom_click({u},{v})", supervised=True, force_empty_think=True)
        _emit_post_click_done_and_sleep(1.0, 2, g[0], n_stay=1)

    elif sc == "z2_targeted_read":
        g = grids_map[("zoom", rec["source_sample_id"])]
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        _emit_user(0.0, tout["user_question"])
        grid_hw = _emit_full_kf(0.0, g[0])
        _emit_think_and_act(tout["think_t0"], f"zoom({bx1},{by1},{bx2},{by2})", supervised=True)
        _emit_zoom_obs(0.5, 1, rec["zoom_bbox"], g[1])
        _emit_think_say_sleep(tout["think_t1"], tout["say_t1"])
        _emit_stay_sleep_ticks(0.9, g[0], n_ticks=2)

    elif sc == "z_recover_no_active_zoom":
        g = grids_map[("zoom", rec["source_sample_id"])]
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        u, v = rec["zoom_uv"]
        um, vm = rec["err_zoom_uv"]
        _emit_user(0.0, tout["user_goal"])
        grid_hw = _emit_full_kf(0.0, g[0])
        _emit_think_and_act("", f"zoom_click({um},{vm})", supervised=False, force_empty_think=True)
        _emit_ack(0.4, "[ack #1: rejected: no_active_zoom]")
        _emit_think_and_act(tout["think_recover"], f"zoom({bx1},{by1},{bx2},{by2})", supervised=True)
        _emit_zoom_obs(0.9, 2, rec["zoom_bbox"], g[1])
        _emit_think_and_act("", f"zoom_click({u},{v})", supervised=True, force_empty_think=True)
        _emit_post_click_done_and_sleep(1.4, 3, g[0], n_stay=1)

    elif sc == "z_recover_miss_reaim":
        g = grids_map[("zoom", rec["source_sample_id"])]
        bx1, by1, bx2, by2 = rec["zoom_bbox"]
        u, v = rec["zoom_uv"]
        um, vm = rec["miss_zoom_uv"]
        _emit_user(0.0, tout["user_goal"])
        grid_hw = _emit_full_kf(0.0, g[0])
        _emit_think_and_act(tout["think_t0"], f"zoom({bx1},{by1},{bx2},{by2})", supervised=True)
        _emit_zoom_obs(0.5, 1, rec["zoom_bbox"], g[1])
        _emit_think_and_act("", f"zoom_click({um},{vm})", supervised=False, force_empty_think=True)
        if rec["miss_mode"] == "dispatched_unchanged":
            _emit_ack(1.0, "[ack #2: dispatched]")
            _emit_corner_delta(1.4, g[0])
        else:
            _emit_ack(1.0, "[ack #2: rejected: target_changed]")
            _emit_full_kf(1.4, g[0])
        _emit_think_and_act(tout["think_recover"], f"zoom({bx1},{by1},{bx2},{by2})", supervised=True)
        _emit_zoom_obs(1.9, 3, rec["zoom_bbox"], g[1])
        _emit_think_and_act("", f"zoom_click({u},{v})", supervised=True, force_empty_think=True)
        _emit_post_click_done_and_sleep(2.4, 4, g[0], n_stay=1)

    elif sc == "z_cross_subtask_reset":
        s1, s2 = rec["subtask1"], rec["subtask2"]
        g1 = grids_map[("zoom", s1["source_sample_id"])]
        b1 = s1["zoom_bbox"]
        u1, v1 = s1["zoom_uv"]
        _emit_user(0.0, tout["goal_1"])
        grid_hw = _emit_full_kf(0.0, g1[0])
        _emit_think_and_act(tout["think_1"], f"zoom({b1[0]},{b1[1]},{b1[2]},{b1[3]})", supervised=True)
        _emit_zoom_obs(0.5, 1, b1, g1[1])
        _emit_think_and_act("", f"zoom_click({u1},{v1})", supervised=True, force_empty_think=True)
        t_after_s1 = _emit_post_click_done_and_sleep(1.0, 2, g1[0], n_stay=1)

        g2 = grids_map[(s2["src_cache_kind"], s2["source_sample_id"])]
        t_s2 = round(t_after_s1 + 1.5, 1)
        _emit_user(t_s2, tout["goal_2"])
        _emit_full_kf(t_s2, g2[0])
        if rec["reset_kind"] == "reset_to_zoom":
            b2 = s2["zoom_bbox"]
            u2, v2 = s2["zoom_uv"]
            _emit_think_and_act(tout["think_2"], f"zoom({b2[0]},{b2[1]},{b2[2]},{b2[3]})", supervised=True)
            _emit_zoom_obs(round(t_s2 + 0.5, 1), 3, b2, g2[1])
            _emit_think_and_act("", f"zoom_click({u2},{v2})", supervised=True, force_empty_think=True)
            _emit_post_click_done_and_sleep(round(t_s2 + 1.0, 1), 4, g2[0], n_stay=1)
        else:
            cx, cy = s2["click_xy"]
            _emit_think_and_act("", f"click({cx},{cy})", supervised=True, force_empty_think=True)
            _emit_post_click_done_and_sleep(round(t_s2 + 0.5, 1), 3, g2[0], n_stay=1)

    else:  # z0_large_direct_click
        g = grids_map[("fdc", rec["source_sample_id"])]
        cx, cy = rec["click_xy"]
        _emit_user(0.0, tout["user_goal"])
        grid_hw = _emit_full_kf(0.0, g[0])
        _emit_think_and_act("", f"click({cx},{cy})", supervised=True, force_empty_think=True)
        _emit_post_click_done_and_sleep(0.5, 1, g[0], n_stay=1)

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


def _load_needed_grids(
    cache_dir: Path,
    needed_ids: set[str],
    *,
    kind: str,
) -> Dict[Tuple[str, str], List[torch.Tensor]]:
    """Bounded low-RAM loader for only the exact visual grids needed (2–3 in-flight shards max)."""
    if not needed_ids:
        return {}
    mf = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    out: Dict[Tuple[str, str], List[torch.Tensor]] = {}

    def _read_shard(sh: Dict[str, Any]) -> List[Tuple[str, List[torch.Tensor]]]:
        metas: List[CacheSampleMeta] = []
        for ln in (cache_dir / sh["index_file"]).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("sample_id") in needed_ids:
                metas.append(CacheSampleMeta.from_dict(d))
        if not metas:
            return []
        local: List[Tuple[str, List[torch.Tensor]]] = []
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
                local.append((m.sample_id, _extract_image_grids_from_sample(rec)))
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
            for sid, grids in fut.result():
                out[(kind, sid)] = grids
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
    target_z2_cap: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Optional exact cap on buffered z2_targeted_read rows
    rows: List[Dict[str, Any]] = []
    z2_seen = 0
    for r in passed_rows:
        if r.get("scenario_type") == "z2_targeted_read":
            if target_z2_cap is not None and z2_seen >= target_z2_cap:
                continue
            z2_seen += 1
        rows.append(r)

    # 1. Write canonical dual-format native JSONL
    jsonl_out_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(_build_native_jsonl_row(r, model_family=model_family), ensure_ascii=False) + "\n")

    # 2. Collect exact source sample IDs needed from zoom & fdc caches
    need_zoom: set[str] = set()
    need_fdc: set[str] = set()
    for r in rows:
        if r["scenario_type"] == "z_cross_subtask_reset":
            need_zoom.add(r["subtask1"]["source_sample_id"])
            if r["subtask2"]["src_cache_kind"] == "zoom":
                need_zoom.add(r["subtask2"]["source_sample_id"])
            else:
                need_fdc.add(r["subtask2"]["source_sample_id"])
        elif r["src_cache_kind"] == "zoom":
            need_zoom.add(r["source_sample_id"])
        else:
            need_fdc.add(r["source_sample_id"])

    zoom_src = SRC_CACHE_ZOOM_4B if model_family == "qwen3_5" else SRC_CACHE_ZOOM_Q4
    fdc_src = SRC_CACHE_FDC_4B if model_family == "qwen3_5" else SRC_CACHE_FDC_Q4
    grids_map: Dict[Tuple[str, str], List[torch.Tensor]] = {}
    grids_map.update(_load_needed_grids(zoom_src, need_zoom, kind="zoom"))
    grids_map.update(_load_needed_grids(fdc_src, need_fdc, kind="fdc"))

    tok_path = TOK_PATH_4B if model_family == "qwen3_5" else TOK_PATH_Q4
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True, local_files_only=True)
    pt = bind_protocol_tokens(tokenizer)

    ref_mf = json.loads((zoom_src / "manifest.json").read_text(encoding="utf-8"))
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

    for r in rows:
        try:
            s = _splice_one_streaming_sample(r, grids_map, tokenizer, pt, model_family=model_family)
            writer.add(s)
            scen_counts[s.meta.scenario_type] += 1
            lang_counts[r["lang"]] += 1
            if len(dumped) < dump_decoded and (s.meta.scenario_type not in dumped_scens or len(dumped_scens) >= 6):
                dumped.append((s.meta.sample_id, s.meta.scenario_type, format_decoded_sample(s, tokenizer)))
                dumped_scens.add(s.meta.scenario_type)
        except Exception as exc:
            failed[f"{type(exc).__name__}:{str(exc)[:100]}"] += 1

    mf_out = writer.close()
    del grids_map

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
    print(f"[splice zoom_v2 {model_family}]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if dumped:
        print(f"\n=== DECODED ZOOM_V2 ({model_family}, n={len(dumped)}) ===", flush=True)
        for sid, sc, txt in dumped:
            print(f"\n--- {sid} [{sc}] ---\n{txt}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & 0-GPU Splice zoom_foveation_v2 (EN+ZH, <=30 tok <think>)")
    ap.add_argument("--mode", choices=["prepare", "pilot", "generate", "splice"], required=True)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model-family", choices=["qwen3_5", "qwen4", "both"], default="both")
    ap.add_argument("--dump-decoded", type=int, default=3)
    ap.add_argument("--n-z1", type=int, default=600)
    ap.add_argument("--n-z2", type=int, default=350)
    ap.add_argument("--n-rec-no-zoom", type=int, default=150)
    ap.add_argument("--n-rec-miss", type=int, default=150)
    ap.add_argument("--n-cross-reset", type=int, default=150)
    ap.add_argument("--n-z0", type=int, default=400)
    args = ap.parse_args()

    cand_path = args.work_dir / "candidates.jsonl"

    if args.mode == "prepare":
        build_candidates(
            cand_path,
            n_z1=args.n_z1,
            n_z2=args.n_z2,
            n_rec_no_zoom=args.n_rec_no_zoom,
            n_rec_miss=args.n_rec_miss,
            n_cross_reset=args.n_cross_reset,
            n_z0=args.n_z0,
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
                n_z1=args.n_z1,
                n_z2=args.n_z2,
                n_rec_no_zoom=args.n_rec_no_zoom,
                n_rec_miss=args.n_rec_miss,
                n_cross_reset=args.n_cross_reset,
                n_z0=args.n_z0,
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
            jsonl_out_path=pilot_dir / "zoom_foveation_v2_pilot_qwen35_native.jsonl",
            dst_cache_root=pilot_dir / "cache_4b",
            dump_decoded=args.dump_decoded,
        )
        sum_q4 = export_and_splice(
            passed_rows,
            model_family="qwen4",
            jsonl_out_path=pilot_dir / "zoom_foveation_v2_pilot_qwen4_4tier_native.jsonl",
            dst_cache_root=pilot_dir / "cache_q4",
            dump_decoded=args.dump_decoded,
        )
        proj_n = args.n_z1 + int(round(args.n_z2 * 1.12)) + args.n_rec_no_zoom + args.n_rec_miss + args.n_cross_reset + args.n_z0
        est_cost = round(float(gen_stats["estimated_cost_usd"]) * (proj_n / max(args.pilot_n, 1)), 2)
        report = {
            "schema_version": SCHEMA_VERSION,
            "pilot_gen_stats": gen_stats,
            "pilot_4b": sum_4b,
            "pilot_q4": sum_q4,
            "full_scale_projection": {
                "target_samples": args.n_z1 + args.n_z2 + args.n_rec_no_zoom + args.n_rec_miss + args.n_cross_reset + args.n_z0,
                "candidate_calls": proj_n,
                "est_api_cost_usd": est_cost,
                "est_wall_min": round(proj_n / max(float(gen_stats.get("eps_per_min", 1.0)), 0.1), 1),
            },
        }
        (pilot_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n[ZOOM_V2 PILOT PROJECTION]", json.dumps(report["full_scale_projection"], indent=2), flush=True)
        return

    if args.mode == "generate":
        cands = (
            [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if cand_path.exists()
            else build_candidates(
                cand_path,
                n_z1=args.n_z1,
                n_z2=args.n_z2,
                n_rec_no_zoom=args.n_rec_no_zoom,
                n_rec_miss=args.n_rec_miss,
                n_cross_reset=args.n_cross_reset,
                n_z0=args.n_z0,
            )
        )
        passed_rows, stats = run_generate(
            cands, args.work_dir / "generated_all.jsonl", args.work_dir / "costs", workers=args.workers, overwrite=False
        )
        (args.work_dir / "generation_summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[generate zoom_v2 DONE]", json.dumps(stats, indent=2), flush=True)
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
                jsonl_out_path=args.work_dir / "zoom_foveation_v2_qwen35_native.jsonl",
                dst_cache_root=DST_ROOT_4B,
                dump_decoded=args.dump_decoded,
                target_z2_cap=args.n_z2,
            )
        if args.model_family in ("qwen4", "both"):
            export_and_splice(
                passed_rows,
                model_family="qwen4",
                jsonl_out_path=args.work_dir / "zoom_foveation_v2_qwen4_4tier_native.jsonl",
                dst_cache_root=DST_ROOT_Q4,
                dump_decoded=args.dump_decoded,
                target_z2_cap=args.n_z2,
            )


if __name__ == "__main__":
    main()
