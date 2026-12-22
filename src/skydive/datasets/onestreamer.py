"""Priority 2 — OneStreamer-1M 7-step cleaning funnel (Bucket 2R, research_only).

Strictly enforces Blueprint §5.1 / §5.3 + verified #10 caveats:
  1. Event-type & source filter:
       - Keep ONLY the 5 proactive event types:
         alerts/reminders, proactive counting, anomaly detection,
         procedural step assist, temporal grounding.
       - Discard Live-WhisperX speech narration, dense captions, and instant QA.
       - Restrict strictly to ``OneStreamer-Core`` + ``InternVid/StreamForest``.
       - Exclude ``JoyVL`` and ``Streamo`` (no bundled videos in source repo).
       - Exclude ``AVA`` (``provenance: "reconstructed_from_frames"`` at 4 FPS).
  2. Exact clip-ID dedup vs OVO-Bench + conservative StreamingBench YouTube
     subset exclusion (via ``dedup.py``).
  3. Early deliverable: ``map_candidates_to_tars()`` maps surviving candidates
     to the minimal greedy set-cover list of ``.tar`` shard filenames from
     ``onestreamer_manifests/`` so ``@data-mirror-scout`` pulls ONLY those tars.
  4. Native 25–30 FPS decode (pure 128x32 resize to ``640x352``) + frame-diff
     coarse screening + binary search (``±3s``) via ``MuzeTeacherClient`` to
     pinpoint first pixel-visible frame ``t_vis`` (drop if spread > 250 ms).
  5. Two-sided pixel-only predictability filter (``t_vis - 2.0s`` MUST be
     "not yet occurred", ``t_vis + 0.5s`` MUST be "occurred").
  6. Sequence synthesis: start watch instruction + exponential backoff
     ``<|wait|>`` + first-tick ``<|say|>`` + **1:1 stratified wait-only
     negative clips** truncated strictly before event onset.
  7. Multi-bitrate H.264/H.265 re-encoding across ``1 / 4 / 8 / 20 Mbps`` and
     GOP ``0.5–4.0s`` before running ``DualKeyBeliefGate``.

Physical isolation: outputs strictly under ``research_only/bucket2_onestreamer/``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import random
import re
import subprocess
import tarfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np
from PIL import Image

from .dedup import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_DEDUP_ROOT,
    VideoDedupIndex,
    assert_isolated_path,
    build_video_dedup_index,
    make_wait_schedule_ms,
    normalize_video_id,
    normalize_video_relkey,
    smart_resize_128x32,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_ONESTREAMER_JSONL_DIR = DEFAULT_DATASET_ROOT / "raw" / "onestreamer_1m"
DEFAULT_MANIFESTS_DIR = DEFAULT_DATASET_ROOT / "raw" / "onestreamer_manifests"
DEFAULT_VIDEOS_DIR = DEFAULT_DATASET_ROOT / "raw" / "onestreamer_videos"
DEFAULT_ONESTREAMER_OUT_DIR = DEFAULT_DATASET_ROOT / "research_only" / "bucket2_onestreamer"

# Exact 5 allowed proactive event types.
ALLOWED_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "alerts_reminders",
        "proactive_counting",
        "anomaly_detection",
        "procedural_step_assist",
        "temporal_grounding",
    }
)

# Explicitly excluded sources (verified from #10).
EXCLUDED_SOURCE_TOKENS: frozenset[str] = frozenset(
    {
        "joyvl",
        "streamo",
        "ava",
        "live-whisperx",
        "live_whisperx",
        "whisperx",
        "mmduet_whisperx",
    }
)

# Allowed source scopes bundled inside yyd7/OneStreamer-Core-SourceVideo.
ALLOWED_SOURCE_PREFIXES: tuple[str, ...] = (
    "timelens2-93k",
    "timelens-100k",
    "timelens2",
    "timelens",
    "perceptiontest",
    "perception_test",
    "thumos",
    "ucf-crime",
    "ucf_crime",
    "ucfcrime",
    "coin",
    "ego4d",
    "internvid",
    "streamforest",
    "charades",
    "hirest",
    "youcook2",
    "youtube-collected",
    "youtube_collected",
    "onestreamer-core",
)

# Wait duration strata (seconds) for exact 1:1 positive:negative pairing.
WAIT_DURATION_BUCKETS_S: tuple[tuple[str, float, float], ...] = (
    ("0_2s", 0.0, 2.0),
    ("2_5s", 2.0, 5.0),
    ("5_10s", 5.0, 10.0),
    ("10_20s", 10.0, 20.0),
    ("20_40s", 20.0, 40.0),
    ("40p_s", 40.0, float("inf")),
)

# Deployment bitrate & GOP tiers (Blueprint §5.1 / §5.3).
TARGET_BITRATES_MBPS: tuple[int, ...] = (1, 4, 8, 20)
TARGET_GOP_RANGE_S: tuple[float, float] = (0.5, 4.0)

LOW_RES_TARGET = (640, 352)  # (W, H), 128x32 aligned, cheap accurate onset
MAX_ONSET_SPREAD_MS = 250.0


# ---------------------------------------------------------------------------
# Event-type & source classification
# ---------------------------------------------------------------------------
_DISCARD_PATTERNS = re.compile(
    r"(whisperx|live[-_ ]?whisper|narration|speech[_ -]?caption|dense[_ -]?caption|"
    r"instant[_ -]?qa|single[_ -]?turn[_ -]?qa|general[_ -]?qa|vqa)",
    re.IGNORECASE,
)


def classify_event_type(path_or_meta: str, record: Mapping[str, Any] | None = None) -> str | None:
    """Classify a OneStreamer record into one of the 5 proactive event types or None.

    Returns ``None`` for discarded tasks (Live-WhisperX narration, dense captions,
    Proactive_Caption_Memory, instant QA, or unknown non-proactive tasks).
    """
    hints: list[str] = [str(path_or_meta or "")]
    cls_task = ""
    cls_cat = ""
    if record:
        cls_obj = record.get("classification")
        if isinstance(cls_obj, Mapping):
            cls_task = str(cls_obj.get("task") or "")
            cls_cat = str(cls_obj.get("category") or "")
            hints.extend([cls_cat, cls_task, str(cls_obj.get("collection") or "")])
        for k in ("task", "task_type", "event_type", "category", "subtask", "subset", "source"):
            v = record.get(k)
            if v:
                hints.append(str(v))
    blob = " | ".join(hints).lower()

    # Explicitly discard dense/flat/hierarchical captioning & narration & Live-WhisperX!
    if any(k in blob for k in ("proactive_caption_memory", "flat_captioning", "hierarchical_captioning", "whisperx", "narration", "dense_caption", "dense caption")):
        return None

    # Exclude Molmo2-Cap/VideoCapQA non-proactive streaming visual QA files.
    if "molmo2-cap" in blob or "molmo2-videocapqa" in blob:
        return None
    # Use explicit classification.task when available (onestreamer-public-meta-v1).
    t_low = cls_task.strip().lower()
    if t_low:
        if t_low in {"alerts and reminders", "alerts_reminders", "alert", "reminder"}:
            return "alerts_reminders"
        if t_low in {"active counting", "proactive counting", "proactive_counting"}:
            return "proactive_counting"
        if t_low in {"anomaly qa", "anomaly detection", "anomaly_detection"}:
            return "anomaly_detection"
        if t_low in {"procedural qa", "procedural step assist", "procedural_step_assist"}:
            return "procedural_step_assist"
        if t_low in {"temporal grounding", "temporal_grounding"}:
            # Exclude bbox tracking (lasot) if routed through temporal grounding.
            if "lasot" in blob:
                return None
            return "temporal_grounding"
        # Discard all other Perception&Memory QA (general QA, spatial QA, answerability, counting QA, etc.)
        return None

    # Fallback heuristic for generic/synthetic records without classification dict.
    if _DISCARD_PATTERNS.search(blob):
        if "temporal_grounding" not in blob and "temporal grounding" not in blob and "timelens" not in blob:
            return None

    if any(k in blob for k in ("alert", "reminder", "proactive_alert", "notify")):
        return "alerts_reminders"
    if any(k in blob for k in ("count", "counting", "proactive_count", "repetition")):
        return "proactive_counting"
    if any(k in blob for k in ("anomaly", "anomal", "ucf-crime", "ucf_crime", "ucfcrime", "abnormal")):
        return "anomaly_detection"
    if any(k in blob for k in ("procedural", "step_assist", "step assist", "step_boundary", "coin", "youcook", "assembly", "next_step")):
        return "procedural_step_assist"
    if any(k in blob for k in ("temporal_grounding", "temporal grounding", "timelens", "moment", "thumos", "internvid_temporal", "streamforest", "hirest", "charades")):
        return "temporal_grounding"
    return None


def is_excluded_source(path_or_meta: str, record: Mapping[str, Any] | None = None) -> tuple[bool, str]:
    """Check if record belongs to JoyVL, Streamo, AVA, or Live-WhisperX."""
    hints: list[str] = [str(path_or_meta or "")]
    if record:
        for k in ("source", "dataset", "subset", "video", "video_path", "hf_video_path", "provenance"):
            v = record.get(k)
            if v:
                hints.append(str(v))
    blob = " | ".join(hints).lower()

    # Skip known 3-FPS TimeLens-100K/internvid_vtime sub-clips up front (verified via ffprobe).
    if "internvid_vtime" in blob:
        return True, "excluded_source:internvid_vtime_3fps"
    if "reconstructed_from_frames" in blob:
        return True, "provenance_reconstructed_from_frames"

    for tok in ("joyvl", "streamo", "live-whisperx", "live_whisperx", "whisperx"):
        if tok in blob:
            return True, f"excluded_source:{tok}"

    # Match AVA as a path segment or standalone token (avoid matching "java" or "avatar").
    if re.search(r"(^|[/_|\-.\s])ava([/_|\-.\s]|$)", blob):
        return True, "excluded_source:ava_4fps"

    return False, ""


def is_allowed_bundled_source(path_or_meta: str, record: Mapping[str, Any] | None = None) -> bool:
    """Confirm record falls within OneStreamer-Core or InternVid/StreamForest scope."""
    hints: list[str] = [str(path_or_meta or "")]
    if record:
        for k in ("source", "dataset", "subset", "video", "video_path", "hf_video_path"):
            v = record.get(k)
            if v:
                hints.append(str(v))
    blob = " | ".join(hints).lower()
    return any(prefix in blob for prefix in ALLOWED_SOURCE_PREFIXES)


def _extract_video_path(record: Mapping[str, Any]) -> str:
    for k in ("hf_video_path", "video_path", "video", "clip_path", "video_id", "path"):
        v = record.get(k)
        if v:
            return str(v).strip()
    return ""


_SPAN_TEXT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:to|-|–)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b",
    re.IGNORECASE,
)


def _extract_coarse_window(record: Mapping[str, Any]) -> tuple[float, float] | None:
    """Extract coarse ``(start_s, end_s)`` event window from varied OneStreamer JSONL schemas."""
    # 1. Real onestreamer-public-meta-v1 timeline schema:
    timeline = record.get("timeline")
    if isinstance(timeline, list) and timeline:
        # Prefer first proactive "response" event (with optional preceding "standby" interval).
        prev_standby_start: float | None = None
        for item in timeline:
            if not isinstance(item, Mapping):
                continue
            itype = str(item.get("type") or "").lower()
            if itype == "standby" and isinstance(item.get("interval"), (list, tuple)) and len(item["interval"]) >= 1:
                try:
                    prev_standby_start = float(item["interval"][0])
                except (TypeError, ValueError):
                    pass
            elif itype == "response" and item.get("at") is not None:
                try:
                    at = float(item["at"])
                    s = prev_standby_start if prev_standby_start is not None else at
                    return (min(s, at), max(s, at))
                except (TypeError, ValueError):
                    pass
        # For temporal grounding "answer" rows containing textual timestamp spans
        for item in timeline:
            if not isinstance(item, Mapping):
                continue
            txt = str(item.get("text") or "")
            m = _SPAN_TEXT_RE.search(txt)
            if m:
                s, e = float(m.group(1)), float(m.group(2))
                return (min(s, e), max(s, e))
        # Procedural QA: only keep affirmative "Yes" with valid video_ranges
        for item in timeline:
            if isinstance(item, Mapping) and str(item.get("type") or "").lower() == "answer":
                txt = str(item.get("text") or "").strip().lower()
                if txt == "yes":
                    vrs = record.get("video_ranges")
                    if isinstance(vrs, list) and vrs and isinstance(vrs[0], (list, tuple)) and len(vrs[0]) >= 2:
                        s, e = float(vrs[0][0]), float(vrs[0][1])
                        return (min(s, e), max(s, e))

    # 2. Direct numeric fields (generic / synthetic schemas)
    for sk, ek in (
        ("start_time", "end_time"),
        ("start_s", "end_s"),
        ("start", "end"),
        ("event_start", "event_end"),
        ("onset_s", "offset_s"),
    ):
        if sk in record and record[sk] is not None:
            try:
                s = float(record[sk])
                e = float(record.get(ek, s))
                return (min(s, e), max(s, e))
            except (TypeError, ValueError):
                pass
    for tk in ("timestamp", "timestamps", "span", "window", "segment"):
        val = record.get(tk)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            try:
                s, e = float(val[0]), float(val[1])
                return (min(s, e), max(s, e))
            except (TypeError, ValueError):
                pass
        if isinstance(val, (int, float)):
            t = float(val)
            return (t, t)
    for tk in ("trigger_time", "onset", "time"):
        if tk in record and record[tk] is not None:
            try:
                t = float(record[tk])
                return (t, t)
            except (TypeError, ValueError):
                pass
    return None


_COIN_PROC_STEP_RE = re.compile(
    r"whole procedures\s*:\s*(.+?)\s*your task is",
    re.IGNORECASE | re.DOTALL,
)
_ACTIVE_COUNT_RE = re.compile(
    r"immediately after every occurrence\s*:\s*(.+?)\.?$",
    re.IGNORECASE | re.DOTALL,
)
_FIRST_SPAN_DESC_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:to|-|–)\s*\d+(?:\.\d+)?\s*(?:seconds|second|secs|sec|s)\s*[,:]?\s*([^\n.]+)",
    re.IGNORECASE,
)


def _extract_instruction(record: Mapping[str, Any], event_type: str) -> str:
    # Real onestreamer-public-meta-v1 prompts list:
    prompts = record.get("prompts")
    raw_prompt = ""
    if isinstance(prompts, list):
        for p in prompts:
            if isinstance(p, Mapping) and p.get("text"):
                txt = str(p["text"]).strip()
                if txt:
                    raw_prompt = txt
                    break
    if raw_prompt:
        if event_type == "procedural_step_assist":
            m = _COIN_PROC_STEP_RE.search(raw_prompt)
            if m:
                step = m.group(1).strip().strip('"').strip("'")
                return f"Watch the video and notify me when this step begins: {step}."
        if event_type == "temporal_grounding":
            desc = _extract_event_description(record)
            if desc and desc != "The target event is now visible." and not desc.startswith("1"):
                return f"Watch the video and notify me when the following action begins: {desc}."
        return raw_prompt
    for k in ("instruction", "question", "query", "prompt", "user_query", "task_prompt"):
        v = record.get(k)
        if v and str(v).strip():
            return str(v).strip()
    convs = record.get("conversations") or record.get("messages")
    if isinstance(convs, list):
        for msg in convs:
            if isinstance(msg, Mapping):
                role = str(msg.get("from") or msg.get("role") or "").lower()
                if role in {"human", "user"}:
                    txt = str(msg.get("value") or msg.get("content") or "").strip()
                    txt = re.sub(r"<video>|<image>", "", txt).strip()
                    if txt:
                        return txt
    return f"Watch the video and notify me when the {event_type.replace('_', ' ')} event occurs."


def _extract_event_description(record: Mapping[str, Any]) -> str:
    # Real onestreamer-public-meta-v1: extract grounded visual descriptions
    # instead of bare "Yes" (COIN procedural_qa) or bare "1" (PerceptionTest counting)!
    prompts = record.get("prompts")
    prompt_txt = ""
    if isinstance(prompts, list):
        for p in prompts:
            if isinstance(p, Mapping) and p.get("text"):
                prompt_txt = str(p["text"]).strip()
                break

    timeline = record.get("timeline")
    if isinstance(timeline, list):
        for item in timeline:
            if isinstance(item, Mapping) and str(item.get("type") or "").lower() == "response":
                txt = str(item.get("text") or "").strip()
                if not txt:
                    continue
                # PerceptionTest / THUMOS active counting emits " 1", " 2", ...
                if txt.isdigit() and prompt_txt:
                    mc = _ACTIVE_COUNT_RE.search(prompt_txt)
                    if mc:
                        return mc.group(1).strip().rstrip(".")
                return txt
        for item in timeline:
            if isinstance(item, Mapping) and str(item.get("type") or "").lower() == "answer":
                txt = str(item.get("text") or "").strip()
                if not txt:
                    continue
                # COIN procedural_qa emits "Yes" — pull step name from prompt!
                if txt.lower() in {"yes", "no"} and prompt_txt:
                    mp = _COIN_PROC_STEP_RE.search(prompt_txt)
                    if mp:
                        return mp.group(1).strip().rstrip(".")
                # COIN temporal_grounding emits "17.0 - 24.0 seconds, place a piece of paper..."
                ms = _FIRST_SPAN_DESC_RE.search(txt)
                if ms:
                    cleaned = ms.group(1).strip().rstrip(".,; ")
                    if len(cleaned) >= 4:
                        return cleaned
                return txt
    for k in ("answer", "response", "event_description", "caption", "label", "description", "text"):
        v = record.get(k)
        if v and str(v).strip():
            return str(v).strip()
    convs = record.get("conversations") or record.get("messages")
    if isinstance(convs, list):
        for msg in reversed(convs):
            if isinstance(msg, Mapping):
                role = str(msg.get("from") or msg.get("role") or "").lower()
                if role in {"gpt", "assistant"}:
                    txt = str(msg.get("value") or msg.get("content") or "").strip()
                    if txt:
                        return txt
    return "The target event is now visible."


# ---------------------------------------------------------------------------
# Manifest parsing & minimal greedy set-cover TAR mapper
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ManifestVideoEntry:
    tar_name: str
    member_path: str
    hf_video_path: str
    norm_id: str
    relkey: str
    provenance: str
    fps: float | None
    size_bytes: int


@dataclass
class CandidateEvent:
    event_id: str
    event_type: str
    source_jsonl: str
    source_name: str
    video_path: str
    norm_video_id: str
    coarse_start_s: float
    coarse_end_s: float
    instruction: str
    event_description: str
    tar_name: str = ""
    member_path: str = ""
    provenance: str = ""
    manifest_fps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_onestreamer_manifests(manifests_dir: str | Path) -> tuple[dict[str, list[ManifestVideoEntry]], dict[str, list[ManifestVideoEntry]], dict[str, int]]:
    """Index all ``.manifest.json`` files from ``OneStreamer-Core-SourceVideo``.

    Returns ``(by_relkey, by_stem, tar_sizes_bytes)``. Automatically skips entries
    whose provenance is ``reconstructed_from_frames`` or belonging to ``AVA``.
    """
    mdir = Path(manifests_dir)
    if not mdir.exists():
        raise FileNotFoundError(f"Manifests directory not found: {mdir}")

    by_relkey: dict[str, list[ManifestVideoEntry]] = defaultdict(list)
    by_stem: dict[str, list[ManifestVideoEntry]] = defaultdict(list)
    tar_sizes: dict[str, int] = {}

    for mf in sorted(mdir.rglob("*.manifest.json")):
        data = json.loads(mf.read_text(encoding="utf-8"))
        rel_mf = mf.relative_to(mdir).as_posix()
        default_tar = rel_mf[: -len(".manifest.json")]
        if not default_tar.endswith(".tar"):
            default_tar = f"{default_tar}.tar"
        default_tar_parent = Path(default_tar).parent.as_posix()

        def _qualify_tar(raw_tar: str) -> str:
            if "/" in raw_tar or default_tar_parent in ("", "."):
                return raw_tar
            return f"{default_tar_parent}/{raw_tar}"

        if isinstance(data, Mapping):
            raw_tar_field = (
                data.get("tar") or data.get("tar_file") or data.get("archive") or data.get("shard")
            )
            tar_name = _qualify_tar(str(raw_tar_field)) if raw_tar_field else default_tar
            if data.get("tar_size_bytes") or data.get("archive_size_bytes"):
                tar_sizes[tar_name] = int(data.get("tar_size_bytes") or data.get("archive_size_bytes"))
            raw_items = (
                data.get("assets")
                or data.get("entries")
                or data.get("files")
                or data.get("videos")
                or data.get("items")
                or data.get("members")
                or []
            )
        elif isinstance(data, list):
            tar_name = default_tar
            raw_items = data
        else:
            continue

        total_bytes = 0
        kept_assets = 0
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            member = str(
                item.get("archive_member")
                or item.get("member")
                or item.get("member_path")
                or item.get("path")
                or item.get("name")
                or ""
            )
            hf_vp = str(item.get("hf_video_path") or item.get("video_path") or item.get("source_path") or member)
            prov = str(item.get("provenance") or "")
            item_src = str(item.get("source") or "")
            # NOTE: In OneStreamer manifests, sequence.fps==4 reflects the upstream
            # frame-cache storage tag on COIN/Ego4D while the bundled MP4 is original
            # native FPS. Only reject explicit non-sequence low-fps metadata here;
            # true MP4 FPS is verified during PyAV decode in Step 3.
            fps_raw = item.get("orig_fps") or item.get("frame_rate") or item.get("fps")
            fps_val = float(fps_raw) if fps_raw is not None else None
            size_b = int(item.get("size_bytes") or item.get("size") or item.get("bytes") or 0)
            total_bytes += size_b

            # Exclude AVA, TVQA, and any reconstructed_from_frames assets directly!
            excluded, _ = is_excluded_source(f"{item_src} {tar_name}/{member} {hf_vp} {prov}")
            if excluded:
                continue
            if fps_val is not None and fps_val < 15.0:
                continue
            kept_assets += 1

            raw_entry_tar = item.get("archive_path") or item.get("tar_name") or item.get("tar")
            entry_tar = _qualify_tar(str(raw_entry_tar)) if raw_entry_tar else tar_name
            ref = hf_vp or member
            entry = ManifestVideoEntry(
                tar_name=entry_tar,
                member_path=member,
                hf_video_path=hf_vp,
                norm_id=normalize_video_id(ref),
                relkey=normalize_video_relkey(ref),
                provenance=prov,
                fps=fps_val,
                size_bytes=size_b,
            )
            if entry.relkey:
                by_relkey[entry.relkey].append(entry)
            if entry.norm_id:
                by_stem[entry.norm_id].append(entry)
            # Also index member stem if distinct from hf_video_path stem.
            m_stem = normalize_video_id(member)
            m_rel = normalize_video_relkey(member)
            if m_rel and m_rel != entry.relkey:
                by_relkey[m_rel].append(entry)
            if m_stem and m_stem != entry.norm_id:
                by_stem[m_stem].append(entry)

        if kept_assets > 0 and tar_name not in tar_sizes and total_bytes > 0:
            tar_sizes[tar_name] = total_bytes

    return by_relkey, by_stem, tar_sizes


def select_minimal_tars(
    candidates: Sequence[CandidateEvent],
    tar_sizes_bytes: Mapping[str, int],
    *,
    target_candidates: int = 12_000,
    max_download_gb: float = 125.0,
) -> tuple[list[str], list[CandidateEvent], dict[str, Any]]:
    """Event-type-balanced greedy set-cover selecting minimal ``.tar`` shards.

    Stage 1 ensures every available proactive event type gets balanced coverage
    (up to ``target_candidates // n_types`` each, picking highest candidate
    density per GB). Stage 2 fills remaining candidate/GB budget with the
    highest overall density tars.
    """
    by_tar: dict[str, list[CandidateEvent]] = defaultdict(list)
    for ev in candidates:
        if ev.tar_name:
            by_tar[ev.tar_name].append(ev)

    def _tar_gb(t: str) -> float:
        return max(tar_sizes_bytes.get(t, 5 * 1024 ** 3) / (1024 ** 3), 0.25)

    selected_tars: list[str] = []
    selected_set: set[str] = set()
    selected_events: list[CandidateEvent] = []
    type_counts: Counter[str] = Counter()
    total_bytes = 0
    max_bytes = int(max_download_gb * (1024 ** 3))

    present_types = sorted({ev.event_type for ev in candidates if ev.tar_name})
    per_type_target = max(1, target_candidates // max(1, len(present_types)))

    def _add_tar(t: str) -> bool:
        nonlocal total_bytes
        if t in selected_set:
            return False
        sz = int(tar_sizes_bytes.get(t, 5 * 1024 ** 3))
        if selected_tars and total_bytes + sz > max_bytes:
            return False
        selected_tars.append(t)
        selected_set.add(t)
        evs = by_tar[t]
        selected_events.extend(evs)
        for ev in evs:
            type_counts[ev.event_type] += 1
        total_bytes += sz
        return True

    # Stage 1: ensure every proactive event type is represented up to per_type_target
    # (starting with rarest/most-proactive types first so TimeLens/UCF-Crime/PerceptionTest
    # aren't crowded out by giant COIN tars!).
    type_order = sorted(
        present_types,
        key=lambda et: sum(1 for e in candidates if e.event_type == et),
    )
    for et in type_order:
        if type_counts[et] >= per_type_target:
            continue
        et_tars = sorted(
            [t for t in by_tar if t not in selected_set and any(e.event_type == et for e in by_tar[t])],
            key=lambda t: (
                sum(1 for e in by_tar[t] if e.event_type == et) / _tar_gb(t),
                len(by_tar[t]),
            ),
            reverse=True,
        )
        for t in et_tars:
            if type_counts[et] >= per_type_target:
                break
            _add_tar(t)

    # Stage 2: fill remaining candidate/GB budget by overall density.
    if len(selected_events) < target_candidates:
        rem_tars = sorted(
            [t for t in by_tar if t not in selected_set],
            key=lambda t: (len(by_tar[t]) / _tar_gb(t), len(by_tar[t])),
            reverse=True,
        )
        for t in rem_tars:
            if len(selected_events) >= target_candidates:
                break
            _add_tar(t)

    meta = {
        "num_tars_selected": len(selected_tars),
        "estimated_download_gb": round(total_bytes / (1024 ** 3), 3),
        "selected_candidates": len(selected_events),
        "total_mapped_candidates": len(candidates),
        "event_type_counts": dict(Counter(e.event_type for e in selected_events)),
        "source_counts": dict(Counter(e.source_name for e in selected_events)),
    }
    return selected_tars, selected_events, meta


def map_candidates_to_tars(
    jsonl_dir: str | Path = DEFAULT_ONESTREAMER_JSONL_DIR,
    manifests_dir: str | Path = DEFAULT_MANIFESTS_DIR,
    output_dir: str | Path = DEFAULT_ONESTREAMER_OUT_DIR,
    *,
    dedup_root: str | Path = DEFAULT_DEDUP_ROOT,
    dedup_index: VideoDedupIndex | None = None,
    target_candidates: int = 12_000,
    max_download_gb: float = 125.0,
    conservative_streamingbench: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Steps 1–2 + early deliverable: filter JSONLs, dedup, emit minimal TAR list."""
    out_dir = assert_isolated_path(output_dir, "research_only")
    out_dir.mkdir(parents=True, exist_ok=True)

    if dedup_index is None:
        dedup_index = build_video_dedup_index(dedup_root)

    by_relkey, by_stem, tar_sizes = load_onestreamer_manifests(manifests_dir)

    jdir = Path(jsonl_dir)
    jsonls = sorted(jdir.rglob("*.jsonl"))
    if not jsonls:
        raise FileNotFoundError(f"No JSONL files found under {jdir}")

    funnel: Counter[str] = Counter()
    discard_reasons: Counter[str] = Counter()
    mapped_candidates: list[CandidateEvent] = []
    seen_event_keys: set[tuple[str, str, int]] = set()

    for jf in jsonls:
        rel_j = str(jf.relative_to(jdir))
        # Fast file-level check for obviously excluded subsets (e.g., JoyVL/Streamo/AVA/WhisperX)
        file_excl, file_reason = is_excluded_source(rel_j)
        if file_excl:
            discard_reasons[f"file:{file_reason}"] += 1
            continue

        with jf.open("r", encoding="utf-8", errors="ignore") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                funnel["raw_rows"] += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    discard_reasons["invalid_json"] += 1
                    continue
                if not isinstance(rec, Mapping):
                    discard_reasons["non_dict_row"] += 1
                    continue

                # Step 1a: excluded sources (JoyVL / Streamo / AVA / Live-WhisperX)
                excl, reason = is_excluded_source(rel_j, rec)
                if excl:
                    discard_reasons[reason] += 1
                    continue

                # Step 1b: 5 proactive event types ONLY
                ev_type = classify_event_type(rel_j, rec)
                if ev_type is None:
                    discard_reasons["non_proactive_or_qa_caption"] += 1
                    continue
                funnel["after_event_type_filter"] += 1

                # Step 1c: bundled source scope (OneStreamer-Core + InternVid/StreamForest)
                if not is_allowed_bundled_source(rel_j, rec):
                    discard_reasons["outside_bundled_core_scope"] += 1
                    continue
                funnel["after_source_scope_filter"] += 1

                vpath = _extract_video_path(rec)
                if not vpath:
                    discard_reasons["missing_video_path"] += 1
                    continue

                # Step 2: OVO-Bench exact clip-ID + conservative StreamingBench dedup
                src_name = str(rec.get("source") or rec.get("dataset") or rel_j.split("/")[0])
                subset_name = str(rec.get("subset") or "")
                is_dup, dup_reason = dedup_index.check_overlap(
                    vpath,
                    source=src_name,
                    subset=subset_name,
                    conservative_streamingbench=conservative_streamingbench,
                )
                if is_dup:
                    discard_reasons[dup_reason.split(":", 1)[0]] += 1
                    continue
                funnel["after_eval_dedup"] += 1

                win = _extract_coarse_window(rec)
                if win is None:
                    discard_reasons["missing_timestamp"] += 1
                    continue

                relkey = normalize_video_relkey(vpath)
                stem = normalize_video_id(vpath)
                hits = by_relkey.get(relkey) or by_stem.get(stem)
                if not hits:
                    discard_reasons["not_in_source_manifests"] += 1
                    continue
                entry = hits[0]

                # Deduplicate identical (video, event_type, coarse_start_s)
                dedup_key = (entry.norm_id, ev_type, int(round(win[0])))
                if dedup_key in seen_event_keys:
                    discard_reasons["duplicate_event_key"] += 1
                    continue
                seen_event_keys.add(dedup_key)

                mapped_candidates.append(
                    CandidateEvent(
                        event_id=f"os_{len(mapped_candidates):07d}",
                        event_type=ev_type,
                        source_jsonl=rel_j,
                        source_name=src_name,
                        video_path=vpath,
                        norm_video_id=entry.norm_id,
                        coarse_start_s=float(win[0]),
                        coarse_end_s=float(win[1]),
                        instruction=_extract_instruction(rec, ev_type),
                        event_description=_extract_event_description(rec),
                        tar_name=entry.tar_name,
                        member_path=entry.member_path,
                        provenance=entry.provenance,
                        manifest_fps=entry.fps,
                    )
                )
                funnel["mapped_to_manifests"] += 1

    # Deterministic shuffle within tars happens later; greedy set cover minimizes download GB.
    rng = random.Random(seed)
    rng.shuffle(mapped_candidates)
    selected_tars, selected_events, tar_meta = select_minimal_tars(
        mapped_candidates,
        tar_sizes,
        target_candidates=target_candidates,
        max_download_gb=max_download_gb,
    )

    tars_txt = out_dir / "selected_tars.txt"
    tars_json = out_dir / "selected_tars.json"
    cands_jsonl = out_dir / "candidate_events.jsonl"
    stats_json = out_dir / "funnel_stats.json"

    tars_txt.write_text("\n".join(selected_tars) + ("\n" if selected_tars else ""), encoding="utf-8")
    tars_json.write_text(
        json.dumps({"selected_tars": selected_tars, **tar_meta}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with cands_jsonl.open("w", encoding="utf-8") as fout:
        for ev in selected_events:
            fout.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")

    report = {
        "funnel_counts": dict(funnel),
        "discard_reasons": dict(discard_reasons),
        "dedup_index": dedup_index.to_summary(),
        "tar_selection": tar_meta,
        "outputs": {
            "selected_tars_txt": str(tars_txt),
            "selected_tars_json": str(tars_json),
            "candidate_events_jsonl": str(cands_jsonl),
        },
        "license_tier": "research_only",
        "commercial_clean": False,
    }
    stats_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Steps 3–4: Native FPS decode, frame-diff coarse screening, binary search
# onset relabeling, and two-sided predictability filter via MuzeTeacherClient
# ---------------------------------------------------------------------------
class VisionJudge(Protocol):
    """Minimal sync callable interface satisfied by MuzeTeacherClient adapters."""

    def __call__(self, prompt: str, images_jpeg_b64: Sequence[str]) -> str: ...


def make_muze_vision_judge(
    client: Any,
    *,
    cache_namespace: str = "onestreamer_onset",
) -> VisionJudge:
    """Adapt ``skydive.teacher.MuzeTeacherClient`` into a ``VisionJudge`` callable.

    Calls ``client.chat_sync(messages=..., cache_namespace=...)`` directly with
    ``data:image/jpeg;base64,...`` URLs so it matches ``MuzeTeacherClient``'s exact
    signature (``chat_vision_sync`` expects raw ``bytes`` or local file paths).
    """

    def _judge(prompt: str, images_jpeg_b64: Sequence[str]) -> str:
        image_urls = [
            b64 if b64.startswith("data:") else f"data:image/jpeg;base64,{b64}"
            for b64 in images_jpeg_b64
        ]
        if hasattr(client, "chat_sync"):
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for url in image_urls:
                content.append({"type": "image_url", "image_url": {"url": url}})
            resp = client.chat_sync(
                messages=[{"role": "user", "content": content}],
                cache_namespace=cache_namespace,
            )
            return str(resp.text if hasattr(resp, "text") else resp)
        if hasattr(client, "chat_vision_sync"):
            import base64

            raw_imgs = [
                base64.b64decode(b64.split(",", 1)[1] if b64.startswith("data:") else b64)
                for b64 in images_jpeg_b64
            ]
            resp = client.chat_vision_sync(prompt=prompt, images=raw_imgs)
            return str(resp.text if hasattr(resp, "text") else resp)
        raise TypeError(f"Unsupported teacher client object: {type(client)!r}")

    return _judge


def _frame_to_jpeg_b64(frame: np.ndarray, size: tuple[int, int] = LOW_RES_TARGET) -> str:
    im = Image.fromarray(frame)
    if (im.width, im.height) != size:
        im = im.resize(size, resample=Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_yes_no(reply: str) -> bool | None:
    low = str(reply or "").strip().lower()
    if not low:
        return None
    if re.search(r"\b(yes|occurred|visible|happened|present|true)\b", low) and "not yet" not in low and "no," not in low:
        if re.search(r"\b(not yet|has not|hasn't|not occurred|no event|absent|false)\b", low):
            return False
        return True
    if re.search(r"\b(no|not yet|has not|hasn't|not occurred|absent|false)\b", low):
        return False
    return None


def coarse_screen_frame_diffs(
    frames: Sequence[np.ndarray],
    timestamps_ms: Sequence[int],
    *,
    top_k: int = 3,
    min_gap_ms: int = 500,
) -> list[int]:
    """Return top-K frame indices with highest visual change separated by ``min_gap_ms``."""
    n = len(frames)
    if n <= 1:
        return [0] if n == 1 else []
    scores = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        a = frames[i - 1].astype(np.float32)
        b = frames[i].astype(np.float32)
        if a.shape == b.shape:
            # Blend global mean abs diff + 95th-percentile local change to catch small alerts.
            diff = np.abs(b - a)
            scores[i] = float(0.4 * np.mean(diff) + 0.6 * np.percentile(diff, 95))
    order = list(np.argsort(-scores))
    chosen: list[int] = []
    for idx in order:
        if idx == 0:
            continue
        t = timestamps_ms[idx]
        if all(abs(t - timestamps_ms[c]) >= min_gap_ms for c in chosen):
            chosen.append(int(idx))
            if len(chosen) >= top_k:
                break
    return sorted(chosen)


def binary_search_onset_ms(
    frames: Sequence[np.ndarray],
    timestamps_ms: Sequence[int],
    event_description: str,
    judge: VisionJudge,
    *,
    max_spread_ms: float = MAX_ONSET_SPREAD_MS,
    verify_passes: int = 2,
) -> tuple[int | None, float, str]:
    """Binary search first pixel-visible frame ``t_vis`` inside ``±3s`` window.

    Returns ``(t_vis_ms_or_None, spread_ms, status)``. Drops samples whose
    multi-probe / bracket spread exceeds ``max_spread_ms`` (250 ms).
    """
    n = len(frames)
    if n < 2:
        return None, float("inf"), "too_few_frames"

    def _ask_occurred(idx: int) -> bool | None:
        img_b64 = _frame_to_jpeg_b64(frames[idx], LOW_RES_TARGET)
        prompt = (
            "Look ONLY at this single video frame (no audio, no subtitles). "
            f"Target event: {event_description}\n"
            "Has this event ALREADY begun or become visually visible in this frame? "
            "Answer strictly YES or NO."
        )
        return _parse_yes_no(judge(prompt, [img_b64]))

    # Check window endpoints first.
    if _ask_occurred(n - 1) is not True:
        return None, float("inf"), "event_not_visible_at_window_end"
    start_state = _ask_occurred(0)
    if start_state is True:
        return None, float("inf"), "event_already_visible_at_window_start"

    # Primary binary search + optional independent pass seeded from frame-diff peak.
    estimates: list[int] = []
    for p_idx in range(max(1, verify_passes)):
        lo, hi = 0, n - 1
        if p_idx == 1:
            peaks = coarse_screen_frame_diffs(frames, timestamps_ms, top_k=1)
            if peaks:
                pk = peaks[0]
                ans = _ask_occurred(pk)
                if ans is True:
                    hi = pk
                elif ans is False:
                    lo = pk
        while hi - lo > 1:
            if timestamps_ms[hi] - timestamps_ms[lo] <= 80:
                break
            mid = (lo + hi) // 2
            ans = _ask_occurred(mid)
            if ans is True:
                hi = mid
            elif ans is False:
                lo = mid
            else:
                return None, float("inf"), "ambiguous_teacher_reply"
        estimates.append(int(timestamps_ms[hi]))

    spread_ms = float(max(estimates) - min(estimates))
    if spread_ms > max_spread_ms:
        return None, spread_ms, f"onset_spread_exceeded:{spread_ms:.1f}ms"
    t_vis = int(round(sum(estimates) / len(estimates)))
    return t_vis, spread_ms, "ok"


def two_sided_predictability_filter(
    frames: Sequence[np.ndarray],
    timestamps_ms: Sequence[int],
    t_vis_ms: int,
    event_description: str,
    judge: VisionJudge,
    *,
    before_offset_ms: int = 2000,
    after_offset_ms: int = 500,
    max_offset_error_ms: int = 250,
) -> tuple[bool, str]:
    """Pixel-only predictability gate:

    - Frame at ``t_vis - 2.0s`` (±250ms) MUST be judged "not yet occurred" (False).
    - Frame at ``t_vis + 0.5s`` (±250ms) MUST be judged "occurred" (True).
    """
    if not frames or not timestamps_ms:
        return False, "no_frames"

    target_before = t_vis_ms - before_offset_ms
    target_after = t_vis_ms + after_offset_ms

    def _nearest_idx(target_ms: int) -> int:
        return min(range(len(timestamps_ms)), key=lambda i: abs(timestamps_ms[i] - target_ms))

    idx_before = _nearest_idx(target_before)
    idx_after = _nearest_idx(target_after)
    if abs(timestamps_ms[idx_before] - target_before) > max_offset_error_ms:
        return False, "insufficient_pre_onset_context"
    if abs(timestamps_ms[idx_after] - target_after) > max_offset_error_ms:
        return False, "insufficient_post_onset_context"

    prompt = (
        "Using ONLY the pixels in this single image (no audio, subtitles, or title), "
        f"determine if the following event has occurred: {event_description}\n"
        "Answer strictly YES or NO."
    )
    ans_before = _parse_yes_no(judge(prompt, [_frame_to_jpeg_b64(frames[idx_before], LOW_RES_TARGET)]))
    if ans_before is not False:
        return False, f"pre_onset_failed:{ans_before}"
    ans_after = _parse_yes_no(judge(prompt, [_frame_to_jpeg_b64(frames[idx_after], LOW_RES_TARGET)]))
    if ans_after is not True:
        return False, f"post_onset_failed:{ans_after}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Step 6: Sequence synthesis + EXACT 1:1 stratified wait-only negative pairing
# ---------------------------------------------------------------------------
def wait_duration_stratum(wait_s: float) -> str:
    for name, lo, hi in WAIT_DURATION_BUCKETS_S:
        if lo <= wait_s < hi:
            return name
    return WAIT_DURATION_BUCKETS_S[-1][0]


def randomize_clip_start_ms(
    t_vis_ms: int,
    *,
    min_lead_ms: int = 2_000,
    max_lead_ms: int = 30_000,
    rng: random.Random | None = None,
    seed_key: str | None = None,
) -> int:
    """Randomize pre-roll lead duration `U(min_lead_ms, max_lead_ms)` so onset `t_vis`
    is never pinned at a constant 30.0s shortcut (`P0-7`).
    """
    if t_vis_ms <= min_lead_ms:
        return 0
    if rng is None:
        rng = random.Random(f"b2r_lead:{seed_key}") if seed_key is not None else random.Random()
    hi = min(int(max_lead_ms), int(t_vis_ms))
    lo = min(int(min_lead_ms), hi)
    lead_ms = rng.randint(lo, hi)
    return max(0, int(t_vis_ms) - lead_ms)


def synthesize_positive_sequence(
    ev: CandidateEvent,
    t_vis_ms: int,
    *,
    video_start_ms: int = 0,
    tick_ms: int = 33,
    bitrate_tier_mbps: int = 4,
    gop_s: float = 2.0,
    post_onset_tail_ms: int = 0,
) -> dict[str, Any]:
    """Build proactive watch instruction + backoff ``<|wait|>`` + first-tick ``<|say|>``.

    When ``post_onset_tail_ms > 0`` (recommended ``U(500, 5000)`` per `P0-7`),
    positive clip ``t_end_ms`` extends past ``first_say_ms`` so clip duration does
    not leak onset timing; wait supervision continues after ``<|say|>``.
    """
    wait_ticks = make_wait_schedule_ms(video_start_ms, t_vis_ms)
    first_say_ms = int(t_vis_ms + tick_ms)
    t_end_ms = int(first_say_ms + max(0, int(post_onset_tail_ms)))
    wait_duration_s = max(0.0, (t_vis_ms - video_start_ms) / 1000.0)
    events: list[dict[str, Any]] = [
        {"t_ms": video_start_ms, "kind": "user", "text": ev.instruction}
    ]
    for wt in wait_ticks:
        events.append({"t_ms": wt, "kind": "wait", "text": "<|wait|>"})
    events.append(
        {"t_ms": first_say_ms, "kind": "say", "text": f"<|say|>{ev.event_description}<|/say|>"}
    )
    return {
        "id": f"{ev.event_id}_pos",
        "pair_id": ev.event_id,
        "sample_role": "positive",
        "bucket": "bucket2_onestreamer",
        "license_tier": "research_only",
        "commercial_clean": False,
        "event_type": ev.event_type,
        "source_name": ev.source_name,
        "video_path": ev.video_path,
        "tar_name": ev.tar_name,
        "member_path": ev.member_path,
        "t_start_ms": video_start_ms,
        "t_vis_ms": t_vis_ms,
        "first_say_ms": first_say_ms,
        "t_end_ms": t_end_ms,
        "post_onset_tail_ms": max(0, int(post_onset_tail_ms)),
        "wait_duration_s": round(wait_duration_s, 3),
        "wait_stratum": wait_duration_stratum(wait_duration_s),
        "bitrate_tier": f"{bitrate_tier_mbps}Mbps_gop{gop_s:.1f}s",
        "bitrate_mbps": bitrate_tier_mbps,
        "gop_s": gop_s,
        "streaming_events": events,
    }


def pair_stratified_wait_negatives(
    positives: Sequence[Mapping[str, Any]],
    *,
    safety_margin_ms: int = 500,
    min_negative_ms: int = 500,
    max_source_reuse: int = 2,
    strict_unique_sources: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Pair **exact 1:1** wait-only negative clips stratified by wait duration.

    Per `P0-7`: enforces ``max_source_reuse`` (default 2; use ``1`` with
    ``strict_unique_sources=True`` for holdout/calibration sets) across BOTH the
    primary and fallback branches so no single long clip dominates negatives.
    """
    if max_source_reuse < 1:
        raise ValueError(f"max_source_reuse must be >= 1, got {max_source_reuse}")
    rng = random.Random(seed)
    by_stratum: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for pos in positives:
        st = str(pos.get("wait_stratum") or wait_duration_stratum(float(pos.get("wait_duration_s", 0.0))))
        by_stratum[st].append(pos)

    all_sources = list(positives)
    used_source_ids: Counter[str] = Counter()
    negatives: list[dict[str, Any]] = []
    stratum_stats: dict[str, dict[str, int]] = {}
    stratum_bounds = {name: (lo, hi) for name, lo, hi in WAIT_DURATION_BUCKETS_S}

    def _source_key(cand: Mapping[str, Any]) -> str:
        # Track reuse by actual video/source clip so duplicate event rows on the same file share cap.
        return str(cand.get("neg_source_video_path") or cand.get("video_path") or cand.get("id", ""))

    # Process longest duration strata FIRST so scarce long clips satisfy long targets
    # while abundant short strata stay within their own span without exhausting long clips.
    ordered_strata = sorted(
        by_stratum.items(),
        key=lambda kv: -stratum_bounds[kv[0]][0],
    )
    for st_name, group in ordered_strata:
        lo_s, hi_s = stratum_bounds[st_name]
        pool_durations = [float(p["wait_duration_s"]) for p in group]
        rng.shuffle(pool_durations)
        matched_count = 0

        for idx, pos in enumerate(group):
            target_s = pool_durations[idx]
            target_ms = int(round(target_s * 1000.0))

            available = [c for c in all_sources if used_source_ids[_source_key(c)] < max_source_reuse]
            if not available:
                if strict_unique_sources:
                    raise RuntimeError(
                        f"Exhausted unique negative source clips (max_source_reuse={max_source_reuse}, "
                        f"total_sources={len(all_sources)}, needed={len(positives)})"
                    )
                available = list(all_sources)

            # Pick an available source clip long enough to hold target_ms strictly pre-onset.
            eligible = [
                cand for cand in available
                if (int(cand["t_vis_ms"]) - safety_margin_ms - int(cand.get("t_start_ms", 0))) >= max(min_negative_ms, target_ms)
            ]
            if eligible:
                eligible.sort(
                    key=lambda c: (
                        used_source_ids[_source_key(c)],
                        0 if c.get("wait_stratum") == st_name else 1,
                        rng.random(),
                    )
                )
                src = eligible[0]
                t_start = int(src.get("t_start_ms", 0))
                t_vis = int(src["t_vis_ms"])
                t_end = t_start + max(min_negative_ms, target_ms)
            else:
                # Fallback strictly respects `available` (used_source_ids < max_source_reuse)!
                available.sort(
                    key=lambda c: (
                        used_source_ids[_source_key(c)],
                        -(int(c["t_vis_ms"]) - safety_margin_ms - int(c.get("t_start_ms", 0))),
                        rng.random(),
                    )
                )
                src = available[0]
                t_start = int(src.get("t_start_ms", 0))
                t_vis = int(src["t_vis_ms"])
                t_end = t_vis - safety_margin_ms
                if t_end <= t_start:
                    t_end = max(t_start + 100, t_vis - 100)

            used_source_ids[_source_key(src)] += 1
            # Guarantee hard invariant: negative NEVER touches event onset.
            assert t_end < t_vis, f"Negative clip from {src['id']} reached onset ({t_end} >= {t_vis})"
            actual_wait_s = round((t_end - t_start) / 1000.0, 3)
            actual_stratum = wait_duration_stratum(actual_wait_s)
            if lo_s <= actual_wait_s < hi_s:
                matched_count += 1

            wait_ticks = make_wait_schedule_ms(t_start, t_end)
            user_text = ""
            for ev in src.get("streaming_events", ()):
                if ev.get("kind") == "user":
                    user_text = str(ev.get("text", ""))
                    break
            neg_events = [{"t_ms": t_start, "kind": "user", "text": user_text}]
            for wt in wait_ticks:
                neg_events.append({"t_ms": wt, "kind": "wait", "text": "<|wait|>"})
            negatives.append(
                {
                    "id": f"{pos.get('pair_id', pos['id'])}_neg",
                    "pair_id": pos.get("pair_id", pos["id"]),
                    "source_pos_id": src.get("id", ""),
                    "sample_role": "wait_only_negative",
                    "bucket": "bucket2_onestreamer",
                    "license_tier": "research_only",
                    "commercial_clean": False,
                    "event_type": src.get("event_type", ""),
                    "source_name": src.get("source_name", ""),
                    "video_path": src.get("video_path", ""),
                    "tar_name": src.get("tar_name", ""),
                    "member_path": src.get("member_path", ""),
                    "t_start_ms": t_start,
                    "t_vis_orig_ms": t_vis,
                    "t_end_ms": t_end,
                    "wait_duration_s": actual_wait_s,
                    "target_wait_stratum": st_name,
                    "wait_stratum": actual_stratum,
                    "bitrate_tier": src.get("bitrate_tier", ""),
                    "bitrate_mbps": src.get("bitrate_mbps", 4),
                    "gop_s": src.get("gop_s", 2.0),
                    "native_fps": src.get("native_fps", 30.0),
                    "streaming_events": neg_events,
                }
            )
        stratum_stats[st_name] = {
            "positive": len(group),
            "negative": len(group),
            "exact_stratum_match": matched_count,
        }
    return negatives, stratum_stats


def compute_b2r_integrity_metrics(
    positives: Sequence[Mapping[str, Any]],
    negatives: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute `P0-7` anti-shortcut & diversity audit metrics for a B2R split."""
    # 1. Peak t_vis share (must be <= 0.02 to prevent 30.0s shortcut!)
    t_vis_counts = Counter(int(p.get("t_vis_ms", -1)) for p in positives)
    max_t_vis_val, max_t_vis_cnt = t_vis_counts.most_common(1)[0] if t_vis_counts else (-1, 0)
    max_t_vis_share = max_t_vis_cnt / max(1, len(positives))

    # 2. Unique negative source count & max reuse (prioritize true source video/ID over trimmed clip path!)
    neg_src_counts = Counter(
        str(n.get("video_path") or n.get("source_pos_id") or n.get("reencoded_video_path") or "")
        for n in negatives
    )
    unique_neg_sources = len(neg_src_counts)
    max_neg_reuse = neg_src_counts.most_common(1)[0][1] if neg_src_counts else 0

    # 3. Exact Mann-Whitney rank AUC of `t_end_ms` separating pos (1) vs neg (0)
    pos_ends = [float(p.get("t_end_ms", 0)) for p in positives]
    neg_ends = [float(n.get("t_end_ms", 0)) for n in negatives]
    if pos_ends and neg_ends:
        # Compute tie-aware rank sum
        tagged = [(v, 1) for v in pos_ends] + [(v, 0) for v in neg_ends]
        tagged.sort(key=lambda x: x[0])
        rank_sum_pos = 0.0
        i = 0
        while i < len(tagged):
            j = i
            while j < len(tagged) and tagged[j][0] == tagged[i][0]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            for k in range(i, j):
                if tagged[k][1] == 1:
                    rank_sum_pos += avg_rank
            i = j
        n1, n0 = float(len(pos_ends)), float(len(neg_ends))
        auc = (rank_sum_pos - n1 * (n1 + 1.0) * 0.5) / (n1 * n0)
    else:
        auc = 0.5

    # 4. Source distribution (including UCF-Crime share)
    src_dist = Counter(str(p.get("source_name") or "unknown").lower() for p in positives)
    ucf_count = sum(v for k, v in src_dist.items() if "ucf" in k)

    # 5. Any `<|say|>` timestamp strictly before `t_vis_ms`
    early_say = 0
    for p in positives:
        tv = int(p.get("t_vis_ms", 0))
        for ev in p.get("streaming_events", ()):
            if ev.get("kind") == "say" and int(ev.get("t_ms", 0)) < tv:
                early_say += 1

    return {
        "n_positives": len(positives),
        "n_negatives": len(negatives),
        "max_t_vis_ms": max_t_vis_val,
        "max_t_vis_share": round(max_t_vis_share, 4),
        "unique_neg_sources": unique_neg_sources,
        "max_neg_source_reuse": max_neg_reuse,
        "t_end_auc": round(auc, 4),
        "t_end_auc_abs_dev_from_0_5": round(abs(auc - 0.5), 4),
        "early_say_before_t_vis": early_say,
        "ucf_crime_pos_count": ucf_count,
        "ucf_crime_pos_share": round(ucf_count / max(1, len(positives)), 4),
        "source_distribution": dict(src_dist),
    }


# ---------------------------------------------------------------------------
# Step 7: Video decode & multi-bitrate H.264/H.265 re-encoding helpers
# ---------------------------------------------------------------------------
def decode_video_window(
    video_path: str | Path,
    start_s: float,
    end_s: float,
    *,
    target_size: tuple[int, int] = LOW_RES_TARGET,
) -> tuple[list[np.ndarray], list[int], float]:
    """Decode native 25–30 FPS frames inside ``[start_s, end_s]`` via PyAV."""
    import av  # lazy import

    frames: list[np.ndarray] = []
    timestamps_ms: list[int] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        if start_s > 0 and stream.time_base:
            container.seek(int(start_s / float(stream.time_base)), stream=stream, any_frame=False)
        for frame in container.decode(stream):
            t_s = float(frame.time) if frame.time is not None else 0.0
            if t_s < start_s:
                continue
            if t_s > end_s:
                break
            rgb = frame.to_ndarray(format="rgb24")
            h, w = rgb.shape[:2]
            rw, rh = smart_resize_128x32(w, h, max_width=target_size[0], max_height=target_size[1])
            if (w, h) != (rw, rh):
                im = Image.fromarray(rgb).resize((rw, rh), resample=Image.Resampling.BICUBIC)
                rgb = np.asarray(im)
            frames.append(rgb)
            timestamps_ms.append(int(round(t_s * 1000.0)))
    return frames, timestamps_ms, fps


def assign_bitrate_and_gop(index: int, *, rng: random.Random | None = None) -> tuple[int, float]:
    """Assign target bitrate (1/4/8/20 Mbps) and GOP (0.5–4.0s)."""
    bitrate = TARGET_BITRATES_MBPS[index % len(TARGET_BITRATES_MBPS)]
    if rng is not None:
        gop_s = round(rng.uniform(*TARGET_GOP_RANGE_S), 2)
    else:
        gop_options = (0.5, 1.0, 2.0, 4.0)
        gop_s = gop_options[(index // len(TARGET_BITRATES_MBPS)) % len(gop_options)]
    return bitrate, gop_s


def reencode_video_bitrate(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    bitrate_mbps: int,
    gop_s: float,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 704,
    codec: str = "libx264",
    end_s: float | None = None,
) -> Path:
    """Re-encode video to exact target bitrate & GOP tier for DualKeyBeliefGate."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    gop_frames = max(1, int(round(fps * gop_s)))
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_path),
    ]
    if end_s is not None and end_s > 0:
        cmd += ["-t", f"{end_s:.3f}"]
    cmd += [
        "-vf", f"scale={width}:{height}:flags=bicubic",
        "-c:v", codec,
        "-b:v", f"{bitrate_mbps}M",
        "-maxrate", f"{bitrate_mbps}M",
        "-bufsize", f"{bitrate_mbps * 2}M",
        "-g", str(gop_frames),
        "-keyint_min", str(gop_frames),
        "-sc_threshold", "0",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def extract_member_from_tar(tar_path: str | Path, member_path: str, dst_path: str | Path) -> Path:
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(tar_path), "r:*") as tf:
        member = tf.getmember(member_path)
        src = tf.extractfile(member)
        if src is None:
            raise FileNotFoundError(f"Could not extract {member_path} from {tar_path}")
        dst.write_bytes(src.read())
    return dst


def run_relabel_pipeline(
    candidates_jsonl: str | Path,
    videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
    output_dir: str | Path = DEFAULT_ONESTREAMER_OUT_DIR,
    judge: VisionJudge | None = None,
    *,
    target_events: int = 5_000,
    reencode: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Steps 3–7: decode native FPS, relabel onset via Muze, pair 1:1 negs, optionally reencode."""
    out_dir = assert_isolated_path(output_dir, "research_only")
    out_dir.mkdir(parents=True, exist_ok=True)
    if judge is None:
        raise ValueError(
            "VisionJudge (MuzeTeacherClient adapter) is required for Steps 3–4 onset relabeling."
        )

    rng = random.Random(seed)
    vdir = Path(videos_dir)
    extracted_dir = out_dir / "extracted_raw"
    reenc_dir = out_dir / "reencoded"
    positives: list[dict[str, Any]] = []
    drop_counts: Counter[str] = Counter()

    with Path(candidates_jsonl).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if len(positives) >= target_events:
                break
            line = line.strip()
            if not line:
                continue
            ev = CandidateEvent(**json.loads(line))
            local_mp4 = vdir / ev.member_path if ev.member_path else None
            if (local_mp4 is None or not local_mp4.exists()) and ev.tar_name:
                tar_p = vdir / ev.tar_name
                if tar_p.exists() and ev.member_path:
                    local_mp4 = extract_member_from_tar(
                        tar_p, ev.member_path, extracted_dir / Path(ev.member_path).name
                    )
            if local_mp4 is None or not local_mp4.exists():
                drop_counts["video_missing_on_disk"] += 1
                continue

            # Decode wider context [coarse-5.5s, coarse+4.0s] so two-sided
            # predictability checks at t_vis-2.0s / t_vis+0.5s never hit window edges,
            # while binary search stays strictly inside [coarse-3.0s, coarse+3.0s].
            search_start_ms = int(round(max(0.0, ev.coarse_start_s - 3.0) * 1000.0))
            search_end_ms = int(round((ev.coarse_start_s + 3.0) * 1000.0))
            win_start = max(0.0, ev.coarse_start_s - 5.5)
            win_end = ev.coarse_start_s + 4.0
            try:
                frames, ts_ms, fps = decode_video_window(local_mp4, win_start, win_end, target_size=LOW_RES_TARGET)
            except Exception as exc:
                LOGGER.warning("Decode failed for %s: %s", ev.event_id, exc)
                drop_counts["decode_failed"] += 1
                continue
            if fps < 15.0:
                drop_counts["low_fps_below_15"] += 1
                continue

            search_pairs = [
                (fr, t) for fr, t in zip(frames, ts_ms) if search_start_ms <= t <= search_end_ms
            ]
            if len(search_pairs) < 2:
                drop_counts["too_few_search_frames"] += 1
                continue
            search_frames = [p[0] for p in search_pairs]
            search_ts_ms = [p[1] for p in search_pairs]

            t_vis_ms, spread_ms, status = binary_search_onset_ms(
                search_frames, search_ts_ms, ev.event_description, judge, max_spread_ms=MAX_ONSET_SPREAD_MS
            )
            if t_vis_ms is None:
                drop_counts[status] += 1
                continue

            ok, f_reason = two_sided_predictability_filter(
                frames, ts_ms, t_vis_ms, ev.event_description, judge
            )
            if not ok:
                drop_counts[f"predictability:{f_reason}"] += 1
                continue

            br_mbps, gop_s = assign_bitrate_and_gop(len(positives), rng=rng)
            pos_rec = synthesize_positive_sequence(
                ev,
                t_vis_ms,
                video_start_ms=0,
                tick_ms=max(1, int(round(1000.0 / fps))),
                bitrate_tier_mbps=br_mbps,
                gop_s=gop_s,
            )
            pos_rec["onset_spread_ms"] = round(spread_ms, 2)
            pos_rec["native_fps"] = round(fps, 2)
            pos_rec["local_video_path"] = str(local_mp4)
            if reencode:
                out_mp4 = reenc_dir / f"{ev.event_id}_pos_br{br_mbps}M_gop{gop_s:.1f}s.mp4"
                reencode_video_bitrate(
                    local_mp4, out_mp4, bitrate_mbps=br_mbps, gop_s=gop_s, fps=fps
                )
                pos_rec["reencoded_video_path"] = str(out_mp4)
            positives.append(pos_rec)

    negatives, strata = pair_stratified_wait_negatives(positives, seed=seed)
    if reencode:
        pos_video_by_id = {p["id"]: p.get("local_video_path", "") for p in positives}
        for neg in negatives:
            src_mp4 = pos_video_by_id.get(neg.get("source_pos_id", ""), "")
            if src_mp4 and Path(src_mp4).exists():
                br_mbps = int(neg["bitrate_mbps"])
                gop_s = float(neg["gop_s"])
                out_mp4 = reenc_dir / f"{neg['id']}_br{br_mbps}M_gop{gop_s:.1f}s.mp4"
                reencode_video_bitrate(
                    src_mp4,
                    out_mp4,
                    bitrate_mbps=br_mbps,
                    gop_s=gop_s,
                    fps=float(neg.get("native_fps", 30.0)),
                    end_s=max(0.1, float(neg["t_end_ms"]) / 1000.0),
                )
                neg["reencoded_video_path"] = str(out_mp4)
    out_jsonl = out_dir / "bucket2_onestreamer_batch0.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in positives:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for rec in negatives:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "positive_events": len(positives),
        "negative_events": len(negatives),
        "pos_neg_ratio": (len(negatives) / len(positives)) if positives else 0.0,
        "wait_strata": strata,
        "drop_counts": dict(drop_counts),
        "output_jsonl": str(out_jsonl),
        "license_tier": "research_only",
        "commercial_clean": False,
    }
    (out_dir / "onestreamer_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def run_relabel_pipeline_parallel(
    candidates_jsonl: str | Path,
    videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
    output_dir: str | Path = DEFAULT_ONESTREAMER_OUT_DIR,
    judge: VisionJudge | None = None,
    *,
    target_events: int = 5_000,
    max_per_event_type: int | None = None,
    reencode: bool = True,
    reencode_width: int = 640,
    reencode_height: int = 352,
    workers: int = 16,
    scratch_dir: str | Path | None = None,
    seed: int = 42,
    max_candidates: int | None = None,
) -> dict[str, Any]:
    """High-throughput tar-grouped parallel Steps 3–7 pipeline (NVMe-safe, resumable).

    - Opens each ``.tar`` ONCE, extracts only needed member MP4s to ``scratch_dir``
      (NVMe), runs native-FPS PyAV decode + frame-diff coarse screening + ``±3s``
      binary search + two-sided pixel-only predictability filter via ``judge``
      concurrently across ``workers`` threads, and deletes each temp MP4 immediately.
    - Balances surviving positives across all 5 proactive event types via
      ``max_per_event_type`` (default: ``ceil(target_events / 4)`` when 4–5 types
      exist, with backfill if a rarer type exhausts).
    - Re-encodes BOTH positives (trimmed to ``t_vis + 1.0s``) and 1:1 stratified
      wait-only negatives (trimmed strictly to ``t_end_ms``) across
      ``1 / 4 / 8 / 20 Mbps``, GOP ``0.5–4.0s`` at ``reencode_width x reencode_height``.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    import time

    out_dir = assert_isolated_path(output_dir, "research_only")
    out_dir.mkdir(parents=True, exist_ok=True)
    if judge is None:
        raise ValueError("VisionJudge (MuzeTeacherClient adapter) is required for onset relabeling.")

    vdir = Path(videos_dir)
    reenc_dir = out_dir / "reencoded"
    if reencode:
        reenc_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(scratch_dir) if scratch_dir else (out_dir / "_tmp_extract")
    work_root.mkdir(parents=True, exist_ok=True)

    # Load candidates and resume state if present.
    all_cands: list[CandidateEvent] = []
    with Path(candidates_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_cands.append(CandidateEvent(**json.loads(line)))
    if max_candidates is not None:
        all_cands = all_cands[:max_candidates]

    pos_partial_path = out_dir / "positives_partial.jsonl"
    done_ids_path = out_dir / "processed_event_ids.txt"
    positives: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if pos_partial_path.exists():
        for line in pos_partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                positives.append(json.loads(line))
    if done_ids_path.exists():
        done_ids = {l.strip() for l in done_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    # Group pending candidates by tar_name; shuffle inside each tar so we sample diverse clips.
    rng = random.Random(seed)
    by_tar: dict[str, list[CandidateEvent]] = defaultdict(list)
    for ev in all_cands:
        if ev.event_id not in done_ids:
            by_tar[ev.tar_name].append(ev)
    for evs in by_tar.values():
        rng.shuffle(evs)

    # Process rarer/higher-value tars first (TimeLens-100K, UCF-Crime, PerceptionTest, COIN).
    def _tar_priority(tname: str) -> tuple[int, str]:
        tl = tname.lower()
        if "timelens-100k" in tl:
            return (0, tname)
        if "ucf-crime" in tl:
            return (1, tname)
        if "perceptiontest" in tl:
            return (2, tname)
        return (3, tname)

    tar_order = [t for t in sorted(by_tar.keys(), key=_tar_priority) if (vdir / t).exists()]
    missing_tars = [t for t in sorted(by_tar.keys()) if not (vdir / t).exists()]
    if missing_tars:
        LOGGER.warning("Skipping %d missing tars: %s", len(missing_tars), missing_tars[:5])

    # Event-type balancing cap (generous enough to hit target_events even with ~40-50% survival).
    n_present_types = max(1, len({e.event_type for e in all_cands}))
    type_counts: Counter[str] = Counter(p["event_type"] for p in positives)
    drop_counts: Counter[str] = Counter()
    lock = threading.Lock()
    t0_wall = time.time()

    pos_fp = pos_partial_path.open("a", encoding="utf-8")
    done_fp = done_ids_path.open("a", encoding="utf-8")

    def _process_one(ev: CandidateEvent, local_mp4: Path, br_seed_idx: int) -> tuple[str, dict[str, Any] | None, str]:
        try:
            # For point events (TimeLens/PerceptionTest/temporal_grounding start),
            # search ±3s around coarse_start_s. For UCF-Crime standby..response windows,
            # search across [standby_start - 2s, response_at + 2s] capped at 24s.
            if ev.event_type == "anomaly_detection" and ev.coarse_end_s > ev.coarse_start_s + 2.0:
                search_s = max(0.0, ev.coarse_start_s - 2.0)
                search_e = min(ev.coarse_start_s + 22.0, ev.coarse_end_s + 2.0)
            else:
                search_s = max(0.0, ev.coarse_start_s - 3.0)
                search_e = ev.coarse_start_s + 3.0
            win_s = max(0.0, search_s - 2.5)
            win_e = search_e + 1.5
            frames, ts_ms, fps = decode_video_window(local_mp4, win_s, win_e, target_size=LOW_RES_TARGET)
            if fps < 15.0:
                return ev.event_id, None, "low_fps_below_15"
            if len(frames) < 4:
                return ev.event_id, None, "too_few_frames"

            s_ms, e_ms = int(round(search_s * 1000.0)), int(round(search_e * 1000.0))
            spairs = [(fr, t) for fr, t in zip(frames, ts_ms) if s_ms <= t <= e_ms]
            if len(spairs) < 2:
                return ev.event_id, None, "too_few_search_frames"
            s_frames = [p[0] for p in spairs]
            s_ts = [p[1] for p in spairs]

            # Keep native-FPS frames intact for binary search (log2(180)=8 calls vs
            # log2(45)=6 calls, giving 4x sharper <80ms onset precision!).
            t_vis_ms, spread_ms, status = binary_search_onset_ms(
                s_frames, s_ts, ev.event_description, judge, max_spread_ms=MAX_ONSET_SPREAD_MS, verify_passes=2
            )
            if t_vis_ms is None:
                return ev.event_id, None, status

            ok, f_reason = two_sided_predictability_filter(
                frames, ts_ms, t_vis_ms, ev.event_description, judge
            )
            if not ok:
                return ev.event_id, None, f"predictability:{f_reason}"

            br_mbps, gop_s = assign_bitrate_and_gop(br_seed_idx)
            # Clip start at max(0, t_vis - 30s) so training clips stay bounded & informative.
            clip_start_ms = max(0, t_vis_ms - 30_000)
            pos_rec = synthesize_positive_sequence(
                ev,
                t_vis_ms - clip_start_ms,
                video_start_ms=0,
                tick_ms=max(1, int(round(1000.0 / fps))),
                bitrate_tier_mbps=br_mbps,
                gop_s=gop_s,
            )
            pos_rec["orig_t_vis_ms"] = t_vis_ms
            pos_rec["clip_start_ms"] = clip_start_ms
            pos_rec["onset_spread_ms"] = round(spread_ms, 2)
            pos_rec["native_fps"] = round(fps, 2)
            pos_rec["video_width"] = reencode_width
            pos_rec["video_height"] = reencode_height

            if reencode:
                import shutil

                out_mp4 = reenc_dir / f"{ev.event_id}_pos_br{br_mbps}M_gop{gop_s:.1f}s.mp4"
                tmp_pos = local_mp4.parent / f"{ev.event_id}_pos_tmp.mp4"
                clip_dur_s = max(1.0, (t_vis_ms - clip_start_ms + 1000) / 1000.0)
                cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{clip_start_ms / 1000.0:.3f}",
                    "-i", str(local_mp4),
                    "-t", f"{clip_dur_s:.3f}",
                    "-vf", f"scale={reencode_width}:{reencode_height}:flags=bicubic",
                    "-c:v", "libx264", "-preset", "veryfast",
                    "-b:v", f"{br_mbps}M", "-maxrate", f"{br_mbps}M", "-bufsize", f"{br_mbps * 2}M",
                    "-g", str(max(1, int(round(fps * gop_s)))),
                    "-keyint_min", str(max(1, int(round(fps * gop_s)))),
                    "-sc_threshold", "0", "-an", str(tmp_pos),
                ]
                subprocess.run(cmd, check=True)
                shutil.copyfile(tmp_pos, out_mp4)
                tmp_pos.unlink(missing_ok=True)
                pos_rec["reencoded_video_path"] = str(out_mp4)
                pos_rec["source_tar_path"] = str(vdir / ev.tar_name)
                # Also create a paired truncated negative clip straight from local_mp4
                # while we have it unpacked on NVMe (eliminates re-opening the 5GB tar later!).
                neg_margin_ms = 500
                neg_end_rel_ms = pos_rec["t_vis_ms"] - neg_margin_ms
                if neg_end_rel_ms >= 500:
                    neg_mp4 = reenc_dir / f"{ev.event_id}_negsrc_br{br_mbps}M_gop{gop_s:.1f}s.mp4"
                    tmp_neg = local_mp4.parent / f"{ev.event_id}_neg_tmp.mp4"
                    cmd_neg = [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{clip_start_ms / 1000.0:.3f}",
                        "-i", str(local_mp4),
                        "-t", f"{neg_end_rel_ms / 1000.0:.3f}",
                        "-vf", f"scale={reencode_width}:{reencode_height}:flags=bicubic",
                        "-c:v", "libx264", "-preset", "veryfast",
                        "-b:v", f"{br_mbps}M", "-maxrate", f"{br_mbps}M", "-bufsize", f"{br_mbps * 2}M",
                        "-g", str(max(1, int(round(fps * gop_s)))),
                        "-keyint_min", str(max(1, int(round(fps * gop_s)))),
                        "-sc_threshold", "0", "-an", str(tmp_neg),
                    ]
                    subprocess.run(cmd_neg, check=True)
                    shutil.copyfile(tmp_neg, neg_mp4)
                    tmp_neg.unlink(missing_ok=True)
                    pos_rec["neg_source_video_path"] = str(neg_mp4)
            return ev.event_id, pos_rec, "ok"
        except Exception as exc:
            return ev.event_id, None, f"error:{type(exc).__name__}"

    try:
        for t_idx, tar_name in enumerate(tar_order):
            if len(positives) >= target_events:
                break
            tar_evs = by_tar[tar_name]
            if max_per_event_type is not None:
                tar_evs = [e for e in tar_evs if type_counts[e.event_type] < max_per_event_type]
            if not tar_evs:
                continue

            tar_path = vdir / tar_name
            member_map: dict[str, list[CandidateEvent]] = defaultdict(list)
            for ev in tar_evs:
                member_map[ev.member_path].append(ev)

            LOGGER.info(
                "[tar %d/%d] Opening %s (%d pending evs, %d members, pos=%d/%d, elapsed=%.1fs)",
                t_idx + 1, len(tar_order), tar_name, len(tar_evs), len(member_map),
                len(positives), target_events, time.time() - t0_wall,
            )
            tar_work = work_root / f"tar_{t_idx:03d}"
            tar_work.mkdir(parents=True, exist_ok=True)
            extracted_files: dict[str, Path] = {}
            try:
                with tarfile.open(str(tar_path), "r|") as tf:
                    wanted_set = set(member_map.keys())
                    for member in tf:
                        if not member.isfile():
                            continue
                        if member.name not in wanted_set:
                            continue
                        src = tf.extractfile(member)
                        if src is None:
                            continue
                        dst = tar_work / f"{len(extracted_files):05d}_{Path(member.name).name}"
                        with dst.open("wb") as fo:
                            while True:
                                buf = src.read(4 * 1024 * 1024)
                                if not buf:
                                    break
                                fo.write(buf)
                        extracted_files[member.name] = dst
                        if len(extracted_files) >= len(wanted_set):
                            break
            except Exception as exc:
                LOGGER.warning("Tar read failed for %s: %s", tar_name, exc)

            # Submit all candidates whose member MP4 was extracted.
            jobs = []
            for m_path, m_evs in member_map.items():
                local_mp4 = extracted_files.get(m_path)
                if local_mp4 is None or not local_mp4.exists():
                    for ev in m_evs:
                        drop_counts["member_not_found_in_tar"] += 1
                        done_fp.write(ev.event_id + "\n")
                    continue
                for ev in m_evs:
                    jobs.append((ev, local_mp4))
            done_fp.flush()

            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(_process_one, ev, mp4, idx + len(positives)): ev
                    for idx, (ev, mp4) in enumerate(jobs)
                }
                for fut in as_completed(fut_map):
                    ev_id, pos_rec, status = fut.result()
                    with lock:
                        done_ids.add(ev_id)
                        done_fp.write(ev_id + "\n")
                        if pos_rec is not None:
                            if len(positives) < target_events:
                                positives.append(pos_rec)
                                type_counts[pos_rec["event_type"]] += 1
                                pos_fp.write(json.dumps(pos_rec, ensure_ascii=False) + "\n")
                        else:
                            drop_counts[status] += 1
                        if (len(positives) + sum(drop_counts.values())) % 50 == 0:
                            pos_fp.flush()
                            done_fp.flush()
            pos_fp.flush()
            done_fp.flush()

            # Clean extracted MP4s for this tar immediately to keep NVMe lean.
            import shutil
            shutil.rmtree(tar_work, ignore_errors=True)
            LOGGER.info(
                "[tar %d/%d] Finished %s -> pos=%d/%d, types=%s, elapsed=%.1fs",
                t_idx + 1, len(tar_order), tar_name, len(positives), target_events,
                dict(type_counts), time.time() - t0_wall,
            )
    finally:
        pos_fp.close()
        done_fp.close()

    negatives, strata = pair_stratified_wait_negatives(positives, seed=seed)
    # Wire reencoded negative paths directly from paired neg_source_video_path (trimmed further if needed).
    pos_by_id = {p["id"]: p for p in positives}
    if reencode:
        for neg in negatives:
            src_pos = pos_by_id.get(neg.get("source_pos_id", ""))
            if src_pos and src_pos.get("neg_source_video_path") and Path(src_pos["neg_source_video_path"]).exists():
                neg["reencoded_video_path"] = src_pos["neg_source_video_path"]

    out_jsonl = out_dir / "bucket2_onestreamer_batch0.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in positives:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for rec in negatives:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_pos_h = sum((p.get("t_end_ms", 0) - p.get("t_start_ms", 0)) for p in positives) / 3_600_000.0
    total_neg_h = sum((n.get("t_end_ms", 0) - n.get("t_start_ms", 0)) for n in negatives) / 3_600_000.0
    stats = {
        "positive_events": len(positives),
        "negative_events": len(negatives),
        "pos_neg_ratio": (len(negatives) / len(positives)) if positives else 0.0,
        "positive_hours": round(total_pos_h, 3),
        "negative_hours": round(total_neg_h, 3),
        "total_hours": round(total_pos_h + total_neg_h, 3),
        "event_type_counts": dict(type_counts),
        "source_counts": dict(Counter(p["source_name"] for p in positives)),
        "wait_strata": strata,
        "drop_counts": dict(drop_counts),
        "missing_tars": missing_tars,
        "elapsed_s": round(time.time() - t0_wall, 1),
        "output_jsonl": str(out_jsonl),
        "license_tier": "research_only",
        "commercial_clean": False,
    }
    (out_dir / "onestreamer_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def _main() -> None:
    parser = argparse.ArgumentParser(description="OneStreamer-1M 7-step cleaning funnel.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_map = sub.add_parser("map-tars", help="Filter JSONLs, dedup, emit minimal TAR list.")
    p_map.add_argument("--jsonl-dir", default=str(DEFAULT_ONESTREAMER_JSONL_DIR))
    p_map.add_argument("--manifests-dir", default=str(DEFAULT_MANIFESTS_DIR))
    p_map.add_argument("--out-dir", default=str(DEFAULT_ONESTREAMER_OUT_DIR))
    p_map.add_argument("--dedup-root", default=str(DEFAULT_DEDUP_ROOT))
    p_map.add_argument("--target-candidates", type=int, default=12_000)
    p_map.add_argument("--max-download-gb", type=float, default=125.0)
    p_map.add_argument("--no-conservative-streamingbench", action="store_true")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.cmd == "map-tars":
        res = map_candidates_to_tars(
            args.jsonl_dir,
            args.manifests_dir,
            args.out_dir,
            dedup_root=args.dedup_root,
            target_candidates=args.target_candidates,
            max_download_gb=args.max_download_gb,
            conservative_streamingbench=not args.no_conservative_streamingbench,
        )
        LOGGER.info("TAR mapping complete: %s", json.dumps(res["tar_selection"], ensure_ascii=False))


if __name__ == "__main__":
    _main()
