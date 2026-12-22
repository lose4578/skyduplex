"""Deduplication, eval-leakage prevention, and physical bucket isolation helpers.

Implements:
1. OVO-Bench exact clip-ID deduplication from ``data/ovo_bench_new.json``.
2. StreamingBench CSV parsing + conservative exclusion of overlapping YouTube
   subsets (since StreamingBench CSVs only expose anonymized ``sample_X_Y`` IDs).
3. OSWorld 368-task instruction-level near-duplicate detection (exact match,
   token Jaccard, word/char TF-IDF cosine, plus optional dense embedding hook)
   for AgentNet Ubuntu cleaning.
4. Physical ``clean/`` vs ``research_only/`` output path enforcement.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Protocol / layout constants (fall back safely if core-arch isn't installed)
# ---------------------------------------------------------------------------
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057

DEFAULT_DATASET_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data"))
DEFAULT_DEDUP_ROOT = DEFAULT_DATASET_ROOT / "dedup"

# Exact blueprint exponential backoff schedule (ms) for <|wait|> heartbeats.
BACKOFF_SCHEDULE_MS: tuple[int, ...] = (250, 500, 1000, 2000, 4000, 8000, 16000, 30000)

# Sources overlapping OVO-Bench / StreamingBench YouTube pools.
# Note: StreamingBench CSVs contain anonymized sample IDs (sample_X_Y), so
# when no upstream video-ID mapping is supplied we conservatively exclude
# overlapping YouTube-sourced subsets if conservative_streamingbench=True.
OVOBENCH_OVERLAPPING_SOURCES: frozenset[str] = frozenset(
    {
        "coin",
        "ego4d",
        "charades",
        "hirest",
        "perceptiontest",
        "thumos",
        "youcook2",
        "tvsum",
        "qvhighlights",
        "star",
    }
)

CONSERVATIVE_STREAMINGBENCH_EXCLUDED_SUBSETS: frozenset[str] = frozenset(
    {
        "youtube-collected",
        "youtube_collected",
        "youtube",
        "yt",
        "streamforest_youtube",
        "internvid_youtube",
        "qvhighlights",
        "qvhighlight",
        "streamingbench",
    }
)

_VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".webm", ".mov", ".flv", ".m4v", ".ts")
_FPS_SUFFIX_RE = re.compile(r"(_fps\d+|_\d+fps|-fps\d+)$", re.IGNORECASE)
_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")

# Canonical banned eval benchmarks (blueprint §5.1).
BANNED_EVAL_DATASETS: frozenset[str] = frozenset(
    {
        "osworld",
        "videogui",
        "videogui-action",
        "waveui",
        "waveui-25k",
        "groundui",
        "groundui-18k",
        "ovo-bench",
        "ovobench",
        "streamingbench",
        "multimodal-mind2web-test",
        "weblinx-test",
    }
)


# ---------------------------------------------------------------------------
# Physical isolation & geometry helpers
# ---------------------------------------------------------------------------
def assert_isolated_path(output_path: str | Path, expected_tier: str) -> Path:
    """Enforce physical separation between ``clean/`` and ``research_only/`` trees.

    Args:
        output_path: Target directory or file path.
        expected_tier: Must be ``"clean"`` or ``"research_only"``.

    Raises:
        ValueError: If ``expected_tier`` is invalid or path violates isolation.
    """
    if expected_tier not in {"clean", "research_only"}:
        raise ValueError(f"expected_tier must be 'clean' or 'research_only', got {expected_tier!r}")
    p = Path(output_path)
    parts = [part.lower() for part in p.parts]
    other_tier = "research_only" if expected_tier == "clean" else "clean"
    if other_tier in parts:
        raise ValueError(
            f"Physical bucket isolation violation: path {p} belongs to '{other_tier}/', "
            f"expected '{expected_tier}/'."
        )
    if expected_tier not in parts:
        raise ValueError(
            f"Physical bucket isolation violation: path {p} must sit under '{expected_tier}/'."
        )
    return p


def smart_resize_128x32(
    width: int,
    height: int,
    *,
    max_width: int = 1280,
    max_height: int = 896,
    min_width: int = 128,
    min_height: int = 32,
) -> tuple[int, int]:
    """No-letterbox, no-crop pure resize aligned to W % 128 == 0 and H % 32 == 0.

    Delegates to ``skydive.perception.resize.smart_resize_128x32`` when available
    to stay byte-exact with ``core-arch``.
    """
    if (max_width, max_height, min_width, min_height) == (1280, 896, 128, 32):
        try:
            from skydive.perception.resize import smart_resize_128x32 as _core_resize  # type: ignore

            res = _core_resize(width, height)
            if isinstance(res, tuple) and len(res) == 2:
                rw, rh = int(res[0]), int(res[1])
                if rw % 128 == 0 and rh % 32 == 0:
                    return rw, rh
        except Exception:
            pass
    else:
        try:
            import inspect
            from skydive.perception.resize import smart_resize_128x32 as _core_resize  # type: ignore

            sig = inspect.signature(_core_resize)
            kwargs: dict[str, int] = {}
            for k, v in (
                ("max_width", max_width),
                ("max_height", max_height),
                ("min_width", min_width),
                ("min_height", min_height),
            ):
                if k in sig.parameters:
                    kwargs[k] = v
            if len(kwargs) == 4:
                res = _core_resize(width, height, **kwargs)
                if isinstance(res, tuple) and len(res) == 2:
                    rw, rh = int(res[0]), int(res[1])
                    if rw % 128 == 0 and rh % 32 == 0:
                        return rw, rh
        except Exception:
            pass

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: width={width}, height={height}")

    # Pure aspect-preserving scale within [min, max] bounds, no padding/crop.
    scale = min(1.0, max_width / float(width), max_height / float(height))
    scaled_w = max(float(min_width), width * scale)
    scaled_h = max(float(min_height), height * scale)

    new_w = max(min_width, min(max_width, int(round(scaled_w / 128.0)) * 128))
    new_h = max(min_height, min(max_height, int(round(scaled_h / 32.0)) * 32))
    # Guarantee alignment invariants explicitly.
    new_w = max(128, (new_w // 128) * 128)
    new_h = max(32, (new_h // 32) * 32)
    return new_w, new_h


def make_wait_schedule_ms(
    start_ms: int,
    end_ms: int,
    *,
    schedule_ms: Sequence[int] = BACKOFF_SCHEDULE_MS,
) -> list[int]:
    """Generate exponential backoff ``<|wait|>`` heartbeat timestamps in ``[start_ms, end_ms)``."""
    if end_ms <= start_ms:
        return []
    ticks: list[int] = []
    cur = int(start_ms)
    step_idx = 0
    last_step = int(schedule_ms[-1])
    while True:
        delay = int(schedule_ms[step_idx]) if step_idx < len(schedule_ms) else last_step
        nxt = cur + delay
        if nxt >= end_ms:
            break
        ticks.append(nxt)
        cur = nxt
        step_idx += 1
    return ticks


# ---------------------------------------------------------------------------
# Video ID normalization & OVO-Bench / StreamingBench dedup
# ---------------------------------------------------------------------------
def normalize_video_id(raw: str) -> str:
    """Normalize a video path or ID to a canonical lowercase stem."""
    s = str(raw).strip().replace("\\", "/")
    s = s.split("?")[0].split("#")[0].rstrip("/")
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    low = s.lower()
    for ext in _VIDEO_EXTS:
        if low.endswith(ext):
            s = s[: -len(ext)]
            low = s.lower()
            break
    s = _FPS_SUFFIX_RE.sub("", s)
    return s.strip().lower()


def normalize_video_relkey(raw: str) -> str:
    """Normalize a path into ``<parent>/<stem>`` lowercase key when available."""
    s = str(raw).strip().replace("\\", "/").lstrip("./")
    s = s.split("?")[0].split("#")[0]
    parts = [p for p in s.split("/") if p]
    stem = normalize_video_id(parts[-1]) if parts else ""
    if len(parts) >= 2:
        parent = parts[-2].strip().lower()
        return f"{parent}/{stem}"
    return stem


def extract_uuids(text: str) -> set[str]:
    """Extract lowercase UUID substrings from a path or identifier."""
    return {m.group(0).lower() for m in _UUID_RE.finditer(text)}


@dataclass
class VideoDedupIndex:
    """Combined OVO-Bench + StreamingBench video deduplication index."""

    ovo_exact_ids: set[str] = field(default_factory=set)
    ovo_relkeys: set[str] = field(default_factory=set)
    ovo_uuids: set[str] = field(default_factory=set)
    ovo_sources: set[str] = field(default_factory=set)
    streamingbench_explicit_ids: set[str] = field(default_factory=set)
    streamingbench_sample_ids: set[str] = field(default_factory=set)
    streamingbench_excluded_subsets: set[str] = field(
        default_factory=lambda: set(CONSERVATIVE_STREAMINGBENCH_EXCLUDED_SUBSETS)
    )
    streamingbench_has_upstream_video_ids: bool = False
    stats: dict[str, int] = field(default_factory=dict)

    def check_overlap(
        self,
        candidate_video: str,
        *,
        source: str = "",
        subset: str = "",
        conservative_streamingbench: bool = True,
    ) -> tuple[bool, str]:
        """Return ``(is_overlap, reason)`` for a candidate video path/ID."""
        raw = str(candidate_video or "").strip()
        src_low = source.strip().lower()
        sub_low = subset.strip().lower()

        if raw:
            stem = normalize_video_id(raw)
            relkey = normalize_video_relkey(raw)
            uuids = extract_uuids(raw)

            if stem and stem in self.ovo_exact_ids:
                return True, f"ovo_bench_exact_id:{stem}"
            if relkey and relkey in self.ovo_relkeys:
                return True, f"ovo_bench_relkey:{relkey}"
            hit_uuid = uuids & self.ovo_uuids
            if hit_uuid:
                return True, f"ovo_bench_uuid:{sorted(hit_uuid)[0]}"

            # Check if candidate string contains an exact clip ID prefix (e.g. "<id>_001_005")
            if stem:
                for delim in ("__", "@"):
                    if delim in stem:
                        prefix = stem.split(delim, 1)[0]
                        if prefix in self.ovo_exact_ids:
                            return True, f"ovo_bench_prefix_id:{prefix}"

            if stem and stem in self.streamingbench_explicit_ids:
                return True, f"streamingbench_exact_id:{stem}"
            hit_sb_uuid = uuids & self.streamingbench_explicit_ids
            if hit_sb_uuid:
                return True, f"streamingbench_uuid:{sorted(hit_sb_uuid)[0]}"

        # Conservative exclusion for StreamingBench overlapping YouTube subsets
        # when upstream raw YouTube IDs are absent from the CSVs.
        if conservative_streamingbench and not self.streamingbench_has_upstream_video_ids:
            for tag in (src_low, sub_low, raw.lower()):
                if not tag:
                    continue
                for excl in self.streamingbench_excluded_subsets:
                    if tag == excl or (len(excl) >= 6 and excl in tag):
                        return True, f"streamingbench_conservative_subset:{excl}"

        # Conservative exclusion for OVO-Bench overlapping sources (when caller opts in
        # and exact clip IDs might be missing/renamed).
        if src_low and src_low in OVOBENCH_OVERLAPPING_SOURCES and not self.ovo_exact_ids:
            return True, f"ovobench_conservative_source:{src_low}"

        return False, ""

    def to_summary(self) -> dict[str, Any]:
        return {
            "ovo_exact_ids": len(self.ovo_exact_ids),
            "ovo_relkeys": len(self.ovo_relkeys),
            "ovo_uuids": len(self.ovo_uuids),
            "ovo_sources": sorted(self.ovo_sources),
            "streamingbench_explicit_ids": len(self.streamingbench_explicit_ids),
            "streamingbench_sample_ids": len(self.streamingbench_sample_ids),
            "streamingbench_has_upstream_video_ids": self.streamingbench_has_upstream_video_ids,
            "streamingbench_excluded_subsets": sorted(self.streamingbench_excluded_subsets),
            "raw_counts": dict(self.stats),
        }


def _iter_ovo_entries(data: Any) -> Iterable[dict[str, Any]]:
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
    elif isinstance(data, dict):
        # Some snapshots wrap records under keys like "data", "samples", or task names.
        for key, val in data.items():
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        yield item
            elif isinstance(val, dict) and "video" in val:
                yield val


def load_ovo_bench_index(
    ovo_json_path: str | Path,
    index: VideoDedupIndex | None = None,
) -> VideoDedupIndex:
    """Load OVO-Bench ``data/ovo_bench_new.json`` clip IDs into a ``VideoDedupIndex``."""
    idx = index or VideoDedupIndex()
    path = Path(ovo_json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    count = 0
    for item in _iter_ovo_entries(data):
        count += 1
        vid = (
            item.get("video")
            or item.get("video_path")
            or item.get("video_id")
            or item.get("clip_id")
        )
        if not vid:
            continue
        vid_str = str(vid)
        stem = normalize_video_id(vid_str)
        relkey = normalize_video_relkey(vid_str)
        if stem:
            idx.ovo_exact_ids.add(stem)
        if relkey:
            idx.ovo_relkeys.add(relkey)
        idx.ovo_uuids.update(extract_uuids(vid_str))
        # Record top-level dataset source prefix (e.g., Ego4D/clips/... -> ego4d).
        norm_p = vid_str.replace("\\", "/").lstrip("./")
        if "/" in norm_p:
            idx.ovo_sources.add(norm_p.split("/", 1)[0].lower())
        if item.get("source"):
            idx.ovo_sources.add(str(item["source"]).strip().lower())
    idx.stats["ovo_rows_loaded"] = idx.stats.get("ovo_rows_loaded", 0) + count
    return idx


def load_streamingbench_csvs(
    csv_dir_or_files: str | Path | Sequence[str | Path],
    index: VideoDedupIndex | None = None,
    *,
    upstream_id_map_path: str | Path | None = None,
) -> VideoDedupIndex:
    """Load StreamingBench CSV metadata (and optional upstream YouTube ID map)."""
    idx = index or VideoDedupIndex()
    paths: list[Path] = []
    if isinstance(csv_dir_or_files, (str, Path)):
        p = Path(csv_dir_or_files)
        if p.is_dir():
            paths = sorted(p.rglob("*.csv"))
        elif p.exists():
            paths = [p]
    else:
        for item in csv_dir_or_files:
            ip = Path(item)
            if ip.exists():
                paths.append(ip)

    rows = 0
    explicit_found = 0
    for csv_path in paths:
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows += 1
                # Anonymized sample IDs (sample_X_Y)
                for col in ("id", "sample_id", "question_id", "video_name"):
                    val = (row.get(col) or "").strip()
                    if val and val.lower().startswith("sample_"):
                        idx.streamingbench_sample_ids.add(val.lower())
                # Capture any genuine video ID columns if present.
                for col in ("video_id", "youtube_id", "yt_id", "video_path", "video", "url"):
                    val = (row.get(col) or "").strip()
                    if not val:
                        continue
                    if val.lower().startswith("sample_"):
                        idx.streamingbench_sample_ids.add(val.lower())
                        continue
                    stem = normalize_video_id(val)
                    if stem:
                        idx.streamingbench_explicit_ids.add(stem)
                        idx.streamingbench_explicit_ids.update(extract_uuids(val))
                        explicit_found += 1

    if upstream_id_map_path is not None and Path(upstream_id_map_path).exists():
        mp = Path(upstream_id_map_path)
        mapping = json.loads(mp.read_text(encoding="utf-8"))
        vals: Iterable[Any]
        if isinstance(mapping, dict):
            vals = mapping.values()
        elif isinstance(mapping, list):
            vals = mapping
        else:
            vals = []
        for v in vals:
            vid = v.get("video_id") or v.get("youtube_id") or v.get("video") if isinstance(v, dict) else v
            if vid:
                stem = normalize_video_id(str(vid))
                if stem:
                    idx.streamingbench_explicit_ids.add(stem)
                    explicit_found += 1

    idx.streamingbench_has_upstream_video_ids = explicit_found > 0
    idx.stats["streamingbench_csvs"] = idx.stats.get("streamingbench_csvs", 0) + len(paths)
    idx.stats["streamingbench_rows"] = idx.stats.get("streamingbench_rows", 0) + rows
    idx.stats["streamingbench_explicit_found"] = (
        idx.stats.get("streamingbench_explicit_found", 0) + explicit_found
    )
    return idx


def build_video_dedup_index(
    dedup_root: str | Path = DEFAULT_DEDUP_ROOT,
    *,
    ovo_json_path: str | Path | None = None,
    streamingbench_dir: str | Path | None = None,
    streamingbench_id_map: str | Path | None = None,
    require_files: bool = False,
) -> VideoDedupIndex:
    """Build combined OVO-Bench + StreamingBench index from ``dedup_root``."""
    root = Path(dedup_root)
    idx = VideoDedupIndex()

    if ovo_json_path is None:
        candidates = [
            root / "ovo_bench_new.json",
            root / "ovo_bench" / "ovo_bench_new.json",
            root / "ovo_bench" / "data" / "ovo_bench_new.json",
            root / "OVO-Bench" / "data" / "ovo_bench_new.json",
        ]
        for c in candidates:
            if c.exists():
                ovo_json_path = c
                break
    if ovo_json_path is not None and Path(ovo_json_path).exists():
        load_ovo_bench_index(ovo_json_path, idx)
    elif require_files:
        raise FileNotFoundError(f"OVO-Bench dedup JSON not found under {root}")

    if streamingbench_dir is None:
        candidates = [
            root / "streaming_bench",
            root / "StreamingBench",
            root / "StreamingBench" / "StreamingBench",
        ]
        for c in candidates:
            if c.exists():
                streamingbench_dir = c
                break
    if streamingbench_dir is not None and Path(streamingbench_dir).exists():
        load_streamingbench_csvs(
            streamingbench_dir,
            idx,
            upstream_id_map_path=streamingbench_id_map,
        )
    elif require_files:
        raise FileNotFoundError(f"StreamingBench dedup dir not found under {root}")
    return idx


# ---------------------------------------------------------------------------
# OSWorld 368-task instruction-level near-duplicate detector (AgentNet dedup)
# ---------------------------------------------------------------------------
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "and",
        "or", "is", "are", "be", "that", "this", "it", "from", "by", "as",
        "into", "please", "can", "you", "me", "my", "all", "your",
    }
)


def normalize_instruction(text: str) -> str:
    """Lowercase, strip punctuation/extra whitespace for lexical comparison."""
    tokens = _WORD_RE.findall(str(text or "").lower())
    return " ".join(tokens)


def _word_ngrams(tokens: Sequence[str], n: int = 2) -> list[str]:
    if len(tokens) < n:
        return list(tokens)
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    s = _WS_RE.sub(" ", text.strip().lower())
    if len(s) < n_min:
        return [s] if s else []
    out: list[str] = []
    for n in range(n_min, n_max + 1):
        if len(s) >= n:
            out.extend(s[i : i + n] for i in range(len(s) - n + 1))
    return out


def _cosine_sparse(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    if dot == 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class OSWorldTask:
    task_id: str
    domain: str
    instruction: str
    norm_instruction: str


@dataclass(frozen=True)
class DedupMatch:
    is_duplicate: bool
    matched_task_id: str = ""
    matched_domain: str = ""
    matched_instruction: str = ""
    score: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_osworld_tasks(osworld_root: str | Path) -> list[OSWorldTask]:
    """Load OSWorld task configs (expected ~368 tasks on ``main``) from directory."""
    root = Path(osworld_root)
    if not root.exists():
        raise FileNotFoundError(f"OSWorld dedup directory not found: {root}")

    eval_dir = root / "evaluation_examples" if (root / "evaluation_examples").exists() else root
    examples_dir = eval_dir / "examples" if (eval_dir / "examples").exists() else eval_dir

    # Optional allowlist from test_all.json so we know the official eval set.
    official_ids: dict[str, set[str]] | None = None
    test_all = eval_dir / "test_all.json"
    if test_all.exists():
        raw_map = json.loads(test_all.read_text(encoding="utf-8"))
        if isinstance(raw_map, dict):
            official_ids = {
                str(dom): {str(tid) for tid in ids}
                for dom, ids in raw_map.items()
                if isinstance(ids, list)
            }

    tasks: list[OSWorldTask] = []
    seen: set[tuple[str, str]] = set()
    for json_path in sorted(examples_dir.rglob("*.json")):
        if json_path.name in {"test_all.json", "test_small.json", "test_nogdrive.json"}:
            continue
        try:
            obj = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(obj, dict) or "instruction" not in obj:
            continue
        inst = str(obj.get("instruction") or "").strip()
        if not inst:
            continue
        domain = str(obj.get("snapshot") or json_path.parent.name).strip()
        tid = str(obj.get("id") or json_path.stem).strip()
        # Keep official test_all tasks when test_all.json is present,
        # falling back to keeping all examples if domain names differ.
        if official_ids is not None:
            dom_ids = official_ids.get(json_path.parent.name) or official_ids.get(domain)
            if dom_ids is not None and tid not in dom_ids and json_path.stem not in dom_ids:
                continue
        key = (json_path.parent.name, tid)
        if key in seen:
            continue
        seen.add(key)
        tasks.append(
            OSWorldTask(
                task_id=tid,
                domain=json_path.parent.name if json_path.parent != examples_dir else domain,
                instruction=inst,
                norm_instruction=normalize_instruction(inst),
            )
        )

    # Also support direct single-JSON list format (e.g. unit tests / pre-flattened dump).
    if not tasks and root.is_file():
        data = json.loads(root.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for i, obj in enumerate(data):
                if isinstance(obj, dict) and obj.get("instruction"):
                    inst = str(obj["instruction"]).strip()
                    tasks.append(
                        OSWorldTask(
                            task_id=str(obj.get("id") or f"osworld_{i}"),
                            domain=str(obj.get("domain") or "unknown"),
                            instruction=inst,
                            norm_instruction=normalize_instruction(inst),
                        )
                    )
    return tasks


def load_osworld_tasks_from_file(path: str | Path) -> list[OSWorldTask]:
    """Load OSWorld tasks from either a JSON list file or an evaluation_examples directory."""
    p = Path(path)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        out: list[OSWorldTask] = []
        items = data if isinstance(data, list) else data.get("tasks", [])
        for i, obj in enumerate(items):
            if isinstance(obj, dict) and obj.get("instruction"):
                inst = str(obj["instruction"]).strip()
                out.append(
                    OSWorldTask(
                        task_id=str(obj.get("id") or f"osworld_{i}"),
                        domain=str(obj.get("domain") or obj.get("snapshot") or "unknown"),
                        instruction=inst,
                        norm_instruction=normalize_instruction(inst),
                    )
                )
        return out
    return load_osworld_tasks(p)


class OSWorldInstructionDeduper:
    """Offline hybrid lexical + TF-IDF cosine + optional embedding deduper vs OSWorld."""

    def __init__(
        self,
        tasks: Sequence[OSWorldTask],
        *,
        tfidf_threshold: float = 0.72,
        char_tfidf_threshold: float = 0.78,
        jaccard_threshold: float = 0.65,
        embed_threshold: float = 0.85,
        embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    ) -> None:
        self.tasks = list(tasks)
        self.tfidf_threshold = tfidf_threshold
        self.char_tfidf_threshold = char_tfidf_threshold
        self.jaccard_threshold = jaccard_threshold
        self.embed_threshold = embed_threshold
        self.embed_fn = embed_fn

        self._exact_map: dict[str, OSWorldTask] = {}
        self._content_tokens: list[set[str]] = []
        self._word_idf: dict[str, float] = {}
        self._word_vecs: list[dict[str, float]] = []
        self._char_idf: dict[str, float] = {}
        self._char_vecs: list[dict[str, float]] = []
        self._dense_vecs: list[list[float]] | None = None

        self._build_index()

    @classmethod
    def from_path(cls, osworld_path: str | Path, **kwargs: Any) -> "OSWorldInstructionDeduper":
        return cls(load_osworld_tasks_from_file(osworld_path), **kwargs)

    def _word_features(self, norm_text: str) -> list[str]:
        toks = [t for t in norm_text.split() if t not in _STOPWORDS]
        return toks + _word_ngrams(toks, 2)

    def _build_index(self) -> None:
        n_docs = max(1, len(self.tasks))
        word_df: Counter[str] = Counter()
        char_df: Counter[str] = Counter()
        word_tfs: list[Counter[str]] = []
        char_tfs: list[Counter[str]] = []

        for t in self.tasks:
            if t.norm_instruction:
                self._exact_map.setdefault(t.norm_instruction, t)
            content = {w for w in t.norm_instruction.split() if w not in _STOPWORDS}
            self._content_tokens.append(content)
            wf = Counter(self._word_features(t.norm_instruction))
            cf = Counter(_char_ngrams(t.norm_instruction))
            word_tfs.append(wf)
            char_tfs.append(cf)
            word_df.update(wf.keys())
            char_df.update(cf.keys())

        self._word_idf = {
            k: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for k, df in word_df.items()
        }
        self._char_idf = {
            k: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for k, df in char_df.items()
        }
        self._word_vecs = [
            {k: (1.0 + math.log(v)) * self._word_idf[k] for k, v in tf.items()}
            for tf in word_tfs
        ]
        self._char_vecs = [
            {k: (1.0 + math.log(v)) * self._char_idf[k] for k, v in tf.items()}
            for tf in char_tfs
        ]

        if self.embed_fn is not None and self.tasks:
            raw_vecs = self.embed_fn([t.instruction for t in self.tasks])
            self._dense_vecs = [list(map(float, v)) for v in raw_vecs]

    def _to_tfidf(self, feats: list[str], idf: Mapping[str, float]) -> dict[str, float]:
        tf = Counter(feats)
        return {k: (1.0 + math.log(v)) * idf[k] for k, v in tf.items() if k in idf}

    def check(self, instruction: str, *, dense_vec: Sequence[float] | None = None) -> DedupMatch:
        """Check whether ``instruction`` is an exact or near-duplicate of any OSWorld task."""
        norm = normalize_instruction(instruction)
        if not norm:
            return DedupMatch(is_duplicate=False)

        exact = self._exact_map.get(norm)
        if exact is not None:
            return DedupMatch(
                is_duplicate=True,
                matched_task_id=exact.task_id,
                matched_domain=exact.domain,
                matched_instruction=exact.instruction,
                score=1.0,
                reason="exact_normalized_match",
            )

        q_content = {w for w in norm.split() if w not in _STOPWORDS}
        q_wvec = self._to_tfidf(self._word_features(norm), self._word_idf)
        q_cvec = self._to_tfidf(_char_ngrams(norm), self._char_idf)

        best_score = 0.0
        best_task: OSWorldTask | None = None
        best_reason = ""

        for i, task in enumerate(self.tasks):
            t_content = self._content_tokens[i]
            jacc = 0.0
            if q_content and t_content:
                inter = len(q_content & t_content)
                union = len(q_content | t_content)
                jacc = inter / union if union else 0.0

            wcos = _cosine_sparse(q_wvec, self._word_vecs[i])
            ccos = _cosine_sparse(q_cvec, self._char_vecs[i])

            if jacc >= self.jaccard_threshold and jacc >= best_score:
                best_score, best_task, best_reason = jacc, task, "token_jaccard"
            if wcos >= self.tfidf_threshold and wcos >= best_score:
                best_score, best_task, best_reason = wcos, task, "word_tfidf_cosine"
            if ccos >= self.char_tfidf_threshold and ccos >= best_score:
                best_score, best_task, best_reason = ccos, task, "char_tfidf_cosine"

        if best_task is None and self._dense_vecs is not None:
            qv = list(map(float, dense_vec)) if dense_vec is not None else (
                list(map(float, self.embed_fn([instruction])[0])) if self.embed_fn else []
            )
            qnorm = math.sqrt(sum(x * x for x in qv))
            if qnorm > 0:
                for i, dv in enumerate(self._dense_vecs):
                    dnorm = math.sqrt(sum(x * x for x in dv))
                    if dnorm == 0:
                        continue
                    cos = sum(a * b for a, b in zip(qv, dv)) / (qnorm * dnorm)
                    if cos >= self.embed_threshold and cos > best_score:
                        best_score = cos
                        best_task = self.tasks[i]
                        best_reason = "dense_embedding_cosine"

        if best_task is not None:
            return DedupMatch(
                is_duplicate=True,
                matched_task_id=best_task.task_id,
                matched_domain=best_task.domain,
                matched_instruction=best_task.instruction,
                score=round(float(best_score), 6),
                reason=best_reason,
            )
        return DedupMatch(is_duplicate=False)

    def assert_zero_leaks(self, instructions: Iterable[str]) -> None:
        """Raise ``RuntimeError`` if any surviving instruction matches OSWorld.

        Performs BOTH ``self.check()`` AND an independent normalized-string exact
        lookup against raw ``self.tasks`` so a regression in ``check()`` cannot
        silently mask an exact leak (`P2`).
        """
        independent_exact = {
            re.sub(r"[^a-z0-9]+", " ", str(t.instruction).lower()).strip(): t.task_id
            for t in self.tasks
            if str(t.instruction).strip()
        }
        leaks = []
        for inst in instructions:
            m = self.check(inst)
            if m.is_duplicate:
                leaks.append({"instruction": inst, "match": m.to_dict()})
                continue
            norm_ind = re.sub(r"[^a-z0-9]+", " ", str(inst).lower()).strip()
            if norm_ind and norm_ind in independent_exact:
                leaks.append(
                    {
                        "instruction": inst,
                        "match": {
                            "reason": "independent_exact_normalized",
                            "matched_task_id": independent_exact[norm_ind],
                        },
                    }
                )
        if leaks:
            raise RuntimeError(
                f"OSWorld leakage detected: {len(leaks)} surviving instruction(s)! "
                f"First example: {leaks[0]}"
            )
