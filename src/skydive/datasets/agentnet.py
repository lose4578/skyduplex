"""Priority 3 — AgentNet (MIT) Ubuntu static UI grounding (Bucket 3, clean/).

Strictly enforces Blueprint §5.1 / §5.3 + #10 requirements:
  - Filters ``task_completed == True``, ``last_step_correct == True``,
    ``last_step_redundant == False``.
  - Runs instruction-level near-duplicate removal against all 368 OSWorld tasks
    (verifying ZERO surviving leaks!).
  - Strips original retrospective long CoT completely.
  - Stores Coordinate-Agnostic IR (normalized ``[0, 1]`` floats).
  - Renders strictly as **non-streaming single-turn tool-call**:
      * NO ``<t.t seconds>`` timestamps
      * NO compaction / ledger prefix
      * NO streaming tags (``<|wait|>``, ``<|sleep|>``, ``<|say|>``, ``<|act|>``)
      * ``image_token_id = 248056`` (``<|image_pad|>``)
      * 128x32 no-letterbox pure resize dimensions.
  - Holds out exactly 500 frames (grouped by task ID) for ``@core-arch``'s G5
    coordinate gate, targeting ~15,000 clean steps for Batch-0.

Physical isolation: outputs strictly under ``clean/bucket3_agentnet/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .dedup import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_DEDUP_ROOT,
    IMAGE_TOKEN_ID,
    OSWorldInstructionDeduper,
    VISION_END_ID,
    VISION_START_ID,
    assert_isolated_path,
    smart_resize_128x32,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_AGENTNET_RAW_DIR = DEFAULT_DATASET_ROOT / "raw" / "agentnet"
DEFAULT_AGENTNET_OUT_DIR = DEFAULT_DATASET_ROOT / "clean" / "bucket3_agentnet"
DEFAULT_OSWORLD_DIR = DEFAULT_DEDUP_ROOT / "osworld"

# Forbidden streaming/protocol markers inside non-streaming Bucket 3 samples.
FORBIDDEN_STREAMING_MARKERS: tuple[str, ...] = (
    "<|wait|>",
    "<|sleep|>",
    "<|say|>",
    "<|/say|>",
    "<|act|>",
    "<|/act|>",
    "<note>",
    "</note>",
    "<|video_pad|>",
    "seconds>",
    "[ack #",
)

_COORD_NUM_RE = re.compile(r"[-+]?\d*\.?\d+")


# ---------------------------------------------------------------------------
# Split-ZIP helper
# ---------------------------------------------------------------------------
def extract_split_zip(
    raw_dir: str | Path,
    out_images_dir: str | Path,
    *,
    wanted_names: set[str] | None = None,
    scratch_dir: str | Path | None = None,
) -> Path:
    """Extract ``images.zip`` (+ ``.z01``..``.zNN`` parts) or ``ubuntu_images.zip``.

    If ``wanted_names`` is provided, extracts only matching basenames (10x faster
    on ``ossfs2`` than unpacking all 73.8 GB). Uses ``scratch_dir`` for the joined
    zip if provided (recommended: node-local NVMe).
    """
    rdir = Path(raw_dir)
    out = Path(out_images_dir)
    out.mkdir(parents=True, exist_ok=True)
    if wanted_names is None and (any(out.rglob("*.png")) or any(out.rglob("*.jpg"))):
        return out

    zip_main: Path | None = None
    for cand in (
        rdir / "ubuntu_images" / "images.zip",
        rdir / "images.zip",
        rdir / "ubuntu_images.zip",
    ):
        if cand.exists():
            zip_main = cand
            break
    if zip_main is None:
        matches = sorted(
            p for p in rdir.rglob("*.zip")
            if "win_mac" not in str(p).lower()
        )
        if matches:
            zip_main = matches[0]
    if zip_main is None:
        raise FileNotFoundError(f"Could not find AgentNet Ubuntu split-zip (*.zip) under {rdir}")

    if wanted_names is not None:
        # Stage joined zip on scratch_dir (NVMe) if given, then selectively extract via zipfile.
        import zipfile

        work_dir = Path(scratch_dir) if scratch_dir else out
        work_dir.mkdir(parents=True, exist_ok=True)
        fixed_zip = work_dir / "_agentnet_ubuntu_joined.zip"
        if not fixed_zip.exists() or fixed_zip.stat().st_size == 0:
            subprocess.run(["zip", "-FF", str(zip_main), "--out", str(fixed_zip)], input=b"y\n", check=True)
        want_low = {Path(w).name.lower() for w in wanted_names}
        with zipfile.ZipFile(fixed_zip, "r") as zf:
            for info in zf.infolist():
                base = Path(info.filename).name
                if not base or base.lower() not in want_low:
                    continue
                dst = out / base
                if dst.exists() and dst.stat().st_size > 0:
                    continue
                with zf.open(info) as src, dst.open("wb") as f_out:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        f_out.write(chunk)
        return out

    # Full extraction fallback: prefer 7z if available, else zip -FF + unzip.
    try:
        subprocess.run(["7z", "x", "-y", f"-o{out}", str(zip_main)], check=True)
        return out
    except FileNotFoundError:
        pass

    work_dir = Path(scratch_dir) if scratch_dir else out
    work_dir.mkdir(parents=True, exist_ok=True)
    fixed_zip = work_dir / "_agentnet_ubuntu_joined.zip"
    subprocess.run(["zip", "-FF", str(zip_main), "--out", str(fixed_zip)], input=b"y\n", check=True)
    subprocess.run(["unzip", "-q", "-o", str(fixed_zip), "-d", str(out)], check=True)
    if scratch_dir is None:
        fixed_zip.unlink(missing_ok=True)
    return out


# ---------------------------------------------------------------------------
# Record / step parsing & coordinate-agnostic IR
# ---------------------------------------------------------------------------
def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _parse_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return val != 0
    s = str(val).strip().lower()
    if s in {"true", "1", "yes", "correct"}:
        return True
    if s in {"false", "0", "no", "incorrect"}:
        return False
    return default


def _parse_step_action(val: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized ``[0, 1]`` action IR from an AgentNet step ``value`` dict.

    Strips retrospective long CoT completely (ignores ``thought``/``cot``/``reflection``).
    """
    raw_action = val.get("code") or val.get("action") or val.get("pyautogui") or ""
    act_str = str(raw_action).strip()
    low = act_str.lower()

    action_type = "other"
    norm_x: float | None = None
    norm_y: float | None = None
    params: dict[str, Any] = {}

    # Parse structured coords if provided directly.
    coord = val.get("coordinate") or val.get("point") or val.get("coords")
    if isinstance(coord, (list, tuple)) and len(coord) >= 2:
        norm_x = _clamp01(float(coord[0]))
        norm_y = _clamp01(float(coord[1]))

    # Parse common pyautogui expressions like click(x=0.42, y=0.73) or click(0.42, 0.73)
    m_xy = re.search(r"x\s*=\s*([-+]?\d*\.?\d+)\s*,\s*y\s*=\s*([-+]?\d*\.?\d+)", act_str)
    if m_xy and norm_x is None:
        norm_x = _clamp01(float(m_xy.group(1)))
        norm_y = _clamp01(float(m_xy.group(2)))
    elif norm_x is None:
        m_call = re.search(
            r"(click|doubleclick|double_click|rightclick|right_click|moveto|move_to|dragto|drag_to)\s*\(([^)]*)\)",
            act_str,
            re.IGNORECASE,
        )
        if m_call:
            nums = [float(n) for n in _COORD_NUM_RE.findall(m_call.group(2))[:2]]
            if len(nums) == 2:
                # AgentNet uses [0, 1] floats; guard against rare pixel values.
                if max(nums) > 1.5:
                    w = float(val.get("width") or 1920.0)
                    h = float(val.get("height") or 1080.0)
                    norm_x, norm_y = _clamp01(nums[0] / w), _clamp01(nums[1] / h)
                else:
                    norm_x, norm_y = _clamp01(nums[0]), _clamp01(nums[1])

    if "doubleclick" in low or "double_click" in low:
        action_type = "double_click"
    elif "rightclick" in low or "right_click" in low:
        action_type = "right_click"
    elif "dragto" in low or "drag_to" in low or "drag(" in low:
        action_type = "drag"
    elif "click(" in low:
        action_type = "click"
    elif "moveto" in low or "move_to" in low:
        action_type = "move"
    elif "write(" in low or "type(" in low or "typewrite" in low:
        action_type = "type"
        m_txt = re.search(r"""['"](.+?)['"]""", act_str)
        if m_txt:
            params["text"] = m_txt.group(1)
    elif "hotkey(" in low or "press(" in low:
        action_type = "key"
        params["raw"] = act_str
    elif "scroll(" in low:
        action_type = "scroll"
        nums = _COORD_NUM_RE.findall(act_str)
        if nums:
            params["delta"] = float(nums[0])

    if norm_x is not None and norm_y is not None:
        params["x"] = round(norm_x, 6)
        params["y"] = round(norm_y, 6)

    return {
        "action_type": action_type,
        "norm_x": round(norm_x, 6) if norm_x is not None else None,
        "norm_y": round(norm_y, 6) if norm_y is not None else None,
        "params": params,
    }


def format_tool_call_response(
    action_ir: Mapping[str, Any],
    *,
    coord_format: str = "0-1000",
    width: int = 1920,
    height: int = 1080,
) -> str:
    """Render Coordinate-Agnostic IR as a **non-streaming single-turn tool call**.

    Explicitly forbids streaming tags, timestamps, and retrospective CoT.
    """
    atype = str(action_ir.get("action_type", "other"))
    nx = action_ir.get("norm_x")
    ny = action_ir.get("norm_y")
    params = action_ir.get("params") or {}

    if nx is not None and ny is not None:
        if coord_format == "0-1000":
            cx: Any = int(round(_clamp01(float(nx)) * 1000.0))
            cy: Any = int(round(_clamp01(float(ny)) * 1000.0))
        elif coord_format == "0-999":
            cx = int(round(_clamp01(float(nx)) * 999.0))
            cy = int(round(_clamp01(float(ny)) * 999.0))
        elif coord_format == "pixel":
            cx = int(round(_clamp01(float(nx)) * width))
            cy = int(round(_clamp01(float(ny)) * height))
        elif coord_format == "0-1":
            cx = round(_clamp01(float(nx)), 4)
            cy = round(_clamp01(float(ny)), 4)
        else:
            raise ValueError(f"Unsupported coord_format: {coord_format!r}")
        payload: dict[str, Any] = {"action": atype, "coordinate": [cx, cy]}
    else:
        payload = {"action": atype}
    if "text" in params:
        payload["text"] = params["text"]
    if "delta" in params:
        payload["delta"] = params["delta"]
    if "raw" in params and atype == "key":
        payload["key"] = params["raw"]
    return f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>"


def assert_non_streaming_isolated(record: Mapping[str, Any]) -> None:
    """Assert a Bucket 3 sample has ZERO timestamps, ledgers, or streaming tags."""
    if int(record.get("image_token_id", -1)) != IMAGE_TOKEN_ID:
        raise AssertionError(
            f"Bucket 3 must use IMAGE_TOKEN_ID={IMAGE_TOKEN_ID}, got {record.get('image_token_id')}"
        )
    if record.get("is_streaming") is not False:
        raise AssertionError("Bucket 3 sample must have is_streaming=False")
    if record.get("has_timestamps") is not False or record.get("has_ledger") is not False:
        raise AssertionError("Bucket 3 sample must have has_timestamps=False and has_ledger=False")

    for msg in record.get("messages", ()):
        content = str(msg.get("content", ""))
        for bad in FORBIDDEN_STREAMING_MARKERS:
            if bad in content:
                raise AssertionError(
                    f"Streaming marker {bad!r} leaked into Bucket 3 non-streaming sample {record.get('id')}!"
                )
    # Also confirm original retrospective CoT keys are absent.
    for cot_key in ("cot", "thought", "reflection", "original_thought", "long_cot"):
        if cot_key in record:
            raise AssertionError(f"Retrospective CoT field {cot_key!r} leaked into {record.get('id')}!")


def _iter_agentnet_tasks(jsonl_path: Path) -> Iterable[dict[str, Any]]:
    with jsonl_path.open("r", encoding="utf-8", errors="ignore", newline="\n") as f:
        first_non_ws = ""
        while not first_non_ws:
            ch = f.read(1)
            if not ch:
                return
            if not ch.isspace():
                first_non_ws = ch
        f.seek(0)
        if first_non_ws == "[":
            data = json.load(f)
            for item in data:
                if isinstance(item, dict):
                    yield item
            return
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj


def _build_single_turn_sample(
    *,
    sample_id: str,
    task_id: str,
    instruction: str,
    image_relpath: str,
    width: int,
    height: int,
    action_ir: Mapping[str, Any],
    coord_format: str,
) -> dict[str, Any]:
    rw, rh = smart_resize_128x32(width, height)
    user_content = f"<|vision_start|><|image_pad|><|vision_end|>\n{instruction}"
    assistant_content = format_tool_call_response(
        action_ir, coord_format=coord_format, width=width, height=height
    )
    rec = {
        "id": sample_id,
        "task_id": task_id,
        "bucket": "bucket3_agentnet",
        "license": "MIT",
        "license_tier": "clean",
        "commercial_clean": True,
        "is_streaming": False,
        "format": "non_streaming_single_turn_tool_call",
        "has_timestamps": False,
        "has_ledger": False,
        "vision_start_id": VISION_START_ID,
        "vision_end_id": VISION_END_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "image_path": image_relpath,
        "orig_width": width,
        "orig_height": height,
        "resized_width": rw,
        "resized_height": rh,
        "ir": {
            "action_type": action_ir["action_type"],
            "norm_x": action_ir["norm_x"],
            "norm_y": action_ir["norm_y"],
            "width": width,
            "height": height,
            "params": action_ir["params"],
        },
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }
    assert_non_streaming_isolated(rec)
    return rec


def clean_agentnet_ubuntu(
    jsonl_path: str | Path = DEFAULT_AGENTNET_RAW_DIR / "agentnet_ubuntu_5k.jsonl",
    osworld_path: str | Path = DEFAULT_OSWORLD_DIR,
    output_dir: str | Path = DEFAULT_AGENTNET_OUT_DIR,
    *,
    images_dir: str | Path | None = None,
    target_train_steps: int = 15_000,
    g5_holdout_frames: int = 500,
    coord_format: str = "0-1000",
    default_size: tuple[int, int] = (1920, 1080),
    seed: int = 42,
    deduper: OSWorldInstructionDeduper | None = None,
) -> dict[str, Any]:
    """Filter AgentNet Ubuntu, dedup vs OSWorld (0 leaks!), isolate single-turn format."""
    out_dir = assert_isolated_path(output_dir, "clean")
    out_dir.mkdir(parents=True, exist_ok=True)

    if deduper is None:
        deduper = OSWorldInstructionDeduper.from_path(osworld_path)

    stats: Counter[str] = Counter()
    osworld_hits: list[dict[str, Any]] = []
    tasks_to_steps: dict[str, list[dict[str, Any]]] = {}
    surviving_instructions: list[str] = []

    img_root = Path(images_dir) if images_dir else None
    osworld_task_ids = {t.task_id for t in deduper.tasks if t.task_id}

    for t_idx, task in enumerate(_iter_agentnet_tasks(Path(jsonl_path))):
        stats["raw_tasks"] += 1
        if not _parse_bool(task.get("task_completed"), default=False):
            stats["dropped_incomplete_task"] += 1
            continue
        if str(task.get("domain") or "").strip().lower() == "infeasible":
            stats["dropped_infeasible_domain"] += 1
            continue

        instruction = str(
            task.get("instruction")
            or task.get("natural_language_task")
            or task.get("task")
            or task.get("goal")
            or ""
        ).strip()
        if not instruction:
            stats["dropped_empty_instruction"] += 1
            continue

        # Check exact OSWorld task_id match AND ALL instruction variants!
        tid_str = str(task.get("task_id") or task.get("id") or t_idx)
        match = None
        if tid_str in osworld_task_ids:
            stats["dropped_osworld_task_id"] += 1
            osworld_hits.append({"task_id": tid_str, "instruction": instruction, "match": {"reason": "exact_task_id"}})
            continue
        for field_name in ("instruction", "natural_language_task", "actual_task"):
            txt = str(task.get(field_name) or "").strip()
            if not txt:
                continue
            m = deduper.check(txt)
            if m.is_duplicate:
                match = (field_name, m)
                break
        if match is not None:
            field_name, m = match
            stats["dropped_osworld_near_dup"] += 1
            osworld_hits.append(
                {
                    "task_id": tid_str,
                    "matched_field": field_name,
                    "instruction": instruction,
                    "match": m.to_dict(),
                }
            )
            continue

        task_id = str(task.get("task_id") or task.get("id") or f"agentnet_{t_idx}")
        traj = task.get("traj") or task.get("trajectory") or task.get("steps") or []
        kept_steps: list[dict[str, Any]] = []

        for s_idx, step in enumerate(traj):
            stats["raw_steps"] += 1
            if not isinstance(step, Mapping):
                continue
            val = step.get("value") if isinstance(step.get("value"), Mapping) else step
            if not _parse_bool(val.get("last_step_correct"), default=False):
                stats["dropped_incorrect_step"] += 1
                continue
            if _parse_bool(val.get("last_step_redundant"), default=False):
                stats["dropped_redundant_step"] += 1
                continue

            img_rel = str(
                step.get("image")
                or val.get("image")
                or step.get("screenshot")
                or val.get("screenshot")
                or ""
            ).strip()
            if not img_rel:
                stats["dropped_missing_image"] += 1
                continue

            w = int(step.get("width") or val.get("width") or default_size[0])
            h = int(step.get("height") or val.get("height") or default_size[1])
            if img_root is not None:
                img_abs = img_root / img_rel
                if img_abs.exists():
                    try:
                        from PIL import Image

                        with Image.open(img_abs) as im:
                            w, h = im.size
                    except Exception:
                        pass

            action_ir = _parse_step_action(val)
            # Strip original retrospective CoT; only emit non-streaming single-turn tool call.
            step_rec = _build_single_turn_sample(
                sample_id=f"{task_id}_step{s_idx:03d}",
                task_id=task_id,
                instruction=instruction,
                image_relpath=img_rel,
                width=w,
                height=h,
                action_ir=action_ir,
                coord_format=coord_format,
            )
            kept_steps.append(step_rec)
            stats["clean_steps_total"] += 1

        if kept_steps:
            tasks_to_steps[task_id] = kept_steps
            surviving_instructions.append(instruction)

    # Hard assertion: ZERO surviving OSWorld leaks!
    deduper.assert_zero_leaks(surviving_instructions)

    # Task-level split for G5 holdout (exact 500 frames when enough grounded steps exist).
    rng = random.Random(seed)
    task_ids = sorted(tasks_to_steps.keys())
    rng.shuffle(task_ids)

    g5_samples: list[dict[str, Any]] = []
    train_samples: list[dict[str, Any]] = []

    for tid in task_ids:
        steps = tasks_to_steps[tid]
        grounded = [s for s in steps if s["ir"]["norm_x"] is not None and s["ir"]["norm_y"] is not None]
        if len(g5_samples) < g5_holdout_frames and grounded:
            # Prefer grounded frames for G5 coordinate gate holdout; keep task disjoint from train!
            take = min(len(grounded), g5_holdout_frames - len(g5_samples))
            g5_samples.extend(grounded[:take])
            continue
        train_samples.extend(steps)

    if len(train_samples) > target_train_steps:
        rng.shuffle(train_samples)
        train_samples = train_samples[:target_train_steps]

    train_jsonl = out_dir / "bucket3_agentnet_batch0.jsonl"
    g5_jsonl = out_dir / "g5_holdout_500.jsonl"
    dedup_report = out_dir / "osworld_dedup_report.json"
    stats_path = out_dir / "agentnet_stats.json"

    with train_jsonl.open("w", encoding="utf-8") as f:
        for r in train_samples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with g5_jsonl.open("w", encoding="utf-8") as f:
        for r in g5_samples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dedup_report.write_text(
        json.dumps(
            {
                "osworld_tasks_loaded": len(deduper.tasks),
                "agentnet_tasks_dropped": len(osworld_hits),
                "surviving_leaks_verified": 0,
                "hits": osworld_hits[:200],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = {
        **dict(stats),
        "osworld_tasks_checked": len(deduper.tasks),
        "surviving_osworld_leaks": 0,
        "clean_steps_batch0": len(train_samples),
        "g5_holdout_frames": len(g5_samples),
        "coord_format": coord_format,
        "image_token_id": IMAGE_TOKEN_ID,
        "train_jsonl": str(train_jsonl),
        "g5_holdout_jsonl": str(g5_jsonl),
        "dedup_report": str(dedup_report),
        "license_tier": "clean",
        "commercial_clean": True,
    }
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description="Clean AgentNet Ubuntu (Bucket 3).")
    parser.add_argument("--jsonl", default=str(DEFAULT_AGENTNET_RAW_DIR / "agentnet_ubuntu_5k.jsonl"))
    parser.add_argument("--osworld-dir", default=str(DEFAULT_OSWORLD_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_AGENTNET_OUT_DIR))
    parser.add_argument("--images-dir", default=None)
    parser.add_argument("--extract-zip", action="store_true")
    parser.add_argument("--target-steps", type=int, default=15_000)
    parser.add_argument("--g5-holdout", type=int, default=500)
    parser.add_argument("--coord-format", default="0-1000")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    images_dir = args.images_dir
    if args.extract_zip:
        images_dir = str(extract_split_zip(Path(args.jsonl).parent, Path(args.jsonl).parent / "ubuntu_images_extracted"))
    res = clean_agentnet_ubuntu(
        args.jsonl,
        args.osworld_dir,
        args.out_dir,
        images_dir=images_dir,
        target_train_steps=args.target_steps,
        g5_holdout_frames=args.g5_holdout,
        coord_format=args.coord_format,
    )
    LOGGER.info("AgentNet cleaning complete: %s", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    _main()
