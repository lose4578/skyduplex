"""Priority 4 — pixmo-docs OCR/chart/diagram/table replay (Bucket 5, clean/).

Samples ~15,000 clean multimodal samples from ModelScope ``allenai/pixmo-docs``
(embedded PIL images, ODC-BY, commercial-clean) while explicitly refusing
``pixmo-ask-model-anything`` (URL-only, broken for CN / link-rot).

Preserves native Qwen multimodal conversation format (NO timestamps, NO ledger,
``image_token_id = 248056``). Physical isolation: strictly under
``clean/bucket5_replay/``.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from .dedup import (
    DEFAULT_DATASET_ROOT,
    IMAGE_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    assert_isolated_path,
    smart_resize_128x32,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_PIXMO_RAW_DIR = DEFAULT_DATASET_ROOT / "raw" / "pixmo_docs"
DEFAULT_REPLAY_OUT_DIR = DEFAULT_DATASET_ROOT / "clean" / "bucket5_replay"
ALLOWED_CATEGORIES: tuple[str, ...] = ("charts", "diagrams", "tables", "other")


def _infer_category(parquet_path: Path) -> str:
    low = str(parquet_path).lower()
    for cat in ALLOWED_CATEGORIES:
        if cat in low:
            return cat
    return "other"


def _decode_pil_image(raw: Any) -> Image.Image | None:
    if raw is None:
        return None
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict):
        if raw.get("bytes") is not None:
            with Image.open(io.BytesIO(raw["bytes"])) as im:
                return im.convert("RGB")
        if raw.get("path") and Path(raw["path"]).exists():
            with Image.open(raw["path"]) as im:
                return im.convert("RGB")
    if isinstance(raw, (bytes, bytearray)):
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    return None


def _extract_qa_pairs(row: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Extract (question, answer) pairs from pixmo-docs parquet rows."""
    pairs: list[tuple[str, str]] = []
    questions = row.get("questions")
    if isinstance(questions, dict):
        qs = questions.get("question") or []
        ans = questions.get("answer") or []
        for q, a in zip(qs, ans):
            qs_s, an_s = str(q or "").strip(), str(a or "").strip()
            if qs_s and an_s:
                pairs.append((qs_s, an_s))
    elif isinstance(questions, list):
        for item in questions:
            if isinstance(item, Mapping):
                q = str(item.get("question") or item.get("q") or "").strip()
                a = str(item.get("answer") or item.get("a") or "").strip()
                if q and a:
                    pairs.append((q, a))
    if not pairs:
        q = str(row.get("question") or row.get("prompt") or "").strip()
        a = str(row.get("answer") or row.get("response") or "").strip()
        if q and a:
            pairs.append((q, a))
    return pairs


def sample_pixmo_docs(
    raw_dir: str | Path = DEFAULT_PIXMO_RAW_DIR,
    output_dir: str | Path = DEFAULT_REPLAY_OUT_DIR,
    *,
    target_samples: int = 15_000,
    save_images: bool = True,
    exclude_validation: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample balanced clean OCR/chart/diagram/table samples from ``pixmo-docs``."""
    import pyarrow.parquet as pq  # lazy import

    raw_path = Path(raw_dir)
    if "ask-model-anything" in str(raw_path).lower() or "ask_model_anything" in str(raw_path).lower():
        raise ValueError(
            "pixmo-ask-model-anything is URL-only (no embedded images) and banned for Batch-0! "
            "Use allenai/pixmo-docs instead."
        )

    out_dir = assert_isolated_path(output_dir, "clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    if save_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    parquets = sorted(raw_path.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet shards found under {raw_path}")

    by_cat: dict[str, list[Path]] = defaultdict(list)
    for pf in parquets:
        low_name = pf.name.lower()
        if "ask-model-anything" in str(pf).lower():
            continue
        if exclude_validation and ("validation" in low_name or low_name.startswith("val-")):
            continue
        by_cat[_infer_category(pf)].append(pf)

    rng = random.Random(seed)
    sorted_cats = sorted(by_cat.keys())
    remaining_cats = len(sorted_cats)
    remaining_budget = target_samples

    samples: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()

    for cat in sorted_cats:
        if remaining_budget <= 0:
            break
        per_cat_quota = max(1, (remaining_budget + remaining_cats - 1) // remaining_cats)
        cat_files = list(by_cat[cat])
        rng.shuffle(cat_files)
        cat_samples: list[dict[str, Any]] = []

        for pf in cat_files:
            if len(cat_samples) >= per_cat_quota:
                break
            table = pq.read_table(pf)
            pydict = table.to_pydict()
            cols = list(pydict.keys())
            n_rows = table.num_rows
            row_order = list(range(n_rows))
            rng.shuffle(row_order)

            for r_idx in row_order:
                if len(cat_samples) >= per_cat_quota:
                    break
                row = {c: pydict[c][r_idx] for c in cols}
                qa_pairs = _extract_qa_pairs(row)
                if not qa_pairs:
                    skipped["empty_qa"] += 1
                    continue
                im = _decode_pil_image(row.get("image"))
                if im is None:
                    skipped["missing_embedded_image"] += 1
                    continue
                w, h = im.size
                if w < 32 or h < 32:
                    skipped["tiny_image"] += 1
                    continue
                rw, rh = smart_resize_128x32(w, h)
                sample_id = f"pixmo_docs_{cat}_{pf.stem}_{r_idx:06d}"

                img_rel = ""
                if save_images:
                    cat_img_dir = img_dir / cat
                    cat_img_dir.mkdir(parents=True, exist_ok=True)
                    img_path = cat_img_dir / f"{sample_id}.jpg"
                    im_save = im.resize((rw, rh), resample=Image.Resampling.BICUBIC) if (w, h) != (rw, rh) else im
                    im_save.save(img_path, format="JPEG", quality=92)
                    img_rel = str(img_path.relative_to(out_dir))

                messages: list[dict[str, str]] = []
                for turn_idx, (q, a) in enumerate(qa_pairs):
                    user_txt = f"<|vision_start|><|image_pad|><|vision_end|>\n{q}" if turn_idx == 0 else q
                    messages.append({"role": "user", "content": user_txt})
                    messages.append({"role": "assistant", "content": a})

                cat_samples.append(
                    {
                        "id": sample_id,
                        "bucket": "bucket5_replay",
                        "source": "allenai/pixmo-docs",
                        "category": cat,
                        "license": "ODC-BY",
                        "license_tier": "clean",
                        "commercial_clean": True,
                        "is_streaming": False,
                        "format": "native_qwen_multimodal",
                        "vision_start_id": VISION_START_ID,
                        "vision_end_id": VISION_END_ID,
                        "image_token_id": IMAGE_TOKEN_ID,
                        "shard": pf.name,
                        "row_index": r_idx,
                        "image_path": img_rel,
                        "orig_width": w,
                        "orig_height": h,
                        "resized_width": rw,
                        "resized_height": rh,
                        "messages": messages,
                    }
                )
        cat_counts[cat] = len(cat_samples)
        samples.extend(cat_samples)
        remaining_budget -= len(cat_samples)
        remaining_cats -= 1

    rng.shuffle(samples)
    out_jsonl = out_dir / "bucket5_replay_batch0.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in samples:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "samples_written": len(samples),
        "category_counts": dict(cat_counts),
        "skipped": dict(skipped),
        "target_samples": target_samples,
        "output_jsonl": str(out_jsonl),
        "license": "ODC-BY",
        "license_tier": "clean",
        "commercial_clean": True,
    }
    (out_dir / "replay_vqa_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def _main() -> None:
    parser = argparse.ArgumentParser(description="Sample pixmo-docs for Bucket 5 replay.")
    parser.add_argument("--raw-dir", default=str(DEFAULT_PIXMO_RAW_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_REPLAY_OUT_DIR))
    parser.add_argument("--target-samples", type=int, default=15_000)
    parser.add_argument("--no-save-images", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    res = sample_pixmo_docs(
        args.raw_dir,
        args.out_dir,
        target_samples=args.target_samples,
        save_images=not args.no_save_images,
        seed=args.seed,
    )
    LOGGER.info("pixmo-docs replay sampling finished: %s", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    _main()
