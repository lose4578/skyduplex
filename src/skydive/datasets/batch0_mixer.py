"""Auditable Batch-0 (~0.10B tokens) dataset mixer and ablation manifest builder.

Exact blueprint proportions (§5.3 / §8.1):
  - ``bucket1_farm``:        45.0%  (clean, commercial-clean)
  - ``bucket2_onestreamer``: 20.0%  (research_only)
  - ``bucket3_agentnet``:    15.0%  (clean, commercial-clean)
  - ``bucket5_replay``:      17.0%  (clean, commercial-clean)
  - ``bucket4_showui``:       3.0%  (research_only)

Also emits the no-Bucket-3 ablation manifest (for the 3-seed static-contamination
test comparing with vs without 15% static AgentNet).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .dedup import DEFAULT_DATASET_ROOT

BATCH0_TOTAL_TOKENS = 100_000_000  # ~0.10B tokens

BUCKET_SPECS: dict[str, dict[str, Any]] = {
    "bucket1_farm": {
        "proportion": 0.45,
        "tier": "clean",
        "commercial_clean": True,
        "default_relpath": "clean/bucket1_farm",
        "description": "Self-hosted 30-FPS deterministic GUI replay farm (S1-S5 + interrupts)",
    },
    "bucket2_onestreamer": {
        "proportion": 0.20,
        "tier": "research_only",
        "commercial_clean": False,
        "default_relpath": "research_only/bucket2_onestreamer",
        "description": "OneStreamer-Core + InternVid/StreamForest 7-step proactive events + 1:1 negs",
    },
    "bucket3_agentnet": {
        "proportion": 0.15,
        "tier": "clean",
        "commercial_clean": True,
        "default_relpath": "clean/bucket3_agentnet",
        "description": "AgentNet (MIT) Ubuntu non-streaming single-turn tool calls (0 OSWorld leaks)",
    },
    "bucket5_replay": {
        "proportion": 0.17,
        "tier": "clean",
        "commercial_clean": True,
        "default_relpath": "clean/bucket5_replay",
        "description": "pixmo-docs (ODC-BY) native Qwen OCR/chart/diagram/table replay",
    },
    "bucket4_showui": {
        "proportion": 0.03,
        "tier": "research_only",
        "commercial_clean": False,
        "default_relpath": "research_only/bucket4_showui",
        "description": "ShowUI-pi-data continuous drag episodes (research smoke/ablation)",
    },
}


@dataclass
class BucketEntry:
    bucket: str
    tier: str
    commercial_clean: bool
    path: str
    target_proportion: float
    target_tokens: int
    available_tokens: int
    available_samples: int
    effective_epochs: float
    sha256_manifest: str
    exists: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_dir_listing(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in {".jsonl", ".json", ".safetensors"})
    for fp in files[:500]:
        st = fp.stat()
        h.update(f"{fp.relative_to(path)}:{st.st_size}\n".encode("utf-8"))
    return h.hexdigest()


def _estimate_bucket_inventory(path: Path) -> tuple[int, int]:
    """Return ``(available_samples, available_tokens)`` from stats JSON or JSONL lines."""
    if not path.exists():
        return 0, 0

    for stats_name in ("stats.json", "agentnet_stats.json", "replay_vqa_stats.json", "showui_pi_stats.json", "onestreamer_stats.json"):
        sp = path / stats_name
        if sp.exists():
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
                samples = int(
                    data.get("samples_written")
                    or data.get("episodes_written")
                    or data.get("clean_steps_batch0")
                    or data.get("positive_events", 0) + data.get("negative_events", 0)
                    or 0
                )
                tokens = int(data.get("estimated_tokens") or samples * 1000)
                if samples > 0:
                    return samples, tokens
            except Exception:
                pass

    samples = 0
    for jf in sorted(path.glob("*.jsonl")):
        with jf.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    samples += 1
    return samples, samples * 1000


def _validate_bucket_isolation(bucket: str, bucket_path: Path, expected_tier: str) -> None:
    parts = [p.lower() for p in bucket_path.parts]
    other = "research_only" if expected_tier == "clean" else "clean"
    if other in parts:
        raise ValueError(
            f"Physical isolation error for {bucket}: path {bucket_path} sits inside '{other}/' "
            f"but requires '{expected_tier}/'."
        )


def build_batch0_manifest(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    *,
    total_tokens: int = BATCH0_TOTAL_TOKENS,
    bucket_overrides: Mapping[str, str | Path] | None = None,
    inventory_overrides: Mapping[str, tuple[int, int]] | None = None,
    include_bucket3: bool = True,
    renormalize_ablation: bool = True,
    allow_missing_paths: bool = True,
) -> dict[str, Any]:
    """Build an auditable Batch-0 training manifest.

    Args:
        dataset_root: Base directory holding ``clean/`` and ``research_only/``.
        total_tokens: Target seen-token budget (default 100,000,000 = 0.10B).
        bucket_overrides: Optional explicit paths per bucket.
        inventory_overrides: Optional ``{bucket: (num_samples, num_tokens)}`` overrides.
        include_bucket3: When False, builds the no-Bucket-3 static-contamination ablation.
        renormalize_ablation: When ``include_bucket3=False``, renormalize remaining
            buckets to sum to 1.0 (compute-matched 3-seed A/B test). If False, keeps
            remaining buckets at their original absolute token counts (0.85 * total).
        allow_missing_paths: If False, raises ``FileNotFoundError`` for missing buckets.
    """
    root = Path(dataset_root)
    active_weights = {
        name: float(spec["proportion"])
        for name, spec in BUCKET_SPECS.items()
        if include_bucket3 or name != "bucket3_agentnet"
    }
    weight_sum = sum(active_weights.values())
    if abs(sum(s["proportion"] for s in BUCKET_SPECS.values()) - 1.0) > 1e-9:
        raise AssertionError("BUCKET_SPECS proportions must sum to exactly 1.0")

    if include_bucket3 or renormalize_ablation:
        proportions = {k: v / weight_sum for k, v in active_weights.items()}
        effective_total = int(total_tokens)
    else:
        proportions = dict(active_weights)
        effective_total = int(round(total_tokens * weight_sum))

    entries: list[BucketEntry] = []
    allocated = 0
    bucket_names = list(BUCKET_SPECS.keys())
    active_names = [b for b in bucket_names if b in proportions]

    for idx, bname in enumerate(bucket_names):
        spec = BUCKET_SPECS[bname]
        bpath = Path(bucket_overrides[bname]) if (bucket_overrides and bname in bucket_overrides) else root / spec["default_relpath"]
        _validate_bucket_isolation(bname, bpath, spec["tier"])
        exists = bpath.exists()
        if not exists and not allow_missing_paths and bname in proportions:
            raise FileNotFoundError(f"Missing bucket directory for {bname}: {bpath}")

        if bname in proportions:
            prop = proportions[bname]
            if bname == active_names[-1] and (include_bucket3 or renormalize_ablation):
                tgt_toks = effective_total - allocated
            else:
                tgt_toks = int(round(total_tokens * prop))
                allocated += tgt_toks
        else:
            prop = 0.0
            tgt_toks = 0

        if inventory_overrides and bname in inventory_overrides:
            avail_samples, avail_tokens = inventory_overrides[bname]
        else:
            avail_samples, avail_tokens = _estimate_bucket_inventory(bpath)

        eff_epochs = (tgt_toks / avail_tokens) if (avail_tokens > 0 and tgt_toks > 0) else 0.0
        entries.append(
            BucketEntry(
                bucket=bname,
                tier=spec["tier"],
                commercial_clean=bool(spec["commercial_clean"]),
                path=str(bpath),
                target_proportion=round(prop, 6),
                target_tokens=tgt_toks,
                available_tokens=avail_tokens,
                available_samples=avail_samples,
                effective_epochs=round(eff_epochs, 4),
                sha256_manifest=_hash_dir_listing(bpath),
                exists=exists,
                notes=spec["description"],
            )
        )

    clean_tokens = sum(e.target_tokens for e in entries if e.commercial_clean)
    research_tokens = sum(e.target_tokens for e in entries if not e.commercial_clean)

    return {
        "manifest_name": "batch0_full" if include_bucket3 else "batch0_ablation_no_bucket3",
        "total_target_tokens": sum(e.target_tokens for e in entries),
        "include_bucket3": include_bucket3,
        "renormalize_ablation": renormalize_ablation,
        "commercial_clean_tokens": clean_tokens,
        "research_only_tokens": research_tokens,
        "contains_research_only_data": research_tokens > 0,
        "release_policy": (
            "RESEARCH_ONLY_DO_NOT_SHIP_WEIGHTS_TO_COMMERCIAL"
            if research_tokens > 0
            else "COMMERCIAL_CLEAN"
        ),
        "eval_leakage_policy": "OSWorld (368) + OVO-Bench + StreamingBench excluded; AVA/JoyVL/Streamo/pixmo-ask excluded",
        "buckets": [e.to_dict() for e in entries],
    }


def write_batch0_manifests(
    output_dir: str | Path,
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
    *,
    total_tokens: int = BATCH0_TOTAL_TOKENS,
    bucket_overrides: Mapping[str, str | Path] | None = None,
    inventory_overrides: Mapping[str, tuple[int, int]] | None = None,
) -> dict[str, Path]:
    """Write both full Batch-0 manifest and the no-Bucket-3 ablation manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    full = build_batch0_manifest(
        dataset_root,
        total_tokens=total_tokens,
        bucket_overrides=bucket_overrides,
        inventory_overrides=inventory_overrides,
        include_bucket3=True,
    )
    abl_renorm = build_batch0_manifest(
        dataset_root,
        total_tokens=total_tokens,
        bucket_overrides=bucket_overrides,
        inventory_overrides=inventory_overrides,
        include_bucket3=False,
        renormalize_ablation=True,
    )
    abl_fixed = build_batch0_manifest(
        dataset_root,
        total_tokens=total_tokens,
        bucket_overrides=bucket_overrides,
        inventory_overrides=inventory_overrides,
        include_bucket3=False,
        renormalize_ablation=False,
    )

    paths = {
        "full": out / "batch0_manifest.json",
        "ablation_no_bucket3": out / "batch0_ablation_no_bucket3.json",
        "ablation_no_bucket3_fixed85m": out / "batch0_ablation_no_bucket3_fixed85m.json",
    }
    paths["full"].write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["ablation_no_bucket3"].write_text(
        json.dumps(abl_renorm, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths["ablation_no_bucket3_fixed85m"].write_text(
        json.dumps(abl_fixed, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return paths


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build auditable Batch-0 manifests.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--out-dir", default=str(DEFAULT_DATASET_ROOT / "manifests"))
    parser.add_argument("--total-tokens", type=int, default=BATCH0_TOTAL_TOKENS)
    args = parser.parse_args()
    paths = write_batch0_manifests(args.out_dir, args.dataset_root, total_tokens=args.total_tokens)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


if __name__ == "__main__":
    _main()
