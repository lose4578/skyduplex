"""Offline sparse 1x4 ViT feature cache schema, sharded safetensors I/O, and physical bucket isolation.

Enforces blueprint invariants:
- Physical separation between ``clean/`` (commercial-clean) and ``research_only/`` buckets.
- Mandatory cache key hash binding ``vit_model_id + grid_hw + bitrate_tier + gate_params_hash``.
- Per-sample BF16 ``visual_embeds [N_vis_tokens, D_llm]``, ``quad_coords [N_quads, 2]``,
  ``input_ids [L]``, ``position_ids [4, L]``, ``loss_weights [L]`` (float32),
  ``ple_input_ids [L]``, and rich JSONL metadata (bucket, scenario_type, is_s3_fork,
  think_spans, script_id, variant_id).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save as save_safetensors_bytes

try:  # Wire cleanly to core-arch constants when available
    from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID
except Exception:  # pragma: no cover - fallback before core-arch lands
    IMAGE_TOKEN_ID = 248056
    VIDEO_TOKEN_ID = 248057

SCHEMA_VERSION = "skydive.vit_cache.v1"

TrustTier = Literal["clean", "research_only"]

# Canonical bucket registry -> physical trust tier directory
BUCKET_TRUST_TIER: dict[str, TrustTier] = {
    "bucket1_farm": "clean",
    "b1_composite_ops_v1": "clean",
    "b1_gui_narration_pack_v1": "clean",
    "bucket2c_camera": "clean",
    "bucket3_agentnet": "clean",
    "bucket5_replay": "clean",
    "tier_b_os_atlas": "clean",
    "tier_b_os_atlas_extra_turns": "clean",
    "tier_b_jedi": "clean",
    "tier_b_deep_think_desktop": "clean",
    "tier_b_deep_think_b1": "clean",
    "ablation_b_unified_act": "clean",
    "ablation_b_tool_call_ctrl": "clean",
    "ablation_c_s4_c2": "clean",
    "ablation_c_s4_c3": "clean",
    "full_duplex_chat_pack_v1": "clean",
    "zoom_foveation_pack_v1": "clean",
    "real_os_streaming_grounding": "clean",
    "real_os_streaming_agentnet": "clean",
    "bucket2_onestreamer": "research_only",
    "bucket4_showui": "research_only",
    "tier_b_uground_v1": "research_only",
    "tier_b_uground_v1_hybrid": "research_only",
    "tier_b_uground_v1_g3b_hybrid": "research_only",
}

CLEAN_BUCKETS: frozenset[str] = frozenset(
    k for k, v in BUCKET_TRUST_TIER.items() if v == "clean"
)
RESEARCH_ONLY_BUCKETS: frozenset[str] = frozenset(
    k for k, v in BUCKET_TRUST_TIER.items() if v == "research_only"
)

S3_FORK_LOSS_WEIGHT: float = 0.20

TENSOR_KEYS: tuple[str, ...] = (
    "visual_embeds",
    "quad_coords",
    "input_ids",
    "position_ids",
    "loss_weights",
    "ple_input_ids",
)


def get_trust_tier(bucket: str) -> TrustTier:
    """Return the mandatory trust tier ('clean' or 'research_only') for a bucket."""
    if bucket not in BUCKET_TRUST_TIER:
        raise ValueError(
            f"Unknown bucket {bucket!r}. Allowed buckets: {sorted(BUCKET_TRUST_TIER)}"
        )
    return BUCKET_TRUST_TIER[bucket]


def compute_gate_params_hash(gate_params: dict[str, Any]) -> str:
    """Compute a deterministic 16-hex-char SHA-256 hash of DualKeyBeliefGate parameters."""
    canonical = json.dumps(gate_params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheKeySpec:
    """Mandatory cache key specification binding ViT, grid, bitrate, and gate params."""

    vit_model_id: str
    grid_hw: tuple[int, int]
    bitrate_tier: str
    gate_params_hash: str

    def __post_init__(self) -> None:
        if not self.vit_model_id or not isinstance(self.vit_model_id, str):
            raise ValueError("vit_model_id must be a non-empty string")
        if len(self.grid_hw) != 2 or self.grid_hw[0] <= 0 or self.grid_hw[1] <= 0:
            raise ValueError(f"grid_hw must be positive (H_merged, W_merged), got {self.grid_hw!r}")
        if not self.bitrate_tier or not isinstance(self.bitrate_tier, str):
            raise ValueError("bitrate_tier must be a non-empty string")
        if not self.gate_params_hash or not isinstance(self.gate_params_hash, str):
            raise ValueError("gate_params_hash must be a non-empty string")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "vit_model_id": self.vit_model_id,
            "grid_hw": [int(self.grid_hw[0]), int(self.grid_hw[1])],
            "bitrate_tier": self.bitrate_tier,
            "gate_params_hash": self.gate_params_hash,
        }

    def cache_key_sha256(self) -> str:
        raw = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def cache_key_hash(self) -> str:
        """Short 16-char deterministic cache key hash for directory & manifest indexing."""
        return self.cache_key_sha256()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = self.canonical_payload()
        d["cache_key_hash"] = self.cache_key_hash()
        d["cache_key_sha256"] = self.cache_key_sha256()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheKeySpec":
        hw = data["grid_hw"]
        spec = cls(
            vit_model_id=str(data["vit_model_id"]),
            grid_hw=(int(hw[0]), int(hw[1])),
            bitrate_tier=str(data["bitrate_tier"]),
            gate_params_hash=str(data["gate_params_hash"]),
        )
        if "cache_key_hash" in data and data["cache_key_hash"] != spec.cache_key_hash():
            raise ValueError(
                f"cache_key_hash mismatch: manifest has {data['cache_key_hash']!r}, "
                f"computed {spec.cache_key_hash()!r}"
            )
        return spec


def compute_cache_key_hash(
    vit_model_id: str,
    grid_hw: tuple[int, int],
    bitrate_tier: str,
    gate_params_hash: str,
) -> str:
    """Convenience wrapper returning the 16-hex-char cache key hash."""
    return CacheKeySpec(
        vit_model_id=vit_model_id,
        grid_hw=grid_hw,
        bitrate_tier=bitrate_tier,
        gate_params_hash=gate_params_hash,
    ).cache_key_hash()


def resolve_bucket_cache_dir(
    cache_root: str | Path,
    bucket: str,
    cache_key_hash: str,
) -> Path:
    """Resolve physically isolated directory: <cache_root>/<trust_tier>/<bucket>/<cache_key_hash>."""
    tier = get_trust_tier(bucket)
    if not cache_key_hash or "/" in cache_key_hash or ".." in cache_key_hash:
        raise ValueError(f"Invalid cache_key_hash: {cache_key_hash!r}")
    out = Path(cache_root) / tier / bucket / cache_key_hash
    validate_bucket_path_isolation(out, bucket)
    return out


def validate_bucket_path_isolation(path: str | Path, bucket: str) -> None:
    """Ensure a path's directory components strictly match the bucket's trust tier."""
    tier = get_trust_tier(bucket)
    parts = Path(path).parts
    if tier == "clean":
        if "research_only" in parts:
            raise ValueError(
                f"Physical isolation violation: clean bucket {bucket!r} under research_only path {path}"
            )
        if "clean" not in parts:
            raise ValueError(
                f"Physical isolation violation: clean bucket {bucket!r} must reside under 'clean/' ({path})"
            )
    else:
        if "clean" in parts:
            raise ValueError(
                f"Physical isolation violation: research_only bucket {bucket!r} under clean path {path}"
            )
        if "research_only" not in parts:
            raise ValueError(
                f"Physical isolation violation: research_only bucket {bucket!r} must reside under "
                f"'research_only/' ({path})"
            )


@dataclass
class ThinkSpan:
    """Token index span [start, end) of a <think>...</think> block inside input_ids.

    ``start`` points to ``<think>``; ``end`` is exclusive (right after ``</think>``).
    ``content_start`` and ``content_end`` optionally delimit the inner reasoning tokens
    (between ``<think>`` and ``</think>``) for exact SFT-v1 empty-think replacement.
    ``is_s3_exempt`` MUST be True for S3 scheduled interruption steps so SFT-v1 think-drop
    never drops them.
    """

    start: int
    end: int
    step_idx: int = -1
    is_s3_exempt: bool = False
    content_start: int | None = None
    content_end: int | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid ThinkSpan bounds: start={self.start}, end={self.end}")
        if self.content_start is not None and self.content_end is not None:
            if not (self.start <= self.content_start <= self.content_end <= self.end):
                raise ValueError(
                    f"Invalid ThinkSpan content bounds: [{self.content_start}, {self.content_end}) "
                    f"not inside [{self.start}, {self.end})"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_any(cls, raw: "ThinkSpan | dict[str, Any] | Sequence[int]") -> "ThinkSpan":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            return cls(
                start=int(raw["start"]),
                end=int(raw["end"]),
                step_idx=int(raw.get("step_idx", -1)),
                is_s3_exempt=bool(raw.get("is_s3_exempt", False)),
                content_start=(
                    int(raw["content_start"]) if raw.get("content_start") is not None else None
                ),
                content_end=(
                    int(raw["content_end"]) if raw.get("content_end") is not None else None
                ),
            )
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            return cls(
                start=int(raw[0]),
                end=int(raw[1]),
                step_idx=int(raw[2]) if len(raw) >= 3 else -1,
                is_s3_exempt=bool(raw[3]) if len(raw) >= 4 else False,
            )
        raise TypeError(f"Unsupported ThinkSpan representation: {raw!r}")


@dataclass
class CacheSampleMeta:
    """JSONL metadata record for one cached sample."""

    sample_id: str
    bucket: str
    scenario_type: str
    is_s3_fork: bool
    think_spans: list[ThinkSpan] = field(default_factory=list)
    script_id: str = ""
    variant_id: str = ""
    trust_tier: str = ""
    shard_file: str = ""
    tensor_prefix: str = ""
    seq_len: int = 0
    n_vis_tokens: int = 0
    n_quads: int = 0
    d_llm: int = 0
    visual_token_id: int = VIDEO_TOKEN_ID
    s3_fork_token_indices: list[int] = field(default_factory=list)
    num_valid_tokens: int = 0
    sum_loss_weights: float = 0.0
    has_s3_downweighted_tokens: bool = False
    cache_key_hash: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected_tier = get_trust_tier(self.bucket)
        if not self.trust_tier:
            self.trust_tier = expected_tier
        elif self.trust_tier != expected_tier:
            raise ValueError(
                f"trust_tier mismatch for bucket {self.bucket!r}: "
                f"got {self.trust_tier!r}, expected {expected_tier!r}"
            )
        if self.visual_token_id not in (VIDEO_TOKEN_ID, IMAGE_TOKEN_ID):
            raise ValueError(
                f"visual_token_id must be VIDEO_TOKEN_ID ({VIDEO_TOKEN_ID}) or "
                f"IMAGE_TOKEN_ID ({IMAGE_TOKEN_ID}), got {self.visual_token_id}"
            )
        self.think_spans = [ThinkSpan.from_any(s) for s in self.think_spans]
        self.s3_fork_token_indices = [int(i) for i in self.s3_fork_token_indices]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["think_spans"] = [s.to_dict() for s in self.think_spans]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheSampleMeta":
        return cls(
            sample_id=str(data["sample_id"]),
            bucket=str(data["bucket"]),
            scenario_type=str(data["scenario_type"]),
            is_s3_fork=bool(data["is_s3_fork"]),
            think_spans=[ThinkSpan.from_any(s) for s in data.get("think_spans", [])],
            script_id=str(data.get("script_id", "")),
            variant_id=str(data.get("variant_id", "")),
            trust_tier=str(data.get("trust_tier", "")),
            shard_file=str(data.get("shard_file", "")),
            tensor_prefix=str(data.get("tensor_prefix", "")),
            seq_len=int(data.get("seq_len", 0)),
            n_vis_tokens=int(data.get("n_vis_tokens", 0)),
            n_quads=int(data.get("n_quads", 0)),
            d_llm=int(data.get("d_llm", 0)),
            visual_token_id=int(data.get("visual_token_id", VIDEO_TOKEN_ID)),
            s3_fork_token_indices=[int(i) for i in data.get("s3_fork_token_indices", [])],
            num_valid_tokens=int(data.get("num_valid_tokens", 0)),
            sum_loss_weights=float(data.get("sum_loss_weights", 0.0)),
            has_s3_downweighted_tokens=bool(data.get("has_s3_downweighted_tokens", False)),
            cache_key_hash=str(data.get("cache_key_hash", "")),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class CachedSample:
    """Complete in-memory representation of a cached sample (tensors + metadata).

    ``quad_coords`` contract:
    - For streaming samples (``visual_token_id == VIDEO_TOKEN_ID``): ``N_vis_tokens`` MUST be
      a multiple of 4 (1x4 horizontal raster quads) and ``quad_coords`` MUST have shape
      ``[N_vis_tokens // 4, 2]`` containing ``(h, w_start)`` with ``h >= 0``, ``w_start >= 0``,
      and ``w_start % 4 == 0``.
    - For static single-turn image samples (``visual_token_id == IMAGE_TOKEN_ID``):
      ``quad_coords`` has shape ``[N_vis_tokens // 4, 2]`` when 128x32-aligned (e.g., Bucket 3
      AgentNet), or ``[0, 2]`` for arbitrary-width Bucket 5 VQA images.
    """

    visual_embeds: torch.Tensor  # [N_vis_tokens, D_llm], bfloat16
    quad_coords: torch.Tensor  # [N_quads, 2], int32 (h, w_start)
    input_ids: torch.Tensor  # [L], int64
    position_ids: torch.Tensor  # [4, L], int64
    loss_weights: torch.Tensor  # [L], float32
    ple_input_ids: torch.Tensor  # [L], int64
    meta: CacheSampleMeta

    def validate(self, strict_s3_weights: bool = True) -> None:
        """Validate tensor shapes, dtypes, visual/PLE parity, quad contract, and S3 loss weights."""
        if self.visual_embeds.ndim != 2:
            raise ValueError(
                f"visual_embeds must be 2D [N_vis, D_llm], got {tuple(self.visual_embeds.shape)}"
            )
        if self.visual_embeds.dtype != torch.bfloat16:
            raise ValueError(
                f"visual_embeds must be torch.bfloat16, got {self.visual_embeds.dtype}"
            )
        if self.quad_coords.ndim != 2 or self.quad_coords.shape[1] != 2:
            raise ValueError(
                f"quad_coords must be [N_quads, 2], got {tuple(self.quad_coords.shape)}"
            )
        if self.quad_coords.dtype not in (torch.int16, torch.int32, torch.int64):
            raise ValueError(f"quad_coords must be integer tensor, got {self.quad_coords.dtype}")
        if self.input_ids.ndim != 1:
            raise ValueError(f"input_ids must be 1D [L], got {tuple(self.input_ids.shape)}")
        if self.input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"input_ids must be integer tensor, got {self.input_ids.dtype}")
        seq_len = int(self.input_ids.shape[0])
        if seq_len <= 0:
            raise ValueError("input_ids must be non-empty")
        if self.position_ids.shape != (4, seq_len):
            raise ValueError(
                f"position_ids must have shape (4, {seq_len}), got {tuple(self.position_ids.shape)}"
            )
        if self.loss_weights.shape != (seq_len,):
            raise ValueError(
                f"loss_weights must have shape ({seq_len},), got {tuple(self.loss_weights.shape)}"
            )
        if self.loss_weights.dtype != torch.float32:
            raise ValueError(
                f"loss_weights must be torch.float32, got {self.loss_weights.dtype}"
            )
        if not torch.isfinite(self.loss_weights).all():
            raise ValueError("loss_weights contains NaN or Inf")
        if float(self.loss_weights.min().item()) < -1e-6 or float(self.loss_weights.max().item()) > 1.0 + 1e-6:
            raise ValueError(
                f"loss_weights must lie in [0.0, 1.0], got range "
                f"[{float(self.loss_weights.min().item())}, {float(self.loss_weights.max().item())}]"
            )
        if self.ple_input_ids.shape != (seq_len,):
            raise ValueError(
                f"ple_input_ids must have shape ({seq_len},), got {tuple(self.ple_input_ids.shape)}"
            )
        if self.ple_input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"ple_input_ids must be integer tensor, got {self.ple_input_ids.dtype}"
            )

        # Visual placeholder parity & Bucket 3 / PLE token-ID isolation
        video_mask = self.input_ids == VIDEO_TOKEN_ID
        image_mask = self.input_ids == IMAGE_TOKEN_ID
        vis_mask = video_mask | image_mask
        n_video_slots = int(video_mask.sum().item())
        n_image_slots = int(image_mask.sum().item())
        n_vis_slots = n_video_slots + n_image_slots
        n_vis_embeds = int(self.visual_embeds.shape[0])
        if n_vis_slots != n_vis_embeds:
            raise ValueError(
                f"Visual placeholder count ({n_vis_slots}) != visual_embeds.shape[0] ({n_vis_embeds}) "
                f"for sample {self.meta.sample_id!r}"
            )

        if self.meta.bucket in (
            "bucket3_agentnet",
            "tier_b_os_atlas",
            "tier_b_os_atlas_extra_turns",
            "tier_b_jedi",
            "tier_b_uground_v1",
            "tier_b_uground_v1_hybrid",
            "tier_b_uground_v1_g3b_hybrid",
            "tier_b_deep_think_desktop",
            "ablation_b_unified_act",
        ):
            if self.meta.visual_token_id != IMAGE_TOKEN_ID:
                raise ValueError(
                    f"{self.meta.bucket} must use IMAGE_TOKEN_ID ({IMAGE_TOKEN_ID}), "
                    f"got {self.meta.visual_token_id}"
                )
            if n_video_slots > 0 or bool((self.ple_input_ids == VIDEO_TOKEN_ID).any().item()):
                raise ValueError(
                    f"{self.meta.bucket} must have zero VIDEO_TOKEN_ID slots (found {n_video_slots})"
                )

        allow_mixed_zoom = self.meta.bucket == "zoom_foveation_pack_v1" and self.meta.visual_token_id == VIDEO_TOKEN_ID

        if n_vis_slots > 0:
            if not torch.equal(
                self.ple_input_ids[vis_mask].to(torch.int64),
                self.input_ids[vis_mask].to(torch.int64),
            ):
                raise ValueError(
                    f"ple_input_ids visual slots must match input_ids ({VIDEO_TOKEN_ID} streaming / "
                    f"{IMAGE_TOKEN_ID} static) in sample {self.meta.sample_id!r}"
                )
            if self.meta.visual_token_id == VIDEO_TOKEN_ID and n_image_slots > 0 and not allow_mixed_zoom:
                raise ValueError(
                    f"Streaming sample {self.meta.sample_id!r} (VIDEO_TOKEN_ID) unexpectedly "
                    f"contains {n_image_slots} IMAGE_TOKEN_ID slots"
                )
            if self.meta.visual_token_id == IMAGE_TOKEN_ID and n_video_slots > 0:
                raise ValueError(
                    f"Static sample {self.meta.sample_id!r} (IMAGE_TOKEN_ID) unexpectedly "
                    f"contains {n_video_slots} VIDEO_TOKEN_ID slots"
                )

        # Enforce quad_coords contract
        n_quads = int(self.quad_coords.shape[0])
        if n_vis_embeds == 0:
            if n_quads != 0:
                raise ValueError(
                    f"quad_coords must be empty when N_vis_tokens == 0, got {n_quads}"
                )
        elif allow_mixed_zoom:
            # Streaming Option A zoom: Frame 0 uses 1x4 `<|video_pad|>` quads; Zoom crop uses `<|image_pad|>`.
            if n_video_slots % 4 != 0:
                raise ValueError(
                    f"Streaming zoom sample video slots must be multiple of 4, got {n_video_slots}"
                )
            valid_q = {n_video_slots // 4}
            if n_vis_embeds % 4 == 0:
                valid_q.add(n_vis_embeds // 4)
            if n_quads not in valid_q:
                raise ValueError(
                    f"Streaming zoom sample quad_coords.shape[0] ({n_quads}) not in {sorted(valid_q)} "
                    f"for sample {self.meta.sample_id!r}"
                )
        elif self.meta.visual_token_id == VIDEO_TOKEN_ID:
            if n_vis_embeds % 4 != 0:
                raise ValueError(
                    f"Streaming visual_embeds must contain 1x4 quads (N_vis_tokens % 4 == 0), "
                    f"got {n_vis_embeds}"
                )
            expected_quads = n_vis_embeds // 4
            if n_quads != expected_quads:
                raise ValueError(
                    f"Streaming sample quad_coords.shape[0] ({n_quads}) != N_vis_tokens // 4 "
                    f"({expected_quads}) in sample {self.meta.sample_id!r}"
                )
            if bool((self.quad_coords < 0).any().item()):
                raise ValueError("quad_coords must be non-negative (h >= 0, w_start >= 0)")
            if bool((self.quad_coords[:, 1] % 4 != 0).any().item()):
                raise ValueError("Streaming 1x4 quad w_start coordinates must be divisible by 4")
        else:
            # Static IMAGE_TOKEN_ID sample: allow [N_vis // 4, 2] (128x32-aligned) or [0, 2]
            valid_quad_counts = {0}
            if n_vis_embeds % 4 == 0:
                valid_quad_counts.add(n_vis_embeds // 4)
            if n_quads not in valid_quad_counts:
                raise ValueError(
                    f"Static IMAGE_TOKEN_ID sample quad_coords.shape[0] must be in "
                    f"{sorted(valid_quad_counts)}, got {n_quads}"
                )

        # Validate think spans are within sequence bounds
        for span in self.meta.think_spans:
            if span.end > seq_len:
                raise ValueError(
                    f"ThinkSpan [{span.start}, {span.end}) exceeds seq_len={seq_len} "
                    f"in sample {self.meta.sample_id!r}"
                )

        # Strict S3 0.20 single-fork-token enforcement (blueprint §6.1)
        if strict_s3_weights:
            fork_indices = sorted(set(self.meta.s3_fork_token_indices))
            if len(fork_indices) != len(self.meta.s3_fork_token_indices):
                raise ValueError(
                    f"Duplicate indices in s3_fork_token_indices for sample {self.meta.sample_id!r}"
                )
            if self.meta.is_s3_fork != (len(fork_indices) > 0):
                raise ValueError(
                    f"Inconsistent S3 metadata in sample {self.meta.sample_id!r}: "
                    f"is_s3_fork={self.meta.is_s3_fork}, s3_fork_token_indices={fork_indices}"
                )
            for idx in fork_indices:
                if idx < 0 or idx >= seq_len:
                    raise ValueError(
                        f"s3_fork_token_index {idx} out of bounds [0, {seq_len}) "
                        f"for sample {self.meta.sample_id!r}"
                    )
                w = float(self.loss_weights[idx].item())
                if not math.isclose(w, S3_FORK_LOSS_WEIGHT, abs_tol=1e-4):
                    raise ValueError(
                        f"S3 fork token at index {idx} must have loss_weight={S3_FORK_LOSS_WEIGHT}, "
                        f"got {w}"
                    )
            for a, b in zip(fork_indices, fork_indices[1:]):
                if b == a + 1:
                    raise ValueError(
                        f"Adjacent S3 fork token indices ({a}, {b}) in sample {self.meta.sample_id!r}: "
                        f"0.20 weight applies ONLY to the 1st fork token, post-fork tokens must be 1.0"
                    )

            downweighted_indices = (
                torch.nonzero(
                    (self.loss_weights > 1e-6) & (self.loss_weights < 1.0 - 1e-4),
                    as_tuple=False,
                )
                .squeeze(-1)
                .tolist()
            )
            if set(downweighted_indices) != set(fork_indices):
                raise ValueError(
                    f"Downweighted tokens (0 < w < 1) {downweighted_indices} do not exactly match "
                    f"s3_fork_token_indices {fork_indices} in sample {self.meta.sample_id!r}: "
                    f"all post-fork and non-fork supervised tokens must have weight 1.0"
                )

        # N1 + Blocker-B Hard Invariants (blueprint §4.3 / Fable 5.2 audit #539):
        # 1. End-of-turn protocol tokens (<|wait|=248083, <|sleep|=248084, <|/act|=248080, <|/say|=248078)
        #    IMMEDIATELY exit a micro-turn at inference! Therefore ANY supervised end-of-turn token
        #    (loss_weights[i] > 0) MUST be immediately followed by an unsupervised environment token
        #    (loss_weights[i + 1] == 0.0) or end-of-sequence — NEVER by another supervised decision!
        # 2. Supervised <|wait|>/<|sleep|> (248083/248084) MUST NOT be immediately followed by <think>
        #    (248068), even when <think> is masked (0.0) as in S3 mid-think splices!
        if seq_len >= 2:
            # Static chat turn stop tokens (<|im_end|>, <|endoftext|>) may legally carry loss=1.0
            # immediately after <|/act|>/<|/say|> in static multi-turn chat/zoom samples.
            chat_eos_next = (
                (self.input_ids[1:] == 248046)
                | (self.input_ids[1:] == 151645)
                | (self.input_ids[1:] == 151643)
                | (self.input_ids[1:] == 248044)
            )
            eot_mask = (
                (self.input_ids[:-1] == 248083)
                | (self.input_ids[:-1] == 248084)
                | (self.input_ids[:-1] == 248080)
                | (self.input_ids[:-1] == 248078)
            ) & (self.loss_weights[:-1] > 0.0)
            # Allow ONLY `<|/say|> -> <think>` (248078 -> 248068) or `<|/say|> -> <|sleep|>`
            # (248078 -> 248084) for zero-delay preemptible say+think / say+sleep micro-boundaries
            # (#74/#80/#82 consensus). `<|/say|> -> <|wait|>/<|say|>/<|act|>/<note>` and
            # `<|wait|>/<|sleep|>/<|/act|> -> ANY supervised token` remain strictly forbidden!
            allowed_post_say = (self.input_ids[:-1] == 248078) & (
                (self.input_ids[1:] == 248068) | (self.input_ids[1:] == 248084)
            )
            bad_next = eot_mask & (self.loss_weights[1:] > 0.0) & (~chat_eos_next) & (~allowed_post_say)
            if bool(bad_next.any().item()):
                bad_pos = int(torch.nonzero(bad_next, as_tuple=False)[0].item())
                raise ValueError(
                    f"N1/EOT invariant violated in sample {self.meta.sample_id!r}: supervised "
                    f"end-of-turn token (id={int(self.input_ids[bad_pos].item())}) at index "
                    f"{bad_pos} is immediately followed by supervised token id="
                    f"{int(self.input_ids[bad_pos + 1].item())} (loss_weight="
                    f"{float(self.loss_weights[bad_pos + 1].item()):.3f}). "
                    f"At most one decision per tick is allowed!"
                )
            wait_sleep_mask = (
                ((self.input_ids[:-1] == 248083) | (self.input_ids[:-1] == 248084))
                & (self.loss_weights[:-1] > 0.0)
            )
            bad_think_after_wait = wait_sleep_mask & (self.input_ids[1:] == 248068)
            if bool(bad_think_after_wait.any().item()):
                bad_pos = int(torch.nonzero(bad_think_after_wait, as_tuple=False)[0].item())
                raise ValueError(
                    f"N1 wait->think invariant violated in sample {self.meta.sample_id!r}: "
                    f"supervised <|wait|>/<|sleep|> at index {bad_pos} is immediately followed "
                    f"by <think> (248068)!"
                )

        # Sync computed metadata stats
        self.meta.seq_len = seq_len
        self.meta.n_vis_tokens = n_vis_embeds
        self.meta.n_quads = n_quads
        self.meta.d_llm = int(self.visual_embeds.shape[1])
        self.meta.num_valid_tokens = int((self.loss_weights > 0.0).sum().item())
        self.meta.sum_loss_weights = float(self.loss_weights.sum().item())
        downweighted_mask = (self.loss_weights > 0.0) & (self.loss_weights < 0.999)
        self.meta.has_s3_downweighted_tokens = bool(
            self.meta.is_s3_fork or downweighted_mask.any().item()
        )

    def nbytes(self) -> int:
        return (
            self.visual_embeds.numel() * self.visual_embeds.element_size()
            + self.quad_coords.numel() * self.quad_coords.element_size()
            + self.input_ids.numel() * self.input_ids.element_size()
            + self.position_ids.numel() * self.position_ids.element_size()
            + self.loss_weights.numel() * self.loss_weights.element_size()
            + self.ple_input_ids.numel() * self.ple_input_ids.element_size()
        )


@dataclass
class ShardInfo:
    """Summary of one safetensors + JSONL shard pair."""

    shard_file: str
    index_file: str
    num_samples: int
    num_tokens: int
    num_valid_tokens: int
    num_s3_samples: int
    size_bytes: int


@dataclass
class CacheShardManifest:
    """Directory-level manifest.json describing all shards for one bucket + cache_key."""

    schema_version: str
    bucket: str
    trust_tier: TrustTier
    cache_key: CacheKeySpec
    shards: list[ShardInfo] = field(default_factory=list)
    total_samples: int = 0
    total_tokens: int = 0
    total_valid_tokens: int = 0
    total_s3_samples: int = 0
    d_llm: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bucket": self.bucket,
            "trust_tier": self.trust_tier,
            "cache_key": self.cache_key.to_dict(),
            "shards": [asdict(s) for s in self.shards],
            "total_samples": self.total_samples,
            "total_tokens": self.total_tokens,
            "total_valid_tokens": self.total_valid_tokens,
            "total_s3_samples": self.total_s3_samples,
            "d_llm": self.d_llm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheShardManifest":
        bucket = str(data["bucket"])
        tier = get_trust_tier(bucket)
        if data.get("trust_tier") != tier:
            raise ValueError(
                f"Manifest trust_tier {data.get('trust_tier')!r} does not match bucket {bucket!r} ({tier!r})"
            )
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            bucket=bucket,
            trust_tier=tier,
            cache_key=CacheKeySpec.from_dict(data["cache_key"]),
            shards=[ShardInfo(**s) for s in data.get("shards", [])],
            total_samples=int(data.get("total_samples", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            total_valid_tokens=int(data.get("total_valid_tokens", 0)),
            total_s3_samples=int(data.get("total_s3_samples", 0)),
            d_llm=int(data.get("d_llm", 0)),
        )


def validate_manifest_isolation(
    manifests: CacheShardManifest | Sequence[CacheShardManifest],
    allow_research_only: bool = False,
) -> None:
    """Enforce clean vs research_only policy across one or more cache manifests."""
    items = [manifests] if isinstance(manifests, CacheShardManifest) else list(manifests)
    for m in items:
        expected_tier = get_trust_tier(m.bucket)
        if m.trust_tier != expected_tier:
            raise ValueError(
                f"Manifest trust_tier mismatch for {m.bucket!r}: {m.trust_tier!r} vs {expected_tier!r}"
            )
        if not allow_research_only and m.trust_tier == "research_only":
            raise ValueError(
                f"Commercial-clean policy violation: research_only bucket {m.bucket!r} "
                f"is forbidden when allow_research_only=False"
            )


class CacheShardWriter:
    """Writes CachedSample records into sharded .safetensors + .jsonl files with bucket isolation."""

    def __init__(
        self,
        cache_root: str | Path,
        bucket: str,
        cache_key: CacheKeySpec,
        max_shard_bytes: int = 512 * 1024 * 1024,
        max_samples_per_shard: int = 2048,
        shard_prefix: str = "shard",
    ) -> None:
        self.bucket = bucket
        self.trust_tier: TrustTier = get_trust_tier(bucket)
        self.cache_key = cache_key
        self.cache_key_hash = cache_key.cache_key_hash()
        self.output_dir = resolve_bucket_cache_dir(cache_root, bucket, self.cache_key_hash)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self.max_samples_per_shard = int(max_samples_per_shard)
        self.shard_prefix = shard_prefix

        self._shard_idx = 0
        self._buf_tensors: dict[str, torch.Tensor] = {}
        self._buf_metas: list[CacheSampleMeta] = []
        self._buf_bytes = 0
        self._shards: list[ShardInfo] = []
        self._d_llm = 0
        self._closed = False

    def add(self, sample: CachedSample) -> None:
        if self._closed:
            raise RuntimeError("Cannot add samples to a closed CacheShardWriter")
        if sample.meta.bucket != self.bucket:
            raise ValueError(
                f"Sample bucket {sample.meta.bucket!r} != writer bucket {self.bucket!r} "
                f"(cross-bucket writes are forbidden)"
            )
        sample.validate()

        if self._d_llm == 0:
            self._d_llm = sample.meta.d_llm
        elif sample.meta.d_llm != self._d_llm:
            raise ValueError(
                f"Inconsistent d_llm: writer has {self._d_llm}, sample has {sample.meta.d_llm}"
            )

        sample_bytes = sample.nbytes()
        if self._buf_metas and (
            self._buf_bytes + sample_bytes > self.max_shard_bytes
            or len(self._buf_metas) >= self.max_samples_per_shard
        ):
            self.flush_shard()

        local_idx = len(self._buf_metas)
        prefix = f"s{local_idx:06d}"
        shard_file = f"{self.shard_prefix}_{self._shard_idx:06d}.safetensors"

        self._buf_tensors[f"{prefix}.visual_embeds"] = sample.visual_embeds.detach().to(
            device="cpu", dtype=torch.bfloat16
        ).contiguous()
        self._buf_tensors[f"{prefix}.quad_coords"] = sample.quad_coords.detach().to(
            device="cpu", dtype=torch.int32
        ).contiguous()
        self._buf_tensors[f"{prefix}.input_ids"] = sample.input_ids.detach().to(
            device="cpu", dtype=torch.int64
        ).contiguous()
        self._buf_tensors[f"{prefix}.position_ids"] = sample.position_ids.detach().to(
            device="cpu", dtype=torch.int64
        ).contiguous()
        self._buf_tensors[f"{prefix}.loss_weights"] = sample.loss_weights.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        self._buf_tensors[f"{prefix}.ple_input_ids"] = sample.ple_input_ids.detach().to(
            device="cpu", dtype=torch.int64
        ).contiguous()

        sample.meta.shard_file = shard_file
        sample.meta.tensor_prefix = prefix
        sample.meta.cache_key_hash = self.cache_key_hash
        self._buf_metas.append(sample.meta)
        self._buf_bytes += sample_bytes

    def flush_shard(self) -> ShardInfo | None:
        if not self._buf_metas:
            return None
        shard_file = f"{self.shard_prefix}_{self._shard_idx:06d}.safetensors"
        index_file = f"{self.shard_prefix}_{self._shard_idx:06d}.jsonl"
        shard_path = self.output_dir / shard_file
        index_path = self.output_dir / index_file

        shard_bytes = save_safetensors_bytes(
            self._buf_tensors,
            metadata={
                "schema_version": SCHEMA_VERSION,
                "bucket": self.bucket,
                "trust_tier": self.trust_tier,
                "cache_key_hash": self.cache_key_hash,
            },
        )
        # Sequential single-pass write (works cleanly on fuse.ossfs2 where Rust mmap/ftruncate fails!)
        tmp_shard = self.output_dir / f".{shard_file}.tmp"
        try:
            with open(tmp_shard, "wb") as f:
                f.write(shard_bytes)
            os.replace(tmp_shard, shard_path)
        except OSError:
            if tmp_shard.exists():
                try:
                    tmp_shard.unlink()
                except OSError:
                    pass
            with open(shard_path, "wb") as f:
                f.write(shard_bytes)

        index_payload = "".join(
            json.dumps(meta.to_dict(), ensure_ascii=False) + "\n"
            for meta in self._buf_metas
        ).encode("utf-8")
        tmp_index = self.output_dir / f".{index_file}.tmp"
        try:
            with open(tmp_index, "wb") as f:
                f.write(index_payload)
            os.replace(tmp_index, index_path)
        except OSError:
            if tmp_index.exists():
                try:
                    tmp_index.unlink()
                except OSError:
                    pass
            with open(index_path, "wb") as f:
                f.write(index_payload)

        info = ShardInfo(
            shard_file=shard_file,
            index_file=index_file,
            num_samples=len(self._buf_metas),
            num_tokens=sum(m.seq_len for m in self._buf_metas),
            num_valid_tokens=sum(m.num_valid_tokens for m in self._buf_metas),
            num_s3_samples=sum(1 for m in self._buf_metas if m.has_s3_downweighted_tokens),
            size_bytes=shard_path.stat().st_size,
        )
        self._shards.append(info)
        self._shard_idx += 1
        self._buf_tensors.clear()
        self._buf_metas.clear()
        self._buf_bytes = 0
        return info

    def close(self) -> CacheShardManifest:
        if not self._closed:
            self.flush_shard()
            manifest = CacheShardManifest(
                schema_version=SCHEMA_VERSION,
                bucket=self.bucket,
                trust_tier=self.trust_tier,
                cache_key=self.cache_key,
                shards=list(self._shards),
                total_samples=sum(s.num_samples for s in self._shards),
                total_tokens=sum(s.num_tokens for s in self._shards),
                total_valid_tokens=sum(s.num_valid_tokens for s in self._shards),
                total_s3_samples=sum(s.num_s3_samples for s in self._shards),
                d_llm=self._d_llm,
            )
            manifest_path = self.output_dir / "manifest.json"
            tmp_manifest = self.output_dir / ".manifest.json.tmp"
            with open(tmp_manifest, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_manifest, manifest_path)
            self._closed = True
            self._manifest = manifest
        return self._manifest

    def __enter__(self) -> "CacheShardWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.close()


class CacheShardReader:
    """Random-access reader over one or more physically isolated cache directories.

    Supports O(1) metadata inspection (for packing and mixed-batch sampling) and lazy
    bounded-LRU safetensors handle caching for low file-descriptor footprint.
    """

    def __init__(
        self,
        cache_dirs: str | Path | Sequence[str | Path],
        *,
        allow_research_only: bool = False,
        expected_vit_model_id: str | None = None,
        expected_cache_key_hash: str | None = None,
        max_open_shards: int = 32,
    ) -> None:
        if isinstance(cache_dirs, (str, Path)):
            dirs = [Path(cache_dirs)]
        else:
            dirs = [Path(d) for d in cache_dirs]
        if not dirs:
            raise ValueError("cache_dirs must be non-empty")

        self.allow_research_only = allow_research_only
        self.max_open_shards = max(1, int(max_open_shards))
        self.manifests: list[CacheShardManifest] = []
        self._records: list[tuple[Path, CacheSampleMeta]] = []
        self._handle_cache: OrderedDict[Path, Any] = OrderedDict()

        dir_load_cache: dict[Path, tuple[CacheShardManifest, list[tuple[Path, CacheSampleMeta]]]] = {}
        for d in dirs:
            if d in dir_load_cache:
                manifest, cached_recs = dir_load_cache[d]
                self.manifests.append(manifest)
                self._records.extend(cached_recs)
                continue
            manifest_path = d / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing cache manifest: {manifest_path}")
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = CacheShardManifest.from_dict(json.load(f))
            validate_bucket_path_isolation(d, manifest.bucket)
            validate_manifest_isolation(manifest, allow_research_only=allow_research_only)

            if expected_vit_model_id is not None and manifest.cache_key.vit_model_id != expected_vit_model_id:
                raise ValueError(
                    f"ViT model mismatch in {d}: got {manifest.cache_key.vit_model_id!r}, "
                    f"expected {expected_vit_model_id!r}"
                )
            if (
                expected_cache_key_hash is not None
                and manifest.cache_key.cache_key_hash() != expected_cache_key_hash
            ):
                raise ValueError(
                    f"cache_key_hash mismatch in {d}: got {manifest.cache_key.cache_key_hash()!r}, "
                    f"expected {expected_cache_key_hash!r}"
                )
            if self.manifests and manifest.d_llm != self.manifests[0].d_llm:
                raise ValueError(
                    f"d_llm mismatch in {d}: got {manifest.d_llm}, expected {self.manifests[0].d_llm}"
                )

            self.manifests.append(manifest)

            def _load_shard_index(shard: ShardInfo) -> list[tuple[Path, CacheSampleMeta]]:
                idx_path = d / shard.index_file
                recs: list[tuple[Path, CacheSampleMeta]] = []
                with open(idx_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        meta = CacheSampleMeta.from_dict(json.loads(line))
                        if meta.bucket != manifest.bucket:
                            raise ValueError(
                                f"Sample bucket {meta.bucket!r} != manifest bucket {manifest.bucket!r}"
                            )
                        recs.append((d, meta))
                return recs

            dir_recs: list[tuple[Path, CacheSampleMeta]] = []
            if len(manifest.shards) > 8:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(16, len(manifest.shards))) as pool:
                    for recs in pool.map(_load_shard_index, manifest.shards):
                        dir_recs.extend(recs)
            else:
                for shard in manifest.shards:
                    dir_recs.extend(_load_shard_index(shard))
            dir_load_cache[d] = (manifest, dir_recs)
            self._records.extend(dir_recs)

    def __len__(self) -> int:
        return len(self._records)

    def get_meta(self, index: int) -> CacheSampleMeta:
        return self._records[index][1]

    def iter_metas(self) -> Iterator[CacheSampleMeta]:
        for _, meta in self._records:
            yield meta

    def _get_handle(self, shard_path: Path) -> Any:
        handle = self._handle_cache.get(shard_path)
        if handle is not None:
            self._handle_cache.move_to_end(shard_path)
            return handle
        handle = safe_open(str(shard_path), framework="pt", device="cpu")
        self._handle_cache[shard_path] = handle
        if len(self._handle_cache) > self.max_open_shards:
            self._handle_cache.popitem(last=False)
        return handle

    def get_ids_and_weights(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, CacheSampleMeta]:
        """Load ONLY 1D `input_ids` + `loss_weights` + metadata without reading `visual_embeds`."""
        base_dir, meta = self._records[index]
        shard_path = base_dir / meta.shard_file
        handle = self._get_handle(shard_path)
        p = meta.tensor_prefix
        return (
            handle.get_tensor(f"{p}.input_ids"),
            handle.get_tensor(f"{p}.loss_weights"),
            meta,
        )

    def __getitem__(self, index: int) -> CachedSample:
        base_dir, meta = self._records[index]
        shard_path = base_dir / meta.shard_file
        handle = self._get_handle(shard_path)
        p = meta.tensor_prefix
        return CachedSample(
            visual_embeds=handle.get_tensor(f"{p}.visual_embeds"),
            quad_coords=handle.get_tensor(f"{p}.quad_coords"),
            input_ids=handle.get_tensor(f"{p}.input_ids"),
            position_ids=handle.get_tensor(f"{p}.position_ids"),
            loss_weights=handle.get_tensor(f"{p}.loss_weights"),
            ple_input_ids=handle.get_tensor(f"{p}.ple_input_ids"),
            meta=meta,
        )

    def close(self) -> None:
        self._handle_cache.clear()


@dataclass
class TrainingMixEntry:
    """One bucket cache directory entry in a top-level training mix manifest."""

    bucket: str
    trust_tier: TrustTier
    cache_dir: str
    target_weight: float
    cache_key_hash: str
    vit_model_id: str
    loss_weight_scale: float = 1.0


def write_training_manifest(
    output_path: str | Path,
    entries: Sequence[TrainingMixEntry],
    *,
    allow_research_only: bool = False,
    name: str = "batch0",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a top-level training mix manifest after validating physical bucket isolation."""
    for entry in entries:
        tier = get_trust_tier(entry.bucket)
        if entry.trust_tier != tier:
            raise ValueError(f"Trust tier mismatch for {entry.bucket!r}: {entry.trust_tier!r} != {tier!r}")
        validate_bucket_path_isolation(entry.cache_dir, entry.bucket)
        if not allow_research_only and tier == "research_only":
            raise ValueError(
                f"Cannot include research_only bucket {entry.bucket!r} in a clean training manifest"
            )
        if entry.target_weight < 0.0:
            raise ValueError(f"Negative target_weight for {entry.bucket!r}: {entry.target_weight}")
        if entry.loss_weight_scale <= 0.0:
            raise ValueError(
                f"loss_weight_scale must be > 0 for {entry.bucket!r}, got {entry.loss_weight_scale}"
            )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "allow_research_only": bool(allow_research_only),
        "entries": [asdict(e) for e in entries],
        "metadata": dict(metadata or {}),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out)
    return payload


def load_training_manifest(
    manifest_path: str | Path,
    *,
    allow_research_only: bool | None = None,
) -> dict[str, Any]:
    """Load and validate a top-level training mix manifest."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    policy = (
        bool(data.get("allow_research_only", False))
        if allow_research_only is None
        else bool(allow_research_only)
    )
    entries = [TrainingMixEntry(**e) for e in data.get("entries", [])]
    for e in entries:
        tier = get_trust_tier(e.bucket)
        if e.trust_tier != tier:
            raise ValueError(
                f"Manifest {manifest_path} trust_tier mismatch for {e.bucket!r}: "
                f"{e.trust_tier!r} != {tier!r}"
            )
        validate_bucket_path_isolation(e.cache_dir, e.bucket)
        if not policy and tier == "research_only":
            raise ValueError(
                f"Manifest {manifest_path} contains research_only bucket {e.bucket!r} "
                f"under allow_research_only=False"
            )
    return data
