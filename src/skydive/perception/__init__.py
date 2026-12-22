"""Public API for Skydive perception layer (128x32 resize, static-pair ViT, dual-key belief gate).

Uses PEP 562 lazy attribute loading so importing torch-free helpers such as
``skydive.perception.resize.smart_resize_128x32`` never eagerly imports ``torch``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Tuple

from skydive.perception.resize import (
    MERGE_SIZE,
    MERGED_PATCH_PIXELS,
    PATCH_SIZE,
    QUAD_WIDTH_PIXELS,
    QWEN_IMAGE_MEAN,
    QWEN_IMAGE_STD,
    TEMPORAL_PATCH_SIZE,
    ResizePreset,
    build_static_pair_patches,
    merged_grid_hw,
    preprocess_frame,
    smart_resize_128x32,
)

if TYPE_CHECKING:
    from skydive.perception.gate import (
        DualKeyBeliefGate,
        DualKeyGateConfig,
        GateDecision,
        detect_checkpoint_corner_anchors,
    )
    from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DualKeyBeliefGate": ("skydive.perception.gate", "DualKeyBeliefGate"),
    "DualKeyGateConfig": ("skydive.perception.gate", "DualKeyGateConfig"),
    "GateDecision": ("skydive.perception.gate", "GateDecision"),
    "detect_checkpoint_corner_anchors": ("skydive.perception.gate", "detect_checkpoint_corner_anchors"),
    "FrozenStaticPairViT": ("skydive.perception.vit_wrapper", "FrozenStaticPairViT"),
    "MockVisualEncoder": ("skydive.perception.vit_wrapper", "MockVisualEncoder"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__))


__all__ = [
    "DualKeyBeliefGate",
    "DualKeyGateConfig",
    "FrozenStaticPairViT",
    "GateDecision",
    "MERGE_SIZE",
    "MERGED_PATCH_PIXELS",
    "MockVisualEncoder",
    "PATCH_SIZE",
    "QUAD_WIDTH_PIXELS",
    "QWEN_IMAGE_MEAN",
    "QWEN_IMAGE_STD",
    "ResizePreset",
    "TEMPORAL_PATCH_SIZE",
    "build_static_pair_patches",
    "detect_checkpoint_corner_anchors",
    "merged_grid_hw",
    "preprocess_frame",
    "smart_resize_128x32",
]
