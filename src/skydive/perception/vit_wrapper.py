"""Frozen original ViT wrapper enforcing static-pair `[I_t, I_t]` full-frame encoding.

Blueprint §1.1, §3 #1, §4.1:
- Always runs the 100% frozen original Qwen3.5 / Qwen4 ViT over the FULL frame static pair `[I_t, I_t]`.
- Preserves global receptive field and `48x48` align_corners=True absolute position embeddings.
- Returns merged feature grid `[H_merged, W_merged, D_llm]` in row-major raster order.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from skydive.perception.resize import (
    MERGE_SIZE,
    PATCH_SIZE,
    TEMPORAL_PATCH_SIZE,
    ResizePreset,
    build_static_pair_patches,
    preprocess_frame,
)

FrameLike = Union[Image.Image, np.ndarray, torch.Tensor]


def _extract_visual_tensor(output: Any) -> torch.Tensor:
    """Normalize visual encoder outputs across transformers versions (Tensor / tuple / ModelOutput)."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state
    raise TypeError(f"Unsupported visual encoder output type: {type(output)}")


class FrozenStaticPairViT:
    """Frozen full-frame static-pair `[I_t, I_t]` ViT encoder returning `[H_merged, W_merged, D_llm]`."""

    def __init__(
        self,
        visual_module: nn.Module,
        model_id: str,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        patch_size: int = PATCH_SIZE,
        temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
        merge_size: int = MERGE_SIZE,
    ) -> None:
        self.visual = visual_module
        self.model_id = model_id
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size

        # Hard freeze: ViT weights are NEVER updated.
        self.visual.eval()
        for param in self.visual.parameters():
            param.requires_grad_(False)

        first_param = next(self.visual.parameters(), None)
        if device is None:
            self.device = first_param.device if first_param is not None else torch.device("cpu")
        else:
            self.device = device
        if dtype is None:
            self.dtype = first_param.dtype if first_param is not None else torch.float32
        else:
            self.dtype = dtype

    @classmethod
    def from_pretrained_model(cls, model: nn.Module, model_id: str) -> "FrozenStaticPairViT":
        """Wrap `model.visual` (or `model.model.visual`) from a loaded Qwen3.5 / Qwen4 model."""
        visual = getattr(model, "visual", None)
        if visual is None and hasattr(model, "model"):
            visual = getattr(model.model, "visual", None)
        if visual is None:
            raise AttributeError(f"Model {type(model)} has no `.visual` attribute")
        return cls(visual_module=visual, model_id=model_id)

    @torch.inference_mode()
    def encode_frame(
        self,
        frame: FrameLike,
        preset: ResizePreset = "default",
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Encode a single RGB frame via static pair `[I_t, I_t]` -> `[H_merged, W_merged, D_llm]`."""
        frame_chw, (h_merged, w_merged) = preprocess_frame(
            frame,
            preset=preset,
            target_size=target_size,
            device=self.device,
            dtype=self.dtype,
        )
        pixel_values, grid_thw = build_static_pair_patches(
            frame_chw,
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            merge_size=self.merge_size,
        )
        raw_out = self.visual(pixel_values, grid_thw=grid_thw)
        embeds = _extract_visual_tensor(raw_out)
        expected_tokens = h_merged * w_merged
        if embeds.shape[0] != expected_tokens:
            raise RuntimeError(
                f"ViT returned {embeds.shape[0]} merged tokens, expected {expected_tokens} "
                f"for grid ({h_merged}, {w_merged})"
            )
        return embeds.reshape(h_merged, w_merged, -1)

    @torch.inference_mode()
    def encode_batch(
        self,
        frames: Sequence[FrameLike],
        preset: ResizePreset = "default",
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Batch-encode same-grid frames via static pairs -> `[B, H_merged, W_merged, D_llm]`."""
        if not frames:
            raise ValueError("frames must be non-empty")

        pv_list: List[torch.Tensor] = []
        thw_list: List[torch.Tensor] = []
        grid_hw: Optional[Tuple[int, int]] = None

        for frame in frames:
            frame_chw, curr_grid = preprocess_frame(
                frame,
                preset=preset,
                target_size=target_size,
                device=self.device,
                dtype=self.dtype,
            )
            if grid_hw is None:
                grid_hw = curr_grid
            elif curr_grid != grid_hw:
                raise ValueError(
                    f"All frames in encode_batch must share merged grid {grid_hw}, got {curr_grid}; "
                    "pass an explicit target_size."
                )
            pv, thw = build_static_pair_patches(
                frame_chw,
                patch_size=self.patch_size,
                temporal_patch_size=self.temporal_patch_size,
                merge_size=self.merge_size,
            )
            pv_list.append(pv)
            thw_list.append(thw)

        assert grid_hw is not None
        h_merged, w_merged = grid_hw
        pixel_values = torch.cat(pv_list, dim=0)
        grid_thw = torch.cat(thw_list, dim=0)
        raw_out = self.visual(pixel_values, grid_thw=grid_thw)
        embeds = _extract_visual_tensor(raw_out)
        return embeds.reshape(len(frames), h_merged, w_merged, -1)


class MockVisualEncoder(nn.Module):
    """Lightweight deterministic mock matching Qwen3.5/Qwen4 `visual(pixel_values, grid_thw)` for CPU tests."""

    def __init__(self, hidden_size: int = 64, patch_dim: int = 3 * 2 * 16 * 16, merge_size: int = 2) -> None:
        super().__init__()
        self.merge_size = merge_size
        self.hidden_size = hidden_size
        self.proj = nn.Linear(patch_dim * merge_size * merge_size, hidden_size, bias=False)
        gen = torch.Generator().manual_seed(42)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen) * 0.02)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        group = self.merge_size * self.merge_size
        n_merged = pixel_values.shape[0] // group
        merged = pixel_values.reshape(n_merged, -1)
        return self.proj(merged)
