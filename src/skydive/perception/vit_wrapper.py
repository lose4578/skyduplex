"""Frozen original ViT wrapper enforcing static-pair `[I_t, I_t]` full-frame encoding.

Blueprint §1.1, §3 #1, §4.1:
- Always runs the 100% frozen original Qwen3.5 / Qwen4 ViT over the FULL frame static pair `[I_t, I_t]`.
- Preserves global receptive field and `48x48` align_corners=True absolute position embeddings.
- Returns merged feature grid `[H_merged, W_merged, D_llm]` in row-major raster order.
"""

from __future__ import annotations

from pathlib import Path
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


def _frame_to_uint8_hwc(frame: FrameLike) -> np.ndarray:
    """Convert any supported RGB `FrameLike` into an exact `[H, W, 3]` uint8 array for pixel pre-gating."""
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
            t = t.permute(1, 2, 0)
        arr = t.numpy()
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(np.rint(arr * 255.0 if arr.max() <= 1.0 else arr), 0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        return np.ascontiguousarray(arr)
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(np.rint(arr * 255.0 if arr.max() <= 1.0 else arr), 0, 255).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


class FrozenStaticPairViT:
    """Frozen full-frame static-pair `[I_t, I_t]` ViT encoder returning `[H_merged, W_merged, D_llm]`.

    Optionally supports a zero-retrain conservative inference-only static-frame pixel pre-gate
    (`pixel_pregate_max_diff > 0`, default `0` = disabled in extraction): before invoking the ViT,
    if the incoming frame has identical dimensions and `max(|I_t - I_last_vit|) <= threshold`,
    reuses `last_vit_embeds` directly without running a ViT forward pass.
    """

    def __init__(
        self,
        visual_module: nn.Module,
        model_id: str,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        patch_size: int = PATCH_SIZE,
        temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
        merge_size: int = MERGE_SIZE,
        pixel_pregate_max_diff: int = 0,
    ) -> None:
        self.visual = visual_module
        self.model_id = model_id
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.pixel_pregate_max_diff = int(pixel_pregate_max_diff)
        self._last_pregate_img: Optional[np.ndarray] = None
        self._last_pregate_key: Optional[Tuple[Tuple[int, ...], ResizePreset, Optional[Tuple[int, int]]]] = None
        self._last_pregate_embeds: Optional[torch.Tensor] = None
        self.pregate_calls: int = 0
        self.pregate_hits: int = 0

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

    def reset_pregate(self) -> None:
        """Clear cached static-frame pre-gate state (call on session start / reset)."""
        self._last_pregate_img = None
        self._last_pregate_key = None
        self._last_pregate_embeds = None
        self.pregate_calls = 0
        self.pregate_hits = 0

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
        pixel_pregate_max_diff: Optional[int] = None,
    ) -> torch.Tensor:
        """Encode a single RGB frame via static pair `[I_t, I_t]` -> `[H_merged, W_merged, D_llm]`.

        When `pixel_pregate_max_diff > 0` (either per-call or set on the wrapper), performs an exact
        `L_inf` uint8 pixel check against the last ViT-encoded frame and skips the ViT forward pass
        iff dimensions match and `max(|I_t - I_last_vit|) <= threshold`.
        """
        thresh = (
            int(pixel_pregate_max_diff)
            if pixel_pregate_max_diff is not None
            else self.pixel_pregate_max_diff
        )
        arr_u8: Optional[np.ndarray] = None
        pg_key: Optional[Tuple[Tuple[int, ...], ResizePreset, Optional[Tuple[int, int]]]] = None
        if thresh > 0:
            from skydive.perception.resize import smart_resize_128x32

            self.pregate_calls += 1
            arr_u8 = _frame_to_uint8_hwc(frame)
            resolved_size = (
                target_size
                if target_size is not None
                else smart_resize_128x32(arr_u8.shape[1], arr_u8.shape[0], preset=preset)
            )
            pg_key = (tuple(arr_u8.shape), preset, resolved_size)
            if (
                self._last_pregate_img is not None
                and self._last_pregate_embeds is not None
                and self._last_pregate_key == pg_key
            ):
                diff = np.abs(arr_u8.astype(np.int16) - self._last_pregate_img.astype(np.int16))
                if int(diff.max()) <= thresh:
                    self.pregate_hits += 1
                    return self._last_pregate_embeds.clone()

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
        out = embeds.reshape(h_merged, w_merged, -1)
        if thresh > 0 and arr_u8 is not None and pg_key is not None:
            self._last_pregate_img = arr_u8.copy()
            self._last_pregate_key = pg_key
            self._last_pregate_embeds = out.detach().clone()
        return out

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


def load_visual_only_from_checkpoint(
    model_path: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[nn.Module, int]:
    """Load ONLY the frozen `model.visual` encoder from a multimodal HF checkpoint (zero LLM/PLE allocation!).

    Avoids loading `113.7 GB` (`Qwen4-35B-A3B`) per GPU worker during parallel `16x1xL20Y` offline ViT caching:
    reads ONLY the 1–4 safetensors shards containing `model.visual.*` (`~1.2 GB`), uses `assign=True` with
    `strict=True` so FP32 RoPE `inv_freq` buffers stay exact FP32 while weights load in `dtype`, and returns
    `(visual_module_on_device, vocab_size)`.
    """
    import json
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText

    mp = Path(model_path)
    cfg = AutoConfig.from_pretrained(str(mp), trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    vocab_size = int(getattr(text_cfg, "vocab_size", getattr(cfg, "vocab_size", 248320)))

    vision_cfg = getattr(cfg, "vision_config", None)
    if vision_cfg is None:
        raise AttributeError(f"Checkpoint {mp} config has no `vision_config`")

    try:
        vis = AutoModel.from_config(vision_cfg, trust_remote_code=True)
    except Exception:
        cls = AutoModelForImageTextToText._model_mapping[type(cfg)]
        mod = __import__(cls.__module__, fromlist=["*"])
        vcls = next(
            getattr(mod, n) for n in dir(mod) if n.endswith("VisionModel") and "PreTrained" not in n
        )
        vis = vcls._from_config(vision_cfg)

    idx_path = mp / "model.safetensors.index.json"
    by_shard: dict[str, Optional[List[Tuple[str, str]]]] = {}
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        for full_k, sh in wm.items():
            if full_k.startswith("model.visual."):
                by_shard.setdefault(sh, []).append((full_k, full_k[len("model.visual.") :]))
            elif full_k.startswith("visual."):
                by_shard.setdefault(sh, []).append((full_k, full_k[len("visual.") :]))
    else:
        single = mp / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors or index.json found under {mp}")
        by_shard["model.safetensors"] = None

    sd: dict[str, torch.Tensor] = {}
    for sh, pairs in sorted(by_shard.items()):
        with safe_open(str(mp / sh), framework="pt", device="cpu") as f:
            if pairs is None:
                for full_k in f.keys():
                    if full_k.startswith("model.visual."):
                        sd[full_k[len("model.visual.") :]] = f.get_tensor(full_k).to(dtype=dtype)
                    elif full_k.startswith("visual."):
                        sd[full_k[len("visual.") :]] = f.get_tensor(full_k).to(dtype=dtype)
            else:
                for full_k, rel_k in pairs:
                    sd[rel_k] = f.get_tensor(full_k).to(dtype=dtype)

    if not sd:
        raise RuntimeError(f"No `visual.*` weights found in checkpoint {mp}")
    vis.load_state_dict(sd, strict=True, assign=True)
    vis = vis.to(device=device)
    vis.eval()
    for p in vis.parameters():
        p.requires_grad_(False)
    return vis, vocab_size
