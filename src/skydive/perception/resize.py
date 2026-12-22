"""Qwen-native 128x32 no-letterbox resizing, `[0.5, 0.5, 0.5]` bicubic preprocessing, and static-pair patching.

Blueprint §4.1 Iron Laws:
- Iron Law 1: Exact `[0.5, 0.5, 0.5]` mean/std + `bicubic` interpolation; NEVER use legacy CLIP mean/std.
- Iron Law 2: Horizontal `1x4` quads `(h, 4q..4q+3)` match Qwen's row-major language backbone topology.
- Iron Law 3: Pure scale ONLY (ZERO letterbox padding, ZERO cropping!). Width is a multiple of 128
  (`W_merged % 4 == 0`), height is a multiple of 32 (`H_merged` integer):
    - Standard 16:9 desktop: 1280x704  -> 22x40 (880 tokens)
    - Low-res 16:9 camera :  640x352  -> 11x20 (220 tokens)
    - Zero-distortion 16:9: 1536x864  -> 27x48 (1296 tokens)
    - 16:10               : 1280x800  -> 25x40 (1000 tokens)
    - 4:3                 : 1024x768  -> 24x32 (768 tokens)
    - 9:16 portrait       :  512x896  -> 28x16 (448 tokens)
- Static pair `[I_t, I_t]` (NEVER `[I_{t-1}, I_t]`) packed into Qwen3.5 / Qwen4 ViT patch layout.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, Optional, Tuple, Union

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

QWEN_IMAGE_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
QWEN_IMAGE_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)

PATCH_SIZE: int = 16
MERGE_SIZE: int = 2
MERGED_PATCH_PIXELS: int = PATCH_SIZE * MERGE_SIZE  # 32
QUAD_WIDTH_PIXELS: int = MERGED_PATCH_PIXELS * 4  # 128
TEMPORAL_PATCH_SIZE: int = 2

ResizePreset = Literal["default", "low_res", "zero_distortion"]

# Blueprint §4.1 canonical aspect-ratio presets (width, height).
_PRESET_AREA_TARGETS = {
    "default": 1280 * 704,          # 901,120 px
    "low_res": 640 * 352,           # 225,280 px
    "zero_distortion": 1536 * 864,  # 1,327,104 px
}

_CANONICAL_DEFAULT_TABLE = (
    # (ar_low, ar_high, out_w, out_h)
    (1.72, 1.85, 1280, 704),  # 16:9 desktop (22x40)
    (1.55, 1.65, 1280, 800),  # 16:10 (25x40)
    (1.28, 1.38, 1024, 768),  # 4:3 (24x32)
    (0.52, 0.60, 512, 896),   # 9:16 portrait (28x16)
)


def smart_resize_128x32(
    width: int,
    height: int,
    preset: ResizePreset = "default",
    target_size: Optional[Tuple[int, int]] = None,
    min_pixels: int = 640 * 352,
    max_pixels: int = 1536 * 864,
) -> Tuple[int, int]:
    """Compute pure-scale `(out_width, out_height)` with `out_w % 128 == 0` and `out_h % 32 == 0`.

    ZERO letterbox padding and ZERO cropping. Guarantees `W_merged = out_w // 32` is divisible by 4.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Input dimensions must be positive, got ({width}, {height})")

    if target_size is not None:
        tw, th = int(target_size[0]), int(target_size[1])
        if tw <= 0 or th <= 0 or tw % QUAD_WIDTH_PIXELS != 0 or th % MERGED_PATCH_PIXELS != 0:
            raise ValueError(
                f"target_size=({tw}, {th}) must have width % 128 == 0 and height % 32 == 0"
            )
        return (tw, th)

    if preset not in _PRESET_AREA_TARGETS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {tuple(_PRESET_AREA_TARGETS)}")

    ar = width / float(height)
    if preset == "default":
        for lo, hi, cw, ch in _CANONICAL_DEFAULT_TABLE:
            if lo <= ar <= hi and min_pixels <= cw * ch <= max_pixels:
                return (cw, ch)
    elif preset == "low_res":
        if 1.72 <= ar <= 1.85:
            return (640, 352)
    elif preset == "zero_distortion":
        if 1.72 <= ar <= 1.85:
            return (1536, 864)

    target_area = _PRESET_AREA_TARGETS[preset]
    if preset == "default":
        target_area = min(max(target_area, min_pixels), max_pixels)

    ideal_w = math.sqrt(target_area * ar)
    ideal_h = math.sqrt(target_area / ar)

    w_lo = max(1, int(math.floor(ideal_w / QUAD_WIDTH_PIXELS)))
    w_hi = max(1, int(math.ceil(ideal_w / QUAD_WIDTH_PIXELS)))
    h_lo = max(1, int(math.floor(ideal_h / MERGED_PATCH_PIXELS)))
    h_hi = max(1, int(math.ceil(ideal_h / MERGED_PATCH_PIXELS)))

    best_pair: Optional[Tuple[int, int]] = None
    best_cost = float("inf")
    for wk in range(max(1, w_lo - 1), w_hi + 2):
        cw = wk * QUAD_WIDTH_PIXELS
        hm_cands = set(range(max(1, h_lo - 1), h_hi + 2))
        if preset == "default":
            max_hm = max_pixels // (cw * MERGED_PATCH_PIXELS)
            if max_hm >= 1:
                hm_cands.add(max_hm)
        for hm in sorted(hm_cands):
            ch = hm * MERGED_PATCH_PIXELS
            area = cw * ch
            if preset == "default" and (area < min_pixels or area > max_pixels):
                continue
            cand_ar = cw / float(ch)
            ar_err = abs(math.log(cand_ar / ar))
            area_err = 0.25 * abs(math.log(area / float(target_area)))
            cost = ar_err + area_err
            if cost < best_cost:
                best_cost = cost
                best_pair = (cw, ch)

    if best_pair is None:
        cw = max(QUAD_WIDTH_PIXELS, int(round(ideal_w / QUAD_WIDTH_PIXELS)) * QUAD_WIDTH_PIXELS)
        ch = max(MERGED_PATCH_PIXELS, int(round(ideal_h / MERGED_PATCH_PIXELS)) * MERGED_PATCH_PIXELS)
        if preset == "default" and cw * ch > max_pixels:
            max_hm = max(1, max_pixels // (cw * MERGED_PATCH_PIXELS))
            ch = max_hm * MERGED_PATCH_PIXELS
        best_pair = (cw, ch)

    assert best_pair[0] % QUAD_WIDTH_PIXELS == 0
    assert best_pair[1] % MERGED_PATCH_PIXELS == 0
    return best_pair


def merged_grid_hw(width: int, height: int) -> Tuple[int, int]:
    """Return `(H_merged, W_merged)` for an already 128x32-aligned `(width, height)`."""
    if width % QUAD_WIDTH_PIXELS != 0 or height % MERGED_PATCH_PIXELS != 0:
        raise ValueError(f"Resolution ({width}, {height}) is not 128x32 aligned")
    return (height // MERGED_PATCH_PIXELS, width // MERGED_PATCH_PIXELS)


def _to_pil_rgb(frame: Union[Image.Image, np.ndarray, Any]) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if hasattr(frame, "detach") and hasattr(frame, "cpu") and hasattr(frame, "numpy"):
        arr = frame.detach().cpu().numpy()
    elif isinstance(frame, np.ndarray):
        arr = frame
    else:
        raise TypeError(f"Unsupported frame type: {type(frame)}")

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image tensor/array, got shape {arr.shape}")
    # Convert CHW -> HWC if needed
    if arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.shape[2] != 3:
        raise ValueError(f"Expected 3 RGB channels, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def preprocess_frame(
    frame: Union[Image.Image, np.ndarray, Any],
    preset: ResizePreset = "default",
    target_size: Optional[Tuple[int, int]] = None,
    device: Optional[Any] = None,
    dtype: Optional[Any] = None,
) -> Tuple["torch.Tensor", Tuple[int, int]]:
    """Pure-scale bicubic resize to 128x32 grid + exact `[0.5, 0.5, 0.5]` mean/std normalization.

    Returns:
        frame_chw: Normalized tensor of shape `[3, H_out, W_out]` in `[-1.0, 1.0]`.
        grid_hw: `(H_merged, W_merged)` = `(H_out // 32, W_out // 32)`.
    """
    import torch

    eff_dtype = torch.float32 if dtype is None else dtype
    pil_img = _to_pil_rgb(frame)
    orig_w, orig_h = pil_img.size
    out_w, out_h = smart_resize_128x32(orig_w, orig_h, preset=preset, target_size=target_size)

    if (orig_w, orig_h) != (out_w, out_h):
        pil_img = pil_img.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(pil_img, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W]
    mean = torch.tensor(QWEN_IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, dtype=torch.float32).view(3, 1, 1)
    tensor = (tensor - mean) / std
    if device is not None or eff_dtype != torch.float32:
        tensor = tensor.to(device=device, dtype=eff_dtype)
    return tensor, merged_grid_hw(out_w, out_h)


def build_static_pair_patches(
    frame_chw: "torch.Tensor",
    patch_size: int = PATCH_SIZE,
    temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
    merge_size: int = MERGE_SIZE,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Duplicate a single frame `[I_t, I_t]` and pack into Qwen3.5 / Qwen4 ViT patch layout.

    STRICT INVARIANT (Blueprint §3 #1 & §4.1):
    Only accepts a SINGLE frame `[3, H, W]` and duplicates it temporally to `[I_t, I_t]`.
    Never combines `[I_{t-1}, I_t]` across time.

    Returns:
        pixel_values: `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]`
        grid_thw: `[1, 3]` int64 tensor `[[1, grid_h, grid_w]]`
    """
    import torch
    if frame_chw.ndim != 3 or frame_chw.shape[0] != 3:
        raise ValueError(f"Expected single frame [3, H, W], got shape {tuple(frame_chw.shape)}")
    _, h, w = frame_chw.shape
    step_h = patch_size * merge_size
    step_w = step_h * 4
    if w % step_w != 0 or h % step_h != 0:
        raise ValueError(
            f"Frame shape ({h}, {w}) must have width % {step_w} == 0 and height % {step_h} == 0"
        )

    # Static temporal pair [I_t, I_t] -> shape [T=2, C=3, H, W]
    pair = frame_chw.unsqueeze(0).expand(temporal_patch_size, -1, -1, -1).contiguous()
    grid_t = 1
    grid_h = h // patch_size
    grid_w = w // patch_size
    h_merged = grid_h // merge_size
    w_merged = grid_w // merge_size

    # Exact Qwen2VL / Qwen3.5 / Qwen4 patch order:
    # (grid_t, temporal_patch_size, C, h_merged, merge_size, patch_size, w_merged, merge_size, patch_size)
    # -> permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = pair.reshape(
        grid_t,
        temporal_patch_size,
        3,
        h_merged,
        merge_size,
        patch_size,
        w_merged,
        merge_size,
        patch_size,
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    pixel_values = patches.reshape(
        grid_t * grid_h * grid_w,
        3 * temporal_patch_size * patch_size * patch_size,
    )
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long, device=frame_chw.device)
    return pixel_values, grid_thw
