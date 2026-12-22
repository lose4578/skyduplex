"""Sparse 3D M-RoPE position calculation and `ple_input_ids` builder.

Blueprint §4.2, §7.1 (Hook 2), and §8.2 (Gate G2):
- Output shape: `position_ids` of shape `[4, L]` (int64):
    dim 0   : 1D sequential text position (0, 1, ..., L-1)
    dim 1..3: 3D M-RoPE coordinates (T, H, W)
- Output `ple_input_ids` of shape `[L]` (int64):
    Real vocab IDs for all text/pad/timestamp/control tokens, `VIDEO_TOKEN_ID (248057)`
    for streaming visual tokens, and `IMAGE_TOKEN_ID (248056)` for static single-turn images.
- Modes:
    1. `"full_canvas"` (DEFAULT, mathematically 100% identical to structured pruning of a full frame):
       - Non-visual token: `(s, s, s); s += 1` (empty wait heartbeats consume 0 visual span)
       - Non-empty visual span at cursor `s_vis`: `(s_vis, s_vis + h, s_vis + w)` for each `(h, w)`
         in the span, then advance `s = s_vis + max(H_merged, W_merged)`.
    2. `"max_emitted"` (strictly for Stage 0 G2 ablation):
       - After visual span: `s = s_vis + max(max_h, max_w) + 1`.
    3. `"decoupled_40_40"` (strictly for Stage 0 G2 negative-control ablation):
       - Text tokens at `(t, 40, 40); t += 1`; visual span at `(t, h, w); t += 1`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple, Union

import torch

from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID

MRoPEMode = Literal["full_canvas", "max_emitted", "decoupled_40_40"]
VALID_MROPE_MODES = ("full_canvas", "max_emitted", "decoupled_40_40")


@dataclass
class MRoPEResult:
    """Result of sparse 3D M-RoPE computation for a single sequence."""

    position_ids: torch.Tensor  # [4, L], int64 (dim 0 = 1D seq pos, dims 1..3 = T, H, W)
    ple_input_ids: torch.Tensor  # [L], int64
    next_cursor: int
    next_seq_pos: int


def _normalize_input_ids(input_ids: Union[Sequence[int], torch.Tensor]) -> torch.Tensor:
    if isinstance(input_ids, torch.Tensor):
        if input_ids.ndim != 1:
            raise ValueError(f"Expected 1D input_ids, got shape {tuple(input_ids.shape)}")
        return input_ids.to(dtype=torch.long)
    return torch.tensor(list(input_ids), dtype=torch.long)


def _flatten_visual_coords(
    visual_coords: Optional[
        Union[Sequence[Tuple[int, int]], Sequence[Sequence[Tuple[int, int]]]]
    ],
) -> list[Tuple[int, int]]:
    if not visual_coords:
        return []
    first = visual_coords[0]
    # Detect nested spans: list of list of (h, w)
    if (
        isinstance(first, (list, tuple))
        and len(first) > 0
        and isinstance(first[0], (list, tuple))
    ):
        flat: list[Tuple[int, int]] = []
        for span in visual_coords:  # type: ignore[union-attr]
            for h, w in span:  # type: ignore[misc]
                flat.append((int(h), int(w)))
        return flat
    return [(int(h), int(w)) for h, w in visual_coords]  # type: ignore[misc]


def compute_sparse_mrope_positions(
    input_ids: Union[Sequence[int], torch.Tensor],
    visual_coords: Optional[
        Union[Sequence[Tuple[int, int]], Sequence[Sequence[Tuple[int, int]]]]
    ],
    grid_hw: Tuple[int, int],
    mode: MRoPEMode = "full_canvas",
    start_cursor: int = 0,
    start_seq_pos: int = 0,
    video_token_id: int = VIDEO_TOKEN_ID,
    image_token_id: int = IMAGE_TOKEN_ID,
    decoupled_anchor_hw: Tuple[int, int] = (40, 40),
) -> MRoPEResult:
    """Compute sparse 3D M-RoPE `position_ids [4, L]` and `ple_input_ids [L]`.

    Args:
        input_ids: 1D sequence of token IDs of length `L`.
        visual_coords: Either a flat list of `(h, w)` coordinates (one per visual token in
            `input_ids`, in exact order) or a list of per-span `(h, w)` lists.
        grid_hw: `(H_merged, W_merged)` of the session canvas (e.g. `(22, 40)` for `1280x704`).
        mode: `"full_canvas"` (default), `"max_emitted"` (G2 ablation), or
            `"decoupled_40_40"` (G2 negative control).
        start_cursor: Initial M-RoPE spatial/temporal cursor `s` (0 at session start / compaction).
        start_seq_pos: Initial 1D sequential text position (0 at session start / compaction).
        video_token_id: Streaming frame placeholder ID (`248057`).
        image_token_id: Static single-image placeholder ID (`248056`).
        decoupled_anchor_hw: `(H_anchor, W_anchor)` for `"decoupled_40_40"` ablation.
    """
    if mode not in VALID_MROPE_MODES:
        raise ValueError(f"Unsupported M-RoPE mode {mode!r}; expected one of {VALID_MROPE_MODES}")

    h_merged, w_merged = int(grid_hw[0]), int(grid_hw[1])
    if h_merged <= 0 or w_merged <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}")

    ids = _normalize_input_ids(input_ids)
    seq_len = int(ids.shape[0])
    flat_coords = _flatten_visual_coords(visual_coords)

    is_vis = (ids == video_token_id) | (ids == image_token_id)
    num_vis_tokens = int(is_vis.sum().item())
    if num_vis_tokens != len(flat_coords):
        raise ValueError(
            f"Mismatch between visual placeholder tokens ({num_vis_tokens}) and "
            f"visual_coords length ({len(flat_coords)})"
        )

    pos = torch.empty((4, seq_len), dtype=torch.long)
    if seq_len > 0:
        pos[0] = torch.arange(start_seq_pos, start_seq_pos + seq_len, dtype=torch.long)

    s = int(start_cursor)
    coord_idx = 0
    i = 0
    full_advance = max(h_merged, w_merged)
    anchor_h, anchor_w = int(decoupled_anchor_hw[0]), int(decoupled_anchor_hw[1])

    ids_list = ids.tolist()
    while i < seq_len:
        tok = ids_list[i]
        if tok != video_token_id and tok != image_token_id:
            if mode == "decoupled_40_40":
                pos[1, i] = s
                pos[2, i] = anchor_h
                pos[3, i] = anchor_w
            else:
                pos[1, i] = s
                pos[2, i] = s
                pos[3, i] = s
            s += 1
            i += 1
        else:
            # Contiguous visual span of a single modality token (`<|video_pad|>` vs `<|image_pad|>`).
            # - `<|video_pad|>`: streaming canvas patches bounded by session `grid_hw` and advancing
            #   by `full_advance = max(h_merged, w_merged)` in `full_canvas` mode.
            # - `<|image_pad|>`: independent static image / Option A zoom crop grid (arbitrary aspect
            #   ratio!) — validated only for non-negative coords and advancing by `max(max_h, max_w) + 1`,
            #   matching official HF Qwen3.5/Qwen4 `get_rope_index()` per-image grid advance.
            span_tok = tok
            is_image_span = span_tok == image_token_id
            span_start = i
            while i < seq_len and ids_list[i] == span_tok:
                i += 1
            span_len = i - span_start
            s_vis = s
            max_h = 0
            max_w = 0
            for j in range(span_start, i):
                h, w = flat_coords[coord_idx]
                coord_idx += 1
                if is_image_span:
                    if h < 0 or w < 0:
                        raise ValueError(
                            f"Image visual coord ({h}, {w}) must be non-negative"
                        )
                else:
                    if not (0 <= h < h_merged and 0 <= w < w_merged):
                        raise ValueError(
                            f"Visual coord ({h}, {w}) out of bounds for grid_hw={grid_hw}"
                        )
                if h > max_h:
                    max_h = h
                if w > max_w:
                    max_w = w
                if mode == "decoupled_40_40":
                    pos[1, j] = s_vis
                    pos[2, j] = h
                    pos[3, j] = w
                else:
                    pos[1, j] = s_vis
                    pos[2, j] = s_vis + h
                    pos[3, j] = s_vis + w

            assert span_len > 0
            if mode == "full_canvas":
                s = s_vis + (max(max_h, max_w) + 1 if is_image_span else full_advance)
            elif mode == "max_emitted":
                s = s_vis + max(max_h, max_w) + 1
            else:  # decoupled_40_40
                s = s_vis + 1

    ple_input_ids = ids.clone()
    return MRoPEResult(
        position_ids=pos,
        ple_input_ids=ple_input_ids,
        next_cursor=s,
        next_seq_pos=start_seq_pos + seq_len,
    )


class MRoPECursor:
    """Stateful incremental M-RoPE cursor for real-time streaming and 16K compaction resets.

    Produces bit-exact identical `position_ids` to single-pass `compute_sparse_mrope_positions`.
    """

    def __init__(
        self,
        grid_hw: Tuple[int, int],
        mode: MRoPEMode = "full_canvas",
        video_token_id: int = VIDEO_TOKEN_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
        decoupled_anchor_hw: Tuple[int, int] = (40, 40),
    ) -> None:
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.mode: MRoPEMode = mode
        self.video_token_id = video_token_id
        self.image_token_id = image_token_id
        self.decoupled_anchor_hw = decoupled_anchor_hw
        self.cursor: int = 0
        self.seq_pos: int = 0

    def reset(self) -> None:
        """Reset cursor and sequence position to 0 (called on 16K synchronous compaction)."""
        self.cursor = 0
        self.seq_pos = 0

    def step(
        self,
        token_ids: Union[Sequence[int], torch.Tensor],
        visual_coords: Optional[
            Union[Sequence[Tuple[int, int]], Sequence[Sequence[Tuple[int, int]]]]
        ] = None,
    ) -> MRoPEResult:
        """Advance cursor over the next chunk of tokens (a tick or generated tokens)."""
        res = compute_sparse_mrope_positions(
            input_ids=token_ids,
            visual_coords=visual_coords,
            grid_hw=self.grid_hw,
            mode=self.mode,
            start_cursor=self.cursor,
            start_seq_pos=self.seq_pos,
            video_token_id=self.video_token_id,
            image_token_id=self.image_token_id,
            decoupled_anchor_hw=self.decoupled_anchor_hw,
        )
        self.cursor = res.next_cursor
        self.seq_pos = res.next_seq_pos
        return res


def batch_mrope_positions(
    position_ids_list: Sequence[torch.Tensor],
    pad_value: int = 0,
) -> torch.Tensor:
    """Right-pad a batch of `[4, L_i]` position tensors into `[4, B, L_max]` for SFT collation."""
    if not position_ids_list:
        raise ValueError("position_ids_list must be non-empty")
    max_len = max(int(p.shape[1]) for p in position_ids_list)
    batch_size = len(position_ids_list)
    device = position_ids_list[0].device
    out = torch.full((4, batch_size, max_len), fill_value=pad_value, dtype=torch.long, device=device)
    for b, p in enumerate(position_ids_list):
        if p.ndim != 2 or p.shape[0] != 4:
            raise ValueError(f"Expected [4, L] tensor at batch idx {b}, got {tuple(p.shape)}")
        out[:, b, : p.shape[1]] = p
    return out
