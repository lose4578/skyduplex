"""Dual-Key Belief Gate and `1x4` horizontal quad packer.

Blueprint §3 (#1, #2, #3) & §4.1 exact invariants:
1. Single model belief table `belief_ref [H, W, D]` (NEVER dual-state `(ref_0, ref_1)`).
2. Sliding 3–5s MAD noise estimate `sigma[H, W]` from adjacent-frame cosine distances.
3. Dual-key dirty check: `1 - cos(v_t, belief_ref) > tau_sem_floor` AND `> k * sigma`.
4. 2-frame lossy persistence confirmation when `sigma > lossy_sigma_threshold`.
5. `>70%` GOP common-mode drift subtraction (preserves genuine `>40%` scene cuts).
6. Positive 3-flip cursor suppression (`<= 1.5s`, `±20%` or `±2` frames interval):
   - Flips 1 & 2 (`A -> B -> A`) NEVER suppressed (checkbox / popup open-close safe!).
   - Exits immediately on 3rd semantic state OR `> 1.5 * T_period` stall in non-belief state.
7. `>4 Hz` aperiodic spinner throttle to `1 Hz` + highest-priority settle flush after 2-3 stable frames.
8. `500 ms` action-target `3x3` neighborhood / bbox exemption.
9. `>40%` dirty cells -> full keyframe fallback (overwrites `belief_ref`, resets aging).
10. `1x4` horizontal quad packer `(h, 4q..4q+3)` ranked by `max_cos_dist + alpha * dirty_wait_ticks`
    (dirty-only aging counter, STRICTLY 0 when clean!), output sorted in row-major raster order.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


def detect_checkpoint_corner_anchors(
    checkpoint_path: Union[str, Path, None],
    *,
    model: Any = None,
) -> bool:
    """Auto-detect whether a checkpoint was trained with ``force_corner_anchors=True``.

    Single canonical detector shared across model loader, export, eval harnesses, and demos.
    Checks ``model._skydive_force_corner_anchors`` (when provided) plus ``skyduplex_config.json``,
    ``sft_config.json``, ``run_provenance.json``, and ``config.json`` in ``checkpoint_path`` and
    its parent directory.
    """
    if model is not None and bool(getattr(model, "_skydive_force_corner_anchors", False)):
        return True
    if not checkpoint_path:
        return False
    ckpt = Path(checkpoint_path)
    candidates = [
        ckpt / "skyduplex_config.json",
        ckpt / "sft_config.json",
        ckpt / "run_provenance.json",
        ckpt / "config.json",
        ckpt.parent / "skyduplex_config.json",
        ckpt.parent / "sft_config.json",
        ckpt.parent / "run_provenance.json",
    ]
    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        if bool(data.get("force_corner_anchors")) or bool(data.get("_skydive_force_corner_anchors")):
            return True
        for sub_key in ("gate_config", "config", "sft_config"):
            sub = data.get(sub_key)
            if isinstance(sub, dict) and bool(sub.get("force_corner_anchors")):
                return True
    return False


@dataclass
class DualKeyGateConfig:
    """Hyperparameters for `DualKeyBeliefGate` (calibrated by Stage 0 Gate G3)."""

    tau_sem_floor: float = 0.04
    k_sigma: float = 3.0
    k_sigma_lossy: float = 1.82
    noise_window_sec: float = 4.0
    fps: float = 30.0
    min_noise_samples: int = 5
    lossy_sigma_threshold: float = 1e-4

    # GOP common-mode drift suppression (small, spatially uniform micro-jumps only)
    gop_drift_fraction: float = 0.70
    gop_drift_max_median: float = 0.08
    gop_drift_max_mad_ratio: float = 0.50  # spatial MAD <= ratio * tau_sem_floor when not explicit GOP I-frame

    # Positive 3-flip cursor suppression
    cursor_min_flips: int = 3
    cursor_max_period_sec: float = 1.5
    cursor_interval_tol_frac: float = 0.20
    cursor_interval_tol_frames: int = 2
    cursor_cluster_cos_tol: float = 0.03
    cursor_stall_periods: float = 1.5

    # Aperiodic >4Hz spinner throttle + settle flush
    spinner_freq_hz: float = 4.0
    spinner_throttle_hz: float = 1.0
    spinner_settle_frames: int = 2

    # Action-target exemption
    action_exempt_window_ms: float = 500.0

    # Keyframe fallback & 1x4 quad budget
    keyframe_dirty_ratio: float = 0.25
    keyframe_max_dirty_quads: Optional[int] = 48
    max_quads_per_tick: int = 16
    aging_alpha: float = 0.10

    # Opt-in Astra 2-corner anchor: when True, union top-left (0, 0) + bottom-right (H-1, W-4)
    # quads on every non-empty sparse delta tick (+0..8 tok).
    # Omitted from `params_hash()` when False so all existing ViT cache hashes stay bit-identical.
    force_corner_anchors: bool = False

    # Opt-in pixel-cell dirty fraction floor (0.0 = disabled / legacy hash parity; >0.0 included in hash).
    pixel_dirty_cell_floor: float = 0.0

    def params_hash(self) -> str:
        """Deterministic short SHA256 hash of all gate parameters for ViT cache keying.

        Omits ``keyframe_max_dirty_quads`` when ``None`` so legacy Stage 0 G3 configs
        (``keyframe_dirty_ratio=0.40, keyframe_max_dirty_quads=None``) preserve the exact
        legacy hash ``7a762ba4d3ba6e19`` for backward-compatible cache loading.
        Also omits ``force_corner_anchors`` when ``False`` and ``pixel_dirty_cell_floor`` when
        ``0.0`` so existing cache hashes remain bit-identical (default ``ed20f53f0c34388a``,
        G3 ``7d3182c0f05bc698``, legacy ``7a762ba4d3ba6e19``).
        """
        data = asdict(self)
        if data.get("keyframe_max_dirty_quads") is None:
            data.pop("keyframe_max_dirty_quads", None)
        if not data.get("force_corner_anchors", False):
            data.pop("force_corner_anchors", None)
        if float(data.get("pixel_dirty_cell_floor", 0.0) or 0.0) == 0.0:
            data.pop("pixel_dirty_cell_floor", None)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class GateDecision:
    """Result emitted by `DualKeyBeliefGate.step()` for a single frame."""

    is_keyframe: bool
    quad_coords: List[Tuple[int, int]]  # raster-sorted `(h, w_start)` where `w_start % 4 == 0`
    visual_embeds: Optional[torch.Tensor]  # `[4 * len(quad_coords), D_llm]` or None if clean
    dirty_ratio: float
    needs_confirm_frame: bool
    suppressed_cursor_count: int = 0
    throttled_spinner_count: int = 0
    settle_flushed_quads: int = 0

    @property
    def has_visual_update(self) -> bool:
        return len(self.quad_coords) > 0


@dataclass
class _CursorTracker:
    """Per-cell positive 3-flip alternating-state detector."""

    state_a: torch.Tensor
    state_b: Optional[torch.Tensor] = None
    current_state: str = "a"  # "a" or "b"
    flip_times: Deque[float] = field(default_factory=lambda: deque(maxlen=6))
    suppressed: bool = False
    est_period_sec: float = 0.0


@dataclass
class _SpinnerTracker:
    """Per-cell aperiodic >4Hz oscillation throttler with settle-flush tracking."""

    change_times: Deque[float] = field(default_factory=lambda: deque(maxlen=64))
    active: bool = False
    stable_frames: int = 0
    last_emit_sec: float = -1e9


def _cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise cosine distance `1 - cos(a, b)` along the last dimension, clamped >= 0."""
    sim = F.cosine_similarity(a.float(), b.float(), dim=-1, eps=1e-8)
    return (1.0 - sim).clamp(min=0.0)


class DualKeyBeliefGate:
    """Stateful dual-key visual belief gate with `1x4` raster quad packing."""

    def __init__(self, config: Optional[DualKeyGateConfig] = None) -> None:
        self.config = config or DualKeyGateConfig()
        self.belief_ref: Optional[torch.Tensor] = None  # [H, W, D]
        self.prev_feats: Optional[torch.Tensor] = None  # [H, W, D]
        self.grid_hw: Optional[Tuple[int, int]] = None

        # Sliding 3-5s time-based history of (timestamp_sec, adj_dist) (`P1-5`)
        self._adj_history: Deque[Tuple[float, torch.Tensor]] = deque(
            maxlen=max(
                self.config.min_noise_samples,
                3,
                int(round(self.config.noise_window_sec * max(self.config.fps, 0.1))),
            )
        )
        self._last_timestamp_sec: Optional[float] = None
        self._pending_lossy_dirty: Optional[torch.Tensor] = None  # [H, W] bool
        self._dirty_wait_ticks: Optional[torch.Tensor] = None  # [H, Q] int64
        self._cursor_trackers: Dict[Tuple[int, int], _CursorTracker] = {}
        self._spinner_trackers: Dict[Tuple[int, int], _SpinnerTracker] = {}
        # Active action exemptions: list of (expire_ms, set of (h, w) cells)
        self._action_exemptions: List[Tuple[float, set[Tuple[int, int]]]] = []

    def reset(self, belief_ref: Optional[torch.Tensor] = None) -> None:
        """Reset gate state (or re-anchor `belief_ref` on 16K compaction)."""
        self._adj_history.clear()
        self._last_timestamp_sec = None
        self._cursor_trackers.clear()
        self._spinner_trackers.clear()
        self._action_exemptions.clear()
        self.prev_feats = None
        if belief_ref is None:
            self.belief_ref = None
            self.grid_hw = None
            self._pending_lossy_dirty = None
            self._dirty_wait_ticks = None
        else:
            h, w, _ = belief_ref.shape
            if w % 4 != 0:
                raise ValueError(f"W_merged={w} must be divisible by 4")
            with torch.inference_mode(False):
                self.belief_ref = belief_ref.detach().clone()
                self.prev_feats = belief_ref.detach().clone()
                self.grid_hw = (h, w)
                self._pending_lossy_dirty = torch.zeros((h, w), dtype=torch.bool, device=belief_ref.device)
                self._dirty_wait_ticks = torch.zeros((h, w // 4), dtype=torch.long, device=belief_ref.device)

    def register_action_target(
        self,
        timestamp_ms: float,
        norm_xy: Optional[Tuple[float, float]] = None,
        norm_bbox: Optional[Tuple[float, float, float, float]] = None,
        grid_cells: Optional[Sequence[Tuple[int, int]]] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Exempt target bbox or `3x3` grid neighborhood for `action_exempt_window_ms` (500ms)."""
        hw = grid_hw or self.grid_hw
        if hw is None:
            return
        h_dim, w_dim = hw
        cells: set[Tuple[int, int]] = set()

        if grid_cells is not None:
            for ch, cw in grid_cells:
                if 0 <= ch < h_dim and 0 <= cw < w_dim:
                    cells.add((int(ch), int(cw)))

        if norm_bbox is not None:
            x1, y1, x2, y2 = norm_bbox
            c_lo = max(0, int(x1 * w_dim))
            c_hi = min(w_dim - 1, int(x2 * w_dim))
            r_lo = max(0, int(y1 * h_dim))
            r_hi = min(h_dim - 1, int(y2 * h_dim))
            for r in range(r_lo, r_hi + 1):
                for c in range(c_lo, c_hi + 1):
                    cells.add((r, c))

        if norm_xy is not None:
            x, y = norm_xy
            cc = min(w_dim - 1, max(0, int(x * w_dim)))
            cr = min(h_dim - 1, max(0, int(y * h_dim)))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h_dim and 0 <= nc < w_dim:
                        cells.add((nr, nc))

        if cells:
            expire_ms = float(timestamp_ms) + self.config.action_exempt_window_ms
            self._action_exemptions.append((expire_ms, cells))

    def _active_exempt_cells(self, timestamp_ms: float) -> set[Tuple[int, int]]:
        self._action_exemptions = [
            (exp, cells) for exp, cells in self._action_exemptions if timestamp_ms <= exp
        ]
        merged: set[Tuple[int, int]] = set()
        for _, cells in self._action_exemptions:
            merged.update(cells)
        return merged

    def _estimate_noise_sigma(self, shape: Tuple[int, int], device: torch.device) -> torch.Tensor:
        """Sliding 3–5s robust MAD noise estimate `sigma[H, W]` from adjacent-frame cosine distances."""
        if len(self._adj_history) < self.config.min_noise_samples:
            return torch.zeros(shape, dtype=torch.float32, device=device)
        stacked = torch.stack([d for _, d in self._adj_history], dim=0)  # [T, H, W]
        med = stacked.median(dim=0).values
        mad = (stacked - med.unsqueeze(0)).abs().median(dim=0).values
        return 1.4826 * mad

    def _apply_gop_common_mode_suppression(
        self,
        dist: torch.Tensor,
        is_gop_keyframe: bool,
    ) -> torch.Tensor:
        """Subtract global median drift ONLY on small, spatially uniform common-mode jumps / GOP I-frames.

        Preserves genuine >40% full-screen scrolls (which have larger or heterogeneous spatial spread).
        """
        cfg = self.config
        med = float(dist.median().item())
        max_med = min(cfg.gop_drift_max_median, 2.5 * cfg.tau_sem_floor)
        if med <= 0.0 or med > max_med:
            return dist
        shifted_frac = float((dist > 0.5 * cfg.tau_sem_floor).float().mean().item())
        if not (is_gop_keyframe or shifted_frac > cfg.gop_drift_fraction):
            return dist
        # Check spatial uniformity (MAD across cells) so heterogeneous scrolls are never cancelled!
        spatial_mad = float((dist - med).abs().median().item())
        max_allowed_mad = (
            cfg.tau_sem_floor if is_gop_keyframe else cfg.gop_drift_max_mad_ratio * cfg.tau_sem_floor
        )
        if spatial_mad > max_allowed_mad:
            return dist
        return (dist - med).clamp(min=0.0)

    def _update_cursor_tracker(
        self,
        cell: Tuple[int, int],
        feat: torch.Tensor,
        dist_to_belief: float,
        timestamp_sec: float,
    ) -> Tuple[bool, bool]:
        """Update positive 3-flip cursor detector for one cell.

        Returns:
            (is_suppressed, stall_or_third_state_exit)
        """
        cfg = self.config
        tol = cfg.cursor_cluster_cos_tol
        tracker = self._cursor_trackers.get(cell)

        if tracker is None:
            # First time this cell deviates from belief_ref: anchor state_a = belief_ref, state_b = feat (Flip 1).
            assert self.belief_ref is not None
            tr = _CursorTracker(
                state_a=self.belief_ref[cell[0], cell[1]].detach().clone(),
                state_b=feat.detach().clone(),
                current_state="b",
            )
            tr.flip_times.append(timestamp_sec)
            self._cursor_trackers[cell] = tr
            return (False, False)

        d_a = float(_cosine_distance(feat, tracker.state_a).item())
        d_b = (
            float(_cosine_distance(feat, tracker.state_b).item())
            if tracker.state_b is not None
            else float("inf")
        )

        matches_a = d_a <= tol
        matches_b = d_b <= tol

        if not matches_a and not matches_b:
            # 3rd semantic state observed -> immediately exit suppression and reset tracker!
            was_suppressed = tracker.suppressed
            del self._cursor_trackers[cell]
            return (False, was_suppressed)

        observed = "a" if d_a <= d_b else "b"
        if observed != tracker.current_state:
            tracker.current_state = observed
            tracker.flip_times.append(timestamp_sec)

            # Check positive 3-flip alternating periodicity (interval <= 1.5s, ±20% or ±2 frames).
            if len(tracker.flip_times) >= cfg.cursor_min_flips:
                times = list(tracker.flip_times)
                t1, t2, t3 = times[-3], times[-2], times[-1]
                dt1 = t2 - t1
                dt2 = t3 - t2
                frame_tol = cfg.cursor_interval_tol_frames / max(cfg.fps, 0.1)
                if (
                    0.0 < dt1 <= cfg.cursor_max_period_sec
                    and 0.0 < dt2 <= cfg.cursor_max_period_sec
                    and abs(dt2 - dt1) <= max(cfg.cursor_interval_tol_frac * dt1, frame_tol)
                ):
                    tracker.suppressed = True
                    tracker.est_period_sec = 0.5 * (dt1 + dt2)
                elif dt2 > cfg.cursor_max_period_sec:
                    tracker.suppressed = False
            return (tracker.suppressed, False)

        # Same state as previous observation. Check stall exit condition while suppressed,
        # or prune stale non-suppressed single-change trackers.
        if tracker.flip_times:
            elapsed = timestamp_sec - tracker.flip_times[-1]
            if tracker.suppressed:
                if elapsed > cfg.cursor_stall_periods * tracker.est_period_sec:
                    if dist_to_belief > cfg.tau_sem_floor:
                        # Stalled in non-belief state -> exit suppression and flush immediately!
                        del self._cursor_trackers[cell]
                        return (False, True)
                    # Stalled back on belief state -> clean exit without emission.
                    del self._cursor_trackers[cell]
                    return (False, False)
            elif elapsed > 2.0 * cfg.cursor_max_period_sec:
                del self._cursor_trackers[cell]
                return (False, False)

        return (tracker.suppressed, False)

    def _update_spinner_tracker(
        self,
        cell: Tuple[int, int],
        changed_vs_prev: bool,
        timestamp_sec: float,
    ) -> Tuple[bool, bool]:
        """Update >4Hz aperiodic spinner throttler.

        Returns:
            (throttle_suppress, settle_flush_priority)
        """
        cfg = self.config
        tr = self._spinner_trackers.get(cell)
        if tr is None:
            if not changed_vs_prev:
                return (False, False)
            tr = _SpinnerTracker()
            self._spinner_trackers[cell] = tr

        # Prune change events older than 1.0s
        while tr.change_times and (timestamp_sec - tr.change_times[0]) > 1.0:
            tr.change_times.popleft()

        if changed_vs_prev:
            tr.change_times.append(timestamp_sec)
            tr.stable_frames = 0
            if len(tr.change_times) > cfg.spinner_freq_hz:
                tr.active = True
        else:
            tr.stable_frames += 1

        if not tr.active:
            if not tr.change_times and tr.stable_frames >= cfg.spinner_settle_frames:
                del self._spinner_trackers[cell]
            return (False, False)

        # Spinner is active: check if settled (2-3 consecutive stable frames) -> highest-priority flush!
        if tr.stable_frames >= cfg.spinner_settle_frames:
            tr.active = False
            del self._spinner_trackers[cell]
            return (False, True)

        # Still spinning: throttle emissions to 1 Hz
        min_interval = 1.0 / max(cfg.spinner_throttle_hz, 1e-6)
        if (timestamp_sec - tr.last_emit_sec) >= min_interval:
            tr.last_emit_sec = timestamp_sec
            return (False, False)
        return (True, False)

    @property
    def dirty_wait_ticks(self) -> Optional[torch.Tensor]:
        """Current `[H_merged, W_merged // 4]` dirty-only aging counter (0 for all clean quads)."""
        return self._dirty_wait_ticks

    def step(
        self,
        frame_embeds: torch.Tensor,
        timestamp_sec: float,
        is_gop_keyframe: bool = False,
        force_keyframe: bool = False,
        pixel_dirty_mask: Optional["torch.Tensor"] = None,
    ) -> GateDecision:
        """Run dual-key belief gating on full-frame merged ViT embeddings `[H_merged, W_merged, D]`.

        Args:
            frame_embeds: Tensor of shape `[H_merged, W_merged, D_llm]`.
            timestamp_sec: Monotonic frame timestamp in seconds.
            is_gop_keyframe: Hint from video decoder that this frame is a periodic GOP I-frame.
            force_keyframe: Force full keyframe emission (e.g., first frame or post-compaction).
        """
        if frame_embeds.ndim != 3:
            raise ValueError(f"Expected frame_embeds [H, W, D], got shape {tuple(frame_embeds.shape)}")
        h_dim, w_dim, d_dim = frame_embeds.shape
        if w_dim % 4 != 0:
            raise ValueError(f"W_merged={w_dim} must be divisible by 4 for 1x4 horizontal quads")
        n_quads_row = w_dim // 4
        device = frame_embeds.device
        cfg = self.config

        # First frame (or forced keyframe): emit full keyframe and initialize belief_ref.
        if self.belief_ref is None or force_keyframe or self.grid_hw != (h_dim, w_dim):
            self.grid_hw = (h_dim, w_dim)
            with torch.inference_mode(False):
                self.belief_ref = frame_embeds.detach().clone()
                self.prev_feats = frame_embeds.detach().clone()
                self._pending_lossy_dirty = torch.zeros((h_dim, w_dim), dtype=torch.bool, device=device)
                self._dirty_wait_ticks = torch.zeros((h_dim, n_quads_row), dtype=torch.long, device=device)
            self._adj_history.clear()
            self._last_timestamp_sec = float(timestamp_sec)
            self._cursor_trackers.clear()
            self._spinner_trackers.clear()
            all_quads = [(h, 4 * q) for h in range(h_dim) for q in range(n_quads_row)]
            flat_embeds = frame_embeds.reshape(h_dim * w_dim, d_dim).detach().clone()
            return GateDecision(
                is_keyframe=True,
                quad_coords=all_quads,
                visual_embeds=flat_embeds,
                dirty_ratio=1.0,
                needs_confirm_frame=False,
            )

        assert self.prev_feats is not None
        assert self._pending_lossy_dirty is not None
        assert self._dirty_wait_ticks is not None

        # 1. Update time-bounded sliding 3-5s adjacent-frame noise history & MAD sigma[H, W] (`P1-5`).
        dt_sec = (
            float(timestamp_sec) - self._last_timestamp_sec
            if self._last_timestamp_sec is not None
            else (1.0 / max(1e-6, cfg.fps))
        )
        self._last_timestamp_sec = float(timestamp_sec)
        adj_dist = _cosine_distance(frame_embeds, self.prev_feats)  # [H, W]
        self._adj_history.append((float(timestamp_sec), adj_dist.detach()))
        cutoff_sec = float(timestamp_sec) - float(cfg.noise_window_sec)
        while len(self._adj_history) > cfg.min_noise_samples and self._adj_history[0][0] < cutoff_sec:
            self._adj_history.popleft()
        sigma = self._estimate_noise_sigma((h_dim, w_dim), device)

        # 2. Distance against single belief_ref + GOP common-mode drift subtraction.
        raw_dist = _cosine_distance(frame_embeds, self.belief_ref)  # [H, W]
        dist_eff = self._apply_gop_common_mode_suppression(raw_dist, is_gop_keyframe=is_gop_keyframe)

        # 3. Dual-key dirty check:
        #    - High-FPS lossy streams (`dt < 0.5s`): require 2-frame persistence confirmation.
        #    - Low-FPS polling (`dt >= 0.5s`, e.g. ~1-2Hz GUI inference, `P1-5`): transient 1-frame
        #      codec artifacts cannot span >=500ms, so confirm immediately without dropping UI state changes.
        is_lossy_cell = sigma > cfg.lossy_sigma_threshold
        lossless_dirty = (~is_lossy_cell) & (dist_eff > cfg.tau_sem_floor) & (dist_eff > cfg.k_sigma * sigma)
        lossy_candidate = is_lossy_cell & (dist_eff > cfg.tau_sem_floor) & (dist_eff > cfg.k_sigma_lossy * sigma)
        low_fps_direct = dt_sec >= 0.5
        lossy_confirmed = lossy_candidate if low_fps_direct else (lossy_candidate & self._pending_lossy_dirty)
        needs_confirm = False if low_fps_direct else bool((lossy_candidate & ~self._pending_lossy_dirty).any().item())
        self._pending_lossy_dirty = lossy_candidate.detach()

        dual_key_dirty = lossless_dirty | lossy_confirmed  # [H, W] bool

        # 4. Action-target 500ms exemption, 3-flip cursor suppression, and >4Hz spinner throttle.
        exempt_cells = self._active_exempt_cells(timestamp_sec * 1000.0)
        changed_vs_prev_mask = adj_dist > cfg.tau_sem_floor

        effective_dirty = dual_key_dirty.clone()
        settle_priority_mask = torch.zeros((h_dim, w_dim), dtype=torch.bool, device=device)
        suppressed_cursor_count = 0
        throttled_spinner_count = 0

        # Evaluate only active/tracked/changed cells for O(dirty) overhead.
        candidate_cells: set[Tuple[int, int]] = set(self._cursor_trackers.keys()) | set(
            self._spinner_trackers.keys()
        )
        dirty_indices = torch.nonzero(dual_key_dirty | changed_vs_prev_mask, as_tuple=False)
        for idx in dirty_indices.tolist():
            candidate_cells.add((int(idx[0]), int(idx[1])))

        for cell in candidate_cells:
            r, c = cell
            is_exempt = cell in exempt_cells
            cell_dist = float(dist_eff[r, c].item())
            cell_changed_prev = bool(changed_vs_prev_mask[r, c].item())

            if is_exempt:
                # Action-target window bypasses cursor suppression & spinner throttle
                # and clears stale suppression trackers so they don't re-engage on expiry.
                self._cursor_trackers.pop(cell, None)
                self._spinner_trackers.pop(cell, None)
                continue

            cursor_suppressed = False
            cursor_forced_exit = False
            if cell in self._cursor_trackers or bool(dual_key_dirty[r, c].item()):
                cursor_suppressed, cursor_forced_exit = self._update_cursor_tracker(
                    cell=cell,
                    feat=frame_embeds[r, c],
                    dist_to_belief=cell_dist,
                    timestamp_sec=timestamp_sec,
                )

            if cursor_suppressed:
                if bool(effective_dirty[r, c].item()):
                    suppressed_cursor_count += 1
                effective_dirty[r, c] = False
                continue

            if cursor_forced_exit and cell_dist > cfg.tau_sem_floor:
                effective_dirty[r, c] = True

            # Only track aperiodic spinners on non-cursor-suppressed cells.
            spinner_throttled, settle_flush = self._update_spinner_tracker(
                cell=cell,
                changed_vs_prev=cell_changed_prev,
                timestamp_sec=timestamp_sec,
            )
            if settle_flush:
                if cell_dist > cfg.tau_sem_floor:
                    effective_dirty[r, c] = True
                    settle_priority_mask[r, c] = True
            elif spinner_throttled:
                if bool(effective_dirty[r, c].item()):
                    throttled_spinner_count += 1
                effective_dirty[r, c] = False

        with torch.inference_mode(False):
            self.prev_feats = frame_embeds.detach().clone()

        # 4b. Hardware-verified pixel-cell floor against ViT global self-attention bleed (#65/#73):
        # - Dense keyframe escalation (`dirty_ratio` / `exceeds_quad_cap`) uses UN-DILATED pixel
        #   support so ~37 spread changed cells (~4%) NEVER inflate via 3x3 dilation into >48 quads!
        # - Sparse quad emission retains a 3x3 halo around genuinely pixel-changed cells so UI
        #   edges/borders around localized updates are never clipped.
        kf_dirty = effective_dirty
        if pixel_dirty_mask is not None and pixel_dirty_mask.shape == (h_dim, w_dim):
            px_mask = pixel_dirty_mask.to(device=device, dtype=torch.bool)
            kf_dirty = effective_dirty & px_mask
            px_dilated = (
                F.max_pool2d(
                    px_mask.float().unsqueeze(0).unsqueeze(0),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
                .squeeze(0)
                .squeeze(0)
                > 0.5
            )
            effective_dirty = effective_dirty & px_dilated
            settle_priority_mask = settle_priority_mask & px_dilated

        # 5. Scene-cut / modal / scroll keyframe fallback (dirty_ratio > threshold OR dirty quads > cap).
        dirty_ratio = float(kf_dirty.float().mean().item())
        kf_quad_dirty = kf_dirty.reshape(h_dim, n_quads_row, 4).any(dim=-1)  # [H, Q]
        num_dirty_quads = int(kf_quad_dirty.sum().item())
        exceeds_quad_cap = (
            cfg.keyframe_max_dirty_quads is not None
            and num_dirty_quads > cfg.keyframe_max_dirty_quads
        )
        if dirty_ratio > cfg.keyframe_dirty_ratio or exceeds_quad_cap:
            with torch.inference_mode(False):
                self.belief_ref = frame_embeds.detach().clone()
                self._dirty_wait_ticks.zero_()
            self._cursor_trackers.clear()
            self._spinner_trackers.clear()
            all_quads = [(h, 4 * q) for h in range(h_dim) for q in range(n_quads_row)]
            flat_embeds = frame_embeds.reshape(h_dim * w_dim, d_dim).detach().clone()
            return GateDecision(
                is_keyframe=True,
                quad_coords=all_quads,
                visual_embeds=flat_embeds,
                dirty_ratio=dirty_ratio,
                needs_confirm_frame=needs_confirm,
                suppressed_cursor_count=suppressed_cursor_count,
                throttled_spinner_count=throttled_spinner_count,
            )

        # 6. 1x4 horizontal quad packing + dirty-only aging + raster-order emission.
        quad_dirty = effective_dirty.reshape(h_dim, n_quads_row, 4).any(dim=-1)  # [H, Q]
        quad_settle = settle_priority_mask.reshape(h_dim, n_quads_row, 4).any(dim=-1)  # [H, Q]
        quad_max_dist = dist_eff.reshape(h_dim, n_quads_row, 4).max(dim=-1).values  # [H, Q]

        # STRICT INVARIANT: clean quads ALWAYS have dirty_wait_ticks == 0.
        self._dirty_wait_ticks[~quad_dirty] = 0

        dirty_quad_locs = torch.nonzero(quad_dirty, as_tuple=False).tolist()
        if not dirty_quad_locs:
            return GateDecision(
                is_keyframe=False,
                quad_coords=[],
                visual_embeds=None,
                dirty_ratio=dirty_ratio,
                needs_confirm_frame=needs_confirm,
                suppressed_cursor_count=suppressed_cursor_count,
                throttled_spinner_count=throttled_spinner_count,
            )

        scored: List[Tuple[float, int, int, bool]] = []
        for h_idx, q_idx in dirty_quad_locs:
            base_dist = float(quad_max_dist[h_idx, q_idx].item())
            wait_age = int(self._dirty_wait_ticks[h_idx, q_idx].item())
            is_settle = bool(quad_settle[h_idx, q_idx].item())
            score = base_dist + cfg.aging_alpha * wait_age + (1e6 if is_settle else 0.0)
            scored.append((score, h_idx, q_idx, is_settle))

        # Rank by descending score, take up to max_quads_per_tick.
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = scored[: cfg.max_quads_per_tick]
        deferred = scored[cfg.max_quads_per_tick :]

        # Opt-in Astra 2-corner anchor: union top-left (0, 0) & bottom-right (H-1, W-4) on non-empty sparse delta ticks.
        if cfg.force_corner_anchors:
            selected_set = {(h_idx, q_idx) for _, h_idx, q_idx, _ in selected}
            corner_quads = [(0, 0), (h_dim - 1, n_quads_row - 1)]
            added_corners: set[Tuple[int, int]] = set()
            for ch, cq in corner_quads:
                if (ch, cq) not in selected_set:
                    selected.append((0.0, ch, cq, False))
                    selected_set.add((ch, cq))
                    added_corners.add((ch, cq))
            if added_corners:
                deferred = [item for item in deferred if (item[1], item[2]) not in added_corners]

        # Increment aging ONLY for dirty quads deferred by budget cap.
        for _, h_idx, q_idx, _ in deferred:
            self._dirty_wait_ticks[h_idx, q_idx] += 1

        # Sort selected quads in row-major raster order (h, 4*q) and update belief_ref.
        selected.sort(key=lambda item: (item[1], item[2]))
        selected_coords: List[Tuple[int, int]] = []
        embed_chunks: List[torch.Tensor] = []
        settle_flushed_quads = 0

        for _, h_idx, q_idx, is_settle in selected:
            w0 = 4 * q_idx
            selected_coords.append((h_idx, w0))
            chunk = frame_embeds[h_idx, w0 : w0 + 4, :].detach().clone()
            embed_chunks.append(chunk)
            self.belief_ref[h_idx, w0 : w0 + 4, :] = chunk
            self._dirty_wait_ticks[h_idx, q_idx] = 0
            if is_settle:
                settle_flushed_quads += 1

        visual_embeds = torch.cat(embed_chunks, dim=0)  # [4 * M, D_llm]
        return GateDecision(
            is_keyframe=False,
            quad_coords=selected_coords,
            visual_embeds=visual_embeds,
            dirty_ratio=dirty_ratio,
            needs_confirm_frame=needs_confirm,
            suppressed_cursor_count=suppressed_cursor_count,
            throttled_spinner_count=throttled_spinner_count,
            settle_flushed_quads=settle_flushed_quads,
        )
