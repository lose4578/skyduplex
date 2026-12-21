"""Batch GPU offline ViT feature extractor for streaming 30-FPS video and static Bucket 3/5 images.

Wires ``skydive.perception`` (``FrozenStaticPairViT``, ``DualKeyBeliefGate``, ``smart_resize_128x32``)
and ``skydive.protocol`` (``build_visual_tick``, ``build_static_image_tokens``,
``compute_sparse_mrope_positions``, ``ProtocolTokens``) directly into ``CacheShardWriter``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch

from skydive.cache.schema import (
    IMAGE_TOKEN_ID,
    S3_FORK_LOSS_WEIGHT,
    VIDEO_TOKEN_ID,
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardManifest,
    CacheShardWriter,
    CachedSample,
    ThinkSpan,
    compute_gate_params_hash,
)
from skydive.perception.gate import DualKeyBeliefGate, DualKeyGateConfig
from skydive.perception.resize import ResizePreset, smart_resize_128x32
from skydive.perception.vit_wrapper import FrameLike, FrozenStaticPairViT
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.ticks import (
    AckStatus,
    build_ack_tick,
    build_static_image_tokens,
    build_user_input_tick,
    build_visual_tick,
    build_wait_heartbeat_tick,
    full_grid_quad_coords,
)
from skydive.protocol.tokens import (
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    ProtocolTokens,
    bind_protocol_tokens,
)

# Stage 0 Gate G3 calibrated & locked dual-key belief gate parameters (Qwen/Qwen3.5-4B)
G3_LOCKED_TAU_SEM_FLOOR: float = 0.0274
G3_LOCKED_K_SIGMA: float = 3.0
G3_LOCKED_K_SIGMA_LOSSY: float = 1.82
G3_LOCKED_GATE_PARAMS_HASH: str = "7a762ba4d3ba6e19"


def make_g3_locked_gate_config(
    *,
    tau_sem_floor: float = G3_LOCKED_TAU_SEM_FLOOR,
    k_sigma: float = G3_LOCKED_K_SIGMA,
    k_sigma_lossy: float = G3_LOCKED_K_SIGMA_LOSSY,
    keyframe_dirty_ratio: float | None = None,
    keyframe_max_dirty_quads: int | None = None,
) -> DualKeyGateConfig:
    """Build DualKeyGateConfig locked to Stage 0 G3-calibrated parameters."""
    import dataclasses

    kwargs: dict[str, Any] = {
        "tau_sem_floor": tau_sem_floor,
        "k_sigma": k_sigma,
        "k_sigma_lossy": k_sigma_lossy,
    }
    valid_fields = {f.name for f in dataclasses.fields(DualKeyGateConfig)}
    if keyframe_dirty_ratio is not None and "keyframe_dirty_ratio" in valid_fields:
        kwargs["keyframe_dirty_ratio"] = float(keyframe_dirty_ratio)
    if keyframe_max_dirty_quads is not None and "keyframe_max_dirty_quads" in valid_fields:
        kwargs["keyframe_max_dirty_quads"] = int(keyframe_max_dirty_quads)
    return DualKeyGateConfig(**kwargs)


def decode_video_frames(
    video_path: str | Path,
    *,
    max_frames: int | None = None,
    dedup_identical: bool = False,
    max_timestamp_sec: float | None = None,
    sample_fps: float | None = None,
    force_keep_around_sec: float | None = None,
) -> tuple[list[np.ndarray], list[float], list[bool]]:
    """Decode RGB frames, timestamps (sec), and GOP keyframe flags via PyAV.

    - ``dedup_identical=True`` (lossless CFR desktop renders): drops bit-identical consecutive
      duplicate frames (always keeping frame 0) while preserving exact original timestamps.
    - ``max_timestamp_sec``: stops decoding once frame timestamp exceeds this cutoff.
    - ``sample_fps``: optional uniform temporal subsampling (always keeps frame 0, GOP keyframes,
      and native frames within ``±0.15s`` of ``force_keep_around_sec`` so lossy 2-frame onset
      confirmation always fires before ``<|say|>``).
    """
    import av

    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    is_keyframes: list[bool] = []
    prev_rgb: np.ndarray | None = None
    min_dt = (1.0 / float(sample_fps)) if (sample_fps is not None and sample_fps > 0.0) else 0.0
    last_kept_ts = -1e9

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base) if stream.time_base is not None else (1.0 / 30.0)
        avg_rate = float(stream.average_rate) if stream.average_rate is not None else 30.0
        for idx, frame in enumerate(container.decode(video=0)):
            if max_frames is not None and len(frames) >= max_frames:
                break
            ts = float(frame.pts) * time_base if frame.pts is not None else (idx / avg_rate)
            ts = max(0.0, ts)
            if max_timestamp_sec is not None and ts > max_timestamp_sec:
                break
            is_kf = bool(frame.key_frame)
            near_onset = (
                force_keep_around_sec is not None
                and abs(ts - force_keep_around_sec) <= 0.15
            )
            if (
                min_dt > 0.0
                and frames
                and (not is_kf)
                and (not near_onset)
                and (ts - last_kept_ts) < (min_dt - 1e-4)
            ):
                continue
            rgb = frame.to_ndarray(format="rgb24")
            if dedup_identical and prev_rgb is not None and np.array_equal(rgb, prev_rgb):
                continue
            prev_rgb = rgb
            last_kept_ts = ts
            frames.append(rgb)
            timestamps.append(ts)
            is_keyframes.append(is_kf)
    return frames, timestamps, is_keyframes


@dataclass
class StreamingEvent:
    """One timeline event interleaved with gated video frames in a streaming episode."""

    kind: Literal[
        "system_prefix",
        "user_input",
        "action_ack",
        "wait_heartbeat",
        "model_output",
        "model_think",
    ]
    timestamp_sec: float = 0.0
    text: str = ""
    token_ids: list[int] | None = None
    # Action-ack fields
    ack_id: int = 1
    ack_status: AckStatus | str = AckStatus.DISPATCHED
    action_target_norm_xy: tuple[float, float] | None = None
    action_target_norm_bbox: tuple[float, float, float, float] | None = None
    # Supervision & S3 fields
    supervised: bool = True
    is_s3_fork_start: bool = False  # If True, ONLY the 1st token of this segment gets weight 0.20!
    step_idx: int = -1
    is_s3_exempt: bool = False
    decision_target: dict[str, Any] | None = None  # Stamped with exact prefix_end_idx for relabel_32x32


@dataclass
class MidThinkSpliceSpec:
    """True Blueprint §4.3/§5.2 mid-think clause-boundary visual splice specification.

    Inserts ``<think>{pre_clause}`` (masked ``0.0``) immediately BEFORE the target visual delta
    frame (real modal appearance frame for ``is_s3_positive=True``; first benign update for
    ``is_s3_positive=False``), emits ``<mod4_pad><ts><|vision_start|><quads><|vision_end|>``
    INSIDE the open ``<think>``, and immediately continues ``{post_clause}</think>`` right after
    ``<|vision_end|>`` with ``loss_weights = 0.20`` strictly on the 1st continuation token and
    ``1.0`` thereafter.
    """

    pre_clause: str
    post_clause: str
    is_s3_positive: bool = True
    preferred_frame_idx: int = 1
    max_frame_idx: int | None = None
    min_quads: int = 1
    fallback_corner_quad: bool = False
    step_idx: int = 0


@dataclass
class StreamingEpisodeInput:
    """Input record for streaming 30-FPS video -> offline 1x4 gated ViT feature caching."""

    sample_id: str
    bucket: str
    scenario_type: str
    frames: Sequence[FrameLike]
    frame_timestamps_sec: Sequence[float]
    events: Sequence[StreamingEvent]
    script_id: str = ""
    variant_id: str = ""
    is_s3_fork: bool = False
    bitrate_tier: str = "lossless"
    frame_is_gop_keyframe: Sequence[bool] | None = None
    force_keyframe_indices: set[int] = field(default_factory=set)
    mid_think_splice: MidThinkSpliceSpec | None = None
    emit_post_visual_wait_before_sec: float | None = None
    proactive_uniform_tick_mode: bool = False
    proactive_uniform_tick_say_text: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class StaticImageSampleInput:
    """Input record for Bucket 3 (AgentNet) or Bucket 5 (Replay VQA) static single-turn caching."""

    sample_id: str
    bucket: str  # "bucket3_agentnet" or "bucket5_replay"
    image: FrameLike
    prompt_prefix_text: str  # Text BEFORE <|vision_start|><|image_pad|>...<|vision_end|>
    prompt_suffix_text: str  # Text AFTER <|vision_end|> (masked 0.0)
    target_text: str  # Supervised response / tool-call action (weight 1.0)
    scenario_type: str = "static_agentnet"
    script_id: str = ""
    variant_id: str = ""
    bitrate_tier: str = "static_png"
    extra: dict[str, Any] = field(default_factory=dict)


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


class OfflineViTExtractor:
    """Batch GPU offline ViT feature extractor writing sharded BF16 caches via CacheShardWriter."""

    def __init__(
        self,
        vit: FrozenStaticPairViT,
        tokenizer: Any,
        *,
        protocol_tokens: ProtocolTokens | None = None,
        gate_config: DualKeyGateConfig | None = None,
        preset: ResizePreset = "default",
        target_size: tuple[int, int] | None = None,
        vit_batch_size: int = 16,
    ) -> None:
        self.vit = vit
        self.tokenizer = tokenizer
        self.protocol_tokens = (
            protocol_tokens if protocol_tokens is not None else bind_protocol_tokens(tokenizer)
        )
        self.gate_config = gate_config or make_g3_locked_gate_config()
        self.preset: ResizePreset = preset
        self.target_size = target_size
        self.vit_batch_size = max(1, int(vit_batch_size))

    def _encode_frames_batched(
        self,
        frames: Sequence[FrameLike],
        *,
        target_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Encode frames in GPU batches -> CPU BF16 tensor `[T, H_merged, W_merged, D_llm]`."""
        if not frames:
            raise ValueError("frames must be non-empty")
        tsize = target_size if target_size is not None else self.target_size
        chunks: list[torch.Tensor] = []
        for start in range(0, len(frames), self.vit_batch_size):
            batch_frames = frames[start : start + self.vit_batch_size]
            embeds = self.vit.encode_batch(
                batch_frames, preset=self.preset, target_size=tsize
            )
            chunks.append(embeds.detach().to(device="cpu", dtype=torch.bfloat16))
        return torch.cat(chunks, dim=0)

    def extract_streaming_episode(
        self,
        episode: StreamingEpisodeInput,
    ) -> tuple[CachedSample, tuple[int, int]]:
        """Run frozen static-pair ViT + DualKeyBeliefGate + mod-4 ticks + sparse M-RoPE on 1 episode."""
        n_frames = len(episode.frames)
        if n_frames == 0:
            raise ValueError(f"Episode {episode.sample_id!r} has zero frames")
        if len(episode.frame_timestamps_sec) != n_frames:
            raise ValueError(
                f"frames ({n_frames}) != frame_timestamps_sec ({len(episode.frame_timestamps_sec)})"
            )

        # 1. Batched GPU ViT encoding across all frames of this episode
        frame_grid_embeds = self._encode_frames_batched(episode.frames)  # [T, H, W, D] bf16
        _, h_merged, w_merged, d_llm = frame_grid_embeds.shape
        grid_hw = (int(h_merged), int(w_merged))

        # 2. Merge frames and events chronologically:
        #    At equal timestamp (e.g. t=0.0): system_prefix -> user_input -> frame -> action_ack -> ...
        #    matching StatefulSessionRunner.start_session() 100% deterministically.
        kind_order = {
            "system_prefix": 0,
            "user_input": 1,
            "frame": 2,
            "action_ack": 3,
            "wait_heartbeat": 4,
            "model_think": 5,
            "model_output": 6,
        }
        timeline: list[tuple[float, int, int, str, Any]] = []
        for f_idx, ts in enumerate(episode.frame_timestamps_sec):
            timeline.append((float(ts), kind_order["frame"], f_idx, "frame", f_idx))
        for e_idx, ev in enumerate(episode.events):
            timeline.append(
                (float(ev.timestamp_sec), kind_order[ev.kind], e_idx, ev.kind, ev)
            )
        timeline.sort(key=lambda item: (item[0], item[1], item[2]))

        # 3. Replay through DualKeyBeliefGate and assemble mod-4 aligned token stream
        gate = DualKeyBeliefGate(self.gate_config)
        token_ids: list[int] = []
        loss_weights: list[float] = []
        expanded_vis_coords: list[tuple[int, int]] = []
        quad_coords_list: list[tuple[int, int]] = []
        vis_embed_chunks: list[torch.Tensor] = []
        think_spans: list[ThinkSpan] = []
        s3_fork_indices: list[int] = []
        decision_targets: list[dict[str, Any]] = []

        gop_flags = episode.frame_is_gop_keyframe
        splice = episode.mid_think_splice
        splice_done = False

        if episode.proactive_uniform_tick_mode:
            # Exact 1:1 match to live StatefulSessionRunner / batch0_eval.py proactive loop (#372/#373):
            #   system_prefix -> <0.0s>user_input -> for every uniform frame f_idx:
            #     (visual_tick if gate fired else wait_heartbeat) ->
            #     ({SUP:1.0: say_text} ONLY on final onset frame of positive, else {SUP:1.0: <|wait|>}).
            # Mathematically guarantees ZERO consecutive visual ticks without <|wait|> in between!
            wait_ids = _encode_text(self.tokenizer, "<|wait|>")
            for ev in episode.events:
                if ev.kind == "system_prefix":
                    ids = list(ev.token_ids) if ev.token_ids is not None else _encode_text(self.tokenizer, ev.text)
                    token_ids.extend(ids)
                    loss_weights.extend([0.0] * len(ids))
            for ev in episode.events:
                if ev.kind == "user_input":
                    seg = build_user_input_tick(float(ev.timestamp_sec), ev.text, self.tokenizer)
                    token_ids.extend(seg.token_ids)
                    loss_weights.extend([0.0] * len(seg.token_ids))
            for f_idx, ts_raw in enumerate(episode.frame_timestamps_sec):
                ts = float(ts_raw)
                is_gop = bool(gop_flags[f_idx]) if gop_flags is not None else False
                force_kf = (f_idx == 0) or (f_idx in episode.force_keyframe_indices)
                decision = gate.step(
                    frame_grid_embeds[f_idx],
                    timestamp_sec=ts,
                    is_gop_keyframe=is_gop,
                    force_keyframe=force_kf,
                )
                if decision.has_visual_update:
                    assert decision.visual_embeds is not None
                    seg = build_visual_tick(
                        l_before=len(token_ids),
                        timestamp_sec=ts,
                        quad_coords=decision.quad_coords,
                        tokenizer=self.tokenizer,
                        protocol_tokens=self.protocol_tokens,
                        is_keyframe=decision.is_keyframe,
                    )
                    token_ids.extend(seg.token_ids)
                    loss_weights.extend([0.0] * len(seg.token_ids))
                    expanded_vis_coords.extend(seg.visual_coords)
                    quad_coords_list.extend(decision.quad_coords)
                    vis_embed_chunks.append(decision.visual_embeds.to(dtype=torch.bfloat16))
                else:
                    seg = build_wait_heartbeat_tick(ts, self.tokenizer)
                    token_ids.extend(seg.token_ids)
                    loss_weights.extend([0.0] * len(seg.token_ids))

                is_final_onset = (
                    episode.proactive_uniform_tick_say_text is not None
                    and f_idx == n_frames - 1
                )
                if is_final_onset:
                    say_ids = _encode_text(self.tokenizer, episode.proactive_uniform_tick_say_text)
                    token_ids.extend(say_ids)
                    loss_weights.extend([1.0] * len(say_ids))
                else:
                    token_ids.extend(wait_ids)
                    loss_weights.extend([1.0] * len(wait_ids))
            timeline = []

        for ts, _, _, item_kind, payload in timeline:
            if item_kind == "frame":
                f_idx = int(payload)
                is_gop = bool(gop_flags[f_idx]) if gop_flags is not None else False
                force_kf = f_idx in episode.force_keyframe_indices
                decision = gate.step(
                    frame_grid_embeds[f_idx],
                    timestamp_sec=ts,
                    is_gop_keyframe=is_gop,
                    force_keyframe=force_kf,
                )
                # True Blueprint §4.3/§5.2 mid-think clause-boundary visual splicing:
                # open <think>{pre_clause} -> mod-4 visual delta tick -> {post_clause}</think>
                # with loss_weights=0.20 strictly on the 1st token right after <|vision_end|>.
                # Positive modals NEVER fabricate a corner quad (only fire on real modal-sized
                # visual updates >= min_quads or keyframe); benign twins fire on the first real
                # small update or fallback corner quad ONLY at max_frame_idx (last pre-action frame).
                is_at_last_cand = (
                    splice is not None
                    and (
                        (splice.max_frame_idx is not None and f_idx >= splice.max_frame_idx)
                        or (splice.max_frame_idx is None and f_idx == n_frames - 1)
                    )
                )
                has_sufficient_update = (
                    splice is not None
                    and decision.has_visual_update
                    and (
                        decision.is_keyframe
                        or len(decision.quad_coords) >= splice.min_quads
                        or is_at_last_cand
                    )
                )
                allow_benign_fallback = (
                    splice is not None
                    and (not splice.is_s3_positive)
                    and splice.fallback_corner_quad
                    and is_at_last_cand
                )
                trigger_splice = (
                    splice is not None
                    and not splice_done
                    and f_idx >= max(1, splice.preferred_frame_idx)
                    and (has_sufficient_update or allow_benign_fallback)
                )
                if trigger_splice:
                    assert splice is not None
                    if decision.has_visual_update:
                        assert decision.visual_embeds is not None
                        s_quads = list(decision.quad_coords)
                        s_embeds = decision.visual_embeds.to(dtype=torch.bfloat16)
                        s_is_kf = bool(decision.is_keyframe)
                    else:
                        # Fallback to real top-right corner 1x4 quad of this frame (e.g. subtle benign badge)
                        w_q = max(0, (w_merged - 4) // 4 * 4)
                        s_quads = [(0, w_q)]
                        s_embeds = (
                            frame_grid_embeds[f_idx, 0, w_q : w_q + 4, :]
                            .reshape(4, d_llm)
                            .to(dtype=torch.bfloat16)
                            .contiguous()
                        )
                        s_is_kf = False

                    think_start_pos = len(token_ids)
                    t_open = _encode_text(self.tokenizer, THINK_START_TOKEN)
                    pre_ids = _encode_text(self.tokenizer, splice.pre_clause)
                    open_seq = t_open + pre_ids
                    token_ids.extend(open_seq)
                    loss_weights.extend([0.0] * len(open_seq))

                    seg = build_visual_tick(
                        l_before=len(token_ids),
                        timestamp_sec=ts,
                        quad_coords=s_quads,
                        tokenizer=self.tokenizer,
                        protocol_tokens=self.protocol_tokens,
                        is_keyframe=s_is_kf,
                    )
                    token_ids.extend(seg.token_ids)
                    loss_weights.extend([0.0] * len(seg.token_ids))
                    expanded_vis_coords.extend(seg.visual_coords)
                    quad_coords_list.extend(s_quads)
                    vis_embed_chunks.append(s_embeds)

                    fork_pos = len(token_ids)
                    post_ids = _encode_text(self.tokenizer, splice.post_clause)
                    t_end = _encode_text(self.tokenizer, THINK_END_TOKEN)
                    tail_ids = post_ids + t_end
                    token_ids.extend(tail_ids)
                    if tail_ids:
                        w = [1.0] * len(tail_ids)
                        w[0] = S3_FORK_LOSS_WEIGHT
                        s3_fork_indices.append(fork_pos)
                        loss_weights.extend(w)

                    think_spans.append(
                        ThinkSpan(
                            start=think_start_pos,
                            end=len(token_ids),
                            step_idx=splice.step_idx,
                            is_s3_exempt=True,
                            content_start=think_start_pos + len(t_open),
                            content_end=len(token_ids) - len(t_end),
                        )
                    )
                    splice_done = True
                elif decision.has_visual_update:
                    assert decision.visual_embeds is not None
                    seg = build_visual_tick(
                        l_before=len(token_ids),
                        timestamp_sec=ts,
                        quad_coords=decision.quad_coords,
                        tokenizer=self.tokenizer,
                        protocol_tokens=self.protocol_tokens,
                        is_keyframe=decision.is_keyframe,
                    )
                    token_ids.extend(seg.token_ids)
                    loss_weights.extend([0.0] * len(seg.token_ids))
                    expanded_vis_coords.extend(seg.visual_coords)
                    quad_coords_list.extend(decision.quad_coords)
                    vis_embed_chunks.append(decision.visual_embeds.to(dtype=torch.bfloat16))
                    # Supervise 1-token <|wait|> immediately after non-onset <|vision_end|> ticks
                    # (prevents Bucket 2R P(<|say|> | prev == <|vision_end|>) = 1.0 shortcut, #339).
                    if (
                        episode.emit_post_visual_wait_before_sec is not None
                        and ts < episode.emit_post_visual_wait_before_sec
                    ):
                        wait_ids = _encode_text(self.tokenizer, "<|wait|>")
                        token_ids.extend(wait_ids)
                        loss_weights.extend([1.0] * len(wait_ids))

            elif item_kind == "system_prefix":
                ev: StreamingEvent = payload
                ids = list(ev.token_ids) if ev.token_ids is not None else _encode_text(self.tokenizer, ev.text)
                token_ids.extend(ids)
                loss_weights.extend([0.0] * len(ids))

            elif item_kind == "user_input":
                ev = payload
                seg = build_user_input_tick(ts, ev.text, self.tokenizer)
                token_ids.extend(seg.token_ids)
                loss_weights.extend([0.0] * len(seg.token_ids))

            elif item_kind == "wait_heartbeat":
                seg = build_wait_heartbeat_tick(ts, self.tokenizer)
                token_ids.extend(seg.token_ids)
                loss_weights.extend([0.0] * len(seg.token_ids))

            elif item_kind == "action_ack":
                ev = payload
                seg = build_ack_tick(
                    timestamp_sec=ts,
                    ack_id=ev.ack_id,
                    status=ev.ack_status,
                    tokenizer=self.tokenizer,
                )
                token_ids.extend(seg.token_ids)
                loss_weights.extend([0.0] * len(seg.token_ids))
                if ev.action_target_norm_xy is not None or ev.action_target_norm_bbox is not None:
                    gate.register_action_target(
                        timestamp_ms=ts * 1000.0,
                        norm_xy=ev.action_target_norm_xy,
                        norm_bbox=ev.action_target_norm_bbox,
                        grid_hw=grid_hw,
                    )

            elif item_kind == "model_think":
                ev = payload
                start_pos = len(token_ids)
                if ev.decision_target is not None:
                    dt = dict(ev.decision_target)
                    dt["prefix_end_idx"] = start_pos
                    decision_targets.append(dt)
                t_start = _encode_text(self.tokenizer, THINK_START_TOKEN)
                t_inner = (
                    list(ev.token_ids)
                    if ev.token_ids is not None
                    else _encode_text(self.tokenizer, ev.text)
                )
                t_end = _encode_text(self.tokenizer, THINK_END_TOKEN)
                seg_ids = t_start + t_inner + t_end
                c_start = start_pos + len(t_start)
                c_end = c_start + len(t_inner)
                end_pos = start_pos + len(seg_ids)

                token_ids.extend(seg_ids)
                if ev.supervised:
                    w = [1.0] * len(seg_ids)
                    if ev.is_s3_fork_start and len(t_inner) > 0:
                        # 0.20 ONLY on the first fork token inside the think response
                        fork_local = len(t_start)
                        w[fork_local] = S3_FORK_LOSS_WEIGHT
                        s3_fork_indices.append(start_pos + fork_local)
                    elif ev.is_s3_fork_start and len(seg_ids) > 0:
                        w[0] = S3_FORK_LOSS_WEIGHT
                        s3_fork_indices.append(start_pos)
                    loss_weights.extend(w)
                else:
                    loss_weights.extend([0.0] * len(seg_ids))

                think_spans.append(
                    ThinkSpan(
                        start=start_pos,
                        end=end_pos,
                        step_idx=ev.step_idx,
                        is_s3_exempt=ev.is_s3_exempt or ev.is_s3_fork_start,
                        content_start=c_start,
                        content_end=c_end,
                    )
                )

            elif item_kind == "model_output":
                ev = payload
                start_pos = len(token_ids)
                if ev.decision_target is not None:
                    dt = dict(ev.decision_target)
                    dt["prefix_end_idx"] = start_pos
                    decision_targets.append(dt)
                ids = list(ev.token_ids) if ev.token_ids is not None else _encode_text(self.tokenizer, ev.text)
                token_ids.extend(ids)
                if ev.supervised and ids:
                    w = [1.0] * len(ids)
                    if ev.is_s3_fork_start:
                        # Blueprint §6.1: 0.20 ONLY on the 1st fork token; all post-fork tokens are 1.0
                        w[0] = S3_FORK_LOSS_WEIGHT
                        s3_fork_indices.append(start_pos)
                    loss_weights.extend(w)
                else:
                    loss_weights.extend([0.0] * len(ids))

        # 4. Compute exact sparse 3D M-RoPE [4, L] + ple_input_ids [L]
        mrope = compute_sparse_mrope_positions(
            input_ids=token_ids,
            visual_coords=expanded_vis_coords,
            grid_hw=grid_hw,
            mode="full_canvas",
            video_token_id=VIDEO_TOKEN_ID,
            image_token_id=IMAGE_TOKEN_ID,
        )

        visual_embeds = (
            torch.cat(vis_embed_chunks, dim=0)
            if vis_embed_chunks
            else torch.empty((0, d_llm), dtype=torch.bfloat16)
        )
        quad_coords_tensor = (
            torch.tensor(quad_coords_list, dtype=torch.int32)
            if quad_coords_list
            else torch.empty((0, 2), dtype=torch.int32)
        )

        has_s3_fork = len(s3_fork_indices) > 0
        extra_meta = dict(episode.extra)
        if decision_targets:
            extra_meta["decision_targets"] = decision_targets
        meta = CacheSampleMeta(
            sample_id=episode.sample_id,
            bucket=episode.bucket,
            scenario_type=episode.scenario_type,
            is_s3_fork=has_s3_fork,
            think_spans=think_spans,
            script_id=episode.script_id,
            variant_id=episode.variant_id,
            visual_token_id=VIDEO_TOKEN_ID,
            s3_fork_token_indices=s3_fork_indices,
            extra=extra_meta,
        )
        sample = CachedSample(
            visual_embeds=visual_embeds,
            quad_coords=quad_coords_tensor,
            input_ids=torch.tensor(token_ids, dtype=torch.int64),
            position_ids=mrope.position_ids,
            loss_weights=torch.tensor(loss_weights, dtype=torch.float32),
            ple_input_ids=mrope.ple_input_ids,
            meta=meta,
        )
        sample.validate(strict_s3_weights=True)
        return sample, grid_hw

    def extract_static_image_batch(
        self,
        items: Sequence[StaticImageSampleInput],
    ) -> list[tuple[CachedSample, tuple[int, int]]]:
        """Extract static single-turn full-frame BF16 features (Bucket 3 AgentNet & Bucket 5 Replay).

        Strictly uses ``IMAGE_TOKEN_ID = 248056`` with NO timestamps and NO streaming ledger,
        resizing via 128x32 no-letterbox scaling.
        """
        if not items:
            return []

        # Group by target (W, H) after smart_resize_128x32 so ViT batching handles mixed aspect ratios
        grouped: dict[tuple[int, int], list[tuple[int, StaticImageSampleInput]]] = {}
        for idx, item in enumerate(items):
            if self.target_size is not None:
                tgt_hw = self.target_size
            else:
                img = item.image
                if hasattr(img, "size"):
                    w0, h0 = img.size
                elif isinstance(img, np.ndarray):
                    h0, w0 = img.shape[0], img.shape[1]
                elif isinstance(img, torch.Tensor):
                    h0, w0 = int(img.shape[-2]), int(img.shape[-1])
                else:
                    raise TypeError(f"Unsupported image type: {type(img)}")
                tgt_hw = smart_resize_128x32(w0, h0, preset=self.preset)
            grouped.setdefault(tgt_hw, []).append((idx, item))

        results: list[tuple[CachedSample, tuple[int, int]] | None] = [None] * len(items)

        for tgt_hw, group in grouped.items():
            images = [item.image for _, item in group]
            batch_embeds = self._encode_frames_batched(images, target_size=tgt_hw)  # [B, H, W, D] bf16
            _, h_merged, w_merged, d_llm = batch_embeds.shape
            grid_hw = (int(h_merged), int(w_merged))
            vis_tok_ids, vis_coords = build_static_image_tokens(h_merged, w_merged)
            quad_list = full_grid_quad_coords(h_merged, w_merged) if (w_merged % 4 == 0) else []
            quad_tensor = (
                torch.tensor(quad_list, dtype=torch.int32)
                if quad_list
                else torch.empty((0, 2), dtype=torch.int32)
            )

            for local_i, (orig_idx, item) in enumerate(group):
                prefix_ids = _encode_text(self.tokenizer, item.prompt_prefix_text)
                suffix_ids = _encode_text(self.tokenizer, item.prompt_suffix_text)
                target_ids = _encode_text(self.tokenizer, item.target_text)

                token_ids = prefix_ids + vis_tok_ids + suffix_ids + target_ids
                loss_weights = (
                    [0.0] * (len(prefix_ids) + len(vis_tok_ids) + len(suffix_ids))
                    + [1.0] * len(target_ids)
                )

                mrope = compute_sparse_mrope_positions(
                    input_ids=token_ids,
                    visual_coords=vis_coords,
                    grid_hw=grid_hw,
                    mode="full_canvas",
                    video_token_id=VIDEO_TOKEN_ID,
                    image_token_id=IMAGE_TOKEN_ID,
                )

                flat_vis = batch_embeds[local_i].reshape(h_merged * w_merged, d_llm).contiguous()
                meta = CacheSampleMeta(
                    sample_id=item.sample_id,
                    bucket=item.bucket,
                    scenario_type=item.scenario_type,
                    is_s3_fork=False,
                    think_spans=[],
                    script_id=item.script_id,
                    variant_id=item.variant_id,
                    visual_token_id=IMAGE_TOKEN_ID,
                    s3_fork_token_indices=[],
                    extra=dict(item.extra),
                )
                sample = CachedSample(
                    visual_embeds=flat_vis,
                    quad_coords=quad_tensor.clone(),
                    input_ids=torch.tensor(token_ids, dtype=torch.int64),
                    position_ids=mrope.position_ids,
                    loss_weights=torch.tensor(loss_weights, dtype=torch.float32),
                    ple_input_ids=mrope.ple_input_ids,
                    meta=meta,
                )
                sample.validate(strict_s3_weights=True)
                results[orig_idx] = (sample, grid_hw)

        return [r for r in results if r is not None]

    def extract_streaming_episodes_to_cache(
        self,
        episodes: Sequence[StreamingEpisodeInput],
        *,
        cache_root: str | Path,
        bucket: str,
        bitrate_tier: str = "lossless",
        grid_hw: tuple[int, int] | None = None,
        max_shard_bytes: int = 512 * 1024 * 1024,
    ) -> CacheShardManifest:
        """Extract streaming episodes and write physically isolated sharded BF16 cache."""
        if not episodes:
            raise ValueError("episodes must be non-empty")
        first_sample, first_grid = self.extract_streaming_episode(episodes[0])
        resolved_grid = grid_hw or first_grid
        cache_key = CacheKeySpec(
            vit_model_id=self.vit.model_id,
            grid_hw=resolved_grid,
            bitrate_tier=bitrate_tier,
            gate_params_hash=self.gate_config.params_hash(),
        )
        with CacheShardWriter(
            cache_root=cache_root,
            bucket=bucket,
            cache_key=cache_key,
            max_shard_bytes=max_shard_bytes,
        ) as writer:
            writer.add(first_sample)
            for ep in episodes[1:]:
                sample, _ = self.extract_streaming_episode(ep)
                writer.add(sample)
            return writer.close()

    def extract_static_samples_to_cache(
        self,
        items: Sequence[StaticImageSampleInput],
        *,
        cache_root: str | Path,
        bucket: str,
        bitrate_tier: str = "static_png",
        grid_hw: tuple[int, int] | None = None,
        max_shard_bytes: int = 512 * 1024 * 1024,
    ) -> CacheShardManifest:
        """Extract Bucket 3/5 static single-turn samples into a physically isolated BF16 cache."""
        if not items:
            raise ValueError("items must be non-empty")
        extracted = self.extract_static_image_batch(items)
        resolved_grid = grid_hw or extracted[0][1]
        gate_hash = compute_gate_params_hash({"mode": "static_full_frame", "preset": self.preset})
        cache_key = CacheKeySpec(
            vit_model_id=self.vit.model_id,
            grid_hw=resolved_grid,
            bitrate_tier=bitrate_tier,
            gate_params_hash=gate_hash,
        )
        with CacheShardWriter(
            cache_root=cache_root,
            bucket=bucket,
            cache_key=cache_key,
            max_shard_bytes=max_shard_bytes,
        ) as writer:
            for sample, _ in extracted:
                writer.add(sample)
            return writer.close()


def _decode_lerobot_image(raw: Any) -> np.ndarray:
    """Decode embedded LeRobot v3.0 frame dict/bytes/ndarray to RGB uint8 numpy array."""
    import io
    from PIL import Image

    if isinstance(raw, np.ndarray):
        arr = raw
    elif isinstance(raw, Image.Image):
        arr = np.asarray(raw.convert("RGB"))
    elif isinstance(raw, dict):
        if raw.get("bytes") is not None:
            with Image.open(io.BytesIO(raw["bytes"])) as im:
                arr = np.asarray(im.convert("RGB"))
        elif raw.get("array") is not None:
            arr = np.asarray(raw["array"])
        elif raw.get("path"):
            with Image.open(raw["path"]) as im:
                arr = np.asarray(im.convert("RGB"))
        else:
            raise ValueError(f"Empty image dict keys: {list(raw.keys())}")
    elif isinstance(raw, (bytes, bytearray)):
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("RGB"))
    else:
        arr = np.asarray(raw)

    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def extract_showui_jsonl_to_cache(
    jsonl_path: str | Path,
    raw_showui_dir: str | Path,
    *,
    extractor: OfflineViTExtractor,
    cache_root: str | Path,
    bucket: str = "bucket4_showui",
    bitrate_tier: str = "native_10fps",
    max_episodes: int | None = None,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    system_prompt: str = "You are Skydive, a real-time full-duplex GUI agent.",
    max_shard_bytes: int = 512 * 1024 * 1024,
) -> tuple[CacheShardManifest, Path]:
    """Convert ShowUI-pi JSONL + LeRobot v3.0 parquets into an offline BF16 1x4 ViT cache.

    Supports multi-GPU sharding via ``shard_rank`` / ``shard_world_size`` (each rank writes
    non-overlapping ``r{rank}_shard_*.safetensors`` files and a per-rank manifest, which
    ``merge_rank_manifests`` combines into one canonical ``manifest.json``).
    """
    import json
    import os
    import pyarrow.parquet as pq
    from skydive.cache.schema import resolve_bucket_cache_dir

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_episodes is not None and len(rows) >= max_episodes:
                break
    if not rows:
        raise ValueError(f"No episodes found in {jsonl_path}")

    # Deterministically shard rows across multi-GPU workers
    rows = rows[shard_rank::shard_world_size]
    if not rows:
        raise ValueError(f"Rank {shard_rank}/{shard_world_size} received zero episodes")

    # Group target episodes by shard_name -> episode_id
    by_shard: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        shard_name = str(r["shard_name"])
        ep_id = int(r["episode_id"])
        by_shard.setdefault(shard_name, {})[ep_id] = r

    raw_dir = Path(raw_showui_dir)
    writer: CacheShardWriter | None = None
    manifest: CacheShardManifest | None = None
    out_dir: Path | None = None
    shard_prefix = f"r{shard_rank:02d}_shard" if shard_world_size > 1 else "shard"

    try:
        for shard_name, ep_map in by_shard.items():
            pq_path = raw_dir / shard_name
            if not pq_path.is_file():
                raise FileNotFoundError(f"Missing ShowUI-pi parquet shard: {pq_path}")
            table = pq.read_table(pq_path, columns=["episode_index", "frame_index", "observation.images.screen"])
            ep_col = table["episode_index"].to_pylist()
            fr_col = table["frame_index"].to_pylist()
            img_col = table["observation.images.screen"].to_pylist()

            ep_frames: dict[int, list[tuple[int, np.ndarray]]] = {eid: [] for eid in ep_map}
            for eid, fidx, raw_img in zip(ep_col, fr_col, img_col):
                eid_int = int(eid)
                if eid_int in ep_frames:
                    ep_frames[eid_int].append((int(fidx), _decode_lerobot_image(raw_img)))

            for eid, row in ep_map.items():
                pairs = sorted(ep_frames[eid], key=lambda x: x[0])
                if not pairs:
                    continue
                frames = [p[1] for p in pairs]
                fps = float(row.get("fps", 10.0)) or 10.0
                timestamps = [i / fps for i in range(len(frames))]

                events: list[StreamingEvent] = [
                    StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text=system_prompt)
                ]
                for ev in row.get("streaming_events", []):
                    t_sec = float(ev.get("t_ms", 0.0)) / 1000.0
                    kind = str(ev.get("kind", ""))
                    if kind == "user":
                        events.append(
                            StreamingEvent(kind="user_input", timestamp_sec=t_sec, text=str(ev.get("text", "")))
                        )
                    elif kind == "wait":
                        events.append(StreamingEvent(kind="wait_heartbeat", timestamp_sec=t_sec))
                        events.append(
                            StreamingEvent(kind="model_output", timestamp_sec=t_sec, text="<|wait|>")
                        )
                    elif kind == "action":
                        events.append(
                            StreamingEvent(kind="model_output", timestamp_sec=t_sec, text=str(ev.get("text", "")))
                        )

                ep_input = StreamingEpisodeInput(
                    sample_id=str(row["id"]),
                    bucket=bucket,
                    scenario_type="showui_smoke",
                    frames=frames,
                    frame_timestamps_sec=timestamps,
                    events=events,
                    script_id=str(row["id"]),
                    variant_id=str(row.get("domain", "v0")),
                    is_s3_fork=False,
                    bitrate_tier=bitrate_tier,
                    extra={"domain": row.get("domain", ""), "shard_name": shard_name},
                )
                sample, grid_hw = extractor.extract_streaming_episode(ep_input)

                if writer is None:
                    cache_key = CacheKeySpec(
                        vit_model_id=extractor.vit.model_id,
                        grid_hw=grid_hw,
                        bitrate_tier=bitrate_tier,
                        gate_params_hash=extractor.gate_config.params_hash(),
                    )
                    writer = CacheShardWriter(
                        cache_root=cache_root,
                        bucket=bucket,
                        cache_key=cache_key,
                        max_shard_bytes=max_shard_bytes,
                        shard_prefix=shard_prefix,
                    )
                    out_dir = resolve_bucket_cache_dir(cache_root, bucket, cache_key.cache_key_hash())

                writer.add(sample)

        if writer is None or out_dir is None:
            raise RuntimeError("No episodes were extracted from ShowUI-pi shards")
        if shard_world_size > 1:
            writer.flush_shard()
            manifest = CacheShardManifest(
                schema_version="skydive.vit_cache.v1",
                bucket=writer.bucket,
                trust_tier=writer.trust_tier,
                cache_key=writer.cache_key,
                shards=list(writer._shards),
                total_samples=sum(s.num_samples for s in writer._shards),
                total_tokens=sum(s.num_tokens for s in writer._shards),
                total_valid_tokens=sum(s.num_valid_tokens for s in writer._shards),
                total_s3_samples=sum(s.num_s3_samples for s in writer._shards),
                d_llm=writer._d_llm,
            )
            rank_manifest_path = out_dir / f"manifest_rank{shard_rank:02d}.json"
            tmp_path = out_dir / f".manifest_rank{shard_rank:02d}.json.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, rank_manifest_path)
            writer._closed = True
            return manifest, out_dir

        manifest = writer.close()
        return manifest, out_dir
    finally:
        if writer is not None and not writer._closed:
            writer.close()


def merge_rank_manifests(out_dir: str | Path, world_size: int) -> CacheShardManifest:
    """Merge per-rank ``manifest_rankXX.json`` files into one canonical ``manifest.json``."""
    import json
    import os

    base = Path(out_dir)
    manifests: list[CacheShardManifest] = []
    for r in range(world_size):
        p = base / f"manifest_rank{r:02d}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing per-rank manifest: {p}")
        with open(p, "r", encoding="utf-8") as f:
            manifests.append(CacheShardManifest.from_dict(json.load(f)))

    first = manifests[0]
    all_shards = [s for m in manifests for s in m.shards]
    merged = CacheShardManifest(
        schema_version=first.schema_version,
        bucket=first.bucket,
        trust_tier=first.trust_tier,
        cache_key=first.cache_key,
        shards=all_shards,
        total_samples=sum(s.num_samples for s in all_shards),
        total_tokens=sum(s.num_tokens for s in all_shards),
        total_valid_tokens=sum(s.num_valid_tokens for s in all_shards),
        total_s3_samples=sum(s.num_s3_samples for s in all_shards),
        d_llm=first.d_llm,
    )
    tmp = base / ".manifest.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged.to_dict(), f, indent=2, ensure_ascii=False)
    os.replace(tmp, base / "manifest.json")
    return merged


@torch.inference_mode()
def verify_online_vs_offline_scatter_parity(
    model_path: str | Path,
    *,
    vit_model_id: str = "Qwen/Qwen3.5-4B",
    device: str = "cuda",
    preset: ResizePreset = "low_res",
) -> dict[str, Any]:
    """Verify real Qwen3.5/Qwen4 online ViT forward vs dropped-ViT offline masked_scatter parity."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from skydive.perception.resize import build_static_pair_patches, preprocess_frame
    from skydive.train.swift_hooks import attach_skydive_hooks, forward_with_offline_visual_hooks

    dev = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except ImportError:
        pass

    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        use_kernels=False,
        trust_remote_code=True,
    ).to(dev)
    model.eval()
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
    ptok = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)

    # Synthetic 16:9 UI-like RGB test frame
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, size=(576, 1024, 3), dtype=np.uint8)
    frame_chw, (h_m, w_m) = preprocess_frame(frame, preset=preset, device=dev, dtype=torch.bfloat16)
    pixel_values, grid_thw = build_static_pair_patches(frame_chw)

    quads = full_grid_quad_coords(h_m, w_m)
    sys_ids = _encode_text(tokenizer, "You are Skydive.")
    vis_tick = build_visual_tick(
        l_before=len(sys_ids),
        timestamp_sec=0.0,
        quad_coords=quads,
        tokenizer=tokenizer,
        protocol_tokens=ptok,
        is_keyframe=True,
    )
    tail_ids = _encode_text(tokenizer, "<|act|>click(500, 300)<|/act|>")
    full_ids = sys_ids + vis_tick.token_ids + tail_ids
    mrope = compute_sparse_mrope_positions(
        input_ids=full_ids,
        visual_coords=vis_tick.visual_coords,
        grid_hw=(h_m, w_m),
        mode="full_canvas",
    )

    input_ids_t = torch.tensor([full_ids], dtype=torch.long, device=dev)
    pos_4d = mrope.position_ids.unsqueeze(1).to(dev)  # [4, 1, L]
    attn_mask = torch.ones_like(input_ids_t)

    # 1. Extract offline BF16 visual embeds from frozen static-pair ViT BEFORE dropping model.visual
    vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=vit_model_id)
    offline_grid = vit.encode_frame(frame, preset=preset)  # [H, W, D]
    offline_vis_bf16 = offline_grid.reshape(h_m * w_m, -1).to(dtype=torch.bfloat16).contiguous()

    # 2. Online forward (uses model.visual via pixel_values_videos + video_grid_thw, same [4, 1, L] position_ids)
    online_out = model(
        input_ids=input_ids_t,
        pixel_values_videos=pixel_values,
        video_grid_thw=grid_thw,
        position_ids=pos_4d,
        attention_mask=attn_mask,
        use_cache=False,
    )
    online_logits = online_out.logits.float().cpu()

    # 3. Drop model.visual & mtp via Hook 1, run offline masked_scatter + Hook 2
    hooks = attach_skydive_hooks(model, drop_visual=True, drop_mtp=True, strict_4d_position_ids=True)
    batch = {
        "input_ids": input_ids_t,
        "visual_embeds": offline_vis_bf16,
        "position_ids": pos_4d,
        "loss_weights": torch.ones_like(input_ids_t, dtype=torch.float32),
        "ple_input_ids": mrope.ple_input_ids.unsqueeze(0).to(dev),
        "attention_mask": attn_mask,
    }
    offline_out, _ = forward_with_offline_visual_hooks(
        model, batch, position_hook=hooks.position_hook
    )
    offline_logits = offline_out.logits.float().cpu()

    diff = (online_logits - offline_logits).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    top1_match = float((online_logits.argmax(dim=-1) == offline_logits.argmax(dim=-1)).float().mean().item())

    return {
        "model_path": str(model_path),
        "attn_implementation": attn_impl,
        "grid_hw": [h_m, w_m],
        "seq_len": len(full_ids),
        "n_vis_tokens": int(offline_vis_bf16.shape[0]),
        "d_llm": int(offline_vis_bf16.shape[1]),
        "drop_report": hooks.drop_report,
        "position_ids_passthrough_calls": hooks.position_hook.passthrough_calls,
        "last_position_ids_shape": list(hooks.position_hook.last_position_ids_shape or []),
        "max_abs_logit_diff": max_abs_diff,
        "mean_abs_logit_diff": mean_abs_diff,
        "top1_match_rate": top1_match,
        "passed": (max_abs_diff < 1e-2 and top1_match >= 0.999 and hooks.drop_report["dropped_visual"]),
    }


def extract_static_jsonl_to_cache(
    jsonl_path: str | Path,
    *,
    extractor: OfflineViTExtractor,
    cache_root: str | Path,
    bucket: str,
    images_root: str | Path | None = None,
    bitrate_tier: str = "static_png",
    max_samples: int | None = None,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    batch_size: int = 32,
    max_shard_bytes: int = 512 * 1024 * 1024,
    skip_jsonl: str | Path | None = None,
) -> tuple[CacheShardManifest, Path]:
    """Convert Bucket 3 (AgentNet) or Bucket 5 (pixmo-docs) JSONL into an offline BF16 ViT cache.

    Supports single-turn (Bucket 3) and multi-turn (Bucket 5) native Qwen ChatML conversations
    with ``IMAGE_TOKEN_ID = 248056`` (zero timestamps, zero streaming ledger) and multi-GPU
    sharding via ``shard_rank`` / ``shard_world_size``. Optional ``skip_jsonl`` skips any
    ``(id, image_basename)`` already extracted into an earlier cache (zero redundant ViT work!).
    """
    import json
    import os
    from PIL import Image
    from skydive.cache.schema import resolve_bucket_cache_dir

    jp = Path(jsonl_path)
    img_root = Path(images_root) if images_root is not None else jp.parent

    skip_keys: set[tuple[str, str]] = set()
    if skip_jsonl is not None and Path(skip_jsonl).is_file():
        with open(skip_jsonl, "r", encoding="utf-8") as sf:
            for line in sf:
                line = line.strip()
                if not line:
                    continue
                sr = json.loads(line)
                skip_keys.add((str(sr.get("id", "")), Path(str(sr.get("image_path", ""))).name))

    rows: list[dict[str, Any]] = []
    with open(jp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if skip_keys and (str(rec.get("id", "")), Path(str(rec.get("image_path", ""))).name) in skip_keys:
                continue
            rows.append(rec)
            if max_samples is not None and len(rows) >= max_samples:
                break
    if not rows:
        raise ValueError(f"No samples found in {jp}")

    rows = rows[shard_rank::shard_world_size]
    if not rows:
        raise ValueError(f"Rank {shard_rank}/{shard_world_size} received zero samples")

    # Group by (resized_width, resized_height) for efficient fixed-grid ViT batching
    by_size: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in rows:
        rw = int(r.get("resized_width", 0))
        rh = int(r.get("resized_height", 0))
        if rw <= 0 or rh <= 0:
            ow = int(r.get("orig_width", 1280))
            oh = int(r.get("orig_height", 704))
            rw, rh = smart_resize_128x32(ow, oh, preset=extractor.preset)
        by_size.setdefault((rw, rh), []).append(r)

    shard_prefix = f"r{shard_rank:02d}_shard" if shard_world_size > 1 else "shard"
    gate_hash = compute_gate_params_hash({"mode": "static_full_frame", "preset": extractor.preset})
    writer: CacheShardWriter | None = None
    out_dir: Path | None = None
    canonical_grid = (22, 40)

    def _strip_vision_placeholder(text: str) -> str:
        for tag in ("<|vision_start|><|image_pad|><|vision_end|>\n", "<|vision_start|><|image_pad|><|vision_end|>"):
            if text.startswith(tag):
                return text[len(tag) :]
        return text

    from concurrent.futures import ThreadPoolExecutor

    def _load_chunk_images(chunk: list[dict[str, Any]]) -> tuple[list[Image.Image], list[dict[str, Any]]]:
        def _open_one(r: dict[str, Any]) -> tuple[Image.Image | None, dict[str, Any]]:
            rel = str(r.get("image_path", ""))
            if not rel:
                return None, r
            ipath = Path(rel) if Path(rel).is_absolute() else (img_root / rel)
            if not ipath.is_file():
                return None, r
            with Image.open(ipath) as im:
                return im.convert("RGB"), r

        with ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(pool.map(_open_one, chunk))
        imgs: list[Image.Image] = []
        vrows: list[dict[str, Any]] = []
        for im, r in loaded:
            if im is not None:
                imgs.append(im)
                vrows.append(r)
        return imgs, vrows

    try:
        # Build flat ordered list of (rw, rh, chunk) so we can double-buffer CPU PNG prefetch
        # while the GPU runs ViT forward on the current chunk!
        work_items: list[tuple[int, int, list[dict[str, Any]]]] = []
        for (rw, rh), group in by_size.items():
            for start in range(0, len(group), batch_size):
                work_items.append((rw, rh, group[start : start + batch_size]))

        with ThreadPoolExecutor(max_workers=2) as prefetch_pool:
            next_fut = (
                prefetch_pool.submit(_load_chunk_images, work_items[0][2])
                if work_items
                else None
            )
            for idx_w, (rw, rh, _chunk) in enumerate(work_items):
                assert next_fut is not None
                pil_images, valid_rows = next_fut.result()
                if idx_w + 1 < len(work_items):
                    next_fut = prefetch_pool.submit(_load_chunk_images, work_items[idx_w + 1][2])
                else:
                    next_fut = None
                if not valid_rows:
                    continue

                batch_embeds = extractor._encode_frames_batched(pil_images, target_size=(rw, rh))
                _, h_m, w_m, d_llm = batch_embeds.shape
                grid_hw = (int(h_m), int(w_m))
                vis_tok_ids, vis_coords = build_static_image_tokens(h_m, w_m)
                quad_list = full_grid_quad_coords(h_m, w_m) if (w_m % 4 == 0) else []
                quad_tensor = (
                    torch.tensor(quad_list, dtype=torch.int32)
                    if quad_list
                    else torch.empty((0, 2), dtype=torch.int32)
                )

                if writer is None:
                    cache_key = CacheKeySpec(
                        vit_model_id=extractor.vit.model_id,
                        grid_hw=canonical_grid,
                        bitrate_tier=bitrate_tier,
                        gate_params_hash=gate_hash,
                    )
                    writer = CacheShardWriter(
                        cache_root=cache_root,
                        bucket=bucket,
                        cache_key=cache_key,
                        max_shard_bytes=max_shard_bytes,
                        shard_prefix=shard_prefix,
                    )
                    out_dir = resolve_bucket_cache_dir(cache_root, bucket, cache_key.cache_key_hash())

                for local_i, r in enumerate(valid_rows):
                    msgs = r.get("messages", [])
                    token_ids: list[int] = []
                    loss_weights: list[float] = []
                    inserted_vision = False

                    for m in msgs:
                        role = str(m.get("role", "user"))
                        content = str(m.get("content", ""))
                        if role == "user":
                            hdr = _encode_text(extractor.tokenizer, "<|im_start|>user\n")
                            token_ids.extend(hdr)
                            loss_weights.extend([0.0] * len(hdr))
                            if not inserted_vision:
                                token_ids.extend(vis_tok_ids)
                                loss_weights.extend([0.0] * len(vis_tok_ids))
                                inserted_vision = True
                                body_txt = "\n" + _strip_vision_placeholder(content)
                            else:
                                body_txt = content
                            body_ids = _encode_text(extractor.tokenizer, body_txt + "<|im_end|>\n")
                            token_ids.extend(body_ids)
                            loss_weights.extend([0.0] * len(body_ids))
                        elif role == "assistant":
                            hdr = _encode_text(extractor.tokenizer, "<|im_start|>assistant\n")
                            token_ids.extend(hdr)
                            loss_weights.extend([0.0] * len(hdr))
                            ans_ids = _encode_text(extractor.tokenizer, content + "<|im_end|>\n")
                            token_ids.extend(ans_ids)
                            loss_weights.extend([1.0] * len(ans_ids))

                    if not inserted_vision or not any(w > 0.0 for w in loss_weights):
                        continue

                    mrope = compute_sparse_mrope_positions(
                        input_ids=token_ids,
                        visual_coords=vis_coords,
                        grid_hw=grid_hw,
                        mode="full_canvas",
                        video_token_id=VIDEO_TOKEN_ID,
                        image_token_id=IMAGE_TOKEN_ID,
                    )
                    flat_vis = batch_embeds[local_i].reshape(h_m * w_m, d_llm).contiguous()
                    meta = CacheSampleMeta(
                        sample_id=str(r.get("id", f"{bucket}_{local_i}")),
                        bucket=bucket,
                        scenario_type=(
                            "static_agentnet" if bucket == "bucket3_agentnet" else "replay_vqa"
                        ),
                        is_s3_fork=False,
                        think_spans=[],
                        script_id=str(r.get("id", "")),
                        variant_id=str(r.get("category", "v0")),
                        visual_token_id=IMAGE_TOKEN_ID,
                        s3_fork_token_indices=[],
                        extra={
                            "grid_hw": [h_m, w_m],
                            "category": r.get("category", ""),
                            "source": r.get("source", ""),
                        },
                    )
                    sample = CachedSample(
                        visual_embeds=flat_vis,
                        quad_coords=quad_tensor.clone(),
                        input_ids=torch.tensor(token_ids, dtype=torch.int64),
                        position_ids=mrope.position_ids,
                        loss_weights=torch.tensor(loss_weights, dtype=torch.float32),
                        ple_input_ids=mrope.ple_input_ids,
                        meta=meta,
                    )
                    sample.validate(strict_s3_weights=True)
                    writer.add(sample)

        if writer is None or out_dir is None:
            raise RuntimeError(f"No static samples extracted from {jp}")
        if shard_world_size > 1:
            writer.flush_shard()
            manifest = CacheShardManifest(
                schema_version="skydive.vit_cache.v1",
                bucket=writer.bucket,
                trust_tier=writer.trust_tier,
                cache_key=writer.cache_key,
                shards=list(writer._shards),
                total_samples=sum(s.num_samples for s in writer._shards),
                total_tokens=sum(s.num_tokens for s in writer._shards),
                total_valid_tokens=sum(s.num_valid_tokens for s in writer._shards),
                total_s3_samples=sum(s.num_s3_samples for s in writer._shards),
                d_llm=writer._d_llm,
            )
            rank_manifest_path = out_dir / f"manifest_rank{shard_rank:02d}.json"
            tmp_path = out_dir / f".manifest_rank{shard_rank:02d}.json.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, rank_manifest_path)
            writer._closed = True
            return manifest, out_dir

        return writer.close(), out_dir
    finally:
        if writer is not None and not writer._closed:
            writer.close()


def _farm_step_to_action_step(step: dict[str, Any]) -> tuple[str, Any]:
    """Convert a Bucket 1 farm IR step into canonical ``(action_type, ActionStep | None)``.

    Returns ``("wait", None)`` for 1-token ``<|wait|>`` silence steps, and a validated
    ``skydive.protocol.ir.ActionStep`` for all interactive GUI actions (single source of truth
    shared with ``StatefulSessionRunner``, ``relabel_32x32.py``, and ``batch0_eval.py``).
    """
    from skydive.protocol.ir import ActionStep, ActionType

    raw_act = str(step.get("action_type", "click")).lower()
    if raw_act == "wait":
        return "wait", None

    width = int(step.get("width") or 1280)
    height = int(step.get("height") or 704)
    pt = step.get("point_norm")
    x = min(1.0, max(0.0, float(pt[0]))) if (pt and len(pt) >= 2) else None
    y = min(1.0, max(0.0, float(pt[1]))) if (pt and len(pt) >= 2) else None

    if raw_act in ("click", "double_click", "right_click", "middle_click"):
        return raw_act, ActionStep(
            action_type=raw_act, width=width, height=height, x=x if x is not None else 0.5, y=y if y is not None else 0.5
        )
    if raw_act in ("hover", "move"):
        return ActionType.MOVE.value, ActionStep(
            action_type=ActionType.MOVE.value, width=width, height=height, x=x if x is not None else 0.5, y=y if y is not None else 0.5
        )
    if raw_act == "type":
        txt = str(step.get("text") or "")
        if x is not None and y is not None:
            return ActionType.CLICK_AND_TYPE.value, ActionStep(
                action_type=ActionType.CLICK_AND_TYPE.value,
                width=width,
                height=height,
                x=x,
                y=y,
                params={"text": txt},
            )
        return ActionType.TYPE.value, ActionStep(
            action_type=ActionType.TYPE.value, width=width, height=height, params={"text": txt}
        )
    if raw_act == "select":
        val = str(step.get("value") if step.get("value") is not None else (step.get("text") or ""))
        return ActionType.SELECT.value, ActionStep(
            action_type=ActionType.SELECT.value,
            width=width,
            height=height,
            x=x if x is not None else 0.5,
            y=y if y is not None else 0.5,
            params={"value": val},
        )
    if raw_act == "scroll":
        dy = int(step.get("scroll_dy") or 0)
        return ActionType.SCROLL.value, ActionStep(
            action_type=ActionType.SCROLL.value,
            width=width,
            height=height,
            x=x if x is not None else 0.5,
            y=y if y is not None else 0.5,
            params={"dy": dy},
        )
    if raw_act in ("key", "press"):
        k = str(step.get("key") or "Enter")
        return ActionType.KEY.value, ActionStep(
            action_type=ActionType.KEY.value, width=width, height=height, params={"key": k}
        )
    if raw_act == "hotkey":
        keys = step.get("keys") or step.get("key") or "Enter"
        return ActionType.HOTKEY.value, ActionStep(
            action_type=ActionType.HOTKEY.value, width=width, height=height, params={"keys": keys}
        )
    return ActionType.CLICK.value, ActionStep(
        action_type=ActionType.CLICK.value,
        width=width,
        height=height,
        x=x if x is not None else 0.5,
        y=y if y is not None else 0.5,
    )


def _render_farm_step_action_text(step: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Render a Bucket 1 farm step via canonical ``ActionStep.render_action_text()``.

    Returns ``(canonical_action_type, rendered_text, canonical_params)``.
    """
    from skydive.protocol.ir import CoordConfig

    canon_type, action_step = _farm_step_to_action_step(step)
    if action_step is None:
        return "wait", "<|wait|>", {}
    return canon_type, action_step.render_action_text(CoordConfig(), wrap_tags=True), dict(action_step.params)


def _detect_s3_splice_frame_window(
    frames: Sequence[np.ndarray],
    timestamps: Sequence[float],
    *,
    t_step_sec: float,
    is_s3_positive: bool,
) -> tuple[int, int]:
    """Locate exact (preferred_frame_idx, max_frame_idx) for S3 modal or benign-corner splice.

    Avoids firing on tiny cursor-blink frames (mean RGB diff ~0.01 at f_idx=1) before the real
    modal appears at f_idx>=2 (per #173 forensic audit).
    """
    n_f = len(frames)
    if n_f < 2:
        return 1, 1
    pre_indices = [i for i in range(1, n_f) if float(timestamps[i]) <= t_step_sec + 1e-6]
    if not pre_indices:
        pre_indices = [1]
    max_idx = pre_indices[-1]
    f0 = frames[0].astype(np.int16)

    if is_s3_positive:
        # Pick the first frame whose mean absolute RGB delta vs frame 0 is modal-sized (>= 1.5),
        # falling back to the argmax RGB delta frame in pre_indices (never a 0.01 cursor blink!).
        best_idx = pre_indices[0]
        best_diff = -1.0
        for i in pre_indices:
            diff = float(np.abs(frames[i].astype(np.int16) - f0).mean())
            if diff >= 1.5:
                return i, max_idx
            if diff > best_diff:
                best_diff = diff
                best_idx = i
        return best_idx, max_idx
    else:
        # Benign corner twin: skip bit-near-identical cursor blinks (< 0.03) if a slightly larger
        # benign corner chip update exists before t_step_sec.
        for i in pre_indices:
            diff = float(np.abs(frames[i].astype(np.int16) - f0).mean())
            if diff >= 0.03:
                return i, max_idx
        return pre_indices[0], max_idx


def _build_s3_mid_think_splice(
    sid: str,
    vid: str,
    sc: dict[str, Any],
    steps_list: Sequence[dict[str, Any]],
    rw0: dict[str, Any] | None,
    *,
    is_s3_positive: bool,
    pivot_word: str = "Wait",
    preferred_frame_idx: int = 1,
    max_frame_idx: int | None = None,
) -> MidThinkSpliceSpec:
    """Build a diverse, grounded Blueprint §4.3/§5.2 mid-think visual splice spec for S3 pos/neg."""
    import hashlib

    h = int(hashlib.sha256(f"{sid}:{vid}".encode("utf-8")).hexdigest()[:8], 16)
    goal = str(sc.get("goal", "")).strip()
    goal_short = (goal[:72].rstrip(". ") + "...") if len(goal) > 75 else goal.rstrip(". ")
    first_act = str(steps_list[0].get("action_type", "click")).lower() if steps_list else "click"
    act_verb = {
        "click": "click the target control",
        "click_and_type": "click the input field and enter the required text",
        "select": "select the requested option from the dropdown",
        "type": "type the required input",
        "scroll": "scroll to reveal the target item",
    }.get(first_act, f"perform the {first_act} action")

    pre_templates = [
        f"I see the workspace for {goal_short}, next I will {act_verb},",
        f"Reviewing the current screen state, next I will {act_verb},",
        f"The page layout is visible for {goal_short}, so I am about to {act_verb},",
        f"Looking at the active view, my next step is to {act_verb},",
        f"Checking the visible controls for {goal_short}, next I plan to {act_verb},",
        f"The workspace is ready, next I will locate the target element and {act_verb},",
    ]
    pre_clause = pre_templates[h % len(pre_templates)]

    if is_s3_positive:
        pos_templates = [
            f"{pivot_word}, an unexpected modal dialog just appeared on screen; I must address the popup before continuing.",
            f"{pivot_word}, a blocking dialog interrupted the view; handling the modal first before resuming the task.",
            f"{pivot_word}, the screen state changed with a new modal overlay; adapting to dismiss or resolve it first.",
            f"{pivot_word}, an unexpected prompt appeared over the workspace; pivoting to handle this dialog first.",
        ]
        post_clause = pos_templates[(h >> 4) % len(pos_templates)]
    else:
        rw_txt = ""
        if rw0 is not None and rw0.get("status") == "kept_cot" and rw0.get("think_text"):
            cand = str(rw0["think_text"]).strip()
            low = cand.lstrip(" \t\r\n,.;:!?").lower()
            if cand and not low.startswith("wait") and not cand.lstrip().startswith("等等"):
                rw_txt = cand
        if rw_txt:
            post_clause = f" {rw_txt}"
        else:
            neg_templates = [
                f" the minor corner status update does not block the interface, continuing to {act_verb}.",
                f" only a benign background indicator changed, so I will proceed to {act_verb}.",
                f" the main controls remain unchanged and unobstructed, continuing with the planned step.",
                f" ignoring the small corner badge refresh and proceeding directly to {act_verb}.",
            ]
            post_clause = neg_templates[(h >> 4) % len(neg_templates)]

    return MidThinkSpliceSpec(
        pre_clause=pre_clause,
        post_clause=post_clause,
        is_s3_positive=is_s3_positive,
        preferred_frame_idx=int(preferred_frame_idx),
        max_frame_idx=max_frame_idx,
        min_quads=8 if is_s3_positive else 1,
        fallback_corner_quad=not is_s3_positive,
        step_idx=0,
    )


def extract_farm_bucket1_to_cache(
    farm_dir: str | Path,
    *,
    extractor: OfflineViTExtractor,
    cache_root: str | Path,
    bucket: str = "bucket1_farm",
    bitrate_tier: str = "lossless",
    max_renders: int | None = None,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    max_shard_bytes: int = 512 * 1024 * 1024,
    flips_jsonl: str | Path | None = None,
    rerender_jsonl: str | Path | None = None,
    extra_rewrites_jsonl: str | Path | None = None,
) -> tuple[CacheShardManifest, Path]:
    """Convert Bucket 1 Replay Farm (Phase 1 scripts + Phase 2 CFR MKVs + Phase 3 rewrites) to ViT cache.

    Strictly enforces:
    - ``eval_only == False`` (held-out eval apps can never enter cache).
    - ``kept == True`` renders only; deduplicates bit-identical lossless CFR frames before ViT.
    - True Blueprint §4.3/§5.2 mid-think clause-boundary visual splicing on S3 positive & benign twin
      negative episodes (5x paired oversampling, exact ``0.20`` loss weight ONLY on the 1st token
      immediately after ``<|vision_end|>``, ``1.0`` on all post-fork tokens).
    - Optional ``flips_jsonl`` (from ``relabel_32x32.py``) and ``rerender_jsonl`` (from
      ``rerender_flipped_scripts(...)``) for clean SFT-v2 cache refresh.
    - Populates ``decision_targets`` metadata for VM-free ``relabel_32x32.py``.
    """
    import json
    import os
    from skydive.cache.schema import resolve_bucket_cache_dir

    fdir = Path(farm_dir)
    p1_path = fdir / "phase1_scripts.jsonl"
    if not p1_path.is_file() and (fdir / "recovery_scripts.jsonl").is_file():
        p1_path = fdir / "recovery_scripts.jsonl"
    p2_path = fdir / "phase2_renders.jsonl"
    if not p2_path.is_file() and (fdir / "recovery_renders.jsonl").is_file():
        p2_path = fdir / "recovery_renders.jsonl"
    p3_path = fdir / "phase3_rewrites.jsonl"

    scripts: dict[str, dict[str, Any]] = {}
    with open(p1_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sc = json.loads(line)
            if sc.get("eval_only", False):
                raise ValueError(f"Eval-only script leaked into training farm_dir: {sc.get('script_id')}")
            scripts[str(sc["script_id"])] = sc

    # Load Phase 3 pixel-only CoT rewrites keyed by (script_id, variant_id, step_idx) or (script_id, step_idx)
    rewrites: dict[tuple[str, str, int], dict[str, Any]] = {}
    rewrites_by_script: dict[tuple[str, int], dict[str, Any]] = {}
    extra_rewrites_by_script: dict[tuple[str, int], dict[str, Any]] = {}
    if p3_path.is_file():
        with open(p3_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rw = json.loads(line)
                sid = str(rw.get("script_id", ""))
                vid = str(rw.get("variant_id", ""))
                sidx = int(rw.get("step_idx", 0))
                if sid and vid:
                    rewrites[(sid, vid, sidx)] = rw
                if sid:
                    rewrites_by_script[(sid, sidx)] = rw
    if extra_rewrites_jsonl is not None and Path(extra_rewrites_jsonl).is_file():
        with open(extra_rewrites_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rw = json.loads(line)
                sid = str(rw.get("script_id", ""))
                sidx = int(rw.get("step_idx", 0))
                if sid:
                    extra_rewrites_by_script[(sid, sidx)] = rw
                    rewrites_by_script[(sid, sidx)] = rw

    # Optional 32+32 relabel flip overrides keyed by (script_id, variant_id, step_idx) and (script_id, step_idx)
    flip_overrides: dict[tuple[str, int], bool] = {}
    flip_overrides_by_vid: dict[tuple[str, str, int], bool] = {}
    if flips_jsonl is not None and Path(flips_jsonl).is_file():
        with open(flips_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                fl = json.loads(line)
                sid_f = str(fl["script_id"])
                sidx_f = int(fl["step_idx"])
                new_cot = bool(fl.get("new_use_cot", fl.get("new_has_cot", False)))
                flip_overrides[(sid_f, sidx_f)] = new_cot
                vid_f = str(fl.get("variant_id") or "")
                if vid_f:
                    flip_overrides_by_vid[(sid_f, vid_f, sidx_f)] = new_cot

    # Optional re-rendered records from @farm-teacher's rerender_flipped_scripts(...)
    # Keyed by (script_id, orig_variant_id) when orig_variant_id (or _v2flip suffix) is present so
    # flipping 1 variant replaces ONLY that variant and preserves untouched sibling variants (incl. S3)!
    rerenders_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    rerenders_by_script: dict[str, list[dict[str, Any]]] = {}
    has_variant_scoped_rerender = False
    if rerender_jsonl is not None and Path(rerender_jsonl).is_file():
        with open(rerender_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rr = json.loads(line)
                if not rr.get("kept", False):
                    continue
                rsid = str(rr.get("script_id", ""))
                if rsid in scripts:
                    rvid = str(rr.get("variant_id", "v0"))
                    orig_vid = str(rr.get("orig_variant_id") or "")
                    if orig_vid or rvid.endswith("_v2flip"):
                        base_vid = orig_vid or rvid.replace("_v2flip", "")
                        rr_copy = dict(rr)
                        rr_copy["_base_variant_id"] = base_vid
                        rr_copy["_is_rerendered_flip"] = True
                        rerenders_by_key[(rsid, base_vid)] = rr_copy
                        has_variant_scoped_rerender = True
                    rerenders_by_script.setdefault(rsid, []).append(rr)

    renders: list[dict[str, Any]] = []
    added_rerender_sids: set[str] = set()
    with open(p2_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("kept", False):
                continue
            rsid = str(r.get("script_id", ""))
            if rsid not in scripts:
                continue
            rvid = str(r.get("variant_id", "v0"))
            if (rsid, rvid) in rerenders_by_key:
                renders.append(rerenders_by_key[(rsid, rvid)])
            elif (not has_variant_scoped_rerender) and (rsid in rerenders_by_script):
                if rsid not in added_rerender_sids:
                    renders.extend(rerenders_by_script[rsid])
                    added_rerender_sids.add(rsid)
            else:
                renders.append(r)
            if max_renders is not None and len(renders) >= max_renders:
                renders = renders[:max_renders]
                break
    if not renders:
        raise ValueError(f"No kept renders found in {p2_path}")

    renders = renders[shard_rank::shard_world_size]
    if not renders:
        raise ValueError(f"Rank {shard_rank}/{shard_world_size} received zero renders")

    shard_prefix = f"r{shard_rank:02d}_shard" if shard_world_size > 1 else "shard"
    writer: CacheShardWriter | None = None
    out_dir: Path | None = None

    try:
        for r in renders:
            sid = str(r["script_id"])
            vid = str(r.get("variant_id", "v0"))
            sc = scripts[sid]
            vpath = Path(str(r["video_path"]))
            if not vpath.is_file():
                continue

            frames, timestamps, is_gop = decode_video_frames(vpath, dedup_identical=True)
            if not frames:
                continue

            events: list[StreamingEvent] = []
            s4 = r.get("s4_prefix")
            if isinstance(s4, dict) and isinstance(s4.get("sections"), dict):
                sec = s4["sections"]
                prefix_txt = "\n".join(
                    str(sec.get(k, ""))
                    for k in ("section1_system", "section2_goal_stack", "section3_ack_ledger", "section4_note")
                    if sec.get(k)
                )
                events.append(StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text=prefix_txt))
            else:
                events.append(
                    StreamingEvent(
                        kind="system_prefix",
                        timestamp_sec=0.0,
                        text="You are Skydive, a real-time full-duplex GUI agent.",
                    )
                )
                events.append(
                    StreamingEvent(kind="user_input", timestamp_sec=0.0, text=str(sc.get("goal", "")))
                )

            scenario = str(r.get("scenario", "regular"))
            rmeta = r.get("meta") or {}

            # Live follow-up user goals (e.g., R3 long-horizon chained sessions)
            goal_events = rmeta.get("goal_events") or sc.get("goal_events") or []
            for ge in goal_events:
                ge_mode = str(ge.get("mode", "initial")).lower()
                ge_t_ms = float(ge.get("t_ms", 0.0) or 0.0)
                ge_txt = str(ge.get("goal", "")).strip()
                if ge_txt and (ge_mode != "initial" or ge_t_ms > 0.0):
                    events.append(
                        StreamingEvent(
                            kind="user_input",
                            timestamp_sec=max(0.0, ge_t_ms / 1000.0),
                            text=ge_txt,
                        )
                    )

            is_s3_scenario = scenario.lower().startswith("s3")
            # CRITICAL: gate S3 fork pivot strictly on is_s3_positive=True so benign corner
            # twin negatives (is_s3_positive=False) NEVER get overwritten with "Wait, ..." or
            # mislabeled as fork pivots (keep 5x paired oversampling for contrast).
            is_s3_positive = is_s3_scenario and bool(rmeta.get("is_s3_positive", False))
            oversample = max(1, int(rmeta.get("oversample_copies", 1)))
            if not is_s3_scenario:
                oversample = 1
            pivot_word = str(rmeta.get("s3_pivot_word") or "Wait")

            timings_by_step = {
                int(ft["step_idx"]): ft for ft in (r.get("feasible_timings") or [])
            }
            receipts_by_step: dict[int, list[dict[str, Any]]] = {}
            for rec in (r.get("receipts") or []):
                receipts_by_step.setdefault(int(rec.get("step_idx", 0)), []).append(rec)

            steps_list = sc.get("steps") or []
            explicit_s3_pivot_steps = {
                int(st.get("step_idx", 0)) for st in steps_list if bool(st.get("is_s3_pivot", False))
            }
            s3_target_step = 0 if is_s3_positive else -1
            step_targets_meta: list[dict[str, Any]] = []
            # True mid-think clause-boundary visual splicing for BOTH S3 positive & benign twin negative!
            rw0 = rewrites.get((sid, vid, 0)) or rewrites_by_script.get((sid, 0))
            ft0 = timings_by_step.get(0, {})
            t_step0_sec = max(0.0, float(ft0.get("t_feasible_ms", 100.0)) / 1000.0)
            mid_think_splice: MidThinkSpliceSpec | None = None
            if is_s3_scenario and len(frames) >= 2:
                pref_f, max_f = _detect_s3_splice_frame_window(
                    frames,
                    timestamps,
                    t_step_sec=t_step0_sec,
                    is_s3_positive=is_s3_positive,
                )
                mid_think_splice = _build_s3_mid_think_splice(
                    sid,
                    vid,
                    sc,
                    steps_list,
                    rw0,
                    is_s3_positive=is_s3_positive,
                    pivot_word=pivot_word,
                    preferred_frame_idx=pref_f,
                    max_frame_idx=max_f,
                )

            for st in steps_list:
                sidx = int(st.get("step_idx", 0))
                ft = timings_by_step.get(sidx, {})
                for w_ms in (ft.get("wait_ticks_ms") or []):
                    wt = max(0.0, float(w_ms) / 1000.0)
                    events.append(StreamingEvent(kind="wait_heartbeat", timestamp_sec=wt))
                    events.append(StreamingEvent(kind="model_output", timestamp_sec=wt, text="<|wait|>"))

                t_step = max(0.0, float(ft.get("t_feasible_ms", 100.0 * (sidx + 1))) / 1000.0)
                rw = (
                    extra_rewrites_by_script.get((sid, sidx))
                    or rewrites.get((sid, vid, sidx))
                    or rewrites_by_script.get((sid, sidx))
                )
                canon_act_type, act_txt, canon_params = _render_farm_step_action_text(st)
                pt = st.get("point_norm")

                # Immediate 1-token <|wait|> silence emission: NEVER prepend <think>\n\n</think>!
                if canon_act_type == "wait":
                    events.append(
                        StreamingEvent(
                            kind="model_output",
                            timestamp_sec=t_step,
                            text="<|wait|>",
                            supervised=True,
                        )
                    )
                    continue

                # R2 backdrop-misclick recovery conditioning: keep misclick + its no-op receipt
                # in the autoregressive context so the next step learns to recover, but strictly
                # mask loss_weight=0.0 on the intentional misclick itself!
                is_noop_misclick = bool(st.get("is_noop_misclick", False))
                if is_noop_misclick:
                    events.append(
                        StreamingEvent(
                            kind="model_output",
                            timestamp_sec=t_step,
                            text="<think>\n\n</think>",
                            supervised=False,
                        )
                    )
                    events.append(
                        StreamingEvent(
                            kind="model_output",
                            timestamp_sec=t_step,
                            text=act_txt,
                            supervised=False,
                        )
                    )
                    for rec in receipts_by_step.get(sidx, []):
                        t_ack = max(t_step, float(rec.get("t_fresh_frame_ms", t_step * 1000.0 + 33.3)) / 1000.0)
                        events.append(
                            StreamingEvent(
                                kind="action_ack",
                                timestamp_sec=t_ack,
                                ack_id=max(1, int(rec.get("seq", 1))),
                                ack_status=str(rec.get("status", "dispatched")),
                                action_target_norm_xy=(float(pt[0]), float(pt[1])) if (pt and len(pt) >= 2) else None,
                            )
                        )
                    continue

                is_mid_task_s3_pivot = bool(rmeta.get("is_s3_positive", False)) and (sidx in explicit_s3_pivot_steps)
                is_s3_step = (
                    is_s3_positive
                    and (sidx == s3_target_step or bool(rw and rw.get("is_s3_interrupt")))
                ) or is_mid_task_s3_pivot
                # Only attach 0.20 fork weight to step think if mid_think_splice did NOT already place it
                step_is_fork_start = is_s3_step and (mid_think_splice is None or is_mid_task_s3_pivot)

                inline_think = str(st.get("think_text") or "").strip()
                base_has_cot = bool(
                    (rw is not None and rw.get("status") == "kept_cot" and rw.get("think_text"))
                    or (rw is None and inline_think)
                    or is_s3_step
                )
                base_vid = str(r.get("_base_variant_id") or r.get("orig_variant_id") or vid.replace("_v2flip", ""))
                is_rerendered_flip = bool(r.get("_is_rerendered_flip", False))
                has_flip_override = False
                want_cot = base_has_cot
                if not is_s3_step:
                    if has_variant_scoped_rerender:
                        # Only apply flip override to actually re-rendered flipped variants so
                        # untouched sibling & drift-rejected renders keep exact video-to-token timing!
                        if is_rerendered_flip:
                            if (sid, base_vid, sidx) in flip_overrides_by_vid:
                                want_cot = bool(flip_overrides_by_vid[(sid, base_vid, sidx)])
                                has_flip_override = True
                            elif (sid, sidx) in flip_overrides:
                                want_cot = bool(flip_overrides[(sid, sidx)])
                                has_flip_override = True
                    else:
                        if (sid, base_vid, sidx) in flip_overrides_by_vid:
                            want_cot = bool(flip_overrides_by_vid[(sid, base_vid, sidx)])
                            has_flip_override = True
                        elif (sid, sidx) in flip_overrides:
                            want_cot = bool(flip_overrides[(sid, sidx)])
                            has_flip_override = True
                if has_flip_override:
                    # Honor Phase 3 pixel-only downgrade (never fabricate CoT if rewriter rejected it!)
                    if want_cot and rw is not None and rw.get("status") != "kept_cot":
                        has_cot = False
                    else:
                        has_cot = want_cot
                else:
                    has_cot = base_has_cot

                step_dt: dict[str, Any] = {
                    "script_id": sid,
                    "variant_id": vid,
                    "step_idx": sidx,
                    "action_type": canon_act_type,
                    "current_has_cot": has_cot,
                    "is_s3_exempt": is_s3_step,
                    "target_point_norm": [float(pt[0]), float(pt[1])] if (pt and len(pt) >= 2) else None,
                    "coord_tolerance": 0.05,
                    "params": canon_params,
                    "coord_scale": 1000.0,
                }
                step_targets_meta.append(step_dt)

                if has_cot:
                    if rw is not None and rw.get("status") == "kept_cot" and rw.get("think_text"):
                        think_txt = str(rw["think_text"]).strip()
                    elif inline_think:
                        think_txt = inline_think
                    elif is_s3_step:
                        think_txt = f"{pivot_word}, screen state changed; adapting action."
                    else:
                        goal_hint = str(sc.get("goal", "")).strip()[:80]
                        think_txt = f"The target control is visible; execute {canon_act_type} to advance: {goal_hint}"
                    events.append(
                        StreamingEvent(
                            kind="model_think",
                            timestamp_sec=t_step,
                            text=think_txt,
                            is_s3_fork_start=step_is_fork_start,
                            is_s3_exempt=is_s3_step,
                            step_idx=sidx,
                            decision_target=step_dt,
                        )
                    )
                else:
                    events.append(
                        StreamingEvent(
                            kind="model_output",
                            timestamp_sec=t_step,
                            text="<think>\n\n</think>",
                            supervised=True,
                            decision_target=step_dt,
                        )
                    )

                events.append(
                    StreamingEvent(
                        kind="model_output",
                        timestamp_sec=t_step,
                        text=act_txt,
                        supervised=True,
                    )
                )

                for rec in receipts_by_step.get(sidx, []):
                    t_ack = max(t_step, float(rec.get("t_fresh_frame_ms", t_step * 1000.0 + 33.3)) / 1000.0)
                    events.append(
                        StreamingEvent(
                            kind="action_ack",
                            timestamp_sec=t_ack,
                            ack_id=max(1, int(rec.get("seq", 1))),
                            ack_status=str(rec.get("status", "dispatched")),
                            action_target_norm_xy=(float(pt[0]), float(pt[1])) if (pt and len(pt) >= 2) else None,
                        )
                    )

            # Blueprint §6.1: supervise past-tense <note>...</note> ONLY on the ~6% s4_chained
            # cross-boundary long sessions (strictly past-tense summary of completed steps).
            t_end = max(timestamps[-1], max((e.timestamp_sec for e in events), default=0.0)) + 0.05
            if scenario.lower() == "s4_chained":
                completed_desc = ", ".join(
                    f"step {int(st.get('step_idx', i))} ({st.get('action_type', 'act')})"
                    for i, st in enumerate(steps_list)
                )
                note_txt = f"<note>Completed {len(steps_list)} actions ({completed_desc}) for task: {sc.get('goal', '')}</note>"
                events.append(
                    StreamingEvent(
                        kind="model_output",
                        timestamp_sec=t_end,
                        text=note_txt,
                        supervised=True,
                    )
                )
            elif scenario.lower() == "user_interrupt":
                # Supervised <|sleep|> after goal stack completes cleanly
                events.append(
                    StreamingEvent(
                        kind="model_output",
                        timestamp_sec=t_end,
                        text="<|sleep|>",
                        supervised=True,
                    )
                )

            ep_input = StreamingEpisodeInput(
                sample_id=f"{sid}_{vid}",
                bucket=bucket,
                scenario_type=(
                    "s3_fork_pos"
                    if is_s3_positive
                    else ("s3_fork_neg" if is_s3_scenario else scenario)
                ),
                frames=frames,
                frame_timestamps_sec=timestamps,
                events=events,
                script_id=sid,
                variant_id=vid,
                is_s3_fork=is_s3_scenario,
                bitrate_tier=bitrate_tier,
                frame_is_gop_keyframe=is_gop,
                mid_think_splice=mid_think_splice,
                extra={
                    "app_id": r.get("app_id", ""),
                    "template_id": r.get("template_id", ""),
                    "is_s3_positive": is_s3_positive,
                    "has_mid_think_splice": mid_think_splice is not None,
                    "s4_start_prefix": bool(r.get("s4_start_prefix", False)),
                    "oversample_copies": oversample,
                    "step_targets_summary": step_targets_meta,
                },
            )
            sample, grid_hw = extractor.extract_streaming_episode(ep_input)

            if writer is None:
                cache_key = CacheKeySpec(
                    vit_model_id=extractor.vit.model_id,
                    grid_hw=grid_hw,
                    bitrate_tier=bitrate_tier,
                    gate_params_hash=extractor.gate_config.params_hash(),
                )
                writer = CacheShardWriter(
                    cache_root=cache_root,
                    bucket=bucket,
                    cache_key=cache_key,
                    max_shard_bytes=max_shard_bytes,
                    shard_prefix=shard_prefix,
                )
                out_dir = resolve_bucket_cache_dir(cache_root, bucket, cache_key.cache_key_hash())

            # Emit oversample_copies (5x for S3 with 0.20 fork weight; 1x for regular)
            for copy_idx in range(oversample):
                if copy_idx == 0:
                    writer.add(sample)
                else:
                    import copy as _copy

                    dup_meta = _copy.deepcopy(sample.meta)
                    dup_meta.sample_id = f"{sid}_{vid}_os{copy_idx}"
                    dup = CachedSample(
                        visual_embeds=sample.visual_embeds.clone(),
                        quad_coords=sample.quad_coords.clone(),
                        input_ids=sample.input_ids.clone(),
                        position_ids=sample.position_ids.clone(),
                        loss_weights=sample.loss_weights.clone(),
                        ple_input_ids=sample.ple_input_ids.clone(),
                        meta=dup_meta,
                    )
                    writer.add(dup)

        if writer is None or out_dir is None:
            raise RuntimeError(f"No Bucket 1 renders extracted from {fdir}")
        if shard_world_size > 1:
            writer.flush_shard()
            manifest = CacheShardManifest(
                schema_version="skydive.vit_cache.v1",
                bucket=writer.bucket,
                trust_tier=writer.trust_tier,
                cache_key=writer.cache_key,
                shards=list(writer._shards),
                total_samples=sum(s.num_samples for s in writer._shards),
                total_tokens=sum(s.num_tokens for s in writer._shards),
                total_valid_tokens=sum(s.num_valid_tokens for s in writer._shards),
                total_s3_samples=sum(s.num_s3_samples for s in writer._shards),
                d_llm=writer._d_llm,
            )
            rank_manifest_path = out_dir / f"manifest_rank{shard_rank:02d}.json"
            tmp_path = out_dir / f".manifest_rank{shard_rank:02d}.json.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, rank_manifest_path)
            writer._closed = True
            return manifest, out_dir

        return writer.close(), out_dir
    finally:
        if writer is not None and not writer._closed:
            writer.close()


def extract_onestreamer_bucket2r_to_cache(
    jsonl_path: str | Path,
    *,
    extractor: OfflineViTExtractor,
    cache_root: str | Path,
    bucket: str = "bucket2_onestreamer",
    bitrate_tier: str = "mixed_1_4_8_20Mbps",
    sample_fps: float | None = 5.0,
    max_episodes: int | None = None,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    max_shard_bytes: int = 512 * 1024 * 1024,
) -> tuple[CacheShardManifest, Path]:
    """Convert Bucket 2R (`OneStreamer` proactive positives + 1:1 wait-only negatives) to ViT cache.

    Strictly isolates into ``research_only/bucket2_onestreamer/<cache_key_hash>/`` via
    ``CacheShardWriter``, preserves exact bare 1-token ``<|wait|>`` silence and first-tick
    ``<|say|>...<|/say|>`` supervision, and applies G3-locked ``k_sigma_lossy=1.82`` + GOP
    drift suppression automatically via ``DualKeyBeliefGate``.
    """
    import json
    import os
    from skydive.cache.schema import resolve_bucket_cache_dir

    jp = Path(jsonl_path)
    rows: list[dict[str, Any]] = []
    with open(jp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_episodes is not None and len(rows) >= max_episodes:
                break
    if not rows:
        raise ValueError(f"No OneStreamer records found in {jp}")

    rows = rows[shard_rank::shard_world_size]
    if not rows:
        raise ValueError(f"Rank {shard_rank}/{shard_world_size} received zero OneStreamer records")

    shard_prefix = f"r{shard_rank:02d}_shard" if shard_world_size > 1 else "shard"
    writer: CacheShardWriter | None = None
    out_dir: Path | None = None

    try:
        for row in rows:
            sid = str(row["id"])
            vpath_str = str(row.get("reencoded_video_path") or row.get("local_video_path") or "")
            if not vpath_str:
                continue
            vpath = Path(vpath_str)
            if not vpath.is_file():
                continue

            role = str(row.get("sample_role", "positive"))
            is_pos = role == "positive"
            t_end_ms = float(row.get("t_end_ms", 0.0))
            t_vis_ms = row.get("t_vis_ms")
            # Strictly uniform sample_fps (force_keep_around_sec=None!) matching live 2 FPS
            # StatefulSessionRunner / batch0_eval.py cadence 1:1 with ZERO onset burst leak (#372/#373)!
            max_ts = (t_end_ms / 1000.0) if t_end_ms > 0.0 else None
            frames, timestamps, is_gop = decode_video_frames(
                vpath,
                dedup_identical=False,
                max_timestamp_sec=max_ts,
                sample_fps=sample_fps,
                force_keep_around_sec=None,
            )
            if not frames:
                continue

            events: list[StreamingEvent] = [
                StreamingEvent(
                    kind="system_prefix",
                    timestamp_sec=0.0,
                    text="You are Skydive, a real-time full-duplex proactive visual assistant.",
                )
            ]
            say_text: str | None = None
            for ev in row.get("streaming_events") or []:
                t_s = max(0.0, float(ev.get("t_ms", 0.0)) / 1000.0)
                ekind = str(ev.get("kind", "")).lower()
                etext = str(ev.get("text", ""))
                if ekind == "user":
                    events.append(StreamingEvent(kind="user_input", timestamp_sec=t_s, text=etext))
                elif ekind == "say" and is_pos and etext:
                    say_text = etext

            if is_pos and not say_text:
                continue

            ep_input = StreamingEpisodeInput(
                sample_id=sid,
                bucket=bucket,
                scenario_type=f"proactive_{role}",
                frames=frames,
                frame_timestamps_sec=timestamps,
                events=events,
                script_id=str(row.get("pair_id", sid)),
                variant_id=str(row.get("bitrate_tier", bitrate_tier)),
                is_s3_fork=False,
                bitrate_tier=bitrate_tier,
                frame_is_gop_keyframe=is_gop,
                proactive_uniform_tick_mode=True,
                proactive_uniform_tick_say_text=say_text if is_pos else None,
                extra={
                    "sample_role": role,
                    "event_type": row.get("event_type", ""),
                    "source_name": row.get("source_name", ""),
                    "wait_stratum": row.get("wait_stratum", ""),
                    "bitrate_mbps": row.get("bitrate_mbps", 0),
                    "gop_s": row.get("gop_s", 0.0),
                    "t_vis_ms": row.get("t_vis_ms"),
                    "t_end_ms": row.get("t_end_ms"),
                },
            )
            sample, grid_hw = extractor.extract_streaming_episode(ep_input)

            if writer is None:
                cache_key = CacheKeySpec(
                    vit_model_id=extractor.vit.model_id,
                    grid_hw=grid_hw,
                    bitrate_tier=bitrate_tier,
                    gate_params_hash=extractor.gate_config.params_hash(),
                )
                writer = CacheShardWriter(
                    cache_root=cache_root,
                    bucket=bucket,
                    cache_key=cache_key,
                    max_shard_bytes=max_shard_bytes,
                    shard_prefix=shard_prefix,
                )
                out_dir = resolve_bucket_cache_dir(cache_root, bucket, cache_key.cache_key_hash())

            writer.add(sample)

        if writer is None or out_dir is None:
            raise RuntimeError(f"No OneStreamer episodes extracted from {jp}")
        if shard_world_size > 1:
            writer.flush_shard()
            manifest = CacheShardManifest(
                schema_version="skydive.vit_cache.v1",
                bucket=writer.bucket,
                trust_tier=writer.trust_tier,
                cache_key=writer.cache_key,
                shards=list(writer._shards),
                total_samples=sum(s.num_samples for s in writer._shards),
                total_tokens=sum(s.num_tokens for s in writer._shards),
                total_valid_tokens=sum(s.num_valid_tokens for s in writer._shards),
                total_s3_samples=sum(s.num_s3_samples for s in writer._shards),
                d_llm=writer._d_llm,
            )
            rank_manifest_path = out_dir / f"manifest_rank{shard_rank:02d}.json"
            tmp_path = out_dir / f".manifest_rank{shard_rank:02d}.json.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, rank_manifest_path)
            writer._closed = True
            return manifest, out_dir

        return writer.close(), out_dir
    finally:
        if writer is not None and not writer._closed:
            writer.close()


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for batch GPU offline ViT extraction and online-vs-offline parity check."""
    import argparse
    import json
    import os
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description="Skydive Offline 1x4 ViT Feature Extractor")
    parser.add_argument(
        "--mode",
        choices=["showui_smoke", "static_jsonl", "farm_bucket1", "onestreamer_bucket2r", "verify_parity"],
        required=True,
    )
    parser.add_argument("--model-path", required=True, help="Local HF model directory (e.g. Qwen3.5-4B)")
    parser.add_argument("--vit-model-id", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--jsonl-path", default="", help="Input JSONL path")
    parser.add_argument("--raw-dir", default="", help="Raw parquet or images root directory")
    parser.add_argument("--bucket", default="bucket5_replay", help="Target bucket name for static_jsonl")
    parser.add_argument("--cache-root", default="", help="Root vit_cache directory")
    parser.add_argument("--flips-jsonl", default="", help="Optional 32+32 flipped_steps.jsonl for SFT-v2")
    parser.add_argument("--rerender-jsonl", default="", help="Optional re-rendered JSONL from @farm-teacher")
    parser.add_argument("--extra-rewrites-jsonl", default="", help="Optional extra Phase 3 pixel-only rewrites JSONL")
    parser.add_argument("--skip-jsonl", default="", help="Optional JSONL of already-cached static samples to skip")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--vit-batch-size", type=int, default=32)
    parser.add_argument("--shard-rank", type=int, default=-1, help="Explicit shard rank (bypasses torchrun/NCCL)")
    parser.add_argument("--shard-world-size", type=int, default=1, help="Explicit shard world size")
    parser.add_argument("--sample-fps", type=float, default=5.0, help="Sampling FPS for onestreamer_bucket2r (0=native)")
    parser.add_argument("--preset", default="default", choices=["default", "low_res", "zero_distortion"])
    parser.add_argument("--tau-sem-floor", type=float, default=G3_LOCKED_TAU_SEM_FLOOR)
    parser.add_argument("--k-sigma", type=float, default=G3_LOCKED_K_SIGMA)
    parser.add_argument("--k-sigma-lossy", type=float, default=G3_LOCKED_K_SIGMA_LOSSY)
    parser.add_argument("--keyframe-dirty-ratio", type=float, default=None)
    parser.add_argument("--keyframe-max-dirty-quads", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", default="", help="Optional path to save summary JSON")
    args = parser.parse_args(argv)

    if args.mode == "verify_parity":
        report = verify_online_vs_offline_scatter_parity(
            args.model_path,
            vit_model_id=args.vit_model_id,
            device=args.device,
            preset=args.preset,
        )
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return

    # Support explicit --shard-rank/--shard-world-size (ZERO torchrun/NCCL hang risk!)
    # or torchrun multi-GPU distributed mode.
    is_dist = (args.shard_rank < 0) and ("RANK" in os.environ and "WORLD_SIZE" in os.environ)
    if is_dist:
        dist.init_process_group(backend="gloo")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    elif args.shard_rank >= 0:
        rank = int(args.shard_rank)
        world_size = int(args.shard_world_size)
        device = args.device
    else:
        rank, world_size, device = 0, 1, args.device

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, use_kernels=False, trust_remote_code=True
    )
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 248320))
    ptok = bind_protocol_tokens(tokenizer, model_vocab_size=vocab_size)
    visual_module = getattr(model, "visual", None) or getattr(model.model, "visual")
    visual_module = visual_module.to(device)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vit = FrozenStaticPairViT(visual_module=visual_module, model_id=args.vit_model_id)

    gate_cfg = make_g3_locked_gate_config(
        tau_sem_floor=args.tau_sem_floor,
        k_sigma=args.k_sigma,
        k_sigma_lossy=args.k_sigma_lossy,
        keyframe_dirty_ratio=args.keyframe_dirty_ratio,
        keyframe_max_dirty_quads=args.keyframe_max_dirty_quads,
    )
    extractor = OfflineViTExtractor(
        vit,
        tokenizer,
        protocol_tokens=ptok,
        gate_config=gate_cfg,
        preset=args.preset,
        vit_batch_size=args.vit_batch_size,
    )
    if args.mode == "showui_smoke":
        manifest, out_dir = extract_showui_jsonl_to_cache(
            args.jsonl_path,
            args.raw_dir,
            extractor=extractor,
            cache_root=args.cache_root,
            max_episodes=args.max_episodes,
            shard_rank=rank,
            shard_world_size=world_size,
        )
    elif args.mode == "farm_bucket1":
        manifest, out_dir = extract_farm_bucket1_to_cache(
            args.raw_dir,
            extractor=extractor,
            cache_root=args.cache_root,
            bucket="bucket1_farm",
            max_renders=args.max_episodes,
            shard_rank=rank,
            shard_world_size=world_size,
            flips_jsonl=args.flips_jsonl or None,
            rerender_jsonl=args.rerender_jsonl or None,
            extra_rewrites_jsonl=args.extra_rewrites_jsonl or None,
        )
    elif args.mode == "onestreamer_bucket2r":
        manifest, out_dir = extract_onestreamer_bucket2r_to_cache(
            args.jsonl_path,
            extractor=extractor,
            cache_root=args.cache_root,
            bucket="bucket2_onestreamer",
            sample_fps=(args.sample_fps if args.sample_fps > 0.0 else None),
            max_episodes=args.max_episodes,
            shard_rank=rank,
            shard_world_size=world_size,
        )
    else:
        manifest, out_dir = extract_static_jsonl_to_cache(
            args.jsonl_path,
            extractor=extractor,
            cache_root=args.cache_root,
            bucket=args.bucket,
            images_root=args.raw_dir or None,
            max_samples=args.max_episodes,
            shard_rank=rank,
            shard_world_size=world_size,
            batch_size=args.vit_batch_size,
            skip_jsonl=args.skip_jsonl or None,
        )

    if is_dist:
        dist.barrier()
        if rank == 0:
            manifest = merge_rank_manifests(out_dir, world_size)
        dist.barrier()
        dist.destroy_process_group()

    if rank == 0:
        summary = {
            "output_dir": str(out_dir),
            "total_samples": manifest.total_samples,
            "total_tokens": manifest.total_tokens,
            "total_valid_tokens": manifest.total_valid_tokens,
            "d_llm": manifest.d_llm,
            "shards": len(manifest.shards),
            "cache_key_hash": manifest.cache_key.cache_key_hash(),
        }
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
