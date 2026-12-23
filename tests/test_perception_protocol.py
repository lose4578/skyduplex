"""Comprehensive CPU unit tests for Skydive protocol & perception layers.

Verifies every red-team invariant from Blueprint §3, §4.1, §4.2, and §7.1:
1. Protocol tokens: 8 tail special tokens, zero vocab expansion, native visual IDs immutable,
   forbidden tokens rejected, 8-token grad mask.
2. Coordinate-Agnostic IR: [0,1] validation, all 4 G5 coord formats (`0-1000`, `0-999`, `pixel`, `0-1`)
   and `xy`/`yx` orders, atomic `<|act|>` roundtrip & per-digit <=28 token budget, non-streaming Bucket 3 tool-call.
3. Mod-4 pre-timestamp padding & 4 tick builders: `p = (-(L_before + L_ts + 1)) % 4` for all L_before % 4,
   `<|vision_start|>` on `4k+3`, first `<|video_pad|>` on `4(k+1)`, ZERO spaces between
   `<t.t seconds><|vision_start|><|video_pad|>`, exact 3 ack strings, raster validation.
4. Sparse 3D M-RoPE (`full_canvas`, `max_emitted`, `decoupled_40_40`):
   - Exact equivalence of `full_canvas` sparse subset to structured pruning of a full 22x40 frame!
   - Empty wait heartbeats consume 0 visual span (`s += 1` only).
   - Bit-exact parity between single-pass `compute_sparse_mrope_positions` and incremental `MRoPECursor`.
   - `ple_input_ids` exactness (`248057` streaming / `248056` static).
5. Perception resize & static-pair ViT:
   - Pure scale 128x32 no-letterbox/no-crop for all canonical aspect ratios (`1280x704`, `640x352`,
     `1536x864`, `1280x800`, `1024x768`, `512x896`) and arbitrary resolutions.
   - Exact `[0.5, 0.5, 0.5]` normalization & bicubic resize.
   - Static pair `[I_t, I_t]` exact temporal duplication (identical halves in patch dim).
   - Frozen ViT (`requires_grad == False`, `.eval()`) single-frame & batch parity.
6. DualKeyBeliefGate:
   - Single `belief_ref` + dual-key check (`tau_sem_floor` AND `k*sigma`).
   - 2-frame lossy persistence confirmation under codec noise.
   - `>70%` GOP common-mode drift subtraction without hiding `>40%` scene cuts.
   - Positive 3-flip cursor suppression: flips 1 & 2 (`A -> B -> A` checkbox/popup) NOT suppressed;
     flip 3 suppresses; immediate exit on 3rd state OR `>1.5T` stall in non-belief state.
   - `>4 Hz` aperiodic spinner throttle to `1 Hz` + highest-priority settle flush on stabilization.
   - `500 ms` action-target `3x3` exemption bypasses cursor/spinner suppression.
   - `>40%` dirty keyframe fallback resets `belief_ref` and aging counters.
   - `1x4` horizontal quad packer: dirty-only aging (0 when clean!), budget cap starvation protection,
     and row-major raster output ordering.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np
from PIL import Image
import pytest
import torch

from skydive.perception import (
    DualKeyBeliefGate,
    DualKeyGateConfig,
    FrozenStaticPairViT,
    MockVisualEncoder,
    build_static_pair_patches,
    preprocess_frame,
    smart_resize_128x32,
)
from skydive.protocol import (
    ACT_END,
    ACT_START,
    DEFAULT_QWEN_VOCAB_SIZE,
    FORBIDDEN_TOKENS,
    IMAGE_TOKEN_ID,
    PROTOCOL_TOKENS,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    AckStatus,
    ActionStep,
    ActionType,
    CoordConfig,
    CoordFormat,
    CoordOrder,
    MRoPECursor,
    TrajectoryIR,
    assert_no_forbidden_tokens,
    batch_mrope_positions,
    bind_protocol_tokens,
    build_ack_tick,
    build_protocol_grad_mask,
    build_static_image_tokens,
    build_user_input_tick,
    build_visual_tick,
    build_wait_heartbeat_tick,
    compute_mod4_pad_count,
    compute_sparse_mrope_positions,
    expand_quad_coords,
    format_ack_text,
    format_timestamp,
    full_grid_quad_coords,
    parse_action_text,
)


class DummyQwenTokenizer:
    """Minimal deterministic tokenizer mimicking Qwen3.5/Qwen4 per-digit & tail-slot behavior."""

    def __init__(self, base_len: int = 248077) -> None:
        self._tok2id: Dict[str, int] = {
            "\n": 198,
            " ": 220,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<think>": 248068,
            "</think>": 248069,
        }
        # Populate ASCII single chars (per-digit tokenization!)
        next_id = 1000
        for ch in (
            "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "<>[]():,;.-_+#\"'/\\"
        ):
            if ch not in self._tok2id:
                self._tok2id[ch] = next_id
                next_id += 1
        self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._len = base_len
        self.additional_special_tokens: List[str] = []
        self.unk_token_id = 0

    def __len__(self) -> int:
        return self._len

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(tid, "<unk>")

    def add_special_tokens(self, special_tokens_dict: Dict[str, List[str]]) -> int:
        added = 0
        for tok in special_tokens_dict.get("additional_special_tokens", []):
            if tok not in self._tok2id:
                tid = self._len
                self._len += 1
                self._tok2id[tok] = tid
                self._id2tok[tid] = tok
                self.additional_special_tokens.append(tok)
                added += 1
        return added

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self._tok2id:
            return [self._tok2id[text]]
        # Greedy match known special tokens, otherwise per-character (models per-digit behavior)
        out: List[int] = []
        i = 0
        specials = sorted(self.additional_special_tokens + ["<think>", "</think>"], key=len, reverse=True)
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    out.append(self._tok2id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                if ch not in self._tok2id:
                    tid = 5000 + (ord(ch) % 50000)
                    self._tok2id[ch] = tid
                    self._id2tok[tid] = ch
                out.append(self._tok2id[ch])
                i += 1
        return out


# ---------------------------------------------------------------------------
# 1. Protocol Tokens
# ---------------------------------------------------------------------------


def test_bind_protocol_tokens_no_vocab_expansion() -> None:
    tok = DummyQwenTokenizer(base_len=248077)
    bindings = bind_protocol_tokens(tok, model_vocab_size=DEFAULT_QWEN_VOCAB_SIZE)

    assert len(PROTOCOL_TOKENS) == 8
    assert len(bindings.protocol_token_ids) == 8
    assert len(set(bindings.protocol_token_ids)) == 8
    assert max(bindings.protocol_token_ids) < DEFAULT_QWEN_VOCAB_SIZE
    assert len(tok) == 248077 + 8 <= DEFAULT_QWEN_VOCAB_SIZE
    assert bindings.vision_start_id == 248053
    assert bindings.vision_end_id == 248054
    assert bindings.image_token_id == 248056
    assert bindings.video_token_id == 248057

    # Idempotent second call must not allocate more tokens
    bindings2 = bind_protocol_tokens(tok, model_vocab_size=DEFAULT_QWEN_VOCAB_SIZE)
    assert bindings2 == bindings
    assert len(tok) == 248077 + 8

    # Grad mask marks ONLY the 8 protocol tokens
    grad_mask = build_protocol_grad_mask(bindings)
    assert grad_mask.shape == (DEFAULT_QWEN_VOCAB_SIZE,)
    assert int(grad_mask.sum().item()) == 8
    for tid in bindings.protocol_token_ids:
        assert bool(grad_mask[tid].item()) is True


def test_bind_protocol_tokens_rejects_vocab_overflow_and_forbidden() -> None:
    tok_full = DummyQwenTokenizer(base_len=DEFAULT_QWEN_VOCAB_SIZE - 4)
    with pytest.raises(ValueError, match="without expanding vocab"):
        bind_protocol_tokens(tok_full, model_vocab_size=DEFAULT_QWEN_VOCAB_SIZE)

    for bad in FORBIDDEN_TOKENS:
        with pytest.raises(ValueError, match="Forbidden protocol tokens"):
            assert_no_forbidden_tokens([bad])


# ---------------------------------------------------------------------------
# 2. Coordinate-Agnostic IR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt,order",
    [
        (CoordFormat.NORM_1000, CoordOrder.XY),
        (CoordFormat.NORM_999, CoordOrder.XY),
        (CoordFormat.PIXEL, CoordOrder.XY),
        (CoordFormat.FLOAT_01, CoordOrder.XY),
        (CoordFormat.NORM_1000, CoordOrder.YX),
    ],
)
def test_ir_action_roundtrip_all_coord_formats(fmt: CoordFormat, order: CoordOrder) -> None:
    cfg = CoordConfig(coord_format=fmt, coord_order=order)
    step = ActionStep(
        action_type=ActionType.CLICK,
        width=1280,
        height=704,
        x=0.642,
        y=0.318,
        bbox=(0.60, 0.30, 0.70, 0.35),
        a11y_id="btn-submit",
        role="button",
        name="Submit",
        t_feasible_ms=1200.0,
        t_exec_ms=1250.0,
    )
    rendered = step.render_action_text(cfg, wrap_tags=True)
    assert rendered.startswith(ACT_START) and rendered.endswith(ACT_END)

    parsed = parse_action_text(rendered, width=1280, height=704, coord_config=cfg)
    assert parsed.action_type == "click"
    assert abs((parsed.x or 0.0) - step.x) < 0.002
    assert abs((parsed.y or 0.0) - step.y) < 0.002

    # Drag, select & click_and_type atomic actions (including <think>-prefixed responses!)
    drag = ActionStep(action_type=ActionType.DRAG, x=0.1, y=0.2, end_x=0.8, end_y=0.9)
    drag_parsed = parse_action_text(drag.render_action_text(cfg), coord_config=cfg)
    assert drag_parsed.action_type == "drag"
    assert abs((drag_parsed.end_x or 0.0) - 0.8) < 0.002

    sel = ActionStep(action_type=ActionType.SELECT, x=0.4, y=0.5, params={"value": "Pro"})
    sel_txt = sel.render_action_text(cfg, wrap_tags=True)
    sel_parsed = parse_action_text(f"<think>\n\n</think>{sel_txt}", coord_config=cfg)
    assert sel_parsed.action_type == "select"
    assert sel_parsed.params["value"] == "Pro"
    assert abs((sel_parsed.x or 0.0) - 0.4) < 0.002

    # Bucket 3 static single-turn tool call must contain NO streaming tags or timestamps
    static_tc = step.render_static_tool_call(cfg)
    assert "<tool_call>" in static_tc and ACT_START not in static_tc and "seconds>" not in static_tc


def test_trajectory_ir_json_roundtrip_and_bounds_check() -> None:
    with pytest.raises(ValueError, match="normalized"):
        ActionStep(action_type="click", x=1.2, y=0.5)

    traj = TrajectoryIR(
        trajectory_id="farm_0001",
        source="farm",
        bucket="bucket1_farm",
        is_commercial_clean=True,
        instruction="Click Submit",
        width=1280,
        height=704,
        steps=[ActionStep(action_type="click", x=0.5, y=0.5)],
    )
    restored = TrajectoryIR.from_json(traj.to_json())
    assert restored == traj


# ---------------------------------------------------------------------------
# 3. Pre-Timestamp Mod-4 Alignment & 4 Tick Builders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("l_before", [0, 1, 2, 3, 17, 100, 101, 102, 103])
def test_visual_tick_mod4_alignment_and_zero_space_boundary(l_before: int) -> None:
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    quads = [(0, 0), (0, 8), (5, 12)]
    seg = build_visual_tick(
        l_before=l_before,
        timestamp_sec=12.4,
        quad_coords=quads,
        tokenizer=tok,
        protocol_tokens=pt,
    )

    ts_ids = tok.encode(format_timestamp(12.4), add_special_tokens=False)
    expected_p = compute_mod4_pad_count(l_before, len(ts_ids))
    assert seg.pad_count == expected_p
    assert 0 <= seg.pad_count <= 3

    # Verify exact sequence structure: [pad]*p + ts + [VISION_START_ID] + [VIDEO_TOKEN_ID]*12 + [VISION_END_ID]
    assert seg.token_ids[:expected_p] == [pt.pad_align_id] * expected_p
    assert seg.token_ids[expected_p : expected_p + len(ts_ids)] == ts_ids
    idx_vs_local = expected_p + len(ts_ids)
    assert seg.token_ids[idx_vs_local] == VISION_START_ID
    assert seg.token_ids[idx_vs_local + 1] == VIDEO_TOKEN_ID
    assert seg.token_ids[-1] == VISION_END_ID

    # Global alignment: <|vision_start|> on 4k+3, first <|video_pad|> on 4(k+1)
    assert (l_before + idx_vs_local) % 4 == 3
    assert (l_before + idx_vs_local + 1) % 4 == 0
    assert len(seg.visual_coords) == 12
    assert seg.ple_input_ids == seg.token_ids


def test_tick_builders_heartbeat_ack_user_and_raster_validation() -> None:
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)

    # Empty wait heartbeat: ONLY <t.t seconds>
    hb = build_wait_heartbeat_tick(3.5, tok)
    assert hb.visual_coords == []
    assert hb.pad_count == 0
    assert hb.token_ids == tok.encode("<3.5 seconds>", add_special_tokens=False)

    # All 3 exact deterministic ack formats
    assert format_ack_text(1, AckStatus.DISPATCHED) == "[ack #1: dispatched]"
    assert format_ack_text(2, AckStatus.REJECTED_TARGET_CHANGED) == "[ack #2: rejected: target_changed]"
    assert format_ack_text(3, AckStatus.REJECTED_USER_INPUT_PENDING) == "[ack #3: rejected: user_input_pending]"

    # Ack tick with co-occurring visual delta preserves mod-4 alignment
    ack_seg = build_ack_tick(
        timestamp_sec=4.2,
        ack_id=2,
        status=AckStatus.REJECTED_TARGET_CHANGED,
        tokenizer=tok,
        l_before=19,
        quad_coords=[(2, 4), (3, 0)],
        protocol_tokens=pt,
    )
    first_vp = ack_seg.token_ids.index(VIDEO_TOKEN_ID)
    assert (19 + first_vp) % 4 == 0
    assert ack_seg.token_ids[first_vp - 1] == VISION_START_ID

    # User input tick: always terminates with trailing `\n` (no double `\n` if already present)
    usr = build_user_input_tick(5.0, "Stop and open settings", tok)
    assert usr.visual_coords == []
    assert len(usr.token_ids) > len(hb.token_ids)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    assert usr.token_ids[-len(nl_ids) :] == nl_ids
    assert usr.token_ids == (
        tok.encode("<5.0 seconds>", add_special_tokens=False)
        + tok.encode("Stop and open settings", add_special_tokens=False)
        + nl_ids
    )
    usr_nl = build_user_input_tick(5.0, "Stop and open settings\n", tok)
    assert usr_nl.token_ids == usr.token_ids

    # Reject non-multiple-of-4 or out-of-raster-order quads
    with pytest.raises(ValueError, match="divisible by 4"):
        expand_quad_coords([(0, 2)])
    with pytest.raises(ValueError, match="raster order"):
        expand_quad_coords([(2, 0), (1, 4)])


# ---------------------------------------------------------------------------
# 4. Sparse 3D M-RoPE & PLE
# ---------------------------------------------------------------------------


def test_mrope_full_canvas_equals_structured_pruning_of_full_frame() -> None:
    """Core Blueprint §4.2 proof: sparse `full_canvas` coords == full-frame coords sliced to kept quads."""
    grid_hw = (22, 40)
    prefix = [101, 102, 103, VISION_START_ID]
    suffix = [VISION_END_ID, 201, 202]

    # Full 22x40 frame
    full_quads = full_grid_quad_coords(*grid_hw)
    full_coords = expand_quad_coords(full_quads)
    full_ids = prefix + [VIDEO_TOKEN_ID] * len(full_coords) + suffix
    full_res = compute_sparse_mrope_positions(full_ids, full_coords, grid_hw=grid_hw, mode="full_canvas")

    # Sparse subset: only top-left (0, 0..3) and bottom-right (21, 36..39)
    sparse_quads = [(0, 0), (21, 36)]
    sparse_coords = expand_quad_coords(sparse_quads)
    sparse_ids = prefix + [VIDEO_TOKEN_ID] * len(sparse_coords) + suffix
    sparse_res = compute_sparse_mrope_positions(sparse_ids, sparse_coords, grid_hw=grid_hw, mode="full_canvas")

    # Map each kept (h, w) in full frame and check (T, H, W) bit-for-bit equality
    coord_to_full_idx = {c: len(prefix) + idx for idx, c in enumerate(full_coords)}
    for local_i, coord in enumerate(sparse_coords):
        full_i = coord_to_full_idx[coord]
        assert torch.equal(
            sparse_res.position_ids[1:, len(prefix) + local_i],
            full_res.position_ids[1:, full_i],
        )

    # Suffix (<|vision_end|> and subsequent text) MUST have bit-identical (T, H, W)!
    assert torch.equal(
        sparse_res.position_ids[1:, -len(suffix) :],
        full_res.position_ids[1:, -len(suffix) :],
    )
    assert sparse_res.next_cursor == full_res.next_cursor


def test_mrope_empty_heartbeat_zero_visual_jump_and_cursor_parity() -> None:
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    grid_hw = (22, 40)

    seg1 = build_visual_tick(0, 0.0, [(0, 0)], tok, pt)
    seg2 = build_wait_heartbeat_tick(0.5, tok)
    seg3 = build_visual_tick(seg1.num_tokens + seg2.num_tokens, 1.0, [(10, 12)], tok, pt)

    all_ids = seg1.token_ids + seg2.token_ids + seg3.token_ids
    all_coords = seg1.visual_coords + seg3.visual_coords
    single_pass = compute_sparse_mrope_positions(all_ids, all_coords, grid_hw=grid_hw, mode="full_canvas")

    # Incremental MRoPECursor must match single-pass bit-for-bit
    cur = MRoPECursor(grid_hw=grid_hw, mode="full_canvas")
    r1 = cur.step(seg1.token_ids, seg1.visual_coords)
    c_before_hb = cur.cursor
    r2 = cur.step(seg2.token_ids)
    # Empty wait heartbeat advances cursor strictly by len(seg2) with zero visual jump
    assert cur.cursor == c_before_hb + seg2.num_tokens
    r3 = cur.step(seg3.token_ids, seg3.visual_coords)

    inc_pos = torch.cat([r1.position_ids, r2.position_ids, r3.position_ids], dim=1)
    assert torch.equal(inc_pos, single_pass.position_ids)
    assert cur.cursor == single_pass.next_cursor

    # Compaction reset sets cursor and seq_pos back to 0
    cur.reset()
    assert cur.cursor == 0 and cur.seq_pos == 0

    # Ablation modes work and produce distinct cursor advances on top-left patch
    res_max = compute_sparse_mrope_positions(seg1.token_ids, seg1.visual_coords, grid_hw, mode="max_emitted")
    res_dec = compute_sparse_mrope_positions(seg1.token_ids, seg1.visual_coords, grid_hw, mode="decoupled_40_40")
    assert res_max.next_cursor < r1.next_cursor
    assert int(res_dec.position_ids[2, 0].item()) == 40
    assert int(res_dec.position_ids[3, 0].item()) == 40

    # Batching helper produces [4, B, L_max]
    batched = batch_mrope_positions([r1.position_ids, single_pass.position_ids])
    assert batched.shape == (4, 2, single_pass.position_ids.shape[1])

    # Static Bucket 3 image uses IMAGE_TOKEN_ID (248056) in ple_input_ids
    static_ids, static_coords = build_static_image_tokens(11, 20)
    static_res = compute_sparse_mrope_positions(static_ids, static_coords, grid_hw=(11, 20))
    assert int((static_res.ple_input_ids == IMAGE_TOKEN_ID).sum().item()) == 220
    assert int((static_res.ple_input_ids == VIDEO_TOKEN_ID).sum().item()) == 0


# ---------------------------------------------------------------------------
# 5. Perception: 128x32 Pure Resize & Static-Pair Frozen ViT
# ---------------------------------------------------------------------------


def test_smart_resize_128x32_and_static_pair_vit() -> None:
    assert smart_resize_128x32(1920, 1080) == (1280, 704)
    assert smart_resize_128x32(1280, 720) == (1280, 704)
    assert smart_resize_128x32(1920, 1080, preset="low_res") == (640, 352)
    assert smart_resize_128x32(1920, 1080, preset="zero_distortion") == (1536, 864)
    assert smart_resize_128x32(1440, 900) == (1280, 800)
    assert smart_resize_128x32(1024, 768) == (1024, 768)
    assert smart_resize_128x32(1080, 1920) == (512, 896)

    # Arbitrary weird aspect ratio still satisfies w % 128 == 0 and h % 32 == 0
    for w, h in [(1366, 768), (800, 800), (2560, 1080), (480, 640)]:
        ow, oh = smart_resize_128x32(w, h)
        assert ow % 128 == 0 and oh % 32 == 0 and (ow // 32) % 4 == 0

    # Exact [0.5, 0.5, 0.5] normalization: 0 -> -1.0, 255 -> +1.0
    black = np.zeros((360, 640, 3), dtype=np.uint8)
    white = np.full((360, 640, 3), 255, dtype=np.uint8)
    t_black, grid = preprocess_frame(black, preset="low_res")
    t_white, _ = preprocess_frame(white, preset="low_res")
    assert grid == (11, 20)
    assert t_black.shape == (3, 352, 640)
    assert torch.allclose(t_black, torch.full_like(t_black, -1.0), atol=1e-5)
    assert torch.allclose(t_white, torch.full_like(t_white, 1.0), atol=1e-5)

    # Static pair [I_t, I_t] duplicates temporal slots identically
    rng_img = Image.fromarray(np.random.RandomState(0).randint(0, 256, (352, 640, 3), dtype=np.uint8))
    t_rng, _ = preprocess_frame(rng_img, preset="low_res")
    pv, grid_thw = build_static_pair_patches(t_rng)
    assert grid_thw.tolist() == [[1, 22, 40]]  # 16x16 patches before 2x2 merge
    assert pv.shape == (22 * 40, 3 * 2 * 16 * 16)
    # Reshape last dim as (3, T=2, 16, 16) -> T=0 must equal T=1 bit-for-bit!
    pv_unflat = pv.reshape(-1, 3, 2, 16, 16)
    assert torch.equal(pv_unflat[:, :, 0], pv_unflat[:, :, 1])

    # FrozenStaticPairViT freeze + single/batch parity
    mock_vit = MockVisualEncoder(hidden_size=32)
    wrapper = FrozenStaticPairViT(mock_vit, model_id="mock-qwen")
    assert all(not p.requires_grad for p in wrapper.visual.parameters())
    assert not wrapper.visual.training

    single = wrapper.encode_frame(rng_img, preset="low_res")
    batch = wrapper.encode_batch([rng_img, rng_img], preset="low_res")
    assert single.shape == (11, 20, 32)
    assert batch.shape == (2, 11, 20, 32)
    assert torch.allclose(single, batch[0], atol=1e-6)


# ---------------------------------------------------------------------------
# 6. DualKeyBeliefGate (All Red-Team Invariants)
# ---------------------------------------------------------------------------


def _make_base_grid(h: int = 8, w: int = 12, d: int = 16, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(h, w, d, generator=g)
    return torch.nn.functional.normalize(x, dim=-1)


def _ortho_vec(v: torch.Tensor, seed: int = 99) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(v.shape, generator=g)
    r = r - (r * v).sum(dim=-1, keepdim=True) * v
    return torch.nn.functional.normalize(r, dim=-1)


def test_gate_cursor_3flip_suppression_checkbox_safe_and_exits() -> None:
    """Verify Red-Team #2:
    - Flip 1 (A->B) & Flip 2 (B->A) are NOT suppressed (checkbox check/uncheck safe!).
    - Flip 3 (A->B at regular 530ms interval) enters cursor suppression.
    - Exits immediately on 3rd semantic state OR >1.5T stall in non-belief state.
    """
    cfg = DualKeyGateConfig(tau_sem_floor=0.05, cursor_cluster_cos_tol=0.03)
    gate = DualKeyBeliefGate(cfg)
    base = _make_base_grid(4, 8, 16)
    state_a = base[1, 2].clone()
    state_b = _ortho_vec(state_a, seed=11)
    state_c = _ortho_vec(state_a + state_b, seed=22)

    # Frame 0: keyframe (belief_ref = A)
    d0 = gate.step(base, timestamp_sec=0.0)
    assert d0.is_keyframe

    # Flip 1 at t=0.53s (A -> B): MUST emit!
    f1 = base.clone()
    f1[1, 2] = state_b
    d1 = gate.step(f1, timestamp_sec=0.53)
    assert d1.quad_coords == [(1, 0)]

    # Flip 2 at t=1.06s (B -> A): MUST emit! (checkbox / popup open-close NOT swallowed)
    d2 = gate.step(base.clone(), timestamp_sec=1.06)
    assert d2.quad_coords == [(1, 0)]

    # Flip 3 at t=1.59s (A -> B): 3rd regular flip (530ms) -> SUPPRESSED!
    d3 = gate.step(f1.clone(), timestamp_sec=1.59)
    assert d3.quad_coords == []
    assert d3.suppressed_cursor_count == 1

    # Flip 4 at t=2.12s (B -> A): still suppressed
    d4 = gate.step(base.clone(), timestamp_sec=2.12)
    assert d4.quad_coords == []

    # Flip 5 at t=2.65s (A -> B): suppressed while blinking, belief_ref is still A
    d5 = gate.step(f1.clone(), timestamp_sec=2.65)
    assert d5.quad_coords == []

    # Stall test: stays on B (non-belief state) past 1.5 * 0.53 = 0.795s -> MUST exit and flush B!
    d_stall = gate.step(f1.clone(), timestamp_sec=2.65 + 0.85)
    assert d_stall.quad_coords == [(1, 0)]

    # Now re-enter suppression and test 3rd semantic state exit
    gate2 = DualKeyBeliefGate(cfg)
    gate2.step(base, timestamp_sec=0.0)
    gate2.step(f1, timestamp_sec=0.53)
    gate2.step(base, timestamp_sec=1.06)
    assert gate2.step(f1, timestamp_sec=1.59).quad_coords == []  # suppressed
    f_third = base.clone()
    f_third[1, 2] = state_c
    d_third = gate2.step(f_third, timestamp_sec=1.70)
    assert d_third.quad_coords == [(1, 0)]  # immediate exit on 3rd state!


def test_gate_spinner_throttle_and_highest_priority_settle_flush() -> None:
    cfg = DualKeyGateConfig(
        tau_sem_floor=0.05,
        spinner_freq_hz=4.0,
        spinner_throttle_hz=1.0,
        spinner_settle_frames=2,
        max_quads_per_tick=1,  # strict budget=1 to test highest-priority settle flush!
    )
    gate = DualKeyBeliefGate(cfg)
    base = _make_base_grid(4, 8, 16)
    gate.step(base, timestamp_sec=0.0)

    # Feed 8 distinct aperiodic spinner states at 10 Hz (0.1s apart) on cell (0, 0)
    emitted_during_spin = 0
    last_spin_vec = None
    for k in range(1, 9):
        f = base.clone()
        last_spin_vec = _ortho_vec(base[0, 0], seed=100 + k)
        f[0, 0] = last_spin_vec
        dec = gate.step(f, timestamp_sec=k * 0.1)
        if dec.quad_coords:
            emitted_during_spin += 1

    # First 4 changes happen before >4Hz triggers, then throttled to 1Hz (cannot emit all 8)
    assert emitted_during_spin < 8

    # Now spinner settles on a final state (distinct from belief_ref) for 2 stable frames,
    # while another quad (3, 4) ALSO has a huge change -> settle flush MUST win budget=1!
    settled = base.clone()
    settled[0, 0] = _ortho_vec(base[0, 0], seed=999)
    # Frame 1 of new state (still changing vs prev)
    gate.step(settled, timestamp_sec=0.90)
    # Stable frame 1
    gate.step(settled, timestamp_sec=0.93)
    # Stable frame 2 + competing dirty quad at (3, 4)
    competing = settled.clone()
    competing[3, 4] = -base[3, 4]  # max possible cosine distance = 2.0
    d_flush = gate.step(competing, timestamp_sec=0.96)
    assert d_flush.quad_coords == [(0, 0)]
    assert d_flush.settle_flushed_quads == 1


def test_gate_action_exemption_gop_drift_lossy_confirm_keyframe_and_aging() -> None:
    # 1. Action-target 500ms 3x3 exemption bypasses cursor suppression
    cfg = DualKeyGateConfig(tau_sem_floor=0.05, action_exempt_window_ms=500.0)
    gate = DualKeyBeliefGate(cfg)
    base = _make_base_grid(4, 8, 16)
    state_b = _ortho_vec(base[1, 2], seed=55)
    f1 = base.clone()
    f1[1, 2] = state_b
    gate.step(base, timestamp_sec=0.0)
    gate.step(f1, timestamp_sec=0.50)
    gate.step(base, timestamp_sec=1.00)
    assert gate.step(f1, timestamp_sec=1.50).quad_coords == []  # suppressed
    # Register action right next to (1, 2) -> within 3x3 neighborhood
    gate.register_action_target(timestamp_ms=1600.0, grid_cells=[(1, 2)])
    d_exempt = gate.step(f1, timestamp_sec=1.80)
    assert d_exempt.quad_coords == [(1, 0)]  # exempt bypasses suppression!

    # 2. >70% GOP common-mode drift subtraction suppresses small uniform drift while preserving real edit
    gate_gop = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.05, gop_drift_max_median=0.10))
    gate_gop.step(base, timestamp_sec=0.0)
    # Small uniform rotation of ALL cells (~0.06 cosine distance > tau_sem_floor=0.05, spatial MAD ~ 0)
    noise_dir = _ortho_vec(base, seed=77)
    drifted = torch.nn.functional.normalize(base + 0.36 * noise_dir, dim=-1)
    # Plus one true local edit at (2, 4)
    drifted[2, 4] = _ortho_vec(base[2, 4], seed=88)
    d_gop = gate_gop.step(drifted, timestamp_sec=1.0, is_gop_keyframe=True)
    assert not d_gop.is_keyframe
    assert d_gop.quad_coords == [(2, 4)]

    # 2b. REGRESSION (#42): Genuine moderate full-screen scroll (dist ~ Uniform(0.08, 0.22) across 80% cells)
    # MUST trigger >40% keyframe fallback and NEVER be cancelled by GOP drift subtraction!
    gate_scroll = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.04))
    gate_scroll.step(base, timestamp_sec=0.0)
    rng = torch.Generator().manual_seed(1234)
    # Target cosine distances uniformly distributed in [0.08, 0.22] on 80% of cells
    target_d = 0.08 + 0.14 * torch.rand((4, 8), generator=rng)
    scroll_mask = torch.rand((4, 8), generator=rng) < 0.85
    # Ensure at least 80% of cells shift
    scroll_mask[:3, :] = True
    scroll_mask[3, :4] = True
    cos_theta = (1.0 - target_d).clamp(-1.0, 1.0)
    sin_theta = torch.sqrt((1.0 - cos_theta ** 2).clamp(min=0.0))
    ortho_scroll = _ortho_vec(base, seed=456)
    scrolled_mod = base.clone()
    rotated = cos_theta.unsqueeze(-1) * base + sin_theta.unsqueeze(-1) * ortho_scroll
    scrolled_mod[scroll_mask] = rotated[scroll_mask]
    d_scroll_mod = gate_scroll.step(scrolled_mod, timestamp_sec=1.0, is_gop_keyframe=False)
    assert d_scroll_mod.is_keyframe is True
    assert d_scroll_mod.dirty_ratio > 0.40

    # 3. >40% real scene change triggers full keyframe fallback
    gate_kf = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.05, keyframe_dirty_ratio=0.40))
    gate_kf.step(base, timestamp_sec=0.0)
    scrolled = -base  # 100% cells flipped (dist = 2.0 > gop_drift_max_median)
    d_kf = gate_kf.step(scrolled, timestamp_sec=1.0)
    assert d_kf.is_keyframe
    assert len(d_kf.quad_coords) == 4 * (8 // 4)
    assert d_kf.visual_embeds is not None and d_kf.visual_embeds.shape == (32, 16)

    # 4. 2-frame lossy confirmation under noise
    gate_lossy = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.03, k_sigma_lossy=1.82))
    gate_lossy.step(base, timestamp_sec=0.0)
    # Feed 6 frames with mild codec jitter so sliding window >= min_noise_samples and sigma > threshold
    for step_i in range(1, 7):
        jitter = _ortho_vec(base, seed=200 + step_i)
        noisy = torch.nn.functional.normalize(base + 0.12 * jitter, dim=-1)
        gate_lossy.step(noisy, timestamp_sec=step_i * 0.033)
    # Single-frame transient spike at (0, 0) must NOT emit on frame 1 (needs_confirm_frame=True)
    spike = base.clone()
    spike[0, 0] = _ortho_vec(base[0, 0], seed=301)
    d_first = gate_lossy.step(spike, timestamp_sec=0.25)
    assert d_first.quad_coords == []
    assert d_first.needs_confirm_frame is True
    # Persisting on frame 2 confirms and emits!
    d_second = gate_lossy.step(spike, timestamp_sec=0.283)
    assert d_second.quad_coords == [(0, 0)]

    # 5. Dirty-only aging (0 when clean!) + raster order + starvation protection
    gate_age = DualKeyBeliefGate(
        DualKeyGateConfig(tau_sem_floor=0.05, max_quads_per_tick=1, aging_alpha=0.20)
    )
    gate_age.step(base, timestamp_sec=0.0)
    # Make 3 quads dirty: (2, 4) huge, (0, 0) medium, (1, 0) medium-small
    f_multi = base.clone()
    f_multi[2, 4] = -base[2, 4]  # dist 2.0
    f_multi[0, 0] = _ortho_vec(base[0, 0], seed=401)  # dist 1.0
    f_multi[1, 0] = torch.nn.functional.normalize(base[1, 0] + 0.5 * _ortho_vec(base[1, 0], seed=402), dim=-1)

    d_a1 = gate_age.step(f_multi, timestamp_sec=0.1)
    assert d_a1.quad_coords == [(2, 4)]
    assert gate_age.dirty_wait_ticks is not None
    # Selected quad reset to 0, deferred dirty quads incremented to 1, ALL clean quads strictly 0!
    assert int(gate_age.dirty_wait_ticks[2, 1].item()) == 0
    assert int(gate_age.dirty_wait_ticks[0, 0].item()) == 1
    assert int(gate_age.dirty_wait_ticks[1, 0].item()) == 1
    assert int(gate_age.dirty_wait_ticks[3, 1].item()) == 0  # clean quad MUST be 0!

    # If (1, 0) becomes clean again, its dirty_wait_ticks resets immediately to 0
    f_clean_one = f_multi.clone()
    f_clean_one[1, 0] = base[1, 0]
    d_a2 = gate_age.step(f_clean_one, timestamp_sec=0.2)
    assert d_a2.quad_coords == [(0, 0)]
    assert int(gate_age.dirty_wait_ticks[1, 0].item()) == 0

    # Verify params_hash stability
    assert DualKeyGateConfig().params_hash() == DualKeyGateConfig().params_hash()
    assert DualKeyGateConfig(tau_sem_floor=0.04).params_hash() != DualKeyGateConfig(tau_sem_floor=0.05).params_hash()


def test_action_exempt_clears_stale_cursor_tracker_and_torch_free_protocol_import() -> None:
    """Regression (#42 items 2 & 3):
    - Action-exempt cells clear stale cursor trackers so suppression doesn't re-engage after 500ms.
    - Importing `skydive` and `skydive.protocol.tokens` does NOT import `torch`.
    """
    import subprocess
    import sys

    code = (
        "import sys; import skydive; from skydive.protocol import tokens, ir, ticks; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Action exemption clears stale cursor tracker
    cfg = DualKeyGateConfig(tau_sem_floor=0.05, action_exempt_window_ms=500.0)
    gate = DualKeyBeliefGate(cfg)
    base = _make_base_grid(4, 8, 16)
    state_b = _ortho_vec(base[1, 2], seed=66)
    f1 = base.clone()
    f1[1, 2] = state_b
    gate.step(base, timestamp_sec=0.0)
    gate.step(f1, timestamp_sec=0.50)
    gate.step(base, timestamp_sec=1.00)
    assert gate.step(f1, timestamp_sec=1.50).quad_coords == []  # suppressed
    gate.register_action_target(timestamp_ms=1600.0, grid_cells=[(1, 2)])
    assert gate.step(f1, timestamp_sec=1.80).quad_coords == [(1, 0)]  # exempt + tracker cleared
    # After 500ms expiry (t=2.30s), flipping back to base MUST emit (not immediately re-suppressed!)
    assert gate.step(base, timestamp_sec=2.30).quad_coords == [(1, 0)]


# ---------------------------------------------------------------------------
# 7. Runner: FreshFrameGuard, DualSilenceController, SyncCompactor, StatefulSessionRunner
# ---------------------------------------------------------------------------


def test_fresh_frame_guard_and_dual_silence_controller() -> None:
    from skydive.runner import BACKOFF_SCHEDULE_SEC, DualSilenceController, FreshFrameGuard

    guard = FreshFrameGuard(tau_target_changed=0.06)
    base = _make_base_grid(8, 12, 16)
    step = ActionStep(action_type=ActionType.CLICK, width=384, height=256, x=0.5, y=0.5)

    # 1. Clean fresh frame -> dispatched
    d1 = guard.evaluate(step, timestamp_sec=1.0, pre_act_embeds=base, fresh_embeds=base.clone())
    assert d1.dispatched is True
    assert d1.ack_text == "[ack #1: dispatched]"

    # 2. Target cell changed in fresh frame -> rejected: target_changed
    changed = base.clone()
    changed[4, 6] = _ortho_vec(base[4, 6], seed=91)
    d2 = guard.evaluate(step, timestamp_sec=2.0, pre_act_embeds=base, fresh_embeds=changed)
    assert d2.dispatched is False
    assert d2.status == AckStatus.REJECTED_TARGET_CHANGED
    assert d2.ack_text == "[ack #2: rejected: target_changed]"

    # 3. User input pending preempts dispatch -> rejected: user_input_pending
    d3 = guard.evaluate(
        step, timestamp_sec=3.0, pre_act_embeds=base, fresh_embeds=base.clone(), user_input_pending=True
    )
    assert d3.dispatched is False
    assert d3.status == AckStatus.REJECTED_USER_INPUT_PENDING
    assert d3.ack_text == "[ack #3: rejected: user_input_pending]"

    # 4. Canonical 1-ack-per-<|act|> evaluation for compound click_and_type (no split compat shim)
    comp = ActionStep(action_type=ActionType.CLICK_AND_TYPE, width=384, height=256, x=0.5, y=0.5, params={"text": "hi"})
    d4 = guard.evaluate(comp, timestamp_sec=4.0, pre_act_embeds=base, fresh_embeds=base.clone())
    assert d4.ack_id == 4
    assert d4.dispatched is True

    # DualSilenceController: exact 250ms->30s backoff + non-empty goal-stack <|sleep|> override!
    sil = DualSilenceController()
    delays = [sil.on_wait_emitted().next_heartbeat_delay_sec for _ in range(len(BACKOFF_SCHEDULE_SEC) + 2)]
    assert delays[: len(BACKOFF_SCHEDULE_SEC)] == list(BACKOFF_SCHEDULE_SEC)
    assert delays[-1] == 30.0  # capped at 30s

    # Real event resets backoff to 250ms
    sil.on_real_event()
    assert sil.on_wait_emitted().next_heartbeat_delay_sec == 0.25

    # Empty goal stack -> <|sleep|> enters zero-KV sleep
    tr_sleep = sil.on_sleep_emitted()
    assert tr_sleep.effective_mode == "sleep"
    assert tr_sleep.next_heartbeat_delay_sec is None
    assert tr_sleep.overridden_sleep_to_wait is False
    assert tr_sleep.completed_goals == ()

    # Default live autonomous mode (`allow_autonomous_sleep=True`):
    # Turn-0 bare <|sleep|> right after push_goal (before any <|act|>/<|say|>) MUST NOT swallow the goal,
    # and repeated fallback overrides MUST advance exponential backoff (0.25s -> 0.5s, never spinning at 0.25s)!
    sil.push_goal("Open Safari and check docs.")
    assert sil.acted_or_said_since_user_input is False
    assert sil.forbids_initial_sleep is True
    tr_guard_1 = sil.on_sleep_emitted()
    assert tr_guard_1.effective_mode == "wait"
    assert tr_guard_1.next_heartbeat_delay_sec == BACKOFF_SCHEDULE_SEC[0]
    assert tr_guard_1.overridden_sleep_to_wait is True
    assert tr_guard_1.completed_goals == ()
    assert sil.has_active_goals is True

    tr_guard_2 = sil.on_sleep_emitted()
    assert tr_guard_2.effective_mode == "wait"
    assert tr_guard_2.next_heartbeat_delay_sec == BACKOFF_SCHEDULE_SEC[1]
    assert tr_guard_2.overridden_sleep_to_wait is True
    assert sil.has_active_goals is True

    # Once the model emits any <|act|> or <|say|>, <|sleep|> completes active goals and hibernates cleanly!
    sil.on_model_action_or_say()
    assert sil.acted_or_said_since_user_input is True
    assert sil.forbids_initial_sleep is False
    tr_auto = sil.on_sleep_emitted()
    assert tr_auto.effective_mode == "sleep"
    assert tr_auto.next_heartbeat_delay_sec is None
    assert tr_auto.overridden_sleep_to_wait is False
    assert tr_auto.completed_goals == ("Open Safari and check docs.",)
    assert sil.has_active_goals is False

    # External-verifier mode (`allow_autonomous_sleep=False`): non-empty goal stack overrides <|sleep|> -> 30s <|wait|>!
    sil_ext = DualSilenceController(allow_autonomous_sleep=False)
    sil_ext.push_goal("Watch the CI build until it finishes.")
    tr_over = sil_ext.on_sleep_emitted()
    assert tr_over.effective_mode == "wait"
    assert tr_over.next_heartbeat_delay_sec == 30.0
    assert tr_over.overridden_sleep_to_wait is True
    assert tr_over.completed_goals == ()
    assert sil_ext.has_active_goals is True


def test_sync_compactor_watermarks_and_5_section_s0_reset() -> None:
    from skydive.runner import ActionLedgerEntry, CompactionConfig, SyncCompactor

    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    # Default config is c2_watermark_rich_dialogue: watermark-only (no early stale_keyframes eviction)
    comp_default = SyncCompactor(CompactionConfig(context_window=16384))
    assert comp_default.config.compaction_mode == "c2_watermark_rich_dialogue"
    assert comp_default.config.preserves_dialogue_history is True
    assert comp_default.should_compact(seq_len=5000, is_safe_point=True, stale_keyframes=5, is_qwen4=False) == (False, "")
    assert comp_default.should_compact(seq_len=5000, is_safe_point=True, stale_keyframes=5, is_qwen4=True) == (False, "")
    assert comp_default.should_compact(seq_len=12288, is_safe_point=True) == (True, "soft_safe_point")

    # Legacy c1_legacy_stale3 retains early Qwen4/Qwen3.5 stale_keyframes trigger
    comp = SyncCompactor(CompactionConfig(compaction_mode="c1_legacy_stale3", context_window=16384))

    assert comp.should_compact(seq_len=10000, is_safe_point=True) == (False, "")
    assert comp.should_compact(seq_len=12288, is_safe_point=False) == (False, "")
    assert comp.should_compact(seq_len=12288, is_safe_point=True) == (True, "soft_safe_point")
    # P1-20: Soft incoming keyframe MUST wait for a safe point (never truncate mid-open say/think)
    assert comp.should_compact(seq_len=12288, is_safe_point=False, incoming_keyframe=True) == (False, "")
    assert comp.should_compact(seq_len=12288, is_safe_point=True, incoming_keyframe=True) == (
        True,
        "soft_incoming_keyframe",
    )
    assert comp.should_compact(seq_len=15564, is_safe_point=False) == (True, "hard_watermark")
    # Qwen4 early compaction-ready when >= 2 superseded keyframes accumulate
    assert comp.should_compact(seq_len=5000, is_safe_point=True, stale_keyframes=2, is_qwen4=True) == (
        True,
        "soft_safe_point",
    )

    kf = _make_base_grid(4, 8, 16)
    prefix = comp.build_prefix(
        system_prompt="SYS",
        goal_stack=["Keep original goal verbatim"],
        ledger_entries=[ActionLedgerEntry(1, 1.2, "click(500,300)", AckStatus.DISPATCHED)],
        note_text="Opened dashboard tab.",
        latest_keyframe_embeds=kf,
        timestamp_sec=75.0,
        tokenizer=tok,
        protocol_tokens=pt,
    )
    # Cursor reset to s=0 -> first token has (seq=0, T=0, H=0, W=0)
    assert prefix.position_ids[:, 0].tolist() == [0, 0, 0, 0]
    # Section 5 keyframe is mod-4 aligned!
    first_vp = prefix.token_ids.index(VIDEO_TOKEN_ID)
    assert first_vp % 4 == 0
    assert prefix.token_ids[first_vp - 1] == VISION_START_ID
    assert prefix.visual_embeds.shape == (32, 16)


class _MockCausalOutput:
    def __init__(self, logits: torch.Tensor, past_key_values: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.logits = logits
        self.past_key_values = past_key_values


class _MockCausalMROPEModel(torch.nn.Module):
    """Real causal single-head attention + 3D M-RoPE positional encoding + PLE lookup for parity tests."""

    def __init__(self, vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE, hidden_dim: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.embed = torch.nn.Embedding(vocab_size, hidden_dim)
        self.ple_embed = torch.nn.Embedding(vocab_size, hidden_dim)
        self.q_proj = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lm_head = torch.nn.Linear(hidden_dim, vocab_size, bias=False)
        self.forced_next_ids: List[int] = []
        self._step_ptr = 0

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def _pos_bias(self, position_ids: torch.Tensor) -> torch.Tensor:
        # position_ids: [4, B, L] -> deterministic sinusoidal embedding of (T, H, W)
        t_pos = position_ids[1].float().unsqueeze(-1)
        h_pos = position_ids[2].float().unsqueeze(-1)
        w_pos = position_ids[3].float().unsqueeze(-1)
        freqs = torch.arange(1, self.hidden_dim + 1, device=position_ids.device, dtype=torch.float32) * 0.05
        return 0.1 * (torch.sin(t_pos * freqs) + torch.cos(h_pos * freqs) + torch.sin(w_pos * freqs))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        ple_input_ids: torch.Tensor,
        past_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = True,
    ) -> _MockCausalOutput:
        h = inputs_embeds + 0.05 * self.ple_embed(ple_input_ids) + self._pos_bias(position_ids)
        q = self.q_proj(h)
        k_new = self.k_proj(h)
        v_new = self.v_proj(h)
        if past_key_values is not None:
            k_all = torch.cat([past_key_values[0], k_new], dim=1)
            v_all = torch.cat([past_key_values[1], v_new], dim=1)
        else:
            k_all, v_all = k_new, v_new

        L_q = q.shape[1]
        L_k = k_all.shape[1]
        past_len = L_k - L_q
        scores = torch.matmul(q, k_all.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        q_idx = torch.arange(past_len, past_len + L_q, device=h.device).unsqueeze(1)
        k_idx = torch.arange(0, L_k, device=h.device).unsqueeze(0)
        causal = k_idx <= q_idx
        scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        attn = torch.softmax(scores, dim=-1)
        out_h = self.o_proj(torch.matmul(attn, v_all))
        logits = self.lm_head(out_h)

        if self.forced_next_ids and self._step_ptr < len(self.forced_next_ids):
            target = self.forced_next_ids[self._step_ptr]
            self._step_ptr += 1
            logits = torch.full_like(logits, -10.0)
            logits[:, -1, target] = 10.0

        return _MockCausalOutput(logits=logits, past_key_values=(k_all, v_all))


def test_stateful_runner_logit_parity_and_dual_watermark_decoding() -> None:
    from skydive.runner import RunnerConfig, StatefulSessionRunner, verify_incremental_logit_parity

    torch.manual_seed(0)
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    model = _MockCausalMROPEModel(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_dim=16)

    # 1. Exact full-forward vs incremental-decode logit parity!
    grid_hw = (4, 8)
    base = _make_base_grid(4, 8, 16)
    t1 = build_visual_tick(0, 0.0, [(0, 0), (1, 4)], tok, pt)
    t2 = build_wait_heartbeat_tick(0.5, tok)
    t3 = build_visual_tick(t1.num_tokens + t2.num_tokens, 1.0, [(2, 4)], tok, pt)

    parity = verify_incremental_logit_parity(
        model=model,
        chunk_token_ids=[t1.token_ids, t2.token_ids, t3.token_ids],
        chunk_visual_coords=[t1.visual_coords, None, t3.visual_coords],
        chunk_visual_embeds=[
            torch.cat([base[0, 0:4], base[1, 4:8]], dim=0),
            None,
            base[2, 4:8],
        ],
        grid_hw=grid_hw,
        mrope_mode="full_canvas",
    )
    assert parity["max_abs_diff"] < 1e-5
    assert parity["top1_match_rate"] == 1.0

    # 2. Dual-watermark decoding:
    # Helper to prime next token sequence cleanly before decode_micro_turn
    def _prime_forced(ids_to_emit: List[int]) -> None:
        assert runner.last_logits is not None
        logits = torch.full_like(runner.last_logits.clone(), -10.0)
        logits[:, ids_to_emit[0]] = 10.0
        runner.last_logits = logits
        model.forced_next_ids = ids_to_emit[1:]
        model._step_ptr = 0

    # (a) 1-token <|wait|> stop
    runner = StatefulSessionRunner(model, tok, pt, config=RunnerConfig(grid_hw=grid_hw))
    runner.start_session(initial_frame_embeds=base, timestamp_sec=0.0, user_goal="Click OK")
    _prime_forced([pt.wait_id])
    out_wait = runner.decode_micro_turn()
    assert out_wait.stop_reason == "wait"
    assert len(out_wait.generated_ids) == 1

    # (b) Soft clause yield on <|say|> at 12..16 tokens punctuation when external event pending (ZERO yield token!)
    say_ids = [pt.say_start_id] + tok.encode("Checking the page, wait.", add_special_tokens=False) + [pt.say_end_id]
    _prime_forced(say_ids)
    out_say = runner.decode_micro_turn(external_event_pending=lambda: True)
    assert out_say.stop_reason == "clause_yield"
    assert 12 <= len(out_say.generated_ids) <= 17
    assert "<|yield|>" not in out_say.generated_text
    # Finish closing say block cleanly
    runner.open_block = None

    # (c) Atomic <|act|> protection: ignores external_event_pending until <|/act|> closes!
    act_str = ActionStep(action_type=ActionType.CLICK, width=256, height=128, x=0.5, y=0.5).render_action_text()
    act_ids = tok.encode(act_str, add_special_tokens=False)
    assert len(act_ids) <= 28
    _prime_forced(act_ids)
    out_act = runner.decode_micro_turn(external_event_pending=lambda: True)
    assert out_act.stop_reason == "act_closed"
    assert out_act.parsed_action is not None
    assert out_act.parsed_action.action_type == "click"


# ---------------------------------------------------------------------------
# 8. Stage 0 Gate Scripts (G5, G3, G4, Markdown Report)
# ---------------------------------------------------------------------------


def test_stage0_gate_utilities_g5_g3_g4() -> None:
    from skydive.eval.gates.g3_gate_calib import calibrate_gate_g3, run_position_linear_probe
    from skydive.eval.gates.g4_latency import benchmark_g4_latency
    from skydive.eval.gates.g5_coords import (
        evaluate_g5_gate_decision,
        generate_synthetic_grounding_samples,
        parse_predicted_point,
    )
    from skydive.eval.gates.run_all_gates import format_gates_markdown

    # G5 gate decision rule & parser
    samples = generate_synthetic_grounding_samples(n_samples=4, width=640, height=352)
    assert len(samples) == 4
    cfg1000 = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)
    assert parse_predicted_point("Target is at (500, 250).", 1280, 704, cfg1000) == (0.5, 0.25)
    assert evaluate_g5_gate_decision(0.80, 0.74)["qwen4_passed_g5"] is True
    assert evaluate_g5_gate_decision(0.80, 0.70)["qwen4_passed_g5"] is False
    assert evaluate_g5_gate_decision(0.80, 0.70)["selected_flagship"] == "Qwen/Qwen3.5-35B-A3B"

    # G3 linear probe achieves R^2 ~ 1.0 on spatially encoded embeddings + calibrator runs cleanly
    h_m, w_m = 11, 20
    pos_feats = torch.zeros((h_m, w_m, 8))
    for r in range(h_m):
        for c in range(w_m):
            pos_feats[r, c, 0] = r / float(h_m - 1)
            pos_feats[r, c, 1] = c / float(w_m - 1)
    probe = run_position_linear_probe(pos_feats)
    assert probe["r2_mean"] > 0.99 and probe["probe_passed"] is True

    mock_vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")
    g3_res = calibrate_gate_g3(mock_vit, bitrates_mbps=(), width=640, height=352)
    assert g3_res["recommended_tau_sem_floor"] > 0.0

    # G4 benchmark on mock causal LM + Markdown report rendering
    tok = DummyQwenTokenizer()
    model = _MockCausalMROPEModel(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_dim=16)
    g4_res = benchmark_g4_latency(model=model, tokenizer=tok, vit=None, num_ticks=15, grid_hw=(4, 8), context_window=256)
    assert g4_res["incremental_logit_parity"]["max_abs_diff"] < 1e-5
    assert g4_res["compaction_count"] >= 1

    md = format_gates_markdown({"g3": g3_res, "g4": {"MockLM": g4_res}})
    assert "Gate G3" in md and "Gate G4" in md


def test_regressions_52_agentnet_holdout_schema_and_stale_keyframes(tmp_path) -> None:
    """Regression tests for #52:
    1. `load_agentnet_holdout` reads exact `open-datasets/agentnet.py` schema + relative `images_root`.
    2. `StatefulSessionRunner.stale_keyframes` counts ONLY superseded keyframes (0 -> 1 -> 2).
    """
    import json
    from skydive.eval.gates.g5_coords import load_agentnet_holdout
    from skydive.runner import RunnerConfig, StatefulSessionRunner

    holdout_file = tmp_path / "g5_holdout_500.jsonl"
    rows = [
        # Exact `agentnet.py` schema
        {
            "id": "agentnet_u_0001_s0",
            "image_path": "ubuntu/img_001.png",
            "ir": {"action_type": "click", "norm_x": 0.4, "norm_y": 0.6, "width": 1920, "height": 1080, "params": {}},
            "messages": [
                {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nOpen Firefox"},
                {"role": "assistant", "content": "<tool_call>...</tool_call>"},
            ],
        },
        # Non-coordinate step (norm_x=None) must be skipped cleanly
        {
            "id": "agentnet_u_0001_s1",
            "image_path": "ubuntu/img_002.png",
            "ir": {"action_type": "key", "norm_x": None, "norm_y": None, "width": 1920, "height": 1080, "params": {"key": "Enter"}},
            "messages": [{"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nPress Enter"}],
        },
        # Flat schema fallback
        {"sample_id": "flat_01", "instruction": "Click Save", "x": 0.25, "y": 0.75, "image_path": "/abs/save.png"},
    ]
    holdout_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = load_agentnet_holdout(holdout_file, max_samples=10, images_root=tmp_path / "imgs")
    assert len(loaded) == 2
    assert loaded[0].sample_id == "agentnet_u_0001_s0"
    assert loaded[0].instruction == "Open Firefox"
    assert loaded[0].image_path == str(tmp_path / "imgs" / "ubuntu/img_001.png")
    assert abs(0.5 * (loaded[0].bbox[0] + loaded[0].bbox[2]) - 0.4) < 1e-6
    assert loaded[1].sample_id == "flat_01"
    assert loaded[1].image_path == "/abs/save.png"

    # Stale keyframe off-by-one regression
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    model = _MockCausalMROPEModel(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_dim=16)
    grid_hw = (4, 8)
    base = _make_base_grid(4, 8, 16)
    from skydive.runner import CompactionConfig

    runner = StatefulSessionRunner(
        model,
        tok,
        pt,
        config=RunnerConfig(
            grid_hw=grid_hw,
            is_qwen4=True,
            compaction_config=CompactionConfig(compaction_mode="c1_legacy_stale3"),
        ),
    )

    # 1st keyframe is active -> 0 stale keyframes
    runner.start_session(initial_frame_embeds=base, timestamp_sec=0.0)
    assert runner.has_active_keyframe is True
    assert runner.stale_keyframes == 0

    # 2nd keyframe supersedes the 1st -> 1 stale keyframe (does NOT trigger Qwen4 compaction yet!)
    _, _, compacted2 = runner.ingest_frame_embeds(-base, timestamp_sec=1.0, force_keyframe=True)
    assert compacted2 is False
    assert runner.stale_keyframes == 1

    # 3rd keyframe supersedes the 2nd -> 2 stale keyframes -> next incoming keyframe triggers compaction
    _, _, compacted3 = runner.ingest_frame_embeds(base, timestamp_sec=2.0, force_keyframe=True)
    assert compacted3 is False
    assert runner.stale_keyframes == 2

    # 4th keyframe sees stale_keyframes == 2 -> compacts synchronously, returns non-None TickSegment, and resets stale_keyframes to 0!
    _, tick4, compacted4 = runner.ingest_frame_embeds(-base, timestamp_sec=3.0, force_keyframe=True)
    assert compacted4 is True
    assert tick4 is not None and tick4.tick_type == "compaction_keyframe" and tick4.is_keyframe is True
    assert len(tick4.visual_coords) == grid_hw[0] * grid_hw[1]
    assert runner.stale_keyframes == 0
    assert runner.has_active_keyframe is True


def test_gate_modal_dirty_ratio_and_quad_cap_keyframe_fallback() -> None:
    """Step 1 (#288): blocking modals (dirty_ratio=0.35 or >48 dirty quads) emit full keyframe;
    legacy (0.40, None) remains selectable and preserves exact cache hash 7a762ba4d3ba6e19.
    """
    h_m, w_m, d = 22, 40, 16  # 880 cells = 220 quads
    base = _make_base_grid(h_m, w_m, d)

    # 1. Blocking modal covering 35% of cells (308/880 cells = 0.35, 77 quads):
    #    - Upgraded default (0.25 / 48) -> FULL KEYFRAME (never truncated to 16 quads!)
    #    - Legacy (0.40 / None) -> backward-compatible 16-quad sparse cap
    modal_frame = base.clone()
    for r in range(4, 18):  # 14 rows x 22 cols = 308 cells (35.0%)
        for c in range(9, 31):
            modal_frame[r, c] = _ortho_vec(base[r, c], seed=r * 100 + c)

    gate_new = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.0274))
    gate_new.step(base, timestamp_sec=0.0)
    dec_new = gate_new.step(modal_frame, timestamp_sec=0.5)
    assert dec_new.is_keyframe is True
    assert len(dec_new.quad_coords) == 220
    assert 0.34 < dec_new.dirty_ratio < 0.36

    gate_legacy = DualKeyBeliefGate(
        DualKeyGateConfig(
            tau_sem_floor=0.0274,
            k_sigma=3.0,
            k_sigma_lossy=1.82,
            keyframe_dirty_ratio=0.40,
            keyframe_max_dirty_quads=None,
        )
    )
    assert gate_legacy.config.params_hash() == "7a762ba4d3ba6e19"
    assert gate_new.config.params_hash() != "7a762ba4d3ba6e19"
    gate_legacy.step(base, timestamp_sec=0.0)
    dec_legacy = gate_legacy.step(modal_frame, timestamp_sec=0.5)
    assert dec_legacy.is_keyframe is False
    assert len(dec_legacy.quad_coords) == 16

    # 2. Scattered modal/overlay with dirty_ratio <= 0.25 (only 1 cell per quad across 52 quads -> 52/880 = 5.9%)
    #    but num_dirty_quads = 52 > 48 -> MUST trigger full keyframe via keyframe_max_dirty_quads!
    scattered = base.clone()
    count = 0
    for r in range(h_m):
        for q in range(w_m // 4):
            if count < 52:
                c = 4 * q
                scattered[r, c] = _ortho_vec(base[r, c], seed=5000 + count)
                count += 1
    gate_q = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.0274))
    gate_q.step(base, timestamp_sec=0.0)
    dec_q = gate_q.step(scattered, timestamp_sec=0.5)
    assert dec_q.dirty_ratio < 0.10
    assert dec_q.is_keyframe is True
    assert len(dec_q.quad_coords) == 220

    # 3. Localized edit (12 dirty quads <= 48, dirty_ratio = 5.45% <= 0.25) -> sparse 12 quads, NOT keyframe!
    local = base.clone()
    for r in range(3):
        for c in range(16):  # 3 rows x 4 quads = 12 quads (48 cells = 5.45%)
            local[r, c] = _ortho_vec(base[r, c], seed=9000 + r * 40 + c)
    gate_l = DualKeyBeliefGate(DualKeyGateConfig(tau_sem_floor=0.0274))
    gate_l.step(base, timestamp_sec=0.0)
    dec_l = gate_l.step(local, timestamp_sec=0.5)
    assert dec_l.is_keyframe is False
    assert len(dec_l.quad_coords) == 12


def test_qwen35_stale_keyframes_and_goal_switch_compaction() -> None:
    """Step 1 (#288): Qwen3.5-4B compacts on stale_keyframes >= 3 at safe point, Qwen4 at >= 2,
    and multi-task goal switch compacts cleanly when stale_keyframes >= compact_on_goal_switch_after_stale (2).
    """
    from skydive.runner import CompactionConfig, RunnerConfig, StatefulSessionRunner, SyncCompactor

    comp = SyncCompactor(CompactionConfig(compaction_mode="c1_legacy_stale3", context_window=16384))
    # Non-Qwen4 (Qwen3.5-4B): stale_keyframes=2 does NOT compact; stale_keyframes=3 DOES at safe point
    assert comp.should_compact(seq_len=5000, is_safe_point=True, stale_keyframes=2, is_qwen4=False) == (False, "")
    assert comp.should_compact(seq_len=5000, is_safe_point=False, stale_keyframes=3, is_qwen4=False) == (False, "")
    assert comp.should_compact(seq_len=5000, is_safe_point=True, stale_keyframes=3, is_qwen4=False) == (
        True,
        "soft_safe_point",
    )
    # Qwen4 still triggers at >= 2
    assert comp.should_compact(seq_len=5000, is_safe_point=True, stale_keyframes=2, is_qwen4=True) == (
        True,
        "soft_safe_point",
    )
    # Goal switch triggers at stale_keyframes >= 2 on safe point
    assert comp.should_compact(
        seq_len=5000, is_safe_point=True, stale_keyframes=1, is_qwen4=False, goal_switched=True
    ) == (False, "")
    assert comp.should_compact(
        seq_len=5000, is_safe_point=True, stale_keyframes=2, is_qwen4=False, goal_switched=True
    ) == (True, "goal_switch_stale_keyframes")

    # End-to-end runner test (Qwen3.5-4B, is_qwen4=False):
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    model = _MockCausalMROPEModel(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_dim=16)
    grid_hw = (4, 8)
    base = _make_base_grid(4, 8, 16)

    # Part A: 3 stale keyframes -> next safe point (wait heartbeat) compacts synchronously (c1_legacy_stale3)!
    runner = StatefulSessionRunner(
        model,
        tok,
        pt,
        config=RunnerConfig(
            grid_hw=grid_hw,
            is_qwen4=False,
            compaction_config=CompactionConfig(compaction_mode="c1_legacy_stale3"),
        ),
    )
    runner.start_session(initial_frame_embeds=base, timestamp_sec=0.0, user_goal="Goal 1")
    assert runner.stale_keyframes == 0
    _, _, c1 = runner.ingest_frame_embeds(-base, timestamp_sec=1.0, force_keyframe=True)
    _, _, c2 = runner.ingest_frame_embeds(base, timestamp_sec=2.0, force_keyframe=True)
    _, _, c3 = runner.ingest_frame_embeds(-base, timestamp_sec=3.0, force_keyframe=True)
    assert (c1, c2, c3) == (False, False, False)
    assert runner.stale_keyframes == 3
    prev_compactions = runner.compactor.metrics.compaction_count
    runner.ingest_wait_heartbeat(timestamp_sec=3.5)
    assert runner.compactor.metrics.compaction_count == prev_compactions + 1
    assert runner.stale_keyframes == 0

    # Part B: 2 stale keyframes -> streaming follow-up goal switch compacts & keeps new goal verbatim!
    _, _, _ = runner.ingest_frame_embeds(base, timestamp_sec=4.0, force_keyframe=True)
    _, _, _ = runner.ingest_frame_embeds(-base, timestamp_sec=5.0, force_keyframe=True)
    assert runner.stale_keyframes == 2
    comp_before_goal = runner.compactor.metrics.compaction_count
    runner.ingest_user_input(timestamp_sec=6.0, user_text="Goal 2: Upgrade customer tier")
    assert runner.compactor.metrics.compaction_count == comp_before_goal + 1
    assert runner.stale_keyframes == 0
    assert "Goal 2: Upgrade customer tier" in runner.silence.goal_stack

    # Part C (regression): compaction inside @torch.inference_mode() decode_micro_turn() MUST NOT
    # leave inference tensors inside DualKeyBeliefGate that crash subsequent ingest_frame_embeds()!
    _, _, _ = runner.ingest_frame_embeds(base, timestamp_sec=7.0, force_keyframe=True)
    _, _, _ = runner.ingest_frame_embeds(-base, timestamp_sec=8.0, force_keyframe=True)
    _, _, _ = runner.ingest_frame_embeds(base, timestamp_sec=9.0, force_keyframe=True)
    assert runner.stale_keyframes == 3
    assert runner.last_logits is not None
    logits = torch.full_like(runner.last_logits.clone(), -10.0)
    logits[:, pt.wait_id] = 10.0
    runner.last_logits = logits
    out_w = runner.decode_micro_turn()
    assert out_w.stop_reason == "wait" and out_w.compacted is True
    # Subsequent frame ingest triggers _dirty_wait_ticks.zero_() outside inference_mode — must succeed!
    dec_after, _, _ = runner.ingest_frame_embeds(-base, timestamp_sec=10.0)
    assert dec_after.is_keyframe is True


# ---------------------------------------------------------------------------
# 9. OSS Release P0/P1 Runtime, Gate, IR, Guard & Compaction Regression Suite
# ---------------------------------------------------------------------------


def test_p0_gate_default_tau_and_fps_window_scaling() -> None:
    cfg_default = DualKeyGateConfig()
    assert cfg_default.tau_sem_floor == pytest.approx(0.04)
    assert cfg_default.params_hash() == "ed20f53f0c34388a"
    assert cfg_default.force_corner_anchors is False
    cfg_corners = DualKeyGateConfig(force_corner_anchors=True)
    assert cfg_corners.params_hash() != cfg_default.params_hash()

    cfg_legacy = DualKeyGateConfig(
        tau_sem_floor=0.0274,
        k_sigma=3.0,
        k_sigma_lossy=1.82,
        keyframe_dirty_ratio=0.40,
        keyframe_max_dirty_quads=None,
    )
    assert cfg_legacy.params_hash() == "7a762ba4d3ba6e19"

    # Low-FPS (2.0 FPS video) noise window respects fps cleanly (4.0s * 2.0 = 8 frames, not 120!)
    gate_2fps = DualKeyBeliefGate(DualKeyGateConfig(fps=2.0, noise_window_sec=4.0))
    assert gate_2fps._adj_history.maxlen == 8
    gate_1fps = DualKeyBeliefGate(DualKeyGateConfig(fps=1.0, noise_window_sec=4.0, min_noise_samples=5))
    assert gate_1fps._adj_history.maxlen == 5  # never < min_noise_samples


def test_p1_ir_single_quote_fallback_whitespace_and_static_tool_call() -> None:
    from skydive.protocol.ir import parse_static_tool_call

    cfg = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)

    # Single-quoted Python string literals & whitespace/newlines in parse_action_text
    t_step = parse_action_text("<|act|>\n  type( 'hello, world!' )\n<|/act|>", coord_config=cfg)
    assert t_step.action_type == "type" and t_step.params["text"] == "hello, world!"

    k_step = parse_action_text("key('Enter')", coord_config=cfg)
    assert k_step.action_type == "key" and k_step.params["key"] == "Enter"

    hk_step = parse_action_text("hotkey('ctrl+shift+p')", coord_config=cfg)
    assert hk_step.action_type == "hotkey" and hk_step.params["keys"] == ["ctrl", "shift", "p"]

    sel_step = parse_action_text("select( 400 , 500 , 'Enterprise' )", coord_config=cfg)
    assert sel_step.action_type == "select" and sel_step.params["value"] == "Enterprise"
    assert abs((sel_step.x or 0.0) - 0.4) < 1e-4

    term_step = parse_action_text("<|act|>terminate('success')<|/act|>", coord_config=cfg)
    assert term_step.action_type == "terminate" and term_step.params["status"] == "success"

    cat_step = parse_action_text("click(500, 300) ; type('search query')", coord_config=cfg)
    assert cat_step.action_type == "click_and_type"
    assert cat_step.params["text"] == "search query"
    assert abs((cat_step.x or 0.0) - 0.5) < 1e-4 and abs((cat_step.y or 0.0) - 0.3) < 1e-4

    # Bucket 3 static <tool_call> round-trip + aliases + single-quoted payload + <think> prefix
    orig = ActionStep(
        action_type=ActionType.DRAG,
        width=1280,
        height=704,
        x=0.2,
        y=0.3,
        end_x=0.7,
        end_y=0.8,
    )
    rendered_tc = orig.render_static_tool_call(cfg)
    parsed_tc = parse_static_tool_call(f"<think>dragging</think>\n{rendered_tc}", width=1280, height=704, coord_config=cfg)
    assert parsed_tc.action_type == "drag"
    assert abs((parsed_tc.x or 0.0) - 0.2) < 0.002
    assert abs((parsed_tc.end_y or 0.0) - 0.8) < 0.002

    # Qwen alias + single quotes
    alias_tc = "<tool_call>{'name': 'computer_use', 'arguments': {'action': 'left_click', 'coordinate': [250, 750]}}</tool_call>"
    parsed_alias = parse_static_tool_call(alias_tc, coord_config=cfg)
    assert parsed_alias.action_type == "click"
    assert abs((parsed_alias.x or 0.0) - 0.25) < 1e-4
    assert abs((parsed_alias.y or 0.0) - 0.75) < 1e-4

    # YX coordinate order
    cfg_yx = CoordConfig(CoordFormat.NORM_1000, CoordOrder.YX)
    yx_tc = '<tool_call>{"name": "computer_use", "arguments": {"action": "click", "coordinate": [300, 600]}}</tool_call>'
    parsed_yx = parse_static_tool_call(yx_tc, coord_config=cfg_yx)
    assert abs((parsed_yx.x or 0.0) - 0.6) < 1e-4 and abs((parsed_yx.y or 0.0) - 0.3) < 1e-4


def test_p0_peft_wrapper_routing_and_ple_guard() -> None:
    from contextlib import contextmanager
    from skydive.runner.stateful_runner import _forward_lm_with_embeds

    class _FakeTextOut:
        def __init__(self, last_hidden_state: torch.Tensor, cache: Any) -> None:
            self.last_hidden_state = last_hidden_state
            self.cache = cache

    class _FakeQwen35LangModel(torch.nn.Module):
        """Mimics Qwen3_5TextModel: declares `cache` + `**kwargs`, NO `ple_input_ids`, NO `ple_embed`."""

        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d, d, bias=False)
            self.seen_kwargs: Dict[str, Any] = {}

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            cache: Any = None,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> _FakeTextOut:
            self.seen_kwargs = dict(kwargs)
            self.seen_kwargs["_used_cache_kw"] = True
            return _FakeTextOut(self.proj(inputs_embeds), cache="next_cache")

    class _FakeQwen4LangModel(torch.nn.Module):
        """Mimics Qwen4MoeTextModel: explicitly declares `ple_input_ids`."""

        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d, d, bias=False)
            self.seen_ple: torch.Tensor | None = None

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            cache: Any = None,
            use_cache: bool = True,
        ) -> _FakeTextOut:
            self.seen_ple = ple_input_ids
            return _FakeTextOut(self.proj(inputs_embeds), cache="q4_cache")

    class _FakeInner(torch.nn.Module):
        def __init__(self, lang: torch.nn.Module) -> None:
            super().__init__()
            self.language_model = lang

    class _TrackedHead(torch.nn.Module):
        def __init__(self, d: int = 8, vocab: int = 32) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(d, vocab, bias=False)
            self.seen_seq_lens: List[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_seq_lens.append(int(x.shape[1]))
            return self.linear(x)

    class _FakeVLM(torch.nn.Module):
        def __init__(self, lang: torch.nn.Module, head: _TrackedHead) -> None:
            super().__init__()
            self.model = _FakeInner(lang)
            self.lm_head = head

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Should route via language_model + lm_head, NOT top-level VLM.forward!")

    class _FakePeftWrapper(torch.nn.Module):
        def __init__(self, base: torch.nn.Module) -> None:
            super().__init__()
            self.model = base  # mimics PeftModel where `.model` is the VLM (no `.language_model`)!
            self.hooks_entered = 0

        def get_base_model(self) -> torch.nn.Module:
            return self.model

        @contextmanager
        def _enable_peft_forward_hooks(self, *args: Any, **kwargs: Any):
            self.hooks_entered += 1
            yield

    lang35 = _FakeQwen35LangModel(d=8)
    head35 = _TrackedHead(d=8, vocab=32)
    vlm35 = _FakeVLM(lang35, head35)
    peft35 = _FakePeftWrapper(vlm35)

    emb = torch.randn(1, 16, 8)
    mask = torch.ones(1, 16, dtype=torch.long)
    pos = torch.zeros(4, 1, 16, dtype=torch.long)
    ple = torch.ones(1, 16, dtype=torch.long)

    logits35, cache35 = _forward_lm_with_embeds(
        model=peft35,
        inputs_embeds=emb,
        attention_mask=mask,
        position_ids=pos,
        ple_input_ids=ple,
        last_token_only=True,
    )
    assert peft35.hooks_entered == 1
    assert cache35 == "next_cache"
    assert logits35.shape == (1, 1, 32)
    assert head35.seen_seq_lens == [1]  # sliced BEFORE lm_head!
    assert "ple_input_ids" not in lang35.seen_kwargs  # NOT passed despite **kwargs!

    # Qwen4 PEFT wrapper DOES receive ple_input_ids
    lang4 = _FakeQwen4LangModel(d=8)
    head4 = _TrackedHead(d=8, vocab=32)
    vlm4 = _FakeVLM(lang4, head4)
    peft4 = _FakePeftWrapper(vlm4)
    logits4, cache4 = _forward_lm_with_embeds(
        model=peft4,
        inputs_embeds=emb,
        attention_mask=mask,
        position_ids=pos,
        ple_input_ids=ple,
        last_token_only=True,
    )
    assert peft4.hooks_entered == 1
    assert cache4 == "q4_cache"
    assert lang4.seen_ple is not None and torch.equal(lang4.seen_ple, ple)
    assert logits4.shape == (1, 1, 32)


def test_p0_p1_grid_hw_autosync_ingest_frame_and_verify_and_ack() -> None:
    from skydive.runner import RunnerConfig, StatefulSessionRunner

    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    model = _MockCausalMROPEModel(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_dim=16)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    # 1. Auto-sync grid_hw on 16:10 (1440x900 -> 25x40), 4:3 (1024x768 -> 24x32), and video low-res (1920x1080 -> 11x20)
    for mode, (w, h), expected_hw in [
        ("gui", (1440, 900), (25, 40)),
        ("gui", (1024, 768), (24, 32)),
        ("video", (1920, 1080), (11, 20)),
    ]:
        runner = StatefulSessionRunner(
            model,
            tok,
            pt,
            vit=vit,
            config=RunnerConfig.for_mode(mode),  # type: ignore[arg-type]
        )
        img = Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8))
        runner.start_session(initial_frame=img, timestamp_sec=0.0, user_goal="Test")
        assert runner.config.grid_hw is None
        assert runner.cursor.grid_hw == expected_hw
        assert runner.has_active_keyframe is True

    # 2. Raw ingest_frame locks resolution to active session grid_hw + emits wait heartbeat if clean
    runner = StatefulSessionRunner(model, tok, pt, vit=vit, config=RunnerConfig.for_mode("video"))
    img0 = Image.fromarray(np.full((360, 640, 3), 20, dtype=np.uint8))
    runner.start_session(initial_frame=img0, timestamp_sec=0.0, user_goal="Watch screen")
    assert runner.cursor.grid_hw == (11, 20)

    # Identical frame -> clean -> emits wait_heartbeat automatically!
    dec_clean, tick_clean, comp_clean = runner.ingest_frame(img0, timestamp_sec=0.5)
    assert dec_clean.has_visual_update is False
    assert comp_clean is False
    assert tick_clean is not None and tick_clean.tick_type == "wait_heartbeat"

    # Mid-session resolution change seamlessly triggers a keyframe and syncs cursor.grid_hw
    dec_sw, _, _ = runner.ingest_frame_embeds(torch.zeros((4, 8, 16)), timestamp_sec=1.0)
    assert dec_sw.is_keyframe is True
    assert runner.cursor.grid_hw == (4, 8)
    # Restore original (11, 20) canvas before verifying verify_and_ack below
    dec_back, _, _ = runner.ingest_frame(img0, timestamp_sec=1.1)
    assert dec_back.is_keyframe is True
    assert runner.cursor.grid_hw == (11, 20)

    # 3. verify_and_ack: dispatched path vs rejected path (updating last_seen_frame_embeds & is_keyframe)
    step = ActionStep(action_type=ActionType.CLICK, width=640, height=352, x=0.5, y=0.5)
    gdec_ok, gate_ok = runner.verify_and_ack(step, timestamp_sec=1.2, fresh_frame=img0)
    assert gdec_ok.dispatched is True
    assert gate_ok is None
    assert runner.last_timestamp_sec == pytest.approx(1.2)
    assert len(runner.guard.ledger) == 1

    # Layout shift on fresh frame -> rejected: target_changed + keyframe visual update + stale_keyframes += 1!
    pre_emb = runner.last_seen_frame_embeds
    assert pre_emb is not None
    shifted_emb = -pre_emb
    stale_before = runner.stale_keyframes
    gdec_rej, gate_rej = runner.verify_and_ack(
        step,
        timestamp_sec=1.5,
        fresh_frame_embeds=shifted_emb,
        pre_act_embeds=pre_emb,
    )
    assert gdec_rej.dispatched is False
    assert gdec_rej.status == AckStatus.REJECTED_TARGET_CHANGED
    assert gate_rej is not None and gate_rej.is_keyframe is True
    assert runner.stale_keyframes == stale_before + 1
    assert runner.last_timestamp_sec == pytest.approx(1.5)
    assert runner.last_seen_frame_embeds is not None
    assert torch.allclose(runner.last_seen_frame_embeds, shifted_emb)


def test_p0_p1_atomic_act_eos_note_reset_and_s4_compaction_format() -> None:
    from skydive.runner import (
        ActionLedgerEntry,
        CompactionConfig,
        DualSilenceController,
        RunnerConfig,
        StatefulSessionRunner,
        SyncCompactor,
    )

    tok = DummyQwenTokenizer()
    tok.eos_token_id = 151643
    tok._tok2id["<|endoftext|>"] = 151643
    tok._id2tok[151643] = "<|endoftext|>"
    pt = bind_protocol_tokens(tok)
    model = _MockCausalMROPEModel(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_dim=16)
    grid_hw = (4, 8)
    base = _make_base_grid(4, 8, 16)

    def _prime(runner: StatefulSessionRunner, ids_to_emit: List[int]) -> None:
        assert runner.last_logits is not None
        logits = torch.full_like(runner.last_logits.clone(), -10.0)
        logits[:, ids_to_emit[0]] = 10.0
        runner.last_logits = logits
        model.forced_next_ids = ids_to_emit[1:]
        model._step_ptr = 0

    # 1. Atomic <|act|> protection past max_uninterrupted_tokens (never truncates mid-act, never leaves open_block="act")
    runner = StatefulSessionRunner(
        model,
        tok,
        pt,
        config=RunnerConfig(grid_hw=grid_hw, max_uninterrupted_tokens=10, hard_act_budget=28),
    )
    runner.start_session(initial_frame_embeds=base, timestamp_sec=0.0, user_goal="Submit form")
    think_and_act = (
        [pt.think_start_id]  # type: ignore[list-item]
        + tok.encode("ok", add_special_tokens=False)  # <think>ok</think> = 4 tokens; <|act|> opens on token 5!
        + [pt.think_end_id]  # type: ignore[list-item]
        + tok.encode("<|act|>click(500,300)<|/act|>", add_special_tokens=False)
    )
    assert len(think_and_act) > 10  # enters <|act|> at token 5, finishes at token 20 > max_uninterrupted_tokens=10!
    _prime(runner, think_and_act)
    out_act = runner.decode_micro_turn(external_event_pending=lambda: runner.open_block == "act")
    assert out_act.stop_reason == "act_closed"
    assert out_act.parsed_action is not None and out_act.parsed_action.action_type == "click"
    assert runner.open_block is None

    # Unclosed <|act|> hits hard_act_budget and cleanly resets open_block=None
    unclosed_act = [pt.act_start_id] + tok.encode("x" * 40, add_special_tokens=False)
    _prime(runner, unclosed_act)
    out_cap = runner.decode_micro_turn()
    assert out_cap.stop_reason == "act_hard_cap"
    assert len(out_cap.generated_ids) == 28
    assert runner.open_block is None

    # 2. EOS token does NOT pollute persistent KV cache (seq_len & cursor.seq_pos unchanged on EOS!)
    seq_before_eos = runner.seq_len
    pos_before_eos = runner.cursor.seq_pos
    _prime(runner, [tok.eos_token_id])
    out_eos = runner.decode_micro_turn()
    assert out_eos.stop_reason == "eos"
    assert out_eos.generated_ids == []
    assert runner.seq_len == seq_before_eos
    assert runner.cursor.seq_pos == pos_before_eos

    # 3. <note>...</note> captured into runner.last_note and carried into Section 4 of compaction
    runner_note = StatefulSessionRunner(
        model,
        tok,
        pt,
        config=RunnerConfig(grid_hw=grid_hw, max_uninterrupted_tokens=64),
    )
    runner_note.start_session(initial_frame_embeds=base, timestamp_sec=0.0, user_goal="Edit settings")
    note_ids = [pt.note_start_id] + tok.encode("Opened settings tab.", add_special_tokens=False) + [pt.note_end_id]
    _prime(runner_note, note_ids)
    out_note = runner_note.decode_micro_turn()
    assert out_note.stop_reason == "closed_block"
    assert out_note.mode == "note"
    assert runner_note.last_note == "Opened settings tab."
    assert runner_note.open_block is None

    # 4. soft_tokens_in_turn resets after </think> AND plain text after </think> updates mode to "text"
    think_then_say = (
        [pt.think_start_id]  # type: ignore[list-item]
        + tok.encode("abcdefghijklmnop", add_special_tokens=False)  # 16 tokens in think
        + [pt.think_end_id]  # type: ignore[list-item]
        + [pt.say_start_id]
        + tok.encode("Done.", add_special_tokens=False)
        + [pt.say_end_id]
    )
    # Only trigger external_event AFTER </think> (so say gets full soft budget and closes cleanly on "Done.")
    call_count = 0

    def _event_only_in_say() -> bool:
        nonlocal call_count
        call_count += 1
        return runner_note.open_block == "say"

    _prime(runner_note, think_then_say)
    out_say = runner_note.decode_micro_turn(external_event_pending=_event_only_in_say)
    assert out_say.stop_reason == "closed_block"  # did NOT prematurely yield on token 1 of <|say|>!
    assert out_say.mode == "say"

    # Plain text after </think> transitions mode from "think" -> "text"
    think_then_plain = (
        [pt.think_start_id]  # type: ignore[list-item]
        + tok.encode("plan", add_special_tokens=False)
        + [pt.think_end_id]  # type: ignore[list-item]
        + tok.encode("hello", add_special_tokens=False)
        + [tok.eos_token_id]
    )
    _prime(runner_note, think_then_plain)
    out_plain = runner_note.decode_micro_turn()
    assert out_plain.stop_reason == "eos"
    assert out_plain.mode == "text"

    # 5. S4 compaction format aligned with training farm/scenarios.py + ActionLedgerEntry.format_line()
    entry = ActionLedgerEntry(1, 1.2, "click(500,300)", AckStatus.DISPATCHED)
    assert entry.format_line() == "[ack #1: dispatched] t=1200ms click(500,300)"

    comp = SyncCompactor(CompactionConfig())
    pref_empty = comp.build_prefix(
        system_prompt="SYS",
        goal_stack=[],
        ledger_entries=[],
        note_text=runner_note.last_note,
        latest_keyframe_embeds=base,
        timestamp_sec=5.0,
        tokenizer=tok,
        protocol_tokens=pt,
    )
    dec_empty = "".join(tok.convert_ids_to_tokens(i) for i in pref_empty.token_ids)
    assert "[GOAL_STACK]\n(none)\n[/GOAL_STACK]\n" in dec_empty
    assert "[ACTION_LEDGER]\n(none)\n[/ACTION_LEDGER]\n" in dec_empty
    assert "<note>Opened settings tab.</note>" in dec_empty

    pref_filled = comp.build_prefix(
        system_prompt="SYS",
        goal_stack=["Ship OSS release"],
        ledger_entries=[entry],
        note_text="Step 1 done.",
        latest_keyframe_embeds=base,
        timestamp_sec=6.0,
        tokenizer=tok,
        protocol_tokens=pt,
    )
    dec_filled = "".join(tok.convert_ids_to_tokens(i) for i in pref_filled.token_ids)
    assert "[GOAL_STACK]\n- Ship OSS release\n[/GOAL_STACK]\n" in dec_filled
    assert "[ACTION_LEDGER]\n[ack #1: dispatched] t=1200ms click(500,300)\n[/ACTION_LEDGER]\n" in dec_filled

    # 6. DualSilenceController.next_wait_delay_sec + start_session() full state reset + compaction_ms telemetry
    sil = DualSilenceController()
    assert sil.next_wait_delay_sec == pytest.approx(0.25)
    sil.on_wait_emitted()
    assert sil.next_wait_delay_sec == pytest.approx(0.5)
    sil.push_goal("G1")
    sil.reset()
    assert sil.goal_stack == [] and sil.next_wait_delay_sec == pytest.approx(0.25) and sil.mode == "active"

    # Trigger C2 soft-watermark compaction inside decode_micro_turn() to verify compaction_ms > 0 while decode_ms excludes compaction
    runner_note.compactor.config.context_window = max(64, int(runner_note.seq_len))
    runner_note.ingest_frame_embeds(-base, timestamp_sec=1.0, force_keyframe=True)
    runner_note.guard.evaluate(
        ActionStep(action_type=ActionType.KEY, params={"key": "Enter"}),
        timestamp_sec=3.1,
        pre_act_embeds=None,
        fresh_embeds=None,
    )
    # Push seq_len over 75% soft watermark so post-turn wait triggers C2 compaction cleanly
    runner_note.seq_len = max(runner_note.seq_len, runner_note.compactor.config.soft_watermark_tokens)
    _prime(runner_note, [pt.wait_id])
    out_comp = runner_note.decode_micro_turn()
    assert out_comp.compacted is True
    assert out_comp.compaction_ms > 0.0
    assert out_comp.decode_ms >= 0.0

    # Re-calling start_session() wipes EVERY stateful subcomponent cleanly
    runner_note.start_session(initial_frame_embeds=base, timestamp_sec=0.0)
    assert runner_note.silence.goal_stack == []
    assert runner_note.silence.next_wait_delay_sec == pytest.approx(0.25)
    assert runner_note.guard.next_ack_id == 1
    assert runner_note.guard.ledger == []
    assert runner_note.compactor.metrics.compaction_count == 0
    assert runner_note.last_note == ""
    assert runner_note.open_block is None
    assert runner_note.stale_keyframes == 0





def test_arbitrary_aspect_ratio_dynamic_canvas_and_image_mrope() -> None:
    """Verify independent `<|image_pad|>` M-RoPE, dynamic native aspect ratio, mid-session monitor switch, and dynamic action width/height."""
    from skydive.perception.resize import smart_resize_128x32
    from skydive.protocol.ticks import build_static_image_tokens
    from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    # 1. `<|image_pad|>` advances by its own max(H_img, W_img) without failing global grid_hw bounds,
    #    while `<|video_pad|>` still strictly enforces session grid_hw bounds.
    img_ids, img_coords = build_static_image_tokens(28, 16)  # portrait 28 > 22
    res_img = compute_sparse_mrope_positions(img_ids, img_coords, grid_hw=(22, 40), mode="full_canvas")
    assert res_img.next_cursor == 30

    wide_ids, wide_coords = build_static_image_tokens(14, 48)  # 3:1 wide 48 > 40
    res_wide = compute_sparse_mrope_positions(wide_ids, wide_coords, grid_hw=(22, 40), mode="full_canvas")
    assert res_wide.next_cursor == 1 + 48 + 1

    with pytest.raises(ValueError, match="non-negative"):
        compute_sparse_mrope_positions([IMAGE_TOKEN_ID], [(-1, 0)], grid_hw=(22, 40))

    with pytest.raises(ValueError, match="out of bounds"):
        compute_sparse_mrope_positions([VIDEO_TOKEN_ID], [(22, 0)], grid_hw=(22, 40))
    with pytest.raises(ValueError, match="out of bounds"):
        compute_sparse_mrope_positions([VIDEO_TOKEN_ID], [(0, 40)], grid_hw=(22, 40))

    # 2. RunnerConfig(grid_hw=None) handles Mac 16:10, 4:3, 21:9, 9:16, monitor switch & non-16:9 zooms.
    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    class _ActEmitterLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 16)
            self._seq: List[int] = []
            self._ptr = 0

        def get_input_embeddings(self):
            return self.embed

        def arm_action(self, text: str) -> None:
            self._seq = tok.encode(text, add_special_tokens=False)
            self._ptr = 0

        def forward(self, inputs_embeds, attention_mask, **kwargs):
            if self._seq:
                if inputs_embeds.shape[1] > 1:
                    nxt = self._seq[0]
                    self._ptr = 1
                else:
                    nxt = self._seq[self._ptr] if self._ptr < len(self._seq) else pt.wait_id
                    self._ptr += 1
            else:
                nxt = pt.wait_id
            logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
            logits[:, -1, nxt] = 10.0

            class _O:
                pass

            o = _O()
            o.logits = logits
            o.past_key_values = ("c",)
            return o

    for raw_w, raw_h in [(1512, 982), (1024, 768), (2560, 1080), (720, 1280)]:
        exp_w, exp_h = smart_resize_128x32(raw_w, raw_h)
        exp_grid = (exp_h // 32, exp_w // 32)
        lm = _ActEmitterLM()
        r = StatefulSessionRunner(lm, tok, pt, vit=vit, config=RunnerConfig())
        assert r.config.grid_hw is None
        img = Image.new("RGB", (raw_w, raw_h), color=(80, 120, 160))
        r.start_session(initial_frame=img, timestamp_sec=0.0, user_goal="Click center")
        assert r.gate.grid_hw == exp_grid
        assert r.cursor.grid_hw == exp_grid

        lm.arm_action("<|act|>click(500,500)<|/act|>")
        r.ingest_wait_heartbeat(0.5)
        out = r.decode_micro_turn()
        assert out.parsed_action is not None
        assert out.parsed_action.width == exp_w
        assert out.parsed_action.height == exp_h

    # 3. Mid-session monitor switch (Mac 16:10 -> 16:9 -> 4:3) + arbitrary non-16:9 zoom crops (4:3, 1:2, 3:1).
    lm_sw = _ActEmitterLM()
    runner = StatefulSessionRunner(lm_sw, tok, pt, vit=vit, config=RunnerConfig())
    for idx, (rw, rh) in enumerate([(1512, 982), (1920, 1080), (1024, 768)]):
        ew, eh = smart_resize_128x32(rw, rh)
        egrid = (eh // 32, ew // 32)
        frame = Image.new("RGB", (rw, rh), color=(30 + idx * 50, 90, 140))
        if idx == 0:
            runner.start_session(initial_frame=frame, timestamp_sec=0.0, user_goal="Switch screens")
        else:
            dec, _, _ = runner.ingest_frame(frame, timestamp_sec=float(idx))
            assert dec.is_keyframe is True
        assert runner.gate.grid_hw == egrid
        assert runner.cursor.grid_hw == egrid

        for hz, wz in [(24, 32), (36, 16), (14, 48)]:
            ztick = runner.ingest_zoom_observation(
                zoom_embeds=torch.zeros((hz, wz, 16)),
                bbox=(0.1, 0.1, 0.5, 0.5),
                timestamp_sec=float(idx) + 0.25,
            )
            assert len(ztick.visual_coords) == hz * wz
            assert runner.cursor.grid_hw == egrid
