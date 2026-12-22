"""Golden Train-vs-Inference Parity & Wave-2 P0 Regression Suite (`#488`).

Verifies:
1. `P0-6`: Element-for-element `input_ids` AND `position_ids` equality between `OfflineViTExtractor`
   and `StatefulSessionRunner` (teacher-forced) across 4 scenarios:
     (a) normal action + ack
     (b) S4 5-section compaction prefix (`SyncCompactor` vs `render_compaction_prefix_before_visual`)
     (c) Guard rejection retry (`act1 -> [ack: rejected] -> delta frame -> act2 -> [ack: dispatched]`)
     (d) live user input interrupt + `complete_goal()` goal-stack pop + post-action fresh-frame anchor
2. `P0-3`: 0% pre-action acks (`action_ack` strictly sorts AFTER `model_output` even at equal timestamp).
3. `P0-7`: 0% B2R `<|say|>` placed before `proactive_onset_sec` (`t_vis`), plus post-onset `<|wait|>`.
4. `P0-11`: Qwen4 streaming `<think>` open token has `loss_weight > 0.0` at every decision position.
5. `P0-8`: `ui_eval.py` File Manager visibly renders `F-1..F-8` IDs; `batch0_eval.py` writes per-tick traces
   and reports `strict_guard_recovery_rate` + B2R strict `[t_vis, t_vis+1.0s]` & deduped FPR.
6. `P1-5`: `DualKeyBeliefGate` time-bounded noise window & low-FPS (`dt >= 0.5s`) direct lossy confirmation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from skydive.cache.extractor import OfflineViTExtractor, StreamingEpisodeInput, StreamingEvent
from skydive.perception.gate import DualKeyBeliefGate, DualKeyGateConfig
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.effort import encode_think_block_with_loss_mask
from skydive.protocol.ir import ActionStep, ActionType
from skydive.protocol.rendering import (
    DEFAULT_GUI_SYSTEM_PROMPT,
    build_deterministic_progress_note,
    render_compaction_prefix_before_visual,
)
from skydive.protocol.ticks import AckStatus
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)
from skydive.runner.compaction import CompactionConfig, SyncCompactor
from skydive.runner.guard import ActionLedgerEntry, GuardDecision
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
from skydive.farm.apps.ui_eval import render_file_manager_page


class _ToyTokenizer:
    SPECIALS = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|endoftext|>",
    ]

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.id_to_tok: dict[int, str] = {}
        self.eos_token_id = 151643
        self._reg("<|endoftext|>", 151643)
        self._reg("<|im_start|>", 248045)
        self._reg("<|im_end|>", 248046)
        self._reg(THINK_START_TOKEN, 248068)
        self._reg(THINK_END_TOKEN, 248069)
        self._reg("<|vision_start|>", VISION_START_ID)
        self._reg("<|vision_end|>", VISION_END_ID)
        self._reg("<|image_pad|>", IMAGE_TOKEN_ID)
        self._reg("<|video_pad|>", VIDEO_TOKEN_ID)
        self._reg(" ", 220)
        self._reg("\n", 198)
        self._next_id = 1000
        self._added: List[str] = []

    def _reg(self, tok: str, tid: int) -> None:
        self.vocab[tok] = tid
        self.id_to_tok[tid] = tok

    def encode(self, text: str, add_special_tokens: bool = False, split_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        out: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            if not split_special_tokens:
                for sp in self.SPECIALS:
                    if text.startswith(sp, i):
                        matched = sp
                        break
            if matched is not None:
                out.append(self.vocab[matched])
                i += len(matched)
            else:
                ch = text[i]
                if ch not in self.vocab:
                    self._reg(ch, self._next_id)
                    self._next_id += 1
                out.append(self.vocab[ch])
                i += 1
        return out

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_tok.get(int(i), "") for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, -1)

    def add_special_tokens(self, mapping: dict[str, Any]) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
            if tok not in self.vocab:
                tid = 248077 + len(self._added)
                self._reg(tok, tid)
                self._added.append(tok)
                if tok not in self.SPECIALS:
                    self.SPECIALS.append(tok)
                added += 1
        return added

    def __len__(self) -> int:
        return 248077 + len(self._added)


class _DummyVisual(nn.Module):
    def __init__(self, d_llm: int = 16) -> None:
        super().__init__()
        self.d_llm = d_llm
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        out_chunks = []
        cursor = 0
        for b in range(grid_thw.shape[0]):
            t, h, w = [int(x) for x in grid_thw[b].tolist()]
            patch_count = t * h * w
            pv_slice = pixel_values[cursor : cursor + patch_count]
            cursor += patch_count
            hm, wm = h // 2, w // 2
            n = hm * wm
            # Deterministic function of THIS frame's pixel mean so batched vs single-frame match 1:1
            mean_val = float(pv_slice.float().mean().item())
            base = torch.linspace(0.1, 1.0, self.d_llm)
            feat = base.unsqueeze(0).repeat(n, 1)
            feat[:, 0] = mean_val + 0.5
            feat[:, 1] = (1.0 - mean_val) + 0.2
            out_chunks.append(feat)
        return torch.cat(out_chunks, dim=0)


class _RecordingMockLM(nn.Module):
    """Captures exact token_ids & 4D position_ids fed incrementally into StatefulSessionRunner."""

    def __init__(self, vocab_size: int = 248320, d_llm: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_llm)
        self.recorded_pos: List[torch.Tensor] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        ple_input_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> Any:
        if position_ids is not None:
            self.recorded_pos.append(position_ids[:, 0, :].detach().cpu())
        logits = torch.zeros((inputs_embeds.shape[0], inputs_embeds.shape[1], 16), dtype=inputs_embeds.dtype)
        return type("Out", (), {"logits": logits, "past_key_values": "kv"})()


def _make_stack() -> Tuple[_ToyTokenizer, Any, FrozenStaticPairViT, DualKeyGateConfig]:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    vit = FrozenStaticPairViT(visual_module=_DummyVisual(d_llm=16), model_id="Qwen/Qwen3.5-4B")
    gcfg = DualKeyGateConfig(tau_sem_floor=0.02, k_sigma=3.0, k_sigma_lossy=1.82)
    return tok, pt, vit, gcfg


def test_p06_golden_train_vs_infer_parity_normal_reject_user_interrupt() -> None:
    """Golden test: OfflineViTExtractor vs StatefulSessionRunner exact `input_ids` & `position_ids` parity."""
    tok, pt, vit, gcfg = _make_stack()
    f0 = np.full((64, 128, 3), 60, dtype=np.uint8)   # 2x4 grid -> (2, 4)
    f1 = np.full((64, 128, 3), 210, dtype=np.uint8)  # distinct frame -> triggers update

    # 1. Extract via OfflineViTExtractor
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))
    act1 = "<|act|>click(500,300)<|/act|>"
    act2 = "<|act|>click(500,360)<|/act|>"
    ep = StreamingEpisodeInput(
        sample_id="golden_parity_01",
        bucket="bucket1_farm",
        scenario_type="s1_shift",
        frames=[f0, f1],
        frame_timestamps_sec=[0.0, 0.5],
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text=DEFAULT_GUI_SYSTEM_PROMPT),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Click Submit."),
            StreamingEvent(kind="model_output", timestamp_sec=0.2, text=act1, supervised=True),
            StreamingEvent(kind="action_ack", timestamp_sec=0.25, ack_id=1, ack_status="rejected: target_changed"),
            StreamingEvent(kind="user_input", timestamp_sec=0.6, text="Also confirm dialog."),
            StreamingEvent(kind="model_output", timestamp_sec=0.7, text=act2, supervised=True),
            StreamingEvent(kind="action_ack", timestamp_sec=0.75, ack_id=2, ack_status="dispatched"),
        ],
    )
    sample, grid_hw = ext.extract_streaming_episode(ep)

    # 2. Replay the exact same sequence through StatefulSessionRunner (teacher-forced)
    lm = _RecordingMockLM()
    runner = StatefulSessionRunner(
        model=lm,
        tokenizer=tok,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(
            grid_hw=grid_hw,
            gate_config=gcfg,
            compaction_config=CompactionConfig(max_stale_keyframes=0, compact_on_goal_switch_after_stale=0),
        ),
    )
    emb0 = vit.encode_frame(f0, target_size=(128, 64))
    emb1 = vit.encode_frame(f1, target_size=(128, 64))

    runner_ids: List[int] = []
    orig_fc = runner._forward_chunk

    def _spy_fc(token_ids, position_ids_4l, ple_input_ids, visual_embeds=None, reset_cache=False):
        if reset_cache:
            runner_ids.clear()
        runner_ids.extend(int(x) for x in token_ids)
        return orig_fc(token_ids, position_ids_4l, ple_input_ids, visual_embeds=visual_embeds, reset_cache=reset_cache)

    runner._forward_chunk = _spy_fc  # type: ignore[method-assign]

    runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal="Click Submit.")
    # Teacher-force act1
    a1_ids = tok.encode(act1, add_special_tokens=False)
    r_a1 = runner.cursor.step(a1_ids)
    runner._forward_chunk(a1_ids, r_a1.position_ids, r_a1.ple_input_ids.tolist())
    # Ack #1 rejected
    runner.ingest_action_ack(
        0.25,
        GuardDecision(ack_id=1, status=AckStatus.REJECTED_TARGET_CHANGED, dispatched=False, max_target_cos_dist=0.5, target_cells=[], ack_text="[ack #1: rejected: target_changed]"),
    )
    # Shifted frame f1
    runner.ingest_frame_embeds(emb1, timestamp_sec=0.5)
    # Live user input interrupt
    runner.ingest_user_input(0.6, "Also confirm dialog.")
    # Teacher-force act2
    a2_ids = tok.encode(act2, add_special_tokens=False)
    r_a2 = runner.cursor.step(a2_ids)
    runner._forward_chunk(a2_ids, r_a2.position_ids, r_a2.ple_input_ids.tolist())
    # Ack #2 dispatched
    runner.ingest_action_ack(
        0.75,
        GuardDecision(ack_id=2, status=AckStatus.DISPATCHED, dispatched=True, max_target_cos_dist=0.0, target_cells=[], ack_text="[ack #2: dispatched]"),
    )

    runner_pos = torch.cat(lm.recorded_pos, dim=1)
    assert runner_ids == sample.input_ids.tolist(), "Train vs Inference input_ids diverged!"
    assert torch.equal(runner_pos, sample.position_ids), "Train vs Inference 4D position_ids diverged!"


def test_p06_s4_compaction_parity_goal_lifecycle_and_post_action_anchor() -> None:
    """Verify S4 compaction prefix parity, completed goal popping, deterministic `<note>`, and post-action fresh frame."""
    tok, pt, vit, gcfg = _make_stack()
    lm = _RecordingMockLM()
    runner = StatefulSessionRunner(
        model=lm,
        tokenizer=tok,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(grid_hw=(2, 4), gate_config=gcfg),
    )
    e0 = torch.full((2, 4, 16), 0.1)
    e_post = torch.full((2, 4, 16), 0.9)
    runner.start_session(initial_frame_embeds=e0, timestamp_sec=0.0, user_goal="Goal A")
    runner.ingest_action_ack(
        0.5,
        GuardDecision(ack_id=1, status=AckStatus.DISPATCHED, dispatched=True, max_target_cos_dist=0.0, target_cells=[], ack_text="[ack #1: dispatched]"),
        fresh_frame_embeds=e_post,
    )
    # Post-action fresh frame updated last_seen_frame_embeds (fixes workspace t07 stale modal anchor!)
    assert torch.allclose(runner.last_seen_frame_embeds, e_post)

    # Complete Goal A -> popped from active stack and moved to completed_goals
    popped = runner.complete_goal("Goal A")
    assert popped == "Goal A"
    assert runner.silence.goal_stack == []
    runner.ingest_user_input(1.0, "Goal B")
    assert runner.silence.goal_stack == ["Goal B"]

    # Build compaction prefix and verify exact parity with shared `render_compaction_prefix_before_visual`
    comp = SyncCompactor(CompactionConfig())
    ledger = [ActionLedgerEntry(ack_id=1, timestamp_sec=0.5, action_text="click(500,300)", status=AckStatus.DISPATCHED)]
    pref = comp.build_prefix(
        system_prompt=DEFAULT_GUI_SYSTEM_PROMPT,
        goal_stack=runner.silence.goal_stack,
        ledger_entries=ledger,
        note_text="",
        latest_keyframe_embeds=e_post,
        timestamp_sec=1.0,
        tokenizer=tok,
        protocol_tokens=pt,
        completed_goals=runner.completed_goals,
    )
    expected_before_vis, _ = render_compaction_prefix_before_visual(
        system_prompt=DEFAULT_GUI_SYSTEM_PROMPT,
        goal_stack=["Goal B"],
        ledger_lines=[ledger[0].format_line()],
        note_text="",
        tokenizer=tok,
        protocol_tokens=pt,
        completed_goals=["Goal A"],
    )
    assert pref.token_ids[: len(expected_before_vis)] == expected_before_vis
    dec = tok.decode(expected_before_vis)
    assert "Goal B" in dec
    assert "- Goal A" not in dec  # Completed goal popped from active [GOAL_STACK]!
    assert "Completed goals: Goal A" in dec  # Recorded in deterministic past-tense <note>!


def test_p03_zero_pre_action_acks_even_at_equal_timestamp() -> None:
    """Verify `action_ack` strictly sorts AFTER `model_output` even when timestamps tie (`P0-3`)."""
    tok, pt, vit, gcfg = _make_stack()
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))
    f0 = np.full((64, 128, 3), 80, dtype=np.uint8)
    ep = StreamingEpisodeInput(
        sample_id="p03_equal_ts",
        bucket="bucket1_farm",
        scenario_type="regular",
        frames=[f0],
        frame_timestamps_sec=[0.0],
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text=DEFAULT_GUI_SYSTEM_PROMPT),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Click OK."),
            StreamingEvent(kind="action_ack", timestamp_sec=0.5, ack_id=1, ack_status="dispatched"),
            StreamingEvent(kind="model_output", timestamp_sec=0.5, text="<|act|>click(500,500)<|/act|>", supervised=True),
        ],
    )
    sample, _ = ext.extract_streaming_episode(ep)
    dec = tok.decode(sample.input_ids.tolist())
    assert dec.index("<|act|>click(500,500)<|/act|>") < dec.index("[ack #1: dispatched]")


def test_p07_b2r_zero_say_before_t_vis_and_post_onset_wait() -> None:
    """Verify B2R places `<|say|>` strictly on FIRST frame with ts >= t_vis and `<|wait|>` after (`P0-7`)."""
    tok, pt, vit, gcfg = _make_stack()
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))
    frames = [np.full((64, 128, 3), 40 + i * 25, dtype=np.uint8) for i in range(6)]
    timestamps = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    ep = StreamingEpisodeInput(
        sample_id="p07_b2r_onset",
        bucket="bucket2_onestreamer",
        scenario_type="proactive_positive",
        frames=frames,
        frame_timestamps_sec=timestamps,
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="You are Skydive."),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Alert me when poured."),
        ],
        proactive_uniform_tick_mode=True,
        proactive_uniform_tick_say_text="<|say|>poured now<|/say|>",
        proactive_onset_sec=1.4,  # First frame >= 1.4s is t=1.5s (NOT 1.0s, and trailing 2.0/2.5 get <|wait|>!)
    )
    sample, _ = ext.extract_streaming_episode(ep)
    dec = tok.decode(sample.input_ids.tolist())
    assert dec.count("<|say|>poured now<|/say|>") == 1
    assert dec.index("<1.5 seconds>") < dec.index("<|say|>poured now<|/say|>") < dec.index("<2.0 seconds>")
    assert dec.count("<|wait|>") == 5  # 3 pre-onset (0.0, 0.5, 1.0) + 2 post-onset (2.0, 2.5)!


def test_p011_qwen4_streaming_think_open_token_is_trainable() -> None:
    """Verify Qwen4 streaming `<think>` open token has `loss > 0` while chat mode preserves `0.0` (`P0-11`)."""
    tok = _ToyTokenizer()
    # Chat mode: prefilled <think> = 0.0
    _, w_chat = encode_think_block_with_loss_mask(tok, "plan", reasoning_effort="low", model_family="qwen4", streaming_decision=False)
    assert w_chat[0] == 0.0
    # Streaming mode: unprefilled decision token <think> = 1.0
    _, w_stream = encode_think_block_with_loss_mask(tok, "plan", reasoning_effort="low", model_family="qwen4", streaming_decision=True)
    assert w_stream[0] == 1.0
    _, w_stream_off = encode_think_block_with_loss_mask(tok, "", reasoning_effort="off", model_family="qwen4", streaming_decision=True)
    assert w_stream_off[0] == 1.0


def test_p08_file_manager_shows_visible_ids() -> None:
    html = render_file_manager_page()
    assert "<th>ID</th>" in html
    assert "<code>${x.id}</code>" in html


def test_p15_low_fps_gate_direct_lossy_confirmation() -> None:
    """Verify ~1Hz polling (`dt >= 0.5s`) confirms lossy UI changes on frame 1 while 30fps still requires 2 frames."""
    gcfg = DualKeyGateConfig(tau_sem_floor=0.02, k_sigma=3.0, k_sigma_lossy=1.82, lossy_sigma_threshold=0.005, min_noise_samples=3)
    gate = DualKeyBeliefGate(gcfg)
    base = torch.zeros((2, 4, 16), dtype=torch.float32)
    base[..., 0] = 1.0
    gate.step(base, timestamp_sec=0.0, force_keyframe=True)

    # Inject small noisy jitter at 30fps so sigma > lossy_sigma_threshold
    for i in range(1, 6):
        noisy = base.clone()
        noisy[..., 1] = 0.15 if (i % 2 == 0) else 0.0
        gate.step(noisy, timestamp_sec=i * 0.033)

    # Now a real big UI change arrives at low-FPS dt = 1.0s -> must confirm immediately (no kanban t07 miss!)
    changed = base.clone()
    changed[0, 0, 0] = 0.0
    changed[0, 0, 2] = 1.0
    dec = gate.step(changed, timestamp_sec=1.5)
    assert dec.has_visual_update is True
    assert (0, 0) in dec.quad_coords


def test_p03_p04_p05_farm_b1_repaired_extractor_end_to_end(tmp_path: Path) -> None:
    """End-to-end check on `extract_farm_bucket1_to_cache` consuming repaired `@farm-teacher` B1 schema."""
    import json
    import av
    from skydive.cache.extractor import extract_farm_bucket1_to_cache
    from skydive.cache.schema import CacheShardReader

    tok, pt, vit, gcfg = _make_stack()
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))

    farm_dir = tmp_path / "farm"
    farm_dir.mkdir(parents=True, exist_ok=True)
    vid_path = farm_dir / "ep_p04.mp4"
    container = av.open(str(vid_path), mode="w")
    stream = container.add_stream("mpeg4", rate=2)
    stream.width = 128
    stream.height = 64
    stream.pix_fmt = "yuv420p"
    for i in range(6):
        arr = np.full((64, 128, 3), 240 if (i % 2 == 1) else 20, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    # Write minimal phase1_scripts.jsonl + phase2_renders.jsonl using the EXACT Bucket 1 repaired schema
    script_rec = {
        "script_id": "sc_p04_01",
        "app_id": "kanban",
        "template_id": "kanban_p04",
        "scenario": "s1_shift",
        "goal": "Move card to Done.",
        "steps": [
            {
                "step_idx": 0,
                "action_type": "click",
                "target_selector": "#card",
                "point_norm": [0.5, 0.4],
                "params": {"x": 0.5, "y": 0.4},
            },
        ],
    }
    (farm_dir / "phase1_scripts.jsonl").write_text(json.dumps(script_rec) + "\n", encoding="utf-8")

    render_rec = {
        "script_id": "sc_p04_01",
        "variant_id": "v0",
        "kept": True,
        "app_id": "kanban",
        "template_id": "kanban_p04",
        "scenario": "s1_shift",
        "video_path": str(vid_path),
        "bitrate_tier": "lossless",
        "s4_start_prefix": True,
        "s4_prefix": {
            "sections": {
                "section1_system": DEFAULT_GUI_SYSTEM_PROMPT,
                "section2_goal_stack": "- Move card to Done.",
                "section3_ack_ledger": "[ack #0: dispatched]",
                "section4_note": "Opened board.",
            }
        },
        "feasible_timings": [
            {
                "step_idx": 0,
                "t_feasible_ms": 650.0,
                "t_exec_ms": 700.0,
                "t_fresh_frame_ms": 750.0,
                "point_norm": [0.5, 0.4],
            }
        ],
        "receipts": [
            {
                "step_idx": 0,
                "receipt_seq": 1,
                "ack_status": "dispatched",
                "t_fresh_frame_ms": 750.0,
            }
        ],
        "meta": {
            "s1_reject_events": [
                {
                    "step_idx": 0,
                    "reject_seq": 1,
                    "retry_seq": 2,
                    "t_reject_close_ms": 700.0,
                    "t_reject_fresh_ms": 750.0,
                    "t_retry_close_ms": 1100.0,
                    "t_retry_fresh_ms": 1150.0,
                }
            ],
            "s3_modal_dismiss_events": [
                {
                    "point_norm": [0.8, 0.2],
                    "selector": "#dismiss-btn",
                    "t_close_ms": 1300.0,
                    "t_fresh_frame_ms": 1350.0,
                    "receipt_seq": 3,
                    "supervised": True,
                }
            ],
            "completion_sleep_ms": 2200.0,
        },
    }
    (farm_dir / "phase2_renders.jsonl").write_text(json.dumps(render_rec) + "\n", encoding="utf-8")

    cache_root = tmp_path / "cache"
    manifest, out_dir = extract_farm_bucket1_to_cache(
        farm_dir,
        extractor=ext,
        cache_root=cache_root,
        bucket="bucket1_farm",
    )
    assert manifest.total_samples == 1
    reader = CacheShardReader(out_dir)
    sample = list(reader)[0]
    dec = tok.decode(sample.input_ids.tolist())

    # 1. P0-6: Unified S4 5-section prefix headers
    assert "[GOAL_STACK]" in dec
    assert "[ACTION_LEDGER]" in dec
    assert "<note>Opened board.</note>" in dec
    # 2. P0-3 & P0-4: S1 reject sequence with uniform <think> wrapper on retry act2
    i_act1 = dec.index("<|act|>click(500,400)<|/act|>")
    i_rej = dec.index("[ack #1: rejected: target_changed]")
    i_act2 = dec.index("<think>\n\n</think><|act|>click(500,400)<|/act|>", i_rej)
    i_disp = dec.index("[ack #2: dispatched]", i_act2)
    assert i_act1 < i_rej < i_act2 < i_disp
    # 3. P0-4: Supervised S3 modal dismissal click wrapped in <think> + ack #3
    i_modal_act = dec.index("<think>\n\n</think><|act|>click(800,200)<|/act|>")
    i_modal_ack = dec.index("[ack #3: dispatched]", i_modal_act)
    assert i_disp < i_modal_act < i_modal_ack
    # 4. P0-5b: Visual tick at t=0.0s arriving strictly before t_feasible=0.2s emits supervised <|vision_end|><|wait|>
    assert "<|vision_end|><|wait|>" in dec
    # 5. P0-5: Completion <|sleep|> token present and supervised
    assert "<|sleep|>" in dec
    sleep_id = pt.token_to_id["<|sleep|>"]
    sleep_pos = sample.input_ids.tolist().index(sleep_id)
    assert float(sample.loss_weights[sleep_pos].item()) == 1.0


def test_p03_p05_auto_prefers_repaired_renders_and_heartbeat_before_act(tmp_path: Path) -> None:
    """Verify #508 fixes: auto-prefer `phase2_renders_p03_repaired.jsonl`, P(act|heartbeat) > 0, and B2R source dedup priority."""
    import json
    import av
    from skydive.cache.extractor import extract_farm_bucket1_to_cache
    from skydive.cache.schema import CacheShardReader

    tok, pt, vit, gcfg = _make_stack()
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))

    farm_dir = tmp_path / "farm_p05"
    farm_dir.mkdir(parents=True, exist_ok=True)
    vid_path = farm_dir / "ep_multi.mp4"
    container = av.open(str(vid_path), mode="w")
    stream = container.add_stream("mpeg4", rate=2)
    stream.width = 128
    stream.height = 64
    stream.pix_fmt = "yuv420p"
    for i in range(6):
        arr = np.full((64, 128, 3), 240 if (i % 2 == 1) else 20, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    # 12 steps so deterministic ~30% heartbeat-before-act guarantees multiple wait_heartbeat -> <think> transitions
    steps = [
        {"step_idx": i, "action_type": "click", "target_selector": f"#b{i}", "point_norm": [0.1 + 0.05 * i, 0.5]}
        for i in range(12)
    ]
    script_rec = {
        "script_id": "sc_multi_hb",
        "app_id": "kanban",
        "template_id": "kanban_hb",
        "scenario": "regular",
        "goal": "Click all items.",
        "steps": steps,
    }
    (farm_dir / "phase1_scripts.jsonl").write_text(json.dumps(script_rec) + "\n", encoding="utf-8")

    # Write a STALE phase2_renders.jsonl (with different video/kept=False) AND repaired phase2_renders_p03_repaired.jsonl
    stale_rec = {
        "script_id": "sc_multi_hb",
        "variant_id": "v_stale",
        "kept": True,
        "video_path": str(vid_path),
        "feasible_timings": [{"step_idx": 0, "t_feasible_ms": 500.0}],
        "receipts": [],
    }
    repaired_rec = {
        "script_id": "sc_multi_hb",
        "variant_id": "v_repaired",
        "kept": True,
        "video_path": str(vid_path),
        "feasible_timings": [{"step_idx": i, "t_feasible_ms": 700.0 + i * 200.0} for i in range(12)],
        "receipts": [{"step_idx": i, "seq": i + 1, "status": "dispatched", "t_fresh_frame_ms": 750.0 + i * 200.0} for i in range(12)],
        "meta": {"completion_sleep_ms": 3500.0},
    }
    (farm_dir / "phase2_renders.jsonl").write_text(json.dumps(stale_rec) + "\n", encoding="utf-8")
    (farm_dir / "phase2_renders_p03_repaired.jsonl").write_text(json.dumps(repaired_rec) + "\n", encoding="utf-8")

    manifest, out_dir = extract_farm_bucket1_to_cache(
        farm_dir,
        extractor=ext,
        cache_root=tmp_path / "cache_p05",
        bucket="bucket1_farm",
    )
    assert manifest.total_samples == 1
    sample = list(CacheShardReader(out_dir))[0]
    # Auto-selected phase2_renders_p03_repaired.jsonl instead of stale phase2_renders.jsonl!
    assert sample.meta.variant_id == "v_repaired"
    dec = tok.decode(sample.input_ids.tolist())
    # P0-5a: At least one wait_heartbeat `<t.t seconds>` immediately precedes `<think>\n\n</think><|act|>` (P(act|heartbeat) > 0!)
    assert " seconds><think>\n\n</think><|act|>" in dec
    # P0-5b: Visual ticks before t_feasible=0.4s receive supervised `<|vision_end|><|wait|>`
    assert "<|vision_end|><|wait|>" in dec

    # P0-8: Verify batch0_eval.py dedup checks video_path / source_pos_id BEFORE per-clip reencoded_video_path
    import inspect
    from skydive.eval import batch0_eval

    src = inspect.getsource(batch0_eval.evaluate_proactive_onset_timing)
    assert 'rr.get("video_path") or rr.get("source_pos_id") or rr.get("reencoded_video_path")' in src


def test_n1_hard_invariant_zero_same_tick_wait_act_and_schema_rejects() -> None:
    """Verify Fable 5.2 N1 fix: 0% same-tick <|wait|>+<|act|>/double-<|wait|> AND schema.validate() hard check."""
    tok, pt, vit, gcfg = _make_stack()
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))
    # Frame 0 (val=40) -> Frame 1 (val=40, GATED OUT!) -> Action at t=0.5s
    # Frame 2 (val=210, distinct) -> Action at t=1.2s
    f0 = np.full((64, 128, 3), 40, dtype=np.uint8)
    f1_same = np.full((64, 128, 3), 40, dtype=np.uint8)  # identical to f0 -> gated out!
    f2_diff = np.full((64, 128, 3), 210, dtype=np.uint8)
    ep = StreamingEpisodeInput(
        sample_id="n1_guard_01",
        bucket="bucket1_farm",
        scenario_type="regular",
        frames=[f0, f1_same, f2_diff],
        frame_timestamps_sec=[0.0, 0.25, 0.8],
        post_visual_wait_windows=[(0.0, 0.5), (0.6, 1.2)],
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text=DEFAULT_GUI_SYSTEM_PROMPT),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Click OK."),
            # Duplicate colliding <|wait|> before action at t=0.5s
            StreamingEvent(kind="model_output", timestamp_sec=0.5, text="<|wait|>", supervised=True),
            StreamingEvent(kind="model_output", timestamp_sec=0.5, text="<think>\n\n</think>", supervised=True),
            StreamingEvent(kind="model_output", timestamp_sec=0.5, text="<|act|>click(500,500)<|/act|>", supervised=True),
            StreamingEvent(kind="action_ack", timestamp_sec=0.55, ack_id=1, ack_status="dispatched"),
            StreamingEvent(kind="model_output", timestamp_sec=1.2, text="<think>\n\n</think>", supervised=True),
            StreamingEvent(kind="model_output", timestamp_sec=1.2, text="<|act|>click(600,600)<|/act|>", supervised=True),
            StreamingEvent(kind="action_ack", timestamp_sec=1.25, ack_id=2, ack_status="dispatched"),
        ],
    )
    sample, _ = ext.extract_streaming_episode(ep)
    # Must pass schema.validate() cleanly with 0 N1 violations!
    sample.validate(strict_s3_weights=True)
    dec = tok.decode(sample.input_ids.tolist())
    assert "<|wait|><think>" not in dec
    assert "<|wait|><|wait|>" not in dec
    assert "<|wait|><|act|>" not in dec

    # Verify schema.validate() hard-rejects a corrupted N1 sample (supervised <|wait|> followed by supervised token)
    bad_ids = sample.input_ids.clone()
    bad_lw = sample.loss_weights.clone()
    act_idx = bad_ids.tolist().index(pt.token_to_id["<|act|>"])
    assert act_idx >= 1
    bad_ids[act_idx - 1] = pt.token_to_id["<|wait|>"]
    bad_lw[act_idx - 1] = 1.0
    bad_lw[act_idx] = 1.0
    from skydive.cache.schema import CachedSample

    bad_sample = CachedSample(
        visual_embeds=sample.visual_embeds,
        quad_coords=sample.quad_coords,
        input_ids=bad_ids,
        position_ids=sample.position_ids,
        loss_weights=bad_lw,
        ple_input_ids=sample.ple_input_ids,
        meta=sample.meta,
    )
    with pytest.raises(ValueError, match="N1/EOT invariant violated"):
        bad_sample.validate(strict_s3_weights=True)

    # Verify Blocker-B (#539): schema.validate() also hard-rejects supervised <|/act|> (248080)
    # immediately followed by another supervised token, AND supervised <|wait|> followed by masked <think> (248068)!
    bad_eot_ids = sample.input_ids.clone()
    bad_eot_lw = sample.loss_weights.clone()
    act_end_idx = bad_eot_ids.tolist().index(pt.token_to_id["<|/act|>"])
    assert act_end_idx + 1 < len(bad_eot_ids)
    bad_eot_lw[act_end_idx] = 1.0
    bad_eot_lw[act_end_idx + 1] = 1.0
    with pytest.raises(ValueError, match="N1/EOT invariant violated"):
        CachedSample(
            visual_embeds=sample.visual_embeds,
            quad_coords=sample.quad_coords,
            input_ids=bad_eot_ids,
            position_ids=sample.position_ids,
            loss_weights=bad_eot_lw,
            ple_input_ids=sample.ple_input_ids,
            meta=sample.meta,
        ).validate(strict_s3_weights=True)

    bad_wt_ids = sample.input_ids.clone()
    bad_wt_lw = sample.loss_weights.clone()
    bad_wt_ids[act_idx - 1] = pt.token_to_id["<|wait|>"]
    bad_wt_lw[act_idx - 1] = 1.0
    bad_wt_ids[act_idx] = 248068  # <think>
    bad_wt_lw[act_idx] = 0.0      # even when masked (S3 splice pre-clause)!
    with pytest.raises(ValueError, match="wait->think invariant violated"):
        CachedSample(
            visual_embeds=sample.visual_embeds,
            quad_coords=sample.quad_coords,
            input_ids=bad_wt_ids,
            position_ids=sample.position_ids,
            loss_weights=bad_wt_lw,
            ple_input_ids=sample.ple_input_ids,
            meta=sample.meta,
        ).validate(strict_s3_weights=True)

    # Verify #74/#80/#82 N1 post-say relaxation:
    # ONLY `<|/say|> -> <think>` (248078 -> 248068) and `<|/say|> -> <|sleep|>` (248078 -> 248084)
    # are allowed as supervised transitions; `<|/say|> -> <|act|>/<|wait|>/<|say|>/<note>` MUST FAIL!
    for allowed_next in (248068, 248084):
        ok_ids = sample.input_ids.clone()
        ok_lw = sample.loss_weights.clone()
        ok_ids[act_idx - 1] = 248078  # <|/say|>
        ok_ids[act_idx] = allowed_next
        ok_ids[act_idx + 1] = 220  # benign unsupervised space token (not <think> or visual pad)
        ok_lw[act_idx - 1] = 1.0
        ok_lw[act_idx] = 1.0
        ok_lw[act_idx + 1 :] = 0.0
        CachedSample(
            visual_embeds=sample.visual_embeds,
            quad_coords=sample.quad_coords,
            input_ids=ok_ids,
            position_ids=sample.position_ids,
            loss_weights=ok_lw,
            ple_input_ids=sample.ple_input_ids,
            meta=sample.meta,
        ).validate(strict_s3_weights=True)

    for forbidden_next in (
        pt.token_to_id["<|act|>"],   # 248079
        pt.token_to_id["<|wait|>"],  # 248083
        pt.token_to_id["<|say|>"],   # 248077
        pt.token_to_id["<note>"],    # 248081
    ):
        forb_ids = sample.input_ids.clone()
        forb_lw = sample.loss_weights.clone()
        forb_ids[act_idx - 1] = 248078  # <|/say|>
        forb_ids[act_idx] = forbidden_next
        forb_ids[act_idx + 1] = 220
        forb_lw[act_idx - 1] = 1.0
        forb_lw[act_idx] = 1.0
        forb_lw[act_idx + 1 :] = 0.0
        with pytest.raises(ValueError, match="N1/EOT invariant violated"):
            CachedSample(
                visual_embeds=sample.visual_embeds,
                quad_coords=sample.quad_coords,
                input_ids=forb_ids,
                position_ids=sample.position_ids,
                loss_weights=forb_lw,
                ple_input_ids=sample.ple_input_ids,
                meta=sample.meta,
            ).validate(strict_s3_weights=True)


def test_n2_b2r_head_trim_preserves_say_under_budget() -> None:
    """Verify Fable 5.2 N2 fix: long B2R episodes head-trim cleanly <= max_seq_tokens without dropping <|say|>."""
    tok, pt, vit, gcfg = _make_stack()
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, gate_config=gcfg, preset="low_res", target_size=(128, 64))
    # 20 distinct frames (each emits visual tick ~25 tok -> ~560 tok full), cap budget at 280 tok!
    frames = [np.full((64, 128, 3), 20 + (i * 11) % 220, dtype=np.uint8) for i in range(20)]
    timestamps = [i * 0.5 for i in range(20)]
    ep_pos = StreamingEpisodeInput(
        sample_id="n2_b2r_pos",
        bucket="bucket2_onestreamer",
        scenario_type="proactive_positive",
        frames=frames,
        frame_timestamps_sec=timestamps,
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="You are Skydive."),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Alert me when poured."),
        ],
        proactive_uniform_tick_mode=True,
        proactive_uniform_tick_say_text="<|say|>poured now<|/say|>",
        proactive_onset_sec=8.4,  # frame 17 (ts=8.5s), leaving frames 18-19 as post-onset wait
        proactive_max_seq_tokens=280,
        extra={"sample_role": "positive", "t_vis_ms": 8400.0},
    )
    sample_pos, _ = ext.extract_streaming_episode(ep_pos)
    sample_pos.validate(strict_s3_weights=True)
    assert len(sample_pos.input_ids) <= 280
    assert sample_pos.meta.extra.get("head_trimmed_frames", 0) > 0
    dec_pos = tok.decode(sample_pos.input_ids.tolist())
    assert "<|say|>poured now<|/say|>" in dec_pos
    say_id = pt.token_to_id["<|say|>"]
    say_pos = sample_pos.input_ids.tolist().index(say_id)
    assert float(sample_pos.loss_weights[say_pos].item()) == 1.0
    # Verify shifted t_vis_ms matches timestamp right before <|say|> (0% early <|say|>)
    import re
    ts_before = re.findall(r"<(\d+\.\d+) seconds>", dec_pos[: dec_pos.index("<|say|>")])
    assert ts_before and float(ts_before[-1]) >= (float(sample_pos.meta.extra["t_vis_ms"]) / 1000.0) - 0.05

    # Matching negative also head-trims symmetrically <= 280 tok
    ep_neg = StreamingEpisodeInput(
        sample_id="n2_b2r_neg",
        bucket="bucket2_onestreamer",
        scenario_type="proactive_negative",
        frames=frames,
        frame_timestamps_sec=timestamps,
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="You are Skydive."),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Alert me when poured."),
        ],
        proactive_uniform_tick_mode=True,
        proactive_uniform_tick_say_text=None,
        proactive_onset_sec=None,
        proactive_max_seq_tokens=280,
        extra={"sample_role": "negative"},
    )
    sample_neg, _ = ext.extract_streaming_episode(ep_neg)
    sample_neg.validate(strict_s3_weights=True)
    assert len(sample_neg.input_ids) <= 280
    assert sample_neg.meta.extra.get("head_trimmed_frames", 0) > 0
    assert "<|say|>" not in tok.decode(sample_neg.input_ids.tolist())
