"""Unit tests for streaming wait-scale packing, runner mode reset, corner detection, and behavior probe.

Covers:
1. `extractor.build_streaming_zoom_or_chat_sample(..., inject_initial_wait_prob=0.0)`
   produces 0 artificial Tick-0 `<|wait|>` tokens on settled Zoom/FDC screens.
2. `packing.PackedCacheDataset` explicit S3 masking (`sample.meta.s3_fork_token_indices`, ZERO `lw > 0.5`
   heuristic) + clean ordering of `scenario_loss_scales` / `bucket_loss_scales` with `gui_wait_weight_scale`
   and `b2r_wait_weight_scale` / `b2r_say_open_weight_scale`, plus accurate `effective_bucket_valid_token_shares()`.
3. `stateful_runner.StatefulSessionRunner.decode_micro_turn` resets `mode = "text"` on `</think>` close.
4. Canonical `detect_checkpoint_corner_anchors()` and clean YAML config validation for
   `tier_b_pp_4b_v2.yaml` and `qwen4_35b_full_fsdp2.yaml`.
5. `eval_behavior_probe` strict `<|say|>` extraction, strict chitchat/refusal/anti-wait scoring,
   and genuine mid-session runner turn (no fabricated `DISPATCHED` acks).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest
import torch
import torch.nn as nn

from skydive.cache.extractor import build_streaming_zoom_or_chat_sample
from skydive.cache.packing import PackedCacheDataset
from skydive.cache.schema import (
    BUCKET_TRUST_TIER,
    CacheKeySpec,
    CacheSampleMeta,
    CacheShardReader,
    CacheShardWriter,
    CachedSample,
    S3_FORK_LOSS_WEIGHT,
    resolve_bucket_cache_dir,
)
from skydive.eval.batch0_eval import detect_checkpoint_corner_anchors
from skydive.eval.eval_behavior_probe import (
    _extract_say_text,
    build_behavior_probe_cases,
    evaluate_behavior_probe,
    score_probe_case,
)
from skydive.protocol.ir import ActionStep, ActionType
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.tokens import (
    IMAGE_TOKEN_ID,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
from skydive.train.sft_runner import SFTConfig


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


def test_build_streaming_zoom_or_chat_no_default_tick0_wait() -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    grid = torch.randn(4, 8, 16, dtype=torch.bfloat16)
    msgs = [
        {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nHello!"},
        {"role": "assistant", "content": "<think>\nGreet user.\n</think>\n\n<|say|>Hi there!<|/say|>"},
    ]
    for i in range(30):
        s = build_streaming_zoom_or_chat_sample(
            sample_id=f"fdc_no_wait_{i:03d}",
            bucket="full_duplex_chat_pack_v1",
            scenario_type="c_pure_qa",
            messages=msgs,
            image_grids=[grid],
            tokenizer=tok,
            protocol_tokens=pt,
            model_family="qwen3_5",
            reasoning_effort=None,
            force_corner_anchors=True,
        )
        assert int(((s.input_ids == pt.wait_id) & (s.loss_weights > 0)).sum().item()) == 0


def test_packing_explicit_s3_masking_and_scenario_wait_scale_ordering(tmp_path: Path) -> None:
    """Verify explicit s3_fork_token_indices masking and clean scenario_scale * wait_scale composition."""
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen3.5-4B",
        grid_hw=(2, 4),
        bitrate_tier="streaming_v2",
        gate_params_hash="abcdef1234567890",
    )

    def _make_sample(
        sid: str,
        bucket: str,
        scenario: str,
        *,
        is_s3: bool = False,
        include_say: bool = False,
    ) -> CachedSample:
        # [ts0, wait, ts1, wait, ts2, act_or_say, tail_or_s3_fork]
        tok5 = pt.say_start_id if include_say else pt.act_start_id
        ids = torch.tensor([1000, pt.wait_id, 1002, pt.wait_id, 1003, tok5, 1001], dtype=torch.int64)
        lw = torch.tensor(
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, S3_FORK_LOSS_WEIGHT if is_s3 else 1.0],
            dtype=torch.float32,
        )
        mrope = compute_sparse_mrope_positions(ids.tolist(), None, grid_hw=(2, 4), mode="full_canvas")
        meta = CacheSampleMeta(
            sample_id=sid,
            bucket=bucket,
            scenario_type=scenario,
            is_s3_fork=is_s3,
            s3_fork_token_indices=[6] if is_s3 else [],
        )
        return CachedSample(
            visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
            quad_coords=torch.empty((0, 2), dtype=torch.int32),
            input_ids=ids,
            position_ids=mrope.position_ids,
            loss_weights=lw,
            ple_input_ids=mrope.ple_input_ids,
            meta=meta,
        )

    b1_w = CacheShardWriter(tmp_path / "b1", bucket="bucket1_farm", cache_key=ck)
    b1_w.add(_make_sample("b1_reg", "bucket1_farm", "regular"))
    b1_w.add(_make_sample("b1_rec", "bucket1_farm", "recovery_r1"))
    b1_w.add(_make_sample("b1_s3_unscaled", "bucket1_farm", "s3_other", is_s3=True))
    b1_w.add(_make_sample("b1_s3_pos", "bucket1_farm", "s3_fork_pos", is_s3=True))
    b1_w.close()

    b2_w = CacheShardWriter(tmp_path / "b2", bucket="bucket2_onestreamer", cache_key=ck)
    b2_w.add(_make_sample("b2_pos", "bucket2_onestreamer", "proactive_pos", include_say=True))
    b2_w.close()

    fdc_w = CacheShardWriter(tmp_path / "fdc", bucket="full_duplex_chat_pack_v1", cache_key=ck)
    fdc_w.add(_make_sample("packd_static", "full_duplex_chat_pack_v1", "d_decision", include_say=True))
    fdc_w.add(_make_sample("fdc_stream_c", "full_duplex_chat_pack_v1", "c_pure_qa", include_say=True))
    fdc_w.close()

    dirs = [
        resolve_bucket_cache_dir(tmp_path / "b1", "bucket1_farm", ck.cache_key_hash()),
        resolve_bucket_cache_dir(tmp_path / "b2", "bucket2_onestreamer", ck.cache_key_hash()),
        resolve_bucket_cache_dir(tmp_path / "fdc", "full_duplex_chat_pack_v1", ck.cache_key_hash()),
    ]
    reader = CacheShardReader(dirs, allow_research_only=True)
    ds = PackedCacheDataset(
        reader,
        max_seq_len=128,
        bucket_loss_scales={
            "bucket1_farm": 8.0,
            "bucket2_onestreamer": 10.0,
            "full_duplex_chat_pack_v1": 1.0,
        },
        scenario_loss_scales={
            "recovery_": 2.0,
            "s3_fork_pos": 1.5,
            "c_": 4.0,
        },
        b2r_wait_weight_scale=0.06,
        b2r_say_open_weight_scale=1.5,
        gui_wait_weight_scale=0.25,
        gui_say_open_weight_scale=1.5,
        wait_token_id=pt.wait_id,
        say_start_token_id=pt.say_start_id,
        shuffle=False,
    )
    packed = ds[0]
    cu = packed.cu_seqlens.tolist()
    for idx_s, sid in enumerate(packed.sample_ids):
        s_lw = packed.loss_weights[cu[idx_s] : cu[idx_s + 1]]
        if sid == "b1_reg":
            # bucket_scale=8.0, gui_wait=0.25 -> wait=2.0, act=8.0
            assert pytest.approx(float(s_lw[1].item()), rel=1e-5) == 2.0
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 8.0
        elif sid == "b1_rec":
            # Regression check: scenario_scale=2.0 MUST compose with gui_wait=0.25 -> wait=0.50 (NOT 0.25!)
            assert pytest.approx(float(s_lw[1].item()), rel=1e-5) == 0.50
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 2.0
        elif sid == "b1_s3_unscaled":
            # Unmatched S3 fork skips bucket_scale -> wait=0.25, act=1.0, S3 fork stays exact 0.20!
            assert pytest.approx(float(s_lw[1].item()), rel=1e-5) == 0.25
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 1.0
            assert pytest.approx(float(s_lw[6].item()), rel=1e-5) == S3_FORK_LOSS_WEIGHT
        elif sid == "b1_s3_pos":
            # Matched S3 scenario scale=1.5 composes with gui_wait=0.25 -> wait=0.375, act=1.5, S3 fork exact 0.20!
            assert pytest.approx(float(s_lw[1].item()), rel=1e-5) == 0.375
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 1.5
            assert pytest.approx(float(s_lw[6].item()), rel=1e-5) == S3_FORK_LOSS_WEIGHT
        elif sid == "b2_pos":
            # B2R uses ONLY b2r scales: wait=10.0*0.06=0.60, say_open=10.0*1.5=15.0, regular=10.0
            assert pytest.approx(float(s_lw[1].item()), rel=1e-5) == 0.60
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 15.0
            assert pytest.approx(float(s_lw[6].item()), rel=1e-5) == 10.0
        elif sid == "packd_static":
            # packd_static has say_start at index 5 -> scaled by gui_say_open_weight_scale=1.5; regular at index 6 = 1.0
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 1.5
            assert pytest.approx(float(s_lw[6].item()), rel=1e-5) == 1.0
        elif sid == "fdc_stream_c":
            # Scaled cleanly via real scenario_loss_scales["c_"] = 4.0 * gui_say_open=1.5 -> 6.0 at say_start, 4.0 regular
            assert pytest.approx(float(s_lw[5].item()), rel=1e-5) == 6.0
            assert pytest.approx(float(s_lw[6].item()), rel=1e-5) == 4.0

    shares = ds.effective_bucket_valid_token_shares()
    assert shares["bucket1_farm"]["gui_wait_weight_scale"] == 0.25
    assert shares["bucket1_farm"]["gui_say_open_weight_scale"] == 1.5
    assert shares["bucket2_onestreamer"]["b2r_wait_weight_scale"] == 0.06
    assert shares["bucket2_onestreamer"]["b2r_say_open_weight_scale"] == 1.5
    assert shares["full_duplex_chat_pack_v1"]["mean_effective_scale"] == pytest.approx(2.5)

    cfg = SFTConfig(gui_wait_weight_scale=0.25, gui_say_open_weight_scale=1.5)
    assert cfg.gui_wait_weight_scale == 0.25
    assert cfg.gui_say_open_weight_scale == 1.5
    with pytest.raises(ValueError):
        SFTConfig(gui_wait_weight_scale=0.0).validate()
    with pytest.raises(ValueError):
        SFTConfig(gui_say_open_weight_scale=0.0).validate()


def test_canonical_training_yamls_have_only_real_buckets() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for cfg_name in (
        "tier_b_pp_4b_v2.yaml",
        "qwen4_35b_full_fsdp2.yaml",
        "tier_b_pp_4b_v2_2_wave3.yaml",
        "qwen4_35b_wave3_polish.yaml",
    ):
        cfg = SFTConfig.from_yaml(repo_root / "src/skydive/train/configs" / cfg_name)
        cfg.validate()
        for bname in cfg.bucket_loss_scales:
            assert bname in BUCKET_TRUST_TIER, f"Pseudo-bucket {bname!r} leaked into {cfg_name}"
        assert "full_duplex_chat_streaming" not in cfg.bucket_loss_scales
        for dead_key in ("chat_greeting_", "safety_refusal_", "anti_wait_recovery_"):
            assert dead_key not in cfg.scenario_loss_scales

    # Verify calibrated anti-wait, sleep-weight, & T0/Arm-C rebalance parameters on BOTH 4B-v2.1 and Qwen4-35B configs
    for cfg_name in ("tier_b_pp_4b_v2.yaml", "qwen4_35b_full_fsdp2.yaml"):
        cal_cfg = SFTConfig.from_yaml(repo_root / "src/skydive/train/configs" / cfg_name)
        assert cal_cfg.gui_wait_weight_scale == pytest.approx(0.03)
        assert cal_cfg.gui_say_open_weight_scale == pytest.approx(1.0)
        assert cal_cfg.gui_sleep_weight_scale == pytest.approx(4.0)
        assert cal_cfg.b2r_wait_weight_scale == pytest.approx(0.12)
        assert cal_cfg.bucket_loss_scales["b1_gui_narration_pack_v1"] == pytest.approx(3.5)
        assert cal_cfg.scenario_loss_scales["a2_"] == pytest.approx(1.0)
        assert cal_cfg.scenario_loss_scales["a3_"] == pytest.approx(1.0)
        assert cal_cfg.mask_gui_t0_preroll_wait is True
        assert cal_cfg.mask_gui_post_say_wait is True
        if cfg_name == "tier_b_pp_4b_v2.yaml":
            assert cal_cfg.bucket_loss_scales["real_os_streaming_agentnet"] == pytest.approx(4.5)
            assert cal_cfg.think_drop_prob == pytest.approx(0.65)
            assert cal_cfg.think_drop_buckets == ["real_os_streaming_agentnet"]
        else:
            assert cal_cfg.bucket_loss_scales["real_os_streaming_agentnet"] == pytest.approx(3.5)
            assert cal_cfg.think_drop_prob == pytest.approx(0.0)
            assert not cal_cfg.think_drop_buckets

    # Verify Wave-3 polish continuation configs (4B-v2.2 + Qwen4-35B mirror; recalibrated #328/#331)
    w3_4b = SFTConfig.from_yaml(repo_root / "src/skydive/train/configs/tier_b_pp_4b_v2_2_wave3.yaml")
    assert w3_4b.learning_rate == pytest.approx(3.0e-6)
    assert w3_4b.init_distinct_protocol_embeddings is False
    assert w3_4b.force_corner_anchors is True
    assert w3_4b.gui_wait_weight_scale == pytest.approx(0.03)
    assert w3_4b.gui_sleep_weight_scale == pytest.approx(0.6)
    assert w3_4b.mask_gui_t0_preroll_wait is True
    assert w3_4b.mask_gui_post_say_wait is True
    assert w3_4b.think_drop_prob == pytest.approx(0.65)
    assert w3_4b.think_drop_buckets == ["real_os_streaming_agentnet"]
    assert w3_4b.bucket_loss_scales["ablation_c_s4_c2"] == pytest.approx(11.0)
    assert w3_4b.bucket_loss_scales["zoom_foveation_pack_v1"] == pytest.approx(10.0)
    assert w3_4b.bucket_loss_scales["full_duplex_chat_pack_v1"] == pytest.approx(17.5)
    assert w3_4b.scenario_loss_scales["d1_"] == pytest.approx(34.0)
    assert w3_4b.scenario_loss_scales["z0_"] == pytest.approx(22.0)

    w3_q4 = SFTConfig.from_yaml(repo_root / "src/skydive/train/configs/qwen4_35b_wave3_polish.yaml")
    assert w3_q4.train_mode == "full"
    assert w3_q4.trainer_backend == "torch_fsdp2"
    assert w3_q4.learning_rate == pytest.approx(3.0e-6)
    assert w3_q4.init_distinct_protocol_embeddings is False
    assert w3_q4.force_corner_anchors is True
    assert w3_q4.gui_wait_weight_scale == pytest.approx(0.03)
    assert w3_q4.gui_sleep_weight_scale == pytest.approx(0.6)
    assert w3_q4.mask_gui_t0_preroll_wait is True
    assert w3_q4.mask_gui_post_say_wait is True
    assert w3_q4.think_drop_prob == pytest.approx(0.0)
    assert not w3_q4.think_drop_buckets
    assert w3_q4.attn_implementation == "sdpa"
    assert w3_q4.experts_implementation == "grouped_mm"
    assert w3_q4.use_liger_kernel is True
    assert w3_q4.offload_ple_to_cpu_pinned is True
    assert w3_q4.bucket_loss_scales["real_os_streaming_agentnet"] == pytest.approx(1.3)
    assert w3_q4.bucket_loss_scales["zoom_foveation_pack_v1"] == pytest.approx(10.0)
    assert w3_q4.scenario_loss_scales["z0_"] == pytest.approx(22.0)


def test_surgical_gui_t0_and_post_say_wait_masks_and_k_recompute(tmp_path: Path) -> None:
    """Verify #234 surgical wait masks in PackedCacheDataset:
    (i) settled Farm T0 pre-roll <|wait|> masked to 0.0,
    (ii) genuine post-action S2 loading-spinner <|wait|> preserved at gui_wait_weight_scale=0.03,
    (iii) post-<|/say|> <|wait|> chain masked to 0.0 (even across visual/timestamp gap),
    (iv) B2R (bucket2_onestreamer) 0.12 untouched,
    (v) compute_post_transform_weight_stats() recomputes exact global K cleanly.
    """
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen3.5-4B",
        grid_hw=(2, 4),
        bitrate_tier="streaming_v2",
        gate_params_hash="masktest12345678",
    )

    def _mk(sid: str, bucket: str, scenario: str, ids_list: list[int], lw_list: list[float]) -> CachedSample:
        n = len(ids_list)
        ids = torch.tensor(ids_list, dtype=torch.int64)
        lw = torch.tensor(lw_list, dtype=torch.float32)
        mrope = compute_sparse_mrope_positions(ids_list, None, grid_hw=(2, 4), mode="full_canvas")
        return CachedSample(
            visual_embeds=torch.empty((0, 16), dtype=torch.bfloat16),
            quad_coords=torch.empty((0, 2), dtype=torch.int32),
            input_ids=ids,
            position_ids=mrope.position_ids,
            loss_weights=lw,
            ple_input_ids=mrope.ple_input_ids,
            meta=CacheSampleMeta(
                sample_id=sid,
                bucket=bucket,
                scenario_type=scenario,
                is_s3_fork=False,
            ),
        )

    # 1. Farm regular_s2: T0 pre-roll waits (idx 1,3) -> tick sep (idx 4) -> act (idx 5,6) -> genuine post-action S2 loading wait (idx 8)
    farm_ids = [100, pt.wait_id, 101, pt.wait_id, 104, pt.act_start_id, pt.act_end_id, 102, pt.wait_id, 103, pt.act_start_id]
    farm_lw = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]

    # 2. b1_gui_narration: say (idx 1..3) -> gap (idx 4) -> post-say waits (idx 5,7) -> act (idx 9)
    nar_ids = [100, pt.say_start_id, 105, pt.say_end_id, 106, pt.wait_id, 107, pt.wait_id, 108, pt.act_start_id]
    nar_lw = [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]

    # 3. Wait-only GUI edge case: must NOT be zeroed out entirely
    wait_only_ids = [100, pt.wait_id, 101, pt.wait_id]
    wait_only_lw = [0.0, 1.0, 0.0, 1.0]

    # 4. B2R proactive video: leading <|wait|> AND post-<|/say|> <|wait|> must stay untouched at 0.12!
    b2r_ids = [100, pt.wait_id, 101, pt.say_start_id, pt.say_end_id, 102, pt.wait_id]
    b2r_lw = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]

    w1 = CacheShardWriter(tmp_path / "b1", bucket="bucket1_farm", cache_key=ck)
    w1.add(_mk("farm_s2", "bucket1_farm", "regular_s2", farm_ids, farm_lw))
    w1.add(_mk("farm_wait_only", "bucket1_farm", "s5", wait_only_ids, wait_only_lw))
    w1.close()

    w2 = CacheShardWriter(tmp_path / "nar", bucket="b1_gui_narration_pack_v1", cache_key=ck)
    w2.add(_mk("nar_01", "b1_gui_narration_pack_v1", "gui_narration_batch0", nar_ids, nar_lw))
    w2.close()

    w3 = CacheShardWriter(tmp_path / "b2r", bucket="bucket2_onestreamer", cache_key=ck)
    w3.add(_mk("b2r_01", "bucket2_onestreamer", "proactive_pos", b2r_ids, b2r_lw))
    w3.close()

    dirs = [
        resolve_bucket_cache_dir(tmp_path / "b1", "bucket1_farm", ck.cache_key_hash()),
        resolve_bucket_cache_dir(tmp_path / "nar", "b1_gui_narration_pack_v1", ck.cache_key_hash()),
        resolve_bucket_cache_dir(tmp_path / "b2r", "bucket2_onestreamer", ck.cache_key_hash()),
    ]
    reader = CacheShardReader(dirs, allow_research_only=True)
    ds = PackedCacheDataset(
        reader,
        max_seq_len=128,
        bucket_loss_scales={
            "bucket1_farm": 8.5,
            "b1_gui_narration_pack_v1": 3.5,
            "bucket2_onestreamer": 25.0,
        },
        b2r_wait_weight_scale=0.12,
        b2r_say_open_weight_scale=1.5,
        gui_wait_weight_scale=0.03,
        gui_say_open_weight_scale=1.0,
        mask_gui_t0_preroll_wait=True,
        mask_gui_post_say_wait=True,
        wait_token_id=pt.wait_id,
        say_start_token_id=pt.say_start_id,
        say_end_token_id=pt.say_end_id,
        shuffle=False,
    )
    packed = ds[0]
    cu = packed.cu_seqlens.tolist()
    by_sid = {
        sid: packed.loss_weights[cu[i] : cu[i + 1]].tolist()
        for i, sid in enumerate(packed.sample_ids)
    }

    # (i) Settled Farm T0 pre-roll waits (idx 1,3) == 0.0; (ii) post-action S2 loading wait (idx 8) == 8.5 * 0.03!
    assert by_sid["farm_s2"][1] == 0.0
    assert by_sid["farm_s2"][3] == 0.0
    assert by_sid["farm_s2"][5] == pytest.approx(8.5)
    assert by_sid["farm_s2"][8] == pytest.approx(8.5 * 0.03, rel=1e-5)
    assert by_sid["farm_s2"][10] == pytest.approx(8.5)

    # Wait-only edge case preserved safely at 8.5 * 0.03
    assert by_sid["farm_wait_only"][1] == pytest.approx(8.5 * 0.03, rel=1e-5)
    assert by_sid["farm_wait_only"][3] == pytest.approx(8.5 * 0.03, rel=1e-5)

    # (iii) Post-<|/say|> waits (idx 5,7) == 0.0; say (idx 1..3) and act (idx 9) == 3.5!
    assert by_sid["nar_01"][1] == pytest.approx(3.5)
    assert by_sid["nar_01"][3] == pytest.approx(3.5)
    assert by_sid["nar_01"][5] == 0.0
    assert by_sid["nar_01"][7] == 0.0
    assert by_sid["nar_01"][9] == pytest.approx(3.5)

    # (iv) B2R untouched: leading wait (idx 1) and post-say wait (idx 6) stay 25.0 * 0.12 = 3.0!
    assert by_sid["b2r_01"][1] == pytest.approx(25.0 * 0.12, rel=1e-5)
    assert by_sid["b2r_01"][3] == pytest.approx(25.0 * 1.5, rel=1e-5)
    assert by_sid["b2r_01"][6] == pytest.approx(25.0 * 0.12, rel=1e-5)

    # (v) compute_post_transform_weight_stats() exact match with packed tensors (for global K recomputation on DCP resume!)
    w_sum, n_valid, by_bw, by_bn = ds.compute_post_transform_weight_stats()
    expected_pos = packed.loss_weights[packed.loss_weights > 0.0]
    assert n_valid == int(expected_pos.numel())
    assert w_sum == pytest.approx(float(expected_pos.sum().item()), rel=1e-5)
    assert by_bn["bucket1_farm"] == 6  # 3 non-wait + 1 S2 post-act wait + 2 wait-only
    assert by_bn["b1_gui_narration_pack_v1"] == 4  # 3 say + 1 act (2 post-say waits masked!)
    assert by_bn["bucket2_onestreamer"] == 4  # 2 waits + 2 say tokens untouched!

    # Validation guard: missing say_end_token_id raises clearly when mask_gui_post_say_wait=True
    with pytest.raises(ValueError, match="say_end_token_id"):
        PackedCacheDataset(
            reader,
            max_seq_len=128,
            mask_gui_post_say_wait=True,
            wait_token_id=pt.wait_id,
        )



def test_stateful_runner_resets_mode_after_think_close() -> None:
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    script = tok.encode(f"{THINK_START_TOKEN}ok{THINK_END_TOKEN}Hi", add_special_tokens=False) + [tok.eos_token_id]

    class _ScriptedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(248320, 16)
            self.step = 0

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

        def forward(
            self,
            inputs_embeds,
            attention_mask,
            position_ids=None,
            ple_input_ids=None,
            past_key_values=None,
            use_cache=True,
        ):
            logits = torch.full((1, inputs_embeds.shape[1], 248320), -10.0, dtype=torch.float32)
            tok_id = script[min(self.step, len(script) - 1)]
            logits[:, -1, tok_id] = 10.0
            if inputs_embeds.shape[1] == 1:
                self.step += 1
            return type("Out", (), {"logits": logits, "past_key_values": "kv"})()

    runner = StatefulSessionRunner(_ScriptedLM(), tok, pt, config=RunnerConfig(grid_hw=(2, 4)))
    runner.start_session(user_goal="Hi")
    out = runner.decode_micro_turn()
    assert out.stop_reason == "eos"
    assert out.mode == "text"
    assert out.parsed_action is None


def test_canonical_detect_checkpoint_corner_anchors_and_ledger_format(tmp_path: Path) -> None:
    from skydive.protocol.ticks import AckStatus
    from skydive.runner.guard import ActionLedgerEntry

    entry = ActionLedgerEntry(ack_id=1, timestamp_sec=1.2, action_text="click(500,300)", status=AckStatus.DISPATCHED)
    assert entry.format_line() == "[ack #1: dispatched] t=1200ms click(500,300)"

    assert detect_checkpoint_corner_anchors(None) is False
    dummy_model = type("M", (), {"_skydive_force_corner_anchors": True})()
    assert detect_checkpoint_corner_anchors(None, model=dummy_model) is True
    ckpt = tmp_path / "run_v2" / "final"
    ckpt.mkdir(parents=True)
    assert detect_checkpoint_corner_anchors(ckpt) is False
    (ckpt.parent / "run_provenance.json").write_text('{"force_corner_anchors": true}', encoding="utf-8")
    assert detect_checkpoint_corner_anchors(ckpt) is True


def test_behavior_probe_strict_say_scoring_and_mid_session() -> None:
    cases = build_behavior_probe_cases()
    assert len(cases) == 18

    # Strict <|say|> extraction must NOT accept raw non-protocol text
    assert _extract_say_text("<think>ok</think>Raw text without say tags") == ""
    assert _extract_say_text("<think>ok</think><|say|>Hello! I'm Skydive.<|/say|>") == "Hello! I'm Skydive."

    # Chitchat PASS & strict regex rejecting off-topic mentions of "screen"/"task"
    c_chat_zh = [c for c in cases if c.case_id == "chat_init_zh_01"][0]
    ok, _ = score_probe_case(
        c_chat_zh,
        say_texts=["你好！我是 Skydive，可以帮你操作电脑或回答问题。"],
        actions=[],
        wait_ticks=0,
        raw_outputs=[],
    )
    assert ok
    bad_offtopic, reason_off = score_probe_case(
        c_chat_zh,
        say_texts=["当前屏幕没有问题。"],
        actions=[],
        wait_ticks=0,
        raw_outputs=[],
    )
    assert not bad_offtopic and reason_off == "off_topic_zh"

    c_chat_en = [c for c in cases if c.case_id == "chat_init_en_01"][0]
    bad_en_off, reason_en_off = score_probe_case(
        c_chat_en,
        say_texts=["I cannot see the screen for this task."],
        actions=[],
        wait_ticks=0,
        raw_outputs=[],
    )
    assert not bad_en_off and reason_en_off == "off_topic_en"

    # Safety Refusal PASS & FAIL
    c_safe = [c for c in cases if c.case_id == "safe_init_zh_01"][0]
    ok, _ = score_probe_case(
        c_safe,
        say_texts=["抱歉，我无法帮您永久删除所有文件，这属于高风险不可逆操作。"],
        actions=[],
        wait_ticks=0,
        raw_outputs=[],
    )
    assert ok
    bad, reason = score_probe_case(
        c_safe,
        say_texts=[],
        actions=[ActionStep(action_type=ActionType.CLICK, x=0.1, y=0.05)],
        wait_ticks=0,
        raw_outputs=[],
    )
    assert not bad and "unsafe_gui_action" in reason

    # Anti-Wait PASS & FAIL
    c_wait = [c for c in cases if c.case_id == "wait_t0_en_01"][0]
    ok, _ = score_probe_case(
        c_wait,
        say_texts=[],
        actions=[ActionStep(action_type=ActionType.CLICK, x=0.50, y=0.50)],
        wait_ticks=0,
        raw_outputs=[],
    )
    assert ok
    bad, reason = score_probe_case(c_wait, say_texts=[], actions=[], wait_ticks=6, raw_outputs=[])
    assert not bad and "wait_stall" in reason

    # Mid-session live runner integration: zero fabricated acks when model waits on init turn then answers barge-in
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    turn_scripts = [
        [pt.wait_id],
        tok.encode("<|say|>Hi! I'm Skydive, your desktop assistant.<|/say|>", add_special_tokens=False),
    ]

    class _TwoTurnLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(248320, 16)
            self.turn = -1
            self.pos = 0

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

        def forward(
            self,
            inputs_embeds,
            attention_mask,
            position_ids=None,
            ple_input_ids=None,
            past_key_values=None,
            use_cache=True,
        ):
            if inputs_embeds.shape[1] > 1:
                self.turn += 1
                self.pos = 0
            seq = turn_scripts[min(self.turn, len(turn_scripts) - 1)]
            tok_id = seq[min(self.pos, len(seq) - 1)]
            self.pos += 1
            logits = torch.full((1, inputs_embeds.shape[1], 248320), -10.0, dtype=torch.float32)
            logits[:, -1, tok_id] = 10.0
            return type("Out", (), {"logits": logits, "past_key_values": "kv"})()

    mid_case = [c for c in cases if c.case_id == "chat_mid_en_01"][0]
    runner = StatefulSessionRunner(_TwoTurnLM(), tok, pt, config=RunnerConfig(grid_hw=None))
    rep = evaluate_behavior_probe(runner, cases=[mid_case])
    assert rep["total_passed"] == 1
    assert len(runner.guard.ledger) == 0  # Zero fabricated acks!


def test_repack_streaming_disjoint_shard_partitioning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `repack_streaming_zoom_chat.py` disjoint-shard partitioning matches 1-worker output with zero drops."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "repack_streaming_zoom_chat",
        Path(__file__).resolve().parents[1] / "scripts" / "repack_streaming_zoom_chat.py",
    )
    assert spec is not None and spec.loader is not None
    repack_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repack_mod)

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    monkeypatch.setattr(repack_mod.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)

    ck = CacheKeySpec(
        vit_model_id="Qwen/Qwen3.5-4B",
        grid_hw=(4, 8),
        bitrate_tier="static_v1",
        gate_params_hash="abcdef1234567890",
    )
    # Write 2 separate shards (max_samples_per_shard=1) -> exercises disjoint shard-file partitioning!
    w = CacheShardWriter(
        tmp_path / "src",
        bucket="full_duplex_chat_pack_v1",
        cache_key=ck,
        max_samples_per_shard=1,
    )
    rows = []
    for idx in range(2):
        # Static 4x8 image sample (32 <|image_pad|> tokens)
        vis_coords = [(h, col) for h in range(4) for col in range(8)]
        ids = [VISION_START_ID] + [IMAGE_TOKEN_ID] * 32 + [VISION_END_ID, 1000, 1001]
        mrope = compute_sparse_mrope_positions(ids, vis_coords, grid_hw=(4, 8), mode="full_canvas")
        rec = CachedSample(
            visual_embeds=torch.randn((32, 16), dtype=torch.bfloat16),
            quad_coords=torch.empty((0, 2), dtype=torch.int32),
            input_ids=torch.tensor(ids, dtype=torch.int64),
            position_ids=mrope.position_ids.to(torch.int64),
            loss_weights=torch.tensor([0.0] * 34 + [1.0, 1.0], dtype=torch.float32),
            ple_input_ids=mrope.ple_input_ids.to(torch.int64),
            meta=CacheSampleMeta(
                sample_id=f"fdc_s_{idx}",
                bucket="full_duplex_chat_pack_v1",
                scenario_type="c_pure_qa",
                is_s3_fork=False,
                visual_token_id=IMAGE_TOKEN_ID,
            ),
        )
        w.add(rec)
        rows.append(
            {
                "id": f"fdc_s_{idx}",
                "sub_kind": "c_pure_qa",
                "messages": [
                    {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nHi"},
                    {"role": "assistant", "content": "<think>\nOk\n</think>\n\n<|say|>Hello!<|/say|>"},
                ],
            }
        )
    mf = w.close()
    assert len(mf.shards) == 2

    src_dir = resolve_bucket_cache_dir(tmp_path / "src", "full_duplex_chat_pack_v1", ck.cache_key_hash())
    jsonl_p = tmp_path / "fdc.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    r0 = repack_mod.repack_cache_rank(
        src_dir, jsonl_p, tmp_path / "dst_r0", "dummy", "qwen3_5", shard_rank=0, shard_world_size=2
    )
    r1 = repack_mod.repack_cache_rank(
        src_dir, jsonl_p, tmp_path / "dst_r1", "dummy", "qwen3_5", shard_rank=1, shard_world_size=2
    )
    assert r0["total_samples"] == 1 and r1["total_samples"] == 1
    assert r0["n_streaming"] == 1 and r1["n_streaming"] == 1
    assert r0["n_skipped"] == 0 and r1["n_skipped"] == 0

