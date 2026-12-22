"""Option A Active Zoom / Foveation (`#545`), `REFUSE` (`#552`), Multi-Image Extractor, and Ablation C Compaction (`#549`) Tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from skydive.cache.extractor import OfflineViTExtractor, extract_static_jsonl_to_cache
from skydive.cache.schema import CacheShardReader
from skydive.eval.eval_composite_20 import build_composite_20_tasks, render_composite_task_html
from skydive.eval.eval_long_memory_12 import build_long_memory_12_tasks, render_long_memory_html
from skydive.perception.gate import DualKeyGateConfig
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.ir import (
    ActionStep,
    ActionType,
    CoordConfig,
    map_zoom_to_global,
    parse_action_text,
)
from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, bind_protocol_tokens
from skydive.runner.compaction import CompactionConfig, SyncCompactor
from skydive.runner.guard import ActionLedgerEntry, AckStatus
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
from test_train_infer_parity import _DummyVisual, _RecordingMockLM, _ToyTokenizer


def test_zoom_and_refuse_ir_roundtrip_and_global_mapping() -> None:
    """Verify Option A `zoom`, `zoom_*click`, `refuse`, and deterministic `map_zoom_to_global`."""
    z = parse_action_text("<|act|>zoom(200,300,600,700)<|/act|>")
    assert z.action_type == ActionType.ZOOM.value
    assert z.bbox == pytest.approx((0.2, 0.3, 0.6, 0.7))
    assert z.render_action_text() == "<|act|>zoom(200,300,600,700)<|/act|>"

    for act_name in ("zoom_click", "zoom_double_click", "zoom_right_click"):
        step = parse_action_text(f"<|act|>{act_name}(250,750)<|/act|>")
        assert step.action_type == act_name
        assert step.x == pytest.approx(0.25)
        assert step.y == pytest.approx(0.75)
        assert step.render_action_text() == f"<|act|>{act_name}(250,750)<|/act|>"

    # Deterministic remap: x1=0.2, x2=0.6, u=250/1000 -> 0.2 + 0.25*0.4 = 0.30; y1=0.3, y2=0.7, v=750 -> 0.60
    gx, gy = map_zoom_to_global(250, 750, (200, 300, 600, 700))
    assert gx == pytest.approx(0.30)
    assert gy == pytest.approx(0.60)
    gx2, gy2 = map_zoom_to_global(0.25, 0.75, (0.2, 0.3, 0.6, 0.7), local_scale=1.0)
    assert (gx2, gy2) == pytest.approx((0.30, 0.60))

    # Jedi refusal parsing (#552)
    ref = parse_action_text('<|act|>refuse("target_not_found")<|/act|>')
    assert ref.action_type == ActionType.REFUSE.value
    assert ref.params["reason"] == "target_not_found"
    assert ref.render_action_text() == '<|act|>refuse("target_not_found")<|/act|>'


def test_runner_zoom_observation_isolates_gate_and_remaps_click() -> None:
    """Verify `ingest_zoom_observation` uses `<|image_pad|>`, NEVER overwrites `belief_ref`, and remaps `zoom_click`."""
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    vit = FrozenStaticPairViT(visual_module=_DummyVisual(d_llm=16), model_id="Qwen/Qwen3.5-4B")
    gcfg = DualKeyGateConfig(tau_sem_floor=0.02, k_sigma=3.0, k_sigma_lossy=1.82)
    lm = _RecordingMockLM()
    runner = StatefulSessionRunner(
        model=lm,
        tokenizer=tok,
        protocol_tokens=pt,
        vit=vit,
        config=RunnerConfig(grid_hw=(2, 4), gate_config=gcfg),
    )

    global_emb = torch.full((2, 4, 16), 0.2)
    zoom_emb = torch.full((2, 4, 16), 0.95)
    runner.start_session(initial_frame_embeds=global_emb, timestamp_sec=0.0, user_goal="Click tiny icon.")
    belief_before = runner.gate.belief_ref.clone()
    last_seen_before = runner.last_seen_frame_embeds.clone()

    tick = runner.ingest_zoom_observation(
        zoom_embeds=zoom_emb,
        bbox=(200, 400, 500, 800),
        timestamp_sec=0.5,
        ack_id=1,
    )
    # 1. Isolated <|image_pad|> tokens (ZERO video_pad tokens!)
    assert IMAGE_TOKEN_ID in tick.token_ids
    assert VIDEO_TOKEN_ID not in tick.token_ids
    assert "[ack #1: zoom_ready bbox=(200,400,500,800)]" in tok.decode(tick.token_ids)
    # 2. Gate belief_ref and last_seen_frame_embeds strictly UNMODIFIED!
    assert torch.equal(runner.gate.belief_ref, belief_before)
    assert torch.equal(runner.last_seen_frame_embeds, last_seen_before)
    assert runner.active_zoom_bbox == pytest.approx((0.2, 0.4, 0.5, 0.8))

    # 3. Deterministic zoom_click -> global click remap & clear active_zoom_bbox
    local_step = parse_action_text("<|act|>zoom_click(500,250)<|/act|>")
    global_step = runner.resolve_action_to_global(local_step)
    assert global_step.action_type == ActionType.CLICK.value
    assert global_step.x == pytest.approx(0.35)
    assert global_step.y == pytest.approx(0.50)
    assert runner.active_zoom_bbox is None


def test_extractor_multi_image_zoom_and_text_only_pack_d(tmp_path: Path) -> None:
    """Verify `extract_static_jsonl_to_cache` handles 2-image Option A zoom rows AND 0-image Pack D chat rows."""
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    vit = FrozenStaticPairViT(visual_module=_DummyVisual(d_llm=16), model_id="Qwen/Qwen3.5-4B")
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=pt, preset="low_res", target_size=(128, 64))

    full_img = tmp_path / "full.png"
    crop_img = tmp_path / "crop.png"
    Image.fromarray(np.full((64, 128, 3), 50, dtype=np.uint8)).save(full_img)
    Image.fromarray(np.full((64, 128, 3), 210, dtype=np.uint8)).save(crop_img)

    # 1. Multi-image Option A zoom_foveation_pack_v1 row
    zoom_jsonl = tmp_path / "zoom.jsonl"
    zoom_row = {
        "id": "zm_test_01",
        "bucket": "zoom_foveation_pack_v1",
        "sub_kind": "z1_small_click",
        "lang": "en",
        "has_image": True,
        "images": [str(full_img), str(crop_img)],
        "messages": [
            {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nClick tiny gear icon."},
            {"role": "assistant", "content": "<think>\nZooming in.\n</think>\n\n<|act|>zoom(200,300,500,600)<|/act|>"},
            {"role": "user", "content": "[ack #1: zoom_ready bbox=(200,300,500,600)]<|vision_start|><|image_pad|><|vision_end|>"},
            {"role": "assistant", "content": "<think>\nIcon is clearly visible.\n</think>\n\n<|act|>zoom_click(420,610)<|/act|>"},
        ],
    }
    zoom_jsonl.write_text(json.dumps(zoom_row) + "\n", encoding="utf-8")
    mf_z, dir_z = extract_static_jsonl_to_cache(
        zoom_jsonl,
        images_root=tmp_path,
        extractor=ext,
        cache_root=tmp_path / "cache_z",
        bucket="zoom_foveation_pack_v1",
    )
    assert mf_z.total_samples == 1
    sz = list(CacheShardReader(dir_z))[0]
    sz.validate(strict_s3_weights=True)
    # Two 2x4=8-token images -> 16 total IMAGE_TOKEN_ID placeholders & 16 visual_embeds rows!
    assert int((sz.input_ids == IMAGE_TOKEN_ID).sum().item()) == 16
    assert int(sz.visual_embeds.shape[0]) == 16
    dec_z = tok.decode(sz.input_ids.tolist())
    assert "[ack #1: zoom_ready bbox=(200,300,500,600)]<|vision_start|>" in dec_z
    assert "<|act|>zoom_click(420,610)<|/act|>" in dec_z

    # 2. Pure text-only Pack D full_duplex_chat_pack_v1 row (0 images)
    chat_jsonl = tmp_path / "chat.jsonl"
    chat_row = {
        "id": "fdc_d_01",
        "bucket": "full_duplex_chat_pack_v1",
        "sub_kind": "pack_d_general",
        "lang": "zh",
        "has_image": False,
        "images": [],
        "messages": [
            {"role": "user", "content": "帮我总结一下刚才的计划。"},
            {"role": "assistant", "content": "<think>\n直接简明总结。\n</think>\n\n<|say|>好的，先验证再部署。<|/say|>"},
        ],
    }
    chat_jsonl.write_text(json.dumps(chat_row) + "\n", encoding="utf-8")
    mf_c, dir_c = extract_static_jsonl_to_cache(
        chat_jsonl,
        images_root=tmp_path,
        extractor=ext,
        cache_root=tmp_path / "cache_c",
        bucket="full_duplex_chat_pack_v1",
    )
    assert mf_c.total_samples == 1
    sc = list(CacheShardReader(dir_c))[0]
    sc.validate(strict_s3_weights=True)
    assert int(sc.visual_embeds.shape[0]) == 0
    assert "<|say|>好的，先验证再部署。<|/say|>" in tok.decode(sc.input_ids.tolist())


def test_ablation_c_compaction_modes_c1_c2_c3() -> None:
    """Verify Ablation C compaction modes: c1 stale_kf=3 vs c2 watermark-only + verbatim dialogue vs c3 model note."""
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)
    e0 = torch.full((2, 4, 16), 0.3)
    ledger = [ActionLedgerEntry(ack_id=1, timestamp_sec=1.0, action_text="click(400,300)", status=AckStatus.DISPATCHED)]
    dialogue = ["<0.0 seconds> User: Remember code ALPHA-77.", "<0.5 seconds> Assistant: <|say|>Got it, ALPHA-77.<|/say|>"]

    # C1 legacy: compacts on stale_keyframes=3 even at low seq_len=3000, drops dialogue history
    c1 = SyncCompactor(CompactionConfig(compaction_mode="c1_legacy_stale3", max_stale_keyframes=3))
    sh1, _ = c1.should_compact(seq_len=3000, is_safe_point=True, stale_keyframes=3)
    assert sh1 is True
    p1 = c1.build_prefix("Sys", ["G1"], ledger, "", e0, 2.0, tok, pt, dialogue_lines=dialogue)
    assert "[DIALOGUE_HISTORY]" not in tok.decode(p1.token_ids)

    # C2 watermark_rich_dialogue: ignores stale_keyframes=3 at seq_len=3000, compacts at soft_watermark, keeps verbatim dialogue!
    c2 = SyncCompactor(CompactionConfig(compaction_mode="c2_watermark_rich_dialogue"))
    sh2_low, _ = c2.should_compact(seq_len=3000, is_safe_point=True, stale_keyframes=5, goal_switched=True)
    assert sh2_low is False
    sh2_wm, reason2 = c2.should_compact(seq_len=12500, is_safe_point=True, stale_keyframes=0)
    assert sh2_wm is True and reason2 == "soft_safe_point"
    p2 = c2.build_prefix("Sys", ["G1"], ledger, "", e0, 2.0, tok, pt, dialogue_lines=dialogue)
    dec2 = tok.decode(p2.token_ids)
    assert "[DIALOGUE_HISTORY]" in dec2
    assert "ALPHA-77" in dec2
    assert "click(400,300)" in dec2

    # C3 watermark_model_note: flags uses_model_generated_note=True and carries model note verbatim
    c3 = SyncCompactor(CompactionConfig(compaction_mode="c3_watermark_model_note"))
    assert c3.config.uses_model_generated_note is True
    p3 = c3.build_prefix("Sys", ["G1"], ledger, "Page A invoice total is $420.", e0, 2.0, tok, pt, dialogue_lines=dialogue)
    dec3 = tok.decode(p3.token_ids)
    assert "<note>Page A invoice total is $420.</note>" in dec3
    assert "[DIALOGUE_HISTORY]" in dec3


def test_eval_composite_20_and_long_memory_12_specs_and_html() -> None:
    """Smoke-verify both targeted Ablation B/C eval suites build all 20 & 12 HTML specs cleanly."""
    c20 = build_composite_20_tasks()
    assert len(c20) == 20
    assert len({t.task_id for t in c20}) == 20
    for t in c20:
        html = render_composite_task_html(t)
        assert "__TASK_STATE__" in html
        assert t.task_id in html
        # Guard against unescaped raw newlines inside single-quoted JS innerHTML strings
        script_body = html.split("<script>")[1].split("</script>")[0]
        for ln in script_body.splitlines():
            if "mount.innerHTML = '" in ln:
                assert ln.rstrip().endswith("';"), f"Broken multiline JS string in {t.task_id}: {ln[:80]}"

    m12 = build_long_memory_12_tasks()
    assert len(m12) == 12
    assert sum(1 for t in m12 if t.category == "cross_page_form") == 6
    assert sum(1 for t in m12 if t.category == "chat_memory_say") == 6
    for t in m12:
        html = render_long_memory_html(t)
        assert "__MEM_STATE__" in html
        assert t.secret_fact in html

    # Dual regime verification: natural_12k vs forced_compaction_stress (2.6K window)
    from skydive.eval.eval_long_memory_12 import build_regime_compaction_config

    cfg_nat = build_regime_compaction_config("c2_watermark_rich_dialogue", "natural_12k")
    assert cfg_nat.soft_watermark_tokens == 12288
    assert SyncCompactor(cfg_nat).should_compact(seq_len=2100, is_safe_point=True, stale_keyframes=3)[0] is False

    cfg_stress = build_regime_compaction_config("c2_watermark_rich_dialogue", "forced_compaction_stress")
    assert cfg_stress.soft_watermark_tokens == 1950
    sh_stress, reason_stress = SyncCompactor(cfg_stress).should_compact(seq_len=2100, is_safe_point=True, stale_keyframes=1)
    assert sh_stress is True and reason_stress == "soft_safe_point"


def test_ingest_user_input_appends_live_tick_after_compaction() -> None:
    """#597 regression test: when ingest_user_input triggers compaction, prior state compacts FIRST
    and the incoming live user question is ALWAYS appended as the trailing tick AFTER Section 5!
    """
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
    from skydive.protocol.tokens import VISION_END_ID

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)

    class _ChunkCaptureLM(_RecordingMockLM):
        def __init__(self) -> None:
            super().__init__()
            self.recorded_ple: list[list[int]] = []

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            past_key_values: object = None,
            use_cache: bool = True,
        ):
            if ple_input_ids is not None:
                self.recorded_ple.append(ple_input_ids[0].detach().cpu().tolist())
            return super().forward(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                ple_input_ids=ple_input_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )

    lm = _ChunkCaptureLM()
    cfg = RunnerConfig(
        grid_hw=(2, 4),
        compaction_config=CompactionConfig(
            compaction_mode="c2_watermark_rich_dialogue",
            context_window=64,
            soft_watermark_ratio=0.5,  # 32 tokens -> guaranteed compaction on follow-up!
            hard_watermark_ratio=0.9,
        ),
    )
    runner = StatefulSessionRunner(model=lm, tokenizer=tok, protocol_tokens=pt, config=cfg)
    e0 = torch.full((2, 4, 16), 0.2)
    runner.start_session(initial_frame_embeds=e0, timestamp_sec=0.0, user_goal="Initial region note: ap-shenzhen-2.")
    assert runner.seq_len >= cfg.compaction_config.soft_watermark_tokens
    comp_before = runner.compactor.metrics.compaction_count
    calls_before = len(lm.recorded_ple)

    runner.ingest_user_input(5.0, "Which region did I prefer?")
    assert runner.compactor.metrics.compaction_count == comp_before + 1
    # Compaction emits 2 chunks: [0] rebuilt 5-section prefix ending at VISION_END_ID, [1] live user tick!
    new_chunks = lm.recorded_ple[calls_before:]
    assert len(new_chunks) == 2
    prefix_ids, live_user_ids = new_chunks[0], new_chunks[1]
    assert prefix_ids[-1] == VISION_END_ID
    prefix_text = tok.decode(prefix_ids)
    trailing_text = tok.decode(live_user_ids)
    assert "ap-shenzhen-2" in prefix_text
    assert "Which region did I prefer?" not in prefix_text
    assert "Which region did I prefer?" in trailing_text


def test_eval_zoom_20_specs_and_headless_oracle() -> None:
    """Verify all 20 Option A Zoom tasks render cleanly with 0 JS errors and exact DOM oracles."""
    import os
    from skydive.eval.eval_zoom_20 import (
        _start_zoom_server,
        build_zoom_20_tasks,
        render_zoom_task_html,
    )

    z20 = build_zoom_20_tasks()
    assert len(z20) == 20
    assert len({t.task_id for t in z20}) == 20
    assert sum(1 for t in z20 if t.category == "z1_tiny_click") == 8
    assert sum(1 for t in z20 if t.category == "z2_tiny_read") == 8
    assert sum(1 for t in z20 if t.category == "z0_large_neg") == 4

    for t in z20:
        html = render_zoom_task_html(t)
        assert "__ZOOM_STATE__" in html
        assert t.task_id in html
        if t.category == "z2_tiny_read":
            assert t.expected_text in html

    # Headless Chromium oracle smoke test across all 20 tasks (0 JS pageerrors, exact click hits!)
    from playwright.sync_api import sync_playwright

    server, port = _start_zoom_server(z20, width=1920, height=1080)
    try:
        with sync_playwright() as pw:
            exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
            if not (exec_path and Path(exec_path).exists()):
                exec_path = None
                cache_root = Path.home() / ".cache" / "ms-playwright"
                if cache_root.is_dir():
                    for pattern in ("chromium-*/chrome-linux64/chrome", "chromium-*/chrome-linux/chrome"):
                        matches = sorted(cache_root.glob(pattern), reverse=True)
                        if matches and matches[0].is_file():
                            exec_path = str(matches[0])
                            break
            launch_kw = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"]}
            if exec_path:
                launch_kw["executable_path"] = exec_path
            try:
                browser = pw.chromium.launch(**launch_kw)
            except Exception as exc:
                msg = str(exc)
                if "Executable doesn't exist" in msg or "error while loading shared libraries" in msg:
                    pytest.skip(f"Playwright Chromium unavailable in this environment: {exc}")
                raise
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            js_errors = []
            page.on("pageerror", lambda err: js_errors.append(str(err)))
            for t in z20:
                page.goto(f"http://127.0.0.1:{port}/{t.task_id}", wait_until="domcontentloaded")
                page.wait_for_selector("#target-ctl", timeout=3000)
                st = page.evaluate("() => window.__ZOOM_STATE__")
                bbox = st["target_bbox_norm"]
                assert bbox is not None and len(bbox) == 4
                assert 0.0 <= bbox[0] < bbox[2] <= 1.0 and 0.0 <= bbox[1] < bbox[3] <= 1.0
                if t.category in ("z1_tiny_click", "z0_large_neg"):
                    cx = 0.5 * (bbox[0] + bbox[2]) * 1920.0
                    cy = 0.5 * (bbox[1] + bbox[3]) * 1080.0
                    page.mouse.click(cx, cy)
                    st2 = page.evaluate("() => window.__ZOOM_STATE__")
                    assert st2["clicked_target"] is True, f"Oracle click missed on {t.task_id}"
            browser.close()
            assert js_errors == [], f"JS pageerrors in eval_zoom_20: {js_errors}"
    finally:
        server.shutdown()


def test_ingest_zoom_observation_non_16_9_crops_widens_mrope_grid() -> None:
    """#668 regression test: 4:3 (24x32), portrait (28x16), and wide (18x48) zoom crops on (22, 40) session."""
    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)

    class _DummyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(248320, 16)

        def get_input_embeddings(self):
            return self.embed

        def forward(self, inputs_embeds, attention_mask, position_ids=None, ple_input_ids=None, **kwargs):
            class _O:
                pass

            o = _O()
            o.logits = torch.zeros((1, inputs_embeds.shape[1], 248320))
            o.past_key_values = ("c",)
            return o

    runner = StatefulSessionRunner(
        model=_DummyLM(),
        tokenizer=tok,
        protocol_tokens=pt,
        config=RunnerConfig(grid_hw=(22, 40)),
    )
    runner.start_session(initial_frame_embeds=torch.zeros((22, 40, 16)), timestamp_sec=0.0, user_goal="Zoom test")
    for (hz, wz) in [(24, 32), (28, 16), (18, 48)]:
        tick = runner.ingest_zoom_observation(
            zoom_embeds=torch.zeros((hz, wz, 16)),
            bbox=(0.1, 0.1, 0.5, 0.5),
            timestamp_sec=1.0,
        )
        assert len(tick.visual_coords) == hz * wz
        assert runner.cursor.grid_hw == (22, 40)


def test_corner_anchor_injection_and_streaming_zoom_chat_builder(tmp_path: Path) -> None:
    """Verify `#690` Part A corner injector (S3/think span shift + mod-4 + 16K cap), Part B streaming zoom/chat builder, and eval corner auto-detect."""
    import importlib.util
    from skydive.cache.extractor import build_streaming_zoom_or_chat_sample
    from skydive.cache.schema import CacheSampleMeta, CachedSample, ThinkSpan
    from skydive.eval.batch0_eval import detect_checkpoint_corner_anchors
    from skydive.protocol.mrope import compute_sparse_mrope_positions
    from skydive.protocol.ticks import build_visual_tick, full_grid_quad_coords
    from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_ID

    spec = importlib.util.spec_from_file_location(
        "inject_corner_anchors_cache",
        Path(__file__).resolve().parents[1] / "scripts" / "inject_corner_anchors_cache.py",
    )
    assert spec is not None and spec.loader is not None
    inj_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inj_mod)

    tok = _ToyTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=248320)

    # 1. Part A: Build a streaming sample with full keyframe (4x8) + sparse delta (quad (2,4)) + S3 fork & ThinkSpan
    kf_q = full_grid_quad_coords(4, 8)
    t0 = build_visual_tick(0, 0.0, kf_q, tok, pt, is_keyframe=True)
    t1 = build_visual_tick(len(t0.token_ids), 0.5, [(2, 4)], tok, pt, is_keyframe=False)
    think_ids = tok.encode("<think>Wait, modal appeared</think><|act|>click(500,500)<|/act|>", add_special_tokens=False)
    all_ids = t0.token_ids + t1.token_ids + think_ids
    all_coords = t0.visual_coords + t1.visual_coords
    mrope = compute_sparse_mrope_positions(all_ids, all_coords, grid_hw=(4, 8))
    w = [0.0] * (len(t0.token_ids) + len(t1.token_ids)) + [0.20] + [1.0] * (len(think_ids) - 1)
    s3_idx = len(t0.token_ids) + len(t1.token_ids)
    ts_span = ThinkSpan(start=s3_idx, end=s3_idx + 4, step_idx=0, content_start=s3_idx + 1, content_end=s3_idx + 3)
    vis = torch.randn((len(all_coords), 16), dtype=torch.bfloat16)
    rec = CachedSample(
        visual_embeds=vis,
        quad_coords=torch.tensor(kf_q + [(2, 4)], dtype=torch.int32),
        input_ids=torch.tensor(all_ids, dtype=torch.int64),
        position_ids=mrope.position_ids.to(torch.int64),
        loss_weights=torch.tensor(w, dtype=torch.float32),
        ple_input_ids=mrope.ple_input_ids.to(torch.int64),
        meta=CacheSampleMeta(
            sample_id="s3_corner_test",
            bucket="bucket1_farm",
            scenario_type="s3_fork_pos",
            is_s3_fork=True,
            think_spans=[ts_span],
            visual_token_id=VIDEO_TOKEN_ID,
            s3_fork_token_indices=[s3_idx],
        ),
    )
    rec.validate(strict_s3_weights=True)

    new_rec, st = inj_mod.inject_corners_into_sample(rec, default_grid_hw=(4, 8))
    assert st["sparse_ticks_injected"] == 1 and st["corners_added"] == 2
    assert len(new_rec.input_ids) == len(all_ids) + 8
    # Exact +8 shift on S3 fork index (weight 0.20 pinned!) and ThinkSpan!
    assert new_rec.meta.s3_fork_token_indices == [s3_idx + 8]
    assert float(new_rec.loss_weights[s3_idx + 8].item()) == pytest.approx(0.20)
    assert new_rec.meta.think_spans[0].start == s3_idx + 8
    assert new_rec.meta.think_spans[0].content_end == s3_idx + 11
    # Budget cap prevents exceeding max_seq_len
    capped_rec, st_cap = inj_mod.inject_corners_into_sample(rec, default_grid_hw=(4, 8), max_seq_len=len(all_ids) + 4)
    assert st_cap["skipped_budget"] == 1 and len(capped_rec.input_ids) == len(all_ids)

    # 2. Part B: Streaming Zoom builder (`<|video_pad|>` + `[ack #1: zoom_ready ...]<|image_pad|>`) on Qwen4
    z_msgs = [
        {"role": "system", "content": "Reasoning effort is set to off."},
        {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nClick tiny icon"},
        {"role": "assistant", "content": "<think>Need zoom on tiny icon</think><|act|>zoom(100,100,400,400)<|/act|>"},
        {"role": "user", "content": "[ack #1: zoom_ready bbox=(100,100,400,400)]<|vision_start|><|image_pad|><|vision_end|>"},
        {"role": "assistant", "content": "<think></think><|act|>zoom_click(500,500)<|/act|>"},
    ]
    z_sample = build_streaming_zoom_or_chat_sample(
        sample_id="zm_test_q4",
        bucket="zoom_foveation_pack_v1",
        scenario_type="z1_small_control",
        messages=z_msgs,
        image_grids=[torch.ones((4, 8, 16), dtype=torch.bfloat16), torch.ones((6, 4, 16), dtype=torch.bfloat16)],
        tokenizer=tok,
        protocol_tokens=pt,
        model_family="qwen4",
        reasoning_effort="off",  # must auto-promote to "low" because Turn 1 has non-empty think!
    )
    assert z_sample.meta.visual_token_id == VIDEO_TOKEN_ID
    assert z_sample.meta.extra["reasoning_effort"] == "low"
    assert int((z_sample.input_ids == VIDEO_TOKEN_ID).sum().item()) == 32
    assert int((z_sample.input_ids == IMAGE_TOKEN_ID).sum().item()) == 24
    # Mod-4 alignment on <|vision_start|> before <|video_pad|>
    ids_l = z_sample.input_ids.tolist()
    vs_vid = [i for i in range(len(ids_l) - 1) if ids_l[i] == VISION_START_ID and ids_l[i + 1] == VIDEO_TOKEN_ID]
    assert vs_vid and all(i % 4 == 3 for i in vs_vid)

    # 3. Eval checkpoint corner auto-detection
    ckpt_pre = tmp_path / "pre_v2"
    ckpt_pre.mkdir()
    assert detect_checkpoint_corner_anchors(ckpt_pre) is False
    ckpt_v2 = tmp_path / "v2" / "final"
    ckpt_v2.mkdir(parents=True)
    (ckpt_v2 / "sft_config.json").write_text(json.dumps({"force_corner_anchors": True}), encoding="utf-8")
    assert detect_checkpoint_corner_anchors(ckpt_v2) is True



