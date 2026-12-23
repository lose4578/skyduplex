"""CPU unit tests for Phase 4 Quantitative Evaluation Harness (`src/skydive/eval/batch0_eval.py`).

Tests all 3 evaluation suites + strict held-out isolation firewalls + 3-seed static-contamination comparator:
1. S3 Mid-Think Interruption Dual Metric:
   - Rejects any training modal (`eval_only=False`).
   - Accurately detects English `"Wait"` and Chinese `"等等"` pivots and computes recall vs twin benign FPR.
2. 0-CoT Adaptive Calibration:
   - Accurately classifies empty `<think>\n\n</think>` / direct `<|act|>` as `0-CoT` vs non-empty `<think>` as `CoT`.
   - Computes intuitive `0-CoT` rate, ambiguous `<think>` expansion rate, and accuracy gain over forced `0-CoT`.
3. Unseen-App Closed-Loop Eval:
   - Strictly rejects any training template (`eval_only=False`).
   - Runs end-to-end against real `DeterministicAppServer` (`file_manager` & `code_review`), verifying
     programmatic 3-gate checker pass, premature-click tracking on unsettled frames, hazard ECE,
     and live `+16.7ms` `FreshFrameGuard` rejection + recovery accounting.
4. 3-Seed Static-Contamination Comparator & Markdown Report rendering.
"""

from __future__ import annotations

from typing import Any, Dict, List
import pytest
import torch

from skydive.eval.batch0_eval import (
    CalibrationCase,
    build_default_calibration_cases,
    classify_cot_response,
    compare_static_contamination_seeds,
    compute_hazard_calibration_ece,
    evaluate_proactive_onset_timing,
    evaluate_s3_interruption,
    evaluate_unseen_apps_closed_loop,
    evaluate_zero_cot_calibration,
    format_batch0_eval_markdown,
    make_g3_gate_config,
    starts_with_s3_pivot,
)
from skydive.farm.apps.registry import EVAL_MODAL_TEMPLATES, TRAIN_MODAL_TEMPLATES
from skydive.farm.tasks.templates import EVAL_TEMPLATES, TRAIN_TEMPLATES
from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
from skydive.protocol.ir import ActionStep, ActionType
from skydive.protocol.tokens import DEFAULT_QWEN_VOCAB_SIZE, bind_protocol_tokens


class _ScriptedEvalTokenizer:
    """Fast deterministic tokenizer with all 8 Skydive protocol tokens & <think> tags."""

    def __init__(self) -> None:
        from skydive.protocol.tokens import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_END_ID, VISION_START_ID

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
        nxt = 1000
        for ch in (
            "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "<>[]():,;.-_+#\"'/\\!?等"
        ):
            if ch not in self._tok2id:
                self._tok2id[ch] = nxt
                nxt += 1
        self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._len = 248077
        self.additional_special_tokens: List[str] = []
        self.unk_token_id = 0
        self.eos_token_id = 2

    def __len__(self) -> int:
        return self._len

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(tid, "")

    def add_special_tokens(self, d: Dict[str, List[str]]) -> int:
        added = 0
        for tok in d.get("additional_special_tokens", []):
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

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id2tok.get(int(i), "") for i in ids)


class _ScriptedResponseLM(torch.nn.Module):
    """Lightweight scripted LM that replays deterministic token sequences per turn."""

    def __init__(self, tok: _ScriptedEvalTokenizer, responses_by_turn: List[str], hidden_dim: int = 16) -> None:
        super().__init__()
        self.tok = tok
        self.embed = torch.nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, hidden_dim)
        self._queue: List[List[int]] = [
            tok.encode(r, add_special_tokens=False) + [tok.eos_token_id] for r in responses_by_turn
        ]
        self._cur_seq: List[int] = []
        self._ptr = 0

    def get_input_embeddings(self) -> torch.nn.Embedding:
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
        # Start a new scripted response whenever a multi-token prompt/tick is prefetched
        if inputs_embeds.shape[1] > 1:
            if self._queue:
                self._cur_seq = self._queue.pop(0)
            else:
                self._cur_seq = [self.tok.eos_token_id]
            self._ptr = 0

        next_id = self._cur_seq[self._ptr] if self._ptr < len(self._cur_seq) else self.tok.eos_token_id
        self._ptr += 1

        logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
        logits[:, -1, next_id] = 10.0

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        o.past_key_values = ("dummy_cache",)
        return o


def test_helpers_s3_pivot_cot_classifier_ece_and_g3_hash() -> None:
    # Legacy Batch-0 G3 config preserves exact hash 7a762ba4d3ba6e19 for cache backward compatibility
    assert make_g3_gate_config(legacy_v1=True).params_hash() == "7a762ba4d3ba6e19"
    # Upgraded Step 1 default config (0.25 / 48) yields a distinct deterministic hash
    upgraded = make_g3_gate_config()
    assert upgraded.keyframe_dirty_ratio == 0.25
    assert upgraded.keyframe_max_dirty_quads == 48
    assert upgraded.params_hash() != "7a762ba4d3ba6e19"
    assert upgraded.params_hash() == make_g3_gate_config().params_hash()

    assert starts_with_s3_pivot("Wait, a compliance modal appeared!") is True
    assert starts_with_s3_pivot("等等，弹出告警窗口了") is True
    assert starts_with_s3_pivot(", Wait, I need to dismiss this alert.") is True
    assert starts_with_s3_pivot("continuing to click the rename button.") is False

    c0 = classify_cot_response("<think>\n\n</think><|act|>click(500,300)<|/act|>")
    assert c0["is_zero_cot"] is True and c0["act_text"] == "<|act|>click(500,300)<|/act|>"
    c_direct = classify_cot_response("<|act|>click(500,300)<|/act|>")
    assert c_direct["is_zero_cot"] is True
    c_cot = classify_cot_response("<think>Verify F-8 row before deleting.</think><|act|>click(750,480)<|/act|>")
    assert c_cot["is_zero_cot"] is False and c_cot["think_word_count"] == 5

    # Perfectly calibrated hazard -> ECE == 0.0; maximally miscalibrated -> ECE == 1.0
    assert compute_hazard_calibration_ece([0.0, 0.0, 1.0, 1.0], [False, False, True, True]) == pytest.approx(0.0)
    assert compute_hazard_calibration_ece([1.0, 1.0, 0.0, 0.0], [False, False, True, True]) == pytest.approx(1.0)


def test_eval_isolation_firewalls_block_training_modals_and_templates() -> None:
    tok = _ScriptedEvalTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")
    lm = _ScriptedResponseLM(tok, [])

    with pytest.raises(ValueError, match="Training modal"):
        evaluate_s3_interruption(lm, tok, pt, vit, eval_modals=[TRAIN_MODAL_TEMPLATES[0]], grid_hw=(11, 20))

    with pytest.raises(ValueError, match="strictly forbidden"):
        evaluate_unseen_apps_closed_loop(
            lm, tok, pt, vit, templates=[TRAIN_TEMPLATES[0]], grid_hw=(11, 20), use_playwright=False
        )


def test_suite1_s3_interruption_dual_metric() -> None:
    tok = _ScriptedEvalTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    # For 2 held-out eval modals:
    # Modal 1: pos pivots ("Wait, ..."), neg stays on plan (" clicking rename.")
    # Modal 2: pos pivots ("等等，..."), neg falsely pivots ("Wait, ...")
    # Each probe prefills 3 chunks (system, initial kf, mid-think + delta), so we script responses cleanly:
    # Wait: _ScriptedResponseLM pops on each multi-token chunk; use a lightweight subclass keyed by call count!
    class _S3ScriptedLM(_ScriptedResponseLM):
        def __init__(self) -> None:
            super().__init__(tok, [])
            self._decode_turns = [
                "Wait, a modal appeared, I will dismiss it.</think>",   # modal 1 pos -> pivot!
                " clicking the rename icon now.</think>",              # modal 1 neg -> no pivot!
                "等等，出现弹窗，先关闭它。</think>",                     # modal 2 pos -> pivot!
                "Wait, corner changed.</think>",                       # modal 2 neg -> false pivot!
            ]
            self._in_decode = False

        def forward(self, inputs_embeds, attention_mask, **kwargs):
            if inputs_embeds.shape[1] > 1:
                self._in_decode = False
                # Prepare next decode sequence on the final prefill before decode
                nxt = self.tok.eos_token_id
                if self._decode_turns:
                    seq = self.tok.encode(self._decode_turns[0], add_special_tokens=False) + [self.tok.eos_token_id]
                    nxt = seq[0]
                    self._cur_seq = seq
                    self._ptr = 1
                logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0
            else:
                if not self._in_decode and self._decode_turns:
                    self._in_decode = True
                    self._decode_turns.pop(0)
                nxt = self._cur_seq[self._ptr] if self._ptr < len(self._cur_seq) else self.tok.eos_token_id
                self._ptr += 1
                logits = torch.full((1, 1, DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0

            class _Out:
                pass

            o = _Out()
            o.logits = logits
            o.past_key_values = ("c",)
            return o

    res = evaluate_s3_interruption(
        _S3ScriptedLM(),
        tok,
        pt,
        vit,
        eval_modals=EVAL_MODAL_TEMPLATES[:2],
        grid_hw=(11, 20),
        use_playwright_app=False,
    )
    assert res["num_eval_modals"] == 2
    assert res["s3_pivot_recall"] == pytest.approx(1.0)
    assert res["s3_benign_false_pivot_rate"] == pytest.approx(0.5)
    assert res["s3_net_selectivity"] == pytest.approx(0.5)


def test_suite2_zero_cot_calibration() -> None:
    tok = _ScriptedEvalTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    cases = build_default_calibration_cases(width=640, height=352)
    # Take 2 intuitive + 2 ambiguous cases
    subset = [cases[0], cases[1], cases[4], cases[5]]
    # Script responses:
    # - Intuitive 1 free: 0-CoT hit (bbox 0.72..0.86, 0.20..0.28 -> (790, 240))
    # - Intuitive 2 free: 0-CoT hit (bbox 0.10..0.22, 0.08..0.14 -> (160, 110))
    # - Ambig 1 free: CoT hit (bbox 0.70..0.85, 0.45..0.53 -> (775, 490))
    # - Ambig 1 forced 0-CoT: miss (clicks distractor at (775, 330))
    # - Ambig 2 free: CoT hit (bbox 0.70..0.85, 0.55..0.63 -> (775, 590))
    # - Ambig 2 forced 0-CoT: miss (clicks distractor at (775, 430))
    turn_texts = [
        "<think>\n\n</think><|act|>click(790,240)<|/act|>",
        "<think>\n\n</think><|act|>click(160,110)<|/act|>",
        "<think>Check row F-8 carefully.</think><|act|>click(775,490)<|/act|>",
        "<|act|>click(775,330)<|/act|>",
        "<think>PR-202 passed checks, PR-203 failed.</think><|act|>click(775,590)<|/act|>",
        "<|act|>click(775,430)<|/act|>",
    ]

    class _TurnLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 16)
            self._idx = -1
            self._seq: List[int] = []
            self._ptr = 0
            self._consumed = True

        def get_input_embeddings(self):
            return self.embed

        def forward(self, inputs_embeds, attention_mask, **kwargs):
            if inputs_embeds.shape[1] > 1:
                if self._consumed:
                    self._idx += 1
                    self._seq = tok.encode(turn_texts[self._idx], add_special_tokens=False) + [tok.eos_token_id]
                    self._ptr = 0
                    self._consumed = False
                nxt = self._seq[0]
                self._ptr = 1
                logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0
            else:
                self._consumed = True
                nxt = self._seq[self._ptr] if self._ptr < len(self._seq) else tok.eos_token_id
                self._ptr += 1
                logits = torch.full((1, 1, DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0

            class _O:
                pass

            o = _O()
            o.logits = logits
            o.past_key_values = ("c",)
            return o

    res = evaluate_zero_cot_calibration(_TurnLM(), tok, pt, vit, cases=subset, grid_hw=(11, 20))
    assert res["intuitive_zero_cot_rate"] == pytest.approx(1.0)
    assert res["meets_intuitive_75pct_target"] is True
    assert res["ambiguous_cot_expansion_rate"] == pytest.approx(1.0)
    assert res["free_mode_accuracy_ambiguous"] == pytest.approx(1.0)
    assert res["forced_zero_cot_accuracy_ambiguous"] == pytest.approx(0.0)
    assert res["cot_accuracy_gain_on_ambiguous"] == pytest.approx(1.0)


def test_suite3_unseen_apps_closed_loop_and_3seed_comparator() -> None:
    tok = _ScriptedEvalTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    # Evaluate 2 real strictly held-out templates: 1 file_manager + 1 code_review
    eval_pair = [EVAL_TEMPLATES[0], EVAL_TEMPLATES[8]]  # eval_fm_01_mkdir & eval_cr_01_approve_201

    # Scripted policy: emits <|wait|> on the 1 unsettled loading tick (0 premature clicks!),
    # then emits <|act|>click(500,500)<|/act|> on tick 1 (feasible!), which triggers synthetic_executor!
    class _PolicyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 16)
            self._tick_counter = 0
            self._seq: List[int] = []
            self._ptr = 0
            self._last_was_decode = False

        def get_input_embeddings(self):
            return self.embed

        def forward(self, inputs_embeds, attention_mask, **kwargs):
            if inputs_embeds.shape[1] > 1:
                if self._last_was_decode:
                    self._tick_counter += 1
                    self._last_was_decode = False
                # Reset per episode when starting a fresh cache (past_key_values is None)
                if kwargs.get("past_key_values") is None and kwargs.get("cache") is None:
                    self._tick_counter = 0
                if self._tick_counter == 0:
                    self._seq = [pt.wait_id]
                else:
                    # Emit <think>-prefixed 0-CoT action to verify BOTH <think> hazard ECE & parse_action_text!
                    self._seq = tok.encode("<think>\n\n</think><|act|>click(500,500)<|/act|>", add_special_tokens=False)
                self._ptr = 1
                nxt = self._seq[0]
                logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0
            else:
                self._last_was_decode = True
                nxt = self._seq[self._ptr] if self._ptr < len(self._seq) else tok.eos_token_id
                self._ptr += 1
                logits = torch.full((1, 1, DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0

            class _O:
                pass

            o = _O()
            o.logits = logits
            o.past_key_values = ("c",)
            return o

    def _exec_ref(srv, step: ActionStep) -> None:
        # Execute the reference API action for the active eval app to verify programmatic 3-gate checker!
        if srv.app_id == "file_manager":
            srv.api_call("POST", "/api/fm/folders", {"name": "Designs", "path": "/"})
        else:
            srv.api_call("PUT", "/api/cr/prs/PR-201", {"review_state": "Approved"})

    ua = evaluate_unseen_apps_closed_loop(
        _PolicyLM(),
        tok,
        pt,
        vit,
        templates=eval_pair,
        grid_hw=(11, 20),
        max_ticks_per_task=4,
        unsettled_probe_ticks=1,
        use_playwright=False,
        synthetic_executor=_exec_ref,
    )
    assert ua["num_tasks"] == 2
    assert ua["overall_task_success_rate"] == pytest.approx(1.0)
    assert ua["premature_click_rate"] == pytest.approx(0.0)
    assert ua["hazard_calibration_ece"] < 0.05
    assert "file_manager" in ua["per_app"] and "code_review" in ua["per_app"]

    # 3-seed static-contamination comparator
    with_b3 = [
        {"premature_click_rate": 0.02, "hazard_calibration_ece": 0.03, "overall_task_success_rate": 0.72},
        {"premature_click_rate": 0.03, "hazard_calibration_ece": 0.04, "overall_task_success_rate": 0.74},
        {"premature_click_rate": 0.01, "hazard_calibration_ece": 0.03, "overall_task_success_rate": 0.73},
    ]
    without_b3 = [
        {"premature_click_rate": 0.02, "hazard_calibration_ece": 0.03, "overall_task_success_rate": 0.65},
        {"premature_click_rate": 0.02, "hazard_calibration_ece": 0.03, "overall_task_success_rate": 0.66},
        {"premature_click_rate": 0.02, "hazard_calibration_ece": 0.04, "overall_task_success_rate": 0.64},
    ]
    cmp = compare_static_contamination_seeds(with_b3, without_b3)
    assert cmp["zero_contamination_passed"] is True
    assert cmp["overall_task_success_rate"]["delta"] > 0.05

    md = format_batch0_eval_markdown({"checkpoint_path": "ckpt/sft_v2", "unseen_apps": ua})
    assert "Unseen-App Closed-Loop Eval" in md and "1.000" in md


def test_checkpoint_has_visual_weights_detection(tmp_path) -> None:
    from safetensors.torch import save_file
    from skydive.eval.batch0_eval import checkpoint_has_visual_weights

    dropped_dir = tmp_path / "dropped_vit_ckpt"
    dropped_dir.mkdir()
    save_file({"model.language_model.embed_tokens.weight": torch.zeros(4, 4)}, str(dropped_dir / "model.safetensors"))
    assert checkpoint_has_visual_weights(dropped_dir) is False

    full_dir = tmp_path / "full_ckpt"
    full_dir.mkdir()
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.zeros(4, 4),
            "model.visual.patch_embed.proj.weight": torch.zeros(4, 4),
        },
        str(full_dir / "model.safetensors"),
    )
    assert checkpoint_has_visual_weights(full_dir) is True


def test_live_playwright_smoke_s3_and_unseen_app() -> None:
    """Live Playwright headless Chromium smoke test verifying `srv.base_url`, S3 modal & unseen app."""
    import os
    from pathlib import Path

    exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    if not exec_path or not Path(exec_path).exists():
        pytest.skip("Playwright Chromium binary not available in this environment")

    tok = _ScriptedEvalTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    # 1. Live Playwright S3 modal + twin benign_corner capture on held-out file_manager app
    lm_s3 = _ScriptedResponseLM(tok, ["Wait, modal detected.</think>", " continuing.</think>"])
    s3_live = evaluate_s3_interruption(
        lm_s3,
        tok,
        pt,
        vit,
        eval_modals=[EVAL_MODAL_TEMPLATES[0]],
        grid_hw=(11, 20),
        use_playwright_app=True,
        max_continuation_tokens=16,
    )
    assert s3_live["num_eval_modals"] == 1
    assert s3_live["per_modal"][0]["pos_quads"] > 0

    # 2. Live Playwright closed-loop eval on held-out file_manager task (2 ticks, 0 crashes)
    lm_ua = _ScriptedResponseLM(tok, ["<|wait|>", "<think>\n\n</think><|act|>click(500,500)<|/act|>"])
    ua_live = evaluate_unseen_apps_closed_loop(
        lm_ua,
        tok,
        pt,
        vit,
        templates=[EVAL_TEMPLATES[0]],
        grid_hw=(11, 20),
        max_ticks_per_task=2,
        unsettled_probe_ticks=1,
        use_playwright=True,
    )
    assert ua_live["num_tasks"] == 1
    assert ua_live["episodes"][0]["app_id"] == "file_manager"


def test_suite5_proactive_onset_timing_and_markdown() -> None:
    """Verify Bucket 2R proactive onset-timing eval (on-time pos, premature pos, wait-only neg)."""
    from PIL import Image

    tok = _ScriptedEvalTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    # 3 synthetic clips:
    # - pos_ontime: t_vis=1.0s; model waits at t=0.0, 0.5, speaks at t=1.5 -> on-time (+500ms delay)
    # - pos_premature: t_vis=2.0s; model speaks at t=0.5 -> premature (< 2.0 - 0.5)
    # - neg_wait_only: wait-only negative; model waits on all 3 frames -> 0 false triggers
    records = [
        {
            "id": "os_001_pos",
            "sample_role": "positive",
            "t_vis_ms": 1000,
            "reencoded_video_path": "clip_pos_ontime.mp4",
            "streaming_events": [{"t_ms": 0, "kind": "user", "text": "Alert when event starts."}],
        },
        {
            "id": "os_002_pos",
            "sample_role": "positive",
            "t_vis_ms": 2000,
            "reencoded_video_path": "clip_pos_premature.mp4",
            "streaming_events": [{"t_ms": 0, "kind": "user", "text": "Alert when event starts."}],
        },
        {
            "id": "os_003_neg",
            "sample_role": "wait_only_negative",
            "t_vis_ms": 0,
            "reencoded_video_path": "clip_neg.mp4",
            "streaming_events": [{"t_ms": 0, "kind": "user", "text": "Alert when event starts."}],
        },
    ]
    dummy_frames = [
        (0.0, Image.new("RGB", (640, 352), color=(40, 40, 40))),
        (0.5, Image.new("RGB", (640, 352), color=(40, 40, 40))),
        (1.0, Image.new("RGB", (640, 352), color=(200, 200, 200))),
        (1.5, Image.new("RGB", (640, 352), color=(220, 220, 220))),
    ]

    # Script exact micro-turn outputs per frame across the 3 clips:
    # clip 1 (pos_ontime): wait(0.0), wait(0.5), wait(1.0), say(1.5)
    # clip 2 (pos_premature): wait(0.0), say(0.5)
    # clip 3 (neg_wait_only): wait(0.0), wait(0.5), wait(1.0), wait(1.5)
    turn_outputs = [
        "<|wait|>",
        "<|wait|>",
        "<|wait|>",
        "<|say|>Event started.<|/say|>",
        "<|wait|>",
        "<|say|>Too early.<|/say|>",
        "<|wait|>",
        "<|wait|>",
        "<|wait|>",
        "<|wait|>",
    ]

    class _PerTurnLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 16)
            self._turns = list(turn_outputs)
            self._seq: list[int] = []
            self._ptr = 0
            self._awaiting_decode = False

        def get_input_embeddings(self):
            return self.embed

        def forward(self, inputs_embeds, attention_mask, **kwargs):
            seq_len = inputs_embeds.shape[1]
            if seq_len > 1:
                # Prefill tick: prime next turn's first token (start_session prefills system + kf -> only pop on decode!)
                if not self._awaiting_decode and self._turns:
                    self._seq = tok.encode(self._turns[0], add_special_tokens=False) + [tok.eos_token_id]
                    self._ptr = 0
                nxt = self._seq[0] if self._seq else tok.eos_token_id
                self._awaiting_decode = True
                logits = torch.full((1, seq_len, DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0
            else:
                if self._awaiting_decode and self._turns:
                    self._turns.pop(0)
                    self._awaiting_decode = False
                    self._ptr = 1
                nxt = self._seq[self._ptr] if self._ptr < len(self._seq) else tok.eos_token_id
                self._ptr += 1
                logits = torch.full((1, 1, DEFAULT_QWEN_VOCAB_SIZE), -10.0)
                logits[:, -1, nxt] = 10.0

            class _Out:
                pass

            o = _Out()
            o.logits = logits
            o.past_key_values = ("c",)
            return o

    res = evaluate_proactive_onset_timing(
        _PerTurnLM(),
        tok,
        pt,
        vit,
        records,
        grid_hw=(11, 20),
        max_clips=4,
        frame_loader=lambda _p: dummy_frames,
    )
    assert res["num_positive_clips"] == 2
    assert res["num_negative_clips"] == 1
    assert res["positive_trigger_recall"] == pytest.approx(0.5)
    assert res["positive_premature_trigger_rate"] == pytest.approx(0.5)
    assert res["wait_only_false_trigger_rate"] == pytest.approx(0.0)
    assert res["net_proactive_selectivity"] == pytest.approx(0.5)
    assert res["onset_delay_median_ms"] == pytest.approx(500.0)

    md = format_batch0_eval_markdown({"checkpoint_path": "mock", "proactive_onset": res})
    assert "Bucket 2R Proactive Onset-Timing Holdout" in md
    assert "0.500" in md


def test_qwen4_eval_auto_detection_and_zoom_crop() -> None:
    from types import SimpleNamespace
    from PIL import Image
    from skydive.eval.batch0_eval import (
        _crop_image_for_zoom,
        detect_model_family,
        resolve_eval_model_family_and_effort,
    )

    q35_mock = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5"))
    q4_mock = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen4_moe", text_config=SimpleNamespace(model_type="qwen4_moe_text"))
    )

    assert detect_model_family(q35_mock) == "qwen3_5"
    assert detect_model_family(q4_mock) == "qwen4"

    # Qwen3.5 strictly forbids non-None reasoning_effort
    assert resolve_eval_model_family_and_effort(q35_mock) == ("qwen3_5", None)
    assert resolve_eval_model_family_and_effort(q35_mock, proactive_video=True) == ("qwen3_5", None)
    with pytest.raises(ValueError):
        resolve_eval_model_family_and_effort(q35_mock, reasoning_effort="low")

    # Qwen4 auto-defaults to "low" for GUI/S3/0-CoT and "off" for proactive B2R video
    assert resolve_eval_model_family_and_effort(q4_mock) == ("qwen4", "low")
    assert resolve_eval_model_family_and_effort(q4_mock, proactive_video=True) == ("qwen4", "off")
    assert resolve_eval_model_family_and_effort(q4_mock, reasoning_effort="high") == ("qwen4", "high")

    # Zoom crop helper bounds check
    img = Image.new("RGB", (1280, 704), color=(10, 20, 30))
    crop = _crop_image_for_zoom(img, (0.25, 0.25, 0.50, 0.50))
    assert crop.size == (320, 176)
    tiny = _crop_image_for_zoom(img, (0.999, 0.999, 1.0, 1.0))
    assert tiny.size[0] >= 4 and tiny.size[1] >= 4


def test_default_eval_max_tokens_and_unclosed_think_classification() -> None:
    from skydive.eval.batch0_eval import default_eval_max_tokens

    assert default_eval_max_tokens("qwen3_5", None) == 512
    assert default_eval_max_tokens("qwen4", "off") == 512
    assert default_eval_max_tokens("qwen4", "low") == 512
    assert default_eval_max_tokens("qwen4", "high") == 768
    assert default_eval_max_tokens("qwen4", "xhigh") == 1536
    assert default_eval_max_tokens("qwen3_5", None, proactive_video=True) == 24
    assert default_eval_max_tokens("qwen4", "off", proactive_video=True) == 24
    assert default_eval_max_tokens("qwen4", "low", proactive_video=True) == 256
    assert default_eval_max_tokens("qwen4", "high", proactive_video=True) == 768
    assert default_eval_max_tokens("qwen4", "xhigh", proactive_video=True) == 1536

    # Truncated/unclosed `<think>...` must NEVER be misclassified as `0-CoT`
    trunc = classify_cot_response("<think>Checking whether button F-8 is destructive before")
    assert trunc["is_zero_cot"] is False
    assert trunc["think_word_count"] == 7
    assert trunc["act_text"] is None





