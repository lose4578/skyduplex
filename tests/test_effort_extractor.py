"""Unit tests for Qwen-native `reasoning_effort` wiring in `skydive.cache.extractor` and `packing.py`.

Verifies strict native-only rule (#453):
1. `model_family="qwen4"` streaming & static extraction across all 4 official native levels
   `reasoning_effort ∈ ("off", "low", "high", "xhigh")`:
   - Exact token-0 leading header `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n`
   - Exact `encoding_qwen4.py` tight `<think>...</think>` / `<think></think>` & loss-masking
     (`<think>` = 0.0, `</think>` = 0.0 iff `off` + empty, `1.0` for adaptive 0-CoT under `low`/`high`/`xhigh`)
   - ZERO `<think>` wrappers around 1-token `<|wait|>` / `<|sleep|>` silence emissions
   - S3 positive fork preserves `0.20` strictly on the 1st trainable fork token
   - `meta.extra["reasoning_effort"]` triggers `ThinkDropTransform` `effort_protected=True` shield
   - Exact token-ID & loss-mask parity against REAL `Qwen4ChatEncoder` (`encoding_qwen4.py`)
2. `model_family="qwen3_5"` STRICT NATIVE-ONLY GUARD:
   - Passing ANY `reasoning_effort` (`"off"`, `"low"`, `"high"`, `"xhigh"`) strictly raises `ValueError`
     in BOTH `extract_streaming_episode` and `extract_static_jsonl_to_cache` (ZERO non-native headers!)
   - Passing `reasoning_effort=None` works cleanly in 100% native `Qwen3.5-4B` format.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from skydive.cache.extractor import (
    OfflineViTExtractor,
    StreamingEpisodeInput,
    StreamingEvent,
    extract_static_jsonl_to_cache,
)
from skydive.cache.packing import ThinkDropTransform
from skydive.cache.schema import IMAGE_TOKEN_ID, S3_FORK_LOSS_WEIGHT, VIDEO_TOKEN_ID, CacheShardReader
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.effort import SUPPORTED_REASONING_EFFORTS, format_effort_system_header
from skydive.protocol.tokens import (
    PROTOCOL_TOKENS,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)

QWEN4_DIR = Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints")) / "models" / "Qwen4-35B-A3B-FP8"


class _ToyTokenizer:
    """Minimal deterministic tokenizer supporting special tokens for fast CPU tests."""

    def __init__(self) -> None:
        self._special: dict[str, int] = {
            "<|im_start|>": 248045,
            "<|im_end|>": 248044,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<think>": 248068,
            "</think>": 248069,
            "<|tool_call|>": 248058,
            "<|/tool_call|>": 248059,
        }
        for idx, ptok in enumerate(PROTOCOL_TOKENS):
            self._special[ptok] = 248077 + idx
        self._rev: dict[int, str] = {v: k for k, v in self._special.items()}
        self._next_id = 1000
        self._word_to_id: dict[str, int] = {"\n": 198, "\n\n": 271}
        self._rev[198] = "\n"
        self._rev[271] = "\n\n"
        self.vocab_size = 248077 + len(PROTOCOL_TOKENS)
        self.pad_token_id = 151643

    def __len__(self) -> int:
        return self.vocab_size

    def convert_tokens_to_ids(self, token: str) -> int:
        if token in self._special:
            return self._special[token]
        return -1

    def get_vocab(self) -> dict[str, int]:
        out = dict(self._special)
        out.update(self._word_to_id)
        return out

    def add_special_tokens(self, mapping: dict[str, Any]) -> int:
        return 0

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs: Any) -> list[int]:
        if not text:
            return []
        allow_special = not bool(kwargs.get("split_special_tokens", False))
        ids: list[int] = []
        i = 0
        n = len(text)
        specials = sorted(self._special.keys(), key=len, reverse=True) if allow_special else []
        while i < n:
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._special[sp])
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            if text.startswith("\n\n", i):
                ids.append(271)
                i += 2
                continue
            if text[i] == "\n":
                ids.append(198)
                i += 1
                continue
            j = i + 1
            while j < n and text[j] not in ("\n", "<"):
                j += 1
            chunk = text[i:j]
            if chunk not in self._word_to_id:
                self._word_to_id[chunk] = self._next_id
                self._rev[self._next_id] = chunk
                self._next_id += 1
            ids.append(self._word_to_id[chunk])
            i = j
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._rev.get(int(t), f"<{t}>") for t in ids)


class _DummyVisual(torch.nn.Module):
    def __init__(self, d_llm: int = 16) -> None:
        super().__init__()
        self.d_llm = d_llm
        self.register_buffer("_dummy", torch.zeros(1, dtype=torch.bfloat16))

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        out_chunks = []
        for t, h, w in grid_thw.tolist():
            n_merged = (int(t) // 2 if int(t) >= 2 else int(t)) * (int(h) // 2) * (int(w) // 2)
            out_chunks.append(torch.ones((n_merged, self.d_llm), dtype=torch.bfloat16))
        return torch.cat(out_chunks, dim=0)


def _make_extractor(model_id: str = "Qwen/Qwen4-35B-A3B", d_llm: int = 16) -> OfflineViTExtractor:
    tok = _ToyTokenizer()
    vit = FrozenStaticPairViT(visual_module=_DummyVisual(d_llm=d_llm), model_id=model_id)
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    return OfflineViTExtractor(vit, tok, protocol_tokens=ptok, preset="low_res")


@pytest.mark.parametrize("effort", SUPPORTED_REASONING_EFFORTS)
def test_qwen4_streaming_extractor_effort_header_loss_mask_and_wait_invariant(effort: str) -> None:
    ext = _make_extractor(model_id="Qwen/Qwen4-35B-A3B")
    frame0 = np.full((64, 128, 3), 80, dtype=np.uint8)
    frame1 = np.full((64, 128, 3), 200, dtype=np.uint8)

    ep = StreamingEpisodeInput(
        sample_id=f"ep_qwen4_{effort}",
        bucket="bucket1_farm",
        scenario_type="regular_s2",
        frames=[frame0, frame1],
        frame_timestamps_sec=[0.0, 0.5],
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="You are Skydive."),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Click Submit."),
            StreamingEvent(kind="model_output", timestamp_sec=0.1, text="<|wait|>", supervised=True),
            StreamingEvent(kind="model_think", timestamp_sec=0.2, text="", supervised=True, step_idx=0),
            StreamingEvent(kind="model_output", timestamp_sec=0.2, text="<|act|>click<|/act|>", supervised=True),
            StreamingEvent(kind="action_ack", timestamp_sec=0.25, ack_id=1, ack_status="dispatched"),
            StreamingEvent(
                kind="model_think",
                timestamp_sec=0.6,
                text="Verify Submit button is active.",
                supervised=True,
                is_s3_fork_start=True,
                step_idx=1,
            ),
            StreamingEvent(kind="model_output", timestamp_sec=0.6, text="<|sleep|>", supervised=True),
        ],
        reasoning_effort=effort,  # type: ignore[arg-type]
        model_family="qwen4",
    )

    if effort == "off":
        # Native Qwen4 `effort="off"` strictly forbids non-empty `<think>` reasoning!
        with pytest.raises(ValueError, match="effort='off' episode cannot emit non-empty <think>"):
            ext.extract_streaming_episode(ep)
        ep.events[6] = StreamingEvent(
            kind="model_think",
            timestamp_sec=0.6,
            text="",
            supervised=True,
            step_idx=1,
        )

    sample, _ = ext.extract_streaming_episode(ep)
    decoded = ext.tokenizer.decode(sample.input_ids.tolist())

    # 1. Token-0 leading effort system header
    expected_hdr = format_effort_system_header(effort)  # type: ignore[arg-type]
    assert decoded.startswith(expected_hdr)
    hdr_len = len(ext.tokenizer.encode(expected_hdr, add_special_tokens=False))
    assert float(sample.loss_weights[:hdr_len].sum().item()) == 0.0

    # 2. Metadata recorded and strictly shielded from ThinkDropTransform
    assert sample.meta.extra["reasoning_effort"] == effort
    assert sample.meta.extra["model_family"] == "qwen4"
    td = ThinkDropTransform(drop_prob=1.0, seed=42)
    dropped = td(sample)
    assert torch.equal(dropped.input_ids, sample.input_ids)

    # 3. Empty think span (step 0): P0-11 streaming_decision=True makes <think> AND </think> trainable (1.0)
    #    because live streaming runner does NOT prefill <think>!
    sp0 = sample.meta.think_spans[0]
    span0_ids = sample.input_ids[sp0.start : sp0.end].tolist()
    span0_w = sample.loss_weights[sp0.start : sp0.end].tolist()
    assert span0_w[0] == 1.0, f"P0-11 streaming <think> open must be trainable (1.0), got {span0_w}"
    assert span0_w[-1] == 1.0, f"P0-11 streaming </think> close must be trainable (1.0), got {span0_w}"
    assert ext.tokenizer.decode(span0_ids) == f"{THINK_START_TOKEN}{THINK_END_TOKEN}"

    # 4. Step 1: non-empty S3 fork under low/high/xhigh vs empty `<think></think>` under off
    sp1 = sample.meta.think_spans[1]
    span1_w = sample.loss_weights[sp1.start : sp1.end].tolist()
    assert span1_w[0] == 1.0
    if effort == "off":
        assert sample.meta.is_s3_fork is False
        assert sample.meta.s3_fork_token_indices == []
        assert ext.tokenizer.decode(sample.input_ids[sp1.start : sp1.end].tolist()) == f"{THINK_START_TOKEN}{THINK_END_TOKEN}"
    else:
        assert sample.meta.is_s3_fork is True
        assert len(sample.meta.s3_fork_token_indices) == 1
        fork_idx = sample.meta.s3_fork_token_indices[0]
        assert sp1.start < fork_idx < sp1.end
        assert abs(float(sample.loss_weights[fork_idx].item()) - S3_FORK_LOSS_WEIGHT) < 1e-5

    # 5. <|wait|> and <|sleep|> are NOT wrapped in <think>
    assert "<think><|wait|>" not in decoded and "<think>\n\n</think><|wait|>" not in decoded
    assert "<think><|sleep|>" not in decoded


@pytest.mark.parametrize("effort", SUPPORTED_REASONING_EFFORTS)
def test_qwen35_forbids_non_native_reasoning_effort(tmp_path: Path, effort: str) -> None:
    ext = _make_extractor(model_id="Qwen/Qwen3.5-4B")
    frame0 = np.full((64, 128, 3), 80, dtype=np.uint8)
    ep = StreamingEpisodeInput(
        sample_id=f"ep_q35_bad_{effort}",
        bucket="bucket1_farm",
        scenario_type="regular_s2",
        frames=[frame0],
        frame_timestamps_sec=[0.0],
        events=[
            StreamingEvent(kind="system_prefix", timestamp_sec=0.0, text="You are Skydive."),
            StreamingEvent(kind="user_input", timestamp_sec=0.0, text="Click Submit."),
            StreamingEvent(kind="model_output", timestamp_sec=0.1, text="<|act|>click<|/act|>", supervised=True),
        ],
        reasoning_effort=effort,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="Non-native reasoning_effort"):
        ext.extract_streaming_episode(ep)

    img_path = tmp_path / "sample.png"
    Image.fromarray(frame0).save(img_path)
    jsonl_path = tmp_path / "static_bad.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "id": f"st_bad_{effort}",
                "image_path": "sample.png",
                "resized_width": 128,
                "resized_height": 64,
                "reasoning_effort": effort,
                "messages": [
                    {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nClick."},
                    {"role": "assistant", "content": "<|act|>click<|/act|>"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-native reasoning_effort"):
        extract_static_jsonl_to_cache(
            jsonl_path,
            extractor=ext,
            cache_root=tmp_path / "cache_bad",
            bucket="tier_b_deep_think_desktop",
            images_root=tmp_path,
        )


def test_qwen35_native_without_effort_succeeds_cleanly(tmp_path: Path) -> None:
    ext = _make_extractor(model_id="Qwen/Qwen3.5-4B")
    frame0 = np.full((64, 128, 3), 80, dtype=np.uint8)
    img_path = tmp_path / "sample.png"
    Image.fromarray(frame0).save(img_path)
    jsonl_path = tmp_path / "static_q35_native.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "id": "st_q35_native",
                "image_path": "sample.png",
                "resized_width": 128,
                "resized_height": 64,
                "messages": [
                    {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nClick Save."},
                    {"role": "assistant", "content": "<think>\nLocate Save icon.\n</think>\n\n<|act|>click<|/act|>"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _, out_dir = extract_static_jsonl_to_cache(
        jsonl_path,
        extractor=ext,
        cache_root=tmp_path / "cache_q35",
        bucket="tier_b_deep_think_desktop",
        images_root=tmp_path,
    )
    reader = CacheShardReader(out_dir, allow_research_only=False)
    sample = reader[0]
    decoded = ext.tokenizer.decode(sample.input_ids.tolist())
    assert "Reasoning effort is set to" not in decoded
    assert "reasoning_effort" not in sample.meta.extra


@pytest.mark.parametrize("effort", SUPPORTED_REASONING_EFFORTS)
def test_static_jsonl_effort_qwen4_exact_parity(tmp_path: Path, effort: str) -> None:
    if not (QWEN4_DIR / "encoding_qwen4.py").is_file():
        pytest.skip("Local Qwen4-35B-A3B-FP8 weights not available")

    from transformers import AutoTokenizer

    sys.path.insert(0, str(QWEN4_DIR))
    try:
        from encoding_qwen4 import Qwen4ChatEncoder, IGNORE_INDEX  # type: ignore
    finally:
        if str(QWEN4_DIR) in sys.path:
            sys.path.remove(str(QWEN4_DIR))

    tok = AutoTokenizer.from_pretrained(str(QWEN4_DIR), trust_remote_code=True)
    enc = Qwen4ChatEncoder(tok)

    img_path = tmp_path / "sample.png"
    Image.fromarray(np.full((64, 128, 3), 120, dtype=np.uint8)).save(img_path)

    reasoning_val = "" if effort == "off" else "Check visible toolbar buttons before clicking."
    assistant_body = "Click the Save icon."
    jsonl_path = tmp_path / "static_effort.jsonl"
    rec = {
        "id": f"st_{effort}",
        "image_path": "sample.png",
        "resized_width": 128,
        "resized_height": 64,
        "reasoning_effort": effort,
        "messages": [
            {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\nSave the file."},
            {"role": "assistant", "reasoning_content": reasoning_val, "content": assistant_body},
        ],
    }
    jsonl_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    vit = FrozenStaticPairViT(visual_module=_DummyVisual(d_llm=16), model_id="Qwen/Qwen4-35B-A3B")
    ptok = bind_protocol_tokens(tok, model_vocab_size=248320)
    ext = OfflineViTExtractor(vit, tok, protocol_tokens=ptok, preset="low_res")

    _, out_dir = extract_static_jsonl_to_cache(
        jsonl_path,
        extractor=ext,
        cache_root=tmp_path / "cache",
        bucket="tier_b_deep_think_desktop",
        images_root=tmp_path,
        model_family="qwen4",
    )
    reader = CacheShardReader(out_dir, allow_research_only=False)
    sample = reader[0]

    # Compare assistant-turn + leading-system token IDs and loss mask directly against Qwen4ChatEncoder
    ref_ids, ref_labels = enc.render_tokens_and_labels(
        [
            {"role": "user", "content": "Save the file."},
            {"role": "assistant", "reasoning_content": reasoning_val, "content": assistant_body},
        ],
        reasoning_effort=effort,
    )

    # 1. Exact leading effort system header token-for-token
    hdr_ids = tok.encode(format_effort_system_header(effort), add_special_tokens=False)  # type: ignore[arg-type]
    assert sample.input_ids[: len(hdr_ids)].tolist() == hdr_ids == ref_ids[: len(hdr_ids)]
    assert float(sample.loss_weights[: len(hdr_ids)].sum().item()) == 0.0

    # 2. Exact assistant-turn token-ID & loss-mask parity vs Qwen4ChatEncoder
    asst_hdr = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _find_subseq(seq: list[int], sub: list[int]) -> int:
        for idx in range(len(seq) - len(sub) + 1):
            if seq[idx : idx + len(sub)] == sub:
                return idx
        raise AssertionError("Subsequence not found")

    s_ids = sample.input_ids.tolist()
    s_asst_idx = _find_subseq(s_ids, asst_hdr)
    r_asst_idx = _find_subseq(ref_ids, asst_hdr)

    assert s_ids[s_asst_idx:] == ref_ids[r_asst_idx:]
    expected_w = [0.0 if lbl == IGNORE_INDEX else 1.0 for lbl in ref_labels[r_asst_idx:]]
    assert sample.loss_weights[s_asst_idx:].tolist() == expected_w
    assert sample.meta.extra["reasoning_effort"] == effort
    assert sample.meta.extra["model_family"] == "qwen4"
    assert int((sample.input_ids == IMAGE_TOKEN_ID).sum().item()) > 0
    assert int((sample.input_ids == VIDEO_TOKEN_ID).sum().item()) == 0
