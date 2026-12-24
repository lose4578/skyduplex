"""Pure-CPU unit tests for `skydive.model_loader`, `skydive.export`, and `batch0_eval` delegation.

Zero GPU and zero network access required: uses tiny synthetic safetensors shards, temporary
directories, and monkeypatched Hugging Face Hub / Transformers helpers.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image
import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn

from skydive.eval.batch0_eval import (
    checkpoint_has_visual_weights as eval_has_visual_weights,
    evaluate_proactive_onset_timing,
    load_eval_model_and_vit,
)
from skydive.export import (
    export_hf_checkpoint,
    inspect_source_checkpoint,
    main as export_main,
    parse_shard_size_bytes,
    verify_exported_checkpoint,
)
from skydive.model_loader import (
    SKYDUPLEX_CONFIG_FILENAME,
    LoadedSkyDuplex,
    SkyDuplexMetadata,
    _attach_visual_weights_from_base,
    checkpoint_has_visual_weights,
    configure_sdpa_for_streaming,
    detect_kernel_backends,
    load_skyduplex_metadata,
    load_skyduplex_model,
    resolve_device_and_dtype,
)
from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
from skydive.protocol.tokens import (
    DEFAULT_QWEN_VOCAB_SIZE,
    IMAGE_TOKEN_ID,
    PROTOCOL_TOKENS,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)

STOCK_QWEN35_CHAT_TEMPLATE = (
    "{%- if not messages %}\n"
    "    {{- raise_exception('No messages provided.') }}\n"
    "{%- endif %}\n"
    "{%- for message in messages %}\n"
    "    {{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- else %}\n"
    "        {{- '<think>\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif %}\n"
)


class _DummyTokenizer:
    """Minimal HF-compatible tokenizer for pure-CPU model_loader & export tests."""

    def __init__(self, chat_template: str | None = None, prebind_protocol: bool = True) -> None:
        self._tok2id: Dict[str, int] = {
            "\n": 198,
            " ": 220,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<think>": 248068,
            "</think>": 248069,
            "<|endoftext|>": 248044,
            "<|im_end|>": 248046,
        }
        self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._len = 248077
        self.additional_special_tokens: List[str] = []
        self.unk_token_id = 0
        self.eos_token_id = 248046
        self.chat_template = chat_template
        if prebind_protocol:
            for idx, tok in enumerate(PROTOCOL_TOKENS):
                tid = 248077 + idx
                self._tok2id[tok] = tid
                self._id2tok[tid] = tok
                self.additional_special_tokens.append(tok)
            self._len = 248077 + len(PROTOCOL_TOKENS)

    def __len__(self) -> int:
        return self._len

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(tid, "")

    def add_special_tokens(self, mapping: Dict[str, List[str]]) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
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
        return [self._tok2id.get(ch, 1000 + ord(ch)) for ch in text]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id2tok.get(int(i), "") for i in ids)


class _DummyVLM(nn.Module):
    """Tiny VLM matching Qwen3.5 `model.model.visual` + `config.text_config.vocab_size` layout."""

    def __init__(self, hidden_size: int = 16, model_type: str = "qwen3_5") -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = MockVisualEncoder(hidden_size=hidden_size)
        self.model.embed = nn.Embedding(64, hidden_size)
        self.config = SimpleNamespace(
            model_type=model_type,
            _name_or_path="",
            text_config=SimpleNamespace(vocab_size=DEFAULT_QWEN_VOCAB_SIZE),
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed


def _build_synthetic_sft_and_base(
    tmp_path: Path,
    *,
    base_dir_name: str = "Qwen3.5-4B",
    sft_effort_in_config: bool = False,
    parent_sft_config: bool = True,
    qwen4: bool = False,
) -> tuple[Path, Path]:
    """Create tiny synthetic dropped-ViT SFT checkpoint + sharded base model on disk."""
    run_dir = tmp_path / "run_sft"
    sft_dir = run_dir / "final"
    base_dir = tmp_path / base_dir_name
    sft_dir.mkdir(parents=True)
    base_dir.mkdir(parents=True)

    # SFT checkpoint: 3 LM tensors, 0 visual tensors, 0 mtp tensors
    torch.manual_seed(7)
    sft_lm_tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(16, dtype=torch.bfloat16),
    }
    save_file(sft_lm_tensors, str(sft_dir / "model.safetensors"), metadata={"format": "pt"})

    # Base model: sharded into shard-1 (LM + mtp) and shard-2 (visual.*)
    base_shard1 = {
        "model.language_model.embed_tokens.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
        "mtp.fc.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    base_shard2 = {
        "model.visual.patch_embed.proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.visual.merger.linear_fc2.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    save_file(base_shard1, str(base_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(base_shard2, str(base_dir / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    base_index = {
        "metadata": {"total_size": 4 * 16 * 16 * 2},
        "weight_map": {
            "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "mtp.fc.weight": "model-00001-of-00002.safetensors",
            "model.visual.patch_embed.proj.weight": "model-00002-of-00002.safetensors",
            "model.visual.merger.linear_fc2.weight": "model-00002-of-00002.safetensors",
        },
    }
    (base_dir / "model.safetensors.index.json").write_text(json.dumps(base_index, indent=2), encoding="utf-8")

    # Configs
    model_type = "qwen4_moe" if qwen4 else "qwen3_5"
    arch = "Qwen4MoeForConditionalGeneration" if qwen4 else "Qwen3_5ForConditionalGeneration"
    cfg = {
        "model_type": model_type,
        "architectures": [arch],
        "tie_word_embeddings": True,
        "mtp_num_hidden_layers": 1,
        "vision_config": {"depth": 2, "hidden_size": 16},
        "text_config": {"vocab_size": DEFAULT_QWEN_VOCAB_SIZE, "hidden_size": 16, "mtp_num_hidden_layers": 1},
        "_name_or_path": "/mnt/local_models/" + base_dir_name,
    }
    (sft_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (base_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Processor files on base only (missing from SFT, matching real sft_runner.py output!)
    (base_dir / "preprocessor_config.json").write_text(
        json.dumps({"processor_class": "Qwen3VLProcessor"}, indent=2), encoding="utf-8"
    )
    (base_dir / "video_preprocessor_config.json").write_text(
        json.dumps({"video_processor_type": "Qwen2VLVideoProcessor"}, indent=2), encoding="utf-8"
    )

    if qwen4:
        for fname in (
            "tokenization_qwen4.py",
            "encoding_qwen4.py",
            "processing_qwen4.py",
            "qwen4_detector.py",
            "processor_config.json",
            "tiktoken.model",
        ):
            (base_dir / fname).write_text(f"# dummy {fname}\n", encoding="utf-8")
        compat = base_dir / "tokenizer-compat"
        compat.mkdir()
        (compat / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
        (base_dir / "generation_config.json").write_text(
            json.dumps({"eos_token_id": [151645, 151643], "pad_token_id": 151643}), encoding="utf-8"
        )
    else:
        # SFT has broken generation_config.json (missing 248046)
        (sft_dir / "generation_config.json").write_text(
            json.dumps({"eos_token_id": 248044, "_from_model_config": True}), encoding="utf-8"
        )
        (sft_dir / "chat_template.jinja").write_text(STOCK_QWEN35_CHAT_TEMPLATE, encoding="utf-8")

    # Tokenizer files on SFT with exact 8 protocol tokens at 248077..248084 + dirty tokenizer_config.json
    added_tokens = [
        {"id": 248077 + i, "content": tok, "special": True}
        for i, tok in enumerate(PROTOCOL_TOKENS)
    ]
    (sft_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "added_tokens": added_tokens, "model": {"vocab": {}}}),
        encoding="utf-8",
    )
    dirty_tok_cfg = {
        "tokenizer_class": "Qwen3_5Tokenizer",
        "is_local": True,
        "local_files_only": True,
        "name_or_path": "/mnt/local_models/sft_run/final",
        "nested": {"leaked_dir": "/home/dev/checkpoints/private"},
        "clean_flag": True,
    }
    (sft_dir / "tokenizer_config.json").write_text(json.dumps(dirty_tok_cfg, indent=2), encoding="utf-8")

    if parent_sft_config:
        (run_dir / "sft_config.json").write_text(
            json.dumps({"stage": "sft_v2", "patch_qwen35_effort_template": sft_effort_in_config}),
            encoding="utf-8",
        )

    return sft_dir, base_dir


def test_skyduplex_metadata_roundtrip_and_defaults() -> None:
    meta = SkyDuplexMetadata()
    assert meta.schema_version == 1
    assert meta.model_family == "qwen3_5"
    assert meta.mrope_mode == "full_canvas"
    assert meta.coord_config == {"coord_format": "0-1000", "coord_order": "xy"}
    assert meta.gate_config["tau_sem_floor"] == pytest.approx(0.0274)
    assert meta.gate_config["keyframe_dirty_ratio"] == pytest.approx(0.25)
    assert meta.gate_config["keyframe_max_dirty_quads"] == 48
    assert meta.gate_config["force_corner_anchors"] is False
    assert meta.default_reasoning_effort is None
    assert meta.modes["gui"]["grid_hw"] is None
    assert meta.modes["gui"]["resolution"] is None
    assert meta.modes["video"]["grid_hw"] is None
    assert meta.modes["video"]["fps"] == 2.0
    assert meta.modes["video"]["max_stale_keyframes"] == 0

    custom = SkyDuplexMetadata(
        model_family="qwen4",
        base_model_id="Qwen/Qwen4-35B-A3B-FP8",
        protocol_tokens={tok: 248077 + i for i, tok in enumerate(PROTOCOL_TOKENS)},
        default_reasoning_effort="low",
    )
    reloaded = SkyDuplexMetadata.from_dict(custom.to_dict())
    assert reloaded == custom

    # Partial modes dict preserves defaults cleanly
    partial = SkyDuplexMetadata.from_dict({"modes": {"gui": {"fps": 15.0}}, "unknown_future_field": 123})
    assert partial.modes["gui"]["fps"] == 15.0
    assert partial.modes["gui"]["grid_hw"] is None
    assert partial.modes["video"]["grid_hw"] is None

    with pytest.raises(ValueError, match="FORBIDDEN"):
        SkyDuplexMetadata.from_dict({"model_family": "qwen3_5", "default_reasoning_effort": "low"})

    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        SkyDuplexMetadata.from_dict({"model_family": "qwen4", "default_reasoning_effort": "turbo"})


def test_load_skyduplex_metadata_local_and_mocked_hf_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    # Local dir: absent -> None; present -> parsed metadata
    local_dir = tmp_path / "ckpt_local"
    local_dir.mkdir()
    assert load_skyduplex_metadata(local_dir) is None

    meta_obj = SkyDuplexMetadata(
        model_family="qwen4",
        base_model_id="Qwen/Qwen4-35B-A3B-FP8",
        default_reasoning_effort="high",
    )
    cfg_file = local_dir / SKYDUPLEX_CONFIG_FILENAME
    cfg_file.write_text(json.dumps(meta_obj.to_dict()), encoding="utf-8")
    loaded_local = load_skyduplex_metadata(local_dir)
    assert loaded_local == meta_obj

    # Nonexistent local path never hits HF hub
    called = False

    def _fail_if_called(**kwargs: Any) -> str:
        nonlocal called
        called = True
        raise AssertionError("Should not query HF Hub for nonexistent absolute path")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fail_if_called)
    assert load_skyduplex_metadata(tmp_path / "does_not_exist") is None
    assert called is False

    # Remote HF repo ID: present
    def _mock_found(repo_id: str, filename: str, **kwargs: Any) -> str:
        assert repo_id == "SkyDuplex/SkyDuplex-4B"
        assert filename == SKYDUPLEX_CONFIG_FILENAME
        return str(cfg_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _mock_found)
    loaded_remote = load_skyduplex_metadata("SkyDuplex/SkyDuplex-4B", revision="v1")
    assert loaded_remote == meta_obj

    # Remote HF repo ID: EntryNotFoundError -> cleanly returns None
    def _mock_missing(repo_id: str, filename: str, **kwargs: Any) -> str:
        raise EntryNotFoundError("not found")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _mock_missing)
    assert load_skyduplex_metadata("SkyDuplex/SkyDuplex-4B") is None


def test_checkpoint_has_visual_weights_local_and_remote_hf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    sft_dir, base_dir = _build_synthetic_sft_and_base(tmp_path)
    assert checkpoint_has_visual_weights(sft_dir) is False
    assert eval_has_visual_weights(sft_dir) is False
    assert checkpoint_has_visual_weights(base_dir) is True
    assert eval_has_visual_weights(base_dir) is True

    # Remote HF repo ID with index.json containing visual.*
    idx_with_vis = base_dir / "model.safetensors.index.json"
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename, **kw: str(idx_with_vis) if filename == "model.safetensors.index.json" else "",
    )
    assert checkpoint_has_visual_weights("SkyDuplex/SkyDuplex-4B") is True

    # Remote HF repo ID with index.json missing visual.*
    idx_no_vis = tmp_path / "no_vis_index.json"
    idx_no_vis.write_text(
        json.dumps({"weight_map": {"model.language_model.norm.weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename, **kw: str(idx_no_vis) if filename == "model.safetensors.index.json" else "",
    )
    assert checkpoint_has_visual_weights("SkyDuplex/Dropped-ViT-4B") is False


def test_resolve_device_and_dtype_and_kernel_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Pure CPU environment
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    dev, dt, dmap = resolve_device_and_dtype("auto", "auto")
    assert dev == torch.device("cpu") and dt == torch.float32 and dmap is None

    dev, dt, dmap = resolve_device_and_dtype("cpu", "bf16")
    assert dev == torch.device("cpu") and dt == torch.bfloat16 and dmap is None

    # 2. Ampere+ CUDA environment (single-GPU auto has device_map=None!)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    dev, dt, dmap = resolve_device_and_dtype("auto", "auto")
    assert dev == torch.device("cuda:0") and dt == torch.bfloat16 and dmap is None

    # Multi-GPU device_map modes
    dev, dt, dmap = resolve_device_and_dtype("auto_map", "auto")
    assert dev == torch.device("cuda:0") and dt == torch.bfloat16 and dmap == "auto"
    dev, dt, dmap = resolve_device_and_dtype("balanced", "fp16")
    assert dev == torch.device("cuda:0") and dt == torch.float16 and dmap == "balanced"

    # 3. Older CUDA (compute cap 7.5, no bf16) -> float16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    dev, dt, dmap = resolve_device_and_dtype("auto", "auto")
    assert dev == torch.device("cuda:0") and dt == torch.float16 and dmap is None

    # 4. MPS environment -> mps + bfloat16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        dev, dt, dmap = resolve_device_and_dtype("auto", "auto")
        assert dev == torch.device("mps") and dt == torch.bfloat16 and dmap is None

    with pytest.raises(ValueError, match="Unsupported dtype"):
        resolve_device_and_dtype("cpu", "int4")

    # 5. configure_sdpa_for_streaming toggles cuDNN off and Flash/MemEfficient on
    calls: List[tuple[str, bool]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "enable_cudnn_sdp", lambda v: calls.append(("cudnn", v)))
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", lambda v: calls.append(("flash", v)))
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", lambda v: calls.append(("mem", v)))
    configure_sdpa_for_streaming()
    assert calls == [("cudnn", False), ("flash", True), ("mem", True)]

    # 6. detect_kernel_backends schema
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    backends = detect_kernel_backends()
    expected_keys = {
        "torch_version",
        "transformers_version",
        "cuda_available",
        "device_name",
        "has_fla",
        "has_causal_conv1d",
        "has_flash_attn",
        "cudnn_sdp_enabled",
        "flash_sdp_enabled",
        "mem_efficient_sdp_enabled",
    }
    assert expected_keys.issubset(backends.keys())
    assert backends["cuda_available"] is False
    assert isinstance(backends["has_fla"], bool)


def test_attach_visual_weights_from_base_streaming_local_and_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    base_dir = tmp_path / "base_sharded"
    base_dir.mkdir()
    ref_vit = MockVisualEncoder(hidden_size=16)
    expected_w = torch.randn_like(ref_vit.proj.weight)

    # Shard 1 has LM tensor; Shard 2 has ONLY model.visual.proj.weight
    save_file({"model.language_model.lm.weight": torch.zeros(4, 4)}, str(base_dir / "shard1.safetensors"))
    save_file({"model.visual.proj.weight": expected_w}, str(base_dir / "shard2.safetensors"))
    idx_path = base_dir / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.lm.weight": "shard1.safetensors",
                    "model.visual.proj.weight": "shard2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    # Local streaming attach
    model = _DummyVLM(hidden_size=16)
    with torch.no_grad():
        model.model.visual.proj.weight.zero_()
    vit = _attach_visual_weights_from_base(model, base_dir, device=torch.device("cpu"), dtype=torch.float32)
    assert isinstance(vit, FrozenStaticPairViT)
    assert torch.equal(model.model.visual.proj.weight, expected_w)
    assert all(not p.requires_grad for p in model.model.visual.parameters())

    # Remote HF repo streaming attach: verifies shard1 (LM) is NEVER downloaded!
    requested_files: List[str] = []

    def _mock_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        requested_files.append(filename)
        if filename == "shard1.safetensors":
            raise AssertionError("Should never download LM-only shard when attaching visual weights!")
        return str(base_dir / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _mock_download)
    model2 = _DummyVLM(hidden_size=16)
    with torch.no_grad():
        model2.model.visual.proj.weight.zero_()
    vit2 = _attach_visual_weights_from_base(
        model2, "Qwen/Qwen3.5-4B", device=torch.device("cpu"), dtype=torch.float32
    )
    assert requested_files == ["model.safetensors.index.json", "shard2.safetensors"]
    assert torch.equal(model2.model.visual.proj.weight, expected_w)
    assert vit2.model_id == "Qwen/Qwen3.5-4B"


def test_load_skyduplex_model_standalone_dropped_vit_and_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers

    # 1. Standalone checkpoint WITHOUT skyduplex_config.json -> infers effort from chat_template
    ckpt_standalone = tmp_path / "standalone"
    ckpt_standalone.mkdir()
    tok_with_effort = _DummyTokenizer(chat_template="...Reasoning effort is set to ...")
    dummy_model = _DummyVLM(hidden_size=16)
    seen_kwargs: Dict[str, Any] = {}

    def _fake_from_pretrained_no_kernels(
        path: str,
        *,
        dtype: Any = None,
        trust_remote_code: bool = True,
        local_files_only: bool = False,
        output_loading_info: bool = False,
    ) -> Any:
        seen_kwargs["called"] = True
        return (dummy_model, {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []})

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok_with_effort)
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_pretrained", _fake_from_pretrained_no_kernels
    )

    loaded = load_skyduplex_model(ckpt_standalone, device="cpu", dtype="fp32")
    assert isinstance(loaded, LoadedSkyDuplex)
    assert seen_kwargs["called"] is True
    assert loaded.metadata.model_family == "qwen3_5"
    assert loaded.metadata.default_reasoning_effort is None  # Strict native-only: Qwen3.5 has no effort header!
    assert len(loaded.metadata.protocol_tokens) == 8
    assert loaded.protocol_tokens.wait_id == 248083

    # Verify batch0_eval.load_eval_model_and_vit delegates and returns exact 4-tuple
    m, t, pt, vit = load_eval_model_and_vit(str(ckpt_standalone), device="cpu")
    assert m is dummy_model and t is tok_with_effort and pt.wait_id == 248083 and isinstance(vit, FrozenStaticPairViT)

    # 2. Dropped-ViT checkpoint (missing_keys contains visual.*)
    base_dir = tmp_path / "Qwen3.5-4B"
    base_dir.mkdir()
    expected_w = torch.randn_like(dummy_model.model.visual.proj.weight)
    save_file({"model.visual.proj.weight": expected_w}, str(base_dir / "model.safetensors"))

    def _fake_dropped_vit(path: str, *, use_kernels: bool = True, **kwargs: Any) -> Any:
        seen_kwargs["use_kernels"] = use_kernels
        m_fresh = _DummyVLM(hidden_size=16)
        with torch.no_grad():
            m_fresh.model.visual.proj.weight.zero_()
        return (m_fresh, {"missing_keys": ["model.visual.proj.weight"]})

    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", _fake_dropped_vit)
    tok_no_effort = _DummyTokenizer(chat_template=STOCK_QWEN35_CHAT_TEMPLATE)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok_no_effort)

    # Missing base_model -> clear actionable error
    with pytest.raises(ValueError, match="missing frozen visual encoder weights"):
        load_skyduplex_model(ckpt_standalone, device="cpu", dtype="fp32")

    # With base_model -> streams visual weights cleanly & passes use_kernels=False
    loaded_attached = load_skyduplex_model(ckpt_standalone, base_model=base_dir, device="cpu", dtype="fp32")
    assert seen_kwargs["use_kernels"] is False
    assert torch.equal(loaded_attached.model.model.visual.proj.weight, expected_w)
    assert loaded_attached.metadata.default_reasoning_effort is None
    assert loaded_attached.metadata.base_model_id == "Qwen/Qwen3.5-4B"


def test_load_skyduplex_model_peft_lora_and_qwen4_xgrammar_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    import peft
    import transformers

    # Create remote adapter_config.json served via hf_hub_download
    adapter_cfg = tmp_path / "adapter_config.json"
    adapter_cfg.write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen4-35B-A3B-FP8"}), encoding="utf-8")

    def _mock_hf_dl(repo_id: str, filename: str, **kwargs: Any) -> str:
        if filename == "adapter_config.json":
            return str(adapter_cfg)
        from huggingface_hub.errors import EntryNotFoundError

        raise EntryNotFoundError(filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _mock_hf_dl)

    # Simulate Qwen4 xgrammar ImportError falling back to subfolder="tokenizer-compat"
    compat_tok = _DummyTokenizer()
    tok_calls: List[Dict[str, Any]] = []

    def _fake_tok_fp(source: str, **kwargs: Any) -> Any:
        tok_calls.append(dict(kwargs))
        if kwargs.get("subfolder") != "tokenizer-compat":
            raise ImportError("No module named 'xgrammar'")
        return compat_tok

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _fake_tok_fp)

    base_model = _DummyVLM(hidden_size=16, model_type="qwen4_moe")
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **kw: base_model
    )

    merged_called = {"value": False}

    class _FakePeft(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.base_model = SimpleNamespace(model=inner)
            self.config = inner.config

        def get_input_embeddings(self) -> nn.Embedding:
            return self.base_model.model.get_input_embeddings()

        def merge_and_unload(self) -> nn.Module:
            merged_called["value"] = True
            return self.base_model.model

    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda base, src, **kw: _FakePeft(base))

    loaded = load_skyduplex_model("SkyDuplex/SkyDuplex-Qwen4-LoRA", device="cpu", dtype="fp32", merge_lora=True)
    assert merged_called["value"] is True
    assert any(c.get("subfolder") == "tokenizer-compat" for c in tok_calls)
    assert loaded.metadata.model_family == "qwen4"
    assert loaded.metadata.default_reasoning_effort == "high"
    assert loaded.model is base_model


def test_export_hf_checkpoint_streaming_merge_and_checkpoint_adaptive_effort(tmp_path: Path) -> None:
    assert parse_shard_size_bytes("5GB") == 5_000_000_000
    assert parse_shard_size_bytes("1KiB") == 1024

    sft_dir, base_dir = _build_synthetic_sft_and_base(
        tmp_path, base_dir_name="Qwen3.5-4B", sft_effort_in_config=False
    )
    info = inspect_source_checkpoint(sft_dir, base_dir)
    assert info["is_lora"] is False
    assert info["model_family"] == "qwen3_5"
    assert info["sft_has_visual"] is False
    assert info["base_has_visual"] is True
    assert info["sft_lm_tensor_count"] == 3
    assert info["base_visual_tensor_count"] == 2
    assert info["inferred_default_reasoning_effort"] is None
    assert info["base_model_id"] == "Qwen/Qwen3.5-4B"
    assert len(info["protocol_tokens"]) == 8

    # Force multi-shard output with max_shard_size=1KB (each 16x16 bf16 tensor is 512 bytes)
    out_dir = tmp_path / "exported_4b"
    summary = export_hf_checkpoint(
        sft_dir,
        base_dir,
        out_dir,
        max_shard_size="1KB",
        write_model_card=True,
        model_name="SkyDuplex-4B",
        repo_id="SkyDuplex/SkyDuplex-4B",
        verify=True,
        verify_load_model=False,
    )
    assert summary["num_tensors"] == 5  # 3 LM + 2 visual, 0 mtp!
    assert summary["num_lm_tensors"] == 3
    assert summary["num_visual_tensors"] == 2
    assert summary["num_shards"] >= 2
    assert summary["chat_template_patched"] is False  # Strict native-only: stock Qwen3.5 template preserved!
    assert summary["default_reasoning_effort"] is None
    assert summary["verification"]["passed"] is True
    assert summary["verification"]["checks"]["tensor_parity"] == {
        "verified_sft_tensors": 3,
        "verified_base_visual_tensors": 2,
    }

    # Verify config.json zeroed mtp_num_hidden_layers, preserved vision_config, scrubbed _name_or_path
    exp_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert exp_cfg["mtp_num_hidden_layers"] == 0
    assert exp_cfg["text_config"]["mtp_num_hidden_layers"] == 0
    assert "vision_config" in exp_cfg
    assert "_name_or_path" not in exp_cfg

    # Verify tokenizer_config.json scrubbed forbidden keys and nested local paths
    exp_tok_cfg = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "is_local" not in exp_tok_cfg
    assert "local_files_only" not in exp_tok_cfg
    assert "name_or_path" not in exp_tok_cfg
    assert exp_tok_cfg["nested"] == {}
    assert exp_tok_cfg["clean_flag"] is True
    assert exp_tok_cfg["eos_token"] == "<|im_end|>"

    # Verify generation_config.json fixed EOS + PAD + BOS + use_cache
    exp_gen = json.loads((out_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert exp_gen["eos_token_id"] == [248046, 248044]
    assert exp_gen["pad_token_id"] == 248044
    assert exp_gen["bos_token_id"] == 248044
    assert exp_gen["use_cache"] is True

    # Verify skyduplex_config.json
    exp_meta = load_skyduplex_metadata(out_dir)
    assert exp_meta is not None
    assert exp_meta.base_model_id == "Qwen/Qwen3.5-4B"
    assert exp_meta.default_reasoning_effort is None
    assert exp_meta.protocol_tokens["<|wait|>"] == 248083

    # Verify stock chat_template.jinja is preserved untouched for Qwen3.5 (strict native-only!)
    tpl = (out_dir / "chat_template.jinja").read_text(encoding="utf-8")
    assert tpl == STOCK_QWEN35_CHAT_TEMPLATE
    assert "Reasoning effort is set to " not in tpl

    # Verify README.md model card has no leaked local paths and links GitHub repo
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "SkyDuplex/SkyDuplex-4B" in readme
    assert "https://github.com/lose4578/skyduplex" in readme
    assert "/mnt/local_models" not in readme and "/home/dev" not in readme

    # Strict native-only guard: Qwen3.5 forbids non-None default_reasoning_effort & patch_chat_template=True
    with pytest.raises(ValueError, match="FORBIDDEN"):
        export_hf_checkpoint(
            sft_dir,
            base_dir,
            tmp_path / "exported_bad_effort",
            default_reasoning_effort="low",
            verify=False,
        )
    with pytest.raises(ValueError, match="forbidden"):
        export_hf_checkpoint(
            sft_dir,
            base_dir,
            tmp_path / "exported_bad_tpl",
            patch_effort_template="always",
            verify=False,
        )

    # Explicit override works cleanly on Qwen4 native models
    sft_q4_ov, base_q4_ov = _build_synthetic_sft_and_base(
        tmp_path / "q4_override", base_dir_name="Qwen4-35B-A3B-FP8", qwen4=True, parent_sft_config=False
    )
    out_q4_ov = tmp_path / "exported_q4_override"
    sum_ov = export_hf_checkpoint(
        sft_q4_ov,
        base_q4_ov,
        out_q4_ov,
        default_reasoning_effort="low",
        verify=True,
        verify_load_model=False,
    )
    assert sum_ov["default_reasoning_effort"] == "low"
    assert load_skyduplex_metadata(out_q4_ov).default_reasoning_effort == "low"


def test_verify_exported_checkpoint_catches_dirty_configs_and_missing_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers

    sft_dir, base_dir = _build_synthetic_sft_and_base(tmp_path)
    out_dir = tmp_path / "exp"
    export_hf_checkpoint(sft_dir, base_dir, out_dir, verify=True, verify_load_model=False)

    # 1. Dirty tokenizer_config.json caught
    tok_cfg_path = out_dir / "tokenizer_config.json"
    orig_tok_cfg = tok_cfg_path.read_text(encoding="utf-8")
    dirty = json.loads(orig_tok_cfg)
    dirty["is_local"] = True
    dirty["local_files_only"] = True
    tok_cfg_path.write_text(json.dumps(dirty), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden key"):
        verify_exported_checkpoint(out_dir, check_tensors=False, load_model_check=False)
    tok_cfg_path.write_text(orig_tok_cfg, encoding="utf-8")

    # 2. Missing 248046 in generation_config.json caught
    gen_path = out_dir / "generation_config.json"
    orig_gen = gen_path.read_text(encoding="utf-8")
    gen_path.write_text(json.dumps({"eos_token_id": 248044}), encoding="utf-8")
    with pytest.raises(ValueError, match="248046"):
        verify_exported_checkpoint(out_dir, check_tensors=False, load_model_check=False)
    gen_path.write_text(orig_gen, encoding="utf-8")

    # 3. Tampered tensor caught by bitwise SHA-256 verification
    idx_data = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    vis_shard_name = idx_data["weight_map"]["model.visual.patch_embed.proj.weight"]
    vis_shard = out_dir / vis_shard_name
    tensors_copy: Dict[str, torch.Tensor] = {}
    with safe_open(str(vis_shard), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors_copy[k] = f.get_tensor(k)
    orig_vis_tensor = tensors_copy["model.visual.patch_embed.proj.weight"].clone()
    tensors_copy["model.visual.patch_embed.proj.weight"] = orig_vis_tensor + 1.0
    save_file(tensors_copy, str(vis_shard), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="Bitwise SHA-256 mismatch"):
        verify_exported_checkpoint(out_dir, sft_checkpoint=sft_dir, base_model=base_dir, load_model_check=False)
    tensors_copy["model.visual.patch_embed.proj.weight"] = orig_vis_tensor
    save_file(tensors_copy, str(vis_shard), metadata={"format": "pt"})

    # 4. load_model_check=True passes on zero missing/unexpected/mismatched keys and fails on missing_keys
    tok = _DummyTokenizer()
    dummy_m = _DummyVLM(hidden_size=16)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *a, **kw: (dummy_m, {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}),
    )
    rep_ok = verify_exported_checkpoint(
        out_dir, sft_checkpoint=sft_dir, base_model=base_dir, load_model_check=True
    )
    assert rep_ok["passed"] is True
    assert rep_ok["checks"]["model_load"]["missing_keys"] == 0

    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *a, **kw: (
            dummy_m,
            {"missing_keys": ["model.visual.patch_embed.proj.weight"], "unexpected_keys": [], "mismatched_keys": []},
        ),
    )
    with pytest.raises(ValueError, match="missing_keys"):
        verify_exported_checkpoint(out_dir, check_tensors=False, load_model_check=True)


def test_export_qwen4_custom_files_and_cli_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sft_q4, base_q4 = _build_synthetic_sft_and_base(
        tmp_path / "q4",
        base_dir_name="Qwen4-35B-A3B-FP8",
        qwen4=True,
        parent_sft_config=False,
    )
    out_q4 = tmp_path / "q4_export"
    export_main(
        [
            "--sft-checkpoint",
            str(sft_q4),
            "--base-model",
            str(base_q4),
            "--output-dir",
            str(out_q4),
            "--skip-load-model-check",
            "--json",
        ]
    )
    captured = json.loads(capsys.readouterr().out)
    assert captured["model_family"] == "qwen4"
    assert captured["base_model_id"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert captured["default_reasoning_effort"] == "high"
    assert captured["verification"]["passed"] is True

    for fname in (
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "processing_qwen4.py",
        "qwen4_detector.py",
        "processor_config.json",
        "tiktoken.model",
    ):
        assert (out_q4 / fname).is_file(), f"Missing Qwen4 artifact: {fname}"
    assert (out_q4 / "tokenizer-compat" / "tokenizer_config.json").is_file()
    gen_q4 = json.loads((out_q4 / "generation_config.json").read_text(encoding="utf-8"))
    assert gen_q4["eos_token_id"] == [151645, 151643]

    # Verify CLI wrapper scripts/export_hf_checkpoint.py --help executes cleanly
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_hf_checkpoint.py"
    proc = subprocess.run([sys.executable, str(script_path), "--help"], capture_output=True, text=True, check=True)
    assert "--sft-checkpoint" in proc.stdout and "--base-model" in proc.stdout


def test_export_qwen4_preserves_eos_zeroes_all_mtp_and_syncs_tokenizer_compat(tmp_path: Path) -> None:
    sft_q4, base_q4 = _build_synthetic_sft_and_base(
        tmp_path / "q4_real",
        base_dir_name="Qwen4-35B-A3B",
        qwen4=True,
        parent_sft_config=False,
    )
    # Mirror real Qwen4-35B-A3B SFT outputs:
    # 1. config.json has Qwen4-specific num_mtp_layers / mtp_layer_types / mtp.num_hidden_layers
    sft_cfg = json.loads((sft_q4 / "config.json").read_text(encoding="utf-8"))
    sft_cfg["text_config"].update(
        {
            "num_mtp_layers": 1,
            "mtp_layer_types": ["indexed_attention"],
            "mtp": {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1},
        }
    )
    (sft_q4 / "config.json").write_text(json.dumps(sft_cfg, indent=2), encoding="utf-8")

    # 2. base has curated [248046, 248044] + sampling params; SFT has HF stub _from_model_config: true with scalar 248044
    (base_q4 / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 248044,
                "do_sample": True,
                "eos_token_id": [248046, 248044],
                "pad_token_id": 248044,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95,
            }
        ),
        encoding="utf-8",
    )
    (sft_q4 / "generation_config.json").write_text(
        json.dumps({"_from_model_config": True, "bos_token_id": 248044, "eos_token_id": 248044}),
        encoding="utf-8",
    )

    # 3. base tokenizer-compat lacks SkyDuplex protocol tokens 248077..248084
    compat_dir = base_q4 / "tokenizer-compat"
    (compat_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "added_tokens": [{"id": 248076, "content": "<|audio_pad|>", "special": True}]}),
        encoding="utf-8",
    )
    (compat_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "TokenizersBackend",
                "is_local": True,
                "added_tokens_decoder": {
                    "248076": {"content": "<|audio_pad|>", "special": True},
                },
            }
        ),
        encoding="utf-8",
    )

    out_q4 = tmp_path / "q4_real_export"
    summary = export_hf_checkpoint(
        sft_q4,
        base_q4,
        out_q4,
        default_reasoning_effort="low",
        verify=True,
        verify_load_model=False,
    )
    assert summary["verification"]["passed"] is True

    # 1. All Qwen4 MTP fields zeroed cleanly
    exp_cfg = json.loads((out_q4 / "config.json").read_text(encoding="utf-8"))
    tc = exp_cfg["text_config"]
    assert tc["mtp_num_hidden_layers"] == 0
    assert tc["num_mtp_layers"] == 0
    assert tc["mtp_layer_types"] == []
    assert tc["mtp"]["num_hidden_layers"] == 0
    assert tc["mtp"]["layer_types"] == []

    # 2. Base curated generation_config preserved (not clobbered by _from_model_config stub)
    exp_gen = json.loads((out_q4 / "generation_config.json").read_text(encoding="utf-8"))
    assert exp_gen["eos_token_id"] == [248046, 248044]
    assert exp_gen["temperature"] == 1.0
    assert exp_gen["top_p"] == 0.95
    assert "_from_model_config" not in exp_gen

    # 3. tokenizer-compat synced with exact protocol tokens 248077..248084 & sanitized
    compat_tj = json.loads((out_q4 / "tokenizer-compat" / "tokenizer.json").read_text(encoding="utf-8"))
    compat_by_id = {int(t["id"]): t["content"] for t in compat_tj["added_tokens"]}
    for idx, tok in enumerate(PROTOCOL_TOKENS):
        assert compat_by_id[248077 + idx] == tok
    compat_tc = json.loads((out_q4 / "tokenizer-compat" / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "is_local" not in compat_tc
    for idx, tok in enumerate(PROTOCOL_TOKENS):
        assert compat_tc["added_tokens_decoder"][str(248077 + idx)]["content"] == tok

    # 4. Verifier rejects Qwen4 248044-only generation_config missing 248046
    (out_q4 / "generation_config.json").write_text(json.dumps({"eos_token_id": 248044}), encoding="utf-8")
    with pytest.raises(ValueError, match="248046"):
        verify_exported_checkpoint(out_q4, check_tensors=False, load_model_check=False)


def test_save_safetensors_shard_falls_back_to_sequential_stage_on_fuse_enotsup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import safetensors.torch as st_torch
    from skydive.export import _save_safetensors_shard

    real_save = st_torch.save_file
    target = tmp_path / "fuse_mount" / "model-00001-of-00002.safetensors"
    target.parent.mkdir(parents=True)
    calls: List[str] = []

    def _flaky_save(tensors: Dict[str, torch.Tensor], filename: str, metadata: Any = None) -> None:
        calls.append(filename)
        if Path(filename).parent == target.parent:
            Path(filename).write_bytes(b"")  # Simulate empty partial file before ENOTSUP
            raise RuntimeError("Error while serializing: I/O error: Operation not supported (os error 95)")
        real_save(tensors, filename, metadata=metadata)

    monkeypatch.setattr(st_torch, "save_file", _flaky_save)

    t = {"w": torch.arange(32, dtype=torch.bfloat16)}
    staged = _save_safetensors_shard(t, target, metadata={"format": "pt"}, sequential_stage=False)
    assert staged is True
    assert len(calls) == 2 and Path(calls[0]) == target and Path(calls[1]).parent != target.parent
    assert not Path(calls[1]).exists()  # Local temp file cleaned up

    with safe_open(str(target), framework="pt", device="cpu") as f:
        assert torch.equal(f.get_tensor("w"), t["w"])

    # Subsequent shard with sequential_stage=True skips direct target attempt completely
    target2 = target.parent / "model-00002-of-00002.safetensors"
    calls.clear()
    staged2 = _save_safetensors_shard(t, target2, metadata={"format": "pt"}, sequential_stage=True)
    assert staged2 is True
    assert len(calls) == 1 and Path(calls[0]).parent != target2.parent
    with safe_open(str(target2), framework="pt", device="cpu") as f:
        assert torch.equal(f.get_tensor("w"), t["w"])


def test_batch0_eval_proactive_onset_uses_smart_resize_low_res() -> None:
    """Verify `evaluate_proactive_onset_timing(grid_hw=None)` uses `smart_resize_128x32(..., preset='low_res')`."""
    tok = _DummyTokenizer()
    pt = bind_protocol_tokens(tok)
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=16), model_id="mock-vit")

    observed_sizes: List[tuple[int, int]] = []
    orig_encode = vit.encode_frame

    def _spy_encode(frame: Any, preset: str = "default", target_size: Any = None) -> torch.Tensor:
        if target_size is not None:
            observed_sizes.append(tuple(target_size))
        return orig_encode(frame, preset=preset, target_size=target_size)

    vit.encode_frame = _spy_encode  # type: ignore[method-assign]

    class _WaitOnlyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(DEFAULT_QWEN_VOCAB_SIZE, 16)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed

        def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> Any:
            logits = torch.full((1, inputs_embeds.shape[1], DEFAULT_QWEN_VOCAB_SIZE), -10.0)
            logits[:, -1, pt.wait_id] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=("c",))

    records = [
        {
            "id": "hd_1080p_neg",
            "sample_role": "wait_only_negative",
            "video_width": 1920,
            "video_height": 1080,
            "reencoded_video_path": "clip.mp4",
            "streaming_events": [{"t_ms": 0, "kind": "user", "text": "Watch stream."}],
        }
    ]
    frames = [
        (0.0, Image.new("RGB", (640, 352), color=(50, 50, 50))),
        (0.5, Image.new("RGB", (640, 352), color=(50, 50, 50))),
    ]
    res = evaluate_proactive_onset_timing(
        _WaitOnlyLM(),
        tok,
        pt,
        vit,
        records,
        grid_hw=None,  # Must resolve via smart_resize_128x32(1920, 1080, preset="low_res") -> (640, 352)
        frame_loader=lambda _p: frames,
    )
    assert res["num_negative_clips"] == 1
    assert observed_sizes and all(sz == (640, 352) for sz in observed_sizes)


def test_load_skyduplex_model_forces_sdpa_for_qwen4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers

    q4_dir = tmp_path / "custom_ckpt_dir"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}),
        encoding="utf-8",
    )
    seen: List[Dict[str, Any]] = []

    def _fake_fp(path: str, **kwargs: Any) -> Any:
        seen.append(dict(kwargs))
        return (_DummyVLM(hidden_size=16, model_type="qwen4_moe"), {"missing_keys": []})

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _DummyTokenizer())
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", _fake_fp)

    loaded_q4 = load_skyduplex_model(q4_dir, device="cpu", dtype="fp32")
    assert loaded_q4.metadata.model_family == "qwen4"
    assert seen[-1].get("attn_implementation") == "sdpa"

    q35_dir = tmp_path / "custom_q35_dir"
    q35_dir.mkdir()
    (q35_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    load_skyduplex_model(q35_dir, device="cpu", dtype="fp32")
    assert "attn_implementation" not in seen[-1]

