"""Zero-GPU standalone Hugging Face / ModelScope checkpoint export & verification pipeline.

Combines trained SkyDuplex language-model weights with bit-exact frozen `visual.*` tensors from
the base model using streaming `safe_open` reads (no GPU required, bounded RAM <= 1 shard), writes
standard sharded safetensors + `model.safetensors.index.json`, fixes `config.json`,
`generation_config.json`, `tokenizer_config.json`, `chat_template.jinja`, processor configs,
and `skyduplex_config.json`, and verifies zero missing/unexpected/mismatched keys.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch

from skydive.model_loader import (
    SKYDUPLEX_CONFIG_FILENAME,
    SkyDuplexMetadata,
    _build_from_pretrained_kwargs,
    _default_gate_config,
    _load_tokenizer,
    _strip_visual_prefix,
    checkpoint_has_visual_weights,
    infer_clean_base_model_id,
)
from skydive.perception.gate import detect_checkpoint_corner_anchors
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.tokens import PROTOCOL_TOKENS, bind_protocol_tokens

_SHARD_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$")
_UNIX_ABS_PATH_RE = re.compile(r"^/[A-Za-z0-9._-]+/")
_REL_LOCAL_PATH_PREFIXES = ("~/", "./", "../")
_WINDOWS_PATH_RE = re.compile(r"^[A-Za-z]:\\")
_FORBIDDEN_TOKENIZER_CONFIG_KEYS = frozenset(
    {"is_local", "local_files_only", "name_or_path", "_name_or_path"}
)

_PROCESSOR_FILES: Tuple[str, ...] = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "chat_template.json",
)

_TOKENIZER_FILES: Tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tiktoken.model",
)

_QWEN4_EXTRA_FILES: Tuple[str, ...] = (
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "qwen4_detector.py",
    "processor_config.json",
    "tiktoken.model",
)


def parse_shard_size_bytes(max_shard_size: str | int) -> int:
    """Parse a human-readable shard size string (e.g. `'5GB'`, `'4GiB'`, `'512MB'`) to bytes."""
    if isinstance(max_shard_size, int):
        if max_shard_size <= 0:
            raise ValueError(f"max_shard_size must be positive, got {max_shard_size}")
        return max_shard_size
    m = _SHARD_SIZE_RE.match(str(max_shard_size))
    if m is None:
        raise ValueError(f"Invalid max_shard_size={max_shard_size!r}")
    val = float(m.group(1))
    unit = m.group(2).lower()
    multipliers = {
        "": 1,
        "b": 1,
        "kb": 10**3,
        "kib": 1024,
        "mb": 10**6,
        "mib": 1024**2,
        "gb": 10**9,
        "gib": 1024**3,
        "tb": 10**12,
        "tib": 1024**4,
    }
    if unit not in multipliers:
        raise ValueError(f"Unknown shard size unit {m.group(2)!r} in {max_shard_size!r}")
    nbytes = int(val * multipliers[unit])
    if nbytes <= 0:
        raise ValueError(f"max_shard_size must be positive, got {max_shard_size!r}")
    return nbytes


def _read_safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    """Read `(data_section_offset, header_dict)` directly from a `.safetensors` file with zero tensor load."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors metadata in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + int(header_len), header


def _list_checkpoint_tensors(ckpt_dir: Path) -> Dict[str, Tuple[Path, str, List[int], int, int]]:
    """Return `{tensor_key: (shard_path, dtype_str, shape, byte_offset, byte_len)}` for a checkpoint dir."""
    tensors: Dict[str, Tuple[Path, str, List[int], int, int]] = {}
    idx_file = ckpt_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        weight_map: Dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        shard_paths = [ckpt_dir / s for s in shard_names]
    else:
        single = ckpt_dir / "model.safetensors"
        if single.is_file():
            shard_paths = [single]
        else:
            shard_paths = sorted(
                p for p in ckpt_dir.glob("*.safetensors") if p.name != "adapter_model.safetensors"
            )

    for shard_path in shard_paths:
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
        data_offset, header = _read_safetensors_header(shard_path)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            tensors[key] = (
                shard_path,
                str(meta["dtype"]),
                [int(d) for d in meta["shape"]],
                data_offset + start,
                end - start,
            )
    return tensors


def _sha256_file_slice(path: Path, offset: int, length: int, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute SHA-256 of an exact raw tensor byte slice without deserializing into PyTorch."""
    h = hashlib.sha256()
    remaining = length
    with open(path, "rb") as f:
        f.seek(offset)
        while remaining > 0:
            buf = f.read(min(chunk_size, remaining))
            if not buf:
                raise IOError(f"Unexpected EOF reading {path} at offset {offset}")
            h.update(buf)
            remaining -= len(buf)
    return h.hexdigest()


def _detect_model_family(sft_dir: Path, base_dir: Path) -> ModelFamily:
    for d in (sft_dir, base_dir):
        if (d / "tokenization_qwen4.py").is_file() or (d / "encoding_qwen4.py").is_file():
            return "qwen4"
        cfg_file = d / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                mtype = str(cfg.get("model_type", "")).lower()
                archs = " ".join(str(a) for a in (cfg.get("architectures") or [])).lower()
                if "qwen4" in mtype or "qwen4" in archs:
                    return "qwen4"
            except Exception:
                pass
        if "qwen4" in d.name.lower():
            return "qwen4"
    return "qwen3_5"


def _extract_protocol_tokens_from_dir(ckpt_dir: Path) -> Dict[str, int]:
    """Extract bound protocol token IDs from tokenizer JSON files (with `AutoTokenizer` fallback)."""
    found: Dict[str, int] = {}

    tok_json = ckpt_dir / "tokenizer.json"
    if tok_json.is_file():
        try:
            data = json.loads(tok_json.read_text(encoding="utf-8"))
            for item in data.get("added_tokens") or []:
                content = item.get("content")
                if content in PROTOCOL_TOKENS and "id" in item:
                    found[str(content)] = int(item["id"])
            vocab = (data.get("model") or {}).get("vocab") or {}
            if isinstance(vocab, dict):
                for tok in PROTOCOL_TOKENS:
                    if tok not in found and tok in vocab:
                        found[tok] = int(vocab[tok])
        except Exception:
            pass

    if len(found) < len(PROTOCOL_TOKENS):
        tok_cfg = ckpt_dir / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                data = json.loads(tok_cfg.read_text(encoding="utf-8"))
                dec = data.get("added_tokens_decoder") or {}
                if isinstance(dec, dict):
                    for tid_str, meta in dec.items():
                        content = meta.get("content") if isinstance(meta, dict) else None
                        if content in PROTOCOL_TOKENS:
                            found[str(content)] = int(tid_str)
            except Exception:
                pass

    if len(found) < len(PROTOCOL_TOKENS):
        added_file = ckpt_dir / "added_tokens.json"
        if added_file.is_file():
            try:
                data = json.loads(added_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for tok in PROTOCOL_TOKENS:
                        if tok not in found and tok in data:
                            found[tok] = int(data[tok])
            except Exception:
                pass

    if len(found) < len(PROTOCOL_TOKENS):
        try:
            tok = _load_tokenizer(ckpt_dir, local_files_only=True, trust_remote_code=True)
            pt = bind_protocol_tokens(tok)
            return dict(pt.token_to_id)
        except Exception:
            pass

    # Return in canonical PROTOCOL_TOKENS order
    return {tok: found[tok] for tok in PROTOCOL_TOKENS if tok in found}


def _inspect_source_effort(sft_dir: Path, model_family: ModelFamily) -> Tuple[bool, Optional[ReasoningEffort], str]:
    """Detect native `reasoning_effort` settings for the source checkpoint.

    Strict native-only rule: `qwen3_5` never uses non-native `reasoning_effort` headers and
    always resolves to `(False, None, "qwen3_5_native")`. Only `qwen4` supports native effort levels.
    """
    if model_family != "qwen4":
        return False, None, "qwen3_5_native"

    sd_cfg = sft_dir / SKYDUPLEX_CONFIG_FILENAME
    if sd_cfg.is_file():
        try:
            meta = SkyDuplexMetadata.from_dict(json.loads(sd_cfg.read_text(encoding="utf-8")))
            if meta.default_reasoning_effort is not None:
                return True, meta.default_reasoning_effort, "skyduplex_config.json"
            return False, None, "skyduplex_config.json"
        except Exception:
            pass

    for sft_cfg_path in (sft_dir / "sft_config.json", sft_dir.parent / "sft_config.json"):
        if not sft_cfg_path.is_file():
            continue
        try:
            sft_cfg = json.loads(sft_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(sft_cfg, dict):
            continue
        explicit_val = sft_cfg.get("default_reasoning_effort") or sft_cfg.get("reasoning_effort")
        if isinstance(explicit_val, str) and explicit_val.strip():
            eff = normalize_reasoning_effort(explicit_val.strip())
            return True, eff, str(sft_cfg_path.name)

    return True, "high", "qwen4_native"


def inspect_source_checkpoint(
    sft_checkpoint: str | Path,
    base_model: str | Path,
) -> Dict[str, Any]:
    """Inspect a source SFT checkpoint & base model to adapt export settings automatically."""
    sft_dir = Path(sft_checkpoint)
    base_dir = Path(base_model)
    if not sft_dir.is_dir():
        raise FileNotFoundError(f"SFT checkpoint directory does not exist: {sft_dir}")
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base model directory does not exist: {base_dir}")

    is_lora = (sft_dir / "adapter_config.json").is_file()
    model_family = _detect_model_family(sft_dir, base_dir)
    sft_has_visual = False if is_lora else checkpoint_has_visual_weights(sft_dir)
    base_has_visual = checkpoint_has_visual_weights(base_dir)

    sft_tensors = {} if is_lora else _list_checkpoint_tensors(sft_dir)
    base_tensors = _list_checkpoint_tensors(base_dir)

    sft_visual_keys = [k for k in sft_tensors if _strip_visual_prefix(k) is not None]
    sft_lm_keys = [k for k in sft_tensors if _strip_visual_prefix(k) is None]
    base_visual_keys = [k for k in base_tensors if _strip_visual_prefix(k) is not None]
    has_mtp_in_sft = any(k.startswith("mtp.") or ".mtp." in k for k in sft_tensors)

    effort_enabled, inferred_effort, effort_source = _inspect_source_effort(sft_dir, model_family)
    force_corner_anchors = detect_checkpoint_corner_anchors(sft_dir)
    protocol_tokens = _extract_protocol_tokens_from_dir(sft_dir)

    base_cfg_dict: Optional[Dict[str, Any]] = None
    base_cfg_file = base_dir / "config.json"
    if base_cfg_file.is_file():
        try:
            base_cfg_dict = json.loads(base_cfg_file.read_text(encoding="utf-8"))
        except Exception:
            base_cfg_dict = None
    clean_base_model_id = infer_clean_base_model_id(base_dir, base_cfg_dict)

    return {
        "checkpoint_type": "lora" if is_lora else "full",
        "is_lora": is_lora,
        "model_family": model_family,
        "sft_has_visual": sft_has_visual,
        "base_has_visual": base_has_visual,
        "sft_tensor_count": len(sft_tensors),
        "sft_lm_tensor_count": len(sft_lm_keys),
        "sft_visual_tensor_count": len(sft_visual_keys),
        "base_visual_tensor_count": len(base_visual_keys),
        "has_mtp_in_sft": has_mtp_in_sft,
        "force_corner_anchors": force_corner_anchors,
        "effort_enabled_in_source": effort_enabled,
        "inferred_default_reasoning_effort": inferred_effort,
        "effort_detection_source": effort_source,
        "protocol_tokens": protocol_tokens,
        "base_model_id": clean_base_model_id,
    }


def _looks_like_leaked_local_path(value: str) -> bool:
    s = value.strip()
    if not s or "\n" in s:
        return False
    if _UNIX_ABS_PATH_RE.match(s):
        return True
    if any(s.startswith(p) for p in _REL_LOCAL_PATH_PREFIXES):
        return True
    if _WINDOWS_PATH_RE.match(s):
        return True
    return False


def _find_leaked_paths(obj: Any, path_prefix: str = "") -> List[str]:
    leaks: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path_prefix}.{k}" if path_prefix else str(k)
            leaks.extend(_find_leaked_paths(v, sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            leaks.extend(_find_leaked_paths(item, f"{path_prefix}[{idx}]"))
    elif isinstance(obj, str):
        if _looks_like_leaked_local_path(obj):
            leaks.append(f"{path_prefix}={obj!r}")
    return leaks


def _sanitize_nested(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k in _FORBIDDEN_TOKENIZER_CONFIG_KEYS:
                continue
            if isinstance(v, str) and _looks_like_leaked_local_path(v):
                continue
            out[k] = _sanitize_nested(v)
        return out
    if isinstance(obj, list):
        return [
            _sanitize_nested(item)
            for item in obj
            if not (isinstance(item, str) and _looks_like_leaked_local_path(item))
        ]
    return obj


def _sanitize_tokenizer_config(raw: Dict[str, Any], model_family: ModelFamily) -> Dict[str, Any]:
    cleaned = _sanitize_nested(raw)
    assert isinstance(cleaned, dict)
    if model_family == "qwen3_5":
        cleaned.setdefault("eos_token", "<|im_end|>")
        cleaned.setdefault("pad_token", "<|endoftext|>")
    return cleaned


def _plan_shards(
    entries: Sequence[Tuple[str, Path, int]],
    max_shard_bytes: int,
) -> List[List[Tuple[str, Path, int]]]:
    """Partition ordered `(tensor_key, src_path, nbytes)` entries into shards <= `max_shard_bytes`."""
    shards: List[List[Tuple[str, Path, int]]] = []
    current: List[Tuple[str, Path, int]] = []
    current_bytes = 0

    for item in entries:
        _, _, nbytes = item
        if current and current_bytes + nbytes > max_shard_bytes:
            shards.append(current)
            current = [item]
            current_bytes = nbytes
        else:
            current.append(item)
            current_bytes += nbytes

    if current:
        shards.append(current)
    return shards


def _clean_existing_weight_files(out_dir: Path) -> None:
    for p in list(out_dir.glob("model*.safetensors")) + [out_dir / "model.safetensors.index.json"]:
        if p.is_file():
            p.unlink()


def _save_safetensors_shard(
    tensors: Dict[str, torch.Tensor],
    target_path: Path,
    *,
    metadata: Dict[str, str],
    sequential_stage: bool = False,
) -> bool:
    """Save a safetensors shard, falling back to local staging + sequential write on FUSE mounts.

    Returns ``True`` if sequential staging was used so callers can skip direct writes for
    remaining shards targeting the same directory.
    """
    from safetensors.torch import save_file

    def _stage_and_copy() -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            save_file(tensors, str(tmp_path), metadata=metadata)
            with open(tmp_path, "rb") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        finally:
            tmp_path.unlink(missing_ok=True)

    if sequential_stage:
        _stage_and_copy()
        return True

    try:
        save_file(tensors, str(target_path), metadata=metadata)
        return False
    except Exception as exc:
        msg = str(exc)
        if "Operation not supported" not in msg and "os error 95" not in msg:
            raise
        target_path.unlink(missing_ok=True)
        _stage_and_copy()
        return True


def _stream_merge_safetensors(
    sft_dir: Path,
    base_dir: Path,
    out_dir: Path,
    max_shard_bytes: int,
) -> Tuple[Dict[str, str], int, List[str]]:
    """Stream-merge SFT LM tensors + frozen base visual tensors into sharded safetensors + index.json."""
    from safetensors import safe_open

    sft_tensors = _list_checkpoint_tensors(sft_dir)
    base_tensors = _list_checkpoint_tensors(base_dir)

    if not sft_tensors:
        raise FileNotFoundError(f"No safetensors tensors found in SFT checkpoint {sft_dir}")

    # Preserve all trained SFT tensors; attach frozen base visual.* tensors when absent from SFT
    merged_plan: List[Tuple[str, Path, int]] = []
    seen_keys: set[str] = set()

    for key in sorted(sft_tensors.keys()):
        src_path, _, _, _, nbytes = sft_tensors[key]
        merged_plan.append((key, src_path, nbytes))
        seen_keys.add(key)

    sft_has_any_visual = any(_strip_visual_prefix(k) is not None for k in seen_keys)
    if not sft_has_any_visual:
        base_visual_keys = sorted(k for k in base_tensors if _strip_visual_prefix(k) is not None)
        if not base_visual_keys:
            raise ValueError(
                f"Neither SFT checkpoint ({sft_dir}) nor base model ({base_dir}) contains `visual.*` tensors!"
            )
        for key in base_visual_keys:
            if key in seen_keys:
                continue
            src_path, _, _, _, nbytes = base_tensors[key]
            merged_plan.append((key, src_path, nbytes))
            seen_keys.add(key)

    shards = _plan_shards(merged_plan, max_shard_bytes=max_shard_bytes)
    n_shards = len(shards)
    _clean_existing_weight_files(out_dir)

    weight_map: Dict[str, str] = {}
    shard_filenames: List[str] = []
    total_size = 0
    sequential_stage = False

    for shard_idx, shard_entries in enumerate(shards, start=1):
        shard_name = f"model-{shard_idx:05d}-of-{n_shards:05d}.safetensors"
        shard_path = out_dir / shard_name
        shard_filenames.append(shard_name)

        by_src: Dict[Path, List[str]] = {}
        for key, src_path, nbytes in shard_entries:
            by_src.setdefault(src_path, []).append(key)
            weight_map[key] = shard_name
            total_size += nbytes

        shard_tensors: Dict[str, torch.Tensor] = {}
        for src_path, keys in by_src.items():
            with safe_open(str(src_path), framework="pt", device="cpu") as f:
                for key in keys:
                    shard_tensors[key] = f.get_tensor(key)

        sequential_stage = _save_safetensors_shard(
            shard_tensors,
            shard_path,
            metadata={"format": "pt"},
            sequential_stage=sequential_stage,
        )
        del shard_tensors
        gc.collect()

    sorted_weight_map = {k: weight_map[k] for k in sorted(weight_map.keys())}
    index_payload = {
        "metadata": {"total_size": int(total_size)},
        "weight_map": sorted_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return sorted_weight_map, int(total_size), shard_filenames


def _merge_and_save_lora(
    sft_dir: Path,
    base_dir: Path,
    out_dir: Path,
    max_shard_bytes: int,
) -> Tuple[Dict[str, str], int, List[str]]:
    """Merge a LoRA adapter onto CPU base weights and write sharded safetensors + index.json."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    base_cfg_file = base_dir / "config.json"
    if base_cfg_file.is_file():
        bcfg = json.loads(base_cfg_file.read_text(encoding="utf-8"))
        qcfg = bcfg.get("quantization_config") or {}
        if isinstance(qcfg, dict) and str(qcfg.get("quant_method", "")).lower() == "fp8":
            raise ValueError(
                "Cannot merge LoRA weights in-place onto a block-wise FP8 quantized base model. "
                "Provide the unquantized BF16 base model for `--merge-lora`, or pass `--no-merge-lora`."
            )

    load_kwargs = _build_from_pretrained_kwargs(
        AutoModelForImageTextToText.from_pretrained,
        dtype=torch.bfloat16,
        device_map=None,
        revision=None,
        token=None,
        local_files_only=True,
        trust_remote_code=True,
    )
    base_model = AutoModelForImageTextToText.from_pretrained(str(base_dir), **load_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, str(sft_dir), local_files_only=True)
    merged = peft_model.merge_and_unload()
    state_dict = merged.state_dict()

    # Drop unused MTP keys if not present / unneeded
    filtered_keys = sorted(k for k in state_dict.keys() if not (k.startswith("mtp.") or ".mtp." in k))
    entries: List[Tuple[str, Path, int]] = [
        (k, sft_dir, int(state_dict[k].numel() * state_dict[k].element_size()))
        for k in filtered_keys
    ]
    shards = _plan_shards(entries, max_shard_bytes=max_shard_bytes)
    n_shards = len(shards)
    _clean_existing_weight_files(out_dir)

    weight_map: Dict[str, str] = {}
    shard_filenames: List[str] = []
    total_size = 0
    sequential_stage = False
    for shard_idx, shard_entries in enumerate(shards, start=1):
        shard_name = f"model-{shard_idx:05d}-of-{n_shards:05d}.safetensors"
        shard_path = out_dir / shard_name
        shard_filenames.append(shard_name)
        shard_tensors: Dict[str, torch.Tensor] = {}
        for key, _, nbytes in shard_entries:
            shard_tensors[key] = state_dict[key].detach().cpu().contiguous()
            weight_map[key] = shard_name
            total_size += nbytes
        sequential_stage = _save_safetensors_shard(
            shard_tensors,
            shard_path,
            metadata={"format": "pt"},
            sequential_stage=sequential_stage,
        )
        del shard_tensors
        gc.collect()

    sorted_weight_map = {k: weight_map[k] for k in sorted(weight_map.keys())}
    index_payload = {
        "metadata": {"total_size": int(total_size)},
        "weight_map": sorted_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    del merged, peft_model, base_model, state_dict
    return sorted_weight_map, int(total_size), shard_filenames


def _write_clean_config(
    sft_dir: Path,
    base_dir: Path,
    out_dir: Path,
    *,
    has_exported_mtp: bool,
) -> Dict[str, Any]:
    sft_cfg_path = sft_dir / "config.json"
    base_cfg_path = base_dir / "config.json"

    if sft_cfg_path.is_file():
        cfg = json.loads(sft_cfg_path.read_text(encoding="utf-8"))
    elif base_cfg_path.is_file():
        cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"config.json not found in {sft_dir} or {base_dir}")

    # Restore vision_config from base if missing in SFT config
    if "vision_config" not in cfg and base_cfg_path.is_file():
        base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
        if "vision_config" in base_cfg:
            cfg["vision_config"] = base_cfg["vision_config"]

    # Zero out MTP layers when no mtp.* tensors are exported so loading reports zero missing keys
    if not has_exported_mtp:
        for obj in (cfg, cfg.get("text_config")):
            if not isinstance(obj, dict):
                continue
            if "mtp_num_hidden_layers" in obj:
                obj["mtp_num_hidden_layers"] = 0
            if "num_mtp_layers" in obj:
                obj["num_mtp_layers"] = 0
            if "mtp_layer_types" in obj:
                obj["mtp_layer_types"] = []
            mtp_block = obj.get("mtp")
            if isinstance(mtp_block, dict):
                if "num_hidden_layers" in mtp_block:
                    mtp_block["num_hidden_layers"] = 0
                if "layer_types" in mtp_block:
                    mtp_block["layer_types"] = []

    # Strip any local filesystem path leaked in _name_or_path
    for obj in (cfg, cfg.get("text_config"), cfg.get("vision_config")):
        if isinstance(obj, dict):
            nop = obj.get("_name_or_path")
            if isinstance(nop, str) and _looks_like_leaked_local_path(nop):
                obj.pop("_name_or_path", None)

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def _copy_if_present(filename: str, primary_dir: Path, fallback_dir: Path, out_dir: Path) -> bool:
    for src_dir in (primary_dir, fallback_dir):
        src = src_dir / filename
        if src.is_file():
            shutil.copyfile(src, out_dir / filename)
            return True
    return False


def _copy_tree_data_only(src_dir: Path, dst_dir: Path) -> None:
    """Recursively copy file contents without `copystat` (safe on FUSE/OSS mounts)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        target = dst_dir / item.name
        if item.is_dir():
            _copy_tree_data_only(item, target)
        elif item.is_file():
            shutil.copyfile(item, target)


def _write_clean_generation_config(
    sft_dir: Path,
    base_dir: Path,
    out_dir: Path,
    model_family: ModelFamily,
) -> Dict[str, Any]:
    base_gen: Dict[str, Any] = {}
    sft_gen: Dict[str, Any] = {}
    base_path = base_dir / "generation_config.json"
    sft_path = sft_dir / "generation_config.json"
    if base_path.is_file():
        try:
            loaded = json.loads(base_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base_gen = loaded
        except Exception:
            pass
    if sft_path.is_file():
        try:
            loaded = json.loads(sft_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                sft_gen = loaded
        except Exception:
            pass

    # HF Trainer saves a stub `generation_config.json` with `_from_model_config: true` that only
    # copies `model.config.eos_token_id` (scalar 248044), clobbering the base checkpoint's curated
    # `[248046, 248044]` EOS list and sampling defaults. Preserve `base_gen` when `sft_gen` is a stub.
    if sft_gen.get("_from_model_config") and base_gen:
        gen_cfg = dict(base_gen)
        for key in ("use_cache", "bos_token_id", "pad_token_id", "eos_token_id"):
            if key not in gen_cfg and key in sft_gen:
                gen_cfg[key] = sft_gen[key]
    else:
        gen_cfg = dict(base_gen)
        gen_cfg.update(sft_gen)

    gen_cfg.pop("_from_model_config", None)
    if model_family == "qwen3_5":
        gen_cfg["eos_token_id"] = [248046, 248044]
        gen_cfg["pad_token_id"] = 248044
        gen_cfg["bos_token_id"] = 248044
        gen_cfg["use_cache"] = True
    else:
        eos = gen_cfg.get("eos_token_id")
        eos_list = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
        if 248044 in eos_list and 248046 not in eos_list:
            gen_cfg["eos_token_id"] = [248046] + [int(x) for x in eos_list]
        gen_cfg.setdefault("use_cache", True)

    (out_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2) + "\n",
        encoding="utf-8",
    )
    return gen_cfg


def _sync_protocol_tokens_into_tokenizer_compat(
    compat_dir: Path,
    protocol_tokens: Dict[str, int],
    model_family: ModelFamily,
) -> None:
    """Bind SkyDuplex protocol tokens into Qwen4's `tokenizer-compat/` fallback tokenizer files."""
    if not compat_dir.is_dir() or not protocol_tokens:
        return

    tok_json_path = compat_dir / "tokenizer.json"
    if tok_json_path.is_file():
        data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        added = list(data.get("added_tokens") or [])
        existing_ids = {int(item["id"]) for item in added if isinstance(item, dict) and "id" in item}
        existing_contents = {str(item["content"]) for item in added if isinstance(item, dict) and "content" in item}
        for tok, tid in sorted(protocol_tokens.items(), key=lambda kv: int(kv[1])):
            tid_int = int(tid)
            if tid_int in existing_ids or tok in existing_contents:
                continue
            added.append(
                {
                    "id": tid_int,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            )
            existing_ids.add(tid_int)
            existing_contents.add(tok)
        added.sort(key=lambda item: int(item.get("id", 0)) if isinstance(item, dict) else 0)
        data["added_tokens"] = added
        tok_json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    tok_cfg_path = compat_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        raw_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        cleaned_cfg = _sanitize_tokenizer_config(raw_cfg, model_family=model_family)
        decoder = dict(cleaned_cfg.get("added_tokens_decoder") or {})
        for tok, tid in sorted(protocol_tokens.items(), key=lambda kv: int(kv[1])):
            tid_str = str(int(tid))
            if tid_str not in decoder:
                decoder[tid_str] = {
                    "content": tok,
                    "lstrip": False,
                    "normalized": False,
                    "rstrip": False,
                    "single_word": False,
                    "special": True,
                }
        cleaned_cfg["added_tokens_decoder"] = dict(
            sorted(decoder.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0)
        )
        tok_cfg_path.write_text(json.dumps(cleaned_cfg, indent=2) + "\n", encoding="utf-8")


def _render_model_card(
    metadata: SkyDuplexMetadata,
    *,
    model_name: str,
    repo_id: str,
    num_tensors: int,
    num_shards: int,
) -> str:
    base_yaml = f"base_model: {metadata.base_model_id}\n" if metadata.base_model_id else ""
    effort_line = (
        f"`{metadata.default_reasoning_effort}` (Qwen4 native)"
        if metadata.default_reasoning_effort is not None
        else "native `enable_thinking` / adaptive 0-CoT (stock Qwen3.5 format; no non-native effort headers)"
    )
    return (
        "---\n"
        "license: apache-2.0\n"
        f"{base_yaml}"
        "pipeline_tag: image-text-to-text\n"
        "tags:\n"
        "  - skyduplex\n"
        "  - open-skydive\n"
        "  - full-duplex\n"
        "  - gui-agent\n"
        "  - video-streaming\n"
        f"  - {metadata.model_family}\n"
        "---\n\n"
        f"# {model_name}\n\n"
        "Standalone Hugging Face weights for **SkyDuplex** (`open-skydive`) — an open-source, "
        "native full-duplex visual streaming and real-time GUI agent model.\n\n"
        "- **GitHub Repository**: [https://github.com/lose4578/skyduplex](https://github.com/lose4578/skyduplex)\n\n"
        "## Checkpoint Summary\n\n"
        f"- **Model family**: `{metadata.model_family}`\n"
        f"- **Base model**: `{metadata.base_model_id or 'custom'}`\n"
        f"- **Weights**: `{num_tensors}` tensors across `{num_shards}` safetensors shard(s) "
        "(trained LM + bit-exact frozen visual encoder)\n"
        f"- **Thinking format**: {effort_line}\n"
        f"- **Coordinate convention**: `{metadata.coord_config.get('coord_format', '0-1000')}` "
        f"(`{metadata.coord_config.get('coord_order', 'xy')}`)\n\n"
        "## Runtime Notes\n\n"
        "- **Full-Duplex Streaming Runtime**: Native 1×4 sparse 3D M-RoPE, Dual-Key Visual Change Gate, "
        "proactive 5-section KV compaction, and `+16.7ms` Fresh-Frame Guard are implemented in "
        "[`lose4578/skyduplex`](https://github.com/lose4578/skyduplex) (`StatefulSessionRunner` & `skyduplex serve`).\n"
        "- **GGUF / Apple Silicon (`llama.cpp` & Ollama)**: Standard GGUF runners run in compatible "
        "single-turn / non-sparse streaming mode via `skyduplex mac --backend gguf`.\n\n"
        "## Quickstart\n\n"
        "```bash\n"
        "git clone https://github.com/lose4578/skyduplex.git && cd skyduplex\n"
        'pip install -e ".[inference]"\n'
        "```\n\n"
        "```python\n"
        "from skydive import SkyDuplex\n\n"
        f'agent = SkyDuplex.from_pretrained("{repo_id}")\n'
        'res = agent.step_image("screenshot.png", goal="Click the Save button.")\n'
        "print(res.mode, res.action, res.text)\n"
        "```\n\n"
        "```bash\n"
        f'skyduplex image --model "{repo_id}" --image screenshot.png --goal "Click Save."\n'
        f'skyduplex video --model "{repo_id}" --video clip.mp4 --prompt "Alert when the event begins."\n'
        "```\n"
    )


def export_hf_checkpoint(
    sft_checkpoint: str | Path,
    base_model: str | Path,
    output_dir: str | Path,
    *,
    max_shard_size: str | int = "5GB",
    patch_effort_template: Literal["auto", "always", "never"] = "auto",
    default_reasoning_effort: Optional[str] = None,
    force_corner_anchors: Optional[bool] = None,
    base_model_id: Optional[str] = None,
    merge_lora: bool = True,
    write_model_card: bool = False,
    model_name: Optional[str] = None,
    repo_id: Optional[str] = None,
    verify: bool = False,
    verify_load_model: bool = True,
) -> Dict[str, Any]:
    """Export a standalone HF / ModelScope SkyDuplex release checkpoint without requiring a GPU."""
    sft_dir = Path(sft_checkpoint)
    base_dir = Path(base_model)
    out_dir = Path(output_dir)

    if patch_effort_template not in ("auto", "always", "never"):
        raise ValueError(
            f"Unsupported patch_effort_template={patch_effort_template!r}; expected 'auto', 'always', or 'never'"
        )

    info = inspect_source_checkpoint(sft_dir, base_dir)
    model_family: ModelFamily = info["model_family"]
    max_shard_bytes = parse_shard_size_bytes(max_shard_size)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weights
    if info["is_lora"]:
        if merge_lora:
            weight_map, total_size, shard_filenames = _merge_and_save_lora(
                sft_dir, base_dir, out_dir, max_shard_bytes=max_shard_bytes
            )
        else:
            weight_map = {}
            total_size = 0
            shard_filenames = []
            for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
                src = sft_dir / fname
                if src.is_file():
                    shutil.copyfile(src, out_dir / fname)
                    if fname.endswith(".safetensors"):
                        shard_filenames.append(fname)
                        total_size += src.stat().st_size
    else:
        weight_map, total_size, shard_filenames = _stream_merge_safetensors(
            sft_dir, base_dir, out_dir, max_shard_bytes=max_shard_bytes
        )

    # 2. config.json
    has_exported_mtp = any(k.startswith("mtp.") or ".mtp." in k for k in weight_map)
    cfg = _write_clean_config(sft_dir, base_dir, out_dir, has_exported_mtp=has_exported_mtp)

    # 3. Processor & Qwen4 custom code artifacts
    for fname in _PROCESSOR_FILES:
        _copy_if_present(fname, sft_dir, base_dir, out_dir)

    if model_family == "qwen4":
        for fname in _QWEN4_EXTRA_FILES:
            _copy_if_present(fname, sft_dir, base_dir, out_dir)
        # Copy any custom auto_map python modules referenced by config.json
        auto_map = cfg.get("auto_map") or {}
        if isinstance(auto_map, dict):
            for entry in auto_map.values():
                if isinstance(entry, str) and "." in entry:
                    mod_file = entry.split(".", 1)[0] + ".py"
                    _copy_if_present(mod_file, sft_dir, base_dir, out_dir)
        for compat_parent in (sft_dir, base_dir):
            compat_src = compat_parent / "tokenizer-compat"
            if compat_src.is_dir():
                _copy_tree_data_only(compat_src, out_dir / "tokenizer-compat")
                break

    # 4. Tokenizer artifacts + tokenizer_config.json sanitization
    for fname in _TOKENIZER_FILES:
        if fname == "tokenizer_config.json":
            continue
        _copy_if_present(fname, sft_dir, base_dir, out_dir)

    tok_cfg_src = (
        sft_dir / "tokenizer_config.json"
        if (sft_dir / "tokenizer_config.json").is_file()
        else base_dir / "tokenizer_config.json"
    )
    if tok_cfg_src.is_file():
        raw_tok_cfg = json.loads(tok_cfg_src.read_text(encoding="utf-8"))
        sanitized_tok_cfg = _sanitize_tokenizer_config(raw_tok_cfg, model_family=model_family)
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(sanitized_tok_cfg, indent=2) + "\n",
            encoding="utf-8",
        )

    # 5. generation_config.json
    _write_clean_generation_config(sft_dir, base_dir, out_dir, model_family=model_family)

    # 6. chat_template.jinja (STRICT NATIVE-ONLY: preserve stock base/SFT chat_template.jinja untouched!)
    chat_tpl_patched = False
    tpl_src = (
        sft_dir / "chat_template.jinja"
        if (sft_dir / "chat_template.jinja").is_file()
        else base_dir / "chat_template.jinja"
    )
    if tpl_src.is_file():
        if patch_effort_template == "always" and model_family == "qwen3_5":
            raise ValueError(
                "Strict native-only rule: patching Qwen3.5 chat_template.jinja with non-native "
                "reasoning_effort headers is forbidden; keep stock chat_template.jinja."
            )
        shutil.copyfile(tpl_src, out_dir / "chat_template.jinja")

    # 7. skyduplex_config.json (strict native-only default_reasoning_effort)
    effective_effort: Optional[ReasoningEffort]
    if default_reasoning_effort is not None:
        if default_reasoning_effort.strip().lower() in ("none", "null", ""):
            effective_effort = None
        else:
            effective_effort = validate_effort_for_model_family(
                default_reasoning_effort.strip(), model_family
            )
    else:
        effective_effort = validate_effort_for_model_family(
            info["inferred_default_reasoning_effort"], model_family
        )

    clean_base_id = base_model_id if base_model_id is not None else info["base_model_id"]
    protocol_tokens = info["protocol_tokens"] or _extract_protocol_tokens_from_dir(out_dir)
    if model_family == "qwen4" and (out_dir / "tokenizer-compat").is_dir():
        _sync_protocol_tokens_into_tokenizer_compat(
            out_dir / "tokenizer-compat",
            protocol_tokens,
            model_family=model_family,
        )
    effective_corners = (
        bool(info["force_corner_anchors"])
        if force_corner_anchors is None
        else bool(force_corner_anchors)
    )
    gate_cfg = _default_gate_config()
    gate_cfg["force_corner_anchors"] = effective_corners
    metadata = SkyDuplexMetadata(
        schema_version=1,
        model_family=model_family,
        base_model_id=clean_base_id,
        protocol_tokens=protocol_tokens,
        gate_config=gate_cfg,
        default_reasoning_effort=effective_effort,
    )
    (out_dir / SKYDUPLEX_CONFIG_FILENAME).write_text(
        json.dumps(metadata.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    # 8. Optional model card README.md
    if write_model_card:
        card_name = model_name or out_dir.name
        card_repo = repo_id or f"SkyDuplex/{card_name}"
        card_md = _render_model_card(
            metadata,
            model_name=card_name,
            repo_id=card_repo,
            num_tensors=len(weight_map),
            num_shards=len(shard_filenames),
        )
        (out_dir / "README.md").write_text(card_md, encoding="utf-8")

    summary: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "checkpoint_type": info["checkpoint_type"],
        "merged_lora": bool(info["is_lora"] and merge_lora),
        "model_family": model_family,
        "base_model_id": clean_base_id,
        "num_tensors": len(weight_map),
        "num_visual_tensors": sum(1 for k in weight_map if _strip_visual_prefix(k) is not None),
        "num_lm_tensors": sum(1 for k in weight_map if _strip_visual_prefix(k) is None),
        "num_shards": len(shard_filenames),
        "shards": shard_filenames,
        "total_size_bytes": int(total_size),
        "chat_template_patched": chat_tpl_patched,
        "default_reasoning_effort": effective_effort,
        "force_corner_anchors": effective_corners,
        "protocol_tokens": protocol_tokens,
    }

    if verify:
        summary["verification"] = verify_exported_checkpoint(
            out_dir,
            sft_checkpoint=None if info["is_lora"] else sft_dir,
            base_model=None if (info["is_lora"] and not merge_lora) else base_dir,
            check_tensors=not info["is_lora"],
            load_model_check=verify_load_model,
        )

    return summary


def verify_exported_checkpoint(
    output_dir: str | Path,
    *,
    sft_checkpoint: Optional[str | Path] = None,
    base_model: Optional[str | Path] = None,
    check_tensors: bool = True,
    load_model_check: bool = True,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify exported checkpoint completeness, hygiene, bitwise tensor parity, and HF loading."""
    out_dir = Path(output_dir)
    errors: List[str] = []
    checks: Dict[str, Any] = {}

    if not out_dir.is_dir():
        raise FileNotFoundError(f"Exported checkpoint directory does not exist: {out_dir}")

    # 1. skyduplex_config.json
    sd_path = out_dir / SKYDUPLEX_CONFIG_FILENAME
    metadata: Optional[SkyDuplexMetadata] = None
    if not sd_path.is_file():
        errors.append(f"Missing {SKYDUPLEX_CONFIG_FILENAME}")
    else:
        try:
            metadata = SkyDuplexMetadata.from_dict(json.loads(sd_path.read_text(encoding="utf-8")))
            if metadata.base_model_id and _looks_like_leaked_local_path(metadata.base_model_id):
                errors.append(
                    f"{SKYDUPLEX_CONFIG_FILENAME} leaks local path in base_model_id={metadata.base_model_id!r}"
                )
            checks["skyduplex_config"] = "ok"
        except Exception as exc:
            errors.append(f"Failed to parse {SKYDUPLEX_CONFIG_FILENAME}: {exc}")

    model_family: ModelFamily = metadata.model_family if metadata is not None else "qwen3_5"

    # 2. Safetensors index & shard completeness
    exported_tensors: Dict[str, Tuple[Path, str, List[int], int, int]] = {}
    idx_path = out_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = idx_data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                errors.append("model.safetensors.index.json has empty or invalid weight_map")
            else:
                referenced_shards = sorted(set(weight_map.values()))
                missing_shards = [s for s in referenced_shards if not (out_dir / s).is_file()]
                if missing_shards:
                    errors.append(f"Missing shard file(s) referenced by index: {missing_shards}")
                else:
                    exported_tensors = _list_checkpoint_tensors(out_dir)
                    expected_keys = set(weight_map.keys())
                    actual_keys = set(exported_tensors.keys())
                    if expected_keys != actual_keys:
                        missing_k = sorted(expected_keys - actual_keys)[:5]
                        extra_k = sorted(actual_keys - expected_keys)[:5]
                        errors.append(
                            f"Safetensors index/shard key mismatch: missing={missing_k}, extra={extra_k}"
                        )
                    computed_size = sum(v[4] for v in exported_tensors.values())
                    declared_size = int((idx_data.get("metadata") or {}).get("total_size", -1))
                    if declared_size != computed_size:
                        errors.append(
                            f"model.safetensors.index.json total_size={declared_size} != actual {computed_size}"
                        )
                    checks["safetensors_index"] = {
                        "num_tensors": len(exported_tensors),
                        "num_shards": len(referenced_shards),
                        "total_size": computed_size,
                    }
        except Exception as exc:
            errors.append(f"Invalid model.safetensors.index.json: {exc}")
    elif (out_dir / "model.safetensors").is_file():
        exported_tensors = _list_checkpoint_tensors(out_dir)
        checks["safetensors_single"] = {"num_tensors": len(exported_tensors)}
    else:
        errors.append("No safetensors weights found (expected model.safetensors.index.json or model.safetensors)")

    if exported_tensors and not any(_strip_visual_prefix(k) is not None for k in exported_tensors):
        errors.append("Exported weights contain ZERO `visual.*` tensors")

    # 3. Bitwise SHA-256 tensor equality vs SFT and base checkpoints
    if check_tensors and exported_tensors:
        verified_lm = 0
        verified_visual = 0
        if sft_checkpoint is not None:
            sft_tensors = _list_checkpoint_tensors(Path(sft_checkpoint))
            for key, (src_p, src_dt, src_sh, src_off, src_len) in sft_tensors.items():
                if key not in exported_tensors:
                    errors.append(f"Missing SFT tensor in export: {key}")
                    continue
                exp_p, exp_dt, exp_sh, exp_off, exp_len = exported_tensors[key]
                if (src_dt, src_sh, src_len) != (exp_dt, exp_sh, exp_len):
                    errors.append(
                        f"SFT tensor metadata mismatch for {key}: "
                        f"src={(src_dt, src_sh, src_len)} vs exp={(exp_dt, exp_sh, exp_len)}"
                    )
                    continue
                if _sha256_file_slice(src_p, src_off, src_len) != _sha256_file_slice(exp_p, exp_off, exp_len):
                    errors.append(f"Bitwise SHA-256 mismatch for SFT tensor: {key}")
                else:
                    verified_lm += 1

        if base_model is not None:
            base_tensors = _list_checkpoint_tensors(Path(base_model))
            sft_keys = set(_list_checkpoint_tensors(Path(sft_checkpoint)).keys()) if sft_checkpoint is not None else set()
            for key, (src_p, src_dt, src_sh, src_off, src_len) in base_tensors.items():
                if _strip_visual_prefix(key) is None or key in sft_keys:
                    continue
                if key not in exported_tensors:
                    errors.append(f"Missing base visual tensor in export: {key}")
                    continue
                exp_p, exp_dt, exp_sh, exp_off, exp_len = exported_tensors[key]
                if (src_dt, src_sh, src_len) != (exp_dt, exp_sh, exp_len):
                    errors.append(
                        f"Base visual tensor metadata mismatch for {key}: "
                        f"src={(src_dt, src_sh, src_len)} vs exp={(exp_dt, exp_sh, exp_len)}"
                    )
                    continue
                if _sha256_file_slice(src_p, src_off, src_len) != _sha256_file_slice(exp_p, exp_off, exp_len):
                    errors.append(f"Bitwise SHA-256 mismatch for base visual tensor: {key}")
                else:
                    verified_visual += 1

        checks["tensor_parity"] = {
            "verified_sft_tensors": verified_lm,
            "verified_base_visual_tensors": verified_visual,
        }

    # 4. tokenizer_config.json hygiene
    tok_cfg_path = out_dir / "tokenizer_config.json"
    if not tok_cfg_path.is_file():
        errors.append("Missing tokenizer_config.json")
    else:
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            bad_keys = sorted(k for k in _FORBIDDEN_TOKENIZER_CONFIG_KEYS if k in tok_cfg)
            if bad_keys:
                errors.append(f"tokenizer_config.json contains forbidden key(s): {bad_keys}")
            leaks = _find_leaked_paths(tok_cfg)
            if leaks:
                errors.append(f"tokenizer_config.json leaks local path(s): {leaks[:5]}")
            if not bad_keys and not leaks:
                checks["tokenizer_config"] = "ok"
        except Exception as exc:
            errors.append(f"Invalid tokenizer_config.json: {exc}")

    # 5. generation_config.json
    gen_cfg_path = out_dir / "generation_config.json"
    if not gen_cfg_path.is_file():
        errors.append("Missing generation_config.json")
    else:
        try:
            gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            eos = gen_cfg.get("eos_token_id")
            eos_list = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
            if model_family == "qwen3_5":
                if 248046 not in eos_list:
                    errors.append(
                        f"generation_config.json eos_token_id={eos!r} missing 248046 (<|im_end|>)"
                    )
                else:
                    checks["generation_config"] = "ok"
            else:
                if eos is None:
                    errors.append("generation_config.json missing eos_token_id")
                elif 248044 in eos_list and 248046 not in eos_list:
                    errors.append(
                        f"generation_config.json eos_token_id={eos!r} missing 248046 (<|im_end|>)"
                    )
                else:
                    checks["generation_config"] = "ok"
        except Exception as exc:
            errors.append(f"Invalid generation_config.json: {exc}")

    # 6. preprocessor_config.json & config.json
    preproc_path = out_dir / "preprocessor_config.json"
    if not preproc_path.is_file():
        errors.append("Missing preprocessor_config.json")
    else:
        try:
            json.loads(preproc_path.read_text(encoding="utf-8"))
            checks["preprocessor_config"] = "ok"
        except Exception as exc:
            errors.append(f"Invalid preprocessor_config.json: {exc}")

    cfg_path = out_dir / "config.json"
    if not cfg_path.is_file():
        errors.append("Missing config.json")
    else:
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_leaks = _find_leaked_paths(cfg_data)
            if cfg_leaks:
                errors.append(f"config.json leaks local path(s): {cfg_leaks[:5]}")
            else:
                checks["config"] = "ok"
        except Exception as exc:
            errors.append(f"Invalid config.json: {exc}")

    # 7. Optional full HF load check (AutoTokenizer + AutoProcessor + AutoModelForImageTextToText)
    if load_model_check:
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            tok = _load_tokenizer(out_dir, local_files_only=True, trust_remote_code=True)
            checks["tokenizer_load"] = "ok"
            try:
                _ = AutoProcessor.from_pretrained(str(out_dir), local_files_only=True, trust_remote_code=True)
                checks["processor_load"] = "ok"
            except Exception as exc:
                errors.append(f"AutoProcessor.from_pretrained failed: {exc}")

            load_kwargs = _build_from_pretrained_kwargs(
                AutoModelForImageTextToText.from_pretrained,
                dtype=torch.float32,
                device_map=None,
                revision=None,
                token=None,
                local_files_only=True,
                trust_remote_code=True,
                output_loading_info=True,
            )
            res = AutoModelForImageTextToText.from_pretrained(str(out_dir), **load_kwargs)
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                loaded_model, loading_info = res
            else:
                loaded_model, loading_info = res, {}

            missing = list(loading_info.get("missing_keys") or [])
            unexpected = list(loading_info.get("unexpected_keys") or [])
            mismatched = list(loading_info.get("mismatched_keys") or [])
            if missing:
                errors.append(f"Model load reported missing_keys ({len(missing)}): {missing[:5]}")
            if unexpected:
                errors.append(f"Model load reported unexpected_keys ({len(unexpected)}): {unexpected[:5]}")
            if mismatched:
                errors.append(f"Model load reported mismatched_keys ({len(mismatched)}): {mismatched[:5]}")

            # Verify protocol tokens round-trip cleanly without vocab expansion
            try:
                cfg_obj = getattr(loaded_model, "config", None)
                text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
                vsize = int(getattr(text_cfg, "vocab_size", 248320))
                pt = bind_protocol_tokens(tok, model_vocab_size=vsize)
                checks["protocol_tokens"] = dict(pt.token_to_id)
            except Exception as exc:
                errors.append(f"Protocol token verification failed: {exc}")

            if not missing and not unexpected and not mismatched:
                checks["model_load"] = {
                    "missing_keys": 0,
                    "unexpected_keys": 0,
                    "mismatched_keys": 0,
                }
            del loaded_model
        except Exception as exc:
            errors.append(f"HF model/tokenizer load check failed: {exc}")

    report = {
        "output_dir": str(out_dir),
        "passed": len(errors) == 0,
        "errors": errors,
        "checks": checks,
    }
    if errors and strict:
        raise ValueError(
            f"Exported checkpoint verification failed ({len(errors)} error(s)):\n- "
            + "\n- ".join(errors)
        )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-GPU standalone Hugging Face / ModelScope exporter & verifier for SkyDuplex checkpoints."
    )
    parser.add_argument("--sft-checkpoint", type=Path, default=None, help="Source SFT checkpoint directory")
    parser.add_argument("--base-model", type=Path, default=None, help="Base model directory (for frozen visual.*)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output standalone checkpoint directory")
    parser.add_argument("--max-shard-size", default="5GB", help="Max safetensors shard size (default: 5GB)")
    parser.add_argument(
        "--patch-effort-template",
        choices=("auto", "always", "never"),
        default="auto",
        help="Patch chat_template.jinja with Qwen4-compatible reasoning_effort (default: auto)",
    )
    parser.add_argument(
        "--default-reasoning-effort",
        default=None,
        help="Explicit default_reasoning_effort for skyduplex_config.json (off|low|high|xhigh|none; default: auto-detect)",
    )
    parser.add_argument(
        "--base-model-id",
        default=None,
        help="Clean base model repo ID for skyduplex_config.json (e.g. Qwen/Qwen3.5-4B; default: auto-detect)",
    )
    parser.add_argument(
        "--merge-lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge LoRA adapter into standalone weights when adapter_config.json is present (default: true)",
    )
    parser.add_argument(
        "--write-model-card",
        action="store_true",
        help="Generate a clean README.md HF/ModelScope model card in --output-dir",
    )
    parser.add_argument("--model-name", default=None, help="Model title for README.md model card")
    parser.add_argument("--repo-id", default=None, help="Repo ID for quickstart snippets in README.md")
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run post-export verification gate (default: true)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip export and only verify an existing --output-dir",
    )
    parser.add_argument(
        "--skip-load-model-check",
        action="store_true",
        help="Skip AutoModelForImageTextToText.from_pretrained loading check during verification",
    )
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON report")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_only:
        report = verify_exported_checkpoint(
            args.output_dir,
            sft_checkpoint=args.sft_checkpoint,
            base_model=args.base_model,
            check_tensors=(args.sft_checkpoint is not None or args.base_model is not None),
            load_model_check=not args.skip_load_model_check,
        )
    else:
        if args.sft_checkpoint is None or args.base_model is None:
            parser.error("--sft-checkpoint and --base-model are required unless --verify-only is set.")
        report = export_hf_checkpoint(
            args.sft_checkpoint,
            args.base_model,
            args.output_dir,
            max_shard_size=args.max_shard_size,
            patch_effort_template=args.patch_effort_template,
            default_reasoning_effort=args.default_reasoning_effort,
            base_model_id=args.base_model_id,
            merge_lora=args.merge_lora,
            write_model_card=args.write_model_card,
            model_name=args.model_name,
            repo_id=args.repo_id,
            verify=args.verify,
            verify_load_model=not args.skip_load_model_check,
        )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if args.verify_only:
            print(f"[verify] PASSED: {report['output_dir']}")
        else:
            print(
                f"[export] Wrote {report['num_tensors']} tensors "
                f"({report['num_lm_tensors']} LM + {report['num_visual_tensors']} visual) "
                f"across {report['num_shards']} shard(s) to {report['output_dir']} "
                f"(default_reasoning_effort={report['default_reasoning_effort']!r})"
            )
            if "verification" in report:
                print(f"[verify] PASSED: {report['output_dir']}")


if __name__ == "__main__":
    main()
