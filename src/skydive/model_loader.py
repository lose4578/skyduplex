"""Unified Hugging Face, ModelScope, and local model loader for SkyDuplex.

Handles:
- Standalone HF / ModelScope / local checkpoints (with embedded frozen `visual.*` weights).
- Legacy dropped-ViT SFT checkpoints (streams ONLY `visual.*` tensors directly from `base_model`
  safetensors via `safe_open` with zero double-loading of the base LLM).
- PEFT LoRA adapter checkpoints (local or remote HF repo IDs), with optional `merge_lora=True`.
- Qwen3.5 and Qwen4 (`tokenizer-compat` / `xgrammar` fallback) tokenizers and 8-token protocol
  binding without vocabulary resizing.
- Cross-platform device/dtype resolution (`cuda` / `mps` / `cpu`, single-GPU without requiring
  `accelerate`, optional multi-GPU `auto_map` / `balanced`), `transformers 5.x` `use_kernels=False`
  compatibility, and cuDNN SDPA disabling for low-latency incremental streaming decode.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from skydive.perception.gate import detect_checkpoint_corner_anchors
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.effort import (
    ModelFamily,
    ReasoningEffort,
    infer_model_family,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.tokens import (
    DEFAULT_QWEN_VOCAB_SIZE,
    ProtocolTokens,
    bind_protocol_tokens,
)

SKYDUPLEX_CONFIG_FILENAME: str = "skyduplex_config.json"

DEFAULT_GUI_SYSTEM_PROMPT: str = "You are Skydive, a real-time full-duplex GUI agent."
DEFAULT_VIDEO_SYSTEM_PROMPT: str = (
    "You are Skydive, a real-time full-duplex proactive visual assistant."
)

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _default_coord_config() -> Dict[str, Any]:
    return {"coord_format": "0-1000", "coord_order": "xy"}


def _default_gate_config() -> Dict[str, Any]:
    return {
        "tau_sem_floor": 0.0274,
        "k_sigma": 3.0,
        "k_sigma_lossy": 1.82,
        "keyframe_dirty_ratio": 0.25,
        "keyframe_max_dirty_quads": 48,
        "force_corner_anchors": False,
    }


def _default_modes() -> Dict[str, Dict[str, Any]]:
    return {
        "gui": {
            "grid_hw": None,
            "resolution": None,
            "system_prompt": DEFAULT_GUI_SYSTEM_PROMPT,
            "fps": 30.0,
        },
        "video": {
            "grid_hw": None,
            "resolution": None,
            "system_prompt": DEFAULT_VIDEO_SYSTEM_PROMPT,
            "fps": 2.0,
            "max_stale_keyframes": 0,
            "compact_on_goal_switch_after_stale": 0,
        },
    }


@dataclass
class SkyDuplexMetadata:
    """Companion runtime metadata stored in `skyduplex_config.json`."""

    schema_version: int = 1
    model_family: ModelFamily = "qwen3_5"
    base_model_id: Optional[str] = None
    protocol_tokens: Dict[str, int] = field(default_factory=dict)
    mrope_mode: str = "full_canvas"
    coord_config: Dict[str, Any] = field(default_factory=_default_coord_config)
    gate_config: Dict[str, Any] = field(default_factory=_default_gate_config)
    default_reasoning_effort: Optional[ReasoningEffort] = None
    modes: Dict[str, Dict[str, Any]] = field(default_factory=_default_modes)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata to a clean JSON-compatible dictionary."""
        return {
            "schema_version": int(self.schema_version),
            "model_family": str(self.model_family),
            "base_model_id": self.base_model_id,
            "protocol_tokens": {str(k): int(v) for k, v in self.protocol_tokens.items()},
            "mrope_mode": str(self.mrope_mode),
            "coord_config": deepcopy(self.coord_config),
            "gate_config": deepcopy(self.gate_config),
            "default_reasoning_effort": self.default_reasoning_effort,
            "modes": deepcopy(self.modes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SkyDuplexMetadata":
        """Deserialize metadata from a JSON dictionary with safe default merging."""
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for SkyDuplexMetadata, got {type(data).__name__}")

        raw_family = str(data.get("model_family", "qwen3_5")).lower()
        model_family: ModelFamily = "qwen4" if "qwen4" in raw_family else "qwen3_5"

        coord_cfg = _default_coord_config()
        if isinstance(data.get("coord_config"), dict):
            coord_cfg.update(deepcopy(data["coord_config"]))

        gate_cfg = _default_gate_config()
        if isinstance(data.get("gate_config"), dict):
            gate_cfg.update(deepcopy(data["gate_config"]))

        modes = _default_modes()
        if isinstance(data.get("modes"), dict):
            for mode_name, mode_cfg in data["modes"].items():
                if not isinstance(mode_cfg, dict):
                    continue
                if mode_name in modes:
                    merged = deepcopy(modes[mode_name])
                    merged.update(deepcopy(mode_cfg))
                    modes[mode_name] = merged
                else:
                    modes[str(mode_name)] = deepcopy(mode_cfg)

        raw_effort = data.get("default_reasoning_effort")
        if raw_effort is None or (isinstance(raw_effort, str) and raw_effort.strip().lower() in ("", "none", "null")):
            default_effort: Optional[ReasoningEffort] = None
        else:
            default_effort = validate_effort_for_model_family(str(raw_effort), model_family)

        raw_pt = data.get("protocol_tokens") or {}
        protocol_tokens = {str(k): int(v) for k, v in raw_pt.items()} if isinstance(raw_pt, dict) else {}

        base_id = data.get("base_model_id")
        if base_id is not None:
            base_id = str(base_id)

        return cls(
            schema_version=int(data.get("schema_version", 1)),
            model_family=model_family,
            base_model_id=base_id,
            protocol_tokens=protocol_tokens,
            mrope_mode=str(data.get("mrope_mode", "full_canvas")),
            coord_config=coord_cfg,
            gate_config=gate_cfg,
            default_reasoning_effort=default_effort,
            modes=modes,
        )


@dataclass
class LoadedSkyDuplex:
    """Bundle returned by `load_skyduplex_model()`."""

    model: nn.Module
    tokenizer: Any
    protocol_tokens: ProtocolTokens
    vit: FrozenStaticPairViT
    metadata: SkyDuplexMetadata
    source: str
    device: torch.device
    dtype: torch.dtype


def configure_sdpa_for_streaming() -> None:
    """Disable cuDNN SDPA dynamic-shape plan-rebuild stalls while enabling Flash/MemEfficient SDPA."""
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)


def _mps_is_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and hasattr(mps, "is_available") and mps.is_available())


def detect_kernel_backends() -> Dict[str, Any]:
    """Inspect active PyTorch, Transformers, CUDA/SDPA, and optional linear-attention kernel backends."""
    try:
        import transformers

        transformers_version: Optional[str] = getattr(transformers, "__version__", None)
    except Exception:
        transformers_version = None

    cuda_available = bool(torch.cuda.is_available())
    device_name: Optional[str]
    if cuda_available:
        try:
            device_name = torch.cuda.get_device_name(0)
        except Exception:
            device_name = "cuda"
    elif _mps_is_available():
        device_name = "mps"
    else:
        device_name = "cpu"

    cudnn_sdp_enabled: Optional[bool] = None
    flash_sdp_enabled: Optional[bool] = None
    mem_efficient_sdp_enabled: Optional[bool] = None
    if cuda_available:
        cuda_be = torch.backends.cuda
        if hasattr(cuda_be, "cudnn_sdp_enabled"):
            try:
                cudnn_sdp_enabled = bool(cuda_be.cudnn_sdp_enabled())
            except Exception:
                cudnn_sdp_enabled = None
        if hasattr(cuda_be, "flash_sdp_enabled"):
            try:
                flash_sdp_enabled = bool(cuda_be.flash_sdp_enabled())
            except Exception:
                flash_sdp_enabled = None
        if hasattr(cuda_be, "mem_efficient_sdp_enabled"):
            try:
                mem_efficient_sdp_enabled = bool(cuda_be.mem_efficient_sdp_enabled())
            except Exception:
                mem_efficient_sdp_enabled = None

    return {
        "torch_version": str(torch.__version__),
        "transformers_version": transformers_version,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "has_fla": importlib.util.find_spec("fla") is not None,
        "has_causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        "has_flash_attn": importlib.util.find_spec("flash_attn") is not None,
        "cudnn_sdp_enabled": cudnn_sdp_enabled,
        "flash_sdp_enabled": flash_sdp_enabled,
        "mem_efficient_sdp_enabled": mem_efficient_sdp_enabled,
    }


def _cuda_supports_bf16(device: torch.device) -> bool:
    """Return True if the target CUDA device supports BF16 (compute cap >= 8.0 or `is_bf16_supported()`)."""
    if not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else 0
    cap_ok = False
    try:
        major, _ = torch.cuda.get_device_capability(idx)
        cap_ok = int(major) >= 8
    except Exception:
        cap_ok = False
    if cap_ok:
        return True
    if hasattr(torch.cuda, "is_bf16_supported"):
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False
    return False


def resolve_device_and_dtype(
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "auto",
) -> Tuple[torch.device, torch.dtype, Optional[str]]:
    """Resolve `(torch.device, torch.dtype, optional device_map)` cleanly across platforms.

    - `device="auto"` picks `cuda:0` -> `mps` -> `cpu` with `device_map=None` (single-GPU / CPU / MPS
      does NOT require `accelerate`).
    - `device="auto_map"` or `"balanced"` enables Hugging Face `device_map="auto"` / `"balanced"`.
    - `dtype="auto"` picks `bfloat16` on bf16-capable CUDA or MPS, `float16` on older CUDA, and
      `float32` on CPU.
    """
    device_map: Optional[str] = None
    if isinstance(device, torch.device):
        resolved_device = device
    else:
        dev_str = str(device).strip()
        dev_low = dev_str.lower()
        if dev_low == "auto":
            if torch.cuda.is_available():
                resolved_device = torch.device("cuda:0")
            elif _mps_is_available():
                resolved_device = torch.device("mps")
            else:
                resolved_device = torch.device("cpu")
        elif dev_low in ("auto_map", "balanced", "balanced_low_0", "sequential"):
            device_map = "auto" if dev_low == "auto_map" else dev_low
            if torch.cuda.is_available():
                resolved_device = torch.device("cuda:0")
            elif _mps_is_available():
                resolved_device = torch.device("mps")
            else:
                resolved_device = torch.device("cpu")
        else:
            resolved_device = torch.device(dev_str)

    if isinstance(dtype, torch.dtype):
        resolved_dtype = dtype
    else:
        dt_low = str(dtype).strip().lower()
        if dt_low == "auto":
            if resolved_device.type == "cuda":
                resolved_dtype = torch.bfloat16 if _cuda_supports_bf16(resolved_device) else torch.float16
            elif resolved_device.type == "mps":
                resolved_dtype = torch.bfloat16
            else:
                resolved_dtype = torch.float32
        elif dt_low in ("bf16", "bfloat16"):
            resolved_dtype = torch.bfloat16
        elif dt_low in ("fp16", "float16", "half"):
            resolved_dtype = torch.float16
        elif dt_low in ("fp32", "float32", "float"):
            resolved_dtype = torch.float32
        else:
            raise ValueError(
                f"Unsupported dtype={dtype!r}; expected 'auto', 'bf16', 'fp16', 'fp32', or a torch.dtype"
            )

    return resolved_device, resolved_dtype, device_map


def _looks_like_local_path(source: str | Path) -> bool:
    s = str(source)
    if isinstance(source, Path):
        return True
    if (
        s.startswith(("/", "./", "../", "~"))
        or bool(_WINDOWS_DRIVE_RE.match(s))
        or "\\" in s
    ):
        return True
    return Path(s).exists()


def _is_clean_hf_repo_id(value: str) -> bool:
    return bool(_HF_REPO_ID_RE.match(value.strip()))


def infer_clean_base_model_id(
    model_or_path: Optional[str | Path],
    config: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Infer a clean Hugging Face repo ID (e.g. `Qwen/Qwen3.5-4B`) without leaking local paths."""
    candidates: List[str] = []
    if model_or_path is not None:
        candidates.append(str(model_or_path).strip())
    if isinstance(config, dict):
        name_or_path = config.get("_name_or_path")
        if isinstance(name_or_path, str) and name_or_path.strip():
            candidates.append(name_or_path.strip())

    for cand in candidates:
        cleaned = cand
        for prefix in ("modelscope://", "ms://"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
        if _is_clean_hf_repo_id(cleaned) and not Path(cleaned).exists():
            return cleaned

    for cand in candidates:
        name = Path(cand).name
        if not name:
            continue
        if name.startswith("Qwen3_5-"):
            name = "Qwen3.5-" + name[len("Qwen3_5-") :]
        if re.match(r"^Qwen\d+(?:\.\d+)?-[A-Za-z0-9._-]+$", name):
            return f"Qwen/{name}"
    return None


def _maybe_resolve_modelscope_source(
    model_id_or_path: str | Path,
    *,
    revision: Optional[str] = None,
) -> str:
    """Resolve `modelscope://org/repo` or `ms://org/repo` URIs via `modelscope` if requested."""
    raw = str(model_id_or_path)
    for prefix in ("modelscope://", "ms://"):
        if raw.startswith(prefix):
            repo_id = raw[len(prefix) :].strip("/")
            try:
                from modelscope.hub.snapshot_download import snapshot_download
            except ImportError as exc:
                raise ImportError(
                    f"Loading {raw!r} requires `modelscope`. Install it with `pip install modelscope`."
                ) from exc
            kwargs: Dict[str, Any] = {}
            if revision is not None:
                kwargs["revision"] = revision
            return str(snapshot_download(repo_id, **kwargs))
    return raw


def _resolve_repo_file(
    model_id_or_path: str | Path,
    filename: str,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> Optional[Path]:
    """Resolve a file from either a local directory or a remote Hugging Face repo ID."""
    source = _maybe_resolve_modelscope_source(model_id_or_path, revision=revision)
    local_dir = Path(source)
    if local_dir.is_dir():
        candidate = local_dir / filename
        return candidate if candidate.is_file() else None

    if _looks_like_local_path(source):
        return None

    try:
        import huggingface_hub
        from huggingface_hub.errors import (
            EntryNotFoundError,
            HFValidationError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        not_found_errors: Tuple[type[BaseException], ...] = (
            EntryNotFoundError,
            LocalEntryNotFoundError,
            HFValidationError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
            FileNotFoundError,
            OSError,
        )
    except Exception:
        try:
            import huggingface_hub
        except ImportError:
            return None
        not_found_errors = (FileNotFoundError, OSError, ValueError)

    dl_kwargs: Dict[str, Any] = {
        "repo_id": source,
        "filename": filename,
        "local_files_only": local_files_only,
    }
    if revision is not None:
        dl_kwargs["revision"] = revision
    if token is not None:
        dl_kwargs["token"] = token

    try:
        resolved = huggingface_hub.hf_hub_download(**dl_kwargs)
    except not_found_errors:
        return None
    if not resolved:
        return None
    path = Path(resolved)
    return path if path.is_file() else None


def load_skyduplex_metadata(
    model_id_or_path: str | Path,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> Optional[SkyDuplexMetadata]:
    """Load `skyduplex_config.json` from a local directory or remote HF/ModelScope repo ID."""
    cfg_path = _resolve_repo_file(
        model_id_or_path,
        SKYDUPLEX_CONFIG_FILENAME,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
    )
    if cfg_path is None:
        return None
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return SkyDuplexMetadata.from_dict(data)


def checkpoint_has_visual_weights(
    checkpoint_path: str | Path,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> bool:
    """Return True iff `visual.*` weights are present in a local dir or remote HF repo ID."""
    source = _maybe_resolve_modelscope_source(checkpoint_path, revision=revision)

    idx_path = _resolve_repo_file(
        source,
        "model.safetensors.index.json",
        revision=revision,
        token=token,
        local_files_only=local_files_only,
    )
    if idx_path is not None:
        weight_map = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        return any("visual." in k for k in weight_map)

    local_dir = Path(source)
    if local_dir.is_dir():
        from safetensors import safe_open

        single_sf = local_dir / "model.safetensors"
        if single_sf.is_file():
            with safe_open(str(single_sf), framework="pt", device="cpu") as f:
                return any("visual." in k for k in f.keys())

        for sf in sorted(local_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                if any("visual." in k for k in f.keys()):
                    return True
        return False

    if _looks_like_local_path(source):
        return False

    # Remote single-file repo without an index: inspect cached single safetensors or remote header.
    cached_single = _resolve_repo_file(
        source,
        "model.safetensors",
        revision=revision,
        token=token,
        local_files_only=True,
    )
    if cached_single is not None:
        from safetensors import safe_open

        with safe_open(str(cached_single), framework="pt", device="cpu") as f:
            return any("visual." in k for k in f.keys())

    if not local_files_only:
        try:
            import huggingface_hub

            api = huggingface_hub.HfApi(token=token)
            sf_meta = api.get_safetensors_metadata(source, revision=revision)
            weight_map = getattr(sf_meta, "weight_map", None) or {}
            if weight_map:
                return any("visual." in k for k in weight_map)
        except Exception:
            pass

    return False


def _find_visual_module(model: nn.Module) -> Optional[nn.Module]:
    """Locate `.visual` across plain VLMs, `model.model.visual`, and `PeftModel` wrappers."""
    candidates = [model]
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append(inner)
    base_m = getattr(model, "base_model", None)
    if base_m is not None:
        candidates.append(base_m)
        bm_inner = getattr(base_m, "model", None)
        if bm_inner is not None:
            candidates.append(bm_inner)
            bm_inner2 = getattr(bm_inner, "model", None)
            if bm_inner2 is not None:
                candidates.append(bm_inner2)

    for cand in candidates:
        vis = getattr(cand, "visual", None)
        if isinstance(vis, nn.Module):
            return vis
    return None


def _from_pretrained_supports_use_kernels(from_pretrained_fn: Any) -> bool:
    """Return True iff `from_pretrained_fn` accepts `use_kernels=False` (transformers >= 5.x)."""
    try:
        sig = inspect.signature(from_pretrained_fn)
    except (TypeError, ValueError):
        return False
    if "use_kernels" in sig.parameters:
        return True
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not has_var_kw:
        return False
    try:
        from transformers import PreTrainedModel

        if hasattr(PreTrainedModel, "set_use_kernels"):
            return True
        return "use_kernels" in inspect.getsource(PreTrainedModel.from_pretrained)
    except Exception:
        return False


def _is_qwen4_source(
    source: str | Path,
    base_model: Optional[str | Path] = None,
) -> bool:
    """Return True iff `source` (or `base_model`) is a Qwen4 model checkpoint/repo."""
    for cand in (source, base_model):
        if cand is None:
            continue
        if infer_model_family(str(cand)) == "qwen4":
            return True
        cfg_path = Path(str(cand)) / "config.json"
        if cfg_path.is_file():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                mtype = str(cfg_data.get("model_type", "") or "").lower()
                text_mtype = str((cfg_data.get("text_config") or {}).get("model_type", "") or "").lower()
                archs = " ".join(str(a) for a in (cfg_data.get("architectures") or [])).lower()
                if "qwen4" in mtype or "qwen4" in text_mtype or "qwen4" in archs:
                    return True
            except Exception:
                pass
    return False


def _build_from_pretrained_kwargs(
    from_pretrained_fn: Any,
    *,
    dtype: torch.dtype,
    device_map: Optional[str],
    revision: Optional[str],
    token: Optional[str],
    local_files_only: bool,
    trust_remote_code: bool,
    output_loading_info: bool = False,
    max_memory: Optional[Dict[Any, str]] = None,
    attn_implementation: Optional[str] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
    }
    if revision is not None:
        kwargs["revision"] = revision
    if token is not None:
        kwargs["token"] = token
    if device_map is not None:
        kwargs["device_map"] = device_map
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
    if output_loading_info:
        kwargs["output_loading_info"] = True

    use_kernels_ok = _from_pretrained_supports_use_kernels(from_pretrained_fn)
    if use_kernels_ok:
        kwargs["use_kernels"] = False

    # transformers 5.x prefers `dtype=`; 4.x uses `torch_dtype=`
    try:
        sig = inspect.signature(from_pretrained_fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if attn_implementation is not None and ("attn_implementation" in params or has_var_kw):
            kwargs["attn_implementation"] = attn_implementation
        if "dtype" in params or use_kernels_ok:
            kwargs["dtype"] = dtype
        elif "torch_dtype" in params:
            kwargs["torch_dtype"] = dtype
        else:
            kwargs["dtype"] = dtype
    except (TypeError, ValueError):
        if attn_implementation is not None:
            kwargs["attn_implementation"] = attn_implementation
        kwargs["dtype"] = dtype

    return kwargs


def _strip_visual_prefix(key: str) -> Optional[str]:
    if key.startswith("model.visual."):
        return key[len("model.visual.") :]
    if key.startswith("visual."):
        return key[len("visual.") :]
    return None


def _stream_visual_state_dict(
    base_model: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> Optional[Dict[str, torch.Tensor]]:
    """Stream ONLY `visual.*` / `model.visual.*` tensors from base safetensors shards via `safe_open`."""
    from safetensors import safe_open

    source = _maybe_resolve_modelscope_source(base_model, revision=revision)
    visual_state: Dict[str, torch.Tensor] = {}

    idx_path = _resolve_repo_file(
        source,
        "model.safetensors.index.json",
        revision=revision,
        token=token,
        local_files_only=local_files_only,
    )
    if idx_path is not None:
        weight_map: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_to_keys: Dict[str, List[str]] = {}
        for key, shard_name in weight_map.items():
            if _strip_visual_prefix(key) is not None:
                shard_to_keys.setdefault(shard_name, []).append(key)
        if not shard_to_keys:
            return None

        for shard_name, keys in shard_to_keys.items():
            shard_path = _resolve_repo_file(
                source,
                shard_name,
                revision=revision,
                token=token,
                local_files_only=local_files_only,
            )
            if shard_path is None:
                raise FileNotFoundError(
                    f"Failed to resolve base model shard {shard_name!r} from {base_model!r}"
                )
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for key in keys:
                    rel_key = _strip_visual_prefix(key)
                    assert rel_key is not None
                    visual_state[rel_key] = f.get_tensor(key).to(device=device, dtype=dtype)
        return visual_state

    # Unsharded / local safetensors fallback
    local_dir = Path(source)
    sf_files: List[Path] = []
    if local_dir.is_dir():
        single = local_dir / "model.safetensors"
        if single.is_file():
            sf_files = [single]
        else:
            sf_files = sorted(local_dir.glob("*.safetensors"))
    else:
        single_remote = _resolve_repo_file(
            source,
            "model.safetensors",
            revision=revision,
            token=token,
            local_files_only=local_files_only,
        )
        if single_remote is not None:
            sf_files = [single_remote]

    if not sf_files:
        return None

    for sf in sf_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                rel_key = _strip_visual_prefix(key)
                if rel_key is not None:
                    visual_state[rel_key] = f.get_tensor(key).to(device=device, dtype=dtype)

    return visual_state if visual_state else None


def _attach_visual_weights_from_base(
    model: nn.Module,
    base_model: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> FrozenStaticPairViT:
    """Attach frozen `visual.*` weights from `base_model` directly onto `model` with zero double-LLM load.

    Streams ONLY `visual.*` / `model.visual.*` tensors via `safe_open` and loads them with `strict=True`
    into `model.visual` / `model.model.visual`. Falls back to CPU `from_pretrained` only if the base
    checkpoint is not in safetensors format (or if the model has no `.visual` submodule yet).
    """
    visual_mod = _find_visual_module(model)

    target_device = device
    if visual_mod is not None:
        first_p = next(visual_mod.parameters(), None)
        if first_p is not None and first_p.device.type == "meta":
            # Detach stale accelerate offload hooks if dropped visual.* was left on meta under device_map="auto"
            try:
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(visual_mod, recurse=True)
            except Exception:
                pass
        elif first_p is not None and first_p.device.type != "meta":
            target_device = first_p.device

    if visual_mod is not None:
        visual_state = _stream_visual_state_dict(
            base_model,
            device=target_device,
            dtype=dtype,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
        )
        if visual_state is not None:
            try:
                visual_mod.load_state_dict(visual_state, strict=True, assign=True)
            except TypeError:
                visual_mod.load_state_dict(visual_state, strict=True)
            visual_mod.to(device=target_device, dtype=dtype)
            return FrozenStaticPairViT(
                visual_mod,
                model_id=str(base_model),
                device=target_device,
                dtype=dtype,
            )

    # Non-safetensors fallback (CPU staging to avoid double GPU VRAM allocation)
    from transformers import AutoModelForImageTextToText

    source = _maybe_resolve_modelscope_source(base_model, revision=revision)
    cpu_kwargs = _build_from_pretrained_kwargs(
        AutoModelForImageTextToText.from_pretrained,
        dtype=dtype,
        device_map=None,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        trust_remote_code=True,
    )
    base_loaded = AutoModelForImageTextToText.from_pretrained(source, **cpu_kwargs)
    base_visual = _find_visual_module(base_loaded)
    if base_visual is None:
        raise AttributeError(f"Base model {base_model!r} has no `.visual` encoder")
    base_visual = base_visual.to(device=target_device, dtype=dtype)
    if hasattr(model, "model") and isinstance(getattr(model, "model"), nn.Module):
        setattr(model.model, "visual", base_visual)
    else:
        setattr(model, "visual", base_visual)
    del base_loaded
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return FrozenStaticPairViT(
        base_visual,
        model_id=str(base_model),
        device=target_device,
        dtype=dtype,
    )


def _load_tokenizer(
    model_id_or_path: str | Path,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    trust_remote_code: bool = True,
) -> Any:
    """Load `AutoTokenizer` with Qwen4 `xgrammar` / `tokenizer-compat` fallback."""
    from transformers import AutoTokenizer

    source = _maybe_resolve_modelscope_source(model_id_or_path, revision=revision)
    tok_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
    }
    if revision is not None:
        tok_kwargs["revision"] = revision
    if token is not None:
        tok_kwargs["token"] = token

    try:
        return AutoTokenizer.from_pretrained(source, **tok_kwargs)
    except ImportError as exc:
        if "xgrammar" not in str(exc):
            raise
        compat_local = Path(source) / "tokenizer-compat"
        if compat_local.is_dir():
            return AutoTokenizer.from_pretrained(str(compat_local), local_files_only=local_files_only)
        compat_kwargs = dict(tok_kwargs)
        compat_kwargs["trust_remote_code"] = False
        compat_kwargs["subfolder"] = "tokenizer-compat"
        return AutoTokenizer.from_pretrained(source, **compat_kwargs)


def _resolve_model_vocab_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    vsize = getattr(text_cfg, "vocab_size", None)
    if vsize is not None and int(vsize) > 0:
        return int(vsize)
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return int(emb.weight.shape[0])
    return DEFAULT_QWEN_VOCAB_SIZE


def _infer_effort_from_loaded_checkpoint(
    tokenizer: Any,
    model_id_or_path: str | Path,
    model_family: ModelFamily,
) -> Optional[ReasoningEffort]:
    """Infer default reasoning_effort when `skyduplex_config.json` is absent.

    Strict native-only rule: `qwen3_5` has no native `reasoning_effort` header and ALWAYS
    returns `None`; `qwen4` supports native `off`/`low`/`high`/`xhigh`.
    """
    if model_family != "qwen4":
        return None

    local_dir = Path(str(model_id_or_path))
    if local_dir.is_dir():
        for sft_cfg_path in (local_dir / "sft_config.json", local_dir.parent / "sft_config.json"):
            if sft_cfg_path.is_file():
                try:
                    sft_cfg = json.loads(sft_cfg_path.read_text(encoding="utf-8"))
                    if isinstance(sft_cfg, dict):
                        explicit = sft_cfg.get("default_reasoning_effort") or sft_cfg.get("reasoning_effort")
                        if isinstance(explicit, str) and explicit.strip():
                            return normalize_reasoning_effort(explicit.strip())
                except Exception:
                    pass

    return "high"


def _build_runtime_metadata(
    model: nn.Module,
    tokenizer: Any,
    pt: ProtocolTokens,
    model_id_or_path: str | Path,
    base_model: Optional[str | Path],
    loaded_metadata: Optional[SkyDuplexMetadata],
) -> SkyDuplexMetadata:
    if loaded_metadata is not None:
        if not loaded_metadata.protocol_tokens:
            loaded_metadata.protocol_tokens = dict(pt.token_to_id)
        if not loaded_metadata.gate_config.get("force_corner_anchors") and detect_checkpoint_corner_anchors(
            model_id_or_path, model=model
        ):
            loaded_metadata.gate_config["force_corner_anchors"] = True
        return loaded_metadata

    family = infer_model_family(model)
    if family == "qwen3_5":
        # Double-check source/base strings in case a mock model config had no model_type
        if infer_model_family(str(model_id_or_path)) == "qwen4" or (
            base_model is not None and infer_model_family(str(base_model)) == "qwen4"
        ):
            family = "qwen4"

    default_effort = _infer_effort_from_loaded_checkpoint(tokenizer, model_id_or_path, family)
    cfg_dict = model.config.to_dict() if hasattr(getattr(model, "config", None), "to_dict") else None
    clean_base = infer_clean_base_model_id(base_model if base_model is not None else model_id_or_path, cfg_dict)
    gate_cfg = _default_gate_config()
    gate_cfg["force_corner_anchors"] = detect_checkpoint_corner_anchors(model_id_or_path, model=model)

    return SkyDuplexMetadata(
        schema_version=1,
        model_family=family,
        base_model_id=clean_base,
        protocol_tokens=dict(pt.token_to_id),
        gate_config=gate_cfg,
        default_reasoning_effort=default_effort,
    )


def load_skyduplex_model(
    model_id_or_path: str | Path,
    *,
    base_model: Optional[str | Path] = None,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "auto",
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    trust_remote_code: bool = True,
    merge_lora: bool = False,
    max_memory_gib: Optional[int] = None,
    attn_implementation: Optional[str] = None,
) -> LoadedSkyDuplex:
    """Load any SkyDuplex checkpoint (HF repo ID, ModelScope URI, or local directory).

    Supports standalone weights, legacy dropped-ViT SFT checkpoints (via `base_model`), and
    PEFT LoRA adapters (local or remote, optionally merged with `merge_lora=True`).
    """
    from transformers import AutoModelForImageTextToText

    configure_sdpa_for_streaming()
    resolved_device, resolved_dtype, device_map = resolve_device_and_dtype(device=device, dtype=dtype)
    max_memory: Optional[Dict[Any, str]] = None
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        if max_memory_gib is not None:
            if device_map is None and isinstance(device, str) and device.strip().lower() == "auto":
                device_map = "auto"
            n_gpus = torch.cuda.device_count()
            max_memory = {i: f"{int(max_memory_gib)}GiB" for i in range(n_gpus)}
            max_memory["cpu"] = "180GiB"
    resolved_source = _maybe_resolve_modelscope_source(model_id_or_path, revision=revision)

    loaded_metadata = load_skyduplex_metadata(
        resolved_source,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
    )

    adapter_cfg_path = _resolve_repo_file(
        resolved_source,
        "adapter_config.json",
        revision=revision,
        token=token,
        local_files_only=local_files_only,
    )
    is_peft_adapter = adapter_cfg_path is not None

    if is_peft_adapter:
        effective_base: Optional[str | Path] = base_model
        if effective_base is None and adapter_cfg_path is not None:
            try:
                adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
                cfg_base = adapter_cfg.get("base_model_name_or_path")
                if isinstance(cfg_base, str) and cfg_base.strip():
                    if Path(cfg_base).is_dir() or _is_clean_hf_repo_id(cfg_base):
                        effective_base = cfg_base.strip()
            except Exception:
                pass
        if effective_base is None and loaded_metadata is not None and loaded_metadata.base_model_id:
            effective_base = loaded_metadata.base_model_id
        if effective_base is None:
            raise ValueError(
                f"LoRA adapter checkpoint {model_id_or_path!r} requires `base_model` "
                "(e.g. 'Qwen/Qwen3.5-4B') to load base weights."
            )

        from peft import PeftModel

        try:
            tokenizer = _load_tokenizer(
                resolved_source,
                revision=revision,
                token=token,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
        except Exception:
            tokenizer = _load_tokenizer(
                effective_base,
                revision=revision,
                token=token,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )

        base_source = _maybe_resolve_modelscope_source(effective_base, revision=revision)
        effective_attn = (
            attn_implementation
            if attn_implementation is not None
            else ("sdpa" if _is_qwen4_source(base_source, resolved_source) else None)
        )
        base_kwargs = _build_from_pretrained_kwargs(
            AutoModelForImageTextToText.from_pretrained,
            dtype=resolved_dtype,
            device_map=device_map,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            max_memory=max_memory,
            attn_implementation=effective_attn,
        )
        base_loaded = AutoModelForImageTextToText.from_pretrained(base_source, **base_kwargs)
        if device_map is None:
            base_loaded = base_loaded.to(device=resolved_device)

        peft_kwargs: Dict[str, Any] = {"local_files_only": local_files_only}
        if revision is not None:
            peft_kwargs["revision"] = revision
        if token is not None:
            peft_kwargs["token"] = token
        model: nn.Module = PeftModel.from_pretrained(base_loaded, resolved_source, **peft_kwargs)
        if merge_lora and hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
        model.eval()

        visual_mod = _find_visual_module(model)
        if visual_mod is None:
            raise AttributeError(f"Base model {effective_base!r} has no `.visual` encoder")
        vit = FrozenStaticPairViT(
            visual_mod,
            model_id=str(effective_base),
            device=resolved_device,
            dtype=resolved_dtype,
        )
        vsize = _resolve_model_vocab_size(model)
        pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)
        metadata = _build_runtime_metadata(model, tokenizer, pt, resolved_source, effective_base, loaded_metadata)
        return LoadedSkyDuplex(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            vit=vit,
            metadata=metadata,
            source=str(model_id_or_path),
            device=resolved_device,
            dtype=resolved_dtype,
        )

    # Standard full checkpoint (standalone or legacy dropped-ViT)
    tokenizer = _load_tokenizer(
        resolved_source,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    effective_attn = (
        attn_implementation
        if attn_implementation is not None
        else ("sdpa" if _is_qwen4_source(resolved_source, base_model) else None)
    )
    load_kwargs = _build_from_pretrained_kwargs(
        AutoModelForImageTextToText.from_pretrained,
        dtype=resolved_dtype,
        device_map=device_map,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
        output_loading_info=True,
        max_memory=max_memory,
        attn_implementation=effective_attn,
    )
    loaded_res = AutoModelForImageTextToText.from_pretrained(resolved_source, **load_kwargs)
    if isinstance(loaded_res, tuple) and len(loaded_res) == 2 and isinstance(loaded_res[1], dict):
        model, loading_info = loaded_res
    else:
        model, loading_info = loaded_res, {}

    if device_map is None:
        model = model.to(device=resolved_device)
    model.eval()

    missing_keys = loading_info.get("missing_keys") or []
    missing_visual = any("visual." in str(k) for k in missing_keys)

    if missing_visual:
        effective_base_for_vit = base_model
        if effective_base_for_vit is None and loaded_metadata is not None and loaded_metadata.base_model_id:
            effective_base_for_vit = loaded_metadata.base_model_id
        if effective_base_for_vit is None:
            raise ValueError(
                f"Checkpoint {model_id_or_path!r} is missing frozen visual encoder weights (`visual.*`). "
                "Pass `base_model` (e.g. 'Qwen/Qwen3.5-4B') to attach the frozen ViT, or export a "
                "standalone checkpoint with `skyduplex export`."
            )
        vit = _attach_visual_weights_from_base(
            model,
            effective_base_for_vit,
            device=resolved_device,
            dtype=resolved_dtype,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
        )
    else:
        visual_mod = _find_visual_module(model)
        if visual_mod is None:
            if base_model is None:
                raise AttributeError(
                    f"Model {model_id_or_path!r} has no `.visual` encoder; pass `base_model` to attach one."
                )
            vit = _attach_visual_weights_from_base(
                model,
                base_model,
                device=resolved_device,
                dtype=resolved_dtype,
                revision=revision,
                token=token,
                local_files_only=local_files_only,
            )
        else:
            first_vis_p = next(visual_mod.parameters(), None)
            vis_dev = first_vis_p.device if first_vis_p is not None else resolved_device
            vis_dt = first_vis_p.dtype if first_vis_p is not None else resolved_dtype
            vit = FrozenStaticPairViT(
                visual_mod,
                model_id=str(model_id_or_path),
                device=vis_dev,
                dtype=vis_dt,
            )

    vsize = _resolve_model_vocab_size(model)
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)
    metadata = _build_runtime_metadata(model, tokenizer, pt, resolved_source, base_model, loaded_metadata)

    return LoadedSkyDuplex(
        model=model,
        tokenizer=tokenizer,
        protocol_tokens=pt,
        vit=vit,
        metadata=metadata,
        source=str(model_id_or_path),
        device=resolved_device,
        dtype=resolved_dtype,
    )
