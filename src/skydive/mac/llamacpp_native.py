"""Native llama.cpp C-API backend that feeds GGUF models the exact `StatefulSessionRunner` stream.

Why this exists
---------------
:class:`skydive.mac.backends.LocalGGUFBackend` talks to ``llama-server`` over HTTP, which can only
express "text + whole dense image". After the first keyframe the native PyTorch runner feeds
*sparse* ``1x4`` quads (``<|video_pad|>`` spans) at their full-canvas 3D M-RoPE positions, plus
mod-4 alignment pads, timestamps, acks and heartbeats. That stream cannot be expressed through
``/completion``, so the GGUF path ran off-distribution.

This module drives ``libllama`` / ``libmtmd`` directly through :mod:`ctypes` and reuses the repo's
own protocol code end-to-end:

* :class:`LlamaCppSessionRunner` subclasses :class:`~skydive.runner.stateful_runner.StatefulSessionRunner`
  and overrides **only** ``_forward_chunk`` (the model call). Tick building, mod-4 padding,
  :class:`~skydive.protocol.mrope.MRoPECursor`, :class:`~skydive.perception.gate.DualKeyBeliefGate`,
  the fresh-frame guard, silence control, dual-watermark decoding and 16K compaction are the
  unmodified runner code, so the token ids / positions / visual rows are identical by construction.
* :class:`MtmdStaticPairViT` replaces the frozen PyTorch ViT: the frame is resized with the same
  ``smart_resize_128x32`` + PIL bicubic step as ``preprocess_frame`` and encoded by ``mtmd``
  (Qwen3-VL projector, static ``[I, I]`` temporal pair) into a ``[H_merged, W_merged, D]`` grid.
* :class:`LlamaCppEngine` maps the runner's ``[4, L]`` positions onto ``llama_batch_ext``:

  ===================  =====================================  ==============================
  native row           meaning in transformers Qwen3.5        llama.cpp
  ===================  =====================================  ==============================
  ``pos[0]``           ``text_position_ids``: only reaches    not passed (no slot); the KV
                       the causal-mask builder; with a cache  cell index plays this role.
                       + explicit attention mask it has no    Validated to be consecutive.
                       numerical effect.
  ``pos[1]`` (T)       interleaved M-RoPE section 0           ``t`` (also the KV position)
  ``pos[2]`` (H)       interleaved M-RoPE section 1           ``y``
  ``pos[3]`` (W)       interleaved M-RoPE section 2           ``x``
  -                    -                                      ``z`` = 0 (section width 0)
  ===================  =====================================  ==============================

  Text tokens are submitted with one position ``t`` which llama.cpp expands to ``[t, t, t, 0]``
  (identical to the native ``(s, s, s)``); ``<|video_pad|>`` slots are submitted as raw
  embedding rows with ``[t, y, x, 0]``.

  llama.cpp's causal mask is position based (``t`` first, then ``(y, x)`` for equal ``t``), the
  native mask is index based. They are equivalent iff the ``(t, y, x)`` key is strictly
  increasing along the stream, which holds for ``full_canvas`` / ``max_emitted`` with raster
  ordered quads. :class:`LlamaPositionTracker` asserts this on every chunk (and rejects the
  ``decoupled_40_40`` ablation, which llama.cpp cannot express).

* Qwen3.5 is hybrid (Gated DeltaNet + full attention); recurrent state cannot drop tokens from
  the middle, so compaction is an honest ``llama_memory_clear`` + re-prefill of the 5-section
  prefix -- exactly what the PyTorch runner does with ``reset_cache=True``.

``torch`` is required (the runner, gate and M-RoPE code are torch based) but only on CPU; all
heavy compute runs in llama.cpp (Metal). Only Qwen3.5 (no PLE) is supported.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_bool,
    c_char_p,
    c_float,
    c_int,
    c_int32,
    c_size_t,
    c_uint32,
    c_void_p,
)
import ctypes.util
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from skydive.mac.backends import LocalPyTorchBackend
from skydive.mac.capture import DEFAULT_TARGET_SIZE
from skydive.model_loader import SKYDUPLEX_CONFIG_FILENAME, LoadedSkyDuplex, SkyDuplexMetadata
from skydive.perception.resize import ResizePreset, _to_pil_rgb, smart_resize_128x32
from skydive.perception.vit_wrapper import FrameLike
from skydive.protocol.effort import ReasoningEffort
from skydive.protocol.tokens import (
    DEFAULT_QWEN_VOCAB_SIZE,
    IMAGE_TOKEN_ID,
    PROTOCOL_TOKENS,
    VIDEO_TOKEN_ID,
    ProtocolTokens,
    bind_protocol_tokens,
)
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner
from skydive.session import SkyDuplex, StreamSession

# ---------------------------------------------------------------------------
# Pure-Python stream -> llama_batch_ext mapping (no native library required)
# ---------------------------------------------------------------------------

ENTRY_TOKEN: int = 0
ENTRY_EMBD: int = 1


@dataclass
class LlamaEntryPlan:
    """Per-token plan for one ``llama_batch_ext`` submission.

    ``kinds[i]`` is :data:`ENTRY_TOKEN` (token id ``token_ids[i]`` with 1 position ``pos[i, 0]``)
    or :data:`ENTRY_EMBD` (embedding row ``embd_rows[i]`` with 4 positions ``pos[i] = [t, y, x, z]``).
    """

    token_ids: np.ndarray  # [L] int32 (visual placeholders keep their placeholder id for tracing)
    kinds: np.ndarray  # [L] int8
    pos: np.ndarray  # [L, 4] int32  [t, y, x, z]
    embd_rows: np.ndarray  # [L] int32 (-1 for text tokens)

    @property
    def num_tokens(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def num_embd(self) -> int:
        return int((self.kinds == ENTRY_EMBD).sum())


class LlamaPositionTracker:
    """Validates and converts native ``[4, L]`` position chunks into llama.cpp entries.

    Tracks, across chunks of one KV sequence:
    * the next expected 1-D sequential position (native ``pos[0]``), which must equal the KV
      cell index because llama.cpp has no slot for it;
    * the last ``(t, y, x)`` key, which must strictly increase so that llama.cpp's position-based
      causal mask equals the native index-based causal mask.
    """

    def __init__(self) -> None:
        self.next_seq_pos: int = 0
        self.last_key: Optional[Tuple[int, int, int]] = None
        self.num_tokens: int = 0

    def reset(self) -> None:
        self.next_seq_pos = 0
        self.last_key = None
        self.num_tokens = 0

    def plan(
        self,
        token_ids: Sequence[int],
        position_ids_4l: Union[torch.Tensor, np.ndarray],
        *,
        video_token_id: int = VIDEO_TOKEN_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
        commit: bool = True,
    ) -> LlamaEntryPlan:
        ids = np.asarray([int(t) for t in token_ids], dtype=np.int64)
        pos4 = (
            position_ids_4l.detach().cpu().numpy()
            if isinstance(position_ids_4l, torch.Tensor)
            else np.asarray(position_ids_4l)
        ).astype(np.int64)
        if pos4.ndim != 2 or pos4.shape[0] != 4:
            raise ValueError(f"Expected native position_ids of shape [4, L], got {tuple(pos4.shape)}")
        n = int(ids.shape[0])
        if pos4.shape[1] != n:
            raise ValueError(f"position_ids length {pos4.shape[1]} != number of tokens {n}")
        if n == 0:
            raise ValueError("Cannot submit an empty chunk to llama.cpp")

        # 1. Native row 0 (text_position_ids) must be the KV index: consecutive from the tracker.
        expected = np.arange(self.next_seq_pos, self.next_seq_pos + n, dtype=np.int64)
        if not np.array_equal(pos4[0], expected):
            raise ValueError(
                "Native 1-D sequential positions (row 0) are not the consecutive KV indices "
                f"[{self.next_seq_pos}, {self.next_seq_pos + n}); got {pos4[0][:8].tolist()}..."
            )

        is_vis = (ids == int(video_token_id)) | (ids == int(image_token_id))
        t, y, x = pos4[1], pos4[2], pos4[3]

        # 2. Text tokens: llama.cpp expands a single position p to [p, p, p, 0].
        txt = ~is_vis
        if np.any(txt & ((y != t) | (x != t))):
            bad = int(np.nonzero(txt & ((y != t) | (x != t)))[0][0])
            raise ValueError(
                f"Text token at chunk index {bad} has M-RoPE (T,H,W)=({t[bad]},{y[bad]},{x[bad]}); "
                "llama.cpp can only express text positions as [p, p, p, 0] "
                "(the decoupled_40_40 ablation is not supported)."
            )
        if np.any(pos4[1:] < 0):
            raise ValueError("Negative M-RoPE positions are not supported")

        # 3. llama.cpp causal mask == native causal mask  <=>  (t, y, x) strictly increasing.
        prev = self.last_key
        for i in range(n):
            key = (int(t[i]), int(y[i]), int(x[i]))
            if prev is not None and not key > prev:
                raise ValueError(
                    f"(t, y, x) key {key} at chunk index {i} does not strictly increase over {prev}; "
                    "llama.cpp's position-based causal mask would diverge from the native "
                    "index-based mask."
                )
            prev = key

        kinds = np.where(is_vis, ENTRY_EMBD, ENTRY_TOKEN).astype(np.int8)
        pos = np.zeros((n, 4), dtype=np.int32)
        pos[:, 0] = t
        pos[:, 1] = y
        pos[:, 2] = x
        embd_rows = np.full((n,), -1, dtype=np.int32)
        embd_rows[is_vis] = np.arange(int(is_vis.sum()), dtype=np.int32)

        if commit:
            self.next_seq_pos += n
            self.last_key = prev
            self.num_tokens += n
        return LlamaEntryPlan(
            token_ids=ids.astype(np.int32), kinds=kinds, pos=pos, embd_rows=embd_rows
        )


def llama_causal_mask_from_keys(keys: np.ndarray) -> np.ndarray:
    """Re-implementation of llama.cpp's M-RoPE causal rule for an in-memory sequence (tests/diagnostics).

    ``keys`` is ``[L, 3]`` of ``(t, y, x)``. Cell ``j`` is visible to query ``i`` iff
    ``t_j < t_i`` or (``t_j == t_i`` and not ``(y_j, x_j) > (y_i, x_i)``), mirroring
    ``llama_kv_cache::set_input_kq_mask`` + ``llama_kv_cell_ext::is_2d_gt`` in llama.cpp v1.2.0.
    """
    t = keys[:, 0][None, :]
    ti = keys[:, 0][:, None]
    yj, xj = keys[:, 1][None, :], keys[:, 2][None, :]
    yi, xi = keys[:, 1][:, None], keys[:, 2][:, None]
    gt_2d = (yj > yi) | ((yj == yi) & (xj > xi))
    return (t < ti) | ((t == ti) & ~gt_2d)


# ---------------------------------------------------------------------------
# ctypes bindings (llama.cpp v1.2.0 / ggml 1.3.0 ABI)
# ---------------------------------------------------------------------------

llama_token = c_int32
llama_pos = c_int32
llama_seq_id = c_int32

LLAMA_PROCESS_TYPE_DECODE = 1
LLAMA_FLASH_ATTN_TYPE_AUTO = -1
GGML_LOG_LEVEL_WARN = 3
GGML_LOG_LEVEL_ERROR = 4
GGML_LOG_LEVEL_CONT = 5
MTMD_INPUT_CHUNK_TYPE_IMAGE = 1

_LOG_CALLBACK = CFUNCTYPE(None, c_int, c_char_p, c_void_p)


class LlamaModelParams(Structure):
    _fields_ = [
        ("devices", c_void_p),
        ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32),
        ("split_mode", c_int),
        ("load_mode", c_int),
        ("lazy_mode", c_int),
        ("main_gpu", c_int32),
        ("tensor_split", c_void_p),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool),
        ("check_tensors", c_bool),
        ("use_extra_bufts", c_bool),
        ("no_host", c_bool),
        ("no_alloc", c_bool),
        ("load_mtp", c_bool),
    ]


class LlamaContextParams(Structure):
    _fields_ = [
        ("n_ctx", c_uint32),
        ("n_batch", c_uint32),
        ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32),
        ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32),
        ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32),
        ("n_threads_batch", c_int32),
        ("ctx_type", c_int),
        ("rope_scaling_type", c_int),
        ("pooling_type", c_int),
        ("attention_type", c_int),
        ("flash_attn_type", c_int),
        ("rope_freq_base", c_float),
        ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float),
        ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float),
        ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("cb_eval", c_void_p),
        ("cb_eval_user_data", c_void_p),
        ("type_k", c_int),
        ("type_v", c_int),
        ("moe_cache_size", c_size_t),
        ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("embeddings", c_bool),
        ("offload_kqv", c_bool),
        ("no_perf", c_bool),
        ("op_offload", c_bool),
        ("swa_full", c_bool),
        ("kv_unified", c_bool),
        ("samplers", c_void_p),
        ("n_samplers", c_size_t),
        ("ctx_other", c_void_p),
    ]


class LlamaEmbd(Structure):
    _fields_ = [("data", POINTER(c_float)), ("n_rows", c_size_t), ("n_embd", c_size_t)]


class MtmdContextParams(Structure):
    _fields_ = [
        ("use_gpu", c_bool),
        ("device", c_void_p),
        ("print_timings", c_bool),
        ("n_threads", c_int),
        ("image_marker", c_char_p),
        ("media_marker", c_char_p),
        ("flash_attn_type", c_int),
        ("warmup", c_bool),
        ("image_min_tokens", c_int),
        ("image_max_tokens", c_int),
        ("cb_eval", c_void_p),
        ("cb_eval_user_data", c_void_p),
        ("batch_max_tokens", c_int32),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
    ]


class MtmdInputText(Structure):
    _fields_ = [
        ("text", c_char_p),
        ("text_len", c_size_t),
        ("add_special", c_bool),
        ("parse_special", c_bool),
    ]


class MtmdInputPart(Structure):
    _fields_ = [("text", POINTER(MtmdInputText)), ("bitmap", c_void_p)]


class MtmdDecoderPos(Structure):
    # NOTE: field order is (t, x, y, z) in mtmd.h, unlike llama_batch_ext_set_pos's [t, y, x, z].
    _fields_ = [("t", c_uint32), ("x", c_uint32), ("y", c_uint32), ("z", c_uint32)]


# Expected (sizeof, {field: offset}) on 64-bit macOS for llama.cpp v1.2.0, verified with clang.
EXPECTED_ABI: Dict[str, Tuple[int, Dict[str, int]]] = {
    "llama_model_params": (
        80,
        {"n_gpu_layers": 16, "split_mode": 20, "main_gpu": 32, "tensor_split": 40, "kv_overrides": 64,
         "vocab_only": 72, "load_mtp": 77},
    ),
    "llama_context_params": (
        176,
        {"n_ctx": 0, "n_batch": 4, "n_ubatch": 8, "n_seq_max": 12, "n_threads": 28, "ctx_type": 36,
         "flash_attn_type": 52, "rope_freq_base": 56, "yarn_orig_ctx": 80, "cb_eval": 88, "type_k": 104,
         "moe_cache_size": 112, "moe_cache_cpu_share": 120, "abort_callback": 128, "embeddings": 144,
         "kv_unified": 149, "samplers": 152, "n_samplers": 160, "ctx_other": 168},
    ),
    "mtmd_context_params": (
        96,
        {"device": 8, "print_timings": 16, "n_threads": 20, "image_marker": 24, "media_marker": 32,
         "flash_attn_type": 40, "warmup": 44, "image_min_tokens": 48, "image_max_tokens": 52,
         "cb_eval": 56, "batch_max_tokens": 72, "progress_callback": 80, "progress_callback_user_data": 88},
    ),
    "llama_embd": (24, {}),
    "mtmd_input_text": (24, {}),
    "mtmd_decoder_pos": (16, {}),
}

CTYPES_STRUCTS: Dict[str, type] = {
    "llama_model_params": LlamaModelParams,
    "llama_context_params": LlamaContextParams,
    "mtmd_context_params": MtmdContextParams,
    "llama_embd": LlamaEmbd,
    "mtmd_input_text": MtmdInputText,
    "mtmd_decoder_pos": MtmdDecoderPos,
}


def check_ctypes_abi() -> List[str]:
    """Return a list of mismatches between the ctypes structs and the expected C layout."""
    problems: List[str] = []
    for name, (size, offsets) in EXPECTED_ABI.items():
        cls = CTYPES_STRUCTS[name]
        if ctypes.sizeof(cls) != size:
            problems.append(f"sizeof({name}) = {ctypes.sizeof(cls)} != {size}")
        for fname, off in offsets.items():
            got = getattr(cls, fname).offset
            if got != off:
                problems.append(f"offsetof({name}, {fname}) = {got} != {off}")
    return problems


_DEFAULT_LIB_DIRS: Tuple[str, ...] = ("/opt/homebrew/lib", "/usr/local/lib")


def _find_library(stem: str, lib_dir: Optional[str]) -> str:
    dirs: List[str] = []
    for cand in (lib_dir, os.environ.get("SKYDUPLEX_LLAMA_LIB_DIR")):
        if cand:
            dirs.append(cand)
    dirs.extend(_DEFAULT_LIB_DIRS)
    for d in dirs:
        for fname in (f"lib{stem}.dylib", f"lib{stem}.so"):
            p = Path(d) / fname
            if p.exists():
                return str(p)
    found = ctypes.util.find_library(stem)
    if found:
        return found
    raise FileNotFoundError(
        f"Could not locate lib{stem} (searched {dirs}); install llama.cpp (e.g. `brew install llama.cpp`) "
        "or set SKYDUPLEX_LLAMA_LIB_DIR."
    )


def _bind(lib: ctypes.CDLL, name: str, restype: Any, argtypes: Sequence[Any]) -> Any:
    fn = getattr(lib, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


class LlamaLib:
    """Thin typed wrapper over ``libllama`` + ``libmtmd`` (process-wide singleton)."""

    _instance: Optional["LlamaLib"] = None
    _lock = threading.Lock()

    def __init__(self, lib_dir: Optional[str] = None, verbose: bool = False) -> None:
        problems = check_ctypes_abi()
        if problems:
            raise RuntimeError("ctypes struct layout mismatch: " + "; ".join(problems))
        # torch ships its own libomp (torch/lib/libomp.dylib) while Homebrew ggml-cpu links
        # /opt/homebrew/opt/libomp; the second runtime to initialize aborts the process (OMP #15)
        # unless duplicates are allowed. Together with n_threads=1 (see LlamaCppEngineConfig) ggml
        # never runs an OpenMP parallel region, so the two runtimes never actually execute together.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        self.llama_path = _find_library("llama", lib_dir)
        self.mtmd_path = _find_library("mtmd", lib_dir)
        self.llama = ctypes.CDLL(self.llama_path)
        self.mtmd = ctypes.CDLL(self.mtmd_path)
        self.verbose = verbose or os.environ.get("SKYDUPLEX_LLAMA_VERBOSE", "") not in ("", "0")
        L, M = self.llama, self.mtmd
        P = c_void_p

        self.llama_version = _bind(L, "llama_version", c_char_p, [])
        self.llama_backend_init = _bind(L, "llama_backend_init", None, [])
        self.llama_log_set = _bind(L, "llama_log_set", None, [_LOG_CALLBACK, P])
        self.llama_model_default_params = _bind(L, "llama_model_default_params", LlamaModelParams, [])
        self.llama_context_default_params = _bind(L, "llama_context_default_params", LlamaContextParams, [])
        self.llama_model_load_from_file = _bind(L, "llama_model_load_from_file", P, [c_char_p, LlamaModelParams])
        self.llama_model_free = _bind(L, "llama_model_free", None, [P])
        self.llama_init_from_model = _bind(L, "llama_init_from_model", P, [P, LlamaContextParams])
        self.llama_free = _bind(L, "llama_free", None, [P])
        self.llama_model_get_vocab = _bind(L, "llama_model_get_vocab", P, [P])
        self.llama_model_n_embd_inp = _bind(L, "llama_model_n_embd_inp", c_int32, [P])
        self.llama_model_n_layer = _bind(L, "llama_model_n_layer", c_int32, [P])
        self.llama_model_rope_type = _bind(L, "llama_model_rope_type", c_int, [P])
        self.llama_model_is_hybrid = _bind(L, "llama_model_is_hybrid", c_bool, [P])
        self.llama_model_desc = _bind(L, "llama_model_desc", c_int32, [P, ctypes.c_char_p, c_size_t])
        self.llama_model_meta_val_str = _bind(
            L, "llama_model_meta_val_str", c_int32, [P, c_char_p, ctypes.c_char_p, c_size_t]
        )
        self.llama_vocab_n_tokens = _bind(L, "llama_vocab_n_tokens", c_int32, [P])
        self.llama_vocab_get_text = _bind(L, "llama_vocab_get_text", c_char_p, [P, llama_token])
        self.llama_vocab_eos = _bind(L, "llama_vocab_eos", llama_token, [P])
        self.llama_tokenize = _bind(
            L, "llama_tokenize", c_int32, [P, c_char_p, c_int32, POINTER(llama_token), c_int32, c_bool, c_bool]
        )
        self.llama_token_to_piece = _bind(
            L, "llama_token_to_piece", c_int32, [P, llama_token, ctypes.c_char_p, c_int32, c_int32, c_bool]
        )
        self.llama_n_ctx = _bind(L, "llama_n_ctx", c_uint32, [P])
        self.llama_n_batch = _bind(L, "llama_n_batch", c_uint32, [P])
        self.llama_n_ubatch = _bind(L, "llama_n_ubatch", c_uint32, [P])
        self.llama_get_memory = _bind(L, "llama_get_memory", P, [P])
        self.llama_memory_clear = _bind(L, "llama_memory_clear", None, [P, c_bool])
        self.llama_memory_seq_pos_max = _bind(L, "llama_memory_seq_pos_max", llama_pos, [P, llama_seq_id])
        self.llama_batch_ext_init = _bind(L, "llama_batch_ext_init", P, [P])
        self.llama_batch_ext_free = _bind(L, "llama_batch_ext_free", None, [P])
        self.llama_batch_ext_clear = _bind(L, "llama_batch_ext_clear", None, [P])
        self.llama_batch_ext_add_token = _bind(L, "llama_batch_ext_add_token", c_int32, [P, llama_seq_id, llama_token])
        self.llama_batch_ext_add_embd = _bind(L, "llama_batch_ext_add_embd", c_int32, [P, llama_seq_id, LlamaEmbd])
        self.llama_batch_ext_set_pos = _bind(L, "llama_batch_ext_set_pos", c_bool, [P, c_int32, POINTER(llama_pos)])
        self.llama_batch_ext_set_output_logits = _bind(
            L, "llama_batch_ext_set_output_logits", c_bool, [P, c_int32, c_bool]
        )
        self.llama_process = _bind(L, "llama_process", c_int32, [P, c_int, P])
        self.llama_get_logits_ith = _bind(L, "llama_get_logits_ith", POINTER(c_float), [P, c_int32])

        self.mtmd_context_params_default = _bind(M, "mtmd_context_params_default", MtmdContextParams, [])
        self.mtmd_init_from_file = _bind(M, "mtmd_init_from_file", P, [c_char_p, P, MtmdContextParams])
        self.mtmd_free = _bind(M, "mtmd_free", None, [P])
        self.mtmd_log_set = _bind(M, "mtmd_log_set", None, [_LOG_CALLBACK, P])
        self.mtmd_support_vision = _bind(M, "mtmd_support_vision", c_bool, [P])
        self.mtmd_decode_use_mrope = _bind(M, "mtmd_decode_use_mrope", c_bool, [P])
        self.mtmd_bitmap_init = _bind(M, "mtmd_bitmap_init", P, [c_uint32, c_uint32, c_void_p])
        self.mtmd_bitmap_free = _bind(M, "mtmd_bitmap_free", None, [P])
        self.mtmd_input_chunks_init = _bind(M, "mtmd_input_chunks_init", P, [])
        self.mtmd_input_chunks_size = _bind(M, "mtmd_input_chunks_size", c_size_t, [P])
        self.mtmd_input_chunks_get = _bind(M, "mtmd_input_chunks_get", P, [P, c_size_t])
        self.mtmd_input_chunks_free = _bind(M, "mtmd_input_chunks_free", None, [P])
        self.mtmd_input_chunk_get_type = _bind(M, "mtmd_input_chunk_get_type", c_int, [P])
        self.mtmd_input_chunk_get_n_tokens = _bind(M, "mtmd_input_chunk_get_n_tokens", c_size_t, [P])
        self.mtmd_input_chunk_get_tokens_image = _bind(M, "mtmd_input_chunk_get_tokens_image", P, [P])
        self.mtmd_image_tokens_get_n_pos = _bind(M, "mtmd_image_tokens_get_n_pos", llama_pos, [P])
        self.mtmd_image_tokens_get_decoder_pos = _bind(
            M, "mtmd_image_tokens_get_decoder_pos", MtmdDecoderPos, [P, llama_pos, c_size_t]
        )
        self.mtmd_tokenize_from_parts = _bind(
            M, "mtmd_tokenize_from_parts", c_int32, [P, P, POINTER(POINTER(MtmdInputPart)), c_size_t, c_bool]
        )
        self.mtmd_encode_chunk = _bind(M, "mtmd_encode_chunk", c_int32, [P, P])
        self.mtmd_get_output_embd = _bind(M, "mtmd_get_output_embd", POINTER(c_float), [P])

        self._last_level = GGML_LOG_LEVEL_ERROR

        def _log(level: int, text: Optional[bytes], _ud: Any) -> None:
            lvl = self._last_level if level == GGML_LOG_LEVEL_CONT else level
            self._last_level = lvl
            if text is None:
                return
            if self.verbose or lvl >= GGML_LOG_LEVEL_ERROR:
                sys.stderr.write(text.decode("utf-8", errors="replace"))

        self._log_cb = _LOG_CALLBACK(_log)  # keep a reference alive for the process lifetime
        self.llama_log_set(self._log_cb, None)
        self.mtmd_log_set(self._log_cb, None)
        self.llama_backend_init()

    @classmethod
    def get(cls, lib_dir: Optional[str] = None, verbose: bool = False) -> "LlamaLib":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(lib_dir=lib_dir, verbose=verbose)
            return cls._instance

    @property
    def version(self) -> str:
        raw = self.llama_version()
        return raw.decode() if raw else "unknown"


# ---------------------------------------------------------------------------
# Engine: model + context + mtmd lifecycle, chunk submission, image encoding
# ---------------------------------------------------------------------------


@dataclass
class LlamaTraceRecord:
    """One ``_forward_chunk`` submission as actually handed to ``llama_batch_ext`` (for parity dumps)."""

    reset: bool
    token_ids: List[int]
    kinds: List[int]
    pos: List[List[int]]  # [L][4] = [t, y, x, z]
    visual_rows: Optional[np.ndarray] = None  # [N_vis, D] float32 copy when trace_visual=True


@dataclass
class LlamaCppEngineConfig:
    gguf_path: str
    mmproj_path: Optional[str] = None
    n_ctx: int = 20480
    n_batch: int = 2048
    n_ubatch: int = 512
    n_gpu_layers: int = -1
    # 1 by default: torch's bundled libomp and Homebrew ggml's libomp cannot both run OpenMP
    # parallel regions in one process (measured: segfault for ubatches >~100 tokens, deadlock with
    # 4 threads). With n_threads == 1 ggml never enters an OpenMP region; Metal does the compute.
    n_threads: int = 1
    flash_attn: int = LLAMA_FLASH_ATTN_TYPE_AUTO
    mmproj_use_gpu: bool = True
    vocab_only: bool = False
    lib_dir: Optional[str] = None
    verbose: bool = False


class LlamaCppEngine:
    """Owns one llama.cpp model/context (single sequence 0) and an optional mtmd vision context."""

    def __init__(self, config: LlamaCppEngineConfig) -> None:
        self.config = config
        self.lib = LlamaLib.get(lib_dir=config.lib_dir, verbose=config.verbose)
        self.model: Optional[int] = None
        self.ctx: Optional[int] = None
        self.mctx: Optional[int] = None
        self.batch: Optional[int] = None
        self.tracker = LlamaPositionTracker()
        self.trace: Optional[List[LlamaTraceRecord]] = None
        self.trace_visual: bool = False
        self._pos1 = (llama_pos * 1)()
        self._pos4 = (llama_pos * 4)()

        lib = self.lib
        if not Path(config.gguf_path).is_file():
            raise FileNotFoundError(f"GGUF not found: {config.gguf_path}")
        mparams = lib.llama_model_default_params()
        mparams.n_gpu_layers = int(config.n_gpu_layers)
        mparams.vocab_only = bool(config.vocab_only)
        self.model = lib.llama_model_load_from_file(str(config.gguf_path).encode(), mparams)
        if not self.model:
            raise RuntimeError(f"llama_model_load_from_file failed for {config.gguf_path}")
        self.vocab = lib.llama_model_get_vocab(self.model)
        self.n_vocab = int(lib.llama_vocab_n_tokens(self.vocab))
        self.n_embd_inp = int(lib.llama_model_n_embd_inp(self.model))
        self.rope_type = int(lib.llama_model_rope_type(self.model))
        self.is_hybrid = bool(lib.llama_model_is_hybrid(self.model))
        if config.vocab_only:
            return

        try:
            cparams = lib.llama_context_default_params()
            cparams.n_ctx = int(config.n_ctx)
            cparams.n_batch = int(config.n_batch)
            cparams.n_ubatch = int(min(config.n_ubatch, config.n_batch))
            cparams.n_seq_max = 1
            cparams.flash_attn_type = int(config.flash_attn)
            cparams.no_perf = True
            if config.n_threads > 0:
                cparams.n_threads = int(config.n_threads)
                cparams.n_threads_batch = int(config.n_threads)
                if config.n_threads > 1:
                    sys.stderr.write(
                        "[llamacpp_native] warning: n_threads > 1 with torch loaded may crash or deadlock "
                        "(two OpenMP runtimes in one process)\n"
                    )
            self.ctx = lib.llama_init_from_model(self.model, cparams)
            if not self.ctx:
                raise RuntimeError("llama_init_from_model failed")
            self.mem = lib.llama_get_memory(self.ctx)
            self.n_batch = int(lib.llama_n_batch(self.ctx))
            self.batch = lib.llama_batch_ext_init(self.ctx)
            if not self.batch:
                raise RuntimeError("llama_batch_ext_init failed")

            if config.mmproj_path:
                if not Path(config.mmproj_path).is_file():
                    raise FileNotFoundError(f"mmproj not found: {config.mmproj_path}")
                mp = lib.mtmd_context_params_default()
                mp.use_gpu = bool(config.mmproj_use_gpu)
                mp.print_timings = False
                mp.warmup = False
                if config.n_threads > 0:
                    mp.n_threads = int(config.n_threads)
                self.mctx = lib.mtmd_init_from_file(str(config.mmproj_path).encode(), self.model, mp)
                if not self.mctx:
                    raise RuntimeError(f"mtmd_init_from_file failed for {config.mmproj_path}")
                if not lib.mtmd_support_vision(self.mctx):
                    raise RuntimeError("mmproj does not support vision input")
                if not lib.mtmd_decode_use_mrope(self.mctx):
                    raise RuntimeError("mmproj/model does not use M-RoPE; not a Qwen-VL style model")
        except Exception:
            self.close()
            raise

    # -- metadata ---------------------------------------------------------------------------

    def meta(self, key: str) -> Optional[str]:
        buf = ctypes.create_string_buffer(512)
        n = self.lib.llama_model_meta_val_str(self.model, key.encode(), buf, len(buf))
        return buf.value.decode("utf-8", errors="replace") if n >= 0 else None

    def describe(self) -> Dict[str, Any]:
        buf = ctypes.create_string_buffer(256)
        self.lib.llama_model_desc(self.model, buf, len(buf))
        return {
            "llama_cpp_version": self.lib.version,
            "libllama": self.lib.llama_path,
            "model_desc": buf.value.decode(errors="replace"),
            "arch": self.meta("general.architecture"),
            "rope_type": self.rope_type,
            "rope_sections": self.meta(f"{self.meta('general.architecture')}.rope.dimension_sections"),
            "is_hybrid": self.is_hybrid,
            "n_vocab": self.n_vocab,
            "n_embd_inp": self.n_embd_inp,
            "n_ctx": int(self.lib.llama_n_ctx(self.ctx)) if self.ctx else None,
            "n_batch": int(self.lib.llama_n_batch(self.ctx)) if self.ctx else None,
            "n_ubatch": int(self.lib.llama_n_ubatch(self.ctx)) if self.ctx else None,
        }

    # -- vocab ------------------------------------------------------------------------------

    def tokenize(self, text: str, *, add_special: bool = False, parse_special: bool = True) -> List[int]:
        raw = text.encode("utf-8")
        cap = max(16, len(raw) + 8)
        while True:
            buf = (llama_token * cap)()
            n = self.lib.llama_tokenize(self.vocab, raw, len(raw), buf, cap, add_special, parse_special)
            if n >= 0:
                return [int(buf[i]) for i in range(n)]
            if n == -(2**31):
                raise RuntimeError("llama_tokenize overflow")
            cap = -n

    def token_bytes(self, token_id: int, *, special: bool = True) -> bytes:
        cap = 64
        while True:
            buf = ctypes.create_string_buffer(cap)
            n = self.lib.llama_token_to_piece(self.vocab, int(token_id), buf, cap, 0, special)
            if n >= 0:
                return buf.raw[:n]
            cap = -n

    def token_text(self, token_id: int) -> str:
        raw = self.lib.llama_vocab_get_text(self.vocab, int(token_id))
        return raw.decode("utf-8", errors="replace") if raw is not None else ""

    # -- KV / recurrent state ---------------------------------------------------------------

    def reset(self) -> None:
        """Drop the whole sequence (attention KV + Gated DeltaNet recurrent/conv state)."""
        if self.ctx:
            self.lib.llama_memory_clear(self.mem, True)
        self.tracker.reset()
        if self.trace is not None:
            self.trace.append(LlamaTraceRecord(reset=True, token_ids=[], kinds=[], pos=[]))

    def kv_pos_max(self) -> int:
        return int(self.lib.llama_memory_seq_pos_max(self.mem, 0))

    def forward(
        self,
        token_ids: Sequence[int],
        position_ids_4l: Union[torch.Tensor, np.ndarray],
        visual_embeds: Optional[np.ndarray] = None,
        *,
        video_token_id: int = VIDEO_TOKEN_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
    ) -> np.ndarray:
        """Append one runner chunk to sequence 0 and return the last token's logits ``[n_vocab]``."""
        if not self.ctx:
            raise RuntimeError("LlamaCppEngine was created vocab-only or has been closed")
        plan = self.tracker.plan(
            token_ids, position_ids_4l, video_token_id=video_token_id, image_token_id=image_token_id, commit=False
        )
        n_vis = plan.num_embd
        vis: Optional[np.ndarray] = None
        if n_vis:
            if visual_embeds is None:
                raise ValueError(f"Chunk has {n_vis} visual placeholders but no visual_embeds")
            vis = np.ascontiguousarray(visual_embeds, dtype=np.float32)
            if vis.ndim != 2 or vis.shape[0] != n_vis or vis.shape[1] != self.n_embd_inp:
                raise ValueError(
                    f"visual_embeds shape {tuple(vis.shape)} != ({n_vis}, {self.n_embd_inp})"
                )
        elif visual_embeds is not None and np.asarray(visual_embeds).size:
            raise ValueError("visual_embeds given for a chunk without visual placeholders")

        self._submit(plan, vis)
        self.tracker.plan(
            token_ids, position_ids_4l, video_token_id=video_token_id, image_token_id=image_token_id, commit=True
        )
        if self.trace is not None:
            self.trace.append(
                LlamaTraceRecord(
                    reset=False,
                    token_ids=plan.token_ids.tolist(),
                    kinds=plan.kinds.tolist(),
                    pos=plan.pos.tolist(),
                    visual_rows=vis.copy() if (vis is not None and self.trace_visual) else None,
                )
            )
        ptr = self.lib.llama_get_logits_ith(self.ctx, -1)
        if not ptr:
            raise RuntimeError("llama_get_logits_ith returned NULL")
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()

    def _submit(self, plan: LlamaEntryPlan, vis: Optional[np.ndarray]) -> None:
        lib, batch = self.lib, self.batch
        n = plan.num_tokens
        d = self.n_embd_inp
        base_ptr = vis.ctypes.data if vis is not None else 0
        row_bytes = d * 4
        p1, p4 = self._pos1, self._pos4
        for start in range(0, n, self.n_batch):
            end = min(n, start + self.n_batch)
            lib.llama_batch_ext_clear(batch)
            idx = -1
            for i in range(start, end):
                if plan.kinds[i] == ENTRY_TOKEN:
                    idx = lib.llama_batch_ext_add_token(batch, 0, int(plan.token_ids[i]))
                    if idx < 0:
                        raise RuntimeError(f"llama_batch_ext_add_token failed ({idx}) for token {plan.token_ids[i]}")
                    p1[0] = int(plan.pos[i, 0])
                    ok = lib.llama_batch_ext_set_pos(batch, idx, p1)
                else:
                    row = int(plan.embd_rows[i])
                    embd = LlamaEmbd(
                        ctypes.cast(base_ptr + row * row_bytes, POINTER(c_float)), 1, d
                    )
                    idx = lib.llama_batch_ext_add_embd(batch, 0, embd)
                    if idx < 0:
                        raise RuntimeError(f"llama_batch_ext_add_embd failed ({idx})")
                    for k in range(4):
                        p4[k] = int(plan.pos[i, k])
                    ok = lib.llama_batch_ext_set_pos(batch, idx, p4)
                if not ok:
                    raise RuntimeError("llama_batch_ext_set_pos failed")
            if end == n:
                lib.llama_batch_ext_set_output_logits(batch, idx, True)
            ret = lib.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
            if ret != 0:
                raise RuntimeError(
                    f"llama_process failed with code {ret} (tokens {start}..{end} of {n}); "
                    "1 = KV cache full (increase n_ctx), -1 = invalid batch"
                )

    # -- vision -----------------------------------------------------------------------------

    def encode_image(self, rgb: np.ndarray) -> np.ndarray:
        """Encode an exact-size uint8 RGB ``[H, W, 3]`` image -> merged grid ``[H/32, W/32, D]`` float32."""
        if not self.mctx:
            raise RuntimeError("LlamaCppEngine was created without an mmproj")
        lib = self.lib
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected [H, W, 3] uint8 RGB, got {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        bmp = lib.mtmd_bitmap_init(w, h, arr.ctypes.data)
        chunks = lib.mtmd_input_chunks_init()
        try:
            part = MtmdInputPart(None, bmp)
            parts = (POINTER(MtmdInputPart) * 1)(ctypes.pointer(part))
            ret = lib.mtmd_tokenize_from_parts(self.mctx, chunks, parts, 1, False)
            if ret != 0:
                raise RuntimeError(f"mtmd_tokenize_from_parts failed with code {ret}")
            image_chunk = None
            for i in range(int(lib.mtmd_input_chunks_size(chunks))):
                ch = lib.mtmd_input_chunks_get(chunks, i)
                if lib.mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE:
                    if image_chunk is not None:
                        raise RuntimeError("mtmd produced more than one image chunk (image slicing?)")
                    image_chunk = ch
            if image_chunk is None:
                raise RuntimeError("mtmd produced no image chunk")
            n_tok = int(lib.mtmd_input_chunk_get_n_tokens(image_chunk))
            img_tokens = lib.mtmd_input_chunk_get_tokens_image(image_chunk)
            if lib.mtmd_encode_chunk(self.mctx, image_chunk) != 0:
                raise RuntimeError("mtmd_encode_chunk failed")
            out = lib.mtmd_get_output_embd(self.mctx)
            flat = np.ctypeslib.as_array(out, shape=(n_tok * self.n_embd_inp,)).copy()
            flat = flat.reshape(n_tok, self.n_embd_inp)
            ys = np.empty(n_tok, dtype=np.int64)
            xs = np.empty(n_tok, dtype=np.int64)
            for i in range(n_tok):
                p = lib.mtmd_image_tokens_get_decoder_pos(img_tokens, 0, i)
                ys[i], xs[i] = int(p.y), int(p.x)
        finally:
            lib.mtmd_input_chunks_free(chunks)
            lib.mtmd_bitmap_free(bmp)

        h_m, w_m = h // 32, w // 32
        if n_tok != h_m * w_m or ys.max() + 1 != h_m or xs.max() + 1 != w_m:
            raise RuntimeError(
                f"mtmd returned {n_tok} tokens over a {ys.max() + 1}x{xs.max() + 1} grid for a {w}x{h} "
                f"image; expected exactly {h_m}x{w_m} (mtmd resized the image?)"
            )
        grid = np.empty((h_m, w_m, self.n_embd_inp), dtype=np.float32)
        grid[ys, xs] = flat
        self.last_image_raster_order = bool(np.array_equal(ys * w_m + xs, np.arange(n_tok)))
        return grid

    # -- lifecycle --------------------------------------------------------------------------

    def close(self) -> None:
        lib = self.lib
        if self.batch:
            lib.llama_batch_ext_free(self.batch)
            self.batch = None
        if self.mctx:
            lib.mtmd_free(self.mctx)
            self.mctx = None
        if self.ctx:
            lib.llama_free(self.ctx)
            self.ctx = None
        if self.model:
            lib.llama_model_free(self.model)
            self.model = None

    def __enter__(self) -> "LlamaCppEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# HF-tokenizer-compatible adapter over the GGUF vocabulary
# ---------------------------------------------------------------------------


class LlamaVocabTokenizer:
    """Minimal HF-tokenizer surface used by the runner / tick builders, backed by the GGUF vocab.

    ``encode(text, add_special_tokens=False)`` uses ``llama_tokenize(parse_special=True)`` which, like
    the HF tokenizer, splits on registered special/added tokens. ``eos_token_id`` mirrors the HF
    checkpoint's ``tokenizer_config.json`` (``<|im_end|>``), not ``llama_vocab_eos``.
    Pass a real HF tokenizer instead if you need byte-for-byte HF behaviour on exotic text; the
    parity script compares the two on every string the protocol emits.
    """

    def __init__(self, engine: LlamaCppEngine, eos_token: str = "<|im_end|>") -> None:
        self._engine = engine
        self._vocab: Optional[Dict[str, int]] = None
        self.additional_special_tokens: List[str] = []
        self.unk_token_id = None
        self.eos_token = eos_token
        self.eos_token_id = self.get_vocab().get(eos_token, int(engine.lib.llama_vocab_eos(engine.vocab)))

    def get_vocab(self) -> Dict[str, int]:
        if self._vocab is None:
            self._vocab = {}
            for i in range(self._engine.n_vocab):
                text = self._engine.token_text(i)
                self._vocab.setdefault(text, i)
        return dict(self._vocab)

    def __len__(self) -> int:
        return int(self._engine.n_vocab)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        split_special_tokens: bool = False,
    ) -> List[int]:
        return self._engine.tokenize(
            text,
            add_special=bool(add_special_tokens),
            parse_special=not bool(split_special_tokens),
        )

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        data = b"".join(self._engine.token_bytes(int(i), special=not skip_special_tokens) for i in ids)
        return data.decode("utf-8", errors="replace")

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._engine.token_text(int(tid))

    def convert_tokens_to_ids(self, token: str) -> Optional[int]:
        assert self._vocab is not None
        return self._vocab.get(token)


# ---------------------------------------------------------------------------
# mtmd-backed drop-in for FrozenStaticPairViT
# ---------------------------------------------------------------------------


class MtmdStaticPairViT:
    """Drop-in for :class:`~skydive.perception.vit_wrapper.FrozenStaticPairViT` backed by ``libmtmd``.

    Resizing reuses ``smart_resize_128x32`` + PIL bicubic exactly like ``preprocess_frame``; the
    uint8 frame is then handed to mtmd, whose Qwen3-VL preprocessor keeps an already 32-aligned size
    unchanged, normalizes with mean/std 0.5 and feeds the static ``[I, I]`` temporal pair.
    """

    def __init__(
        self,
        engine: LlamaCppEngine,
        model_id: str = "mtmd",
        *,
        pixel_pregate_max_diff: int = 2,
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.pixel_pregate_max_diff: int = max(0, int(pixel_pregate_max_diff))
        self._last_pregate_rgb: Optional[np.ndarray] = None
        self._last_pregate_embeds: Optional[torch.Tensor] = None
        self.pregate_skips: int = 0

    def reset_pregate(self) -> None:
        self._last_pregate_rgb = None
        self._last_pregate_embeds = None

    @staticmethod
    def prepare_rgb(
        frame: FrameLike, preset: ResizePreset = "default", target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        pil_img = _to_pil_rgb(frame)
        orig_w, orig_h = pil_img.size
        out_w, out_h = smart_resize_128x32(orig_w, orig_h, preset=preset, target_size=target_size)
        if (orig_w, orig_h) != (out_w, out_h):
            pil_img = pil_img.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)
        return np.asarray(pil_img, dtype=np.uint8)

    def encode_frame(
        self,
        frame: FrameLike,
        preset: ResizePreset = "default",
        target_size: Optional[Tuple[int, int]] = None,
        pixel_pregate_max_diff: Optional[int] = None,
    ) -> torch.Tensor:
        eff_pregate = (
            self.pixel_pregate_max_diff
            if pixel_pregate_max_diff is None
            else max(0, int(pixel_pregate_max_diff))
        )
        rgb = self.prepare_rgb(frame, preset=preset, target_size=target_size)
        if (
            eff_pregate > 0
            and self._last_pregate_rgb is not None
            and self._last_pregate_embeds is not None
            and rgb.shape == self._last_pregate_rgb.shape
        ):
            max_diff = int(
                np.max(np.abs(rgb.astype(np.int16) - self._last_pregate_rgb.astype(np.int16)))
            )
            if max_diff <= eff_pregate:
                self.pregate_skips += 1
                return self._last_pregate_embeds
        emb = torch.from_numpy(self.engine.encode_image(rgb))
        if eff_pregate > 0:
            self._last_pregate_rgb = rgb.copy()
            self._last_pregate_embeds = emb
        return emb

    def encode_batch(
        self,
        frames: Sequence[FrameLike],
        preset: ResizePreset = "default",
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        return torch.stack([self.encode_frame(f, preset=preset, target_size=target_size) for f in frames], dim=0)


# ---------------------------------------------------------------------------
# Runner / SDK / backend integration
# ---------------------------------------------------------------------------


class _NullLM(nn.Module):
    """Parameter-free placeholder so ``StatefulSessionRunner.__init__`` / ``SkyDuplex`` run unchanged."""


class LlamaCppSessionRunner(StatefulSessionRunner):
    """`StatefulSessionRunner` whose only model call (`_forward_chunk`) goes to llama.cpp."""

    def __init__(
        self,
        engine: Any,
        tokenizer: Any,
        protocol_tokens: ProtocolTokens,
        vit: Optional[Any] = None,
        config: Optional[RunnerConfig] = None,
    ) -> None:
        super().__init__(model=_NullLM(), tokenizer=tokenizer, protocol_tokens=protocol_tokens, vit=vit, config=config)
        if self.config.is_qwen4 or self.config.model_family == "qwen4":
            raise NotImplementedError("Qwen4 PLE (`ple_input_ids`) is not wired into the llama.cpp backend")
        if self.config.mrope_mode == "decoupled_40_40":
            raise NotImplementedError("decoupled_40_40 text positions cannot be expressed in llama.cpp")
        self.engine = engine

    def _forward_chunk(
        self,
        token_ids: Sequence[int],
        position_ids_4l: torch.Tensor,
        ple_input_ids: Sequence[int],
        visual_embeds: Optional[torch.Tensor] = None,
        reset_cache: bool = False,
    ) -> torch.Tensor:
        del ple_input_ids  # Qwen3.5: PLE ids are identical to token ids and unused.
        if reset_cache:
            # Hybrid Gated DeltaNet state cannot drop tokens from the middle -> full clear + re-prefill.
            self.engine.reset()
            self.past_key_values = None
            self.seq_len = 0
        vis_np: Optional[np.ndarray] = None
        if visual_embeds is not None and visual_embeds.numel() > 0:
            vis_np = visual_embeds.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        logits = self.engine.forward(
            list(token_ids),
            position_ids_4l,
            vis_np,
            video_token_id=self.pt.video_token_id,
            image_token_id=self.pt.image_token_id,
        )
        self.seq_len += len(token_ids)
        self.past_key_values = self.engine  # non-None marker: the state lives in llama.cpp
        self.last_logits = torch.from_numpy(logits).unsqueeze(0)
        return self.last_logits


def resolve_protocol_tokens(tokenizer: Any, metadata: Optional[SkyDuplexMetadata] = None) -> ProtocolTokens:
    """Bind protocol tokens (no vocab growth) and cross-check against ``skyduplex_config.json`` ids."""
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=max(DEFAULT_QWEN_VOCAB_SIZE, len(tokenizer)))
    expected = dict(metadata.protocol_tokens) if metadata is not None else {}
    for tok, tid in zip(PROTOCOL_TOKENS, pt.protocol_token_ids):
        if tok in expected and int(expected[tok]) != int(tid):
            raise ValueError(f"Protocol token {tok} resolves to {tid}, metadata says {expected[tok]}")
    return pt


def _load_metadata(metadata_path: Optional[Union[str, Path]], gguf_path: Union[str, Path]) -> SkyDuplexMetadata:
    from skydive.perception.gate import detect_checkpoint_corner_anchors

    candidates: List[Path] = []
    if metadata_path is not None:
        candidates.append(Path(metadata_path))
    gguf_dir = Path(gguf_path).expanduser().parent
    candidates.append(gguf_dir / SKYDUPLEX_CONFIG_FILENAME)
    for c in candidates:
        if c.is_file():
            with open(c, "r", encoding="utf-8") as f:
                meta = SkyDuplexMetadata.from_dict(json.load(f))
            if not meta.gate_config.get("force_corner_anchors") and detect_checkpoint_corner_anchors(c.parent):
                meta.gate_config["force_corner_anchors"] = True
            return meta
    if metadata_path is not None:
        raise FileNotFoundError(f"metadata file not found: {metadata_path}")
    meta = SkyDuplexMetadata()
    if detect_checkpoint_corner_anchors(gguf_dir):
        meta.gate_config["force_corner_anchors"] = True
    return meta


class LlamaCppSkyDuplex(SkyDuplex):
    """:class:`~skydive.session.SkyDuplex` whose sessions run on llama.cpp (GGUF + mmproj).

    ``session()`` / ``step_image()`` / ``watch_video()`` are inherited unchanged; only the runner
    instance is swapped for :class:`LlamaCppSessionRunner`. One engine holds one KV sequence, so
    only one live session per instance (``start_session`` resets the state).
    """

    def __init__(
        self,
        engine: LlamaCppEngine,
        tokenizer: Any,
        protocol_tokens: ProtocolTokens,
        vit: Any,
        metadata: SkyDuplexMetadata,
        *,
        source: str,
        reasoning_effort: Optional[ReasoningEffort] = None,
    ) -> None:
        loaded = LoadedSkyDuplex(
            model=_NullLM(),
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            vit=vit,
            metadata=metadata,
            source=source,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        super().__init__(loaded, default_reasoning_effort=reasoning_effort)
        self.engine = engine

    @classmethod
    def from_gguf(
        cls,
        gguf_path: Union[str, Path],
        mmproj_path: Union[str, Path],
        *,
        metadata_path: Optional[Union[str, Path]] = None,
        tokenizer: Any = None,
        n_ctx: int = 20480,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_gpu_layers: int = -1,
        n_threads: int = 1,
        reasoning_effort: Optional[ReasoningEffort] = None,
        lib_dir: Optional[str] = None,
        verbose: bool = False,
    ) -> "LlamaCppSkyDuplex":
        gguf_path = Path(gguf_path).expanduser()
        metadata = _load_metadata(metadata_path, gguf_path)
        if metadata.model_family != "qwen3_5":
            raise NotImplementedError(f"model_family={metadata.model_family!r} is not supported (Qwen3.5 only)")
        engine = LlamaCppEngine(
            LlamaCppEngineConfig(
                gguf_path=str(gguf_path),
                mmproj_path=str(Path(mmproj_path).expanduser()),
                n_ctx=n_ctx,
                n_batch=n_batch,
                n_ubatch=n_ubatch,
                n_gpu_layers=n_gpu_layers,
                n_threads=n_threads,
                lib_dir=lib_dir,
                verbose=verbose,
            )
        )
        try:
            tok = tokenizer if tokenizer is not None else LlamaVocabTokenizer(engine)
            pt = resolve_protocol_tokens(tok, metadata)
            if not metadata.protocol_tokens:
                metadata.protocol_tokens = dict(zip(PROTOCOL_TOKENS, pt.protocol_token_ids))
            vit = MtmdStaticPairViT(engine, model_id=str(mmproj_path))
            return cls(engine, tok, pt, vit, metadata, source=str(gguf_path), reasoning_effort=reasoning_effort)
        except Exception:
            engine.close()
            raise

    def session(self, goal: Optional[str] = None, **kwargs: Any) -> StreamSession:  # type: ignore[override]
        sess = super().session(goal, **kwargs)
        base = sess._runner
        sess._runner = LlamaCppSessionRunner(
            self.engine, base.tokenizer, base.pt, vit=base.vit, config=base.config
        )
        return sess

    def close(self) -> None:
        self.engine.close()


class LlamaCppNativeBackend(LocalPyTorchBackend):
    """``MacAgentBackend`` running the native SkyDuplex stream on llama.cpp (GGUF + mmproj, Metal).

    Session driving (``step_frame`` / ``verify_action`` / ``send_user_input``) is inherited from
    :class:`~skydive.mac.backends.LocalPyTorchBackend`, so both local backends feed the model through
    the same :class:`~skydive.session.StreamSession` / runner code path.
    """

    def __init__(
        self,
        gguf_path: Optional[str] = None,
        mmproj_path: Optional[str] = None,
        *,
        metadata_path: Optional[str] = None,
        n_ctx: int = 20480,
        ctx_size: int = 16384,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_gpu_layers: int = -1,
        n_threads: int = 1,
        temperature: float = 0.0,
        target_size: Optional[Tuple[int, int]] = None,
        pixel_pregate_max_diff: int = 2,
        agent: Optional[LlamaCppSkyDuplex] = None,
        tokenizer: Any = None,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            model_path=None,
            temperature=temperature,
            target_size=target_size,
            ctx_size=int(ctx_size),
            pixel_pregate_max_diff=pixel_pregate_max_diff,
            agent=agent,
        )
        self.gguf_path = gguf_path
        self.mmproj_path = mmproj_path
        self.metadata_path = metadata_path
        self.engine_kwargs: Dict[str, Any] = dict(
            n_ctx=max(int(n_ctx), int(ctx_size)),
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=verbose,
        )
        self.tokenizer = tokenizer
        self._owns_agent = agent is None

    def connect(
        self,
        goal: Optional[str],
        mode: str = "gui",
        screen_info: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._agent is None:
            if not self.gguf_path or not self.mmproj_path:
                raise ValueError("LlamaCppNativeBackend requires gguf_path and mmproj_path")
            self._agent = LlamaCppSkyDuplex.from_gguf(
                self.gguf_path,
                self.mmproj_path,
                metadata_path=self.metadata_path,
                tokenizer=self.tokenizer,
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
                **self.engine_kwargs,
            )
            self._owns_agent = True
        info = super().connect(goal, mode=mode, screen_info=screen_info, reasoning_effort=reasoning_effort)
        info["engine"] = "llamacpp_native"
        info["llama_cpp"] = self._agent.engine.describe()
        return info

    def close(self) -> None:
        super().close()
        if self._owns_agent and self._agent is not None:
            self._agent.close()
            self._agent = None


# ---------------------------------------------------------------------------
# CLI: same flags as `skyduplex mac`, backend forced to llama.cpp native
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m skydive.mac.llamacpp_native --goal ... --gguf X.gguf --mmproj mmproj.gguf``.

    Accepts the ``skyduplex mac`` flags (``--backend`` is ignored). Dry-run unless ``--execute``.
    """
    from skydive.mac.client import MacClientConfig, MacDesktopAgent, build_mac_parser

    parser = build_mac_parser()
    parser.prog = "python -m skydive.mac.llamacpp_native"
    parser.add_argument("--skyduplex-config", default=None, help="Path to skyduplex_config.json (optional).")
    parser.add_argument("--n-batch", type=int, default=2048, help="llama.cpp logical batch size.")
    parser.add_argument("--n-ubatch", type=int, default=512, help="llama.cpp physical batch size.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.goal:
        parser.error("--goal is required")
    if not args.gguf or not args.mmproj:
        parser.error("--gguf and --mmproj are required for the llama.cpp native backend")
    # Observer flags of `skyduplex mac` (overlay / recorder / replay) are not wired here; fail loudly.
    unsupported = [f"--{name}" for name in ("viz", "record", "replay") if getattr(args, name, None)]
    if unsupported:
        parser.error(f"{', '.join(unsupported)} not supported by this entry point")

    cfg = MacClientConfig(
        backend="local",
        mode=args.mode,
        fps=args.fps,
        max_wait_s=args.max_wait,
        capture_backend=args.capture_backend,
        display_index=args.display,
        dry_run=not bool(args.execute),
        confirm_risky=not bool(args.no_confirm_risky),
        reasoning_effort=args.effort,
        temperature=args.temperature,
        ctx_size=args.ctx_size,
        n_gpu_layers=args.ngl,
    )
    backend = LlamaCppNativeBackend(
        args.gguf,
        args.mmproj,
        metadata_path=args.skyduplex_config,
        n_ctx=max(int(args.ctx_size), 20480),
        ctx_size=int(args.ctx_size),
        n_batch=args.n_batch,
        n_ubatch=args.n_ubatch,
        n_gpu_layers=args.ngl,
        temperature=args.temperature,
        target_size=cfg.target_size,
    )
    agent = MacDesktopAgent(cfg, backend=backend)
    try:
        agent.run(goal=args.goal, max_ticks=args.max_ticks, interactive_stdin=not bool(args.no_stdin))
    finally:
        backend.close()
    return 0


__all__ = [
    "ENTRY_EMBD",
    "ENTRY_TOKEN",
    "LlamaCppEngine",
    "LlamaCppEngineConfig",
    "LlamaCppNativeBackend",
    "LlamaCppSessionRunner",
    "LlamaCppSkyDuplex",
    "LlamaEntryPlan",
    "LlamaLib",
    "LlamaPositionTracker",
    "LlamaTraceRecord",
    "LlamaVocabTokenizer",
    "MtmdStaticPairViT",
    "check_ctypes_abi",
    "llama_causal_mask_from_keys",
    "main",
    "resolve_protocol_tokens",
]


if __name__ == "__main__":
    raise SystemExit(main())
