"""GGUF + mmproj + Ollama Modelfile export helper for standalone SkyDuplex HF checkpoints.

Zero ``torch`` / ``transformers`` imports: inspects safetensors headers directly via
binary struct reads, validates standalone checkpoint readiness (``config.json``,
``visual.*`` tensors, ``preprocessor_config.json``, and the 8 bound protocol tokens
``248077..248084``), and generates or runs ``llama.cpp`` conversion, quantization,
``--mmproj`` vision projector export, and Ollama ``Modelfile`` artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skydive.protocol.tokens import (
    ACT_END,
    NOTE_END,
    PROTOCOL_TOKENS,
    SAY_END,
    SLEEP_TOKEN,
    WAIT_TOKEN,
)

EXPECTED_PROTOCOL_TOKEN_START_ID: int = 248077
EXPECTED_PROTOCOL_TOKEN_END_ID: int = 248084
EXPECTED_PROTOCOL_TOKEN_IDS: Dict[str, int] = {
    tok: EXPECTED_PROTOCOL_TOKEN_START_ID + idx for idx, tok in enumerate(PROTOCOL_TOKENS)
}

GGUF_STOP_TOKENS: Tuple[str, ...] = (
    ACT_END,
    SAY_END,
    WAIT_TOKEN,
    SLEEP_TOKEN,
    NOTE_END,
    "<|im_end|>",
)

DEFAULT_GUI_SYSTEM_PROMPT: str = "You are Skydive, a real-time full-duplex GUI agent."


def _read_safetensors_keys(path: Path) -> List[str]:
    """Read tensor key names from a ``.safetensors`` file header without loading tensors."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors metadata in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return [str(k) for k in header.keys() if k != "__metadata__"]


def _inspect_safetensors_keys(hf_dir: Path) -> Tuple[List[str], List[str]]:
    """Return ``(all_keys, visual_keys)`` from ``model.safetensors.index.json`` or ``*.safetensors``."""
    idx_file = hf_dir / "model.safetensors.index.json"
    all_keys: List[str] = []

    if idx_file.is_file():
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        if isinstance(weight_map, dict) and weight_map:
            all_keys = sorted(str(k) for k in weight_map.keys())
    if not all_keys:
        shards = sorted(
            p for p in hf_dir.glob("*.safetensors") if p.name != "adapter_model.safetensors"
        )
        key_set: set[str] = set()
        for shard in shards:
            key_set.update(_read_safetensors_keys(shard))
        all_keys = sorted(key_set)

    visual_keys = [k for k in all_keys if k.startswith("visual.") or ".visual." in k]
    return all_keys, visual_keys


def _extract_protocol_token_ids(hf_dir: Path) -> Dict[str, int]:
    """Extract the 8 SkyDuplex protocol token IDs purely from tokenizer JSON files."""
    found: Dict[str, int] = {}

    tok_json = hf_dir / "tokenizer.json"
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
        tok_cfg = hf_dir / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                data = json.loads(tok_cfg.read_text(encoding="utf-8"))
                dec = data.get("added_tokens_decoder") or {}
                if isinstance(dec, dict):
                    for tid_str, meta in dec.items():
                        content = meta.get("content") if isinstance(meta, dict) else None
                        if content in PROTOCOL_TOKENS and content not in found:
                            found[str(content)] = int(tid_str)
            except Exception:
                pass

    if len(found) < len(PROTOCOL_TOKENS):
        added = hf_dir / "added_tokens.json"
        if added.is_file():
            try:
                data = json.loads(added.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for tok in PROTOCOL_TOKENS:
                        if tok not in found and tok in data:
                            found[tok] = int(data[tok])
            except Exception:
                pass

    return {tok: found[tok] for tok in PROTOCOL_TOKENS if tok in found}


def validate_hf_dir_for_gguf(hf_dir: Path | str) -> Dict[str, Any]:
    """Validate that ``hf_dir`` is a standalone SkyDuplex checkpoint ready for GGUF + mmproj export.

    Checks:
    1. ``config.json`` exists and is valid JSON.
    2. ``visual.*`` weights exist in safetensors (required for ``--mmproj``).
    3. ``preprocessor_config.json`` exists (required by ``convert_hf_to_gguf.py --mmproj``).
    4. All 8 SkyDuplex protocol tokens are bound in the tokenizer at ``248077..248084``.
    """
    root = Path(hf_dir)
    errors: List[str] = []
    warnings: List[str] = []

    if not root.is_dir():
        return {
            "valid": False,
            "hf_dir": str(root),
            "errors": [f"Checkpoint directory does not exist: {root}"],
            "warnings": [],
            "has_config": False,
            "has_preprocessor_config": False,
            "has_visual_weights": False,
            "total_tensor_count": 0,
            "visual_tensor_count": 0,
            "protocol_tokens": {},
            "protocol_tokens_in_expected_range": False,
        }

    # 1. config.json
    cfg_path = root / "config.json"
    has_config = cfg_path.is_file()
    model_type = ""
    architectures: List[str] = []
    has_vision_config = False
    if not has_config:
        errors.append("Missing required config.json.")
    else:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_type = str(cfg.get("model_type", ""))
            architectures = [str(a) for a in (cfg.get("architectures") or [])]
            has_vision_config = isinstance(cfg.get("vision_config"), dict)
            if not has_vision_config:
                warnings.append("config.json does not contain a 'vision_config' block.")
        except Exception as exc:
            errors.append(f"Invalid config.json: {exc}")

    # 2. Safetensors + visual.* weights
    all_keys: List[str] = []
    visual_keys: List[str] = []
    try:
        all_keys, visual_keys = _inspect_safetensors_keys(root)
    except Exception as exc:
        errors.append(f"Failed to read safetensors weights: {exc}")

    if not all_keys:
        errors.append("No safetensors weight tensors found (run standalone HF export first).")
    has_visual_weights = len(visual_keys) > 0
    if not has_visual_weights:
        errors.append(
            "Missing 'visual.*' weights in safetensors; run scripts/export_hf_checkpoint.py "
            "to merge frozen base ViT weights before GGUF --mmproj export."
        )

    # 3. preprocessor_config.json
    preproc_path = root / "preprocessor_config.json"
    has_preprocessor_config = preproc_path.is_file()
    if not has_preprocessor_config:
        errors.append(
            "Missing preprocessor_config.json (required by convert_hf_to_gguf.py --mmproj)."
        )

    # 4. All 8 protocol tokens (248077..248084)
    proto_ids = _extract_protocol_token_ids(root)
    missing_tokens = [tok for tok in PROTOCOL_TOKENS if tok not in proto_ids]
    in_expected_range = False
    if missing_tokens:
        errors.append(f"Missing bound SkyDuplex protocol tokens in tokenizer: {missing_tokens}")
    else:
        ids_set = set(proto_ids.values())
        expected_set = set(range(EXPECTED_PROTOCOL_TOKEN_START_ID, EXPECTED_PROTOCOL_TOKEN_END_ID + 1))
        in_expected_range = (len(ids_set) == 8) and (ids_set == expected_set)
        if not in_expected_range:
            errors.append(
                f"Protocol token IDs {proto_ids} do not match expected range "
                f"{EXPECTED_PROTOCOL_TOKEN_START_ID}..{EXPECTED_PROTOCOL_TOKEN_END_ID}."
            )

    return {
        "valid": len(errors) == 0,
        "hf_dir": str(root),
        "model_type": model_type,
        "architectures": architectures,
        "has_config": has_config,
        "has_vision_config": has_vision_config,
        "has_preprocessor_config": has_preprocessor_config,
        "has_visual_weights": has_visual_weights,
        "total_tensor_count": len(all_keys),
        "visual_tensor_count": len(visual_keys),
        "protocol_tokens": proto_ids,
        "expected_protocol_token_range": [
            EXPECTED_PROTOCOL_TOKEN_START_ID,
            EXPECTED_PROTOCOL_TOKEN_END_ID,
        ],
        "protocol_tokens_in_expected_range": in_expected_range,
        "errors": errors,
        "warnings": warnings,
    }


def render_ollama_modelfile(
    gguf_filename: str,
    *,
    num_ctx: int = 16384,
    temperature: float = 0.0,
    system_prompt: str = DEFAULT_GUI_SYSTEM_PROMPT,
    mmproj_filename: Optional[str] = None,
) -> str:
    """Render a clean Ollama ``Modelfile`` referencing the exported GGUF + SkyDuplex stop tokens."""
    lines = [
        "# SkyDuplex Ollama Modelfile",
        "# Note: For persistent slot_id=0 + cache_prompt KV reuse on Apple Silicon,",
        "# llama-server (--backend gguf) is recommended; Ollama (--backend ollama)",
        "# provides a convenient alternative runtime.",
        f"FROM ./{gguf_filename}",
    ]
    if mmproj_filename:
        lines.append(f"# Multimodal vision projector companion: ./{mmproj_filename}")
    lines.extend(
        [
            "",
            f"PARAMETER num_ctx {int(num_ctx)}",
            f"PARAMETER temperature {float(temperature):g}",
        ]
    )
    for stop_tok in GGUF_STOP_TOKENS:
        lines.append(f'PARAMETER stop "{stop_tok}"')
    lines.extend(
        [
            "",
            f'SYSTEM """{system_prompt}"""',
            "",
        ]
    )
    return "\n".join(lines)


def _resolve_llama_cpp_tools(llama_cpp_dir: Optional[Path | str]) -> Tuple[str, str]:
    if llama_cpp_dir is not None:
        base = Path(llama_cpp_dir)
        convert_script = str(base / "convert_hf_to_gguf.py")
        quant_candidates = (
            base / "build" / "bin" / "llama-quantize",
            base / "build" / "llama-quantize",
            base / "llama-quantize",
        )
        quant_bin = next(
            (str(p) for p in quant_candidates if p.is_file()),
            shutil.which("llama-quantize") or str(quant_candidates[0]),
        )
        return convert_script, quant_bin

    convert_script = shutil.which("convert_hf_to_gguf.py") or "convert_hf_to_gguf.py"
    quant_bin = shutil.which("llama-quantize") or "llama-quantize"
    return convert_script, quant_bin


def build_gguf_commands(
    hf_dir: Path | str,
    output_dir: Path | str,
    *,
    llama_cpp_dir: Optional[Path | str] = None,
    outtype: str = "bf16",
    quantize: Optional[str] = "Q4_K_M",
    mmproj_outtype: str = "f16",
    python_executable: Optional[str] = None,
    ctx_size: int = 16384,
    n_gpu_layers: int = -1,
    host: str = "127.0.0.1",
    port: int = 8080,
    ollama_model_name: str = "skyduplex",
) -> Dict[str, Any]:
    """Build exact llama.cpp GGUF conversion, quantization, mmproj, launch, and Ollama Modelfile plan."""
    src_dir = Path(hf_dir)
    out_dir = Path(output_dir)
    py_exe = python_executable or sys.executable
    convert_script, quant_bin = _resolve_llama_cpp_tools(llama_cpp_dir)

    stem = src_dir.name or "skyduplex"
    outtype_clean = str(outtype).strip().lower()
    mmproj_clean = str(mmproj_outtype).strip().lower()
    quant_clean = (
        None
        if (quantize is None or str(quantize).strip().lower() in ("", "none", "false"))
        else str(quantize).strip()
    )

    base_gguf = out_dir / f"{stem}-{outtype_clean.upper()}.gguf"
    quantized_gguf = out_dir / f"{stem}-{quant_clean}.gguf" if quant_clean else None
    final_gguf = quantized_gguf if quantized_gguf is not None else base_gguf
    mmproj_gguf = out_dir / f"mmproj-{mmproj_clean.upper()}.gguf"
    modelfile_path = out_dir / "Modelfile"

    convert_main_cmd: List[str] = [
        py_exe,
        convert_script,
        str(src_dir),
        "--outfile",
        str(base_gguf),
        "--outtype",
        outtype_clean,
    ]
    # Qwen3.5 checkpoints exported with dropped MTP (mtp_num_hidden_layers == 0 and no mtp.* tensors)
    # require `--no-nextn` on newer llama.cpp `convert_hf_to_gguf.py` to avoid `opt_num_mtp_layers != 0`.
    try:
        cfg_path = src_dir / "config.json"
        if cfg_path.is_file():
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            txt_cfg = cfg_data.get("text_config") or {}
            mtype = str(cfg_data.get("model_type") or "").lower()
            n_mtp = cfg_data.get("mtp_num_hidden_layers", txt_cfg.get("mtp_num_hidden_layers", None))
            if "qwen3_5" in mtype and n_mtp == 0:
                cs_path = Path(convert_script)
                if not cs_path.is_file() or "--no-nextn" in cs_path.read_text(encoding="utf-8", errors="ignore"):
                    convert_main_cmd.append("--no-nextn")
    except Exception:
        pass
    quantize_cmd: Optional[List[str]] = (
        [quant_bin, str(base_gguf), str(quantized_gguf), quant_clean]
        if (quantized_gguf is not None and quant_clean is not None)
        else None
    )
    convert_mmproj_cmd: List[str] = [
        py_exe,
        convert_script,
        str(src_dir),
        "--mmproj",
        "--outfile",
        str(mmproj_gguf),
        "--outtype",
        mmproj_clean,
    ]

    llama_server_cmd: List[str] = [
        "llama-server",
        "-m",
        str(final_gguf),
        "--mmproj",
        str(mmproj_gguf),
        "--ctx-size",
        str(int(ctx_size)),
        "-ngl",
        str(int(n_gpu_layers)),
        "--flash-attn",
        "on",
        "--special",
        "--host",
        str(host),
        "--port",
        str(int(port)),
    ]
    mac_client_cmd: List[str] = [
        "skyduplex",
        "mac",
        "--backend",
        "gguf",
        "--llama-url",
        f"http://{host}:{int(port)}",
        "--goal",
        "Open Safari and search for SkyDuplex.",
    ]
    mac_client_managed_cmd: List[str] = [
        "skyduplex",
        "mac",
        "--backend",
        "gguf",
        "--gguf",
        str(final_gguf),
        "--mmproj",
        str(mmproj_gguf),
        "--goal",
        "Open Safari and search for SkyDuplex.",
    ]
    ollama_create_cmd: List[str] = [
        "ollama",
        "create",
        ollama_model_name,
        "-f",
        str(modelfile_path),
    ]
    mac_client_ollama_cmd: List[str] = [
        "skyduplex",
        "mac",
        "--backend",
        "ollama",
        "--ollama-model",
        ollama_model_name,
        "--goal",
        "Open Safari and search for SkyDuplex.",
    ]

    modelfile_content = render_ollama_modelfile(
        final_gguf.name,
        num_ctx=ctx_size,
        temperature=0.0,
        mmproj_filename=mmproj_gguf.name,
    )

    commands: Dict[str, Any] = {
        "convert_main": convert_main_cmd,
        "quantize": quantize_cmd,
        "convert_mmproj": convert_mmproj_cmd,
        "llama_server": llama_server_cmd,
        "mac_client": mac_client_cmd,
        "mac_client_managed": mac_client_managed_cmd,
        "ollama_create": ollama_create_cmd,
        "mac_client_ollama": mac_client_ollama_cmd,
    }
    shell_commands: Dict[str, Optional[str]] = {
        k: (shlex.join(v) if isinstance(v, list) else None)
        for k, v in commands.items()
    }

    steps: List[Tuple[str, List[str]]] = [("convert_main", convert_main_cmd)]
    if quantize_cmd is not None:
        steps.append(("quantize", quantize_cmd))
    steps.append(("convert_mmproj", convert_mmproj_cmd))

    return {
        "hf_dir": str(src_dir),
        "output_dir": str(out_dir),
        "outputs": {
            "base_gguf": str(base_gguf),
            "quantized_gguf": str(quantized_gguf) if quantized_gguf is not None else None,
            "final_gguf": str(final_gguf),
            "mmproj_gguf": str(mmproj_gguf),
            "modelfile": str(modelfile_path),
        },
        "commands": commands,
        "shell_commands": shell_commands,
        "steps": steps,
        "modelfile_content": modelfile_content,
    }


def export_gguf(
    hf_dir: Path | str,
    output_dir: Path | str,
    *,
    llama_cpp_dir: Optional[Path | str] = None,
    outtype: str = "bf16",
    quantize: Optional[str] = "Q4_K_M",
    mmproj_outtype: str = "f16",
    dry_run: bool = False,
    keep_base_gguf: bool = True,
    skip_validate: bool = False,
    ctx_size: int = 16384,
    n_gpu_layers: int = -1,
    host: str = "127.0.0.1",
    port: int = 8080,
    ollama_model_name: str = "skyduplex",
) -> Dict[str, Any]:
    """Validate a standalone HF checkpoint and export GGUF + mmproj + Ollama Modelfile."""
    src_dir = Path(hf_dir)
    out_dir = Path(output_dir)

    validation = validate_hf_dir_for_gguf(src_dir)
    if not skip_validate and not validation["valid"]:
        err_lines = "\n".join(f"  - {e}" for e in validation["errors"])
        raise ValueError(f"HF checkpoint {src_dir} failed GGUF export validation:\n{err_lines}")

    plan = build_gguf_commands(
        src_dir,
        out_dir,
        llama_cpp_dir=llama_cpp_dir,
        outtype=outtype,
        quantize=quantize,
        mmproj_outtype=mmproj_outtype,
        ctx_size=ctx_size,
        n_gpu_layers=n_gpu_layers,
        host=host,
        port=port,
        ollama_model_name=ollama_model_name,
    )

    if dry_run:
        return {
            "dry_run": True,
            "executed_steps": [],
            "validation": validation,
            **plan,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    executed_steps: List[str] = []
    for step_name, cmd in plan["steps"]:
        subprocess.run(cmd, check=True)
        executed_steps.append(step_name)

    modelfile_path = Path(plan["outputs"]["modelfile"])
    modelfile_path.write_text(plan["modelfile_content"], encoding="utf-8")

    # F-P1-12: Write skyduplex_config.json alongside GGUF/mmproj so Mac llamacpp_native
    # auto-detects force_corner_anchors, G3 gate config, native AR (grid_hw=None), and C2 compaction!
    from skydive.model_loader import (
        SKYDUPLEX_CONFIG_FILENAME,
        SkyDuplexMetadata,
        infer_model_family,
    )
    from skydive.perception.gate import detect_checkpoint_corner_anchors

    cfg_dst = out_dir / SKYDUPLEX_CONFIG_FILENAME
    src_cfg = src_dir / SKYDUPLEX_CONFIG_FILENAME
    has_corners = detect_checkpoint_corner_anchors(src_dir)
    if src_cfg.is_file():
        meta = SkyDuplexMetadata.from_dict(json.loads(src_cfg.read_text(encoding="utf-8")))
        if has_corners:
            meta.gate_config["force_corner_anchors"] = True
        # Ensure GGUF sidecar never inherits legacy fixed 16:9 grid_hw ([22, 40]) onto Retina displays
        for mode_entry in (meta.modes or {}).values():
            if isinstance(mode_entry, dict):
                mode_entry["grid_hw"] = None
                mode_entry["resolution"] = None
    else:
        meta = SkyDuplexMetadata(
            model_family=infer_model_family(validation.get("model_type") or str(src_dir)),
            protocol_tokens=dict(validation.get("protocol_tokens") or {}),
            gate_config={
                "tau_sem_floor": 0.0274,
                "k_sigma": 3.0,
                "k_sigma_lossy": 1.82,
                "keyframe_dirty_ratio": 0.25,
                "keyframe_max_dirty_quads": 48,
                "force_corner_anchors": has_corners,
            },
        )
    cfg_dst.write_text(json.dumps(meta.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plan["outputs"]["skyduplex_config"] = str(cfg_dst)

    if not keep_base_gguf and plan["outputs"]["quantized_gguf"]:
        base_path = Path(plan["outputs"]["base_gguf"])
        if base_path.is_file() and base_path != Path(plan["outputs"]["final_gguf"]):
            base_path.unlink()

    return {
        "dry_run": False,
        "executed_steps": executed_steps,
        "validation": validation,
        **plan,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_gguf",
        description="Validate a standalone SkyDuplex HF checkpoint and export GGUF + mmproj + Ollama Modelfile.",
    )
    parser.add_argument("--hf-dir", required=True, help="Standalone exported HF checkpoint directory.")
    parser.add_argument("--output-dir", required=True, help="Destination directory for GGUF, mmproj, and Modelfile.")
    parser.add_argument("--llama-cpp-dir", default=None, help="Path to local llama.cpp checkout containing convert_hf_to_gguf.py.")
    parser.add_argument("--outtype", default="bf16", help="Base GGUF output type before quantization (default: bf16).")
    parser.add_argument("--quantize", default="Q4_K_M", help="Target quantization (e.g. Q4_K_M, Q8_0, or 'none').")
    parser.add_argument("--mmproj-outtype", default="f16", help="Vision projector GGUF type (default: f16).")
    parser.add_argument("--ctx-size", type=int, default=16384, help="Recommended context size (default: 16384).")
    parser.add_argument("--ngl", type=int, default=-1, help="GPU offload layers for llama-server (default: -1 = all).")
    parser.add_argument("--ollama-model", default="skyduplex", help="Ollama model name for Modelfile commands.")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Validate and print commands without executing.")
    parser.add_argument("--remove-base-gguf", action="store_true", default=False, help="Delete intermediate unquantized GGUF after quantization.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print plan/result as JSON.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = export_gguf(
        args.hf_dir,
        args.output_dir,
        llama_cpp_dir=args.llama_cpp_dir,
        outtype=args.outtype,
        quantize=args.quantize,
        mmproj_outtype=args.mmproj_outtype,
        dry_run=bool(args.dry_run),
        keep_base_gguf=not bool(args.remove_base_gguf),
        ctx_size=args.ctx_size,
        n_gpu_layers=args.ngl,
        ollama_model_name=args.ollama_model,
    )
    if args.as_json:
        printable = {k: v for k, v in result.items() if k != "steps"}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
    else:
        mode_tag = "DRY-RUN" if result["dry_run"] else "EXPORTED"
        print(f"SkyDuplex GGUF Export [{mode_tag}]")
        print(f"  Main GGUF   : {result['outputs']['final_gguf']}")
        print(f"  MMProj GGUF : {result['outputs']['mmproj_gguf']}")
        print(f"  Modelfile   : {result['outputs']['modelfile']}")
        print("\nConversion commands:")
        for key in ("convert_main", "quantize", "convert_mmproj"):
            cmd_str = result["shell_commands"].get(key)
            if cmd_str:
                print(f"  [{key}] {cmd_str}")
        print("\nRun on Apple Silicon (recommended: llama-server with persistent KV cache):")
        print(f"  {result['shell_commands']['llama_server']}")
        print(f"  {result['shell_commands']['mac_client']}")
        print("\nOptional Ollama runtime:")
        print(f"  {result['shell_commands']['ollama_create']}")
        print(f"  {result['shell_commands']['mac_client_ollama']}")
    return 0


__all__ = [
    "DEFAULT_GUI_SYSTEM_PROMPT",
    "EXPECTED_PROTOCOL_TOKEN_END_ID",
    "EXPECTED_PROTOCOL_TOKEN_IDS",
    "EXPECTED_PROTOCOL_TOKEN_START_ID",
    "GGUF_STOP_TOKENS",
    "build_gguf_commands",
    "build_parser",
    "export_gguf",
    "main",
    "render_ollama_modelfile",
    "validate_hf_dir_for_gguf",
]


if __name__ == "__main__":
    raise SystemExit(main())
