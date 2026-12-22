"""Stage 0 Gate G1 & G1b: Qwen4 QSA latest-quad recall under 10 keyframes + PLE/cache parity.

Blueprint §8.2 (G1 & G1b — runs if Qwen4 passes G5):
- G1: Build a ~16K streaming sequence containing 10 full scrolling keyframes + 3–5 same-position
  quad overwrites where the latest overwrite carries the query answer.
  Compare frozen Qwen4 QSA recall against a dense control (old superseded keyframes pruned so
  sequence stays within QSA's 2,048-token indexer budget).
  Hard Gate: `latest_quad_recall >= 0.90` AND `(dense_control - qsa_16k) <= 0.03`.
- G1b: Compare NLL with exact `ple_input_ids` (real text IDs + `VIDEO_TOKEN_ID=248057`) vs
  corrupted `EOS`-filled `ple_input_ids`, AND run full-forward vs incremental-decode logit parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.ticks import build_visual_tick, full_grid_quad_coords
from skydive.protocol.tokens import VIDEO_TOKEN_ID, bind_protocol_tokens
from skydive.runner.stateful_runner import (
    _forward_lm_with_embeds,
    _scatter_visual_embeds,
    verify_incremental_logit_parity,
)


def _load_legible_font(size: int = 24) -> Any:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _make_overwrite_frame(
    width: int,
    height: int,
    bg_rgb: Tuple[int, int, int],
    code_text: str,
    box_quad_row: int = 8,
    box_quad_col: int = 12,
) -> Image.Image:
    """Render a synthetic desktop frame with a legible 24pt target readout inside a 2x4 quad box."""
    img = Image.new("RGB", (width, height), color=bg_rgb)
    draw = ImageDraw.Draw(img)
    x0 = box_quad_col * 32
    y0 = box_quad_row * 32
    draw.rectangle([x0, y0, x0 + 128, y0 + 64], fill=(255, 255, 255), outline=(0, 0, 0), width=3)
    draw.text((x0 + 12, y0 + 18), code_text, fill=(0, 0, 0), font=_load_legible_font(24))
    return img


def _resolve_model_vocab_size(model: Any) -> int:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    vsize = getattr(text_cfg, "vocab_size", None)
    if vsize is not None:
        return int(vsize)
    if hasattr(model, "get_input_embeddings"):
        return int(model.get_input_embeddings().weight.shape[0])
    return 248320


def build_g1_stream_sequence(
    vit: FrozenStaticPairViT,
    tokenizer: Any,
    num_keyframes: int = 18,
    num_overwrites: int = 4,
    grid_hw: Tuple[int, int] = (22, 40),
    include_stale_keyframes: bool = True,
    seed: int = 0,
    model_vocab_size: int = 248320,
) -> Dict[str, Any]:
    """Construct a ~16K stream with `num_keyframes` full frames + `num_overwrites` same-slot quad updates."""
    rng = np.random.RandomState(seed)
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=model_vocab_size)
    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32

    all_ids: List[int] = [
        int(i)
        for i in tokenizer.encode(
            "You are watching a live desktop stream. Report the LATEST code shown in the white box.\n",
            add_special_tokens=False,
        )
    ]
    all_coords: List[Tuple[int, int]] = []
    embed_chunks: List[torch.Tensor] = []
    chunk_ids: List[List[int]] = [list(all_ids)]
    chunk_coords: List[Optional[List[Tuple[int, int]]]] = [None]
    chunk_embeds: List[Optional[torch.Tensor]] = [None]

    all_quads = full_grid_quad_coords(h_m, w_m)
    t_sec = 0.0

    n_kf = num_keyframes if include_stale_keyframes else 1
    for k in range(n_kf):
        bg = tuple(int(c) for c in rng.randint(40, 200, size=3))
        old_code = f"{1000 + seed * 100 + k}"
        img = _make_overwrite_frame(width, height, bg, old_code)
        embeds = vit.encode_frame(img, target_size=(width, height))
        tick = build_visual_tick(
            l_before=len(all_ids),
            timestamp_sec=t_sec,
            quad_coords=all_quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=True,
        )
        flat = embeds.reshape(h_m * w_m, -1)
        all_ids.extend(tick.token_ids)
        all_coords.extend(tick.visual_coords)
        embed_chunks.append(flat)
        chunk_ids.append(tick.token_ids)
        chunk_coords.append(tick.visual_coords)
        chunk_embeds.append(flat)
        t_sec += 1.0

    # Same-slot 2x4 quad overwrites at (row=8..9, col=12..15)
    target_quads = [(8, 12), (9, 12)]
    latest_code = ""
    for j in range(num_overwrites):
        latest_code = f"{5000 + seed * 37 + j * 13}"
        img = _make_overwrite_frame(width, height, (120, 130, 140), latest_code)
        embeds = vit.encode_frame(img, target_size=(width, height))
        quad_emb = torch.cat([embeds[8, 12:16, :].clone(), embeds[9, 12:16, :].clone()], dim=0)
        tick = build_visual_tick(
            l_before=len(all_ids),
            timestamp_sec=t_sec,
            quad_coords=target_quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=False,
        )
        all_ids.extend(tick.token_ids)
        all_coords.extend(tick.visual_coords)
        embed_chunks.append(quad_emb)
        chunk_ids.append(tick.token_ids)
        chunk_coords.append(tick.visual_coords)
        chunk_embeds.append(quad_emb)
        t_sec += 0.5

    query_ids = [
        int(i) for i in tokenizer.encode("\nQuestion: What is the latest 4-digit code? Answer: ", add_special_tokens=False)
    ]
    all_ids.extend(query_ids)
    chunk_ids.append(query_ids)
    chunk_coords.append(None)
    chunk_embeds.append(None)

    return {
        "input_ids": all_ids,
        "visual_coords": all_coords,
        "visual_embeds": torch.cat(embed_chunks, dim=0),
        "chunk_ids": chunk_ids,
        "chunk_coords": chunk_coords,
        "chunk_embeds": chunk_embeds,
        "latest_code": latest_code,
        "grid_hw": grid_hw,
    }


def _load_tokenizer_compat(model_path: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except ImportError as exc:
        compat_dir = Path(model_path) / "tokenizer-compat"
        if "xgrammar" in str(exc) and compat_dir.is_dir():
            return AutoTokenizer.from_pretrained(str(compat_dir))
        raise


def evaluate_g1_g1b(
    model_path: str,
    num_trials: int = 20,
    num_keyframes: int = 18,
    num_overwrites: int = 4,
    grid_hw: Tuple[int, int] = (22, 40),
) -> Dict[str, Any]:
    """Run Stage 0 Gate G1 (QSA recall) + G1b (PLE loss & full-vs-incremental logit parity)."""
    from transformers import AutoModelForImageTextToText

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    tokenizer = _load_tokenizer_compat(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=model_path)
    embed_layer = model.get_input_embeddings()
    embed_device = next(embed_layer.parameters()).device
    model_vocab_size = _resolve_model_vocab_size(model)
    eos_id = int(tokenizer.eos_token_id or 0)

    def _score_sequence(seq: Dict[str, Any], corrupt_ple_with_eos: bool = False) -> Tuple[bool, float]:
        answer_ids = [int(i) for i in tokenizer.encode(seq["latest_code"], add_special_tokens=False)]
        full_ids = seq["input_ids"] + answer_ids
        mres = compute_sparse_mrope_positions(full_ids, seq["visual_coords"], grid_hw=grid_hw, mode="full_canvas")
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=embed_device)
        embeds = _scatter_visual_embeds(embed_layer, ids_t, seq["visual_embeds"], video_token_id=VIDEO_TOKEN_ID)
        ple = mres.ple_input_ids.unsqueeze(0).to(embed_device)
        if corrupt_ple_with_eos:
            ple = torch.full_like(ple, eos_id)
        logits_all, _ = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=embeds,
            attention_mask=torch.ones_like(ids_t),
            position_ids=mres.position_ids.unsqueeze(1).to(embed_device),
            ple_input_ids=ple,
            cache=None,
            use_cache=False,
        )
        logits = logits_all[0]  # [L, V]
        start = len(seq["input_ids"]) - 1
        pred_ids = [int(logits[start + j].argmax().item()) for j in range(len(answer_ids))]
        exact_hit = pred_ids == answer_ids
        ans_logits = logits[start : start + len(answer_ids)].float()
        ans_targets = torch.tensor(answer_ids, dtype=torch.long, device=ans_logits.device)
        nll = float(F.cross_entropy(ans_logits, ans_targets).item())
        return exact_hit, nll

    qsa_hits = 0
    dense_hits = 0
    ple_real_nlls: List[float] = []
    ple_eos_nlls: List[float] = []
    parity_report: Dict[str, float] = {}

    for trial in range(num_trials):
        seq_16k = build_g1_stream_sequence(
            vit, tokenizer, num_keyframes=num_keyframes, num_overwrites=num_overwrites, grid_hw=grid_hw,
            include_stale_keyframes=True, seed=trial, model_vocab_size=model_vocab_size,
        )
        seq_dense = build_g1_stream_sequence(
            vit, tokenizer, num_keyframes=1, num_overwrites=num_overwrites, grid_hw=grid_hw,
            include_stale_keyframes=False, seed=trial, model_vocab_size=model_vocab_size,
        )
        hit_qsa, _ = _score_sequence(seq_16k, corrupt_ple_with_eos=False)
        hit_dense, nll_dense_real = _score_sequence(seq_dense, corrupt_ple_with_eos=False)
        _, nll_dense_eos = _score_sequence(seq_dense, corrupt_ple_with_eos=True)

        qsa_hits += int(hit_qsa)
        dense_hits += int(hit_dense)
        ple_real_nlls.append(nll_dense_real)
        ple_eos_nlls.append(nll_dense_eos)

        if trial == 0:
            parity_report = verify_incremental_logit_parity(
                model=model,
                chunk_token_ids=seq_dense["chunk_ids"],
                chunk_visual_coords=seq_dense["chunk_coords"],
                chunk_visual_embeds=seq_dense["chunk_embeds"],
                grid_hw=grid_hw,
                mrope_mode="full_canvas",
            )

    qsa_recall = qsa_hits / float(max(num_trials, 1))
    dense_recall = dense_hits / float(max(num_trials, 1))
    drop = dense_recall - qsa_recall
    g1_passed = qsa_recall >= 0.90 and drop <= 0.03

    # G1b linguistic PLE probe: evaluate real vs EOS-corrupted ple_input_ids on natural desktop-agent prose
    ling_text = (
        "You are Skydive, a real-time full-duplex desktop agent observing a live software repository code review. "
        "When the reviewer clicks the Approve button after verifying all unit tests pass, confirm the pull request status "
        "changed from Pending Review to Approved, then check whether any merge conflict banner appeared before clicking "
        "Squash and Merge. If a confirmation modal interrupts the workflow, dismiss or confirm it cleanly without clicking stale coordinates."
    )
    ling_ids = [int(i) for i in tokenizer.encode(ling_text, add_special_tokens=False)]
    ling_t = torch.tensor([ling_ids], dtype=torch.long, device=embed_device)
    ling_mres = compute_sparse_mrope_positions(ling_ids, None, grid_hw=grid_hw, mode="full_canvas")
    ling_emb = embed_layer(ling_t)
    with torch.inference_mode():
        l_real_ling, _ = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=ling_emb,
            attention_mask=torch.ones_like(ling_t),
            position_ids=ling_mres.position_ids.unsqueeze(1).to(embed_device),
            ple_input_ids=ling_mres.ple_input_ids.unsqueeze(0).to(embed_device),
            cache=None,
            use_cache=False,
        )
        l_eos_ling, _ = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=ling_emb,
            attention_mask=torch.ones_like(ling_t),
            position_ids=ling_mres.position_ids.unsqueeze(1).to(embed_device),
            ple_input_ids=torch.full_like(ling_t, eos_id),
            cache=None,
            use_cache=False,
        )
    ling_targets = ling_t[0, 1:]
    ling_nll_real = float(F.cross_entropy(l_real_ling[0, :-1].float(), ling_targets).item())
    ling_nll_eos = float(F.cross_entropy(l_eos_ling[0, :-1].float(), ling_targets).item())

    return {
        "model_path": model_path,
        "num_trials": num_trials,
        "num_keyframes": num_keyframes,
        "qsa_16k_recall": qsa_recall,
        "dense_control_recall": dense_recall,
        "recall_drop": drop,
        "g1_passed": g1_passed,
        "g1b_ple_real_mean_nll": float(np.mean(ple_real_nlls)),
        "g1b_ple_eos_mean_nll": float(np.mean(ple_eos_nlls)),
        "g1b_ple_delta_nll": float(np.mean(ple_eos_nlls) - np.mean(ple_real_nlls)),
        "g1b_linguistic_ple_real_nll": ling_nll_real,
        "g1b_linguistic_ple_eos_nll": ling_nll_eos,
        "g1b_linguistic_ple_delta_nll": ling_nll_eos - ling_nll_real,
        "incremental_logit_parity": parity_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Gate G1 & G1b: QSA Recall + PLE/Cache Parity")
    parser.add_argument("--model", required=True, help="Local Qwen4-35B-A3B model path")
    parser.add_argument("--num-trials", type=int, default=20)
    parser.add_argument("--num-keyframes", type=int, default=18)
    parser.add_argument("--num-overwrites", type=int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    res = evaluate_g1_g1b(
        model_path=args.model,
        num_trials=args.num_trials,
        num_keyframes=args.num_keyframes,
        num_overwrites=args.num_overwrites,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[G1/G1b] Wrote results to {args.output_json} (g1_passed={res['g1_passed']})")


if __name__ == "__main__":
    main()
