"""Stage 0 Gate G2: Zero-shot M-RoPE ablation (`full_canvas` vs `max_emitted` vs `decoupled_40_40`).

Blueprint §4.2 & §8.2 (G2):
- On original pretrained weights (`Qwen3.5-4B` / `35B-A3B`), compare:
  1. `full_canvas`: `s <- s_vis + max(H_merged, W_merged)` (100% equivalent to pruned full-frame)
  2. `max_emitted`: `s <- s_vis + max(max_h, max_w) + 1`
  3. `decoupled_40_40`: text at `(t_seq, 40, 40)`, visual at `(t_seq, h, w)` (negative control)
- Evaluates realistic 2-tick streaming (`Tick 0` blank canvas keyframe + `Tick 1` single-quad
  delta where the target button appears) across corners and center:
  - Logit KL / L1 / top-1 match vs dense full-frame Tick 1 reference
  - Generated coordinate localization L2 error & target-region hit rate (`±0.10` margin).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.ir import CoordConfig, CoordFormat, CoordOrder
from skydive.protocol.mrope import VALID_MROPE_MODES, MRoPEMode, compute_sparse_mrope_positions
from skydive.protocol.ticks import build_visual_tick, full_grid_quad_coords
from skydive.protocol.tokens import VIDEO_TOKEN_ID, bind_protocol_tokens
from skydive.runner.stateful_runner import _forward_lm_with_embeds, _scatter_visual_embeds

_COORD_RE = re.compile(r"(\d{1,4})\s*,\s*(\d{1,4})")


def _build_canvas_and_delta_case(
    width: int,
    height: int,
    target_quad: Tuple[int, int],
    color: Tuple[int, int, int] = (220, 40, 40),
) -> Tuple[Image.Image, Image.Image, Tuple[float, float, float, float]]:
    """Create (Tick 0 blank desktop canvas, Tick 1 frame with bright button in `target_quad`)."""
    blank = Image.new("RGB", (width, height), color=(240, 242, 245))
    bdraw = ImageDraw.Draw(blank)
    bdraw.rectangle([0, 0, width - 1, height - 1], outline=(180, 185, 195), width=2)

    img = blank.copy()
    draw = ImageDraw.Draw(img)
    r, c0 = target_quad
    x1, y1 = c0 * 32 + 4, r * 32 + 2
    x2, y2 = (c0 + 4) * 32 - 4, (r + 1) * 32 - 2
    draw.rectangle([x1, y1, x2, y2], fill=color, outline=(20, 20, 20), width=2)
    draw.text((x1 + 20, y1 + 10), "OK", fill=(255, 255, 255))
    bbox = (x1 / float(width), y1 / float(height), x2 / float(width), y2 / float(height))
    return blank, img, bbox


def _parse_xy_1000(text: str) -> Optional[Tuple[float, float]]:
    m = _COORD_RE.search(text)
    if not m:
        return None
    x = min(1.0, max(0.0, float(m.group(1)) / 1000.0))
    y = min(1.0, max(0.0, float(m.group(2)) / 1000.0))
    return (x, y)


def evaluate_g2_mrope(
    model_path: str,
    grid_hw: Tuple[int, int] = (22, 40),
    modes: Sequence[MRoPEMode] = VALID_MROPE_MODES,
) -> Dict[str, Any]:
    """Compare sparse 3D M-RoPE modes on frozen pretrained weights in 2-tick streaming localization."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    text_cfg = getattr(model.config, "text_config", model.config)
    vsize = int(getattr(text_cfg, "vocab_size", model.get_input_embeddings().weight.shape[0]))
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)

    vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=model_path)
    embed_layer = model.get_input_embeddings()

    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32
    all_quads = full_grid_quad_coords(h_m, w_m)

    # Probe corners + edges + center (top-left `(0, 0)` is the canonical `max_emitted` stress case!)
    probe_quads: List[Tuple[int, int]] = [
        (0, 0),
        (1, 0),
        (0, w_m - 4),
        (h_m - 1, 0),
        (h_m - 1, w_m - 4),
        (h_m // 2, (w_m // 2) - ((w_m // 2) % 4)),
        (4, 8),
        (16, 28),
    ]

    prefix_ids = [
        int(i)
        for i in tokenizer.encode(
            "You are viewing a desktop screen stream. A red 'OK' button appears in the latest frame.\n"
            "Output ONLY its center coordinates (x, y) as integers in [0, 1000].\n",
            add_special_tokens=False,
        )
    ]
    suffix_ids = [int(i) for i in tokenizer.encode("\nCenter coordinates: (", add_special_tokens=False)]
    eos_id = getattr(tokenizer, "eos_token_id", None)

    @torch.inference_mode()
    def _run_two_tick(
        blank_embeds: torch.Tensor,
        delta_embeds: torch.Tensor,
        tick1_quads: Sequence[Tuple[int, int]],
        mode: MRoPEMode,
        generate_coords: bool = True,
    ) -> Tuple[torch.Tensor, str]:
        # Tick 0: initial full canvas keyframe
        t0 = build_visual_tick(
            l_before=len(prefix_ids),
            timestamp_sec=0.0,
            quad_coords=all_quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=True,
        )
        # Tick 1: sparse delta (or dense keyframe reference)
        t1 = build_visual_tick(
            l_before=len(prefix_ids) + t0.num_tokens,
            timestamp_sec=1.0,
            quad_coords=tick1_quads,
            tokenizer=tokenizer,
            protocol_tokens=pt,
            is_keyframe=(len(tick1_quads) == len(all_quads)),
        )
        ids = prefix_ids + t0.token_ids + t1.token_ids + suffix_ids
        vis_coords = t0.visual_coords + t1.visual_coords
        mres = compute_sparse_mrope_positions(ids, vis_coords, grid_hw=grid_hw, mode=mode)

        v0 = blank_embeds.reshape(h_m * w_m, -1)
        v1 = torch.cat([delta_embeds[r, c0 : c0 + 4, :] for r, c0 in tick1_quads], dim=0)
        vis_embeds = torch.cat([v0, v1], dim=0)

        ids_t = torch.tensor([ids], dtype=torch.long, device=model.device)
        embeds = _scatter_visual_embeds(embed_layer, ids_t, vis_embeds, video_token_id=VIDEO_TOKEN_ID)
        logits_all, cache = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=embeds,
            attention_mask=torch.ones_like(ids_t),
            position_ids=mres.position_ids.unsqueeze(1).to(model.device),
            ple_input_ids=mres.ple_input_ids.unsqueeze(0).to(model.device),
            cache=None,
            use_cache=generate_coords,
        )
        first_logits = logits_all[0, -1, :].float()
        if not generate_coords:
            return first_logits, ""

        gen_ids: List[int] = []
        cur_s = mres.next_cursor
        seq_pos = mres.next_seq_pos
        logits_step = logits_all
        for _ in range(14):
            nxt = int(logits_step[0, -1].argmax().item())
            if eos_id is not None and nxt == eos_id:
                break
            gen_ids.append(nxt)
            piece = tokenizer.decode([nxt], skip_special_tokens=True)
            if ")" in piece or "\n" in piece:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=model.device)
            if mode == "decoupled_40_40":
                pos_step = torch.tensor(
                    [[[seq_pos]], [[cur_s]], [[40]], [[40]]], dtype=torch.long, device=model.device
                )
            else:
                pos_step = torch.tensor(
                    [[[seq_pos]], [[cur_s]], [[cur_s]], [[cur_s]]], dtype=torch.long, device=model.device
                )
            seq_pos += 1
            cur_s += 1
            logits_step, cache = _forward_lm_with_embeds(
                model=model,
                inputs_embeds=embed_layer(nxt_t),
                attention_mask=torch.ones((1, seq_pos), dtype=torch.long, device=model.device),
                position_ids=pos_step,
                ple_input_ids=nxt_t,
                cache=cache,
                use_cache=True,
            )
        return first_logits, tokenizer.decode(gen_ids, skip_special_tokens=True)

    mode_metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"kl_vs_full": [], "l1_vs_full": [], "top1_match_vs_full": [], "l2_err": [], "hit_10pct": []}
        for m in modes
    }
    full_ref_l2: List[float] = []
    full_ref_hit: List[float] = []
    coord_cfg = CoordConfig(CoordFormat.NORM_1000, CoordOrder.XY)

    for pq in probe_quads:
        blank_img, delta_img, bbox = _build_canvas_and_delta_case(width, height, pq)
        blank_embeds = vit.encode_frame(blank_img, target_size=(width, height))
        delta_embeds = vit.encode_frame(delta_img, target_size=(width, height))
        cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])

        # Dense full-frame Tick 1 reference
        ref_logits, ref_text = _run_two_tick(blank_embeds, delta_embeds, all_quads, mode="full_canvas")
        ref_probs = F.softmax(ref_logits, dim=-1)
        ref_top1 = int(ref_logits.argmax().item())
        ref_xy = _parse_xy_1000(ref_text)
        if ref_xy is not None:
            r_l2 = float(np.hypot(ref_xy[0] - cx, ref_xy[1] - cy))
            full_ref_l2.append(r_l2)
            full_ref_hit.append(float(r_l2 <= 0.10))

        # Sparse single-quad Tick 1 under each M-RoPE mode
        for m in modes:
            sp_logits, sp_text = _run_two_tick(blank_embeds, delta_embeds, [pq], mode=m)
            sp_log_probs = F.log_softmax(sp_logits, dim=-1)
            kl = float(F.kl_div(sp_log_probs, ref_probs, reduction="sum").item())
            l1 = float((sp_logits - ref_logits).abs().mean().item())
            top1_match = float(int(sp_logits.argmax().item()) == ref_top1)
            sp_xy = _parse_xy_1000(sp_text)
            l2 = float(np.hypot(sp_xy[0] - cx, sp_xy[1] - cy)) if sp_xy is not None else 1.0
            mode_metrics[m]["kl_vs_full"].append(kl)
            mode_metrics[m]["l1_vs_full"].append(l1)
            mode_metrics[m]["top1_match_vs_full"].append(top1_match)
            mode_metrics[m]["l2_err"].append(l2)
            mode_metrics[m]["hit_10pct"].append(float(l2 <= 0.10))

    summary = {
        m: {
            "mean_kl_vs_full": float(np.mean(vals["kl_vs_full"])),
            "mean_l1_vs_full": float(np.mean(vals["l1_vs_full"])),
            "top1_match_vs_full": float(np.mean(vals["top1_match_vs_full"])),
            "mean_l2_err": float(np.mean(vals["l2_err"])),
            "hit_rate_10pct": float(np.mean(vals["hit_10pct"])),
        }
        for m, vals in mode_metrics.items()
    }
    best_mode = min(
        summary.keys(),
        key=lambda m: (-summary[m]["hit_rate_10pct"], summary[m]["mean_l2_err"], summary[m]["mean_kl_vs_full"]),
    )
    return {
        "model_path": model_path,
        "grid_hw": list(grid_hw),
        "num_probe_quads": len(probe_quads),
        "coord_format": coord_cfg.to_dict(),
        "dense_full_frame_reference": {
            "mean_l2_err": float(np.mean(full_ref_l2)) if full_ref_l2 else None,
            "hit_rate_10pct": float(np.mean(full_ref_hit)) if full_ref_hit else None,
        },
        "modes": summary,
        "recommended_mode": best_mode,
        "full_canvas_beats_decoupled": (
            summary["full_canvas"]["mean_l2_err"] <= summary["decoupled_40_40"]["mean_l2_err"]
            if "full_canvas" in summary and "decoupled_40_40" in summary
            else True
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Gate G2: Sparse 3D M-RoPE Ablation")
    parser.add_argument("--model", required=True, help="Local model path (e.g. Qwen3.5-4B)")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    res = evaluate_g2_mrope(args.model)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[G2] Wrote results to {args.output_json} (recommended={res['recommended_mode']})")


if __name__ == "__main__":
    main()
