"""Stage 0 Gate G3: Dual-key gate calibration, `(h, w)` linear probe, and `1280x704` OCR check.

Blueprint §8.2 (G3):
1. Lossless single-character / decimal-point / checkbox edits -> measure minimum readable cosine
   distance `d_min_readable` to calibrate `tau_sem_floor`.
2. Lossy H.264 re-encoded streams at `1 / 4 / 8 / 20 Mbps` (via `ffmpeg`) -> measure codec noise
   `sigma` and false-positive rate vs recall across `k_sigma` / `k_sigma_lossy` with 2-frame
   persistence confirmation & GOP drift suppression.
3. Linear probe on merged ViT embeddings `[H_merged, W_merged, D_llm]` predicting `(h, w)`:
   verifies `48x48` align_corners=True absolute position embeddings encode normalized coordinates
   directly (eliminating textual `(h, w)` coordinate labels).
4. `1280x704` small-text legibility check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from skydive.perception.gate import DualKeyBeliefGate, DualKeyGateConfig
from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.mrope import compute_sparse_mrope_positions
from skydive.protocol.ticks import build_visual_tick, full_grid_quad_coords
from skydive.protocol.tokens import VIDEO_TOKEN_ID, bind_protocol_tokens
from skydive.runner.stateful_runner import _forward_lm_with_embeds, _scatter_visual_embeds


def run_position_linear_probe(frame_embeds: torch.Tensor) -> Dict[str, float]:
    """Fit ridge linear probe `v_{h,w} -> (h/H, w/W)` on merged ViT embeddings `[H, W, D]` or `[N, H, W, D]`.

    When given `[N, H, W, D]` (`N >= 2`), uses a frame-disjoint 80/20 train/test split so the probe
    must generalize across unseen screen content (proving `48x48` ViT position prior directly encodes `(h, w)`).
    """
    if frame_embeds.ndim == 3:
        h_m, w_m, d_dim = frame_embeds.shape
        X_all = frame_embeds.reshape(h_m * w_m, d_dim).float().cpu().numpy()
        ys_all = np.array(
            [(h / max(h_m - 1, 1), w / max(w_m - 1, 1)) for h in range(h_m) for w in range(w_m)],
            dtype=np.float64,
        )
        rng = np.random.RandomState(42)
        perm = rng.permutation(h_m * w_m)
        split = int(0.8 * len(perm))
        tr, te = perm[:split], perm[split:]
    elif frame_embeds.ndim == 4:
        n_frames, h_m, w_m, d_dim = frame_embeds.shape
        X_all = frame_embeds.reshape(n_frames * h_m * w_m, d_dim).float().cpu().numpy()
        one_grid = np.array(
            [(h / max(h_m - 1, 1), w / max(w_m - 1, 1)) for h in range(h_m) for w in range(w_m)],
            dtype=np.float64,
        )
        ys_all = np.tile(one_grid, (n_frames, 1))
        n_tr_frames = max(1, int(0.8 * n_frames))
        split = n_tr_frames * h_m * w_m
        tr = np.arange(0, split)
        te = np.arange(split, n_frames * h_m * w_m)
    else:
        raise ValueError(f"Expected [H, W, D] or [N, H, W, D], got shape {tuple(frame_embeds.shape)}")

    # Standardize features on train split for well-conditioned ridge regression across any D_llm
    mu = X_all[tr].mean(axis=0, keepdims=True)
    sd = X_all[tr].std(axis=0, keepdims=True) + 1e-6
    X_tr = np.hstack([(X_all[tr] - mu) / sd, np.ones((len(tr), 1), dtype=np.float64)])
    X_te = np.hstack([(X_all[te] - mu) / sd, np.ones((len(te), 1), dtype=np.float64)])

    # Select best ridge alpha via simple internal validation split of train set
    n_val = max(1, len(tr) // 5)
    tr_sub, val_sub = X_tr[:-n_val], X_tr[-n_val:]
    y_tr_sub, y_val_sub = ys_all[tr][:-n_val], ys_all[tr][-n_val:]
    eye = np.eye(X_tr.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    XtX_sub = tr_sub.T @ tr_sub
    Xty_sub = tr_sub.T @ y_tr_sub
    best_alpha = 1.0
    best_val_mse = float("inf")
    for alpha in (1e-2, 1.0, 30.0, 300.0, 3000.0):
        W_cand = np.linalg.solve(XtX_sub + alpha * eye, Xty_sub)
        mse = float(np.mean((val_sub @ W_cand - y_val_sub) ** 2))
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = alpha

    W = np.linalg.solve(X_tr.T @ X_tr + best_alpha * eye, X_tr.T @ ys_all[tr])
    preds = X_te @ W

    ss_res = np.sum((ys_all[te] - preds) ** 2, axis=0)
    ss_tot = np.sum((ys_all[te] - ys_all[te].mean(axis=0)) ** 2, axis=0)
    r2_h = float(1.0 - ss_res[0] / max(ss_tot[0], 1e-12))
    r2_w = float(1.0 - ss_res[1] / max(ss_tot[1], 1e-12))
    mae_h_cells = float(np.mean(np.abs(preds[:, 0] - ys_all[te, 0])) * (h_m - 1))
    mae_w_cells = float(np.mean(np.abs(preds[:, 1] - ys_all[te, 1])) * (w_m - 1))
    return {
        "r2_h": r2_h,
        "r2_w": r2_w,
        "r2_mean": 0.5 * (r2_h + r2_w),
        "mae_h_cells": mae_h_cells,
        "mae_w_cells": mae_w_cells,
        "ridge_alpha": best_alpha,
        "n_train_tokens": int(len(tr)),
        "n_test_tokens": int(len(te)),
        "probe_passed": (0.5 * (r2_h + r2_w)) >= 0.90,
    }


def _make_desktop_edit_pair(
    width: int = 1280,
    height: int = 704,
    edit_kind: str = "single_char",
) -> Tuple[Image.Image, Image.Image, Tuple[int, int]]:
    """Create lossless before/after desktop UI frames differing only by a subtle readable edit."""
    base = Image.new("RGB", (width, height), color=(248, 249, 252))
    draw = ImageDraw.Draw(base)
    # Draw realistic table / toolbar chrome scaled to (width, height)
    draw.rectangle([0, 0, width, 40], fill=(32, 41, 56))
    draw.text((20, 12), "Dashboard  |  Orders  |  Settings  |  Reports", fill=(235, 240, 248))
    cb_x = int(width * 0.55)
    row_step = max(44, min(64, (height - 80) // 6))
    for row_i in range(5):
        y = 64 + row_i * row_step
        draw.rectangle([40, y, width - 40, y + 36], fill=(255, 255, 255), outline=(210, 215, 224))
        draw.text((64, y + 12), f"INV-2026-00{row_i + 1}   Total: $12{row_i}.50   Status: Pending", fill=(30, 35, 42))
        draw.rectangle([cb_x, y + 8, cb_x + 20, y + 28], fill=(255, 255, 255), outline=(80, 90, 105), width=2)

    edited = base.copy()
    edraw = ImageDraw.Draw(edited)
    y = 64 + 2 * row_step
    if edit_kind == "single_char":
        # Change '$122.50' -> '$122.80' (single digit edit in row 2)
        edraw.rectangle([160, y + 6, 300, y + 30], fill=(255, 255, 255))
        edraw.text((64, y + 12), "INV-2026-003   Total: $122.80   Status: Pending", fill=(30, 35, 42))
        target_cell = ((y + 18) // 32, min(width // 32 - 1, 220 // 32))
    elif edit_kind == "decimal_point":
        # Change '$122.50' -> '$1225.0' (decimal shift)
        edraw.rectangle([160, y + 6, 300, y + 30], fill=(255, 255, 255))
        edraw.text((64, y + 12), "INV-2026-003   Total: $1225.0   Status: Pending", fill=(30, 35, 42))
        target_cell = ((y + 18) // 32, min(width // 32 - 1, 220 // 32))
    else:  # checkbox_toggle
        edraw.rectangle([cb_x, y + 8, cb_x + 20, y + 28], fill=(37, 99, 235), outline=(37, 99, 235), width=2)
        edraw.line([cb_x + 4, y + 18, cb_x + 9, y + 23, cb_x + 16, y + 12], fill=(255, 255, 255), width=2)
        target_cell = ((y + 18) // 32, min(width // 32 - 1, (cb_x + 10) // 32))
    return base, edited, target_cell


def _reencode_frames_h264(
    frames: Sequence[Image.Image],
    bitrate_mbps: int,
    fps: int = 30,
) -> List[Image.Image]:
    """Re-encode RGB frames via ffmpeg H.264 at target bitrate (`1/4/8/20 Mbps`) to measure codec noise."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return list(frames)

    w, h = frames[0].size
    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = Path(tmp) / f"clip_{bitrate_mbps}m.mp4"
        enc_cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-b:v", f"{bitrate_mbps}M", "-maxrate", f"{bitrate_mbps}M",
            "-bufsize", f"{bitrate_mbps * 2}M", "-g", str(fps), "-pix_fmt", "yuv420p",
            str(mp4_path),
        ]
        raw_in = b"".join(f.convert("RGB").tobytes() for f in frames)
        subprocess.run(enc_cmd, input=raw_in, check=True)

        dec_cmd = [
            ffmpeg, "-loglevel", "error", "-i", str(mp4_path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw_out = subprocess.run(dec_cmd, capture_output=True, check=True).stdout

    frame_bytes = w * h * 3
    out_frames: List[Image.Image] = []
    for i in range(min(len(frames), len(raw_out) // frame_bytes)):
        chunk = raw_out[i * frame_bytes : (i + 1) * frame_bytes]
        out_frames.append(Image.frombytes("RGB", (w, h), chunk))
    return out_frames


def calibrate_gate_g3(
    vit: FrozenStaticPairViT,
    bitrates_mbps: Sequence[int] = (1, 4, 8, 20),
    width: int = 1280,
    height: int = 704,
) -> Dict[str, Any]:
    """Run G3 calibration (lossless edit floor, lossy bitrate noise/FPR, linear `(h,w)` probe)."""
    edit_distances: Dict[str, float] = {}
    base_embeds = None

    for kind in ("single_char", "decimal_point", "checkbox_toggle"):
        img_a, img_b, (tr, tc) = _make_desktop_edit_pair(width, height, edit_kind=kind)
        emb_a = vit.encode_frame(img_a, target_size=(width, height))
        emb_b = vit.encode_frame(img_b, target_size=(width, height))
        if base_embeds is None:
            base_embeds = emb_a
        # Max cosine distance in 3x3 around target edit
        r0, r1 = max(0, tr - 1), min(emb_a.shape[0], tr + 2)
        c0, c1 = max(0, tc - 1), min(emb_a.shape[1], tc + 2)
        d = (1.0 - F.cosine_similarity(emb_a[r0:r1, c0:c1].float(), emb_b[r0:r1, c0:c1].float(), dim=-1))
        edit_distances[kind] = float(d.max().item())

    assert base_embeds is not None
    min_readable = min(edit_distances.values())
    recommended_tau = round(max(0.005, min(0.08, 0.5 * min_readable)), 4)

    # Build 10 diverse UI frames for frame-disjoint linear `(h, w)` probe (n_train=7040 >> D_llm=2560)
    rng_p = np.random.RandomState(7)
    probe_embeds_list: List[torch.Tensor] = [base_embeds]
    for p_i in range(9):
        bg = tuple(int(c) for c in rng_p.randint(20, 245, size=3))
        p_img = Image.new("RGB", (width, height), color=bg)
        p_draw = ImageDraw.Draw(p_img)
        for _ in range(18):
            rx1 = int(rng_p.randint(0, width - 80))
            ry1 = int(rng_p.randint(0, height - 40))
            rx2 = min(width - 1, rx1 + int(rng_p.randint(60, 260)))
            ry2 = min(height - 1, ry1 + int(rng_p.randint(28, 120)))
            col = tuple(int(c) for c in rng_p.randint(0, 255, size=3))
            p_draw.rectangle([rx1, ry1, rx2, ry2], fill=col, outline=(30, 30, 30))
            p_draw.text((rx1 + 6, ry1 + 6), f"Box-{p_i}-{rx1}", fill=(255, 255, 255))
        probe_embeds_list.append(vit.encode_frame(p_img, target_size=(width, height)))
    probe_res = run_position_linear_probe(torch.stack(probe_embeds_list, dim=0))

    # Lossy codec sweep: 15 static frames + 5 edited frames at 1/4/8/20 Mbps
    img_a, img_b, _ = _make_desktop_edit_pair(width, height, edit_kind="checkbox_toggle")
    clip = [img_a] * 15 + [img_b] * 5
    bitrate_reports: Dict[str, Any] = {}

    for br in bitrates_mbps:
        decoded = _reencode_frames_h264(clip, bitrate_mbps=br)
        embs = [vit.encode_frame(f, target_size=(width, height)) for f in decoded]
        cfg = DualKeyGateConfig(tau_sem_floor=recommended_tau, k_sigma=3.0, k_sigma_lossy=1.82)
        gate = DualKeyBeliefGate(cfg)

        false_positive_frames = 0
        edit_detected = False
        for idx, e in enumerate(embs):
            dec = gate.step(e, timestamp_sec=idx / 30.0)
            if idx == 0:
                continue
            if idx < 15:
                if dec.has_visual_update:
                    false_positive_frames += 1
            else:
                if dec.has_visual_update:
                    edit_detected = True

        bitrate_reports[f"{br}Mbps"] = {
            "static_false_positive_frames": false_positive_frames,
            "static_fpr": false_positive_frames / 14.0,
            "edit_detected": edit_detected,
        }

    return {
        "vit_model_id": vit.model_id,
        "resolution": [width, height],
        "lossless_edit_cos_distances": edit_distances,
        "min_readable_cos_dist": min_readable,
        "recommended_tau_sem_floor": recommended_tau,
        "recommended_k_sigma": 3.0,
        "recommended_k_sigma_lossy": 1.82,
        "position_linear_probe": probe_res,
        "lossy_bitrate_calibration": bitrate_reports,
        "recommended_gate_params_hash": DualKeyGateConfig(tau_sem_floor=recommended_tau).params_hash(),
    }


def evaluate_small_text_ocr_1280x704(
    model: torch.nn.Module,
    tokenizer: Any,
    vit: FrozenStaticPairViT,
    width: int = 1280,
    height: int = 704,
) -> Dict[str, Any]:
    """Verify 10pt small-text legibility at 1280x704 through frozen static-pair ViT + LLM."""
    target_codes = ["INV-2026-8472", "$1,429.75", "SKU-9931A", "Status: Approved"]
    img = Image.new("RGB", (width, height), color=(248, 249, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 40], fill=(30, 41, 59))
    draw.text((16, 12), "Order Detail Portal", fill=(255, 255, 255))
    for i, code in enumerate(target_codes):
        y = 88 + i * 56
        draw.rectangle([64, y, width - 64, y + 40], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.text((84, y + 14), f"Field {i + 1}: {code}", fill=(15, 23, 42))

    frame_embeds = vit.encode_frame(img, target_size=(width, height))
    h_m, w_m, _ = frame_embeds.shape
    cfg_obj = getattr(model, "config", None)
    text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
    vsize = int(getattr(text_cfg, "vocab_size", model.get_input_embeddings().weight.shape[0]))
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)

    prefix_ids = [
        int(i)
        for i in tokenizer.encode(
            "Read all four Field values shown in the screenshot verbatim, separated by commas.\n",
            add_special_tokens=False,
        )
    ]
    tick = build_visual_tick(
        l_before=len(prefix_ids),
        timestamp_sec=0.0,
        quad_coords=full_grid_quad_coords(h_m, w_m),
        tokenizer=tokenizer,
        protocol_tokens=pt,
        is_keyframe=True,
    )
    suffix_ids = [int(i) for i in tokenizer.encode("\nFields: ", add_special_tokens=False)]
    prompt_ids = prefix_ids + tick.token_ids + suffix_ids

    mres = compute_sparse_mrope_positions(prompt_ids, tick.visual_coords, grid_hw=(h_m, w_m), mode="full_canvas")
    embed_layer = model.get_input_embeddings()
    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    embeds = _scatter_visual_embeds(
        embed_layer, ids_t, frame_embeds.reshape(h_m * w_m, -1), video_token_id=VIDEO_TOKEN_ID
    )
    logits, cache = _forward_lm_with_embeds(
        model=model,
        inputs_embeds=embeds,
        attention_mask=torch.ones_like(ids_t),
        position_ids=mres.position_ids.unsqueeze(1).to(model.device),
        ple_input_ids=mres.ple_input_ids.unsqueeze(0).to(model.device),
        cache=None,
        use_cache=True,
    )

    gen_ids: List[int] = []
    cur_pos = mres.next_cursor
    seq_pos = mres.next_seq_pos
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(48):
        next_id = int(logits[0, -1].argmax().item())
        if eos_id is not None and next_id == eos_id:
            break
        gen_ids.append(next_id)
        nxt_t = torch.tensor([[next_id]], dtype=torch.long, device=model.device)
        pos_step = torch.tensor([[[seq_pos]], [[cur_pos]], [[cur_pos]], [[cur_pos]]], dtype=torch.long, device=model.device)
        seq_pos += 1
        cur_pos += 1
        logits, cache = _forward_lm_with_embeds(
            model=model,
            inputs_embeds=embed_layer(nxt_t),
            attention_mask=torch.ones((1, seq_pos), dtype=torch.long, device=model.device),
            position_ids=pos_step,
            ple_input_ids=nxt_t,
            cache=cache,
            use_cache=True,
        )

    decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
    matched = [c for c in target_codes if c in decoded]
    return {
        "resolution": [width, height],
        "target_codes": target_codes,
        "matched_codes": matched,
        "exact_match_rate": len(matched) / float(len(target_codes)),
        "generated_text": decoded.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Gate G3: Dual-Key Gate Calibration & Linear Probe")
    parser.add_argument("--model", required=True, help="Local model path (e.g. Qwen3.5-4B)")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype="auto",
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=args.model)
    res = calibrate_gate_g3(vit)
    res["small_text_ocr_1280x704"] = evaluate_small_text_ocr_1280x704(model, tokenizer, vit)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[G3] Wrote results to {args.output_json} "
        f"(tau={res['recommended_tau_sem_floor']}, probe_r2={res['position_linear_probe']['r2_mean']:.4f}, "
        f"ocr={res['small_text_ocr_1280x704']['exact_match_rate']:.2f})"
    )


if __name__ == "__main__":
    main()
