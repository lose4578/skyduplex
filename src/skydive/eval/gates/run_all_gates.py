"""Stage 0 Gate Orchestrator: runs G5 -> (G1/G1b if Qwen4 passes G5) -> G2 -> G3 -> G4.

Writes consolidated JSON (`stage0_gates_summary.json`) and Markdown (`stage0_gates_report.md`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from skydive.eval.gates.g1_qsa_ple import evaluate_g1_g1b
from skydive.eval.gates.g2_mrope import evaluate_g2_mrope
from skydive.eval.gates.g3_gate_calib import calibrate_gate_g3, evaluate_small_text_ocr_1280x704
from skydive.eval.gates.g4_latency import benchmark_g4_latency
from skydive.eval.gates.g5_coords import (
    evaluate_g5_gate_decision,
    evaluate_model_g5,
    generate_synthetic_grounding_samples,
    load_agentnet_holdout,
)
from skydive.perception.vit_wrapper import FrozenStaticPairViT


def format_gates_markdown(summary: Dict[str, Any]) -> str:
    """Render concise Markdown audit report for Stage 0 G1–G5 results."""
    lines: List[str] = ["# Stage 0 Pure-Inference Gate Report (G1–G5)", ""]
    if "g5" in summary:
        lines.append("## Gate G5 — Coordinate Format & Qwen4 Grounding")
        for mpath, mres in summary["g5"].get("models", {}).items():
            lines.append(
                f"- **{Path(mpath).name}**: best_acc=`{mres['best_accuracy']:.4f}`, "
                f"best_coord=`{mres['best_coord_config']}`"
            )
        if "gate_decision" in summary["g5"]:
            gd = summary["g5"]["gate_decision"]
            verdict = "PASS" if gd["qwen4_passed_g5"] else "FAIL (fallback to Qwen3.5-35B-A3B)"
            lines.append(
                f"- **Decision**: `{verdict}` (ratio=`{gd['ratio']:.4f}`, threshold=`{gd['threshold']}`, "
                f"selected=`{gd['selected_flagship']}`)"
            )
        lines.append("")

    if "g1_g1b" in summary:
        g1 = summary["g1_g1b"]
        lines.append("## Gate G1 & G1b — Qwen4 QSA Recall & PLE Parity")
        lines.append(
            f"- QSA 16K recall=`{g1['qsa_16k_recall']:.4f}`, dense control=`{g1['dense_control_recall']:.4f}`, "
            f"drop=`{g1['recall_drop']:.4f}` -> **{'PASS' if g1['g1_passed'] else 'FAIL'}**"
        )
        lines.append(
            f"- G1b PLE NLL: real=`{g1['g1b_ple_real_mean_nll']:.4f}` vs EOS=`{g1['g1b_ple_eos_mean_nll']:.4f}` "
            f"(delta=`{g1['g1b_ple_delta_nll']:+.4f}`)"
        )
        lines.append(f"- Incremental logit parity: `{g1['incremental_logit_parity']}`")
        lines.append("")

    if "g2" in summary:
        g2 = summary["g2"]
        lines.append("## Gate G2 — Sparse 3D M-RoPE Ablation")
        for mode, mvals in g2["modes"].items():
            lines.append(
                f"- `{mode}`: mean_KL=`{mvals['mean_kl_vs_full']:.5f}`, "
                f"mean_L1=`{mvals['mean_l1_vs_full']:.5f}`, top1_match=`{mvals['top1_match_vs_full']:.3f}`"
            )
        lines.append(f"- Recommended mode: **`{g2['recommended_mode']}`**")
        lines.append("")

    if "g3" in summary:
        g3 = summary["g3"]
        lines.append("## Gate G3 — Dual-Key Gate Calibration & Position Probe")
        lines.append(
            f"- Lossless edit distances: `{g3['lossless_edit_cos_distances']}` -> "
            f"recommended `tau_sem_floor={g3['recommended_tau_sem_floor']}` "
            f"(hash=`{g3['recommended_gate_params_hash']}`)"
        )
        probe = g3["position_linear_probe"]
        lines.append(
            f"- Linear `(h, w)` probe: `R2_h={probe['r2_h']:.4f}`, `R2_w={probe['r2_w']:.4f}`, "
            f"`MAE=({probe['mae_h_cells']:.2f}, {probe['mae_w_cells']:.2f}) cells` -> "
            f"**{'PASS' if probe['probe_passed'] else 'FAIL'}**"
        )
        lines.append(f"- Lossy bitrate calibration: `{g3['lossy_bitrate_calibration']}`")
        if "small_text_ocr_1280x704" in g3:
            ocr = g3["small_text_ocr_1280x704"]
            lines.append(
                f"- `1280x704` small-text OCR: exact_match=`{ocr['exact_match_rate']:.2f}` "
                f"(`{len(ocr['matched_codes'])}/{len(ocr['target_codes'])}`)"
            )
        lines.append("")

    if "g4" in summary:
        lines.append("## Gate G4 — Streaming Latency, Compaction SLA & Logit Parity")
        for label, g4 in summary["g4"].items():
            lines.append(
                f"- **{label}** (`{g4['gpu_name']}`): p50=`{g4['micro_turn_p50_ms']:.2f}ms`, "
                f"p95=`{g4['micro_turn_p95_ms']:.2f}ms`, p99=`{g4['micro_turn_p99_ms']:.2f}ms`, "
                f"ViT_p50=`{g4['vit_p50_ms']}`, compactions=`{g4['compaction_count']}`, "
                f"zero_recompute=`{g4['zero_recompute_tick_ratio']:.4f}`, "
                f"kv_reuse=`{g4['prefix_kv_reuse_ratio']:.4f}`, "
                f"parity_max_diff=`{g4['incremental_logit_parity']['max_abs_diff']:.5f}`"
            )
        lines.append("")
    return "\n".join(lines)


def run_all_gates(
    qwen35_4b_path: Optional[str],
    qwen35_35b_path: Optional[str],
    qwen4_35b_path: Optional[str],
    output_dir: Path,
    holdout_jsonl: Optional[Path] = None,
    images_root: Optional[Path] = None,
    g5_samples: int = 500,
    g4_ticks: int = 1200,
) -> Dict[str, Any]:
    """Run all available Stage 0 gates in dependency order and persist JSON + Markdown outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    # 1. Gate G5
    g5_models = [p for p in (qwen35_4b_path, qwen35_35b_path, qwen4_35b_path) if p and Path(p).exists()]
    qwen4_passed_g5 = False
    if g5_models:
        if holdout_jsonl and holdout_jsonl.exists():
            samples = load_agentnet_holdout(
                holdout_jsonl, max_samples=g5_samples, images_root=images_root
            )
            src = str(holdout_jsonl)
        else:
            samples = generate_synthetic_grounding_samples(n_samples=min(g5_samples, 100))
            src = "synthetic_ui_buttons"
        g5_res: Dict[str, Any] = {"dataset_source": src, "num_samples": len(samples), "models": {}}
        for mp in g5_models:
            g5_res["models"][mp] = evaluate_model_g5(mp, samples)
        if qwen35_35b_path in g5_res["models"] and qwen4_35b_path in g5_res["models"]:
            gd = evaluate_g5_gate_decision(
                g5_res["models"][qwen35_35b_path]["best_accuracy"],
                g5_res["models"][qwen4_35b_path]["best_accuracy"],
            )
            g5_res["gate_decision"] = gd
            qwen4_passed_g5 = bool(gd["qwen4_passed_g5"])
        summary["g5"] = g5_res
        (output_dir / "g5_coords.json").write_text(json.dumps(g5_res, indent=2), encoding="utf-8")

    # 2. Gate G1 & G1b (only when Qwen4 exists and passed G5, or Qwen3.5-35B wasn't supplied)
    if qwen4_35b_path and Path(qwen4_35b_path).exists() and (qwen4_passed_g5 or not qwen35_35b_path):
        g1_res = evaluate_g1_g1b(qwen4_35b_path)
        summary["g1_g1b"] = g1_res
        (output_dir / "g1_qsa_ple.json").write_text(json.dumps(g1_res, indent=2), encoding="utf-8")

    # 3. Gate G2 & G3 & G4 on primary 4B target
    if qwen35_4b_path and Path(qwen35_4b_path).exists():
        g2_res = evaluate_g2_mrope(qwen35_4b_path)
        summary["g2"] = g2_res
        (output_dir / "g2_mrope.json").write_text(json.dumps(g2_res, indent=2), encoding="utf-8")

        from transformers import AutoModelForImageTextToText, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(qwen35_4b_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            qwen35_4b_path,
            dtype="auto",
            device_map="auto",
            use_kernels=False,
            trust_remote_code=True,
        )
        vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=qwen35_4b_path)

        g3_res = calibrate_gate_g3(vit)
        g3_res["small_text_ocr_1280x704"] = evaluate_small_text_ocr_1280x704(model, tokenizer, vit)
        summary["g3"] = g3_res
        (output_dir / "g3_gate_calib.json").write_text(json.dumps(g3_res, indent=2), encoding="utf-8")

        g4_4b = benchmark_g4_latency(model=model, tokenizer=tokenizer, vit=vit, num_ticks=g4_ticks)
        summary.setdefault("g4", {})["Qwen3.5-4B"] = g4_4b
        (output_dir / "g4_latency_4b.json").write_text(json.dumps(g4_4b, indent=2), encoding="utf-8")

        del model, vit
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional G4 on Qwen4 if it passed G5
    if qwen4_35b_path and Path(qwen4_35b_path).exists() and qwen4_passed_g5:
        from transformers import AutoModelForImageTextToText
        from skydive.eval.gates.g1_qsa_ple import _load_tokenizer_compat

        tokenizer = _load_tokenizer_compat(qwen4_35b_path)
        model = AutoModelForImageTextToText.from_pretrained(
            qwen4_35b_path,
            dtype="auto",
            device_map="auto",
            use_kernels=False,
            trust_remote_code=True,
        )
        vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=qwen4_35b_path)
        g4_q4 = benchmark_g4_latency(model=model, tokenizer=tokenizer, vit=vit, num_ticks=g4_ticks, is_qwen4=True)
        summary.setdefault("g4", {})["Qwen4-35B-A3B"] = g4_q4
        (output_dir / "g4_latency_qwen4.json").write_text(json.dumps(g4_q4, indent=2), encoding="utf-8")

    (output_dir / "stage0_gates_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_md = format_gates_markdown(summary)
    (output_dir / "stage0_gates_report.md").write_text(report_md, encoding="utf-8")
    return summary


def main() -> None:
    default_ckpt_root = Path(os.environ.get("SKY_OSS_CKPT", "/oss/stellaredge-sz/ckpt/skydive"))
    parser = argparse.ArgumentParser(description="Run Stage 0 Gates G1–G5")
    parser.add_argument("--qwen35-4b", type=str, default=str(default_ckpt_root / "models" / "Qwen3.5-4B"))
    parser.add_argument("--qwen35-35b", type=str, default=str(default_ckpt_root / "models" / "Qwen3.5-35B-A3B-FP8"))
    parser.add_argument("--qwen4-35b", type=str, default=str(default_ckpt_root / "models" / "Qwen4-35B-A3B-FP8"))
    parser.add_argument("--holdout-jsonl", type=Path, default=None)
    parser.add_argument("--images-root", type=Path, default=None)
    parser.add_argument("--g5-samples", type=int, default=500)
    parser.add_argument("--g4-ticks", type=int, default=1200)
    parser.add_argument("--output-dir", type=Path, default=default_ckpt_root / "eval" / "stage0_gates")
    args = parser.parse_args()

    run_all_gates(
        qwen35_4b_path=args.qwen35_4b,
        qwen35_35b_path=args.qwen35_35b,
        qwen4_35b_path=args.qwen4_35b,
        output_dir=args.output_dir,
        holdout_jsonl=args.holdout_jsonl,
        images_root=args.images_root,
        g5_samples=args.g5_samples,
        g4_ticks=args.g4_ticks,
    )
    print(f"[Stage 0] Complete! Reports written to {args.output_dir}")


if __name__ == "__main__":
    main()
