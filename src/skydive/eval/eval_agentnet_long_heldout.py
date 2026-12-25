"""Held-Out Real-OS AgentNet Long-Horizon Multi-Step Streaming Eval (`eval_agentnet_long_heldout`).

Evaluates strictly held-out, OSWorld-deduped `15–28`-step real Ubuntu desktop trajectories from
`clean/bucket3_agentnet/g5_holdout_500.jsonl` (14 trajectories, 285 real-OS steps, ZERO training
overlap!) inside live `StatefulSessionRunner` (uncompacted `context_window=131072`,
`allow_autonomous_sleep=True`, `force_corner_anchors=True`, Option A native-resolution `zoom()`).

For each trajectory `t = 0 .. T-1`:
  1. Streams real `1920x1080` desktop frame `t` via frozen ViT + `DualKeyBeliefGate` (keyframe /
     sparse delta quads + 2 corner anchors), accumulating real multi-step KV context (`~10K–26K`).
  2. Decodes the model's live streaming response (`decode_micro_turn()`). If the model invokes
     Option A `zoom(x1,y1,x2,y2)`, crops the native `1920x1080` frame, feeds `ingest_zoom_observation`,
     and decodes 1 follow-up turn to obtain the global `zoom_click` coordinate.
  3. Scores against the ground-truth real-OS action (`click`, `double_click`, `right_click`, `drag`,
     `move`) split across **Early (`t < 10`)** vs **Late Long-Context (`t >= 10`)**:
       - `click_acc_5pct` (normalized Euclidean distance `<= 0.05`)
       - `click_acc_8pct` (normalized Euclidean distance `<= 0.08`)
       - `click_median_l2_norm`
       - `action_type_match_rate`
       - `zoom_rate`, `zero_cot_rate`, `parse_rate`
       - `premature_sleep_rate` & `wait_rate` (mid-task stalls on unfinished workflows!)
       - `decode_ms_median`
  4. Feeds a clean synthetic `[ack #k: dispatched]` matching the ground-truth action so the stream
     stays synchronized with the real desktop screenshot sequence `img_{t+1}` without open-loop drift.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from skydive.protocol.ir import ActionStep, ActionType
from skydive.runner.compaction import CompactionConfig


def load_heldout_long_trajectories(
    holdout_jsonl: Path,
    images_dir: Path,
    *,
    min_steps: int = 15,
    max_trajectories: Optional[int] = None,
) -> List[Tuple[str, str, List[Dict[str, Any]]]]:
    """Load strictly held-out multi-step AgentNet trajectories grouped by task_id."""
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(holdout_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = str(row["task_id"])
            by_task[tid].append(row)

    trajs: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    for tid, rows in by_task.items():
        if len(rows) < min_steps:
            continue
        rows_sorted = sorted(rows, key=lambda r: str(r.get("id", "")))
        # Verify all images exist before accepting trajectory
        if not all((images_dir / str(r["image_path"])).is_file() for r in rows_sorted):
            continue
        first_msg = str(rows_sorted[0]["messages"][0]["content"])
        goal = first_msg.split("<|vision_end|>\n", 1)[-1].strip()
        trajs.append((tid, goal, rows_sorted))

    trajs.sort(key=lambda item: (-len(item[2]), item[0]))
    if max_trajectories is not None and max_trajectories > 0:
        trajs = trajs[: int(max_trajectories)]
    return trajs


def _extract_gt_xy(ir: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if ir.get("norm_x") is not None and ir.get("norm_y") is not None:
        return (float(ir["norm_x"]), float(ir["norm_y"]))
    params = ir.get("params") or {}
    if params.get("x") is not None and params.get("y") is not None:
        return (float(params["x"]), float(params["y"]))
    if params.get("x1") is not None and params.get("y1") is not None:
        return (float(params["x1"]), float(params["y1"]))
    return None


def _extract_pred_xy(step: ActionStep) -> Optional[Tuple[float, float]]:
    if step.x is not None and step.y is not None:
        return (float(step.x), float(step.y))
    if step.bbox is not None and len(step.bbox) == 4:
        return ((float(step.bbox[0]) + float(step.bbox[2])) * 0.5, (float(step.bbox[1]) + float(step.bbox[3])) * 0.5)
    return None


def _build_gt_action_step(ir: Dict[str, Any]) -> ActionStep:
    atype = str(ir.get("action_type", "click"))
    xy = _extract_gt_xy(ir)
    if atype in ("click", "double_click", "right_click", "move") and xy is not None:
        mapped = ActionType.CLICK.value if atype == "move" else atype
        return ActionStep(action_type=mapped, x=xy[0], y=xy[1])
    if atype == "drag":
        p = ir.get("params") or {}
        sx = float(p.get("x1", p.get("x", xy[0] if xy else 0.5)))
        sy = float(p.get("y1", p.get("y", xy[1] if xy else 0.5)))
        ex = float(p.get("x2", p.get("end_x", sx)))
        ey = float(p.get("y2", p.get("end_y", sy)))
        return ActionStep(action_type=ActionType.DRAG.value, x=sx, y=sy, end_x=ex, end_y=ey)
    return ActionStep(action_type=ActionType.CLICK.value, x=xy[0] if xy else 0.5, y=xy[1] if xy else 0.5)


def _is_pointer_type_compatible(pred_type: str, gt_type: str) -> bool:
    if pred_type == gt_type:
        return True
    # Treat click/move and click_and_type/click gently in type match if both target pointer
    if gt_type == "move" and pred_type == "click":
        return True
    if gt_type == "click" and pred_type == "click_and_type":
        return True
    return False


def _safe_rate(vals: Sequence[bool]) -> Optional[float]:
    if not vals:
        return None
    return round(sum(1 for v in vals if v) / float(len(vals)), 4)


def _safe_median(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(statistics.median(vals)), 4)


def summarize_step_rows(step_rows: Sequence[Dict[str, Any]], traj_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def _agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        coord_rows = [r for r in rows if r.get("gt_has_xy")]
        l2_vals = [float(r["l2_norm"]) for r in coord_rows if r.get("l2_norm") is not None]
        dec_vals = [float(r["decode_ms"]) for r in rows if r.get("decode_ms") is not None]
        return {
            "num_steps": len(rows),
            "parse_action_rate": _safe_rate([bool(r["has_parsed_action"]) for r in rows]),
            "action_type_match_rate": _safe_rate([bool(r["type_match"]) for r in rows]),
            "click_acc_5pct": _safe_rate([bool(r["hit_5pct"]) for r in coord_rows]),
            "click_acc_8pct": _safe_rate([bool(r["hit_8pct"]) for r in coord_rows]),
            "click_median_l2_norm": _safe_median(l2_vals),
            "zoom_rate": _safe_rate([bool(r["zoom_used"]) for r in rows]),
            "zero_cot_rate": _safe_rate([bool(r["is_zero_cot"]) for r in rows]),
            "premature_sleep_rate": _safe_rate([bool(r["is_sleep"]) for r in rows]),
            "wait_rate": _safe_rate([bool(r["is_wait"]) for r in rows]),
            "decode_ms_median": round(float(statistics.median(dec_vals)), 2) if dec_vals else None,
        }

    early = [r for r in step_rows if int(r["step_idx"]) < 10]
    late = [r for r in step_rows if int(r["step_idx"]) >= 10]
    max_kvs = [int(t["kv_len_final"]) for t in traj_rows]
    return {
        "suite": "eval_agentnet_long_heldout",
        "num_trajectories": len(traj_rows),
        "num_steps": len(step_rows),
        "kv_len_final_mean": round(sum(max_kvs) / float(max(1, len(max_kvs))), 1) if max_kvs else 0.0,
        "kv_len_final_max": max(max_kvs) if max_kvs else 0,
        "total_compactions": sum(int(t["compactions"]) for t in traj_rows),
        "overall": _agg(step_rows),
        "early_steps_0_9": _agg(early),
        "late_steps_10_plus": _agg(late),
        "per_trajectory": list(traj_rows),
    }


def evaluate_agentnet_long_heldout(
    runner: Any,
    trajectories: Sequence[Tuple[str, str, List[Dict[str, Any]]]],
    images_dir: Path,
) -> Dict[str, Any]:
    """Run live uncompacted streaming evaluation over held-out multi-step AgentNet workflows."""
    from skydive.eval.batch0_eval import _crop_image_for_zoom

    runner.compactor.config.compaction_mode = "c2_watermark_rich_dialogue"
    runner.compactor.config.context_window = max(131072, int(runner.compactor.config.context_window))
    runner.compactor.config.soft_watermark_ratio = 0.98
    runner.compactor.config.hard_watermark_ratio = 0.99

    all_steps: List[Dict[str, Any]] = []
    traj_summaries: List[Dict[str, Any]] = []

    for tid, goal, rows in trajectories:
        t0 = time.monotonic()
        comp_before = runner.compactor.metrics.compaction_count
        traj_steps: List[Dict[str, Any]] = []

        for step_idx, row in enumerate(rows):
            img_path = images_dir / str(row["image_path"])
            img = Image.open(img_path).convert("RGB")
            emb = runner.vit.encode_frame(img)
            ts = float(step_idx) * 1.5
            if step_idx == 0:
                runner.start_session(initial_frame_embeds=emb, timestamp_sec=0.0, user_goal=goal)
            else:
                runner.ingest_frame_embeds(emb, timestamp_sec=ts)

            kv_before = int(runner.seq_len)
            t_dec0 = time.perf_counter()
            out = runner.decode_micro_turn()
            dec_ms = (time.perf_counter() - t_dec0) * 1000.0

            zoom_used = False
            final_out = out
            resolved_step: Optional[ActionStep] = None

            if out.parsed_action is not None:
                if out.parsed_action.action_type == ActionType.ZOOM.value and out.parsed_action.bbox is not None:
                    zoom_used = True
                    crop_img = _crop_image_for_zoom(img, out.parsed_action.bbox)
                    zoom_emb = runner.vit.encode_frame(crop_img)
                    runner.ingest_zoom_observation(
                        zoom_embeds=zoom_emb,
                        bbox=out.parsed_action.bbox,
                        timestamp_sec=ts + 0.25,
                    )
                    t_dec1 = time.perf_counter()
                    final_out = runner.decode_micro_turn()
                    dec_ms += (time.perf_counter() - t_dec1) * 1000.0
                    if final_out.parsed_action is not None:
                        try:
                            resolved_step = runner.resolve_action_to_global(final_out.parsed_action)
                        except RuntimeError:
                            resolved_step = final_out.parsed_action
                else:
                    try:
                        resolved_step = runner.resolve_action_to_global(out.parsed_action)
                    except RuntimeError:
                        resolved_step = out.parsed_action

            ir = row["ir"]
            gt_type = str(ir.get("action_type", "click"))
            gt_xy = _extract_gt_xy(ir)
            pred_xy = _extract_pred_xy(resolved_step) if resolved_step is not None else None
            l2: Optional[float] = None
            if gt_xy is not None and pred_xy is not None:
                l2 = math.hypot(pred_xy[0] - gt_xy[0], pred_xy[1] - gt_xy[1])

            think_str = str(getattr(out, "think_text", "") or "").strip()
            rec = {
                "task_id": tid,
                "step_idx": step_idx,
                "kv_len": kv_before,
                "mode": str(final_out.mode),
                "is_sleep": bool(out.mode == "sleep" or final_out.mode == "sleep"),
                "is_wait": bool(out.mode == "wait"),
                "is_zero_cot": bool(len(think_str) == 0),
                "zoom_used": bool(zoom_used),
                "has_parsed_action": bool(resolved_step is not None),
                "gt_type": gt_type,
                "pred_type": str(resolved_step.action_type) if resolved_step is not None else None,
                "type_match": bool(
                    resolved_step is not None and _is_pointer_type_compatible(resolved_step.action_type, gt_type)
                ),
                "gt_has_xy": bool(gt_xy is not None),
                "l2_norm": round(l2, 5) if l2 is not None else None,
                "hit_5pct": bool(l2 is not None and l2 <= 0.05),
                "hit_8pct": bool(l2 is not None and l2 <= 0.08),
                "decode_ms": round(dec_ms, 2),
            }
            traj_steps.append(rec)
            all_steps.append(rec)

            # Synchronize runner ledger with ground-truth transition so next frame stays coherent
            gt_step = _build_gt_action_step(ir)
            ack_dec = runner.guard.evaluate(
                step=gt_step,
                timestamp_sec=ts + 0.5,
                pre_act_embeds=emb,
                fresh_embeds=emb,
                pixel_changed_override=False,
            )
            runner.ingest_action_ack(ts + 0.5, ack_dec, fresh_frame_embeds=emb)

        t_hit8 = _safe_rate([bool(r["hit_8pct"]) for r in traj_steps if r["gt_has_xy"]])
        t_slp = _safe_rate([bool(r["is_sleep"]) for r in traj_steps])
        t_zm = _safe_rate([bool(r["zoom_used"]) for r in traj_steps])
        tsum = {
            "task_id": tid,
            "num_steps": len(rows),
            "kv_len_final": int(runner.seq_len),
            "compactions": int(runner.compactor.metrics.compaction_count - comp_before),
            "click_acc_8pct": t_hit8,
            "premature_sleep_rate": t_slp,
            "zoom_rate": t_zm,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        traj_summaries.append(tsum)
        print(
            f"[eval_agentnet_long_heldout] {tid[:12]} steps={len(rows):2d} kv={tsum['kv_len_final']:5d} "
            f"hit@8%={t_hit8} zoom={t_zm} prem_sleep={t_slp} comp={tsum['compactions']} ({tsum['elapsed_s']}s)",
            flush=True,
        )

    return summarize_step_rows(all_steps, traj_summaries)


def format_markdown_report(summary: Dict[str, Any]) -> str:
    def _pct(v: Optional[float]) -> str:
        return "—" if v is None else f"{v * 100.0:.1f}%"

    lines = [
        "# Held-Out Real-OS AgentNet Long-Horizon Eval (`eval_agentnet_long_heldout`)",
        f"- **Model**: `{summary.get('model', '')}` (`{summary.get('model_family', '')}`, corner_anchors=`{summary.get('force_corner_anchors')}`)",
        f"- **Trajectories**: `{summary['num_trajectories']}` (`{summary['num_steps']}` real-OS steps, mean final KV=`{summary['kv_len_final_mean']}`, max KV=`{summary['kv_len_final_max']}`, compactions=`{summary['total_compactions']}`)",
        "",
        "| Slice | Steps | Parse Act | Type Match | Click@5% | Click@8% | Med L2 | Zoom% | 0-CoT% | Prem.Sleep% | Wait% | Decode Med |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in [("Overall", "overall"), ("Early (0–9)", "early_steps_0_9"), ("Late (10+)", "late_steps_10_plus")]:
        m = summary[key]
        lines.append(
            f"| **{label}** | {m['num_steps']} | {_pct(m['parse_action_rate'])} | {_pct(m['action_type_match_rate'])} | "
            f"**{_pct(m['click_acc_5pct'])}** | **{_pct(m['click_acc_8pct'])}** | {m['click_median_l2_norm']} | "
            f"{_pct(m['zoom_rate'])} | {_pct(m['zero_cot_rate'])} | {_pct(m['premature_sleep_rate'])} | "
            f"{_pct(m['wait_rate'])} | {m['decode_ms_median']} ms |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    default_base = str(Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints")) / "models" / "Qwen3.5-4B")
    default_holdout = str(Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/g5_holdout_500.jsonl")
    default_imgs = str(Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/images")

    parser = argparse.ArgumentParser(description="Skydive Held-Out Real-OS AgentNet Long-Horizon Streaming Eval")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-model", default=default_base)
    parser.add_argument("--holdout-jsonl", type=Path, default=Path(default_holdout))
    parser.add_argument("--images-dir", type=Path, default=Path(default_imgs))
    parser.add_argument("--min-steps", type=int, default=15)
    parser.add_argument("--max-trajectories", type=int, default=14)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-uninterrupted-tokens", type=int, default=None)
    parser.add_argument("--force-corner-anchors", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    from skydive.eval.batch0_eval import (
        default_eval_max_tokens,
        detect_checkpoint_corner_anchors,
        load_eval_model_and_vit,
        make_g3_gate_config,
        resolve_eval_model_family_and_effort,
    )
    from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner

    trajs = load_heldout_long_trajectories(
        args.holdout_jsonl,
        args.images_dir,
        min_steps=args.min_steps,
        max_trajectories=args.max_trajectories,
    )
    if not trajs:
        raise RuntimeError(f"No held-out trajectories >= {args.min_steps} steps found in {args.holdout_jsonl}")

    model, tok, pt, vit = load_eval_model_and_vit(
        args.model,
        base_model_path=args.base_model,
        device=args.device_map,
        max_memory_gib=args.max_memory_gib,
    )
    fam, eff = resolve_eval_model_family_and_effort(model, reasoning_effort=args.reasoning_effort)
    use_corners = (
        bool(args.force_corner_anchors)
        if args.force_corner_anchors is not None
        else detect_checkpoint_corner_anchors(args.model, model=model)
    )
    max_toks = (
        int(args.max_uninterrupted_tokens)
        if args.max_uninterrupted_tokens is not None
        else default_eval_max_tokens(fam, eff)
    )
    cfg = RunnerConfig(
        gate_config=make_g3_gate_config(force_corner_anchors=use_corners),
        compaction_config=CompactionConfig(
            compaction_mode="c2_watermark_rich_dialogue",
            context_window=131072,
            soft_watermark_ratio=0.98,
            hard_watermark_ratio=0.99,
        ),
        max_uninterrupted_tokens=max_toks,
        model_family=fam,
        reasoning_effort=eff,
        allow_autonomous_sleep=True,
    )
    runner = StatefulSessionRunner(model=model, tokenizer=tok, protocol_tokens=pt, vit=vit, config=cfg)
    res = evaluate_agentnet_long_heldout(runner, trajs, args.images_dir)
    res.update(
        {
            "model": args.model,
            "base_model": args.base_model,
            "model_family": fam,
            "reasoning_effort": eff,
            "force_corner_anchors": use_corners,
        }
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    rep_md = format_markdown_report(res)
    args.output_json.with_name("report.md").write_text(rep_md, encoding="utf-8")
    print(rep_md, flush=True)


if __name__ == "__main__":
    main()
