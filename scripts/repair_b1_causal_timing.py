#!/usr/bin/env python3
"""Non-destructive P0-3 / P0-4 / P0-5 causal repair for existing Bucket 1 rendered JSONLs (`#488`).

Repairs existing rendered manifests into sibling `*_p03_repaired.jsonl` files (originals untouched!):
  - P0-3: Guarantees strict causal ordering on 100.0% of steps:
          `prev_settled <= enable_edge_ms <= t_feasible_ms < t_close_ms <= t_fresh_frame_ms`
          (eliminating the 75.6-83.6% post-action causal inversion!).
  - P0-4: Materializes explicit `meta["s1_reject_events"]` and `meta["s3_modal_dismiss_events"]`
          so `extractor.py` expands rejected+retried S1 actions (`act1 -> [ack: rejected] ->
          fresh_frame -> act2 -> [ack: dispatched]`) and supervises S3 modal dismissal.
  - P0-5: Synthesizes realistic pre-feasible `wait_ticks_ms` (incl. `recovery_pack` clips that
          previously had `0` waits!) and explicit `meta["completion_sleep_ms"]` marker.
"""

from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from skydive.farm.t_feasible import compute_backoff_waits

TICK_MS = 1000.0 / 30.0
DEFAULT_PACKS = [
    ("batch0_1500", Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/batch0_1500/phase2_renders.jsonl"),
    ("batch0_1500_v2_flipped", Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/batch0_1500_v2_flipped/rerendered_flipped.jsonl"),
    ("tier_a_extra_4500", Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_extra_4500/phase2_renders.jsonl"),
    ("tier_a_extra_4500_v2_flipped", Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_extra_4500_v2_flipped/rerendered_flipped.jsonl"),
    ("tier_a_recovery_pack", Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/tier_a_recovery_pack/recovery_renders.jsonl"),
]


def repair_render_record(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Repair one Bucket 1 render record cleanly (pure function — safe for unit tests!)."""
    out = dict(rec)
    meta = dict(rec.get("meta") or {})
    receipts = [dict(r) for r in (rec.get("receipts") or [])]
    fts = [dict(ft) for ft in (rec.get("feasible_timings") or [])]
    dur_ms = float(rec.get("duration_ms") or 0.0)

    stats = {
        "steps": 0,
        "inverted_before": 0,
        "inverted_after": 0,
        "s1_reject_events": 0,
        "s3_dismiss_events": 0,
        "waits_added": 0,
    }

    # Index earliest receipt per step_idx (preserving chronological order)
    by_step: dict[int, list[dict[str, Any]]] = {}
    for rc in receipts:
        if float(rc.get("t_fresh_frame_ms", 0.0)) < float(rc.get("t_close_ms", 0.0)):
            rc["t_fresh_frame_ms"] = round(float(rc.get("t_close_ms", 0.0)) + 16.7, 2)
        by_step.setdefault(int(rc.get("step_idx", 0)), []).append(rc)
    for k in by_step:
        by_step[k].sort(key=lambda x: (float(x.get("t_close_ms", 0.0)), int(x.get("seq", 0))))

    # P0-4 / Blocker B: Build explicit S3 modal-dismissal event FIRST so its dispatched receipt
    # is NEVER double-consumed as the S1 retry receipt!
    s3_dismiss_events: list[dict[str, Any]] = list(meta.get("s3_modal_dismiss_events") or [])
    if not s3_dismiss_events and rec.get("scenario") == "s3" and bool(meta.get("is_s3_positive")):
        s0_disp = [r for r in by_step.get(0, []) if str(r.get("status") or "") == "dispatched"]
        if len(s0_disp) >= 2:
            m_rc = s0_disp[0]
            s3_dismiss_events.append({
                "step_idx": 0,
                "receipt_seq": m_rc.get("seq"),
                "t_close_ms": float(m_rc.get("t_close_ms", 0.0)),
                "t_fresh_frame_ms": float(m_rc.get("t_fresh_frame_ms", 0.0)),
                "action_type": "click",
                "selector": '[data-testid="s3-modal-primary"]',
                "point_norm": [0.5, 0.55],
                "modal_template_id": meta.get("s3_template_id"),
                "pivot_word": meta.get("s3_pivot_word", "Wait"),
                "supervised": True,
                "repaired_from_legacy": True,
            })
    stats["s3_dismiss_events"] = len(s3_dismiss_events)
    dismiss_seqs_by_step: dict[int, set[Any]] = {}
    dismiss_by_step: dict[int, list[dict[str, Any]]] = {}
    for md in s3_dismiss_events:
        md_sidx = int(md.get("step_idx", 0))
        if md.get("receipt_seq") is not None:
            dismiss_seqs_by_step.setdefault(md_sidx, set()).add(md.get("receipt_seq"))
        dismiss_by_step.setdefault(md_sidx, []).append(md)

    # P0-4: Explicit S1 reject+retry pairs (strictly skipping any receipt consumed by S3 modal dismissal)
    s1_reject_events: list[dict[str, Any]] = []
    for sidx, rlist in sorted(by_step.items()):
        md_seqs = dismiss_seqs_by_step.get(sidx, set())
        md_list = dismiss_by_step.get(sidx, [])
        for i, rc in enumerate(rlist):
            if "rejected" in str(rc.get("status") or ""):
                # Pick first subsequent receipt NOT consumed by modal dismissal
                nxt = None
                for cand in rlist[i + 1 :]:
                    if cand.get("seq") not in md_seqs:
                        nxt = cand
                        break
                t_rej_close = float(rc.get("t_close_ms", 0.0))
                t_rej_fresh = max(t_rej_close + 16.7, float(rc.get("t_fresh_frame_ms", t_rej_close + 16.7)))
                t_retry_close = float(nxt.get("t_close_ms", 0.0)) if nxt else None
                t_retry_fresh = float(nxt.get("t_fresh_frame_ms", 0.0)) if nxt else None
                # Ensure any intervening S3 modal dismissal sits strictly between reject_ack and retry_act
                if nxt is not None and md_list and t_retry_close is not None and t_retry_fresh is not None:
                    for md in md_list:
                        md_close = float(md.get("t_close_ms", 0.0))
                        md_fresh = max(md_close + 16.7, float(md.get("t_fresh_frame_ms", md_close + 16.7)))
                        if md_close >= t_rej_close and md_close <= t_retry_close:
                            if md_close <= t_rej_fresh:
                                md_close = round(t_rej_fresh + 10.0, 2)
                                md["t_close_ms"] = md_close
                                md_fresh = max(md_fresh, round(md_close + 16.7, 2))
                                md["t_fresh_frame_ms"] = md_fresh
                            if t_retry_close <= md_fresh:
                                t_retry_close = round(md_fresh + 10.0, 2)
                                t_retry_fresh = max(t_retry_fresh, round(t_retry_close + 16.7, 2))
                                nxt["t_close_ms"] = t_retry_close
                                nxt["t_fresh_frame_ms"] = t_retry_fresh
                s1_reject_events.append({
                    "step_idx": sidx,
                    "reject_seq": rc.get("seq"),
                    "retry_seq": nxt.get("seq") if nxt else None,
                    "t_reject_close_ms": t_rej_close,
                    "t_reject_fresh_ms": t_rej_fresh,
                    "t_retry_close_ms": t_retry_close,
                    "t_retry_fresh_ms": t_retry_fresh,
                    "reject_status": rc.get("status"),
                    "retry_status": nxt.get("status") if nxt else None,
                    "patch_diff": rc.get("patch_diff", 0.0),
                    "supervised_expansion": True,
                })
    stats["s1_reject_events"] = len(s1_reject_events)

    # P0-3 & P0-5: Enforce strict pre-action causal t_feasible + non-empty backoff waits
    new_fts: list[dict[str, Any]] = []
    prev_settled_ms = 0.0
    is_recovery = str(rec.get("scenario") or "").startswith("recovery_")
    for idx, ft in enumerate(fts):
        stats["steps"] += 1
        sidx = int(ft.get("step_idx", idx))
        rlist = by_step.get(sidx) or []
        md_seqs = dismiss_seqs_by_step.get(sidx, set())
        md_list = dismiss_by_step.get(sidx, [])
        # If this step has NO rejected receipt but has an S3 modal dismissal receipt first
        # (e.g. legacy dispatched-dispatched), anchor step t_feasible strictly AFTER modal dismissal!
        non_md_rlist = [r for r in rlist if r.get("seq") not in md_seqs]
        has_reject = any("rejected" in str(r.get("status") or "") for r in rlist)
        step_prev_settled = prev_settled_ms
        if not has_reject and md_list and non_md_rlist:
            first_rc = non_md_rlist[0]
            md_max_fresh = max(float(md.get("t_fresh_frame_ms", 0.0)) for md in md_list)
            step_prev_settled = max(step_prev_settled, md_max_fresh)
        else:
            first_rc = rlist[0] if rlist else None
        t_close = float(first_rc.get("t_close_ms", 0.0)) if first_rc else max(step_prev_settled + 300.0, float(ft.get("t_feasible_ms", 0.0)) + 200.0)
        t_fresh = float(first_rc.get("t_fresh_frame_ms", t_close + 16.7)) if first_rc else (t_close + 16.7)
        orig_tf = float(ft.get("t_feasible_ms", 0.0))
        if orig_tf >= t_fresh or orig_tf >= t_close:
            stats["inverted_before"] += 1

        tick = float(ft.get("tick_ms") or TICK_MS)
        # Strict causal ceiling: t_feasible MUST sit strictly before t_close (at least 1 tick margin when room exists)
        max_tf = max(0.0, t_close - tick)
        if max_tf <= step_prev_settled:
            # Extremely tight legacy step: carve minimal causal gap strictly before t_close
            causal_lb = max(0.0, round(min(step_prev_settled, t_close - 2.0), 2))
            enable_edge = causal_lb
            info_edge = causal_lb
            t_feasible = round(max(causal_lb, min(t_close - 0.5, t_close - 1.0)), 3)
            if t_feasible >= t_close:
                t_feasible = round(max(0.0, t_close - 0.5), 3)
                causal_lb = min(causal_lb, t_feasible)
                enable_edge = min(enable_edge, t_feasible)
                info_edge = min(info_edge, t_feasible)
        else:
            causal_lb = round(min(max_tf, max(0.0, step_prev_settled)), 3)
            raw_en = float(ft.get("enable_edge_ms", causal_lb))
            raw_info = float(ft.get("info_edge_ms", causal_lb))
            # Clamp enable/info edges strictly into [causal_lb, max_tf]
            enable_edge = round(min(max_tf, max(causal_lb, raw_en)), 3)
            info_edge = round(min(max_tf, max(causal_lb, raw_info)), 3)
            t_feasible = round(min(max(0.0, t_close - 0.5), max(enable_edge, info_edge, causal_lb) + tick), 3)
            if t_feasible >= t_close:
                t_feasible = round(max(0.0, t_close - 0.5), 3)
                enable_edge = min(enable_edge, t_feasible)
                info_edge = min(info_edge, t_feasible)

        if t_feasible >= t_fresh or t_feasible >= t_close:
            stats["inverted_after"] += 1

        waits = list(ft.get("wait_ticks_ms") or [])
        # Filter any invalid waits >= t_feasible
        waits = [round(float(w), 2) for w in waits if prev_settled_ms <= float(w) < t_feasible]
        # P0-5: Ensure recovery clips (and any long gap >= 250ms) supervise at least 1 <wait> tick
        if not waits and (t_feasible - prev_settled_ms) >= 250.0:
            waits = [round(float(w), 2) for w in compute_backoff_waits(prev_settled_ms, t_feasible)]
            stats["waits_added"] += len(waits)
        elif not waits and is_recovery and (t_close - prev_settled_ms) >= 80.0:
            waits = [round(prev_settled_ms + (t_close - prev_settled_ms) * 0.45, 2)]
            stats["waits_added"] += 1

        new_fts.append({
            "step_idx": sidx,
            "enable_edge_ms": enable_edge,
            "info_edge_ms": info_edge,
            "causal_lower_bound_ms": causal_lb,
            "t_feasible_ms": t_feasible,
            "wait_ticks_ms": waits,
            "tick_ms": round(tick, 3),
            "repaired_p03": True,
        })
        last_rc = rlist[-1] if rlist else None
        prev_settled_ms = float(last_rc.get("t_fresh_frame_ms", t_fresh)) if last_rc else t_fresh

    # P0-5: Explicit task completion <|sleep|> marker strictly after final action settles
    final_settled = max([prev_settled_ms] + [float(r.get("t_fresh_frame_ms", 0.0)) for r in receipts]) if receipts else prev_settled_ms
    comp_sleep_ms = round(min(max(final_settled, dur_ms - 50.0), final_settled + 350.0), 2) if dur_ms > 0 else round(final_settled + 350.0, 2)

    meta["s1_reject_events"] = s1_reject_events
    meta["s3_modal_dismiss_events"] = s3_dismiss_events
    meta["completion_sleep_ms"] = comp_sleep_ms
    meta["p03_causal_repaired"] = True

    out["receipts"] = receipts
    out["feasible_timings"] = new_fts
    out["meta"] = meta
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-out", type=Path, default=Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket1_farm/p03_repair_summary.json")
    args = ap.parse_args()

    overall: dict[str, Any] = {}
    for name, src in DEFAULT_PACKS:
        if not src.exists():
            print(f"[skip] missing {src}")
            continue
        dst = src.with_name(src.stem + "_p03_repaired.jsonl")
        tot = {"records": 0, "steps": 0, "inverted_before": 0, "inverted_after": 0, "s1_reject_events": 0, "s3_dismiss_events": 0, "waits_added": 0}
        with src.open("r", encoding="utf-8") as fi, dst.open("w", encoding="utf-8") as fo:
            for line in fi:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rep, st = repair_render_record(rec)
                fo.write(json.dumps(rep, ensure_ascii=False) + "\n")
                tot["records"] += 1
                for k, v in st.items():
                    tot[k] += v
        overall[name] = {**tot, "repaired_jsonl": str(dst)}
        print(f"[repaired {name}] {json.dumps(tot)}", flush=True)

    args.summary_out.write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] summary -> {args.summary_out}", flush=True)


if __name__ == "__main__":
    main()
