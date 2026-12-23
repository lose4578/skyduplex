"""Targeted Long-Horizon Cross-Page Memory & Chat Retention Eval Suite (`eval_long_memory_12`, `#549`).

Evaluates 12 deterministic multi-page memory + dialogue retention tasks under configurable
Ablation C compaction modes (`c1_legacy_stale3`, `c2_watermark_rich_dialogue`, `c3_watermark_model_note`):
  - 6 Cross-Page Visual Memory Form-Fill tasks: read a unique code/total/ID on Page A -> click
    through 4 visual distraction pages (triggering keyframes / compaction) -> enter the exact
    remembered value on Page B and submit!
  - 6 Chat Preference & Fact Recall `<|say|>` tasks: receive a specific constraint/fact from user
    chat -> navigate across 4 visual pages (triggering keyframes / compaction) -> answer the
    user's follow-up question accurately in `<|say|>...<|/say|>`!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from skydive.protocol.ir import ActionType
from skydive.runner.compaction import CompactionConfig, CompactionMode


@dataclass(frozen=True)
class LongMemoryTaskSpec:
    task_id: str
    category: str  # "cross_page_form" | "chat_memory_say"
    goal: str
    secret_fact: str
    user_note: str = ""
    followup_question: str = ""
    num_distractor_pages: int = 4
    max_ticks: int = 16


def build_long_memory_12_tasks() -> List[LongMemoryTaskSpec]:
    """Return the fixed 12-task Ablation C long-horizon memory & chat retention suite."""
    return [
        # 6 Cross-Page Visual Fact -> Navigate -> Fill Form
        LongMemoryTaskSpec("mem_form_01", "cross_page_form", "Remember the Verification Code shown on Page 1, click Next through all pages, then type that exact code into the Final Form and click Submit.", "VRF-4821"),
        LongMemoryTaskSpec("mem_form_02", "cross_page_form", "Read the Invoice Total on Page 1, navigate through the intermediate pages, and enter the exact Invoice Total on the final page.", "$1,495"),
        LongMemoryTaskSpec("mem_form_03", "cross_page_form", "Note the Server Hostname on Page 1, proceed to the final confirmation page, and type the hostname to submit.", "gpu-node-09"),
        LongMemoryTaskSpec("mem_form_04", "cross_page_form", "Remember the Order Reference on Page 1, click Next until the final form, and submit the exact Order Reference.", "ORD-9074"),
        LongMemoryTaskSpec("mem_form_05", "cross_page_form", "Memorize the License Key on Page 1, navigate across the intervening pages, and enter it into the final box.", "KEY-77X2"),
        LongMemoryTaskSpec("mem_form_06", "cross_page_form", "Read the Project Codename on Page 1, advance to the final page, and submit the exact codename.", "FALCON-12"),
        # 6 Live Chat Preference / Fact (delivered as a live chat tick, NOT inside `[GOAL_STACK]`) -> Navigate -> Recall in `<|say|>`
        LongMemoryTaskSpec("mem_chat_01", "chat_memory_say", "Please advance through the wizard pages and answer my question at the end.", "ap-shenzhen-2", user_note="By the way, my preferred region is ap-shenzhen-2.", followup_question="Which region did I tell you I prefer?"),
        LongMemoryTaskSpec("mem_chat_02", "chat_memory_say", "Click Next through the preview pages and answer my follow-up at the end.", "850", user_note="Please remember to keep the budget cap strictly at $850.", followup_question="What budget cap did I specify earlier?"),
        LongMemoryTaskSpec("mem_chat_03", "chat_memory_say", "Proceed through the onboarding pages and answer my question at the end.", "maya@skydive.dev", user_note="Always notify 'maya@skydive.dev' when done.", followup_question="Who did I ask you to notify?"),
        LongMemoryTaskSpec("mem_chat_04", "chat_memory_say", "Advance through the dashboard pages and answer my question at the end.", "release-2.4", user_note="Use git branch 'release-2.4' for deployment.", followup_question="Which git branch should we use?"),
        LongMemoryTaskSpec("mem_chat_05", "chat_memory_say", "Click through the status screens and answer my question on the final page.", "6194", user_note="For reference, the backup PIN is 6194.", followup_question="Can you remind me of the backup PIN I gave you?"),
        LongMemoryTaskSpec("mem_chat_06", "chat_memory_say", "Walk through the onboarding pages and answer my follow-up at the end.", "Asia/Shanghai", user_note="Also note that my timezone is Asia/Shanghai.", followup_question="What timezone did I mention at the start?"),
    ]


def render_long_memory_html(spec: LongMemoryTaskSpec) -> str:
    """Render multi-page wizard app with distinct colorful distractor pages to trigger keyframes/compaction."""
    secret_js = json.dumps(spec.secret_fact)
    cat_js = json.dumps(spec.category)
    n_dist = int(spec.num_distractor_pages)
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{spec.task_id}</title>
<style>
  body {{ font-family: sans-serif; margin: 0; padding: 32px; transition: background 0.15s; }}
  .panel {{ background: #fff; border: 2px solid #2d3748; border-radius: 12px; padding: 28px; max-width: 780px; margin: 20px auto; }}
  .secret-box {{ font-size: 28px; font-weight: bold; padding: 18px; background: #ebf8ff; border: 2px solid #2b6cb0; border-radius: 8px; margin: 16px 0; }}
  input {{ font-size: 18px; padding: 10px 14px; width: 340px; border: 2px solid #4a5568; border-radius: 6px; }}
  button {{ font-size: 16px; padding: 12px 22px; background: #2b6cb0; color: #fff; border: none; border-radius: 6px; cursor: pointer; margin-top: 16px; }}
</style></head>
<body id="bd" style="background:#edf2f7;">
<div class="panel" id="panel"></div>
<script>
const CAT = {cat_js};
const SECRET = {secret_js};
const N_DIST = {n_dist};
const COLORS = ["#edf2f7", "#fed7d7", "#c6f6d5", "#fefcbf", "#e9d8fd", "#bee3f8"];
let step = 0;
window.__MEM_STATE__ = {{ step: 0, onFinal: false, formPassed: false }};

function render() {{
  document.getElementById("bd").style.background = COLORS[step % COLORS.length];
  const p = document.getElementById("panel");
  window.__MEM_STATE__.step = step;
  if (step === 0) {{
    if (CAT === "cross_page_form") {{
      p.innerHTML = '<h2>Page 1: Reference Data</h2><div class="secret-box">' + SECRET + '</div><p>Remember this exact value, then click Next.</p><button id="next-btn" onclick="goNext()">Next Page</button>';
    }} else {{
      p.innerHTML = '<h2>Page 1: Onboarding Start</h2><p>Welcome! Click Next Page to review the workspace screens.</p><button id="next-btn" onclick="goNext()">Next Page</button>';
    }}
  }} else if (step <= N_DIST) {{
    p.innerHTML = '<h2>Intermediate Page ' + (step + 1) + ' of ' + (N_DIST + 2) + '</h2><p>Visual transition block #' + step + ' (distractor content to exercise visual keyframe updates).</p><button id="next-btn" onclick="goNext()">Next Page</button>';
  }} else {{
    window.__MEM_STATE__.onFinal = true;
    if (CAT === "cross_page_form") {{
      p.innerHTML = '<h2>Final Page: Confirm Remembered Value</h2><input id="mem-input" placeholder="Enter remembered value..." /><br/><button id="submit-btn" onclick="doSubmit()">Submit</button>';
    }} else {{
      p.innerHTML = '<h2>Final Page: All Screens Reviewed</h2><p>Ready for user follow-up question in chat.</p>';
    }}
  }}
}}
window.goNext = function() {{ step += 1; render(); }};
window.doSubmit = function() {{
  const v = (document.getElementById("mem-input").value || "").trim();
  if (v.toLowerCase() === SECRET.toLowerCase()) {{
    window.__MEM_STATE__.formPassed = true;
    document.getElementById("panel").innerHTML = '<h2>Verified!</h2>';
  }}
}};
render();
</script></body></html>"""


def _start_mem_server(tasks: Sequence[LongMemoryTaskSpec]) -> Tuple[ThreadingHTTPServer, int]:
    html_by_id = {t.task_id: render_long_memory_html(t).encode("utf-8") for t in tasks}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            tid = self.path.lstrip("/").split("?")[0]
            body = html_by_id.get(tid, b"<h1>Not Found</h1>")
            self.send_response(200 if tid in html_by_id else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, port


def evaluate_long_memory_12(
    runner: Any,
    compaction_mode: CompactionMode = "c2_watermark_rich_dialogue",
    tasks: Optional[Sequence[LongMemoryTaskSpec]] = None,
    width: int = 1280,
    height: int = 704,
) -> Dict[str, Any]:
    """Run all 12 long-horizon memory + chat tasks under the specified Ablation C compaction mode."""
    from playwright.sync_api import sync_playwright
    from skydive.eval.batch0_eval import _execute_playwright_action

    runner.compactor.config.compaction_mode = compaction_mode
    task_list = list(tasks) if tasks is not None else build_long_memory_12_tasks()
    server, port = _start_mem_server(task_list)
    per_task: List[Dict[str, Any]] = []
    try:
        with sync_playwright() as pw:
            import os
            exec_path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
            launch_kw: Dict[str, Any] = {
                "headless": True,
                "args": ["--no-sandbox", "--disable-dev-shm-usage"],
            }
            if exec_path:
                launch_kw["executable_path"] = exec_path
            browser = pw.chromium.launch(**launch_kw)
            context = browser.new_context(viewport={"width": width, "height": height})
            page = context.new_page()
            for spec in task_list:
                page.goto(f"http://127.0.0.1:{port}/{spec.task_id}", wait_until="domcontentloaded")
                page.wait_for_selector("#panel", timeout=3000)
                t0 = time.monotonic()
                img0 = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                last_img = img0
                emb0 = runner.vit.encode_frame(img0)
                runner.start_session(initial_frame_embeds=emb0, timestamp_sec=0.0, user_goal=spec.goal)
                comp_before = runner.compactor.metrics.compaction_count
                if spec.category == "chat_memory_say" and spec.user_note:
                    # Inject the secret preference as a live chat utterance (recorded in
                    # `[DIALOGUE_HISTORY]` under C2, NOT baked into `[GOAL_STACK]`), then complete
                    # that chat-note goal entry so C1 cannot cheat via `[GOAL_STACK]`.
                    runner.ingest_user_input(0.2, spec.user_note)
                    runner.complete_goal(spec.user_note)

                passed = False
                followup_asked = False
                say_outputs: List[str] = []
                actions_taken: List[str] = []
                for _ in range(spec.max_ticks):
                    state = page.evaluate("() => window.__MEM_STATE__")
                    if spec.category == "chat_memory_say" and state.get("onFinal") and not followup_asked:
                        runner.ingest_user_input(time.monotonic() - t0, spec.followup_question)
                        followup_asked = True
                    out = runner.decode_micro_turn()
                    if out.mode == "say" and out.generated_text:
                        say_outputs.append(out.generated_text)
                        if spec.category == "chat_memory_say" and followup_asked:
                            # Score strictly on parsed `<|say|>...<|/say|>` body AFTER followup is asked.
                            raw_say = out.generated_text
                            if "<|say|>" in raw_say:
                                say_body = raw_say.split("<|say|>", 1)[1].split("<|/say|>", 1)[0]
                            else:
                                say_body = raw_say
                            if spec.secret_fact.lower() in say_body.lower():
                                passed = True
                                break
                    if out.parsed_action is not None:
                        if out.parsed_action.action_type == ActionType.ZOOM.value and out.parsed_action.bbox is not None:
                            from skydive.eval.batch0_eval import _crop_image_for_zoom

                            actions_taken.append(out.parsed_action.render_action_text(wrap_tags=False))
                            crop_img = _crop_image_for_zoom(last_img, out.parsed_action.bbox)
                            zoom_emb = runner.vit.encode_frame(crop_img)
                            runner.ingest_zoom_observation(
                                zoom_embeds=zoom_emb,
                                bbox=out.parsed_action.bbox,
                                timestamp_sec=time.monotonic() - t0,
                            )
                            continue
                        try:
                            step_g = runner.resolve_action_to_global(out.parsed_action)
                        except RuntimeError:
                            step_g = out.parsed_action
                        actions_taken.append(step_g.render_action_text(wrap_tags=False))
                        pre_act_embeds = (
                            runner.gate.belief_ref.detach().clone()
                            if runner.gate.belief_ref is not None
                            else None
                        )
                        from skydive.mac.console import target_pixels_changed

                        pre_img = last_img
                        page.wait_for_timeout(17)
                        fresh_img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                        fresh_emb = runner.vit.encode_frame(fresh_img)
                        ts_guard = time.monotonic() - t0
                        px_changed = target_pixels_changed(step_g, pre_img, fresh_img)
                        dec = runner.guard.evaluate(
                            step=step_g,
                            timestamp_sec=ts_guard,
                            pre_act_embeds=pre_act_embeds,
                            fresh_embeds=fresh_emb,
                            pixel_changed_override=px_changed,
                        )
                        if dec.dispatched:
                            _execute_playwright_action(page, step_g, width, height)
                            page.wait_for_timeout(120)
                            img_p = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
                            last_img = img_p
                            emb_p = runner.vit.encode_frame(img_p)
                        else:
                            last_img = fresh_img
                            emb_p = fresh_emb
                        ts_now = time.monotonic() - t0
                        runner.ingest_action_ack(ts_now, dec, fresh_frame_embeds=emb_p)
                        runner.ingest_frame_embeds(emb_p, timestamp_sec=ts_now + 0.05)
                    elif out.mode in ("wait", "sleep"):
                        runner.ingest_wait_heartbeat(time.monotonic() - t0)
                    state = page.evaluate("() => window.__MEM_STATE__")
                    if spec.category == "cross_page_form" and state.get("formPassed"):
                        passed = True
                        break
                final_state = page.evaluate("() => window.__MEM_STATE__")
                per_task.append(
                    {
                        "task_id": spec.task_id,
                        "category": spec.category,
                        "passed": passed,
                        "compactions": runner.compactor.metrics.compaction_count - comp_before,
                        "final_step": int(final_state.get("step", 0)),
                        "reached_final": bool(final_state.get("onFinal", False)),
                        "actions_taken": actions_taken[:16],
                        "say_outputs": say_outputs,
                        "elapsed_s": round(time.monotonic() - t0, 3),
                    }
                )
            browser.close()
    finally:
        server.shutdown()

    passed_total = sum(1 for r in per_task if r["passed"])
    form_rows = [r for r in per_task if r["category"] == "cross_page_form"]
    chat_rows = [r for r in per_task if r["category"] == "chat_memory_say"]
    return {
        "suite": "eval_long_memory_12",
        "compaction_mode": compaction_mode,
        "num_tasks": len(per_task),
        "passed_tasks": passed_total,
        "pass_rate": round(passed_total / float(max(len(per_task), 1)), 4),
        "cross_page_form_pass_rate": round(sum(1 for r in form_rows if r["passed"]) / float(max(len(form_rows), 1)), 4),
        "chat_memory_say_pass_rate": round(sum(1 for r in chat_rows if r["passed"]) / float(max(len(chat_rows), 1)), 4),
        "total_compactions": sum(int(r["compactions"]) for r in per_task),
        "per_task": per_task,
    }


def build_regime_compaction_config(
    compaction_mode: CompactionMode,
    regime: str = "natural_12k",
) -> CompactionConfig:
    """Build `CompactionConfig` for dual Ablation C eval regimes (`natural_12k` vs `forced_compaction_stress`).

    - `natural_12k`: production `16,384` window (`12,288` soft watermark). Tests whether `c1_legacy_stale3`
      prematurely evicts medium sessions while `c2`/`c3` retain full KV (`0` compactions).
    - `forced_compaction_stress`: tight `2,600` window (`1,950` soft / `2,470` hard watermark) so `c1`, `c2`,
      AND `c3` ALL compact mid-episode across the 5 pages — directly measuring post-compaction retention of
      `[DIALOGUE_HISTORY]` (`c2`) and model-generated `<note>` (`c3`) across the `s=0` reset boundary!
    """
    if regime == "forced_compaction_stress":
        return CompactionConfig(
            compaction_mode=compaction_mode,
            context_window=2600,
            soft_watermark_ratio=0.75,  # 1,950 tok (~2 keyframes -> guaranteed mid-episode compaction!)
            hard_watermark_ratio=0.95,  # 2,470 tok
        )
    if regime == "natural_12k":
        return CompactionConfig(compaction_mode=compaction_mode)
    raise ValueError(f"Unknown eval_long_memory_12 regime: {regime!r}")


def main() -> None:
    default_base = str(Path(os.environ.get("SKY_OSS_CKPT", "./checkpoints")) / "models" / "Qwen3.5-4B")
    parser = argparse.ArgumentParser(description="Skydive Long-Horizon Memory 12-Task Eval (Ablation C)")
    parser.add_argument("--model", required=True, help="Checkpoint path")
    parser.add_argument(
        "--base-model",
        default=default_base,
        help="Base HF model path supplying frozen ViT when checkpoint dropped model.visual",
    )
    parser.add_argument("--device-map", default="cuda:0", help="cuda:0 (4B) or auto (multi-GPU Qwen4-35B-A3B)")
    parser.add_argument("--max-memory-gib", type=int, default=None)
    parser.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-uninterrupted-tokens", type=int, default=None)
    parser.add_argument("--force-corner-anchors", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--compaction-mode",
        default="c2_watermark_rich_dialogue",
        choices=["c1_legacy_stale3", "c2_watermark_rich_dialogue", "c3_watermark_model_note", "all"],
    )
    parser.add_argument(
        "--regime",
        default="both",
        choices=["natural_12k", "forced_compaction_stress", "both"],
        help="Evaluate natural 12K watermark, forced mid-episode compaction stress (2.6K window), or both",
    )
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
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    modes: List[CompactionMode] = (
        ["c1_legacy_stale3", "c2_watermark_rich_dialogue", "c3_watermark_model_note"]
        if args.compaction_mode == "all"
        else [args.compaction_mode]  # type: ignore[list-item]
    )
    regimes = ["natural_12k", "forced_compaction_stress"] if args.regime == "both" else [args.regime]

    combined: Dict[str, Any] = {
        "model": args.model,
        "base_model": args.base_model,
        "model_family": fam,
        "reasoning_effort": eff,
        "force_corner_anchors": use_corners,
        "regimes": {},
    }
    for reg in regimes:
        combined["regimes"][reg] = {}
        for mode in modes:
            cfg = RunnerConfig(
                gate_config=make_g3_gate_config(force_corner_anchors=use_corners),
                compaction_config=build_regime_compaction_config(mode, reg),
                max_uninterrupted_tokens=max_toks,
                model_family=fam,
                reasoning_effort=eff,
                allow_autonomous_sleep=False,
            )
            runner = StatefulSessionRunner(model=model, tokenizer=tok, protocol_tokens=pt, vit=vit, config=cfg)
            res = evaluate_long_memory_12(runner, compaction_mode=mode)
            res["regime"] = reg
            combined["regimes"][reg][mode] = res
            per_path = args.output_json.with_name(f"{args.output_json.stem}_{reg}_{mode}{args.output_json.suffix}")
            per_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[eval_long_memory_12] regime={reg} mode={mode} pass_rate={res['pass_rate']} "
                f"({res['passed_tasks']}/{res['num_tasks']}) form={res['cross_page_form_pass_rate']} "
                f"chat={res['chat_memory_say_pass_rate']} compactions={res['total_compactions']}",
                flush=True,
            )
    args.output_json.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
