"""Stage 0 Gate G4: End-to-end streaming latency (p50/p95/p99), compaction SLA & logit parity.

Blueprint §4.4 & §8.2 (G4):
- Runs a continuous real-time streaming stress test (up to 20 minutes simulated or configurable
  tick count) through `StatefulSessionRunner`, mixing:
  - `1x4` sparse delta quad ticks (2–12 quads)
  - empty `<t.t seconds>` wait-backoff heartbeats
  - periodic `>40%` full-screen keyframes
  - `16K` 5-section synchronous compactions at 75%–95% watermark (`s = 0` reset)
- Measures:
  - Micro-turn prefill + 1-token `<|wait|>` decode latency (`p50 / p95 / p99`, target `<= 35 ms` on H100)
  - Full-frame static-pair ViT encoding latency (`p50 / p95`)
  - `16K` synchronous compaction Prefill latency
  - Zero-recompute tick ratio (`>= 99.8%` target) & prefix KV reuse ratio (`>= 84.0%` target)
  - Full-forward vs incremental-decode logit parity (`verify_incremental_logit_parity`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from skydive.perception.vit_wrapper import FrozenStaticPairViT
from skydive.protocol.ticks import build_visual_tick, build_wait_heartbeat_tick, full_grid_quad_coords
from skydive.protocol.tokens import bind_protocol_tokens
from skydive.runner.compaction import CompactionConfig
from skydive.runner.stateful_runner import (
    RunnerConfig,
    StatefulSessionRunner,
    verify_incremental_logit_parity,
)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_g4_latency(
    model: torch.nn.Module,
    tokenizer: Any,
    vit: Optional[FrozenStaticPairViT] = None,
    num_ticks: int = 1200,
    grid_hw: Tuple[int, int] = (22, 40),
    context_window: int = 16384,
    is_qwen4: bool = False,
) -> Dict[str, Any]:
    """Run G4 streaming latency + compaction SLA + incremental logit parity benchmark."""
    cfg_obj = getattr(model, "config", None)
    text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
    vsize = int(getattr(text_cfg, "vocab_size", model.get_input_embeddings().weight.shape[0]))
    pt = bind_protocol_tokens(tokenizer, model_vocab_size=vsize)
    h_m, w_m = grid_hw
    width, height = w_m * 32, h_m * 32

    cfg = RunnerConfig(
        grid_hw=grid_hw,
        compaction_config=CompactionConfig(context_window=context_window),
        is_qwen4=is_qwen4,
        max_uninterrupted_tokens=1,  # Measure 1-token micro-turn (<|wait|>/decision step) latency
    )
    runner = StatefulSessionRunner(
        model=model,
        tokenizer=tokenizer,
        protocol_tokens=pt,
        vit=vit,
        config=cfg,
    )

    # 1. Measure static-pair ViT latency if ViT is provided
    vit_latencies_ms: List[float] = []
    if vit is not None:
        sample_img = Image.fromarray(np.random.RandomState(0).randint(0, 256, (height, width, 3), dtype=np.uint8))
        # Warmup
        base_embeds = vit.encode_frame(sample_img, target_size=(width, height))
        for _ in range(10):
            _sync_cuda()
            t0 = time.perf_counter()
            base_embeds = vit.encode_frame(sample_img, target_size=(width, height))
            _sync_cuda()
            vit_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        d_llm = int(model.get_input_embeddings().weight.shape[1])
        base_embeds = torch.randn((h_m, w_m, d_llm), device=runner.device, dtype=runner.dtype)

    # 2. Full-forward vs incremental-decode logit parity check (full keyframe + heartbeat + sparse delta!)
    all_quads = full_grid_quad_coords(h_m, w_m)
    col3 = min(8, max(0, w_m - 4))
    t1 = build_visual_tick(0, 0.0, all_quads, tokenizer, pt, is_keyframe=True)
    t2 = build_wait_heartbeat_tick(0.5, tokenizer)
    t3 = build_visual_tick(t1.num_tokens + t2.num_tokens, 1.0, [(2, col3)], tokenizer, pt)
    parity = verify_incremental_logit_parity(
        model=model,
        chunk_token_ids=[t1.token_ids, t2.token_ids, t3.token_ids],
        chunk_visual_coords=[t1.visual_coords, None, t3.visual_coords],
        chunk_visual_embeds=[
            base_embeds.reshape(h_m * w_m, -1),
            None,
            base_embeds[2, col3 : col3 + 4],
        ],
        grid_hw=grid_hw,
        mrope_mode="full_canvas",
    )

    # 3. Streaming loop with deltas, heartbeats, and 16K synchronous compaction
    runner.start_session(
        initial_frame_embeds=base_embeds,
        timestamp_sec=0.0,
        user_goal="Monitor dashboard and notify on alerts.",
    )
    # Warmup 3 ticks
    for w_i in range(3):
        runner.ingest_wait_heartbeat(0.1 * (w_i + 1))
        runner.decode_micro_turn()

    micro_turn_ms: List[float] = []
    compaction_ms: List[float] = []
    rng = np.random.RandomState(123)

    for step_i in range(num_ticks):
        t_sec = 1.0 + step_i * 0.25
        _sync_cuda()
        t0 = time.perf_counter()

        compacted = False
        if step_i > 0 and step_i % 500 == 0:
            # Periodic >40% scene change keyframe
            kf = base_embeds * -1.0
            _, _, compacted = runner.ingest_frame_embeds(kf, timestamp_sec=t_sec, force_keyframe=True)
        elif step_i % 3 == 0:
            # Typical sparse delta: 4 quads (16 visual tokens)
            r = int(rng.randint(0, h_m))
            q_max = max(1, (w_m // 4) - 3)
            q0 = int(rng.randint(0, q_max))
            quads = [(r, 4 * (q0 + k)) for k in range(min(4, w_m // 4))]
            tick = build_visual_tick(runner.seq_len, t_sec, quads, tokenizer, pt)
            v_emb = torch.cat([base_embeds[rq, cq : cq + 4] for rq, cq in quads], dim=0)
            runner.ingest_tick(tick, visual_embeds=v_emb)
        else:
            runner.ingest_wait_heartbeat(t_sec)
            compacted = runner.last_ingest_compacted

        # Check safe-point synchronous compaction
        if not compacted:
            cp = runner.maybe_compact(base_embeds, timestamp_sec=t_sec, note_text="Monitored dashboard; no errors.")
            if cp is not None:
                compacted = True

        runner.decode_micro_turn()
        _sync_cuda()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if compacted:
            compaction_ms.append(dt_ms)
        micro_turn_ms.append(dt_ms)

    arr = np.array(micro_turn_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Measure multi-token decode speed (`ms/tok` across 16-tok clause and 28-tok atomic <|act|>)
    decode_ms_per_tok: Dict[str, float] = {}
    for label, n_gen in (("clause_16tok", 16), ("act_28tok", 28)):
        runner.config.max_uninterrupted_tokens = n_gen
        _sync_cuda()
        td0 = time.perf_counter()
        out_d = runner.decode_micro_turn()
        _sync_cuda()
        elapsed_ms = (time.perf_counter() - td0) * 1000.0
        n_actual = max(len(out_d.generated_ids), 1)
        decode_ms_per_tok[f"{label}_total_ms"] = elapsed_ms
        decode_ms_per_tok[f"{label}_ms_per_tok"] = elapsed_ms / float(n_actual)

    return {
        "gpu_name": gpu_name,
        "num_ticks": num_ticks,
        "context_window": context_window,
        "micro_turn_p50_ms": p50,
        "micro_turn_p95_ms": p95,
        "micro_turn_p99_ms": p99,
        "g4_p99_le_35ms": p99 <= 35.0,
        "vit_p50_ms": float(np.percentile(vit_latencies_ms, 50)) if vit_latencies_ms else None,
        "vit_p95_ms": float(np.percentile(vit_latencies_ms, 95)) if vit_latencies_ms else None,
        "decode_speed": decode_ms_per_tok,
        "compaction_count": runner.compactor.metrics.compaction_count,
        "compaction_mean_ms": float(np.mean(compaction_ms)) if compaction_ms else None,
        "zero_recompute_tick_ratio": runner.compactor.metrics.zero_recompute_tick_ratio,
        "prefix_kv_reuse_ratio": runner.compactor.metrics.prefix_kv_reuse_ratio,
        "incremental_logit_parity": parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Gate G4: Streaming Latency & Compaction Benchmark")
    parser.add_argument("--model", required=True, help="Local model path")
    parser.add_argument("--num-ticks", type=int, default=1200)
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--is-qwen4", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    except ImportError as exc:
        compat_dir = Path(args.model) / "tokenizer-compat"
        if "xgrammar" in str(exc) and compat_dir.is_dir():
            tokenizer = AutoTokenizer.from_pretrained(str(compat_dir))
        else:
            raise
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype="auto",
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    vit = FrozenStaticPairViT.from_pretrained_model(model, model_id=args.model)
    res = benchmark_g4_latency(
        model=model,
        tokenizer=tokenizer,
        vit=vit,
        num_ticks=args.num_ticks,
        context_window=args.context_window,
        is_qwen4=args.is_qwen4,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[G4] Wrote results to {args.output_json} "
        f"(p50={res['micro_turn_p50_ms']:.2f}ms, p99={res['micro_turn_p99_ms']:.2f}ms, "
        f"parity_max_diff={res['incremental_logit_parity']['max_abs_diff']:.5f})"
    )


if __name__ == "__main__":
    main()
