#!/usr/bin/env python3
"""Parity check: llama.cpp native backend (GGUF) vs the PyTorch ``StatefulSessionRunner`` (HF weights).

Each phase runs in its own process so the GGUF and the HF weights are never resident together::

    # 1. llama.cpp (Q8_0 GGUF + mmproj): scripted session, dumps stream / logits / mtmd features
    .venv/bin/python -I scripts/llamacpp_native_parity.py llama \\
        --gguf ~/models/skyduplex-qwen3.5-4b-gguf/SkyDuplex-Qwen3.5-4B-Q8_0.gguf \\
        --mmproj ~/models/skyduplex-qwen3.5-4b-gguf/mmproj-F16.gguf \\
        --metadata ~/models/SkyDuplex-Qwen3.5-4B/skyduplex_config.json --out /tmp/sdx-parity

    # 2. PyTorch (BF16 HF checkpoint): same session, fed the SAME mtmd features and forced onto the
    #    same sampled ids; also encodes the frames with the native frozen ViT
    .venv/bin/python -I scripts/llamacpp_native_parity.py native \\
        --model ~/models/SkyDuplex-Qwen3.5-4B --device mps --dtype bfloat16 --out /tmp/sdx-parity

    # 3. Report
    .venv/bin/python -I scripts/llamacpp_native_parity.py compare --out /tmp/sdx-parity

The scripted session: system prefix + goal + keyframe, a greedy micro-turn, a forced ``<|act|>``
click, its ``[ack #1: dispatched]`` tick, identical frames (heartbeats), a small UI change (sparse
delta quads), a user input, a wait heartbeat, a scene change (keyframe) and a compaction re-prefill
(``max_stale_keyframes=1``), with greedy micro-turns in between.

Protocol mismatches (token ids / M-RoPE positions differing) are reported separately from numeric
divergence of the logits given identical inputs (expected Q8_0 / backend noise), and from the
mtmd-vs-native ViT feature difference (measured on features only, plus the gate decisions they cause).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import skydive.runner.stateful_runner as sr  # noqa: E402
from skydive.model_loader import SkyDuplexMetadata  # noqa: E402
from skydive.perception.gate import DualKeyBeliefGate  # noqa: E402
from skydive.protocol.effort import build_streaming_system_prefix  # noqa: E402
from skydive.protocol.ir import ActionStep, ActionType  # noqa: E402
from skydive.protocol.ticks import format_ack_text, format_timestamp  # noqa: E402
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner  # noqa: E402

FRAME_W, FRAME_H = 1280, 704
GOAL = "Turn on Wi-Fi in the settings list."
USER_TEXT = "Also check that Bluetooth is off."
MAX_DECODE_TOKENS = 24


# ---------------------------------------------------------------------------
# Synthetic GUI frames (deterministic)
# ---------------------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


SETTINGS_ROWS = [
    "Auto-lock screen", "Show battery percentage", "Night Shift", "True Tone", "Wi-Fi", "Bluetooth",
    "AirDrop", "Focus status", "Show volume in menu bar", "Hot corners", "Natural scrolling",
    "Tap to click", "Dark mode", "Reduce motion", "Increase contrast", "Show scroll bars",
    "Automatic updates", "Location services", "Notifications preview", "Screen time",
    "Siri suggestions", "Spotlight indexing", "Time Machine backups", "FileVault", "Firewall",
]
TARGET_ROW = 4  # "Wi-Fi"
CHECK_X = 1140


def _check_box(row: int) -> Tuple[int, int, int, int]:
    y = 62 + 24 * row
    return (CHECK_X, y + 2, CHECK_X + 16, y + 18)


def make_frames() -> Dict[str, Image.Image]:
    """Text-dense settings list (F0), the same with one checkbox ticked (F1), a browser page (F2)."""

    def settings(checked: Sequence[int]) -> Image.Image:
        img = Image.new("RGB", (FRAME_W, FRAME_H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, FRAME_W, 26), fill=(232, 232, 232))
        d.text((12, 5), "Finder   File   Edit   View   Window   Help", fill=(20, 20, 20), font=_font(14))
        d.text((40, 34), "System Settings - General", fill=(20, 20, 20), font=_font(18))
        for i, label in enumerate(SETTINGS_ROWS):
            y = 62 + 24 * i
            d.text((60, y), f"{i + 1:02d}  {label}", fill=(30, 30, 30), font=_font(16))
            d.text((520, y), f"policy-{(i * 37) % 97:02d}  updated {(i * 7) % 28 + 1:02d} Dec", fill=(110, 110, 110), font=_font(14))
            box = _check_box(i)
            d.rectangle(box, outline=(90, 90, 90), width=1, fill=(255, 255, 255))
            if i in checked:  # 2 px tick mark: the smallest change that still stays under the gate's 48-quad cap
                d.line((box[0] + 3, box[1] + 8, box[0] + 7, box[3] - 3, box[2] - 3, box[1] + 3), fill=(20, 20, 20), width=2)
        return img

    def browser() -> Image.Image:
        img = Image.new("RGB", (FRAME_W, FRAME_H), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, FRAME_W, 80), fill=(222, 226, 232))
        d.rounded_rectangle((200, 30, 1080, 64), radius=16, fill=(255, 255, 255))
        d.text((220, 38), "https://example.com/news", fill=(60, 60, 60), font=_font(16))
        for i in range(12):
            d.text((120, 120 + 44 * i), f"Headline {i + 1}: markets, weather and sports roundup", fill=(30, 30, 30), font=_font(20))
        d.rectangle((900, 120, 1180, 400), fill=(200, 220, 255))
        return img

    return {"F0": settings(()), "F1": settings((TARGET_ROW,)), "F2": browser()}


# ---------------------------------------------------------------------------
# Shared scripted session
# ---------------------------------------------------------------------------


def runner_config(metadata: SkyDuplexMetadata) -> RunnerConfig:
    cfg = RunnerConfig.for_mode(
        "gui",
        model_family="qwen3_5",
        metadata=metadata.to_dict(),
        temperature=0.0,
        max_uninterrupted_tokens=MAX_DECODE_TOKENS,
    )
    # Compact on the 2nd keyframe at the next safe point (exercises clear + re-prefill).
    cfg.compaction_config = dataclasses.replace(cfg.compaction_config, max_stale_keyframes=1)
    return cfg


class Recorder:
    """Records every `_forward_chunk` call (label, ids, native positions, logits, timing)."""

    def __init__(self) -> None:
        self.label = "init"
        self.calls: List[Dict[str, Any]] = []

    def wrap(self, runner: StatefulSessionRunner) -> None:
        orig = runner._forward_chunk

        def _rec(token_ids, position_ids_4l, ple_input_ids, visual_embeds=None, reset_cache=False):
            t0 = time.perf_counter()
            out = orig(token_ids, position_ids_4l, ple_input_ids, visual_embeds=visual_embeds, reset_cache=reset_cache)
            if out.device.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
            self.calls.append(
                dict(
                    label=self.label,
                    reset=bool(reset_cache),
                    ids=[int(t) for t in token_ids],
                    pos=position_ids_4l.detach().cpu().numpy().astype(np.int64),
                    n_vis=0 if visual_embeds is None else int(visual_embeds.shape[0]),
                    logits=out[0].detach().float().cpu().numpy().copy(),
                    sec=dt,
                )
            )
            return out

        runner._forward_chunk = _rec  # type: ignore[method-assign]


class Sampler:
    """Patches `_sample_next_token`: forced ids first (llama phase), or replay (native phase)."""

    def __init__(self, replay: Optional[List[int]] = None) -> None:
        self.forced: List[int] = []
        self.replay = list(replay) if replay is not None else None
        self.sampled: List[int] = []
        self.greedy: List[int] = []

    def __call__(self, logits_1d: torch.Tensor, temperature: float = 0.0) -> int:
        g = int(torch.argmax(logits_1d).item())
        self.greedy.append(g)
        if self.replay is not None:
            if not self.replay:
                raise RuntimeError("native decode ran past the recorded llama.cpp sample stream")
            tid = int(self.replay.pop(0))
        elif self.forced:
            tid = int(self.forced.pop(0))
        else:
            tid = g
        self.sampled.append(tid)
        return tid


def drive_session(
    runner: StatefulSessionRunner,
    feats: Dict[str, torch.Tensor],
    rec: Recorder,
    sampler: Sampler,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []

    def decode(label: str) -> None:
        rec.label = f"decode:{label}"
        out = runner.decode_micro_turn()
        events.append(dict(event=f"decode:{label}", stop=out.stop_reason, text=out.generated_text, ids=out.generated_ids))

    def frame(name: str, ts: float, label: str) -> None:
        rec.label = label
        dec, tick, compacted = runner.ingest_frame_embeds(feats[name], timestamp_sec=ts)
        hb = False
        if not dec.has_visual_update and not compacted:
            rec.label = f"{label}:heartbeat"
            runner.ingest_wait_heartbeat(ts)
            hb = True
        events.append(
            dict(
                event=label, frame=name, ts=ts, keyframe=bool(dec.is_keyframe), quads=[list(q) for q in dec.quad_coords],
                compacted=bool(compacted), heartbeat=hb,
            )
        )

    rec.label = "start"
    runner.start_session(initial_frame_embeds=feats["F0"], timestamp_sec=0.0, user_goal=GOAL)
    events.append(dict(event="start", seq_len=runner.seq_len))
    decode("after_keyframe")

    box = _check_box(TARGET_ROW)
    cx = (box[0] + box[2]) / 2 / FRAME_W
    cy = (box[1] + box[3]) / 2 / FRAME_H
    act = ActionStep(action_type=ActionType.CLICK, width=FRAME_W, height=FRAME_H, x=round(cx, 3), y=round(cy, 3))
    sampler.forced = [int(t) for t in runner.tokenizer.encode(act.render_action_text(), add_special_tokens=False)]
    rec.label = "decode:forced_act"
    out = runner.decode_micro_turn()
    events.append(dict(event="decode:forced_act", stop=out.stop_reason, text=out.generated_text, ids=out.generated_ids))
    step = out.parsed_action if out.parsed_action is not None else act
    rec.label = "ack"
    gdec, _ = runner.verify_and_ack(step, timestamp_sec=0.6, fresh_embeds=feats["F0"])
    events.append(dict(event="ack", status=gdec.status, ack_id=gdec.ack_id))
    decode("after_ack")

    ts = 0.6
    for i in range(6):
        ts = round(ts + 0.1, 3)
        frame("F0", ts, f"same_frame_{i}")
    decode("after_heartbeats")

    frame("F1", 1.4, "small_change")
    decode("after_delta")

    rec.label = "user"
    runner.ingest_user_input(1.6, USER_TEXT)
    events.append(dict(event="user", ts=1.6))
    decode("after_user")

    rec.label = "wait_heartbeat"
    runner.ingest_wait_heartbeat(2.0)
    events.append(dict(event="wait_heartbeat", ts=2.0))
    decode("after_wait")

    frame("F2", 2.5, "scene_change")
    decode("after_scene_change")

    rec.label = "compaction_heartbeat"
    seq_before = runner.seq_len
    runner.ingest_wait_heartbeat(2.8)
    events.append(dict(event="compaction_heartbeat", ts=2.8, seq_before=seq_before, seq_after=runner.seq_len))
    decode("after_compaction")
    return events


def _save_calls(out: Path, prefix: str, rec: Recorder, sampler: Sampler, events: List[Dict[str, Any]], extra: Dict[str, Any]) -> None:
    meta = [
        dict(label=c["label"], reset=c["reset"], ids=c["ids"], pos=c["pos"].tolist(), n_vis=c["n_vis"], sec=c["sec"])
        for c in rec.calls
    ]
    with open(out / f"{prefix}_trace.json", "w", encoding="utf-8") as f:
        json.dump(dict(calls=meta, sampled=sampler.sampled, greedy=sampler.greedy, events=events, **extra), f, ensure_ascii=False)
    np.save(out / f"{prefix}_logits.npy", np.stack([c["logits"] for c in rec.calls]).astype(np.float32))


TOKENIZER_PROBES: List[str] = [
    "\n",
    "<0.0 seconds>",
    "<12.3 seconds>",
    "<1234.5 seconds>",
    "<0.5 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>",
    "[ack #1: dispatched]",
    "[ack #12: rejected_stale]",
    GOAL,
    USER_TEXT,
    "打开设置并开启无线网络，然后告诉我结果。",
    "<|act|>click(x=0.795, y=0.284)<|/act|>",
    "<|say|>Done, Wi-Fi is on.<|/say|>",
    "<note>Wi-Fi toggled on; next check Bluetooth.</note>",
    "<think>\nThe toggle is off.\n</think>\n",
    "<|wait|><|sleep|>",
    "  leading spaces and\ttabs\r\nCRLF",
    "emoji 🙂 and accents café",
]


def tokenizer_probes(runner: StatefulSessionRunner) -> Dict[str, List[int]]:
    probes = list(TOKENIZER_PROBES)
    probes.append(build_streaming_system_prefix(runner.config.system_prompt, reasoning_effort=runner.config.reasoning_effort, model_family="qwen3_5"))
    probes.append(format_timestamp(2.8) + format_ack_text(3, "dispatched"))
    return {p: [int(t) for t in runner.tokenizer.encode(p, add_special_tokens=False)] for p in probes}


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def phase_llama(args: argparse.Namespace) -> None:
    from skydive.mac.llamacpp_native import LlamaCppSessionRunner, LlamaCppSkyDuplex

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    frames = make_frames()
    for k, im in frames.items():
        im.save(out / f"{k}.png")

    t0 = time.perf_counter()
    sdx = LlamaCppSkyDuplex.from_gguf(args.gguf, args.mmproj, metadata_path=args.metadata, n_ctx=args.n_ctx)
    load_s = time.perf_counter() - t0
    try:
        enc_s: Dict[str, float] = {}
        feats: Dict[str, torch.Tensor] = {}
        for k, im in frames.items():
            t1 = time.perf_counter()
            feats[k] = sdx.vit.encode_frame(im, preset="default")
            enc_s[k] = time.perf_counter() - t1
        again = sdx.vit.encode_frame(frames["F0"], preset="default")
        deterministic = bool(torch.equal(again, feats["F0"]))
        np.savez(out / "mtmd_features.npz", **{k: v.numpy() for k, v in feats.items()})

        cfg = runner_config(sdx.metadata)
        runner = LlamaCppSessionRunner(sdx.engine, sdx.tokenizer, sdx.protocol_tokens, vit=sdx.vit, config=cfg)
        sdx.engine.trace = []
        rec, sampler = Recorder(), Sampler()
        rec.wrap(runner)
        orig = sr._sample_next_token
        sr._sample_next_token = sampler
        try:
            events = drive_session(runner, feats, rec, sampler)
        finally:
            sr._sample_next_token = orig
        # Reset markers are separate records; keep the submissions, one per _forward_chunk call.
        entries = [
            dict(kinds=np.asarray(r.kinds).tolist(), pos=np.asarray(r.pos).tolist(), ids=np.asarray(r.token_ids).tolist())
            for r in sdx.engine.trace
            if not (r.reset and len(r.token_ids) == 0)
        ]
        n_reset_markers = sum(1 for r in sdx.engine.trace if r.reset and len(r.token_ids) == 0)
        extra = dict(
            backend=sdx.engine.describe(),
            load_sec=load_s,
            encode_sec=enc_s,
            mtmd_deterministic=deterministic,
            raster_order=bool(getattr(sdx.engine, "last_image_raster_order", False)),
            llama_entries=entries,
            llama_reset_markers=n_reset_markers,
            tokenizer=tokenizer_probes(runner),
            config=dict(system_prompt=cfg.system_prompt, grid_hw=list(cfg.grid_hw), mrope_mode=cfg.mrope_mode),
        )
        _save_calls(out, "llama", rec, sampler, events, extra)
        print(f"[llama] {len(rec.calls)} forward calls, {sum(len(c['ids']) for c in rec.calls)} tokens; saved to {out}")
        for e in events:
            print("  ", {k: v for k, v in e.items() if k not in ("ids", "quads")}, f"quads={len(e.get('quads', []))}" if "quads" in e else "")
    finally:
        sdx.close()


def phase_native(args: argparse.Namespace) -> None:
    from skydive.session import SkyDuplex

    out = Path(args.out).expanduser()
    with open(out / "llama_trace.json", "r", encoding="utf-8") as f:
        llama = json.load(f)
    npz = np.load(out / "mtmd_features.npz")
    frames = {k: Image.open(out / f"{k}.png").convert("RGB") for k in ("F0", "F1", "F2")}

    t0 = time.perf_counter()
    sdx = SkyDuplex.from_pretrained(args.model, device=args.device, dtype=args.dtype, local_files_only=True)
    load_s = time.perf_counter() - t0
    try:
        native_feats = {k: sdx.vit.encode_frame(im, preset="default").detach().float().cpu() for k, im in frames.items()}
        np.savez(out / "native_vit_features.npz", **{k: v.numpy() for k, v in native_feats.items()})

        feats = {k: torch.from_numpy(npz[k]) for k in ("F0", "F1", "F2")}
        cfg = runner_config(sdx.metadata)
        runner = StatefulSessionRunner(sdx.model, sdx.tokenizer, sdx.protocol_tokens, vit=sdx.vit, config=cfg)
        rec, sampler = Recorder(), Sampler(replay=llama["sampled"])
        rec.wrap(runner)
        orig = sr._sample_next_token
        sr._sample_next_token = sampler
        try:
            with torch.inference_mode():
                events = drive_session(runner, feats, rec, sampler)
        finally:
            sr._sample_next_token = orig
        extra = dict(
            backend=dict(device=str(runner.device), dtype=str(runner.dtype), model=str(args.model)),
            load_sec=load_s,
            tokenizer=tokenizer_probes(runner),
        )
        _save_calls(out, "native", rec, sampler, events, extra)
        print(f"[native] {len(rec.calls)} forward calls; saved to {out}")
    finally:
        del sdx
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64) - x.max()
    p = np.exp(z)
    return p / p.sum()


def _gate_decisions(cfg: RunnerConfig, feats: Dict[str, torch.Tensor]) -> List[Tuple[bool, List[Tuple[int, int]]]]:
    gate = DualKeyBeliefGate(cfg.gate_config)
    seq = [("F0", 0.0, True)] + [("F0", round(0.6 + 0.1 * (i + 1), 3), False) for i in range(6)] + [("F1", 1.4, False), ("F2", 2.5, False)]
    out = []
    for name, ts, force in seq:
        d = gate.step(frame_embeds=feats[name], timestamp_sec=ts, force_keyframe=force)
        out.append((bool(d.is_keyframe), [tuple(int(v) for v in q) for q in d.quad_coords]))
    return out


def phase_compare(args: argparse.Namespace) -> None:
    out = Path(args.out).expanduser()
    with open(out / "llama_trace.json", "r", encoding="utf-8") as f:
        L = json.load(f)
    with open(out / "native_trace.json", "r", encoding="utf-8") as f:
        N = json.load(f)
    lg_l = np.load(out / "llama_logits.npy")
    lg_n = np.load(out / "native_logits.npy")
    report: Dict[str, Any] = {}

    # 1. Protocol: token ids and positions, call by call.
    nc = min(len(L["calls"]), len(N["calls"]))
    id_mm = [i for i in range(nc) if L["calls"][i]["ids"] != N["calls"][i]["ids"]]
    pos_mm = [i for i in range(nc) if L["calls"][i]["pos"] != N["calls"][i]["pos"]]
    lab_mm = [i for i in range(nc) if L["calls"][i]["label"] != N["calls"][i]["label"] or L["calls"][i]["reset"] != N["calls"][i]["reset"]]
    n_tok = sum(len(c["ids"]) for c in L["calls"])
    # llama.cpp entries vs native rows (t,y,x,z) = (row1,row2,row3,0); text single pos == row1.
    ent_mm = 0 if len(L["llama_entries"]) == len(L["calls"]) else -1
    for c, e in zip(L["calls"], L["llama_entries"]):
        p = np.asarray(c["pos"])
        ep = np.asarray(e["pos"])
        if not (np.array_equal(ep[:, :3], p[1:].T) and not ep[:, 3].any() and e["ids"] == c["ids"]):
            ent_mm += 1
    report["protocol"] = dict(
        calls_llama=len(L["calls"]), calls_native=len(N["calls"]), tokens=n_tok,
        id_mismatch_calls=id_mm, pos_mismatch_calls=pos_mm, label_or_reset_mismatch_calls=lab_mm,
        llama_entry_vs_native_row_mismatch_calls=ent_mm,
        llama_reset_markers=L.get("llama_reset_markers"),
        resets=[i for i, c in enumerate(L["calls"]) if c["reset"]],
        n_vis_tokens=sum(c["n_vis"] for c in L["calls"]),
    )
    tok_mm = {k: dict(llama=v, hf=N["tokenizer"].get(k)) for k, v in L["tokenizer"].items() if N["tokenizer"].get(k) != v}
    report["tokenizer_probe_mismatches"] = tok_mm
    report["tokenizer_probes"] = len(L["tokenizer"])

    # 2. Logits given identical inputs.
    rows = []
    for i in range(nc):
        a, b = lg_l[i], lg_n[i]
        pa, pb = _softmax(a), _softmax(b)
        top5a, top5b = set(np.argsort(-a)[:5].tolist()), set(np.argsort(-b)[:5].tolist())
        top10a, top10b = np.argsort(-a)[:10], np.argsort(-b)[:10]
        rows.append(
            dict(
                i=i, label=L["calls"][i]["label"], L=len(L["calls"][i]["ids"]),
                top1_llama=int(np.argmax(a)), top1_native=int(np.argmax(b)),
                top1_eq=bool(np.argmax(a) == np.argmax(b)), top5_overlap=len(top5a & top5b),
                max_abs=float(np.max(np.abs(a - b))),
                max_abs_top10=float(np.max(np.abs(a[np.union1d(top10a, top10b)] - b[np.union1d(top10a, top10b)]))),
                kl_native_llama=float(np.sum(pb * (np.log(pb + 1e-30) - np.log(pa + 1e-30)))),
                p_native_of_llama_top1=float(pb[int(np.argmax(a))]),
                p_llama_top1=float(pa.max()), p_native_top1=float(pb.max()),
            )
        )
    report["logits_rows"] = rows

    def summ(sel: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sel:
            return {}
        return dict(
            n=len(sel), top1_agree=float(np.mean([r["top1_eq"] for r in sel])),
            top5_overlap_mean=float(np.mean([r["top5_overlap"] for r in sel])),
            kl_mean=float(np.mean([r["kl_native_llama"] for r in sel])),
            kl_max=float(np.max([r["kl_native_llama"] for r in sel])),
            max_abs_top10_median=float(np.median([r["max_abs_top10"] for r in sel])),
            max_abs_top10_max=float(np.max([r["max_abs_top10"] for r in sel])),
        )

    report["logits_summary"] = dict(
        all=summ(rows),
        prefill_chunks=summ([r for r in rows if not r["label"].startswith("decode")]),
        decode_steps=summ([r for r in rows if r["label"].startswith("decode")]),
    )
    # Greedy agreement on the forced (llama-sampled) stream.
    g_l, g_n = L["greedy"], N["greedy"]
    report["greedy_agreement"] = dict(n=min(len(g_l), len(g_n)), agree=int(sum(int(x == y) for x, y in zip(g_l, g_n))))

    # 3. ViT features: mtmd vs native frozen ViT, plus the gate decisions each produces.
    mt = np.load(out / "mtmd_features.npz")
    nv = np.load(out / "native_vit_features.npz")
    vit: Dict[str, Any] = {}
    for k in ("F0", "F1", "F2"):
        a, b = mt[k].reshape(-1, mt[k].shape[-1]).astype(np.float64), nv[k].reshape(-1, nv[k].shape[-1]).astype(np.float64)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        vit[k] = dict(
            shape=list(mt[k].shape), cos_mean=float(cos.mean()), cos_min=float(cos.min()), cos_p01=float(np.quantile(cos, 0.01)),
            rel_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            norm_ratio_mean=float((np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).mean()),
        )
    # Does each feature set agree on the frame-to-frame cosine distance the gate consumes?
    for k1, k2 in (("F0", "F1"), ("F0", "F2")):
        def dist(f: Any) -> np.ndarray:
            x, y = f[k1].reshape(-1, f[k1].shape[-1]).astype(np.float64), f[k2].reshape(-1, f[k2].shape[-1]).astype(np.float64)
            return 1 - (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
        dm, dn = dist(mt), dist(nv)
        vit[f"dist_{k1}_{k2}"] = dict(
            mtmd_cells_over_floor=int((dm > 0.0274).sum()), native_cells_over_floor=int((dn > 0.0274).sum()),
            both_over_floor=int(((dm > 0.0274) & (dn > 0.0274)).sum()),
            pearson=float(np.corrcoef(dm, dn)[0, 1]),
        )
    meta = SkyDuplexMetadata()
    meta_path = Path(args.metadata).expanduser() if args.metadata else None
    if meta_path is not None and meta_path.is_file():
        meta = SkyDuplexMetadata.from_dict(json.loads(meta_path.read_text()))
    cfg = runner_config(meta)
    gm = _gate_decisions(cfg, {k: torch.from_numpy(mt[k]) for k in ("F0", "F1", "F2")})
    gn = _gate_decisions(cfg, {k: torch.from_numpy(nv[k]) for k in ("F0", "F1", "F2")})
    vit["gate"] = [
        dict(step=i, keyframe=(a[0], b[0]), n_quads=(len(a[1]), len(b[1])), same_quads=a[1] == b[1],
             mtmd_quads=a[1][:16] if not a[0] else "keyframe", native_quads=b[1][:16] if not b[0] else "keyframe")
        for i, (a, b) in enumerate(zip(gm, gn))
    ]
    report["vit"] = vit

    # 4. Speed (llama.cpp phase).
    pre = [c for c in L["calls"] if not c["label"].startswith("decode")]
    dec = [c for c in L["calls"] if c["label"].startswith("decode")]
    nat_dec = [c for c in N["calls"] if c["label"].startswith("decode")]
    report["speed"] = dict(
        llama_load_sec=L.get("load_sec"), llama_encode_sec=L.get("encode_sec"), native_load_sec=N.get("load_sec"),
        llama_prefill=[(c["label"], len(c["ids"]), round(c["sec"], 4)) for c in pre],
        llama_decode_ms_median=float(np.median([c["sec"] for c in dec]) * 1000) if dec else None,
        native_decode_ms_median=float(np.median([c["sec"] for c in nat_dec]) * 1000) if nat_dec else None,
        native_prefill=[(c["label"], len(c["ids"]), round(c["sec"], 3)) for c in N["calls"] if not c["label"].startswith("decode")],
    )
    report["backends"] = dict(llama=L.get("backend"), native=N.get("backend"))
    report["llama_events"] = [{k: v for k, v in e.items() if k != "ids"} for e in L["events"]]
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)

    p = report["protocol"]
    print("== protocol ==")
    print(f"calls llama/native: {p['calls_llama']}/{p['calls_native']}  tokens: {p['tokens']}  visual tokens: {p['n_vis_tokens']}  resets at: {p['resets']}")
    print(f"token-id mismatched calls: {p['id_mismatch_calls']}  position mismatched calls: {p['pos_mismatch_calls']}  label/reset mismatches: {p['label_or_reset_mismatch_calls']}")
    print(f"llama entries vs native rows mismatches: {p['llama_entry_vs_native_row_mismatch_calls']}")
    print(f"tokenizer probes: {report['tokenizer_probes']}  mismatches: {len(tok_mm)}")
    for k, v in tok_mm.items():
        print(f"   {k!r}: llama={v['llama']} hf={v['hf']}")
    print("== logits (same inputs; llama Q8 vs native) ==")
    for k, v in report["logits_summary"].items():
        print(f"{k:15s} {v}")
    print(f"greedy agreement along the forced stream: {report['greedy_agreement']}")
    for r in rows:
        if not r["label"].startswith("decode") or not r["top1_eq"]:
            print(f"  #{r['i']:3d} {r['label']:28s} L={r['L']:4d} top1 {r['top1_llama']}/{r['top1_native']} top5∩={r['top5_overlap']} KL={r['kl_native_llama']:.4f} max|Δ|top10={r['max_abs_top10']:.3f} p_llama={r['p_llama_top1']:.3f} p_native={r['p_native_top1']:.3f}")
    print("== ViT (mtmd vs native frozen ViT) ==")
    for k, v in vit.items():
        if k != "gate":
            print(f"{k}: {v}")
    for g in vit["gate"]:
        print("  gate", g)
    print("== speed ==")
    print(json.dumps(report["speed"], default=str)[:2000])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    a = sub.add_parser("llama")
    a.add_argument("--gguf", required=True)
    a.add_argument("--mmproj", required=True)
    a.add_argument("--metadata", default=None)
    a.add_argument("--n-ctx", type=int, default=8192)
    a.add_argument("--out", default="/tmp/sdx-parity")
    b = sub.add_parser("native")
    b.add_argument("--model", required=True)
    b.add_argument("--device", default="mps")
    b.add_argument("--dtype", default="bfloat16")
    b.add_argument("--out", default="/tmp/sdx-parity")
    c = sub.add_parser("compare")
    c.add_argument("--out", default="/tmp/sdx-parity")
    c.add_argument("--metadata", default=str(Path("~/models/SkyDuplex-Qwen3.5-4B/skyduplex_config.json")))
    args = ap.parse_args(argv)
    {"llama": phase_llama, "native": phase_native, "compare": phase_compare}[args.phase](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
