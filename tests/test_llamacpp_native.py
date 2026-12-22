"""Weight-free tests for the llama.cpp native backend (`skydive.mac.llamacpp_native`).

Covers the token-stream / position mapping only: the same `StatefulSessionRunner` drives a fake
llama.cpp engine, and every chunk must reach llama.cpp with identical token ids and positions
expressed as llama.cpp ``[t, y, x, z]`` entries. Native libraries / GGUF files are optional.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from skydive.mac import llamacpp_native as ln  # noqa: E402
from skydive.protocol.ir import ActionStep, ActionType  # noqa: E402
from skydive.protocol.mrope import MRoPECursor  # noqa: E402
from skydive.protocol.tokens import (  # noqa: E402
    IMAGE_TOKEN_ID,
    PROTOCOL_TOKENS,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)
from skydive.runner.compaction import CompactionConfig  # noqa: E402
from skydive.runner.stateful_runner import RunnerConfig, StatefulSessionRunner  # noqa: E402

GRID_HW = (4, 8)
EMBED_DIM = 8
VOCAB = 248320


class _Tok:
    """Deterministic per-character tokenizer with Qwen3.5 special ids (protocol tokens pre-bound)."""

    def __init__(self) -> None:
        self._tok2id: Dict[str, int] = {
            "\n": 198,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<think>": 248068,
            "</think>": 248069,
            "<|im_end|>": 248046,
        }
        for i, tok in enumerate(PROTOCOL_TOKENS):
            self._tok2id[tok] = 248077 + i
        self._specials = sorted((k for k in self._tok2id if len(k) > 1), key=len, reverse=True)
        self._id2tok = {v: k for k, v in self._tok2id.items()}
        self.additional_special_tokens: List[str] = []
        self.unk_token_id = None
        self.eos_token_id = 248046

    def __len__(self) -> int:
        return VOCAB

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> Optional[int]:
        return self._tok2id.get(tok)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(int(tid), "")

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out: List[int] = []
        i = 0
        while i < len(text):
            for sp in self._specials:
                if text.startswith(sp, i):
                    out.append(self._tok2id[sp])
                    i += len(sp)
                    break
            else:
                ch = text[i]
                if ch not in self._tok2id:
                    tid = 1000 + (ord(ch) % 200000)
                    self._tok2id[ch] = tid
                    self._id2tok[tid] = ch
                out.append(self._tok2id[ch])
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id2tok.get(int(t), "") for t in ids)


class _Script:
    """Shared logits script: forward call ``k`` returns logits whose argmax is the scripted id."""

    def __init__(self, default_id: int) -> None:
        self.queue: List[int] = []
        self.default_id = default_id

    def next_logits(self) -> np.ndarray:
        tid = self.queue.pop(0) if self.queue else self.default_id
        logits = np.zeros((VOCAB,), dtype=np.float32)
        logits[tid] = 10.0
        return logits


class _RecordingRunner(StatefulSessionRunner):
    """Reference native runner: records every `_forward_chunk` call instead of running a model."""

    def __init__(self, *args: Any, script: _Script, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: List[Dict[str, Any]] = []
        self.script = script

    def _forward_chunk(self, token_ids, position_ids_4l, ple_input_ids, visual_embeds=None, reset_cache=False):  # type: ignore[override]
        if reset_cache:
            self.past_key_values = None
            self.seq_len = 0
        self.calls.append(
            dict(
                reset=bool(reset_cache),
                ids=[int(t) for t in token_ids],
                pos=position_ids_4l.detach().cpu().numpy().astype(np.int64).copy(),
                vis=None if visual_embeds is None else visual_embeds.detach().cpu().float().numpy().copy(),
            )
        )
        self.seq_len += len(token_ids)
        self.past_key_values = object()
        self.last_logits = torch.from_numpy(self.script.next_logits()).unsqueeze(0)
        return self.last_logits


class _FakeEngine:
    """Stand-in for `LlamaCppEngine`: real `LlamaPositionTracker`, recorded llama.cpp entries."""

    def __init__(self, script: _Script) -> None:
        self.tracker = ln.LlamaPositionTracker()
        self.script = script
        self.calls: List[Dict[str, Any]] = []
        self._pending_reset = False

    def reset(self) -> None:
        self.tracker.reset()
        self._pending_reset = True

    def forward(self, token_ids, position_ids_4l, visual_embeds=None, *, video_token_id=VIDEO_TOKEN_ID, image_token_id=IMAGE_TOKEN_ID):
        plan = self.tracker.plan(
            token_ids, position_ids_4l, video_token_id=video_token_id, image_token_id=image_token_id
        )
        n_vis = plan.num_embd
        if n_vis:
            assert visual_embeds is not None and visual_embeds.shape[0] == n_vis
        else:
            assert visual_embeds is None or visual_embeds.shape[0] == 0
        self.calls.append(
            dict(
                reset=self._pending_reset,
                ids=[int(t) for t in token_ids],
                native_pos=np.asarray(position_ids_4l.detach().cpu().numpy(), dtype=np.int64).copy(),
                plan=plan,
                vis=None if visual_embeds is None else np.asarray(visual_embeds).copy(),
            )
        )
        self._pending_reset = False
        return self.script.next_logits()


def _frame(seed: int, changed_cells: Sequence[Tuple[int, int]] = (), base: Optional[torch.Tensor] = None) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if base is None:
        base = torch.randn(GRID_HW[0], GRID_HW[1], EMBED_DIM, generator=g)
    out = base.clone()
    for (h, w) in changed_cells:
        out[h, w] = -out[h, w] + 0.5 * torch.randn(EMBED_DIM, generator=g)
    return out


def _prime(runner: StatefulSessionRunner, script: _Script, ids: Sequence[int]) -> None:
    """Force the next decoded ids: the first comes from the current logits, the rest from later forwards."""
    logits = np.zeros((VOCAB,), dtype=np.float32)
    logits[int(ids[0])] = 10.0
    runner.last_logits = torch.from_numpy(logits).unsqueeze(0)
    script.queue = list(ids[1:])


def _act_ids(tok: _Tok) -> List[int]:
    step = ActionStep(action_type=ActionType.CLICK, width=256, height=128, x=0.25, y=0.5)
    return tok.encode(step.render_action_text(), add_special_tokens=False)


def _drive(runner: StatefulSessionRunner, script: _Script, tok: _Tok) -> Dict[str, Any]:
    """Scripted session: keyframe, act + ack, quiet frames, small delta, user input, wait, compaction."""
    events: Dict[str, Any] = {}
    f0 = _frame(0)
    runner.start_session(initial_frame_embeds=f0, timestamp_sec=0.0, user_goal="Open settings")
    _prime(runner, script, _act_ids(tok))
    out_act = runner.decode_micro_turn()
    events["act_stop"] = out_act.stop_reason
    assert out_act.parsed_action is not None
    gdec, _ = runner.verify_and_ack(out_act.parsed_action, timestamp_sec=0.5, fresh_frame_embeds=f0)
    events["ack_status"] = gdec.status
    ts = 0.5
    for _ in range(6):  # noise history for the k*sigma key -> clean frames become heartbeats
        ts += 0.1
        dec, tick, _ = runner.ingest_frame_embeds(f0, timestamp_sec=ts)
        if tick is None:
            runner.ingest_wait_heartbeat(ts)
    ts += 0.1
    dec, tick, compacted = runner.ingest_frame_embeds(_frame(0, [(1, 2), (1, 3), (2, 6)], base=f0), timestamp_sec=ts)
    events["delta_quads"] = list(dec.quad_coords)
    events["delta_keyframe"] = bool(dec.is_keyframe)
    runner.ingest_user_input(ts + 0.1, "also check wifi")
    _prime(runner, script, [runner.pt.wait_id])
    events["wait_stop"] = runner.decode_micro_turn().stop_reason
    runner.ingest_wait_heartbeat(ts + 0.3)
    # Scene change -> keyframe; small context window forces soft-watermark compaction (re-prefill).
    dec2, tick2, compacted2 = runner.ingest_frame_embeds(_frame(7), timestamp_sec=ts + 0.4)
    events["scene_keyframe"] = bool(dec2.is_keyframe)
    events["compacted"] = bool(compacted2)
    _prime(runner, script, [runner.pt.wait_id])
    runner.decode_micro_turn()
    return events


def _make_pair(mrope_mode: str = "full_canvas", context_window: int = 260):
    tok = _Tok()
    pt = bind_protocol_tokens(tok)
    cfg_kwargs = dict(
        grid_hw=GRID_HW,
        mrope_mode=mrope_mode,
        compaction_config=CompactionConfig(context_window=context_window),
    )
    s_ref, s_llama = _Script(pt.wait_id), _Script(pt.wait_id)
    ref = _RecordingRunner(torch.nn.Linear(1, 1), tok, pt, config=RunnerConfig(**cfg_kwargs), script=s_ref)
    engine = _FakeEngine(s_llama)
    llama = ln.LlamaCppSessionRunner(engine, tok, pt, config=RunnerConfig(**cfg_kwargs))
    return tok, pt, ref, s_ref, llama, s_llama, engine


def test_session_token_stream_and_positions_match_native_runner():
    tok, pt, ref, s_ref, llama, s_llama, engine = _make_pair()
    ev_ref = _drive(ref, s_ref, tok)
    ev_llama = _drive(llama, s_llama, tok)
    assert ev_ref == ev_llama

    # The scripted session really exercised every tick type.
    assert ev_ref["act_stop"] == "act_closed" and ev_ref["ack_status"] == "dispatched"
    assert ev_ref["delta_quads"] and not ev_ref["delta_keyframe"]
    assert ev_ref["scene_keyframe"] and ev_ref["compacted"]
    assert sum(c["reset"] for c in ref.calls) >= 2  # start_session + compaction re-prefill

    assert len(ref.calls) == len(engine.calls)
    n_vis_chunks = 0
    for k, (a, b) in enumerate(zip(ref.calls, engine.calls)):
        assert a["reset"] == b["reset"], k
        assert a["ids"] == b["ids"], k
        np.testing.assert_array_equal(a["pos"], b["native_pos"])
        plan: ln.LlamaEntryPlan = b["plan"]
        ids = np.asarray(a["ids"])
        is_vis = (ids == VIDEO_TOKEN_ID) | (ids == IMAGE_TOKEN_ID)
        np.testing.assert_array_equal(plan.kinds == ln.ENTRY_EMBD, is_vis)
        # llama.cpp [t, y, x, z] == native rows [1, 2, 3] with z = 0 for every entry.
        np.testing.assert_array_equal(plan.pos[:, :3], a["pos"][1:].T)
        assert not plan.pos[:, 3].any()
        # Text entries carry a single position that llama.cpp expands to [p, p, p, 0].
        txt = ~is_vis
        np.testing.assert_array_equal(plan.pos[txt, 1], plan.pos[txt, 0])
        np.testing.assert_array_equal(plan.pos[txt, 2], plan.pos[txt, 0])
        if is_vis.any():
            n_vis_chunks += 1
            np.testing.assert_array_equal(plan.embd_rows[is_vis], np.arange(int(is_vis.sum())))
            np.testing.assert_allclose(b["vis"], a["vis"], rtol=0, atol=0)
            # Native visual rows are (s, s + h, s + w): same t inside one quad/frame.
            assert (plan.pos[is_vis, 1] >= plan.pos[is_vis, 0]).all()
    assert n_vis_chunks >= 4  # keyframe, delta, compaction prefix, ... all reached llama.cpp as embeddings


def test_llama_mask_equals_native_causal_mask_on_real_stream():
    tok, pt, ref, s_ref, *_ = _make_pair()
    _drive(ref, s_ref, tok)
    # Concatenate each KV segment (between resets) and compare masks over the whole sequence.
    segments: List[List[np.ndarray]] = []
    for c in ref.calls:
        if c["reset"]:
            segments.append([])
        segments[-1].append(c["pos"])
    assert len(segments) >= 2
    for seg in segments:
        pos = np.concatenate(seg, axis=1)
        keys = pos[1:].T
        mask = ln.llama_causal_mask_from_keys(keys)
        np.testing.assert_array_equal(mask, np.tril(np.ones_like(mask, dtype=bool)))


@pytest.mark.parametrize("mode", ["full_canvas", "max_emitted"])
def test_tracker_accepts_supported_modes(mode):
    tok, pt, ref, s_ref, *_ = _make_pair(mrope_mode=mode)
    _drive(ref, s_ref, tok)
    tracker = ln.LlamaPositionTracker()
    for c in ref.calls:
        if c["reset"]:
            tracker.reset()
        plan = tracker.plan(c["ids"], c["pos"])
        assert plan.num_tokens == len(c["ids"])


def test_decoupled_mode_is_rejected():
    tok = _Tok()
    pt = bind_protocol_tokens(tok)
    with pytest.raises(NotImplementedError):
        ln.LlamaCppSessionRunner(_FakeEngine(_Script(pt.wait_id)), tok, pt, config=RunnerConfig(grid_hw=GRID_HW, mrope_mode="decoupled_40_40"))

    cursor = MRoPECursor(grid_hw=GRID_HW, mode="decoupled_40_40")
    sys_ids = tok.encode("sys\n<0.0 seconds>goal")
    res = cursor.step(sys_ids)
    tracker = ln.LlamaPositionTracker()
    pos = res.position_ids.detach().cpu().numpy()
    if np.array_equal(pos[1], pos[2]) and np.array_equal(pos[1], pos[3]):
        pytest.skip("decoupled mode produced 1-D text positions for this prefix")
    with pytest.raises(ValueError, match="decoupled_40_40"):
        tracker.plan(sys_ids, pos)
    # The mask would still be causal; what llama.cpp cannot express is text (T, H, W) = (s, 40, 40).
    keys = pos[1:].T
    mask = ln.llama_causal_mask_from_keys(keys)
    assert np.array_equal(mask, np.tril(np.ones_like(mask, dtype=bool)))


def test_tracker_rejects_non_consecutive_kv_index_and_non_increasing_keys():
    tracker = ln.LlamaPositionTracker()
    ids = [10, 11, 12]
    good = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    tracker.plan(ids, good)
    gap = np.array([[4, 5, 6], [3, 4, 5], [3, 4, 5], [3, 4, 5]])
    with pytest.raises(ValueError, match="row 0"):
        tracker.plan(ids, gap)
    # A dry-run plan does not commit state.
    nxt = np.array([[3, 4, 5], [3, 4, 5], [3, 4, 5], [3, 4, 5]])
    tracker.plan(ids, nxt, commit=False)
    assert tracker.next_seq_pos == 3
    back = np.array([[3, 4, 5], [2, 4, 5], [2, 4, 5], [2, 4, 5]])
    with pytest.raises(ValueError, match="strictly increase"):
        tracker.plan(ids, back)
    tracker.plan(ids, nxt)
    assert tracker.next_seq_pos == 6 and tracker.last_key == (5, 5, 5)
    tracker.reset()
    tracker.plan(ids, good)


def test_llama_mask_rule_same_t_uses_2d_order():
    # Two visual tokens sharing t: llama.cpp hides (y, x) greater than the query's (y, x).
    keys = np.array([[5, 5, 6], [5, 6, 5]])
    mask = ln.llama_causal_mask_from_keys(keys)
    assert mask.tolist() == [[True, False], [True, True]]
    swapped = ln.llama_causal_mask_from_keys(keys[::-1].copy())
    assert swapped.tolist() == [[True, True], [False, True]]


def test_ctypes_abi_table_is_self_consistent():
    assert ln.check_ctypes_abi() == []
    assert ln.MtmdDecoderPos._fields_[1][0] == "x" and ln.MtmdDecoderPos._fields_[2][0] == "y"


def _llama_include_dir() -> Optional[Path]:
    for root in (os.environ.get("SKYDUPLEX_LLAMA_INCLUDE_DIR"), "/opt/homebrew/include", "/usr/local/include"):
        if root and (Path(root) / "llama.h").is_file() and (Path(root) / "mtmd.h").is_file():
            return Path(root)
    return None


@pytest.mark.skipif(shutil.which("cc") is None or _llama_include_dir() is None, reason="no C compiler or llama.cpp headers")
def test_ctypes_layout_matches_installed_headers(tmp_path):
    inc = _llama_include_dir()
    assert inc is not None
    lines = ['#include <stdio.h>', '#include <stddef.h>', '#include "llama.h"', '#include "mtmd.h"', "int main(void){"]
    for name, (size, offsets) in ln.EXPECTED_ABI.items():
        c_type = f"struct {name}"
        lines.append(f'printf("{name} size %zu\\n", sizeof({c_type}));')
        for field in offsets:
            lines.append(f'printf("{name} {field} %zu\\n", offsetof({c_type}, {field}));')
    lines.append("return 0;}")
    src = tmp_path / "abi.c"
    src.write_text("\n".join(lines))
    exe = tmp_path / "abi"
    proc = subprocess.run(["cc", "-I", str(inc), str(src), "-o", str(exe)], capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.skip(f"cannot compile header probe: {proc.stderr[-300:]}")
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    got = {tuple(l.split()[:2]): int(l.split()[2]) for l in out if l.strip()}
    for name, (size, offsets) in ln.EXPECTED_ABI.items():
        assert got[(name, "size")] == size, name
        assert ctypes_size(name) == size, name
        for field, off in offsets.items():
            assert got[(name, field)] == off, (name, field)


def ctypes_size(name: str) -> int:
    import ctypes

    return ctypes.sizeof(ln.CTYPES_STRUCTS[name])


_GGUF = Path(os.environ.get("SKYDUPLEX_GGUF", "~/models/skyduplex-qwen3.5-4b-gguf/SkyDuplex-Qwen3.5-4B-Q8_0.gguf")).expanduser()


@pytest.mark.skipif(not _GGUF.is_file() or os.environ.get("SKYDUPLEX_TEST_GGUF") != "1", reason="set SKYDUPLEX_TEST_GGUF=1 with the Q8 GGUF present")
def test_vocab_only_tokenizer_binds_protocol_tokens():
    engine = ln.LlamaCppEngine(ln.LlamaCppEngineConfig(gguf_path=str(_GGUF), mmproj_path=None, vocab_only=True))
    try:
        tok = ln.LlamaVocabTokenizer(engine)
        pt = ln.resolve_protocol_tokens(tok)
        assert list(pt.protocol_token_ids) == list(range(248077, 248085))
        assert tok.eos_token_id == 248046
        assert tok.encode("\n") == [198]
        assert tok.encode("<|vision_start|><|video_pad|><|vision_end|>") == [VISION_START_ID, VIDEO_TOKEN_ID, VISION_END_ID]
    finally:
        engine.close()
