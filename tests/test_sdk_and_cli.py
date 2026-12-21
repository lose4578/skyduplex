"""Unit tests for SkyDuplex Python SDK, CLI, lazy package exports, examples, and packaging."""

from __future__ import annotations

import builtins
from collections import deque
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from skydive.perception.vit_wrapper import FrozenStaticPairViT, MockVisualEncoder
from skydive.protocol.ticks import AckStatus
from skydive.protocol.tokens import (
    DEFAULT_QWEN_VOCAB_SIZE,
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_END_ID,
    VISION_START_ID,
    bind_protocol_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class DummyQwenTokenizer:
    """Minimal deterministic tokenizer mimicking Qwen3.5/Qwen4 per-digit & tail-slot behavior."""

    def __init__(self, base_len: int = 248077) -> None:
        self._tok2id: Dict[str, int] = {
            "\n": 198,
            " ": 220,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<think>": 248068,
            "</think>": 248069,
            "<|endoftext|>": 248044,
        }
        next_id = 1000
        for ch in (
            "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "<>[]():,;.-_+#\"'/\\!?=|"
        ):
            if ch not in self._tok2id:
                self._tok2id[ch] = next_id
                next_id += 1
        self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._len = base_len
        self.additional_special_tokens: List[str] = []
        self.unk_token_id = 0
        self.eos_token_id = 248044

    def __len__(self) -> int:
        return self._len

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(tid, "<unk>")

    def add_special_tokens(self, special_tokens_dict: Dict[str, List[str]]) -> int:
        added = 0
        for tok in special_tokens_dict.get("additional_special_tokens", []):
            if tok not in self._tok2id:
                tid = self._len
                self._len += 1
                self._tok2id[tok] = tid
                self._id2tok[tid] = tok
                self.additional_special_tokens.append(tok)
                added += 1
        return added

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self._tok2id:
            return [self._tok2id[text]]
        out: List[int] = []
        i = 0
        specials = sorted(
            self.additional_special_tokens + ["<think>", "</think>", "<|endoftext|>"],
            key=len,
            reverse=True,
        )
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    out.append(self._tok2id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                if ch not in self._tok2id:
                    tid = 5000 + (ord(ch) % 50000)
                    self._tok2id[ch] = tid
                    self._id2tok[tid] = ch
                out.append(self._tok2id[ch])
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        pieces = []
        for tid in ids:
            tok = self._id2tok.get(int(tid), "")
            if skip_special_tokens and tok in self.additional_special_tokens:
                continue
            pieces.append(tok)
        return "".join(pieces)


class ScriptedMockLM(nn.Module):
    """Deterministic causal LM mock that emits scripted token sequences per micro-turn."""

    def __init__(
        self,
        vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE,
        hidden_size: int = 64,
        default_token_id: int = 248083,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.default_token_id = default_token_id
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            model_type="qwen3_5",
            _name_or_path="mock/SkyDuplex-4B",
        )
        self._turns: deque[List[int]] = deque()
        self._active: List[int] = []
        self._pos: int = 0

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def enqueue_turns(self, turns: Sequence[Sequence[int]]) -> None:
        for seq in turns:
            self._turns.append([int(i) for i in seq])
        if not self._active and self._turns:
            self._active = self._turns.popleft()
            self._pos = 0

    def _next_target_id(self, seq_len: int) -> int:
        if seq_len == 1 and self._active:
            self._pos += 1
            if self._pos >= len(self._active):
                if self._turns:
                    self._active = self._turns.popleft()
                    self._pos = 0
                else:
                    self._active = []
                    self._pos = 0
        if self._active and self._pos < len(self._active):
            return self._active[self._pos]
        return self.default_token_id

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> SimpleNamespace:
        bsz, seq_len, _ = inputs_embeds.shape
        target_id = self._next_target_id(seq_len)
        logits = torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32, device=inputs_embeds.device)
        logits[:, -1, target_id] = 25.0
        prev_len = int(past_key_values) if isinstance(past_key_values, int) else 0
        return SimpleNamespace(logits=logits, past_key_values=prev_len + seq_len)


def _make_mock_agent(turns_text: Sequence[str] = ()):
    from skydive.model_loader import SkyDuplexMetadata
    from skydive.session import SkyDuplex

    tok = DummyQwenTokenizer()
    pt = bind_protocol_tokens(tok, model_vocab_size=DEFAULT_QWEN_VOCAB_SIZE)
    model = ScriptedMockLM(vocab_size=DEFAULT_QWEN_VOCAB_SIZE, hidden_size=64, default_token_id=pt.wait_id)
    if turns_text:
        model.enqueue_turns([tok.encode(t) for t in turns_text])
    vit = FrozenStaticPairViT(MockVisualEncoder(hidden_size=64), model_id="mock/vit")
    meta = SkyDuplexMetadata(model_family="qwen3_5", protocol_tokens=pt.to_dict() if hasattr(pt, "to_dict") else {})
    agent = SkyDuplex.from_components(model, tok, pt, vit, metadata=meta, source="mock/SkyDuplex-4B")
    return agent, model, tok, pt


def _solid_image(color: tuple[int, int, int], size: tuple[int, int] = (256, 128)) -> Image.Image:
    return Image.new("RGB", size, color=color)


def _patterned_image(seed: int = 0, size: tuple[int, int] = (256, 128)) -> Image.Image:
    rng = np.random.RandomState(seed)
    arr = rng.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 1. Lazy package imports & zero eager torch import
# ---------------------------------------------------------------------------


def test_import_skydive_does_not_eagerly_import_torch() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys, skydive\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
        "assert skydive.ACT_START == '<|act|>'\n"
        "assert skydive.WAIT_TOKEN == '<|wait|>'\n"
        "assert 'SkyDuplex' in skydive.__all__\n"
        "assert 'StreamSession' in skydive.__all__\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def test_lazy_exports_and_dir() -> None:
    import skydive

    expected_lazy = [
        "SkyDuplex",
        "StreamSession",
        "StepResult",
        "VideoEvent",
        "SkyDuplexMetadata",
        "LoadedSkyDuplex",
        "load_skyduplex_model",
        "detect_kernel_backends",
        "StatefulSessionRunner",
        "RunnerConfig",
        "DualKeyGateConfig",
        "CompactionConfig",
    ]
    d = dir(skydive)
    for name in expected_lazy:
        assert name in d
        assert getattr(skydive, name) is not None

    with pytest.raises(AttributeError):
        _ = getattr(skydive, "NonExistentExportXYZ")


# ---------------------------------------------------------------------------
# 2. SkyDuplex & StreamSession SDK tests
# ---------------------------------------------------------------------------


def test_stream_session_step_wait_say_act_and_verify_ack() -> None:
    agent, _, _, _ = _make_mock_agent(
        turns_text=[
            "<|wait|>",
            "<|wait|>",
            "<think>Need to click Save.</think><|act|>click(500,300)<|/act|>",
            "<|say|>All changes saved.<|/say|>",
        ]
    )

    frame_a = _patterned_image(seed=1, size=(256, 128))
    frame_b = _patterned_image(seed=99, size=(256, 128))

    with agent.session(goal="Save the document", mode="gui", grid_hw=(4, 8)) as sess:
        # Queued before first frame: must still be preserved onto goal_stack
        sess.push_user_input("Use default filename")

        # Tick 0: initial keyframe -> <|wait|> (backoff 0.25s)
        r0 = sess.step(frame_a, timestamp_sec=0.0)
        assert r0.mode == "wait"
        assert r0.stop_reason == "wait"
        assert r0.text == ""
        assert r0.action is None
        assert r0.gate_decision is not None and r0.gate_decision.is_keyframe
        assert r0.next_wait_sec == pytest.approx(0.25)
        assert sess.kv_len == r0.kv_len and r0.kv_len > 0
        assert sess.vis_tokens_saved_pct == pytest.approx(0.0)
        assert "Save the document" in sess.runner.silence.goal_stack
        assert "Use default filename" in sess.runner.silence.goal_stack

        # Tick 1: identical frame -> clean gate (0 visual tokens fed!), backoff advances to 0.5s
        r1 = sess.step(frame_a, timestamp_sec=0.25)
        assert r1.mode == "wait"
        assert r1.gate_decision is not None and not r1.gate_decision.has_visual_update
        assert r1.next_wait_sec == pytest.approx(0.5)
        assert sess.vis_tokens_saved_pct == pytest.approx(50.0)
        assert sess.last_gate_decision is r1.gate_decision

        # Tick 2: action turn with think + click
        r2 = sess.step(frame_a, timestamp_sec=0.75)
        assert r2.mode == "act"
        assert r2.stop_reason == "act_closed"
        assert r2.think == "Need to click Save."
        assert r2.action is not None
        assert r2.action.action_type == "click"
        assert r2.action.x == pytest.approx(0.5, abs=1e-3)
        assert r2.action.y == pytest.approx(0.3, abs=1e-3)
        assert r2.action_text == "click(500,300)"
        assert r2.text == "click(500,300)"
        assert sess.pre_act_embeds is not None

        # Verify +16.7ms guard: unchanged fresh frame -> DISPATCHED
        g_ok = sess.verify_and_ack(r2.action, frame_a, timestamp_sec=0.77)
        assert g_ok.dispatched is True
        assert g_ok.status == AckStatus.DISPATCHED

        # Verify +16.7ms guard: drastically different fresh frame -> REJECTED_TARGET_CHANGED
        g_chg = sess.verify_and_ack(r2.action, frame_b, timestamp_sec=0.79)
        assert g_chg.dispatched is False
        assert g_chg.status == AckStatus.REJECTED_TARGET_CHANGED

        # Verify +16.7ms guard: pending user input -> REJECTED_USER_INPUT_PENDING
        g_usr = sess.verify_and_ack(r2.action, frame_a, timestamp_sec=0.81, user_input_pending=True)
        assert g_usr.dispatched is False
        assert g_usr.status == AckStatus.REJECTED_USER_INPUT_PENDING

        # Mid-session user input + <|say|> turn with automatic monotonic timestamp
        sess.push_user_input("Confirm save status")
        assert "Confirm save status" in sess.runner.silence.goal_stack
        r3 = sess.step(frame_a)
        assert r3.timestamp_sec >= 0.81
        assert r3.mode == "say"
        assert r3.text == "All changes saved."
        assert sess.compaction_count >= 0
        assert sess.next_wait_sec > 0.0


def test_step_image_accepts_path_pil_numpy_and_tensor(tmp_path: Path) -> None:
    img_pil = _patterned_image(seed=7, size=(256, 128))
    img_path = tmp_path / "shot.png"
    img_pil.save(img_path)
    img_np = np.array(img_pil, copy=True)
    img_pt = torch.from_numpy(img_np)

    for inp in (img_path, str(img_path), img_pil, img_np, img_pt):
        agent, _, _, _ = _make_mock_agent(turns_text=["<|act|>click(250,750)<|/act|>"])
        res = agent.step_image(inp, goal="Click button")
        assert res.mode == "act"
        assert res.action is not None
        assert res.action.x == pytest.approx(0.25, abs=1e-3)
        assert res.action.y == pytest.approx(0.75, abs=1e-3)


def test_from_pretrained_delegates_to_model_loader() -> None:
    from skydive.model_loader import LoadedSkyDuplex, SkyDuplexMetadata
    from skydive.session import SkyDuplex

    agent_mem, model, tok, pt = _make_mock_agent()
    loaded = LoadedSkyDuplex(
        model=model,
        tokenizer=tok,
        protocol_tokens=pt,
        vit=agent_mem.vit,
        metadata=SkyDuplexMetadata(model_family="qwen4", default_reasoning_effort="low"),
        source="org/SkyDuplex-4B",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    with patch("skydive.session.load_skyduplex_model", return_value=loaded) as mock_load:
        agent = SkyDuplex.from_pretrained("org/SkyDuplex-4B", device="cpu", dtype="float32")
    mock_load.assert_called_once()
    assert agent.source == "org/SkyDuplex-4B"
    assert agent.default_reasoning_effort == "low"


def test_watch_video_and_ppm_decoder(tmp_path: Path) -> None:
    from skydive.session import VideoEvent, _iter_ppm_frames, _iter_video_frames

    # 1. Verify binary P6 PPM parser (including comment lines)
    f0 = _solid_image((10, 20, 30), size=(8, 6))
    f1 = _solid_image((200, 150, 100), size=(8, 6))
    buf = io.BytesIO()
    for idx, im in enumerate((f0, f1)):
        buf.write(f"P6\n# frame {idx}\n8 6\n255\n".encode("ascii"))
        buf.write(im.tobytes())
    buf.seek(0)
    decoded = list(_iter_ppm_frames(buf))
    assert len(decoded) == 2
    assert np.array_equal(np.asarray(decoded[0]), np.asarray(f0))
    assert np.array_equal(np.asarray(decoded[1]), np.asarray(f1))

    # 2. Verify watch_video streaming events + token savings
    fake_vid = tmp_path / "demo.mp4"
    fake_vid.write_bytes(b"fake")
    frame_static = _patterned_image(seed=11, size=(256, 128))
    frame_change = _patterned_image(seed=22, size=(256, 128))

    agent, _, _, _ = _make_mock_agent(
        turns_text=[
            "<|wait|>",
            "<|wait|>",
            "<|say|>A red warning banner appeared!<|/say|>",
        ]
    )
    fake_frames = [(0.0, frame_static), (0.5, frame_static), (1.0, frame_change)]
    with patch("skydive.session._iter_video_frames", return_value=iter(fake_frames)):
        events = list(agent.watch_video(fake_vid, prompt="Alert on warnings", fps=2.0))

    assert len(events) == 3
    assert all(isinstance(e, VideoEvent) for e in events)
    assert events[0].frame_index == 0 and events[0].vis_tokens_fed == events[0].vis_tokens_dense
    assert events[1].frame_index == 1 and events[1].vis_tokens_fed == 0
    assert events[2].mode == "say" and events[2].text == "A red warning banner appeared!"
    assert events[2].timestamp_s == pytest.approx(1.0)

    # 3. Verify clear error when neither av nor ffmpeg is available
    real_import = builtins.__import__

    def _block_av(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "av":
            raise ImportError("no av")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_block_av), patch("shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match=r"skydive\[video\].*ffmpeg"):
            list(_iter_video_frames(fake_vid, fps=2.0))


# ---------------------------------------------------------------------------
# 3. CLI tests (`skyduplex --help`, subcommands, image overlay, delegation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [["--help"], ["image", "--help"], ["video", "--help"], ["sandbox", "--help"], ["bench", "--help"], ["live", "--help"]])
def test_cli_help_all_subcommands(argv: List[str], capsys: pytest.CaptureFixture[str]) -> None:
    from skydive.cli import main

    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out.lower()


def test_cli_export_help_and_delegation(capsys: pytest.CaptureFixture[str]) -> None:
    from skydive.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["export", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--sft-checkpoint" in out

    with patch("skydive.export.main") as mock_exp:
        rc = main(["export", "--sft-checkpoint", "ckpt", "--base-model", "base", "--output-dir", "out"])
    assert rc == 0
    mock_exp.assert_called_once_with(["--sft-checkpoint", "ckpt", "--base-model", "base", "--output-dir", "out"])

    # Verify export-gguf, serve, and mac subcommands (--help + delegation)
    for subcmd, expected_flag in (
        ("export-gguf", "--hf-dir"),
        ("serve", "--sglang-url"),
        ("mac", "--doctor"),
    ):
        with pytest.raises(SystemExit) as exc:
            main([subcmd, "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert expected_flag in out

    with patch("skydive.export_gguf.main", return_value=0) as mock_gguf:
        assert main(["export-gguf", "--hf-dir", "hf", "--output-dir", "out", "--dry-run"]) == 0
        mock_gguf.assert_called_once_with(["--hf-dir", "hf", "--output-dir", "out", "--dry-run"])

    with patch("skydive.server.ws_server.main", return_value=0) as mock_srv:
        assert main(["serve", "--engine", "sglang", "--port", "8765"]) == 0
        mock_srv.assert_called_once_with(["--engine", "sglang", "--port", "8765"])

    with patch("skydive.mac.client.main", return_value=0) as mock_mac:
        assert main(["mac", "--doctor"]) == 0
        mock_mac.assert_called_once_with(["--doctor"])


def test_cli_help_subprocess_no_eager_torch() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys\n"
        "from skydive.cli import build_parser\n"
        "build_parser().format_help()\n"
        "assert 'torch' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_cli_image_save_overlay_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from skydive.cli import main

    img_path = tmp_path / "screen.png"
    overlay_path = tmp_path / "overlay.png"
    base_img = _solid_image((240, 244, 248), size=(320, 180))
    base_img.save(img_path)

    agent, _, _, _ = _make_mock_agent(turns_text=["<think>Click submit.</think><|act|>click(500,500)<|/act|>"])
    with patch("skydive.session.SkyDuplex.from_pretrained", return_value=agent):
        rc = main(
            [
                "image",
                "--model",
                "mock/SkyDuplex-4B",
                "--image",
                str(img_path),
                "--goal",
                "Click submit",
                "--save-overlay",
                str(overlay_path),
                "--json",
            ]
        )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "act"
    assert payload["action_type"] == "click"
    assert payload["action_text"] == "click(500,500)"
    assert payload["think"] == "Click submit."
    assert payload["overlay_path"] == str(overlay_path)

    assert overlay_path.is_file()
    with Image.open(overlay_path) as ov:
        assert ov.size == base_img.size
        # Crosshair center at (160, 90) must be drawn over background
        assert not np.array_equal(np.asarray(ov), np.asarray(base_img))


def test_cli_video_and_bench_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from skydive.cli import main
    from skydive.model_loader import LoadedSkyDuplex, SkyDuplexMetadata

    # 1. video --json
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake")
    frame = _patterned_image(seed=3, size=(256, 128))
    agent, model, tok, pt = _make_mock_agent(turns_text=["<|say|>Door opened.<|/say|>"])
    with (
        patch("skydive.session.SkyDuplex.from_pretrained", return_value=agent),
        patch("skydive.session._iter_video_frames", return_value=iter([(0.0, frame)])),
    ):
        rc = main(["video", "--model", "mock/m", "--video", str(vid), "--prompt", "Watch door", "--json"])
    assert rc == 0
    vdata = json.loads(capsys.readouterr().out)
    assert vdata["summary"]["frames"] == 1
    assert vdata["events"][0]["text"] == "Door opened."

    # 2. bench --json
    loaded = LoadedSkyDuplex(
        model=model,
        tokenizer=tok,
        protocol_tokens=pt,
        vit=agent.vit,
        metadata=SkyDuplexMetadata(),
        source="mock/m",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    fake_bench = {
        "micro_turn_p50_ms": 1.2,
        "micro_turn_p95_ms": 2.0,
        "micro_turn_p99_ms": 2.5,
        "compaction_count": 0,
        "zero_recompute_tick_ratio": 1.0,
        "prefix_kv_reuse_ratio": 1.0,
        "incremental_logit_parity": {"max_abs_diff": 0.0, "top1_match_rate": 1.0},
    }
    with (
        patch("skydive.model_loader.load_skyduplex_model", return_value=loaded),
        patch("skydive.eval.gates.g4_latency.benchmark_g4_latency", return_value=fake_bench),
    ):
        rc = main(["bench", "--model", "mock/m", "--ticks", "5", "--json"])
    assert rc == 0
    bdata = json.loads(capsys.readouterr().out)
    assert "backends" in bdata and "torch_version" in bdata["backends"]
    assert bdata["benchmark"]["micro_turn_p50_ms"] == pytest.approx(1.2)


def test_cli_sandbox_and_live_missing_optional_deps(capsys: pytest.CaptureFixture[str]) -> None:
    from skydive.cli import build_parser, main

    # Verify live defaults to dry-run and NOT execute
    parsed = build_parser().parse_args(["live", "--model", "m", "--goal", "watch"])
    assert parsed.dry_run is True
    assert parsed.execute is False

    real_import = builtins.__import__

    def _block_opt(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("playwright") or name in ("mss", "pyautogui"):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_block_opt):
        rc_sbx = main(["sandbox", "--model", "m", "--app", "file_manager"])
        err_sbx = capsys.readouterr().err
        assert rc_sbx == 2
        assert 'pip install "skydive[sandbox]"' in err_sbx

        rc_live = main(["live", "--model", "m", "--source", "screen", "--goal", "watch"])
        err_live = capsys.readouterr().err
        assert rc_live == 2
        assert 'pip install "skydive[desktop]"' in err_live


# ---------------------------------------------------------------------------
# 4. Packaging & hygiene verification
# ---------------------------------------------------------------------------


def test_packaging_metadata_and_hygiene() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    deps = set(proj["dependencies"])
    expected_core = {
        "safetensors>=0.4",
        "numpy>=1.26",
        "pillow>=10.0",
        "huggingface_hub>=0.27",
    }
    assert deps == expected_core

    scripts = proj["scripts"]
    assert scripts["skyduplex"] == "skydive.cli:main"
    assert scripts["skydive"] == "skydive.cli:main"

    extras = proj["optional-dependencies"]
    for key in ("inference", "mac", "server", "qwen4", "video", "sandbox", "desktop", "eval", "train", "dev", "all"):
        assert key in extras
    assert {"torch>=2.6", "transformers>=5.26.0,<5.27", "accelerate>=1.0"}.issubset(set(extras["inference"]))
    assert not any(dep.startswith("torch") for dep in extras["mac"])
    assert not any(dep.startswith("torch") for dep in extras["server"])

    # Ensure zero dead deps or absolute cluster paths in owned packaging/SDK/CLI/example files
    forbidden = ("/cluster-" + "home/", "/oss" + "/")
    dead_pkgs = ("datasets", "scipy", "einops", "torchvision", "qwen-vl-utils", "openai")
    packaging_files = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "requirements-inference.txt",
        REPO_ROOT / "requirements-mac-client.txt",
        REPO_ROOT / "requirements-server.txt",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "requirements-kernels.txt",
        REPO_ROOT / "environment.yml",
    ]
    for pf in packaging_files:
        txt = pf.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Internal string {bad!r} found in {pf.name}"
        for dead in dead_pkgs:
            assert dead not in txt, f"Dead dependency {dead!r} found in {pf.name}"

    code_files = [
        REPO_ROOT / "src/skydive/__init__.py",
        REPO_ROOT / "src/skydive/session.py",
        REPO_ROOT / "src/skydive/cli.py",
        REPO_ROOT / "examples/01_gui_screenshot.py",
        REPO_ROOT / "examples/02_watch_video.py",
        REPO_ROOT / "examples/03_sandbox_agent.py",
        REPO_ROOT / "examples/04_streaming_loop.py",
        REPO_ROOT / "examples/05_mac_client_ws.py",
        REPO_ROOT / "examples/06_mac_client_gguf.py",
    ]
    for cf in code_files:
        txt = cf.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Internal string {bad!r} found in {cf}"
