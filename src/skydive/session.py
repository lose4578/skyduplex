"""High-level Python SDK for SkyDuplex real-time full-duplex multimodal streaming."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, BinaryIO, Callable, Iterator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch

from skydive.model_loader import (
    LoadedSkyDuplex,
    SkyDuplexMetadata,
    load_skyduplex_model,
)
from skydive.perception.gate import GateDecision
from skydive.perception.resize import ResizePreset
from skydive.perception.vit_wrapper import FrameLike, FrozenStaticPairViT
from skydive.protocol.effort import (
    ReasoningEffort,
    normalize_reasoning_effort,
    validate_effort_for_model_family,
)
from skydive.protocol.feedback import ActionFeedbackState
from skydive.protocol.ir import ActionStep, ActionType
from skydive.protocol.tokens import (
    ACT_END,
    ACT_START,
    NOTE_END,
    NOTE_START,
    SAY_END,
    SAY_START,
    SLEEP_TOKEN,
    THINK_END_TOKEN,
    THINK_START_TOKEN,
    WAIT_TOKEN,
    ProtocolTokens,
)
from skydive.runner import (
    GuardDecision,
    InferenceMode,
    MicroTurnOutput,
    RunnerConfig,
    StatefulSessionRunner,
)

ImageInput = Union[str, Path, FrameLike]

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SAY_RE = re.compile(r"<\|say\|>(.*?)<\|/say\|>", re.DOTALL)
_ACT_RE = re.compile(r"<\|act\|>(.*?)<\|/act\|>", re.DOTALL)
_NOTE_RE = re.compile(r"<note>(.*?)</note>", re.DOTALL)
_PROTOCOL_TAG_RE = re.compile(
    "|".join(
        re.escape(tok)
        for tok in (
            THINK_START_TOKEN,
            THINK_END_TOKEN,
            SAY_START,
            SAY_END,
            ACT_START,
            ACT_END,
            NOTE_START,
            NOTE_END,
            WAIT_TOKEN,
            SLEEP_TOKEN,
        )
    )
)


@dataclass
class StepResult:
    """Structured output of a single streaming micro-turn step."""

    timestamp_sec: float
    mode: str
    stop_reason: str
    raw_text: str
    think: str
    text: str
    action: Optional[ActionStep]
    action_text: Optional[str]
    gate_decision: Optional[GateDecision]
    compacted: bool
    decode_ms: float
    compaction_ms: float
    kv_len: int
    next_wait_sec: float


@dataclass
class VideoEvent:
    """Single sampled video frame event yielded by :meth:`SkyDuplex.watch_video`."""

    timestamp_s: float
    frame_index: int
    mode: str
    text: str
    raw_text: str
    vis_tokens_fed: int
    vis_tokens_dense: int
    compacted: bool
    decode_ms: float


def _normalize_image_input(frame: ImageInput) -> FrameLike:
    """Load filesystem paths into RGB PIL images; pass arrays/tensors/images through."""
    if isinstance(frame, (str, Path)):
        path = Path(frame)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            return img.convert("RGB")
    return frame


def _extract_turn_fields(
    out: MicroTurnOutput,
    coord_config: Any,
) -> Tuple[str, str, Optional[str]]:
    """Extract ``(think, text, action_text)`` from a raw :class:`MicroTurnOutput`."""
    raw = out.generated_text or ""

    # 1. Extract <think>...</think> (including unclosed think on clause_yield)
    m_think = _THINK_RE.search(raw)
    if m_think is not None:
        think = m_think.group(1).strip()
        without_think = _THINK_RE.sub("", raw)
    elif THINK_START_TOKEN in raw:
        before, after = raw.split(THINK_START_TOKEN, 1)
        think = after.strip()
        without_think = before
    else:
        think = ""
        without_think = raw

    # 2. Extract <|act|>...<|/act|>
    action_text: Optional[str] = None
    m_act = _ACT_RE.search(without_think)
    if m_act is not None:
        action_text = m_act.group(1).strip()
    elif ACT_START in without_think:
        action_text = without_think.split(ACT_START, 1)[1].replace(ACT_END, "").strip()
    elif out.parsed_action is not None:
        action_text = out.parsed_action.render_action_text(coord_config, wrap_tags=False)

    # 3. Extract clean user-facing body text (prioritizing <|say|> > <note> > action > clean text)
    m_say = _SAY_RE.search(without_think)
    if m_say is not None:
        text = m_say.group(1).strip()
    elif SAY_START in without_think:
        text = without_think.split(SAY_START, 1)[1].replace(SAY_END, "").strip()
    else:
        m_note = _NOTE_RE.search(without_think)
        if m_note is not None:
            text = m_note.group(1).strip()
        elif action_text is not None:
            text = action_text
        elif out.mode in ("wait", "sleep"):
            text = ""
        else:
            text = _PROTOCOL_TAG_RE.sub("", without_think).strip()

    return think, text, action_text


def _read_ppm_token(stream: BinaryIO) -> Optional[bytes]:
    """Read the next whitespace-delimited header token from a binary PPM stream, skipping `#` comments."""
    buf = bytearray()
    while True:
        ch = stream.read(1)
        if not ch:
            return bytes(buf) if buf else None
        if ch == b"#":
            # Skip comment until newline
            while ch and ch != b"\n":
                ch = stream.read(1)
            if buf:
                return bytes(buf)
            continue
        if ch in b" \t\r\n":
            if buf:
                return bytes(buf)
            continue
        buf.extend(ch)


def _iter_ppm_frames(stream: BinaryIO) -> Iterator[Image.Image]:
    """Incrementally decode concatenated binary P6 PPM frames from a byte stream."""
    while True:
        magic = _read_ppm_token(stream)
        if magic is None:
            return
        if magic != b"P6":
            raise RuntimeError(f"Expected binary PPM header 'P6' from ffmpeg, got {magic!r}")
        w_tok = _read_ppm_token(stream)
        h_tok = _read_ppm_token(stream)
        max_tok = _read_ppm_token(stream)
        if not (w_tok and h_tok and max_tok):
            return
        width = int(w_tok)
        height = int(h_tok)
        nbytes = width * height * 3
        raw = stream.read(nbytes)
        if len(raw) < nbytes:
            return
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
        yield Image.fromarray(arr, mode="RGB")


def _iter_video_frames(
    video_path: Path,
    *,
    fps: float = 2.0,
    max_duration_s: Optional[float] = None,
) -> Iterator[Tuple[float, Image.Image]]:
    """Decode RGB frames sampled at ``fps`` using PyAV if installed, else ``ffmpeg`` subprocess."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")

    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        av = None

    if av is not None:
        step_s = 1.0 / float(fps)
        next_sample_ts = 0.0
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise RuntimeError(f"No video stream found in {video_path}")
            stream = container.streams.video[0]
            fallback_fps = float(stream.average_rate) if stream.average_rate else 30.0
            for raw_idx, frame in enumerate(container.decode(video=0)):
                if frame.pts is not None and frame.time_base is not None:
                    ts = float(frame.pts * frame.time_base)
                else:
                    ts = raw_idx / max(fallback_fps, 1e-6)
                if max_duration_s is not None and ts > max_duration_s + 1e-6:
                    break
                if ts + 1e-6 >= next_sample_ts:
                    yield ts, frame.to_image().convert("RGB")
                    while next_sample_ts <= ts + 1e-6:
                        next_sample_ts += step_s
        return

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "Video decoding requires either PyAV ('pip install \"skydive[video]\"') "
            "or 'ffmpeg' available on PATH."
        )

    cmd = [ffmpeg_bin, "-nostdin", "-v", "error"]
    if max_duration_s is not None:
        cmd.extend(["-t", f"{float(max_duration_s):.3f}"])
    cmd.extend(
        [
            "-i",
            str(video_path),
            "-vf",
            f"fps={float(fps):g}",
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "-",
        ]
    )
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    completed = False
    try:
        for idx, pil_img in enumerate(_iter_ppm_frames(proc.stdout)):
            ts = idx / float(fps)
            if max_duration_s is not None and ts > max_duration_s + 1e-6:
                break
            yield ts, pil_img
        completed = True
    finally:
        proc.stdout.close()
        if not completed and proc.poll() is None:
            proc.terminate()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace").strip()
        proc.stderr.close()
        ret = proc.wait()
        if completed and ret != 0 and stderr_data:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}: {stderr_data}")


class StreamSession:
    """Context-managed stateful full-duplex streaming session wrapping :class:`StatefulSessionRunner`."""

    supports_action_feedback = True

    def __init__(
        self,
        runner: StatefulSessionRunner,
        *,
        goal: Optional[str] = None,
        preset: ResizePreset = "default",
        target_size: Optional[Tuple[int, int]] = None,
        temperature: Optional[float] = None,
    ) -> None:
        self._runner = runner
        self._goal = goal
        self._preset: ResizePreset = preset
        self._target_size = target_size
        self._temperature = temperature

        self._started: bool = False
        self._closed: bool = False
        self._start_monotonic: Optional[float] = None
        self._last_timestamp_sec: float = 0.0
        self._pending_initial_inputs: List[Tuple[Optional[float], str, bool]] = []
        self._action_feedback = ActionFeedbackState()

        self.cum_vis_fed: int = 0
        self.cum_vis_dense: int = 0
        self._last_gate_decision: Optional[GateDecision] = None
        self._pre_act_embeds: Optional[torch.Tensor] = None
        self._reported_compaction_count: int = 0
        self._reported_compaction_ms: float = 0.0
        self._just_said: bool = False

    def _consume_compaction_delta(self) -> Tuple[bool, float]:
        """Return ``(compacted, compaction_ms)`` for all compactions since the last reported turn."""
        metrics = self._runner.compactor.metrics
        cur_count = int(metrics.compaction_count)
        cur_ms = float(getattr(metrics, "total_compaction_ms", 0.0))
        if cur_count < self._reported_compaction_count:
            self._reported_compaction_count = 0
            self._reported_compaction_ms = 0.0
        compacted = cur_count > self._reported_compaction_count
        delta_ms = max(0.0, cur_ms - self._reported_compaction_ms) if compacted else 0.0
        self._reported_compaction_count = cur_count
        self._reported_compaction_ms = cur_ms
        return compacted, delta_ms

    def __enter__(self) -> "StreamSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._closed = True
        return False

    def _resolve_timestamp(self, timestamp_sec: Optional[float]) -> float:
        if timestamp_sec is not None:
            ts = float(timestamp_sec)
            if self._start_monotonic is None:
                self._start_monotonic = time.monotonic()
            if self._started:
                ts = max(ts, self._last_timestamp_sec)
            self._last_timestamp_sec = ts
            return ts

        now = time.monotonic()
        if self._start_monotonic is None:
            self._start_monotonic = now
            ts = 0.0
        else:
            ts = max(now - self._start_monotonic, self._last_timestamp_sec)
        self._last_timestamp_sec = ts
        return ts

    def _current_dense_tokens(self) -> int:
        hw = self._runner.cursor.grid_hw
        return int(hw[0]) * int(hw[1])

    def _record_vis_accounting(self, gate_decision: Optional[GateDecision]) -> None:
        self.cum_vis_dense += self._current_dense_tokens()
        if gate_decision is not None:
            self.cum_vis_fed += 4 * len(gate_decision.quad_coords)

    def push_user_input(
        self,
        text: str,
        timestamp_sec: Optional[float] = None,
        *,
        push_goal: bool = True,
    ) -> None:
        """Inject a streaming user message/goal mid-session (or queue it before the first frame)."""
        self._just_said = False
        self._action_feedback.invalidate()
        if not self._started:
            self._pending_initial_inputs.append((timestamp_sec, text, bool(push_goal)))
            return
        ts = self._resolve_timestamp(timestamp_sec)
        self._runner.ingest_user_input(ts, text, push_goal=bool(push_goal))

    def record_action_result(
        self,
        action_seq: int,
        timestamp_s: float,
        dispatched: bool,
        error: Optional[str] = None,
        feedback: Optional[dict[str, str]] = None,
    ) -> bool:
        """Return whether a verified receipt queued an observation for the next decode."""
        if not self._started or self._closed:
            return False
        return self._action_feedback.record(action_seq, timestamp_s, dispatched, error, feedback)

    def _flush_action_feedback(self, timestamp_sec: float) -> None:
        # Frame ingestion may compact the prefix. Append observations after that rebuild.
        for text in self._action_feedback.pending:
            self._runner.ingest_action_feedback(timestamp_sec, text)
        self._action_feedback.pending.clear()

    def complete_goal(self, goal: Optional[str] = None) -> Optional[str]:
        """Pop a completed goal from the active stack and record it in ``completed_goals``."""
        completed = self._runner.complete_goal(goal)
        if completed is not None:
            self._action_feedback.invalidate()
        return completed

    def clear_goals(self) -> None:
        """Mark all active goals complete and move them into ``completed_goals``."""
        self._action_feedback.invalidate()
        self._runner.clear_goals()

    def step(
        self,
        frame: ImageInput,
        timestamp_sec: Optional[float] = None,
        *,
        user_input: Optional[str] = None,
        external_event_pending: Optional[Callable[[], bool]] = None,
        force_keyframe: bool = False,
        is_gop_keyframe: bool = False,
        emit_heartbeat_if_clean: bool = True,
        on_token: Optional[Callable[[int, str, float], None]] = None,
    ) -> StepResult:
        """Ingest one frame, optional user input, and decode one full-duplex micro-turn."""
        img = _normalize_image_input(frame)
        ts = self._resolve_timestamp(timestamp_sec)
        if user_input is not None:
            self._action_feedback.invalidate()

        gate_decision: Optional[GateDecision] = None

        if not self._started:
            initial_goal = self._goal
            extra_inputs: List[Tuple[Optional[float], str, bool]] = list(self._pending_initial_inputs)
            self._pending_initial_inputs.clear()

            if initial_goal is None and extra_inputs:
                for idx, (_, txt, is_goal) in enumerate(extra_inputs):
                    if is_goal:
                        initial_goal = txt
                        extra_inputs.pop(idx)
                        break
            if initial_goal is None and user_input is not None:
                initial_goal = user_input
                user_input = None

            self._runner.start_session(timestamp_sec=ts, user_goal=initial_goal)
            self._reported_compaction_count = 0
            self._reported_compaction_ms = 0.0
            self._just_said = False
            self._started = True

            gate_decision, _, _ = self._runner.ingest_frame(
                img,
                ts,
                preset=self._preset,
                target_size=self._target_size,
                is_gop_keyframe=is_gop_keyframe,
                force_keyframe=True,
                emit_heartbeat_if_clean=False,
            )
            for inp_ts, inp_text, inp_push_goal in extra_inputs:
                eff_ts = self._resolve_timestamp(inp_ts if inp_ts is not None else ts)
                self._runner.ingest_user_input(eff_ts, inp_text, push_goal=inp_push_goal)
            if user_input is not None:
                self._runner.ingest_user_input(ts, user_input)
        else:
            resuming_open_block = self._runner.open_block is not None
            just_said_continue = (
                self._just_said
                and user_input is None
                and not force_keyframe
                and not is_gop_keyframe
                and not resuming_open_block
            )
            self._just_said = False
            if (resuming_open_block and user_input is None and not force_keyframe) or just_said_continue:
                # Resuming an interrupted `<think>`/`<|say|>` turn OR immediately continuing right
                # after `<|/say|>` so zero-delay `<|/say|><|sleep|>` / `<|/say|><think><|act|>`
                # transitions are NEVER disrupted by a spurious `<t.t seconds>` / visual tick!
                gate_decision = None
            else:
                gate_decision, _, _ = self._runner.ingest_frame(
                    img,
                    ts,
                    preset=self._preset,
                    target_size=self._target_size,
                    is_gop_keyframe=is_gop_keyframe,
                    force_keyframe=force_keyframe,
                    emit_heartbeat_if_clean=(emit_heartbeat_if_clean and not resuming_open_block),
                )
                if user_input is not None:
                    self._runner.ingest_user_input(ts, user_input)

        if gate_decision is not None:
            self._last_gate_decision = gate_decision
            self._record_vis_accounting(gate_decision)

        # Capture pre-action visual embeddings immediately before decoding so verify_and_ack works automatically.
        if self._runner.last_seen_frame_embeds is not None:
            self._pre_act_embeds = self._runner.last_seen_frame_embeds.detach().clone()
        else:
            self._pre_act_embeds = None

        self._flush_action_feedback(ts)
        out = self._runner.decode_micro_turn(
            external_event_pending=external_event_pending,
            temperature=self._temperature,
            on_token=on_token,
        )
        self._just_said = (out.stop_reason == "closed_block" and out.mode == "say")
        if out.mode in ("act", "sleep") or out.parsed_action is not None:
            self._action_feedback.invalidate()
        if out.mode == "act" and out.parsed_action is None:
            self._runner.reject_invalid_action(out, ts)

        think, text, action_text = _extract_turn_fields(out, self._runner.config.coord_config)
        delta_compacted, delta_compaction_ms = self._consume_compaction_delta()
        compacted = bool(delta_compacted or out.compacted)
        compaction_ms = (
            delta_compaction_ms
            if delta_compacted
            else float(getattr(out, "compaction_ms", 0.0))
        )

        if out.silence_transition is not None:
            if out.silence_transition.next_heartbeat_delay_sec is not None:
                next_wait_sec = float(out.silence_transition.next_heartbeat_delay_sec)
            else:
                next_wait_sec = 0.0
        else:
            next_wait_sec = self.next_wait_sec

        resolved_action = out.parsed_action
        if resolved_action is not None and hasattr(self._runner, "resolve_action_to_global"):
            if resolved_action.action_type in (
                ActionType.ZOOM_CLICK.value,
                ActionType.ZOOM_DOUBLE_CLICK.value,
                ActionType.ZOOM_RIGHT_CLICK.value,
            ):
                if getattr(self._runner, "active_zoom_bbox", None) is not None:
                    resolved_action = self._runner.resolve_action_to_global(resolved_action, clear_zoom=True)
            elif resolved_action.action_type != ActionType.ZOOM.value:
                self._runner.active_zoom_bbox = None

        return StepResult(
            timestamp_sec=ts,
            mode=out.mode,
            stop_reason=out.stop_reason,
            raw_text=out.generated_text,
            think=think,
            text=text,
            action=resolved_action,
            action_text=action_text,
            gate_decision=gate_decision,
            compacted=compacted,
            decode_ms=float(out.decode_ms),
            compaction_ms=compaction_ms,
            kv_len=self.kv_len,
            next_wait_sec=next_wait_sec,
        )

    def step_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        crop_frame: ImageInput,
        timestamp_sec: Optional[float] = None,
        *,
        ack_id: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None,
        external_event_pending: Optional[Callable[[], bool]] = None,
        on_token: Optional[Callable[[int, str, float], None]] = None,
    ) -> StepResult:
        """Feed an isolated Option A high-res zoom crop (``<|image_pad|>``) and decode the follow-up turn.

        Never overwrites ``DualKeyBeliefGate.belief_ref`` or ``last_seen_frame_embeds``.
        Preserves the crop's native aspect ratio via ``smart_resize_128x32`` when ``target_size is None``
        (matching training & ``eval_zoom_20`` `448..880` merged-token distribution).
        Deterministically maps any follow-up ``zoom_*click(u,v)`` back to global ``[0, 1]`` coords.
        """
        if not self._started:
            raise RuntimeError("StreamSession must be started with at least one frame before step_zoom().")
        crop_img = _normalize_image_input(crop_frame)
        ts = self._resolve_timestamp(timestamp_sec)

        if self._runner.vit is None:
            raise RuntimeError("Runner has no ViT encoder available to encode zoom crop.")
        if target_size is not None:
            eff_size: Optional[Tuple[int, int]] = target_size
        elif (
            crop_img.size[0] % 128 == 0
            and crop_img.size[1] % 32 == 0
            and (crop_img.size[0] // 32) * (crop_img.size[1] // 32) <= 880
        ):
            eff_size = crop_img.size
        else:
            from skydive.perception.resize import smart_resize_128x32

            eff_size = smart_resize_128x32(
                crop_img.size[0], crop_img.size[1], preset="default", max_pixels=880 * 32 * 32
            )
        zoom_embeds = self._runner.vit.encode_frame(crop_img, target_size=eff_size)
        self._just_said = False
        self._runner.ingest_zoom_observation(
            zoom_embeds=zoom_embeds,
            bbox=bbox,
            timestamp_sec=ts,
            ack_id=ack_id,
        )
        self.cum_vis_fed += int(zoom_embeds.shape[0] * zoom_embeds.shape[1])

        self._flush_action_feedback(ts)
        out = self._runner.decode_micro_turn(
            external_event_pending=external_event_pending,
            temperature=self._temperature,
            on_token=on_token,
        )
        self._just_said = (out.stop_reason == "closed_block" and out.mode == "say")
        if out.mode in ("act", "sleep") or out.parsed_action is not None:
            self._action_feedback.invalidate()
        if out.mode == "act" and out.parsed_action is None:
            self._runner.reject_invalid_action(out, ts)
        think, text, action_text = _extract_turn_fields(out, self._runner.config.coord_config)
        resolved_action = out.parsed_action
        if resolved_action is not None and hasattr(self._runner, "resolve_action_to_global"):
            if resolved_action.action_type in (
                ActionType.ZOOM_CLICK.value,
                ActionType.ZOOM_DOUBLE_CLICK.value,
                ActionType.ZOOM_RIGHT_CLICK.value,
            ):
                if getattr(self._runner, "active_zoom_bbox", None) is not None:
                    resolved_action = self._runner.resolve_action_to_global(resolved_action, clear_zoom=True)
            elif resolved_action.action_type != ActionType.ZOOM.value:
                self._runner.active_zoom_bbox = None

        if out.silence_transition is not None:
            if out.silence_transition.next_heartbeat_delay_sec is not None:
                next_wait_sec = float(out.silence_transition.next_heartbeat_delay_sec)
            else:
                next_wait_sec = 0.0
        else:
            next_wait_sec = self.next_wait_sec

        delta_compacted, delta_compaction_ms = self._consume_compaction_delta()
        compacted = bool(delta_compacted or out.compacted)
        compaction_ms = (
            delta_compaction_ms
            if delta_compacted
            else float(getattr(out, "compaction_ms", 0.0))
        )

        return StepResult(
            timestamp_sec=ts,
            mode=out.mode,
            stop_reason=out.stop_reason,
            raw_text=out.generated_text,
            think=think,
            text=text,
            action=resolved_action,
            action_text=action_text,
            gate_decision=None,
            compacted=compacted,
            decode_ms=float(out.decode_ms),
            compaction_ms=compaction_ms,
            kv_len=self.kv_len,
            next_wait_sec=next_wait_sec,
        )

    def verify_and_ack(
        self,
        action: ActionStep,
        fresh_frame: ImageInput,
        timestamp_sec: Optional[float] = None,
        *,
        user_input_pending: bool = False,
        pixel_changed_override: Optional[bool] = None,
        action_seq: Optional[int] = None,
    ) -> GuardDecision:
        """Run the ``+16.7ms`` fresh-frame dispatch guard using auto-captured ``pre_act_embeds`` and ingest the ack."""
        img = _normalize_image_input(fresh_frame)
        ts = self._resolve_timestamp(timestamp_sec)
        gdec, fresh_gate = self._runner.verify_and_ack(
            action,
            ts,
            fresh_frame=img,
            pre_act_embeds=self._pre_act_embeds,
            user_input_pending=user_input_pending,
            pixel_changed_override=pixel_changed_override,
        )
        if fresh_gate is not None:
            self._last_gate_decision = fresh_gate
            self._record_vis_accounting(fresh_gate)
        self._action_feedback.on_guard(
            gdec.ack_id if action_seq is None else action_seq, ts, gdec.dispatched
        )
        return gdec

    def compact(self, *, reason: str = "manual_compact") -> bool:
        """Force synchronous 5-section compaction immediately on the underlying runner."""
        ok = self._runner.compact_now(reason=reason) is not None
        self._consume_compaction_delta()
        return ok

    @property
    def next_wait_sec(self) -> float:
        silence = self._runner.silence
        if hasattr(silence, "next_wait_delay_sec"):
            return float(silence.next_wait_delay_sec)
        return float(silence.schedule_sec[silence._backoff_idx])

    @property
    def kv_len(self) -> int:
        return int(self._runner.seq_len)

    @property
    def vis_tokens_saved_pct(self) -> float:
        if self.cum_vis_dense <= 0:
            return 0.0
        saved = 1.0 - (self.cum_vis_fed / float(self.cum_vis_dense))
        return max(0.0, saved * 100.0)

    @property
    def compaction_count(self) -> int:
        return int(self._runner.compactor.metrics.compaction_count)

    @property
    def last_gate_decision(self) -> Optional[GateDecision]:
        return self._last_gate_decision

    @property
    def pre_act_embeds(self) -> Optional[torch.Tensor]:
        return self._pre_act_embeds

    @property
    def runner(self) -> StatefulSessionRunner:
        return self._runner


class SkyDuplex:
    """High-level entry point for loading SkyDuplex weights and running GUI or video streaming sessions."""

    def __init__(
        self,
        loaded: LoadedSkyDuplex,
        *,
        default_reasoning_effort: Optional[ReasoningEffort] = None,
    ) -> None:
        if default_reasoning_effort is not None:
            default_reasoning_effort = validate_effort_for_model_family(
                default_reasoning_effort, loaded.metadata.model_family
            )
        self._loaded = loaded
        self.model = loaded.model
        self.tokenizer = loaded.tokenizer
        self.protocol_tokens = loaded.protocol_tokens
        self.vit = loaded.vit
        self.metadata = loaded.metadata
        self.source = loaded.source
        self.device = loaded.device
        self.dtype = loaded.dtype
        self.default_reasoning_effort: Optional[ReasoningEffort] = (
            default_reasoning_effort
            if default_reasoning_effort is not None
            else loaded.metadata.default_reasoning_effort
        )

    @classmethod
    def from_components(
        cls,
        model: torch.nn.Module,
        tokenizer: Any,
        protocol_tokens: ProtocolTokens,
        vit: FrozenStaticPairViT,
        *,
        metadata: Optional[SkyDuplexMetadata] = None,
        source: str = "<memory>",
        reasoning_effort: Optional[ReasoningEffort] = None,
    ) -> "SkyDuplex":
        """Construct a :class:`SkyDuplex` agent directly from already-loaded model components."""
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        dtype = first_param.dtype if first_param is not None else torch.float32
        loaded = LoadedSkyDuplex(
            model=model,
            tokenizer=tokenizer,
            protocol_tokens=protocol_tokens,
            vit=vit,
            metadata=metadata or SkyDuplexMetadata(),
            source=source,
            device=device,
            dtype=dtype,
        )
        return cls(loaded, default_reasoning_effort=reasoning_effort)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: Union[str, Path],
        *,
        base_model: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "auto",
        dtype: Union[str, torch.dtype] = "auto",
        revision: Optional[str] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
        trust_remote_code: bool = True,
        reasoning_effort: Optional[ReasoningEffort] = None,
        merge_lora: bool = False,
    ) -> "SkyDuplex":
        """Load a SkyDuplex checkpoint from Hugging Face Hub, ModelScope, or a local directory."""
        if reasoning_effort is not None:
            reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        loaded = load_skyduplex_model(
            model_id_or_path,
            base_model=base_model,
            device=device,
            dtype=dtype,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            merge_lora=merge_lora,
        )
        return cls(loaded, default_reasoning_effort=reasoning_effort)

    def session(
        self,
        goal: Optional[str] = None,
        *,
        mode: InferenceMode = "gui",
        reasoning_effort: Optional[ReasoningEffort] = None,
        enable_thinking: Optional[bool] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        fps: Optional[float] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        **runner_overrides: Any,
    ) -> StreamSession:
        """Create a stateful :class:`StreamSession` configured for ``"gui"`` or ``"video"`` mode."""
        eff = reasoning_effort if reasoning_effort is not None else self.default_reasoning_effort
        if eff is not None or enable_thinking is not None:
            eff = validate_effort_for_model_family(
                eff, self.metadata.model_family, enable_thinking=enable_thinking
            )

        overrides: dict[str, Any] = dict(runner_overrides)
        overrides["temperature"] = float(temperature)
        if enable_thinking is not None:
            overrides["enable_thinking"] = bool(enable_thinking)
        if grid_hw is not None:
            overrides["grid_hw"] = (int(grid_hw[0]), int(grid_hw[1]))
        elif "grid_hw" not in overrides:
            # Default `grid_hw=None` means dynamic native aspect ratio via smart_resize_128x32;
            # never let legacy checkpoint metadata `modes.<mode>.grid_hw` squish Retina / 16:10 / 4:3 screens.
            overrides["grid_hw"] = None
        if system_prompt is not None:
            overrides["system_prompt"] = system_prompt

        cfg = RunnerConfig.for_mode(
            mode=mode,
            reasoning_effort=eff,
            model_family=self.metadata.model_family,
            fps=fps,
            metadata=self.metadata.to_dict(),
            **overrides,
        )
        runner = StatefulSessionRunner(
            model=self.model,
            tokenizer=self.tokenizer,
            protocol_tokens=self.protocol_tokens,
            vit=self.vit,
            config=cfg,
        )
        preset: ResizePreset = "low_res" if mode == "video" else "default"
        target_size: Optional[Tuple[int, int]] = (
            (int(grid_hw[1]) * 32, int(grid_hw[0]) * 32) if grid_hw is not None else None
        )
        return StreamSession(
            runner,
            goal=goal,
            preset=preset,
            target_size=target_size,
            temperature=temperature,
        )

    def step_image(
        self,
        image: ImageInput,
        goal: str,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        mode: InferenceMode = "gui",
        temperature: float = 0.0,
    ) -> StepResult:
        """Predict a single streaming step for a screenshot/image and user goal."""
        with self.session(
            goal=goal,
            mode=mode,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
        ) as sess:
            return sess.step(image, timestamp_sec=0.0)

    def watch_video(
        self,
        video_path: Union[str, Path],
        prompt: str,
        *,
        fps: float = 2.0,
        max_duration_s: Optional[float] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        temperature: float = 0.0,
    ) -> Iterator[VideoEvent]:
        """Stream a video file at ``fps`` in proactive visual-assistant mode, yielding :class:`VideoEvent`s."""
        path = Path(video_path)
        frame_iter = _iter_video_frames(path, fps=fps, max_duration_s=max_duration_s)
        with self.session(
            goal=prompt,
            mode="video",
            fps=fps,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
        ) as sess:
            for frame_index, (ts_s, pil_frame) in enumerate(frame_iter):
                prev_fed = sess.cum_vis_fed
                prev_dense = sess.cum_vis_dense
                res = sess.step(pil_frame, timestamp_sec=ts_s)
                yield VideoEvent(
                    timestamp_s=res.timestamp_sec,
                    frame_index=frame_index,
                    mode=res.mode,
                    text=res.text,
                    raw_text=res.raw_text,
                    vis_tokens_fed=sess.cum_vis_fed - prev_fed,
                    vis_tokens_dense=sess.cum_vis_dense - prev_dense,
                    compacted=res.compacted,
                    decode_ms=res.decode_ms,
                )


__all__ = [
    "ImageInput",
    "SkyDuplex",
    "StepResult",
    "StreamSession",
    "VideoEvent",
]
