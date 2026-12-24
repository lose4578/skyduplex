"""Unified macOS desktop streaming agent orchestrator (``ws`` / ``gguf`` / ``local``).

Zero ``torch`` / ``transformers`` imports: composes :class:`MacScreenCapturer`,
:class:`MacInputController`, :class:`HumanSafetyMonitor`, and any
:class:`MacAgentBackend` into a safe, real-time full-duplex desktop control loop.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import io
import select
import sys
import inspect
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from skydive.mac.backends import (
    BackendGuardResult,
    BackendTurn,
    LocalGGUFBackend,
    LocalPyTorchBackend,
    MacAgentBackend,
    OllamaBackend,
    WebSocketBackend,
)
from skydive.mac.capture import DEFAULT_TARGET_SIZE, DEFAULT_ZOOM_SIZE, MacScreenCapturer, crop_norm_bbox
from skydive.mac.input_control import (
    ActionExecutionResult,
    HumanSafetyMonitor,
    MacInputController,
    is_high_risk_action,
)
from skydive.mac.permissions import (
    DisplayInfo,
    PermissionStatus,
    check_macos_permissions,
    format_doctor_report,
)
from skydive.mac.verification import ActionVerifier
from skydive.protocol.feedback import sanitize_action_error
from skydive.protocol.ir import ActionStep, ActionType, map_zoom_to_global
from skydive.protocol.ticks import AckStatus


@dataclass
class MacClientConfig:
    """Configuration for :class:`MacDesktopAgent` across all 3 backends."""

    backend: Literal["ws", "gguf", "ollama", "local", "llamacpp"] = "ws"
    mode: Literal["gui", "video"] = "gui"
    fps: float = 2.0
    max_wait_s: float = 5.0
    target_size: Optional[Tuple[int, int]] = None
    capture_backend: str = "auto"
    display_index: int = 0
    dry_run: bool = True
    confirm_risky: bool = True
    reasoning_effort: Optional[str] = None
    temperature: float = 0.0
    fresh_frame_delay_s: float = 0.017
    esc_window_s: float = 1.0
    mouse_override_threshold_pt: float = 48.0
    enable_global_hotkey_monitor: bool = True

    # WebSocket backend options
    ws_url: str = "ws://127.0.0.1:8765/ws"
    api_key: Optional[str] = None
    jpeg_quality: int = 80

    # Local GGUF / Ollama backend options
    gguf_provider: Literal["llama_cpp", "ollama"] = "llama_cpp"
    llama_url: Optional[str] = None
    gguf_path: Optional[str] = None
    mmproj_path: Optional[str] = None
    ollama_model: str = "skyduplex"
    llama_api_mode: Literal["completion", "openai"] = "completion"
    ctx_size: int = 16384
    n_gpu_layers: int = -1

    # Optional local PyTorch/MPS backend options
    model_path: Optional[str] = None
    base_model: Optional[str] = None
    device: str = "auto"
    dtype: str = "auto"


@dataclass
class TickTelemetry:
    """Structured telemetry record produced for every streaming agent tick."""

    tick: int
    timestamp_s: float
    mode: str
    stop_reason: str
    think: str
    text: str
    action_text: Optional[str]
    logical_point: Optional[Tuple[float, float]]
    guard_status: Optional[str]
    dispatched: bool
    dry_run: bool
    kv_len: int
    decode_ms: float
    compacted: bool
    next_wait_sec: float


@dataclass
class TickEvent:
    """Full per-tick context handed to observers (session recorder, live overlay).

    ``frame`` is the exact resized image passed to ``backend.step_frame``. For an Option A zoom
    follow-up turn (same ``tick`` as the turn that emitted ``zoom(...)``), ``frame`` is still that
    tick's full screen and ``zoom_crop`` / ``zoom_bbox`` carry the high-res crop the model actually
    saw and its normalized ``(x1, y1, x2, y2)`` region; both are ``None`` for ordinary turns.
    """

    telemetry: TickTelemetry
    frame: Any
    turn: BackendTurn
    display: DisplayInfo
    guard: Optional[BackendGuardResult] = None
    execution: Optional[ActionExecutionResult] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)
    zoom_crop: Any = None
    zoom_bbox: Optional[Tuple[float, float, float, float]] = None
    verification: Dict[str, Any] = field(default_factory=dict)


def _fallback_display() -> DisplayInfo:
    return DisplayInfo(
        display_id=0,
        origin_x_pt=0.0,
        origin_y_pt=0.0,
        width_pt=1440.0,
        height_pt=900.0,
        pixel_width=2880,
        pixel_height=1800,
        scale_factor=2.0,
        is_main=True,
    )


def _select_display(status: PermissionStatus, display_index: int) -> DisplayInfo:
    if not status.displays:
        return _fallback_display()
    idx = min(max(0, int(display_index)), len(status.displays) - 1)
    return status.displays[idx]


def _default_log(msg: str) -> None:
    print(msg, flush=True)


def _default_confirm_risky(step: ActionStep) -> bool:
    try:
        ans = input(
            f"[CONFIRM RISKY ACTION] {step.action_type} {step.params or ''} — execute? [y/N]: "
        )
        return ans.strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


class MacDesktopAgent:
    """Unified real-time macOS desktop agent supporting WS, Local GGUF/Ollama, and PyTorch."""

    def __init__(
        self,
        config: Optional[MacClientConfig] = None,
        *,
        backend: Optional[MacAgentBackend] = None,
        capturer: Optional[Any] = None,
        controller: Optional[MacInputController] = None,
        safety_monitor: Optional[HumanSafetyMonitor] = None,
        permission_checker: Callable[..., PermissionStatus] = check_macos_permissions,
        confirm_callback: Optional[Callable[[ActionStep], bool]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        log_fn: Callable[[str], None] = _default_log,
        observers: Sequence[Any] = (),
    ) -> None:
        self.config = config or MacClientConfig()
        # Optional duck-typed observers; any of on_session_start(agent, goal),
        # on_user_input(text, timestamp_s), on_tick(TickEvent),
        # on_session_end(history, reason). Failures are logged, never raised.
        self.observers: List[Any] = list(observers)
        self._permission_checker = permission_checker
        self._confirm_callback = confirm_callback or _default_confirm_risky
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._log = log_fn

        self.safety_monitor = safety_monitor or HumanSafetyMonitor(
            esc_window_s=self.config.esc_window_s,
            mouse_override_threshold_pt=self.config.mouse_override_threshold_pt,
            clock_fn=clock_fn,
        )
        self.backend: MacAgentBackend = backend or self._build_backend(self.config)
        self._capturer: Optional[Any] = capturer
        self._controller: Optional[MacInputController] = controller
        self.display: DisplayInfo = _fallback_display()
        self.permission_status: Optional[PermissionStatus] = None
        self._terminated: bool = False
        self._refused: Optional[str] = None  # refuse("...") reason when the model declined the task
        self._sleeping: bool = False
        self._run_t0: float = 0.0
        self._pending_user_input: bool = False
        self._active_zoom_bbox: Optional[Tuple[float, float, float, float]] = None
        self._max_zoom_depth: int = 2
        self.verifier = ActionVerifier()
        self._unstable_target: Optional[ActionStep] = None

    @property
    def is_sleeping(self) -> bool:
        """True while the agent is hibernating at 0 FPS after emitting ``<|sleep|>``."""
        return self._sleeping

    def _token_kwargs(self, fn: Callable[..., Any]) -> Dict[str, Any]:
        """``{"on_token": cb}`` when an observer streams tokens (``on_token(piece, kind)``) and the
        backend method accepts it; else ``{}``."""
        if not any(hasattr(o, "on_token") for o in self.observers):
            return {}
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return {}
        if "on_token" not in params and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return {}

        def _cb(piece: str, kind: str = "text") -> None:
            self._notify("on_token", piece, kind)

        return {"on_token": _cb}

    def _notify(self, hook: str, *args: Any) -> None:
        for obs in list(self.observers):
            fn = getattr(obs, hook, None)
            if fn is None:
                continue
            try:
                fn(*args)
            except Exception as exc:
                self._log(f"[WARN] observer {type(obs).__name__}.{hook} failed: {exc!r}")

    @staticmethod
    def _build_backend(cfg: MacClientConfig) -> MacAgentBackend:
        if cfg.backend == "ws":
            import os
            from urllib.parse import urlsplit

            api_key = cfg.api_key
            if api_key is None:
                endpoint = urlsplit(cfg.ws_url)
                # Never attach an inherited credential to a plaintext WebSocket.
                if endpoint.scheme == "wss" and endpoint.hostname:
                    api_key = os.getenv("SKYDUPLEX_API_KEY") or None
                    if api_key and (not api_key.isascii() or not api_key.isprintable() or " " in api_key):
                        raise ValueError("SKYDUPLEX_API_KEY must be a single visible ASCII token")
            return WebSocketBackend(
                url=cfg.ws_url,
                api_key=api_key,
                target_size=cfg.target_size,
                jpeg_quality=cfg.jpeg_quality,
                temperature=cfg.temperature,
            )
        if cfg.backend == "ollama" or (cfg.backend == "gguf" and cfg.gguf_provider == "ollama"):
            return OllamaBackend(
                model=cfg.ollama_model,
                ollama_url=cfg.llama_url or "http://127.0.0.1:11434",
                ctx_size=cfg.ctx_size,
                target_size=cfg.target_size,
                jpeg_quality=cfg.jpeg_quality,
                temperature=cfg.temperature,
            )
        if cfg.backend == "gguf":
            return LocalGGUFBackend(
                llama_url=cfg.llama_url,
                gguf_path=cfg.gguf_path,
                mmproj_path=cfg.mmproj_path,
                provider=cfg.gguf_provider,
                ollama_model=cfg.ollama_model,
                api_mode=cfg.llama_api_mode,
                ctx_size=cfg.ctx_size,
                n_gpu_layers=cfg.n_gpu_layers,
                target_size=cfg.target_size,
                jpeg_quality=cfg.jpeg_quality,
                temperature=cfg.temperature,
            )
        if cfg.backend == "llamacpp":
            # In-process llama.cpp C API (GGUF + mmproj); imports torch, so only on demand.
            from skydive.mac.llamacpp_native import LlamaCppNativeBackend

            if not cfg.gguf_path or not cfg.mmproj_path:
                raise ValueError("--backend llamacpp requires --gguf and --mmproj")
            return LlamaCppNativeBackend(
                cfg.gguf_path,
                cfg.mmproj_path,
                n_ctx=max(int(cfg.ctx_size), 20480),
                ctx_size=int(cfg.ctx_size),
                n_gpu_layers=cfg.n_gpu_layers,
                temperature=cfg.temperature,
                target_size=cfg.target_size,
            )
        if cfg.backend == "local":
            return LocalPyTorchBackend(
                model_path=cfg.model_path,
                base_model=cfg.base_model,
                device=cfg.device,
                dtype=cfg.dtype,
                temperature=cfg.temperature,
                target_size=cfg.target_size,
                ctx_size=int(cfg.ctx_size),
            )
        raise ValueError(f"Unsupported backend: {cfg.backend!r}")

    def _preflight(self) -> PermissionStatus:
        status = self._permission_checker(prompt=False)
        self.permission_status = status
        self.display = _select_display(status, self.config.display_index)

        if self._capturer is None:
            self._capturer = MacScreenCapturer(
                backend=self.config.capture_backend,
                display_index=self.config.display_index,
                display_id=self.display.display_id if status.displays else None,
                target_size=self.config.target_size,
            )

        if self._controller is None:
            self._controller = MacInputController(
                display=self.display,
                dry_run=self.config.dry_run,
                safety_monitor=self.safety_monitor,
                log_fn=self._log,
            )
        else:
            if self._controller.safety_monitor is None:
                self._controller.safety_monitor = self.safety_monitor

        if status.platform == "darwin":
            if status.screen_recording is False:
                self._log(
                    "[WARN] macOS Screen Recording permission is DENIED. "
                    "Run with --doctor for System Settings instructions."
                )
            if not self.config.dry_run and status.accessibility is False:
                self._log(
                    "[WARN] macOS Accessibility permission is DENIED while --execute is enabled. "
                    "Synthetic input events may be ignored by macOS."
                )
        return status

    def _poll_stdin_line(self) -> Optional[str]:
        """Non-blocking POSIX stdin read via ``select.select`` for mid-session follow-up goals."""
        if sys.platform == "win32":
            return None
        stream = sys.stdin
        if stream is None or stream.closed:
            return None
        try:
            fd = stream.fileno()
        except (AttributeError, OSError, io.UnsupportedOperation, ValueError):
            return None
        try:
            ready, _, _ = select.select([fd], [], [], 0.0)
        except (OSError, ValueError):
            return None
        if not ready:
            return None
        try:
            line = stream.readline()
        except Exception:
            return None
        if not line:
            return None
        return line.strip()

    def _handle_stdin_command(self, timestamp_s: float) -> bool:
        """Process one pending stdin line if available. Returns True if user input arrived."""
        line = self._poll_stdin_line()
        if not line:
            return False
        low = line.lower()
        if low in ("/quit", "/stop", "/exit"):
            self.safety_monitor.trigger_stop("stdin_stop")
            return False
        if low == "/compact":
            self._log("[CMD] Triggering manual 5-section compaction...")
            self.backend.compact()
            return False
        self._log(f"[USER t={timestamp_s:.1f}s] {line}")
        self._notify("on_user_input", line, timestamp_s)
        self._reset_verification(line, follow_up=True)
        self.backend.send_user_input(line, timestamp_s)
        self._pending_user_input = True
        return True

    def _format_telemetry(self, tel: TickTelemetry) -> str:
        parts = [f"[tick {tel.tick:03d} | t={tel.timestamp_s:6.1f}s]", f"mode={tel.mode:<5}"]
        if tel.think:
            short_think = tel.think.replace("\n", " ")[:60]
            parts.append(f"think={short_think!r}")
        if tel.action_text:
            act_str = tel.action_text
            if tel.logical_point is not None:
                act_str += f" @({tel.logical_point[0]:.1f},{tel.logical_point[1]:.1f}pt)"
            if tel.dry_run:
                act_str += " [DRY-RUN]"
            parts.append(f"act={act_str}")
        elif tel.text:
            parts.append(f"text={tel.text.replace(chr(10), ' ')[:80]!r}")
        if tel.guard_status:
            parts.append(f"guard={tel.guard_status}")
        if tel.compacted:
            parts.append("COMPACTED")
        parts.append(f"kv={tel.kv_len}")
        parts.append(f"decode={tel.decode_ms:.1f}ms")
        return " | ".join(parts)

    def _resolve_local_zoom_action(self, action: ActionStep) -> ActionStep:
        """Fallback linear remap if a backend returned raw ``zoom_*click`` without mapping."""
        zmap = {
            ActionType.ZOOM_CLICK.value: ActionType.CLICK.value,
            ActionType.ZOOM_DOUBLE_CLICK.value: ActionType.DOUBLE_CLICK.value,
            ActionType.ZOOM_RIGHT_CLICK.value: ActionType.RIGHT_CLICK.value,
        }
        mapped = zmap.get(action.action_type)
        if mapped is None:
            if action.action_type != ActionType.ZOOM.value:
                self._active_zoom_bbox = None
            return action
        bbox = self._active_zoom_bbox
        self._active_zoom_bbox = None
        if bbox is not None and action.x is not None and action.y is not None:
            gx, gy = map_zoom_to_global(action.x, action.y, bbox, local_scale=1.0)
            params = dict(action.params or {})
            params["mapped_from"] = action.action_type
            params["zoom_bbox"] = [round(v, 6) for v in bbox]
            return ActionStep(
                action_type=mapped,
                width=action.width,
                height=action.height,
                x=gx,
                y=gy,
                params=params,
            )
        return action

    def _crop_for_zoom(
        self,
        bbox: Tuple[float, float, float, float],
        fallback_frame: Any,
    ) -> Any:
        assert self._capturer is not None
        crop_fn = getattr(self._capturer, "crop_last_raw", None)
        if callable(crop_fn):
            return crop_fn(bbox, fallback_image=fallback_frame, target_size=DEFAULT_ZOOM_SIZE)
        raw_img = getattr(self._capturer, "last_raw_image", None)
        src = raw_img if raw_img is not None else fallback_frame
        return crop_norm_bbox(src, bbox, target_size=DEFAULT_ZOOM_SIZE)

    def _reset_verification(self, goal: str, *, follow_up: bool = False) -> None:
        self._unstable_target = None
        self.verifier.reset(goal)
        if isinstance(self._controller, MacInputController):
            if follow_up and self._controller.native_actions is not None:
                self._controller.native_actions.follow_up(goal)
            else:
                self._controller.reset_native_actions()

    def _dispatch(self, action: ActionStep) -> ActionExecutionResult:
        """Keep the final input check inside the controller's confirmation boundary."""
        controller = self._controller
        assert controller is not None
        if controller.dry_run:
            return controller.execute(action)
        if not isinstance(controller, MacInputController):
            reason = self.verifier.block_reason(action)
            if reason:
                return ActionExecutionResult(False, False, action.action_type, error=f"blocked: {reason}")
            return controller.execute(action)
        prior = controller.input_guard

        def check(step: ActionStep) -> Optional[str]:
            return (prior(step) if prior is not None else None) or self.verifier.block_reason(step)

        controller.input_guard = check
        try:
            return controller.execute(action)
        finally:
            controller.input_guard = prior

    def _process_turn(
        self,
        tick_idx: int,
        timestamp_s: float,
        pre_image: Any,
        turn: BackendTurn,
        *,
        interactive_stdin: bool,
        t_start: float,
        t_captured: float,
        t_stepped: float,
        zoom_depth: int = 0,
        zoom_crop: Any = None,
        zoom_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> TickTelemetry:
        assert self._capturer is not None and self._controller is not None
        t_guarded: Optional[float] = None
        logical_pt: Optional[Tuple[float, float]] = None
        guard_status: Optional[str] = None
        guard_res: Optional[BackendGuardResult] = None
        exec_res: Optional[ActionExecutionResult] = None
        dispatched = False
        dry_run_flag = self._controller.dry_run
        followup_zoom_bbox: Optional[Tuple[float, float, float, float]] = None
        followup_ack_id: Optional[int] = None

        if turn.action is not None:
            action = self._resolve_local_zoom_action(turn.action)
            if action is not turn.action:
                turn.action = action
            action_seq = int(turn.action_seq if turn.action_seq is not None else tick_idx + 1)
            if isinstance(self._controller, MacInputController):
                self._controller.note_write_intent(action)
            if action.has_point:
                assert action.x is not None and action.y is not None
                logical_pt = self._controller.display.norm_to_logical_point(action.x, action.y)

            if action.action_type == ActionType.TERMINATE.value:
                self._terminated = True
                guard_status = "terminate"
                dispatched = True
                self.backend.report_action_result(action_seq, timestamp_s, dispatched=True, error=None)
            elif action.action_type == ActionType.REFUSE.value:
                reason = str((action.params or {}).get("reason", "refused"))
                self._terminated = True
                self._refused = reason
                guard_status = "refuse"
                dispatched = False
                self._log(f"[REFUSE] {reason}")
                self.backend.report_action_result(action_seq, timestamp_s, dispatched=False, error=reason)
            elif action.action_type == ActionType.ZOOM.value:
                bbox = action.bbox
                if bbox is None:
                    guard_status = "invalid_zoom_bbox"
                    self.backend.report_action_result(
                        action_seq, timestamp_s, dispatched=False, error="missing_zoom_bbox"
                    )
                elif zoom_depth >= self._max_zoom_depth:
                    guard_status = "zoom_depth_limit"
                    self.backend.report_action_result(
                        action_seq, timestamp_s, dispatched=False, error="zoom_depth_limit"
                    )
                else:
                    self._active_zoom_bbox = bbox
                    guard_status = "zoom_ready"
                    dispatched = True
                    followup_zoom_bbox = bbox
                    followup_ack_id = action_seq
            else:
                # +16.7ms Fresh-Frame Guard window
                if self.config.fresh_frame_delay_s > 0.0:
                    self._sleep(self.config.fresh_frame_delay_s)
                fresh_ts = timestamp_s + self.config.fresh_frame_delay_s
                fresh_image = (
                    self._capturer.capture_frame(target_size=self.config.target_size)
                    if self.config.target_size is not None
                    else self._capturer.capture_frame()
                )
                captured_fresh_at = time.perf_counter()

                if interactive_stdin:
                    self._handle_stdin_command(fresh_ts)
                if self.permission_status is not None and self.permission_status.platform == "darwin":
                    self.safety_monitor.poll_cursor_override()

                pre_block: Optional[str] = None
                note_turn = getattr(self._controller, "note_turn", None)
                if callable(note_turn):
                    note_turn(turn)
                precheck = getattr(self._controller, "pre_dispatch_block_reason", None)
                if callable(precheck):
                    pre_block = precheck(action)
                    if pre_block:
                        self._log(f"[GUARD] holding {action.action_type}: {pre_block}")

                user_override = self.safety_monitor.consume_user_override()
                user_input_pending = bool(
                    self._pending_user_input or user_override or self.safety_monitor.is_stopped or pre_block
                )
                self._pending_user_input = False

                guard_res = self.backend.verify_action(
                    action,
                    action_seq,
                    pre_image,
                    fresh_image,
                    fresh_ts,
                    user_input_pending=user_input_pending,
                )
                t_guarded = time.perf_counter()
                guard_status = guard_res.status
                info = getattr(self.backend, "last_guard_diagnostics", None)
                if isinstance(info, dict) and info.get("action_seq") == action_seq:
                    self.verifier.evidence["guard"] = {
                        **info,
                        "frame_interval_ms": round((captured_fresh_at - t_captured) * 1000, 1),
                    }

                if guard_res.dispatched and not self.safety_monitor.is_stopped:
                    def _execute_with_post_wait_guard(act: ActionStep) -> ActionExecutionResult:
                        # Close any TOCTOU window opened by controller confirm/countdown/dodge/slow-pace.
                        has_hook = hasattr(self._controller, "post_wait_guard")
                        use_guard = (
                            has_hook
                            and not self._controller.dry_run
                            and getattr(self.backend, "target_guard", "pixel") != "off"
                        )
                        if not use_guard:
                            return self._dispatch(act)

                        def _post_wait_check(step_to_run: ActionStep) -> Optional[str]:
                            post_img = (
                                self._capturer.capture_frame(target_size=self.config.target_size)
                                if self.config.target_size is not None
                                else self._capturer.capture_frame()
                            )
                            from skydive.mac.console import target_pixels_changed

                            if target_pixels_changed(step_to_run, fresh_image, post_img):
                                return "target_changed_during_wait"
                            return None

                        prev_hook = getattr(self._controller, "post_wait_guard", None)
                        self._controller.post_wait_guard = _post_wait_check
                        try:
                            return self._dispatch(act)
                        finally:
                            self._controller.post_wait_guard = prev_hook

                    def _report_execution(result: ActionExecutionResult) -> None:
                        error = None if result.dry_run else result.error
                        if (action.action_type in {"click", "double_click"}
                                and sanitize_action_error(error) == "execution_failed"):
                            error = "click_failed"
                        self.backend.report_action_result(
                            action_seq, fresh_ts, dispatched=result.dispatched, error=error,
                        )

                    if (
                        not self._controller.dry_run
                        and self.config.confirm_risky
                        and is_high_risk_action(action)
                    ):
                        approved = bool(self._confirm_callback(action))
                        if not approved:
                            guard_status = "declined_risky"
                            self.backend.report_action_result(
                                action_seq,
                                fresh_ts,
                                dispatched=False,
                                error="user_declined_risky_action",
                            )
                        else:
                            # Fail-closed target pixel re-verify after confirmation wait.
                            post_confirm_changed = False
                            if getattr(self.backend, "target_guard", "pixel") != "off":
                                try:
                                    post_img = (
                                        self._capturer.capture_frame(target_size=self.config.target_size)
                                        if self.config.target_size is not None
                                        else self._capturer.capture_frame()
                                    )
                                    from skydive.mac.console import target_pixels_changed

                                    if target_pixels_changed(action, fresh_image, post_img):
                                        post_confirm_changed = True
                                except Exception as exc:
                                    self._log(f"[GUARD] fail-closed post-confirm check error: {exc!r}")
                                    post_confirm_changed = True
                            if post_confirm_changed:
                                guard_status = "rejected_target_changed"
                                self.backend.report_action_result(
                                    action_seq,
                                    fresh_ts,
                                    dispatched=False,
                                    error="target_changed_during_confirm",
                                )
                            else:
                                exec_res = _execute_with_post_wait_guard(action)
                                dispatched = exec_res.dispatched
                                logical_pt = exec_res.logical_point or logical_pt
                                if not exec_res.dispatched and exec_res.error and "target_changed" in exec_res.error:
                                    guard_status = "rejected_target_changed"
                                _report_execution(exec_res)
                    else:
                        exec_res = _execute_with_post_wait_guard(action)
                        dispatched = exec_res.dispatched
                        logical_pt = exec_res.logical_point or logical_pt
                        if not exec_res.dispatched and exec_res.error and "target_changed" in exec_res.error:
                            guard_status = "rejected_target_changed"
                        _report_execution(exec_res)
                else:
                    self.backend.report_action_result(
                        action_seq,
                        fresh_ts,
                        dispatched=False,
                        error=None if dry_run_flag else guard_res.status,
                    )

                if not dry_run_flag and not (exec_res and exec_res.dry_run):
                    error = exec_res.error if exec_res else None
                    if action.has_point and guard_status in {
                        AckStatus.REJECTED_TARGET_CHANGED.value, "blocked: local_target_changed",
                        "rejected_target_changed",
                    }:
                        # A previously rejected action is never retried. Its region
                        # is only used to choose a better next observation.
                        self._unstable_target = action
                    if exec_res and getattr(exec_res, "native", None):
                        self.verifier.evidence["native"] = dict(exec_res.native)
                        if dispatched and exec_res.native.get("spotlight_query") is True:
                            # Only the screen-wide keyboard target matters here. Do not retain
                            # the query or the coordinates of a compound click-and-type.
                            self._unstable_target = ActionStep(action_type=ActionType.TYPE.value)
                    self.verifier.completed(action, action_seq, dispatched, error)
                    if self.verifier.evidence.get("blocked"):
                        guard_status = "blocked: " + self.verifier.evidence["blocked"]
                        if self.verifier.holds >= 3:
                            self.safety_monitor.trigger_stop("input_unverified")

        elif turn.mode == "act":
            # Cut off or unparseable: nothing ran. The session already told the model; tell the user.
            guard_status = AckStatus.REJECTED_INVALID_ACTION.value
            self._log(f"[GUARD] action not executed ({turn.stop_reason}): {turn.action_text or turn.raw_text}")

        tel = TickTelemetry(
            tick=tick_idx,
            timestamp_s=turn.timestamp_s,
            mode=turn.mode,
            stop_reason=turn.stop_reason,
            think=turn.think,
            text=turn.text,
            action_text=turn.action_text,
            logical_point=logical_pt,
            guard_status=guard_status,
            dispatched=dispatched,
            dry_run=dry_run_flag,
            kv_len=turn.kv_len,
            decode_ms=turn.decode_ms,
            compacted=turn.compacted,
            next_wait_sec=turn.next_wait_sec,
        )
        self._log(self._format_telemetry(tel))
        if self.observers:
            t_end = time.perf_counter()
            timings = {
                "capture_ms": (t_captured - t_start) * 1000.0,
                "step_ms": (t_stepped - t_captured) * 1000.0,
                "total_ms": (t_end - t_start) * 1000.0,
            }
            if t_guarded is not None:
                timings["guard_ms"] = (t_guarded - t_stepped) * 1000.0
                timings["dispatch_ms"] = (t_end - t_guarded) * 1000.0
            self._notify(
                "on_tick",
                TickEvent(
                    telemetry=tel,
                    frame=pre_image,
                    turn=turn,
                    display=self._controller.display,
                    guard=guard_res,
                    execution=exec_res,
                    timings_ms=timings,
                    zoom_crop=zoom_crop,
                    zoom_bbox=zoom_bbox,
                    verification=dict(self.verifier.evidence),
                ),
            )

        if followup_zoom_bbox is not None and not self.safety_monitor.is_stopped:
            try:
                t_z0 = time.perf_counter()
                crop_img = self._crop_for_zoom(followup_zoom_bbox, pre_image)
                t_zcap = time.perf_counter()
                zoom_ts = float(timestamp_s) + 0.01
                z_turn = self.backend.step_zoom(
                    followup_zoom_bbox,
                    crop_img,
                    zoom_ts,
                    ack_id=followup_ack_id,
                    **self._token_kwargs(self.backend.step_zoom),
                )
                t_zstep = time.perf_counter()
                # The full-frame observation already belongs to the zoom request's record.
                self.verifier.evidence = {}
                return self._process_turn(
                    tick_idx,
                    zoom_ts,
                    pre_image,
                    z_turn,
                    interactive_stdin=interactive_stdin,
                    t_start=t_z0,
                    t_captured=t_zcap,
                    t_stepped=t_zstep,
                    zoom_depth=zoom_depth + 1,
                    zoom_crop=crop_img,
                    zoom_bbox=tuple(float(v) for v in followup_zoom_bbox),
                )
            except NotImplementedError as exc:
                self._log(f"[WARN] zoom crop ignored (backend does not support step_zoom): {exc}")
                self._active_zoom_bbox = None
            except Exception as exc:
                self._log(f"[WARN] zoom crop failed: {exc}")
                self._active_zoom_bbox = None

        return tel

    def _settle_interrupted(self) -> bool:
        """Check for takeover without consuming the override needed by the dispatch guard."""
        hold_reason = getattr(self.safety_monitor, "hold_reason", None)
        return bool(
            self.safety_monitor.is_stopped or self._pending_user_input
            or getattr(self, "inbox", None) or getattr(self.safety_monitor, "user_override_detected", False)
            or (callable(hold_reason) and hold_reason())
            or (self._controller is not None and self._controller.dry_run)
        )

    def run_tick(
        self,
        tick_idx: int,
        timestamp_s: float,
        *,
        interactive_stdin: bool = False,
        force_keyframe: bool = False,
    ) -> TickTelemetry:
        """Execute a single capture -> infer -> (optional zoom foveation) -> (+16.7ms guard -> execute) tick."""
        assert self._capturer is not None and self._controller is not None

        if interactive_stdin:
            self._handle_stdin_command(timestamp_s)

        if self.permission_status is not None and self.permission_status.platform == "darwin":
            self.safety_monitor.poll_cursor_override()

        t_start = time.perf_counter()
        if self._controller.dry_run:
            self.verifier.evidence = {}
        elif self.verifier.prepare(self.backend, timestamp_s):
            force_keyframe = True
        capture_options = {"target_size": self.config.target_size} if self.config.target_size else {}
        pre_image = self._capturer.capture_frame(**capture_options)
        previous, self._unstable_target = self._unstable_target, None
        if previous is not None and not self._controller.dry_run:
            from skydive.mac.console import target_pixels_changed

            spotlight = previous.action_type == ActionType.TYPE.value
            # A caret can stay steady for several frames before Spotlight opens its results.
            # Wait at least 450 ms, then stop after a quiet frame following a screen change.
            changed = False
            for sample in range(1, 6 if spotlight else 3):
                if self._settle_interrupted():
                    break
                self._sleep(.15 if spotlight else .06)
                if spotlight and interactive_stdin and not self.safety_monitor.is_stopped:
                    self._handle_stdin_command(timestamp_s)
                if self._settle_interrupted():
                    break
                latest = self._capturer.capture_frame(**capture_options)
                stable = not target_pixels_changed(previous, pre_image, latest)
                changed |= not stable
                pre_image = latest
                self.verifier.evidence.update(settle_samples=sample, target_stable=stable)
                if stable and (not spotlight or (sample >= 3 and changed)):
                    break
            force_keyframe = True
            self.verifier.evidence["force_keyframe"] = True
        t_captured = time.perf_counter()
        turn: BackendTurn = self.backend.step_frame(
            pre_image,
            timestamp_s,
            force_keyframe=force_keyframe,
            **self._token_kwargs(self.backend.step_frame),
        )
        t_stepped = time.perf_counter()
        return self._process_turn(
            tick_idx,
            timestamp_s,
            pre_image,
            turn,
            interactive_stdin=interactive_stdin,
            t_start=t_start,
            t_captured=t_captured,
            t_stepped=t_stepped,
            zoom_depth=0,
        )

    def compute_sleep_interval(self, tel: TickTelemetry) -> float:
        """Compute adaptive inter-tick sleep honoring ``<|wait|>`` backoff and ``<|sleep|>`` hibernation.

        - ``mode == "sleep"`` -> ``float("inf")`` (0-FPS hibernation; NEVER falls through to ``1/fps``).
        - ``mode == "say"`` with ``stop_reason == "closed_block"`` -> ``0.0`` so zero-delay
          ``<|/say|><|sleep|>`` or ``<|/say|><think><|act|>`` continuation runs immediately.
        - ``mode == "wait"`` -> clamped backoff in ``[1/fps, max_wait_s]``.
        - Other active ticks -> ``1/fps``.
        """
        if tel.mode == "sleep":
            return float("inf")
        if tel.mode == "say" and tel.stop_reason == "closed_block":
            return 0.0
        min_period = 1.0 / max(float(self.config.fps), 1e-3)
        max_wait = max(min_period, float(self.config.max_wait_s))
        if tel.mode == "wait" and tel.next_wait_sec > 0.0:
            return min(max(float(tel.next_wait_sec), min_period), max_wait)
        return min_period

    def _wait_for_wake(self, *, interactive_stdin: bool) -> bool:
        """Block at 0 FPS / 0 LLM calls while sleeping until new user input arrives or stop is triggered."""
        while not self.safety_monitor.is_stopped:
            if interactive_stdin:
                now_ts = max(0.0, self._clock() - self._run_t0)
                if self._handle_stdin_command(now_ts):
                    return True
            self._sleep(0.05)
        return False

    def run(
        self,
        goal: str,
        *,
        max_ticks: int = 0,
        interactive_stdin: bool = True,
        hibernate_on_sleep: bool = False,
        verification_goal: Optional[str] = None,
    ) -> List[TickTelemetry]:
        """Run the real-time macOS desktop agent loop until completion, ``max_ticks``, or stop.

        When the model emits ``<|sleep|>``:
        - ``hibernate_on_sleep=False`` (default single-shot CLI): ends cleanly with ``end_reason="sleep"``.
        - ``hibernate_on_sleep=True`` (resident console): stops capturing frames & decoding completely
          (0 FPS / 0 LLM calls) until a follow-up user prompt wakes the session or stop is requested.
        """
        self._terminated = False
        self._refused = None
        self._sleeping = False
        self._active_zoom_bbox = None
        self._pending_user_input = False
        self._reset_verification(goal if verification_goal is None else verification_goal)
        self._preflight()

        self.backend.connect(
            goal=goal,
            mode=self.config.mode,
            screen_info=self.display.to_dict(),
            reasoning_effort=self.config.reasoning_effort,
        )

        if self.config.enable_global_hotkey_monitor:
            self.safety_monitor.start_global_monitor()

        exec_label = "DRY-RUN" if (self._controller is None or self._controller.dry_run) else "EXECUTE"
        self._log(
            f"SkyDuplex Mac Client [{exec_label}] | backend={self.config.backend} | "
            f"display={self.display.width_pt:.0f}x{self.display.height_pt:.0f}pt "
            f"(scale={self.display.scale_factor:g}x) | fps={self.config.fps:g}"
        )
        self._log(f"Goal: {goal}")
        self._log("Safety: press Esc+Esc within 1s or Ctrl+C to stop; move mouse >48pt to override.")

        history: List[TickTelemetry] = []
        t0 = self._clock()
        self._run_t0 = t0
        tick_idx = 0
        wake_force_keyframe = False
        end_reason = "max_ticks"
        self._notify("on_session_start", self, goal)

        try:
            while max_ticks <= 0 or tick_idx < max_ticks:
                if self.safety_monitor.is_stopped:
                    self._log(f"Stopped by HumanSafetyMonitor ({self.safety_monitor.stop_reason}).")
                    end_reason = f"stopped: {self.safety_monitor.stop_reason}"
                    break

                now_ts = max(0.0, self._clock() - t0)
                tel = self.run_tick(
                    tick_idx,
                    now_ts,
                    interactive_stdin=interactive_stdin,
                    force_keyframe=wake_force_keyframe,
                )
                wake_force_keyframe = False
                history.append(tel)
                tick_idx += 1

                if self._terminated:
                    if self._refused is not None:
                        self._log(f"Agent refused the task ({self._refused}) — ending session.")
                        end_reason = "refuse"
                    else:
                        self._log("Agent emitted terminate() — ending session.")
                        end_reason = "terminate"
                    break
                if self.safety_monitor.is_stopped:
                    self._log(f"Stopped by HumanSafetyMonitor ({self.safety_monitor.stop_reason}).")
                    end_reason = f"stopped: {self.safety_monitor.stop_reason}"
                    break

                if tel.mode == "sleep":
                    self._sleeping = True
                    self._notify("on_sleep", tel)
                    if not hibernate_on_sleep:
                        self._log("Agent emitted <|sleep|> — task complete, ending session.")
                        end_reason = "sleep"
                        break
                    if max_ticks > 0 and tick_idx >= max_ticks:
                        end_reason = "sleep"
                        break
                    self._log("Agent emitted <|sleep|> — hibernating at 0 FPS until new user input.")
                    woke = self._wait_for_wake(interactive_stdin=interactive_stdin)
                    self._sleeping = False
                    if not woke or self.safety_monitor.is_stopped:
                        if self.safety_monitor.is_stopped:
                            self._log(f"Stopped by HumanSafetyMonitor ({self.safety_monitor.stop_reason}).")
                            end_reason = f"stopped: {self.safety_monitor.stop_reason}"
                        else:
                            end_reason = "sleep"
                        break
                    self._notify("on_wake")
                    wake_force_keyframe = True
                    continue

                if max_ticks > 0 and tick_idx >= max_ticks:
                    break

                wait_s = self.compute_sleep_interval(tel)
                if wait_s > 0.0:
                    self._sleep(wait_s)
        except KeyboardInterrupt:
            self._log("Stopped by Ctrl+C.")
            end_reason = "ctrl_c"
        except BaseException as exc:
            end_reason = f"error: {exc!r}"
            raise
        finally:
            self._sleeping = False
            self._notify("on_session_end", history, end_reason)
            self.safety_monitor.stop_global_monitor()
            if self._capturer is not None and hasattr(self._capturer, "close"):
                try:
                    self._capturer.close()
                except Exception:
                    pass
            try:
                self.backend.close()
            except Exception:
                pass

        return history


def build_mac_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``python -m skydive.mac.client`` / ``skyduplex mac``."""
    parser = argparse.ArgumentParser(
        prog="skyduplex-mac",
        description="Unified lightweight macOS desktop client for SkyDuplex (WS / GGUF / Ollama / Local).",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        default=False,
        help="Check macOS TCC permissions, Retina displays, and available capture/input backends.",
    )
    parser.add_argument(
        "--prompt-permissions",
        action="store_true",
        default=False,
        help="With --doctor, prompt macOS TCC permission dialogs where supported.",
    )
    parser.add_argument(
        "--backend",
        choices=("ws", "gguf", "ollama", "local", "llamacpp"),
        default="ws",
        help=(
            "Inference backend: 'ws' (remote GPU), 'gguf' (local llama-server), 'ollama', 'local' (PyTorch/MPS), "
            "or 'llamacpp' (in-process llama.cpp C API with --gguf/--mmproj; native token stream)."
        ),
    )
    parser.add_argument("--goal", default=None, help="Initial user goal for the desktop agent.")
    parser.add_argument("--mode", choices=("gui", "video"), default="gui", help="Session mode.")
    parser.add_argument("--fps", type=float, default=2.0, help="Base capture FPS (default: 2.0).")
    parser.add_argument("--max-wait", type=float, default=5.0, help="Max adaptive <|wait|> sleep seconds.")
    parser.add_argument("--max-ticks", type=int, default=0, help="Optional max ticks (0 = run until stopped).")
    parser.add_argument("--display", type=int, default=0, help="Zero-based display index (default: 0 = main).")
    parser.add_argument(
        "--capture-backend",
        choices=("auto", "screencapturekit", "screencapture", "mss"),
        default="auto",
        help="Screen capture backend (default: auto).",
    )
    parser.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default=None, help="Reasoning effort.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--execute", action="store_true", default=False, help="Opt in to live OS mouse/keyboard dispatch.")
    parser.add_argument("--no-confirm-risky", action="store_true", default=False, help="Skip confirmation prompt on high-risk hotkeys.")
    parser.add_argument("--no-stdin", action="store_true", default=False, help="Disable interactive stdin goal injection.")

    # WebSocket options
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8765/ws", help="Remote skyduplex serve WebSocket URL.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key for WebSocket auth.")

    # GGUF / Ollama options
    parser.add_argument("--llama-url", default=None, help="External llama-server (or Ollama) base URL.")
    parser.add_argument("--gguf", default=None, help="Local GGUF model path (auto-launches llama-server if --llama-url omitted).")
    parser.add_argument("--mmproj", default=None, help="Local mmproj GGUF vision projector path.")
    parser.add_argument("--ollama-model", default="skyduplex", help="Ollama model name (for --backend ollama).")
    parser.add_argument("--ctx-size", type=int, default=16384, help="GGUF/Ollama context window (default: 16384).")
    parser.add_argument("--ngl", type=int, default=-1, help="Number of GPU layers for llama-server Metal offload.")

    # Local PyTorch/MPS options
    parser.add_argument("--model", default=None, help="HF repo ID or local checkpoint dir (for --backend local).")
    parser.add_argument("--base-model", default=None, help="Optional base model for --backend local.")
    parser.add_argument("--device", default="auto", help="Torch device for --backend local.")
    parser.add_argument("--dtype", default="auto", help="Torch dtype for --backend local.")

    # Visualization / recording (all off by default)
    parser.add_argument("--viz", action="store_true", default=False, help="Live click-through overlay + HUD (excluded from the model's screen capture).")
    parser.add_argument("--viz-hud-display", type=int, default=None, help="Display index for the HUD panel (default: same as --display).")
    parser.add_argument("--record", default=None, metavar="DIR", help="Record frames, model output and actions per tick into DIR (+ replay.html).")
    parser.add_argument("--replay", default=None, metavar="RUN_DIR", help="Build RUN_DIR/replay.html from a recording and exit.")
    parser.add_argument("--open", action="store_true", default=False, help="With --replay: open the replay in the browser.")
    parser.add_argument("--embed-frames", action="store_true", default=False, help="With --replay: inline frames into one portable HTML file.")

    # Resident console (see skydive.mac.console)
    parser.add_argument("--console", action="store_true", default=False, help="Resident console window: type goals / live input, pause, stop, dry-run/execute toggle.")
    parser.add_argument("--console-display", type=int, default=None, help="Display index for the console (default: a display other than --display).")
    parser.add_argument("--allow-console-on-target", action="store_true", default=False, help="Allow Execute mode when the console must share the agent's display.")
    parser.add_argument("--runs-dir", default="~/skyduplex-runs/console", help="Console: parent dir for per-task recordings.")
    parser.add_argument(
        "--ui",
        choices=("auto", "split", "overlay"),
        default="auto",
        help="Console layout. split: console window with the full timeline on another display. "
        "overlay: single screen, Skydive-style (actions drawn on the page, floating input bar, "
        "status capsule and toasts top-right). auto (default): split when another display exists, "
        "else overlay.",
    )
    parser.add_argument("--lang", choices=("auto", "zh", "en"), default="auto", help="Console UI language (auto: follow the macOS preferred language).")
    parser.add_argument("--setup", action="store_true", default=False, help="Console: open the settings window first (saved to ~/.config/skyduplex/console.json), then launch.")
    parser.add_argument("--dock-icon", action="store_true", default=False, help="Console: also show a Dock icon (the menu-bar icon is always there).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_mac_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.doctor:
        status = check_macos_permissions(prompt=bool(args.prompt_permissions))
        print(format_doctor_report(status))
        return 0

    if args.replay:
        from skydive.mac.recorder import build_replay, open_in_browser

        out = build_replay(args.replay, embed_frames=bool(args.embed_frames))
        print(out)
        if args.open:
            open_in_browser(out)
        return 0

    if args.console:
        import os

        from skydive.mac.console import run_console
        from skydive.mac.console_config import (
            ENV_PREFER,
            config_exists,
            effective,
            explicit_dests,
            load_config,
            merge_into_args,
            needs_setup,
            normalise,
        )

        raw = list(argv) if argv is not None else sys.argv[1:]
        explicit = explicit_dests(parser, raw)
        prefer = os.environ.pop(ENV_PREFER, "") == "1"  # set by "Restart now" in the settings window
        saved = load_config() if config_exists() else {}
        if args.setup or needs_setup(explicit, config_exists()):
            from skydive.mac.console_settings import run_setup

            chosen = run_setup(effective(args, normalise(saved), explicit), lang=args.lang if "lang" in explicit else saved.get("lang"))
            if chosen is None:
                return 0
            saved, prefer = chosen, True
        taken = merge_into_args(args, saved, explicit, prefer_config=prefer)
        backend_explicit = "backend" in explicit or "backend" in taken
        if not args.setup:
            # model files missing / unreadable: open the settings window instead of failing
            from skydive.mac.console_health import model_items

            eff = {"backend": args.backend if backend_explicit else ("gguf" if args.llama_url and not (args.gguf and args.mmproj) else "llamacpp"),
                   "gguf": args.gguf or "", "mmproj": args.mmproj or "", "llama_url": args.llama_url or "", "model": args.model or ""}
            bad = [i for i in model_items(eff) if i.ok is False]
            if bad:
                print("[console] " + "; ".join(f"{i.label}: {i.detail}" for i in bad) + " -> opening the settings window", flush=True)
                from skydive.mac.console_settings import run_setup

                chosen = run_setup({**normalise(saved), **{k: v for k, v in eff.items() if v}}, lang=args.lang if "lang" in explicit else saved.get("lang"))
                if chosen is None:
                    return 0
                taken = merge_into_args(args, chosen, explicit, prefer_config=True)
                backend_explicit = True
        return run_console(args, backend_explicit=backend_explicit)

    if not args.goal:
        parser.error("--goal is required unless --doctor, --replay or --console is specified.")

    cfg = MacClientConfig(
        backend=args.backend,
        mode=args.mode,
        fps=args.fps,
        max_wait_s=args.max_wait,
        capture_backend=args.capture_backend,
        display_index=args.display,
        dry_run=not bool(args.execute),
        confirm_risky=not bool(args.no_confirm_risky),
        reasoning_effort=args.effort,
        temperature=args.temperature,
        ws_url=args.ws_url,
        api_key=args.api_key,
        gguf_provider="ollama" if args.backend == "ollama" else "llama_cpp",
        llama_url=args.llama_url,
        gguf_path=args.gguf,
        mmproj_path=args.mmproj,
        ollama_model=args.ollama_model,
        ctx_size=args.ctx_size,
        n_gpu_layers=args.ngl,
        model_path=args.model,
        base_model=args.base_model,
        device=args.device,
        dtype=args.dtype,
    )
    observers: List[Any] = []
    if args.record:
        from skydive.mac.recorder import SessionRecorder

        observers.append(SessionRecorder(args.record, log_fn=_default_log))
    agent = MacDesktopAgent(cfg, observers=observers)
    if args.viz:
        from skydive.mac.visualizer import run_with_overlay

        return run_with_overlay(
            agent,
            args.goal,
            max_ticks=args.max_ticks,
            interactive_stdin=not bool(args.no_stdin),
            hud_display_index=args.viz_hud_display,
        )
    agent.run(
        goal=args.goal,
        max_ticks=args.max_ticks,
        interactive_stdin=not bool(args.no_stdin),
    )
    return 0


__all__ = [
    "MacClientConfig",
    "MacDesktopAgent",
    "TickEvent",
    "TickTelemetry",
    "build_mac_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
