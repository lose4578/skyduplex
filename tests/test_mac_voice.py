"""Push-to-talk voice input (skydive.mac.voice) and its console wiring -- all headless.

The agent must stay held from the hotkey press until the transcript is queued (or the attempt
failed / was cancelled), driven by events only; a failing speech service must hand the whole
recording to the fallback.
"""

from __future__ import annotations

import asyncio
import math
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest

from skydive.mac import i18n
from skydive.mac import voice as V
from skydive.mac.console import ConsoleCore, DispatchGate
from skydive.mac.console_hotkeys import FLAG_ALT, FLAG_CTRL, GlobalHotkeys
from skydive.mac.input_control import MACOS_KEYCODES

SPACE = MACOS_KEYCODES["space"]


@pytest.fixture
def zh() -> Iterator[None]:
    prev = i18n.get_lang()
    i18n.set_lang("zh")
    yield
    i18n.set_lang(prev)


# ---------------------------------------------------------------------------
# DispatchGate / ConsoleCore: the "dictating" hold
# ---------------------------------------------------------------------------


def test_dictating_pauses_and_wins_the_reason() -> None:
    g = DispatchGate()
    g.set_composing(True)
    g.set_dictating(True)
    assert g.paused and g.reason == "dictating" and g.dictating
    g.set_dictating(False)
    assert g.paused and g.reason == "composing"
    g.set_composing(False)
    assert not g.paused and g.reason is None


def test_composing_can_be_cleared_while_dictating() -> None:
    """Regression: ConsoleCore.set_composing compared against gate.reason, which reads
    "dictating" during voice input, so a composing pause could never be cleared then."""
    g = DispatchGate()
    fake = SimpleNamespace(gate=g)
    ConsoleCore.set_composing(fake, True)  # type: ignore[arg-type]
    g.set_dictating(True)
    ConsoleCore.set_composing(fake, False)  # type: ignore[arg-type]
    assert not g.composing
    g.set_dictating(False)
    assert not g.paused


def test_set_dictating_off_rebaselines_mouse_monitor() -> None:
    calls: List[bool] = []
    fake = SimpleNamespace(gate=DispatchGate(), safety_monitor=SimpleNamespace(rebaseline=lambda dispatching: calls.append(dispatching)),
                           controller=SimpleNamespace(dry_run=False))
    ConsoleCore.set_dictating(fake, True)  # type: ignore[arg-type]
    assert fake.gate.paused and calls == []
    ConsoleCore.set_dictating(fake, False)  # type: ignore[arg-type]
    assert not fake.gate.paused and calls == [True]


def test_gate_sleep_holds_while_dictating_and_releases_on_the_event() -> None:
    g = DispatchGate()
    g.set_dictating(True)
    done = threading.Event()
    threading.Thread(target=lambda: (g.sleep(0.0, abort=lambda: False), done.set()), daemon=True).start()
    assert not done.wait(0.3)  # no timer lets the agent go on
    g.set_dictating(False)
    assert done.wait(1.0)


# ---------------------------------------------------------------------------
# Global hotkeys: push-to-talk routing
# ---------------------------------------------------------------------------


def _hk(**holds: Tuple[Callable[[], None], Callable[[], None]]) -> GlobalHotkeys:
    hk = GlobalHotkeys(log_fn=lambda _m: None)
    hk.mode = "tap"  # do not install a real event tap
    return hk


def test_hold_hotkey_press_repeat_and_release_by_keycode() -> None:
    ev: List[str] = []
    hk = _hk()
    assert hk.set({}, {"ctrl+alt+space": (lambda: ev.append("down"), lambda: ev.append("up"))}) == []
    consume, cb = hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT)
    assert consume and cb is not None
    cb()
    # auto-repeat while held: swallowed, no second press
    assert hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT, autorepeat=True) == (True, None)
    assert hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT) == (True, None)
    # modifiers already let go: the key-up still releases
    consume, cb = hk.route("up", SPACE, 0)
    assert consume and cb is not None
    cb()
    assert ev == ["down", "up"]
    # a plain Space key-up afterwards is not ours
    assert hk.route("up", SPACE, 0) == (False, None)
    assert hk.route("down", SPACE, 0) == (False, None)


def test_hold_auto_repeat_without_a_press_is_ignored() -> None:
    ev: List[str] = []
    hk = _hk()
    hk.set({}, {"ctrl+alt+space": (lambda: ev.append("down"), lambda: ev.append("up"))})
    assert hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT, autorepeat=True) == (True, None)
    assert hk.route("up", SPACE, FLAG_CTRL | FLAG_ALT) == (False, None)
    assert ev == []


def test_plain_bindings_still_fire_and_bad_specs_reported() -> None:
    ev: List[str] = []
    hk = _hk()
    bad = hk.set({"alt+space": lambda: ev.append("focus")}, {"nonsense": (lambda: None, lambda: None)})
    assert bad == ["nonsense"]
    assert hk._dispatch(SPACE, FLAG_ALT) is True
    assert ev == ["focus"]


def test_unbinding_or_closing_while_held_fires_release() -> None:
    ev: List[str] = []
    hk = _hk()
    hk.set({}, {"ctrl+alt+space": (lambda: ev.append("down"), lambda: ev.append("up"))})
    _c, cb = hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT)
    cb()  # type: ignore[misc]
    hk.set({}, {})  # voice hotkey turned off mid-press
    assert ev == ["down", "up"]
    _c, cb = GlobalHotkeys.route(hk, "down", SPACE, FLAG_CTRL | FLAG_ALT)
    assert cb is None  # unbound now
    hk.set({}, {"ctrl+alt+space": (lambda: ev.append("down2"), lambda: ev.append("up2"))})
    _c, cb = hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT)
    cb()  # type: ignore[misc]
    hk.mode = "off"
    hk.close()  # e.g. the tap died: the pending release must not be lost
    assert ev[-2:] == ["down2", "up2"]


# ---------------------------------------------------------------------------
# Audio plumbing
# ---------------------------------------------------------------------------


def test_audio_tape_replays_then_follows_live() -> None:
    tape = V.AudioTape()
    tape.append(b"a")
    tape.append(b"b")
    first = tape.reader()
    assert next(first) == b"a"
    got: List[bytes] = []
    t = threading.Thread(target=lambda: got.extend(first), daemon=True)
    t.start()
    tape.append(b"c")
    tape.close()
    tape.append(b"late")  # ignored after close
    t.join(1.0)
    assert got == [b"b", b"c"]
    assert list(tape.reader()) == [b"a", b"b", b"c"]  # a fallback gets everything
    assert tape.nbytes() == 3


def test_resampler_48k_to_16k_keeps_pitch_and_length() -> None:
    np = pytest.importorskip("numpy")
    sr, f = 48000, 440.0
    x = 0.5 * np.sin(2 * math.pi * f * np.arange(sr) / sr).astype(np.float32)
    rs = V.Resampler(sr)
    out = b""
    i = 0
    rng = np.random.default_rng(0)
    while i < len(x):  # odd buffer sizes, like CoreAudio's
        n = int(rng.integers(100, 2100))
        out += rs.process(x[i: i + n])
        i += n
    y = np.frombuffer(out, dtype="<i2").astype(np.float32) / 32767.0
    assert abs(len(y) - 16000) <= 4
    crossings = np.sum((y[:-1] < 0) & (y[1:] >= 0))
    assert abs(crossings - 440) <= 2
    assert 0.3 < float(np.max(np.abs(y[100:-100]))) <= 0.51
    # no clicks at buffer seams: sample-to-sample steps stay those of a 440 Hz sine
    assert float(np.max(np.abs(np.diff(y)))) < 0.5 * 2 * math.pi * f / 16000 * 1.3


def test_resampler_passthrough_at_16k() -> None:
    np = pytest.importorskip("numpy")
    x = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    rs = V.Resampler(16000)
    y = np.frombuffer(rs.process(x[:700]) + rs.process(x[700:]), dtype="<i2")
    assert abs(len(y) - 1600) <= 1
    assert np.allclose(y / 32767.0, x[: len(y)], atol=2e-4)


def test_framer_chunks_100ms() -> None:
    fr = V.Framer()
    assert fr.push(b"x" * 3000) == []
    out = fr.push(b"y" * 3500)
    assert [len(c) for c in out] == [3200, 3200] and fr.flush() == [b"y" * 100]
    assert fr.flush() == []


# ---------------------------------------------------------------------------
# VoiceInput state machine (fake mic / providers; main thread simulated by a queue)
# ---------------------------------------------------------------------------


class Loop:
    """The AppKit main thread: ``post`` queues, ``pump`` runs."""

    def __init__(self) -> None:
        self.q: "queue.Queue[Callable[[], None]]" = queue.Queue()

    def post(self, fn: Callable[[], None]) -> None:
        self.q.put(fn)

    def pump(self, until: Callable[[], bool], timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while not until():
            try:
                self.q.get(timeout=max(0.0, deadline - time.monotonic()))()
            except queue.Empty:
                raise AssertionError("condition not reached")


class FakeMic:
    def __init__(self, cb: Callable[[bytes], None], fail: Optional[Exception] = None) -> None:
        self.cb, self.fail = cb, fail
        self.started = self.stopped = False

    def start(self) -> None:
        if self.fail is not None:
            raise self.fail
        self.started = True

    def stop(self) -> None:
        self.stopped = True


class FakeProvider:
    def __init__(self, name: str, result: Any = "打开浏览器", partials: Tuple[str, ...] = ("打开",),
                 gate: Optional[threading.Event] = None) -> None:
        self.name = name
        self.result = result
        self.partials = partials
        self.gate = gate
        self.audio: List[bytes] = []

    def transcribe(self, chunks: Iterator[bytes], on_partial: Callable[[str], None]) -> str:
        for c in chunks:
            self.audio.append(c)
            for p in self.partials:
                on_partial(p)
        if self.gate is not None:
            self.gate.wait(2.0)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Sink:
    def __init__(self, events: List[Tuple[str, Any]]) -> None:
        self.events = events

    def on_voice_state(self, state: str, text: str) -> None:
        self.events.append(("state", (state, text)))

    def on_voice_final(self, text: str) -> None:
        self.events.append(("final", text))

    def on_voice_error(self, message: str) -> None:
        self.events.append(("error", message))


def _voice(providers: List[Any], *, mic_fail: Optional[Exception] = None, timeout_s: float = 30.0) -> Tuple[V.VoiceInput, Loop, List[Tuple[str, Any]], Dict[str, Any]]:
    loop = Loop()
    events: List[Tuple[str, Any]] = []
    box: Dict[str, Any] = {}

    def mic_factory(cb: Callable[[bytes], None]) -> FakeMic:
        box["mic"] = FakeMic(cb, mic_fail)
        return box["mic"]

    vi = V.VoiceInput(providers=lambda: providers, sink=Sink(events), set_hold=lambda on: events.append(("hold", on)),
                      post=loop.post, mic_factory=mic_factory, log=lambda _m: None, recognize_timeout_s=timeout_s)
    return vi, loop, events, box


def _kinds(events: List[Tuple[str, Any]]) -> List[str]:
    return [k for k, _ in events if k != "state"]


def test_press_holds_at_once_and_final_is_sent_before_the_hold_clears() -> None:
    p = FakeProvider("dashscope")
    vi, loop, events, box = _voice([p])
    vi.press()
    assert events[:2] == [("hold", True), ("state", ("listening", ""))]
    assert vi.state == "listening" and box["mic"].started
    box["mic"].cb(b"\x01" * 3200)
    loop.pump(lambda: vi.text == "打开")  # live partial while speaking
    vi.release()
    assert box["mic"].stopped and vi.state == "recognizing"
    loop.pump(lambda: vi.state == "idle")
    assert _kinds(events) == ["hold", "final", "hold"]
    assert ("final", "打开浏览器") in events and events[-1] == ("hold", False)


def test_failing_service_hands_the_whole_recording_to_the_fallback() -> None:
    bad = FakeProvider("dashscope", result=RuntimeError("Handshake status 401 Unauthorized -+-+- {'x-request-id': 'abc'}"))
    good = FakeProvider("gemini", result="搜索天气")
    vi, loop, events, box = _voice([bad, good])
    vi.press()
    for b in (b"a" * 3200, b"b" * 3200, b"c" * 3200):
        box["mic"].cb(b)
    vi.release()
    loop.pump(lambda: vi.state == "idle")
    assert bad.audio == good.audio == [b"a" * 3200, b"b" * 3200, b"c" * 3200]
    assert ("final", "搜索天气") in events and not any(k == "error" for k, _ in events)
    assert events[-1] == ("hold", False)


def test_all_services_failing_reports_one_short_error_and_releases() -> None:
    vi, loop, events, box = _voice([FakeProvider("dashscope", result=RuntimeError("Handshake status 401 Unauthorized -+-+- {'h': 1}")),
                                    FakeProvider("gemini", result=TimeoutError())])
    vi.press()
    box["mic"].cb(b"a" * 3200)
    vi.release()
    loop.pump(lambda: vi.state == "idle")
    err = [m for k, m in events if k == "error"]
    assert err == ["Voice input failed — dashscope: Handshake status 401 Unauthorized; gemini: TimeoutError"]
    assert not any(k == "final" for k, _ in events) and events[-1] == ("hold", False)


@pytest.mark.parametrize("audio,msg", [(b"a" * 6400, "Voice input: no speech recognized."),
                                       (b"", "Voice input: no audio recorded (key released too soon?).")])
def test_empty_transcript_sends_nothing(audio: bytes, msg: str) -> None:
    vi, loop, events, box = _voice([FakeProvider("dashscope", result="  ")])
    vi.press()
    if audio:
        box["mic"].cb(audio)
    vi.release()
    loop.pump(lambda: vi.state == "idle")
    assert [m for k, m in events if k == "error"] == [msg]
    assert not any(k == "final" for k, _ in events) and events[-1] == ("hold", False)


def test_cancel_releases_at_once_and_ignores_a_late_transcript() -> None:
    gate = threading.Event()
    p = FakeProvider("dashscope", gate=gate)
    vi, loop, events, box = _voice([p])
    vi.press()
    box["mic"].cb(b"a" * 3200)
    vi.release()
    vi.cancel()
    assert vi.state == "idle" and events[-1] == ("hold", False) and box["mic"].stopped
    gate.set()  # the service answers after Esc
    time.sleep(0.2)
    while not loop.q.empty():
        loop.q.get()()
    assert not any(k in ("final", "error") for k, _ in events)
    assert _kinds(events) == ["hold", "hold"]


def test_cancel_while_listening_closes_the_stream() -> None:
    p = FakeProvider("dashscope")
    vi, loop, events, box = _voice([p])
    vi.press()
    vi.cancel()
    assert box["mic"].stopped and vi.state == "idle" and events[-1] == ("hold", False)
    vi.cancel()  # idempotent
    assert _kinds(events) == ["hold", "hold"]


def test_microphone_failure_reports_and_releases() -> None:
    vi, loop, events, box = _voice([FakeProvider("dashscope")], mic_fail=V.VoiceError("Microphone access is off — System Settings › Privacy & Security › Microphone."))
    vi.press()
    assert vi.state == "idle"
    assert _kinds(events) == ["hold", "error", "hold"] and events[-1] == ("hold", False)
    vi2, _l, ev2, _b = _voice([FakeProvider("dashscope")], mic_fail=OSError("device busy"))
    vi2.press()
    assert ("error", "Microphone error: device busy") in ev2


def test_no_service_configured_never_holds() -> None:
    vi, loop, events, box = _voice([])
    vi.press()
    assert vi.state == "idle" and "mic" not in box
    assert _kinds(events) == ["error"] and "DASHSCOPE_API_KEY" in events[0][1]


def test_timeout_is_only_a_failure_detector_after_release() -> None:
    gate = threading.Event()
    vi, loop, events, box = _voice([FakeProvider("dashscope", gate=gate)], timeout_s=5.0)
    vi.press()
    box["mic"].cb(b"a" * 3200)
    vi.check_timeout(now=time.monotonic() + 999)  # still speaking: never times out
    assert vi.state == "listening"
    vi.release()
    vi.check_timeout(now=time.monotonic() + 1)
    assert vi.state == "recognizing"
    vi.check_timeout(now=time.monotonic() + 6)
    assert vi.state == "idle" and events[-1] == ("hold", False)
    assert ("error", "Voice input: no answer from the speech service within 5 s.") in events
    gate.set()
    time.sleep(0.2)
    while not loop.q.empty():
        loop.q.get()()
    assert not any(k == "final" for k, _ in events)


def test_toggle_and_repeated_press() -> None:
    vi, loop, events, box = _voice([FakeProvider("dashscope")])
    vi.toggle()
    vi.press()  # already listening: ignored
    assert _kinds(events) == ["hold"]
    box["mic"].cb(b"a" * 3200)
    vi.toggle()
    assert vi.state == "recognizing"
    vi.toggle()  # recognizing: ignored
    loop.pump(lambda: vi.state == "idle")
    assert _kinds(events) == ["hold", "final", "hold"]


# ---------------------------------------------------------------------------
# Providers (fake SDK clients)
# ---------------------------------------------------------------------------


class FakeRecognition:
    def __init__(self, results: List[Tuple[str, bool]], send_error: Optional[Exception] = None) -> None:
        self.results_spec = results
        self.send_error = send_error
        self.frames: List[bytes] = []
        self.calls: List[str] = []
        self._stopped = threading.Event()

    def start(self) -> "FakeRecognition":
        self.calls.append("start")
        return self

    def send_audio_frame(self, data: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.frames.append(data)

    def stop(self) -> None:
        self.calls.append("stop")
        self._stopped.set()

    def results(self) -> Iterator[Any]:
        self._stopped.wait(2.0)
        for text, end in self.results_spec:
            yield SimpleNamespace(get_sentence=lambda t=text: {"text": t}, is_sentence_end=lambda e=end: e)

    def close(self) -> None:
        self.calls.append("close")


def test_dashscope_provider_streams_and_joins_sentences() -> None:
    rec = FakeRecognition([("打开", False), ("打开浏览器。", True), ("搜索", False), ("搜索天气。", True)])
    seen: Dict[str, Any] = {}

    def factory(**kw: Any) -> Any:
        seen.update(kw)

        def recognize(**rk: Any) -> FakeRecognition:
            seen["recognize"] = rk
            return rec

        return SimpleNamespace(audio=SimpleNamespace(asr=SimpleNamespace(recognize=recognize)))

    p = V.DashScopeProvider("sk-x", model="paraformer-realtime-v2", workspace="ws-1", region="cn-beijing", client_factory=factory)
    partials: List[str] = []
    out = p.transcribe(iter([b"a" * 3200, b"b" * 3200]), partials.append)
    assert out == "打开浏览器。搜索天气。"
    assert partials == ["打开", "打开浏览器。", "打开浏览器。搜索", "打开浏览器。搜索天气。"]
    assert rec.frames == [b"a" * 3200, b"b" * 3200] and rec.calls == ["start", "stop", "close"]
    assert seen["workspace"] == "ws-1" and seen["recognize"]["model"] == "paraformer-realtime-v2"
    assert "parameters" not in seen["recognize"]  # this model takes no instant hot words
    assert seen["recognize"]["sample_rate"] == 16000 and seen["recognize"]["format"] == "pcm"


def test_dashscope_provider_keeps_an_unfinished_tail_and_raises_send_errors() -> None:
    rec = FakeRecognition([("打开浏览器。", True), ("搜", False)])
    fac = lambda **_k: SimpleNamespace(audio=SimpleNamespace(asr=SimpleNamespace(recognize=lambda **_r: rec)))  # noqa: E731
    assert V.DashScopeProvider("k", model="fun-asr-realtime", client_factory=fac).transcribe(iter([b"a"]), lambda _t: None) == "打开浏览器。搜"
    bad = FakeRecognition([], send_error=ConnectionError("socket closed"))
    fac2 = lambda **_k: SimpleNamespace(audio=SimpleNamespace(asr=SimpleNamespace(recognize=lambda **_r: bad)))  # noqa: E731
    with pytest.raises(V.VoiceError, match="socket closed"):
        V.DashScopeProvider("k", model="fun-asr-realtime", client_factory=fac2).transcribe(iter([b"a"]), lambda _t: None)
    assert "stop" in bad.calls and "close" in bad.calls


def _two_pass(rec: Any, answer: Any, **kw: Any) -> Tuple[V.DashScopeProvider, Dict[str, Any]]:
    """Provider on its default (whole-recording) model; ``answer`` is that model's text or error."""
    seen: Dict[str, Any] = {}

    def recognize(**rk: Any) -> Any:
        seen["recognize"] = rk
        if isinstance(rec, Exception):
            raise rec
        return rec

    def create(**ck: Any) -> Any:
        seen["create"] = ck
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(json=lambda: {"output": {"text": answer}})

    client = SimpleNamespace(audio=SimpleNamespace(asr=SimpleNamespace(recognize=recognize)),
                             multimodal=SimpleNamespace(chat=SimpleNamespace(create=create)))
    return V.DashScopeProvider("k", client_factory=lambda **_k: client, **kw), seen


def test_dashscope_sends_the_whole_recording_for_the_final_text() -> None:
    import base64
    import io
    import wave

    p, seen = _two_pass(FakeRecognition([("打开流览器。", True)]), "打开浏览器。", hotwords=["SkyDuplex", "张小满"])
    assert p.transcribe(iter([b"a" * 3200, b"b" * 3200]), lambda _t: None) == "打开浏览器。"
    audio = seen["create"]["messages"][0]["content"][0]["input_audio"]
    with wave.open(io.BytesIO(base64.b64decode(audio["data"]))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert w.readframes(w.getnframes()) == b"a" * 3200 + b"b" * 3200
    assert seen["create"]["model"] == V.DEFAULT_DASHSCOPE_MODEL
    vocabulary = {"SkyDuplex": 50, "张小满": 50}
    assert seen["create"]["parameters"]["vocabulary"] == vocabulary
    assert seen["recognize"]["parameters"]["vocabulary"] == vocabulary


def test_dashscope_shows_live_text_while_speaking() -> None:
    rec = FakeRecognition([("打开", False)])
    rec._stopped.set()  # answer at once, like the service, not only after the end of the audio
    p, _seen = _two_pass(rec, "打开浏览器。")
    shown = threading.Event()

    def speech() -> Any:
        yield b"a" * 3200
        assert shown.wait(2.0), "no live text before the end of the audio"

    assert p.transcribe(speech(), lambda t: shown.set() if t == "打开" else None) == "打开浏览器。"


def test_dashscope_live_text_failure_does_not_lose_the_utterance() -> None:
    p, _seen = _two_pass(ConnectionError("timed out"), "打开浏览器。")
    assert p.transcribe(iter([b"a" * 3200]), lambda _t: None) == "打开浏览器。"


def test_dashscope_uses_the_live_text_when_the_final_request_fails() -> None:
    p, _seen = _two_pass(FakeRecognition([("打开浏览器。", True)]), TimeoutError("slow"))
    assert p.transcribe(iter([b"a" * 3200]), lambda _t: None) == "打开浏览器。"
    p, _seen = _two_pass(ConnectionError("no network"), TimeoutError("slow"))
    with pytest.raises(TimeoutError, match="slow"):
        p.transcribe(iter([b"a" * 3200]), lambda _t: None)


def test_dashscope_does_not_send_an_empty_recording() -> None:
    p, seen = _two_pass(FakeRecognition([]), "x")
    assert p.transcribe(iter([]), lambda _t: None) == ""
    assert "create" not in seen


def test_hotwords_are_split_and_kept_within_the_service_limits() -> None:
    assert V.parse_hotwords(" SkyDuplex，张小满、pull request;飞书\n飞书, ") == ["SkyDuplex", "张小满", "pull request", "飞书"]
    assert V.parse_hotwords("长" * 16 + "," + "a b c d e f g h") == []  # rejected by the service
    weights = V.hotword_weights([f"w{i}" for i in range(60)])
    assert list(weights.values()) == [50] * 50 + [5] * 10  # at most 50 words may have weight 50


class FakeLiveSession:
    def __init__(self, messages: List[Any]) -> None:
        self.messages = messages
        self.sent: List[Dict[str, Any]] = []
        self.ended = asyncio.Event()

    async def send_realtime_input(self, **kw: Any) -> None:
        self.sent.append(kw)
        if "activity_end" in kw:
            self.ended.set()

    async def receive(self) -> Any:
        await self.ended.wait()
        for m in self.messages:
            yield m


class FakeLiveClient:
    def __init__(self, session: FakeLiveSession) -> None:
        outer = self

        class _Conn:
            async def __aenter__(self) -> FakeLiveSession:
                return session

            async def __aexit__(self, *a: Any) -> None:
                return None

        def connect(model: str, config: Any) -> Any:
            outer.model, outer.config = model, config
            return _Conn()

        self.aio = SimpleNamespace(live=SimpleNamespace(connect=connect))


def _sc(interim: Optional[str] = None, final: Optional[str] = None, complete: bool = False) -> Any:
    return SimpleNamespace(server_content=SimpleNamespace(
        interim_input_transcription=SimpleNamespace(text=interim) if interim is not None else None,
        input_transcription=SimpleNamespace(text=final) if final is not None else None,
        turn_complete=complete, generation_complete=False))


def test_gemini_provider_push_to_talk_activity_and_transcripts() -> None:
    types = pytest.importorskip("google.genai.types")
    sess = FakeLiveSession([_sc(interim="打开"), _sc(final="打开浏览器，"), _sc(interim="搜索"), _sc(final="搜索天气。"), _sc(complete=True)])
    client = FakeLiveClient(sess)
    p = V.GeminiLiveProvider("g-key", client_factory=lambda **_k: client)
    partials: List[str] = []
    out = p.transcribe(iter([b"a" * 3200, b"b" * 3200]), partials.append)
    assert out == "打开浏览器，搜索天气。"
    assert partials == ["打开", "打开浏览器，", "打开浏览器，搜索", "打开浏览器，搜索天气。"]
    assert client.model == V.DEFAULT_GEMINI_MODEL
    assert client.config.realtime_input_config.automatic_activity_detection.disabled is True
    assert client.config.input_audio_transcription is not None
    kinds = [next(iter(s)) for s in sess.sent]
    assert kinds == ["activity_start", "audio", "audio", "activity_end"]
    blob = sess.sent[1]["audio"]
    assert isinstance(blob, types.Blob) and blob.mime_type == "audio/pcm;rate=16000" and blob.data == b"a" * 3200


def test_gemini_provider_times_out_when_no_transcript_comes() -> None:
    pytest.importorskip("google.genai.types")

    class Silent(FakeLiveSession):
        async def receive(self) -> Any:
            await asyncio.sleep(10)
            yield _sc(complete=True)

    p = V.GeminiLiveProvider("g-key", timeout_s=0.2, client_factory=lambda **_k: FakeLiveClient(Silent([])))
    with pytest.raises(asyncio.TimeoutError):
        p.transcribe(iter([b"a"]), lambda _t: None)


def test_providers_from_env_order_and_missing_keys() -> None:
    env = {"DASHSCOPE_API_KEY": "sk-1", "DASHSCOPE_WORKSPACE": "ws-1", "GEMINI_API_KEY": "g-1"}
    ps = V.providers_from_env("dashscope", "gemini", env=env)
    assert [p.name for p in ps] == ["dashscope", "gemini"]
    assert ps[0].workspace == "ws-1" and ps[0].model == "qwen-audio-3.1-asr-flash"
    assert [p.name for p in V.providers_from_env("gemini", "dashscope", env=env)] == ["gemini", "dashscope"]
    assert [p.name for p in V.providers_from_env("dashscope", "none", env=env)] == ["dashscope"]
    assert [p.name for p in V.providers_from_env("dashscope", "dashscope", env=env)] == ["dashscope"]
    assert [p.name for p in V.providers_from_env("dashscope", "gemini", env={"GOOGLE_API_KEY": "g"})] == ["gemini"]
    assert V.providers_from_env("dashscope", "gemini", env={}) == []
    m = V.providers_from_env("dashscope", "gemini", env=env, dashscope_model="fun-asr-realtime", gemini_model="g-x")
    assert m[0].model == "fun-asr-realtime" and m[1].model == "g-x"
    assert V.providers_from_env("dashscope", "none", env=env, hotwords="张小满, 飞书")[0].hotwords == ["张小满", "飞书"]


def test_short_error_drops_dumped_headers() -> None:
    e = Exception("Handshake status 401 Unauthorized -+-+- {'x-request-id': 'fef8'} -+-+- {\"request_id\"}")
    assert V.short_error(e) == "Handshake status 401 Unauthorized"
    assert V.short_error(TimeoutError()) == "TimeoutError"
    assert len(V.short_error(Exception("x" * 500))) == 160


# ---------------------------------------------------------------------------
# Console wiring
# ---------------------------------------------------------------------------


def test_status_model_shows_voice_progress_even_when_idle() -> None:
    from skydive.mac.console_ui import status_model

    core = SimpleNamespace(state="idle", error=None, safety_monitor=None, last_end_reason=None)
    assert status_model(core, compose_detail="", wait_text="", now=0.0, voice=("listening", "")) == ("Listening", "held", "Speak now · Esc cancels")  # type: ignore[arg-type]
    assert status_model(core, compose_detail="", wait_text="", now=0.0, voice=("listening", "打开")) == ("Listening", "held", "“打开” · Esc cancels")  # type: ignore[arg-type]
    assert status_model(core, compose_detail="", wait_text="", now=0.0, voice=("recognizing", "打开浏览器"))[0] == "Recognizing…"  # type: ignore[arg-type]
    assert status_model(core, compose_detail="", wait_text="", now=0.0)[0] == "Idle"  # type: ignore[arg-type]


def test_voice_strings_have_chinese(zh: None) -> None:
    for s in ("Listening", "Recognizing…", "Speak now · Esc cancels", "Recognizing what you said · Esc cancels",
              "Voice input: no speech service configured — set DASHSCOPE_API_KEY (and DASHSCOPE_WORKSPACE) or GEMINI_API_KEY.",
              "Voice input: no audio recorded (key released too soon?).", "Voice input: no speech recognized.",
              "Microphone permission requested — allow it in the macOS prompt, then try again.",
              "Microphone access is off — System Settings › Privacy & Security › Microphone.",
              "Voice input needs AVFoundation: pip install -e '.[mac,voice]'", "No microphone input available.",
              "DashScope voice input needs the SDK: pip install -e '.[mac,voice]'",
              "Gemini voice input needs the SDK: pip install -e '.[mac,voice]'"):
        assert i18n.tr(s) != s, s
    assert i18n.tr("“打开浏览器” · Esc cancels") == "“打开浏览器” · Esc 取消"
    assert i18n.tr("Voice input failed — dashscope: Handshake status 401") == "语音输入失败 — dashscope: Handshake status 401"
    assert i18n.tr("Voice input: no answer from the speech service within 30 s.") == "语音输入：语音识别服务 30 秒内没有返回结果。"


def test_voice_final_is_sent_like_enter_keeping_a_draft() -> None:
    from skydive.mac.console_ui import ConsoleUI

    class Box:
        def __init__(self, v: str) -> None:
            self.v = v

        def stringValue(self) -> str:
            return self.v

        def setStringValue_(self, v: str) -> None:
            self.v = v

    sent: List[str] = []
    ui = SimpleNamespace(input=Box("  "), on_send=lambda: sent.append(ui.input.v))
    ConsoleUI.on_voice_final(ui, " 打开浏览器 ")  # type: ignore[arg-type]
    ui.input = Box("先停一下")
    ConsoleUI.on_voice_final(ui, "搜索天气")  # type: ignore[arg-type]
    ConsoleUI.on_voice_final(ui, "   ")  # type: ignore[arg-type]
    assert sent == ["打开浏览器", "先停一下 搜索天气"]


def test_escape_cancels_voice_first() -> None:
    from skydive.mac.console_ui import ConsoleUI

    calls: List[str] = []
    voice = SimpleNamespace(active=True, cancel=lambda: calls.append("cancel"))
    ui = SimpleNamespace(voice=voice, _approval=None)
    ui.cancel_voice = lambda: ConsoleUI.cancel_voice(ui)  # type: ignore[attr-defined]
    ConsoleUI.on_escape(ui)  # type: ignore[arg-type]
    assert calls == ["cancel"]  # did not also resume / release the input box
    voice.active = False
    assert ConsoleUI.cancel_voice(ui) is False  # type: ignore[arg-type]


def test_extras_binds_hold_or_toggle_and_turns_voice_off() -> None:
    pytest.importorskip("PyObjCTools.AppHelper")
    from skydive.mac.console_menubar import ConsoleExtras

    ui = SimpleNamespace(voice=None)
    ex = SimpleNamespace(ui=ui, core=SimpleNamespace(set_dictating=lambda on: None), prefs={}, log=lambda _m: None)
    v = ConsoleExtras._voice_input(ex, {"voice_hotkey": "ctrl+alt+space"})  # type: ignore[arg-type]
    assert isinstance(v, V.VoiceInput) and ui.voice is v
    assert ConsoleExtras._voice_input(ex, {"voice_hotkey": "ctrl+alt+space"}) is v  # type: ignore[arg-type]
    ex.prefs = {"voice_provider": "gemini", "voice_fallback": "none"}
    assert v._providers() == [] or all(p.name == "gemini" for p in v._providers())
    assert ConsoleExtras._voice_input(ex, {"voice_hotkey": ""}) is None  # type: ignore[arg-type]
    assert ui.voice is None


def test_config_fields_and_settings_page() -> None:
    from skydive.mac import console_config as cc
    from skydive.mac import console_settings as cs

    keys = ("voice_hotkey", "voice_mode", "voice_provider", "voice_fallback", "voice_hotwords", "voice_dashscope_model", "voice_gemini_model")
    for k in keys:
        f = cc.FIELD_BY_KEY[k]
        assert f.hot and f.section == "shortcuts" and k in cc.CONFIG_ONLY
    groups = dict(cs.PAGE_GROUPS["shortcuts"])
    assert groups["Voice input"] == keys
    assert cc.defaults()["voice_hotkey"] == "ctrl+alt+space" and cc.defaults()["voice_mode"] == "hold"


# ---------------------------------------------------------------------------
# Regressions from review
# ---------------------------------------------------------------------------


def test_silent_service_falls_back_before_the_overall_timeout() -> None:
    never = threading.Event()
    silent = FakeProvider("dashscope", gate=never)
    good = FakeProvider("gemini", result="搜索天气")
    vi, loop, events, box = _voice([silent, good])
    vi.provider_timeout_s = 0.2
    vi.press()
    box["mic"].cb(b"a" * 3200)
    vi.release()
    loop.pump(lambda: vi.state == "idle", timeout=1.5)
    never.set()
    assert good.audio == [b"a" * 3200] and ("final", "搜索天气") in events


def test_failure_while_the_key_is_held_ends_the_audio_stream() -> None:
    reader_ended = threading.Event()

    class Dropped:
        """Like DashScope: a sender thread follows the recording while the connection fails."""

        name = "dashscope"

        def transcribe(self, chunks: Any, on_partial: Callable[[str], None]) -> str:
            threading.Thread(target=lambda: (list(chunks), reader_ended.set()), daemon=True).start()
            raise RuntimeError("connection lost")

    vi, loop, events, box = _voice([Dropped()])
    vi.press()
    box["mic"].cb(b"a" * 3200)
    loop.pump(lambda: vi.state == "idle")  # the key is still down
    assert any(k == "error" for k, _ in events)
    assert reader_ended.wait(1.0)


def test_default_deadlines_leave_room_for_the_fallback() -> None:
    vi, _l, _e, _b = _voice([])
    assert 2 * vi.provider_timeout_s < vi.recognize_timeout_s


def test_speaking_longer_than_the_deadline_is_fine() -> None:
    vi, loop, events, box = _voice([FakeProvider("dashscope")])
    vi.provider_timeout_s = 0.1
    vi.press()
    time.sleep(0.4)  # counted from the release, not from the press
    box["mic"].cb(b"a" * 3200)
    vi.release()
    loop.pump(lambda: vi.state == "idle")
    assert ("final", "打开浏览器") in events


def test_toggle_hotkey_ignores_auto_repeat() -> None:
    ev: List[str] = []
    hk = _hk()
    hk.set({"ctrl+alt+space": lambda: ev.append("toggle")})
    _c, cb = hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT)
    assert cb is not None
    assert hk.route("down", SPACE, FLAG_CTRL | FLAG_ALT, autorepeat=True) == (True, None)


def test_pause_key_while_dictating_keeps_the_utterance() -> None:
    from skydive.mac.console_ui import ConsoleUI

    g = DispatchGate()
    g.set_dictating(True)
    core = SimpleNamespace(gate=g, pause=lambda: g.set_explicit(True), resume=lambda: g.set_explicit(False))
    ui = SimpleNamespace(core=core, on_escape=lambda: pytest.fail("must not cancel the utterance"))
    ConsoleUI.on_pause_resume(ui)  # type: ignore[arg-type]
    g.set_dictating(False)
    assert g.paused and g.reason == "paused"
    g.set_dictating(True)
    ConsoleUI.on_pause_resume(ui)  # type: ignore[arg-type]
    assert not g.explicit and g.dictating


def test_stop_cancels_the_utterance() -> None:
    from skydive.mac.console_ui import ConsoleUI

    calls: List[str] = []
    ui = SimpleNamespace(cancel_voice=lambda: calls.append("cancel"), core=SimpleNamespace(stop_task=lambda r: calls.append(r)))
    ConsoleUI.on_stop(ui)  # type: ignore[arg-type]
    assert calls == ["cancel", "console_stop"]


def test_escape_that_cancels_voice_does_not_reach_the_input_box() -> None:
    from skydive.mac.console_ui import ConsoleUI

    handlers: Dict[str, Any] = {}
    ns = SimpleNamespace(addGlobalMonitorForEventsMatchingMask_handler_=lambda _m, h: None,
                         addLocalMonitorForEventsMatchingMask_handler_=lambda _m, h: handlers.update(local=h))
    speaking = [True]

    def cancel() -> bool:
        was, speaking[0] = speaking[0], False
        return was

    ui = SimpleNamespace(AppKit=SimpleNamespace(NSEvent=ns, NSEventMaskKeyDown=1, NSEventMaskLeftMouseDown=2, NSEventMaskRightMouseDown=4),
                         core=SimpleNamespace(safety_monitor=None, running=False), _approval=None, _monitors=[], cancel_voice=cancel)
    ConsoleUI.install_key_monitors(ui)  # type: ignore[arg-type]
    ev = SimpleNamespace(keyCode=lambda: MACOS_KEYCODES["escape"])
    assert handlers["local"](ev) is None
    assert handlers["local"](ev) is ev  # the next Esc works as before


def test_action_waiting_on_a_countdown_is_held_when_the_user_starts_speaking() -> None:
    from skydive.mac.console import GatedController
    from skydive.protocol.ir import ActionStep, ActionType
    from tests.test_mac_console import TARGET, RecQuartz

    g = DispatchGate()
    q = RecQuartz()
    ctl = GatedController(TARGET, gate=g, dry_run=False, quartz_module=q)
    ctl.confirm_mode = "each"

    def approve_while_speaking(*_a: Any) -> bool:
        g.set_dictating(True)
        return True

    ctl.confirm_action = approve_while_speaking
    res = ctl.execute(ActionStep(action_type=ActionType.CLICK, x=0.5, y=0.5))
    assert not res.dispatched and "dictating" in (res.error or "")


@pytest.mark.parametrize("messages,want", [
    ([_sc(final="搜索天气。"), SimpleNamespace(server_content=SimpleNamespace(
        interim_input_transcription=None, input_transcription=None, turn_complete=False, generation_complete=True))], "搜索天气。"),
    ([_sc(final="搜索天气。")], "搜索天气。"),  # no completion flag at all
])
def test_gemini_keeps_the_transcript_without_turn_complete(messages: List[Any], want: str) -> None:
    pytest.importorskip("google.genai.types")

    class Open(FakeLiveSession):
        async def receive(self) -> Any:
            await self.ended.wait()
            for m in self.messages:
                yield m
            await asyncio.sleep(10)  # like the SDK: stays open until turn_complete

    p = V.GeminiLiveProvider("g", timeout_s=0.3, client_factory=lambda **_k: FakeLiveClient(Open(messages)))
    assert p.transcribe(iter([b"a"]), lambda _t: None) == want


@pytest.mark.skipif(__import__("sys").platform != "darwin", reason="AVFoundation")
def test_real_pcm_buffers_become_16k_frames() -> None:
    A = pytest.importorskip("AVFoundation")
    np = pytest.importorskip("numpy")
    got: List[bytes] = []
    mic = V.AVMicrophone(got.append)
    mic._resampler, mic._running = V.Resampler(48000), True
    fmt = A.AVAudioFormat.alloc().initStandardFormatWithSampleRate_channels_(48000.0, 2)
    for _ in range(10):
        buf = A.AVAudioPCMBuffer.alloc().initWithPCMFormat_frameCapacity_(fmt, 2048)
        buf.setFrameLength_(2048)
        for c in range(2):
            np.frombuffer(buf.floatChannelData()[c].as_buffer(2048), dtype=np.float32)[:] = 0.25
        mic._on_buffer(buf, 2)
    assert len(got) == 4 and abs(int(np.frombuffer(got[1], "<i2")[0]) - 8191) <= 1


# ---------------------------------------------------------------------------
# Automatic microphone choice
# ---------------------------------------------------------------------------

USB = V.InputDevice("usb", "Wireless Mic Rx", "usb ", True)
BUILTIN = V.InputDevice("bltn", "MacBook Air", "bltn")
LOUD, DEAD = b"\x00\x10" * 1600, b"\x00\x00" * 1600


def _auto(monkeypatch: pytest.MonkeyPatch, devices: List[V.InputDevice], fail: Tuple[str, ...] = ()) -> Tuple[Any, Dict[str, FakeMic], List[bytes]]:
    monkeypatch.setattr(V, "mic_authorization", lambda: "authorized")
    mics: Dict[str, FakeMic] = {}
    got: List[bytes] = []

    def open_mic(cb: Callable[[bytes], None], dev: V.InputDevice) -> FakeMic:
        mics[dev.uid] = FakeMic(cb, OSError("busy") if dev.uid in fail else None)
        return mics[dev.uid]

    return V.AutoMicrophone(got.append, log=lambda _m: None, inputs=lambda: devices, open_mic=open_mic), mics, got


def test_candidates_put_the_default_first_and_skip_virtual_and_idle_bluetooth() -> None:
    teams = V.InputDevice("t", "Teams", "virt")
    pods = V.InputDevice("b", "AirPods", "blue")
    assert V.candidate_inputs([BUILTIN, teams, pods, USB]) == [USB, BUILTIN]
    pods_default = V.InputDevice("b", "AirPods", "blue", True)
    assert V.candidate_inputs([BUILTIN, pods_default]) == [pods_default, BUILTIN]


def test_live_default_microphone_wins_over_a_louder_one(monkeypatch: pytest.MonkeyPatch) -> None:
    m, mics, got = _auto(monkeypatch, [BUILTIN, USB])
    m.start()
    mics["bltn"].cb(LOUD)
    quiet = b"\x10\x00" * 1600
    mics["usb"].cb(quiet)
    mics["bltn"].cb(LOUD)
    assert m.chosen == USB and got == [quiet]
    m.stop()
    assert mics["usb"].stopped and mics["bltn"].stopped


@pytest.mark.parametrize("default_delivers", [True, False])
def test_silent_default_hands_over_without_losing_the_start(monkeypatch: pytest.MonkeyPatch, default_delivers: bool) -> None:
    m, mics, got = _auto(monkeypatch, [USB, BUILTIN])
    m.start()
    spoken = [bytes([k, 16]) * 1600 for k in range(5)]
    for c in spoken:
        if default_delivers:
            mics["usb"].cb(DEAD)
        mics["bltn"].cb(c)
    m.stop()
    assert m.chosen == BUILTIN and got == spoken


def test_short_utterance_and_broken_default_still_pick_the_live_one(monkeypatch: pytest.MonkeyPatch) -> None:
    m, mics, got = _auto(monkeypatch, [USB, BUILTIN], fail=("usb",))
    m.start()
    mics["bltn"].cb(LOUD)
    m.stop()  # released before the patience ran out
    assert m.chosen == BUILTIN and got == [LOUD]


def test_no_usable_microphone_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    m, _mics, _got = _auto(monkeypatch, [USB], fail=("usb",))
    with pytest.raises(V.VoiceError, match="busy"):
        m.start()
    m2, _mics, _got = _auto(monkeypatch, [])
    with pytest.raises(V.VoiceError, match="No microphone"):
        m2.start()
