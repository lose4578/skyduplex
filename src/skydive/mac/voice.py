"""Push-to-talk voice input for the console: microphone -> streaming speech recognition -> input box.

Flow (all event-driven, no "is the user still talking?" timers)::

    hotkey down  -> VoiceInput.press():   agent held at once (gate "dictating"), mic + ASR stream open
    speaking     -> partial transcripts shown live in the console status
    hotkey up    -> VoiceInput.release(): mic closed, end-of-audio sent to the ASR service
    final text   -> sink.on_final(text) (sent like Enter in the input box), then the hold is cleared
    error/empty  -> sink.on_error(...) / nothing sent, then the hold is cleared
    Esc          -> VoiceInput.cancel():  late results are ignored, the hold is cleared

The only timers are failure detectors for a service that never answers after the key is released
(``provider_timeout_s`` moves on to the fallback, ``recognize_timeout_s`` gives up); they do not
guess when the user stopped speaking.

Providers stream 16 kHz mono PCM16 and run on a worker thread:

* :class:`DashScopeProvider` -- Alibaba Cloud Model Studio (百炼) via the ``dashscope`` SDK. By default a
  streaming model shows live text while you speak, and the whole recording goes to
  ``qwen-audio-3.1-asr-flash`` on release for the (more accurate) text that is sent. Env: ``DASHSCOPE_API_KEY``, ``DASHSCOPE_WORKSPACE``
  (``ws-...``, needed for workspace keys), ``DASHSCOPE_REGION`` (default ``cn-beijing``).
* :class:`GeminiLiveProvider` -- Gemini Live API transcription via ``google-genai``
  (``gemini-transcribe-live-1``), push-to-talk with manual activity start / end. Env:
  ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).

Providers are tried in order; a provider that fails gets the whole recording replayed into the
next one (:class:`AudioTape`), so a fallback does not lose the start of the sentence.

Install: ``pip install -e '.[mac,voice]'``. Imports of AVFoundation / the SDKs are lazy.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import os
import re
import threading
import time
import wave
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence

SAMPLE_RATE = 16000
FRAME_BYTES = 3200  # 100 ms of 16 kHz mono int16

DEFAULT_DASHSCOPE_MODEL = "qwen-audio-3.1-asr-flash"
DASHSCOPE_LIVE_MODEL = "qwen-audio-3.1-asr-flash-streaming"  # live text for the whole-recording models
DASHSCOPE_RECORDING_MODELS = ("qwen-audio-3.1-asr-flash", "qwen-audio-3.0-asr-flash")
DEFAULT_GEMINI_MODEL = "gemini-transcribe-live-1"


class VoiceError(RuntimeError):
    """A voice-input failure with a message meant for the user."""


def short_error(exc: BaseException, limit: int = 160) -> str:
    """One readable line from an SDK exception (drops dumped headers / bodies)."""
    msg = str(exc) or type(exc).__name__
    msg = msg.split(" -+-+- ")[0].strip().splitlines()[0] if msg.strip() else type(exc).__name__
    return msg if len(msg) <= limit else msg[: limit - 1] + "…"


def parse_hotwords(text: str) -> List[str]:
    """Split the hot-word setting (commas, 、, semicolons or new lines), dropping what the service
    rejects: over 15 characters, or over 7 words for plain ASCII."""
    words = [" ".join(w.split()) for w in re.split(r"[,，、;；\n]", text or "")]
    return [w for w in dict.fromkeys(words) if w and (len(w.split()) <= 7 if w.isascii() else len(w) <= 15)]


def hotword_weights(words: Sequence[str]) -> Dict[str, int]:
    """Weight 50 is the only one that reliably fixes made-up names; the service allows 50 of those."""
    return {w: 50 if i < 50 else 5 for i, w in enumerate(words[:2000])}


# ---------------------------------------------------------------------------
# Audio plumbing (pure; unit-testable)
# ---------------------------------------------------------------------------


class AudioTape:
    """Append-only recording that any number of readers replay from the start and then follow
    live until :meth:`close`. Lets a fallback provider receive the audio the failed one got."""

    def __init__(self) -> None:
        self._chunks: List[bytes] = []
        self._closed = False
        self._cond = threading.Condition()

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._cond:
            if self._closed:
                return
            self._chunks.append(bytes(chunk))
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def nbytes(self) -> int:
        with self._cond:
            return sum(len(c) for c in self._chunks)

    def reader(self) -> Iterator[bytes]:
        i = 0
        while True:
            with self._cond:
                while i >= len(self._chunks) and not self._closed:
                    self._cond.wait()
                if i >= len(self._chunks):
                    return
                chunk = self._chunks[i]
            i += 1
            yield chunk


class Resampler:
    """Streaming float32 (any rate, any channel count) -> 16 kHz mono int16 PCM.

    Box-filter (moving average over one output period) + linear interpolation; enough for speech
    recognition and keeps the phase across buffers so there are no clicks at buffer edges."""

    def __init__(self, in_rate: float, out_rate: int = SAMPLE_RATE) -> None:
        if in_rate <= 0:
            raise ValueError(f"bad input sample rate {in_rate}")
        self.in_rate = float(in_rate)
        self.out_rate = int(out_rate)
        self.step = self.in_rate / self.out_rate  # input samples per output sample
        self._pos = 0.0  # next output position, in input samples relative to the carried buffer
        self._carry: Any = None
        self._width = max(1, int(round(self.step))) | 1  # odd: a centred window keeps the phase

    def process(self, mono: Any) -> bytes:
        import numpy as np

        x = np.asarray(mono, dtype=np.float32).reshape(-1)
        if self._carry is not None and len(self._carry):
            x = np.concatenate([self._carry, x])
        if len(x) < 2:
            self._carry = x
            return b""
        if self._width > 1:  # anti-alias: average over one output period
            k = np.ones(self._width, dtype=np.float32) / self._width
            sm = np.convolve(x, k, mode="same")
        else:
            sm = x
        # only positions whose filter window and interpolation pair are complete: the rest waits for
        # the next buffer (``mode="same"`` zero-pads the edges, which would click at every seam)
        last = len(x) - 2 - self._width // 2
        n = int(np.floor((last - self._pos) / self.step)) + 1 if self._pos <= last else 0
        if n <= 0:
            self._carry = x
            return b""
        pos = self._pos + self.step * np.arange(n)
        y = np.interp(pos, np.arange(len(x)), sm)
        nxt = self._pos + self.step * n
        keep_from = int(np.floor(nxt)) - self._width  # keep context for the filter and interpolation
        keep_from = max(0, min(keep_from, len(x)))
        self._carry = x[keep_from:]
        self._pos = nxt - keep_from
        return (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class Framer:
    """Re-chunks a byte stream into fixed frames (100 ms by default)."""

    def __init__(self, frame_bytes: int = FRAME_BYTES) -> None:
        self.frame_bytes = int(frame_bytes)
        self._buf = bytearray()

    def push(self, data: bytes) -> List[bytes]:
        self._buf.extend(data)
        out: List[bytes] = []
        while len(self._buf) >= self.frame_bytes:
            out.append(bytes(self._buf[: self.frame_bytes]))
            del self._buf[: self.frame_bytes]
        return out

    def flush(self) -> List[bytes]:
        if not self._buf:
            return []
        out = [bytes(self._buf)]
        self._buf.clear()
        return out


# ---------------------------------------------------------------------------
# Microphone (AVFoundation)
# ---------------------------------------------------------------------------


class Microphone(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...


MIC_AUTH = {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}


def mic_authorization() -> str:
    """``authorized`` / ``not_determined`` / ``denied`` / ``restricted`` / ``unavailable``."""
    try:
        import AVFoundation  # type: ignore[import-not-found]

        st = int(AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeAudio))
        return MIC_AUTH.get(st, "unavailable")
    except Exception:
        return "unavailable"


def request_mic_access(done: Optional[Callable[[bool], None]] = None) -> None:
    """Show the macOS microphone prompt (asynchronous; ``done(granted)`` on an arbitrary thread)."""
    import AVFoundation  # type: ignore[import-not-found]

    AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
        AVFoundation.AVMediaTypeAudio, lambda granted: done(bool(granted)) if done else None)


def ensure_mic_access() -> None:
    auth = mic_authorization()
    if auth == "unavailable":
        raise VoiceError("Voice input needs AVFoundation: pip install -e '.[mac,voice]'")
    if auth == "not_determined":
        request_mic_access()
        raise VoiceError("Microphone permission requested — allow it in the macOS prompt, then try again.")
    if auth != "authorized":
        raise VoiceError("Microphone access is off — System Settings › Privacy & Security › Microphone.")


@dataclass(frozen=True)
class InputDevice:
    uid: str
    name: str
    transport: str = ""  # CoreAudio four-char code: "usb ", "bltn", "blue", "virt", ...
    default: bool = False


def candidate_inputs(devices: Sequence[InputDevice]) -> List[InputDevice]:
    """Microphones to listen to, best first: the system default, then the other real ones. Loopback /
    aggregate devices are never auto-picked, nor is a non-default Bluetooth headset (opening its
    microphone would drop its playback to call quality)."""
    rest = [d for d in devices if not d.default and d.transport not in ("virt", "grup", "blue", "blea")]
    return [d for d in devices if d.default] + rest


def list_inputs() -> List[InputDevice]:
    """The audio inputs connected right now."""
    import AVFoundation as A  # type: ignore[import-not-found]

    types = [getattr(A, n) for n in ("AVCaptureDeviceTypeMicrophone", "AVCaptureDeviceTypeExternal") if hasattr(A, n)]
    if len(types) < 2:  # before macOS 14
        types = [A.AVCaptureDeviceTypeBuiltInMicrophone, A.AVCaptureDeviceTypeExternalUnknown]
    default = A.AVCaptureDevice.defaultDeviceWithMediaType_(A.AVMediaTypeAudio)
    default_uid = str(default.uniqueID()) if default is not None else ""
    session = A.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(types, A.AVMediaTypeAudio, 0)
    return [InputDevice(str(d.uniqueID()), str(d.localizedName()),
                        (int(d.transportType()) & 0xFFFFFFFF).to_bytes(4, "big").decode("latin-1"), str(d.uniqueID()) == default_uid)
            for d in session.devices() if d.isConnected()]


def audio_device_id(uid: str) -> Optional[int]:
    """CoreAudio ``AudioDeviceID`` of a device UID (AVFoundation does not expose it)."""
    import ctypes

    fw = "/System/Library/Frameworks/{0}.framework/{0}"
    ca, cf = ctypes.CDLL(fw.format("CoreAudio")), ctypes.CDLL(fw.format("CoreFoundation"))
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFRelease.argtypes = [ctypes.c_void_p]

    def get(obj: int, selector: bytes, out: Any) -> int:
        addr = (ctypes.c_uint32 * 3)(int.from_bytes(selector, "big"), int.from_bytes(b"glob", "big"), 0)
        size = ctypes.c_uint32(ctypes.sizeof(out))
        status = ca.AudioObjectGetPropertyData(ctypes.c_uint32(obj), addr, 0, None, ctypes.byref(size), ctypes.byref(out))
        return size.value if status == 0 else 0

    ids = (ctypes.c_uint32 * 256)()
    for dev in ids[: get(1, b"dev#", ids) // 4]:
        ref = ctypes.c_void_p()
        if not get(dev, b"uid ", ref) or not ref.value:
            continue
        buf = ctypes.create_string_buffer(1024)
        ok = cf.CFStringGetCString(ref, buf, len(buf), 0x08000100)  # UTF-8
        cf.CFRelease(ref)
        if ok and buf.value.decode("utf-8") == uid:
            return int(dev)
    return None


class AutoMicrophone:
    """Listens to every candidate microphone at once and forwards exactly one of them.

    The system default wins as soon as it carries a signal. If it stays digitally silent for
    ``patience_chunks`` (a wireless receiver whose transmitter is off, a muted interface), the best
    other microphone with a signal takes over -- from its first sample, so no words are lost."""

    SILENT_PEAK = 4  # of 32767 (about -78 dBFS): below any live microphone's own noise

    def __init__(self, on_chunk: Callable[[bytes], None], *, log: Callable[[str], None] = print, patience_chunks: int = 4,
                 inputs: Optional[Callable[[], Sequence[InputDevice]]] = None, open_mic: Optional[Callable[..., Microphone]] = None) -> None:
        self.on_chunk = on_chunk
        self.log = log
        self.patience_chunks = int(patience_chunks)
        self._inputs = inputs or list_inputs
        self._open = open_mic or (lambda cb, dev: AVMicrophone(cb, device=dev))
        self._lock = threading.Lock()
        self._devices: List[InputDevice] = []
        self._mics: List[Microphone] = []
        self._buffers: List[List[bytes]] = []
        self._live: List[bool] = []
        self.chosen: Optional[InputDevice] = None

    def start(self) -> None:
        ensure_mic_access()
        errors: List[str] = []
        for dev in candidate_inputs(self._inputs()):
            with self._lock:
                i = len(self._devices)
                self._devices.append(dev)
                self._buffers.append([])
                self._live.append(False)
            mic = self._open(lambda chunk, i=i: self._feed(i, chunk), dev)
            try:
                mic.start()
            except Exception as exc:  # one unusable device must not block the others
                errors.append(f"{dev.name}: {short_error(exc)}")
                self.log(f"[voice] skipping microphone {errors[-1]}")
                continue
            self._mics.append(mic)
        if not self._mics:
            raise VoiceError(f"Could not start the microphone: {'; '.join(errors)}" if errors else "No microphone input available.")

    def _feed(self, i: int, chunk: bytes) -> None:
        import numpy as np

        with self._lock:
            if self.chosen is not None:
                if self.chosen is self._devices[i]:
                    self.on_chunk(chunk)
                return
            self._buffers[i].append(chunk)
            pcm = np.frombuffer(chunk, dtype="<i2").astype(np.int32)
            if len(pcm) and int(np.abs(pcm).max()) >= self.SILENT_PEAK:
                self._live[i] = True
            # wall-clock progress = the device that has delivered most (a dead one may deliver nothing)
            if self._live[0] or max(len(b) for b in self._buffers) >= self.patience_chunks:
                self._choose()

    def _choose(self, force: bool = False) -> None:
        i = next((k for k, live in enumerate(self._live) if live), None)
        if i is None:
            if not force:
                return  # all silent so far: keep listening
            i = max(range(len(self._buffers)), key=lambda k: len(self._buffers[k]))
            self.log("[voice] every microphone is silent: " + ", ".join(d.name for d in self._devices))
        self.chosen = self._devices[i]
        self.log(f"[voice] microphone: {self.chosen.name}")
        for chunk in self._buffers[i]:
            self.on_chunk(chunk)
        self._buffers = [[] for _ in self._devices]

    def stop(self) -> None:
        mics, self._mics = self._mics, []
        for mic in mics:
            mic.stop()
        with self._lock:
            if self.chosen is None and self._devices:
                self._choose(force=True)


class AVMicrophone:
    """One input device (the system default without ``device``) -> ``on_chunk(100 ms of 16 kHz mono
    PCM16)``, called on the audio thread."""

    def __init__(self, on_chunk: Callable[[bytes], None], *, device: Optional[InputDevice] = None) -> None:
        self.on_chunk = on_chunk
        self.device = device
        self._engine: Any = None
        self._resampler: Optional[Resampler] = None
        self._framer = Framer()
        self._lock = threading.Lock()
        self._running = False

    def start(self) -> None:
        ensure_mic_access()
        import AVFoundation  # type: ignore[import-not-found]

        engine = AVFoundation.AVAudioEngine.alloc().init()
        node = engine.inputNode()
        if self.device is not None:
            dev_id = audio_device_id(self.device.uid)
            if dev_id is None:
                raise VoiceError("device not found")
            res = node.AUAudioUnit().setDeviceID_error_(dev_id, None)  # a bare bool: PyObjC has no metadata for it
            if not (res[0] if isinstance(res, tuple) else res):
                raise VoiceError("could not select this device")
        fmt = node.outputFormatForBus_(0)
        rate, channels = float(fmt.sampleRate()), int(fmt.channelCount())
        if rate <= 0 or channels <= 0:
            raise VoiceError("No microphone input available.")
        self._resampler = Resampler(rate)
        self._framer = Framer()

        def tap(buf: Any, _when: Any) -> None:
            try:
                self._on_buffer(buf, channels)
            except Exception:  # never raise into CoreAudio
                pass

        node.installTapOnBus_bufferSize_format_block_(0, 2048, fmt, tap)
        engine.prepare()
        ok, err = engine.startAndReturnError_(None)
        if not ok:
            node.removeTapOnBus_(0)
            raise VoiceError(f"Could not start the microphone: {err}")
        with self._lock:
            self._engine = engine
            self._running = True

    def _on_buffer(self, buf: Any, channels: int) -> None:
        import numpy as np

        n = int(buf.frameLength())
        if n <= 0:
            return
        data = buf.floatChannelData()
        if data is None:
            return
        chans = [np.frombuffer(data[c].as_buffer(n), dtype=np.float32) for c in range(min(channels, len(data)))]
        mono = chans[0] if len(chans) == 1 else np.mean(np.stack(chans), axis=0)
        with self._lock:
            if not self._running or self._resampler is None:
                return
            frames = self._framer.push(self._resampler.process(mono))
        for f in frames:
            self.on_chunk(f)

    def stop(self) -> None:
        with self._lock:
            engine, self._engine = self._engine, None
            was, self._running = self._running, False
            tail = self._framer.flush() if was else []
        if engine is not None:
            try:
                engine.inputNode().removeTapOnBus_(0)
                engine.stop()
            except Exception:
                pass
        for f in tail:
            self.on_chunk(f)


# ---------------------------------------------------------------------------
# Speech-recognition providers
# ---------------------------------------------------------------------------


class Provider(Protocol):
    name: str

    def transcribe(self, chunks: Iterator[bytes], on_partial: Callable[[str], None]) -> str:
        """Stream ``chunks`` (16 kHz mono PCM16) until exhausted; call ``on_partial(text so far)``;
        return the final text. Raises on failure. Runs on a worker thread."""
        ...


class DashScopeProvider:
    """Alibaba Cloud Model Studio (百炼) speech recognition (``dashscope`` SDK).

    With one of :data:`DASHSCOPE_RECORDING_MODELS` the final text comes from the whole recording, and a
    streaming model only provides the live text (also used if the final request fails). Any other
    model is a streaming one and provides both."""

    name = "dashscope"

    def __init__(self, api_key: str, *, model: str = DEFAULT_DASHSCOPE_MODEL, workspace: Optional[str] = None,
                 region: Optional[str] = None, timeout_s: float = 30.0, final_timeout_s: float = 7.0,
                 hotwords: Sequence[str] = (), client_factory: Optional[Callable[..., Any]] = None) -> None:
        self.api_key = api_key
        self.model = model or DEFAULT_DASHSCOPE_MODEL
        self.hotwords = list(hotwords)
        # below VoiceInput.provider_timeout_s, so a slow final request still leaves time for the live text
        self.final_timeout_s = float(final_timeout_s)
        self.workspace = workspace or None
        self.region = region or None
        self.timeout_s = float(timeout_s)
        self._client_factory = client_factory

    def _client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key=self.api_key, workspace=self.workspace, region=self.region)
        try:
            import dashscope  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VoiceError("DashScope voice input needs the SDK: pip install -e '.[mac,voice]'") from exc
        kw: Dict[str, Any] = {"api_key": self.api_key}
        if self.workspace:
            kw["workspace"] = self.workspace
        if self.region:
            kw["region"] = self.region
        return dashscope.Client(**kw)

    def transcribe(self, chunks: Iterator[bytes], on_partial: Callable[[str], None]) -> str:
        if self.model not in DASHSCOPE_RECORDING_MODELS:
            return self._stream(self.model, chunks, on_partial)
        tape = AudioTape()  # own copy: a slow or failed live connection must not hold up the recording
        live: Dict[str, str] = {}

        def run_live() -> None:
            try:
                live["text"] = self._stream(DASHSCOPE_LIVE_MODEL, tape.reader(), on_partial)
            except Exception:
                pass  # only the live text is lost

        worker = threading.Thread(target=run_live, name="voice-dashscope-live", daemon=True)
        worker.start()
        pcm = bytearray()
        try:
            for chunk in chunks:
                pcm += chunk
                tape.append(chunk)
        finally:
            tape.close()
        if not pcm:
            return ""
        try:
            return self._recognize_recording(bytes(pcm))
        except Exception:
            worker.join(timeout=1.0)
            if live.get("text"):
                return live["text"]
            raise

    def _vocabulary(self, model: str) -> Dict[str, Any]:
        # instant hot words: Qwen-Audio models only (the others need a list created in advance)
        return {"vocabulary": hotword_weights(self.hotwords)} if self.hotwords and model.startswith("qwen-audio-") else {}

    def _recognize_recording(self, pcm: bytes) -> str:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm)
        audio = {"data": base64.b64encode(buf.getvalue()).decode("ascii"), "format": "wav"}
        resp = self._client().multimodal.chat.create(
            model=self.model,
            messages=[{"role": "user", "content": [{"type": "input_audio", "input_audio": audio}]}],
            parameters={"format": "wav", "sample_rate": SAMPLE_RATE, **self._vocabulary(self.model)},
            timeout=self.final_timeout_s, max_retries=0,
            raw=True,  # the SDK's parsed reply is a chat completion, which has no field for the transcript
        )
        return str(resp.json()["output"]["text"] or "")

    def _stream(self, model: str, chunks: Iterator[bytes], on_partial: Callable[[str], None]) -> str:
        extra = self._vocabulary(model)
        # ``timeout`` is the socket's idle timeout per receive (not a cap on the utterance length)
        rec = self._client().audio.asr.recognize(model=model, format="pcm", sample_rate=SAMPLE_RATE, timeout=self.timeout_s,
                                                 **({"parameters": extra} if extra else {}))
        rec.start()
        send_err: List[BaseException] = []

        def send() -> None:
            try:
                for chunk in chunks:
                    rec.send_audio_frame(chunk)
            except BaseException as exc:  # surfaced after the result loop
                send_err.append(exc)
            finally:
                try:
                    rec.stop()
                except BaseException as exc:
                    send_err.append(exc)

        sender = threading.Thread(target=send, name="voice-dashscope-send", daemon=True)
        sender.start()
        done: List[str] = []
        cur = ""
        try:
            for r in rec.results():
                s = r.get_sentence() or {}
                text = str(s.get("text") or "")
                if r.is_sentence_end():
                    done.append(text)
                    cur = ""
                else:
                    cur = text
                on_partial("".join(done) + cur)
        finally:
            try:
                rec.close()
            except Exception:
                pass
        sender.join(timeout=1.0)
        if send_err:
            raise VoiceError(f"DashScope: {send_err[0]}")
        return "".join(done) + cur


class GeminiLiveProvider:
    """Gemini Live API transcription (``google-genai``), push-to-talk: manual activity start / end."""

    name = "gemini"

    def __init__(self, api_key: str, *, model: str = DEFAULT_GEMINI_MODEL, language_codes: Sequence[str] = (),
                 timeout_s: float = 8.0, client_factory: Optional[Callable[..., Any]] = None) -> None:
        self.api_key = api_key
        self.model = model or DEFAULT_GEMINI_MODEL
        self.language_codes = list(language_codes)
        self.timeout_s = float(timeout_s)
        self._client_factory = client_factory

    def _client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key=self.api_key)
        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VoiceError("Gemini voice input needs the SDK: pip install -e '.[mac,voice]'") from exc
        return genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta"})

    def transcribe(self, chunks: Iterator[bytes], on_partial: Callable[[str], None]) -> str:
        import asyncio

        return asyncio.run(self._run(chunks, on_partial))

    async def _run(self, chunks: Iterator[bytes], on_partial: Callable[[str], None]) -> str:
        import asyncio

        from google.genai import types  # type: ignore[import-not-found]

        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(language_codes=self.language_codes),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)),
        )
        loop = asyncio.get_running_loop()
        finals: List[str] = []
        interim = ""
        ended = False  # all audio sent: a completion flag from now on means the transcript is final
        async with self._client().aio.live.connect(model=self.model, config=config) as session:

            async def send() -> None:
                nonlocal ended
                await session.send_realtime_input(activity_start=types.ActivityStart())
                it = iter(chunks)
                while True:
                    chunk = await loop.run_in_executor(None, next, it, None)
                    if chunk is None:
                        break
                    await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={SAMPLE_RATE}"))
                ended = True
                await session.send_realtime_input(activity_end=types.ActivityEnd())

            sender = asyncio.create_task(send())

            async def receive() -> None:
                nonlocal interim
                while True:  # the SDK's receive() ends after each turn_complete
                    async for msg in session.receive():
                        sc = getattr(msg, "server_content", None)
                        if sc is None:
                            continue
                        it = getattr(sc, "interim_input_transcription", None)
                        if it is not None and getattr(it, "text", None):
                            interim = str(it.text)
                            on_partial("".join(finals) + interim)
                        fin = getattr(sc, "input_transcription", None)
                        if fin is not None and getattr(fin, "text", None) is not None:
                            finals.append(str(fin.text or ""))
                            interim = ""
                            on_partial("".join(finals))
                        if getattr(sc, "turn_complete", False) or getattr(sc, "generation_complete", False):
                            # receive() itself does not stop on generation_complete alone
                            if ended and (finals or getattr(sc, "turn_complete", False)):
                                return

            recv = asyncio.create_task(receive())
            try:
                await sender  # raises if sending failed
                # audio is over: the service now owes us the final transcript
                try:
                    await asyncio.wait_for(recv, timeout=self.timeout_s)
                except asyncio.TimeoutError:
                    if not finals or interim:  # nothing, or an unfinished segment: do not send half a sentence
                        raise
            finally:
                if not recv.done():
                    recv.cancel()
        return "".join(finals) or interim


def providers_from_env(primary: str = "dashscope", fallback: str = "gemini", *, dashscope_model: str = "",
                       gemini_model: str = "", hotwords: str = "", env: Optional[Dict[str, str]] = None) -> List[Provider]:
    """Providers in the order to try them, skipping the ones without credentials."""
    e = os.environ if env is None else env
    out: List[Provider] = []
    for name in [primary, fallback]:
        if not name or name == "none" or any(p.name == name for p in out):
            continue
        if name == "dashscope" and e.get("DASHSCOPE_API_KEY"):
            out.append(DashScopeProvider(e["DASHSCOPE_API_KEY"], model=dashscope_model or DEFAULT_DASHSCOPE_MODEL,
                                         workspace=e.get("DASHSCOPE_WORKSPACE") or None,
                                         region=e.get("DASHSCOPE_REGION") or None, hotwords=parse_hotwords(hotwords)))
        elif name == "gemini" and (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY")):
            out.append(GeminiLiveProvider(e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "",
                                          model=gemini_model or DEFAULT_GEMINI_MODEL))
    return out


# ---------------------------------------------------------------------------
# Controller (main thread API; worker thread for recognition)
# ---------------------------------------------------------------------------


class VoiceSink(Protocol):
    """UI side, always called on the main thread (via ``post``)."""

    def on_voice_state(self, state: str, text: str) -> None: ...

    def on_voice_final(self, text: str) -> None: ...

    def on_voice_error(self, message: str) -> None: ...


class VoiceInput:
    """Push-to-talk state machine: ``idle`` -> ``listening`` -> ``recognizing`` -> ``idle``.

    ``set_hold(True)`` (= :meth:`ConsoleCore.set_dictating`) is called on :meth:`press` and
    ``set_hold(False)`` once the outcome is delivered (after ``on_voice_final`` has queued the text),
    so the agent never runs on between "I'm speaking" and "here is what I said".
    """

    def __init__(self, *, providers: Callable[[], Sequence[Provider]], sink: VoiceSink, set_hold: Callable[[bool], None],
                 post: Callable[[Callable[[], None]], None], mic_factory: Optional[Callable[[Callable[[bytes], None]], Microphone]] = None,
                 log: Callable[[str], None] = print, recognize_timeout_s: float = 30.0,
                 provider_timeout_s: float = 10.0,
                 thread_factory: Optional[Callable[..., Any]] = None) -> None:
        self._providers = providers
        self.sink = sink
        self.set_hold = set_hold
        self.post = post
        self.mic_factory = mic_factory or (lambda cb: AutoMicrophone(cb, log=self.log))
        self.log = log
        self.recognize_timeout_s = float(recognize_timeout_s)
        # per service, counted from the key release: a silent service must leave time for the fallback
        self.provider_timeout_s = float(provider_timeout_s)
        self._thread_factory = thread_factory or (lambda target, name: threading.Thread(target=target, name=name, daemon=True))
        self.state = "idle"
        self.text = ""
        self._gen = 0
        self._tape: Optional[AudioTape] = None
        self._mic: Optional[Microphone] = None
        self._released_at: Optional[float] = None

    # -- main thread -----------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.state != "idle"

    def press(self) -> None:
        if self.state != "idle":
            return
        providers = list(self._providers())
        if not providers:
            self.sink.on_voice_error("Voice input: no speech service configured — set DASHSCOPE_API_KEY (and DASHSCOPE_WORKSPACE) or GEMINI_API_KEY.")
            return
        self._gen += 1
        gen = self._gen
        tape = AudioTape()
        self._tape = tape
        self.set_hold(True)
        self._set_state("listening", "")
        try:
            mic = self.mic_factory(tape.append)
            mic.start()
        except Exception as exc:
            tape.close()
            self._tape = None
            self._finish(gen, None, str(exc) if isinstance(exc, VoiceError) else f"Microphone error: {short_error(exc)}")
            return
        self._mic = mic
        self._thread_factory(lambda: self._work(gen, tape, providers), "voice-asr").start()

    def release(self) -> None:
        if self.state != "listening":
            return
        self._stop_mic()
        if self._tape is not None:
            self._tape.close()
        self._released_at = time.monotonic()
        self._set_state("recognizing", self.text)

    def toggle(self) -> None:
        if self.state == "idle":
            self.press()
        elif self.state == "listening":
            self.release()

    def cancel(self) -> None:
        """Esc / stop: drop this utterance (a late transcript is ignored) and release the hold."""
        if self.state == "idle":
            return
        self._stop_mic()
        if self._tape is not None:
            self._tape.close()
        self._gen += 1  # results of the cancelled run no longer match
        self._finish(self._gen, None, None)

    def check_timeout(self, now: Optional[float] = None) -> None:
        """Failure detector, polled by the UI timer: the service never answered after release."""
        if self.state != "recognizing" or self._released_at is None:
            return
        if (time.monotonic() if now is None else now) - self._released_at >= self.recognize_timeout_s:
            self._gen += 1
            self._finish(self._gen, None, f"Voice input: no answer from the speech service within {self.recognize_timeout_s:.0f} s.")

    # -- internals -------------------------------------------------------------

    def _stop_mic(self) -> None:
        mic, self._mic = self._mic, None
        if mic is not None:
            try:
                mic.stop()
            except Exception as exc:  # pragma: no cover
                self.log(f"[voice] mic stop failed: {exc!r}")

    def _set_state(self, state: str, text: str) -> None:
        self.state, self.text = state, text
        self.sink.on_voice_state(state, text)

    def _finish(self, gen: int, text: Optional[str], error: Optional[str]) -> None:
        """Main thread. Deliver the outcome of run ``gen`` (ignored if it is stale)."""
        if gen != self._gen or self.state == "idle":
            return
        self._stop_mic()
        if self._tape is not None:
            self._tape.close()  # failed with the key still down: wake any thread following the recording
        self._tape = None
        self._released_at = None
        try:
            if error:
                self.log(f"[voice] {error}")
                self.sink.on_voice_error(error)
            elif text:
                self.sink.on_voice_final(text)
        finally:
            self._set_state("idle", "")
            self.set_hold(False)

    def _partial(self, gen: int, text: str) -> None:
        if gen == self._gen and self.state in ("listening", "recognizing"):
            self.text = text
            self.sink.on_voice_state(self.state, text)

    def _attempt(self, gen: int, p: Provider, tape: AudioTape) -> str:
        """Run one provider; give up on it ``provider_timeout_s`` after the audio ended (or after it
        started, for a fallback started later). An abandoned provider's late output is ignored."""
        done = threading.Event()
        box: Dict[str, Any] = {}
        live = [True]

        def partial(text: str) -> None:
            self.post(lambda: self._partial(gen, text) if live[0] else None)

        def run() -> None:
            try:
                box["text"] = p.transcribe(tape.reader(), partial)
            except Exception as exc:
                box["error"] = exc
            finally:
                done.set()

        threading.Thread(target=run, name=f"voice-{p.name}", daemon=True).start()
        ended: Optional[float] = None
        while not done.wait(0.05):
            if gen != self._gen:
                break
            if ended is None and tape.closed:
                ended = time.monotonic()
            if ended is not None and time.monotonic() - ended >= self.provider_timeout_s:
                break
        live[0] = False
        if "error" in box:
            raise box["error"]
        if "text" not in box:
            raise VoiceError(f"no answer within {self.provider_timeout_s:.0f} s")
        return str(box["text"] or "")

    def _work(self, gen: int, tape: AudioTape, providers: Sequence[Provider]) -> None:
        """Worker thread: try each provider on the (replayed) recording."""
        errors: List[str] = []
        for p in providers:
            if gen != self._gen:
                return
            try:
                text = self._attempt(gen, p, tape)
            except Exception as exc:
                if gen != self._gen:
                    return
                msg = short_error(exc)
                errors.append(f"{p.name}: {msg}")
                self.log(f"[voice] {p.name} failed: {msg}")
                continue
            text = text.strip()
            if not text and tape.nbytes() < FRAME_BYTES:
                self.post(lambda: self._finish(gen, None, "Voice input: no audio recorded (key released too soon?)."))
            elif not text:
                self.post(lambda: self._finish(gen, None, "Voice input: no speech recognized."))
            else:
                self.post(lambda: self._finish(gen, text, None))
            return
        self.post(lambda: self._finish(gen, None, "Voice input failed — " + "; ".join(errors)))


__all__ = [
    "AVMicrophone",
    "AudioTape",
    "AutoMicrophone",
    "DEFAULT_DASHSCOPE_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "DashScopeProvider",
    "Framer",
    "GeminiLiveProvider",
    "Resampler",
    "VoiceError",
    "VoiceInput",
    "mic_authorization",
    "providers_from_env",
    "request_mic_access",
    "short_error",
]
