"""Lightweight screen capture and pure-NumPy grid pixel gating for macOS thin clients.

Zero ``torch`` / ``transformers`` imports:
- :class:`MacScreenCapturer` supports modern macOS 14+/15 Sequoia ``ScreenCaptureKit``
  (with zero deprecated ``CGWindowListCreateImage`` calls), built-in
  ``/usr/sbin/screencapture`` fallback, and cross-platform ``mss``.
- :func:`resize_to_grid` enforces Qwen's 128x32 pure-scale ``BICUBIC`` geometry
  (ZERO letterbox padding, ZERO cropping).
- :class:`GridPixelGate` provides lightweight pure-NumPy 32x32 grid change detection
  for skipping unchanged frames and running the local ``+16.7ms`` Fresh-Frame Guard.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, List, Optional, Set, Tuple, Union

import numpy as np
from PIL import Image

from skydive.perception.resize import smart_resize_128x32
from skydive.protocol.ir import ActionStep

MERGED_PATCH_PIXELS: int = 32
QUAD_WIDTH_PIXELS: int = 128
DEFAULT_TARGET_SIZE: Tuple[int, int] = (1280, 704)
DEFAULT_ZOOM_SIZE: Optional[Tuple[int, int]] = None
DEFAULT_MAX_ZOOM_TOKENS: int = 880  # Matches training 448..880 visual tokens (caps skinny crops <= 880 tok)


def crop_norm_bbox(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
    *,
    target_size: Optional[Tuple[int, int]] = DEFAULT_ZOOM_SIZE,
    max_zoom_tokens: int = DEFAULT_MAX_ZOOM_TOKENS,
) -> Image.Image:
    """Crop a normalized ``[0, 1]`` (or ``0..1000``) bounding box from a high-res raw frame.

    Designed for Option A native region zoom (``zoom(x1,y1,x2,y2)``) on macOS Retina / 4K
    displays: crops directly from the unscaled raw screenshot and resizes to a ``128x32``-aligned
    high-res canvas preserving the crop's native aspect ratio via :func:`smart_resize_128x32`
    when ``target_size is None``, capped at ``<= max_zoom_tokens`` (default ``880`` tokens,
    matching training & ``eval_zoom_20`` `448..880` visual tokens).
    """
    x1, y1, x2, y2 = [float(c) for c in bbox]
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.0:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    x1 = min(1.0, max(0.0, x1))
    y1 = min(1.0, max(0.0, y1))
    x2 = min(1.0, max(0.0, x2))
    y2 = min(1.0, max(0.0, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid zoom bbox {bbox!r}: expected x1 < x2 and y1 < y2")

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    w, h = rgb.size
    left = max(0, min(w - 1, int(round(x1 * w))))
    top = max(0, min(h - 1, int(round(y1 * h))))
    right = max(left + 1, min(w, int(round(x2 * w))))
    bottom = max(top + 1, min(h, int(round(y2 * h))))
    cropped = rgb.crop((left, top, right, bottom))
    if target_size is None:
        max_px = max(1, int(max_zoom_tokens)) * MERGED_PATCH_PIXELS * MERGED_PATCH_PIXELS
        eff_size = smart_resize_128x32(cropped.width, cropped.height, preset="default", max_pixels=max_px)
        return resize_to_grid(cropped, target_size=eff_size)
    return resize_to_grid(cropped, target_size=target_size)


def validate_target_size(target_size: Tuple[int, int]) -> Tuple[int, int]:
    """Validate that ``target_size`` is positive and ``128x32`` aligned."""
    tw, th = int(target_size[0]), int(target_size[1])
    if tw <= 0 or th <= 0 or tw % QUAD_WIDTH_PIXELS != 0 or th % MERGED_PATCH_PIXELS != 0:
        raise ValueError(
            f"target_size=({tw}, {th}) must have width % 128 == 0 and height % 32 == 0"
        )
    return (tw, th)


def resize_to_grid(
    image: Image.Image,
    target_size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Pure-scale ``BICUBIC`` resize to exact ``128x32``-aligned dimensions.

    When ``target_size is None``, uses :func:`smart_resize_128x32` to preserve the frame's
    native aspect ratio (e.g., 16:10 Retina ``2880x1800`` -> ``1280x800``; 16:9 -> ``1280x704``).
    ZERO letterbox padding and ZERO cropping, matching SkyDuplex visual geometry.
    """
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    if target_size is None:
        tw, th = smart_resize_128x32(rgb.width, rgb.height, preset="default")
    else:
        tw, th = validate_target_size(target_size)
    if rgb.size == (tw, th):
        return rgb
    return rgb.resize((tw, th), resample=Image.Resampling.BICUBIC)


def _cgimage_to_pil(cg_image: Any, quartz: Any) -> Image.Image:
    """Convert a macOS ``CGImageRef`` into an RGB :class:`PIL.Image.Image`."""
    width = int(quartz.CGImageGetWidth(cg_image))
    height = int(quartz.CGImageGetHeight(cg_image))
    bytes_per_row = int(quartz.CGImageGetBytesPerRow(cg_image))
    bits_per_pixel = int(quartz.CGImageGetBitsPerPixel(cg_image))
    provider = quartz.CGImageGetDataProvider(cg_image)
    raw_data = quartz.CGDataProviderCopyData(provider)
    buf = bytes(raw_data)

    if bits_per_pixel == 32:
        arr = np.frombuffer(buf, dtype=np.uint8)
        arr = arr[: height * bytes_per_row].reshape((height, bytes_per_row))
        pixels = arr[:, : width * 4].reshape((height, width, 4))
        # Determine BGRA vs RGBA via CGBitmapInfo byte order flags when exposed
        bitmap_info = int(quartz.CGImageGetBitmapInfo(cg_image)) if hasattr(quartz, "CGImageGetBitmapInfo") else 0
        byte_order_mask = getattr(quartz, "kCGBitmapByteOrderMask", 0x7000)
        order_32_little = getattr(quartz, "kCGBitmapByteOrder32Little", 0x2000)
        if (bitmap_info & byte_order_mask) == order_32_little:
            # Standard macOS ScreenCaptureKit format: 32-bit little-endian BGRA
            rgb = pixels[:, :, [2, 1, 0]].copy()
        else:
            rgb = pixels[:, :, :3].copy()
        return Image.fromarray(rgb, mode="RGB")

    if bits_per_pixel == 24:
        arr = np.frombuffer(buf, dtype=np.uint8)
        arr = arr[: height * bytes_per_row].reshape((height, bytes_per_row))
        rgb = arr[:, : width * 3].reshape((height, width, 3)).copy()
        return Image.fromarray(rgb, mode="RGB")

    raise RuntimeError(f"Unsupported CGImage bits_per_pixel={bits_per_pixel}")


class MacScreenCapturer:
    """Cross-platform screen capturer prioritizing modern macOS ScreenCaptureKit.

    Backends (in ``backend="auto"`` priority order):
    1. ``screencapturekit``: macOS 14+/15 Sequoia modern API via
       ``pyobjc-framework-ScreenCaptureKit`` (``SCShareableContent`` +
       ``SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_``
       bridged synchronously via :class:`threading.Event`). Zero deprecated
       ``CGWindowListCreateImage`` calls.
    2. ``screencapture``: macOS built-in ``/usr/sbin/screencapture -x -D <idx> -t jpg``
       subprocess (works on Sequoia with zero extra packages).
    3. ``mss``: fast cross-platform capture fallback.
    """

    VALID_BACKENDS = ("auto", "screencapturekit", "screencapture", "mss")

    def __init__(
        self,
        *,
        backend: str = "auto",
        display_index: int = 0,
        display_id: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None,
        capture_timeout_s: float = 5.0,
    ) -> None:
        if backend not in self.VALID_BACKENDS:
            raise ValueError(
                f"Unsupported capture backend {backend!r}; expected one of {self.VALID_BACKENDS}"
            )
        self.requested_backend = backend
        self.display_index = max(0, int(display_index))
        self.display_id = display_id
        self.target_size: Optional[Tuple[int, int]] = (
            validate_target_size(target_size) if target_size is not None else None
        )
        self.capture_timeout_s = float(capture_timeout_s)
        # Transient ScreenCaptureKit timeouts (e.g. another process capturing at the same
        # time) are retried so one hiccup cannot end a live session.
        self.capture_retries = 3
        self.capture_retry_backoff_s = 0.3

        self._sck_mod: Optional[Any] = None
        self._quartz_mod: Optional[Any] = None
        self._mss_ctx: Optional[Any] = None
        self._screencapture_bin: Optional[str] = None
        self.last_raw_image: Optional[Image.Image] = None
        self.backend = self._resolve_backend(backend)

        # Windows that must never reach the model (e.g. the ``--viz`` overlay).
        # Only the ScreenCaptureKit backend can filter windows; other backends
        # rely on ``NSWindowSharingNone`` set by the window owner.
        self.excluded_window_ids: Set[int] = set()
        self.exclude_current_process_windows: bool = False
        self.last_excluded_window_ids: List[int] = []

    def _can_use_screencapturekit(self) -> bool:
        if sys.platform != "darwin":
            return False
        try:
            import Quartz as _quartz  # type: ignore[import-not-found]
            import ScreenCaptureKit as _sck  # type: ignore[import-not-found]

            if hasattr(_sck, "SCShareableContent") and hasattr(_sck, "SCScreenshotManager"):
                self._sck_mod = _sck
                self._quartz_mod = _quartz
                return True
        except ImportError:
            return False
        return False

    def _find_screencapture_bin(self) -> Optional[str]:
        if sys.platform != "darwin":
            return None
        if os.path.isfile("/usr/sbin/screencapture"):
            return "/usr/sbin/screencapture"
        return shutil.which("screencapture")

    def _can_use_mss(self) -> bool:
        try:
            import mss  # type: ignore[import-not-found]  # noqa: F401

            return True
        except ImportError:
            return False

    def _resolve_backend(self, requested: str) -> str:
        if requested == "screencapturekit":
            if not self._can_use_screencapturekit():
                raise RuntimeError(
                    "ScreenCaptureKit backend requires macOS 14+ with "
                    "'pyobjc-framework-ScreenCaptureKit' and 'pyobjc-framework-Quartz'."
                )
            return "screencapturekit"
        if requested == "screencapture":
            bin_path = self._find_screencapture_bin()
            if bin_path is None:
                raise RuntimeError(
                    "'screencapture' backend requires macOS /usr/sbin/screencapture."
                )
            self._screencapture_bin = bin_path
            return "screencapture"
        if requested == "mss":
            if not self._can_use_mss():
                raise RuntimeError("mss backend requested, but 'mss' is not installed.")
            return "mss"

        # requested == "auto"
        if self._can_use_screencapturekit():
            return "screencapturekit"
        bin_path = self._find_screencapture_bin()
        if bin_path is not None:
            self._screencapture_bin = bin_path
            return "screencapture"
        if self._can_use_mss():
            return "mss"
        return "unavailable"

    def _capture_screencapturekit(self) -> Image.Image:
        assert self._sck_mod is not None and self._quartz_mod is not None
        sck = self._sck_mod
        quartz = self._quartz_mod

        content_evt = threading.Event()
        content_box: dict[str, Any] = {"content": None, "error": None}

        def _on_content(shareable_content: Any, error: Any) -> None:
            content_box["content"] = shareable_content
            content_box["error"] = error
            content_evt.set()

        sck.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
            False,
            True,
            _on_content,
        )
        if not content_evt.wait(timeout=self.capture_timeout_s):
            raise TimeoutError("Timed out waiting for ScreenCaptureKit SCShareableContent.")
        if content_box["error"] is not None:
            raise RuntimeError(f"SCShareableContent failed: {content_box['error']}")

        content = content_box["content"]
        displays = list(content.displays()) if content is not None else []
        if not displays:
            raise RuntimeError("ScreenCaptureKit returned zero active displays.")

        target_display = None
        if self.display_id is not None:
            for d in displays:
                if int(d.displayID()) == int(self.display_id):
                    target_display = d
                    break
        if target_display is None:
            idx = min(self.display_index, len(displays) - 1)
            target_display = displays[idx]

        content_filter = sck.SCContentFilter.alloc().initWithDisplay_excludingWindows_(
            target_display, self._sck_excluded_windows(content)
        )
        cfg = sck.SCStreamConfiguration.alloc().init()
        if hasattr(cfg, "setShowsCursor_"):
            cfg.setShowsCursor_(True)
        if hasattr(cfg, "setScalesToFit_"):
            cfg.setScalesToFit_(True)
        # Capture at display native dimensions (capture_frame handles exact 128x32 bicubic resize)
        if hasattr(cfg, "setWidth_") and hasattr(target_display, "width"):
            cfg.setWidth_(max(1, int(target_display.width())))
        if hasattr(cfg, "setHeight_") and hasattr(target_display, "height"):
            cfg.setHeight_(max(1, int(target_display.height())))

        shot_evt = threading.Event()
        shot_box: dict[str, Any] = {"image": None, "error": None}

        def _on_image(cg_image: Any, error: Any) -> None:
            shot_box["image"] = cg_image
            shot_box["error"] = error
            shot_evt.set()

        sck.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
            content_filter,
            cfg,
            _on_image,
        )
        if not shot_evt.wait(timeout=self.capture_timeout_s):
            raise TimeoutError("Timed out waiting for SCScreenshotManager frame capture.")
        if shot_box["error"] is not None:
            raise RuntimeError(f"SCScreenshotManager capture failed: {shot_box['error']}")
        if shot_box["image"] is None:
            raise RuntimeError(
                "SCScreenshotManager returned None; verify macOS Screen Recording permission."
            )
        return _cgimage_to_pil(shot_box["image"], quartz)

    def _sck_excluded_windows(self, content: Any) -> List[Any]:
        """Return the ``SCWindow`` objects to drop from the capture filter."""
        wanted = {int(w) for w in self.excluded_window_ids}
        own_pid = os.getpid() if self.exclude_current_process_windows else None
        excluded: List[Any] = []
        if wanted or own_pid is not None:
            for win in list(content.windows() or []) if content is not None else []:
                try:
                    if int(win.windowID()) in wanted:
                        excluded.append(win)
                        continue
                    if own_pid is not None:
                        app = win.owningApplication()
                        if app is not None and int(app.processID()) == own_pid:
                            excluded.append(win)
                except Exception:
                    continue
        self.last_excluded_window_ids = [int(w.windowID()) for w in excluded]
        return excluded

    def _capture_screencapture_cli(self) -> Image.Image:
        bin_path = self._screencapture_bin or "/usr/sbin/screencapture"
        fd, tmp_path = tempfile.mkstemp(prefix="skyduplex_cap_", suffix=".jpg")
        os.close(fd)
        try:
            cmd = [
                bin_path,
                "-x",
                "-D",
                str(self.display_index + 1),
                "-t",
                "jpg",
                tmp_path,
            ]
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=self.capture_timeout_s,
            )
            with Image.open(tmp_path) as img:
                return img.convert("RGB")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _capture_mss(self) -> Image.Image:
        if self._mss_ctx is None:
            import mss  # type: ignore[import-not-found]

            self._mss_ctx = mss.mss()
        monitors = self._mss_ctx.monitors
        # monitors[0] is all screens combined; physical monitors start at index 1
        mon_idx = self.display_index + 1
        if mon_idx >= len(monitors):
            mon_idx = 1 if len(monitors) > 1 else 0
        shot = self._mss_ctx.grab(monitors[mon_idx])
        return Image.frombytes("RGB", shot.size, shot.rgb)

    def capture_raw(self) -> Image.Image:
        """Capture one full RGB screenshot from the selected backend before grid resizing."""
        if self.backend == "screencapturekit":
            for attempt in range(self.capture_retries + 1):
                try:
                    return self._capture_screencapturekit()
                except TimeoutError:
                    if attempt >= self.capture_retries:
                        raise
                    time.sleep(self.capture_retry_backoff_s * (attempt + 1))
        if self.backend == "screencapture":
            return self._capture_screencapture_cli()
        if self.backend == "mss":
            return self._capture_mss()
        raise RuntimeError(
            "No screen capture backend is available. On macOS install "
            "'pyobjc-framework-ScreenCaptureKit' (or ensure /usr/sbin/screencapture exists); "
            "on Linux/Windows install 'mss'."
        )

    def capture_frame(
        self,
        *,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Image.Image:
        """Capture one frame and pure-scale ``BICUBIC`` resize to exact ``128x32`` grid.

        When both ``target_size`` and ``self.target_size`` are ``None``, preserves native
        display aspect ratio via :func:`smart_resize_128x32`.
        Caches the full-resolution unscaled screenshot on :attr:`last_raw_image` so
        ``zoom(x1,y1,x2,y2)`` crops preserve native Retina / 4K pixel sharpness.
        """
        size = self.target_size if target_size is None else validate_target_size(target_size)
        raw = self.capture_raw()
        self.last_raw_image = raw
        return resize_to_grid(raw, target_size=size)

    def crop_last_raw(
        self,
        bbox: Tuple[float, float, float, float],
        *,
        fallback_image: Optional[Image.Image] = None,
        target_size: Optional[Tuple[int, int]] = DEFAULT_ZOOM_SIZE,
    ) -> Image.Image:
        """Crop ``bbox`` from the latest native Retina raw screenshot (or ``fallback_image``)."""
        src = self.last_raw_image if self.last_raw_image is not None else fallback_image
        if src is None:
            src = self.capture_raw()
            self.last_raw_image = src
        return crop_norm_bbox(src, bbox, target_size=target_size)

    def close(self) -> None:
        if self._mss_ctx is not None:
            try:
                self._mss_ctx.close()
            except Exception:
                pass
            self._mss_ctx = None

    def __enter__(self) -> "MacScreenCapturer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False


@dataclass
class PixelGateResult:
    """Output from pure-NumPy :class:`GridPixelGate` frame evaluation."""

    dirty_cells: List[Tuple[int, int]]
    dirty_ratio: float
    is_clean: bool
    is_keyframe: bool
    mean_l1: float
    max_l1: float
    max_cos_dist: float


def _target_grid_cells(step: ActionStep, grid_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Return target bbox cells if present, else ``3x3`` grid neighborhood around ``(x, y)``."""
    h_dim, w_dim = grid_hw
    cells: set[Tuple[int, int]] = set()
    if step.bbox is not None:
        x1, y1, x2, y2 = step.bbox
        r_lo = max(0, int(y1 * h_dim))
        r_hi = min(h_dim - 1, int(y2 * h_dim))
        c_lo = max(0, int(x1 * w_dim))
        c_hi = min(w_dim - 1, int(x2 * w_dim))
        for r in range(r_lo, r_hi + 1):
            for c in range(c_lo, c_hi + 1):
                cells.add((r, c))
    elif step.has_point:
        assert step.x is not None and step.y is not None
        cr = min(h_dim - 1, max(0, int(step.y * h_dim)))
        cc = min(w_dim - 1, max(0, int(step.x * w_dim)))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h_dim and 0 <= nc < w_dim:
                    cells.add((nr, nc))
    return sorted(cells)


class GridPixelGate:
    """Pure-NumPy lightweight ``32x32`` RGB grid gate and local Fresh-Frame Guard.

    Maintains ``belief_ref`` RGB patches over an ``[H_m, W_m]`` grid (default ``22x40``
    for ``1280x704`` frames with ``32x32`` cells) with ZERO ``torch`` dependency:
    - Computes per-cell normalized L1 and cosine distance against ``belief_ref``.
    - Detects clean frames (0 dirty cells -> skip vision payload and emit heartbeat!).
    - Tracks dirty ratio for keyframe / compaction thresholds.
    - Provides :meth:`check_target_changed` over the target ``3x3`` neighborhood (or bbox)
      for the local ``+16.7ms`` Fresh-Frame Guard.
    """

    def __init__(
        self,
        grid_hw: Tuple[int, int] = (22, 40),
        *,
        cell_px: int = MERGED_PATCH_PIXELS,
        tau_cell_l1: float = 0.03,
        tau_cell_cos: float = 0.015,
        keyframe_dirty_ratio: float = 0.40,
        tau_target_changed: float = 0.06,
    ) -> None:
        h_m, w_m = int(grid_hw[0]), int(grid_hw[1])
        if h_m <= 0 or w_m <= 0:
            raise ValueError(f"grid_hw must be positive, got {(h_m, w_m)}")
        if cell_px <= 0:
            raise ValueError(f"cell_px must be positive, got {cell_px}")

        self.grid_hw: Tuple[int, int] = (h_m, w_m)
        self.cell_px: int = int(cell_px)
        self.tau_cell_l1: float = float(tau_cell_l1)
        self.tau_cell_cos: float = float(tau_cell_cos)
        self.keyframe_dirty_ratio: float = float(keyframe_dirty_ratio)
        self.tau_target_changed: float = float(tau_target_changed)
        self.belief_ref: Optional[np.ndarray] = None  # [H_m, W_m, cell_px*cell_px*3] float32

    @property
    def expected_size(self) -> Tuple[int, int]:
        """Expected ``(width, height)`` in pixels."""
        return (self.grid_hw[1] * self.cell_px, self.grid_hw[0] * self.cell_px)

    def reset(self) -> None:
        self.belief_ref = None

    def _to_rgb_array(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        exp_w, exp_h = self.expected_size
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB") if image.mode != "RGB" else image
            if rgb.size != (exp_w, exp_h):
                rgb = rgb.resize((exp_w, exp_h), resample=Image.Resampling.BICUBIC)
            return np.asarray(rgb, dtype=np.float32) / 255.0

        arr = np.asarray(image)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D RGB image array, got shape {arr.shape}")
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[2] != 3:
            raise ValueError(f"Expected 3 RGB channels, got shape {arr.shape}")
        if arr.shape[0] != exp_h or arr.shape[1] != exp_w:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
            pil = Image.fromarray(u8, mode="RGB").resize(
                (exp_w, exp_h), resample=Image.Resampling.BICUBIC
            )
            return np.asarray(pil, dtype=np.float32) / 255.0

        arr_f = arr.astype(np.float32, copy=False)
        if not np.issubdtype(arr.dtype, np.floating) or float(arr_f.max(initial=0.0)) > 1.0:
            arr_f = arr_f / 255.0
        return np.clip(arr_f, 0.0, 1.0)

    def _extract_patches(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """Convert frame to ``[H_m, W_m, cell_px*cell_px*3]`` float32 patches in ``[0, 1]``."""
        arr = self._to_rgb_array(image)
        h_m, w_m = self.grid_hw
        c = self.cell_px
        # [H_m, c, W_m, c, 3] -> [H_m, W_m, c*c*3]
        patches = arr.reshape(h_m, c, w_m, c, 3).transpose(0, 2, 1, 3, 4)
        return patches.reshape(h_m, w_m, c * c * 3)

    @staticmethod
    def _compute_cell_metrics(
        ref_patches: np.ndarray,
        cur_patches: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(l1_map, cos_dist_map)`` of shape ``[H_m, W_m]``."""
        l1_map = np.mean(np.abs(cur_patches - ref_patches), axis=-1)

        dot = np.sum(ref_patches * cur_patches, axis=-1, dtype=np.float64)
        n_ref = np.sqrt(np.sum(ref_patches * ref_patches, axis=-1, dtype=np.float64))
        n_cur = np.sqrt(np.sum(cur_patches * cur_patches, axis=-1, dtype=np.float64))
        denom = n_ref * n_cur

        exact_equal = l1_map == 0.0
        both_zero = (n_ref < 1e-6) & (n_cur < 1e-6)
        one_zero = (n_ref < 1e-6) ^ (n_cur < 1e-6)

        safe_denom = np.where(denom > 1e-12, denom, 1.0)
        cos_sim = np.clip(dot / safe_denom, -1.0, 1.0)
        cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
        cos_dist = np.where(exact_equal | both_zero, 0.0, np.where(one_zero, 1.0, cos_dist))
        return l1_map.astype(np.float32), cos_dist.astype(np.float32)

    def update(
        self,
        image: Union[Image.Image, np.ndarray],
        *,
        force_keyframe: bool = False,
    ) -> PixelGateResult:
        """Compare incoming frame against ``belief_ref`` and update dirty cells."""
        # Dynamically adopt 128x32-aligned geometry on aspect-ratio / monitor changes.
        if isinstance(image, Image.Image):
            iw, ih = image.size
        else:
            arr_shape = np.asarray(image).shape
            ih, iw = (int(arr_shape[0]), int(arr_shape[1])) if len(arr_shape) >= 2 else (0, 0)
        if (
            iw > 0
            and ih > 0
            and iw % QUAD_WIDTH_PIXELS == 0
            and ih % self.cell_px == 0
        ):
            new_hw = (ih // self.cell_px, iw // self.cell_px)
            if new_hw != self.grid_hw:
                self.grid_hw = new_hw
                self.belief_ref = None

        cur = self._extract_patches(image)
        h_m, w_m = self.grid_hw
        total_cells = h_m * w_m

        if self.belief_ref is None or force_keyframe:
            if self.belief_ref is not None:
                l1_map, cos_map = self._compute_cell_metrics(self.belief_ref, cur)
                mean_l1 = float(np.mean(l1_map))
                max_l1 = float(np.max(l1_map))
                max_cos = float(np.max(cos_map))
            else:
                mean_l1 = 1.0
                max_l1 = 1.0
                max_cos = 1.0
            self.belief_ref = cur.copy()
            all_cells = [(r, c) for r in range(h_m) for c in range(w_m)]
            return PixelGateResult(
                dirty_cells=all_cells,
                dirty_ratio=1.0,
                is_clean=False,
                is_keyframe=True,
                mean_l1=mean_l1,
                max_l1=max_l1,
                max_cos_dist=max_cos,
            )

        l1_map, cos_map = self._compute_cell_metrics(self.belief_ref, cur)
        dirty_mask = (l1_map >= self.tau_cell_l1) | (cos_map >= self.tau_cell_cos)
        rows, cols = np.nonzero(dirty_mask)
        dirty_cells = [(int(r), int(c)) for r, c in zip(rows.tolist(), cols.tolist())]
        dirty_ratio = len(dirty_cells) / float(total_cells)
        is_clean = len(dirty_cells) == 0
        is_keyframe = dirty_ratio >= self.keyframe_dirty_ratio

        if is_keyframe:
            self.belief_ref = cur.copy()
        elif not is_clean:
            self.belief_ref[dirty_mask] = cur[dirty_mask]

        return PixelGateResult(
            dirty_cells=dirty_cells,
            dirty_ratio=dirty_ratio,
            is_clean=is_clean,
            is_keyframe=is_keyframe,
            mean_l1=float(np.mean(l1_map)),
            max_l1=float(np.max(l1_map)),
            max_cos_dist=float(np.max(cos_map)),
        )

    def check_target_changed(
        self,
        pre_img: Union[Image.Image, np.ndarray],
        fresh_img: Union[Image.Image, np.ndarray],
        step: ActionStep,
        *,
        tau: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Check whether the target ``3x3`` grid neighborhood (or bbox) changed between frames.

        Returns ``(changed, max_drift)`` where ``max_drift`` is the max over target cells of
        ``max(l1_diff, cos_dist)`` so both brightness shifts and structural changes are caught.
        """
        threshold = self.tau_target_changed if tau is None else float(tau)
        cells = _target_grid_cells(step, self.grid_hw)
        if not cells:
            return (False, 0.0)

        pre_patches = self._extract_patches(pre_img)
        fresh_patches = self._extract_patches(fresh_img)
        l1_map, cos_map = self._compute_cell_metrics(pre_patches, fresh_patches)

        rows = np.array([r for r, _ in cells], dtype=np.int64)
        cols = np.array([c for _, c in cells], dtype=np.int64)
        drift = np.maximum(l1_map[rows, cols], cos_map[rows, cols])
        max_drift = float(np.max(drift))
        return (max_drift > threshold, max_drift)


__all__ = [
    "DEFAULT_TARGET_SIZE",
    "GridPixelGate",
    "MERGED_PATCH_PIXELS",
    "MacScreenCapturer",
    "PixelGateResult",
    "QUAD_WIDTH_PIXELS",
    "resize_to_grid",
    "validate_target_size",
]
