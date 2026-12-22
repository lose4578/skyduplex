"""Demo capture & continuous 30fps recording utilities (strictly opt-in, zero impact on eval/training)."""

from skydive.demo.continuous_capture import (
    ContinuousDemoRecorder,
    DEMO_ANIM_CSS,
    DEMO_CURSOR_INIT_JS,
    execute_playwright_action_smooth,
    stream_continuous_video_frames,
)

__all__ = [
    "ContinuousDemoRecorder",
    "DEMO_ANIM_CSS",
    "DEMO_CURSOR_INIT_JS",
    "execute_playwright_action_smooth",
    "stream_continuous_video_frames",
]
