"""External teacher API client (Muze) with caching, load balancing, and cost tracking."""

from .client import (
    MuzeAPIError,
    MuzeTeacherClient,
    ResponseCache,
    TeacherResponse,
    encode_image_bytes,
    encode_image_path,
    load_env_file,
)
from .cost_tracker import CostSummary, CostTracker, UsageRecord
from .prompts import (
    PHASE1_SYSTEM_PROMPT,
    PHASE3_REPRODUCER_SYSTEM_PROMPT,
    PHASE3_REWRITER_SYSTEM_PROMPT,
    S4_NOTE_SYSTEM_PROMPT,
    build_onestreamer_onset_messages,
    build_onestreamer_predictability_messages,
    build_phase1_step_messages,
    build_phase3_reproducer_messages,
    build_phase3_rewrite_messages,
    build_s4_note_messages,
)

__all__ = [
    "CostSummary",
    "CostTracker",
    "MuzeAPIError",
    "MuzeTeacherClient",
    "PHASE1_SYSTEM_PROMPT",
    "PHASE3_REPRODUCER_SYSTEM_PROMPT",
    "PHASE3_REWRITER_SYSTEM_PROMPT",
    "ResponseCache",
    "S4_NOTE_SYSTEM_PROMPT",
    "TeacherResponse",
    "UsageRecord",
    "build_onestreamer_onset_messages",
    "build_onestreamer_predictability_messages",
    "build_phase1_step_messages",
    "build_phase3_reproducer_messages",
    "build_phase3_rewrite_messages",
    "build_s4_note_messages",
    "encode_image_bytes",
    "encode_image_path",
    "load_env_file",
]
