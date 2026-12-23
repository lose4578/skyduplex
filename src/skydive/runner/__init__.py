"""Public API for Skydive stateful streaming runner, fresh-frame guard, and 16K compaction.

Uses PEP 562 lazy loading so importing torch-free compaction policy (`CompactionConfig`,
`SyncCompactor`) or action ledger / silence controllers (`ActionLedgerEntry`,
`DualSilenceController`) never eagerly imports ``torch``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Tuple

if TYPE_CHECKING:
    from skydive.runner.compaction import (
        CompactedPrefix,
        CompactionConfig,
        CompactionMetrics,
        SyncCompactor,
    )
    from skydive.runner.guard import (
        BACKOFF_SCHEDULE_SEC,
        ActionLedgerEntry,
        DualSilenceController,
        FreshFrameGuard,
        GuardDecision,
        SilenceTransition,
        say_expects_user_reply,
    )
    from skydive.runner.stateful_runner import (
        CLAUSE_PUNCTUATION,
        GUI_SYSTEM_PROMPT,
        S4_GUI_SYSTEM_PROMPT,
        VIDEO_SYSTEM_PROMPT,
        InferenceMode,
        MicroTurnOutput,
        RunnerConfig,
        StatefulSessionRunner,
        verify_incremental_logit_parity,
    )

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CompactedPrefix": ("skydive.runner.compaction", "CompactedPrefix"),
    "CompactionConfig": ("skydive.runner.compaction", "CompactionConfig"),
    "CompactionMetrics": ("skydive.runner.compaction", "CompactionMetrics"),
    "SyncCompactor": ("skydive.runner.compaction", "SyncCompactor"),
    "BACKOFF_SCHEDULE_SEC": ("skydive.runner.guard", "BACKOFF_SCHEDULE_SEC"),
    "ActionLedgerEntry": ("skydive.runner.guard", "ActionLedgerEntry"),
    "DualSilenceController": ("skydive.runner.guard", "DualSilenceController"),
    "FreshFrameGuard": ("skydive.runner.guard", "FreshFrameGuard"),
    "GuardDecision": ("skydive.runner.guard", "GuardDecision"),
    "SilenceTransition": ("skydive.runner.guard", "SilenceTransition"),
    "say_expects_user_reply": ("skydive.runner.guard", "say_expects_user_reply"),
    "CLAUSE_PUNCTUATION": ("skydive.runner.stateful_runner", "CLAUSE_PUNCTUATION"),
    "GUI_SYSTEM_PROMPT": ("skydive.runner.stateful_runner", "GUI_SYSTEM_PROMPT"),
    "S4_GUI_SYSTEM_PROMPT": ("skydive.runner.stateful_runner", "S4_GUI_SYSTEM_PROMPT"),
    "VIDEO_SYSTEM_PROMPT": ("skydive.runner.stateful_runner", "VIDEO_SYSTEM_PROMPT"),
    "InferenceMode": ("skydive.runner.stateful_runner", "InferenceMode"),
    "MicroTurnOutput": ("skydive.runner.stateful_runner", "MicroTurnOutput"),
    "RunnerConfig": ("skydive.runner.stateful_runner", "RunnerConfig"),
    "StatefulSessionRunner": ("skydive.runner.stateful_runner", "StatefulSessionRunner"),
    "verify_incremental_logit_parity": ("skydive.runner.stateful_runner", "verify_incremental_logit_parity"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__))


__all__ = [
    "ActionLedgerEntry",
    "BACKOFF_SCHEDULE_SEC",
    "CLAUSE_PUNCTUATION",
    "CompactedPrefix",
    "CompactionConfig",
    "CompactionMetrics",
    "DualSilenceController",
    "FreshFrameGuard",
    "GUI_SYSTEM_PROMPT",
    "GuardDecision",
    "InferenceMode",
    "MicroTurnOutput",
    "RunnerConfig",
    "S4_GUI_SYSTEM_PROMPT",
    "SilenceTransition",
    "StatefulSessionRunner",
    "SyncCompactor",
    "VIDEO_SYSTEM_PROMPT",
    "say_expects_user_reply",
    "verify_incremental_logit_parity",
]
