"""Self-hosted deterministic zero-external-network web apps for Bucket 1 replay farm."""

from .registry import (
    APP_SPECS,
    AppSpec,
    EVAL_MODAL_TEMPLATES,
    EVAL_ONLY_APPS,
    S3ModalTemplate,
    THEME_PRESETS,
    TRAIN_APPS,
    TRAIN_MODAL_TEMPLATES,
    build_initial_state,
    get_app_spec,
)
from .server import DeterministicAppServer, start_app_server
from .ui_shared import VISIBLE_A11Y_JS

__all__ = [
    "APP_SPECS",
    "AppSpec",
    "DeterministicAppServer",
    "EVAL_MODAL_TEMPLATES",
    "EVAL_ONLY_APPS",
    "S3ModalTemplate",
    "THEME_PRESETS",
    "TRAIN_APPS",
    "TRAIN_MODAL_TEMPLATES",
    "VISIBLE_A11Y_JS",
    "build_initial_state",
    "get_app_spec",
    "start_app_server",
]
