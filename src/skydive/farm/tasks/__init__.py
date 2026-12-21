"""Task templates (100 train + 16 eval-only) and automated 3-gate anti-cheat validator."""

from .templates import (
    ALL_TEMPLATES,
    EVAL_TEMPLATES,
    TRAIN_TEMPLATES,
    TaskTemplate,
    get_template,
    list_templates,
)
from .validator import (
    GateResult,
    TemplateValidationReport,
    validate_all_templates,
    validate_template_three_gates,
)

__all__ = [
    "ALL_TEMPLATES",
    "EVAL_TEMPLATES",
    "GateResult",
    "TRAIN_TEMPLATES",
    "TaskTemplate",
    "TemplateValidationReport",
    "get_template",
    "list_templates",
    "validate_all_templates",
    "validate_template_three_gates",
]
