from types import SimpleNamespace

import numpy as np
from PIL import Image

from skydive.mac.console import TaskScopedBackend, target_pixels_changed
from skydive.mac.console_config import FIELD_BY_KEY, defaults
from skydive.protocol.ir import parse_action_text


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (704, 1280, 3), dtype=np.uint8))


def _patched(img, box, value=255):
    a = np.asarray(img).copy()
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1] = value
    return Image.fromarray(a)


CLICK = parse_action_text("click(143,253)")  # pixel (183, 178): cell row 5, col 5


def test_target_pixels_changed():
    f = _frame()
    assert not target_pixels_changed(CLICK, f, f)
    assert not target_pixels_changed(CLICK, f, _patched(f, (489, 73, 535, 85)))  # far away (nav bar)
    assert target_pixels_changed(CLICK, f, _patched(f, (180, 170, 200, 190)))  # on the target
    assert target_pixels_changed(CLICK, None, f)  # unknown -> strict
    zoom = parse_action_text("zoom(600,600,700,700)")
    assert zoom.bbox is not None
    assert target_pixels_changed(zoom, f, _patched(f, (800, 440, 840, 470)))


class _Guard:
    tau_target_changed = 0.06


class _Inner:
    def __init__(self):
        self.guard = _Guard()
        self._session = SimpleNamespace(_runner=SimpleNamespace(guard=self.guard))
        self.seen = []

    def verify_action(self, action, seq, pre, fresh, ts, *, user_input_pending=False):
        self.seen.append(self.guard.tau_target_changed)
        return "ok"


def test_task_scoped_backend_target_guard_modes():
    f = _frame()
    far = _patched(f, (489, 73, 535, 85))
    near = _patched(f, (180, 170, 200, 190))
    inner = _Inner()
    b = TaskScopedBackend(inner)
    assert b.target_guard == "off"
    b.verify_action(CLICK, 1, f, near, 1.0)
    b.target_guard = "pixel"
    b.verify_action(CLICK, 2, f, far, 1.0)
    b.verify_action(CLICK, 3, f, near, 1.0)
    b.target_guard = "strict"
    b.verify_action(CLICK, 4, f, far, 1.0)
    assert inner.seen == [float("inf"), float("inf"), 0.06, 0.06]
    assert inner.guard.tau_target_changed == 0.06  # always restored


def test_task_scoped_backend_without_guard_is_untouched():
    class Plain:
        def verify_action(self, *a, **k):
            return "plain"

    b = TaskScopedBackend(Plain())
    assert b.verify_action(CLICK, 1, _frame(), _frame(1), 1.0) == "plain"


def test_target_guard_setting_defaults_off():
    f = FIELD_BY_KEY["target_guard"]
    assert f.section == "safety" and f.hot
    assert defaults()["target_guard"] == "off"
