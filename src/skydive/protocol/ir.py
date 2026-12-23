"""Coordinate-Agnostic Intermediate Representation (IR) and native coordinate renderers.

Blueprint §1.2, §4.3, §5.1, §8.2 (G5):
- Store all GUI labels in normalized `[0.0, 1.0]` float coordinates alongside original
  `width`, `height`, and accessibility semantics (`a11y_id`, `role`, `name`).
- Render to model-native coordinates only at packing/inference time, configurable by
  Stage 0 G5 result (`0-1000`, `0-999`, `pixel`, `0-1`, and `xy` vs `yx` ordering).
- Support both streaming atomic `<|act|>...<|/act|>` formatting (<= 28 tokens even under
  per-digit tokenization) and Bucket 3 non-streaming single-turn tool-call formatting.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from skydive.protocol.tokens import ACT_END, ACT_START


class CoordFormat(str, Enum):
    NORM_1000 = "0-1000"
    NORM_999 = "0-999"
    PIXEL = "pixel"
    FLOAT_01 = "0-1"


class CoordOrder(str, Enum):
    XY = "xy"
    YX = "yx"


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MIDDLE_CLICK = "middle_click"
    MOVE = "move"
    DRAG = "drag"
    SCROLL = "scroll"
    TYPE = "type"
    KEY = "key"
    HOTKEY = "hotkey"
    CLICK_AND_TYPE = "click_and_type"
    SELECT = "select"
    TERMINATE = "terminate"
    REFUSE = "refuse"
    ZOOM = "zoom"
    ZOOM_CLICK = "zoom_click"
    ZOOM_DOUBLE_CLICK = "zoom_double_click"
    ZOOM_RIGHT_CLICK = "zoom_right_click"


def map_zoom_to_global(
    u: float,
    v: float,
    bbox: Tuple[float, float, float, float],
    *,
    local_scale: float = 1000.0,
) -> Tuple[float, float]:
    """Deterministically map local zoom-canvas coords `(u, v)` -> global normalized `(x, y)` in `[0, 1]`.

    Option A Active Foveation contract (`#545`):
    - `bbox` may be passed either in normalized `[0, 1]` floats `(x1, y1, x2, y2)` or
      `0..1000` integer/float coords (auto-normalized when any value > 1.0).
    - `(u, v)` may be passed in `[0, local_scale]` (default `[0, 1000]`) or normalized `[0, 1]`
      when `local_scale == 1.0`.
    """
    x1, y1, x2, y2 = [float(c) for c in bbox]
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.0:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"Invalid zoom bbox {bbox}; expected 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    un = min(1.0, max(0.0, float(u) / float(local_scale)))
    vn = min(1.0, max(0.0, float(v) / float(local_scale)))
    xg = min(1.0, max(0.0, x1 + un * (x2 - x1)))
    yg = min(1.0, max(0.0, y1 + vn * (y2 - y1)))
    return (xg, yg)


@dataclass(frozen=True)
class CoordConfig:
    """Native coordinate formatting config selected by Stage 0 Gate G5."""

    coord_format: CoordFormat = CoordFormat.NORM_1000
    coord_order: CoordOrder = CoordOrder.XY
    decimals: int = 4

    def _format_scalar(self, norm_val: float, dim_pixels: int) -> Union[int, str]:
        clamped = min(1.0, max(0.0, float(norm_val)))
        if self.coord_format == CoordFormat.NORM_1000:
            return int(round(clamped * 1000.0))
        if self.coord_format == CoordFormat.NORM_999:
            return int(round(clamped * 999.0))
        if self.coord_format == CoordFormat.PIXEL:
            return int(round(clamped * max(dim_pixels - 1, 1)))
        if self.coord_format == CoordFormat.FLOAT_01:
            return f"{clamped:.{self.decimals}f}"
        raise ValueError(f"Unsupported coord_format: {self.coord_format}")

    def _parse_scalar(self, raw_val: float, dim_pixels: int) -> float:
        val = float(raw_val)
        if self.coord_format == CoordFormat.NORM_1000:
            norm = val / 1000.0
        elif self.coord_format == CoordFormat.NORM_999:
            norm = val / 999.0
        elif self.coord_format == CoordFormat.PIXEL:
            norm = val / float(max(dim_pixels - 1, 1))
        elif self.coord_format == CoordFormat.FLOAT_01:
            norm = val
        else:
            raise ValueError(f"Unsupported coord_format: {self.coord_format}")
        return min(1.0, max(0.0, norm))

    def render_point(
        self,
        x: float,
        y: float,
        width: int,
        height: int,
    ) -> Tuple[Union[int, str], Union[int, str]]:
        """Convert normalized `(x, y)` in `[0, 1]` to native coordinate pair."""
        rx = self._format_scalar(x, width)
        ry = self._format_scalar(y, height)
        if self.coord_order == CoordOrder.XY:
            return (rx, ry)
        return (ry, rx)

    def parse_point(
        self,
        first: float,
        second: float,
        width: int,
        height: int,
    ) -> Tuple[float, float]:
        """Convert model-emitted native coordinates back into normalized `(x, y)` in `[0, 1]`."""
        if self.coord_order == CoordOrder.XY:
            return (
                self._parse_scalar(first, width),
                self._parse_scalar(second, height),
            )
        return (
            self._parse_scalar(second, width),
            self._parse_scalar(first, height),
        )

    def render_bbox(
        self,
        bbox: Tuple[float, float, float, float],
        width: int,
        height: int,
    ) -> Tuple[Union[int, str], Union[int, str], Union[int, str], Union[int, str]]:
        x1, y1, x2, y2 = bbox
        p1 = self.render_point(x1, y1, width, height)
        p2 = self.render_point(x2, y2, width, height)
        return (p1[0], p1[1], p2[0], p2[1])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coord_format": self.coord_format.value,
            "coord_order": self.coord_order.value,
            "decimals": self.decimals,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoordConfig":
        return cls(
            coord_format=CoordFormat(data.get("coord_format", CoordFormat.NORM_1000.value)),
            coord_order=CoordOrder(data.get("coord_order", CoordOrder.XY.value)),
            decimals=int(data.get("decimals", 4)),
        )


def _check_unit_coord(name: str, val: Optional[float]) -> None:
    if val is None:
        return
    if not (0.0 <= float(val) <= 1.0):
        raise ValueError(f"Coordinate {name}={val} must be normalized in [0.0, 1.0]")


@dataclass
class ActionStep:
    """Coordinate-Agnostic GUI action step."""

    action_type: str
    width: int = 1280
    height: int = 704
    x: Optional[float] = None
    y: Optional[float] = None
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    a11y_id: Optional[str] = None
    role: Optional[str] = None
    name: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    t_feasible_ms: Optional[float] = None
    t_exec_ms: Optional[float] = None
    step_id: Optional[int] = None
    is_non_idempotent: bool = False
    think: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.action_type, ActionType):
            self.action_type = self.action_type.value
        if self.bbox is not None:
            self.bbox = tuple(float(v) for v in self.bbox)  # type: ignore[assignment]
        self.validate()

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"width and height must be positive, got ({self.width}, {self.height})")
        _check_unit_coord("x", self.x)
        _check_unit_coord("y", self.y)
        _check_unit_coord("end_x", self.end_x)
        _check_unit_coord("end_y", self.end_y)
        if self.bbox is not None:
            if len(self.bbox) != 4:
                raise ValueError(f"bbox must have 4 elements, got {self.bbox}")
            for label, v in zip(("x1", "y1", "x2", "y2"), self.bbox):
                _check_unit_coord(f"bbox.{label}", v)
            if self.bbox[0] > self.bbox[2] or self.bbox[1] > self.bbox[3]:
                raise ValueError(f"Invalid bbox ordering: {self.bbox}")

    @property
    def has_point(self) -> bool:
        return self.x is not None and self.y is not None

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Check whether normalized `(x, y)` hits this step's target bbox (for 32+32 eval)."""
        if self.bbox is None:
            return False
        x1, y1, x2, y2 = self.bbox
        return (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin)

    def render_action_text(
        self,
        coord_config: CoordConfig = CoordConfig(),
        wrap_tags: bool = True,
    ) -> str:
        """Render compact atomic action string for streaming `<|act|>...<|/act|>` blocks."""
        atype = self.action_type
        if atype in (
            ActionType.CLICK.value,
            ActionType.DOUBLE_CLICK.value,
            ActionType.RIGHT_CLICK.value,
            ActionType.MIDDLE_CLICK.value,
            ActionType.MOVE.value,
            ActionType.ZOOM_CLICK.value,
            ActionType.ZOOM_DOUBLE_CLICK.value,
            ActionType.ZOOM_RIGHT_CLICK.value,
        ):
            if self.x is None or self.y is None:
                raise ValueError(f"Action {atype} requires (x, y)")
            c0, c1 = coord_config.render_point(self.x, self.y, self.width, self.height)
            body = f"{atype}({c0},{c1})"
        elif atype == ActionType.ZOOM.value:
            if self.bbox is not None:
                bx1, by1, bx2, by2 = coord_config.render_bbox(self.bbox, self.width, self.height)
            elif None not in (self.x, self.y, self.end_x, self.end_y):
                bx1, by1 = coord_config.render_point(self.x, self.y, self.width, self.height)  # type: ignore[arg-type]
                bx2, by2 = coord_config.render_point(self.end_x, self.end_y, self.width, self.height)  # type: ignore[arg-type]
            else:
                raise ValueError("zoom action requires bbox=(x1,y1,x2,y2) or (x,y,end_x,end_y)")
            body = f"zoom({bx1},{by1},{bx2},{by2})"
        elif atype == ActionType.DRAG.value:
            if None in (self.x, self.y, self.end_x, self.end_y):
                raise ValueError("drag action requires x, y, end_x, end_y")
            c0, c1 = coord_config.render_point(self.x, self.y, self.width, self.height)  # type: ignore[arg-type]
            e0, e1 = coord_config.render_point(self.end_x, self.end_y, self.width, self.height)  # type: ignore[arg-type]
            body = f"drag({c0},{c1},{e0},{e1})"
        elif atype == ActionType.SCROLL.value:
            if self.x is None or self.y is None:
                raise ValueError("scroll action requires x, y")
            c0, c1 = coord_config.render_point(self.x, self.y, self.width, self.height)
            dy = int(self.params.get("dy", self.params.get("amount", -300)))
            dx = int(self.params.get("dx", 0))
            body = f"scroll({c0},{c1},{dy})" if dx == 0 else f"scroll({c0},{c1},{dx},{dy})"
        elif atype == ActionType.TYPE.value:
            text = str(self.params.get("text", ""))
            body = f"type({json.dumps(text, ensure_ascii=False)})"
        elif atype == ActionType.KEY.value:
            key = str(self.params.get("key", ""))
            body = f"key({json.dumps(key, ensure_ascii=False)})"
        elif atype == ActionType.HOTKEY.value:
            keys = self.params.get("keys", [])
            combo = "+".join(str(k) for k in keys) if isinstance(keys, (list, tuple)) else str(keys)
            body = f"hotkey({json.dumps(combo, ensure_ascii=False)})"
        elif atype == ActionType.CLICK_AND_TYPE.value:
            if self.x is None or self.y is None:
                raise ValueError("click_and_type requires x, y")
            c0, c1 = coord_config.render_point(self.x, self.y, self.width, self.height)
            text = str(self.params.get("text", ""))
            body = f"click({c0},{c1});type({json.dumps(text, ensure_ascii=False)})"
        elif atype == ActionType.SELECT.value:
            if self.x is None or self.y is None:
                raise ValueError("select action requires x, y")
            c0, c1 = coord_config.render_point(self.x, self.y, self.width, self.height)
            val = str(self.params.get("value", self.params.get("text", "")))
            body = f"select({c0},{c1},{json.dumps(val, ensure_ascii=False)})"
        elif atype == ActionType.TERMINATE.value:
            status = str(self.params.get("status", "success"))
            body = f"terminate({json.dumps(status, ensure_ascii=False)})"
        elif atype == ActionType.REFUSE.value:
            reason = str(self.params.get("reason", "target_not_found"))
            body = f"refuse({json.dumps(reason, ensure_ascii=False)})"
        else:
            payload = json.dumps(self.params, ensure_ascii=False, separators=(",", ":"))
            body = f"{atype}({payload})"

        if wrap_tags:
            return f"{ACT_START}{body}{ACT_END}"
        return body

    def render_static_tool_call(
        self,
        coord_config: CoordConfig = CoordConfig(),
        tool_name: str = "computer_use",
    ) -> str:
        """Render non-streaming single-turn Qwen tool call (strictly for Bucket 3 AgentNet).

        No timestamps, no ledger, no `<|act|>` streaming protocol tokens.
        """
        args: Dict[str, Any] = {"action": self.action_type}
        if self.x is not None and self.y is not None:
            c0, c1 = coord_config.render_point(self.x, self.y, self.width, self.height)
            args["coordinate"] = [c0, c1]
        if self.end_x is not None and self.end_y is not None:
            e0, e1 = coord_config.render_point(self.end_x, self.end_y, self.width, self.height)
            args["coordinate2"] = [e0, e1]
        for k, v in self.params.items():
            args[k] = v
        payload = json.dumps({"name": tool_name, "arguments": args}, ensure_ascii=False)
        return f"<tool_call>\n{payload}\n</tool_call>"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.bbox is not None:
            d["bbox"] = list(self.bbox)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionStep":
        d = dict(data)
        if d.get("bbox") is not None:
            d["bbox"] = tuple(d["bbox"])
        return cls(**d)


_POINT_ACT_RE = re.compile(
    r"^(click|double_click|right_click|middle_click|move|zoom_click|zoom_double_click|zoom_right_click)\s*\(\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)$",
    re.DOTALL,
)
_ZOOM_RE = re.compile(
    r"^zoom\s*\(\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)$",
    re.DOTALL,
)
_DRAG_RE = re.compile(
    r"^drag\s*\(\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)$",
    re.DOTALL,
)
_SCROLL_RE = re.compile(
    r"^scroll\s*\(\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)(?:\s*,\s*(-?[0-9]+(?:\.[0-9]+)?))?\s*\)$",
    re.DOTALL,
)
_CLICK_AND_TYPE_RE = re.compile(
    r"^click\s*\(\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)\s*;\s*type\s*\((.*)\)$",
    re.DOTALL,
)
_SELECT_RE = re.compile(
    r"^select\s*\(\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(.*)\)$",
    re.DOTALL,
)
_STR_ACT_RE = re.compile(r"^(type|key|hotkey|terminate|refuse)\s*\((.*)\)$", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_STRIP_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_STATIC_ACTION_ALIASES: Dict[str, str] = {
    "left_click": ActionType.CLICK.value,
    "mouse_move": ActionType.MOVE.value,
    "left_click_drag": ActionType.DRAG.value,
}


def _parse_string_arg(raw: str, *, allow_sequence: bool = False, allow_bare: bool = False) -> Any:
    """Parse a JSON string argument, falling back to ``ast.literal_eval`` (and optional bare token)."""
    s = raw.strip()
    try:
        val = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        try:
            val = ast.literal_eval(s)
        except (SyntaxError, ValueError) as exc:
            if allow_bare and s:
                return s.strip("\"'")
            raise ValueError(f"Unable to parse action string literal argument: {raw!r}") from exc
    if isinstance(val, str):
        return val
    if allow_sequence and isinstance(val, (list, tuple)) and all(isinstance(x, str) for x in val):
        return list(val)
    raise ValueError(f"Expected string literal argument, got {type(val).__name__}: {raw!r}")


def parse_action_text(
    text: str,
    width: int = 1280,
    height: int = 704,
    coord_config: CoordConfig = CoordConfig(),
) -> ActionStep:
    """Parse `<|act|>...<|/act|>` (with optional preceding `<think>...</think>`) into normalized `ActionStep`."""
    body = text.strip()
    if ACT_START in body:
        body = body.split(ACT_START, 1)[1]
    if ACT_END in body:
        body = body.split(ACT_END, 1)[0]
    body = body.strip()

    m = _CLICK_AND_TYPE_RE.match(body)
    if m:
        x, y = coord_config.parse_point(float(m.group(1)), float(m.group(2)), width, height)
        typed = _parse_string_arg(m.group(3))
        return ActionStep(
            action_type=ActionType.CLICK_AND_TYPE.value,
            width=width,
            height=height,
            x=x,
            y=y,
            params={"text": typed},
        )

    m = _SELECT_RE.match(body)
    if m:
        x, y = coord_config.parse_point(float(m.group(1)), float(m.group(2)), width, height)
        val = _parse_string_arg(m.group(3))
        return ActionStep(
            action_type=ActionType.SELECT.value,
            width=width,
            height=height,
            x=x,
            y=y,
            params={"value": val, "text": val},
        )

    m = _POINT_ACT_RE.match(body)
    if m:
        x, y = coord_config.parse_point(float(m.group(2)), float(m.group(3)), width, height)
        return ActionStep(action_type=m.group(1), width=width, height=height, x=x, y=y)

    m = _ZOOM_RE.match(body)
    if m:
        x1, y1 = coord_config.parse_point(float(m.group(1)), float(m.group(2)), width, height)
        x2, y2 = coord_config.parse_point(float(m.group(3)), float(m.group(4)), width, height)
        if not (x1 < x2 and y1 < y2):
            raise ValueError(f"Invalid zoom bbox ordering in {text!r}: ({x1},{y1},{x2},{y2})")
        return ActionStep(
            action_type=ActionType.ZOOM.value,
            width=width,
            height=height,
            x=x1,
            y=y1,
            end_x=x2,
            end_y=y2,
            bbox=(x1, y1, x2, y2),
        )

    m = _DRAG_RE.match(body)
    if m:
        x, y = coord_config.parse_point(float(m.group(1)), float(m.group(2)), width, height)
        ex, ey = coord_config.parse_point(float(m.group(3)), float(m.group(4)), width, height)
        return ActionStep(
            action_type=ActionType.DRAG.value,
            width=width,
            height=height,
            x=x,
            y=y,
            end_x=ex,
            end_y=ey,
        )

    m = _SCROLL_RE.match(body)
    if m:
        x, y = coord_config.parse_point(float(m.group(1)), float(m.group(2)), width, height)
        if m.group(4) is not None:
            params: Dict[str, Any] = {
                "dx": int(round(float(m.group(3)))),
                "dy": int(round(float(m.group(4)))),
            }
        else:
            params = {"dy": int(round(float(m.group(3))))}
        return ActionStep(
            action_type=ActionType.SCROLL.value,
            width=width,
            height=height,
            x=x,
            y=y,
            params=params,
        )

    m = _STR_ACT_RE.match(body)
    if m:
        atype = m.group(1)
        val = _parse_string_arg(
            m.group(2),
            allow_sequence=(atype == "hotkey"),
            allow_bare=(atype in ("refuse", "terminate", "key", "hotkey")),
        )
        if atype == "type":
            params = {"text": val}
        elif atype == "key":
            params = {"key": val}
        elif atype == "hotkey":
            params = {"keys": val.split("+") if isinstance(val, str) else list(val)}
        elif atype == "refuse":
            params = {"reason": val}
        else:
            params = {"status": val}
        return ActionStep(action_type=atype, width=width, height=height, params=params)

    raise ValueError(f"Unable to parse action string: {text!r}")


def parse_static_tool_call(
    text: str,
    width: int = 1280,
    height: int = 704,
    coord_config: CoordConfig = CoordConfig(),
) -> ActionStep:
    """Parse Bucket 3 static single-turn ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``."""
    m = _TOOL_CALL_RE.search(text)
    if m is not None:
        payload_str = m.group(1).strip()
    else:
        payload_str = _THINK_STRIP_RE.sub("", text).strip()

    try:
        payload = json.loads(payload_str)
    except (json.JSONDecodeError, ValueError):
        try:
            payload = ast.literal_eval(payload_str)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Unable to parse static tool call payload: {text!r}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Static tool call payload must be a JSON object, got {type(payload).__name__}")

    if "arguments" in payload:
        args = payload["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                try:
                    args = ast.literal_eval(args)
                except (SyntaxError, ValueError) as exc:
                    raise ValueError(f"Unable to parse tool_call arguments string: {args!r}") from exc
        if not isinstance(args, dict):
            raise ValueError(f"tool_call 'arguments' must be a dict, got {type(args).__name__}")
    else:
        args = payload

    raw_action = args.get("action")
    if not raw_action and "arguments" in payload:
        tool_name = payload.get("name")
        if isinstance(tool_name, str) and tool_name.strip() and tool_name.strip() != "computer_use":
            raw_action = tool_name
    if not isinstance(raw_action, str) or not raw_action.strip():
        raise ValueError(f"Missing 'action' field in static tool call: {text!r}")
    action_type = _STATIC_ACTION_ALIASES.get(raw_action.strip(), raw_action.strip())

    x: Optional[float] = None
    y: Optional[float] = None
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    consumed_keys = {"action", "coordinate", "point", "start_coordinate", "coordinate2", "end_coordinate", "point2"}

    coord = args.get("coordinate")
    if coord is None:
        coord = args.get("point")
    if coord is None:
        coord = args.get("start_coordinate")
    if coord is not None:
        if not isinstance(coord, (list, tuple)) or len(coord) != 2:
            raise ValueError(f"Expected 2-element coordinate in tool_call, got {coord!r}")
        x, y = coord_config.parse_point(float(coord[0]), float(coord[1]), width, height)
    elif args.get("x") is not None and args.get("y") is not None:
        x, y = coord_config.parse_point(float(args["x"]), float(args["y"]), width, height)
        consumed_keys.update({"x", "y"})

    coord2 = args.get("coordinate2")
    if coord2 is None:
        coord2 = args.get("end_coordinate")
    if coord2 is None:
        coord2 = args.get("point2")
    if coord2 is not None:
        if not isinstance(coord2, (list, tuple)) or len(coord2) != 2:
            raise ValueError(f"Expected 2-element coordinate2 in tool_call, got {coord2!r}")
        end_x, end_y = coord_config.parse_point(float(coord2[0]), float(coord2[1]), width, height)

    params: Dict[str, Any] = {k: v for k, v in args.items() if k not in consumed_keys}
    if action_type == ActionType.HOTKEY.value and isinstance(params.get("keys"), str):
        params["keys"] = params["keys"].split("+")

    return ActionStep(
        action_type=action_type,
        width=width,
        height=height,
        x=x,
        y=y,
        end_x=end_x,
        end_y=end_y,
        params=params,
    )


_QUOTED_RE = re.compile(r"""['"]([^'"]+)['"]""")
_POINT_REQUIRED = {
    ActionType.CLICK.value, ActionType.DOUBLE_CLICK.value, ActionType.RIGHT_CLICK.value, ActionType.MIDDLE_CLICK.value,
    ActionType.MOVE.value, ActionType.DRAG.value, ActionType.CLICK_AND_TYPE.value, ActionType.SELECT.value,
}
_STREAMING_TOOL_CALL_TYPES = _POINT_REQUIRED | {
    ActionType.SCROLL.value, ActionType.TYPE.value, ActionType.KEY.value, ActionType.HOTKEY.value,
}


def _tool_call_keys(raw: Any) -> List[str]:
    """Key names from a tool-call ``key`` / ``keys`` value: ``"enter"``, ``"cmd+space"``,
    ``["cmd", "space"]`` or leaked AgentNet code such as ``"pyautogui.hotkey(['cmd', 'space'])"``."""
    if isinstance(raw, (list, tuple)):
        keys = [str(k) for k in raw]
    elif isinstance(raw, str):
        s = raw.strip()
        if "(" in s and (s.startswith("pyautogui") or s.startswith("hotkey") or s.startswith("press")):
            keys = _QUOTED_RE.findall(s)
        elif "+" in s and len(s) > 1:
            keys = s.split("+")
        else:
            keys = [s]
    else:
        keys = []
    return [k.strip().lower() for k in keys if k and k.strip()]


def parse_streaming_tool_call(
    text: str,
    width: int = 1280,
    height: int = 704,
    coord_config: CoordConfig = CoordConfig(),
) -> Optional[ActionStep]:
    """A complete ``<tool_call>{...}</tool_call>`` the model emitted *inside the streaming protocol*
    (the Bucket 3 single-turn format leaking into a live session) as the same executable
    :class:`ActionStep` an ``<|act|>`` block would give, or ``None`` when it is not a usable GUI action.

    Normalises what the leak actually produces: ``key`` values holding raw ``pyautogui.hotkey([...])``
    code or ``a+b`` combos become ``hotkey`` / ``key``; ``type`` with a coordinate becomes
    ``click_and_type``. Coordinates use ``coord_config`` exactly like ``<|act|>`` (0-1000 by default)."""
    if "<tool_call>" not in text or "</tool_call>" not in text:
        return None
    try:
        step = parse_static_tool_call(text, width=width, height=height, coord_config=coord_config)
    except (ValueError, TypeError):
        return None
    atype = step.action_type
    params = dict(step.params)
    if atype in (ActionType.KEY.value, ActionType.HOTKEY.value):
        keys = _tool_call_keys(params.get("keys", params.get("key")))
        if not keys:
            return None
        if len(keys) > 1:
            atype, params = ActionType.HOTKEY.value, {"keys": keys}
        else:
            atype, params = ActionType.KEY.value, {"key": keys[0]}
    elif atype == ActionType.TYPE.value:
        if not isinstance(params.get("text"), str):
            return None
        params = {"text": params["text"]}
        if step.x is not None and step.y is not None:
            atype = ActionType.CLICK_AND_TYPE.value
    if atype not in _STREAMING_TOOL_CALL_TYPES:
        return None
    if atype in _POINT_REQUIRED and (step.x is None or step.y is None):
        return None
    if atype == ActionType.DRAG.value and (step.end_x is None or step.end_y is None):
        return None
    return ActionStep(action_type=atype, width=step.width, height=step.height, x=step.x, y=step.y,
                      end_x=step.end_x, end_y=step.end_y, params=params)


@dataclass
class TrajectoryIR:
    """Coordinate-Agnostic trajectory container shared across farm, open-datasets, and cache."""

    trajectory_id: str
    source: str
    bucket: str
    is_commercial_clean: bool
    instruction: str
    width: int = 1280
    height: int = 704
    fps: float = 30.0
    steps: List[ActionStep] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    video_path: Optional[str] = None
    image_path: Optional[str] = None
    scenario_type: str = "regular"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "source": self.source,
            "bucket": self.bucket,
            "is_commercial_clean": self.is_commercial_clean,
            "instruction": self.instruction,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "steps": [s.to_dict() for s in self.steps],
            "events": list(self.events),
            "video_path": self.video_path,
            "image_path": self.image_path,
            "scenario_type": self.scenario_type,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrajectoryIR":
        return cls(
            trajectory_id=str(data["trajectory_id"]),
            source=str(data["source"]),
            bucket=str(data["bucket"]),
            is_commercial_clean=bool(data["is_commercial_clean"]),
            instruction=str(data["instruction"]),
            width=int(data.get("width", 1280)),
            height=int(data.get("height", 704)),
            fps=float(data.get("fps", 30.0)),
            steps=[ActionStep.from_dict(s) for s in data.get("steps", [])],
            events=list(data.get("events", [])),
            video_path=data.get("video_path"),
            image_path=data.get("image_path"),
            scenario_type=str(data.get("scenario_type", "regular")),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> "TrajectoryIR":
        return cls.from_dict(json.loads(payload))
