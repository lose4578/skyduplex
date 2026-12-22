"""Apple's default CJK pairing for every console / overlay / settings font.

Latin text uses San Francisco (the system UI font, or SF Mono for ``mono``); Chinese
glyphs fall back explicitly to PingFang SC at the matching weight. Without an explicit
cascade list AppKit picks the CJK fallback itself, which can vary by locale and weight.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

# PingFang SC ships Ultralight/Thin/Light/Regular/Medium/Semibold (no Bold/Heavy).
_PINGFANG = (
    (-0.8, "PingFangSC-Ultralight"),
    (-0.6, "PingFangSC-Thin"),
    (-0.4, "PingFangSC-Light"),
    (0.0, "PingFangSC-Regular"),
    (0.23, "PingFangSC-Medium"),
    (0.3, "PingFangSC-Semibold"),
)

_NAMED = {"ultralight": -0.8, "thin": -0.6, "light": -0.4, "regular": 0.0, "medium": 0.23,
          "semibold": 0.3, "bold": 0.4, "heavy": 0.56, "black": 0.62}

_cache: Dict[Tuple[float, float, bool], Any] = {}


def weight_value(weight: Union[str, float, None]) -> float:
    """NSFontWeight value for a name (``"semibold"``) or a raw NSFontWeight float."""
    if weight is None:
        return 0.0
    if isinstance(weight, str):
        return _NAMED.get(weight.lower(), 0.0)
    return float(weight)


def pingfang_name(weight: Union[str, float, None]) -> str:
    """PingFang SC face closest to ``weight`` (heavier than Semibold maps to Semibold)."""
    w = weight_value(weight)
    best = _PINGFANG[0][1]
    for threshold, name in _PINGFANG:
        if w >= threshold - 1e-6:
            best = name
    return best


def ui_font(size: float, weight: Union[str, float, None] = "regular", *, mono: bool = False, AppKit: Optional[Any] = None) -> Any:
    """SF (or SF Mono) at ``size``/``weight`` with PingFang SC as the CJK fallback."""
    w = weight_value(weight)
    key = (float(size), round(w, 3), bool(mono))
    hit = _cache.get(key)
    if hit is not None:
        return hit
    if AppKit is None:
        import AppKit  # type: ignore[no-redef]
    if mono:
        base = AppKit.NSFont.monospacedSystemFontOfSize_weight_(size, w) or AppKit.NSFont.systemFontOfSize_weight_(size, w)
    else:
        base = AppKit.NSFont.systemFontOfSize_weight_(size, w)
    font = base
    try:
        pf = AppKit.NSFontDescriptor.fontDescriptorWithName_size_(pingfang_name(w), size)
        desc = base.fontDescriptor().fontDescriptorByAddingAttributes_({AppKit.NSFontCascadeListAttribute: [pf]})
        font = AppKit.NSFont.fontWithDescriptor_size_(desc, size) or base
    except Exception:  # pragma: no cover - keep the plain system font
        font = base
    _cache[key] = font
    return font


__all__ = ["pingfang_name", "ui_font", "weight_value"]
