import sys

import pytest

from skydive.mac.fonts import pingfang_name, weight_value


def test_pingfang_weight_mapping():
    assert pingfang_name("regular") == "PingFangSC-Regular"
    assert pingfang_name("medium") == "PingFangSC-Medium"
    assert pingfang_name("semibold") == "PingFangSC-Semibold"
    assert pingfang_name("bold") == "PingFangSC-Semibold"  # PingFang has no Bold face
    assert pingfang_name("light") == "PingFangSC-Light"
    assert pingfang_name(0.23) == "PingFangSC-Medium"
    assert weight_value(None) == 0.0


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit / CoreText only on macOS")
def test_ui_font_uses_sf_for_latin_and_pingfang_for_chinese():
    AppKit = pytest.importorskip("AppKit")
    CoreText = pytest.importorskip("CoreText")
    if AppKit.NSFont.fontWithName_size_("PingFangSC-Regular", 13) is None:
        pytest.skip("PingFang SC not installed")
    from skydive.mac.fonts import ui_font

    for weight, cjk in (("regular", "PingFangSC-Regular"), ("semibold", "PingFangSC-Semibold")):
        s = AppKit.NSAttributedString.alloc().initWithString_attributes_("设置 Settings", {AppKit.NSFontAttributeName: ui_font(13, weight)})
        names = [CoreText.CTFontCopyPostScriptName(CoreText.CTRunGetAttributes(r)[CoreText.kCTFontAttributeName])
                 for r in CoreText.CTLineGetGlyphRuns(CoreText.CTLineCreateWithAttributedString(s))]
        assert cjk in names
        assert any(n.startswith(".SF") for n in names)
