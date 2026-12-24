"""Build and register a per-user SkyDuplex.app without bundling user settings."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import plistlib
import subprocess
import tempfile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE = "org.skyduplex.console"
REGISTER = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"


def icon(path: Path) -> None:
    # Two overlapping signal paths, rendered at every standard icon size by Pillow.
    image = Image.new("RGBA", (1024, 1024))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((72, 72, 952, 952), radius=198, fill="#102542")
    for index, height in enumerate((138, 274, 436, 262, 116, 306, 492, 256, 118)):
        x = 205 + index * 77
        draw.rounded_rectangle((x - 26, 512 - height // 2, x + 26, 512 + height // 2),
                               radius=26, fill="#62EBD6" if index < 5 else "#83B8FF")
    image.save(path, format="ICNS")


def build(parent: Path, *, rebuild: bool = False) -> Path:
    source = HERE / "SkyDuplex.m"
    signer = os.environ.get("SKYDUPLEX_CODESIGN_IDENTITY", "-")
    # The first installer hashed this entire script, including unrelated profile
    # defaults. Re-signing an ad-hoc host invalidates its macOS privacy grants.
    native = hashlib.sha256(source.read_bytes()).hexdigest()
    stamp = hashlib.sha256(plistlib.dumps([native, str(ROOT), signer])).hexdigest()
    parent.mkdir(parents=True, exist_ok=True)
    app = parent / "SkyDuplex.app"
    if app.is_symlink():
        raise SystemExit(f"Refusing to replace a symlink: {app}")
    if app.exists():
        info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
        if info.get("CFBundleIdentifier") != BUNDLE or not info.get("SkyDuplexBuild"):
            raise SystemExit(f"Not an app managed by this installer: {app}")
        if not rebuild:
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", app], check=True)
            legacy = ("SkyDuplexNative" not in info and info.get("CFBundleVersion") == "1"
                      and native == "d8256ab818d80a46e35b137e789966e31c1455f104510aa72e03f2f12d592600"
                      and signer == "-" and info.get("SkyDuplexRoot") == str(ROOT))
            if not legacy and info["SkyDuplexBuild"] != stamp:
                raise SystemExit("The native launcher, checkout or signer changed. Quit SkyDuplex and "
                                 "run install-app.sh --rebuild. macOS may require new permissions.")
            return app
    with tempfile.TemporaryDirectory(dir=parent, prefix=".skyduplex-build-") as tmp:
        stage = Path(tmp) / app.name
        contents = stage / "Contents"
        binary = contents / "MacOS/SkyDuplex"
        binary.parent.mkdir(parents=True)
        resources = contents / "Resources"
        resources.mkdir()
        icon(resources / "SkyDuplex.icns")
        info = dict(CFBundleIdentifier=BUNDLE, CFBundleName="SkyDuplex", CFBundleDisplayName="SkyDuplex",
                    CFBundleExecutable="SkyDuplex", CFBundlePackageType="APPL", CFBundleIconFile="SkyDuplex.icns",
                    CFBundleVersion="1", CFBundleShortVersionString="1.0", LSMinimumSystemVersion="12.0",
                    LSMultipleInstancesProhibited=True, NSHighResolutionCapable=True,
                    NSMicrophoneUsageDescription="按住语音快捷键时，SkyDuplex 使用麦克风识别你的指令。",
                    NSAccessibilityUsageDescription="SkyDuplex 在执行模式下使用辅助功能点击控件并核验文字输入。",
                    SkyDuplexRoot=str(ROOT), SkyDuplexNative=native, SkyDuplexBuild=stamp)
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        subprocess.run(["/usr/bin/clang", "-fobjc-arc", "-fblocks", "-mmacosx-version-min=12.0",
                        "-framework", "AppKit", "-framework", "ApplicationServices", "-framework",
                        "CoreGraphics", source, "-o", binary], check=True)
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", signer, "--timestamp=none", stage], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", stage], check=True)
        previous = Path(tmp) / "previous.app"
        if app.exists():
            app.rename(previous)
        try:
            stage.rename(app)
        except BaseException:
            if previous.exists():
                previous.rename(app)
            raise
    return app


def initialize(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, contents in (
        ("launcher.conf", "endpoint=ws://127.0.0.1:8765/ws\nssh_host=\n"),
        ("console.json", '{"backend":"ws","start_mode":"dry","allow_execute":true,"ui":"overlay","lang":"zh",'
                         '"voice_provider":"dashscope","voice_fallback":"none"}\n'),
    ):
        try:
            with (directory / name).open("x") as handle:
                handle.write(contents)
        except FileExistsError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true",
                        help="Replace the signed launcher. macOS may require new permissions.")
    parser.add_argument("--build-only", type=Path, metavar="DIR",
                        help="Build a signed bundle in DIR without registration or settings changes.")
    args = parser.parse_args()
    os.umask(0o077)
    destination = build(args.build_only or Path.home() / "Applications", rebuild=args.rebuild)
    if not args.build_only:
        initialize(Path.home() / ".config/skyduplex/app")
        subprocess.run([REGISTER, "-f", destination], check=True)
        subprocess.run(["/usr/bin/mdimport", "-i", destination], check=False)
    print(destination)
