"""Build dist/MarineChat-Installer.zip, the file attached to a GitHub release.

    uv run installer/build_installer.py vX.Y.Z

The zip holds install.ps1, with the release tag, the uv version and the free space it needs written in, and the
"Installa MarineChat.cmd" that starts it. The tag must be pushed and the manifest pinned to published assets
(installer/publish_assets.py) first: see installer/README.md.
"""

import argparse
import re
import sys
import zipfile
from pathlib import Path

from manifest import load_manifest

ROOT = Path(__file__).resolve().parent.parent
WINDOWS_DIR = Path(__file__).resolve().parent / "windows"
UV_VERSION = "0.9.16"  # the uv that resolved uv.lock; the installer downloads exactly this one
BOM = b"\xef\xbb\xbf"  # PowerShell 5.1 reads a script without BOM as ANSI and garbles the accents


def render_install_script(template: str, tag: str, uv_version: str, required_free_gb: int) -> str:
    text = (
        template.replace("__MARINECHAT_TAG__", tag)
        .replace("__UV_VERSION__", uv_version)
        .replace("__REQUIRED_FREE_GB__", str(required_free_gb))
    )
    left = re.findall(r"__[A-Z_]+__", text)
    if left:
        raise ValueError(f"Unknown placeholders in install.ps1: {', '.join(sorted(set(left)))}")
    return text


def build(tag: str, out_dir: Path = ROOT / "dist") -> Path:
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise SystemExit(f"The tag must look like v1.2.3, not {tag!r}")
    manifest = load_manifest()
    if not manifest.is_publishable:
        raise SystemExit("installer/manifest.json has no published revision: run installer/publish_assets.py first")
    with open(WINDOWS_DIR / "install.ps1", encoding="utf-8-sig", newline="") as f:  # keep CRLF
        template = f.read()
    script = render_install_script(template, tag, UV_VERSION, manifest.required_free_gb)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "MarineChat-Installer.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("install.ps1", BOM + script.encode("utf-8"))
        zf.write(WINDOWS_DIR / "Installa MarineChat.cmd", "Installa MarineChat.cmd")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the MarineChat Windows installer zip")
    parser.add_argument("tag", help="Release tag, e.g. v1.0.0")
    args = parser.parse_args(argv)
    print(build(args.tag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
