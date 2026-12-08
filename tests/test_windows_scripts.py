import shutil
import subprocess
from pathlib import Path

import pytest

WINDOWS_DIR = Path(__file__).resolve().parent.parent / "installer" / "windows"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")


@pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")
@pytest.mark.parametrize("script", ["install.ps1", "update.ps1", "uninstall.ps1"])
def test_powershell_script_parses(script):
    path = WINDOWS_DIR / script
    command = (
        "$errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{path}', [ref]$null, [ref]$errors); "
        "$errors | ForEach-Object { $_.ToString() }; exit $errors.Count"
    )
    result = subprocess.run([POWERSHELL, "-NoProfile", "-Command", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_scripts_are_utf8_with_bom():
    scripts = sorted(WINDOWS_DIR.glob("*.ps1"))
    assert {p.name for p in scripts} == {"install.ps1", "update.ps1", "uninstall.ps1"}
    for path in scripts:
        assert path.read_bytes().startswith(b"\xef\xbb\xbf"), path.name


def test_cmd_files_are_ascii_with_crlf():
    for path in WINDOWS_DIR.glob("*.cmd"):
        data = path.read_bytes()
        data.decode("ascii")
        assert b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b""), path.name
