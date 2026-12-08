import os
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


@pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")
@pytest.mark.parametrize(("keep_data", "left"), [("N", None), ("S", ["data"])])
def test_uninstall_removes_the_folder_it_runs_from(tmp_path, keep_data, left):
    # The Start-menu shortcut starts uninstall.ps1 with MarineChat as its working directory.
    local = tmp_path / "Local Nicolò"
    mc = local / "MarineChat"
    (mc / "app").mkdir(parents=True)
    (mc / "data" / "model").mkdir(parents=True)
    (mc / "app" / "x.txt").write_text("x")
    (mc / "data" / "model" / "m.bin").write_text("x")
    env = {**os.environ, "LOCALAPPDATA": str(local)}
    result = subprocess.run(
        [
            POWERSHELL,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(WINDOWS_DIR / "uninstall.ps1"),
            "-Desktop",
            str(tmp_path / "Desktop"),
            "-StartMenu",
            str(tmp_path / "StartMenu"),
        ],
        input=f"S\n{keep_data}\n\n",
        capture_output=True,
        text=True,
        cwd=mc,
        env=env,
        timeout=60,
    )
    assert "Non sono riuscito" not in result.stdout, result.stdout + result.stderr
    if left is None:
        assert not mc.exists()
    else:
        assert sorted(p.name for p in mc.iterdir()) == left
        assert (mc / "data" / "model" / "m.bin").exists()


@pytest.mark.skipif(shutil.which("cmd.exe") is None, reason="needs cmd.exe")
def test_install_cmd_explains_when_the_zip_was_not_extracted(tmp_path):
    # Double-clicked inside the zip, Explorer extracts only the .cmd: install.ps1 is not next to it.
    shutil.copy(WINDOWS_DIR / "Installa MarineChat.cmd", tmp_path)
    result = subprocess.run(
        ["cmd.exe", "/c", str(tmp_path / "Installa MarineChat.cmd")],
        input="\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "estrai" in result.stdout.lower(), result.stdout + result.stderr
    assert result.returncode != 0
