import dataclasses
import zipfile

import pytest

import build_installer
from build_installer import build, render_install_script
from manifest import load_manifest

SHA = "0123456789abcdef0123456789abcdef01234567"
TEMPLATE = "$Tag = '__MARINECHAT_TAG__'\n$Uv = '__UV_VERSION__'\n$FreeGb = __REQUIRED_FREE_GB__\n"


def test_render_fills_every_placeholder():
    text = render_install_script(TEMPLATE, "v1.2.3", "0.9.9", 6)
    assert "$Tag = 'v1.2.3'" in text
    assert "$Uv = '0.9.9'" in text
    assert "$FreeGb = 6" in text
    assert "__" not in text


def test_render_refuses_unknown_placeholder():
    with pytest.raises(ValueError, match="__OTHER__"):
        render_install_script(TEMPLATE + "__OTHER__", "v1.2.3", "0.9.9", 6)


@pytest.fixture
def published(monkeypatch):
    manifest = dataclasses.replace(load_manifest(), revision=SHA)
    monkeypatch.setattr(build_installer, "load_manifest", lambda: manifest)


def test_build_refuses_unpublished_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(build_installer, "load_manifest", lambda: dataclasses.replace(load_manifest(), revision=""))
    with pytest.raises(SystemExit):
        build("v1.0.0", tmp_path)


def test_build_refuses_bad_tag(tmp_path, published):
    with pytest.raises(SystemExit):
        build("1.0", tmp_path)


def test_build_zip_contents(tmp_path, published):
    path = build("v1.0.0", tmp_path)
    assert path == tmp_path / "MarineChat-Installer.zip"
    with zipfile.ZipFile(path) as zf:
        assert set(zf.namelist()) == {"install.ps1", "Installa MarineChat.cmd"}
        script = zf.read("install.ps1")
    assert script.startswith(b"\xef\xbb\xbf")
    assert "'v1.0.0'" in script.decode("utf-8-sig")


def test_build_keeps_crlf_line_endings(tmp_path, published):
    with zipfile.ZipFile(build("v1.0.0", tmp_path)) as zf:
        script = zf.read("install.ps1")
    assert b"\r\n" in script and b"\n" not in script.replace(b"\r\n", b"")
