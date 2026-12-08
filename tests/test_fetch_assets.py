from pathlib import Path

import pytest

from fetch_assets import allow_patterns, ensure_layout, fetch, missing_files, prune_models
from manifest import Asset, Manifest

SHA = "0123456789abcdef0123456789abcdef01234567"
MODEL = "model/Qwen/Qwen2.5-0.5B-Instruct"


def make_manifest(revision=SHA):
    return Manifest(
        hf_repo="me/assets",
        revision=revision,
        model="qwen_0.5b",
        profile="hybrid_m3",
        required_free_gb=6,
        assets=(
            Asset(MODEL, "openvino_model.xml"),
            Asset("reranker/rr", "openvino_model.xml"),
            Asset("vectorstore_x", "index.faiss"),
            Asset("documents/doc.pdf", None),
        ),
    )


class FakeDownload:
    """Stands in for snapshot_download: writes the files the patterns ask for, like the real one into local_dir."""

    def __init__(self, manifest):
        self.manifest = manifest
        self.calls = []

    def __call__(self, repo_id, revision, local_dir, allow_patterns):
        self.calls.append(dict(repo_id=repo_id, revision=revision, local_dir=local_dir, allow_patterns=allow_patterns))
        for asset in self.manifest.assets:
            target = Path(local_dir) / asset.path
            if asset.check:
                target.mkdir(parents=True, exist_ok=True)
                (target / asset.check).write_text("x")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("pdf")
        return str(local_dir)


def test_allow_patterns_cover_folders_and_files():
    assert allow_patterns(make_manifest()) == [
        f"{MODEL}/*",
        "reranker/rr/*",
        "vectorstore_x/*",
        "documents/doc.pdf",
    ]


def test_fetch_calls_download_once_with_pinned_revision(tmp_path):
    download = FakeDownload(make_manifest())
    fetch(make_manifest(), tmp_path, download=download)
    assert download.calls == [
        dict(repo_id="me/assets", revision=SHA, local_dir=tmp_path, allow_patterns=allow_patterns(make_manifest()))
    ]


def test_fetch_refuses_unpublished_manifest(tmp_path):
    download = FakeDownload(make_manifest())
    with pytest.raises(SystemExit):
        fetch(make_manifest(revision=""), tmp_path, download=download)
    assert download.calls == []


def test_missing_files_lists_what_is_absent(tmp_path):
    (tmp_path / MODEL).mkdir(parents=True)
    (tmp_path / MODEL / "openvino_model.xml").write_text("x")
    assert missing_files(make_manifest(), tmp_path) == [
        "reranker/rr/openvino_model.xml",
        "vectorstore_x/index.faiss",
        "documents/doc.pdf",
    ]


def test_fetch_is_idempotent(tmp_path):
    download = FakeDownload(make_manifest())
    fetch(make_manifest(), tmp_path, download=download)
    ensure_layout(tmp_path)
    (tmp_path / ".env").write_text("KEY=1")
    fetch(make_manifest(), tmp_path, download=download)
    ensure_layout(tmp_path)
    assert missing_files(make_manifest(), tmp_path) == []
    assert (tmp_path / ".env").read_text() == "KEY=1"


def test_prune_removes_only_models_not_in_manifest(tmp_path):
    fetch(make_manifest(), tmp_path, download=FakeDownload(make_manifest()))
    old = tmp_path / "model/Qwen/Qwen2.5-1.5B-Instruct"
    old.mkdir(parents=True)
    (old / "openvino_model.xml").write_text("x")
    vlm = tmp_path / "model/Qwen/Qwen3.5-0.8B/fp16"
    vlm.mkdir(parents=True)
    (vlm / "openvino_language_model.xml").write_text("x")
    removed = prune_models(make_manifest(), tmp_path)
    assert sorted(removed) == sorted([old, vlm])
    assert not old.exists() and not vlm.exists()
    assert (tmp_path / MODEL / "openvino_model.xml").exists()
    assert (tmp_path / "reranker/rr/openvino_model.xml").exists()


def test_ensure_layout_keeps_an_existing_env(tmp_path):
    (tmp_path / ".env").write_text("KEY=1")
    ensure_layout(tmp_path)
    assert (tmp_path / ".env").read_text() == "KEY=1"
    assert (tmp_path / "documents").is_dir()
    assert (tmp_path / "cache").is_dir()


def run_main(tmp_path, monkeypatch, *extra):
    import fetch_assets
    from manifest import save_manifest

    manifest_path = tmp_path / "manifest.json"
    save_manifest(make_manifest(), manifest_path)
    monkeypatch.setattr(fetch_assets, "_snapshot_download", FakeDownload(make_manifest()))
    old = tmp_path / "data/model/Qwen/Old"
    old.mkdir(parents=True)
    (old / "openvino_model.xml").write_text("x")
    code = fetch_assets.main(["--data-root", str(tmp_path / "data"), "--manifest", str(manifest_path), *extra])
    return code, old


def test_main_prunes_old_models_by_default(tmp_path, monkeypatch):
    code, old = run_main(tmp_path, monkeypatch)
    assert code == 0
    assert not old.exists()


def test_main_no_prune_keeps_old_models(tmp_path, monkeypatch):
    # install.ps1 downloads the new assets before swapping app\, while the old code may still need the old model
    code, old = run_main(tmp_path, monkeypatch, "--no-prune")
    assert code == 0
    assert old.exists()
    assert (tmp_path / "data" / MODEL / "openvino_model.xml").exists()


def test_main_skip_download_only_checks_and_prunes(tmp_path, monkeypatch):
    # after the swap: everything was downloaded already, so nothing goes to the network
    code, old = run_main(tmp_path, monkeypatch, "--no-prune")
    download = FakeDownload(make_manifest())
    import fetch_assets

    monkeypatch.setattr(fetch_assets, "_snapshot_download", download)
    code = fetch_assets.main(
        ["--data-root", str(tmp_path / "data"), "--manifest", str(tmp_path / "manifest.json"), "--skip-download"]
    )
    assert code == 0
    assert download.calls == []
    assert not old.exists()


def test_main_skip_download_fails_if_assets_are_missing(tmp_path, monkeypatch):
    import fetch_assets
    from manifest import save_manifest

    save_manifest(make_manifest(), tmp_path / "manifest.json")
    code = fetch_assets.main(
        ["--data-root", str(tmp_path / "data"), "--manifest", str(tmp_path / "manifest.json"), "--skip-download"]
    )
    assert code == 1
