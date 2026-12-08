from pathlib import Path

from manifest import Asset, Manifest, load_manifest, save_manifest

SHA = "0123456789abcdef0123456789abcdef01234567"


def make_manifest(revision=SHA):
    return Manifest(
        hf_repo="me/assets",
        revision=revision,
        model="qwen_0.5b",
        profile="hybrid_m3",
        required_free_gb=6,
        assets=(
            Asset("model/Qwen/Qwen2.5-0.5B-Instruct", "openvino_model.xml"),
            Asset("models/BAAI/bge-m3", "openvino_model.xml"),
            Asset("documents/doc.pdf", None),
        ),
    )


def test_committed_manifest_matches_config(installed_config):
    # every path the chat needs for the manifest's model and profile is an asset (installed layout)
    m = load_manifest()
    root = installed_config.DATA_ROOT
    paths = {a.path for a in m.assets}
    profile = installed_config.retrieval_profiles[m.profile]
    expected = {
        Path(installed_config.model_dict[m.model]["model_path"]),
        Path(profile["vectorstore_path"]),
        installed_config.embedding_models_dir / profile["embedding_model_id"],
        Path(installed_config.reranker_path),
        Path(installed_config.pdf_path),
    }
    assert {p.relative_to(root).as_posix() for p in expected} == paths


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(make_manifest(), path)
    assert load_manifest(path) == make_manifest()
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_manifest_without_revision_is_not_publishable():
    assert not make_manifest("").is_publishable
    assert not make_manifest("main").is_publishable
    assert make_manifest(SHA).is_publishable


def test_model_asset_is_the_one_under_model():
    assert load_manifest().model_asset == Asset("model/Qwen/Qwen2.5-0.5B-Instruct", "openvino_model.xml")
