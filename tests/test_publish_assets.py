from types import SimpleNamespace

import pytest

from manifest import Asset, Manifest
from publish_assets import publish, upload_plan

MANIFEST = Manifest(
    hf_repo="me/assets",
    revision="",
    model="qwen_0.5b",
    profile="hybrid_m3",
    required_free_gb=6,
    assets=(Asset("model/m", "openvino_model.xml"), Asset("documents/doc.pdf", None)),
)


def make_sources(root):
    (root / "model/m/__pycache__").mkdir(parents=True)
    (root / "model/m/.cache/huggingface").mkdir(parents=True)
    (root / "model/m/openvino_model.xml").write_text("x")
    (root / "model/m/sub").mkdir()
    (root / "model/m/sub/tokenizer.json").write_text("{}")
    (root / "model/m/__pycache__/x.pyc").write_text("x")
    (root / "model/m/.cache/huggingface/x.lock").write_text("x")
    (root / "samples").mkdir()
    (root / "samples/doc.pdf").write_text("pdf")


def test_upload_plan_takes_the_pdf_from_samples(tmp_path):
    make_sources(tmp_path)
    assert upload_plan(MANIFEST, tmp_path) == [
        (tmp_path / "model/m", "model/m"),
        (tmp_path / "samples/doc.pdf", "documents/doc.pdf"),
    ]


def test_upload_plan_fails_on_missing_source(tmp_path):
    with pytest.raises(SystemExit, match="model"):
        upload_plan(MANIFEST, tmp_path)


class FakeApi:
    def __init__(self):
        self.repos, self.commits = [], []

    def create_repo(self, repo_id, exist_ok=False, **kwargs):
        self.repos.append((repo_id, exist_ok))

    def create_commit(self, repo_id, operations, commit_message, **kwargs):
        self.commits.append(sorted(op.path_in_repo for op in operations))
        return SimpleNamespace(oid="f" * 40)


def test_publish_makes_one_commit_and_returns_its_sha(tmp_path):
    make_sources(tmp_path)
    api = FakeApi()
    assert publish(MANIFEST, tmp_path, api) == "f" * 40
    assert api.repos == [("me/assets", True)]
    assert api.commits == [["documents/doc.pdf", "model/m/openvino_model.xml", "model/m/sub/tokenizer.json"]]
