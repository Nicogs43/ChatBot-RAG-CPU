import pytest
from langchain_core.documents import Document

import config
import retrieval
from vectordb import RetrievalResult


def test_missing_index_names_the_folder_and_the_build_command(tmp_path, monkeypatch):
    missing = tmp_path / "vectorstore_missing"
    monkeypatch.setitem(config.retrieval_profiles, "hybrid_m3", {**config.retrieval_profiles["hybrid_m3"]})
    with pytest.raises(FileNotFoundError) as error:
        retrieval.load_retriever("hybrid_m3", overrides={"vectorstore_path": str(missing)})
    assert str(missing) in str(error.value)
    assert "create_vectordb.py" in str(error.value)


def test_unknown_profile_is_an_error():
    with pytest.raises(KeyError, match="baseline"):
        retrieval.load_retriever("nope")


def test_profile_routes_to_baseline_or_hybrid(monkeypatch):
    calls = []
    result = RetrievalResult(candidates=[], final=[Document(page_content="x")])
    monkeypatch.setattr(retrieval, "baseline_search", lambda *a, **k: calls.append(("baseline", k)) or result)
    monkeypatch.setattr(retrieval, "hybrid_search", lambda *a, **k: calls.append(("hybrid", k)) or result)

    baseline = retrieval.Retriever(object(), None, config.retrieval_profiles["baseline"], name="baseline")
    assert baseline.retrieve("q") == result.final
    hybrid = retrieval.Retriever(object(), None, config.retrieval_profiles["hybrid_m3"], bm25="bm25", name="hybrid_m3")
    hybrid.search("q")

    assert [name for name, _ in calls] == ["baseline", "hybrid"]
    assert calls[0][1] == config.retrieval_config | {"reranker": None}
    assert calls[1][1]["bm25"] == "bm25"
    assert calls[1][1]["candidates"] == config.retrieval_profiles["hybrid_m3"]["candidates"]
    assert "vectorstore_path" not in calls[1][1]


def test_overrides_do_not_modify_the_shared_profile(tmp_path):
    before = dict(config.retrieval_profiles["hybrid_m3"])
    with pytest.raises(FileNotFoundError):
        retrieval.load_retriever("hybrid_m3", overrides={"candidates": 99, "vectorstore_path": str(tmp_path / "x")})
    assert config.retrieval_profiles["hybrid_m3"] == before


def test_missing_index_hint_rebuilds_the_profile_index(tmp_path):
    missing = tmp_path / "vectorstore_missing"
    with pytest.raises(FileNotFoundError) as error:
        retrieval.load_retriever("hybrid_m3", overrides={"vectorstore_path": str(missing)})
    assert "--chunk_size 800 --chunk_overlap 100 --section-headers" in str(error.value)
    with pytest.raises(FileNotFoundError) as error:
        retrieval.load_retriever("baseline", overrides={"vectorstore_path": str(missing)})
    assert "--chunk_size 400 --chunk_overlap 50" in str(error.value)
    assert "--section-headers" not in str(error.value)
