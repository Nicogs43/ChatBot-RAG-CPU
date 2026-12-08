import pytest
from conftest import FakeReranker
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import vectordb


@pytest.fixture
def index():
    documents = [Document(page_content=f"passage {i}", metadata={"source": "ports.pdf", "page": i}) for i in range(6)]
    return FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))


def test_without_reranker_returns_top_k_vector_hits(index):
    docs = vectordb.retrieve_documents(index, "passage 3", search_method="similarity", vector_search_top_k=4)
    assert len(docs) == 4
    assert docs[0].page_content == "passage 3"  # identical text has an identical fake embedding


def test_reranker_narrows_to_top_n_and_keeps_source_and_page(index):
    docs = vectordb.retrieve_documents(
        index,
        "passage 3",
        reranker=FakeReranker(),
        search_method="similarity",
        vector_search_top_k=4,
        vector_rerank_top_n=2,
    )
    assert len(docs) == 2
    for doc in docs:
        assert doc.metadata["source"] == "ports.pdf"
        assert doc.page_content == f"passage {doc.metadata['page']}"  # metadata belongs to the right passage
        assert isinstance(doc.metadata["relevance_score"], float)
    assert docs[0].metadata["relevance_score"] > docs[1].metadata["relevance_score"]


def test_rerank_top_n_larger_than_search_top_k_is_an_error(index):
    with pytest.raises(ValueError, match="top k"):
        vectordb.retrieve_documents(index, "q", vector_search_top_k=2, vector_rerank_top_n=3)


def test_unsupported_document_type_is_rejected():
    with pytest.raises(ValueError):
        vectordb.load_single_document("notes.docx")


def test_local_embedding_export_is_preferred_over_the_hub_id(tmp_path, monkeypatch):
    export = tmp_path / "BAAI" / "bge-small-en-v1.5"
    export.mkdir(parents=True)
    (export / "openvino_model.xml").write_text("<net/>")
    monkeypatch.setattr(vectordb, "embedding_models_dir", tmp_path)
    loaded = {}
    monkeypatch.setattr(vectordb, "OpenVINOBgeEmbeddings", lambda **kwargs: loaded.update(kwargs) or "embedder")
    assert vectordb.load_ov_embedding_model("BAAI/bge-small-en-v1.5") == "embedder"
    assert loaded["model_name_or_path"] == str(export)


def test_embedding_falls_back_to_the_hub_id_without_a_local_export(tmp_path, monkeypatch):
    monkeypatch.setattr(vectordb, "embedding_models_dir", tmp_path)
    loaded = {}
    monkeypatch.setattr(vectordb, "OpenVINOBgeEmbeddings", lambda **kwargs: loaded.update(kwargs) or "embedder")
    vectordb.load_ov_embedding_model("BAAI/bge-small-en-v1.5")
    assert loaded["model_name_or_path"] == "BAAI/bge-small-en-v1.5"


def test_query_instruction_is_passed_only_when_given(tmp_path, monkeypatch):
    monkeypatch.setattr(vectordb, "embedding_models_dir", tmp_path)
    loaded = {}
    monkeypatch.setattr(vectordb, "OpenVINOBgeEmbeddings", lambda **kwargs: loaded.update(kwargs) or "embedder")
    vectordb.load_ov_embedding_model("BAAI/bge-m3", query_instruction="")
    assert loaded["query_instruction"] == ""
    loaded.clear()
    vectordb.load_ov_embedding_model("BAAI/bge-small-en-v1.5")
    assert "query_instruction" not in loaded


# --- hybrid search ---


def doc(text, page=0):
    return Document(page_content=text, metadata={"source": "ports.pdf", "page": page})


@pytest.fixture
def ports():
    names = [f"Port number {i} has quays and a breakwater." for i in range(30)]
    names[17] = "Chioggia: currents in the entrance set NE."
    documents = [doc(text, page=i) for i, text in enumerate(names)]
    return documents, FAISS.from_documents(documents, DeterministicFakeEmbedding(size=16))


def test_rrf_rewards_documents_found_by_both_rankings():
    a, b, c, d = doc("A"), doc("B"), doc("C"), doc("D")
    fused = vectordb.reciprocal_rank_fusion([[b, c, a], [a, d]])
    assert fused[0].page_content == "A"
    assert fused[1].page_content == "B"


def test_rrf_deduplicates_the_same_chunk():
    fused = vectordb.reciprocal_rank_fusion([[doc("A"), doc("B")], [doc("A")]])
    assert [d.page_content for d in fused] == ["A", "B"]


def test_rrf_limit():
    assert len(vectordb.reciprocal_rank_fusion([[doc("A"), doc("B"), doc("C")]], limit=2)) == 2


def test_bm25_tokenize_keeps_accents_and_drops_punctuation():
    assert vectordb.bm25_tokenize("Qual è il pescaggio a Sanremo?") == ["qual", "è", "il", "pescaggio", "a", "sanremo"]


def test_bm25_finds_a_proper_name_the_vector_search_misses(ports):
    documents, index = ports
    question = "Quali correnti ci sono a Chioggia?"
    vector_only = [d.page_content for d in index.similarity_search(question, k=3)]
    assert documents[17].page_content not in vector_only  # otherwise the test proves nothing
    result = vectordb.hybrid_search(index, question, bm25=vectordb.build_bm25(documents, k=3), candidates=3)
    assert documents[17].page_content in [d.page_content for d in result.candidates]


def test_hybrid_without_usable_terms_uses_vector_only(ports):
    documents, index = ports
    result = vectordb.hybrid_search(index, "?", bm25=vectordb.build_bm25(documents, k=4), candidates=4)
    assert [d.page_content for d in result.candidates] == [d.page_content for d in index.similarity_search("?", k=4)]


def test_hybrid_without_reranker_returns_top_n_of_fusion(ports):
    documents, index = ports
    bm25 = vectordb.build_bm25(documents, k=5)
    result = vectordb.hybrid_search(index, "Chioggia currents", bm25=bm25, candidates=5, vector_rerank_top_n=2)
    assert len(result.candidates) == 5
    assert result.final == result.candidates[:2]


def test_rerank_threshold_drops_low_scores(ports):
    _, index = ports
    kept = vectordb.hybrid_search(index, "quays", reranker=FakeReranker(), candidates=4, rerank_threshold=0.85)
    assert [d.metadata["relevance_score"] for d in kept.final] == [pytest.approx(0.9)]
    none = vectordb.hybrid_search(index, "quays", reranker=FakeReranker(), candidates=4, rerank_threshold=0.95)
    assert none.final == []
    assert len(none.candidates) == 4


def test_hybrid_final_passages_keep_source_and_page(ports):
    documents, index = ports
    result = vectordb.hybrid_search(
        index, "Chioggia", bm25=vectordb.build_bm25(documents, k=4), reranker=FakeReranker(), candidates=4
    )
    assert len(result.final) == 2
    for passage in result.final:
        assert passage.metadata["source"] == "ports.pdf"
        assert passage.page_content == documents[passage.metadata["page"]].page_content


def test_baseline_search_exposes_candidates(index):
    result = vectordb.baseline_search(
        index, "passage 3", reranker=FakeReranker(), search_method="similarity", vector_search_top_k=4
    )
    assert len(result.candidates) == 4
    assert len(result.final) == 2


def test_bm25_returns_only_chunks_that_match_a_term(ports):
    documents, _ = ports
    bm25 = vectordb.build_bm25(documents, k=5)
    assert vectordb.bm25_search(bm25, "Chioggia", k=5) == [documents[17]]
    assert vectordb.bm25_search(bm25, "qual vento", k=5) == []


def test_hybrid_ignores_bm25_when_no_term_matches(ports):
    documents, index = ports
    question = "qual vento"
    result = vectordb.hybrid_search(index, question, bm25=vectordb.build_bm25(documents, k=4), candidates=4)
    assert [d.page_content for d in result.candidates] == [
        d.page_content for d in index.similarity_search(question, k=4)
    ]
