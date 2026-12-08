import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.document_compressors.openvino_rerank import OpenVINOReranker
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OpenVINOBgeEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
)

from config import embedding_model_id, embedding_models_dir, reranker_path, vectorstore_path
from sections import annotate_chunks

logger = logging.getLogger(__name__)

TEXT_SPLITERS = {
    "Character": CharacterTextSplitter,
    "RecursiveCharacter": RecursiveCharacterTextSplitter,
    "Markdown": MarkdownTextSplitter,
}

LOADERS = {".pdf": (PyPDFLoader, {})}  # can be also used PyPDFium2  for pdf loading seems more faster


def load_ov_embedding_model(
    model_name_or_path: str = embedding_model_id, query_instruction: str | None = None
) -> OpenVINOBgeEmbeddings:
    """
    Args:
        model_name_or_path (str): HF id or local folder of the embedding model.
        query_instruction (str | None): text put before every query. None keeps the class default
            (the English BGE instruction); "" for models that need none, such as bge-m3.
    Returns:
        OpenVINOBgeEmbeddings: The loaded model.

    If the model was already exported with download_embedding_model.py, the local
    copy in models/ is used. Otherwise it is downloaded and converted to OpenVINO
    at every start, which is much slower.
    """
    local_copy = embedding_models_dir / model_name_or_path
    if (local_copy / "openvino_model.xml").exists():
        model_name_or_path = str(local_copy)
    elif not Path(model_name_or_path).exists():
        logger.warning(
            "No local OpenVINO export of %s: converting it now. Run download_embedding_model.py once to skip this.",
            model_name_or_path,
        )
    extra = {} if query_instruction is None else {"query_instruction": query_instruction}
    try:
        logger.info("Loading openvino embedding model from %s", model_name_or_path)
        return OpenVINOBgeEmbeddings(  # CLS pooling, and the BGE query instruction unless overridden
            model_name_or_path=model_name_or_path,
            model_kwargs={"device": "CPU"},
            encode_kwargs={"mean_pooling": False, "normalize_embeddings": True, "batch_size": 4},
            show_progress=True,
            **extra,
        )
    except Exception as e:
        raise ValueError(f"Error loading openvino embedding model: {e}") from e


def load_reranker_model(rerank_model_name: str = reranker_path, top_n: int = 2) -> OpenVINOReranker:
    """
    Args:
        rerank_model_name (str): local folder (or HF id) of the reranker model.
        top_n (int): number of documents kept after reranking.
    Returns:
        OpenVINOReranker: the loaded model.
    """
    try:
        logger.info("Loading reranker from %s", rerank_model_name)
        return OpenVINOReranker(
            model_name_or_path=rerank_model_name,
            model_kwargs={"device": "CPU"},
            top_n=top_n,
        )
    except Exception as e:
        raise ValueError(f"Error loading reranker: {e}") from e


def load_single_document(file_path: str) -> list[Document]:
    """
    helper for loading a single document
    Params:
      file_path: document path
    Returns:
      documents loaded
    """
    ext = "." + file_path.rsplit(".", 1)[-1]
    if ext in LOADERS:
        loader_class, loader_args = LOADERS[ext]
        loader = loader_class(file_path, **loader_args)
        return loader.load()

    raise ValueError(f"File does not exist '{ext}'")


def create_vectordb(
    docs,
    spliter_name,
    chunk_size,
    chunk_overlap,
    embedding_model,
    vector_store_name=vectorstore_path,
    section_headers: bool = False,
) -> str:
    """
    Create a vectorstore from a list of documents

    Params:
      docs: list of documents
      spliter_name: text splitter name
      chunk_size: chunk size
      chunk_overlap: chunk overlap
      vectorstore_path: path to save vectorstore
      section_headers: prefix every chunk with its place and section (sections.annotate_chunks)
    Returns:
      vectorstore
    """
    documents = []
    for doc in docs:
        if type(doc) is not str:
            doc = doc.name
        documents.extend(load_single_document(doc))

    text_splitter = TEXT_SPLITERS[spliter_name](
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    texts = text_splitter.split_documents(documents)
    if section_headers:
        texts = annotate_chunks(texts)
    start_time = time.time()
    vector_index = FAISS.from_documents(texts, load_ov_embedding_model(embedding_model))
    print("--- %s seconds ---" % (time.time() - start_time))
    vector_index.save_local(vector_store_name)

    return f"Vectorstore created at {vector_store_name}"


@dataclass
class RetrievalResult:
    """What a search found: the candidates given to the reranker, and the passages given to the model."""

    candidates: list[Document]
    final: list[Document]


def rerank_documents(reranker, docs: list[Document], question: str, top_n: int) -> list[Document]:
    """Keep the top_n docs by reranker relevance, best first, with their metadata and a relevance_score."""
    if not docs:
        return []
    reranker.top_n = top_n
    reranked = []
    for hit in reranker.compress_documents(docs, question):
        # The reranker returns bare copies: metadata is only {"id": position in docs, "relevance_score"}.
        # Put the original metadata (source, page) back.
        original = docs[hit.metadata["id"]] if "id" in hit.metadata else hit
        score = float(hit.metadata.get("relevance_score", 0.0))
        reranked.append(
            Document(page_content=hit.page_content, metadata={**original.metadata, "relevance_score": score})
        )
    return reranked


def baseline_search(
    vector_index: FAISS,
    question: str,
    reranker: OpenVINOReranker | None = None,
    search_method: str = "similarity_score_threshold",
    vector_search_top_k: int = 5,
    vector_rerank_top_n: int = 2,
    score_threshold: float = 0.6,
) -> RetrievalResult:
    """
    The thesis pipeline: vector search (with a similarity threshold), then the reranker keeps the best ones.

    Params:
        vector_index: vectorstore
        question: the user question
        reranker: reranker instance (optional)
        search_method: search method
        vector_search_top_k: top k for search
        vector_rerank_top_n: top n kept after rerank
        score_threshold: score threshold (only for similarity_score_threshold)
    """
    if vector_rerank_top_n > vector_search_top_k:
        raise ValueError("Search top k must >= Rerank top n")

    search_kwargs: dict[str, Any] = {"k": vector_search_top_k}
    if search_method == "similarity_score_threshold":
        search_kwargs["score_threshold"] = score_threshold
    retriever = vector_index.as_retriever(search_kwargs=search_kwargs, search_type=search_method)
    candidates = retriever.invoke(question)
    final = rerank_documents(reranker, candidates, question, vector_rerank_top_n) if reranker else candidates
    return RetrievalResult(candidates=candidates, final=final)


def retrieve_documents(vector_index: FAISS, question: str, **kwargs) -> list[Document]:
    """The passages baseline_search gives to the model (same parameters as baseline_search)."""
    return baseline_search(vector_index, question, **kwargs).final


def bm25_tokenize(text: str) -> list[str]:
    """Lowercase words and numbers (accents kept, punctuation dropped), no stemming: the questions may be
    Italian and the documents English, so only exact terms such as place names are worth matching."""
    return re.findall(r"\w+", text.lower())


def build_bm25(docs: list[Document], k: int) -> BM25Retriever:
    """A BM25 keyword index over docs, returning k results per query."""
    return BM25Retriever.from_documents(docs, preprocess_func=bm25_tokenize, k=k)


def bm25_search(bm25: BM25Retriever, question: str, k: int) -> list[Document]:
    """The k chunks with the highest BM25 score, only among those sharing at least one term with the question.

    BM25Retriever.invoke always returns k chunks: when few match, it fills the rest with zero-score chunks
    (the last ones of the corpus), which reciprocal rank fusion would then rank like real hits.
    """
    scores = bm25.vectorizer.get_scores(bm25_tokenize(question))
    ranked = sorted((i for i, score in enumerate(scores) if score > 0), key=lambda i: scores[i], reverse=True)
    return [bm25.docs[i] for i in ranked[:k]]


def reciprocal_rank_fusion(rankings: list[list[Document]], rrf_k: int = 60, limit: int | None = None) -> list[Document]:
    """Merge rankings by summing 1 / (rrf_k + rank) (rank from 1). The same chunk (same text) found by
    several rankings counts once and keeps the first copy seen; ties keep the order of first appearance."""
    scores: dict[str, float] = {}
    first_seen: dict[str, Document] = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            key = document.page_content
            first_seen.setdefault(key, document)
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_k + rank)
    order = sorted(first_seen, key=lambda key: -scores[key])  # stable: ties keep first appearance
    return [first_seen[key] for key in order[:limit]]


def hybrid_search(
    vector_index: FAISS,
    question: str,
    bm25: BM25Retriever | None = None,
    reranker: OpenVINOReranker | None = None,
    candidates: int = 20,
    rrf_k: int = 60,
    vector_rerank_top_n: int = 2,
    rerank_threshold: float = 0.0,
) -> RetrievalResult:
    """
    Vector search and BM25 (no similarity threshold), fused with reciprocal rank fusion into `candidates`
    passages; the reranker keeps the best vector_rerank_top_n and drops those scoring below
    rerank_threshold. Without a reranker the first vector_rerank_top_n of the fusion are kept.
    A question with no usable keyword (e.g. "?") uses the vector search alone.
    """
    rankings = [vector_index.similarity_search(question, k=candidates)]
    if bm25 is not None:
        rankings.append(bm25_search(bm25, question, k=candidates))
    fused = reciprocal_rank_fusion(rankings, rrf_k=rrf_k, limit=candidates)
    if reranker is None:
        return RetrievalResult(candidates=fused, final=fused[:vector_rerank_top_n])
    reranked = rerank_documents(reranker, fused, question, vector_rerank_top_n)
    final = [d for d in reranked if d.metadata["relevance_score"] >= rerank_threshold]
    return RetrievalResult(candidates=fused, final=final)
