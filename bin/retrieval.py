"""A retrieval pipeline built from a profile of config.retrieval_profiles."""

import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import default_retrieval_profile, retrieval_profiles
from vectordb import (
    RetrievalResult,
    baseline_search,
    build_bm25,
    hybrid_search,
    load_ov_embedding_model,
    load_reranker_model,
)

logger = logging.getLogger(__name__)

# Profile keys that describe how to load the pipeline, not how to search.
# Keys that say how to load (or build) the index, not how to search it.
_LOAD_KEYS = (
    "vectorstore_path",
    "embedding_model_id",
    "query_instruction",
    "hybrid",
    "bm25",
    "chunk_size",
    "chunk_overlap",
    "section_headers",
)


class Retriever:
    """Finds the passages for a question with the index, BM25 index and reranker of one profile."""

    def __init__(self, vectorstore, reranker, profile: dict, bm25=None, name: str = ""):
        self.vectorstore = vectorstore
        self.reranker = reranker
        self.profile = dict(profile)
        self.bm25 = bm25
        self.name = name

    def search(self, question: str) -> RetrievalResult:
        """The candidates given to the reranker and the passages given to the model."""
        params = {key: value for key, value in self.profile.items() if key not in _LOAD_KEYS}
        if self.profile["hybrid"]:
            return hybrid_search(self.vectorstore, question, bm25=self.bm25, reranker=self.reranker, **params)
        return baseline_search(self.vectorstore, question, reranker=self.reranker, **params)

    def retrieve(self, question: str) -> list[Document]:
        return self.search(question).final


def load_retriever(
    profile_name: str = default_retrieval_profile, use_reranker: bool = True, overrides: dict | None = None
) -> Retriever:
    """Load the index (with its embedding model), BM25 and reranker of a profile.

    overrides replace profile values for this retriever only (used by retrieval_bench.py).
    """
    if profile_name not in retrieval_profiles:
        raise KeyError(f"Unknown retrieval profile '{profile_name}'. Available: {', '.join(retrieval_profiles)}")
    profile = {**retrieval_profiles[profile_name], **(overrides or {})}
    path = Path(profile["vectorstore_path"])
    if not path.is_dir():
        raise FileNotFoundError(
            f"Index of the '{profile_name}' profile not found: {path}. Build it with bin/create_vectordb.py "
            f"(--embedding_model {profile['embedding_model_id']} --chunk_size {profile['chunk_size']} "
            f"--chunk_overlap {profile['chunk_overlap']}{' --section-headers' if profile['section_headers'] else ''} "
            f"--vectorstore_path {path})."
        )
    logger.info("Loading vectorstore from %s", path)
    try:
        vectorstore = FAISS.load_local(
            str(path),
            embeddings=load_ov_embedding_model(profile["embedding_model_id"], profile.get("query_instruction")),
            allow_dangerous_deserialization=True,  # the index is a local pickle
        )
    except Exception as e:
        raise ValueError(f"Error loading vectorstore: {e}") from e
    bm25 = None
    if profile.get("bm25"):
        bm25 = build_bm25(list(vectorstore.docstore._dict.values()), k=profile.get("candidates", 20))
    reranker = load_reranker_model() if use_reranker else None
    return Retriever(vectorstore, reranker, profile, bm25=bm25, name=profile_name)


def add_retrieval_arguments(parser) -> None:
    """--profile and --match-language, shared by the entry points."""
    parser.add_argument(
        "--profile",
        choices=list(retrieval_profiles),
        default=default_retrieval_profile,
        help=f"Retrieval pipeline from config.retrieval_profiles (default: {default_retrieval_profile})",
    )
    parser.add_argument(
        "--match-language",
        action="store_true",
        help="Ask the model to answer in the language of the question (e.g. Italian)",
    )
