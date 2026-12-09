import os
from pathlib import Path

# Code and results are resolved from the repository root, so the scripts work from any directory.
# Assets (models, indexes, documents) are resolved from DATA_ROOT: the repository root during development, the
# data folder of an installed copy when MARINECHAT_DATA is set (see installer/README.md).
ROOT = Path(__file__).resolve().parent.parent
INSTALLED = bool(os.environ.get("MARINECHAT_DATA"))  # an empty value counts as unset
DATA_ROOT = Path(os.environ["MARINECHAT_DATA"]).resolve() if INSTALLED else ROOT
DOCUMENTS_DIR = DATA_ROOT / "documents" if INSTALLED else ROOT / "samples"
CACHE_DIR = DATA_ROOT / "cache"  # data downloaded by the future online tools
ENV_PATH = DATA_ROOT / ".env"  # API keys of the future online tools
DATA_DIR = ROOT / "data"
INFERENCE_TIME_DIR = DATA_DIR / "inference_time"
QUESTIONS_PATH = DATA_DIR / "questions_ground_truths_25.csv"
QUESTIONS_IT_PATH = DATA_DIR / "questions_ground_truths_25_it.csv"
RETRIEVAL_EVAL_DIR = DATA_DIR / "retrieval_eval"

pdf_path = str(DOCUMENTS_DIR / "Ports_chapters_10_to_20.pdf")
embedding_models_dir = DATA_ROOT / "models"  # download_embedding_model.py exports here

# Retrieval pipelines. Each profile names its FAISS index and the embedding model that built it
# (the two must match), plus its search parameters.
# - baseline: the thesis pipeline (English-only bge-small, vector search with a similarity threshold, reranker).
# - hybrid_m3: multilingual bge-m3 on chunks prefixed with their section; BM25 and vector search fused with
#   reciprocal rank fusion; reranker with a threshold on its relevance score.
retrieval_profiles = {
    "baseline": dict(
        vectorstore_path=str(DATA_ROOT / "vectorstore_ov_400_50"),
        chunk_size=400,  # chunk_size, chunk_overlap and section_headers: how the index was built (create_vectordb.py)
        chunk_overlap=50,
        section_headers=False,
        embedding_model_id="BAAI/bge-small-en-v1.5",
        query_instruction=None,  # keep OpenVINOBgeEmbeddings' default English instruction
        hybrid=False,
        search_method="similarity_score_threshold",
        vector_search_top_k=5,
        vector_rerank_top_n=2,
        score_threshold=0.6,
    ),
    "hybrid_m3": dict(
        vectorstore_path=str(DATA_ROOT / "vectorstore_bge-m3_800_100"),
        chunk_size=800,
        chunk_overlap=100,
        section_headers=True,
        embedding_model_id="BAAI/bge-m3",
        query_instruction="",  # bge-m3 needs no query instruction
        hybrid=True,
        bm25=True,
        candidates=20,
        rrf_k=60,
        vector_rerank_top_n=2,
        rerank_threshold=0.1,  # calibrated on data/retrieval_eval (see its README)
    ),
}
default_retrieval_profile = "hybrid_m3"

# The baseline profile under its historical names.
vectorstore_path = retrieval_profiles["baseline"]["vectorstore_path"]
embedding_model_id = retrieval_profiles["baseline"]["embedding_model_id"]
reranker_path = str(DATA_ROOT / "reranker" / "bge-reranker-v2-m3_quantized")

DEFAULT_RAG_PROMPT = """\
You are an assistant for question-answering tasks about maritime domain. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\
"""

QWEN_DEFAULT_RAG_PROMPT = """\
You are a knowledgeable assistant specializing in answering questions about ports, sailing, and maritime activities along the Italian peninsula. Use the most relevant pieces of the retrieved context below to support your answer. If you don't know the answer or the context is insufficient, state that you are unsure. Use a maximum of three sentences, and keep your answer concise, accurate, and where applicable, use maritime terminology."""

# The user turn. The system prompt and the model-specific chat markers are added
# by the tokenizer's own chat template (see chatbot.RagEngine.build_prompt).
USER_PROMPT_TEMPLATE = "Question: {input}\nContext: {context}"

ov_config = {
    "KV_CACHE_PRECISION": "u8",
    "DYNAMIC_QUANTIZATION_GROUP_SIZE": "32",
    "PERFORMANCE_HINT": "LATENCY",
    "NUM_STREAMS": "1",
    "CACHE_DIR": "",
}

generation_kwargs = dict(
    max_new_tokens=1024,
    temperature=0.7,
    do_sample=True,
    top_p=0.9,
    top_k=50,
    repetition_penalty=1.1,
)

retrieval_config = {
    key: retrieval_profiles["baseline"][key]
    for key in ("search_method", "vector_search_top_k", "vector_rerank_top_n", "score_threshold")
}

# Added to the system prompt with --match-language, so that Italian questions get Italian answers.
LANGUAGE_INSTRUCTION = "Always answer in the same language as the question."


def _model(relative_path: str, system_prompt: str) -> dict:
    return {"model_path": str(DATA_ROOT / "model" / relative_path), "system_prompt": system_prompt}


# Short model key -> local OpenVINO IR folder and system prompt. The key also
# prefixes the output CSV filenames in data/. To add a model, export it with
# download_model.py and add an entry here.
model_dict = {
    "gemma": _model("google/gemma-2-2b-it", DEFAULT_RAG_PROMPT),
    "phi_int4": _model("microsoft/Phi-3.5-mini-instruct/int4", DEFAULT_RAG_PROMPT),
    "phi_int8": _model("microsoft/Phi-3.5-mini-instruct/int8", DEFAULT_RAG_PROMPT),
    "qwen_0.5b": _model("Qwen/Qwen2.5-0.5B-Instruct", QWEN_DEFAULT_RAG_PROMPT),
    "qwen_1.5b": _model("Qwen/Qwen2.5-1.5B-Instruct", QWEN_DEFAULT_RAG_PROMPT),
    "qwen_3b": _model("Qwen/Qwen2.5-3B-Instruct/int8", QWEN_DEFAULT_RAG_PROMPT),
    # Multimodal export (OpenVINO/Qwen3.5-0.8B-fp16-ov), used for text only; thinking is off by default.
    "qwen3.5_0.8b": _model("Qwen/Qwen3.5-0.8B/fp16", QWEN_DEFAULT_RAG_PROMPT),
    "qwen3.5_0.8b_int8": _model("Qwen/Qwen3.5-0.8B/int8", QWEN_DEFAULT_RAG_PROMPT),  # OpenVINO/Qwen3.5-0.8B-int8-ov
}

# Language-model IR of a plain causal LM export and of a multimodal (vision-language) export.
IR_FILES = ("openvino_model.xml", "openvino_language_model.xml")

default_model = "qwen_0.5b"


def available_models() -> list:
    """Keys of model_dict whose exported model is present on disk."""
    return [
        key
        for key, details in model_dict.items()
        if any((Path(details["model_path"]) / name).exists() for name in IR_FILES)
    ]


def model_label(model_key: str) -> str:
    """Readable model name for the UI, e.g. 'Phi-3.5-mini-instruct (int4)'."""
    parts = Path(model_dict[model_key]["model_path"]).relative_to(DATA_ROOT / "model").parts[1:]
    name, variant = parts[0], parts[1:]
    return f"{name} ({variant[0]})" if variant else name
