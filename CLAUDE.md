# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MarineChat: a RAG chatbot for the maritime domain (Italian ports and sailing) built on Small Language Models that run on Intel CPUs through OpenVINO. It was an MSc thesis project; the thesis PDF is in the repo root. The pipeline uses LangChain, a FAISS vector store, BGE embeddings, an optional BGE reranker, and HuggingFace `optimum-intel` models exported to OpenVINO IR.

## Commands

Dependencies are managed with uv: `pyproject.toml` holds the direct dependencies (lower bounds only), `uv.lock` the full resolution. The thesis experiments ran on a 2024 stack (OpenVINO 2024.3, optimum-intel 1.19, transformers 4.44, LangChain 0.2); its exact pins are in commit `f944926`, and `uv sync` creates `.venv` (Python 3.12, see `.python-version` and `pyrightconfig.json`). The project is not an installable package and has no build step. Ruff and pytest are in the `dev` group and configured in `pyproject.toml` (line length 120; `bin/` is on pytest's `pythonpath`).

```bash
uv sync                             # create/update .venv from uv.lock
uv add <pkg> / uv lock --upgrade-package <pkg>   # change dependencies (never edit uv.lock by hand)

uv run pytest                       # whole suite, ~3 s, needs no model/index/network
uv run pytest tests/test_chatbot.py -k stream   # one file / one test by keyword
uv run ruff check . --fix && uv run ruff format .   # lint + format (the old evaluation/*.ipynb notebooks are excluded)

# Model download/export (run from repo root; writes to ./model, ./reranker)
uv run python download_model.py            # interactive: HF id + int4/int8/no_compression
uv run python download_reranker_model.py   # -> reranker/bge-reranker-v2-m3_quantized
uv run python download_embedding_model.py  # -> models/ (if missing, the embedder is re-converted from HF at every start: slow)
uv run python download_embedding_model.py BAAI/bge-m3 --weight-format int8   # embedder of the hybrid_m3 profile (~570 MB)

# bin/ scripts resolve their paths from the repo root (config.ROOT), so they run from any directory
cd bin
uv run python create_vectordb.py [docs...] --splitter_name RecursiveCharacter --chunk_size 400 --chunk_overlap 50 --embedding_model BAAI/bge-small-en-v1.5 --vectorstore_path ../vectorstore_ov_400_50
uv run python create_vectordb.py --embedding_model BAAI/bge-m3 --chunk_size 800 --chunk_overlap 100 --section-headers --vectorstore_path ../vectorstore_bge-m3_800_100   # hybrid_m3 index, ~10 min
uv run python main.py [--model phi_int4]          # CLI chat loop, streams the answer (default phi_int4)
uv run python main_gradio.py [--model qwen_0.5b] [--no-browser]  # Gradio UI on http://127.0.0.1:7860 (default config.default_model)
uv run python test_SLMs.py [--models qwen_0.5b ...] [--output-dir DIR] [--questions CSV]  # answers the 25 eval questions with every (or the given) model -> data/<model>_data_with_answer.csv
# main.py, main_gradio.py, test_SLMs.py, time_inference.py all take --profile baseline|hybrid_m3 (default config.default_retrieval_profile) and --match-language (system prompt asks to answer in the question's language)
uv run python retrieval_bench.py --profiles baseline hybrid_m3 --langs en it [--set candidates=10 ...] [--tag NAME]  # retrieval only, no SLM -> data/retrieval_eval/
# test_SLMs.py and time_inference.py overwrite the thesis results tracked in git unless --output-dir points elsewhere
uv run python time_inference.py --mode first  # default: one cold call on question 1 per model -> ../data/inference_time/*_first_question.csv
uv run python time_inference.py --mode all [--pause 1.0]  # all 25 questions (inference-steps series) -> ../data/inference_time/*_new.csv
# time_inference.py also takes --models and --output-dir; both modes record init time, inference time and RAM (RSS + private bytes, peak during inference)
```

## Architecture

- [bin/config.py](bin/config.py) is the central config: `ROOT`-based paths, the two system prompts, `USER_PROMPT_TEMPLATE`, the `ov_config` OpenVINO runtime settings (u8 KV cache, LATENCY hint), `generation_kwargs`, `retrieval_profiles` and `model_dict`. A retrieval profile is a dict of the index, its embedder and the search parameters: `baseline` (bge-small-en, `vectorstore_ov_400_50`, vector search with similarity threshold 0.6, top_k 5, reranker top 2; the thesis setup) and `hybrid_m3`, the default (bge-m3, `vectorstore_bge-m3_800_100` with section headers, BM25 + vector fused by RRF, 20 candidates, reranker top 2 with threshold 0.1 on its score; it needs the bge-m3 export and its index, see Commands). `vectorstore_path`, `embedding_model_id` and `retrieval_config` are the baseline's values under their old names. `model_dict` maps a short model key (`phi_int4`, `qwen_1.5b`, …) to its local IR path and system prompt. The evaluation scripts iterate over it, and the key also prefixes the output CSV filenames in `data/`. To add a model, add an entry there and export it with `download_model.py`.
- [bin/vectordb.py](bin/vectordb.py): the embedding loader (`OpenVINOBgeEmbeddings`, local export in `models/` preferred), the reranker loader (`OpenVINOReranker`), PDF loading/splitting, `create_vectordb` (builds and saves FAISS), and `retrieve_documents` (vector search with `similarity_score_threshold`, then the reranker narrows the results; the reranker drops document metadata, so `source`/`page` are copied back and `relevance_score` is added).
- [bin/vectordb.py](bin/vectordb.py) also holds the search functions: `baseline_search` and `hybrid_search` (vector `similarity_search` with k=candidates plus BM25 over the same chunks, `reciprocal_rank_fusion` deduplicated by text, then the reranker and its threshold), both returning `RetrievalResult(candidates, final)`. bge-m3 needs `query_instruction=""` (bge-small's default English instruction would hurt it).
- [bin/sections.py](bin/sections.py): `annotate_chunks` prefixes each chunk with `[place — section — sector]` parsed from the Sailing Directions paragraph numbers (`16.21 ...`) and page headers, and stores them in metadata (`create_vectordb.py --section-headers`). These headers are what lets the reranker tell ports apart: without them hit@final drops from 0.92 to 0.67 (EN).
- [bin/retrieval.py](bin/retrieval.py): `load_retriever(profile)` loads a profile's index, embedder, reranker and BM25 and returns a `Retriever` whose `search()` gives the `RetrievalResult` and `retrieve()` the final passages; `add_retrieval_arguments` adds the shared `--profile`/`--match-language` flags.
- [bin/chatbot.py](bin/chatbot.py): `load_retrieval_resources(profile=...)` (returns a `Retriever`, shared by all models) and `RagEngine(model_key, retriever, match_language=False)`. The engine loads the SLM directly with optimum-intel on CPU, no LangChain wrapper: `OVModelForCausalLM`, or `OVModelForVisualCausalLM` when the export is multimodal (has `openvino_language_model.xml`, e.g. Qwen3.5), used for text only and exposes `retrieve`, `build_prompt`, `stream` (yields text pieces), `invoke` (returns `{"input", "context", "answer"}`, built on `stream`) and `cancel`. Generation runs in a thread behind a `TextIteratorStreamer` with no timeout, because large models need over a minute before the first token on a slow CPU (LangChain's `HuggingFacePipeline.stream` gives up after 60 s). Closing the `stream` generator early or calling `cancel()` stops generation at the next token.
- Prompts are rendered with each tokenizer's own chat template (`apply_chat_template`), not hand-written markers. Templates without a system role (Gemma) get the system prompt prepended to the user turn. Answers contain only the generated text, not the echoed prompt.
- Every entry point (`main.py`, `main_gradio.py`, `test_SLMs.py`, `time_inference.py`) goes through `load_retrieval_resources` + `RagEngine`; retrieval and generation parameters are changed once, in `config.py`. In Gradio the profile and `--match-language` are fixed for the whole session.
- [bin/main_gradio.py](bin/main_gradio.py) is a `gr.Blocks` page (not `ChatInterface`): chat on the left; on the right the passages used (page = PDF index + 1, reranker relevance) and the timings of the last answer. One model is in memory at a time, shared by all visitors; the dropdown lists `config.available_models()` (exports present on disk) and `load_model` frees the old model before loading the new one. Ask turns into Stop while answering; Stop cancels the Gradio event, which closes the `stream` generator and stops the model. Chat history comes back from Gradio with `content` as a list of parts, not a string (see `_message_text`). The look is a nautical-chart palette (white deep water, blue shallow water for the conversation, buff land for document passages, magenta for actions), defined by `theme` and `CSS` with light and dark values.
- The embedding model used to query FAISS must match the one used to build it: each profile pairs its index with its embedder.
- `FAISS.load_local` uses `allow_dangerous_deserialization=True`, because the index is a local pickle.
- `qwen3.5_0.8b` is the official `OpenVINO/Qwen3.5-0.8B-fp16-ov` export downloaded with `huggingface_hub.snapshot_download` into `model/Qwen/Qwen3.5-0.8B/fp16` (`download_model.py` cannot handle multimodal exports); it needs optimum-intel >= 2.3 and transformers >= 5.15. Its results are in `data/qwen3.5_0.8b/`, with a Qwen2.5-0.5B baseline re-run on the same stack in `baseline_qwen_0.5b/`.
- Phi and Gemma are slow on the development machine (minutes per question, Gemma ~15 min to load): use `qwen_0.5b` for quick checks.

## Tests

`tests/` covers everything that can run without a model: config, prompt building and the Gemma fallback, streaming/stop/error handling in `RagEngine`, retrieval and metadata restoring, `proc_data`, the timing helpers, the Gradio handlers and HTML rendering, the section parser (`test_sections.py`), BM25/RRF/hybrid search and the threshold (`test_vectordb.py`), profiles and `load_retriever` (`test_retrieval.py`), the retrieval bench scoring (`test_retrieval_bench.py`), and the data handling of the `evaluation/` scripts (`tests/test_evaluation.py`; `evaluation/` is on pytest's `pythonpath`, their plotting and RAGAS calls are not tested). `tests/conftest.py` provides `FakeModel`, `FakeTokenizer`, `FakeReranker`, `FakeRetriever` and the `make_engine` fixture, which builds a real `RagEngine` around them by patching `chatbot.load_openvino_model`. Nothing in the suite checks real model output, speed or RAM; for that run an entry point with `qwen_0.5b`.

## Evaluation data flow

`data/questions_ground_truths_25.csv` → `test_SLMs.py` → `<model>_data_with_answer.csv` → `evaluation/ragas_metrics.py` → `<csv folder>/metrics/<judge>/<model>_metrics_<run>.csv` + `<model>_mean_metrics.csv` + `run_info.json` → `evaluation/plot_metrics.py`; timing CSVs → `evaluation/plot_inference_time.py`. The `evaluation/*.py` scripts carry their own dependencies (PEP 723 header, `uv run evaluation/<script>.py`), so ragas, matplotlib and sentence-transformers are not project dependencies; they share `evaluation/eval_common.py` (metric names, readable model names, chart style) and import `bin/` modules. `evaluation/*.ipynb` are the original thesis Colab notebooks, kept for reference only.

The RAGAS judge defaults to `deepseek-ai/DeepSeek-V4.1-Flash` on Together AI (OpenAI-compatible endpoint, `reasoning` disabled through `extra_body`; key `TOGETHER_API_KEY` in `.env`, read with python-dotenv, which tolerates the spaces around `=` that a shell `source` does not). Together no longer serves embedding models, so answer relevancy and semantic similarity use `BAAI/bge-base-en-v1.5` locally. ragas is pinned to 0.2.15, the API the thesis used; it names one column `factual_correctness(mode=f1)`, which `normalize_metric_columns` renames. The thesis judges (Llama-3.1-70B-Turbo and m2-bert on Together, gpt-4o) are gone or different, so new scores are not directly comparable with the thesis ones: compare models scored by the same judge. Thesis-era rows give RAGAS the retrieved passages as one joined string, new runs as a list of passages, so context precision (computed over ranked passages) is only comparable between files of the same format.

The thesis-era CSVs have the whole echoed prompt in the `answer` column, generated with the old hand-written templates on the 2024 stack; `proc_data.load_answers` parses answer and context out of the Qwen, Phi and Gemma markers (and the `user` role label of the turn Qwen 1.5B/3B often made up after their answer; as in the thesis, the made-up question itself stays in the answer and lowers their scores). New runs write clean answers plus a `contexts` column (JSON list), used directly. Rows with an empty answer are left out of RAGAS, as in the thesis. Timing and RAM results live in `data/inference_time/`.

Retrieval evaluation (Italian READMEs): `data/retrieval_eval/` holds `gold_pages.csv` (draft labels: the PDF pages that answer each question; question 19's ground truth describes Taranto, not Trieste, so it is skipped) and the `retrieval_bench.py` results (`summary.csv`, per-question CSVs, the calibration grid). `data/questions_ground_truths_25_it.csv` is the Italian translation of the 25 questions (draft). `data/retrieval_hybrid_m3/{en,it}/{baseline,hybrid_m3}/` has the end-to-end qwen_0.5b runs with `--match-language` and their RAGAS metrics, `inference_time/<profile>/` the timing and RAM of each profile. Answer relevancy and semantic similarity use an English embedder, so they mean little on Italian answers. Its README is in Italian: the key RAM column is `proc_rss_mb_peak_during_inference`, the `qwen_3b` entry is actually int8, and Phi is never tested unquantized.
