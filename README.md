# Navigating the Seas of AI: Deploying Small Language Models on Compact Edge Computers for Maritime Applications 🌊⛵

This repository contains the code for creating **MarineChat** a chatbot based on a Small Language Model (SLM) integrated with Retrieval-Augmented Generation (R.A.G.), optimized to run on an Intel CPU using the [OpenVINO toolkit](https://github.com/openvinotoolkit/openvino).

Check [here](https://docs.openvino.ai/2024/about-openvino/release-notes-openvino/system-requirements.html) to see if your device supports OpenVINO.

This project was developed as my final work for the MSc in Computer Science, Artificial Intelligence track, at Università di Genova.

---

## Getting Started 🚀

### 1. Install Dependencies
The project is managed with [uv](https://docs.astral.sh/uv/). After [installing uv](https://docs.astral.sh/uv/getting-started/installation/), create the environment with:

```bash
uv sync
```
This creates `.venv` with Python 3.12 and the exact versions recorded in `uv.lock`.

### 2. Download Required Models
To run the code, you need to download (from the repository root):
- An embedding model ```uv run python download_embedding_model.py``` (default `BAAI/bge-small-en-v1.5`; for the multilingual `hybrid_m3` retrieval profile also ```uv run python download_embedding_model.py BAAI/bge-m3 --weight-format int8```)
- (Optional) A reranker model ```uv run python download_reranker_model.py```
- A Small Language Model (SLM) ```uv run python download_model.py```

### 3. Create the Vector Index for R.A.G.
Generate the vector index required for the R.A.G. part by running:

```bash
cd bin
uv run python create_vectordb.py
```
You can adjust the parameters using the available command-line options. The index of the `hybrid_m3` profile (multilingual, chunks prefixed with their port and section) is built with:

```bash
uv run python create_vectordb.py --embedding_model BAAI/bge-m3 --chunk_size 800 --chunk_overlap 100 --section-headers --vectorstore_path ../vectorstore_bge-m3_800_100
```

### 4. Run the Main Application
Once all models are downloaded and the vector index is created, you can execute the main application (still from `bin/`) with:

```bash
uv run python main.py --model qwen_0.5b
```
`--model` takes one of the keys of `model_dict` in `bin/config.py` (default `phi_int4`).
if you want try the application with a GUI done with Gradio you can execute the following command:

```bash
uv run python main_gradio.py
```
Every entry point takes `--profile baseline|hybrid_m3` (retrieval profile, default `hybrid_m3`, which needs the bge-m3 embedder and its index from steps 2 and 3; `baseline` is the thesis setup) and `--match-language` (answer in the language of the question). `hybrid_m3` combines keyword (BM25) and vector search and finds the right passage far more often, above all for Italian questions (see `data/retrieval_eval/README.md`), but takes several seconds more per question.

The page opens at http://127.0.0.1:7860. It streams the answer, shows the passages of the guide it was built from (with their page) and how long the answer took, and lets you switch between the models you have downloaded. Add `--no-browser` on a machine without a display.

## Install on another Windows PC 💻

To use MarineChat on a Windows 10/11 PC without cloning the repository or installing anything by hand (internet is needed only during the installation):

1. Download `MarineChat-Installer.zip` from the [latest release](https://github.com/Nicogs43/ChatBot-RAG-CPU/releases/latest) and extract it.
2. Double-click `Installa MarineChat.cmd`. If Windows shows "Windows protected your PC", click "More info" → "Run anyway".
3. Wait: it downloads about 3 GB (Python, libraries, the Qwen2.5-0.5B model, the embedder, the reranker and the index) and needs 6 GB of free disk space. No administrator rights are needed.
4. Open **MarineChat** from the desktop: the chat opens in the browser and works offline. **Aggiorna MarineChat** installs the latest release, keeping what was already downloaded; **Disinstalla MarineChat** is in the Start menu.

Everything goes into `%LOCALAPPDATA%\MarineChat`. How to publish a release with a new installer: [installer/README.md](installer/README.md).

---

## Development 🛠️

```bash
uv run pytest                 # tests (a few seconds, no model needed)
uv run ruff check . --fix     # lint
uv run ruff format .          # format
```

### Evaluation

The scripts in `evaluation/` replace the thesis Colab notebooks (kept for reference) and run locally, each in its own environment created by uv:

```bash
# RAGAS metrics of a model's answers (bin/test_SLMs.py output); judge on Together AI, TOGETHER_API_KEY in .env
uv run evaluation/ragas_metrics.py data/qwen_3b_data_with_answer.csv --runs 3
uv run evaluation/plot_metrics.py data/metrics/deepseek-v4.1-flash          # compare the models
uv run evaluation/plot_inference_time.py data/inference_time                # load time, inference time, RAM
# retrieval only, no language model (from bin/): did the right PDF page reach the model?
uv run python retrieval_bench.py --profiles baseline hybrid_m3 --langs en it
```

The judge is `deepseek-ai/DeepSeek-V4.1-Flash` with reasoning off (about $0.10 per model per run); answer relevancy and semantic similarity use `BAAI/bge-base-en-v1.5` locally. `--provider openai` uses gpt-4o as in the thesis. Each script's `--help` lists its outputs.

The thesis experiments ran on the 2024 versions of the libraries (OpenVINO 2024.3, optimum-intel 1.19, transformers 4.44, LangChain 0.2). Those exact versions are recorded in commit `f944926`; the results in `data/` were produced with them.

---

## Future work 🧭

Ideas for the next iterations, not yet started:

- **More and different documents, up to nautical charts.** Today the index is built from a single PDF and only `.pdf` files can be loaded. The first step is several documents of different kinds in one index; the long-term goal is answering from charts and maps, which are not plain text and will need their own way of being read and retrieved.
- **Rethink the model evaluation.** The evaluation now runs locally with a current judge (`evaluation/`), but the metrics are still the thesis ones. Review which metrics fit a maritime RAG assistant, for example answers given without any retrieved passage, which RAGAS scores poorly but does not flag.
- **From chatbot to agent, offline-first with optional internet.** Turn the fixed retrieve-then-answer pipeline into an agent that can choose among tools: the document search it has today, local tools that need no connection (unit and time conversions, distance, speed and fuel calculations), and online tools used only when a link is available on board, for example via satellite (Starlink Maritime): marine weather forecasts, notices to mariners and harbour-master ordinances, port information. Design constraints:
  - *Offline stays the default.* The agent must keep answering from local documents with no connection; online tools are an extra, and the agent says when it could not use them.
  - *The connection is intermittent and metered.* Check connectivity before each online call, keep requests small, cache what was downloaded and show its date, so stale data (an old forecast) is never presented as current.
  - *Use the link to refresh local knowledge.* When connected, download new or updated documents and rebuild the index, so the next offline answers are up to date.
  - *Small models are weak at tool calling.* Start with a small set of tools and a constrained choice (a router or structured output) rather than a free multi-step loop, and measure how often the right tool is chosen. Each extra step costs several seconds on CPU.
  - *Sources first.* Navigation-related answers must cite where the data came from (document page or online source and time), as the UI already does for passages.
