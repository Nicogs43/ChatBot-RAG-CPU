# Retrieval multilingue e ibrido — piano di implementazione

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** una seconda pipeline di retrieval (`hybrid_m3`: bge-m3 + chunk con intestazione + BM25/RRF + reranker con
soglia), selezionabile per profilo accanto a quella attuale (`baseline`), più un banco di prova del solo retrieval in
inglese e italiano e i run end-to-end di confronto.

**Architecture:** `config.retrieval_profiles` descrive le pipeline. Un oggetto `Retriever` (nuovo `bin/retrieval.py`)
carica indice, BM25 e reranker di un profilo ed espone `search()` (candidati + passaggi finali) e `retrieve()`.
`RagEngine` riceve un `Retriever` invece di (vectorstore, reranker). Le funzioni pure (intestazioni, RRF, metriche
del banco) stanno in moduli piccoli e testati senza modelli.

**Tech Stack:** Python 3.12, uv, LangChain (FAISS, `BM25Retriever` con `rank-bm25`), OpenVINO/optimum-intel,
pytest, ruff.

**Spec:** [docs/superpowers/specs/2026-12-08-retrieval-multilingue-ibrido-design.md](../specs/2026-12-08-retrieval-multilingue-ibrido-design.md)

## Global Constraints

- Tutto su CPU con OpenVINO; embedder `BAAI/bge-m3` esportato int8 in `models/BAAI/bge-m3`.
- bge-m3 si interroga con `query_instruction=""`; bge-small-en mantiene l'istruzione di default.
- `default_retrieval_profile = "baseline"`: il default **non** cambia in questo piano.
- Con il profilo `baseline` e senza `--match-language` prompt, indice e parametri sono identici a oggi (riproducibilità
  della tesi). L'indice `vectorstore_ov_400_50` non si tocca.
- Dipendenze solo con `uv add`; mai modificare `uv.lock` a mano.
- `uv run pytest` resta veloce, senza modelli, indice o rete. Prima di ogni commit: `uv run ruff check . --fix && uv run ruff format .`.
- Messaggi di commit con la riga `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Le pagine sono gli indici 0-based di PyPDFLoader (`metadata["page"]`); nella UI pagina = indice + 1.

## Review Focus

1. Domanda senza termini utili per BM25 (es. solo "?" o solo stopword): nessun crash, si usa la sola ricerca vettoriale. → Task 3.
2. Profilo ibrido senza reranker (`use_reranker=False`): restituisce i primi `top_n` della fusione, senza soglia. → Task 3.
3. Tutti i candidati sotto `rerank_threshold`: lista vuota, il motore risponde comunque come oggi con contesto vuoto. → Task 3.
4. Lo stesso chunk trovato sia da FAISS sia da BM25: compare una volta sola tra i candidati. → Task 3.
5. Profilo il cui indice non esiste su disco: errore chiaro che nomina la cartella mancante e `create_vectordb.py`. → Task 4.

---

### Task 1: Profili di retrieval in config ed embedder configurabile

**Files:**
- Modify: `bin/config.py`, `bin/vectordb.py` (`load_ov_embedding_model`), `download_embedding_model.py`
- Test: `tests/test_config.py`, `tests/test_vectordb.py`

**Interfaces:**
- Produces:
  - `config.retrieval_profiles: dict[str, dict]` con le chiavi `"baseline"` e `"hybrid_m3"`:
    - `baseline`: `vectorstore_path=str(ROOT/"vectorstore_ov_400_50")`, `embedding_model_id="BAAI/bge-small-en-v1.5"`,
      `query_instruction=None`, `hybrid=False`, `search_method="similarity_score_threshold"`, `vector_search_top_k=5`,
      `vector_rerank_top_n=2`, `score_threshold=0.6`.
    - `hybrid_m3`: `vectorstore_path=str(ROOT/"vectorstore_bge-m3_400_50")`, `embedding_model_id="BAAI/bge-m3"`,
      `query_instruction=""`, `hybrid=True`, `bm25=True`, `candidates=20`, `rrf_k=60`, `vector_rerank_top_n=2`,
      `rerank_threshold=0.0` (provvisori, si calibrano nel Task 6).
  - `config.default_retrieval_profile = "baseline"`.
  - `config.LANGUAGE_INSTRUCTION = "Always answer in the same language as the question."`
  - `config.QUESTIONS_IT_PATH = DATA_DIR / "questions_ground_truths_25_it.csv"`, `config.RETRIEVAL_EVAL_DIR = DATA_DIR / "retrieval_eval"`.
  - `vectorstore_path`, `embedding_model_id` e `retrieval_config` restano, ricavati dal profilo `baseline` (compatibilità).
  - `vectordb.load_ov_embedding_model(model_name_or_path: str = embedding_model_id, query_instruction: str | None = None)`:
    se `query_instruction` non è `None` lo passa a `OpenVINOBgeEmbeddings`.
  - `download_embedding_model.py [model_id] [--weight-format int8|fp16|fp32]`, con default `BAAI/bge-small-en-v1.5` e `fp32`
    (stesso comportamento di oggi senza argomenti). Per bge-m3: `uv run python download_embedding_model.py BAAI/bge-m3 --weight-format int8`.

- [ ] **Step 1: test che falliscono**
  - `test_config.py::test_baseline_profile_matches_the_thesis_settings`: `retrieval_profiles["baseline"]` ha i valori sopra e `retrieval_config` coincide con i suoi parametri di ricerca.
  - `test_config.py::test_default_profile_is_baseline`.
  - `test_config.py::test_every_profile_has_index_and_embedder`: ogni profilo ha `vectorstore_path`, `embedding_model_id`, `hybrid`.
  - `test_vectordb.py::test_query_instruction_is_passed_only_when_given`: con il monkeypatch già usato nei test esistenti, `load_ov_embedding_model("BAAI/bge-m3", query_instruction="")` passa `query_instruction == ""`; senza argomento la chiave non viene passata.
- [ ] **Step 2:** `uv run pytest tests/test_config.py tests/test_vectordb.py -v` → FAIL.
- [ ] **Step 3:** implementare quanto descritto sopra.
- [ ] **Step 4:** `uv run pytest` → tutto PASS.
- [ ] **Step 5:** lint, poi commit `Add retrieval profiles and a configurable embedding model` (includere anche spec e piano in `docs/superpowers/`).

### Task 2: Chunk con intestazione di sezione

**Files:**
- Create: `bin/sections.py`
- Modify: `bin/vectordb.py` (`create_vectordb`), `bin/create_vectordb.py`
- Test: `tests/test_sections.py`

**Interfaces:**
- Produces:
  - `sections.annotate_chunks(chunks: list[Document]) -> list[Document]`: i chunk arrivano nell'ordine del documento; restituisce nuovi `Document` con il testo prefissato da una riga di intestazione e i metadati originali più `section` (es. `"10.57"`), `place` (es. `"Isola del Giglio"` o `None`), `sector` (es. `"Sector 10. Italy—West Coast—Ruisseau Saint-Louis to Promontorio di Piombino"` o `None`).
  - Formato dell'intestazione: `[<place> — <section> — <sector>]\n` omettendo le parti mancanti; nessuna intestazione se mancano tutte.
  - `create_vectordb(..., section_headers: bool = False)` e flag `--section-headers` di `create_vectordb.py`; il flag annota i chunk dopo lo split.
- Regole di parsing (dettagli al builder): il titolo di un paragrafo è la prima occorrenza di `NN.NN` seguito da spazio e da un nome, di solito con coordinate (`10.20 Golfo Marconi (44�18'N., 9�15'E.)`, `12.47 Carloforte (39�08'N., ...)`); le occorrenze successive dello stesso numero attaccate al testo (`10.57Punta del Fenaio ...`) ereditano il titolo. Un chunk senza numero eredita la sezione del chunk precedente. Il settore viene dalle testate di pagina `Sector NN. ...`. Il testo ha `�` al posto di trattini e gradi.

- [ ] **Step 1: test che falliscono**, con frammenti reali del corpus come input:
  - `test_continuation_paragraph_inherits_the_title`: chunk 1 contiene `"... Giglio Marina (42�22'N., 10�55'E.), a village ..."` sotto `"10.57 Isola del Giglio (42�21'N., 10�55'E.) ..."`; chunk 2 inizia con `"10.57Punta del Fenaio is the NW extremity"` → `chunk2.metadata["section"] == "10.57"`, `place == "Isola del Giglio"`, il testo inizia con `"[Isola del Giglio — 10.57"`.
  - `test_chunk_without_paragraph_number_inherits_from_previous`.
  - `test_sector_comes_from_the_page_header`: un chunk che contiene `"Sector 10. Italy�West Coast�Ruisseau Saint-Lo uis to Promontorio di Piombino    243"` imposta `sector` che inizia con `"Sector 10."`.
  - `test_first_chunk_before_any_section_has_no_header`: il testo resta invariato, `section is None`.
  - `test_source_and_page_are_kept`.
- [ ] **Step 2:** `uv run pytest tests/test_sections.py -v` → FAIL.
- [ ] **Step 3:** implementare `sections.py` e il flag.
- [ ] **Step 4:** `uv run pytest` → PASS. Controllo manuale veloce: annotare i chunk dell'indice attuale (letti dal docstore, come in `index.pkl`) e stampare 10 intestazioni a caso. Atteso: la maggior parte ha `place` plausibile; annotare nel messaggio di commit la quota di chunk senza `place`.
- [ ] **Step 5:** lint, poi commit `Prefix chunks with their section and place`.

### Task 3: Ricerca ibrida, fusione e soglia sul reranker

**Files:**
- Modify: `bin/vectordb.py`, `pyproject.toml`/`uv.lock` (`uv add rank-bm25`)
- Test: `tests/test_vectordb.py`

**Interfaces:**
- Consumes: niente dai task precedenti oltre a `Document`.
- Produces (tutto in `vectordb.py`):
  - `@dataclass RetrievalResult: candidates: list[Document]; final: list[Document]`.
  - `rerank_documents(reranker, docs: list[Document], question: str, top_n: int) -> list[Document]`: il ciclo attuale di ripristino dei metadati, estratto; aggiunge `relevance_score`.
  - `baseline_search(vector_index, question, reranker=None, search_method=..., vector_search_top_k=5, vector_rerank_top_n=2, score_threshold=0.6) -> RetrievalResult`; `retrieve_documents(...)` mantiene la sua firma e restituisce `baseline_search(...).final` (i test esistenti non cambiano).
  - `bm25_tokenize(text: str) -> list[str]`: minuscole, solo sequenze alfanumeriche (Unicode, accenti inclusi), nessuno stemming.
  - `build_bm25(docs: list[Document], k: int) -> BM25Retriever` con `preprocess_func=bm25_tokenize`.
  - `reciprocal_rank_fusion(rankings: list[list[Document]], rrf_k: int = 60, limit: int | None = None) -> list[Document]`: punteggio `sum(1 / (rrf_k + rank))` con rank da 1; i duplicati sono riconosciuti da `page_content`; a parità di punteggio vince il primo ranking.
  - `hybrid_search(vector_index, question, bm25=None, reranker=None, candidates=20, rrf_k=60, vector_rerank_top_n=2, rerank_threshold=0.0) -> RetrievalResult`: `vector_index.similarity_search(question, k=candidates)` senza soglia; BM25 con `k=candidates` se presente e se `bm25_tokenize(question)` non è vuoto; fusione limitata a `candidates`. Con reranker: `rerank_documents(..., top_n=vector_rerank_top_n)` e poi scarta i passaggi con `relevance_score < rerank_threshold`. Senza reranker: i primi `vector_rerank_top_n` della fusione.

- [ ] **Step 1: test che falliscono** (indice FAISS con `DeterministicFakeEmbedding` e `FakeReranker` come nei test esistenti):
  - `test_rrf_rewards_documents_found_by_both_rankings`: A primo in un ranking e terzo nell'altro batte B, primo in uno solo.
  - `test_rrf_deduplicates_the_same_chunk` (Review Focus 4).
  - `test_bm25_tokenize_keeps_accents_and_drops_punctuation`: `bm25_tokenize("Qual è il pescaggio a Sanremo?") == ["qual", "è", "il", "pescaggio", "a", "sanremo"]`.
  - `test_bm25_finds_a_proper_name_the_vector_search_misses`: con l'embedding fake, una domanda che contiene `"Chioggia"` porta il chunk di Chioggia tra i candidati.
  - `test_hybrid_without_usable_terms_uses_vector_only` (Review Focus 1): domanda `"?"`, nessun errore, candidati = risultati vettoriali.
  - `test_hybrid_without_reranker_returns_top_n_of_fusion` (Review Focus 2).
  - `test_rerank_threshold_drops_low_scores`: con `FakeReranker` (punteggi 0.9, 0.8) e soglia 0.85 resta un solo passaggio; con soglia 0.95 la lista è vuota (Review Focus 3).
  - `test_hybrid_final_passages_keep_source_and_page`.
- [ ] **Step 2:** `uv run pytest tests/test_vectordb.py -v` → FAIL.
- [ ] **Step 3:** `uv add rank-bm25`, poi implementare.
- [ ] **Step 4:** `uv run pytest` → PASS.
- [ ] **Step 5:** lint, poi commit `Add hybrid BM25 + vector search with a reranker threshold`.

### Task 4: `Retriever`, profilo negli entry point e riga sulla lingua

**Files:**
- Create: `bin/retrieval.py`
- Modify: `bin/chatbot.py`, `bin/main.py`, `bin/main_gradio.py`, `bin/test_SLMs.py`, `bin/time_inference.py`, `tests/conftest.py`
- Test: `tests/test_retrieval.py`, `tests/test_chatbot.py`, `tests/test_main_gradio.py`

**Interfaces:**
- Consumes: `retrieval_profiles`, `default_retrieval_profile`, `LANGUAGE_INSTRUCTION`, `QUESTIONS_PATH` (Task 1); `baseline_search`, `hybrid_search`, `build_bm25`, `RetrievalResult`, `load_ov_embedding_model(..., query_instruction)` (Tasks 1, 3).
- Produces:
  - `retrieval.Retriever(vectorstore, reranker, profile: dict, bm25=None)` con `search(question) -> RetrievalResult` (instrada su `baseline_search` o `hybrid_search` in base a `profile["hybrid"]`) e `retrieve(question) -> list[Document]` (= `search(question).final`). Attributo `name` (nome del profilo) per i log e il banco.
  - `retrieval.load_retriever(profile_name: str = default_retrieval_profile, use_reranker: bool = True, overrides: dict | None = None) -> Retriever`: applica `overrides` a una copia del profilo; se manca la cartella `vectorstore_path` solleva `FileNotFoundError` con il percorso e il suggerimento `create_vectordb.py` (Review Focus 5); costruisce BM25 dai documenti del docstore FAISS se `profile.get("bm25")`.
  - `chatbot.load_retrieval_resources(use_reranker=True, profile: str = default_retrieval_profile) -> Retriever` (wrapper di `load_retriever`).
  - `chatbot.RagEngine(model_key: str, retriever, match_language: bool = False)`: se `match_language`, il system prompt diventa `system_prompt + "\n" + LANGUAGE_INSTRUCTION`; `retrieve()` delega al retriever.
  - Argomenti CLI: `--profile {baseline,hybrid_m3}` (default `default_retrieval_profile`) e `--match-language` in `main.py`, `main_gradio.py`, `test_SLMs.py`, `time_inference.py`; in più `test_SLMs.py --questions PATH` (default `QUESTIONS_PATH`).
  - `conftest.FakeRetriever(docs)` con `retrieve` e `search`; `make_engine` lo passa a `RagEngine` invece di patchare `chatbot.retrieve_documents`.

- [ ] **Step 1: test che falliscono**
  - `test_retrieval.py::test_missing_index_names_the_folder_and_the_build_command` (Review Focus 5).
  - `test_retrieval.py::test_profile_routes_to_baseline_or_hybrid` (monkeypatch di `baseline_search`/`hybrid_search` in `retrieval`).
  - `test_retrieval.py::test_overrides_do_not_modify_the_shared_profile`.
  - `test_chatbot.py::test_match_language_appends_the_instruction` e `test_default_system_prompt_is_unchanged` (il prompt di `qwen_0.5b` senza flag è identico a `QWEN_DEFAULT_RAG_PROMPT`).
  - Aggiornare i test esistenti di `test_chatbot.py` e `test_main_gradio.py` alla nuova firma; i loro asserti non cambiano.
- [ ] **Step 2:** `uv run pytest -v` → i nuovi test FAIL.
- [ ] **Step 3:** implementare e aggiornare gli entry point. In `main_gradio.py`, `load_model` passa il retriever (`RagEngine(model_key, _resources, ...)`); profilo e `match_language` vengono dagli argomenti CLI e restano fissi per tutta la sessione.
- [ ] **Step 4:** `uv run pytest` → PASS. Smoke test se `models/` e l'indice attuale ci sono: `cd bin && uv run python main.py --model qwen_0.5b` con una domanda, risposta come prima.
- [ ] **Step 5:** lint, poi commit `Route retrieval through profiles and add the answer-language option`.

### Task 5: Banco di prova del retrieval

**Files:**
- Create: `bin/retrieval_bench.py`
- Test: `tests/test_retrieval_bench.py`

**Interfaces:**
- Consumes: `load_retriever`, `Retriever.search`, `RetrievalResult` (Task 4); `QUESTIONS_PATH`, `QUESTIONS_IT_PATH`, `RETRIEVAL_EVAL_DIR` (Task 1).
- Produces:
  - `load_gold(path: Path) -> dict[int, set[int]]`: legge `gold_pages.csv` (`question_index`, `pages` separati da `;`, `note`).
  - `first_hit_rank(docs: list[Document], gold_pages: set[int]) -> int | None`: rank 1-based del primo documento con `metadata["page"]` in `gold_pages`. Una risposta a cavallo di due pagine si gestisce elencando entrambe le pagine nelle gold label.
  - `score_question(result: RetrievalResult, gold_pages: set[int], seconds: float) -> dict` con `hit_final: bool`, `hit_candidates: bool`, `reciprocal_rank: float` (0 se nessun hit nei finali), `empty: bool`, `seconds`.
  - `summarize(rows: list[dict]) -> dict` con `hit_at_final`, `recall_at_candidates`, `mrr`, `n_empty`, `mean_seconds`, `n_questions`.
  - CLI: `uv run python retrieval_bench.py --profiles baseline hybrid_m3 --langs en it [--set KEY=VALUE ...] [--tag NAME] [--output-dir DIR]`. `--set` converte il valore con `ast.literal_eval` (stringa se fallisce) e lo passa come `overrides`. Stampa una tabella profilo × lingua; scrive `<tag|profile>_<lang>_per_question.csv` (domanda, pagine gold, pagine trovate, metriche) e aggiunge una riga a `summary.csv` con profilo, lingua, overrides e metriche. Per ogni profilo carica un solo retriever e lo usa per tutte le lingue.

- [ ] **Step 1: test che falliscono**
  - `test_first_hit_rank`: pagine `[7, 3, 9]` e gold `{3}` → 2; gold `{1}` → `None`.
  - `test_score_question_empty_result`: `final=[]` → `empty=True`, `hit_final=False`, `reciprocal_rank=0`.
  - `test_summarize`: due righe (una hit al rank 1, una miss) → `hit_at_final == 0.5`, `mrr == 0.5`.
  - `test_load_gold_parses_multiple_pages`: `"3;4"` → `{3, 4}`.
  - `test_set_values_are_typed`: `"candidates=30"` → `{"candidates": 30}`, `"vectorstore_path=../x"` → stringa.
- [ ] **Step 2:** `uv run pytest tests/test_retrieval_bench.py -v` → FAIL.
- [ ] **Step 3:** implementare.
- [ ] **Step 4:** `uv run pytest` → PASS.
- [ ] **Step 5:** lint, poi commit `Add a retrieval-only bench`.

### Task 6: Gold label e domande in italiano (dati in bozza)

**Files:**
- Create: `data/retrieval_eval/gold_pages.csv`, `data/questions_ground_truths_25_it.csv`

- [ ] **Step 1: gold label.** Per ogni riga di `data/questions_ground_truths_25.csv` (`question_index` 0–24) trovare le pagine (indici di `metadata["page"]`) che contengono la ground truth: cercare le parole chiave nel docstore dell'indice attuale (o nel PDF con PyPDFLoader), leggere i passaggi e confrontarli con la ground truth. Elencare tutte le pagine che la sostengono, comprese le due pagine di una risposta a cavallo. In `note` scrivere il paragrafo (es. `10.57`) e, se la ground truth non si trova o è sostenuta solo in parte, dirlo.
- [ ] **Step 2: traduzione.** `questions_ground_truths_25_it.csv` con le stesse colonne (`Question,ground_truths`) e lo stesso ordine. Traduzione naturale, da diportista italiano: nomi italiani dei luoghi (Genova, Sanremo, Isola del Giglio), lessico nautico (pescaggio, rada, ridosso, fondale, ormeggio), refusi degli originali corretti ("intesity" → intensità).
- [ ] **Step 3: verifica.** `uv run python -c` che controlla 25 righe in entrambi i file, `question_index` 0–24 senza buchi e nessuna pagina fuori dall'intervallo del PDF. Poi `cd bin && uv run python retrieval_bench.py --profiles baseline --langs en`. Atteso: `hit_at_final` intorno alla context recall osservata (circa 0.2–0.4) e 5 domande vuote. Se il valore è molto lontano, ricontrollare le label prima di proseguire.
- [ ] **Step 4:** commit `Add draft gold pages and Italian evaluation questions`. Nel resoconto all'utente chiedere di rivedere entrambi i file (non bloccante).

### Task 7: Indici bge-m3, griglia e scelta dei parametri

**Files:**
- Modify: `bin/config.py` (valori di `hybrid_m3`)
- Create: `data/retrieval_eval/README.md`, `data/retrieval_eval/summary.csv` e i CSV per domanda

- [ ] **Step 1: export ed indici.** `uv run python download_embedding_model.py BAAI/bge-m3 --weight-format int8`; poi da `bin/` costruire tre indici con `--embedding_model BAAI/bge-m3`:
  - `../vectorstore_bge-m3_400_50` con `--section-headers`;
  - `../vectorstore_bge-m3_800_100` con `--section-headers --chunk_size 800 --chunk_overlap 100`;
  - `../vectorstore_bge-m3_400_50_noheaders` senza intestazioni, per l'ablazione.

  Annotare i tempi di costruzione. Le cartelle dei vectorstore non vanno committate, come l'attuale (controllare `.gitignore`).
- [ ] **Step 2: baseline.** `retrieval_bench.py --profiles baseline --langs en it`.
- [ ] **Step 3: griglia.** Su `hybrid_m3`, in entrambe le lingue: `candidates` ∈ {10, 20, 30}, `vector_rerank_top_n` ∈ {2, 3}, `rerank_threshold` ∈ {0.0, 0.05, 0.1, 0.2}, indice 400/50 contro 800/100. Ablazioni sul punto scelto: `bm25=False` e indice `_noheaders`. Ogni combinazione con un `--tag` leggibile.
- [ ] **Step 4: scelta.** Per `candidates` prendere il valore più basso oltre il quale `recall_at_candidates` non sale più. Per la soglia, la più alta che non fa perdere hit rispetto a 0.0. Preferire un punto stabile, i cui vicini nella griglia sono simili, al massimo isolato; differenze di 1–2 domande sono rumore. Aggiornare `hybrid_m3` in `config.py` (ed eventualmente `vectorstore_path`). `top_n` resta 2 salvo un guadagno chiaro con 3.
- [ ] **Step 5: resoconto.** `data/retrieval_eval/README.md`, in italiano come `data/inference_time/README.md`:
  - come si legge il banco;
  - tabella baseline e `hybrid_m3` scelto, per lingua;
  - griglia completa e ablazioni;
  - tempi di retrieval;
  - domande ancora sbagliate, indicando se l'errore è un porto sbagliato (utile per decidere sull'approccio C);
  - avviso che le label sono in bozza finché l'utente non le rivede.
- [ ] **Step 6:** `uv run pytest` → PASS; commit `Calibrate the hybrid_m3 profile on the retrieval bench`.

### Task 8: Verifica end-to-end e documentazione

**Files:**
- Create: `data/retrieval_hybrid_m3/{en,it}/{baseline,hybrid_m3}/qwen_0.5b_data_with_answer.csv`, metriche RAGAS, `data/retrieval_hybrid_m3/README.md`, CSV di tempi e RAM
- Modify: `CLAUDE.md`, `README.md`

- [ ] **Step 1: quattro run di generazione** da `bin/`, tutti con `--models qwen_0.5b --match-language`:
  - `--profile baseline --output-dir ../data/retrieval_hybrid_m3/en/baseline`;
  - `--profile hybrid_m3 --output-dir ../data/retrieval_hybrid_m3/en/hybrid_m3`;
  - gli stessi due con `--questions ../data/questions_ground_truths_25_it.csv` e cartelle `it/...`.
- [ ] **Step 2: RAGAS.** `uv run evaluation/ragas_metrics.py <i quattro csv> --runs 3` con il giudice di default. Le metriche si scrivono in `<cartella del csv>/metrics/<giudice>/`.
- [ ] **Step 3: RAM e tempi.** `uv run python time_inference.py --mode first --models qwen_0.5b --profile hybrid_m3 --output-dir ../data/retrieval_hybrid_m3/inference_time`, più lo stesso con `--profile baseline` per confronto.
- [ ] **Step 4: resoconto** `data/retrieval_hybrid_m3/README.md`, in italiano:
  - tabella delle metriche medie per i 4 run;
  - context recall e precision prima e dopo;
  - RAM e tempi;
  - nota che answer relevancy e semantic similarity usano un embedder inglese (bge-base-en) e su risposte italiane valgono poco;
  - un paragrafo con le conclusioni e la decisione che resta all'utente: cambiare il default e/o passare all'approccio C.
- [ ] **Step 5: documentazione.** Aggiornare `CLAUDE.md` e `README.md`:
  - comandi: `--profile`, `--match-language`, `--questions`, `retrieval_bench.py`, `create_vectordb.py --section-headers`, `download_embedding_model.py` con argomenti;
  - architettura: `retrieval.py`, profili, `sections.py`, ricerca ibrida;
  - test: i nuovi file di test;
  - flusso dati: `data/retrieval_eval/` e `data/retrieval_hybrid_m3/`.
- [ ] **Step 6:** `uv run pytest` e lint, poi commit `Evaluate hybrid_m3 end to end and document the retrieval profiles`.
