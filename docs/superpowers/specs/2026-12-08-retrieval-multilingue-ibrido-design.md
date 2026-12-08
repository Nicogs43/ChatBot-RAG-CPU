# Retrieval multilingue e ibrido — design

Data: 2026-12-08. Stato: in attesa di approvazione.

## Perché

Prima di passare alla versione agentica di MarineChat il retrieval deve diventare affidabile. Oggi molte domande non
ricevono contesto, oppure ricevono passaggi pertinenti per argomento ma riferiti al porto sbagliato. Un modello piccolo
non può rimediare a un contesto sbagliato.

La lingua prioritaria diventa l'italiano: gli utenti scriveranno in italiano. Il PDF (Sailing Directions Pub. 131,
`samples/Ports_chapters_10_to_20.pdf`) resta in inglese, quindi il retrieval deve abbinare domande italiane a testo
inglese. L'inglese deve continuare a funzionare.

## Stato attuale (dati del run qwen3.5_0.8b, giudice DeepSeek)

- Context recall media 0.24: in circa 16 domande su 25 il contesto non contiene la risposta.
- 5 domande su 25 non ricevono nessun passaggio (Napoli, Pianosa, marrobbio, Giglio, Chioggia), anche se i termini
  compaiono nell'indice (es. "Chioggia" in 19 chunk). Le scarta la soglia `score_threshold=0.6` sulla similarità.
- Errore dominante, il porto sbagliato: Alassio → Golfo Aranci, San Remo → Trapani/Marsala, Portoferraio → Soverato,
  Portofino → riserva di La Spezia. I chunk da 400 caratteri spesso non contengono il nome del porto, che sta nel
  titolo del paragrafo (es. "10.57 ... Giglio Marina (42°22'N., ...)"; i paragrafi successivi ripetono solo "10.57").
- Il reranker vede solo 5 candidati (top_k=5) e ne tiene 2: se il passaggio giusto non è tra i primi 5 è perso.
- L'embedder `BAAI/bge-small-en-v1.5` è solo inglese. Il reranker `bge-reranker-v2-m3` è già multilingue.

Le risposte sono nel corpus: il problema è il retrieval, non i documenti.

## Obiettivi

1. Un banco di prova del solo retrieval, veloce e senza modello generativo, in inglese e in italiano.
2. Una nuova pipeline di retrieval (approccio A, sotto) che migliori sul banco rispetto a quella attuale, in entrambe
   le lingue.
3. Le 25 domande di valutazione anche in italiano, per misurare la versione italiana con lo stesso metodo.
4. Alla fine, un run RAGAS di conferma con un modello veloce, così da vedere i numeri end-to-end.

## Non obiettivi

- Il filtro per porto (approccio C): lo valutiamo solo se dopo A i numeri mostrano che il problema resta.
- La versione agentica.
- Cambiare i modelli generativi, la UI Gradio o i system prompt, salvo la riga sulla lingua di risposta (vedi
  "Scelte mie").
- Tradurre il PDF o aggiungere altri documenti al corpus.

## Anti-obiettivi (sarebbe un fallimento anche se "funziona")

- Ottimizzare la pipeline sulle 25 domande fino a sovradattarla: ogni parametro va scelto per ragioni generali e
  verificato sul banco, senza regole scritte su singole domande.
- Rompere la riproducibilità dei risultati della tesi: l'indice vecchio, i CSV e il codice che li produce devono
  restare utilizzabili.
- Peggiorare in modo sensibile la reattività su CPU: la ricerca di una domanda deve restare sotto il secondo circa
  (embedding + BM25 + rerank) sulla macchina di sviluppo.

## Vincoli

- Tutto in locale su CPU Intel con OpenVINO, come il resto del progetto.
- RAM: nessun limite fissato dall'utente (si può usare tutta quella della macchina). bge-m3 int8 occupa ~600 MB oltre
  al reranker e allo SLM; la RAM del profilo nuovo si misura con `time_inference.py` e si riporta, senza farne un
  vincolo.
- Dipendenze gestite con uv (`uv add`), mai modificare `uv.lock` a mano.
- La suite di test resta veloce e senza modelli, indice o rete (fake come in `tests/conftest.py`).
- Tutti gli entry point passano già da `load_retrieval_resources` + `RagEngine.retrieve`: la nuova pipeline va
  inserita lì, così main, Gradio, test_SLMs e time_inference la usano senza modifiche.

## Approcci considerati

- **A. Embedder multilingue + retrieval ibrido (scelto).** bge-m3 al posto di bge-small-en; chunk con porto/sezione
  in testa; BM25 affiancato alla ricerca vettoriale; più candidati al reranker; soglia sul punteggio del reranker.
  Costo: ~600 MB di RAM in più, ricostruzione dell'indice, query embedding più lento (~100–200 ms).
- **B. Traduzione della domanda con lo SLM e pipeline inglese.** Scartato: una chiamata in più al modello per domanda
  (secondi con Qwen 0.5B, molto di più con Phi/Gemma), e i modelli piccoli storpiano proprio i nomi dei luoghi.
- **C. A + filtro per porto** (indice porto → sezioni ricavato dal PDF, alias Genova/Genoa). Rimandato: è il rimedio
  più diretto al porto sbagliato ma costa più lavoro. Lo si decide dopo aver visto i numeri di A.

L'utente ha scelto A ("poi vediamo i numeri").

## Design

### 1. Banco di prova del retrieval

- **Gold labels.** Per ognuna delle 25 domande, le pagine del PDF (indice `page` di PyPDFLoader, 0-based come nei
  metadati) che contengono la risposta. File: `data/retrieval_eval/gold_pages.csv` (colonne: `question_index`,
  `pages`, `note`). Si preparano cercando nel testo del PDF e confrontando con la ground truth; una domanda può avere
  più pagine. L'utente rivede le label prima che i numeri vengano usati per decidere.
- **Domande italiane.** `data/questions_ground_truths_25_it.csv`, stesso formato e stesso ordine del file inglese
  (`Question,ground_truths`), con domanda e ground truth tradotte. Una traduzione naturale, come la scriverebbe un
  diportista italiano: nomi italiani dei luoghi (Genova, Sanremo), lessico nautico italiano (pescaggio, rada, ridosso),
  refusi degli originali corretti. L'utente la rivede.
- **Script** `bin/retrieval_bench.py` (gira nell'ambiente del progetto, come gli altri script di `bin/`): per ogni
  configurazione e lingua calcola, sulle 25 domande:
  - `hit@final`: quota di domande in cui almeno un passaggio finale (quelli passati al modello) cade su una pagina gold;
  - `recall@candidates`: lo stesso sui candidati prima del rerank (dice se il problema è nella ricerca o nel rerank);
  - `MRR` sui passaggi finali;
  - numero di domande senza contesto;
  - tempo medio di retrieval per domanda.

  Stampa una tabella e salva un CSV per domanda e uno riassuntivo in `data/retrieval_eval/` (sovrascrivibile con
  `--output-dir`). Configurazioni minime: `baseline` (pipeline attuale, indice attuale) e `hybrid_m3` (nuova).
  Lo script deve permettere di variare i parametri principali (candidati, top_n, soglia, peso BM25, on/off BM25,
  on/off intestazioni) per esperimenti di ablazione.

### 2. Embedder multilingue

- `BAAI/bge-m3` esportato in OpenVINO int8 in `models/BAAI/bge-m3` da `download_embedding_model.py`, che diventa
  parametrico (id del modello come argomento, default il modello configurato; il formato dei pesi è una decisione del
  builder, int8 di default).
- bge-m3 usa pooling CLS e vettori normalizzati come bge-small, ma **non vuole l'istruzione di query** che
  `OpenVINOBgeEmbeddings` aggiunge di default per i modelli non `-zh`: per bge-m3 va impostata
  `query_instruction=""`.
- Nuovo indice in una cartella separata (es. `vectorstore_bge-m3_<chunk>_<overlap>`); l'indice attuale resta.

### 3. Chunk con intestazione

- In fase di indicizzazione ogni chunk riceve in testa il contesto della sezione a cui appartiene: almeno il titolo
  del paragrafo numerato (es. `10.57`) con il nome del luogo, e se possibile il titolo del settore
  ("Sector 10. Italy—West Coast..."). Esempio: `[Isola del Giglio — 10.57 — Sector 10, Italy West Coast]\n<testo>`.
- Il titolo si ricava dal testo: la prima occorrenza di un numero di paragrafo seguita da un nome (spesso con
  coordinate) definisce il titolo; i paragrafi successivi con lo stesso numero lo ereditano. Le pagine hanno caratteri
  rovinati dall'estrazione (`�` al posto di trattini e gradi, parole spezzate): l'estrazione deve tollerarli.
  I dettagli del parsing sono lasciati al builder; il banco dice se funziona.
- L'intestazione entra sia nell'embedding sia nel testo BM25 sia nel testo mostrato allo SLM e nella UI, così anche
  il modello sa di quale porto parla il passaggio.
- `source` e `page` restano nei metadati; si aggiungono i campi della sezione (es. `section`, `place`).
- Dimensione dei chunk: si parte da 400/50 per confronto con la baseline; il banco prova anche valori maggiori
  (es. 800/100). Si sceglie la combinazione migliore tenendo conto che allo SLM arrivano solo `top_n` passaggi.

### 4. Ricerca ibrida e reranking

- Due ricerche in parallelo sullo stesso insieme di chunk: vettoriale (FAISS + bge-m3) e lessicale (BM25). BM25 aiuta
  sui nomi propri, che spesso coincidono tra domanda italiana e testo (Chioggia, Portofino, Genova).
- Fusione con Reciprocal Rank Fusion, poi i primi N candidati (default proposto 20–30, deciso col banco) vanno al
  reranker, che ne tiene `top_n` (default 2 come oggi; il banco può suggerire 3).
- La soglia si sposta dalla similarità vettoriale al punteggio del reranker (`relevance_score`), con valore calibrato
  sul banco. Nessuna soglia sulla ricerca vettoriale.
- Senza reranker (`use_reranker=False`) la pipeline restituisce i primi `top_n` della fusione.
- Se nessun passaggio supera la soglia il comportamento resta quello di oggi (contesto vuoto, il modello dice di non
  sapere).
- Implementazione di BM25: libreria a scelta del builder (es. `rank_bm25` tramite `BM25Retriever` di LangChain), da
  aggiungere con `uv add`. La tokenizzazione va scelta per testo inglese con domande italiane (minuscole, niente
  punteggiatura; nessuno stemming specifico per lingua, salvo che il banco mostri un vantaggio).
- L'indice BM25 si costruisce all'avvio dai documenti già salvati nel docstore FAISS (sono ~3000 chunk) o si salva
  accanto all'indice: scelta del builder, purché l'avvio non diventi sensibilmente più lento.

### 5. Configurazione e compatibilità

- `config.py` descrive le due pipeline (es. `retrieval_profiles = {"baseline": ..., "hybrid_m3": ...}` con indice,
  embedder e parametri) e quale è attiva. **Il default resta `baseline` finché l'utente, visti i numeri, non decide di
  cambiarlo**; il cambio del default è un passo separato.
- Gli entry point accettano la scelta del profilo dove ha senso (almeno `test_SLMs.py`, `main.py`,
  `main_gradio.py` tramite un argomento, o tutti tramite config: scelta del builder).
- `create_vectordb.py` può costruire il nuovo indice (embedder, intestazioni, cartella di destinazione).
- I risultati della tesi e gli script che li riproducono restano invariati con il profilo `baseline`.

### 6. Verifica end-to-end

Quando il banco mostra il miglioramento: `test_SLMs.py` con `qwen_0.5b` (o `qwen3.5_0.8b`) sul profilo nuovo, in
inglese e in italiano, con `--output-dir` in una cartella nuova (es. `data/retrieval_hybrid_m3/`), poi
`evaluation/ragas_metrics.py` con il giudice attuale. Il confronto va fatto con la baseline valutata dallo stesso
giudice e nello stesso formato dei contesti (lista di passaggi). `test_SLMs.py` deve poter leggere il file di domande
italiano (es. `--questions`). RAGAS su domande e risposte italiane va bene con lo stesso giudice; se le metriche
basate su embedding (answer relevancy, semantic similarity, con bge-base-en locale) risultano poco sensate in
italiano, lo si segnala nei risultati senza cambiare i modelli di valutazione in questo lavoro.

### 7. Test e documentazione

- Test senza modelli per: estrazione delle intestazioni (su testo d'esempio con i caratteri rovinati), fusione RRF,
  soglia sul punteggio del reranker, ripristino dei metadati, scelta del profilo, calcolo delle metriche del banco.
- Aggiornare `CLAUDE.md` (comandi, architettura del retrieval, profili, banco) e il README dove descrive la pipeline.

## Scelte mie (da verificare)

- Banco con label a livello di **pagina**, non di chunk: le label restano valide anche se il chunking cambia.
- Lo script del banco sta in `bin/` e non in `evaluation/`, perché ha bisogno di OpenVINO e dell'ambiente del
  progetto.
- Il default non cambia finché non lo decidi tu sui numeri.
- Le domande italiane le traduco io e tu le rivedi; lo stesso vale per le gold label.
- Lingua delle risposte: aggiungo ai system prompt una riga che chiede di rispondere nella lingua della domanda.
  È l'unica modifica ai prompt e serve solo perché la versione italiana abbia senso. La riga è legata al profilo:
  con `baseline` i prompt restano identici a quelli di oggi, così i run della tesi restano riproducibili.

- **Latenza come obiettivo morbido.** Il banco riporta il tempo di retrieval ma non lo usa come vincolo bloccante:
  il rerank di 20–30 coppie può costare 1–3 s su CPU, poco rispetto ai tempi di generazione. Si sceglie il numero di
  candidati più basso oltre il quale `recall@candidates` smette di crescere.
- **Criterio "meglio".** Metrica principale `hit@final`, guardata per lingua; secondarie: domande senza contesto e
  MRR. Con 25 domande, una differenza di 1–2 domande è rumore. Il banco riporta i numeri; la decisione di cambiare il
  default o di passare all'approccio C resta all'utente.
- **Contro il sovradattamento.** 25 domande sono troppo poche per separare calibrazione e test. I parametri partono
  da valori motivati in generale; si prova una griglia piccola (candidati, top_n, soglia, chunk) e si sceglie un
  punto stabile, non il massimo isolato. Si riporta l'intera griglia, non solo il vincitore.
- **Baseline italiana.** La riga sulla lingua di risposta è un'opzione separata dal profilo di retrieval. Il run di
  confronto italiano usa retrieval `baseline` più la riga sulla lingua, così il confronto isola il retrieval. Sono
  quindi quattro run di generazione con `qwen_0.5b`: baseline e nuova pipeline, in inglese e in italiano.
- **Revisione dell'utente non bloccante.** Pipeline e banco si costruiscono sulle label e sulle traduzioni in bozza;
  dopo la revisione dell'utente si rilanciano banco e run finali.
- **Pagine a cavallo.** Un chunk che occupa due pagine ha come `page` quella di inizio (comportamento di
  PyPDFLoader); conta come hit se una delle due pagine è gold.

## Lasciato al builder

Parsing delle intestazioni, libreria e tokenizzazione BM25, costante RRF, formato dei pesi di bge-m3, dove persistere
BM25, nomi dei file e delle cartelle nuove, forma esatta dei profili in config.
