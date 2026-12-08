# Installer Windows per MarineChat — design

Data: 2026-12-08. Stato: approvato.

## Perché

MarineChat oggi si installa solo da sviluppatore: `git clone`, `uv sync`, poi quattro o cinque script (alcuni
interattivi) che scaricano ed esportano in OpenVINO modelli, embedder e reranker, e ricostruiscono l'indice. Gli export
sono lenti e chiedono RAM; il PDF e tutti i modelli sono fuori da git.

Serve un modo per far girare la chat su un altro PC Windows usato da una persona non tecnica, senza clonare la repo.
Internet c'è al momento dell'installazione (non si installa in mare); dopo, la chat deve funzionare offline.

L'installazione deve reggere i future work del README senza essere rifatta: più documenti nell'indice, l'agente
offline-first con strumenti online occasionali (cache dei dati scaricati, chiavi API), l'aggiornamento della conoscenza
locale quando c'è connessione.

## Obiettivi

1. **Installazione con un doppio clic** su Windows 10/11 x64, senza diritti di amministratore, senza git, senza Python
   preinstallato.
2. Alla fine, **un'icona "MarineChat" sul desktop** che apre la chat Gradio nel browser, con il profilo `hybrid_m3` e
   **un solo modello consigliato**.
3. **Un'icona "Aggiorna MarineChat"** che porta codice, dipendenze, modelli, indice e documenti alla release più recente,
   senza toccare i dati dell'utente.
4. **Dopo l'installazione nessun accesso alla rete** è necessario per chattare.
5. Ambiente riproducibile: le stesse versioni delle librerie e gli stessi pesi dei modelli valutati nella tesi/nei run
   `hybrid_m3`.

## Non obiettivi

- Esperimenti, benchmark, valutazione RAGAS sul PC di destinazione (niente gruppo `dev`, niente `evaluation/`).
- Scelta del modello durante l'installazione (si installa solo quello consigliato; il menu a tendina della UI mostra
  comunque i modelli presenti su disco, quindi uno sviluppatore può aggiungerne altri a mano).
- Installazione senza rete, Linux, macOS, ARM.
- Firma del codice dell'installer (vedi Rischi).
- Ricostruire l'indice dai documenti dell'utente dalla UI: oggi c'è un solo PDF. La struttura delle cartelle lo prevede
  (sotto), il comando arriverà con il future work "più documenti".
- L'agente e i tool online: qui si prepara solo il posto dove staranno cache e chiavi.

## Anti-obiettivi (sarebbe un fallimento anche se funziona)

- Chiedere alla persona di aprire un terminale, digitare comandi o modificare file di configurazione.
- Esportare/quantizzare modelli sul PC di destinazione (lento, rischia di finire la RAM, risultati diversi da quelli
  valutati).
- Un aggiornamento che cancella modelli, indice, cache o `.env` e costringe a riscaricare tutto.
- Rompere il flusso di sviluppo attuale (`uv run python main_gradio.py` dalla repo, test, script di valutazione).

## Vincoli

- Tutte le dipendenze passano da `uv.lock` (`uv sync --frozen --no-dev`). Su Windows torch da PyPI è già solo CPU.
- Python 3.12 (`requires-python = ">=3.12,<3.13"`); `uv` lo scarica da solo nella cartella utente.
- Il repo GitHub `Nicogs43/ChatBot-RAG-CPU` è pubblico: lo zip del codice di una release si scarica senza token.
- `config.py` calcola tutti i percorsi da `ROOT` (la radice della repo). Gli asset del profilo `hybrid_m3` sono:
  `model/Qwen/Qwen2.5-0.5B-Instruct` (~980 MB), `models/BAAI/bge-m3` (~570 MB),
  `reranker/bge-reranker-v2-m3_quantized` (~580 MB), `vectorstore_bge-m3_800_100` (~8 MB),
  `samples/Ports_chapters_10_to_20.pdf` (~6 MB). L'indice è legato all'embedder che l'ha costruito.
- Spazio su disco necessario stimato: ~2,1 GB di asset + ~2 GB di ambiente Python + Python stesso. L'installer chiede
  almeno 6 GB liberi.

## Approcci considerati

- **A. Installer leggero che scarica tutto (scelto).** Un piccolo zip con lo script d'installazione: installa `uv`,
  scarica lo zip del codice della release, crea l'ambiente, scarica gli asset **già esportati** da HuggingFace, crea le
  icone. File distribuito minuscolo, aggiornabile, riusa `uv.lock`. Costo: rete necessaria all'installazione, e un
  passaggio una tantum dello sviluppatore per pubblicare gli asset su HF.
- **B. Pacchetto autosufficiente** (Python incorporato + dipendenze + modelli in un installer da diversi GB, Inno Setup
  o PyInstaller). Funziona senza rete, ma il vantaggio sparisce visto che la rete c'è; file enorme da rifare a ogni
  modifica, PyInstaller fragile con OpenVINO/torch, aggiornamenti scomodi. Scartato.
- **Docker.** Su Windows chiede Docker Desktop e WSL: troppo per una persona non tecnica. Scartato.

Scelta dell'utente: **A, con un solo modello consigliato**.

## Design

### 1. Codice e dati separati

Sul PC di destinazione tutto vive sotto `%LOCALAPPDATA%\MarineChat\` (niente diritti di amministratore):

```text
%LOCALAPPDATA%\MarineChat\
  uv\uv.exe                 uv in versione fissata, privato all'installazione (non tocca il PATH)
  app\                      codice della release (sostituito a ogni aggiornamento)
    .venv\                  ambiente creato da uv sync --frozen --no-dev
  data\                     tutto ciò che sopravvive agli aggiornamenti
    model\...               SLM (stessa struttura relativa di oggi)
    models\BAAI\bge-m3
    reranker\bge-reranker-v2-m3_quantized
    vectorstore_bge-m3_800_100\
    documents\              documenti da cui è costruito l'indice (oggi il PDF)
    cache\                  per i futuri tool online (dati scaricati con data)
    .env                    per le future chiavi API (creato vuoto)
  installed.json            versione installata, revisione degli asset, modello consigliato
  logs\                     log di installazione e di esecuzione
```

In `config.py` si aggiunge una radice dei dati separata dalla radice del codice:
`DATA_ROOT = Path(os.environ.get("MARINECHAT_DATA", ROOT))`. Tutti i percorsi di asset (`model/`, `models/`,
`reranker/`, `vectorstore_*`, `samples/` → `documents/` quando `MARINECHAT_DATA` è impostata, `.env`, `cache/`) si
calcolano da `DATA_ROOT`; `DATA_DIR` (risultati degli esperimenti) resta sotto `ROOT`. Senza la variabile d'ambiente
nulla cambia per lo sviluppo. Per il PDF: in modalità installata il percorso è `DATA_ROOT/documents/<nome>`; da
sviluppo resta `samples/`. (Scelta del builder come esprimerlo, purché i test esistenti restino verdi e ci sia un test
per ciascuna modalità.)

### 2. Gli asset: un repo HuggingFace e un manifest

- Lo sviluppatore carica **una volta** su un repo HuggingFace suo (es. `Nicogs43/marinechat-assets`, pubblico) gli
  export esatti che usa oggi: SLM consigliato, bge-m3 int8, reranker quantizzato, indice `vectorstore_bge-m3_800_100`
  e il PDF, con la stessa struttura di cartelle di `data\`. Si usano i propri export e non quelli ufficiali `OpenVINO/...`
  perché sono quelli valutati. Il PDF è una pubblicazione NGA (governo USA, pubblico dominio): ridistribuibile.
- Nella repo, un manifest `installer/manifest.json`: repo HF, **revisione fissata (hash del commit HF)**, chiave del
  modello consigliato (`qwen_0.5b`), profilo (`hybrid_m3`), elenco delle cartelle da scaricare, spazio richiesto.
  Il manifest viaggia con il codice: una release di codice indica esattamente quali asset le servono.
- Uno script Python dentro l'ambiente, `installer/fetch_assets.py`, legge il manifest e scarica con
  `huggingface_hub.snapshot_download` (già dipendenza transitiva, riprende i download interrotti) in `data\`, poi
  controlla che ci siano i file attesi (`openvino_model.xml` ecc.). Scarica solo ciò che manca o è cambiato di revisione.
- Uno script per lo sviluppatore, `installer/publish_assets.py`, carica le cartelle locali sul repo HF
  (`upload_folder`, token HF dello sviluppatore) e stampa l'hash da scrivere nel manifest.

Cambiare modello consigliato in futuro = nuovo export caricato su HF + manifest aggiornato + release; "Aggiorna" lo
scarica. Dopo un download riuscito, i modelli in `data\model` non più nel manifest vengono rimossi per liberare spazio.

### 3. L'installer

Distribuito come asset della release GitHub: `MarineChat-Installer.zip` con dentro
`Installa MarineChat.cmd` (wrapper che lancia PowerShell con `-ExecutionPolicy Bypass`) e `install.ps1`.
Passi di `install.ps1`, ognuno con un messaggio in italiano e semplice nella finestra:

1. Controlli: Windows x64, spazio libero ≥ 6 GB, RAM (avviso sotto 8 GB, non blocca), connessione a github.com e
   huggingface.co.
2. Scarica `uv` in versione fissata (zip ufficiale da GitHub releases di astral-sh/uv) in `MarineChat\uv\`.
3. Scarica lo zip del codice del tag di release (`/archive/refs/tags/<tag>.zip`), lo estrae in `app\`.
4. `uv sync --frozen --no-dev` in `app\` (uv scarica Python 3.12 e le ruote).
5. `uv run installer/fetch_assets.py` con `MARINECHAT_DATA` → scarica gli asset in `data\`.
6. Crea `data\documents`, `data\cache`, `data\.env` vuoto, scrive `installed.json`.
7. Crea i collegamenti sul desktop e nel menu Start: **MarineChat**, **Aggiorna MarineChat**,
   **Disinstalla MarineChat** (solo menu Start).
8. Messaggio finale: "Installazione completata. Apri MarineChat dal desktop."

Il tag da installare è scritto in `install.ps1` al momento della release (lo script che prepara lo zip lo inserisce),
così l'installer di una release installa quella release. Se un passo fallisce: messaggio comprensibile, percorso del log,
e rilanciare l'installer riparte da dove si era fermato (ogni passo è idempotente).

### 4. Avvio della chat

Il collegamento **MarineChat** lancia `app\launcher\marinechat.cmd`: imposta `MARINECHAT_DATA`, esegue
`uv run --frozen --no-sync python bin/main_gradio.py` (modello e profilo presi da `installed.json`/manifest), con
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` e `GRADIO_ANALYTICS_ENABLED=False` per garantire che non tenti
connessioni (se il tema carica font da Google, offline deve ripiegare sui font di sistema senza errori: da verificare
nel test in Sandbox). Gradio apre il browser come oggi.
La finestra della console resta aperta, ridotta a icona, con il titolo "MarineChat — chiudi questa finestra per uscire".
Se MarineChat è già in esecuzione (porta occupata e risponde), il collegamento apre solo il browser sulla pagina
esistente.

### 5. Aggiornamento

**Aggiorna MarineChat** esegue `update.ps1` (copiato in `MarineChat\`, fuori da `app\`): interroga l'API GitHub per
l'ultima release; se è più recente di `installed.json`, scarica il codice in una cartella temporanea, fa `uv sync`, poi
sostituisce `app\` solo se tutto è riuscito; quindi `fetch_assets.py` con il nuovo manifest. `data\` non viene mai
svuotata. Se non c'è rete o è già aggiornato, lo dice e si chiude. Questo è anche il canale con cui in futuro arriveranno
nuovi documenti e indici aggiornati (future work "usare il collegamento per aggiornare la conoscenza locale").

### 6. Disinstallazione

`uninstall.ps1`: chiede conferma, rimuove i collegamenti e `%LOCALAPPDATA%\MarineChat\` (con un'opzione per tenere
`data\`). La cache di Python e di uv (`%LOCALAPPDATA%\uv`) viene rimossa solo se è quella privata dell'installazione.

### 7. Preparare una release (lato sviluppatore)

Documentato nel README (sezione "Installazione su un altro PC" per l'utente, "Pubblicare una release" per lo
sviluppatore):

1. se gli asset sono cambiati: `uv run installer/publish_assets.py` → aggiornare la revisione nel manifest;
2. commit, tag `vX.Y.Z`;
3. `uv run installer/build_installer.py vX.Y.Z` → `dist/MarineChat-Installer.zip` con il tag inserito;
4. `gh release create vX.Y.Z dist/MarineChat-Installer.zip`.

### 8. Test

- pytest (niente rete, niente modelli): risoluzione dei percorsi con e senza `MARINECHAT_DATA`; lettura e validazione
  del manifest; `fetch_assets` con `snapshot_download` finto (cosa scarica, cosa salta, verifica dei file, rimozione dei
  modelli non più nel manifest); `build_installer` inserisce il tag.
- Verifica manuale prima della prima release, in **Windows Sandbox** (macchina pulita, senza Python né git):
  installazione, chat con rete staccata, aggiornamento a una release successiva, disinstallazione. La procedura va scritta
  in `installer/README.md`.

## Rischi

- **SmartScreen / Mark of the Web**: un `.cmd` scaricato da internet mostra "Windows ha protetto il PC"; la persona deve
  cliccare "Ulteriori informazioni → Esegui comunque". Si documenta con uno screenshot nelle istruzioni. La firma del codice
  costa e resta fuori.
- Antivirus aziendali che bloccano PowerShell con `-ExecutionPolicy Bypass`: fuori dal nostro controllo, documentato.
- Prima risposta lenta su CPU deboli: già noto, il modello consigliato è il più piccolo.
- Dipendenza da GitHub e HuggingFace al momento dell'installazione.

## Lasciato al builder

- Nomi esatti degli script e della cartella `installer/`, forma del manifest (purché contenga revisione HF fissata,
  modello consigliato, profilo, elenco cartelle).
- Versione di `uv` da fissare (l'ultima stabile al momento dell'implementazione).
- Come mostrare l'avanzamento dei download nella finestra (barra di `huggingface_hub` va bene).
- Come rilevare "già in esecuzione" (es. richiesta HTTP alla porta 7860).
