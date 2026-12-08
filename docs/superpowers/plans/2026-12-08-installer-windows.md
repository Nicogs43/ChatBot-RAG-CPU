# Installer Windows — piano di implementazione

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** installare MarineChat su un PC Windows di una persona non tecnica con un doppio clic, senza git né Python,
scaricando codice da GitHub Releases e asset già esportati da HuggingFace; icone per chat, aggiornamento e
disinstallazione; chat offline dopo l'installazione.

**Architecture:** `config.py` acquista una radice dei dati `DATA_ROOT` (variabile `MARINECHAT_DATA`, default `ROOT`),
così codice (`app\`) e dati (`data\`) stanno in cartelle separate e un aggiornamento sostituisce solo il codice. Una
nuova cartella `installer/` contiene il manifest degli asset (repo HF + revisione fissata + modello + profilo), gli
script Python (scaricare, pubblicare, avviare) testati con pytest, e gli script PowerShell/cmd per Windows che uno script
di build impacchetta nello zip della release.

**Tech Stack:** Python 3.12, uv, `huggingface_hub` (1.x, già dipendenza transitiva), PowerShell 5.1, cmd, pytest, ruff.

**Spec:** [docs/superpowers/specs/2026-12-08-installer-windows-design.md](../specs/2026-12-08-installer-windows-design.md)

## Global Constraints

- Windows 10/11 x64, **nessun diritto di amministratore**, niente git né Python preinstallati sul PC di destinazione.
- Tutto sotto `%LOCALAPPDATA%\MarineChat\`: `uv\`, `app\` (codice + `.venv`), `data\`, `installed.json`, `logs\`.
  Anche la cache di uv e il Python gestito stanno lì (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`), così la disinstallazione
  è pulita e non tocca un eventuale uv dell'utente.
- `data\` non viene mai svuotata da installazione o aggiornamento; contiene `model\`, `models\`, `reranker\`,
  `vectorstore_bge-m3_800_100\`, `documents\`, `cache\`, `.env`.
- Ambiente: `uv sync --frozen --no-dev`. Nessuna nuova dipendenza di progetto.
- Asset: repo HF dello sviluppatore `Nicogs43/marinechat-assets`, **revisione = hash del commit HF** (mai un branch).
  Modello consigliato `qwen_0.5b`, profilo `hybrid_m3`. Niente export sul PC di destinazione.
- La chat si avvia con `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `GRADIO_ANALYTICS_ENABLED=False`,
  `GRADIO_SERVER_PORT=7860`.
- Testi rivolti all'utente finale in italiano semplice; codice, commenti e messaggi di commit in inglese come il resto
  della repo.
- Senza `MARINECHAT_DATA` il comportamento da sviluppatore resta identico a oggi (tutti i test esistenti verdi).
- `uv run pytest` resta veloce, senza modelli, rete o indice. Prima di ogni commit:
  `uv run ruff check . --fix && uv run ruff format .`.
- Messaggi di commit con la riga `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Si lavora sul branch `windows-installer`.

## Review Focus

- **Installazione interrotta** (rete caduta durante i download): rilanciare l'installer riprende senza riscaricare quello
  che c'è. → Task 3, `test_fetch_is_idempotent`.
- **Nome utente con spazi o accenti** (`C:\Users\Nicolò Rossi\AppData\Local\MarineChat`): tutti i percorsi quotati.
  → Task 5 `test_gradio_command_keeps_paths_with_spaces_as_one_argument`, Task 6 verifica in Sandbox con un utente così.
- **Porta 7860 occupata da un'altra applicazione**: il launcher non deve aprire la pagina sbagliata credendo sia
  MarineChat. → Task 5, `test_is_running_false_for_another_app`.
- **Manifest senza revisione** (lo sviluppatore non ha ancora pubblicato gli asset): download e build dell'installer
  si rifiutano con un messaggio chiaro. → Task 2 `test_manifest_without_revision_is_not_publishable`, Task 3, Task 6.
- **Aggiornamento senza rete o con GitHub irraggiungibile**: dice "nessun aggiornamento possibile ora" e l'installazione
  esistente resta funzionante. → Task 6, verifica manuale in Sandbox (passo 8 di `installer/README.md`).

---

### Task 1: radice dei dati separata in `config.py`

**Files:**
- Modify: `bin/config.py:1-55` (percorsi), `bin/config.py:126-130` (`model_label`)
- Test: `tests/test_config.py`, `tests/conftest.py` (fixture `installed_config`)

**Interfaces:**
- Produces: `config.DATA_ROOT: Path` (da `MARINECHAT_DATA`, default `ROOT`), `config.INSTALLED: bool`
  (`True` se `MARINECHAT_DATA` è impostata), `config.DOCUMENTS_DIR: Path` (`DATA_ROOT/"documents"` se installato,
  altrimenti `ROOT/"samples"`), `config.CACHE_DIR = DATA_ROOT/"cache"`, `config.ENV_PATH = DATA_ROOT/".env"`.
  `pdf_path`, `embedding_models_dir`, `reranker_path`, `vectorstore_path` dei profili e `model_dict[*]["model_path"]`
  si calcolano da `DATA_ROOT`/`DOCUMENTS_DIR`. `DATA_DIR` e i percorsi dei risultati restano sotto `ROOT`.

- [ ] **Step 1: test che falliscono.** In `tests/conftest.py` una fixture `installed_config(tmp_path, monkeypatch)`
  imposta `MARINECHAT_DATA=tmp_path`, fa `importlib.reload(config)` e alla fine toglie la variabile e ricarica di nuovo.

```python
def test_installed_paths_live_under_the_data_root(installed_config, tmp_path):
    assert installed_config.DATA_ROOT == tmp_path
    assert installed_config.INSTALLED
    assert Path(installed_config.pdf_path) == tmp_path / "documents" / "Ports_chapters_10_to_20.pdf"
    assert Path(installed_config.reranker_path) == tmp_path / "reranker" / "bge-reranker-v2-m3_quantized"
    assert installed_config.embedding_models_dir == tmp_path / "models"
    for profile in installed_config.retrieval_profiles.values():
        assert tmp_path in Path(profile["vectorstore_path"]).parents
    for details in installed_config.model_dict.values():
        assert (tmp_path / "model") in Path(details["model_path"]).parents
    assert installed_config.CACHE_DIR == tmp_path / "cache"
    assert installed_config.ENV_PATH == tmp_path / ".env"
    assert installed_config.DATA_DIR == installed_config.ROOT / "data"   # results stay with the code


def test_without_data_root_everything_stays_in_the_repo():
    assert not config.INSTALLED
    assert config.DATA_ROOT == config.ROOT
    assert Path(config.pdf_path) == config.ROOT / "samples" / "Ports_chapters_10_to_20.pdf"


def test_model_label_works_with_a_data_root(installed_config):
    assert installed_config.model_label("phi_int4") == "Phi-3.5-mini-instruct (int4)"
```

- [ ] **Step 2:** `uv run pytest tests/test_config.py -v` → i tre test nuovi FAIL (`AttributeError: DATA_ROOT`).
- [ ] **Step 3:** implementare in `bin/config.py` (`import os`); `model_label` usa `DATA_ROOT / "model"`.
  Aggiornare il commento in testa: i percorsi del codice da `ROOT`, quelli degli asset da `DATA_ROOT`.
- [ ] **Step 4:** `uv run pytest` → tutto PASS (anche `test_paths_are_absolute_and_inside_the_repo`).
- [ ] **Step 5:** ruff + commit `Resolve asset paths from a separate data root (MARINECHAT_DATA)`.

---

### Task 2: manifest degli asset

**Files:**
- Create: `installer/__init__.py` (vuoto), `installer/manifest.py`, `installer/manifest.json`
- Modify: `pyproject.toml` (`pythonpath = ["bin", "evaluation", "installer"]`, ruff `src` aggiunge `"installer"`)
- Test: `tests/test_installer_manifest.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Asset: path: str` (posix, relativo a `data\`; cartella o file) `; check: str | None`
    (file che deve esistere dentro la cartella dopo il download, `None` per un file).
  - `@dataclass(frozen=True) class Manifest: hf_repo: str; revision: str; model: str; profile: str;
    required_free_gb: int; assets: tuple[Asset, ...]`
  - `MANIFEST_PATH = Path(__file__).with_name("manifest.json")`
  - `load_manifest(path: Path = MANIFEST_PATH) -> Manifest`, `save_manifest(manifest: Manifest, path: Path = MANIFEST_PATH) -> None`
    (JSON indentato di 2, chiavi nell'ordine dei campi, newline finale)
  - `Manifest.is_publishable -> bool` (revisione di 40 caratteri esadecimali)
  - `Manifest.model_asset -> Asset` (l'unico asset il cui `path` inizia con `model/`)

Contenuto di `installer/manifest.json` (revisione vuota finché il Task 7 non pubblica):

```json
{
  "hf_repo": "Nicogs43/marinechat-assets",
  "revision": "",
  "model": "qwen_0.5b",
  "profile": "hybrid_m3",
  "required_free_gb": 6,
  "assets": [
    {"path": "model/Qwen/Qwen2.5-0.5B-Instruct", "check": "openvino_model.xml"},
    {"path": "models/BAAI/bge-m3", "check": "openvino_model.xml"},
    {"path": "reranker/bge-reranker-v2-m3_quantized", "check": "openvino_model.xml"},
    {"path": "vectorstore_bge-m3_800_100", "check": "index.faiss"},
    {"path": "documents/Ports_chapters_10_to_20.pdf", "check": null}
  ]
}
```

- [ ] **Step 1: test che falliscono**

```python
def test_committed_manifest_matches_config(installed_config):
    # every path the chat needs for the manifest's model and profile is an asset (installed layout)
    m = load_manifest()
    root = installed_config.DATA_ROOT
    paths = {a.path for a in m.assets}
    profile = installed_config.retrieval_profiles[m.profile]
    expected = {
        Path(installed_config.model_dict[m.model]["model_path"]),
        Path(profile["vectorstore_path"]),
        installed_config.embedding_models_dir / profile["embedding_model_id"],
        Path(installed_config.reranker_path),
        Path(installed_config.pdf_path),
    }
    assert {p.relative_to(root).as_posix() for p in expected} == paths


def test_manifest_round_trip(tmp_path): ...            # save_manifest then load_manifest gives an equal Manifest
def test_manifest_without_revision_is_not_publishable():  # revision "" or "main" -> False; 40 hex chars -> True
def test_model_asset_is_the_one_under_model():          # == Asset("model/Qwen/Qwen2.5-0.5B-Instruct", "openvino_model.xml")
```

- [ ] **Step 2:** `uv run pytest tests/test_installer_manifest.py -v` → FAIL (`ModuleNotFoundError: manifest`).
- [ ] **Step 3:** implementare `installer/manifest.py` (solo stdlib: `json`, `dataclasses`, `re`, `pathlib`).
- [ ] **Step 4:** `uv run pytest` → PASS.
- [ ] **Step 5:** ruff + commit `Add the installer asset manifest`.

---

### Task 3: scaricare gli asset (`fetch_assets.py`)

**Files:**
- Create: `installer/fetch_assets.py`
- Test: `tests/test_fetch_assets.py`

**Interfaces:**
- Consumes: `load_manifest`, `Manifest`, `Asset` (Task 2).
- Produces:
  - `allow_patterns(manifest: Manifest) -> list[str]` — per una cartella `"<path>/*"`, per un file `"<path>"`.
  - `fetch(manifest: Manifest, data_root: Path, download=snapshot_download) -> None` — rifiuta un manifest non
    pubblicabile (`SystemExit` con messaggio in italiano), poi **una** chiamata
    `download(repo_id=manifest.hf_repo, revision=manifest.revision, local_dir=data_root, allow_patterns=...)`.
    `snapshot_download` con `local_dir` salta da solo i file già presenti e invariati e riprende quelli interrotti.
  - `missing_files(manifest: Manifest, data_root: Path) -> list[str]` — percorsi attesi assenti (`<path>/<check>` o il file).
  - `prune_models(manifest: Manifest, data_root: Path) -> list[Path]` — elimina (shutil.rmtree) le cartelle sotto
    `data_root/"model"` che contengono `openvino_model.xml` o `openvino_language_model.xml` e non sono
    `manifest.model_asset`; restituisce quelle eliminate. Chiamata solo se `missing_files` è vuota.
  - `ensure_layout(data_root: Path) -> None` — crea `documents/`, `cache/` e `.env` vuoto se mancano (mai sovrascritto).
  - CLI: `python installer/fetch_assets.py --data-root PATH [--manifest PATH]`; codice d'uscita 1 e messaggio
    "Download incompleto, rilancia l'installazione" se mancano file.

- [ ] **Step 1: test che falliscono** (un `fake_download` che crea i file di `allow_patterns` sotto `local_dir` e conta le chiamate)

```python
def test_allow_patterns_cover_folders_and_files(): ...   # ["model/Qwen/Qwen2.5-0.5B-Instruct/*", ..., "documents/Ports_chapters_10_to_20.pdf"]
def test_fetch_calls_download_once_with_pinned_revision(tmp_path): ...
def test_fetch_refuses_unpublished_manifest(tmp_path): ...   # revision "" -> SystemExit, download not called
def test_missing_files_lists_what_is_absent(tmp_path): ...
def test_fetch_is_idempotent(tmp_path): ...                  # two fetch calls -> no error, files unchanged, .env content kept
def test_prune_removes_only_models_not_in_manifest(tmp_path): ...  # old model/Qwen/Qwen2.5-1.5B-Instruct removed; manifest model, models/, reranker/ kept
def test_ensure_layout_keeps_an_existing_env(tmp_path): ...  # .env with "KEY=1" unchanged
```

- [ ] **Step 2:** `uv run pytest tests/test_fetch_assets.py -v` → FAIL.
- [ ] **Step 3:** implementare; `download` è iniettabile per i test, default `huggingface_hub.snapshot_download`.
- [ ] **Step 4:** `uv run pytest` → PASS.
- [ ] **Step 5:** ruff + commit `Download the installer assets from HuggingFace`.

---

### Task 4: pubblicare gli asset (`publish_assets.py`, lato sviluppatore)

**Files:**
- Create: `installer/publish_assets.py`
- Test: `tests/test_publish_assets.py`

**Interfaces:**
- Consumes: `load_manifest`, `save_manifest`, `Manifest` (Task 2).
- Produces:
  - `upload_plan(manifest: Manifest, source_root: Path) -> list[tuple[Path, str]]` — (percorso locale, percorso nel repo
    HF). `documents/<nome>` si prende da `source_root/"samples"/<nome>`; tutto il resto dallo stesso percorso relativo.
    `SystemExit` se una sorgente manca.
  - `publish(manifest: Manifest, source_root: Path, api: HfApi) -> str` — `create_repo(exist_ok=True)`, carica il piano
    in **un solo commit** (`api.create_commit` con `CommitOperationAdd` per ogni file, cartelle espanse ricorsivamente,
    esclusi `__pycache__` e `.cache`), restituisce l'hash del commit.
  - CLI: `uv run installer/publish_assets.py [--dry-run]`; senza `--dry-run` scrive l'hash nel manifest con
    `save_manifest(dataclasses.replace(m, revision=sha))`. Usa il token HF già salvato da `hf auth login`.

- [ ] **Step 1: test che falliscono**

```python
def test_upload_plan_takes_the_pdf_from_samples(tmp_path): ...   # (tmp/samples/X.pdf, "documents/X.pdf")
def test_upload_plan_fails_on_missing_source(tmp_path): ...      # SystemExit naming the missing path
def test_publish_makes_one_commit_and_returns_its_sha(tmp_path): ...  # fake api records create_commit operations; skips __pycache__
```

- [ ] **Step 2:** `uv run pytest tests/test_publish_assets.py -v` → FAIL.
- [ ] **Step 3:** implementare.
- [ ] **Step 4:** `uv run pytest` → PASS; `uv run installer/publish_assets.py --dry-run` elenca i 5 asset locali
  senza errori.
- [ ] **Step 5:** ruff + commit `Publish the installer assets to HuggingFace`.

---

### Task 5: avvio della chat (`launch.py` + `marinechat.cmd`)

**Files:**
- Create: `installer/launch.py`, `installer/windows/marinechat.cmd`
- Test: `tests/test_launch.py`

**Interfaces:**
- Consumes: `load_manifest` (Task 2); `config.INSTALLED` (Task 1, solo per il messaggio d'errore).
- Produces:
  - `URL = "http://127.0.0.1:7860/"`
  - `is_running(url: str = URL, timeout: float = 1.0) -> bool` — GET con `urllib.request`; `True` solo se risponde 200
    e il corpo contiene `<title>MarineChat</title>` (titolo di `gr.Blocks` in `bin/main_gradio.py:296`).
  - `chat_env(base: Mapping[str, str], data_root: Path) -> dict[str, str]` — copia di `base` più `MARINECHAT_DATA`,
    `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `GRADIO_ANALYTICS_ENABLED=False`, `GRADIO_SERVER_PORT=7860`.
  - `gradio_command(manifest: Manifest, python: Path, repo_root: Path) -> list[str]` —
    `[str(python), str(repo_root/"bin"/"main_gradio.py"), "--model", manifest.model, "--profile", manifest.profile]`.
  - `main(argv) -> int` — `--data-root PATH`; se `is_running()` apre il browser (`webbrowser.open(URL)`) e esce 0;
    altrimenti `subprocess.run(gradio_command(...), env=chat_env(...))` e ne restituisce il codice; se fallisce
    stampa in italiano "MarineChat non è partito. Se un altro programma usa la porta 7860 chiudilo e riprova." e il
    percorso del log.
- `marinechat.cmd` (nella cartella `app\installer\windows\`): `title MarineChat - chiudi questa finestra per uscire`,
  calcola `MC=%LOCALAPPDATA%\MarineChat`, lancia `"%MC%\app\.venv\Scripts\python.exe" "%MC%\app\installer\launch.py" --data-root "%MC%\data"`,
  con l'output anche in `"%MC%\logs\chat.log"` (PowerShell `Tee-Object` o redirezione; scelta del builder purché la
  finestra mostri l'avanzamento). Il collegamento sul desktop la avvia ridotta a icona.

- [ ] **Step 1: test che falliscono** (un `http.server` locale in un thread per `is_running`)

```python
def test_is_running_true_for_marinechat(): ...        # server returns "<title>MarineChat</title>"
def test_is_running_false_for_another_app(): ...      # 200 with another title -> False
def test_is_running_false_when_nothing_listens(): ... # free port -> False within timeout
def test_chat_env_is_offline_and_keeps_base(): ...    # PATH kept; HF_HUB_OFFLINE == "1"; MARINECHAT_DATA == str(data_root)
def test_gradio_command_keeps_paths_with_spaces_as_one_argument(tmp_path): ...  # repo_root "C:/Users/Nicolò Rossi/app" -> one element
```

- [ ] **Step 2:** `uv run pytest tests/test_launch.py -v` → FAIL.
- [ ] **Step 3:** implementare `launch.py` e `marinechat.cmd`.
- [ ] **Step 4:** `uv run pytest` → PASS. Prova reale da sviluppatore (modello e indice locali):
  `$env:MARINECHAT_DATA="$PWD"; .venv\Scripts\python.exe installer\launch.py --data-root .` → si apre la chat con
  qwen 0.5B e risponde; rilanciato con la chat aperta, apre solo il browser.
- [ ] **Step 5:** ruff + commit `Launch the chat offline from the installed layout`.

---

### Task 6: installer, aggiornamento, disinstallazione e build dello zip

**Files:**
- Create: `installer/windows/install.ps1`, `installer/windows/Installa MarineChat.cmd`, `installer/windows/update.ps1`,
  `installer/windows/uninstall.ps1`, `installer/build_installer.py`
- Test: `tests/test_build_installer.py`, `tests/test_windows_scripts.py`

**Interfaces:**
- Consumes: `load_manifest`, `Manifest.is_publishable`, `required_free_gb` (Task 2); `fetch_assets.py` CLI (Task 3);
  `marinechat.cmd` (Task 5).
- Produces:
  - `install.ps1` con i segnaposto `__MARINECHAT_TAG__`, `__UV_VERSION__`, `__REQUIRED_FREE_GB__`. Parametro
    `-Quiet` (usato da update: niente messaggio finale con pausa). Passi, ciascuno idempotente, con una riga in italiano
    nella finestra e tutto in `logs\install.log` (`Start-Transcript`):
    1. controlli: x64, spazio libero ≥ `__REQUIRED_FREE_GB__` GB sull'unità di `%LOCALAPPDATA%`, RAM < 8 GB → avviso,
       `Invoke-WebRequest -Method Head` a github.com e huggingface.co;
    2. `uv-x86_64-pc-windows-msvc.zip` della versione `__UV_VERSION__` da GitHub releases di astral-sh/uv in `uv\`
       (salta se `uv\uv.exe --version` dà già quella versione);
    3. zip del codice `https://github.com/Nicogs43/ChatBot-RAG-CPU/archive/refs/tags/__MARINECHAT_TAG__.zip` estratto in
       `app.new\`;
    4. in `app.new\`: `uv sync --frozen --no-dev` con `UV_CACHE_DIR=$MC\uv\cache`, `UV_PYTHON_INSTALL_DIR=$MC\uv\python`,
       `UV_PYTHON_PREFERENCE=only-managed`;
    5. solo se 3-4 riusciti: `app\` → `app.old\`, `app.new\` → `app\`, rimuove `app.old\` (se lo scambio fallisce,
       ripristina `app.old\`);
    6. `app\.venv\Scripts\python.exe app\installer\fetch_assets.py --data-root data` (fa anche `ensure_layout` e
       `prune_models`);
    7. copia `update.ps1` e `uninstall.ps1` da `app\installer\windows\` in `$MC\`; scrive
       `installed.json` = `{"tag": "...", "installed_at": "<ISO 8601>"}`;
    8. collegamenti (`WScript.Shell`): desktop e menu Start **MarineChat** → `app\installer\windows\marinechat.cmd`
       (finestra ridotta a icona, icona di sistema scelta dal builder); **Aggiorna MarineChat** → `powershell
       -ExecutionPolicy Bypass -File "$MC\update.ps1"`; solo menu Start **Disinstalla MarineChat** → `uninstall.ps1`;
    9. "Installazione completata. Apri MarineChat dal desktop." e pausa.
    In caso di errore: "Qualcosa è andato storto: <passo>. Il dettaglio è in <log>. Puoi rilanciare l'installazione:
    riprende da dove si era fermata." e pausa.
  - `Installa MarineChat.cmd`: `powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"`.
  - `update.ps1`: GET `https://api.github.com/repos/Nicogs43/ChatBot-RAG-CPU/releases/latest`; se fallisce →
    "Nessuna connessione a internet: MarineChat resta com'è." e pausa; se `tag_name` == `installed.json.tag` →
    "MarineChat è già aggiornato."; altrimenti scarica l'asset `MarineChat-Installer.zip` di quella release in una
    cartella temporanea e lancia il suo `install.ps1 -Quiet`, poi "Aggiornato a <tag>." (L'aggiornamento riusa
    l'installer della nuova release: una sola logica d'installazione.)
  - `uninstall.ps1`: chiede conferma; chiede "Vuoi tenere i modelli e i documenti scaricati? (S/N)"; ferma un
    MarineChat in esecuzione (processo python sotto `$MC\app\.venv`); rimuove i collegamenti e `$MC` (o tutto tranne `data\`).
  - `installer/build_installer.py`: `UV_VERSION = "<ultima stabile al momento, es. 0.x.y>"`;
    `render_install_script(template: str, tag: str, uv_version: str, required_free_gb: int) -> str` (rifiuta se resta un
    segnaposto `__...__`); `build(tag: str, out_dir: Path = ROOT/"dist") -> Path` crea `dist/MarineChat-Installer.zip`
    con `install.ps1` (renderizzato, UTF-8 **con BOM**, perché PowerShell 5.1 legge senza BOM come ANSI e rovina gli
    accenti) e `Installa MarineChat.cmd`; `SystemExit` se il manifest non è pubblicabile o se il tag non ha la forma
    `vX.Y.Z`. CLI: `uv run installer/build_installer.py vX.Y.Z`.
  - Tutti i `.ps1` salvati in UTF-8 con BOM, i `.cmd` in ASCII (niente accenti nei `.cmd`, i messaggi stanno nei `.ps1`).

- [ ] **Step 1: test che falliscono**

```python
def test_render_fills_every_placeholder(): ...            # tag, uv version, free GB appear; no "__" placeholder left
def test_render_refuses_unknown_placeholder(): ...        # template with __OTHER__ -> ValueError
def test_build_refuses_unpublished_manifest(tmp_path, monkeypatch): ...  # SystemExit
def test_build_refuses_bad_tag(tmp_path): ...             # "1.0" -> SystemExit
def test_build_zip_contents(tmp_path, monkeypatch): ...   # names == {"install.ps1", "Installa MarineChat.cmd"}; install.ps1 starts with BOM

# tests/test_windows_scripts.py: skipped when powershell.exe is not on PATH
@pytest.mark.parametrize("script", ["install.ps1", "update.ps1", "uninstall.ps1"])
def test_powershell_script_parses(script): ...  # [System.Management.Automation.Language.Parser]::ParseFile -> 0 errors
def test_scripts_are_utf8_with_bom(): ...       # every installer/windows/*.ps1 starts with b"\xef\xbb\xbf"
```

- [ ] **Step 2:** `uv run pytest tests/test_build_installer.py tests/test_windows_scripts.py -v` → FAIL.
- [ ] **Step 3:** scrivere gli script e `build_installer.py`.
- [ ] **Step 4:** `uv run pytest` → PASS.
- [ ] **Step 5:** ruff + commit `Add the Windows installer, updater and uninstaller`.

---

### Task 7: documentazione

**Files:**
- Create: `installer/README.md`
- Modify: `README.md` (nuova sezione dopo "Getting Started"), `CLAUDE.md` (Commands e Architecture)

- [ ] **Step 1:** `README.md`, sezione **"Install on another Windows PC"** per l'utente finale: scaricare
  `MarineChat-Installer.zip` dall'ultima release, estrarlo, doppio clic su `Installa MarineChat.cmd`, superare
  SmartScreen ("Ulteriori informazioni" → "Esegui comunque"), ~3 GB di download e 6 GB liberi, poi le tre icone.
  Una riga che rimanda a `installer/README.md` per chi pubblica.
- [ ] **Step 2:** `installer/README.md` (in italiano, come gli altri README di dati): struttura di
  `%LOCALAPPDATA%\MarineChat\`, il manifest, **come pubblicare una release** (`hf auth login` una volta;
  `uv run installer/publish_assets.py` se gli asset sono cambiati → commit del manifest; tag `vX.Y.Z` e push;
  `uv run installer/build_installer.py vX.Y.Z`; `gh release create vX.Y.Z dist/MarineChat-Installer.zip`), come cambiare
  modello consigliato, e la **verifica in Windows Sandbox**: (1) abilitare Windows Sandbox; (2) creare nella sandbox un
  utente o una cartella con spazi e accenti se possibile; (3) installare dallo zip; (4) staccare la rete
  (`<Networking>Disable</Networking>` in un file `.wsb`, oppure disattivare l'adattatore) e fare una domanda; (5) riaprire
  l'icona con la chat già aperta → solo browser; (6) interrompere un'installazione a metà download e rilanciarla;
  (7) aggiornare a una release successiva → `data\` intatta; (8) "Aggiorna" senza rete → messaggio e chat funzionante;
  (9) disinstallare tenendo i dati, poi senza.
- [ ] **Step 3:** `CLAUDE.md`: in Commands i comandi `publish_assets.py` / `build_installer.py`; in Architecture una
  voce su `installer/` e su `DATA_ROOT`/`MARINECHAT_DATA`; in Tests i nuovi file.
- [ ] **Step 4:** commit `Document the Windows installer and the release process`.

---

### Task 8: prima release e verifica (manuale, con lo sviluppatore)

Richiede il token HuggingFace e i permessi GitHub dello sviluppatore: si fa insieme, non da un agente da solo.

- [ ] **Step 1:** `hf auth login`; `uv run installer/publish_assets.py` → il manifest riceve l'hash; commit
  `Pin the published installer assets`.
- [ ] **Step 2:** merge del branch, tag `v1.0.0`, push del tag; `uv run installer/build_installer.py v1.0.0`;
  `gh release create v1.0.0 dist/MarineChat-Installer.zip`.
- [ ] **Step 3:** eseguire la verifica in Windows Sandbox di `installer/README.md` (passi 1-6 e 9 subito; 7-8 alla
  prima release successiva, anche una `v1.0.1` di prova). Annotare nel README eventuali sorprese (font del tema offline,
  SmartScreen, tempi di download).
