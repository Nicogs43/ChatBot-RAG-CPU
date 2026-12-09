# Installer Windows di MarineChat

Questa cartella contiene quello che serve per installare MarineChat su un PC Windows di una persona non tecnica, senza
git né Python: l'utente scarica `MarineChat-Installer.zip` dall'ultima release GitHub, lo estrae e fa doppio clic su
`Installa MarineChat.cmd`. Il design è in
[docs/superpowers/specs/2026-12-08-installer-windows-design.md](../docs/superpowers/specs/2026-12-08-installer-windows-design.md).

## Cosa c'è sul PC installato

```text
%LOCALAPPDATA%\MarineChat\
  uv\                 uv (versione fissata in build_installer.py), la sua cache e il Python che scarica
  hf\                 HF_HOME di installer e chat (cache di huggingface_hub e hf_xet), al posto di ~\.cache\huggingface
  app\                codice della release + .venv (uv sync --frozen --no-dev); sostituito a ogni aggiornamento
  data\               mai svuotata da installazione o aggiornamento
    model\  models\  reranker\  vectorstore_bge-m3_800_100\  documents\  cache\  .env
  installed.json      tag installato e data
  logs\               install.log, chat.log
  update.ps1  uninstall.ps1
```

La chat gira con `MARINECHAT_DATA=<...>\data`: `bin/config.py` prende da lì modelli, indice e documenti
(`DATA_ROOT`), mentre il codice e i risultati restano sotto la radice della repo. Senza la variabile tutto funziona come
in sviluppo. Il launcher imposta anche `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` e `GRADIO_ANALYTICS_ENABLED=False`: dopo
l'installazione non serve internet.

## I file

| File | A cosa serve |
| --- | --- |
| `manifest.json` | repo HuggingFace degli asset, **revisione fissata** (hash del commit HF), modello consigliato, profilo, spazio richiesto, elenco degli asset |
| `manifest.py` | lettura/scrittura del manifest |
| `fetch_assets.py` | sul PC installato: scarica gli asset in `data\` (riprende i download interrotti), crea `documents\`, `cache\`, `.env`, rimuove modelli (SLM, embedder, reranker) e indici non più nel manifest (mai `documents\`, `cache\`, `.env`). L'installer lo esegue due volte: con `--no-prune` dalla nuova copia prima di sostituire `app\` (se il download fallisce la versione installata resta intera), poi con `--skip-download` per la pulizia |
| `publish_assets.py` | per lo sviluppatore: carica gli asset su HF in un solo commit (cancellando i file che un asset riesportato non ha più) e scrive l'hash nel manifest |
| `launch.py` | avvia la chat offline sulla porta fissa 7860 (`main_gradio.py --port`); un lock in `logs\chat.lock` impedisce una seconda copia, anche mentre il modello carica: il secondo doppio clic aspetta e apre solo il browser |
| `build_installer.py` | crea `dist/MarineChat-Installer.zip` per una release |
| `windows/install.ps1` | l'installer (i segnaposto `__...__` li riempie `build_installer.py`); rilanciato riprende da dove si era fermato |
| `windows/update.ps1` | icona "Aggiorna MarineChat": se c'è una release più recente ne scarica l'installer e lo esegue con `-Quiet` |
| `windows/uninstall.ps1` | "Disinstalla MarineChat", con la scelta di tenere `data\` |
| `windows/marinechat.cmd` | destinazione dell'icona "MarineChat" |

I `.ps1` sono UTF-8 **con BOM** (PowerShell 5.1 legge un file senza BOM come ANSI e rovina gli accenti); `.ps1` e
`.cmd` hanno fine riga CRLF (`.gitattributes`). I test lo controllano.

## Pubblicare una release

1. Solo la prima volta: `uv run hf auth login` con un token HuggingFace con permesso di scrittura.
2. Se gli asset sono cambiati (nuovo modello consigliato, nuovo indice, nuovi documenti):
   `uv run installer/publish_assets.py --dry-run` per controllare, poi `uv run installer/publish_assets.py`. Lo script
   carica tutto in un commit sul repo HF del manifest e scrive il nuovo hash in `manifest.json`: committalo.
3. Tag e push: `git tag vX.Y.Z && git push origin vX.Y.Z` (lo zip del codice che l'installer scarica è quello del tag).
4. `uv run installer/build_installer.py vX.Y.Z` → `dist/MarineChat-Installer.zip`.
5. `gh release create vX.Y.Z dist/MarineChat-Installer.zip --title vX.Y.Z --notes "..."`.

Gli utenti già installati ricevono la release con l'icona "Aggiorna MarineChat".

### Cambiare modello consigliato

Esporta il modello in `model/` come oggi (`download_model.py`), aggiungilo a `model_dict` se serve, cambia `model` e
l'asset `model/...` in `manifest.json` (il test `test_committed_manifest_matches_config` controlla che corrispondano a
`config.py`), poi pubblica come sopra. Al primo aggiornamento il nuovo modello viene scaricato e il vecchio rimosso.

## Verifica in Windows Sandbox (prima di ogni release importante)

Windows Sandbox è una macchina pulita, senza Python né git, che si azzera alla chiusura.

1. Abilita "Windows Sandbox" in "Attiva o disattiva funzionalità di Windows" (richiede Windows Pro) e riavvia.
2. Se possibile prova con un percorso utente con spazi o accenti (nella Sandbox l'utente è `WDAGUtilityAccount`: per
   questo caso serve una VM o un PC con un utente così).
3. Copia nella Sandbox `MarineChat-Installer.zip` della release, estrailo, doppio clic su `Installa MarineChat.cmd`.
   Annota SmartScreen, tempi e messaggi.
4. Togli la rete (file `.wsb` con `<Networking>Disable</Networking>`, oppure disattiva l'adattatore nella Sandbox) e fai
   una domanda dall'icona MarineChat: deve rispondere. Controlla che la pagina si veda bene anche senza font scaricati.
5. Con la chat aperta, riapri l'icona MarineChat: deve aprire solo il browser.
6. Interrompi un'installazione a metà download (stacca la rete) e rilanciala: deve riprendere.
7. Con una release successiva (anche una `v…` di prova): "Aggiorna MarineChat" → `data\` intatta, nuova versione in
   `installed.json`.
8. "Aggiorna MarineChat" senza rete → messaggio "Nessuna connessione a internet" e la chat funziona ancora.
9. "Disinstalla MarineChat" tenendo i dati (resta solo `data\`), poi senza (non resta nulla).
