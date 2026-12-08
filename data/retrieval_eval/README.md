# Banco di retrieval

Misura solo il retrieval, senza modello di linguaggio: per ognuna delle 24 domande di valutazione (la 19 è esclusa, vedi sotto) controlla se tra i passaggi restituiti c'è una pagina del PDF che contiene la risposta. Si lancia da `bin/`:

```bash
uv run python retrieval_bench.py --profiles baseline hybrid_m3 --langs en it [--set chiave=valore ...] [--tag nome]
```

Ogni run scrive `<tag>_<lingua>_per_question.csv` (pagine, luoghi e punteggi del reranker per domanda) e aggiunge una riga a `summary.csv`.

**Le etichette in `gold_pages.csv` sono una bozza** scritta da Claude leggendo il PDF. Anche le domande italiane in `../questions_ground_truths_25_it.csv` sono una sua traduzione. Entrambe vanno riviste. La domanda 19 (Trieste) è esclusa: la sua ground truth descrive in realtà Taranto (par. 16.21, pagina 200).

## Metriche

| Colonna | Significato |
|---|---|
| `hit_at_final` | quota di domande con almeno una pagina giusta tra i passaggi finali dati al modello |
| `recall_at_candidates` | quota con una pagina giusta tra i candidati prima del reranker |
| `mrr` | reciproco della posizione della prima pagina giusta, in media |
| `n_empty` | domande per cui il modello non riceve nessun passaggio |
| `mean_seconds` | tempo medio di retrieval per domanda (embedding, BM25, reranker), senza generazione |

Le pagine sono indici del PDF a partire da 0 (pagina stampata = indice + 1).

## Risultati

Baseline = profilo storico (bge-small-en, indice 400/50, soglia 0.6 sulla similarità vettoriale, 5 candidati, top 2 dopo il reranker).

| Configurazione | hit EN | hit IT | vuote EN | vuote IT |
|---|---|---|---|---|
| baseline | 0.458 | 0.208 | 5 | 19 |
| hybrid_m3, indice 400/50, 20 candidati, top 2, soglia 0 | 0.917 | 0.875 | 0 | 0 |
| **hybrid_m3 scelto: indice 800/100, 20 candidati, top 2, soglia 0.1** | **1.000** | **0.958** | **0** | **0** |

### Griglia

Tutte le configurazioni usano bge-m3, BM25 + vettori fusi con RRF (k=60) e il reranker bge-reranker-v2-m3. I run sono stati fatti con top_n=3 e soglia 0. Le altre combinazioni di top_n e soglia sono state calcolate dai punteggi del reranker salvati per domanda, perché la soglia filtra soltanto la lista già ordinata. Il punto scelto è stato poi rifatto con un run vero e i numeri coincidono.

hit (EN / IT) con top 2:

| Indice | Candidati | soglia 0 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| 400/50 | 10 | 0.917 / 0.875 | 0.917 / 0.792 | 0.875 / 0.792 | 0.875 / 0.708 |
| 400/50 | 20 | 0.917 / 0.875 | 0.917 / 0.833 | 0.875 / 0.792 | 0.875 / 0.708 |
| 400/50 | 30 | 0.917 / 0.917 | 0.917 / 0.875 | 0.875 / 0.833 | 0.875 / 0.750 |
| 800/100 | 10 | 1.000 / 0.875 | 1.000 / 0.875 | 1.000 / 0.875 | 1.000 / 0.750 |
| 800/100 | 20 | 1.000 / 0.958 | 1.000 / 0.958 | 1.000 / 0.958 | 1.000 / 0.833 |
| 800/100 | 30 | 1.000 / 0.958 | 1.000 / 0.958 | 1.000 / 0.958 | 1.000 / 0.833 |

Con top 3 i numeri salgono di 0–0.04 (con 400/50 fino a 0.958 in una delle due lingue). Il prezzo è un passaggio in più nel prompt.

Ablazioni (indice 400/50, 20 candidati, top 2, soglia 0):

| Variante | hit EN | hit IT |
|---|---|---|
| completo | 0.917 | 0.875 |
| senza BM25 (solo vettori + reranker) | 0.917 | 0.875 |
| senza intestazioni di sezione nei chunk | 0.667 | 0.792 |

Le intestazioni `[luogo — sezione — settore]` sono il contributo singolo più grande, perché dicono al reranker di quale porto parla un chunk. Nella griglia BM25 sembrava ininfluente, ma era falsato da un difetto poi corretto. `BM25Retriever` restituiva sempre 20 chunk: quando i termini della domanda trovavano pochi chunk, completava la lista con chunk a punteggio zero presi dalla fine del PDF, e la fusione RRF li trattava come risultati veri. Ora BM25 restituisce solo i chunk che hanno almeno un termine in comune con la domanda (`bm25_search`). Rifatto dopo la correzione, il profilo scelto (800/100, 20 candidati, top 2, soglia 0.1) dà gli stessi numeri di prima, e BM25 ora serve:

| Variante (profilo scelto, dopo la correzione) | hit EN | hit IT | recall candidati IT |
|---|---|---|---|
| con BM25 (`fixed_hybrid_m3`) | 1.000 | 0.958 | 1.000 |
| senza BM25 (`fixed_hybrid_m3_nobm25`) | 1.000 | 0.917 | 0.958 |

I run della griglia sono precedenti alla correzione.

### Perché 800/100, 20 candidati, top 2, soglia 0.1

- È il punto più stabile: il risultato non cambia con soglia da 0 a 0.1 né passando da 20 a 30 candidati.
- La soglia 0.1 non perde nessuna risposta giusta e toglie passaggi fuori tema. In italiano i passaggi finali sono 41 invece di 48, quelli senza pagina giusta 8 invece di 13. In inglese nessun passaggio scende sotto 0.1.
- Con soglia 0.2 l'italiano perde 3 risposte giuste.

## Tempi di retrieval

Secondi per domanda, senza generazione. Sono misurati su CPU con il reranker int8 e sono molto rumorosi: la stessa baseline ha dato 0.33 s in un run e 0.97 s in un altro.

| Configurazione | s/domanda |
|---|---|
| baseline | 0.3–1.0 |
| hybrid_m3, 800/100, 10 candidati | ~7 |
| hybrid_m3, 800/100, 20 candidati (scelto) | ~7–14 |
| hybrid_m3, 400/50, 20 candidati | ~4 |

Quasi tutto il tempo è il reranker, che rilegge ogni candidato insieme alla domanda: cresce con il numero di candidati e con la lunghezza dei chunk. Se il tempo pesa, 800/100 con 10 candidati costa la metà, perde una risposta italiana con top 2 (0.875) e nessuna con top 3 (0.958).

Costruzione degli indici bge-m3 (3184 chunk per 400/50): circa 10 minuti ciascuno.

## Errori rimasti

Configurazione scelta:

- **IT 16**: "dimensione massima delle imbarcazioni nel porto di **Sanremo**". Il PDF scrive "San Remo" (pagina 1), quindi BM25 non trova la parola e il reranker preferisce un passaggio su Palermo (punteggio 0.109, appena sopra la soglia). È l'unico errore di porto sbagliato rimasto. In inglese ("San Remo") la stessa domanda va a segno.
- I secondi passaggi fuori tema rimasti hanno di solito un punteggio basso (0.1–0.3) e riguardano un porto vicino o la stessa sezione generale. Il primo passaggio è quasi sempre quello giusto: MRR 0.958 (EN) e 0.917 (IT).
