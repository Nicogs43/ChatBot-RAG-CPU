# hybrid_m3 contro baseline, end to end

Qwen2.5-0.5B (`qwen_0.5b`) risponde alle 25 domande di valutazione con i due profili di retrieval, in inglese e in italiano. In tutti i run è attivo `--match-language`. Le risposte sono valutate con RAGAS: giudice `deepseek-ai/DeepSeek-V4.1-Flash` su Together, 3 run, media sui 75 punteggi.

```
{en,it}/{baseline,hybrid_m3}/qwen_0.5b_data_with_answer.csv
{en,it}/{baseline,hybrid_m3}/metrics/deepseek-v4.1-flash/      # metriche per run e medie
inference_time/{baseline,hybrid_m3}/                           # tempo e RAM della prima domanda
```

Profili (vedi `bin/config.py` e `../retrieval_eval/README.md`):

- **baseline**: bge-small-en, indice 400/50, soglia 0.6 sulla similarità vettoriale, reranker top 2.
- **hybrid_m3**: bge-m3, indice 800/100 con intestazioni di sezione, BM25 + vettori (RRF), 20 candidati, reranker top 2 con soglia 0.1.

## Metriche medie

| Lingua | Profilo | context recall | context precision | faithfulness | factual correctness | answer relevancy | semantic similarity |
|---|---|---|---|---|---|---|---|
| EN | baseline | 0.250 | 0.433 | 0.347 | 0.113 | 0.933 | 0.732 |
| EN | hybrid_m3 | **0.753** | **0.493** | **0.406** | **0.146** | 0.896 | 0.759 |
| IT | baseline | 0.160 | 0.160 | 0.109 | 0.019 | 0.768 | 0.676 |
| IT | hybrid_m3 | **0.673** | **0.533** | **0.236** | **0.114** | 0.707 | 0.636 |

Context precision è `llm_context_precision_without_reference`.

## Cosa dicono i numeri

- **Il retrieval migliora molto.** La context recall (il giudice trova nei passaggi quello che serve per la risposta di riferimento) triplica in inglese e quadruplica in italiano. Lo stesso risultato viene dal banco di sola ricerca: pagina giusta tra i passaggi finali da 0.46 a 1.00 (EN) e da 0.21 a 0.96 (IT).
- **Le risposte migliorano meno.** Faithfulness e factual correctness salgono, ma restano basse. Qwen 0.5B spesso sbaglia un numero o ne inventa uno anche quando il passaggio giusto ce l'ha davanti: il limite ora è il modello, non il retrieval.
- **Con hybrid_m3 il modello risponde più spesso in inglese a domande italiane.** Su 25 domande italiane le risposte in italiano sono 20 con baseline e 11 con hybrid_m3 (conteggio con un'euristica sulle parole più frequenti). I passaggi di hybrid_m3 sono più lunghi (800 caratteri) e sono in inglese, e un modello da 0.5B segue la lingua del contesto più dell'istruzione di sistema. Answer relevancy e semantic similarity in italiano scendono anche per questo.
- **Answer relevancy e semantic similarity valgono poco in italiano.** Usano un embedder inglese locale (`BAAI/bge-base-en-v1.5`). In inglese answer relevancy scende un po' (0.93 → 0.90): con la baseline il modello senza contesto risponde comunque "a tono", anche se inventando.

## Tempo e RAM

Una chiamata a freddo sulla prima domanda (`time_inference.py --mode first`), stessa macchina, un profilo dopo l'altro:

| Profilo | tempo di risposta (s) | RSS di picco durante l'inferenza (MB) | caricamento modello (s) |
|---|---|---|---|
| baseline | 6.7 | 4207 | 2.1 |
| hybrid_m3 | 26.0 | 5521 | 2.1 |

Il tempo comprende retrieval e generazione. hybrid_m3 occupa circa 1.3 GB in più: bge-m3 int8 pesa circa 570 MB su disco contro i circa 130 MB di bge-small, a cui si aggiungono BM25 in memoria e le attivazioni del reranker su chunk più lunghi. È anche più lento: il reranker rilegge 20 candidati da 800 caratteri, e probabilmente la prima chiamata paga anche la compilazione dei modelli OpenVINO. Sui run completi, le 25 domande hanno richiesto 838 s con baseline e 1304 s con hybrid_m3 in inglese, 683 s e 852 s in italiano (generazione compresa). Durante la misura la RAM di sistema era quasi piena (97%), quindi i tempi assoluti sono rumorosi.

## Conclusioni e decisioni aperte

hybrid_m3 risolve il problema per cui è nato: il retrieval non torna più vuoto (0 domande senza contesto, contro 5 in inglese e 19 in italiano) e porta quasi sempre il passaggio giusto, anche per domande in italiano su un PDF inglese. Il costo è di circa 1.3 GB di RAM e di qualche secondo in più a domanda.

Restano da decidere:

1. **Cambiare il default** (`default_retrieval_profile` in `bin/config.py`) da `baseline` a `hybrid_m3`. Se la latenza pesa, `candidates=10` dimezza il tempo del reranker e perde una sola risposta italiana nel banco.
2. **Lingua della risposta.** Con un modello da 0.5B l'istruzione di sistema non basta. Prima di cambiare il default conviene provare a ripetere l'istruzione nel turno utente o a usare un modello più grande (qwen_1.5b, qwen_3b).
3. **Approccio C (filtro per porto)**: rimandato. L'unico errore di porto sbagliato rimasto nel banco ("Sanremo" contro "San Remo" nel PDF) lo risolverebbe un dizionario di varianti dei nomi più che un filtro.

Le etichette di valutazione (`../retrieval_eval/gold_pages.csv`) e la traduzione italiana delle domande sono bozze da rivedere.
