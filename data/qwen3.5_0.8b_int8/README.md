# Qwen3.5-0.8B int8 vs fp16

Model: `OpenVINO/Qwen3.5-0.8B-int8-ov` (multimodal export, text only, thinking off), key `qwen3.5_0.8b_int8`,
downloaded into `model/Qwen/Qwen3.5-0.8B/int8`. Same stack and RAG settings as `../qwen3.5_0.8b/`.
`fp16_same_session/` holds the fp16 timings measured right after int8, on the same machine state, for a fair comparison.
The machine had only ~1 GB of free RAM during these runs, so absolute times are inflated: compare within this folder.

| | Qwen3.5-0.8B int8 | Qwen3.5-0.8B fp16 (same session) | Qwen2.5-0.5B (`../qwen3.5_0.8b/baseline_qwen_0.5b`) |
|---|---|---|---|
| Model load (s) | 7.0 | 3.6 | 1.6 |
| 25 questions: mean / median (s) | 9.6 / 9.5 | 11.2 / 10.7 | 10.2 / 8.7 |
| Peak process RSS, question 1 (MB) | 4251 | 5661 | 4206 |
| Peak process RSS, 25 questions (MB) | 4722 | 5882 | 4481 |

RAGAS, judge DeepSeek-V4.1-Flash, mean of 3 runs (`metrics/deepseek-v4.1-flash/`):

| | int8 | fp16 | Qwen2.5-0.5B |
|---|---|---|---|
| Context precision | 0.48 | 0.38 | 0.36 |
| Context recall | 0.25 | 0.24 | 0.25 |
| Factual correctness | 0.09 | 0.10 | 0.10 |
| Faithfulness | 0.33 | 0.28 | 0.32 |
| Answer relevancy | 0.87 | 0.76 | 0.85 |
| Semantic similarity | 0.75 | 0.74 | 0.72 |

int8 keeps the quality of fp16 with ~1.4 GB less RAM and ~14% faster answers, but loads slower.
Each model generated its 25 answers once with sampling (temperature 0.7), so the small quality gains over fp16
are not attributable to quantization. Like fp16, int8 still makes up answers when no passage is retrieved.
Comparison plots: `plots/`.
