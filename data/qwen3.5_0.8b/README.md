# Qwen3.5-0.8B (fp16) vs Qwen2.5-0.5B

Model: `OpenVINO/Qwen3.5-0.8B-fp16-ov` (multimodal export, text only, thinking off), key `qwen3.5_0.8b`.
Stack: OpenVINO 2026.4.1, optimum-intel 2.3.0, transformers 5.15.1. Same RAG settings as the thesis
(bge-small, reranker, top_k=5, rerank_top_n=2, threshold=0.6, same system prompt and generation_kwargs).
`baseline_qwen_0.5b/` holds Qwen2.5-0.5B re-run on the same machine and stack, right after, for a fair comparison.

| | Qwen2.5-0.5B | Qwen3.5-0.8B fp16 |
|---|---|---|
| Model load (s) | 1.6 | 3.3 |
| Cold question 1 (s) | 11.9 | 9.3 |
| 25 questions: mean / median (s) | 10.2 / 8.7 | 10.9 / 10.5 |
| 25 questions: min / max (s) | 3.6 / 24.7 | 6.6 / 19.8 |
| Peak process RSS, question 1 (MB) | 4206 | 5670 |
| Peak process RSS, 25 questions (MB) | 4481 | 6153 |
| Mean answer length (words) | 77 | 52 |

RSS includes the embedder, reranker and FAISS index (~1.3 GB before the model is loaded).
RAGAS metrics: not computed yet (no judge API key); run
`uv run evaluation/ragas_metrics.py data/qwen3.5_0.8b/qwen3.5_0.8b_data_with_answer.csv`
and the same on `baseline_qwen_0.5b/qwen_0.5b_data_with_answer.csv` with `OPENAI_API_KEY` set.
