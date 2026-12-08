# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "ragas==0.2.15",
#     "langchain<0.4",
#     "langchain-core<0.4",
#     "langchain-community<0.4",
#     "langchain-openai<0.4",
#     "langchain-huggingface<0.4",
#     "sentence-transformers",
#     "datasets",
#     "pandas",
#     "python-dotenv",
# ]
# ///
"""RAGAS metrics of the RAG answers (replaces the RAGAS part of Results_analysis.ipynb).

Same six metrics as the thesis: context precision (without reference), context recall,
factual correctness, faithfulness, answer relevancy and semantic similarity.
The four LLM metrics use a judge model; answer relevancy and semantic similarity use embeddings.

    uv run evaluation/ragas_metrics.py data/qwen_3b_data_with_answer.csv [more CSVs] [--runs 3]

Input: <model>_data_with_answer.csv files from bin/test_SLMs.py, thesis-era ones included (their answers
are cleaned with bin/proc_data.py). Rows with an empty answer are left out, as in the thesis.
Output, in <csv folder>/metrics/<judge>/ unless --output-dir is given (--limit runs: its trial/ subfolder):
    <model>_metrics_<run>.csv   one row per question (question_index is its row in the 25-question file)
    <model>_mean_metrics.csv    mean of every metric over all runs
    run_info.json               judge, embeddings, runs, tokens and estimated cost

Judge (default): deepseek-ai/DeepSeek-V4.1-Flash on Together AI, reasoning off, key TOGETHER_API_KEY.
--provider openai uses gpt-4o and OPENAI_API_KEY, as in the thesis OpenAI runs.
Embeddings (default): BAAI/bge-base-en-v1.5, local on CPU (Together no longer serves embedding models).
Keys are read from the environment or from .env in the repository root.
"""

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

from eval_common import METRICS, ROOT, model_key, normalize_metric_columns

SUFFIX = "_data_with_answer.csv"
PROVIDERS = {
    # name: (base_url, key variable, default model, USD per 1M input tokens, USD per 1M output tokens)
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", "deepseek-ai/DeepSeek-V4.1-Flash", 0.30, 1.20),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o", 2.50, 10.00),
}


def build_samples(csv_path: Path) -> list[dict]:
    """RAGAS samples from an answers CSV; question_index keeps the 1-based question number."""
    from proc_data import load_answers  # bin/ is on the path through eval_common

    df = load_answers(csv_path)
    samples = []
    for index, row in enumerate(df.itertuples(), start=1):
        if not row.answer:
            print(f"  question {index} has no answer: left out")
            continue
        samples.append(
            {
                "question_index": index,
                "user_input": row.question,
                "response": row.answer,
                "reference": row.ground_truth,
                "retrieved_contexts": list(row.contexts) or [""],  # RAGAS needs at least one context
            }
        )
    return samples


def mean_metrics(runs: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean of every metric over all rows of all runs (one row), plus how many runs and rows went in
    and missing_scores: the scores the judge failed to give (NaN), which the means leave out."""
    rows = pd.concat(runs, ignore_index=True)
    metrics = [m for m in METRICS if m in rows.columns]
    means = rows[metrics].mean().to_frame().T
    means.insert(0, "runs", len(runs))
    means.insert(1, "rows", len(rows))
    means.insert(2, "missing_scores", int(rows[metrics].isna().sum().sum()))
    return means


def output_dirs(csv_paths: list[Path], output_dir: Path | None, judge_slug: str, trial: bool) -> dict[Path, Path]:
    """Where each input's metrics go: <csv folder>/metrics/<judge>/ (trial runs in its trial/ subfolder).
    Two inputs that would write the same files are refused."""
    dirs = {}
    for csv_path in csv_paths:
        out_dir = output_dir or csv_path.parent / "metrics" / judge_slug
        dirs[csv_path] = out_dir / "trial" if trial and not output_dir else out_dir
    targets = [(d, model_key(c, SUFFIX)) for c, d in dirs.items()]
    clashes = {f"{d / n}" for d, n in targets if targets.count((d, n)) > 1}
    if clashes:
        raise SystemExit(f"Several inputs would write the same files: {sorted(clashes)}; drop --output-dir")
    return dirs


def clear_old_runs(out_dir: Path, name: str) -> None:
    """Remove earlier <name>_metrics_<run>.csv, so a shorter rerun does not leave extra runs behind."""
    for path in out_dir.glob(f"{name}_metrics_*.csv"):
        if path.stem.removeprefix(f"{name}_metrics_").isdigit():
            path.unlink()


def make_judge(provider: str, model: str, reasoning: bool):
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    base_url, key_var, _, _, _ = PROVIDERS[provider]
    api_key = os.environ.get(key_var, "").strip().strip("\"'")
    if not api_key:
        sys.exit(f"{key_var} is not set (environment or .env)")
    kwargs = dict(model=model, api_key=api_key, base_url=base_url, timeout=180, max_retries=3)
    if provider == "together" and not reasoning:
        kwargs["extra_body"] = {"reasoning": {"enabled": False}}
    return LangchainLLMWrapper(ChatOpenAI(**kwargs))


def make_embeddings(model_name: str):
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, nargs="+", help=f"<model>{SUFFIX} files written by bin/test_SLMs.py")
    parser.add_argument("--runs", type=int, default=1, help="Repeat the evaluation (the judge is not deterministic)")
    parser.add_argument("--provider", choices=PROVIDERS, default="together")
    parser.add_argument("--llm", help="Judge model id (default: the provider's default)")
    parser.add_argument("--reasoning", action="store_true", help="Let the judge reason first (Together; costs more)")
    parser.add_argument("--embeddings", default="BAAI/bge-base-en-v1.5", help="Local sentence-transformers model")
    parser.add_argument("--limit", type=int, help="Only the first N questions (for a cheap trial run)")
    parser.add_argument("--output-dir", type=Path, help="Default: <csv folder>/metrics/<judge>/")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    datasets = {}
    for csv_path in args.csv:
        print(f"Loading {csv_path}")
        samples = build_samples(csv_path)
        datasets[csv_path] = samples[: args.limit] if args.limit else samples

    from ragas import EvaluationDataset, evaluate
    from ragas.cost import get_token_usage_for_openai
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        LLMContextRecall,
        ResponseRelevancy,
        SemanticSimilarity,
    )
    from ragas.run_config import RunConfig

    _, _, default_llm, price_in, price_out = PROVIDERS[args.provider]
    judge_model = args.llm or default_llm
    llm = make_judge(args.provider, judge_model, args.reasoning)
    embeddings = make_embeddings(args.embeddings)
    metrics = [
        LLMContextPrecisionWithoutReference(llm=llm),
        LLMContextRecall(llm=llm),
        FactualCorrectness(llm=llm),
        Faithfulness(llm=llm),
        ResponseRelevancy(llm=llm, embeddings=embeddings),
        SemanticSimilarity(embeddings=embeddings),
    ]
    judge_slug = judge_model.split("/")[-1].lower()

    out_dirs = output_dirs(list(datasets), args.output_dir, judge_slug, trial=bool(args.limit))
    for csv_path, samples in datasets.items():
        name = model_key(csv_path, SUFFIX)
        out_dir = out_dirs[csv_path]
        out_dir.mkdir(parents=True, exist_ok=True)
        clear_old_runs(out_dir, name)
        question_index = [s.pop("question_index") for s in samples]
        dataset = EvaluationDataset.from_list(samples)

        runs, tokens_in, tokens_out = [], 0, 0
        for run in range(1, args.runs + 1):
            print(f"{name}: run {run}/{args.runs} on {len(samples)} questions")
            result = evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=llm,
                embeddings=embeddings,
                run_config=RunConfig(timeout=300, max_retries=5, max_workers=8),
                token_usage_parser=get_token_usage_for_openai,
            )
            usage = result.total_tokens()
            tokens_in, tokens_out = tokens_in + usage.input_tokens, tokens_out + usage.output_tokens
            df = normalize_metric_columns(result.to_pandas())
            df.insert(0, "question_index", question_index)
            df.to_csv(out_dir / f"{name}_metrics_{run}.csv", index=False)
            runs.append(df)

        means = mean_metrics(runs)
        means.to_csv(out_dir / f"{name}_mean_metrics.csv", index=False)
        cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
        print(means.round(3).to_string(index=False))
        if means["missing_scores"].iloc[0]:
            print(f"WARNING: the judge gave no score {means['missing_scores'].iloc[0]} times; the means leave them out")
        print(f"{name}: {tokens_in} input + {tokens_out} output tokens, about ${cost:.2f} at list price")

        info_path = out_dir / "run_info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        info[name] = {
            "source": str(csv_path),
            "date": date.today().isoformat(),
            "provider": args.provider,
            "judge": judge_model,
            "judge_reasoning": args.reasoning,
            "embeddings": args.embeddings,
            "runs": args.runs,
            "questions": len(samples),
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "estimated_cost_usd": round(cost, 4),
        }
        info_path.write_text(json.dumps(info, indent=2))
        time.sleep(1)


if __name__ == "__main__":
    main()
