# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "ragas==0.2.15",
#     "langchain<0.4",
#     "langchain-core<0.4",
#     "langchain-community<0.4",
#     "langchain-openai<0.4",
#     "datasets",
#     "pandas",
# ]
# ///
"""RAGAS metrics of the thesis, computed locally instead of in Colab.

Same metrics and judge as evaluation/Results_analysis.ipynb (OpenAI section):
gpt-4o as the LLM judge, text-embedding-3-small for the embedding metrics.
Runs in its own environment (inline script metadata), so ragas is not a project dependency.

    set OPENAI_API_KEY=...
    uv run evaluation/ragas_metrics.py data/qwen3.5_0.8b/qwen3.5_0.8b_data_with_answer.csv [--runs 1]

Writes <model>_metrics[_<run>].csv next to the input (one row per question) and prints the means.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

METRIC_COLUMNS = [
    "llm_context_precision_without_reference",
    "context_recall",
    "factual_correctness",
    "faithfulness",
    "answer_relevancy",
    "semantic_similarity",
]


def load_samples(csv_path: Path) -> list[dict]:
    """A test_SLMs.py CSV (question, answer, ground_truths, contexts as a JSON list) -> RAGAS samples."""
    df = pd.read_csv(csv_path)
    if "contexts" not in df.columns:
        sys.exit(f"{csv_path} has no 'contexts' column: thesis-era CSVs must go through bin/proc_data.py first")
    samples = []
    for row in df.itertuples():
        samples.append(
            {
                "user_input": row.question,
                "response": "" if pd.isna(row.answer) else str(row.answer),
                "reference": row.ground_truths,
                "retrieved_contexts": json.loads(row.contexts) or [""],
            }
        )
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="<model>_data_with_answer.csv written by bin/test_SLMs.py")
    parser.add_argument("--runs", type=int, default=1, help="Repeat the evaluation (the judge is not deterministic)")
    parser.add_argument("--llm", default="gpt-4o")
    parser.add_argument("--embeddings", default="text-embedding-3-small")
    args = parser.parse_args()

    samples = load_samples(args.csv)  # validate the input before anything else
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set")

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithoutReference,
        LLMContextRecall,
        ResponseRelevancy,
        SemanticSimilarity,
    )

    llm = LangchainLLMWrapper(ChatOpenAI(model=args.llm))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=args.embeddings))
    metrics = [
        LLMContextPrecisionWithoutReference(llm=llm),
        LLMContextRecall(llm=llm),
        FactualCorrectness(llm=llm),
        Faithfulness(llm=llm),
        ResponseRelevancy(llm=llm, embeddings=embeddings),
        SemanticSimilarity(embeddings=embeddings),
    ]
    dataset = EvaluationDataset.from_list(samples)

    model_name = args.csv.name.removesuffix("_data_with_answer.csv")
    means = []
    for run in range(1, args.runs + 1):
        result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings).to_pandas()
        suffix = f"_{run}" if args.runs > 1 else ""
        out = args.csv.with_name(f"{model_name}_metrics{suffix}.csv")
        result.to_csv(out, index=False)
        print(f"run {run}: saved {out}")
        means.append(result[[c for c in METRIC_COLUMNS if c in result.columns]].mean())

    print(f"\nMean metrics for {model_name} over {args.runs} run(s):")
    print(pd.concat(means, axis=1).mean(axis=1).round(3).to_string())


if __name__ == "__main__":
    main()
