"""Measure the retrieval alone (no language model) on the 25 evaluation questions, in English and Italian.

For every question data/retrieval_eval/gold_pages.csv lists the PDF pages (PyPDFLoader indices, as in the
chunk metadata) that hold the answer. A passage is a hit when its page is one of them. Questions whose
answer is not in the PDF have no pages and are left out.

    uv run python retrieval_bench.py --profiles baseline hybrid_m3 --langs en it
    uv run python retrieval_bench.py --profiles hybrid_m3 --set candidates=30 --set rerank_threshold=0.1 --tag c30_t01

Metrics per profile and language:
  hit_at_final          share of questions with a hit among the passages given to the model
  recall_at_candidates  same among the candidates given to the reranker (search vs rerank failures)
  mrr                   mean reciprocal rank of the first hit among the final passages
  n_empty               questions with no passage at all
  mean_seconds          retrieval time per question
"""

import argparse
import ast
import json
import logging
import time
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document

from config import QUESTIONS_IT_PATH, QUESTIONS_PATH, RETRIEVAL_EVAL_DIR, retrieval_profiles
from retrieval import load_retriever
from vectordb import RetrievalResult

QUESTION_FILES = {"en": QUESTIONS_PATH, "it": QUESTIONS_IT_PATH}
GOLD_PATH = RETRIEVAL_EVAL_DIR / "gold_pages.csv"


def load_gold(path: Path) -> dict[int, set[int]]:
    """question_index -> gold pages, from a CSV with question_index, pages ("3;4") and note.

    Questions with no pages (the answer is not in the PDF) are left out.
    """
    gold = pd.read_csv(path, dtype={"pages": str}, keep_default_na=False)
    return {int(row.question_index): {int(p) for p in row.pages.split(";")} for row in gold.itertuples() if row.pages}


def first_hit_rank(docs: list[Document], gold_pages: set[int]) -> int | None:
    """1-based rank of the first doc whose page is a gold page, or None."""
    for rank, doc in enumerate(docs, start=1):
        if doc.metadata.get("page") in gold_pages:
            return rank
    return None


def score_question(result: RetrievalResult, gold_pages: set[int], seconds: float) -> dict:
    rank = first_hit_rank(result.final, gold_pages)
    return {
        "hit_final": rank is not None,
        "hit_candidates": first_hit_rank(result.candidates, gold_pages) is not None,
        "reciprocal_rank": 1 / rank if rank else 0.0,
        "empty": not result.final,
        "seconds": seconds,
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "hit_at_final": sum(r["hit_final"] for r in rows) / n,
        "recall_at_candidates": sum(r["hit_candidates"] for r in rows) / n,
        "mrr": sum(r["reciprocal_rank"] for r in rows) / n,
        "n_empty": sum(r["empty"] for r in rows),
        "mean_seconds": sum(r["seconds"] for r in rows) / n,
        "n_questions": n,
    }


def parse_overrides(items: list[str]) -> dict:
    """["candidates=30", "vectorstore_path=../x"] -> {"candidates": 30, "vectorstore_path": "../x"}."""
    overrides = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set takes KEY=VALUE, got '{item}'")
        key, value = item.split("=", 1)
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return overrides


def run(retriever, questions: list[str], gold: dict[int, set[int]]) -> list[dict]:
    rows = []
    for index, question in enumerate(questions):
        if index not in gold:
            continue
        start = time.perf_counter()
        result = retriever.search(question)
        seconds = time.perf_counter() - start
        row = {"question_index": index, "question": question, **score_question(result, gold[index], seconds)}
        row["gold_pages"] = ";".join(str(p) for p in sorted(gold[index]))
        row["final_pages"] = ";".join(str(d.metadata.get("page")) for d in result.final)
        row["final_places"] = ";".join(str(d.metadata.get("place")) for d in result.final)
        row["final_scores"] = ";".join(f"{d.metadata.get('relevance_score', float('nan')):.3f}" for d in result.final)
        row["candidate_pages"] = ";".join(str(d.metadata.get("page")) for d in result.candidates)
        rows.append(row)
    return rows


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description="Measure retrieval alone against the gold pages")
    parser.add_argument("--profiles", nargs="+", choices=list(retrieval_profiles), default=list(retrieval_profiles))
    parser.add_argument("--langs", nargs="+", choices=list(QUESTION_FILES), default=list(QUESTION_FILES))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a profile value")
    parser.add_argument("--tag", help="Name of this configuration in the output files (default: the profile)")
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--output-dir", type=Path, default=RETRIEVAL_EVAL_DIR)
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    gold = load_gold(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for profile in args.profiles:
        retriever = load_retriever(profile, overrides=overrides)
        tag = args.tag or profile
        if len(args.profiles) > 1 and args.tag:
            tag = f"{args.tag}_{profile}"
        for lang in args.langs:
            questions = pd.read_csv(QUESTION_FILES[lang])["Question"].tolist()
            rows = run(retriever, questions, gold)
            pd.DataFrame(rows).to_csv(args.output_dir / f"{tag}_{lang}_per_question.csv", index=False)
            summary_rows.append(
                {"tag": tag, "profile": profile, "lang": lang, "overrides": json.dumps(overrides), **summarize(rows)}
            )

    summary = pd.DataFrame(summary_rows)
    print(summary.drop(columns=["overrides"]).to_string(index=False, float_format="%.3f"))
    summary_path = args.output_dir / "summary.csv"
    summary.to_csv(summary_path, mode="a", header=not summary_path.exists(), index=False)


if __name__ == "__main__":
    main()
