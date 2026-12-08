import pytest
from langchain_core.documents import Document

from retrieval_bench import first_hit_rank, load_gold, parse_overrides, score_question, summarize
from vectordb import RetrievalResult


def pages(*numbers):
    return [Document(page_content=f"p{n}", metadata={"page": n}) for n in numbers]


def test_first_hit_rank():
    assert first_hit_rank(pages(7, 3, 9), {3}) == 2
    assert first_hit_rank(pages(7, 3, 9), {1}) is None


def test_score_question_empty_result():
    row = score_question(RetrievalResult(candidates=pages(3), final=[]), {3}, seconds=0.5)
    assert row["empty"] is True
    assert row["hit_final"] is False
    assert row["hit_candidates"] is True
    assert row["reciprocal_rank"] == 0
    assert row["seconds"] == 0.5


def test_score_question_hit_at_rank_two():
    row = score_question(RetrievalResult(candidates=pages(1, 3), final=pages(1, 3)), {3}, seconds=0.1)
    assert row["hit_final"] is True
    assert row["reciprocal_rank"] == 0.5


def test_summarize():
    rows = [
        {"hit_final": True, "hit_candidates": True, "reciprocal_rank": 1.0, "empty": False, "seconds": 0.2},
        {"hit_final": False, "hit_candidates": True, "reciprocal_rank": 0.0, "empty": True, "seconds": 0.4},
    ]
    summary = summarize(rows)
    assert summary["hit_at_final"] == 0.5
    assert summary["recall_at_candidates"] == 1.0
    assert summary["mrr"] == 0.5
    assert summary["n_empty"] == 1
    assert summary["mean_seconds"] == pytest.approx(0.3)
    assert summary["n_questions"] == 2


def test_load_gold_parses_multiple_pages(tmp_path):
    path = tmp_path / "gold_pages.csv"
    path.write_text('question_index,pages,note\n0,3;4,"10.1"\n1,7,\n', encoding="utf-8")
    assert load_gold(path) == {0: {3, 4}, 1: {7}}


def test_set_values_are_typed():
    assert parse_overrides(["candidates=30", "vectorstore_path=../x", "bm25=False", "rerank_threshold=0.1"]) == {
        "candidates": 30,
        "vectorstore_path": "../x",
        "bm25": False,
        "rerank_threshold": 0.1,
    }


def test_set_without_equals_is_an_error():
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_overrides(["candidates"])


def test_load_gold_skips_questions_without_pages(tmp_path):
    path = tmp_path / "gold_pages.csv"
    path.write_text('question_index,pages,note\n0,3,\n1,,"not in the PDF"\n2,5,\n', encoding="utf-8")
    assert load_gold(path) == {0: {3}, 2: {5}}
