import json
from pathlib import Path

import pandas as pd
import pytest

import plot_inference_time
import plot_metrics
import ragas_metrics
from eval_common import normalize_metric_columns, unique_labels


def test_labels_are_readable_and_folders_split_duplicates():
    entries = [("qwen_0.5b", Path("data")), ("qwen_0.5b", Path("data/baseline")), ("new_model", Path("x"))]
    assert unique_labels(entries) == [
        "Qwen2.5-0.5B-Instruct (data)",
        "Qwen2.5-0.5B-Instruct (baseline)",
        "new_model",
    ]


def test_samples_skip_empty_answers_and_never_have_zero_contexts(tmp_path):
    csv = tmp_path / "m_data_with_answer.csv"
    pd.DataFrame(
        {
            "question": ["q1", "q2", "q3"],
            "answer": ["a1", None, "a3"],
            "ground_truths": ["g1", "g2", "g3"],
            "contexts": [json.dumps(["c1"]), json.dumps(["c2"]), "[]"],
        }
    ).to_csv(csv, index=False)
    samples = ragas_metrics.build_samples(csv)
    assert [s["question_index"] for s in samples] == [1, 3]
    assert samples[0] == {
        "question_index": 1,
        "user_input": "q1",
        "response": "a1",
        "reference": "g1",
        "retrieved_contexts": ["c1"],
    }
    assert samples[1]["retrieved_contexts"] == [""]


def test_mean_metrics_pools_every_row_of_every_run():
    runs = [pd.DataFrame({"faithfulness": [1.0, 0.0]}), pd.DataFrame({"faithfulness": [0.5]})]
    means = ragas_metrics.mean_metrics(runs)
    assert means.iloc[0].to_dict() == {"runs": 2, "rows": 3, "missing_scores": 0, "faithfulness": 0.5}


def test_mean_metrics_counts_the_scores_the_judge_did_not_give():
    means = ragas_metrics.mean_metrics([pd.DataFrame({"faithfulness": [1.0, None], "context_recall": [None, 0.0]})])
    assert means.iloc[0]["missing_scores"] == 2
    assert means.iloc[0]["faithfulness"] == 1.0


def test_output_dirs_default_to_the_csv_folder_and_trials_go_apart(tmp_path):
    a, b = tmp_path / "a" / "m_data_with_answer.csv", tmp_path / "b" / "m_data_with_answer.csv"
    assert ragas_metrics.output_dirs([a, b], None, "judge", trial=False) == {
        a: tmp_path / "a" / "metrics" / "judge",
        b: tmp_path / "b" / "metrics" / "judge",
    }
    trial = ragas_metrics.output_dirs([a], None, "judge", trial=True)[a]
    assert trial == tmp_path / "a" / "metrics" / "judge" / "trial"
    with pytest.raises(SystemExit, match="same files"):
        ragas_metrics.output_dirs([a, b], tmp_path / "out", "judge", trial=False)


def test_clear_old_runs_removes_only_that_models_run_files(tmp_path):
    for name in ("m_metrics_1.csv", "m_metrics_3.csv", "m_mean_metrics.csv", "mx_metrics_1.csv", "other_metrics_1.csv"):
        (tmp_path / name).write_text("")
    ragas_metrics.clear_old_runs(tmp_path, "m")
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["m_mean_metrics.csv", "mx_metrics_1.csv", "other_metrics_1.csv"]


@pytest.mark.parametrize(
    "value, empty",
    [("['']", True), ("[]", True), ([""], True), ("['  ', '']", True), ("['Genoa has winds']", False), (["x"], False)],
)
def test_empty_context_detection(value, empty):
    assert plot_metrics.is_empty_context(value) is empty


def _metrics_file(folder: Path, name: str, contexts: list[str], faithfulness: list[float]):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "question_index": range(1, len(contexts) + 1),
            "user_input": ["q"] * len(contexts),
            "retrieved_contexts": contexts,
            "faithfulness": faithfulness,
        }
    ).to_csv(folder / name, index=False)


def test_metrics_of_all_runs_and_folders_are_collected_and_averaged(tmp_path):
    thesis = tmp_path / "data" / "metrics" / "judge"
    baseline = tmp_path / "baseline" / "metrics" / "judge"
    _metrics_file(thesis, "qwen_0.5b_metrics_1.csv", ["['a']", "['']"], [1.0, 0.0])
    _metrics_file(thesis, "qwen_0.5b_metrics_2.csv", ["['a']", "['']"], [0.5, 0.5])
    _metrics_file(baseline, "qwen_0.5b_metrics_1.csv", ["['a']"], [0.2])

    rows = plot_metrics.collect([thesis, baseline])
    table = plot_metrics.summary(rows)

    assert list(table.index) == ["Qwen2.5-0.5B-Instruct (data)", "Qwen2.5-0.5B-Instruct (baseline)"]
    assert table["runs"].tolist() == [2, 1]
    assert table["missing_scores"].tolist() == [0, 0]
    assert table["faithfulness"].tolist() == [0.5, 0.2]
    assert rows["empty_context"].sum() == 2


def test_inference_summary_reads_series_first_question_and_init(tmp_path):
    pd.DataFrame({"inference_time": [2.0, 4.0, 6.0], "proc_rss_mb_peak_during_inference": [100, 300, 200]}).to_csv(
        tmp_path / "qwen_0.5b_time_inference_new.csv", index=False
    )
    pd.DataFrame({"inference_time": [9.0], "proc_rss_mb_peak_during_inference": [250]}).to_csv(
        tmp_path / "qwen_0.5b_time_inference_first_question.csv", index=False
    )
    pd.DataFrame({"model": ["qwen_0.5b"], "initialization_time": [1.5]}).to_csv(
        tmp_path / "time_initialization_first_question.csv", index=False
    )

    summary, series = plot_inference_time.collect([tmp_path])
    row = summary.loc["Qwen2.5-0.5B-Instruct"]
    assert (row["init_time_s"], row["first_question_s"], row["first_question_peak_rss_mb"]) == (1.5, 9.0, 250)
    assert (row["mean_s"], row["median_s"], row["max_s"], row["series_peak_rss_mb"]) == (4.0, 4.0, 6.0, 300)
    assert series["Qwen2.5-0.5B-Instruct"].tolist() == [2.0, 4.0, 6.0]


def test_metric_columns_lose_their_options():
    df = pd.DataFrame(columns=["factual_correctness(mode=f1)", "faithfulness", "other(x)"])
    assert list(normalize_metric_columns(df).columns) == ["factual_correctness", "faithfulness", "other(x)"]


def test_two_judges_on_the_same_answers_are_told_apart(tmp_path):
    for judge in ("judge_a", "judge_b"):
        _metrics_file(tmp_path / "data" / "metrics" / judge, "qwen_0.5b_metrics_1.csv", ["['a']"], [0.5])
    rows = plot_metrics.collect([tmp_path / "data" / "metrics" / "judge_a", tmp_path / "data" / "metrics" / "judge_b"])
    assert list(rows["model"].cat.categories) == ["Qwen2.5-0.5B-Instruct (judge_a)", "Qwen2.5-0.5B-Instruct (judge_b)"]


def test_folders_that_cannot_be_told_apart_are_refused():
    with pytest.raises(SystemExit, match="Cannot tell"):
        unique_labels([("qwen_0.5b", Path("x")), ("qwen_0.5b", Path("x"))])
