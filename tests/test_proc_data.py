import json

import pandas as pd

import proc_data

LEGACY_ANSWER = (
    "<|im_start|>system\nYou are an assistant.<|im_end|>\n"
    "<|im_start|>user\nQuestion: What winds? \nContext: Genoa has northerly winds. \n<|im_end|>\n"
    "<|im_start|>assistant<|im_end|>\nMostly northerly."
)


def test_legacy_answer_is_split_into_answer_and_context():
    answer, context = proc_data._split_legacy_answer(LEGACY_ANSWER)
    assert answer == "Mostly northerly."
    assert context == ["Genoa has northerly winds."]


def test_answer_without_chat_markers_is_kept_as_is():
    assert proc_data._split_legacy_answer("Mostly northerly.") == ("Mostly northerly.", [""])


def test_both_csv_formats_become_the_same_json_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(proc_data, "model_dict", {"old": {}, "new": {}})
    pd.DataFrame({"question": ["What winds?"], "answer": [LEGACY_ANSWER], "ground_truths": ["Northerly."]}).to_csv(
        tmp_path / "old_data_with_answer.csv", index=False
    )
    pd.DataFrame(
        {
            "question": ["What winds?"],
            "answer": ["Mostly northerly."],
            "ground_truths": ["Northerly."],
            "contexts": [json.dumps(["Genoa has northerly winds.", "Second passage."])],
        }
    ).to_csv(tmp_path / "new_data_with_answer.csv", index=False)

    proc_data.proc_datacreated_by_qwen()

    old = json.loads((tmp_path / "old_with_answer_and_contexts_cleaned.json").read_text())
    new = json.loads((tmp_path / "new_with_answer_and_contexts_cleaned.json").read_text())
    assert old == {
        "question": ["What winds?"],
        "ground_truth": ["Northerly."],
        "answer": ["Mostly northerly."],
        "contexts": [["Genoa has northerly winds."]],
    }
    assert new["answer"] == ["Mostly northerly."]
    assert new["contexts"] == [["Genoa has northerly winds.", "Second passage."]]


PHI_ANSWER = (
    "<|system|> \nYou are an assistant.<|end|>\n<|user|>\nQuestion: What winds? \n"
    "Context: Genoa has northerly winds. <|end|>\n<|assistant|> Mostly northerly."
)
GEMMA_ANSWER = (
    "\nYou are an assistant.,<start_of_turn>user\nWhat winds?<end_of_turn><start_of_turn>context\n"
    "Genoa has northerly winds.<end_of_turn>\n<start_of_turn>modelMostly northerly. \n"
)


def test_phi_and_gemma_legacy_answers_are_split_too():
    expected = ("Mostly northerly.", ["Genoa has northerly winds."])
    assert proc_data._split_legacy_answer(PHI_ANSWER) == expected
    assert proc_data._split_legacy_answer(GEMMA_ANSWER) == expected


def test_made_up_user_turn_after_the_qwen_assistant_marker_is_dropped():
    for prefix in ("user\n", "<tool_call>user\n"):
        answer, _ = proc_data._split_legacy_answer(LEGACY_ANSWER.replace("Mostly", prefix + "Mostly"))
        assert answer == "Mostly northerly."


def test_load_answers_reads_both_formats_and_blanks_missing_answers(tmp_path):
    legacy, new = tmp_path / "old.csv", tmp_path / "new.csv"
    pd.DataFrame({"question": ["a", "b"], "answer": [PHI_ANSWER, None], "ground_truths": ["g", "g"]}).to_csv(
        legacy, index=False
    )
    pd.DataFrame(
        {"question": ["a"], "answer": [" Mostly northerly. "], "ground_truths": ["g"], "contexts": ["[]"]}
    ).to_csv(new, index=False)

    old_df = proc_data.load_answers(legacy)
    assert list(old_df.columns) == ["question", "ground_truth", "answer", "contexts"]
    assert old_df["answer"].tolist() == ["Mostly northerly.", ""]
    assert proc_data.load_answers(new).iloc[0].to_dict() == {
        "question": "a",
        "ground_truth": "g",
        "answer": "Mostly northerly.",
        "contexts": [],
    }


def test_models_without_an_answers_file_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(proc_data, "model_dict", {"missing": {}})
    proc_data.proc_datacreated_by_qwen(tmp_path)
    assert list(tmp_path.iterdir()) == []
