import json
import logging
import re
from pathlib import Path

import pandas as pd

from config import DATA_DIR, model_dict

# Thesis-era CSVs hold the whole echoed prompt in the answer column, written with the
# hand-made templates of the 2024 stack. For each template family:
# (marker that identifies it, context start, context end, answer start).
_LEGACY_TEMPLATES = (
    ("<|im_start|>user", "Context:", "<|im_end|>", "<|im_start|>assistant<|im_end|>"),  # Qwen
    ("<|user|>", "Context:", "<|end|>", "<|assistant|>"),  # Phi
    ("<start_of_turn>user", "<start_of_turn>context", "<end_of_turn>", "<start_of_turn>model"),  # Gemma
)
# Qwen 1.5B/3B often went on with a made-up "user" turn right after the assistant marker.
_LEADING_ROLE = re.compile(r"^(?:<tool_call>)?user\n")


def _split_legacy_answer(answer_text):
    """Thesis-era CSVs: the answer column holds the whole echoed prompt.
    Returns (clean answer, [context]) parsed out of the chat markers of Qwen, Phi or Gemma."""
    for marker, context_start, context_end, answer_start in _LEGACY_TEMPLATES:
        if marker in answer_text and answer_start in answer_text:
            context_part = answer_text.split(context_start, 1)[1].split(context_end, 1)[0].strip()
            answer_part = answer_text.split(answer_start, 1)[1].strip()
            return _LEADING_ROLE.sub("", answer_part).strip(), [context_part]
    # If markers are not found, keep the original content
    return answer_text, [""]


def load_answers(csv_path) -> pd.DataFrame:
    """A <model>_data_with_answer.csv, in either format, as question / ground_truth / answer / contexts (list).

    Current test_SLMs.py output has clean answers and a JSON list of contexts; thesis-era
    files are parsed out of the echoed prompt. An empty answer becomes "".
    """
    df = pd.read_csv(csv_path)
    answers = df["answer"].fillna("").astype(str)
    if "contexts" in df.columns:
        cleaned_answers = answers.str.strip().tolist()
        contexts = [json.loads(c) for c in df["contexts"]]
    else:
        cleaned_answers, contexts = [], []
        for answer_text in answers:
            answer, context = _split_legacy_answer(answer_text)
            cleaned_answers.append(answer)
            contexts.append(context)
    return pd.DataFrame(
        {
            "question": df["question"],
            "ground_truth": df["ground_truths"],
            "answer": cleaned_answers,
            "contexts": contexts,
        }
    )


def proc_datacreated_by_qwen(data_dir: Path | None = None):
    """Write <model>_with_answer_and_contexts_cleaned.json for every model whose answers are in data_dir."""
    data_dir = Path(data_dir or DATA_DIR)
    for model_name in model_dict:
        csv_path = data_dir / f"{model_name}_data_with_answer.csv"
        if not csv_path.exists():
            logging.info(f"No answers for {model_name} in {data_dir}, skipped")
            continue
        df = load_answers(csv_path)
        print(len(df))
        dictionary = {column: df[column].tolist() for column in ("question", "ground_truth", "answer", "contexts")}
        try:
            with open(data_dir / f"{model_name}_with_answer_and_contexts_cleaned.json", "w") as f:
                json.dump(dictionary, f)
        except Exception as e:
            logging.error(f"Error saving the data: {e}")

    logging.info("Data cleaning completed successfully.")


if __name__ == "__main__":
    proc_datacreated_by_qwen()
