"""Helpers shared by the evaluation scripts: paths, model names and the chart style."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bin"))

import config  # noqa: E402  (needs bin/ on the path)

# The six RAGAS metrics of the thesis, in the order they are shown, with readable names.
METRICS = {
    "llm_context_precision_without_reference": "Context precision",
    "context_recall": "Context recall",
    "factual_correctness": "Factual correctness",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer relevancy",
    "semantic_similarity": "Semantic similarity",
}

# Chart style: one hue for magnitude (blue), recessive text and grid.
BLUE = "#257de0"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
MISSING = "#efefef"


def normalize_metric_columns(df):
    """Recent RAGAS names a metric with its options, e.g. 'factual_correctness(mode=f1)': keep the plain name."""
    return df.rename(columns=lambda c: c.split("(", 1)[0] if c.split("(", 1)[0] in METRICS else c)


def model_key(csv_path: Path, suffix: str) -> str:
    """'data/qwen_0.5b_data_with_answer.csv', '_data_with_answer.csv' -> 'qwen_0.5b'."""
    return csv_path.name.removesuffix(suffix)


def display_name(key: str) -> str:
    """Readable model name: 'qwen_3b' -> 'Qwen2.5-3B-Instruct (int8)'; unknown keys are kept as they are."""
    return config.model_label(key) if key in config.model_dict else key


def _distinguishing_part(folder: Path, others: list[Path]) -> str:
    """The folder part that tells `folder` apart from `others`: the last part not shared by all of them
    as a common prefix or suffix (data/metrics/judge_a vs data/metrics/judge_b -> 'judge_a';
    data/metrics/judge vs data/run2/metrics/judge -> 'data' and 'run2')."""
    paths = [p.parts for p in [folder, *others]]
    prefix = 0
    while all(len(p) > prefix for p in paths) and len({p[prefix] for p in paths}) == 1:
        prefix += 1
    suffix = 0
    while all(len(p) - suffix > prefix for p in paths) and len({p[-1 - suffix] for p in paths}) == 1:
        suffix += 1
    middle = folder.parts[prefix : len(folder.parts) - suffix]
    if middle:
        return middle[-1]
    return folder.parts[prefix - 1] if prefix else folder.name


def unique_labels(entries: list[tuple[str, Path]]) -> list[str]:
    """Readable names for (model key, folder) pairs; a model found in more than one folder gets
    the part of the folder that differs, e.g. 'Qwen2.5-0.5B-Instruct (baseline_qwen_0.5b)'."""
    names = [display_name(key) for key, _ in entries]
    labels = []
    for name, (_, folder) in zip(names, entries, strict=True):
        twins = [f for n, (_, f) in zip(names, entries, strict=True) if n == name and f != folder]
        labels.append(f"{name} ({_distinguishing_part(folder, twins)})" if twins else name)
    duplicates = {label for label in labels if labels.count(label) > 1}
    if duplicates:
        raise SystemExit(f"Cannot tell these apart, give folders with different names: {sorted(duplicates)}")
    return labels


def use_chart_style():
    """Matplotlib defaults for every figure: light grid behind the marks, no top/right spines."""
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
        }
    )
    return plt
