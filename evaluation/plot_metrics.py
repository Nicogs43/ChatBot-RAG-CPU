# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pandas", "matplotlib"]
# ///
"""Compare the RAGAS metrics of the models (replaces Plot_Ragas_metrics.ipynb).

    uv run evaluation/plot_metrics.py data/metrics/deepseek-v4.1-flash [more metrics folders] [--output-dir DIR]

Reads the <model>_metrics_<run>.csv files written by ragas_metrics.py; models in more than one folder
are told apart by the folder name. Writes, in <first folder>/plots/ unless --output-dir is given:
    metrics_summary.csv        mean of every metric per model, over all runs
    metrics_heatmap.png        the same table as a heatmap
    metrics_by_metric.png      one panel per metric, one bar per model
    empty_contexts.csv         the questions for which the retriever found no passage
    empty_vs_context.png       per metric, mean with and without retrieved passages
"""

import argparse
import ast
import re
from pathlib import Path

import pandas as pd

from eval_common import (
    BLUE,
    BLUE_RAMP,
    METRICS,
    MISSING,
    TEXT,
    TEXT_SECONDARY,
    normalize_metric_columns,
    unique_labels,
    use_chart_style,
)

RUN_FILE = re.compile(r"^(?P<model>.+)_metrics_(?P<run>\d+)\.csv$")
ORANGE = "#f47230"  # second categorical slot, for "no passage retrieved"


def is_empty_context(value) -> bool:
    """True when RAGAS saw no real passage: [] or [''] (as a list or as its CSV text)."""
    if isinstance(value, str):
        value = ast.literal_eval(value) if value.strip().startswith("[") else [value]
    return not any(str(passage).strip() for passage in value)


def collect(metrics_dirs: list[Path]) -> pd.DataFrame:
    """All per-question rows of every run, with model (readable, unique), run and empty_context columns."""
    found = []  # (model key, metrics folder, run, path)
    for metrics_dir in metrics_dirs:
        for path in sorted(metrics_dir.glob("*_metrics_*.csv")):
            match = RUN_FILE.match(path.name)
            if match:
                found.append((match["model"], metrics_dir, int(match["run"]), path))
    if not found:
        raise SystemExit(f"No <model>_metrics_<run>.csv in {', '.join(map(str, metrics_dirs))}")

    entries = list(dict.fromkeys((key, folder) for key, folder, _, _ in found))
    labels = dict(zip(entries, unique_labels(entries), strict=True))
    frames = []
    for key, folder, run, path in found:
        df = normalize_metric_columns(pd.read_csv(path))
        if "question_index" not in df.columns:  # thesis-era files: rows are the questions in order
            df.insert(0, "question_index", range(1, len(df) + 1))
        df.insert(0, "run", run)
        df.insert(0, "model", labels[(key, folder)])
        df["empty_context"] = df["retrieved_contexts"].map(is_empty_context)
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    rows["model"] = pd.Categorical(rows["model"], categories=list(labels.values()), ordered=True)
    return rows


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean of every metric per model (models in input order), plus runs, rows and missing_scores:
    the scores the judge failed to give (NaN), which the means leave out."""
    metrics = [m for m in METRICS if m in rows.columns]
    grouped = rows.groupby("model", observed=True)
    table = grouped[metrics].mean()
    table.insert(0, "runs", grouped["run"].nunique())
    table.insert(1, "rows", grouped.size())
    table.insert(2, "missing_scores", grouped[metrics].apply(lambda df: int(df.isna().sum().sum())))
    return table


def plot_heatmap(table: pd.DataFrame, path: Path, plt):
    metrics = [m for m in METRICS if m in table.columns]
    values = table[metrics].to_numpy(dtype=float)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    cmap.set_bad(MISSING)
    fig, ax = plt.subplots(figsize=(1.6 * len(metrics) + 3, 0.55 * len(table) + 1.6))
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(metrics)), [METRICS[m] for m in metrics], rotation=30, ha="right")
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            label = "n/a" if pd.isna(value) else f"{value:.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=9, color="white" if value > 0.55 else TEXT)
    ax.set_title("RAGAS metrics, mean per model")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def plot_by_metric(table: pd.DataFrame, path: Path, plt):
    metrics = [m for m in METRICS if m in table.columns]
    ncols = 3
    nrows = -(-len(metrics) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(13, 0.35 * len(table) * nrows + 1.5 * nrows), sharex=True, sharey=True, squeeze=False
    )
    positions = range(len(table))
    for ax, metric in zip(axes.flat, metrics, strict=False):
        values = table[metric]
        ax.barh(positions, values.fillna(0), color=BLUE, height=0.6)
        for y, value in zip(positions, values, strict=True):
            ax.text(
                (0 if pd.isna(value) else value) + 0.02,
                y,
                "n/a" if pd.isna(value) else f"{value:.2f}",
                va="center",
                fontsize=8,
                color=TEXT_SECONDARY,
            )
        ax.set_title(METRICS[metric])
        ax.set_xlim(0, 1.12)
        ax.grid(axis="y", visible=False)
    for ax in axes.flat[len(metrics) :]:
        ax.set_visible(False)
    axes[0, 0].set_yticks(list(positions), table.index)
    axes[0, 0].invert_yaxis()
    fig.suptitle("RAGAS metrics per model (mean over runs, 0 to 1)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_empty_vs_context(rows: pd.DataFrame, path: Path, plt):
    metrics = [m for m in METRICS if m in rows.columns]
    means = rows.groupby(["model", "empty_context"], observed=True)[metrics].mean()
    models = list(rows["model"].cat.categories)
    ncols = 3
    nrows = -(-len(metrics) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(13, 0.5 * len(models) * nrows + 1.8 * nrows), sharex=True, sharey=True, squeeze=False
    )
    height = 0.38
    for ax, metric in zip(axes.flat, metrics, strict=False):
        for offset, empty, color, label in (
            (-height / 2, False, BLUE, "passages retrieved"),
            (height / 2, True, ORANGE, "no passage retrieved"),
        ):
            values = [means[metric].get((model, empty), float("nan")) for model in models]
            ys = [i + offset for i in range(len(models))]
            ax.barh(ys, pd.Series(values).fillna(0), height=height - 0.04, color=color, label=label)
            for y, value in zip(ys, values, strict=True):
                text = "n/a" if pd.isna(value) else f"{value:.2f}"
                x = 0 if pd.isna(value) else value
                ax.text(x + 0.02, y, text, va="center", fontsize=7, color=TEXT_SECONDARY)
        ax.set_title(METRICS[metric])
        ax.set_xlim(0, 1.15)
        ax.grid(axis="y", visible=False)
    for ax in axes.flat[len(metrics) :]:
        ax.set_visible(False)
    axes[0, 0].set_yticks(range(len(models)), models)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(
        "Answers with and without retrieved passages (mean; n/a = no such question)", fontweight="bold", y=1.04
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("metrics_dirs", type=Path, nargs="+", help="Folders written by ragas_metrics.py")
    parser.add_argument("--output-dir", type=Path, help="Default: <first folder>/plots/")
    args = parser.parse_args()
    out_dir = args.output_dir or args.metrics_dirs[0] / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect(args.metrics_dirs)
    table = summary(rows)
    table.to_csv(out_dir / "metrics_summary.csv")
    print(table.rename(columns=METRICS).round(3).to_string())

    empty = rows[rows["empty_context"]]
    columns = ["model", "run", "question_index", "user_input", *[m for m in METRICS if m in rows.columns]]
    empty[columns].to_csv(out_dir / "empty_contexts.csv", index=False)
    print("\nQuestions with no retrieved passage:")
    for model, indexes in empty.groupby("model", observed=True)["question_index"].unique().items():
        print(f"  {model}: {sorted(int(i) for i in indexes)}")

    plt = use_chart_style()
    plot_heatmap(table, out_dir / "metrics_heatmap.png", plt)
    plot_by_metric(table, out_dir / "metrics_by_metric.png", plt)
    plot_empty_vs_context(rows, out_dir / "empty_vs_context.png", plt)
    print(f"Saved in {out_dir}")


if __name__ == "__main__":
    main()
