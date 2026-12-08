# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pandas", "matplotlib"]
# ///
"""Initialization time, inference time and RAM of the models (replaces Results_inference_time.ipynb).

    uv run evaluation/plot_inference_time.py [data/inference_time data/qwen3.5_0.8b ...] [--output-dir DIR]

Reads what bin/time_inference.py writes in each folder (default: data/inference_time):
    <model>_time_inference_new.csv              the 25 questions in a row (--mode all)
    <model>_time_inference_first_question.csv   one cold call on question 1 (--mode first)
    time_initialization_first_question.csv      model load time and RAM (--mode first)
Models found in more than one folder are told apart by the folder name.
Writes, in <first folder>/plots/ unless --output-dir is given:
    inference_summary.csv       one row per model
    init_time.png               model load time (log scale)
    inference_time_steps.png    time of each of the 25 answers, one panel per model
    mean_inference_time.png     mean time per answer, with the median and the 95th percentile
    peak_ram.png                peak process RAM while answering the first question
"""

import argparse
from pathlib import Path

import pandas as pd

from eval_common import BLUE, TEXT_SECONDARY, config, unique_labels, use_chart_style

SERIES = "_time_inference_new.csv"
FIRST = "_time_inference_first_question.csv"
INIT = "time_initialization_first_question.csv"
PEAK = "proc_rss_mb_peak_during_inference"


def _models_in(folder: Path) -> list[str]:
    keys = {p.name.removesuffix(SERIES) for p in folder.glob(f"*{SERIES}")}
    keys |= {p.name.removesuffix(FIRST) for p in folder.glob(f"*{FIRST}")}
    order = list(config.model_dict)
    return sorted(keys, key=lambda k: (order.index(k) if k in order else len(order), k))


def collect(folders: list[Path]) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """(summary with one row per model, the 25-answer time series per model)."""
    entries = [(key, folder) for folder in folders for key in _models_in(folder)]
    if not entries:
        raise SystemExit(f"No *{SERIES} or *{FIRST} files in {', '.join(map(str, folders))}")
    rows, series = [], {}
    for (key, folder), label in zip(entries, unique_labels(entries), strict=True):
        row = {"model": label, "key": key, "folder": str(folder)}
        init_path = folder / INIT
        if init_path.exists():
            init = pd.read_csv(init_path)
            match = init[init["model"] == key] if "model" in init.columns else init.iloc[0:0]
            if len(match):
                row["init_time_s"] = match["initialization_time"].iloc[-1]
        first_path = folder / f"{key}{FIRST}"
        if first_path.exists():
            first = pd.read_csv(first_path).iloc[-1]
            row["first_question_s"] = first["inference_time"]
            if PEAK in first:
                row["first_question_peak_rss_mb"] = first[PEAK]
        series_path = folder / f"{key}{SERIES}"
        if series_path.exists():
            data = pd.read_csv(series_path)
            times = data["inference_time"]
            series[label] = times.reset_index(drop=True)
            row |= {
                "answers": len(times),
                "mean_s": times.mean(),
                "median_s": times.median(),
                "p95_s": times.quantile(0.95),
                "min_s": times.min(),
                "max_s": times.max(),
            }
            if PEAK in data.columns:
                row["series_peak_rss_mb"] = data[PEAK].max()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), series


def _value_labels(ax, ys, values, fmt):
    for y, value in zip(ys, values, strict=True):
        ax.text(value, y, f"  {fmt(value)}", va="center", fontsize=8, color=TEXT_SECONDARY)


def plot_init_time(summary: pd.DataFrame, path: Path, plt):
    data = summary["init_time_s"].dropna() if "init_time_s" in summary else pd.Series(dtype=float)
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.4))
    ys = range(len(data))
    ax.plot(data, ys, "o", color=BLUE, markersize=8)
    _value_labels(ax, ys, data, lambda v: f" {v:.1f} s")
    ax.set_xscale("log")
    ax.set_xlim(data.min() / 2, data.max() * 4)
    ax.set_yticks(list(ys), data.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("seconds (log scale)")
    ax.set_title("Model initialization time")
    fig.savefig(path)
    plt.close(fig)


def plot_steps(series: dict[str, pd.Series], path: Path, plt):
    if not series:
        return
    ncols = min(3, len(series))
    nrows = -(-len(series) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.6 * nrows), sharex=True, squeeze=False)
    for ax, (label, times) in zip(axes.flat, series.items(), strict=False):
        steps = range(1, len(times) + 1)
        ax.plot(steps, times, color=BLUE, linewidth=2, marker="o", markersize=4)
        median = times.median()
        ax.axhline(median, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_title(f"{label}\nmedian {median:.1f} s (dashed)", fontsize=10)
    for ax in axes.flat[len(series) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("question")
    for ax in axes[:, 0]:
        ax.set_ylabel("seconds")
    fig.suptitle(
        "Inference time of each answer, 25 questions in a row (each panel has its own scale)", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mean_time(summary: pd.DataFrame, path: Path, plt):
    if "mean_s" not in summary:
        return
    data = summary.dropna(subset=["mean_s"])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.6))
    ys = list(range(len(data)))
    ax.barh(ys, data["mean_s"], color=BLUE, height=0.6)
    ax.plot(data["median_s"], ys, "|", color="#0e3d7e", markersize=14, markeredgewidth=2, label="median")
    ax.plot(data["p95_s"], ys, "|", color=TEXT_SECONDARY, markersize=14, markeredgewidth=2, label="95th percentile")
    for y, mean, p95, right in zip(
        ys, data["mean_s"], data["p95_s"], data[["mean_s", "p95_s"]].max(axis=1), strict=True
    ):
        ax.text(right, y, f"  mean {mean:.1f} s, p95 {p95:.1f} s", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(ys, data.index)
    ax.invert_yaxis()
    ax.set_xlim(0, data[["mean_s", "p95_s"]].max().max() * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("seconds per answer")
    ax.legend(loc="lower right")
    ax.set_title("Mean inference time per answer")
    fig.savefig(path)
    plt.close(fig)


def plot_peak_ram(summary: pd.DataFrame, path: Path, plt):
    if "first_question_peak_rss_mb" not in summary:
        return
    data = summary["first_question_peak_rss_mb"].dropna() / 1024
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.4))
    ys = list(range(len(data)))
    ax.barh(ys, data, color=BLUE, height=0.6)
    _value_labels(ax, ys, data, lambda v: f"{v:.1f} GB")
    ax.set_yticks(ys, data.index)
    ax.invert_yaxis()
    ax.set_xlim(0, data.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("GB (process RSS, model + embedder + reranker + FAISS)")
    ax.set_title("Peak RAM while answering the first question")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="*", default=[config.INFERENCE_TIME_DIR])
    parser.add_argument("--output-dir", type=Path, help="Default: <first folder>/plots/")
    args = parser.parse_args()
    out_dir = args.output_dir or args.folders[0] / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, series = collect(args.folders)
    summary.to_csv(out_dir / "inference_summary.csv")
    print(summary.drop(columns=["key", "folder"]).round(1).to_string())

    plt = use_chart_style()
    plot_init_time(summary, out_dir / "init_time.png", plt)
    plot_steps(series, out_dir / "inference_time_steps.png", plt)
    plot_mean_time(summary, out_dir / "mean_inference_time.png", plt)
    plot_peak_ram(summary, out_dir / "peak_ram.png", plt)
    print(f"Saved in {out_dir}")


if __name__ == "__main__":
    main()
