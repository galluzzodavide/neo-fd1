"""Result aggregation and plotting utilities for sweep CSVs.

Reads the ``results.csv`` produced by :func:`tinygfm.experiments.runner.run_sweep`,
computes summary statistics, and renders two key plots:

* **compression curve** — accuracy vs. model size (n_params) per label_fraction
* **label-fraction curve** — accuracy vs. label_fraction per student architecture

Public API
----------
load_results(csv_path) -> pd.DataFrame
summary_table(df) -> pd.DataFrame
plot_compression_curve(df, output_path)
plot_label_fraction_curve(df, output_path)
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; works without a display
import matplotlib.pyplot as plt
import pandas as pd


# Columns that must be present in a valid results CSV.
_REQUIRED_COLS = {
    "student_arch",
    "label_fraction",
    "seed",
    "n_params",
    "accuracy",
    "f1_macro",
    "cohen_kappa",
}

# Columns that should be cast to numeric types after loading.
_NUMERIC_COLS = [
    "label_fraction",
    "seed",
    "n_params",
    "accuracy",
    "f1_macro",
    "cohen_kappa",
    "n_samples",
    "best_epoch",
    "val_loss",
    "distill_loss",
]

# Arch display order for plots (ascending model size).
_ARCH_ORDER = ["tiny_cnn", "micro_cnn", "nano_cnn"]


def load_results(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Load a sweep results CSV into a DataFrame with validated dtypes.

    Args:
        csv_path: Path to a ``results.csv`` written by
            :func:`tinygfm.experiments.runner.run_sweep`.

    Returns:
        DataFrame with all expected columns; numeric columns cast to ``float64``
        and ``stopped_early`` cast to ``bool``.

    Raises:
        FileNotFoundError: If *csv_path* does not exist.
        ValueError: If required columns are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Results file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV is missing required columns: {sorted(missing)}")

    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "stopped_early" in df.columns:
        df["stopped_early"] = df["stopped_early"].astype(str).str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )

    return df


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate results: mean ± std of accuracy and f1_macro per (arch, label_fraction).

    Args:
        df: DataFrame as returned by :func:`load_results`.

    Returns:
        DataFrame indexed by (student_arch, label_fraction) with columns:
        ``accuracy_mean``, ``accuracy_std``, ``f1_macro_mean``, ``f1_macro_std``,
        ``n_params_mean``, ``n_runs``.  Sorted by arch order then label_fraction.
    """
    grouped = df.groupby(["student_arch", "label_fraction"], sort=False)
    agg = grouped.agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        f1_macro_mean=("f1_macro", "mean"),
        f1_macro_std=("f1_macro", "std"),
        n_params_mean=("n_params", "mean"),
        n_runs=("seed", "count"),
    ).reset_index()

    # Fill NaN std (single-seed runs) with 0.
    agg["accuracy_std"] = agg["accuracy_std"].fillna(0.0)
    agg["f1_macro_std"] = agg["f1_macro_std"].fillna(0.0)

    # Sort by canonical arch order, then ascending label_fraction.
    arch_rank = {a: i for i, a in enumerate(_ARCH_ORDER)}
    agg["_arch_rank"] = agg["student_arch"].map(arch_rank).fillna(len(_ARCH_ORDER))
    agg = agg.sort_values(["_arch_rank", "label_fraction"]).drop(columns=["_arch_rank"])
    agg = agg.reset_index(drop=True)

    return agg


def plot_compression_curve(
    df: pd.DataFrame,
    output_path: Union[str, Path],
) -> None:
    """Plot accuracy vs. n_params (compression curve), one line per label_fraction.

    Each point is the mean accuracy across seeds for a given (arch, label_fraction)
    pair.  Error bars show ±1 standard deviation when more than one seed is present.

    Args:
        df: DataFrame as returned by :func:`load_results`.
        output_path: Destination image path (PNG or PDF; format inferred from suffix).
    """
    output_path = Path(output_path)
    summary = summary_table(df)

    fig, ax = plt.subplots(figsize=(7, 4))

    for lf, grp in summary.groupby("label_fraction", sort=True):
        grp_sorted = grp.sort_values("n_params_mean")
        ax.errorbar(
            grp_sorted["n_params_mean"],
            grp_sorted["accuracy_mean"],
            yerr=grp_sorted["accuracy_std"],
            marker="o",
            capsize=3,
            label=f"lf={lf:.0%}",
        )

    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Accuracy")
    ax.set_title("Compression curve: accuracy vs. model size")
    ax.legend(title="Label fraction", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_label_fraction_curve(
    df: pd.DataFrame,
    output_path: Union[str, Path],
) -> None:
    """Plot accuracy vs. label_fraction, one line per student architecture.

    Each point is the mean accuracy across seeds for a given (arch, label_fraction)
    pair.  Error bars show ±1 standard deviation when more than one seed is present.

    Args:
        df: DataFrame as returned by :func:`load_results`.
        output_path: Destination image path (PNG or PDF; format inferred from suffix).
    """
    output_path = Path(output_path)
    summary = summary_table(df)

    fig, ax = plt.subplots(figsize=(7, 4))

    arch_order = [a for a in _ARCH_ORDER if a in summary["student_arch"].unique()]
    for arch in arch_order:
        grp = summary[summary["student_arch"] == arch].sort_values("label_fraction")
        ax.errorbar(
            grp["label_fraction"],
            grp["accuracy_mean"],
            yerr=grp["accuracy_std"],
            marker="o",
            capsize=3,
            label=arch,
        )

    ax.set_xlabel("Label fraction")
    ax.set_ylabel("Accuracy")
    ax.set_title("Label-fraction curve: accuracy vs. supervision level")
    ax.legend(title="Architecture", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
