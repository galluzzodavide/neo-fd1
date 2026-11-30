"""RQ-specific analysis tables and plots for tinygfm experiment sweeps.

Reads the ``results.csv`` produced by :func:`tinygfm.experiments.runner.run_sweep`,
groups by the relevant dimension combination per research question, and computes
mean ± std of ``accuracy``, ``f1_macro``, ``cohen_kappa`` across all seeds.

Public API
----------
rq1_compression_table(df, baseline_mode) -> pd.DataFrame
rq2_label_fraction_table(df, baseline_mode) -> pd.DataFrame
rq3_swir_ablation_table(df, baseline_mode) -> pd.DataFrame
rq4_multitask_table(df) -> pd.DataFrame
plot_compression_curve(df, output_path, baseline_mode)
plot_label_fraction_curve(df, output_path, baseline_mode)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


_METRIC_COLS: List[str] = ["accuracy", "f1_macro", "cohen_kappa"]
_ARCH_ORDER: List[str] = ["tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn"]


def _agg_metrics(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Group *df* by *group_cols* and aggregate mean ± std of metrics over seeds.

    Args:
        df: DataFrame with at least columns in *group_cols* plus the metric cols.
        group_cols: Columns to group by (seeds are the implicit aggregation axis).

    Returns:
        Aggregated DataFrame with ``{metric}_mean``, ``{metric}_std``,
        ``n_params_mean`` (when available), and ``n_runs`` columns.
    """
    agg_dict: dict = {}
    for col in _METRIC_COLS:
        if col in df.columns:
            agg_dict[f"{col}_mean"] = (col, "mean")
            agg_dict[f"{col}_std"] = (col, "std")
    if "n_params" in df.columns:
        agg_dict["n_params_mean"] = ("n_params", "mean")
    agg_dict["n_runs"] = ("seed", "count")

    result = df.groupby(group_cols, sort=False).agg(**agg_dict).reset_index()

    for col in _METRIC_COLS:
        std_col = f"{col}_std"
        if std_col in result.columns:
            result[std_col] = result[std_col].fillna(0.0)

    return result


def _sort_arch_first(df: pd.DataFrame, extra_cols: List[str]) -> pd.DataFrame:
    """Return *df* sorted by canonical arch order, then by *extra_cols*."""
    arch_rank = {a: i for i, a in enumerate(_ARCH_ORDER)}
    df = df.copy()
    df["_rank"] = df["student_arch"].map(arch_rank).fillna(len(_ARCH_ORDER))
    df = df.sort_values(["_rank"] + extra_cols).drop(columns=["_rank"]).reset_index(drop=True)
    return df


def _filter_standard(
    df: pd.DataFrame,
    baseline_mode: str,
    require_no_mask: bool = True,
    require_single_task: bool = True,
) -> pd.DataFrame:
    """Apply common RQ filters: baseline_mode, band_mask, task_mode."""
    filtered = df.copy()
    if "baseline_mode" in filtered.columns:
        filtered = filtered[filtered["baseline_mode"] == baseline_mode]
    if require_no_mask and "band_mask" in filtered.columns:
        filtered = filtered[filtered["band_mask"].fillna("") == ""]
    if require_single_task and "task_mode" in filtered.columns:
        filtered = filtered[filtered["task_mode"] == "single"]
    return filtered


def rq1_compression_table(
    df: pd.DataFrame, baseline_mode: str = "distill"
) -> pd.DataFrame:
    """RQ1: compression curve — mean ± std of metrics by (student_arch, label_fraction).

    Filters to *baseline_mode*, no band masking, single-task mode.
    Sorted by ascending model size (arch order), then label_fraction.

    Args:
        df: DataFrame from ``run_sweep`` or compatible format.
        baseline_mode: Baseline condition to include (default ``"distill"``).

    Returns:
        Aggregated DataFrame sorted for the compression-curve analysis.
    """
    filtered = _filter_standard(df, baseline_mode)
    result = _agg_metrics(filtered, ["student_arch", "label_fraction"])
    return _sort_arch_first(result, ["label_fraction"])


def rq2_label_fraction_table(
    df: pd.DataFrame, baseline_mode: str = "distill"
) -> pd.DataFrame:
    """RQ2: label-fraction curve — mean ± std of metrics by (student_arch, label_fraction).

    Same data as :func:`rq1_compression_table` but sorted by label_fraction first
    to highlight the effect of supervision level.

    Args:
        df: DataFrame from ``run_sweep`` or compatible format.
        baseline_mode: Baseline condition to include (default ``"distill"``).

    Returns:
        Aggregated DataFrame sorted for the label-fraction analysis.
    """
    filtered = _filter_standard(df, baseline_mode)
    result = _agg_metrics(filtered, ["student_arch", "label_fraction"])

    arch_rank = {a: i for i, a in enumerate(_ARCH_ORDER)}
    result = result.copy()
    result["_rank"] = result["student_arch"].map(arch_rank).fillna(len(_ARCH_ORDER))
    result = (
        result.sort_values(["label_fraction", "_rank"])
        .drop(columns=["_rank"])
        .reset_index(drop=True)
    )
    return result


def rq3_swir_ablation_table(
    df: pd.DataFrame, baseline_mode: str = "distill"
) -> pd.DataFrame:
    """RQ3: SWIR band ablation — mean ± std of metrics by (student_arch, band_mask).

    Compares performance with and without SWIR bands across seeds and label fractions.
    Filters to *baseline_mode* and single-task mode; keeps all band_mask values.

    Args:
        df: DataFrame from ``run_sweep`` or compatible format.
        baseline_mode: Baseline condition to include (default ``"distill"``).

    Returns:
        Aggregated DataFrame with one row per (arch, band_mask) combination.
    """
    filtered = _filter_standard(df, baseline_mode, require_no_mask=False)

    group_cols = ["student_arch"]
    if "band_mask" in filtered.columns:
        group_cols.append("band_mask")

    result = _agg_metrics(filtered, group_cols)
    extra = ["band_mask"] if "band_mask" in result.columns else []
    return _sort_arch_first(result, extra)


def rq4_multitask_table(df: pd.DataFrame) -> pd.DataFrame:
    """RQ4: multitask vs. single-task — mean ± std by (student_arch, task_mode, label_fraction).

    Filters to no band masking; aggregates over seeds and baseline modes.

    Args:
        df: DataFrame from ``run_sweep`` or compatible format.

    Returns:
        Aggregated DataFrame with one row per (arch, task_mode, label_fraction) group.
    """
    filtered = df.copy()
    if "band_mask" in filtered.columns:
        filtered = filtered[filtered["band_mask"].fillna("") == ""]

    group_cols = ["student_arch"]
    if "task_mode" in filtered.columns:
        group_cols.append("task_mode")
    group_cols.append("label_fraction")

    result = _agg_metrics(filtered, group_cols)
    extra: List[str] = []
    if "task_mode" in result.columns:
        extra.append("task_mode")
    extra.append("label_fraction")
    return _sort_arch_first(result, extra)


def plot_compression_curve(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    baseline_mode: str = "distill",
) -> None:
    """Plot accuracy vs. n_params (RQ1 compression curve), one line per label_fraction.

    Args:
        df: DataFrame from ``run_sweep`` or compatible format.
        output_path: Destination image path (PNG or PDF; format inferred from suffix).
        baseline_mode: Baseline condition to include (default ``"distill"``).
    """
    output_path = Path(output_path)
    table = rq1_compression_table(df, baseline_mode=baseline_mode)

    fig, ax = plt.subplots(figsize=(7, 4))

    for lf, grp in table.groupby("label_fraction", sort=True):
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
    ax.set_title("RQ1: Compression curve")
    ax.legend(title="Label fraction", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_label_fraction_curve(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    baseline_mode: str = "distill",
) -> None:
    """Plot accuracy vs. label_fraction (RQ2), one line per student architecture.

    Args:
        df: DataFrame from ``run_sweep`` or compatible format.
        output_path: Destination image path (PNG or PDF; format inferred from suffix).
        baseline_mode: Baseline condition to include (default ``"distill"``).
    """
    output_path = Path(output_path)
    table = rq2_label_fraction_table(df, baseline_mode=baseline_mode)

    fig, ax = plt.subplots(figsize=(7, 4))

    arch_order = [a for a in _ARCH_ORDER if a in table["student_arch"].unique()]
    for arch in arch_order:
        grp = table[table["student_arch"] == arch].sort_values("label_fraction")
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
    ax.set_title("RQ2: Label-fraction curve")
    ax.legend(title="Architecture", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
