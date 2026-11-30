"""Tests for tinygfm.results.analysis.

Classes
-------
TestRQ1CompressionTable   — rq1_compression_table correctness and filtering
TestRQ2LabelFractionTable — rq2_label_fraction_table sort and content
TestRQ3SwirAblationTable  — rq3_swir_ablation_table band_mask grouping
TestRQ4MultitaskTable     — rq4_multitask_table task_mode grouping
TestAnalysisPlots         — plot functions create output files
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tinygfm.results.analysis import (
    plot_compression_curve,
    plot_label_fraction_curve,
    rq1_compression_table,
    rq2_label_fraction_table,
    rq3_swir_ablation_table,
    rq4_multitask_table,
)


# ---------------------------------------------------------------------------
# Synthetic DataFrame factory
# ---------------------------------------------------------------------------

def _make_df() -> pd.DataFrame:
    """Synthetic sweep result covering all runner columns.

    Dimensions: 3 archs × 2 label_fractions × 2 seeds × 2 baseline_modes
                × 2 task_modes × 2 band_masks = 96 rows.
    """
    rows = []
    archs = ["tiny_cnn", "micro_cnn", "nano_cnn"]
    n_params_map = {"tiny_cnn": 11_010, "micro_cnn": 23_826, "nano_cnn": 101_922}
    lfs = [0.25, 1.0]
    seeds = [1, 2]
    baseline_modes = ["distill", "scratch"]
    task_modes = ["single", "multitask"]
    band_masks = ["", "11,12"]

    for arch in archs:
        for lf in lfs:
            for seed in seeds:
                for bmode in baseline_modes:
                    for tmode in task_modes:
                        for bmask in band_masks:
                            rows.append(
                                {
                                    "student_arch": arch,
                                    "in_channels": 13,
                                    "label_fraction": lf,
                                    "seed": seed,
                                    "baseline_mode": bmode,
                                    "task_mode": tmode,
                                    "band_mask": bmask,
                                    "n_params": n_params_map[arch],
                                    "accuracy": 0.80 + seed * 0.01,
                                    "f1_macro": 0.75 + seed * 0.01,
                                    "cohen_kappa": 0.60 + seed * 0.01,
                                    "n_samples": 16,
                                    "best_epoch": 3,
                                    "val_loss": 0.4,
                                    "distill_loss": 1.1,
                                    "stopped_early": False,
                                }
                            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TestRQ1CompressionTable
# ---------------------------------------------------------------------------


class TestRQ1CompressionTable:
    def test_returns_dataframe(self) -> None:
        result = rq1_compression_table(_make_df())
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self) -> None:
        result = rq1_compression_table(_make_df())
        for col in (
            "accuracy_mean",
            "accuracy_std",
            "f1_macro_mean",
            "f1_macro_std",
            "cohen_kappa_mean",
            "n_params_mean",
            "n_runs",
        ):
            assert col in result.columns, f"Missing column: {col}"

    def test_row_count(self) -> None:
        # After filtering: 3 archs × 2 lfs → 6 groups
        result = rq1_compression_table(_make_df())
        assert len(result) == 6

    def test_n_runs_per_group(self) -> None:
        # filters distill + no mask + single → 2 seeds per (arch, lf)
        result = rq1_compression_table(_make_df())
        assert (result["n_runs"] == 2).all()

    def test_accuracy_mean_value(self) -> None:
        # seeds [1, 2] → accuracy = [0.81, 0.82] → mean = 0.815
        result = rq1_compression_table(_make_df())
        row = result[
            (result["student_arch"] == "tiny_cnn") & (result["label_fraction"] == 0.25)
        ]
        assert len(row) == 1
        assert abs(row.iloc[0]["accuracy_mean"] - 0.815) < 1e-9

    def test_std_nonnegative(self) -> None:
        result = rq1_compression_table(_make_df())
        assert (result["accuracy_std"] >= 0).all()
        assert (result["f1_macro_std"] >= 0).all()

    def test_filters_baseline_mode_scratch(self) -> None:
        # With baseline_mode="scratch", only scratch rows contribute
        result = rq1_compression_table(_make_df(), baseline_mode="scratch")
        assert len(result) == 6
        assert (result["n_runs"] == 2).all()

    def test_single_seed_std_zero(self) -> None:
        df = _make_df()
        df = df[df["seed"] == 1].copy()
        result = rq1_compression_table(df)
        assert (result["accuracy_std"] == 0.0).all()


# ---------------------------------------------------------------------------
# TestRQ2LabelFractionTable
# ---------------------------------------------------------------------------


class TestRQ2LabelFractionTable:
    def test_returns_dataframe(self) -> None:
        result = rq2_label_fraction_table(_make_df())
        assert isinstance(result, pd.DataFrame)

    def test_row_count(self) -> None:
        result = rq2_label_fraction_table(_make_df())
        assert len(result) == 6

    def test_sorted_by_label_fraction_first(self) -> None:
        result = rq2_label_fraction_table(_make_df())
        lfs = result["label_fraction"].tolist()
        # First half should all be 0.25, second half 1.0
        assert all(lf == 0.25 for lf in lfs[:3])
        assert all(lf == 1.0 for lf in lfs[3:])

    def test_all_metrics_present(self) -> None:
        result = rq2_label_fraction_table(_make_df())
        for col in ("accuracy_mean", "f1_macro_mean", "cohen_kappa_mean"):
            assert col in result.columns


# ---------------------------------------------------------------------------
# TestRQ3SwirAblationTable
# ---------------------------------------------------------------------------


class TestRQ3SwirAblationTable:
    def test_returns_dataframe(self) -> None:
        result = rq3_swir_ablation_table(_make_df())
        assert isinstance(result, pd.DataFrame)

    def test_band_mask_column_present(self) -> None:
        result = rq3_swir_ablation_table(_make_df())
        assert "band_mask" in result.columns

    def test_both_masks_represented(self) -> None:
        result = rq3_swir_ablation_table(_make_df())
        masks = set(result["band_mask"].tolist())
        assert "" in masks
        assert "11,12" in masks

    def test_row_count(self) -> None:
        # 3 archs × 2 band_masks = 6 groups
        result = rq3_swir_ablation_table(_make_df())
        assert len(result) == 6

    def test_n_runs_per_group(self) -> None:
        # distill + single + 2 lfs × 2 seeds = 4 per (arch, band_mask)
        result = rq3_swir_ablation_table(_make_df())
        assert (result["n_runs"] == 4).all()


# ---------------------------------------------------------------------------
# TestRQ4MultitaskTable
# ---------------------------------------------------------------------------


class TestRQ4MultitaskTable:
    def test_returns_dataframe(self) -> None:
        result = rq4_multitask_table(_make_df())
        assert isinstance(result, pd.DataFrame)

    def test_task_mode_column_present(self) -> None:
        result = rq4_multitask_table(_make_df())
        assert "task_mode" in result.columns

    def test_both_task_modes_present(self) -> None:
        result = rq4_multitask_table(_make_df())
        modes = set(result["task_mode"].tolist())
        assert "single" in modes
        assert "multitask" in modes

    def test_row_count(self) -> None:
        # band_mask="" → 3 archs × 2 task_modes × 2 lfs = 12 groups
        result = rq4_multitask_table(_make_df())
        assert len(result) == 12

    def test_n_runs_per_group(self) -> None:
        # no filter on baseline_mode → 2 seeds × 2 baseline_modes = 4 per group
        result = rq4_multitask_table(_make_df())
        assert (result["n_runs"] == 4).all()


# ---------------------------------------------------------------------------
# TestAnalysisPlots
# ---------------------------------------------------------------------------


class TestAnalysisPlots:
    def test_compression_curve_creates_png(self, tmp_path: Path) -> None:
        out = tmp_path / "rq1.png"
        plot_compression_curve(_make_df(), out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_label_fraction_curve_creates_png(self, tmp_path: Path) -> None:
        out = tmp_path / "rq2.png"
        plot_label_fraction_curve(_make_df(), out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_compression_curve_creates_parent_dir(self, tmp_path: Path) -> None:
        out = tmp_path / "plots" / "deep" / "rq1.png"
        plot_compression_curve(_make_df(), out)
        assert out.exists()

    def test_label_fraction_curve_pdf(self, tmp_path: Path) -> None:
        out = tmp_path / "rq2.pdf"
        plot_label_fraction_curve(_make_df(), out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_compression_curve_scratch_baseline(self, tmp_path: Path) -> None:
        out = tmp_path / "rq1_scratch.png"
        plot_compression_curve(_make_df(), out, baseline_mode="scratch")
        assert out.exists()
