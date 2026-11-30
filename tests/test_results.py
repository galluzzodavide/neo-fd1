"""Tests for tinygfm.results.aggregator.

Structure
---------
- TestLoadResults    — CSV loading, dtype casting, error handling
- TestSummaryTable   — aggregation correctness
- TestPlots          — plot files are created without errors
"""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from tinygfm.results.aggregator import (
    load_results,
    plot_compression_curve,
    plot_label_fraction_curve,
    summary_table,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COLUMNS = [
    "student_arch",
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
    "stopped_early",
]


def _make_csv(rows: list[dict], tmp_path: Path) -> Path:
    """Write rows to a CSV in tmp_path and return the file path."""
    csv_path = tmp_path / "results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def _sample_rows() -> list[dict]:
    """Return a minimal synthetic sweep result (3 archs × 2 label_fractions × 2 seeds)."""
    archs = ["tiny_cnn", "micro_cnn", "nano_cnn"]
    lfs = [0.25, 1.0]
    seeds = [1, 2]
    n_params_map = {"tiny_cnn": 11010, "micro_cnn": 23826, "nano_cnn": 101922}
    rows = []
    for arch in archs:
        for lf in lfs:
            for seed in seeds:
                rows.append({
                    "student_arch": arch,
                    "label_fraction": lf,
                    "seed": seed,
                    "n_params": n_params_map[arch],
                    "accuracy": 0.8 + seed * 0.01,
                    "f1_macro": 0.75 + seed * 0.01,
                    "cohen_kappa": 0.6,
                    "n_samples": 16,
                    "best_epoch": 3,
                    "val_loss": 0.4,
                    "distill_loss": 1.1,
                    "stopped_early": False,
                })
    return rows


# ---------------------------------------------------------------------------
# TestLoadResults
# ---------------------------------------------------------------------------

class TestLoadResults:
    def test_returns_dataframe(self, tmp_path: Path) -> None:
        csv_path = _make_csv(_sample_rows(), tmp_path)
        df = load_results(csv_path)
        assert isinstance(df, pd.DataFrame)

    def test_expected_columns_present(self, tmp_path: Path) -> None:
        csv_path = _make_csv(_sample_rows(), tmp_path)
        df = load_results(csv_path)
        for col in ("student_arch", "label_fraction", "accuracy", "f1_macro", "n_params"):
            assert col in df.columns, f"Missing column: {col}"

    def test_numeric_dtypes(self, tmp_path: Path) -> None:
        csv_path = _make_csv(_sample_rows(), tmp_path)
        df = load_results(csv_path)
        for col in ("accuracy", "f1_macro", "n_params", "label_fraction"):
            assert pd.api.types.is_numeric_dtype(df[col]), (
                f"Column {col} should be numeric, got {df[col].dtype}"
            )

    def test_stopped_early_is_bool(self, tmp_path: Path) -> None:
        csv_path = _make_csv(_sample_rows(), tmp_path)
        df = load_results(csv_path)
        assert df["stopped_early"].dtype == object or pd.api.types.is_bool_dtype(
            df["stopped_early"]
        ), "stopped_early should be bool-like"
        # All values should be True or False (not NaN)
        assert df["stopped_early"].notna().all()

    def test_file_not_found_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_results(tmp_path / "nonexistent.csv")

    def test_missing_columns_raises(self, tmp_path: Path) -> None:
        # Write a CSV without the 'accuracy' column.
        minimal_cols = [c for c in _COLUMNS if c != "accuracy"]
        csv_path = tmp_path / "bad.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=minimal_cols)
            writer.writeheader()
            writer.writerow({c: 0 for c in minimal_cols})
        with pytest.raises(ValueError, match="accuracy"):
            load_results(csv_path)

    def test_row_count(self, tmp_path: Path) -> None:
        rows = _sample_rows()
        csv_path = _make_csv(rows, tmp_path)
        df = load_results(csv_path)
        assert len(df) == len(rows)


# ---------------------------------------------------------------------------
# TestSummaryTable
# ---------------------------------------------------------------------------

class TestSummaryTable:
    def _df(self, tmp_path: Path) -> pd.DataFrame:
        csv_path = _make_csv(_sample_rows(), tmp_path)
        return load_results(csv_path)

    def test_returns_dataframe(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        result = summary_table(df)
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        result = summary_table(df)
        for col in ("accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std",
                    "n_params_mean", "n_runs"):
            assert col in result.columns, f"Missing column: {col}"

    def test_group_count(self, tmp_path: Path) -> None:
        # 3 archs × 2 label_fractions = 6 rows in summary
        df = self._df(tmp_path)
        result = summary_table(df)
        assert len(result) == 6

    def test_n_runs_is_two(self, tmp_path: Path) -> None:
        # Each (arch, lf) has 2 seeds
        df = self._df(tmp_path)
        result = summary_table(df)
        assert (result["n_runs"] == 2).all()

    def test_accuracy_mean_value(self, tmp_path: Path) -> None:
        # seeds=[1,2] → accuracy = 0.81 and 0.82 → mean = 0.815
        df = self._df(tmp_path)
        result = summary_table(df)
        tiny_lf1 = result[
            (result["student_arch"] == "tiny_cnn") & (result["label_fraction"] == 1.0)
        ]
        assert not tiny_lf1.empty
        assert abs(tiny_lf1.iloc[0]["accuracy_mean"] - 0.815) < 1e-6

    def test_std_nonnegative(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        result = summary_table(df)
        assert (result["accuracy_std"] >= 0).all()
        assert (result["f1_macro_std"] >= 0).all()

    def test_single_seed_std_is_zero(self, tmp_path: Path) -> None:
        # With a single seed per group, std should be 0 (filled NaN).
        rows = [r for r in _sample_rows() if r["seed"] == 1]
        df_single = pd.DataFrame(rows)
        # Cast dtypes manually for summary_table
        for col in ("accuracy", "f1_macro", "n_params", "label_fraction"):
            df_single[col] = pd.to_numeric(df_single[col])
        result = summary_table(df_single)
        assert (result["accuracy_std"] == 0.0).all()


# ---------------------------------------------------------------------------
# TestPlots
# ---------------------------------------------------------------------------

class TestPlots:
    def _df(self, tmp_path: Path) -> pd.DataFrame:
        csv_path = _make_csv(_sample_rows(), tmp_path)
        return load_results(csv_path)

    def test_compression_curve_creates_file(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        out = tmp_path / "plots" / "compression.png"
        plot_compression_curve(df, out)
        assert out.exists(), "compression curve PNG not created"
        assert out.stat().st_size > 0

    def test_label_fraction_curve_creates_file(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        out = tmp_path / "plots" / "label_fraction.png"
        plot_label_fraction_curve(df, out)
        assert out.exists(), "label-fraction curve PNG not created"
        assert out.stat().st_size > 0

    def test_compression_curve_pdf(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        out = tmp_path / "compression.pdf"
        plot_compression_curve(df, out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_label_fraction_curve_creates_parent_dir(self, tmp_path: Path) -> None:
        df = self._df(tmp_path)
        out = tmp_path / "deep" / "nested" / "lf.png"
        plot_label_fraction_curve(df, out)
        assert out.exists()

    def test_compression_curve_single_arch(self, tmp_path: Path) -> None:
        # Should work even when only one architecture is present.
        rows = [r for r in _sample_rows() if r["student_arch"] == "tiny_cnn"]
        df = pd.DataFrame(rows)
        for col in ("accuracy", "f1_macro", "n_params", "label_fraction"):
            df[col] = pd.to_numeric(df[col])
        df["stopped_early"] = False
        out = tmp_path / "single_arch.png"
        plot_compression_curve(df, out)
        assert out.exists()
