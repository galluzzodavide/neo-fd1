"""Tests for tinygfm.eval.domain.

Covers:
- maximum_mean_discrepancy: identical ≈ 0, distant > close, linear kernel, errors
- expected_calibration_error: perfect ≈ 0, random > 0, 1-D binary, range, n_bins
- corruption_accuracy: clean key, expected keys, unit interval, identity check,
                       empty corruptions, unlabeled skip (torch required)
"""

from __future__ import annotations

import numpy as np
import pytest

from tinygfm.eval.domain import (
    expected_calibration_error,
    maximum_mean_discrepancy,
    corruption_accuracy,
)


# ---------------------------------------------------------------------------
# MMD tests
# ---------------------------------------------------------------------------

class TestMaximumMeanDiscrepancy:
    """Tests for maximum_mean_discrepancy."""

    def test_identical_distributions_near_zero(self):
        """MMD between two independent same-distribution samples should be ≈ 0."""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((300, 16)).astype(np.float64)
        Y = rng.standard_normal((300, 16)).astype(np.float64)
        mmd = maximum_mean_discrepancy(X, Y, kernel="rbf")
        # Unbiased estimator has finite-sample noise; tolerance 0.05 is generous
        assert abs(mmd) < 0.05, f"MMD between same-distribution samples = {mmd:.6f}"

    def test_same_array_copy_small_magnitude(self):
        """MMD(X, copy(X)): unbiased estimator is small in magnitude.

        With identical arrays the U-statistic estimator is systematically
        slightly negative (the diagonal self-similarity is excluded from XX/YY
        but included in XY).  We verify |MMD| is small, not that it is exactly 0.
        """
        rng = np.random.default_rng(0)
        X = rng.standard_normal((80, 8)).astype(np.float64)
        mmd = maximum_mean_discrepancy(X, X.copy(), kernel="rbf")
        assert abs(mmd) < 0.1, f"MMD(X, X_copy) = {mmd:.8f}"

    def test_distant_distributions_larger_than_close(self):
        """MMD between distributions separated by 5σ >> MMD between N(0,1) samples."""
        rng = np.random.default_rng(7)
        X = rng.standard_normal((200, 8)).astype(np.float64)
        Y_close = rng.standard_normal((200, 8)).astype(np.float64)
        Y_far = rng.standard_normal((200, 8)).astype(np.float64) + 5.0
        mmd_close = maximum_mean_discrepancy(X, Y_close, kernel="rbf")
        mmd_far = maximum_mean_discrepancy(X, Y_far, kernel="rbf")
        assert mmd_far > mmd_close, (
            f"Expected MMD(far)={mmd_far:.4f} > MMD(close)={mmd_close:.4f}"
        )

    def test_linear_kernel_returns_finite(self):
        """linear kernel returns a finite float without error."""
        rng = np.random.default_rng(1)
        X = rng.standard_normal((40, 6)).astype(np.float64)
        Y = rng.standard_normal((40, 6)).astype(np.float64)
        mmd = maximum_mean_discrepancy(X, Y, kernel="linear")
        assert np.isfinite(mmd)

    def test_invalid_kernel_raises(self):
        X = np.ones((10, 4), dtype=np.float64)
        with pytest.raises(ValueError, match="kernel"):
            maximum_mean_discrepancy(X, X, kernel="cosine")

    def test_mismatched_feature_dim_raises(self):
        X = np.ones((10, 4), dtype=np.float64)
        Y = np.ones((10, 8), dtype=np.float64)
        with pytest.raises(ValueError):
            maximum_mean_discrepancy(X, Y)

    def test_1d_input_raises(self):
        X = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError):
            maximum_mean_discrepancy(X, X)

    def test_custom_gamma_accepted(self):
        """Passing an explicit gamma should not raise and return a finite value."""
        rng = np.random.default_rng(5)
        X = rng.standard_normal((30, 4)).astype(np.float64)
        Y = rng.standard_normal((30, 4)).astype(np.float64)
        mmd = maximum_mean_discrepancy(X, Y, kernel="rbf", gamma=0.1)
        assert np.isfinite(mmd)


# ---------------------------------------------------------------------------
# ECE tests
# ---------------------------------------------------------------------------

class TestExpectedCalibrationError:
    """Tests for expected_calibration_error."""

    def test_perfect_predictions_near_zero(self):
        """Perfect, high-confidence predictions → ECE ≈ 0."""
        n = 200
        # All predicted as class 0, all correct, confidence = 0.95
        probs = np.zeros((n, 2), dtype=np.float64)
        probs[:, 0] = 0.95
        probs[:, 1] = 0.05
        labels = np.zeros(n, dtype=np.int64)
        ece = expected_calibration_error(probs, labels)
        assert ece < 0.06, f"ECE on perfect predictions = {ece:.4f}"

    def test_random_predictions_positive(self):
        """ECE on uniformly random predictions should be noticeably > 0."""
        rng = np.random.default_rng(99)
        n = 500
        probs = rng.dirichlet(alpha=[1.0, 1.0], size=n)
        labels = rng.integers(0, 2, size=n).astype(np.int64)
        ece = expected_calibration_error(probs, labels)
        assert ece > 0.0, f"ECE on random predictions should be > 0, got {ece}"

    def test_1d_probs_binary_near_certain(self):
        """1-D probs (binary) with near-certain correct predictions → ECE ≈ 0.

        probs=0.99 → confidence=0.99, accuracy=1.0, |acc−conf|=0.01 → ECE≈0.01.
        """
        n = 100
        probs = np.full(n, 0.99, dtype=np.float64)  # very confident class-1
        labels = np.ones(n, dtype=np.int64)           # always class 1
        ece = expected_calibration_error(probs, labels, n_bins=5)
        assert ece < 0.02, f"1-D binary near-certain ECE = {ece:.4f}"

    def test_output_in_unit_interval(self):
        """ECE must always lie in [0, 1]."""
        rng = np.random.default_rng(3)
        probs = rng.dirichlet(alpha=[1.0, 1.0, 1.0], size=200)
        labels = rng.integers(0, 3, size=200).astype(np.int64)
        ece = expected_calibration_error(probs, labels)
        assert 0.0 <= ece <= 1.0, f"ECE={ece} is outside [0, 1]"

    def test_different_n_bins_return_finite(self):
        """ECE is finite for a range of n_bins values."""
        probs = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
        labels = np.array([0, 1, 0], dtype=np.int64)
        for n_bins in [5, 10, 15, 20]:
            ece = expected_calibration_error(probs, labels, n_bins=n_bins)
            assert np.isfinite(ece), f"ECE is not finite for n_bins={n_bins}"

    def test_mismatched_lengths_raises(self):
        probs = np.ones((10, 2)) * 0.5
        labels = np.zeros(5, dtype=np.int64)
        with pytest.raises(ValueError):
            expected_calibration_error(probs, labels)

    def test_3d_probs_raises(self):
        probs = np.ones((10, 2, 3))
        labels = np.zeros(10, dtype=np.int64)
        with pytest.raises(ValueError):
            expected_calibration_error(probs, labels)


# ---------------------------------------------------------------------------
# corruption_accuracy tests (require torch)
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch", reason="torch not installed — skipping corruption_accuracy tests")


def _build_model_and_dataset(label_fraction: float = 1.0):
    """Helper: tiny TinyCNN + small SyntheticDataset."""
    from tinygfm.config import DataConfig, StudentConfig
    from tinygfm.data.synthetic import get_dataset
    from tinygfm.models.student import build_student

    data_cfg = DataConfig(
        in_channels=4,
        num_classes=2,
        num_samples_train=24,
        label_fraction=label_fraction,
    )
    student_cfg = StudentConfig(architecture="tiny_cnn", in_channels=4, num_classes=2)
    model = build_student(student_cfg).eval()
    ds = get_dataset(data_cfg, split="train")
    return model, ds


class TestCorruptionAccuracy:
    """Tests for corruption_accuracy; all require torch."""

    def test_returns_dict_with_clean_key(self):
        """Result always contains the 'clean' baseline."""
        model, ds = _build_model_and_dataset()
        results = corruption_accuracy(model, ds, corruptions=[], device="cpu")
        assert "clean" in results

    def test_empty_corruptions_only_clean(self):
        """Empty corruption list → result has exactly one key: 'clean'."""
        model, ds = _build_model_and_dataset()
        results = corruption_accuracy(model, ds, corruptions=[], device="cpu")
        assert list(results.keys()) == ["clean"]

    def test_expected_keys_present(self):
        """All corruption names appear as keys alongside 'clean'."""
        model, ds = _build_model_and_dataset()
        corruptions = [
            ("gaussian_noise", lambda x: (x + np.random.default_rng(0).normal(0, 0.05, x.shape)).astype(np.float32)),
            ("horizontal_flip", lambda x: x[:, :, ::-1].copy()),
        ]
        results = corruption_accuracy(model, ds, corruptions=corruptions, device="cpu")
        assert set(results.keys()) == {"clean", "gaussian_noise", "horizontal_flip"}

    def test_accuracy_in_unit_interval(self):
        """Every accuracy value must be in [0, 1]."""
        model, ds = _build_model_and_dataset()
        corruptions = [("zero_out", lambda x: np.zeros_like(x))]
        results = corruption_accuracy(model, ds, corruptions=corruptions, device="cpu")
        for name, acc in results.items():
            assert 0.0 <= acc <= 1.0, f"{name}: accuracy {acc} is outside [0, 1]"

    def test_identity_corruption_matches_clean(self):
        """An explicit identity transform returns the same accuracy as 'clean'."""
        model, ds = _build_model_and_dataset()
        results = corruption_accuracy(
            model, ds,
            corruptions=[("identity", lambda x: x)],
            device="cpu",
        )
        assert abs(results["clean"] - results["identity"]) < 1e-9

    def test_skips_unlabeled_samples(self):
        """Samples with label -1 are skipped; result is still a valid accuracy."""
        model, ds = _build_model_and_dataset(label_fraction=0.5)
        results = corruption_accuracy(model, ds, corruptions=[], device="cpu")
        assert 0.0 <= results["clean"] <= 1.0

    def test_returns_float_values(self):
        """All values in the returned dict are Python floats."""
        model, ds = _build_model_and_dataset()
        results = corruption_accuracy(model, ds, corruptions=[], device="cpu")
        for name, val in results.items():
            assert isinstance(val, float), f"{name}: expected float, got {type(val)}"
