"""Tests for tinygfm.eval.metrics.

All inference tests require torch; pure-numpy metric tests always run.

Structure
---------
- TestConfusionMatrix   — shape, dtype, known values, shape mismatch error
- TestAccuracy          — perfect / zero / partial / empty
- TestF1Macro           — perfect / partial / single-class / empty
- TestCohenKappa        — perfect / chance / empty / negative
- TestEvaluate          — end-to-end with TinyCNN + synthetic DataLoader
                          including unlabeled skip and all-unlabeled loader
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tinygfm.eval.metrics import (
    accuracy,
    cohen_kappa,
    confusion_matrix,
    f1_macro,
)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch required")

if _HAS_TORCH:
    from tinygfm.eval.metrics import evaluate
    from tinygfm.models.student import TinyCNN


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IN_CH = 3
_PATCH = 16
_CLASSES = 3
_BASE_CH = 4


def _make_tiny(n_classes: int = _CLASSES) -> "TinyCNN":
    return TinyCNN(in_channels=_IN_CH, num_classes=n_classes, base_channels=_BASE_CH)


def _make_loader(n: int = 12, batch: int = 4, n_classes: int = _CLASSES) -> "DataLoader":
    """Balanced loader: labels cycle through 0..n_classes-1."""
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.tensor([i % n_classes for i in range(n)], dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=False)


def _make_mixed_loader(n: int = 12, batch: int = 4) -> "DataLoader":
    """Half labeled (0/1 alternating), half unlabeled (label=-1)."""
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.tensor(
        [i % 2 if i < n // 2 else -1 for i in range(n)], dtype=torch.long
    )
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=False)


def _make_all_unlabeled_loader(n: int = 8, batch: int = 4) -> "DataLoader":
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.full((n,), -1, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=False)


# ---------------------------------------------------------------------------
# TestConfusionMatrix
# ---------------------------------------------------------------------------

class TestConfusionMatrix:

    def test_shape(self):
        cm = confusion_matrix([0, 1, 2], [0, 1, 2], num_classes=3)
        assert cm.shape == (3, 3)

    def test_dtype_int(self):
        cm = confusion_matrix([0, 1], [1, 0], num_classes=2)
        assert np.issubdtype(cm.dtype, np.integer)

    def test_perfect_predictions(self):
        y = [0, 1, 2, 0, 1, 2]
        cm = confusion_matrix(y, y, num_classes=3)
        np.testing.assert_array_equal(cm, np.eye(3, dtype=np.int64) * 2)

    def test_all_wrong_binary(self):
        cm = confusion_matrix([0, 0, 1, 1], [1, 1, 0, 0], num_classes=2)
        # All off-diagonal
        assert cm[0, 0] == 0
        assert cm[1, 1] == 0
        assert cm[0, 1] == 2
        assert cm[1, 0] == 2

    def test_counts_sum_to_n(self):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 4, size=50)
        y_pred = rng.integers(0, 4, size=50)
        cm = confusion_matrix(y_true, y_pred, num_classes=4)
        assert cm.sum() == 50

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix([0, 1, 2], [0, 1], num_classes=3)


# ---------------------------------------------------------------------------
# TestAccuracy
# ---------------------------------------------------------------------------

class TestAccuracy:

    def test_perfect(self):
        assert accuracy([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)

    def test_all_wrong(self):
        assert accuracy([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(0.0)

    def test_partial(self):
        # 3 out of 4 correct
        result = accuracy([0, 1, 1, 0], [0, 1, 0, 0])
        assert result == pytest.approx(0.75)

    def test_empty_returns_zero(self):
        assert accuracy([], []) == pytest.approx(0.0)

    def test_single_sample_correct(self):
        assert accuracy([2], [2]) == pytest.approx(1.0)

    def test_single_sample_wrong(self):
        assert accuracy([2], [0]) == pytest.approx(0.0)

    def test_result_in_range(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 5, 100)
        p = rng.integers(0, 5, 100)
        acc = accuracy(y, p)
        assert 0.0 <= acc <= 1.0


# ---------------------------------------------------------------------------
# TestF1Macro
# ---------------------------------------------------------------------------

class TestF1Macro:

    def test_perfect(self):
        assert f1_macro([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)

    def test_all_wrong_binary(self):
        # Predicted everything backwards → F1 for each class = 0
        assert f1_macro([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(0.0)

    def test_partial_binary(self):
        # y_true=[0,0,1,1], y_pred=[0,1,1,1]
        # class 0: TP=1 FP=0 FN=1 → F1=2/3
        # class 1: TP=2 FP=1 FN=0 → F1=4/5
        result = f1_macro([0, 0, 1, 1], [0, 1, 1, 1])
        expected = (2 / 3 + 4 / 5) / 2
        assert result == pytest.approx(expected, rel=1e-5)

    def test_empty_returns_zero(self):
        assert f1_macro([], []) == pytest.approx(0.0)

    def test_single_class_perfect(self):
        assert f1_macro([0, 0, 0], [0, 0, 0]) == pytest.approx(1.0)

    def test_result_in_range(self):
        rng = np.random.default_rng(13)
        y = rng.integers(0, 4, 80)
        p = rng.integers(0, 4, 80)
        assert 0.0 <= f1_macro(y, p) <= 1.0


# ---------------------------------------------------------------------------
# TestCohenKappa
# ---------------------------------------------------------------------------

class TestCohenKappa:

    def test_perfect_agreement(self):
        assert cohen_kappa([0, 1, 2, 0, 1], [0, 1, 2, 0, 1]) == pytest.approx(1.0)

    def test_empty_returns_zero(self):
        assert cohen_kappa([], []) == pytest.approx(0.0)

    def test_kappa_leq_1(self):
        rng = np.random.default_rng(99)
        y = rng.integers(0, 3, 60)
        p = rng.integers(0, 3, 60)
        assert cohen_kappa(y, p) <= 1.0 + 1e-9

    def test_random_uniform_near_zero(self):
        # With large balanced random predictions, kappa should be near 0
        rng = np.random.default_rng(0)
        y = rng.integers(0, 4, 2000)
        p = rng.integers(0, 4, 2000)
        assert abs(cohen_kappa(y, p)) < 0.1

    def test_worse_than_chance_negative(self):
        # Systematically wrong → kappa < 0
        y = [0] * 50 + [1] * 50
        p = [1] * 50 + [0] * 50
        assert cohen_kappa(y, p) < 0.0

    def test_binary_perfect(self):
        y = [0, 1, 0, 1, 0, 1]
        assert cohen_kappa(y, y) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestEvaluate  (requires torch)
# ---------------------------------------------------------------------------

@needs_torch
class TestEvaluate:

    def test_returns_expected_keys(self):
        model = _make_tiny()
        loader = _make_loader()
        result = evaluate(model, loader, device="cpu")
        assert set(result.keys()) == {
            "accuracy", "f1_macro", "cohen_kappa", "confusion_matrix", "n_samples"
        }

    def test_accuracy_in_range(self):
        model = _make_tiny()
        loader = _make_loader()
        result = evaluate(model, loader, device="cpu")
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_f1_in_range(self):
        model = _make_tiny()
        loader = _make_loader()
        result = evaluate(model, loader, device="cpu")
        assert 0.0 <= result["f1_macro"] <= 1.0

    def test_kappa_finite(self):
        model = _make_tiny()
        loader = _make_loader()
        result = evaluate(model, loader, device="cpu")
        assert math.isfinite(result["cohen_kappa"])

    def test_confusion_matrix_shape(self):
        model = _make_tiny(n_classes=_CLASSES)
        loader = _make_loader(n_classes=_CLASSES)
        result = evaluate(model, loader, device="cpu")
        assert result["confusion_matrix"].shape == (_CLASSES, _CLASSES)

    def test_confusion_matrix_sums_to_n_samples(self):
        model = _make_tiny()
        loader = _make_loader(n=12)
        result = evaluate(model, loader, device="cpu")
        assert result["confusion_matrix"].sum() == result["n_samples"]

    def test_n_samples_counts_only_labeled(self):
        model = _make_tiny(n_classes=2)
        loader = _make_mixed_loader(n=12)
        result = evaluate(model, loader, device="cpu")
        # Half of 12 are labeled
        assert result["n_samples"] == 6

    def test_unlabeled_skip_does_not_raise(self):
        model = _make_tiny(n_classes=2)
        loader = _make_mixed_loader(n=8)
        result = evaluate(model, loader, device="cpu")
        assert result["n_samples"] == 4

    def test_all_unlabeled_returns_zero_metrics(self):
        model = _make_tiny(n_classes=_CLASSES)
        loader = _make_all_unlabeled_loader()
        result = evaluate(model, loader, device="cpu")
        assert result["n_samples"] == 0
        assert result["accuracy"] == pytest.approx(0.0)
        assert result["f1_macro"] == pytest.approx(0.0)

    def test_perfect_model_accuracy_one(self):
        """A model whose output always matches the label scores 1.0 accuracy."""
        n_classes = 2

        class _PerfectModel(nn.Module):
            def forward(self, x):
                # Always predict class 0
                b = x.shape[0]
                out = torch.zeros(b, n_classes)
                out[:, 0] = 10.0  # strong logit for class 0
                return out

        loader = DataLoader(
            TensorDataset(
                torch.randn(8, _IN_CH, _PATCH, _PATCH),
                torch.zeros(8, dtype=torch.long),  # all label=0
            ),
            batch_size=4,
        )
        result = evaluate(_PerfectModel(), loader, device="cpu")
        assert result["accuracy"] == pytest.approx(1.0)
        assert result["f1_macro"] == pytest.approx(1.0)
        assert result["cohen_kappa"] == pytest.approx(1.0)

    def test_model_stays_in_eval_mode(self):
        model = _make_tiny()
        model.train()
        loader = _make_loader()
        evaluate(model, loader, device="cpu")
        assert not model.training
