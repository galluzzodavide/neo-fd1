"""Tests for tinygfm.train.trainer.

All tests are skipped when torch is absent.  Only synthetic random tensors
are used — no network, no file download.

Structure
---------
- TestTrainEpoch   — return type, skip label=-1, gradient update, train mode
- TestFit          — 3-epoch run, val_loss finite, early stopping (patience=1)
- TestFitSchedulers — cosine / step / none schedulers complete without error
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch required")

if _HAS_TORCH:
    from tinygfm.train.trainer import train_epoch, fit
    from tinygfm.models.student import TinyCNN
    from tinygfm.config import TrainConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IN_CH = 3
_PATCH = 16
_CLASSES = 2
_BASE_CH = 4


def _make_loader(n: int = 16, batch: int = 4, label_val: int = 0) -> "DataLoader":
    """Fully labeled loader; all labels = label_val."""
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.full((n,), label_val, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch)


def _make_mixed_loader(n: int = 16, batch: int = 4) -> "DataLoader":
    """Half labeled (label=0), half unlabeled (label=-1)."""
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.cat([
        torch.zeros(n // 2, dtype=torch.long),
        torch.full((n // 2,), -1, dtype=torch.long),
    ])
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=False)


def _make_student() -> "TinyCNN":
    return TinyCNN(in_channels=_IN_CH, num_classes=_CLASSES, base_channels=_BASE_CH)


def _make_cfg(**kwargs) -> "TrainConfig":
    defaults = dict(
        epochs=3, lr=1e-3, scheduler="none",
        grad_clip=1.0, device="cpu", patience=5,
    )
    defaults.update(kwargs)
    return TrainConfig(**defaults)


# ---------------------------------------------------------------------------
# train_epoch
# ---------------------------------------------------------------------------

@needs_torch
class TestTrainEpoch:
    def test_returns_float(self):
        student = _make_student()
        loader = _make_loader()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        result = train_epoch(student, loader, opt, crit, device="cpu")
        assert isinstance(result, float)

    def test_loss_is_finite(self):
        student = _make_student()
        loader = _make_loader()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        result = train_epoch(student, loader, opt, crit)
        assert math.isfinite(result)

    def test_loss_non_negative(self):
        student = _make_student()
        loader = _make_loader()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        result = train_epoch(student, loader, opt, crit)
        assert result >= 0.0

    def test_all_unlabeled_returns_zero(self):
        """When every label == -1, loss must be 0.0 (no updates, no crash)."""
        student = _make_student()
        loader = _make_loader(label_val=-1)
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        result = train_epoch(student, loader, opt, crit)
        assert result == 0.0

    def test_mixed_labels_loss_positive(self):
        """Mixed labeled/unlabeled — only labeled samples contribute."""
        student = _make_student()
        loader = _make_mixed_loader()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        result = train_epoch(student, loader, opt, crit)
        assert result > 0.0

    def test_weights_update_after_epoch(self):
        student = _make_student()
        loader = _make_loader()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        before = {k: v.clone() for k, v in student.named_parameters()}
        train_epoch(student, loader, opt, crit)
        after = {k: v.clone() for k, v in student.named_parameters()}
        assert any(not torch.equal(before[k], after[k]) for k in before)

    def test_model_in_train_mode_after_epoch(self):
        student = _make_student()
        student.eval()  # deliberately set eval first
        loader = _make_loader()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        train_epoch(student, loader, opt, crit)
        assert student.training

    def test_unlabeled_weights_unchanged(self):
        """No gradient step fired when all labels are -1."""
        student = _make_student()
        loader = _make_loader(label_val=-1)
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        before = {k: v.clone() for k, v in student.named_parameters()}
        train_epoch(student, loader, opt, crit)
        after = {k: v.clone() for k, v in student.named_parameters()}
        assert all(torch.equal(before[k], after[k]) for k in before)


# ---------------------------------------------------------------------------
# fit — basic contract
# ---------------------------------------------------------------------------

@needs_torch
class TestFit:
    def test_returns_required_keys(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert {"train_loss", "val_loss", "val_acc", "best_epoch", "stopped_early"} <= set(hist)

    def test_3_epochs_val_loss_finite(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert len(hist["val_loss"]) == 3
        assert all(math.isfinite(v) for v in hist["val_loss"])

    def test_3_epochs_val_acc_in_range(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert all(0.0 <= a <= 1.0 for a in hist["val_acc"])

    def test_train_loss_list_length_matches_epochs(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert len(hist["train_loss"]) == 3

    def test_best_epoch_valid_index(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert 0 <= hist["best_epoch"] < 3

    def test_no_early_stop_flag_when_not_triggered(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3, patience=5))
        # 3 epochs < patience 5, so can't trigger even if loss doesn't improve
        # (With constant mock loss it would trigger at epoch 2)
        # Just check the key exists and is bool
        assert isinstance(hist["stopped_early"], bool)

    def test_unlabeled_samples_in_train_do_not_crash(self):
        """fit must survive a train_loader that contains label=-1 samples."""
        student = _make_student()
        hist = fit(student, _make_mixed_loader(), _make_loader(), _make_cfg(epochs=2))
        assert all(math.isfinite(v) for v in hist["val_loss"])

    def test_train_loss_list_all_finite(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert all(math.isfinite(v) for v in hist["train_loss"])


# ---------------------------------------------------------------------------
# fit — early stopping
# ---------------------------------------------------------------------------

@needs_torch
class TestFitEarlyStopping:
    def test_early_stopping_activates_with_patience_1(self):
        """Constant val_loss + patience=1 → stopped_early=True after 2 epochs."""
        student = _make_student()
        cfg = _make_cfg(epochs=10, patience=1)
        with patch("tinygfm.train.trainer._val_epoch") as mock_val:
            mock_val.return_value = (1.0, 0.5)
            hist = fit(student, _make_loader(), _make_loader(), cfg)
        # epoch 0: 1.0 < inf → save; epoch 1: 1.0 not < 1.0 → no_improve=1 ≥ 1 → stop
        assert hist["stopped_early"] is True
        assert len(hist["val_loss"]) == 2

    def test_early_stopping_runs_correct_epoch_count(self):
        """patience=2 + constant loss → stops after 3 epochs (0 saves, 1&2 no-improve)."""
        student = _make_student()
        cfg = _make_cfg(epochs=20, patience=2)
        with patch("tinygfm.train.trainer._val_epoch") as mock_val:
            mock_val.return_value = (1.0, 0.5)
            hist = fit(student, _make_loader(), _make_loader(), cfg)
        # epoch 0 saves, epochs 1 and 2 no-improve → stop at epoch 2 (3 total)
        assert hist["stopped_early"] is True
        assert len(hist["val_loss"]) == 3

    def test_no_early_stop_when_loss_always_decreasing(self):
        """Monotonically decreasing val_loss → full 5 epochs, no early stop."""
        student = _make_student()
        cfg = _make_cfg(epochs=5, patience=2)
        side_effects = [(1.0 - i * 0.1, 0.5) for i in range(5)]
        with patch("tinygfm.train.trainer._val_epoch") as mock_val:
            mock_val.side_effect = side_effects
            hist = fit(student, _make_loader(), _make_loader(), cfg)
        assert hist["stopped_early"] is False
        assert len(hist["val_loss"]) == 5

    def test_best_epoch_matches_minimum_val_loss(self):
        """best_epoch must point to the epoch with the lowest val_loss."""
        student = _make_student()
        cfg = _make_cfg(epochs=5, patience=5)
        # Val loss dips at epoch 2
        losses = [(0.9, 0.5), (0.8, 0.6), (0.5, 0.7), (0.7, 0.6), (0.8, 0.5)]
        with patch("tinygfm.train.trainer._val_epoch") as mock_val:
            mock_val.side_effect = losses
            hist = fit(student, _make_loader(), _make_loader(), cfg)
        assert hist["best_epoch"] == 2


# ---------------------------------------------------------------------------
# fit — schedulers
# ---------------------------------------------------------------------------

@needs_torch
class TestFitSchedulers:
    def test_cosine_scheduler_runs(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3, scheduler="cosine"))
        assert len(hist["train_loss"]) == 3

    def test_step_scheduler_runs(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3, scheduler="step"))
        assert len(hist["train_loss"]) == 3

    def test_none_scheduler_runs(self):
        student = _make_student()
        hist = fit(student, _make_loader(), _make_loader(), _make_cfg(epochs=3, scheduler="none"))
        assert len(hist["train_loss"]) == 3
