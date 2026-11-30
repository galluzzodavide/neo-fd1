"""Tests for tinygfm.train.unified.UnifiedTrainer.

All tests are skipped when torch is absent.  Only synthetic random tensors
are used — no real dataset, no network download.

Structure
---------
- TestUnifiedTrainerInit       — mode stored, invalid mode raises ValueError
- TestUnifiedTrainerSupervised — dispatches to supervised fit, returns val_acc
- TestUnifiedTrainerDistill    — dispatches to distill_fit, no val_acc
- TestUnifiedTrainerMissingArgs — missing distill kwargs raise ValueError
"""

from __future__ import annotations

import math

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
    from tinygfm.train.unified import UnifiedTrainer
    from tinygfm.models.student import TinyCNN
    from tinygfm.config import TrainConfig, DistillConfig
    from tinygfm.distill.losses import ProjectorMLP


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_IN_CH = 3
_PATCH = 16
_CLASSES = 2
_BASE_CH = 4             # TinyCNN feature dim = 4 * _BASE_CH = 16
_TEACHER_DIM = 16        # must equal 4 * _BASE_CH so MSE loss is well-formed


# ---------------------------------------------------------------------------
# Minimal duck-typed teacher (no timm, no download)
# ---------------------------------------------------------------------------

class _FakeTeacher:
    """Returns zero-filled (B, _TEACHER_DIM) tensors; no real model needed."""

    def encode(self, x: "torch.Tensor") -> "torch.Tensor":
        return torch.zeros(x.shape[0], _TEACHER_DIM)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _make_loader(n: int = 16, batch: int = 4) -> "DataLoader":
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.zeros(n, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch)


def _make_student() -> "TinyCNN":
    return TinyCNN(in_channels=_IN_CH, num_classes=_CLASSES, base_channels=_BASE_CH)


def _make_projector() -> "ProjectorMLP":
    return ProjectorMLP(in_dim=4 * _BASE_CH, out_dim=_TEACHER_DIM)


def _make_cfg(**kwargs) -> "TrainConfig":
    defaults = dict(
        epochs=2, lr=1e-3, scheduler="none",
        grad_clip=0.0, device="cpu", patience=10,
    )
    defaults.update(kwargs)
    return TrainConfig(**defaults)


def _make_cfg_distill(**kwargs) -> "DistillConfig":
    defaults = dict(loss_type="feature_mse")
    defaults.update(kwargs)
    return DistillConfig(**defaults)


# ---------------------------------------------------------------------------
# TestUnifiedTrainerInit
# ---------------------------------------------------------------------------

@needs_torch
class TestUnifiedTrainerInit:
    def test_supervised_mode_stored(self):
        trainer = UnifiedTrainer("supervised")
        assert trainer.mode == "supervised"

    def test_distill_mode_stored(self):
        trainer = UnifiedTrainer("distill")
        assert trainer.mode == "distill"

    def test_invalid_mode_raises_valueerror(self):
        with pytest.raises(ValueError, match="mode"):
            UnifiedTrainer("foo")

    def test_repr_contains_mode(self):
        r = repr(UnifiedTrainer("supervised"))
        assert "supervised" in r

    def test_repr_distill_contains_mode(self):
        r = repr(UnifiedTrainer("distill"))
        assert "distill" in r


# ---------------------------------------------------------------------------
# TestUnifiedTrainerSupervised
# ---------------------------------------------------------------------------

@needs_torch
class TestUnifiedTrainerSupervised:
    def test_returns_val_acc(self):
        """Supervised path must include val_acc (distill does not)."""
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg())
        assert "val_acc" in hist

    def test_returns_common_keys(self):
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg())
        for key in ("train_loss", "val_loss", "best_epoch", "stopped_early"):
            assert key in hist

    def test_2_epochs_list_lengths(self):
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg(epochs=2))
        assert len(hist["train_loss"]) == 2
        assert len(hist["val_loss"]) == 2
        assert len(hist["val_acc"]) == 2

    def test_no_distill_kwargs_needed(self):
        """Supervised fit must complete with no teacher/projector/cfg_distill."""
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg())
        assert isinstance(hist, dict)

    def test_train_loss_finite(self):
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg())
        assert all(math.isfinite(v) for v in hist["train_loss"])

    def test_val_acc_in_range(self):
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg())
        assert all(0.0 <= a <= 1.0 for a in hist["val_acc"])

    def test_best_epoch_valid_index(self):
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert 0 <= hist["best_epoch"] < 3

    def test_stopped_early_is_bool(self):
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(_make_student(), _make_loader(), _make_loader(), _make_cfg())
        assert isinstance(hist["stopped_early"], bool)


# ---------------------------------------------------------------------------
# TestUnifiedTrainerDistill
# ---------------------------------------------------------------------------

@needs_torch
class TestUnifiedTrainerDistill:
    def test_returns_common_keys(self):
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        for key in ("train_loss", "val_loss", "best_epoch", "stopped_early"):
            assert key in hist

    def test_no_val_acc_in_distill_result(self):
        """Distillation path must NOT include val_acc (supervised-only key)."""
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        assert "val_acc" not in hist

    def test_2_epochs_list_lengths(self):
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(epochs=2),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        assert len(hist["train_loss"]) == 2
        assert len(hist["val_loss"]) == 2

    def test_train_loss_finite(self):
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        assert all(math.isfinite(v) for v in hist["train_loss"])

    def test_best_epoch_valid_index(self):
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(epochs=2),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        assert 0 <= hist["best_epoch"] < 2

    def test_stopped_early_is_bool(self):
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        assert isinstance(hist["stopped_early"], bool)

    def test_teacher_head_none_accepted(self):
        """teacher_head=None must not raise for feature-only loss types."""
        trainer = UnifiedTrainer("distill")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(loss_type="feature_cosine"),
            teacher_head=None,
        )
        assert "train_loss" in hist


# ---------------------------------------------------------------------------
# TestUnifiedTrainerMissingArgs
# ---------------------------------------------------------------------------

@needs_torch
class TestUnifiedTrainerMissingArgs:
    def test_missing_teacher_raises_valueerror(self):
        trainer = UnifiedTrainer("distill")
        with pytest.raises(ValueError, match="teacher"):
            trainer.fit(
                _make_student(), _make_loader(), _make_loader(), _make_cfg(),
                projector=_make_projector(),
                cfg_distill=_make_cfg_distill(),
            )

    def test_missing_projector_raises_valueerror(self):
        trainer = UnifiedTrainer("distill")
        with pytest.raises(ValueError, match="projector"):
            trainer.fit(
                _make_student(), _make_loader(), _make_loader(), _make_cfg(),
                teacher=_FakeTeacher(),
                cfg_distill=_make_cfg_distill(),
            )

    def test_missing_cfg_distill_raises_valueerror(self):
        trainer = UnifiedTrainer("distill")
        with pytest.raises(ValueError, match="cfg_distill"):
            trainer.fit(
                _make_student(), _make_loader(), _make_loader(), _make_cfg(),
                teacher=_FakeTeacher(),
                projector=_make_projector(),
            )

    def test_supervised_mode_ignores_extra_distill_kwargs(self):
        """Supervised mode must not fail even if distill kwargs are passed."""
        trainer = UnifiedTrainer("supervised")
        hist = trainer.fit(
            _make_student(), _make_loader(), _make_loader(), _make_cfg(),
            teacher=_FakeTeacher(),
            projector=_make_projector(),
            cfg_distill=_make_cfg_distill(),
        )
        assert "val_acc" in hist
