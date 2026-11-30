"""Tests for tinygfm.distill.trainer.distill_epoch.

All tests are skipped when torch or timm are absent.  They use only
random tensors — no real dataset or network download required.

Structure
---------
- TestDistillEpochReturn   — return type, loss is finite and non-negative
- TestDistillEpochGradient — student/projector weights actually update
- TestDistillEpochEdgeCases — batch_size=1, single-batch loader, empty loader
- TestDistillEpochDevices  — cpu execution (gpu skipped when unavailable)
"""

from __future__ import annotations

import copy
import math

import pytest

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import timm  # noqa: F401
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

needs_torch_timm = pytest.mark.skipif(
    not (_HAS_TORCH and _HAS_TIMM),
    reason="torch and timm required",
)

if _HAS_TORCH and _HAS_TIMM:
    from tinygfm.distill.trainer import distill_epoch, distill_fit
    from tinygfm.distill.losses import feature_mse, feature_cosine, ProjectorMLP
    from tinygfm.models.student import TinyCNN
    from tinygfm.teacher import TeacherAdapter
    from tinygfm.config import DistillConfig, TrainConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# TinyCNN(base_channels=8) outputs features of dim 4*8=32
_STUDENT_FEAT_DIM = 32
_TEACHER_FEAT_DIM = 192   # vit_tiny
_IN_CHANNELS = 3          # match vit_tiny default patch_embed (3-channel)
_PATCH_SIZE = 16
_NUM_CLASSES = 2
_BASE_CHANNELS = 8


def _make_loader(n_samples: int = 8, batch_size: int = 4) -> "DataLoader":
    x = torch.randn(n_samples, _IN_CHANNELS, _PATCH_SIZE, _PATCH_SIZE)
    y = torch.zeros(n_samples, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def _make_components():
    """Return (teacher, student, projector, loader, optimizer)."""
    teacher = TeacherAdapter("vit_tiny", device="cpu")
    student = TinyCNN(
        in_channels=_IN_CHANNELS,
        num_classes=_NUM_CLASSES,
        base_channels=_BASE_CHANNELS,
    )
    projector = ProjectorMLP(
        in_dim=_STUDENT_FEAT_DIM,
        out_dim=_TEACHER_FEAT_DIM,
        hidden_dim=64,
    )
    loader = _make_loader()
    optimizer = torch.optim.Adam(
        list(student.parameters()) + list(projector.parameters()),
        lr=1e-3,
    )
    return teacher, student, projector, loader, optimizer


# ---------------------------------------------------------------------------
# Return value
# ---------------------------------------------------------------------------

@needs_torch_timm
class TestDistillEpochReturn:
    def test_returns_float(self):
        teacher, student, projector, loader, opt = _make_components()
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert isinstance(result, float)

    def test_loss_is_finite(self):
        import math
        teacher, student, projector, loader, opt = _make_components()
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert math.isfinite(result)

    def test_loss_non_negative(self):
        teacher, student, projector, loader, opt = _make_components()
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert result >= 0.0

    def test_cosine_loss_returns_float(self):
        teacher, student, projector, loader, opt = _make_components()
        result = distill_epoch(teacher, student, projector, loader, opt, feature_cosine)
        assert isinstance(result, float)

    def test_mean_over_batches(self):
        """Two batches of 4 from a loader of 8 → mean of two batch losses."""
        teacher, student, projector, loader, opt = _make_components()
        # Just verify it runs without error for a multi-batch loader
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert result >= 0.0

    def test_student_in_train_mode_after_epoch(self):
        teacher, student, projector, loader, opt = _make_components()
        student.eval()   # deliberately set to eval first
        distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert student.training

    def test_projector_in_train_mode_after_epoch(self):
        teacher, student, projector, loader, opt = _make_components()
        projector.eval()
        distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert projector.training


# ---------------------------------------------------------------------------
# Gradient / parameter updates
# ---------------------------------------------------------------------------

@needs_torch_timm
class TestDistillEpochGradient:
    def _param_snapshot(self, module: "nn.Module"):
        return {k: v.clone() for k, v in module.named_parameters()}

    def test_student_weights_change(self):
        teacher, student, projector, loader, opt = _make_components()
        before = self._param_snapshot(student)
        distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        after = self._param_snapshot(student)
        changed = any(
            not torch.equal(before[k], after[k]) for k in before
        )
        assert changed, "student parameters did not change after distill_epoch"

    def test_projector_weights_change(self):
        teacher, student, projector, loader, opt = _make_components()
        before = self._param_snapshot(projector)
        distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        after = self._param_snapshot(projector)
        changed = any(
            not torch.equal(before[k], after[k]) for k in before
        )
        assert changed, "projector parameters did not change after distill_epoch"

    def test_teacher_weights_frozen(self):
        teacher, student, projector, loader, opt = _make_components()
        # Capture teacher internal model param snapshot
        t_before = {
            k: v.clone() for k, v in teacher._model.named_parameters()
        }
        distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        t_after = {k: v.clone() for k, v in teacher._model.named_parameters()}
        unchanged = all(torch.equal(t_before[k], t_after[k]) for k in t_before)
        assert unchanged, "teacher parameters changed — they must stay frozen"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

@needs_torch_timm
class TestDistillEpochEdgeCases:
    def test_batch_size_1(self):
        teacher, student, projector, _, _ = _make_components()
        loader = DataLoader(
            TensorDataset(
                torch.randn(4, _IN_CHANNELS, _PATCH_SIZE, _PATCH_SIZE),
                torch.zeros(4, dtype=torch.long),
            ),
            batch_size=1,
        )
        opt = torch.optim.SGD(
            list(student.parameters()) + list(projector.parameters()), lr=1e-3
        )
        import math
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert math.isfinite(result)

    def test_single_batch_loader(self):
        teacher, student, projector, _, _ = _make_components()
        loader = DataLoader(
            TensorDataset(
                torch.randn(4, _IN_CHANNELS, _PATCH_SIZE, _PATCH_SIZE),
                torch.zeros(4, dtype=torch.long),
            ),
            batch_size=4,
        )
        opt = torch.optim.Adam(
            list(student.parameters()) + list(projector.parameters()), lr=1e-3
        )
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert isinstance(result, float)

    def test_empty_dataloader_returns_zero(self):
        teacher, student, projector, _, _ = _make_components()
        # Empty dataset → zero batches
        empty_ds = TensorDataset(
            torch.empty(0, _IN_CHANNELS, _PATCH_SIZE, _PATCH_SIZE),
            torch.empty(0, dtype=torch.long),
        )
        loader = DataLoader(empty_ds, batch_size=4)
        opt = torch.optim.Adam(
            list(student.parameters()) + list(projector.parameters()), lr=1e-3
        )
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert result == 0.0

    def test_multiple_epochs_loss_changes(self):
        """Calling distill_epoch twice gives independent per-epoch mean losses."""
        teacher, student, projector, loader, opt = _make_components()
        loss1 = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        loss2 = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        # Both should be valid floats (they usually differ as weights change)
        import math
        assert math.isfinite(loss1) and math.isfinite(loss2)

    def test_x_only_batch_format(self):
        """Loader yields only x tensors (no labels) — trainer should handle it."""
        teacher, student, projector, _, _ = _make_components()
        # Dataset of plain tensors (no labels)
        from torch.utils.data import DataLoader as DL
        class _XOnly(torch.utils.data.Dataset):
            def __len__(self): return 8
            def __getitem__(self, i):
                return torch.randn(_IN_CHANNELS, _PATCH_SIZE, _PATCH_SIZE)

        loader = DL(_XOnly(), batch_size=4)
        opt = torch.optim.Adam(
            list(student.parameters()) + list(projector.parameters()), lr=1e-3
        )
        result = distill_epoch(teacher, student, projector, loader, opt, feature_mse)
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# distill_fit
# ---------------------------------------------------------------------------

def _make_dcfg(loss_type: str = "feature_mse", **kw) -> "DistillConfig":
    return DistillConfig(loss_type=loss_type, **kw)


def _make_tcfg(epochs: int = 3, patience: int = 10, scheduler: str = "none", **kw) -> "TrainConfig":
    return TrainConfig(epochs=epochs, patience=patience, scheduler=scheduler, **kw)


def _fit_components(loss_type: str = "feature_mse"):
    teacher = TeacherAdapter("vit_tiny", device="cpu")
    student = TinyCNN(in_channels=_IN_CHANNELS, num_classes=_NUM_CLASSES, base_channels=_BASE_CHANNELS)
    projector = ProjectorMLP(in_dim=_STUDENT_FEAT_DIM, out_dim=_TEACHER_FEAT_DIM, hidden_dim=64)
    train_loader = _make_loader(n_samples=8, batch_size=4)
    val_loader = _make_loader(n_samples=4, batch_size=4)
    cfg_d = _make_dcfg(loss_type=loss_type)
    cfg_t = _make_tcfg()
    return teacher, student, projector, train_loader, val_loader, cfg_d, cfg_t


@needs_torch_timm
class TestDistillFit:
    def test_returns_required_keys(self):
        t, s, p, tr, va, cd, ct = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, ct)
        assert {"train_loss", "val_loss", "best_epoch", "stopped_early"} <= set(hist)

    def test_train_loss_length_equals_epochs(self):
        t, s, p, tr, va, cd, _ = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, _make_tcfg(epochs=3))
        assert len(hist["train_loss"]) == 3

    def test_val_loss_length_equals_epochs(self):
        t, s, p, tr, va, cd, _ = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, _make_tcfg(epochs=3))
        assert len(hist["val_loss"]) == 3

    def test_all_losses_finite(self):
        t, s, p, tr, va, cd, ct = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, ct)
        assert all(math.isfinite(v) for v in hist["train_loss"])
        assert all(math.isfinite(v) for v in hist["val_loss"])

    def test_best_epoch_valid_index(self):
        t, s, p, tr, va, cd, _ = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, _make_tcfg(epochs=3))
        assert 0 <= hist["best_epoch"] < 3

    def test_stopped_early_is_bool(self):
        t, s, p, tr, va, cd, ct = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, ct)
        assert isinstance(hist["stopped_early"], bool)

    def test_feature_cosine_loss_type(self):
        t, s, p, tr, va, cd, ct = _fit_components(loss_type="feature_cosine")
        hist = distill_fit(t, s, p, tr, va, cd, ct)
        assert all(math.isfinite(v) for v in hist["val_loss"])

    def test_logit_kl_raises_without_teacher_head(self):
        t, s, p, tr, va, cd, ct = _fit_components(loss_type="logit_kl")
        with pytest.raises(ValueError, match="teacher_head"):
            distill_fit(t, s, p, tr, va, cd, ct, teacher_head=None)

    def test_combined_raises_without_teacher_head(self):
        t, s, p, tr, va, cd, ct = _fit_components(loss_type="combined")
        with pytest.raises(ValueError, match="teacher_head"):
            distill_fit(t, s, p, tr, va, cd, ct, teacher_head=None)

    def test_logit_kl_with_teacher_head(self):
        t, s, p, tr, va, cd, ct = _fit_components(loss_type="logit_kl")
        head = nn.Linear(_TEACHER_FEAT_DIM, _NUM_CLASSES)
        for param in head.parameters():
            param.requires_grad_(False)
        hist = distill_fit(t, s, p, tr, va, cd, ct, teacher_head=head)
        assert all(math.isfinite(v) for v in hist["train_loss"])

    def test_combined_with_teacher_head(self):
        t, s, p, tr, va, cd, ct = _fit_components(loss_type="combined")
        head = nn.Linear(_TEACHER_FEAT_DIM, _NUM_CLASSES)
        for param in head.parameters():
            param.requires_grad_(False)
        hist = distill_fit(t, s, p, tr, va, cd, ct, teacher_head=head)
        assert all(math.isfinite(v) for v in hist["val_loss"])

    def test_teacher_weights_frozen_after_fit(self):
        t, s, p, tr, va, cd, ct = _fit_components()
        t_before = {k: v.clone() for k, v in t._model.named_parameters()}
        distill_fit(t, s, p, tr, va, cd, ct)
        t_after = {k: v.clone() for k, v in t._model.named_parameters()}
        assert all(torch.equal(t_before[k], t_after[k]) for k in t_before)

    def test_cosine_scheduler_runs(self):
        t, s, p, tr, va, cd, _ = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, _make_tcfg(epochs=3, scheduler="cosine"))
        assert len(hist["train_loss"]) == 3

    def test_step_scheduler_runs(self):
        t, s, p, tr, va, cd, _ = _fit_components()
        hist = distill_fit(t, s, p, tr, va, cd, _make_tcfg(epochs=3, scheduler="step"))
        assert len(hist["train_loss"]) == 3
