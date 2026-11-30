"""Tests for tinygfm.train.multitask and related runner integration.

All tests require torch; they are skipped when it is absent.

Structure
---------
TestMultiTaskStudent     — forward shape, task_names, gradients, module registration
TestBuildMultitaskStudent — factory function, int / dict num_classes, validation
TestMultitaskFit         — return keys, loss finiteness, acc range, early-stop flag
TestMultitaskEvaluate    — per-task dict, accuracy range, metric keys
TestRunSingleMultitask   — runner integration: all columns, accuracy range, invalid mode
TestRunSweepMultitask    — sweep integration: CSV column, row count
"""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path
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
    from tinygfm.train.multitask import (
        MultiTaskStudent,
        build_multitask_student,
        multitask_evaluate,
        multitask_fit,
    )
    from tinygfm.models.student import TinyCNN
    from tinygfm.config import TrainConfig

from tinygfm.experiments.runner import _RESULT_COLUMNS, run_single, run_sweep
from tinygfm.config import Config


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_IN_CH = 3
_PATCH = 16
_CLASSES = 2
_BASE_CH = 4          # TinyCNN feat_dim = 4 * 4 = 16
_FEAT_DIM = 4 * _BASE_CH   # 16


def _make_backbone() -> "nn.Sequential":
    m = TinyCNN(_IN_CH, _CLASSES, _BASE_CH)
    return m.features


def _make_mt_student(task_names=None, num_classes=_CLASSES) -> "MultiTaskStudent":
    if task_names is None:
        task_names = ["task_0", "task_1"]
    backbone = _make_backbone()
    return build_multitask_student(backbone, task_names, num_classes, _FEAT_DIM)


def _make_loader(n: int = 16, batch: int = 4, label_val: int = 0) -> "DataLoader":
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.full((n,), label_val, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch)


def _make_cfg(**kw) -> "TrainConfig":
    defaults = dict(
        epochs=2, lr=1e-3, scheduler="none",
        grad_clip=1.0, device="cpu", patience=5,
    )
    defaults.update(kw)
    return TrainConfig(**defaults)


def _tiny_config() -> Config:
    cfg = Config()
    cfg.data.in_channels = 3
    cfg.data.num_classes = 2
    cfg.data.patch_size = 8
    cfg.data.num_samples_train = 24
    cfg.data.num_samples_val = 16
    cfg.data.label_fraction = 1.0
    cfg.train.epochs = 2
    cfg.train.batch_size = 8
    cfg.train.patience = 5
    cfg.train.scheduler = "none"
    cfg.distill.projector_dim = 32
    return cfg


def _mock_teacher(feature_dim: int = 32):
    from unittest.mock import MagicMock
    teacher = MagicMock()
    teacher.feature_dim = feature_dim
    teacher.model_name = "mock_teacher"

    def _encode(x):
        B = x.size(0)
        return torch.randn(B, feature_dim)

    teacher.encode.side_effect = _encode
    return teacher


# ---------------------------------------------------------------------------
# TestMultiTaskStudent
# ---------------------------------------------------------------------------

@needs_torch
class TestMultiTaskStudent:
    def test_forward_returns_dict_with_task_keys(self):
        mt = _make_mt_student(["task_a", "task_b"])
        x = torch.randn(4, _IN_CH, _PATCH, _PATCH)
        out = mt(x)
        assert set(out.keys()) == {"task_a", "task_b"}

    def test_forward_output_shape_per_task(self):
        mt = _make_mt_student()
        x = torch.randn(4, _IN_CH, _PATCH, _PATCH)
        out = mt(x)
        for name, logits in out.items():
            assert logits.shape == (4, _CLASSES), f"wrong shape for {name}"

    def test_three_tasks_forward(self):
        mt = _make_mt_student(["t0", "t1", "t2"])
        x = torch.randn(2, _IN_CH, _PATCH, _PATCH)
        out = mt(x)
        assert len(out) == 3
        for v in out.values():
            assert v.shape == (2, _CLASSES)

    def test_task_names_property_ordered(self):
        names = ["alpha", "beta", "gamma"]
        mt = _make_mt_student(names)
        assert mt.task_names == names

    def test_backbone_registered_as_submodule(self):
        mt = _make_mt_student()
        child_names = [name for name, _ in mt.named_children()]
        assert "backbone" in child_names

    def test_task_heads_registered_as_moduledict(self):
        mt = _make_mt_student()
        assert isinstance(mt.task_heads, nn.ModuleDict)
        child_names = [name for name, _ in mt.named_children()]
        assert "task_heads" in child_names

    def test_gradient_flows_through_backbone(self):
        mt = _make_mt_student()
        x = torch.randn(2, _IN_CH, _PATCH, _PATCH)
        out = mt(x)
        loss = sum(v.sum() for v in out.values())
        loss.backward()
        backbone_params = list(mt.backbone.parameters())
        assert any(p.grad is not None for p in backbone_params)

    def test_gradient_flows_through_all_task_heads(self):
        mt = _make_mt_student(["t0", "t1"])
        x = torch.randn(2, _IN_CH, _PATCH, _PATCH)
        out = mt(x)
        loss = sum(v.sum() for v in out.values())
        loss.backward()
        for task_name in mt.task_names:
            head = mt.task_heads[task_name]
            assert head.weight.grad is not None, f"no grad for {task_name} head"

    def test_model_has_trainable_parameters(self):
        mt = _make_mt_student()
        n = sum(p.numel() for p in mt.parameters() if p.requires_grad)
        assert n > 0


# ---------------------------------------------------------------------------
# TestBuildMultitaskStudent
# ---------------------------------------------------------------------------

@needs_torch
class TestBuildMultitaskStudent:
    def test_int_num_classes_applies_to_all_tasks(self):
        backbone = _make_backbone()
        mt = build_multitask_student(backbone, ["t0", "t1"], 3, _FEAT_DIM)
        for name in mt.task_names:
            assert mt.task_heads[name].out_features == 3

    def test_dict_num_classes_creates_different_head_sizes(self):
        backbone = _make_backbone()
        nc = {"binary": 2, "multi": 5}
        mt = build_multitask_student(backbone, list(nc.keys()), nc, _FEAT_DIM)
        assert mt.task_heads["binary"].out_features == 2
        assert mt.task_heads["multi"].out_features == 5

    def test_empty_task_names_raises_value_error(self):
        backbone = _make_backbone()
        with pytest.raises(ValueError, match="task_names must not be empty"):
            build_multitask_student(backbone, [], 2, _FEAT_DIM)

    def test_head_in_features_equals_feat_dim(self):
        backbone = _make_backbone()
        mt = build_multitask_student(backbone, ["t0"], 2, _FEAT_DIM)
        assert mt.task_heads["t0"].in_features == _FEAT_DIM


# ---------------------------------------------------------------------------
# TestMultitaskFit
# ---------------------------------------------------------------------------

@needs_torch
class TestMultitaskFit:
    def test_returns_required_keys(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg())
        assert {"train_loss", "val_loss", "val_acc", "best_epoch", "stopped_early"} <= set(result)

    def test_val_loss_finite(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg())
        assert all(math.isfinite(v) for v in result["val_loss"])

    def test_val_acc_in_unit_interval(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg())
        assert all(0.0 <= a <= 1.0 for a in result["val_acc"])

    def test_train_loss_finite(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg())
        assert all(math.isfinite(v) for v in result["train_loss"])

    def test_stopped_early_is_bool(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg())
        assert isinstance(result["stopped_early"], bool)

    def test_history_length_matches_epochs(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        # May stop early, so length <= epochs
        assert len(result["train_loss"]) <= 3
        assert len(result["val_loss"]) == len(result["val_acc"])

    def test_best_epoch_valid_index(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg(epochs=3))
        assert 0 <= result["best_epoch"] < 3

    def test_early_stopping_with_patience_1(self):
        """Constant val_loss + patience=1 → stopped_early=True after 2 epochs."""
        mt = _make_mt_student()
        cfg = _make_cfg(epochs=10, patience=1)
        with patch("tinygfm.train.multitask._mt_val_pass") as mock_val:
            mock_val.return_value = (1.0, 0.5)
            result = multitask_fit(mt, _make_loader(), _make_loader(), cfg)
        # epoch 0: 1.0 < inf → save; epoch 1: 1.0 not < 1.0 → no_improve=1 ≥ 1 → stop
        assert result["stopped_early"] is True
        assert len(result["val_loss"]) == 2

    def test_cosine_scheduler_runs(self):
        mt = _make_mt_student()
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg(scheduler="cosine"))
        assert all(math.isfinite(v) for v in result["train_loss"])

    def test_three_tasks_fit(self):
        mt = _make_mt_student(["t0", "t1", "t2"])
        result = multitask_fit(mt, _make_loader(), _make_loader(), _make_cfg())
        assert math.isfinite(result["val_loss"][-1])


# ---------------------------------------------------------------------------
# TestMultitaskEvaluate
# ---------------------------------------------------------------------------

@needs_torch
class TestMultitaskEvaluate:
    def test_returns_dict_with_all_task_keys(self):
        mt = _make_mt_student(["task_0", "task_1"])
        result = multitask_evaluate(mt, _make_loader(), "cpu")
        assert set(result.keys()) == {"task_0", "task_1"}

    def test_accuracy_in_unit_interval_per_task(self):
        mt = _make_mt_student()
        result = multitask_evaluate(mt, _make_loader(), "cpu")
        for task, metrics in result.items():
            assert 0.0 <= metrics["accuracy"] <= 1.0, f"{task} accuracy out of range"

    def test_metric_keys_present_per_task(self):
        mt = _make_mt_student()
        result = multitask_evaluate(mt, _make_loader(), "cpu")
        expected = {"accuracy", "f1_macro", "cohen_kappa", "confusion_matrix", "n_samples"}
        for task, metrics in result.items():
            assert expected <= set(metrics.keys()), f"missing keys for {task}"

    def test_n_samples_positive(self):
        mt = _make_mt_student()
        result = multitask_evaluate(mt, _make_loader(n=16), "cpu")
        for metrics in result.values():
            assert metrics["n_samples"] > 0

    def test_three_tasks_evaluate(self):
        mt = _make_mt_student(["t0", "t1", "t2"])
        result = multitask_evaluate(mt, _make_loader(), "cpu")
        assert len(result) == 3


# ---------------------------------------------------------------------------
# TestRunSingleMultitask — runner integration
# ---------------------------------------------------------------------------

@needs_torch
class TestRunSingleMultitask:
    def test_multitask_returns_all_result_columns(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", task_mode="multitask",
            _teacher=teacher,
        )
        for key in _RESULT_COLUMNS:
            assert key in result, f"missing key: {key!r}"

    def test_multitask_accuracy_in_unit_interval(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=1, label_fraction=1.0,
            student_arch="tiny_cnn", task_mode="multitask",
            _teacher=teacher,
        )
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_multitask_task_mode_recorded_in_result(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", task_mode="multitask",
            _teacher=teacher,
        )
        assert result["task_mode"] == "multitask"

    def test_single_task_mode_recorded_in_result(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", task_mode="single",
            _teacher=teacher,
        )
        assert result["task_mode"] == "single"

    def test_invalid_task_mode_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid task_mode"):
            run_single(
                _tiny_config(), seed=0, label_fraction=1.0,
                student_arch="tiny_cnn", task_mode="parallel",
            )

    def test_multitask_n_params_positive(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", task_mode="multitask",
            _teacher=teacher,
        )
        assert result["n_params"] > 0


# ---------------------------------------------------------------------------
# TestRunSweepMultitask — sweep integration
# ---------------------------------------------------------------------------

@needs_torch
class TestRunSweepMultitask:
    def test_sweep_multitask_csv_has_task_mode_column(self):
        teacher = _mock_teacher()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
                run_sweep(
                    _tiny_config(), seeds=[1], label_fractions=[1.0],
                    student_sizes=["tiny_cnn"], output_dir=tmp,
                    task_mode="multitask",
                )
            with (Path(tmp) / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
        assert "task_mode" in rows[0]
        assert rows[0]["task_mode"] == "multitask"

    def test_sweep_default_task_mode_is_single(self):
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
                student_sizes=["tiny_cnn"],
            )
        assert results[0]["task_mode"] == "single"

    def test_sweep_invalid_task_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid task_mode"):
            run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
                task_mode="unknown",
            )

    def test_sweep_multitask_row_count_correct(self):
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(), seeds=[1, 2], label_fractions=[1.0],
                student_sizes=["tiny_cnn"], task_mode="multitask",
            )
        assert len(results) == 2  # 1 arch × 1 lf × 2 seeds
