"""Tests for tinygfm.experiments.runner.

All torch-dependent tests are skipped when torch is absent.

Structure
---------
- TestStudentFeatureDim — pure Python, always run
- TestRunSingle         — single-run interface: keys, value ranges
- TestRunSweep          — sweep dimensions, CSV output, error handling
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
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch required")

from tinygfm.experiments.runner import (
    _RESULT_COLUMNS,
    run_single,
    run_sweep,
    student_feature_dim,
)
from tinygfm.config import Config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_config() -> Config:
    """Return a minimal Config for fast test runs (no real dataset download)."""
    cfg = Config()
    cfg.data.in_channels = 3       # matches default ViT teacher input channels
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
    """Return a lightweight mock of TeacherAdapter."""
    if not _HAS_TORCH:
        from unittest.mock import MagicMock
        return MagicMock()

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
# TestStudentFeatureDim — pure Python, always run
# ---------------------------------------------------------------------------

class TestStudentFeatureDim:
    def test_tiny_cnn_base8(self):
        assert student_feature_dim("tiny_cnn", 8) == 32

    def test_micro_cnn_base8(self):
        assert student_feature_dim("micro_cnn", 8) == 64

    def test_nano_cnn_base8(self):
        assert student_feature_dim("nano_cnn", 8) == 64

    def test_mini_cnn_base8(self):
        assert student_feature_dim("mini_cnn", 8) == 512

    def test_custom_base_channels(self):
        assert student_feature_dim("tiny_cnn", 16) == 64

    def test_invalid_arch_raises(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            student_feature_dim("huge_cnn", 8)

    def test_all_canonical_archs_defined(self):
        for arch in ("tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn"):
            assert student_feature_dim(arch, 8) > 0


# ---------------------------------------------------------------------------
# TestRunSingle
# ---------------------------------------------------------------------------

@needs_torch
class TestRunSingle:
    def test_returns_dict_with_all_columns(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        for key in _RESULT_COLUMNS:
            assert key in result, f"Missing key in result: {key!r}"

    def test_accuracy_in_unit_interval(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_f1_and_kappa_finite(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=1, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert math.isfinite(result["f1_macro"])
        assert math.isfinite(result["cohen_kappa"])

    def test_metadata_recorded_correctly(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=42, label_fraction=0.5,
            student_arch="micro_cnn", _teacher=teacher,
        )
        assert result["student_arch"] == "micro_cnn"
        assert result["label_fraction"] == 0.5
        assert result["seed"] == 42

    def test_n_params_positive(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert result["n_params"] > 0

    def test_distill_loss_finite(self):
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert math.isfinite(result["distill_loss"])

    def test_nano_cnn_returns_valid_result(self):
        teacher = _mock_teacher(feature_dim=64)
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0,
            student_arch="nano_cnn", _teacher=teacher,
        )
        assert 0.0 <= result["accuracy"] <= 1.0
        assert result["n_params"] > 0


# ---------------------------------------------------------------------------
# TestRunSweep
# ---------------------------------------------------------------------------

@needs_torch
class TestRunSweep:
    def test_row_count_equals_product_of_dimensions(self):
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(),
                seeds=[1, 2],
                label_fractions=[1.0],
                student_sizes=["tiny_cnn"],
            )
        assert len(results) == 2  # 1 arch × 1 lf × 2 seeds

    def test_sweep_covers_all_combinations(self):
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(),
                seeds=[10, 20],
                label_fractions=[0.5, 1.0],
                student_sizes=["tiny_cnn", "micro_cnn"],
            )
        assert len(results) == 8  # 2 archs × 2 lfs × 2 seeds
        assert {r["student_arch"] for r in results} == {"tiny_cnn", "micro_cnn"}
        assert {r["label_fraction"] for r in results} == {0.5, 1.0}
        assert {r["seed"] for r in results} == {10, 20}

    def test_csv_created_in_output_dir(self):
        teacher = _mock_teacher()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
                run_sweep(
                    _tiny_config(), seeds=[1], label_fractions=[1.0],
                    student_sizes=["tiny_cnn"], output_dir=tmp,
                )
            assert (Path(tmp) / "results.csv").exists()

    def test_csv_has_header_and_correct_row_count(self):
        teacher = _mock_teacher()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
                run_sweep(
                    _tiny_config(), seeds=[1, 2], label_fractions=[1.0],
                    student_sizes=["tiny_cnn"], output_dir=tmp,
                )
            with (Path(tmp) / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
        assert len(rows) == 2
        for col in _RESULT_COLUMNS:
            assert col in rows[0], f"Column missing from CSV: {col!r}"

    def test_default_student_sizes_uses_four_archs(self):
        teacher = _mock_teacher(feature_dim=512)
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
            )
        assert {r["student_arch"] for r in results} == {"tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn"}

    def test_empty_seeds_raises_value_error(self):
        with pytest.raises(ValueError, match="seeds must not be empty"):
            run_sweep(_tiny_config(), seeds=[], label_fractions=[1.0])

    def test_empty_label_fractions_raises_value_error(self):
        with pytest.raises(ValueError, match="label_fractions must not be empty"):
            run_sweep(_tiny_config(), seeds=[1], label_fractions=[])

    def test_output_defaults_to_config_output_dir(self):
        teacher = _mock_teacher()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _tiny_config()
            cfg.experiment.output_dir = Path(tmp)
            with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
                results = run_sweep(cfg, seeds=[1], label_fractions=[1.0],
                                    student_sizes=["tiny_cnn"])
            assert (Path(tmp) / "results.csv").exists()
        assert len(results) == 1


# ---------------------------------------------------------------------------
# TestRunSingleSSL — CA-DSSL baseline (ssl_mode="ca_dssl")
# ---------------------------------------------------------------------------

def _ssl_config() -> Config:
    """Minimal config with CA-DSSL mode enabled."""
    cfg = _tiny_config()
    cfg.distill.ssl_mode = "ca_dssl"
    cfg.distill.ema_momentum = 0.99
    return cfg


@needs_torch
class TestRunSingleSSL:
    def test_ssl_returns_all_columns(self):
        result = run_single(
            _ssl_config(), seed=0, label_fraction=1.0, student_arch="tiny_cnn",
        )
        for key in _RESULT_COLUMNS:
            assert key in result, f"Missing key in CA-DSSL result: {key!r}"

    def test_ssl_accuracy_in_unit_interval(self):
        result = run_single(
            _ssl_config(), seed=1, label_fraction=1.0, student_arch="tiny_cnn",
        )
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_ssl_distill_loss_finite(self):
        result = run_single(
            _ssl_config(), seed=2, label_fraction=1.0, student_arch="tiny_cnn",
        )
        assert math.isfinite(result["distill_loss"])

    def test_ssl_distill_loss_in_cosine_range(self):
        """CA-DSSL loss is −mean(cosine_sim) → values in [−1, 1]."""
        result = run_single(
            _ssl_config(), seed=3, label_fraction=1.0, student_arch="tiny_cnn",
        )
        assert -1.0 <= result["distill_loss"] <= 1.0

    def test_ssl_no_teacher_needed(self):
        """ssl_mode=ca_dssl must not call build_teacher."""
        with patch("tinygfm.experiments.runner.build_teacher") as mock_bt:
            run_single(
                _ssl_config(), seed=0, label_fraction=1.0, student_arch="tiny_cnn",
            )
        mock_bt.assert_not_called()

    def test_ssl_micro_cnn_returns_valid_result(self):
        result = run_single(
            _ssl_config(), seed=4, label_fraction=0.5, student_arch="micro_cnn",
        )
        assert 0.0 <= result["accuracy"] <= 1.0
        assert result["n_params"] > 0
        assert result["student_arch"] == "micro_cnn"
        assert result["label_fraction"] == 0.5

    def test_ssl_metadata_recorded_correctly(self):
        result = run_single(
            _ssl_config(), seed=7, label_fraction=0.5, student_arch="micro_cnn",
        )
        assert result["seed"] == 7
        assert result["student_arch"] == "micro_cnn"
        assert result["label_fraction"] == 0.5


# ---------------------------------------------------------------------------
# TestRunSweepInChannels — RQ3 multi-band sweep (in_channels dimension)
# ---------------------------------------------------------------------------

@needs_torch
class TestRunSweepInChannels:
    """Verify that run_single / run_sweep correctly sweep the in_channels axis."""

    def test_run_single_records_in_channels_from_config(self):
        """When in_channels not passed, result records config.data.in_channels."""
        teacher = _mock_teacher()
        cfg = _tiny_config()          # cfg.data.in_channels == 3 (set in _tiny_config)
        result = run_single(cfg, seed=0, label_fraction=1.0, student_arch="tiny_cnn",
                            _teacher=teacher)
        assert result["in_channels"] == cfg.data.in_channels

    def test_run_single_explicit_in_channels_overrides_config(self):
        """Explicit in_channels argument overrides config.data.in_channels."""
        teacher = _mock_teacher()
        cfg = _tiny_config()          # cfg.data.in_channels == 3
        result = run_single(cfg, seed=0, label_fraction=1.0, student_arch="tiny_cnn",
                            in_channels=4, _teacher=teacher)
        assert result["in_channels"] == 4

    def test_sweep_in_channels_list_covers_all_values(self):
        """Every value in in_channels_list appears as a distinct in_channels in results."""
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
                student_sizes=["tiny_cnn"], in_channels_list=[3, 4],
            )
        assert {r["in_channels"] for r in results} == {3, 4}

    def test_sweep_row_count_multiplied_by_in_channels(self):
        """Total rows == archs × in_channels × label_fractions × seeds."""
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(), seeds=[1, 2], label_fractions=[1.0],
                student_sizes=["tiny_cnn"], in_channels_list=[3, 4],
            )
        # 1 arch × 2 in_channels × 1 lf × 2 seeds = 4
        assert len(results) == 4

    def test_in_channels_column_in_csv(self):
        """CSV produced by run_sweep contains the in_channels column."""
        teacher = _mock_teacher()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
                run_sweep(
                    _tiny_config(), seeds=[1], label_fractions=[1.0],
                    student_sizes=["tiny_cnn"], in_channels_list=[3],
                    output_dir=tmp,
                )
            with (Path(tmp) / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
        assert "in_channels" in rows[0]
        assert rows[0]["in_channels"] == "3"

    def test_default_in_channels_list_uses_single_config_value(self):
        """When in_channels_list=None, sweep uses config.data.in_channels (backward compat)."""
        teacher = _mock_teacher()
        cfg = _tiny_config()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(cfg, seeds=[1], label_fractions=[1.0],
                                student_sizes=["tiny_cnn"])
        assert len(results) == 1
        assert results[0]["in_channels"] == cfg.data.in_channels

    def test_in_channels_13_produces_valid_result(self):
        """Full 13-band (all-S2) run completes and returns in_channels=13."""
        teacher = _mock_teacher()
        cfg = _tiny_config()
        result = run_single(cfg, seed=0, label_fraction=1.0, student_arch="tiny_cnn",
                            in_channels=13, _teacher=teacher)
        assert result["in_channels"] == 13
        assert 0.0 <= result["accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# TestBaselineMode — baseline_mode parameter for RQ1 comparisons
# ---------------------------------------------------------------------------

@needs_torch
class TestBaselineMode:
    def test_scratch_does_not_call_build_teacher(self):
        """baseline_mode='scratch' must not call build_teacher."""
        with patch("tinygfm.experiments.runner.build_teacher") as mock_bt:
            result = run_single(
                _tiny_config(), seed=0, label_fraction=1.0,
                student_arch="tiny_cnn", baseline_mode="scratch",
            )
        mock_bt.assert_not_called()
        assert result["baseline_mode"] == "scratch"
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_ca_dssl_baseline_mode_uses_ssl(self):
        """baseline_mode='ca_dssl' must not call build_teacher (uses EMA self-supervised path)."""
        cfg = _tiny_config()  # ssl_mode is NOT "ca_dssl" — must be driven by baseline_mode alone
        with patch("tinygfm.experiments.runner.build_teacher") as mock_bt:
            result = run_single(
                cfg, seed=0, label_fraction=1.0,
                student_arch="tiny_cnn", baseline_mode="ca_dssl",
            )
        mock_bt.assert_not_called()
        assert result["baseline_mode"] == "ca_dssl"
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_sweep_three_baseline_modes_produces_n_times_3_rows(self):
        """Sweep over all 3 baseline_modes produces arch×ic×lf×seed×3 rows."""
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(),
                seeds=[1],
                label_fractions=[1.0],
                student_sizes=["tiny_cnn"],
                baseline_modes=["distill", "scratch", "ca_dssl"],
            )
        assert len(results) == 3  # 1 arch × 1 ic × 1 lf × 1 seed × 3 modes
        assert {r["baseline_mode"] for r in results} == {"distill", "scratch", "ca_dssl"}
        for r in results:
            assert 0.0 <= r["accuracy"] <= 1.0


# ---------------------------------------------------------------------------
# TestBandMaskPipeline — RQ3 SWIR ablation: band_mask_channels in DataConfig,
# get_dataset wrapping, run_single / run_sweep integration
# ---------------------------------------------------------------------------

class TestGetDatasetBandMask:
    """Pure-Python tests for get_dataset band-mask wrapping (no torch needed)."""

    def _cfg_13ch(self) -> "DataConfig":
        from tinygfm.config import DataConfig
        cfg = DataConfig()
        cfg.in_channels = 13
        cfg.patch_size = 8
        cfg.num_samples_train = 10
        cfg.num_samples_val = 4
        cfg.band_mask_channels = [11, 12]
        return cfg

    def test_get_dataset_with_band_mask_returns_band_mask_dataset(self):
        from tinygfm.data.synthetic import get_dataset
        from tinygfm.data.band_mask import BandMaskDataset
        ds = get_dataset(self._cfg_13ch(), split="train", seed=0)
        assert isinstance(ds, BandMaskDataset)

    def test_get_dataset_without_band_mask_returns_synthetic(self):
        from tinygfm.config import DataConfig
        from tinygfm.data.synthetic import SyntheticDataset, get_dataset
        from tinygfm.data.band_mask import BandMaskDataset
        cfg = DataConfig()
        cfg.in_channels = 13
        cfg.patch_size = 8
        cfg.num_samples_train = 10
        cfg.num_samples_val = 4
        # band_mask_channels defaults to None
        ds = get_dataset(cfg, split="train", seed=0)
        assert isinstance(ds, SyntheticDataset)
        assert not isinstance(ds, BandMaskDataset)

    def test_get_dataset_band_mask_shape_preserved(self):
        """Masking must not change the (C, H, W) shape of patches."""
        import numpy as np
        from tinygfm.data.synthetic import get_dataset
        cfg = self._cfg_13ch()
        ds = get_dataset(cfg, split="train", seed=0)
        patch, _ = ds[0]
        assert patch.shape == (13, cfg.patch_size, cfg.patch_size)

    def test_get_dataset_band_mask_channels_zeroed(self):
        """Channels 11 and 12 must be all-zero after masking."""
        import numpy as np
        from tinygfm.data.synthetic import get_dataset
        ds = get_dataset(self._cfg_13ch(), split="train", seed=0)
        for i in range(len(ds)):
            patch, _ = ds[i]
            assert np.all(patch[11] == 0.0), "channel 11 not zeroed"
            assert np.all(patch[12] == 0.0), "channel 12 not zeroed"

    def test_get_dataset_empty_band_mask_no_wrapping(self):
        """band_mask_channels=[] (empty list) means no masking — raw dataset returned."""
        from tinygfm.config import DataConfig
        from tinygfm.data.synthetic import SyntheticDataset, get_dataset
        from tinygfm.data.band_mask import BandMaskDataset
        cfg = DataConfig()
        cfg.in_channels = 13
        cfg.patch_size = 8
        cfg.num_samples_train = 10
        cfg.num_samples_val = 4
        cfg.band_mask_channels = []
        ds = get_dataset(cfg, split="train", seed=0)
        assert not isinstance(ds, BandMaskDataset)

    def test_data_config_band_mask_channels_defaults_to_none(self):
        from tinygfm.config import DataConfig
        cfg = DataConfig()
        assert cfg.band_mask_channels is None


@needs_torch
class TestRunSingleBandMask:
    """Tests for run_single with band_mask_channels parameter (torch required)."""

    def test_run_single_with_band_mask_has_band_mask_column(self):
        teacher = _mock_teacher()
        cfg = _tiny_config()
        cfg.data.in_channels = 4
        result = run_single(
            cfg, seed=0, label_fraction=1.0, student_arch="tiny_cnn",
            band_mask_channels=[2, 3], _teacher=teacher,
        )
        assert "band_mask" in result
        assert result["band_mask"] == "2,3"

    def test_run_single_all_columns_with_band_mask(self):
        """All _RESULT_COLUMNS present even when band_mask_channels is set."""
        teacher = _mock_teacher()
        cfg = _tiny_config()
        cfg.data.in_channels = 4
        result = run_single(
            cfg, seed=0, label_fraction=1.0, student_arch="tiny_cnn",
            band_mask_channels=[2, 3], _teacher=teacher,
        )
        for key in _RESULT_COLUMNS:
            assert key in result, f"Missing key: {key!r}"

    def test_run_single_no_band_mask_returns_empty_string(self):
        """band_mask_channels=None → band_mask column is empty string."""
        teacher = _mock_teacher()
        result = run_single(
            _tiny_config(), seed=0, label_fraction=1.0, student_arch="tiny_cnn",
            band_mask_channels=None, _teacher=teacher,
        )
        assert result["band_mask"] == ""

    def test_run_single_with_band_mask_accuracy_in_range(self):
        teacher = _mock_teacher()
        cfg = _tiny_config()
        cfg.data.in_channels = 4
        result = run_single(
            cfg, seed=1, label_fraction=1.0, student_arch="tiny_cnn",
            band_mask_channels=[2, 3], _teacher=teacher,
        )
        assert 0.0 <= result["accuracy"] <= 1.0


@needs_torch
class TestRunSweepBandMask:
    """Tests for run_sweep with band_mask_channels_list (torch required)."""

    def test_sweep_band_mask_doubles_row_count(self):
        """Sweeping [None, [1,2]] doubles the row count vs no masking.

        _tiny_config() uses in_channels=3 (indices 0-2), so [1,2] is valid.
        """
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results_no_mask = run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
                student_sizes=["tiny_cnn"],
            )
            results_with_mask = run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
                student_sizes=["tiny_cnn"],
                band_mask_channels_list=[None, [1, 2]],
            )
        assert len(results_with_mask) == 2 * len(results_no_mask)

    def test_sweep_band_mask_column_in_csv(self):
        """CSV produced by run_sweep contains the band_mask column."""
        teacher = _mock_teacher()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
                run_sweep(
                    _tiny_config(), seeds=[1], label_fractions=[1.0],
                    student_sizes=["tiny_cnn"],
                    band_mask_channels_list=[None, [1, 2]],
                    output_dir=tmp,
                )
            with (Path(tmp) / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
        assert "band_mask" in rows[0]
        band_mask_values = {r["band_mask"] for r in rows}
        assert "" in band_mask_values    # None → ""
        assert "1,2" in band_mask_values

    def test_sweep_default_band_mask_is_no_masking(self):
        """Default sweep (no band_mask_channels_list) produces band_mask='' for all rows."""
        teacher = _mock_teacher()
        with patch("tinygfm.experiments.runner.build_teacher", return_value=teacher):
            results = run_sweep(
                _tiny_config(), seeds=[1], label_fractions=[1.0],
                student_sizes=["tiny_cnn"],
            )
        assert all(r["band_mask"] == "" for r in results)


# ---------------------------------------------------------------------------
# TestRunSingleLossType — milestone 17: end-to-end dispatch on loss_type
# ---------------------------------------------------------------------------

@needs_torch
class TestRunSingleLossType:
    """Verify run_single routes config.distill.loss_type to distill_fit correctly."""

    def _cfg(self, loss_type: str) -> Config:
        cfg = _tiny_config()
        cfg.data.in_channels = 3
        cfg.distill.loss_type = loss_type
        cfg.distill.projector_dim = 32
        cfg.distill.temperature = 2.0
        cfg.distill.lambda_kd = 0.5
        return cfg

    def test_feature_mse_runs_and_loss_finite(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            self._cfg("feature_mse"), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert math.isfinite(result["distill_loss"])
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_feature_cosine_runs_and_loss_finite(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            self._cfg("feature_cosine"), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert math.isfinite(result["distill_loss"])
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_logit_kl_runs_and_loss_finite(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            self._cfg("logit_kl"), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert math.isfinite(result["distill_loss"])
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_combined_runs_and_loss_finite(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            self._cfg("combined"), seed=0, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert math.isfinite(result["distill_loss"])
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_combined_returns_all_result_columns(self):
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            self._cfg("combined"), seed=1, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        for key in _RESULT_COLUMNS:
            assert key in result, f"Missing key with combined loss: {key!r}"

    def test_feature_cosine_loss_non_negative(self):
        """Cosine val_loss from distill_fit is in [0, 2] ≥ 0."""
        teacher = _mock_teacher(feature_dim=32)
        result = run_single(
            self._cfg("feature_cosine"), seed=2, label_fraction=1.0,
            student_arch="tiny_cnn", _teacher=teacher,
        )
        assert result["distill_loss"] >= -0.05
