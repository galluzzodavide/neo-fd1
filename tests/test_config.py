"""Tests for tinygfm.config — YAML loading, defaults, and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from tinygfm.config import (
    Config,
    DataConfig,
    DistillConfig,
    ExperimentConfig,
    StudentConfig,
    TrainConfig,
    load_config,
)


# ---------------------------------------------------------------------------
# Default construction
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_config_builds_with_defaults(self):
        cfg = Config()
        assert isinstance(cfg.experiment, ExperimentConfig)
        assert isinstance(cfg.data, DataConfig)
        assert isinstance(cfg.student, StudentConfig)
        assert isinstance(cfg.distill, DistillConfig)
        assert isinstance(cfg.train, TrainConfig)

    def test_experiment_defaults(self):
        e = ExperimentConfig()
        assert e.seed == 42
        assert len(e.seeds) == 3
        assert e.name == "default"
        assert isinstance(e.output_dir, Path)

    def test_data_defaults(self):
        d = DataConfig()
        assert d.patch_size == 16
        assert d.in_channels == 4
        assert d.label_fraction == 1.0

    def test_student_defaults(self):
        s = StudentConfig()
        assert s.param_budget == 25_000
        assert s.flash_budget_kb == 100

    def test_distill_defaults(self):
        kd = DistillConfig()
        assert kd.temperature == 4.0
        assert kd.lambda_kd == 0.5
        assert kd.loss_type == "feature_mse"

    def test_train_defaults(self):
        t = TrainConfig()
        assert t.epochs == 50
        assert t.lr == 1e-3


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

class TestValidation:
    def test_negative_seed_raises(self):
        with pytest.raises(ValueError, match="seed"):
            ExperimentConfig(seed=-1)

    def test_empty_seeds_raises(self):
        with pytest.raises(ValueError, match="seeds"):
            ExperimentConfig(seeds=[])

    def test_invalid_label_fraction_raises(self):
        with pytest.raises(ValueError, match="label_fraction"):
            DataConfig(label_fraction=0.0)

    def test_label_fraction_above_one_raises(self):
        with pytest.raises(ValueError, match="label_fraction"):
            DataConfig(label_fraction=1.5)

    def test_invalid_in_channels_raises(self):
        with pytest.raises(ValueError, match="in_channels"):
            DataConfig(in_channels=7)

    def test_invalid_architecture_raises(self):
        with pytest.raises(ValueError, match="architecture"):
            StudentConfig(architecture="vit_huge")

    def test_invalid_loss_type_raises(self):
        with pytest.raises(ValueError, match="loss_type"):
            DistillConfig(loss_type="unknown")

    def test_invalid_temperature_raises(self):
        with pytest.raises(ValueError, match="temperature"):
            DistillConfig(temperature=0.0)

    def test_lambda_kd_out_of_range_raises(self):
        with pytest.raises(ValueError, match="lambda_kd"):
            DistillConfig(lambda_kd=1.5)

    def test_invalid_scheduler_raises(self):
        with pytest.raises(ValueError, match="scheduler"):
            TrainConfig(scheduler="warmup_only")

    def test_non_positive_epochs_raises(self):
        with pytest.raises(ValueError, match="epochs"):
            TrainConfig(epochs=0)


# ---------------------------------------------------------------------------
# YAML round-trip
# ---------------------------------------------------------------------------

class TestYAMLRoundTrip:
    def _write_yaml(self, tmp_path: Path, data: dict) -> Path:
        p = tmp_path / "config.yaml"
        p.write_text(yaml.dump(data))
        return p

    def test_load_empty_yaml_uses_defaults(self, tmp_path):
        p = self._write_yaml(tmp_path, {})
        cfg = Config.from_yaml(p)
        assert cfg.experiment.seed == 42

    def test_load_partial_override(self, tmp_path):
        p = self._write_yaml(tmp_path, {"experiment": {"seed": 99, "name": "test"}})
        cfg = Config.from_yaml(p)
        assert cfg.experiment.seed == 99
        assert cfg.experiment.name == "test"
        assert cfg.data.patch_size == 16  # default untouched

    def test_full_roundtrip(self, tmp_path):
        original = Config()
        original.experiment.name = "roundtrip"
        original.train.epochs = 10
        save_path = tmp_path / "saved.yaml"
        original.save(save_path)
        loaded = Config.from_yaml(save_path)
        assert loaded.experiment.name == "roundtrip"
        assert loaded.train.epochs == 10

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            Config.from_yaml(Path("/nonexistent/path/config.yaml"))

    def test_load_config_no_path_returns_defaults(self):
        cfg = load_config()
        assert isinstance(cfg, Config)
        assert cfg.experiment.seed == 42

    def test_unknown_keys_ignored(self, tmp_path):
        p = self._write_yaml(tmp_path, {"experiment": {"seed": 7, "future_key": "x"}})
        cfg = Config.from_yaml(p)
        assert cfg.experiment.seed == 7

    def test_to_dict_is_serialisable(self):
        cfg = Config()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "experiment" in d
        assert "data" in d
        # Path must be a string in the dict
        assert isinstance(d["experiment"]["output_dir"], str)

    def test_multi_bands_config(self, tmp_path):
        p = self._write_yaml(tmp_path, {"data": {"in_channels": 13}})
        cfg = Config.from_yaml(p)
        assert cfg.data.in_channels == 13  # all Sentinel-2 bands (teacher)
