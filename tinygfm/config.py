"""Experiment configuration loaded from YAML into validated dataclasses."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Top-level experiment metadata."""

    name: str = "default"
    seed: int = 42
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    output_dir: Path = Path("results")

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if not self.seeds:
            raise ValueError("seeds list must not be empty")
        self.output_dir = Path(self.output_dir)


@dataclass
class DataConfig:
    """Dataset and patch configuration."""

    patch_size: int = 16
    in_channels: int = 4  # RGB + NIR
    label_fraction: float = 1.0
    dataset: str = "synthetic"
    num_classes: int = 2
    num_samples_train: int = 1000
    num_samples_val: int = 200
    sentinel_root: Optional[str] = None

    # Spectral bands to zero out before feeding to the model (RQ3 SWIR ablation).
    # None or [] means no masking.  Indices are 0-based channel positions.
    band_mask_channels: Optional[List[int]] = None

    # Valid band sets: grayscale=1, rgb=3, rgb_nir=4, all_s2=13
    _VALID_CHANNELS = (1, 3, 4, 13)

    def __post_init__(self) -> None:
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if not (0.0 < self.label_fraction <= 1.0):
            raise ValueError(
                f"label_fraction must be in (0, 1], got {self.label_fraction}"
            )
        if self.in_channels not in self._VALID_CHANNELS:
            raise ValueError(
                f"in_channels must be one of {self._VALID_CHANNELS}, "
                f"got {self.in_channels}"
            )
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")


@dataclass
class StudentConfig:
    """Student CNN architecture and size budget."""

    # Target parameter budget in bytes of INT8 weights (≤ 100 KB for STM32)
    flash_budget_kb: int = 100
    # Three canonical sizes matching the thesis experiments (≈ 11K, 25K, 100K params)
    param_budget: int = 25_000
    architecture: str = "tiny_cnn"
    base_channels: int = 8
    # Must match DataConfig.in_channels and DataConfig.num_classes
    in_channels: int = 4
    num_classes: int = 2

    _VALID_ARCHS = ("tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn")

    def __post_init__(self) -> None:
        if self.param_budget <= 0:
            raise ValueError(f"param_budget must be positive, got {self.param_budget}")
        if self.flash_budget_kb <= 0:
            raise ValueError(
                f"flash_budget_kb must be positive, got {self.flash_budget_kb}"
            )
        if self.architecture not in self._VALID_ARCHS:
            raise ValueError(
                f"architecture must be one of {self._VALID_ARCHS}, "
                f"got {self.architecture}"
            )
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {self.in_channels}")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")


@dataclass
class DistillConfig:
    """Knowledge distillation hyper-parameters."""

    loss_type: Literal["feature_mse", "feature_cosine", "logit_kl", "combined"] = (
        "feature_mse"
    )
    temperature: float = 4.0  # Hinton et al. soft-target temperature
    lambda_kd: float = 0.5   # weight of the distillation loss vs task loss
    # Layers of the teacher to couple (empty = last layer only)
    coupled_layers: List[int] = field(default_factory=list)
    # Projector hidden dim to align teacher and student feature dimensions
    projector_dim: int = 128
    # CA-DSSL baseline (c): "none" = GFM teacher mode; "ca_dssl" = SSL-only baseline
    ssl_mode: Literal["none", "ca_dssl"] = "none"
    # EMA decay τ for CA-DSSL: θ_EMA ← τ·θ_EMA + (1−τ)·θ_student
    ema_momentum: float = 0.999

    _VALID_LOSSES = ("feature_mse", "feature_cosine", "logit_kl", "combined")
    _VALID_SSL_MODES = ("none", "ca_dssl")

    def __post_init__(self) -> None:
        if self.loss_type not in self._VALID_LOSSES:
            raise ValueError(
                f"loss_type must be one of {self._VALID_LOSSES}, "
                f"got {self.loss_type}"
            )
        if self.temperature <= 0:
            raise ValueError(
                f"temperature must be positive, got {self.temperature}"
            )
        if not (0.0 <= self.lambda_kd <= 1.0):
            raise ValueError(
                f"lambda_kd must be in [0, 1], got {self.lambda_kd}"
            )
        if self.projector_dim <= 0:
            raise ValueError(
                f"projector_dim must be positive, got {self.projector_dim}"
            )
        if self.ssl_mode not in self._VALID_SSL_MODES:
            raise ValueError(
                f"ssl_mode must be one of {self._VALID_SSL_MODES}, "
                f"got {self.ssl_mode}"
            )
        if not (0.0 < self.ema_momentum < 1.0):
            raise ValueError(
                f"ema_momentum must be in (0, 1), got {self.ema_momentum}"
            )


@dataclass
class TrainConfig:
    """Optimizer and training loop settings."""

    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"  # "cosine" | "step" | "none"
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    device: str = "cpu"
    patience: int = 10  # early stopping patience (epochs without val_loss improvement)

    _VALID_SCHEDULERS = ("cosine", "step", "none")

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.scheduler not in self._VALID_SCHEDULERS:
            raise ValueError(
                f"scheduler must be one of {self._VALID_SCHEDULERS}, "
                f"got {self.scheduler}"
            )
        if self.patience <= 0:
            raise ValueError(f"patience must be positive, got {self.patience}")


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """Root configuration object bundling all sub-configs."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "Config":
        """Load a Config from a YAML file, filling missing keys with defaults.

        Args:
            path: Path to the YAML config file.

        Returns:
            Validated :class:`Config` instance.

        Raises:
            FileNotFoundError: If *path* does not exist.
            ValueError: If any field value fails validation.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with path.open() as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: Dict[str, Any]) -> "Config":
        """Construct a Config from a nested dictionary."""
        def _build(dc_cls, data: Dict[str, Any]):
            known = {f.name for f in fields(dc_cls)}
            filtered = {k: v for k, v in data.items() if k in known}
            return dc_cls(**filtered)

        return cls(
            experiment=_build(ExperimentConfig, raw.get("experiment", {})),
            data=_build(DataConfig, raw.get("data", {})),
            student=_build(StudentConfig, raw.get("student", {})),
            distill=_build(DistillConfig, raw.get("distill", {})),
            train=_build(TrainConfig, raw.get("train", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise config to a plain nested dict (suitable for YAML dump)."""
        d = asdict(self)
        # Convert Path objects to strings for YAML compatibility
        d["experiment"]["output_dir"] = str(self.experiment.output_dir)
        return d

    def save(self, path: Path | str) -> None:
        """Write this config as YAML to *path*.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)


def load_config(path: Optional[Path | str] = None) -> Config:
    """Convenience function: load from *path* or return a default Config.

    Args:
        path: Optional YAML file path.

    Returns:
        :class:`Config` instance.
    """
    if path is not None:
        return Config.from_yaml(path)
    return Config()
