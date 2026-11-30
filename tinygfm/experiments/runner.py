"""Experiment sweep runner for RQ1–RQ4 ablation grid.

Provides :func:`run_sweep`, which executes distillation + fine-tuning for
every combination of (student_arch, label_fraction, seed, baseline_mode) and
writes a CSV.

Public API
----------
student_feature_dim(arch, base_channels) -> int
run_single(config, seed, label_fraction, student_arch, ...) -> dict
run_sweep(config, seeds, label_fractions, student_sizes, ...) -> list[dict]
"""
# task_mode="multitask" wires a MultiTaskStudent for the fine-tune phase.

from __future__ import annotations

import copy
import csv
import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from tinygfm.config import Config
from tinygfm.teacher import build_teacher
from tinygfm.utils.seed import seed_everything


# Feature-dim multiplier per architecture: feature_dim = mult * base_channels
_ARCH_FEAT_MULT: Dict[str, int] = {
    "tiny_cnn": 4,
    "micro_cnn": 8,
    "nano_cnn": 8,
    "mini_cnn": 64,
}

# Ordered list of columns written to the output CSV.
_RESULT_COLUMNS: List[str] = [
    "student_arch",
    "in_channels",
    "label_fraction",
    "seed",
    "baseline_mode",
    "task_mode",
    "band_mask",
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

# Allowed values for the baseline_mode parameter.
_VALID_BASELINE_MODES = frozenset({"distill", "scratch", "ca_dssl"})

# Allowed values for the task_mode parameter.
_VALID_TASK_MODES = frozenset({"single", "multitask"})


def student_feature_dim(arch: str, base_channels: int) -> int:
    """Return the feature vector length (after GAP, before classifier) for a student.

    Args:
        arch: Architecture name — ``tiny_cnn``, ``micro_cnn``, ``nano_cnn``, or ``mini_cnn``.
        base_channels: Channel-width multiplier *b* used when building the model.

    Returns:
        Integer feature dimension ``mult * base_channels``.

    Raises:
        ValueError: If *arch* is not recognised.
    """
    if arch not in _ARCH_FEAT_MULT:
        raise ValueError(
            f"Unknown architecture {arch!r}. Valid: {sorted(_ARCH_FEAT_MULT)}"
        )
    return _ARCH_FEAT_MULT[arch] * base_channels


def run_single(
    config: Config,
    seed: int,
    label_fraction: float,
    student_arch: str,
    teacher_name: str = "vit_tiny",
    in_channels: Optional[int] = None,
    baseline_mode: str = "distill",
    task_mode: str = "single",
    band_mask_channels: Optional[List[int]] = None,
    *,
    _teacher: Any = None,
) -> Dict[str, Any]:
    """Run one experiment (distill + fine-tune) and return the metric dict.

    The pipeline depends on *baseline_mode*:

    * ``"distill"``  — Build/reuse a GFM teacher, run feature distillation, then
      supervised fine-tuning.  Corresponds to tesi baseline (a).
    * ``"scratch"``  — Supervised training from scratch with CrossEntropy only;
      no teacher, no distillation.  Corresponds to tesi baseline (b).
    * ``"ca_dssl"``  — Self-supervised pre-training with an EMA copy of the
      student encoder (no GFM teacher), then fine-tuning.  Baseline (c).

    For backward compatibility, if *baseline_mode* is ``"distill"`` and
    ``config.distill.ssl_mode == "ca_dssl"``, the effective mode is treated as
    ``"ca_dssl"``.

    The fine-tune phase is controlled by *task_mode*:

    * ``"single"``    — Standard single-task supervised fine-tuning with
      :func:`~tinygfm.train.trainer.fit`.
    * ``"multitask"`` — Multi-task fine-tuning via
      :class:`~tinygfm.train.multitask.MultiTaskStudent` with two heads sharing
      the same label supervision (demonstrates shared-backbone multi-task setup).

    Args:
        config: Base experiment configuration; field overrides are applied per run.
        seed: Random seed for data and model initialisation.
        label_fraction: Fraction of training labels revealed (``0 < lf <= 1``).
        student_arch: Architecture key: ``tiny_cnn``, ``micro_cnn``, ``nano_cnn``, or ``mini_cnn``.
        teacher_name: Teacher model key (default ``vit_tiny`` — random init).
        in_channels: Number of input spectral bands; overrides ``config.data.in_channels``.
        baseline_mode: One of ``"distill"``, ``"scratch"``, ``"ca_dssl"``.
        task_mode: One of ``"single"``, ``"multitask"``.
        band_mask_channels: Spectral channel indices to zero out before feeding
            patches to the model (RQ3 SWIR ablation).  ``None`` or ``[]``
            means no masking.
        _teacher: Pre-built teacher to skip re-creation overhead (internal).

    Returns:
        Dict with keys defined in :data:`_RESULT_COLUMNS`.

    Raises:
        ValueError: If *baseline_mode* or *task_mode* is not a recognised value.
    """
    if baseline_mode not in _VALID_BASELINE_MODES:
        raise ValueError(
            f"Invalid baseline_mode {baseline_mode!r}. "
            f"Valid: {sorted(_VALID_BASELINE_MODES)}"
        )
    if task_mode not in _VALID_TASK_MODES:
        raise ValueError(
            f"Invalid task_mode {task_mode!r}. "
            f"Valid: {sorted(_VALID_TASK_MODES)}"
        )

    import torch
    from torch.utils.data import DataLoader

    from tinygfm.data.synthetic import get_dataset
    from tinygfm.distill.losses import ProjectorMLP
    from tinygfm.distill.trainer import distill_fit
    from tinygfm.eval.metrics import evaluate
    from tinygfm.models.student import build_student, count_parameters
    from tinygfm.train.trainer import fit

    seed_everything(seed)

    # Backward-compat: config ssl_mode overrides default baseline_mode.
    effective_mode = baseline_mode
    if effective_mode == "distill" and config.distill.ssl_mode == "ca_dssl":
        effective_mode = "ca_dssl"

    # ------------------------------------------------------------------ Data
    effective_in_channels = in_channels if in_channels is not None else config.data.in_channels

    train_data_cfg = replace(
        config.data,
        label_fraction=label_fraction,
        in_channels=effective_in_channels,
        band_mask_channels=band_mask_channels,
    )
    val_data_cfg = replace(
        config.data,
        label_fraction=1.0,
        in_channels=effective_in_channels,
        band_mask_channels=band_mask_channels,
    )

    train_ds = get_dataset(train_data_cfg, split="train", seed=seed)
    val_ds = get_dataset(val_data_cfg, split="val", seed=seed)

    train_loader = DataLoader(
        train_ds, batch_size=config.train.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.train.batch_size, shuffle=False
    )

    # ---------------------------------------------------------------- Student
    student_cfg = copy.copy(config.student)
    student_cfg.architecture = student_arch
    student_cfg.in_channels = effective_in_channels
    student_cfg.num_classes = config.data.num_classes
    student = build_student(student_cfg)
    n_params = count_parameters(student)

    feat_dim_s = student_feature_dim(student_arch, student_cfg.base_channels)

    # ---------------------------------------------------------- Distill phase
    n_distill = max(1, config.train.epochs // 2)
    distill_loss = 0.0

    if effective_mode == "scratch":
        # Baseline (b): supervised from scratch — no teacher, no distillation.
        pass

    elif effective_mode == "ca_dssl":
        # Baseline (c): CA-DSSL — EMA copy of the student encoder, no GFM teacher.
        from tinygfm.distill.ssl import EMATeacher, SSLHead, ssl_distill_epoch

        ema_teacher = EMATeacher(student, momentum=config.distill.ema_momentum)
        ssl_head = SSLHead(feat_dim_s)
        optimizer_ssl = torch.optim.Adam(
            list(student.parameters()) + list(ssl_head.parameters()), lr=1e-3
        )
        for _ in range(n_distill):
            distill_loss = ssl_distill_epoch(
                student,
                ema_teacher,
                ssl_head,
                train_loader,
                optimizer_ssl,
                device=config.train.device,
            )

    else:
        # Baseline (a): standard GFM teacher distillation.
        teacher = build_teacher(teacher_name) if _teacher is None else _teacher

        feat_dim_t = teacher.feature_dim
        projector = ProjectorMLP(feat_dim_s, feat_dim_t, hidden_dim=config.distill.projector_dim)

        # Adapt teacher input channels: standard ViTs expect 3-channel RGB.
        class _ChannelAdaptedTeacher:
            """Thin wrapper that slices/pads input to 3 channels before encoding."""

            def __init__(self, t: Any) -> None:
                self._t = t
                self.feature_dim: int = t.feature_dim

            def encode(self, x: "torch.Tensor") -> "torch.Tensor":
                if x.shape[1] < 3:
                    pad = torch.zeros(x.size(0), 3 - x.shape[1], x.size(2), x.size(3),
                                      device=x.device, dtype=x.dtype)
                    x = torch.cat([x, pad], dim=1)
                elif x.shape[1] > 3:
                    x = x[:, :3]
                return self._t.encode(x)

        adapted_teacher = _ChannelAdaptedTeacher(teacher)

        # For logit-level losses build a frozen random teacher head (the GFM
        # encoder is not a classifier, so we project its features to class space).
        teacher_head = None
        if config.distill.loss_type in ("logit_kl", "combined"):
            teacher_head = torch.nn.Linear(feat_dim_t, config.data.num_classes)
            for p in teacher_head.parameters():
                p.requires_grad_(False)

        distill_train_cfg = replace(config.train, epochs=n_distill)
        distill_result = distill_fit(
            adapted_teacher,  # type: ignore[arg-type]
            student,
            projector,
            train_loader,
            val_loader,
            config.distill,
            distill_train_cfg,
            teacher_head=teacher_head,
        )
        distill_loss = (
            distill_result["val_loss"][-1] if distill_result["val_loss"] else 0.0
        )

    # ------------------------------------------------------------- Fine-tune
    if task_mode == "multitask":
        from tinygfm.train.multitask import (
            build_multitask_student,
            multitask_evaluate,
            multitask_fit,
        )

        mt_student = build_multitask_student(
            backbone=student.features,
            task_names=["task_0", "task_1"],
            num_classes_per_task=config.data.num_classes,
            feat_dim=feat_dim_s,
        )
        fit_result = multitask_fit(mt_student, train_loader, val_loader, config.train)
        mt_metrics = multitask_evaluate(mt_student, val_loader, config.train.device)
        metrics = mt_metrics["task_0"]
    else:
        fit_result = fit(student, train_loader, val_loader, config.train)
        metrics = evaluate(student, val_loader, config.train.device)

    # --------------------------------------------------------------- Metrics
    last_val_loss = fit_result["val_loss"][-1] if fit_result["val_loss"] else float("nan")

    band_mask_str = (
        ",".join(str(c) for c in sorted(band_mask_channels))
        if band_mask_channels
        else ""
    )

    return {
        "student_arch": student_arch,
        "in_channels": effective_in_channels,
        "label_fraction": label_fraction,
        "seed": seed,
        "baseline_mode": effective_mode,
        "task_mode": task_mode,
        "band_mask": band_mask_str,
        "n_params": n_params,
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "cohen_kappa": metrics["cohen_kappa"],
        "n_samples": metrics["n_samples"],
        "best_epoch": fit_result["best_epoch"],
        "val_loss": last_val_loss,
        "distill_loss": distill_loss,
        "stopped_early": fit_result["stopped_early"],
    }


def run_sweep(
    config: Config,
    seeds: List[int],
    label_fractions: List[float],
    student_sizes: Optional[List[str]] = None,
    teacher_name: str = "vit_tiny",
    output_dir: Optional[Any] = None,
    in_channels_list: Optional[List[int]] = None,
    baseline_modes: Optional[List[str]] = None,
    task_mode: str = "single",
    band_mask_channels_list: Optional[List[Optional[List[int]]]] = None,
) -> List[Dict[str, Any]]:
    """Run distillation + fine-tuning for every (arch, in_channels, label_fraction, seed, baseline_mode) combo.

    The teacher is built once (when needed) and shared across all ``"distill"``
    runs.  Results are saved to ``{output_dir}/results.csv``.

    Args:
        config: Base experiment configuration.
        seeds: List of integer random seeds.
        label_fractions: Fractions of training labels to use per run.
        student_sizes: Architecture names to sweep (default: all four canonical
            sizes ``["tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn"]``).
        teacher_name: Teacher model key (default ``"vit_tiny"`` — random init).
        output_dir: Directory for ``results.csv``; defaults to
            ``config.experiment.output_dir``.
        in_channels_list: Band configurations to sweep, e.g. ``[3, 4, 13]``
            for RGB / RGB+NIR / all-S2 (RQ3).
        baseline_modes: Baseline conditions to sweep: any combination of
            ``"distill"``, ``"scratch"``, ``"ca_dssl"``.  Defaults to
            ``["distill"]`` for backward compatibility.
        task_mode: One of ``"single"`` or ``"multitask"``; applies uniformly
            to every run in the sweep.
        band_mask_channels_list: Spectral masking configurations to sweep over
            for the RQ3 SWIR ablation.  Each element is either ``None`` (no
            masking) or a list of 0-based channel indices to zero out.
            Defaults to ``[None]`` for backward compatibility.

    Returns:
        List of result dicts ordered by
        (arch, in_channels, label_fraction, seed, baseline_mode, band_mask).

    Raises:
        ValueError: If *seeds*, *label_fractions*, *baseline_modes*, or
            *task_mode* value is invalid.
    """
    if not seeds:
        raise ValueError("seeds must not be empty")
    if not label_fractions:
        raise ValueError("label_fractions must not be empty")
    if task_mode not in _VALID_TASK_MODES:
        raise ValueError(
            f"Invalid task_mode {task_mode!r}. Valid: {sorted(_VALID_TASK_MODES)}"
        )

    if student_sizes is None:
        student_sizes = ["tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn"]

    effective_in_channels_list: List[int] = (
        in_channels_list if in_channels_list is not None else [config.data.in_channels]
    )

    effective_baseline_modes: List[str] = (
        baseline_modes if baseline_modes is not None else ["distill"]
    )
    for mode in effective_baseline_modes:
        if mode not in _VALID_BASELINE_MODES:
            raise ValueError(
                f"Invalid baseline_mode {mode!r} in baseline_modes. "
                f"Valid: {sorted(_VALID_BASELINE_MODES)}"
            )

    effective_band_mask_list: List[Optional[List[int]]] = (
        band_mask_channels_list if band_mask_channels_list is not None else [None]
    )

    if output_dir is None:
        output_dir = config.experiment.output_dir
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build teacher once only when at least one run uses GFM distillation.
    needs_teacher = any(m == "distill" for m in effective_baseline_modes)
    teacher = build_teacher(teacher_name) if needs_teacher else None

    results: List[Dict[str, Any]] = []
    for arch, ic, lf, seed, mode, bmc in itertools.product(
        student_sizes, effective_in_channels_list, label_fractions, seeds,
        effective_baseline_modes, effective_band_mask_list,
    ):
        row = run_single(
            config,
            seed=seed,
            label_fraction=lf,
            student_arch=arch,
            teacher_name=teacher_name,
            in_channels=ic,
            baseline_mode=mode,
            task_mode=task_mode,
            band_mask_channels=bmc,
            _teacher=teacher,
        )
        results.append(row)

    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    return results
