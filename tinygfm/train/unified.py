"""Unified training dispatcher for supervised and distillation modes.

Provides:
  - UnifiedTrainer: dispatcher class that delegates to fit or distill_fit
    based on the ``mode`` parameter.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

import torch.nn as nn

from tinygfm.config import DistillConfig, TrainConfig
from tinygfm.distill.trainer import distill_fit as _distill_fit
from tinygfm.train.trainer import fit as _supervised_fit


class UnifiedTrainer:
    """Dispatcher that delegates to the supervised or distillation fit loop.

    No training logic is duplicated here; both underlying functions remain
    the single source of truth for their respective modes.

    Args:
        mode: ``"supervised"`` → :func:`~tinygfm.train.trainer.fit`;
              ``"distill"``    → :func:`~tinygfm.distill.trainer.distill_fit`.

    Raises:
        ValueError: If *mode* is not ``"supervised"`` or ``"distill"``.
    """

    def __init__(self, mode: Literal["distill", "supervised"]) -> None:
        if mode not in ("distill", "supervised"):
            raise ValueError(
                f"mode must be 'distill' or 'supervised', got {mode!r}"
            )
        self.mode: str = mode

    def fit(
        self,
        student: nn.Module,
        train_loader: Any,
        val_loader: Any,
        cfg_train: TrainConfig,
        *,
        teacher: Any = None,
        projector: Optional[nn.Module] = None,
        cfg_distill: Optional[DistillConfig] = None,
        teacher_head: Optional[nn.Module] = None,
    ) -> dict:
        """Run the training loop selected by ``self.mode``.

        Common args (both modes):
            student: CNN model to train (modified in place; best weights restored).
            train_loader: Training DataLoader; yields ``(x, y)`` batches.
            val_loader: Validation DataLoader; same format.
            cfg_train: :class:`~tinygfm.config.TrainConfig`.

        Distillation-only keyword args (required when ``mode="distill"``):
            teacher: Frozen teacher with an ``.encode(x)`` method returning
                ``(B, teacher_feat_dim)`` float32 tensors.
            projector: :class:`~tinygfm.distill.losses.ProjectorMLP` mapping
                student feature dim to teacher feature dim.
            cfg_distill: :class:`~tinygfm.config.DistillConfig`.
            teacher_head: Optional frozen head for logit-level losses.

        Returns:
            History dict from the underlying fit function.  Supervised mode
            includes ``val_acc``; distillation mode does not.

        Raises:
            ValueError: If ``mode="distill"`` but *teacher*, *projector*, or
                *cfg_distill* are ``None``.
        """
        if self.mode == "supervised":
            return _supervised_fit(student, train_loader, val_loader, cfg_train)

        # mode == "distill"
        if teacher is None:
            raise ValueError(
                "mode='distill' requires teacher; pass a TeacherAdapter or "
                "a duck-typed object with an .encode(x) method."
            )
        if projector is None:
            raise ValueError(
                "mode='distill' requires projector; pass a ProjectorMLP "
                "mapping student feature dim to teacher feature dim."
            )
        if cfg_distill is None:
            raise ValueError(
                "mode='distill' requires cfg_distill; pass a DistillConfig."
            )

        return _distill_fit(
            teacher,
            student,
            projector,
            train_loader,
            val_loader,
            cfg_distill,
            cfg_train,
            teacher_head,
        )

    def __repr__(self) -> str:
        return f"UnifiedTrainer(mode={self.mode!r})"
