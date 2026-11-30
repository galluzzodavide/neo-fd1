"""Feature-level knowledge distillation training loop.

Provides:
  - distill_epoch: one epoch of feature-level distillation
  - distill_fit: full multi-epoch loop with scheduler, grad-clip, early stopping
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn

from tinygfm.config import DistillConfig, TrainConfig
from tinygfm.distill.losses import (
    ProjectorMLP,
    combined_loss,
    feature_cosine,
    feature_mse,
    logit_kl,
)
from tinygfm.teacher import TeacherAdapter


def distill_epoch(
    teacher: TeacherAdapter,
    student: nn.Module,
    projector: ProjectorMLP,
    dataloader: object,
    optimizer: object,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: str = "cpu",
) -> float:
    """Run one epoch of feature-level knowledge distillation.

    Teacher features are extracted with :meth:`TeacherAdapter.encode` (which
    runs under ``torch.no_grad`` internally).  Student features come from
    ``student.features(x).flatten(1)``; the contract is that the student model
    exposes a ``features`` attribute that returns an ``(B, D, *, *)`` spatial
    feature map (AdaptiveAvgPool2d(1) is the final layer, so the map is
    ``(B, D, 1, 1)`` and flatten gives ``(B, D)``).

    Args:
        teacher: Frozen :class:`~tinygfm.teacher.TeacherAdapter`.
        student: CNN student with a ``.features`` sequential that ends in
            ``AdaptiveAvgPool2d(1)`` and a ``.classifier`` linear head.
        projector: :class:`~tinygfm.distill.losses.ProjectorMLP` mapping
            student feature dim to teacher feature dim.
        dataloader: Iterable yielding ``(x, ...)`` or just ``x`` per batch.
            ``x`` must be a float32-compatible ``(B, C, H, W)`` tensor.
        optimizer: PyTorch optimiser managing at least *student* and
            *projector* parameters.
        loss_fn: ``(projected_student: Tensor, teacher_feats: Tensor) →
            scalar Tensor`` — e.g. :func:`~tinygfm.distill.losses.feature_mse`.
        device: Torch device string (default ``"cpu"``).

    Returns:
        Mean per-batch distillation loss (Python float) over the epoch.
        Returns ``0.0`` if the dataloader is empty.
    """
    student.train()
    projector.train()

    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:  # type: ignore[union-attr]
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        x = x.to(device).float()

        # Teacher: frozen; encode() runs its own no_grad block
        teacher_feats: torch.Tensor = teacher.encode(x).to(device).detach()  # type: ignore[assignment]

        # Student backbone → project into teacher feature space
        student_feats: torch.Tensor = student.features(x).flatten(1)
        projected: torch.Tensor = projector(student_feats)

        loss: torch.Tensor = loss_fn(projected, teacher_feats)

        optimizer.zero_grad()  # type: ignore[union-attr]
        loss.backward()
        optimizer.step()  # type: ignore[union-attr]

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches if n_batches > 0 else 0.0


def distill_fit(
    teacher: TeacherAdapter,
    student: nn.Module,
    projector: ProjectorMLP,
    train_loader: object,
    val_loader: object,
    cfg_distill: DistillConfig,
    cfg_train: TrainConfig,
    teacher_head: Optional[nn.Module] = None,
) -> dict:
    """Full multi-epoch knowledge distillation loop with early stopping.

    Supports all four loss modes from :class:`~tinygfm.config.DistillConfig`:

    * ``feature_mse`` / ``feature_cosine`` — feature-space alignment only;
      no ``teacher_head`` required.
    * ``logit_kl`` — soft-target KL on classification logits; ``teacher_head``
      must be a frozen module mapping teacher features → class logits.
    * ``combined`` — weighted sum of feature MSE and logit KL; ``teacher_head``
      required.

    The optimizer (AdamW) manages student and projector parameters only.
    Teacher and ``teacher_head`` are always kept frozen.  Best-checkpoint
    weights (lowest validation loss) are restored before returning.

    Args:
        teacher: Frozen :class:`~tinygfm.teacher.TeacherAdapter`.
        student: CNN with ``.features`` backbone and ``.classifier`` head.
        projector: :class:`~tinygfm.distill.losses.ProjectorMLP` mapping
            student feature dim to teacher feature dim.
        train_loader: Iterable yielding ``(x, ...)`` or plain ``x`` batches.
        val_loader: Same format as *train_loader*; used for early stopping.
        cfg_distill: :class:`~tinygfm.config.DistillConfig` with loss_type,
            temperature, lambda_kd, and projector_dim.
        cfg_train: :class:`~tinygfm.config.TrainConfig` with epochs, lr,
            scheduler, grad_clip, patience, and device.
        teacher_head: Optional frozen module ``(B, D_teacher) → (B, C)`` for
            logit-level losses.  Required when ``loss_type`` is ``"logit_kl"``
            or ``"combined"``.

    Returns:
        dict with keys:

        - ``train_loss``: ``list[float]`` — per-epoch mean training loss.
        - ``val_loss``:   ``list[float]`` — per-epoch validation loss.
        - ``best_epoch``: ``int`` — 0-indexed epoch with lowest val_loss.
        - ``stopped_early``: ``bool`` — True if early stopping triggered.

    Raises:
        ValueError: If ``loss_type`` requires ``teacher_head`` but it is None.
        AttributeError: If ``loss_type`` requires ``student.classifier`` but
            the model does not expose that attribute.
    """
    _LOGIT_LOSSES = ("logit_kl", "combined")
    if cfg_distill.loss_type in _LOGIT_LOSSES and teacher_head is None:
        raise ValueError(
            f"loss_type={cfg_distill.loss_type!r} requires teacher_head; got None.\n"
            "Pass a frozen linear head: nn.Linear(teacher_feat_dim, num_classes)."
        )

    device = cfg_train.device
    student = student.to(device)
    projector = projector.to(device)

    if teacher_head is not None:
        teacher_head = teacher_head.to(device).eval()
        for p in teacher_head.parameters():
            p.requires_grad_(False)

    trainable = list(student.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(
        trainable, lr=cfg_train.lr, weight_decay=cfg_train.weight_decay
    )

    if cfg_train.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg_train.epochs
        )
    elif cfg_train.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, cfg_train.epochs // 3), gamma=0.1
        )
    else:
        scheduler = None

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = math.inf
    best_epoch = 0
    no_improve = 0

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        ckpt_path = f.name
    torch.save(
        {"student": student.state_dict(), "projector": projector.state_dict()},
        ckpt_path,
    )

    def _batch_loss(x: torch.Tensor) -> torch.Tensor:
        x = x.to(device).float()
        teacher_feats = teacher.encode(x).to(device).detach()  # type: ignore[union-attr]

        student_feats_raw: torch.Tensor = student.features(x).flatten(1)
        projected: torch.Tensor = projector(student_feats_raw)

        lt = cfg_distill.loss_type
        if lt == "feature_mse":
            return feature_mse(projected, teacher_feats)
        elif lt == "feature_cosine":
            return feature_cosine(projected, teacher_feats)
        else:
            if not hasattr(student, "classifier"):
                raise AttributeError(
                    f"loss_type={lt!r} requires student.classifier; "
                    f"model {type(student).__name__} does not expose it."
                )
            student_logits: torch.Tensor = student.classifier(student_feats_raw)
            with torch.no_grad():
                teacher_logits: torch.Tensor = teacher_head(teacher_feats)  # type: ignore[misc]
            if lt == "logit_kl":
                return logit_kl(student_logits, teacher_logits, cfg_distill.temperature)
            else:  # combined
                return combined_loss(
                    projected,
                    teacher_feats,
                    student_logits,
                    teacher_logits,
                    temperature=cfg_distill.temperature,
                    lambda_kd=cfg_distill.lambda_kd,
                )

    def _run_train() -> float:
        student.train()
        projector.train()
        total = 0.0
        n = 0
        for batch in train_loader:  # type: ignore[union-attr]
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, dtype=torch.float32)
            loss = _batch_loss(x)
            optimizer.zero_grad()
            loss.backward()
            if cfg_train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, cfg_train.grad_clip)
            optimizer.step()
            total += loss.item()
            n += 1
        return total / n if n > 0 else 0.0

    def _run_val() -> float:
        student.eval()
        projector.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for batch in val_loader:  # type: ignore[union-attr]
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                if not isinstance(x, torch.Tensor):
                    x = torch.tensor(x, dtype=torch.float32)
                total += _batch_loss(x).item()
                n += 1
        return total / n if n > 0 else 0.0

    for epoch in range(cfg_train.epochs):
        t_loss = _run_train()
        train_losses.append(t_loss)

        v_loss = _run_val()
        val_losses.append(v_loss)

        if scheduler is not None:
            scheduler.step()

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {"student": student.state_dict(), "projector": projector.state_dict()},
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= cfg_train.patience:
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
                student.load_state_dict(ckpt["student"])
                projector.load_state_dict(ckpt["projector"])
                Path(ckpt_path).unlink(missing_ok=True)
                return {
                    "train_loss": train_losses,
                    "val_loss": val_losses,
                    "best_epoch": best_epoch,
                    "stopped_early": True,
                }

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    student.load_state_dict(ckpt["student"])
    projector.load_state_dict(ckpt["projector"])
    Path(ckpt_path).unlink(missing_ok=True)

    return {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "best_epoch": best_epoch,
        "stopped_early": False,
    }
