"""Supervised training loop for student CNN models.

Provides:
  - train_epoch: one epoch of cross-entropy training, skipping label=-1
  - fit: full loop with scheduler, gradient clipping, early stopping, checkpoint
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from tinygfm.config import TrainConfig


def train_epoch(
    student: nn.Module,
    dataloader,
    optimizer,
    criterion: nn.Module,
    device: str = "cpu",
) -> float:
    """Run one epoch of supervised training with cross-entropy.

    Samples with label == -1 are silently skipped (unlabeled data).

    Args:
        student: Model to train; set to train mode on entry.
        dataloader: Yields ``(x, y)`` batches; ``y`` is int64.
        optimizer: Optimizer managing student parameters.
        criterion: Loss function (e.g. ``nn.CrossEntropyLoss()``).
        device: Torch device string (default ``"cpu"``).

    Returns:
        Mean per-batch loss over labeled batches. Returns ``0.0`` if every
        sample in the epoch is unlabeled.
    """
    student.train()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        x, y = batch[0], batch[1]
        x = x.to(device).float()
        y = y.to(device)

        mask = y >= 0
        if not mask.any():
            continue
        x, y = x[mask], y[mask]

        logits = student(x)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches if n_batches > 0 else 0.0


def _val_epoch(
    student: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: str = "cpu",
) -> tuple[float, float]:
    """One validation pass (no gradient computation).

    Args:
        student: Model evaluated in eval mode.
        dataloader: Yields ``(x, y)`` batches.
        criterion: Loss function.
        device: Torch device string.

    Returns:
        ``(mean_loss, accuracy)`` tuple. Returns ``(0.0, 0.0)`` if empty.
    """
    student.eval()
    total_loss = 0.0
    correct = 0
    n_samples = 0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            x, y = batch[0], batch[1]
            x = x.to(device).float()
            y = y.to(device)

            mask = y >= 0
            if not mask.any():
                continue
            x, y = x[mask], y[mask]

            logits = student(x)
            loss = criterion(logits, y)

            total_loss += loss.item()
            n_batches += 1
            correct += (logits.argmax(1) == y).sum().item()
            n_samples += y.size(0)

    mean_loss = total_loss / n_batches if n_batches > 0 else 0.0
    acc = correct / n_samples if n_samples > 0 else 0.0
    return mean_loss, acc


def fit(
    student: nn.Module,
    train_loader,
    val_loader,
    cfg_train: TrainConfig,
) -> dict:
    """Full supervised training loop with scheduler and early stopping.

    Uses AdamW optimizer, optional CosineAnnealingLR or StepLR scheduler,
    gradient norm clipping, and patience-based early stopping.  Best
    validation-loss weights are saved to a temp checkpoint and restored
    before returning.

    Args:
        student: Model to train (modified in place; best weights restored).
        train_loader: Training DataLoader; yields ``(x, y)`` batches.
        val_loader: Validation DataLoader; yields ``(x, y)`` batches.
        cfg_train: :class:`~tinygfm.config.TrainConfig` controlling epochs,
            lr, scheduler, grad_clip, patience, and device.

    Returns:
        dict with keys:

        - ``train_loss``: ``list[float]`` — per-epoch mean training loss.
        - ``val_loss``:   ``list[float]`` — per-epoch validation loss.
        - ``val_acc``:    ``list[float]`` — per-epoch validation accuracy.
        - ``best_epoch``: ``int`` — 0-indexed epoch with lowest val_loss.
        - ``stopped_early``: ``bool`` — True if early stopping triggered.
    """
    device = cfg_train.device
    student = student.to(device)

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg_train.lr,
        weight_decay=cfg_train.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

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

    patience = cfg_train.patience

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []

    best_val_loss = math.inf
    best_epoch = 0
    no_improve = 0

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        ckpt_path = f.name
    torch.save(student.state_dict(), ckpt_path)

    def _run_train_epoch() -> float:
        student.train()
        batch_losses: list[float] = []
        for batch in train_loader:
            x, y = batch[0], batch[1]
            x = x.to(device).float()
            y = y.to(device)
            mask = y >= 0
            if not mask.any():
                continue
            x, y = x[mask], y[mask]
            logits = student(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            if cfg_train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg_train.grad_clip)
            optimizer.step()
            batch_losses.append(loss.item())
        return sum(batch_losses) / len(batch_losses) if batch_losses else 0.0

    for epoch in range(cfg_train.epochs):
        t_loss = _run_train_epoch()
        train_losses.append(t_loss)

        v_loss, v_acc = _val_epoch(student, val_loader, criterion, device)
        val_losses.append(v_loss)
        val_accs.append(v_acc)

        if scheduler is not None:
            scheduler.step()

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(student.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                student.load_state_dict(
                    torch.load(ckpt_path, map_location=device, weights_only=True)
                )
                Path(ckpt_path).unlink(missing_ok=True)
                return {
                    "train_loss": train_losses,
                    "val_loss": val_losses,
                    "val_acc": val_accs,
                    "best_epoch": best_epoch,
                    "stopped_early": True,
                }

    student.load_state_dict(
        torch.load(ckpt_path, map_location=device, weights_only=True)
    )
    Path(ckpt_path).unlink(missing_ok=True)

    return {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_acc": val_accs,
        "best_epoch": best_epoch,
        "stopped_early": False,
    }
