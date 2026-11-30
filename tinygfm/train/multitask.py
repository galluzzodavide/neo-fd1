"""Multi-task supervised training for student CNN models.

A shared backbone is paired with per-task classification heads; all tasks
contribute equally to the total cross-entropy loss during training.

Public API
----------
MultiTaskStudent                         — backbone + nn.ModuleDict of nn.Linear heads
build_multitask_student(...)             -> MultiTaskStudent
multitask_fit(model, train, val, cfg)   -> dict
multitask_evaluate(model, val, device)  -> dict[str, dict]
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List, Union

import torch
import torch.nn as nn

from tinygfm.config import TrainConfig


class MultiTaskStudent(nn.Module):
    """Shared backbone with one linear classification head per task.

    Args:
        backbone: Feature extractor; should output ``(B, feat_dim, 1, 1)`` or
            ``(B, feat_dim)`` tensors (e.g. ``student.features`` from any student CNN).
        task_heads: Mapping task-name → ``nn.Linear`` head.  Each head's
            ``in_features`` must equal the flattened backbone output dimension.
    """

    def __init__(
        self,
        backbone: nn.Module,
        task_heads: Dict[str, nn.Linear],
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.task_heads = nn.ModuleDict(task_heads)

    @property
    def task_names(self) -> List[str]:
        """Ordered list of task keys (insertion order)."""
        return list(self.task_heads.keys())

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode *x* and return per-task logits.

        Args:
            x: ``(B, C, H, W)`` float32 input tensor.

        Returns:
            Dict mapping each task name → ``(B, num_classes)`` logit tensor.
        """
        feat = self.backbone(x).flatten(1)  # (B, feat_dim)
        return {name: head(feat) for name, head in self.task_heads.items()}


def build_multitask_student(
    backbone: nn.Module,
    task_names: List[str],
    num_classes_per_task: Union[Dict[str, int], int],
    feat_dim: int,
) -> MultiTaskStudent:
    """Construct a :class:`MultiTaskStudent` from an existing backbone.

    Args:
        backbone: Feature extractor module (e.g. ``student.features``).
        task_names: Ordered list of task identifiers; must not be empty.
        num_classes_per_task: Either a dict mapping task-name → num_classes,
            or a single int applied to every task.
        feat_dim: Flattened backbone output dimension (must match backbone).

    Returns:
        :class:`MultiTaskStudent` on CPU in train mode.

    Raises:
        ValueError: If *task_names* is empty.
    """
    if not task_names:
        raise ValueError("task_names must not be empty")

    if isinstance(num_classes_per_task, int):
        nc: Dict[str, int] = {name: num_classes_per_task for name in task_names}
    else:
        nc = dict(num_classes_per_task)

    heads: Dict[str, nn.Linear] = {name: nn.Linear(feat_dim, nc[name]) for name in task_names}
    return MultiTaskStudent(backbone, heads)


def multitask_fit(
    model: MultiTaskStudent,
    train_loader,
    val_loader,
    cfg_train: TrainConfig,
) -> dict:
    """Multi-task supervised training loop with scheduler and early stopping.

    All tasks share the same label tensor ``y`` per batch; each task's
    cross-entropy loss is computed independently and the total loss is their
    sum.  Early stopping monitors the sum of per-task validation losses.
    Best weights are saved to a temp checkpoint and restored before returning.

    Args:
        model: :class:`MultiTaskStudent` to train (modified in place).
        train_loader: DataLoader yielding ``(x, y)`` batches.
        val_loader: DataLoader yielding ``(x, y)`` validation batches.
        cfg_train: Training hyper-parameters (lr, epochs, scheduler,
            patience, grad_clip, device, weight_decay).

    Returns:
        dict with keys:

        - ``train_loss``:   ``list[float]`` per-epoch mean total training loss.
        - ``val_loss``:     ``list[float]`` per-epoch mean total validation loss.
        - ``val_acc``:      ``list[float]`` per-epoch accuracy averaged across tasks.
        - ``best_epoch``:   ``int`` 0-indexed epoch with lowest total val_loss.
        - ``stopped_early``: ``bool`` True if early stopping triggered.
    """
    device = cfg_train.device
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg_train.lr, weight_decay=cfg_train.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    task_names = model.task_names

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
    val_accs: list[float] = []

    best_val_loss = math.inf
    best_epoch = 0
    no_improve = 0

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp_f:
        ckpt_path = tmp_f.name
    torch.save(model.state_dict(), ckpt_path)

    for epoch in range(cfg_train.epochs):
        # ---- Training pass ----
        model.train()
        batch_losses: list[float] = []

        for batch in train_loader:
            x, y = batch[0], batch[1]
            x = x.to(device).float()
            y = y.to(device)

            mask = y >= 0
            if not mask.any():
                continue
            x, y = x[mask], y[mask]

            logits_dict = model(x)
            total_loss = sum(criterion(logits_dict[t], y) for t in task_names)

            optimizer.zero_grad()
            total_loss.backward()
            if cfg_train.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg_train.grad_clip)
            optimizer.step()
            batch_losses.append(total_loss.item())

        train_losses.append(sum(batch_losses) / len(batch_losses) if batch_losses else 0.0)

        # ---- Validation pass ----
        v_loss, v_acc = _mt_val_pass(model, val_loader, criterion, task_names, device)
        val_losses.append(v_loss)
        val_accs.append(v_acc)

        if scheduler is not None:
            scheduler.step()

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= cfg_train.patience:
                model.load_state_dict(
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

    model.load_state_dict(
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


def multitask_evaluate(
    model: MultiTaskStudent,
    val_loader,
    device: str,
) -> Dict[str, dict]:
    """Evaluate a :class:`MultiTaskStudent` on each task independently.

    Each task is wrapped in a thin ``nn.Module`` adapter so the existing
    :func:`~tinygfm.eval.metrics.evaluate` function can be reused without
    modification.

    Args:
        model: Trained :class:`MultiTaskStudent`.
        val_loader: DataLoader yielding ``(x, y)`` batches.
        device: Torch device string.

    Returns:
        Dict mapping task-name → metric dict
        (keys: ``accuracy``, ``f1_macro``, ``cohen_kappa``,
        ``confusion_matrix``, ``n_samples``).
    """
    from tinygfm.eval.metrics import evaluate

    results: Dict[str, dict] = {}
    for task_name in model.task_names:
        wrapper = _SingleTaskWrapper(model, task_name)
        results[task_name] = evaluate(wrapper, val_loader, device)
    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _mt_val_pass(
    model: MultiTaskStudent,
    val_loader,
    criterion: nn.Module,
    task_names: list,
    device: str,
) -> tuple[float, float]:
    """One multi-task validation pass (no gradient).

    Args:
        model: Evaluated in eval mode.
        val_loader: DataLoader yielding ``(x, y)`` batches.
        criterion: Loss function applied per task.
        task_names: Ordered list of task identifiers in *model*.
        device: Torch device string.

    Returns:
        ``(mean_total_loss, mean_accuracy_across_tasks)`` tuple.
    """
    model.eval()
    v_batch_losses: list[float] = []
    v_correct_sum = 0
    v_total = 0

    with torch.no_grad():
        for batch in val_loader:
            x, y = batch[0], batch[1]
            x = x.to(device).float()
            y = y.to(device)

            mask = y >= 0
            if not mask.any():
                continue
            x, y = x[mask], y[mask]

            logits_dict = model(x)
            total_loss = sum(criterion(logits_dict[t], y) for t in task_names)
            v_batch_losses.append(total_loss.item())

            v_correct_sum += sum(
                int((logits_dict[t].argmax(1) == y).sum())
                for t in task_names
            )
            v_total += y.size(0) * len(task_names)

    v_loss = sum(v_batch_losses) / len(v_batch_losses) if v_batch_losses else 0.0
    v_acc = v_correct_sum / v_total if v_total > 0 else 0.0
    return v_loss, v_acc


class _SingleTaskWrapper(nn.Module):
    """Expose a single task head's logits from a MultiTaskStudent."""

    def __init__(self, mt_model: MultiTaskStudent, task_name: str) -> None:
        super().__init__()
        self._mt = mt_model
        self._task = task_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._mt(x)[self._task]
