"""Evaluation metrics for patch-level classification.

All functions accept array-like y_true / y_pred with integer class labels.
Label value -1 is treated as *unlabeled* and silently skipped in evaluate().

Public API
----------
accuracy(y_true, y_pred) -> float
f1_macro(y_true, y_pred) -> float
cohen_kappa(y_true, y_pred) -> float
confusion_matrix(y_true, y_pred, num_classes) -> np.ndarray  shape (K, K)
evaluate(student, dataloader, device) -> dict
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader


def confusion_matrix(
    y_true: "np.ndarray | list",
    y_pred: "np.ndarray | list",
    num_classes: int,
) -> np.ndarray:
    """Return a (num_classes × num_classes) integer confusion matrix.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.
        num_classes: Number of classes K; matrix shape is (K, K).

    Returns:
        cm: cm[i, j] = number of samples with true label i predicted as j.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.ravel(), y_pred.ravel()):
        cm[t, p] += 1
    return cm


def accuracy(
    y_true: "np.ndarray | list",
    y_pred: "np.ndarray | list",
) -> float:
    """Overall accuracy: fraction of correctly classified samples.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.

    Returns:
        Scalar in [0, 1].  Returns 0.0 on empty input.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def f1_macro(
    y_true: "np.ndarray | list",
    y_pred: "np.ndarray | list",
) -> float:
    """Macro-averaged F1 score.

    For each class c: F1_c = 2*TP / (2*TP + FP + FN).
    Classes with zero support (no true samples) are excluded from the average.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.

    Returns:
        Scalar in [0, 1].  Returns 0.0 on empty input.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return 0.0

    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1_scores = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        if denom == 0:
            continue
        f1_scores.append(2 * tp / denom)

    if not f1_scores:
        return 0.0
    return float(np.mean(f1_scores))


def cohen_kappa(
    y_true: "np.ndarray | list",
    y_pred: "np.ndarray | list",
) -> float:
    """Cohen's kappa coefficient.

    κ = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and p_e
    is expected agreement under independence.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.

    Returns:
        Scalar in (-inf, 1].  Returns 0.0 on empty input.
        Returns 1.0 on perfect agreement; near 0 on chance-level agreement.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = y_true.size
    if n == 0:
        return 0.0

    classes = np.unique(np.concatenate([y_true, y_pred]))
    k = len(classes)
    # Build confusion matrix over detected classes
    class_to_idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((k, k), dtype=np.float64)
    for t, p in zip(y_true.ravel(), y_pred.ravel()):
        cm[class_to_idx[t], class_to_idx[p]] += 1

    p_o = np.trace(cm) / n
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    p_e = float(np.dot(row_sums, col_sums)) / (n * n)

    if abs(1.0 - p_e) < 1e-12:
        # All predictions agree perfectly by chance (degenerate case)
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def evaluate(
    student: "nn.Module",
    dataloader: "DataLoader",
    device: "torch.device | str",
) -> dict:
    """Run inference and compute all classification metrics.

    Samples with label -1 are silently skipped (unlabeled).

    Args:
        student: PyTorch model in eval mode; accepts (B, C, H, W) → (B, K) logits.
        dataloader: Yields (x, y) batches; y may contain -1 for unlabeled.
        device: Target device for inference.

    Returns:
        dict with keys:
            accuracy    (float)
            f1_macro    (float)
            cohen_kappa (float)
            confusion_matrix (np.ndarray, shape (K, K))
            n_samples   (int)  — number of labeled samples evaluated
    """
    import torch

    student = student.to(device)
    student.eval()

    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    with torch.no_grad():
        for batch in dataloader:
            x, y = batch
            x = x.to(device)
            y_np = y.numpy() if hasattr(y, "numpy") else np.asarray(y)

            labeled_mask = y_np != -1
            if not labeled_mask.any():
                continue

            logits = student(x)
            preds = logits.argmax(dim=1).cpu().numpy()

            all_true.append(y_np[labeled_mask])
            all_pred.append(preds[labeled_mask])

    if not all_true:
        num_classes = _infer_num_classes(student)
        return {
            "accuracy": 0.0,
            "f1_macro": 0.0,
            "cohen_kappa": 0.0,
            "confusion_matrix": np.zeros((num_classes, num_classes), dtype=np.int64),
            "n_samples": 0,
        }

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    num_classes = _infer_num_classes(student)

    return {
        "accuracy": accuracy(y_true, y_pred),
        "f1_macro": f1_macro(y_true, y_pred),
        "cohen_kappa": cohen_kappa(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes),
        "n_samples": int(y_true.size),
    }


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _infer_num_classes(model: "nn.Module") -> int:
    """Return the output size of the last Linear layer, or 2 as fallback."""
    import torch.nn as nn
    last_linear = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is not None:
        return last_linear.out_features
    return 2
