"""Domain shift metrics for the experimental evaluation (Capitolo 8 §8.5).

Implements three non-parametric metrics used to measure and track distribution
shift between source (Sentinel-2 training data) and target (on-board sensor) in
the thesis experiments.

Public API
----------
maximum_mean_discrepancy(X, Y, kernel="rbf") -> float
expected_calibration_error(probs, labels, n_bins=10) -> float
corruption_accuracy(model, dataset, corruptions, device) -> dict[str, float]
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Maximum Mean Discrepancy
# ---------------------------------------------------------------------------

def maximum_mean_discrepancy(
    X: np.ndarray,
    Y: np.ndarray,
    kernel: str = "rbf",
    gamma: float | None = None,
) -> float:
    """Non-parametric Maximum Mean Discrepancy between two feature sets.

    Uses the unbiased U-statistic estimator:

        MMD²(X, Y) = mean_{i≠j} k(x_i, x_j)
                   - 2 · mean_{i,j} k(x_i, y_j)
                   + mean_{i≠j} k(y_i, y_j)

    Args:
        X: Feature matrix, shape ``(N, D)`` float.
        Y: Feature matrix, shape ``(M, D)`` float.
        kernel: ``"rbf"`` (Gaussian) or ``"linear"``.
        gamma: RBF bandwidth; defaults to ``1 / D`` when ``None``.

    Returns:
        Scalar MMD² (float).  The unbiased estimator can be slightly negative
        for small samples from the same distribution.

    Raises:
        ValueError: If dimensions mismatch or kernel name is unknown.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays of shape (N, D)")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"X and Y must have the same feature dimension; "
            f"got {X.shape[1]} vs {Y.shape[1]}"
        )

    D = X.shape[1]
    N = X.shape[0]
    M = Y.shape[0]

    if kernel == "rbf":
        g = 1.0 / D if gamma is None else float(gamma)
        k_XX = _rbf_kernel(X, X, g)
        k_YY = _rbf_kernel(Y, Y, g)
        k_XY = _rbf_kernel(X, Y, g)
    elif kernel == "linear":
        k_XX = X @ X.T
        k_YY = Y @ Y.T
        k_XY = X @ Y.T
    else:
        raise ValueError(
            f"Unknown kernel {kernel!r}.  Supported values: 'rbf', 'linear'."
        )

    # Unbiased: exclude diagonal (self-similarities) from k_XX and k_YY
    if N > 1:
        k_XX_copy = k_XX.copy()
        np.fill_diagonal(k_XX_copy, 0.0)
        xx = k_XX_copy.sum() / (N * (N - 1))
    else:
        xx = 0.0

    if M > 1:
        k_YY_copy = k_YY.copy()
        np.fill_diagonal(k_YY_copy, 0.0)
        yy = k_YY_copy.sum() / (M * (M - 1))
    else:
        yy = 0.0

    xy = k_XY.mean()
    return float(xx - 2.0 * xy + yy)


def _rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    """Gaussian kernel matrix between rows of A (N×D) and B (M×D) → (N×M)."""
    sq_A = (A ** 2).sum(axis=1, keepdims=True)   # (N, 1)
    sq_B = (B ** 2).sum(axis=1, keepdims=True)   # (M, 1)
    sq_dist = sq_A + sq_B.T - 2.0 * (A @ B.T)   # (N, M)
    np.clip(sq_dist, 0.0, None, out=sq_dist)
    return np.exp(-gamma * sq_dist)


# ---------------------------------------------------------------------------
# Expected Calibration Error
# ---------------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    Partitions predictions into *n_bins* confidence bins; in each bin computes
    the gap between mean accuracy and mean confidence.  Returns the weighted
    average (weight = fraction of samples in the bin).

    Args:
        probs: Predicted probabilities.  Shape ``(N,)`` for binary classification
               (P(class=1) per sample) or ``(N, K)`` for K-class (softmax output).
        labels: Ground-truth integer class indices, shape ``(N,)``.
        n_bins: Number of equal-width bins spanning ``[0, 1]`` (default 10).

    Returns:
        ECE scalar in ``[0, 1]``.

    Raises:
        ValueError: If ``probs`` has unexpected shape or ``labels`` length mismatches.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    if probs.ndim == 2:
        pred_class = np.argmax(probs, axis=1)
        confidence = probs.max(axis=1)
    elif probs.ndim == 1:
        # Binary: probs[i] = P(class=1); confidence = max(p, 1-p)
        pred_class = (probs >= 0.5).astype(np.int64)
        confidence = np.where(probs >= 0.5, probs, 1.0 - probs)
    else:
        raise ValueError(
            f"probs must be 1-D or 2-D, got shape {probs.shape}"
        )

    n = labels.shape[0]
    if confidence.shape[0] != n:
        raise ValueError(
            "labels and probs must have the same number of samples; "
            f"got labels {n} vs probs {confidence.shape[0]}"
        )
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        # Include right edge in the last bin to catch confidence == 1.0
        if i == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        if not mask.any():
            continue
        bin_acc = float(np.mean(pred_class[mask] == labels[mask]))
        bin_conf = float(np.mean(confidence[mask]))
        bin_weight = float(mask.sum()) / n
        ece += bin_weight * abs(bin_acc - bin_conf)

    return float(ece)


# ---------------------------------------------------------------------------
# Corruption accuracy
# ---------------------------------------------------------------------------

def corruption_accuracy(
    model: object,
    dataset: Iterable,
    corruptions: List[Tuple[str, Callable]],
    device: object = "cpu",
) -> dict:
    """Run *model* on *dataset* under each corruption transform.

    Always includes a ``"clean"`` key (identity transform applied first).
    Each *transform* receives and returns a ``np.ndarray`` of shape ``(C, H, W)``.

    Args:
        model: ``torch.nn.Module`` accepting ``(1, C, H, W)`` tensors → ``(1, K)``
               logits.  Should be in eval mode.
        dataset: Iterable of ``(patch, label)`` pairs where ``patch`` is
                 ``np.ndarray`` ``(C, H, W)`` float32 and ``label`` is an int.
                 Samples with ``label == -1`` are silently skipped.
        corruptions: List of ``(name, transform)`` pairs to apply sequentially.
                     Each transform is ``Callable[[np.ndarray], np.ndarray]``.
        device: PyTorch device string or ``torch.device`` (default ``"cpu"``).

    Returns:
        ``dict[str, float]`` mapping corruption name → accuracy in ``[0, 1]``.
        Includes ``"clean"`` for the uncorrupted baseline.
    """
    import torch

    dev = torch.device(device)
    all_corruptions: List[Tuple[str, Callable]] = [("clean", _identity)] + list(
        corruptions
    )
    results: dict = {}

    # Pre-collect dataset items once to avoid re-iterating for each corruption
    items: list = [(patch, label) for patch, label in dataset if int(label) != -1]

    for name, transform in all_corruptions:
        correct = 0
        total = 0
        for patch, label in items:
            corrupted = transform(patch)
            x = torch.from_numpy(
                np.asarray(corrupted, dtype=np.float32)[None]  # (1, C, H, W)
            ).to(dev)
            with torch.no_grad():
                logit = model(x)
                pred = int(logit.argmax(dim=1).item())
            correct += int(pred == int(label))
            total += 1
        results[name] = float(correct / total) if total > 0 else 0.0

    return results


def _identity(x: np.ndarray) -> np.ndarray:
    return x
