"""CA-DSSL self-supervised pre-training baseline (baseline c in the thesis).

Implements the asymmetric EMA-teacher contrastive loop described in
§7.4 of Chapter 7.  This baseline isolates the contribution of the GFM
teacher from simple unsupervised pre-training: the same pool of unlabelled
patches is used, but the supervision signal comes from an EMA copy of the
student encoder rather than from a frozen GFM.

Public API
----------
EMATeacher      — Polyak-averaged copy of the student encoder (no gradient)
SSLHead         — Thin projection head (student side only, asymmetric design)
ca_dssl_loss    — Asymmetric cosine similarity loss with stop-grad on EMA side
ssl_distill_epoch — One epoch of CA-DSSL training
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# EMA teacher
# ---------------------------------------------------------------------------

class EMATeacher:
    """Exponential moving average copy of a student encoder.

    Maintains Polyak-averaged weights: θ_EMA ← τ·θ_EMA + (1−τ)·θ_student.
    Parameters never receive gradients; updated only via :meth:`update`.

    Args:
        student: Encoder module to copy and track.
        momentum: EMA decay τ ∈ (0, 1). Higher = slower update (default 0.999).
    """

    def __init__(self, student: nn.Module, momentum: float = 0.999) -> None:
        if not 0.0 < momentum < 1.0:
            raise ValueError(f"momentum must be in (0, 1), got {momentum}")
        self.momentum = momentum
        self.model: nn.Module = copy.deepcopy(student)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: nn.Module) -> None:
        """Polyak-average student weights into EMA model.

        Args:
            student: Current student encoder whose weights drive the update.
        """
        for ema_p, s_p in zip(self.model.parameters(), student.parameters()):
            ema_p.mul_(self.momentum).add_(s_p.detach(), alpha=1.0 - self.momentum)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the EMA encoder without gradient.

        Args:
            x: ``(B, C, H, W)`` input tensor.

        Returns:
            ``(B, D)`` feature vector (AdaptiveAvgPool2d(1) output, flattened).
        """
        self.model.eval()
        with torch.no_grad():
            return self.model.features(x).flatten(1)


# ---------------------------------------------------------------------------
# SSL projection head (student side only — asymmetric CA-DSSL design)
# ---------------------------------------------------------------------------

class SSLHead(nn.Module):
    """Asymmetric projection head for CA-DSSL.

    Only the student passes through this head; the EMA teacher uses raw
    encoder features directly.  The head preserves the feature dimension so
    that cosine similarity can be computed without reshaping.

    Architecture: ``Linear(D, D, bias=False) → LayerNorm(D)``

    Args:
        feature_dim: Encoder output dimension D.
    """

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(B, D)`` student features."""
        return self.net(x)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def ca_dssl_loss(
    z_student: torch.Tensor,
    z_ema: torch.Tensor,
) -> torch.Tensor:
    """Asymmetric cosine similarity loss (CA-DSSL).

    Maximises alignment between projected student features and stop-grad
    EMA teacher features.  The EMA target is always detached so that no
    gradient flows into the EMA encoder.

    Loss = −mean(cosine_similarity(z_student, stop_grad(z_ema)))

    A value of −1 indicates perfect alignment; 0 indicates orthogonal
    features.  Minimising this loss drives the student toward the EMA target.

    Args:
        z_student: ``(B, D)`` projected student features (requires grad).
        z_ema: ``(B, D)`` EMA teacher features; detached internally.

    Returns:
        Scalar loss in ``[−1, 1]``.
    """
    cos_sim = F.cosine_similarity(z_student, z_ema.detach(), dim=-1)  # (B,)
    return -cos_sim.mean()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def ssl_distill_epoch(
    student: nn.Module,
    ema_teacher: EMATeacher,
    ssl_head: SSLHead,
    dataloader: object,
    optimizer: object,
    device: str = "cpu",
) -> float:
    """One epoch of CA-DSSL self-supervised training.

    Per-batch steps:
    1. Extract student features and project with *ssl_head*.
    2. Extract EMA teacher features (stop_grad via :meth:`EMATeacher.encode`).
    3. Compute :func:`ca_dssl_loss` and back-propagate through student + ssl_head.
    4. Update the EMA teacher via Polyak averaging.

    The EMA teacher parameters must NOT be included in *optimizer*.

    Args:
        student: CNN with ``.features(x)`` returning ``(B, D, 1, 1)``
            (same contract as :func:`~tinygfm.distill.trainer.distill_epoch`).
        ema_teacher: :class:`EMATeacher` wrapping a copy of the student.
        ssl_head: :class:`SSLHead` applied to student features only.
        dataloader: Iterable yielding ``(x, ...)`` or just ``x`` per batch.
        optimizer: PyTorch optimiser over *student* and *ssl_head* parameters.
        device: Torch device string (default ``"cpu"``).

    Returns:
        Mean per-batch loss over the epoch. Returns ``0.0`` for empty loaders.
    """
    student.train()
    ssl_head.train()
    ema_teacher.model.eval()

    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:  # type: ignore[union-attr]
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        x = x.to(device).float()

        # Student path: encoder features → projection head
        s_feats = student.features(x).flatten(1)  # (B, D)
        z_s = ssl_head(s_feats)                    # (B, D), gradients flow

        # EMA teacher path: raw features, stop_grad
        z_ema = ema_teacher.encode(x)              # (B, D), detached

        loss = ca_dssl_loss(z_s, z_ema)

        optimizer.zero_grad()  # type: ignore[union-attr]
        loss.backward()
        optimizer.step()  # type: ignore[union-attr]

        ema_teacher.update(student)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches if n_batches > 0 else 0.0
