"""Knowledge distillation loss functions and feature projector.

Used during teacher→student distillation to align feature representations
and soft classification targets.  All loss functions expect tensors that are
already in the same device and in the correct dimension (student features
should be passed through :class:`ProjectorMLP` before calling feature losses).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Feature-space losses
# ---------------------------------------------------------------------------

def feature_mse(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Mean squared error between projected student and teacher feature vectors.

    Args:
        student: ``(B, D)`` float32 tensor — projected student features.
        teacher: ``(B, D)`` float32 tensor — frozen teacher features, same ``D``.

    Returns:
        Scalar MSE loss.
    """
    return F.mse_loss(student, teacher)


def feature_cosine(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Cosine-distance loss: ``1 − mean(cosine_similarity)``.

    Returns 0 when student and teacher features are perfectly aligned,
    and at most 2 when they point in opposite directions.

    Args:
        student: ``(B, D)`` projected student features.
        teacher: ``(B, D)`` teacher features.

    Returns:
        Scalar in ``[0, 2]``.
    """
    cos_sim = F.cosine_similarity(student, teacher, dim=-1)  # (B,)
    return 1.0 - cos_sim.mean()


# ---------------------------------------------------------------------------
# Logit-space loss (Hinton et al., 2015)
# ---------------------------------------------------------------------------

def logit_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """KL-divergence loss on temperature-softened classification logits.

    Follows Hinton et al. (2015): the raw KL loss is multiplied by ``T²``
    to compensate for the gradient scaling introduced by temperature.

    Args:
        student_logits: ``(B, C)`` raw student logits.
        teacher_logits: ``(B, C)`` raw teacher logits (should be detached).
        temperature: Softening temperature ``T > 0``.

    Returns:
        Scalar KL-divergence loss scaled by ``T²``.
    """
    T = temperature
    s_log_probs = F.log_softmax(student_logits / T, dim=-1)
    t_probs = F.softmax(teacher_logits / T, dim=-1)
    kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")
    return kl * (T * T)


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------

def combined_loss(
    student_feats: torch.Tensor,
    teacher_feats: torch.Tensor,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
    lambda_kd: float = 0.5,
) -> torch.Tensor:
    """Weighted combination of feature-MSE and logit-KL distillation losses.

    ``combined = lambda_kd * logit_kl + (1 - lambda_kd) * feature_mse``

    Args:
        student_feats: ``(B, D)`` projected student features.
        teacher_feats: ``(B, D)`` teacher features.
        student_logits: ``(B, C)`` student classification logits.
        teacher_logits: ``(B, C)`` teacher classification logits.
        temperature: KL-divergence softening temperature.
        lambda_kd: Weight of the logit-KL term; ``(1-lambda_kd)`` weights
            the feature-MSE term.  Must be in ``[0, 1]``.

    Returns:
        Scalar combined distillation loss.
    """
    feat_loss = feature_mse(student_feats, teacher_feats)
    kl_loss = logit_kl(student_logits, teacher_logits, temperature)
    return lambda_kd * kl_loss + (1.0 - lambda_kd) * feat_loss


# ---------------------------------------------------------------------------
# Projector MLP
# ---------------------------------------------------------------------------

class ProjectorMLP(nn.Module):
    """Two-layer MLP that projects student features into teacher feature space.

    Architecture: ``Linear → LayerNorm → GELU → Linear``

    The projector is the only part of the distillation pipeline that is
    *trained* (teacher is frozen; student backbone and head train normally).

    Args:
        in_dim: Student feature dimension.
        out_dim: Teacher feature dimension.
        hidden_dim: Width of the intermediate layer (``DistillConfig.projector_dim``).
    """

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(B, in_dim)`` student features to ``(B, out_dim)``."""
        return self.net(x)

    def __repr__(self) -> str:
        return (
            f"ProjectorMLP("
            f"in_dim={self.in_dim}, "
            f"out_dim={self.out_dim}, "
            f"hidden_dim={self.hidden_dim})"
        )
