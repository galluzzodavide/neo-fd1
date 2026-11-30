"""Knowledge distillation losses and pipelines."""

from tinygfm.distill.losses import (
    feature_mse,
    feature_cosine,
    logit_kl,
    combined_loss,
    ProjectorMLP,
)
from tinygfm.distill.trainer import distill_epoch, distill_fit
from tinygfm.distill.ssl import (
    EMATeacher,
    SSLHead,
    ca_dssl_loss,
    ssl_distill_epoch,
)

__all__ = [
    "feature_mse",
    "feature_cosine",
    "logit_kl",
    "combined_loss",
    "ProjectorMLP",
    "distill_epoch",
    "distill_fit",
    "EMATeacher",
    "SSLHead",
    "ca_dssl_loss",
    "ssl_distill_epoch",
]
