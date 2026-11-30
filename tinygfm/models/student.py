"""Lightweight CNN student models for knowledge distillation on satellite patches.

Four canonical sizes (default base_channels=8, in_channels=4, num_classes=2):
  tiny_cnn  ≈  11 K parameters
  micro_cnn ≈  24 K parameters
  nano_cnn  ≈ 102 K parameters
  mini_cnn  ≈ 522 K parameters

All architectures accept (B, C, H, W) float32 tensors and return (B, num_classes)
logits.  Spatial size is unconstrained thanks to AdaptiveAvgPool2d(1).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tinygfm.config import StudentConfig


# ---------------------------------------------------------------------------
# Internal building block
# ---------------------------------------------------------------------------

class _ConvBnRelu(nn.Sequential):
    """Conv2d(bias=False) → BatchNorm2d → ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int = 3,
        stride: int = 1,
        padding: int = -1,
    ) -> None:
        if padding < 0:
            padding = kernel // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


# ---------------------------------------------------------------------------
# Architecture classes
# ---------------------------------------------------------------------------

class TinyCNN(nn.Module):
    """≈11 K param student CNN.

    Conv(C→2b)→BN→ReLU → Conv(2b→3b)→BN→ReLU → MaxPool(2) →
    Conv(3b→4b)→BN→ReLU → GAP → Linear(4b, K)

    Args:
        in_channels: Number of input spectral bands.
        num_classes: Number of output classes.
        base_channels: Channel width multiplier *b* (default 8).
    """

    def __init__(
        self, in_channels: int, num_classes: int, base_channels: int = 8
    ) -> None:
        super().__init__()
        b = base_channels
        self.features = nn.Sequential(
            _ConvBnRelu(in_channels, 2 * b),
            _ConvBnRelu(2 * b, 3 * b),
            nn.MaxPool2d(2),
            _ConvBnRelu(3 * b, 4 * b),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(4 * b, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) float32 tensor.

        Returns:
            (B, num_classes) logit tensor.
        """
        return self.classifier(self.features(x).flatten(1))


class MicroCNN(nn.Module):
    """≈24 K param student CNN.

    Conv(C→2b)→BN→ReLU → MaxPool(2) → Conv(2b→4b)→BN→ReLU →
    Conv(4b→8b)→BN→ReLU → MaxPool(2) → GAP → Linear(8b, K)

    Args:
        in_channels: Number of input spectral bands.
        num_classes: Number of output classes.
        base_channels: Channel width multiplier *b* (default 8).
    """

    def __init__(
        self, in_channels: int, num_classes: int, base_channels: int = 8
    ) -> None:
        super().__init__()
        b = base_channels
        self.features = nn.Sequential(
            _ConvBnRelu(in_channels, 2 * b),
            nn.MaxPool2d(2),
            _ConvBnRelu(2 * b, 4 * b),
            _ConvBnRelu(4 * b, 8 * b),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(8 * b, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) float32 tensor.

        Returns:
            (B, num_classes) logit tensor.
        """
        return self.classifier(self.features(x).flatten(1))


class NanoCNN(nn.Module):
    """≈102 K param student CNN.

    Conv(C→4b)→BN→ReLU → MaxPool(2) → Conv(4b→8b)→BN→ReLU →
    Conv(8b→16b)→BN→ReLU → MaxPool(2) → Conv(16b→8b, 1×1)→BN→ReLU →
    GAP → Linear(8b, K)

    Args:
        in_channels: Number of input spectral bands.
        num_classes: Number of output classes.
        base_channels: Channel width multiplier *b* (default 8).
    """

    def __init__(
        self, in_channels: int, num_classes: int, base_channels: int = 8
    ) -> None:
        super().__init__()
        b = base_channels
        self.features = nn.Sequential(
            _ConvBnRelu(in_channels, 4 * b),
            nn.MaxPool2d(2),
            _ConvBnRelu(4 * b, 8 * b),
            _ConvBnRelu(8 * b, 16 * b),
            nn.MaxPool2d(2),
            _ConvBnRelu(16 * b, 8 * b, kernel=1, padding=0),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(8 * b, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) float32 tensor.

        Returns:
            (B, num_classes) logit tensor.
        """
        return self.classifier(self.features(x).flatten(1))


class MiniCNN(nn.Module):
    """≈522 K param student CNN (anchor point for RQ1 compression curve).

    Conv(C→4b)→BN→ReLU → MaxPool(2) → Conv(4b→8b)→BN→ReLU →
    Conv(8b→16b)→BN→ReLU → MaxPool(2) → Conv(16b→32b)→BN→ReLU →
    Conv(32b→64b, 1×1)→BN→ReLU → GAP → Linear(64b, K)

    Args:
        in_channels: Number of input spectral bands.
        num_classes: Number of output classes.
        base_channels: Channel width multiplier *b* (default 8).
    """

    def __init__(
        self, in_channels: int, num_classes: int, base_channels: int = 8
    ) -> None:
        super().__init__()
        b = base_channels
        self.features = nn.Sequential(
            _ConvBnRelu(in_channels, 4 * b),
            nn.MaxPool2d(2),
            _ConvBnRelu(4 * b, 8 * b),
            _ConvBnRelu(8 * b, 16 * b),
            nn.MaxPool2d(2),
            _ConvBnRelu(16 * b, 32 * b),
            _ConvBnRelu(32 * b, 64 * b, kernel=1, padding=0),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64 * b, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) float32 tensor.

        Returns:
            (B, num_classes) logit tensor.
        """
        return self.classifier(self.features(x).flatten(1))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in *model*.

    Args:
        model: Any ``nn.Module``.

    Returns:
        Integer count of parameters where ``requires_grad=True``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_student(cfg: StudentConfig) -> nn.Module:
    """Instantiate a student CNN from a :class:`~tinygfm.config.StudentConfig`.

    Args:
        cfg: StudentConfig specifying architecture, base_channels,
             in_channels, and num_classes.

    Returns:
        An ``nn.Module`` ready for training (parameters on CPU, train mode).

    Raises:
        ValueError: If ``cfg.architecture`` is not a recognised value.
    """
    kwargs = dict(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
    )
    if cfg.architecture == "tiny_cnn":
        return TinyCNN(**kwargs)
    if cfg.architecture == "micro_cnn":
        return MicroCNN(**kwargs)
    if cfg.architecture == "nano_cnn":
        return NanoCNN(**kwargs)
    if cfg.architecture == "mini_cnn":
        return MiniCNN(**kwargs)
    raise ValueError(
        f"Unknown architecture {cfg.architecture!r}.  "
        f"Valid choices: {StudentConfig._VALID_ARCHS}"
    )


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    cfg: StudentConfig,
    opset_version: int = 17,
) -> None:
    """Export *model* to ONNX format.

    Args:
        model: Trained student model (eval mode recommended).
        output_path: Destination ``.onnx`` file path.
        cfg: StudentConfig used to build *model* (provides in_channels).
        opset_version: ONNX opset version (default 17).

    Raises:
        ImportError: If ``onnx`` package is not installed.
        RuntimeError: If the export fails.
    """
    try:
        import onnx  # noqa: F401 — presence check
    except ImportError as exc:
        raise ImportError(
            "The 'onnx' package is required for ONNX export.  "
            "Install it with: pip install onnx"
        ) from exc

    dummy = torch.zeros(1, cfg.in_channels, 16, 16)
    torch.onnx.export(
        model.eval(),
        dummy,
        output_path,
        opset_version=opset_version,
        input_names=["patches"],
        output_names=["logits"],
        dynamic_axes={"patches": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
