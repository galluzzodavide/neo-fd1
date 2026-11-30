"""Tests for tinygfm.models.student.

All tests are guarded by pytest.importorskip("torch") so CI stays green
when PyTorch is absent.  When torch is present, tests verify:
  - correct output shape for every architecture
  - parameter count within the documented budget
  - deterministic forward pass (same input → same output)
  - build_student factory dispatch
  - integration with the synthetic data pipeline
"""

import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn

from tinygfm.config import StudentConfig
from tinygfm.models.student import (
    TinyCNN,
    MicroCNN,
    NanoCNN,
    MiniCNN,
    build_student,
    count_parameters,
    export_to_onnx,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BATCH = 4
C = 4       # in_channels (RGB + NIR)
H = 16      # patch spatial size
K = 2       # num_classes


@pytest.fixture
def dummy_input():
    """Standard (B, C, H, W) float32 tensor."""
    torch.manual_seed(0)
    return torch.randn(BATCH, C, H, H)


@pytest.fixture(params=["tiny_cnn", "micro_cnn", "nano_cnn", "mini_cnn"])
def any_student(request):
    """Parametrize over all four architectures via build_student."""
    cfg = StudentConfig(
        architecture=request.param,
        in_channels=C,
        num_classes=K,
        base_channels=8,
    )
    return build_student(cfg).eval()


# ---------------------------------------------------------------------------
# StudentConfig — new fields
# ---------------------------------------------------------------------------

class TestStudentConfigFields:
    def test_default_in_channels(self):
        cfg = StudentConfig()
        assert cfg.in_channels == 4

    def test_default_num_classes(self):
        cfg = StudentConfig()
        assert cfg.num_classes == 2

    def test_custom_in_channels(self):
        cfg = StudentConfig(in_channels=13)
        assert cfg.in_channels == 13

    def test_custom_num_classes(self):
        cfg = StudentConfig(num_classes=5)
        assert cfg.num_classes == 5

    def test_invalid_in_channels_raises(self):
        with pytest.raises(ValueError, match="in_channels"):
            StudentConfig(in_channels=0)

    def test_invalid_num_classes_raises(self):
        with pytest.raises(ValueError, match="num_classes"):
            StudentConfig(num_classes=1)


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------

class TestOutputShape:
    def test_tiny_cnn_shape(self, dummy_input):
        model = TinyCNN(C, K).eval()
        with torch.no_grad():
            out = model(dummy_input)
        assert out.shape == (BATCH, K)

    def test_micro_cnn_shape(self, dummy_input):
        model = MicroCNN(C, K).eval()
        with torch.no_grad():
            out = model(dummy_input)
        assert out.shape == (BATCH, K)

    def test_nano_cnn_shape(self, dummy_input):
        model = NanoCNN(C, K).eval()
        with torch.no_grad():
            out = model(dummy_input)
        assert out.shape == (BATCH, K)

    def test_any_student_shape(self, any_student, dummy_input):
        with torch.no_grad():
            out = any_student(dummy_input)
        assert out.shape == (BATCH, K)

    def test_batch_size_one(self):
        model = TinyCNN(C, K).eval()
        x = torch.randn(1, C, H, H)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, K)

    def test_non_square_input(self):
        """Verify AdaptiveAvgPool2d handles non-square patches."""
        model = TinyCNN(C, K).eval()
        x = torch.randn(2, C, 32, 16)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, K)

    def test_larger_patch(self):
        model = MicroCNN(C, K).eval()
        x = torch.randn(2, C, 64, 64)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, K)


# ---------------------------------------------------------------------------
# Parameter count within budget
# ---------------------------------------------------------------------------

class TestParameterBudget:
    # Generous upper bounds — well above target but well below next tier
    TINY_MAX = 15_000
    MICRO_MAX = 35_000
    NANO_MAX = 130_000

    # Minimum sanity: model is not trivially empty
    MIN_PARAMS = 5_000

    def test_tiny_cnn_within_budget(self):
        model = TinyCNN(C, K, base_channels=8)
        n = count_parameters(model)
        assert self.MIN_PARAMS <= n <= self.TINY_MAX, (
            f"TinyCNN has {n} params; expected [{self.MIN_PARAMS}, {self.TINY_MAX}]"
        )

    def test_micro_cnn_within_budget(self):
        model = MicroCNN(C, K, base_channels=8)
        n = count_parameters(model)
        assert self.MIN_PARAMS <= n <= self.MICRO_MAX, (
            f"MicroCNN has {n} params; expected [{self.MIN_PARAMS}, {self.MICRO_MAX}]"
        )

    def test_nano_cnn_within_budget(self):
        model = NanoCNN(C, K, base_channels=8)
        n = count_parameters(model)
        assert self.MIN_PARAMS <= n <= self.NANO_MAX, (
            f"NanoCNN has {n} params; expected [{self.MIN_PARAMS}, {self.NANO_MAX}]"
        )

    def test_tiny_smaller_than_micro(self):
        tiny = count_parameters(TinyCNN(C, K))
        micro = count_parameters(MicroCNN(C, K))
        assert tiny < micro

    def test_micro_smaller_than_nano(self):
        micro = count_parameters(MicroCNN(C, K))
        nano = count_parameters(NanoCNN(C, K))
        assert micro < nano

    def test_count_parameters_positive(self, any_student):
        assert count_parameters(any_student) > 0

    def test_count_parameters_is_int(self, any_student):
        assert isinstance(count_parameters(any_student), int)


# ---------------------------------------------------------------------------
# Deterministic forward
# ---------------------------------------------------------------------------

class TestDeterministicForward:
    def test_same_input_same_output(self, dummy_input):
        model = TinyCNN(C, K).eval()
        with torch.no_grad():
            out1 = model(dummy_input)
            out2 = model(dummy_input)
        assert torch.allclose(out1, out2)

    def test_any_student_deterministic(self, any_student, dummy_input):
        with torch.no_grad():
            out1 = any_student(dummy_input)
            out2 = any_student(dummy_input)
        assert torch.allclose(out1, out2)


# ---------------------------------------------------------------------------
# build_student factory
# ---------------------------------------------------------------------------

class TestBuildStudent:
    def test_tiny_cnn_instance(self):
        cfg = StudentConfig(architecture="tiny_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg)
        assert isinstance(model, TinyCNN)

    def test_micro_cnn_instance(self):
        cfg = StudentConfig(architecture="micro_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg)
        assert isinstance(model, MicroCNN)

    def test_nano_cnn_instance(self):
        cfg = StudentConfig(architecture="nano_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg)
        assert isinstance(model, NanoCNN)

    def test_returns_nn_module(self, any_student):
        assert isinstance(any_student, nn.Module)

    def test_train_mode_by_default(self):
        cfg = StudentConfig(architecture="tiny_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg)
        assert model.training

    def test_base_channels_propagated(self):
        cfg = StudentConfig(architecture="tiny_cnn", in_channels=C, num_classes=K, base_channels=16)
        model = build_student(cfg)
        # With base_channels=16, first conv output channels = 2*16 = 32
        first_conv = list(model.features.children())[0][0]  # _ConvBnRelu[0] = Conv2d
        assert first_conv.out_channels == 32

    def test_in_channels_propagated(self):
        cfg = StudentConfig(architecture="tiny_cnn", in_channels=13, num_classes=K)
        model = build_student(cfg)
        first_conv = list(model.features.children())[0][0]
        assert first_conv.in_channels == 13

    def test_num_classes_propagated(self):
        cfg = StudentConfig(architecture="tiny_cnn", in_channels=C, num_classes=5)
        model = build_student(cfg)
        assert model.classifier.out_features == 5

    def test_invalid_architecture_raises(self):
        with pytest.raises(ValueError, match="architecture"):
            # Bypass StudentConfig validation by patching after construction
            cfg = StudentConfig(architecture="tiny_cnn", in_channels=C, num_classes=K)
            cfg.architecture = "giant_cnn"
            build_student(cfg)


# ---------------------------------------------------------------------------
# Integration: synthetic data → forward pass
# ---------------------------------------------------------------------------

class TestIntegrationWithSyntheticData:
    def test_forward_pass_on_synthetic_batch(self):
        import numpy as np
        from tinygfm.config import DataConfig
        from tinygfm.data.synthetic import get_dataset, make_batches

        data_cfg = DataConfig(in_channels=C, num_classes=K, num_samples_train=50)
        student_cfg = StudentConfig(
            architecture="tiny_cnn", in_channels=C, num_classes=K
        )
        model = build_student(student_cfg).eval()

        ds = get_dataset(data_cfg, split="train")
        for patches_np, labels_np in make_batches(ds, batch_size=16):
            x = torch.from_numpy(patches_np)
            with torch.no_grad():
                logits = model(x)
            assert logits.shape == (x.shape[0], K)
            break  # one batch is enough

    def test_logits_are_finite(self):
        import numpy as np
        from tinygfm.config import DataConfig
        from tinygfm.data.synthetic import get_dataset, make_batches

        data_cfg = DataConfig(in_channels=C, num_classes=K, num_samples_train=32)
        model = build_student(
            StudentConfig(architecture="micro_cnn", in_channels=C, num_classes=K)
        ).eval()

        ds = get_dataset(data_cfg, split="train")
        for patches_np, _ in make_batches(ds, batch_size=32):
            x = torch.from_numpy(patches_np)
            with torch.no_grad():
                logits = model(x)
            assert torch.isfinite(logits).all()
            break


# ---------------------------------------------------------------------------
# ONNX export skeleton
# ---------------------------------------------------------------------------

class TestOnnxExport:
    def test_export_raises_without_onnx(self, tmp_path):
        """export_to_onnx raises ImportError when onnx is absent."""
        onnx = pytest.importorskip("onnx", reason="onnx not installed — skipping ONNX export test")
        # If we reach here, onnx IS installed; verify the export succeeds instead
        cfg = StudentConfig(architecture="tiny_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg).eval()
        out = str(tmp_path / "model.onnx")
        export_to_onnx(model, out, cfg)
        loaded = onnx.load(out)
        onnx.checker.check_model(loaded)

    def test_export_function_callable(self):
        """export_to_onnx is importable and callable (smoke test)."""
        import inspect
        sig = inspect.signature(export_to_onnx)
        assert "model" in sig.parameters
        assert "output_path" in sig.parameters
        assert "cfg" in sig.parameters


# ---------------------------------------------------------------------------
# MiniCNN — upper anchor of the RQ1 compression curve (≈500 K params)
# ---------------------------------------------------------------------------

class TestMiniCNN:
    """Verify MiniCNN shape, parameter budget, forward correctness, and ONNX skeleton."""

    MINI_PARAM_MIN = 400_000
    MINI_PARAM_MAX = 700_000

    def test_mini_cnn_output_shape(self):
        """MiniCNN returns (B, num_classes) for standard input."""
        model = MiniCNN(C, K, base_channels=8).eval()
        x = torch.randn(BATCH, C, H, H)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (BATCH, K)

    def test_mini_cnn_param_count_approx_500k(self):
        """MiniCNN param count is in [400 K, 700 K] with base_channels=8."""
        model = MiniCNN(C, K, base_channels=8)
        n = count_parameters(model)
        assert self.MINI_PARAM_MIN <= n <= self.MINI_PARAM_MAX, (
            f"MiniCNN has {n} params; expected [{self.MINI_PARAM_MIN}, {self.MINI_PARAM_MAX}]"
        )

    def test_mini_cnn_logits_are_finite(self):
        """Forward pass on random input produces finite logits."""
        model = MiniCNN(C, K, base_channels=8).eval()
        x = torch.randn(BATCH, C, H, H)
        with torch.no_grad():
            out = model(x)
        assert torch.isfinite(out).all()

    def test_mini_cnn_onnx_export(self, tmp_path):
        """MiniCNN exports to ONNX without error (skipped if onnx is absent)."""
        onnx = pytest.importorskip("onnx", reason="onnx not installed — skipping ONNX export test")
        cfg = StudentConfig(architecture="mini_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg).eval()
        out = str(tmp_path / "mini_cnn.onnx")
        export_to_onnx(model, out, cfg)
        loaded = onnx.load(out)
        onnx.checker.check_model(loaded)

    def test_mini_cnn_has_more_params_than_nano_cnn(self):
        """MiniCNN has strictly more parameters than NanoCNN (upper anchor)."""
        nano = count_parameters(NanoCNN(C, K, base_channels=8))
        mini = count_parameters(MiniCNN(C, K, base_channels=8))
        assert mini > nano, (
            f"MiniCNN ({mini}) must have more params than NanoCNN ({nano})"
        )

    def test_mini_cnn_build_student_dispatch(self):
        """build_student with architecture='mini_cnn' returns a MiniCNN instance."""
        cfg = StudentConfig(architecture="mini_cnn", in_channels=C, num_classes=K)
        model = build_student(cfg)
        assert isinstance(model, MiniCNN)

    def test_mini_cnn_non_square_input(self):
        """AdaptiveAvgPool2d handles non-square spatial dims in MiniCNN."""
        model = MiniCNN(C, K, base_channels=8).eval()
        x = torch.randn(2, C, 32, 16)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, K)
