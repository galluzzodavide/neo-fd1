"""Tests for tinygfm.deploy.quantize.

Structure
---------
- TestQuantizePTQ   — output shape, module type, eval mode after quantisation
- TestBudgetCheck   — required keys, positive values, TinyCNN fits 128 KB,
                      false when budget exceeded, train-mode restoration
- TestExportCArray  — file non-empty, uint8_t declaration present,
                      stdint.h include present, works on quantized model
"""

from __future__ import annotations

import pytest

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch required")

if _HAS_TORCH:
    from tinygfm.deploy.quantize import budget_check, export_c_array, quantize_ptq
    from tinygfm.models.student import TinyCNN

# ---------------------------------------------------------------------------
# Helpers shared across test classes
# ---------------------------------------------------------------------------

_IN_CH = 4
_PATCH = 16
_CLASSES = 2
_BASE_CH = 8


def _make_tiny() -> "TinyCNN":
    return TinyCNN(in_channels=_IN_CH, num_classes=_CLASSES, base_channels=_BASE_CH)


def _make_loader(n: int = 8, batch: int = 4) -> "DataLoader":
    """Synthetic loader: balanced labels over _CLASSES."""
    x = torch.randn(n, _IN_CH, _PATCH, _PATCH)
    y = torch.arange(n) % _CLASSES
    return DataLoader(TensorDataset(x, y), batch_size=batch)


# ---------------------------------------------------------------------------
# TestQuantizePTQ
# ---------------------------------------------------------------------------

@needs_torch
class TestQuantizePTQ:
    def test_returns_nn_module(self) -> None:
        q = quantize_ptq(_make_tiny(), _make_loader(), device="cpu")
        assert isinstance(q, nn.Module)

    def test_output_shape_preserved(self) -> None:
        q = quantize_ptq(_make_tiny(), _make_loader(), device="cpu")
        x = torch.randn(3, _IN_CH, _PATCH, _PATCH)
        with torch.no_grad():
            out = q(x)
        assert out.shape == (3, _CLASSES)

    def test_output_is_float32(self) -> None:
        q = quantize_ptq(_make_tiny(), _make_loader(), device="cpu")
        x = torch.randn(2, _IN_CH, _PATCH, _PATCH)
        with torch.no_grad():
            out = q(x)
        assert out.dtype == torch.float32

    def test_model_in_eval_mode_after_quantization(self) -> None:
        q = quantize_ptq(_make_tiny(), _make_loader(), device="cpu")
        assert not q.training

    def test_single_sample_batch(self) -> None:
        q = quantize_ptq(_make_tiny(), _make_loader(), device="cpu")
        x = torch.randn(1, _IN_CH, _PATCH, _PATCH)
        with torch.no_grad():
            out = q(x)
        assert out.shape == (1, _CLASSES)

    def test_device_parameter_accepted(self) -> None:
        # device arg is kept for API symmetry; PTQ always runs on CPU
        q = quantize_ptq(_make_tiny(), _make_loader(), device=torch.device("cpu"))
        assert isinstance(q, nn.Module)


# ---------------------------------------------------------------------------
# TestBudgetCheck
# ---------------------------------------------------------------------------

@needs_torch
class TestBudgetCheck:
    def test_returns_required_keys(self) -> None:
        result = budget_check(_make_tiny(), max_flash_kb=128.0, max_ram_kb=128.0)
        assert set(result.keys()) == {"flash_kb", "ram_kb", "ok"}

    def test_flash_positive(self) -> None:
        result = budget_check(_make_tiny(), max_flash_kb=128.0, max_ram_kb=128.0)
        assert result["flash_kb"] > 0.0

    def test_ram_positive(self) -> None:
        result = budget_check(_make_tiny(), max_flash_kb=128.0, max_ram_kb=128.0)
        assert result["ram_kb"] > 0.0

    def test_tiny_cnn_fits_128kb_ram(self) -> None:
        result = budget_check(_make_tiny(), max_flash_kb=128.0, max_ram_kb=128.0)
        assert result["ok"] is True

    def test_ok_false_when_budget_exceeded(self) -> None:
        result = budget_check(_make_tiny(), max_flash_kb=0.001, max_ram_kb=0.001)
        assert result["ok"] is False

    def test_flash_less_than_ram_budget(self) -> None:
        # TinyCNN ≈11 K params → ≈10.7 KB flash; well within 128 KB
        result = budget_check(_make_tiny(), max_flash_kb=128.0, max_ram_kb=128.0)
        assert result["flash_kb"] < 128.0

    def test_restores_train_mode(self) -> None:
        model = _make_tiny()
        model.train()
        budget_check(model, max_flash_kb=128.0, max_ram_kb=128.0)
        assert model.training

    def test_leaves_eval_mode_unchanged(self) -> None:
        model = _make_tiny()
        model.eval()
        budget_check(model, max_flash_kb=128.0, max_ram_kb=128.0)
        assert not model.training


# ---------------------------------------------------------------------------
# TestExportCArray
# ---------------------------------------------------------------------------

@needs_torch
class TestExportCArray:
    def test_file_created(self, tmp_path) -> None:
        path = str(tmp_path / "weights.h")
        export_c_array(_make_tiny(), path)
        assert (tmp_path / "weights.h").exists()

    def test_file_nonempty(self, tmp_path) -> None:
        path = str(tmp_path / "weights.h")
        export_c_array(_make_tiny(), path)
        assert (tmp_path / "weights.h").stat().st_size > 0

    def test_contains_uint8_declaration(self, tmp_path) -> None:
        path = str(tmp_path / "weights.h")
        export_c_array(_make_tiny(), path)
        content = (tmp_path / "weights.h").read_text()
        assert "uint8_t" in content
        assert "model_weights" in content

    def test_contains_stdint_include(self, tmp_path) -> None:
        path = str(tmp_path / "weights.h")
        export_c_array(_make_tiny(), path)
        content = (tmp_path / "weights.h").read_text()
        assert "#include <stdint.h>" in content

    def test_array_size_matches_float_state_dict(self, tmp_path) -> None:
        model = _make_tiny()
        path = str(tmp_path / "weights.h")
        export_c_array(model, path)
        content = (tmp_path / "weights.h").read_text()
        # Extract size from declaration: ... model_weights[NNNN U]
        import re
        m = re.search(r"model_weights\[(\d+)U\]", content)
        assert m is not None
        declared_size = int(m.group(1))
        # state_dict includes BN running_mean/var (float) in addition to params;
        # int64 tensors (num_batches_tracked) are skipped → count only float tensors
        expected = sum(
            v.numel()
            for v in model.state_dict().values()
            if isinstance(v, torch.Tensor) and v.is_floating_point()
        )
        assert declared_size == expected

    def test_quantized_model_export_nonempty(self, tmp_path) -> None:
        model = _make_tiny()
        q = quantize_ptq(model, _make_loader(), device="cpu")
        path = str(tmp_path / "q_weights.h")
        export_c_array(q, path)
        assert (tmp_path / "q_weights.h").stat().st_size > 0
