"""Tests for tinygfm.distill.ssl — CA-DSSL baseline (c) implementation.

All tests are skipped when torch is absent.  Only random/synthetic tensors and
a tiny in-memory student model are used — no external data or downloads.

Structure
---------
TestEMATeacher        — init copies weights, update Polyak-averages, encode API
TestSSLHead           — dimension preservation, gradient flow
TestCADSSLLoss        — range, identical features, stop-grad on EMA side
TestSSLDistillEpoch   — returns float, finite loss, student params change
TestSSLConfig         — ssl_mode / ema_momentum validation in DistillConfig
TestSSLIntegration    — ssl_distill_epoch with a real build_student model
"""

from __future__ import annotations

import math
from typing import Iterator

import pytest

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")

if _HAS_TORCH:
    from tinygfm.config import DistillConfig, StudentConfig
    from tinygfm.distill.ssl import EMATeacher, SSLHead, ca_dssl_loss, ssl_distill_epoch
    from tinygfm.models.student import build_student


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

FEAT_DIM = 32
BATCH = 4


def _tiny_student() -> "nn.Module":
    cfg = StudentConfig(architecture="tiny_cnn", in_channels=4, num_classes=2, base_channels=8)
    return build_student(cfg)


def _make_loader(n_batches: int = 3) -> Iterator:
    """Yield (x,) tuples with 16×16 4-band patches."""
    for _ in range(n_batches):
        yield (torch.randn(BATCH, 4, 16, 16),)


# ---------------------------------------------------------------------------
# EMATeacher
# ---------------------------------------------------------------------------

@needs_torch
class TestEMATeacher:
    def test_init_copies_weights(self):
        student = _tiny_student()
        ema = EMATeacher(student, momentum=0.999)
        for s_p, e_p in zip(student.parameters(), ema.model.parameters()):
            assert torch.allclose(s_p.detach(), e_p.detach())

    def test_init_no_grad(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        for p in ema.model.parameters():
            assert not p.requires_grad

    def test_update_moves_weights(self):
        student = _tiny_student()
        ema = EMATeacher(student, momentum=0.9)
        # Snapshot EMA before update
        original_ema = [p.clone() for p in ema.model.parameters()]
        # Modify student weights in-place to a value that differs from EMA copy
        with torch.no_grad():
            for p in student.parameters():
                p.fill_(2.0)  # 2.0 is not a default weight value for any param
        ema.update(student)
        # At least one parameter must have changed (BN bias starts at 0 → moves)
        changed = any(
            not torch.allclose(orig, new_p)
            for orig, new_p in zip(original_ema, ema.model.parameters())
        )
        assert changed, "EMA params should move after Polyak update with non-zero diff"

    def test_update_polyak_formula(self):
        """Numerically verify τ·θ_EMA + (1−τ)·θ_student after one update."""
        student = _tiny_student()
        tau = 0.8
        ema = EMATeacher(student, momentum=tau)
        original_ema = {n: p.clone() for n, p in ema.model.named_parameters()}
        student_vals = {n: p.detach().clone() for n, p in student.named_parameters()}
        ema.update(student)
        for n, e_p in ema.model.named_parameters():
            expected = tau * original_ema[n] + (1.0 - tau) * student_vals[n]
            assert torch.allclose(e_p, expected, atol=1e-6), f"Mismatch at {n}"

    def test_encode_returns_2d_tensor(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        x = torch.randn(BATCH, 4, 16, 16)
        out = ema.encode(x)
        assert out.ndim == 2
        assert out.shape[0] == BATCH

    def test_encode_no_grad(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        x = torch.randn(BATCH, 4, 16, 16)
        out = ema.encode(x)
        assert not out.requires_grad

    def test_momentum_boundary_raises(self):
        student = _tiny_student()
        with pytest.raises(ValueError, match="momentum"):
            EMATeacher(student, momentum=0.0)
        with pytest.raises(ValueError, match="momentum"):
            EMATeacher(student, momentum=1.0)


# ---------------------------------------------------------------------------
# SSLHead
# ---------------------------------------------------------------------------

@needs_torch
class TestSSLHead:
    def test_output_shape_preserved(self):
        head = SSLHead(FEAT_DIM)
        x = torch.randn(BATCH, FEAT_DIM)
        out = head(x)
        assert out.shape == (BATCH, FEAT_DIM)

    def test_gradient_flows(self):
        head = SSLHead(FEAT_DIM)
        x = torch.randn(BATCH, FEAT_DIM)
        out = head(x)
        loss = out.sum()
        loss.backward()
        for p in head.parameters():
            assert p.grad is not None

    def test_no_bias_in_linear(self):
        head = SSLHead(FEAT_DIM)
        linear = head.net[0]
        assert isinstance(linear, nn.Linear)
        assert linear.bias is None

    def test_layernorm_present(self):
        head = SSLHead(FEAT_DIM)
        assert isinstance(head.net[1], nn.LayerNorm)


# ---------------------------------------------------------------------------
# ca_dssl_loss
# ---------------------------------------------------------------------------

@needs_torch
class TestCADSSLLoss:
    def test_identical_features_minimum_loss(self):
        x = torch.randn(BATCH, FEAT_DIM)
        loss = ca_dssl_loss(x, x)
        # cos_sim = 1 for identical features → loss = -1
        assert loss.item() == pytest.approx(-1.0, abs=1e-5)

    def test_loss_is_scalar(self):
        z_s = torch.randn(BATCH, FEAT_DIM)
        z_e = torch.randn(BATCH, FEAT_DIM)
        loss = ca_dssl_loss(z_s, z_e)
        assert loss.shape == ()

    def test_loss_range(self):
        # For arbitrary unit-normalised vectors, cos_sim ∈ [-1, 1]
        # so loss ∈ [-1, 1]
        z_s = torch.randn(BATCH, FEAT_DIM)
        z_e = torch.randn(BATCH, FEAT_DIM)
        loss = ca_dssl_loss(z_s, z_e)
        assert -1.0 - 1e-4 <= loss.item() <= 1.0 + 1e-4

    def test_no_ema_grad(self):
        z_s = torch.randn(BATCH, FEAT_DIM, requires_grad=True)
        z_e = torch.randn(BATCH, FEAT_DIM, requires_grad=True)
        loss = ca_dssl_loss(z_s, z_e)
        loss.backward()
        # Gradient should propagate to z_s but not z_e (stop_grad via detach)
        assert z_s.grad is not None
        assert z_e.grad is None

    def test_gradient_flows_to_student(self):
        z_s = torch.randn(BATCH, FEAT_DIM, requires_grad=True)
        z_e = torch.randn(BATCH, FEAT_DIM)
        loss = ca_dssl_loss(z_s, z_e)
        loss.backward()
        assert z_s.grad is not None
        assert not torch.all(z_s.grad == 0)

    def test_opposite_features_max_loss(self):
        x = torch.randn(BATCH, FEAT_DIM)
        loss = ca_dssl_loss(x, -x)
        # cos_sim(-x, x) = -1 → loss = 1
        assert loss.item() == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# ssl_distill_epoch
# ---------------------------------------------------------------------------

@needs_torch
class TestSSLDistillEpoch:
    def test_returns_float(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        opt = torch.optim.SGD(
            list(student.parameters()) + list(head.parameters()), lr=1e-3
        )
        result = ssl_distill_epoch(student, ema, head, _make_loader(), opt)
        assert isinstance(result, float)

    def test_loss_is_finite(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        opt = torch.optim.SGD(
            list(student.parameters()) + list(head.parameters()), lr=1e-3
        )
        loss = ssl_distill_epoch(student, ema, head, _make_loader(), opt)
        assert math.isfinite(loss)

    def test_empty_loader_returns_zero(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        opt = torch.optim.SGD(
            list(student.parameters()) + list(head.parameters()), lr=1e-3
        )
        result = ssl_distill_epoch(student, ema, head, iter([]), opt)
        assert result == 0.0

    def test_student_params_change(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        before = [p.clone() for p in student.parameters()]
        opt = torch.optim.SGD(
            list(student.parameters()) + list(head.parameters()), lr=1e-1
        )
        ssl_distill_epoch(student, ema, head, _make_loader(), opt)
        changed = any(
            not torch.allclose(b, a)
            for b, a in zip(before, student.parameters())
        )
        assert changed, "Student parameters should change after one epoch"

    def test_ema_params_differ_from_student_after_update(self):
        """After training, EMA weights are a blend of old and new student weights."""
        student = _tiny_student()
        ema = EMATeacher(student, momentum=0.5)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        before_ema = [p.clone() for p in ema.model.parameters()]
        opt = torch.optim.SGD(
            list(student.parameters()) + list(head.parameters()), lr=1e-1
        )
        ssl_distill_epoch(student, ema, head, _make_loader(1), opt)
        changed = any(
            not torch.allclose(b, a)
            for b, a in zip(before_ema, ema.model.parameters())
        )
        assert changed, "EMA parameters should change after Polyak update"

    def test_loss_in_expected_range(self):
        student = _tiny_student()
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        opt = torch.optim.SGD(
            list(student.parameters()) + list(head.parameters()), lr=1e-3
        )
        loss = ssl_distill_epoch(student, ema, head, _make_loader(), opt)
        # Mean cosine-based loss should be in (-1, 1)
        assert -1.0 - 1e-4 <= loss <= 1.0 + 1e-4


# ---------------------------------------------------------------------------
# DistillConfig ssl_mode / ema_momentum validation
# ---------------------------------------------------------------------------

@needs_torch
class TestSSLConfig:
    def test_ssl_mode_default_is_none(self):
        cfg = DistillConfig()
        assert cfg.ssl_mode == "none"

    def test_ssl_mode_ca_dssl_accepted(self):
        cfg = DistillConfig(ssl_mode="ca_dssl")
        assert cfg.ssl_mode == "ca_dssl"

    def test_ssl_mode_invalid_raises(self):
        with pytest.raises(ValueError, match="ssl_mode"):
            DistillConfig(ssl_mode="unknown")

    def test_ema_momentum_default(self):
        cfg = DistillConfig()
        assert cfg.ema_momentum == pytest.approx(0.999)

    def test_ema_momentum_custom(self):
        cfg = DistillConfig(ema_momentum=0.99)
        assert cfg.ema_momentum == pytest.approx(0.99)

    def test_ema_momentum_zero_raises(self):
        with pytest.raises(ValueError, match="ema_momentum"):
            DistillConfig(ema_momentum=0.0)

    def test_ema_momentum_one_raises(self):
        with pytest.raises(ValueError, match="ema_momentum"):
            DistillConfig(ema_momentum=1.0)

    def test_ema_momentum_negative_raises(self):
        with pytest.raises(ValueError, match="ema_momentum"):
            DistillConfig(ema_momentum=-0.1)

    def test_ssl_config_serialises_to_dict(self):
        from tinygfm.config import Config
        cfg = Config()
        cfg.distill.ssl_mode = "ca_dssl"
        d = cfg.to_dict()
        assert d["distill"]["ssl_mode"] == "ca_dssl"


# ---------------------------------------------------------------------------
# Integration: ssl_distill_epoch with all three student architectures
# ---------------------------------------------------------------------------

@needs_torch
class TestSSLIntegration:
    @pytest.mark.parametrize("arch", ["tiny_cnn", "micro_cnn", "nano_cnn"])
    def test_all_architectures(self, arch: str):
        cfg = StudentConfig(architecture=arch, in_channels=4, num_classes=2, base_channels=8)
        student = build_student(cfg)
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        opt = torch.optim.Adam(
            list(student.parameters()) + list(head.parameters()), lr=1e-3
        )
        loss = ssl_distill_epoch(student, ema, head, _make_loader(2), opt)
        assert math.isfinite(loss), f"Non-finite loss for {arch}"

    def test_plain_tensor_loader(self):
        """Loader yielding plain tensors (not tuples) should work."""
        student = _tiny_student()
        ema = EMATeacher(student)
        feat_dim = student.features(torch.randn(1, 4, 16, 16)).flatten(1).shape[1]
        head = SSLHead(feat_dim)
        opt = torch.optim.Adam(
            list(student.parameters()) + list(head.parameters()), lr=1e-3
        )
        plain_loader = [torch.randn(BATCH, 4, 16, 16) for _ in range(3)]
        loss = ssl_distill_epoch(student, ema, head, plain_loader, opt)
        assert math.isfinite(loss)

    def test_full_imports_from_distill_package(self):
        from tinygfm.distill import EMATeacher, SSLHead, ca_dssl_loss, ssl_distill_epoch
        assert callable(ca_dssl_loss)
        assert callable(ssl_distill_epoch)
        assert EMATeacher is not None
        assert SSLHead is not None
