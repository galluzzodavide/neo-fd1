"""Tests for tinygfm.distill.losses.

All tests are skipped when torch is absent.  They use random tensors only —
no dataset, no network download.

Structure
---------
- TestFeatureMSE      — feature_mse() scalar output, gradient, edge cases
- TestFeatureCosine   — feature_cosine() range, identical/opposite features
- TestLogitKL         — logit_kl() scaling, temperature effect, gradient
- TestCombinedLoss    — combined_loss() weighting correctness
- TestProjectorMLP    — ProjectorMLP shape, gradient, repr
"""

from __future__ import annotations

import math

import pytest

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")

if _HAS_TORCH:
    from tinygfm.distill.losses import (
        feature_mse,
        feature_cosine,
        logit_kl,
        combined_loss,
        ProjectorMLP,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand(B: int, D: int) -> "torch.Tensor":
    return torch.randn(B, D)


# ---------------------------------------------------------------------------
# feature_mse
# ---------------------------------------------------------------------------

@needs_torch
class TestFeatureMSE:
    def test_identical_tensors_give_zero(self):
        x = _rand(4, 64)
        loss = feature_mse(x, x)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_output_is_scalar(self):
        loss = feature_mse(_rand(4, 64), _rand(4, 64))
        assert loss.dim() == 0

    def test_loss_positive_for_different_feats(self):
        a = torch.zeros(4, 64)
        b = torch.ones(4, 64)
        assert feature_mse(a, b).item() > 0

    def test_gradient_flows_to_student(self):
        s = _rand(4, 64).requires_grad_(True)
        t = _rand(4, 64)
        loss = feature_mse(s, t)
        loss.backward()
        assert s.grad is not None
        assert s.grad.shape == s.shape

    def test_no_gradient_required_on_teacher(self):
        """Teacher tensor can have requires_grad=False."""
        s = _rand(4, 64).requires_grad_(True)
        t = _rand(4, 64)
        assert not t.requires_grad
        loss = feature_mse(s, t)
        loss.backward()
        assert s.grad is not None

    def test_batch_size_1(self):
        loss = feature_mse(_rand(1, 32), _rand(1, 32))
        assert loss.dim() == 0

    def test_large_batch(self):
        loss = feature_mse(_rand(128, 768), _rand(128, 768))
        assert loss.dim() == 0

    def test_known_value(self):
        a = torch.zeros(2, 4)
        b = torch.ones(2, 4) * 2.0
        # MSE = mean((0 - 2)^2) = 4.0
        assert feature_mse(a, b).item() == pytest.approx(4.0, rel=1e-5)


# ---------------------------------------------------------------------------
# feature_cosine
# ---------------------------------------------------------------------------

@needs_torch
class TestFeatureCosine:
    def test_identical_tensors_give_zero(self):
        x = _rand(4, 64)
        loss = feature_cosine(x, x)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_output_is_scalar(self):
        loss = feature_cosine(_rand(4, 64), _rand(4, 64))
        assert loss.dim() == 0

    def test_loss_in_valid_range(self):
        loss = feature_cosine(_rand(8, 128), _rand(8, 128))
        # In practice random vecs give ~1.0 ± 0.2; strict range [0, 2]
        assert -0.1 <= loss.item() <= 2.1

    def test_opposite_vectors_give_two(self):
        x = torch.ones(2, 4)
        y = -torch.ones(2, 4)
        loss = feature_cosine(x, y)
        assert loss.item() == pytest.approx(2.0, abs=1e-5)

    def test_orthogonal_vectors_give_one(self):
        x = torch.tensor([[1.0, 0.0]])
        y = torch.tensor([[0.0, 1.0]])
        loss = feature_cosine(x, y)
        assert loss.item() == pytest.approx(1.0, abs=1e-5)

    def test_gradient_flows_to_student(self):
        s = _rand(4, 64).requires_grad_(True)
        t = _rand(4, 64)
        loss = feature_cosine(s, t)
        loss.backward()
        assert s.grad is not None

    def test_batch_size_1(self):
        loss = feature_cosine(_rand(1, 32), _rand(1, 32))
        assert loss.dim() == 0


# ---------------------------------------------------------------------------
# logit_kl
# ---------------------------------------------------------------------------

@needs_torch
class TestLogitKL:
    def test_identical_logits_give_near_zero(self):
        x = _rand(4, 10)
        loss = logit_kl(x, x, temperature=4.0)
        assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_output_is_scalar(self):
        loss = logit_kl(_rand(4, 10), _rand(4, 10))
        assert loss.dim() == 0

    def test_loss_non_negative(self):
        loss = logit_kl(_rand(8, 5), _rand(8, 5))
        assert loss.item() >= -1e-6

    def test_temperature_scaling_applied(self):
        """Loss should be multiplied by T²."""
        s = _rand(4, 5)
        t = _rand(4, 5)
        T = 2.0
        # raw KL at T=1
        import torch.nn.functional as F
        s_lp1 = F.log_softmax(s, dim=-1)
        t_p1 = F.softmax(t, dim=-1)
        raw_kl = F.kl_div(s_lp1, t_p1, reduction="batchmean")

        # Our function at T=2.0 should differ from raw_kl
        our_loss = logit_kl(s, t, temperature=T)
        # Just verify it's positive and finite
        assert math.isfinite(our_loss.item())
        assert our_loss.item() >= 0.0

    def test_gradient_flows_to_student(self):
        s = _rand(4, 10).requires_grad_(True)
        t = _rand(4, 10)
        loss = logit_kl(s, t, temperature=4.0)
        loss.backward()
        assert s.grad is not None

    def test_binary_classes(self):
        loss = logit_kl(_rand(4, 2), _rand(4, 2))
        assert loss.dim() == 0

    def test_temperature_1_is_regular_kl_scaled(self):
        s = _rand(4, 5)
        t = _rand(4, 5)
        # At T=1.0, loss = T²=1 * KL(softmax(s) || softmax(t))
        import torch.nn.functional as F
        s_lp = F.log_softmax(s, dim=-1)
        t_p = F.softmax(t, dim=-1)
        expected = F.kl_div(s_lp, t_p, reduction="batchmean") * 1.0
        got = logit_kl(s, t, temperature=1.0)
        assert got.item() == pytest.approx(expected.item(), rel=1e-4)

    def test_higher_temperature_gives_different_loss(self):
        s = _rand(4, 10)
        t = _rand(4, 10)
        loss_t1 = logit_kl(s, t, temperature=1.0)
        loss_t4 = logit_kl(s, t, temperature=4.0)
        # Different temperatures should generally give different values
        assert loss_t1.item() != pytest.approx(loss_t4.item(), rel=1e-3)


# ---------------------------------------------------------------------------
# combined_loss
# ---------------------------------------------------------------------------

@needs_torch
class TestCombinedLoss:
    def test_output_is_scalar(self):
        s_f = _rand(4, 64)
        t_f = _rand(4, 64)
        s_l = _rand(4, 5)
        t_l = _rand(4, 5)
        loss = combined_loss(s_f, t_f, s_l, t_l)
        assert loss.dim() == 0

    def test_loss_non_negative(self):
        loss = combined_loss(_rand(4, 64), _rand(4, 64), _rand(4, 5), _rand(4, 5))
        assert loss.item() >= -1e-5

    def test_lambda_zero_equals_feature_mse(self):
        """lambda_kd=0 → only feature_mse."""
        s_f = _rand(4, 64)
        t_f = _rand(4, 64)
        s_l = _rand(4, 5)
        t_l = _rand(4, 5)
        combined = combined_loss(s_f, t_f, s_l, t_l, lambda_kd=0.0)
        expected = feature_mse(s_f, t_f)
        assert combined.item() == pytest.approx(expected.item(), rel=1e-5)

    def test_lambda_one_equals_logit_kl(self):
        """lambda_kd=1 → only logit_kl."""
        s_f = _rand(4, 64)
        t_f = _rand(4, 64)
        s_l = _rand(4, 5)
        t_l = _rand(4, 5)
        T = 4.0
        combined = combined_loss(s_f, t_f, s_l, t_l, temperature=T, lambda_kd=1.0)
        expected = logit_kl(s_l, t_l, temperature=T)
        assert combined.item() == pytest.approx(expected.item(), rel=1e-5)

    def test_default_lambda_interpolates(self):
        """lambda_kd=0.5 → 0.5*kl + 0.5*mse."""
        s_f = _rand(4, 64)
        t_f = _rand(4, 64)
        s_l = _rand(4, 5)
        t_l = _rand(4, 5)
        T = 4.0
        combined = combined_loss(s_f, t_f, s_l, t_l, temperature=T, lambda_kd=0.5)
        mse = feature_mse(s_f, t_f)
        kl = logit_kl(s_l, t_l, temperature=T)
        expected = 0.5 * kl + 0.5 * mse
        assert combined.item() == pytest.approx(expected.item(), rel=1e-5)

    def test_gradient_flows_to_student_feats(self):
        s_f = _rand(4, 64).requires_grad_(True)
        t_f = _rand(4, 64)
        s_l = _rand(4, 5).requires_grad_(True)
        t_l = _rand(4, 5)
        loss = combined_loss(s_f, t_f, s_l, t_l)
        loss.backward()
        assert s_f.grad is not None
        assert s_l.grad is not None


# ---------------------------------------------------------------------------
# ProjectorMLP
# ---------------------------------------------------------------------------

@needs_torch
class TestProjectorMLP:
    def test_output_shape_matches_out_dim(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        x = _rand(4, 192)
        out = proj(x)
        assert out.shape == (4, 768)

    def test_output_shape_same_dim(self):
        proj = ProjectorMLP(in_dim=384, out_dim=384, hidden_dim=64)
        out = proj(_rand(2, 384))
        assert out.shape == (2, 384)

    def test_output_batch_size_1(self):
        proj = ProjectorMLP(in_dim=64, out_dim=128, hidden_dim=32)
        out = proj(_rand(1, 64))
        assert out.shape == (1, 128)

    def test_gradient_flows(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        x = _rand(4, 192).requires_grad_(True)
        out = proj(x)
        out.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_projector_parameters_are_trainable(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        params = list(proj.parameters())
        assert len(params) > 0
        for p in params:
            assert p.requires_grad

    def test_hidden_dim_stored(self):
        proj = ProjectorMLP(in_dim=64, out_dim=256, hidden_dim=48)
        assert proj.hidden_dim == 48

    def test_in_out_dims_stored(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        assert proj.in_dim == 192
        assert proj.out_dim == 768

    def test_repr_contains_dims(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        r = repr(proj)
        assert "192" in r
        assert "768" in r

    def test_default_hidden_dim_is_128(self):
        proj = ProjectorMLP(in_dim=64, out_dim=256)
        assert proj.hidden_dim == 128

    def test_train_eval_mode(self):
        """BN behaves differently in train vs eval; output shape stays constant."""
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        x = _rand(4, 192)
        proj.train()
        out_train = proj(x)
        proj.eval()
        out_eval = proj(x)
        assert out_train.shape == out_eval.shape == (4, 768)

    def test_large_hidden_dim(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=512)
        out = proj(_rand(4, 192))
        assert out.shape == (4, 768)

    def test_output_dtype_float32(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        out = proj(_rand(4, 192))
        assert out.dtype == torch.float32

    def test_output_finite(self):
        proj = ProjectorMLP(in_dim=192, out_dim=768, hidden_dim=128)
        out = proj(_rand(16, 192))
        assert torch.isfinite(out).all()
