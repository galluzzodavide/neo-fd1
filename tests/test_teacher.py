"""Tests for tinygfm.teacher.

Structure
---------
- TestTeacherRegistry      — pure Python, always run (no torch / timm needed)
- TestCheckpointResolution — tests _resolve_checkpoint() static method,
                             pure Python, always run
- TestNoTorch              — runs *only* when torch is absent; verifies the
                             ImportError message
- TestWithTorchAndTimm     — skipped when torch or timm is absent; verifies
                             full adapter behaviour including encode() shapes
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import numpy as np

from tinygfm.teacher import (
    SUPPORTED_TEACHERS,
    _CHECKPOINT_REQUIRED,
    _TIMM_PRETRAINED,
    list_supported_teachers,
    TeacherAdapter,
    build_teacher,
    extract_features,
)

# ---------------------------------------------------------------------------
# Detect optional dependencies (no skip at module level so pure-Python
# tests always run)
# ---------------------------------------------------------------------------

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import timm  # noqa: F401
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

needs_torch_timm = pytest.mark.skipif(
    not (_HAS_TORCH and _HAS_TIMM),
    reason="torch and/or timm not installed",
)


# ---------------------------------------------------------------------------
# Registry (no torch needed)
# ---------------------------------------------------------------------------

class TestTeacherRegistry:
    def test_list_returns_list(self):
        assert isinstance(list_supported_teachers(), list)

    def test_list_nonempty(self):
        assert len(list_supported_teachers()) > 0

    def test_list_is_sorted(self):
        teachers = list_supported_teachers()
        assert teachers == sorted(teachers)

    def test_prithvi_300m_present(self):
        assert "prithvi_eo_v2_300m" in list_supported_teachers()

    def test_galileo_present(self):
        assert "galileo" in list_supported_teachers()

    def test_terramind_present(self):
        assert "terramind" in list_supported_teachers()

    def test_olmoe_earth_present(self):
        assert "olmoe_earth" in list_supported_teachers()

    def test_dinov3_rgb_present(self):
        assert "dinov3_rgb" in list_supported_teachers()

    def test_vit_tiny_present(self):
        assert "vit_tiny" in list_supported_teachers()

    def test_vit_small_present(self):
        assert "vit_small" in list_supported_teachers()

    def test_vit_base_present(self):
        assert "vit_base" in list_supported_teachers()

    def test_gfm_models_in_checkpoint_required(self):
        for name in ("prithvi_eo_v2_300m", "galileo", "terramind", "olmoe_earth"):
            assert name in _CHECKPOINT_REQUIRED, name

    def test_vit_aliases_not_in_checkpoint_required(self):
        for name in ("vit_tiny", "vit_small", "vit_base"):
            assert name not in _CHECKPOINT_REQUIRED, name

    def test_dinov3_rgb_in_timm_pretrained(self):
        assert "dinov3_rgb" in _TIMM_PRETRAINED

    def test_vit_tiny_not_in_timm_pretrained(self):
        assert "vit_tiny" not in _TIMM_PRETRAINED

    def test_all_entries_have_positive_feature_dim(self):
        for name, (timm_id, feat_dim) in SUPPORTED_TEACHERS.items():
            assert isinstance(feat_dim, int) and feat_dim > 0, name

    def test_all_entries_have_nonempty_timm_id(self):
        for name, (timm_id, feat_dim) in SUPPORTED_TEACHERS.items():
            assert isinstance(timm_id, str) and timm_id, name

    def test_prithvi_300m_feature_dim(self):
        assert SUPPORTED_TEACHERS["prithvi_eo_v2_300m"][1] == 768

    def test_prithvi_600m_feature_dim(self):
        assert SUPPORTED_TEACHERS["prithvi_eo_v2_600m"][1] == 1024

    def test_vit_tiny_feature_dim(self):
        assert SUPPORTED_TEACHERS["vit_tiny"][1] == 192

    def test_vit_small_feature_dim(self):
        assert SUPPORTED_TEACHERS["vit_small"][1] == 384


# ---------------------------------------------------------------------------
# Checkpoint resolution (no torch needed — tests _resolve_checkpoint)
# ---------------------------------------------------------------------------

class TestCheckpointResolution:
    def test_non_gfm_returns_none(self):
        assert TeacherAdapter._resolve_checkpoint("vit_tiny", None) is None

    def test_non_gfm_with_path_still_returns_none(self):
        # Non-GFM models ignore checkpoint_path
        assert TeacherAdapter._resolve_checkpoint("vit_tiny", "/any/path.pt") is None

    def test_gfm_without_checkpoint_raises(self, monkeypatch):
        monkeypatch.delenv("TINYGFM_TEACHER_DIR", raising=False)
        with pytest.raises(FileNotFoundError, match="prithvi_eo_v2_300m"):
            TeacherAdapter._resolve_checkpoint("prithvi_eo_v2_300m", None)

    def test_gfm_explicit_nonexistent_path_raises(self, tmp_path):
        bad = str(tmp_path / "missing.pt")
        with pytest.raises(FileNotFoundError):
            TeacherAdapter._resolve_checkpoint("prithvi_eo_v2_300m", bad)

    def test_gfm_explicit_existing_path_returns_it(self, tmp_path):
        ckpt = tmp_path / "prithvi_eo_v2_300m.pt"
        ckpt.write_bytes(b"")
        result = TeacherAdapter._resolve_checkpoint("prithvi_eo_v2_300m", str(ckpt))
        assert result == str(ckpt)

    def test_teacher_dir_env_finds_pt_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TINYGFM_TEACHER_DIR", str(tmp_path))
        ckpt = tmp_path / "galileo.pt"
        ckpt.write_bytes(b"")
        result = TeacherAdapter._resolve_checkpoint("galileo", None)
        assert result == str(ckpt)

    def test_teacher_dir_env_finds_pth_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TINYGFM_TEACHER_DIR", str(tmp_path))
        ckpt = tmp_path / "galileo.pth"
        ckpt.write_bytes(b"")
        result = TeacherAdapter._resolve_checkpoint("galileo", None)
        assert result == str(ckpt)

    def test_teacher_dir_env_finds_bin_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TINYGFM_TEACHER_DIR", str(tmp_path))
        ckpt = tmp_path / "terramind.bin"
        ckpt.write_bytes(b"")
        result = TeacherAdapter._resolve_checkpoint("terramind", None)
        assert result == str(ckpt)

    def test_teacher_dir_empty_dir_still_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TINYGFM_TEACHER_DIR", str(tmp_path))
        with pytest.raises(FileNotFoundError):
            TeacherAdapter._resolve_checkpoint("galileo", None)

    def test_error_message_contains_download_hint(self, monkeypatch):
        monkeypatch.delenv("TINYGFM_TEACHER_DIR", raising=False)
        with pytest.raises(FileNotFoundError, match="huggingface"):
            TeacherAdapter._resolve_checkpoint("prithvi_eo_v2_300m", None)

    def test_error_message_shows_env_var_hint(self, monkeypatch):
        monkeypatch.delenv("TINYGFM_TEACHER_DIR", raising=False)
        with pytest.raises(FileNotFoundError, match="TINYGFM_TEACHER_DIR"):
            TeacherAdapter._resolve_checkpoint("galileo", None)

    def test_all_gfm_names_raise_without_checkpoint(self, monkeypatch):
        monkeypatch.delenv("TINYGFM_TEACHER_DIR", raising=False)
        for name in _CHECKPOINT_REQUIRED:
            with pytest.raises(FileNotFoundError):
                TeacherAdapter._resolve_checkpoint(name, None)


# ---------------------------------------------------------------------------
# No-torch guard (runs only when torch is absent)
# ---------------------------------------------------------------------------

class TestNoTorch:
    def test_adapter_raises_import_error_without_torch(self):
        if _HAS_TORCH:
            pytest.skip("torch is installed — ImportError path not reachable")
        with pytest.raises(ImportError, match="PyTorch"):
            TeacherAdapter("vit_tiny")

    def test_build_teacher_raises_import_error_without_torch(self):
        if _HAS_TORCH:
            pytest.skip("torch is installed")
        with pytest.raises(ImportError, match="PyTorch"):
            build_teacher("vit_tiny")


# ---------------------------------------------------------------------------
# Full adapter tests (torch + timm required)
# ---------------------------------------------------------------------------

@needs_torch_timm
class TestTeacherAdapterWithTimm:
    """Integration tests using a randomly initialised ViT-Tiny (no download)."""

    def test_vit_tiny_loads_without_checkpoint(self):
        adapter = TeacherAdapter("vit_tiny")
        assert adapter is not None

    def test_feature_dim_matches_registry(self):
        adapter = TeacherAdapter("vit_tiny")
        assert adapter.feature_dim == SUPPORTED_TEACHERS["vit_tiny"][1]

    def test_model_name_property(self):
        adapter = TeacherAdapter("vit_tiny")
        assert adapter.model_name == "vit_tiny"

    def test_all_params_frozen(self):
        adapter = TeacherAdapter("vit_tiny")
        for p in adapter._model.parameters():
            assert not p.requires_grad

    def test_unknown_model_raises_value_error(self):
        with pytest.raises(ValueError, match="nonexistent_gfm_xyz"):
            TeacherAdapter("nonexistent_gfm_xyz")

    def test_encode_output_shape_batch4(self):
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(4, 3, 224, 224)
        out = adapter.encode(x)
        assert out.shape == (4, adapter.feature_dim)

    def test_encode_output_shape_batch1(self):
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(1, 3, 224, 224)
        out = adapter.encode(x)
        assert out.shape == (1, adapter.feature_dim)

    def test_encode_small_patch_16x16(self):
        """vit_tiny can handle 16×16 satellite-style patches."""
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(2, 3, 16, 16)
        out = adapter.encode(x)
        assert out.shape == (2, adapter.feature_dim)

    def test_encode_output_dtype_float32(self):
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(2, 3, 224, 224)
        out = adapter.encode(x)
        assert out.dtype == torch.float32

    def test_encode_outputs_finite(self):
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(2, 3, 224, 224)
        out = adapter.encode(x)
        assert torch.isfinite(out).all()

    def test_encode_no_grad_in_output(self):
        """encode() must not pollute the autograd graph."""
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        out = adapter.encode(x)
        assert not out.requires_grad

    def test_encode_deterministic(self):
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(2, 3, 224, 224)
        out1 = adapter.encode(x)
        out2 = adapter.encode(x)
        assert torch.allclose(out1, out2)

    def test_multilevel_no_coupled_layers_returns_one(self):
        adapter = TeacherAdapter("vit_tiny")
        x = torch.randn(2, 3, 224, 224)
        levels = adapter.encode_multilevel(x)
        assert len(levels) == 1
        assert levels[0].shape == (2, adapter.feature_dim)

    def test_multilevel_with_two_coupled_layers(self):
        adapter = TeacherAdapter("vit_tiny", coupled_layers=[0, 1])
        x = torch.randn(2, 3, 224, 224)
        levels = adapter.encode_multilevel(x)
        assert len(levels) == 3  # 2 intermediate + 1 final
        for feat in levels:
            assert feat.dim() == 2
            assert feat.shape[0] == 2

    def test_num_coupled_layers_property(self):
        adapter = TeacherAdapter("vit_tiny", coupled_layers=[0, 2])
        assert adapter.num_coupled_layers == 2

    def test_coupled_layer_out_of_range_raises(self):
        with pytest.raises(ValueError, match="out of range"):
            TeacherAdapter("vit_tiny", coupled_layers=[999])

    def test_remove_hooks_clears_list(self):
        adapter = TeacherAdapter("vit_tiny", coupled_layers=[0])
        assert len(adapter._hooks) == 1
        adapter.remove_hooks()
        assert len(adapter._hooks) == 0

    def test_vit_small_feature_dim_384(self):
        adapter = TeacherAdapter("vit_small")
        assert adapter.feature_dim == 384

    def test_build_teacher_factory_returns_adapter(self):
        adapter = build_teacher("vit_tiny")
        assert isinstance(adapter, TeacherAdapter)

    def test_build_teacher_passes_coupled_layers(self):
        adapter = build_teacher("vit_tiny", coupled_layers=[0])
        assert adapter.num_coupled_layers == 1

    def test_repr_contains_model_name(self):
        adapter = TeacherAdapter("vit_tiny")
        assert "vit_tiny" in repr(adapter)

    def test_repr_contains_feature_dim(self):
        adapter = TeacherAdapter("vit_tiny")
        assert "192" in repr(adapter)

    def test_gfm_without_checkpoint_raises_file_not_found(self, monkeypatch):
        monkeypatch.delenv("TINYGFM_TEACHER_DIR", raising=False)
        with pytest.raises(FileNotFoundError, match="prithvi_eo_v2_300m"):
            TeacherAdapter("prithvi_eo_v2_300m")

    def test_encode_13_channel_patches(self):
        """Teacher can handle 13-channel Sentinel-2 input."""
        # vit_tiny normally expects 3 channels; timm may resize the patch embed
        adapter = TeacherAdapter("vit_tiny")
        # Rebuild with in_chans override if timm supports it
        import timm as _timm
        model = _timm.create_model(
            "vit_tiny_patch16_224", pretrained=False, num_classes=0, in_chans=13
        )
        for p in model.parameters():
            p.requires_grad_(False)
        adapter._model = model.eval()
        x = torch.randn(2, 13, 16, 16)
        out = adapter.encode(x)
        assert out.shape[0] == 2
        assert out.shape[1] == 192


# ---------------------------------------------------------------------------
# extract_features (torch + timm required)
# ---------------------------------------------------------------------------

@needs_torch_timm
class TestExtractFeatures:
    """Tests for the extract_features caching helper."""

    def _make_ds(self, n: int = 20):
        from tinygfm.data.synthetic import SyntheticDataset
        from tinygfm.config import DataConfig
        cfg = DataConfig(in_channels=3, patch_size=16, num_classes=4,
                         num_samples_train=n, num_samples_val=n)
        return SyntheticDataset(cfg, n_samples=n, seed=42)

    def test_output_shape(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(10)
        feat = extract_features(adapter, ds, tmp_path)
        assert feat.shape == (10, adapter.feature_dim)

    def test_output_dtype_float32(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(8)
        feat = extract_features(adapter, ds, tmp_path)
        assert feat.dtype == np.float32

    def test_output_finite(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(8)
        feat = extract_features(adapter, ds, tmp_path)
        assert np.isfinite(feat).all()

    def test_cache_file_created(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(5)
        extract_features(adapter, ds, tmp_path)
        assert len(list(tmp_path.glob("*.npy"))) == 1

    def test_default_cache_key_contains_model_name(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(5)
        extract_features(adapter, ds, tmp_path)
        name = list(tmp_path.glob("*.npy"))[0].stem
        assert "vit_tiny" in name

    def test_default_cache_key_contains_dataset_length(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(7)
        extract_features(adapter, ds, tmp_path)
        name = list(tmp_path.glob("*.npy"))[0].stem
        assert "7" in name

    def test_cache_hit_returns_identical_values(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(8)
        feat1 = extract_features(adapter, ds, tmp_path)
        feat2 = extract_features(adapter, ds, tmp_path)
        np.testing.assert_array_equal(feat1, feat2)

    def test_cache_hit_skips_forward_pass(self, tmp_path):
        """Second call must load from disk even if model weights are corrupted."""
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(5)
        feat1 = extract_features(adapter, ds, tmp_path)
        # Corrupt weights after caching
        for p in adapter._model.parameters():
            p.data.fill_(float("nan"))
        feat2 = extract_features(adapter, ds, tmp_path)
        assert np.isfinite(feat2).all()
        np.testing.assert_array_equal(feat1, feat2)

    def test_custom_cache_key(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(5)
        extract_features(adapter, ds, tmp_path, cache_key="train_split")
        assert (tmp_path / "train_split.npy").exists()

    def test_creates_nested_cache_dir(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(5)
        nested = tmp_path / "deep" / "cache"
        extract_features(adapter, ds, nested)
        assert nested.exists()
        assert len(list(nested.glob("*.npy"))) == 1

    def test_different_dataset_sizes_create_separate_files(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds5 = self._make_ds(5)
        ds9 = self._make_ds(9)
        extract_features(adapter, ds5, tmp_path)
        extract_features(adapter, ds9, tmp_path)
        assert len(list(tmp_path.glob("*.npy"))) == 2

    def test_batch_size_one_same_result(self, tmp_path):
        adapter = build_teacher("vit_tiny")
        ds = self._make_ds(6)
        feat_bs1 = extract_features(adapter, ds, tmp_path / "bs1",
                                    batch_size=1)
        feat_bs4 = extract_features(adapter, ds, tmp_path / "bs4",
                                    batch_size=4)
        np.testing.assert_allclose(feat_bs1, feat_bs4, atol=1e-5)
