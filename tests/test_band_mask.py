"""Tests for tinygfm.data.band_mask.BandMaskDataset.

Coverage
--------
- TestBandMaskCore     — shape, masking, passthrough; no torch required
- TestBandMaskIntegration — 4-ch / all-bands corner cases; no torch required
- TestBandMaskExtractFeatures — compatibility with extract_features; torch+timm
"""

from __future__ import annotations

import numpy as np
import pytest

from tinygfm.config import DataConfig
from tinygfm.data.band_mask import BandMaskDataset
from tinygfm.data.synthetic import SyntheticDataset

# ---------------------------------------------------------------------------
# Optional-dep detection
# ---------------------------------------------------------------------------

try:
    import torch as _torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import timm as _timm  # noqa: F401
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

needs_torch_timm = pytest.mark.skipif(
    not (_HAS_TORCH and _HAS_TIMM),
    reason="torch and/or timm not installed",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def s2_dataset():
    """13-channel Sentinel-2-like dataset (20 samples)."""
    cfg = DataConfig(in_channels=13, patch_size=16, num_classes=4)
    return SyntheticDataset(cfg, n_samples=20, seed=7)


@pytest.fixture
def masked_ds(s2_dataset):
    """Default BandMaskDataset wrapping the 13-ch dataset (bands 11, 12)."""
    return BandMaskDataset(s2_dataset)


# ---------------------------------------------------------------------------
# Core behaviour
# ---------------------------------------------------------------------------

class TestBandMaskCore:
    def test_len_matches_base(self, s2_dataset, masked_ds):
        assert len(masked_ds) == len(s2_dataset)

    def test_patch_shape_invariant(self, s2_dataset, masked_ds):
        orig_patch, _ = s2_dataset[0]
        masked_patch, _ = masked_ds[0]
        assert masked_patch.shape == orig_patch.shape

    def test_default_masked_bands_property(self, masked_ds):
        assert masked_ds.masked_bands == (11, 12)

    def test_swir1_is_zero(self, masked_ds):
        patch, _ = masked_ds[0]
        assert np.all(patch[11] == 0.0)

    def test_swir2_is_zero(self, masked_ds):
        patch, _ = masked_ds[0]
        assert np.all(patch[12] == 0.0)

    def test_unmasked_bands_unchanged(self, s2_dataset, masked_ds):
        orig_patch, _ = s2_dataset[0]
        masked_patch, _ = masked_ds[0]
        for c in range(13):
            if c not in (11, 12):
                np.testing.assert_array_equal(masked_patch[c], orig_patch[c])

    def test_label_preserved_all_samples(self, s2_dataset, masked_ds):
        for i in range(len(s2_dataset)):
            _, orig_label = s2_dataset[i]
            _, masked_label = masked_ds[i]
            assert masked_label == orig_label

    def test_does_not_mutate_original_dataset(self, s2_dataset):
        orig_patch, _ = s2_dataset[0]
        orig_copy = orig_patch.copy()
        ds = BandMaskDataset(s2_dataset)
        ds[0]
        np.testing.assert_array_equal(orig_patch, orig_copy)

    def test_custom_masked_bands_are_zero(self, s2_dataset):
        ds = BandMaskDataset(s2_dataset, masked_bands=[0, 3, 7])
        patch, _ = ds[0]
        assert np.all(patch[0] == 0.0)
        assert np.all(patch[3] == 0.0)
        assert np.all(patch[7] == 0.0)

    def test_custom_masked_bands_others_unchanged(self, s2_dataset):
        ds = BandMaskDataset(s2_dataset, masked_bands=[0])
        orig_patch, _ = s2_dataset[0]
        masked_patch, _ = ds[0]
        for c in range(1, 13):
            np.testing.assert_array_equal(masked_patch[c], orig_patch[c])

    def test_single_band_mask(self, s2_dataset):
        ds = BandMaskDataset(s2_dataset, masked_bands=[5])
        patch, _ = ds[0]
        assert np.all(patch[5] == 0.0)
        # All other bands untouched
        orig_patch, _ = s2_dataset[0]
        for c in range(13):
            if c != 5:
                np.testing.assert_array_equal(patch[c], orig_patch[c])

    def test_empty_mask_passthrough(self, s2_dataset):
        ds = BandMaskDataset(s2_dataset, masked_bands=[])
        orig_patch, orig_label = s2_dataset[0]
        masked_patch, masked_label = ds[0]
        np.testing.assert_array_equal(masked_patch, orig_patch)
        assert masked_label == orig_label

    def test_masked_bands_tuple_stored(self, s2_dataset):
        ds = BandMaskDataset(s2_dataset, masked_bands=[1, 2, 3])
        assert isinstance(ds.masked_bands, tuple)
        assert ds.masked_bands == (1, 2, 3)

    def test_patch_dtype_preserved(self, s2_dataset, masked_ds):
        orig_patch, _ = s2_dataset[0]
        masked_patch, _ = masked_ds[0]
        assert masked_patch.dtype == orig_patch.dtype


# ---------------------------------------------------------------------------
# Integration corner cases
# ---------------------------------------------------------------------------

class TestBandMaskIntegration:
    def test_works_with_4ch_dataset(self):
        cfg = DataConfig(in_channels=4, patch_size=16, num_classes=2)
        ds = SyntheticDataset(cfg, n_samples=10, seed=42)
        masked = BandMaskDataset(ds, masked_bands=[2, 3])
        assert len(masked) == 10
        patch, _ = masked[0]
        assert patch.shape == (4, 16, 16)
        assert np.all(patch[2] == 0.0)
        assert np.all(patch[3] == 0.0)

    def test_all_bands_masked(self):
        cfg = DataConfig(in_channels=4, patch_size=8, num_classes=2)
        ds = SyntheticDataset(cfg, n_samples=5, seed=0)
        masked = BandMaskDataset(ds, masked_bands=[0, 1, 2, 3])
        patch, _ = masked[0]
        assert np.all(patch == 0.0)

    def test_consistent_across_all_samples(self):
        cfg = DataConfig(in_channels=13, patch_size=8, num_classes=3)
        ds = SyntheticDataset(cfg, n_samples=15, seed=99)
        masked = BandMaskDataset(ds, masked_bands=[10, 11, 12])
        for i in range(len(masked)):
            patch, _ = masked[i]
            assert np.all(patch[10] == 0.0)
            assert np.all(patch[11] == 0.0)
            assert np.all(patch[12] == 0.0)


# ---------------------------------------------------------------------------
# extract_features compatibility (torch + timm required)
# ---------------------------------------------------------------------------

@needs_torch_timm
class TestBandMaskExtractFeatures:
    """BandMaskDataset must be a drop-in replacement in extract_features."""

    def test_extract_features_output_shape(self, tmp_path):
        from tinygfm.teacher import TeacherAdapter, extract_features

        # Use 3-channel dataset so the default ViT-Tiny patch_embed matches
        cfg = DataConfig(in_channels=3, patch_size=16, num_classes=2,
                         num_samples_train=8, num_samples_val=8)
        base_ds = SyntheticDataset(cfg, n_samples=8, seed=1)
        # Mask channel 2 (Blue) — still 3 channels, only values zeroed
        masked_ds = BandMaskDataset(base_ds, masked_bands=[2])
        teacher = TeacherAdapter("vit_tiny")
        feats = extract_features(teacher, masked_ds, tmp_path, batch_size=4)
        assert feats.shape == (8, teacher.feature_dim)

    def test_extract_features_dtype_float32(self, tmp_path):
        from tinygfm.teacher import TeacherAdapter, extract_features

        cfg = DataConfig(in_channels=3, patch_size=16, num_classes=2,
                         num_samples_train=6, num_samples_val=6)
        base_ds = SyntheticDataset(cfg, n_samples=6, seed=2)
        masked_ds = BandMaskDataset(base_ds, masked_bands=[0])
        teacher = TeacherAdapter("vit_tiny")
        feats = extract_features(teacher, masked_ds, tmp_path, batch_size=4)
        assert feats.dtype == np.float32

    def test_extract_features_output_finite(self, tmp_path):
        from tinygfm.teacher import TeacherAdapter, extract_features

        cfg = DataConfig(in_channels=3, patch_size=16, num_classes=2,
                         num_samples_train=6, num_samples_val=6)
        base_ds = SyntheticDataset(cfg, n_samples=6, seed=3)
        masked_ds = BandMaskDataset(base_ds, masked_bands=[1, 2])
        teacher = TeacherAdapter("vit_tiny")
        feats = extract_features(teacher, masked_ds, tmp_path, batch_size=6)
        assert np.isfinite(feats).all()
