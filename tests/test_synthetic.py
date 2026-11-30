"""Tests for tinygfm.data.synthetic."""

import numpy as np
import pytest

from tinygfm.config import DataConfig
from tinygfm.data.synthetic import SyntheticDataset, get_dataset, make_batches


@pytest.fixture
def default_cfg():
    return DataConfig()


@pytest.fixture
def small_cfg():
    return DataConfig(
        patch_size=8,
        in_channels=3,
        num_classes=3,
        num_samples_train=50,
        num_samples_val=20,
    )


# ---------------------------------------------------------------------------
# SyntheticDataset
# ---------------------------------------------------------------------------

class TestSyntheticDataset:
    def test_len(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=100)
        assert len(ds) == 100

    def test_patch_shape(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=10)
        patch, _ = ds[0]
        C = default_cfg.in_channels
        H = default_cfg.patch_size
        assert patch.shape == (C, H, H)

    def test_patch_dtype(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=10)
        patch, _ = ds[0]
        assert patch.dtype == np.float32

    def test_patch_range(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=50)
        assert float(ds.patches.min()) >= 0.0
        assert float(ds.patches.max()) <= 1.0

    def test_label_is_int(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=10)
        _, label = ds[0]
        assert isinstance(label, int)

    def test_label_range(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=200)
        labeled = ds.labels[ds.labels >= 0]
        assert int(labeled.min()) >= 0
        assert int(labeled.max()) < default_cfg.num_classes

    def test_all_classes_present(self, small_cfg):
        ds = SyntheticDataset(small_cfg, n_samples=300, seed=42)
        labeled = ds.labels[ds.labels >= 0]
        for k in range(small_cfg.num_classes):
            assert k in labeled, f"class {k} absent in 300 samples"

    def test_reproducibility(self, default_cfg):
        ds1 = SyntheticDataset(default_cfg, n_samples=10, seed=7)
        ds2 = SyntheticDataset(default_cfg, n_samples=10, seed=7)
        np.testing.assert_array_equal(ds1.patches, ds2.patches)
        np.testing.assert_array_equal(ds1.labels, ds2.labels)

    def test_different_seeds_differ(self, default_cfg):
        ds1 = SyntheticDataset(default_cfg, n_samples=10, seed=1)
        ds2 = SyntheticDataset(default_cfg, n_samples=10, seed=2)
        assert not np.array_equal(ds1.patches, ds2.patches)

    def test_label_fraction_full(self):
        cfg = DataConfig(label_fraction=1.0, num_samples_train=100)
        ds = SyntheticDataset(cfg, n_samples=100)
        assert (ds.labels >= 0).all()

    def test_label_fraction_partial(self):
        cfg = DataConfig(label_fraction=0.1, num_samples_train=100)
        ds = SyntheticDataset(cfg, n_samples=100)
        n_labeled = int((ds.labels >= 0).sum())
        # max(1, int(100 * 0.1)) = 10
        assert 1 <= n_labeled <= 20

    def test_label_fraction_unlabeled_are_minus_one(self):
        cfg = DataConfig(label_fraction=0.5, num_samples_train=100)
        ds = SyntheticDataset(cfg, n_samples=100)
        assert set(ds.labels[ds.labels < 0].tolist()) <= {-1}

    def test_patches_property_shape(self, small_cfg):
        ds = SyntheticDataset(small_cfg, n_samples=30)
        C = small_cfg.in_channels
        H = small_cfg.patch_size
        assert ds.patches.shape == (30, C, H, H)

    def test_labels_property_shape(self, small_cfg):
        ds = SyntheticDataset(small_cfg, n_samples=30)
        assert ds.labels.shape == (30,)

    @pytest.mark.parametrize("ch", [1, 3, 4, 13])
    def test_channel_configs(self, ch):
        cfg = DataConfig(in_channels=ch, num_samples_train=10)
        ds = SyntheticDataset(cfg, n_samples=10)
        assert ds.patches.shape[1] == ch


# ---------------------------------------------------------------------------
# make_batches
# ---------------------------------------------------------------------------

class TestMakeBatches:
    def test_batch_count(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=100)
        batches = list(make_batches(ds, batch_size=32))
        # 3 full batches + 1 remainder of 4
        assert len(batches) == 4

    def test_batch_shapes(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=20)
        C = default_cfg.in_channels
        H = default_cfg.patch_size
        for patches, labels in make_batches(ds, batch_size=8):
            assert patches.shape[1:] == (C, H, H)
            assert patches.shape[0] == labels.shape[0]

    def test_drop_last(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=100)
        batches = list(make_batches(ds, batch_size=32, drop_last=True))
        assert len(batches) == 3
        for patches, _ in batches:
            assert patches.shape[0] == 32

    def test_all_samples_covered(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=50)
        total = sum(p.shape[0] for p, _ in make_batches(ds, batch_size=16, shuffle=False))
        assert total == 50

    def test_no_shuffle_order(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=20)
        reconstructed = np.concatenate(
            [p for p, _ in make_batches(ds, batch_size=8, shuffle=False)]
        )
        np.testing.assert_array_equal(reconstructed, ds.patches)

    def test_reproducible_shuffle(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=20)
        b1 = [p.copy() for p, _ in make_batches(ds, batch_size=8, shuffle=True, seed=99)]
        b2 = [p.copy() for p, _ in make_batches(ds, batch_size=8, shuffle=True, seed=99)]
        for a, b in zip(b1, b2):
            np.testing.assert_array_equal(a, b)

    def test_shuffle_changes_order(self, default_cfg):
        ds = SyntheticDataset(default_cfg, n_samples=50)
        shuffled = np.concatenate(
            [p for p, _ in make_batches(ds, batch_size=16, shuffle=True, seed=1)]
        )
        # Very unlikely to be identical to original order with 50 samples
        assert not np.array_equal(shuffled, ds.patches)


# ---------------------------------------------------------------------------
# get_dataset
# ---------------------------------------------------------------------------

class TestGetDataset:
    def test_train_len(self, default_cfg):
        ds = get_dataset(default_cfg, split="train")
        assert len(ds) == default_cfg.num_samples_train

    def test_val_len(self, default_cfg):
        ds = get_dataset(default_cfg, split="val")
        assert len(ds) == default_cfg.num_samples_val

    def test_invalid_split(self, default_cfg):
        with pytest.raises(ValueError, match="split"):
            get_dataset(default_cfg, split="test")

    def test_train_val_differ(self, default_cfg):
        train = get_dataset(default_cfg, split="train", seed=42)
        val = get_dataset(default_cfg, split="val", seed=42)
        # Different seed offsets → different patches
        assert not np.array_equal(train.patches[:5], val.patches[:5])

    def test_reproducible_train(self, default_cfg):
        d1 = get_dataset(default_cfg, split="train", seed=0)
        d2 = get_dataset(default_cfg, split="train", seed=0)
        np.testing.assert_array_equal(d1.patches, d2.patches)
