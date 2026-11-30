"""Tests for tinygfm.data.sentinel.SentinelDataset.

The test suite never downloads real Sentinel-2 data: it builds minimal fake
.npy layouts in a pytest tmp_path.  Rasterio-dependent tests are skipped
automatically when the package is absent (pytest.importorskip).  Tests that
require a real dataset are gated behind the SENTINEL_ROOT environment variable
so CI stays green without it.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from tinygfm.config import DataConfig
from tinygfm.data.sentinel import SentinelDataset, _load_split
from tinygfm.data.synthetic import make_batches, get_dataset

# ---------------------------------------------------------------------------
# Optional: real-data integration gate
# ---------------------------------------------------------------------------
SENTINEL_ROOT = os.environ.get("SENTINEL_ROOT")
real_data = pytest.mark.skipif(
    not SENTINEL_ROOT,
    reason="SENTINEL_ROOT env var not set — skipping real-data integration tests",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_array_layout(
    tmp_path: Path,
    n_train: int = 60,
    n_val: int = 20,
    C: int = 4,
    H: int = 16,
    seed: int = 0,
) -> Path:
    """Create a sentinel_root with array-layout .npy files."""
    rng = np.random.default_rng(seed)
    for split, n in [("train", n_train), ("val", n_val)]:
        d = tmp_path / split
        d.mkdir(parents=True, exist_ok=True)
        patches = rng.random((n, C, H, H), dtype=np.float32)
        labels = rng.integers(0, 2, size=n).astype(np.int64)
        np.save(d / "patches.npy", patches)
        np.save(d / "labels.npy", labels)
    return tmp_path


def _make_perfile_layout(
    tmp_path: Path,
    n_train: int = 10,
    C: int = 4,
    H: int = 16,
    seed: int = 1,
) -> Path:
    """Create a sentinel_root with per-file .npy layout (train only)."""
    rng = np.random.default_rng(seed)
    d = tmp_path / "train"
    d.mkdir(parents=True, exist_ok=True)
    patches = rng.random((n_train, C, H, H), dtype=np.float32)
    labels = rng.integers(0, 2, size=n_train).astype(np.int64)
    for i in range(n_train):
        np.save(d / f"patch_{i:04d}.npy", patches[i])
    np.save(d / "labels.npy", labels)
    # val dir (empty — not used in perfile tests)
    (tmp_path / "val").mkdir(exist_ok=True)
    return tmp_path


@pytest.fixture
def array_root(tmp_path):
    return _make_array_layout(tmp_path)


@pytest.fixture
def sentinel_cfg(array_root):
    return DataConfig(dataset="sentinel", sentinel_root=str(array_root))


# ---------------------------------------------------------------------------
# Config field
# ---------------------------------------------------------------------------

class TestDataConfigSentinelRoot:
    def test_default_is_none(self):
        cfg = DataConfig()
        assert cfg.sentinel_root is None

    def test_can_set_string(self, tmp_path):
        cfg = DataConfig(sentinel_root=str(tmp_path))
        assert cfg.sentinel_root == str(tmp_path)


# ---------------------------------------------------------------------------
# SentinelDataset construction — error cases
# ---------------------------------------------------------------------------

class TestSentinelDatasetErrors:
    def test_missing_sentinel_root_raises(self):
        cfg = DataConfig(dataset="sentinel", sentinel_root=None)
        with pytest.raises(ValueError, match="sentinel_root"):
            SentinelDataset(cfg, split="train")

    def test_invalid_split_raises(self, sentinel_cfg):
        with pytest.raises(ValueError, match="split"):
            SentinelDataset(sentinel_cfg, split="test")

    def test_nonexistent_directory_raises(self, tmp_path):
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path / "no_such"))
        with pytest.raises(FileNotFoundError):
            SentinelDataset(cfg, split="train")

    def test_empty_directory_raises(self, tmp_path):
        (tmp_path / "train").mkdir()
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="No supported patch files"):
            SentinelDataset(cfg, split="train")


# ---------------------------------------------------------------------------
# API contract — matches SyntheticDataset exactly
# ---------------------------------------------------------------------------

class TestSentinelDatasetAPI:
    def test_len_train(self, sentinel_cfg, array_root):
        ds = SentinelDataset(sentinel_cfg, split="train")
        expected = len(np.load(array_root / "train" / "patches.npy"))
        assert len(ds) == expected

    def test_len_val(self, sentinel_cfg, array_root):
        ds = SentinelDataset(sentinel_cfg, split="val")
        expected = len(np.load(array_root / "val" / "patches.npy"))
        assert len(ds) == expected

    def test_getitem_returns_patch_and_label(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        patch, label = ds[0]
        assert isinstance(patch, np.ndarray)
        assert isinstance(label, int)

    def test_patch_shape(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        patch, _ = ds[0]
        assert patch.ndim == 3  # (C, H, W)
        assert patch.shape[0] == sentinel_cfg.in_channels

    def test_patch_dtype(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        patch, _ = ds[0]
        assert patch.dtype == np.float32

    def test_patches_property_shape(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        assert ds.patches.ndim == 4  # (N, C, H, W)
        assert ds.patches.shape[0] == len(ds)

    def test_labels_property_shape(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        assert ds.labels.shape == (len(ds),)

    def test_labels_dtype(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        assert ds.labels.dtype == np.int64

    def test_getitem_consistency(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        patch, label = ds[3]
        np.testing.assert_array_equal(patch, ds.patches[3])
        assert label == int(ds.labels[3])


# ---------------------------------------------------------------------------
# label_fraction  (mirrors SyntheticDataset behaviour)
# ---------------------------------------------------------------------------

class TestLabelFraction:
    def test_full_labels_no_minus_one(self, array_root):
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(array_root), label_fraction=1.0)
        ds = SentinelDataset(cfg, split="train")
        assert (ds.labels >= 0).all()

    def test_partial_labels_has_minus_one(self, array_root):
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(array_root), label_fraction=0.1)
        ds = SentinelDataset(cfg, split="train")
        assert (ds.labels == -1).any()

    def test_partial_labels_no_other_negative(self, array_root):
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(array_root), label_fraction=0.5)
        ds = SentinelDataset(cfg, split="train")
        negatives = set(ds.labels[ds.labels < 0].tolist())
        assert negatives <= {-1}

    def test_labeled_count_respects_fraction(self, array_root):
        n = 60  # n_train from _make_array_layout
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(array_root), label_fraction=0.1)
        ds = SentinelDataset(cfg, split="train")
        n_labeled = int((ds.labels >= 0).sum())
        assert n_labeled >= max(1, int(n * 0.1))

    def test_different_seeds_differ(self, array_root):
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(array_root), label_fraction=0.5)
        ds1 = SentinelDataset(cfg, split="train", seed=0)
        ds2 = SentinelDataset(cfg, split="train", seed=1)
        # With different seeds the masked indices differ (with high probability)
        assert not np.array_equal(ds1.labels, ds2.labels)


# ---------------------------------------------------------------------------
# Per-file layout
# ---------------------------------------------------------------------------

class TestPerFileLayout:
    def test_loads_correct_count(self, tmp_path):
        n = 8
        _make_perfile_layout(tmp_path, n_train=n)
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path))
        ds = SentinelDataset(cfg, split="train")
        assert len(ds) == n

    def test_patch_shape_perfile(self, tmp_path):
        _make_perfile_layout(tmp_path)
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path))
        ds = SentinelDataset(cfg, split="train")
        assert ds.patches.ndim == 4

    def test_no_labels_file_gives_minus_one(self, tmp_path):
        rng = np.random.default_rng(5)
        d = tmp_path / "train"
        d.mkdir()
        for i in range(5):
            np.save(d / f"p{i}.npy", rng.random((4, 16, 16), dtype=np.float32))
        (tmp_path / "val").mkdir()
        cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path))
        ds = SentinelDataset(cfg, split="train")
        # No labels.npy → all labels should be -1 (unlabeled sentinel)
        assert (ds.labels == -1).all()


# ---------------------------------------------------------------------------
# make_batches compatibility
# ---------------------------------------------------------------------------

class TestMakeBatchesCompat:
    def test_make_batches_works(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        batches = list(make_batches(ds, batch_size=16))
        assert len(batches) > 0
        total = sum(p.shape[0] for p, _ in batches)
        assert total == len(ds)

    def test_batch_shapes(self, sentinel_cfg):
        ds = SentinelDataset(sentinel_cfg, split="train")
        C = sentinel_cfg.in_channels
        H = sentinel_cfg.patch_size
        for patches, labels in make_batches(ds, batch_size=16):
            assert patches.ndim == 4
            assert patches.shape[1] == C
            assert patches.shape[0] == labels.shape[0]


# ---------------------------------------------------------------------------
# get_dataset dispatch
# ---------------------------------------------------------------------------

class TestGetDatasetDispatch:
    def test_dispatch_to_sentinel(self, sentinel_cfg):
        ds = get_dataset(sentinel_cfg, split="train")
        assert isinstance(ds, SentinelDataset)

    def test_dispatch_to_synthetic_unchanged(self):
        from tinygfm.data.synthetic import SyntheticDataset
        cfg = DataConfig(dataset="synthetic")
        ds = get_dataset(cfg, split="train")
        assert isinstance(ds, SyntheticDataset)

    def test_unknown_dataset_raises(self):
        cfg = DataConfig()
        cfg.dataset = "imagenet"  # bypass __post_init__ by direct assignment
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_dataset(cfg, split="train")

    def test_sentinel_invalid_split_raises(self, sentinel_cfg):
        with pytest.raises(ValueError, match="split"):
            get_dataset(sentinel_cfg, split="test")


# ---------------------------------------------------------------------------
# Rasterio layout (skipped when rasterio absent)
# ---------------------------------------------------------------------------

class TestRasterioLayout:
    def test_tif_layout_loads(self, tmp_path):
        rasterio = pytest.importorskip("rasterio")
        from rasterio.transform import from_bounds
        import rasterio as rio

        d = tmp_path / "train"
        d.mkdir()
        n, C, H = 4, 4, 16
        rng = np.random.default_rng(7)
        patches = (rng.random((n, C, H, H)) * 10_000).astype(np.uint16)
        labels = rng.integers(0, 2, size=n).astype(np.int64)

        transform = from_bounds(0, 0, 1, 1, H, H)
        for i in range(n):
            with rio.open(
                d / f"patch_{i:04d}.tif",
                "w",
                driver="GTiff",
                height=H,
                width=H,
                count=C,
                dtype="uint16",
                crs="EPSG:4326",
                transform=transform,
            ) as dst:
                dst.write(patches[i])
        np.save(d / "labels.npy", labels)
        (tmp_path / "val").mkdir()

        cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path))
        ds = SentinelDataset(cfg, split="train")
        assert len(ds) == n
        assert ds.patches.dtype == np.float32
        # Values should be normalised to [0, 1]
        assert float(ds.patches.max()) <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# Real-data integration (only with SENTINEL_ROOT set)
# ---------------------------------------------------------------------------

@real_data
class TestRealDataIntegration:
    def test_train_split_loads(self):
        cfg = DataConfig(dataset="sentinel", sentinel_root=SENTINEL_ROOT)
        ds = SentinelDataset(cfg, split="train")
        assert len(ds) > 0

    def test_val_split_loads(self):
        cfg = DataConfig(dataset="sentinel", sentinel_root=SENTINEL_ROOT)
        ds = SentinelDataset(cfg, split="val")
        assert len(ds) > 0

    def test_patch_is_finite(self):
        cfg = DataConfig(dataset="sentinel", sentinel_root=SENTINEL_ROOT)
        ds = SentinelDataset(cfg, split="train")
        assert np.isfinite(ds.patches).all()
