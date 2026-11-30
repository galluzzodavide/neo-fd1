"""Synthetic patch generator for Sentinel-2-like data.

Generates float32 patches of shape (C, H, W) with integer class labels,
using only NumPy — no real dataset download required.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np

from tinygfm.config import DataConfig


class SyntheticDataset:
    """In-memory synthetic patch dataset.

    Each item is ``(patch, label)`` where:

    - ``patch``: ``np.ndarray`` shape ``(in_channels, patch_size, patch_size)``, float32 in [0, 1].
    - ``label``: ``int`` in ``[0, num_classes-1]``, or ``-1`` for unlabeled samples
      when ``label_fraction < 1``.

    Can be used as a ``torch.utils.data.Dataset`` if PyTorch is available.
    """

    def __init__(
        self,
        cfg: DataConfig,
        n_samples: int,
        seed: int = 0,
    ) -> None:
        """Generate a fixed set of synthetic patches.

        Args:
            cfg: DataConfig controlling patch shape, channels, classes, label_fraction.
            n_samples: Number of samples to generate.
            seed: Random seed for reproducibility.
        """
        self._cfg = cfg
        self._n_samples = n_samples
        rng = np.random.default_rng(seed)

        C = cfg.in_channels
        H = W = cfg.patch_size
        K = cfg.num_classes

        # Assign class labels uniformly at random
        labels_full = rng.integers(0, K, size=n_samples).astype(np.int64)

        # Give each class a distinct mean so the task is learnable
        # Class k → mean = k / (K-1) * 0.8 + 0.1, range [0.1, 0.9]
        patches = np.empty((n_samples, C, H, W), dtype=np.float32)
        for k in range(K):
            mask = labels_full == k
            count = int(mask.sum())
            if count == 0:
                continue
            mean = k / max(K - 1, 1) * 0.8 + 0.1
            patches[mask] = rng.normal(mean, 0.1, size=(count, C, H, W)).astype(
                np.float32
            )
        np.clip(patches, 0.0, 1.0, out=patches)

        self._patches: np.ndarray = patches      # (N, C, H, W) float32
        self._labels: np.ndarray = labels_full   # (N,) int64

        # Apply label_fraction: unlabeled samples become -1
        if cfg.label_fraction < 1.0:
            n_labeled = max(1, int(n_samples * cfg.label_fraction))
            labeled_idx = rng.choice(n_samples, size=n_labeled, replace=False)
            visible = np.zeros(n_samples, dtype=bool)
            visible[labeled_idx] = True
            self._labels = np.where(visible, self._labels, np.int64(-1))

    # ------------------------------------------------------------------
    # Sequence interface (also compatible with torch.utils.data.Dataset)
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        return self._patches[idx], int(self._labels[idx])

    # ------------------------------------------------------------------
    # Bulk accessors
    # ------------------------------------------------------------------

    @property
    def patches(self) -> np.ndarray:
        """All patches as ``(N, C, H, W)`` float32 array."""
        return self._patches

    @property
    def labels(self) -> np.ndarray:
        """All labels as ``(N,)`` int64 array.  Unlabeled entries are ``-1``."""
        return self._labels


def make_batches(
    dataset: SyntheticDataset,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield ``(patches, labels)`` batches from a :class:`SyntheticDataset`.

    Pure NumPy — no PyTorch required.

    Args:
        dataset: Source dataset.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle indices before batching.
        seed: Random seed for the shuffle.
        drop_last: If True, drop the last incomplete batch.

    Yields:
        Tuples ``(patches, labels)`` with shapes
        ``([<=batch_size, C, H, W], [<=batch_size])``.
        The last batch may be smaller unless *drop_last* is True.
    """
    n = len(dataset)
    indices = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    for start in range(0, n, batch_size):
        end = start + batch_size
        if drop_last and end > n:
            break
        batch_idx = indices[start:end]
        yield dataset.patches[batch_idx], dataset.labels[batch_idx]


def get_dataset(
    cfg: DataConfig,
    split: str = "train",
    seed: int = 0,
):
    """Build the dataset for the given split, dispatching on ``cfg.dataset``.

    When ``cfg.band_mask_channels`` is a non-empty list the returned dataset is
    wrapped in a :class:`~tinygfm.data.band_mask.BandMaskDataset` that zeroes
    the specified channels before each sample is consumed.

    Args:
        cfg: DataConfig controlling size, shape and which loader to use.
        split: ``"train"`` or ``"val"``.
        seed: Base random seed.

    Returns:
        :class:`SyntheticDataset` (or :class:`~tinygfm.data.sentinel.SentinelDataset`)
        wrapped in :class:`~tinygfm.data.band_mask.BandMaskDataset` when
        ``cfg.band_mask_channels`` is non-empty, otherwise the raw dataset.

    Raises:
        ValueError: If *split* or ``cfg.dataset`` is unrecognised.
    """
    if cfg.dataset == "sentinel":
        from tinygfm.data.sentinel import SentinelDataset  # lazy: avoids hard dep
        ds = SentinelDataset(cfg, split=split, seed=seed)
    elif cfg.dataset == "synthetic":
        if split == "train":
            n_samples = cfg.num_samples_train
            seed_offset = 0
        elif split == "val":
            n_samples = cfg.num_samples_val
            seed_offset = 10_000  # ensures different samples than train
        else:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        ds = SyntheticDataset(cfg, n_samples=n_samples, seed=seed + seed_offset)
    else:
        raise ValueError(
            f"Unknown dataset {cfg.dataset!r}.  "
            "Supported values: 'synthetic', 'sentinel'."
        )

    if cfg.band_mask_channels:
        from tinygfm.data.band_mask import BandMaskDataset
        return BandMaskDataset(ds, masked_bands=cfg.band_mask_channels)
    return ds
