"""Sentinel-2 patch loader — same API contract as SyntheticDataset.

Supported on-disk layouts (auto-detected in order):

  Array layout  (fastest, recommended for pre-processed splits):
    {sentinel_root}/{split}/patches.npy   shape (N, C, H, W)  float32
    {sentinel_root}/{split}/labels.npy    shape (N,)           int64

  Per-file layout:
    {sentinel_root}/{split}/<name>.npy    each shape (C, H, W) float32
    {sentinel_root}/{split}/labels.npy    shape (N,)           int64  (optional)

  Rasterio layout (requires ``pip install rasterio``):
    {sentinel_root}/{split}/<name>.tif    multi-band GeoTIFF
    {sentinel_root}/{split}/labels.npy    shape (N,)           int64  (optional)

Labels are int64; unlabeled samples are -1 (same convention as SyntheticDataset).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from tinygfm.config import DataConfig

# Typical Sentinel-2 L1C/L2A surface reflectance scale factor.
# Values stored in GeoTIFF are often integer DN in [0, 10000]; dividing by this
# maps reflectance to [0.0, 1.0].  Pre-processed .npy files should already be
# in [0, 1] and are loaded as-is.
_S2_SCALE = 10_000.0


class SentinelDataset:
    """Load Sentinel-2 patches from *sentinel_root*.

    Parameters
    ----------
    cfg:
        DataConfig with ``sentinel_root`` pointing to the data directory and
        ``label_fraction`` controlling how many labels are visible.
    split:
        ``"train"`` or ``"val"``.
    seed:
        Random seed used when masking labels with *label_fraction*.
    """

    def __init__(self, cfg: DataConfig, split: str, seed: int = 0) -> None:
        if cfg.sentinel_root is None:
            raise ValueError(
                "SentinelDataset requires DataConfig.sentinel_root to be set.  "
                "Pass sentinel_root='/path/to/data' when creating DataConfig."
            )
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        root = Path(cfg.sentinel_root) / split
        if not root.exists():
            raise FileNotFoundError(
                f"Sentinel split directory not found: {root}.  "
                f"Create {root}/patches.npy and {root}/labels.npy, "
                "or individual *.npy / *.tif patch files."
            )

        self._cfg = cfg
        patches, labels_full = _load_split(root)

        n = len(patches)
        if cfg.label_fraction < 1.0:
            rng = np.random.default_rng(seed)
            n_labeled = max(1, int(n * cfg.label_fraction))
            idx = rng.choice(n, size=n_labeled, replace=False)
            visible = np.zeros(n, dtype=bool)
            visible[idx] = True
            labels = np.where(visible, labels_full, np.int64(-1))
        else:
            labels = labels_full.copy()

        self._patches: np.ndarray = patches   # (N, C, H, W) float32
        self._labels: np.ndarray = labels     # (N,) int64

    # ------------------------------------------------------------------
    # Sequence interface (compatible with make_batches and torch Dataset)
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._patches)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        return self._patches[idx], int(self._labels[idx])

    # ------------------------------------------------------------------
    # Bulk accessors (same names as SyntheticDataset)
    # ------------------------------------------------------------------

    @property
    def patches(self) -> np.ndarray:
        """All patches as ``(N, C, H, W)`` float32."""
        return self._patches

    @property
    def labels(self) -> np.ndarray:
        """All labels as ``(N,)`` int64.  Unlabeled entries are ``-1``."""
        return self._labels


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_split(root: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Detect layout and return (patches, labels) arrays."""
    patches_file = root / "patches.npy"
    labels_file = root / "labels.npy"

    # ---- Layout A: monolithic array files --------------------------------
    if patches_file.exists():
        patches = np.load(patches_file).astype(np.float32)
        labels = (
            np.load(labels_file).astype(np.int64)
            if labels_file.exists()
            else np.full(len(patches), -1, dtype=np.int64)
        )
        return patches, labels

    # ---- Layout B: individual .npy patch files ---------------------------
    npy_files = sorted(f for f in root.glob("*.npy") if f.name != "labels.npy")
    if npy_files:
        patches = np.stack(
            [np.load(f).astype(np.float32) for f in npy_files]
        )  # (N, C, H, W)
        labels = (
            np.load(labels_file).astype(np.int64)
            if labels_file.exists()
            else np.full(len(patches), -1, dtype=np.int64)
        )
        return patches, labels

    # ---- Layout C: GeoTIFF files (requires rasterio) ---------------------
    tif_files = sorted(root.glob("*.tif"))
    if tif_files:
        try:
            import rasterio  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                f"Found .tif files in {root} but rasterio is not installed.  "
                "Install it with:  pip install rasterio"
            ) from exc

        patch_list: List[np.ndarray] = []
        for f in tif_files:
            with rasterio.open(f) as src:
                arr = src.read().astype(np.float32)  # (C, H, W)
            # Normalise integer DN to [0, 1]; .npy files are assumed pre-normalised
            if arr.max() > 1.0:
                arr = np.clip(arr / _S2_SCALE, 0.0, 1.0)
            patch_list.append(arr)
        patches = np.stack(patch_list)
        labels = (
            np.load(labels_file).astype(np.int64)
            if labels_file.exists()
            else np.full(len(patches), -1, dtype=np.int64)
        )
        return patches, labels

    raise FileNotFoundError(
        f"No supported patch files found in {root}.  "
        "Expected: patches.npy (array layout), individual *.npy files, "
        "or *.tif GeoTIFFs."
    )
