"""Band masking dataset wrapper for spectral ablation experiments.

Wraps any patch dataset (C×H×W, label) and zeroes out specified spectral
channels before the sample is consumed by the model.  Used for the RQ3
experiment that studies the contribution of SWIR information to on-board
classification.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


class BandMaskDataset:
    """Dataset wrapper that zeroes selected spectral bands.

    Wraps any object with ``__len__`` and ``__getitem__`` returning
    ``(patch, label)`` pairs where ``patch`` is a float32 NumPy array of
    shape ``(C, H, W)``.  The specified channels are replaced with zero
    before the item is returned — the underlying dataset is never modified.

    Compatible with :func:`~tinygfm.teacher.extract_features` and any
    training loop that iterates over ``(patch, label)`` pairs.

    Args:
        dataset: Base dataset with ``__len__`` and ``__getitem__``.
        masked_bands: 0-indexed channel indices to zero out.  Defaults to
            ``(11, 12)``, the SWIR1/SWIR2 bands of a 13-channel
            Sentinel-2 patch.
    """

    def __init__(
        self,
        dataset: object,
        masked_bands: Sequence[int] = (11, 12),
    ) -> None:
        self._dataset = dataset
        self._masked_bands: Tuple[int, ...] = tuple(masked_bands)

    def __len__(self) -> int:
        """Return the number of samples in the wrapped dataset."""
        return len(self._dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        """Return a copy of the patch with masked bands zeroed, plus the label.

        Args:
            idx: Sample index.

        Returns:
            Tuple ``(patch, label)`` where ``patch`` has the same shape as
            the original but with :attr:`masked_bands` channels set to 0.
        """
        patch, label = self._dataset[idx]  # type: ignore[index]
        patch = patch.copy()
        for c in self._masked_bands:
            patch[c] = 0.0
        return patch, int(label)

    @property
    def masked_bands(self) -> Tuple[int, ...]:
        """0-indexed channel indices that are zeroed out."""
        return self._masked_bands
