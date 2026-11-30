"""Download Sentinel-2 patches and save in array-layout for SentinelDataset.

Two backends are available (--backend):

  sentinelhub   Download custom AOIs from Copernicus Data Space Ecosystem (CDSE)
                via the SentinelHub Python SDK.
                Requires: pip install sentinelhub
                Credentials: sentinelhub configure --client_id <ID> --client_secret <SECRET>
                (free registration at https://dataspace.copernicus.eu/)

  synthetic     Generate Sentinel-2-like synthetic patches with SyntheticDataset.
                No network access, no credentials.  Useful for smoke-testing the
                end-to-end pipeline before real data arrives.

  auto          Try sentinelhub first; fall back to synthetic if unavailable.  (default)

Output layout (consumed by SentinelDataset._load_split):
    <dest>/train/patches.npy   (N_train, C, H, W)  float32  [0, 1]
    <dest>/train/labels.npy    (N_train,)           int64
    <dest>/val/patches.npy     (N_val, C, H, W)     float32  [0, 1]
    <dest>/val/labels.npy      (N_val,)             int64

Labels are all -1 for unlabeled SentinelHub downloads (distillation pool).
Synthetic patches carry generated integer labels in [0, num_classes-1].

Example — real data::

    pip install sentinelhub
    sentinelhub configure --client_id <ID> --client_secret <SECRET>
    python -m tinygfm.data.download_sentinel \\
        --dest /data/sentinel \\
        --bbox 11.5,44.5,12.5,45.5 \\
        --start 2023-06-01 --end 2023-06-30 \\
        --n-train 1000 --n-val 200 \\
        --bands B04 B03 B02 B08

Example — synthetic fallback::

    python -m tinygfm.data.download_sentinel \\
        --dest /data/sentinel_synth --backend synthetic \\
        --n-train 1000 --n-val 200 --bands B04 B03 B02 B08
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

_LOG = logging.getLogger(__name__)

# Sentinel-2 band names in order (B01..B12 + B8A)
_ALL_S2_BANDS: List[str] = [
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
]

# Valid channel counts accepted by DataConfig
_VALID_CHANNELS = (1, 3, 4, 13)


@dataclass
class DownloadConfig:
    """Parameters for downloading or generating a sentinel_root dataset.

    Args:
        dest: Output directory (sentinel_root).
        n_train: Number of training patches.
        n_val: Number of validation patches.
        patch_size: Spatial size of each patch (pixels).
        bands: Sentinel-2 band names to include.
        bbox: Bounding box (min_lon, min_lat, max_lon, max_lat) for SentinelHub.
        start_date: Earliest acquisition date (YYYY-MM-DD).
        end_date: Latest acquisition date (YYYY-MM-DD).
        max_cloud_cover: Maximum cloud cover fraction (0-100).
        num_classes: Number of label classes for synthetic mode.
        seed: Random seed.
    """

    dest: str
    n_train: int = 1000
    n_val: int = 200
    patch_size: int = 16
    bands: List[str] = field(default_factory=lambda: ["B04", "B03", "B02", "B08"])
    bbox: Optional[Tuple[float, float, float, float]] = None
    start_date: str = "2023-06-01"
    end_date: str = "2023-06-30"
    max_cloud_cover: float = 20.0
    num_classes: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_train <= 0:
            raise ValueError(f"n_train must be positive, got {self.n_train}")
        if self.n_val <= 0:
            raise ValueError(f"n_val must be positive, got {self.n_val}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        n_ch = len(self.bands)
        if n_ch not in _VALID_CHANNELS:
            raise ValueError(
                f"len(bands) must be one of {_VALID_CHANNELS}, got {n_ch} "
                f"({self.bands}).  Supported combinations: grayscale=1, "
                "rgb=3, rgb_nir=4, all_s2=13."
            )

    @property
    def n_channels(self) -> int:
        """Number of spectral channels (derived from bands)."""
        return len(self.bands)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def save_split(dest: Path, split: str, patches: np.ndarray, labels: np.ndarray) -> None:
    """Save patches and labels as array-layout .npy files.

    Args:
        dest: Root sentinel_root directory.
        split: "train" or "val".
        patches: (N, C, H, W) float32 array in [0, 1].
        labels: (N,) int64 array; -1 for unlabeled samples.
    """
    split_dir = Path(dest) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "patches.npy", patches.astype(np.float32))
    np.save(split_dir / "labels.npy", labels.astype(np.int64))
    _LOG.info("Saved %d %s patches → %s", len(patches), split, split_dir)


# ---------------------------------------------------------------------------
# Backend: synthetic (no network)
# ---------------------------------------------------------------------------

def generate_synthetic(cfg: DownloadConfig, seed: int = 0) -> None:
    """Generate synthetic Sentinel-2-like patches in array-layout.

    Uses :class:`~tinygfm.data.synthetic.SyntheticDataset` to produce
    float32 patches in [0, 1] with integer class labels.  No network access
    or credentials required — intended for smoke-testing the pipeline.

    Args:
        cfg: Download configuration (n_train, n_val, patch_size, bands).
        seed: Random seed for reproducibility.
    """
    from tinygfm.config import DataConfig
    from tinygfm.data.synthetic import SyntheticDataset

    data_cfg = DataConfig(
        patch_size=cfg.patch_size,
        in_channels=cfg.n_channels,
        label_fraction=1.0,
        dataset="synthetic",
        num_classes=cfg.num_classes,
        num_samples_train=cfg.n_train,
        num_samples_val=cfg.n_val,
    )
    dest = Path(cfg.dest)

    train_ds = SyntheticDataset(data_cfg, n_samples=cfg.n_train, seed=seed)
    save_split(dest, "train", train_ds.patches, train_ds.labels)

    val_ds = SyntheticDataset(data_cfg, n_samples=cfg.n_val, seed=seed + 10_000)
    save_split(dest, "val", val_ds.patches, val_ds.labels)

    _LOG.info("Synthetic dataset written to %s", dest)


# ---------------------------------------------------------------------------
# Backend: SentinelHub / CDSE
# ---------------------------------------------------------------------------

def _build_evalscript(band_ids: List[str]) -> str:
    """Build a SentinelHub EvalScript that returns the requested bands as FLOAT32."""
    bands_js = "[" + ", ".join(f'"{b}"' for b in band_ids) + "]"
    return_vals = ",\n        ".join(f"sample.{b}" for b in band_ids)
    n = len(band_ids)
    return (
        "//VERSION=3\n"
        "function setup() {\n"
        "    return {\n"
        f"        input: [{{bands: {bands_js}}}],\n"
        f"        output: {{bands: {n}, sampleType: \"FLOAT32\"}}\n"
        "    };\n"
        "}\n"
        "function evaluatePixel(sample) {\n"
        "    return [\n"
        f"        {return_vals}\n"
        "    ];\n"
        "}\n"
    )


def download_sentinelhub(cfg: DownloadConfig) -> None:
    """Download Sentinel-2 L1C patches from Copernicus Data Space via SentinelHub.

    Patches are sampled at random sub-tiles across *cfg.bbox*, requested at
    10 m GSD, and saved as unlabeled arrays (labels all -1).

    Args:
        cfg: Download configuration — bbox, dates, bands, n_train, n_val required.

    Raises:
        ImportError: If the ``sentinelhub`` package is not installed.
        RuntimeError: If SentinelHub credentials are not configured.
        ValueError: If ``cfg.bbox`` is None.
    """
    try:
        from sentinelhub import (  # type: ignore[import]
            BBox,
            CRS,
            DataCollection,
            MimeType,
            SHConfig,
            SentinelHubRequest,
        )
    except ImportError as exc:
        raise ImportError(
            "sentinelhub is not installed.  Install it with:\n"
            "    pip install sentinelhub\n"
            "Then configure credentials (free registration):\n"
            "    sentinelhub configure --client_id <ID> --client_secret <SECRET>\n"
            "Or set env vars: SH_CLIENT_ID, SH_CLIENT_SECRET\n"
            "Register at: https://dataspace.copernicus.eu/"
        ) from exc

    sh_cfg = SHConfig()
    if not sh_cfg.sh_client_id or not sh_cfg.sh_client_secret:
        raise RuntimeError(
            "SentinelHub credentials not configured.  Run:\n"
            "    sentinelhub configure --client_id <ID> --client_secret <SECRET>\n"
            "Or set environment variables SH_CLIENT_ID and SH_CLIENT_SECRET.\n"
            "Free registration at https://dataspace.copernicus.eu/"
        )

    if cfg.bbox is None:
        raise ValueError(
            "cfg.bbox must be set for SentinelHub download.  "
            "Provide --bbox min_lon,min_lat,max_lon,max_lat"
        )

    band_ids = cfg.bands
    evalscript = _build_evalscript(band_ids)
    H = W = cfg.patch_size

    # Approximate patch size in geographic degrees at 10 m GSD (~mid-latitude)
    deg_per_px = 10.0 / 111_000.0
    patch_deg = deg_per_px * H

    lon_min, lat_min, lon_max, lat_max = cfg.bbox
    n_total = cfg.n_train + cfg.n_val
    rng = np.random.default_rng(cfg.seed)

    patch_list: list = []
    attempts = 0
    max_attempts = n_total * 3  # allow retries for empty responses

    while len(patch_list) < n_total and attempts < max_attempts:
        attempts += 1
        lon0 = float(rng.uniform(lon_min, lon_max - patch_deg))
        lat0 = float(rng.uniform(lat_min, lat_max - patch_deg))
        tile_bbox = BBox(
            bbox=(lon0, lat0, lon0 + patch_deg, lat0 + patch_deg),
            crs=CRS.WGS84,
        )

        request = SentinelHubRequest(
            evalscript=evalscript,
            input_data=[
                SentinelHubRequest.input_data(
                    data_collection=DataCollection.SENTINEL2_L1C,
                    time_interval=(cfg.start_date, cfg.end_date),
                )
            ],
            responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
            bbox=tile_bbox,
            size=(W, H),
            config=sh_cfg,
        )

        try:
            data = request.get_data()
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("API error for tile (%.4f, %.4f): %s", lon0, lat0, exc)
            continue

        if not data or data[0] is None:
            _LOG.debug("Empty response for tile (%.4f, %.4f); skipping", lon0, lat0)
            continue

        arr = np.asarray(data[0], dtype=np.float32)  # (H, W, C)
        arr = np.clip(arr, 0.0, 1.0)
        patch_list.append(arr.transpose(2, 0, 1))  # → (C, H, W)

    if len(patch_list) < n_total:
        _LOG.warning(
            "Collected only %d / %d patches after %d attempts.",
            len(patch_list), n_total, attempts,
        )

    if not patch_list:
        raise RuntimeError(
            f"No patches collected from SentinelHub after {attempts} attempts.  "
            "Check bbox, date range, and cloud cover settings."
        )

    patches = np.stack(patch_list)            # (N, C, H, W)
    labels = np.full(len(patches), -1, dtype=np.int64)  # unlabeled

    rng2 = np.random.default_rng(cfg.seed + 1)
    idx = rng2.permutation(len(patches))
    n_train = min(cfg.n_train, len(patches))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]

    dest = Path(cfg.dest)
    save_split(dest, "train", patches[train_idx], labels[train_idx])
    save_split(dest, "val", patches[val_idx], labels[val_idx])
    _LOG.info(
        "SentinelHub download complete: %d train, %d val patches in %s",
        len(train_idx), len(val_idx), dest,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    """Command-line entry point for downloading / generating Sentinel-2 patches."""
    parser = argparse.ArgumentParser(
        description="Download Sentinel-2 patches or generate synthetic fallback.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dest", required=True, help="Output directory (sentinel_root)")
    parser.add_argument("--n-train", type=int, default=1000, help="Training patches")
    parser.add_argument("--n-val", type=int, default=200, help="Validation patches")
    parser.add_argument("--patch-size", type=int, default=16, help="Patch size in pixels")
    parser.add_argument(
        "--bands",
        nargs="+",
        default=["B04", "B03", "B02", "B08"],
        metavar="BAND",
        help="Sentinel-2 band names (must total 1, 3, 4, or 13)",
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        metavar="MIN_LON,MIN_LAT,MAX_LON,MAX_LAT",
        help="Geographic bounding box (required for sentinelhub backend)",
    )
    parser.add_argument("--start", default="2023-06-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2023-06-30", help="End date YYYY-MM-DD")
    parser.add_argument("--max-cloud", type=float, default=20.0, help="Max cloud cover %%")
    parser.add_argument("--num-classes", type=int, default=2, help="Classes (synthetic only)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--backend",
        choices=["sentinelhub", "synthetic", "auto"],
        default="auto",
        help=(
            "sentinelhub: download real data (needs credentials); "
            "synthetic: generate fake data (no network); "
            "auto: try sentinelhub, fall back to synthetic."
        ),
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    bbox: Optional[Tuple[float, float, float, float]] = None
    if args.bbox:
        parts = [float(x) for x in args.bbox.split(",")]
        if len(parts) != 4:
            parser.error(
                "--bbox must be four comma-separated floats: "
                "min_lon,min_lat,max_lon,max_lat"
            )
        bbox = (parts[0], parts[1], parts[2], parts[3])

    cfg = DownloadConfig(
        dest=args.dest,
        n_train=args.n_train,
        n_val=args.n_val,
        patch_size=args.patch_size,
        bands=args.bands,
        bbox=bbox,
        start_date=args.start,
        end_date=args.end,
        max_cloud_cover=args.max_cloud,
        num_classes=args.num_classes,
        seed=args.seed,
    )

    if args.backend == "synthetic":
        generate_synthetic(cfg, seed=args.seed)
        return

    if args.backend == "sentinelhub":
        download_sentinelhub(cfg)
        return

    # auto: try sentinelhub, fall back to synthetic
    try:
        download_sentinelhub(cfg)
    except (ImportError, RuntimeError, ValueError) as exc:
        _LOG.warning(
            "SentinelHub backend unavailable (%s); falling back to synthetic.", exc
        )
        generate_synthetic(cfg, seed=args.seed)


if __name__ == "__main__":
    main()
