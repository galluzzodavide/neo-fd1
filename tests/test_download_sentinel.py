"""Tests for tinygfm.data.download_sentinel.

The suite never downloads real Sentinel-2 data: SentinelHub calls are mocked
with unittest.mock.  The generate_synthetic backend is tested end-to-end.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tinygfm.data.download_sentinel import (
    DownloadConfig,
    _build_evalscript,
    download_sentinelhub,
    generate_synthetic,
    main,
    save_split,
)


# ---------------------------------------------------------------------------
# DownloadConfig
# ---------------------------------------------------------------------------

class TestDownloadConfig:
    def test_defaults_valid(self):
        cfg = DownloadConfig(dest="/tmp/x")
        assert cfg.n_train == 1000
        assert cfg.n_val == 200
        assert cfg.patch_size == 16
        assert cfg.n_channels == 4

    def test_n_train_zero_raises(self):
        with pytest.raises(ValueError, match="n_train"):
            DownloadConfig(dest="/tmp/x", n_train=0)

    def test_n_val_zero_raises(self):
        with pytest.raises(ValueError, match="n_val"):
            DownloadConfig(dest="/tmp/x", n_val=0)

    def test_patch_size_zero_raises(self):
        with pytest.raises(ValueError, match="patch_size"):
            DownloadConfig(dest="/tmp/x", patch_size=0)

    def test_invalid_band_count_raises(self):
        # 2 bands is not in (1, 3, 4, 13)
        with pytest.raises(ValueError, match="len\\(bands\\)"):
            DownloadConfig(dest="/tmp/x", bands=["B04", "B03"])

    def test_n_channels_property(self):
        cfg = DownloadConfig(dest="/tmp/x", bands=["B04", "B03", "B02"])
        assert cfg.n_channels == 3


# ---------------------------------------------------------------------------
# save_split
# ---------------------------------------------------------------------------

class TestSaveSplit:
    def test_creates_files(self, tmp_path):
        patches = np.zeros((10, 4, 16, 16), dtype=np.float32)
        labels = np.zeros(10, dtype=np.int64)
        save_split(tmp_path, "train", patches, labels)
        assert (tmp_path / "train" / "patches.npy").exists()
        assert (tmp_path / "train" / "labels.npy").exists()

    def test_creates_val_split(self, tmp_path):
        patches = np.zeros((5, 4, 16, 16), dtype=np.float32)
        labels = np.zeros(5, dtype=np.int64)
        save_split(tmp_path, "val", patches, labels)
        assert (tmp_path / "val" / "patches.npy").exists()

    def test_patches_saved_as_float32(self, tmp_path):
        patches = np.zeros((5, 4, 16, 16), dtype=np.float64)
        labels = np.zeros(5, dtype=np.int32)
        save_split(tmp_path, "train", patches, labels)
        loaded = np.load(tmp_path / "train" / "patches.npy")
        assert loaded.dtype == np.float32

    def test_labels_saved_as_int64(self, tmp_path):
        patches = np.zeros((5, 4, 16, 16), dtype=np.float32)
        labels = np.zeros(5, dtype=np.int32)
        save_split(tmp_path, "train", patches, labels)
        loaded = np.load(tmp_path / "train" / "labels.npy")
        assert loaded.dtype == np.int64

    def test_shape_preserved(self, tmp_path):
        N, C, H = 7, 4, 16
        save_split(tmp_path, "train", np.zeros((N, C, H, H), dtype=np.float32), np.zeros(N, dtype=np.int64))
        assert np.load(tmp_path / "train" / "patches.npy").shape == (N, C, H, H)
        assert np.load(tmp_path / "train" / "labels.npy").shape == (N,)

    def test_minus_one_labels_preserved(self, tmp_path):
        labels = np.full(5, -1, dtype=np.int64)
        save_split(tmp_path, "train", np.zeros((5, 4, 16, 16), dtype=np.float32), labels)
        assert (np.load(tmp_path / "train" / "labels.npy") == -1).all()


# ---------------------------------------------------------------------------
# generate_synthetic
# ---------------------------------------------------------------------------

class TestGenerateSynthetic:
    def _cfg(self, tmp_path: Path, n_train: int = 30, n_val: int = 10, bands=None) -> DownloadConfig:
        if bands is None:
            bands = ["B04", "B03", "B02", "B08"]
        return DownloadConfig(dest=str(tmp_path), n_train=n_train, n_val=n_val, bands=bands)

    def test_creates_both_splits(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path))
        assert (tmp_path / "train" / "patches.npy").exists()
        assert (tmp_path / "train" / "labels.npy").exists()
        assert (tmp_path / "val" / "patches.npy").exists()
        assert (tmp_path / "val" / "labels.npy").exists()

    def test_train_count(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path, n_train=25, n_val=8))
        assert len(np.load(tmp_path / "train" / "patches.npy")) == 25

    def test_val_count(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path, n_train=25, n_val=8))
        assert len(np.load(tmp_path / "val" / "patches.npy")) == 8

    def test_channel_count_4(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path, bands=["B04", "B03", "B02", "B08"]))
        patches = np.load(tmp_path / "train" / "patches.npy")
        assert patches.shape[1] == 4

    def test_channel_count_3(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path, bands=["B04", "B03", "B02"]))
        patches = np.load(tmp_path / "train" / "patches.npy")
        assert patches.shape[1] == 3

    def test_channel_count_1(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path, bands=["B03"]))
        patches = np.load(tmp_path / "train" / "patches.npy")
        assert patches.shape[1] == 1

    def test_patch_spatial_size(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path))
        patches = np.load(tmp_path / "train" / "patches.npy")
        assert patches.shape[2] == 16
        assert patches.shape[3] == 16

    def test_patches_dtype(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path))
        assert np.load(tmp_path / "train" / "patches.npy").dtype == np.float32

    def test_labels_dtype(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path))
        assert np.load(tmp_path / "train" / "labels.npy").dtype == np.int64

    def test_patches_in_unit_range(self, tmp_path):
        generate_synthetic(self._cfg(tmp_path))
        patches = np.load(tmp_path / "train" / "patches.npy")
        assert float(patches.min()) >= 0.0
        assert float(patches.max()) <= 1.0 + 1e-6

    def test_different_seeds_differ(self, tmp_path):
        cfg = self._cfg(tmp_path)
        generate_synthetic(cfg, seed=0)
        p0 = np.load(tmp_path / "train" / "patches.npy").copy()
        generate_synthetic(cfg, seed=99)
        p1 = np.load(tmp_path / "train" / "patches.npy")
        assert not np.allclose(p0, p1)

    def test_readable_by_sentinel_dataset(self, tmp_path):
        """Output directory must be loadable by SentinelDataset."""
        from tinygfm.config import DataConfig
        from tinygfm.data.sentinel import SentinelDataset

        cfg = self._cfg(tmp_path, n_train=20, n_val=5)
        generate_synthetic(cfg)

        data_cfg = DataConfig(dataset="sentinel", sentinel_root=str(tmp_path), in_channels=4)
        ds = SentinelDataset(data_cfg, split="train")
        assert len(ds) == 20
        patch, label = ds[0]
        assert patch.shape == (4, 16, 16)
        assert patch.dtype == np.float32


# ---------------------------------------------------------------------------
# _build_evalscript
# ---------------------------------------------------------------------------

class TestBuildEvalscript:
    def test_returns_string(self):
        script = _build_evalscript(["B04", "B03", "B02", "B08"])
        assert isinstance(script, str)

    def test_contains_version(self):
        assert "//VERSION=3" in _build_evalscript(["B04"])

    def test_contains_band_names(self):
        script = _build_evalscript(["B04", "B08"])
        assert "B04" in script
        assert "B08" in script

    def test_contains_setup_and_evaluate(self):
        script = _build_evalscript(["B04"])
        assert "function setup" in script
        assert "function evaluatePixel" in script

    def test_output_band_count(self):
        script = _build_evalscript(["B04", "B03", "B02"])
        assert "bands: 3" in script


# ---------------------------------------------------------------------------
# download_sentinelhub — error cases (mocked)
# ---------------------------------------------------------------------------

class TestDownloadSentinelHubErrors:
    def _cfg(self, tmp_path: Path) -> DownloadConfig:
        return DownloadConfig(
            dest=str(tmp_path),
            n_train=10,
            n_val=5,
            bbox=(11.0, 44.0, 12.0, 45.0),
        )

    def test_missing_library_raises_import_error(self, tmp_path):
        with patch.dict(sys.modules, {"sentinelhub": None}):
            with pytest.raises(ImportError, match="sentinelhub is not installed"):
                download_sentinelhub(self._cfg(tmp_path))

    def test_missing_credentials_raises_runtime_error(self, tmp_path):
        mock_sh = MagicMock()
        mock_sh_cfg = MagicMock()
        mock_sh_cfg.sh_client_id = ""
        mock_sh_cfg.sh_client_secret = ""
        mock_sh.SHConfig.return_value = mock_sh_cfg

        with patch.dict(sys.modules, {"sentinelhub": mock_sh}):
            with pytest.raises(RuntimeError, match="credentials"):
                download_sentinelhub(self._cfg(tmp_path))

    def test_missing_bbox_raises_value_error(self, tmp_path):
        cfg = DownloadConfig(dest=str(tmp_path), n_train=10, n_val=5, bbox=None)
        mock_sh = MagicMock()
        mock_sh_cfg = MagicMock()
        mock_sh_cfg.sh_client_id = "id"
        mock_sh_cfg.sh_client_secret = "secret"
        mock_sh.SHConfig.return_value = mock_sh_cfg

        with patch.dict(sys.modules, {"sentinelhub": mock_sh}):
            with pytest.raises(ValueError, match="bbox"):
                download_sentinelhub(cfg)

    def test_no_patches_collected_raises_runtime_error(self, tmp_path):
        """All API calls return empty data → RuntimeError with clear message."""
        mock_sh = MagicMock()
        mock_sh_cfg = MagicMock()
        mock_sh_cfg.sh_client_id = "id"
        mock_sh_cfg.sh_client_secret = "secret"
        mock_sh.SHConfig.return_value = mock_sh_cfg

        # SentinelHubRequest().get_data() returns []
        mock_request_instance = MagicMock()
        mock_request_instance.get_data.return_value = []
        mock_sh.SentinelHubRequest.return_value = mock_request_instance
        mock_sh.SentinelHubRequest.input_data = MagicMock()
        mock_sh.SentinelHubRequest.output_response = MagicMock()

        with patch.dict(sys.modules, {"sentinelhub": mock_sh}):
            with pytest.raises(RuntimeError, match="No patches collected"):
                download_sentinelhub(self._cfg(tmp_path))

    def test_successful_mock_download_saves_files(self, tmp_path):
        """A mocked SentinelHub response must produce valid array-layout files."""
        H = W = 16
        n_bands = 4
        mock_sh = MagicMock()
        mock_sh_cfg = MagicMock()
        mock_sh_cfg.sh_client_id = "id"
        mock_sh_cfg.sh_client_secret = "secret"
        mock_sh.SHConfig.return_value = mock_sh_cfg

        # Each call returns one (H, W, C) patch
        fake_patch = np.random.rand(H, W, n_bands).astype(np.float32)
        mock_request_instance = MagicMock()
        mock_request_instance.get_data.return_value = [fake_patch]
        mock_sh.SentinelHubRequest.return_value = mock_request_instance
        mock_sh.SentinelHubRequest.input_data = MagicMock()
        mock_sh.SentinelHubRequest.output_response = MagicMock()

        cfg = DownloadConfig(
            dest=str(tmp_path),
            n_train=5,
            n_val=3,
            bbox=(11.0, 44.0, 12.0, 45.0),
        )

        with patch.dict(sys.modules, {"sentinelhub": mock_sh}):
            download_sentinelhub(cfg)

        assert (tmp_path / "train" / "patches.npy").exists()
        assert (tmp_path / "val" / "patches.npy").exists()
        train_patches = np.load(tmp_path / "train" / "patches.npy")
        assert train_patches.ndim == 4
        assert train_patches.dtype == np.float32

    def test_successful_download_labels_are_minus_one(self, tmp_path):
        """SentinelHub patches are unlabeled → all labels must be -1."""
        H = W = 16
        n_bands = 4
        mock_sh = MagicMock()
        mock_sh_cfg = MagicMock()
        mock_sh_cfg.sh_client_id = "id"
        mock_sh_cfg.sh_client_secret = "secret"
        mock_sh.SHConfig.return_value = mock_sh_cfg

        fake_patch = np.zeros((H, W, n_bands), dtype=np.float32)
        mock_request_instance = MagicMock()
        mock_request_instance.get_data.return_value = [fake_patch]
        mock_sh.SentinelHubRequest.return_value = mock_request_instance
        mock_sh.SentinelHubRequest.input_data = MagicMock()
        mock_sh.SentinelHubRequest.output_response = MagicMock()

        cfg = DownloadConfig(
            dest=str(tmp_path),
            n_train=4,
            n_val=2,
            bbox=(11.0, 44.0, 12.0, 45.0),
        )

        with patch.dict(sys.modules, {"sentinelhub": mock_sh}):
            download_sentinelhub(cfg)

        for split in ("train", "val"):
            labels = np.load(tmp_path / split / "labels.npy")
            if len(labels) > 0:
                assert (labels == -1).all()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class TestCLI:
    def test_synthetic_backend(self, tmp_path):
        main(["--dest", str(tmp_path), "--backend", "synthetic",
              "--n-train", "20", "--n-val", "10"])
        assert (tmp_path / "train" / "patches.npy").exists()
        assert (tmp_path / "val" / "patches.npy").exists()

    def test_synthetic_train_count(self, tmp_path):
        main(["--dest", str(tmp_path), "--backend", "synthetic",
              "--n-train", "15", "--n-val", "5"])
        assert len(np.load(tmp_path / "train" / "patches.npy")) == 15

    def test_synthetic_val_count(self, tmp_path):
        main(["--dest", str(tmp_path), "--backend", "synthetic",
              "--n-train", "15", "--n-val", "5"])
        assert len(np.load(tmp_path / "val" / "patches.npy")) == 5

    def test_auto_falls_back_to_synthetic_on_import_error(self, tmp_path):
        with patch(
            "tinygfm.data.download_sentinel.download_sentinelhub",
            side_effect=ImportError("not installed"),
        ):
            main(["--dest", str(tmp_path), "--backend", "auto",
                  "--n-train", "10", "--n-val", "5"])
        assert (tmp_path / "train" / "patches.npy").exists()

    def test_auto_falls_back_on_runtime_error(self, tmp_path):
        with patch(
            "tinygfm.data.download_sentinel.download_sentinelhub",
            side_effect=RuntimeError("no credentials"),
        ):
            main(["--dest", str(tmp_path), "--backend", "auto",
                  "--n-train", "10", "--n-val", "5"])
        assert (tmp_path / "train" / "patches.npy").exists()

    def test_sentinelhub_backend_propagates_import_error(self, tmp_path):
        with patch(
            "tinygfm.data.download_sentinel.download_sentinelhub",
            side_effect=ImportError("not installed"),
        ):
            with pytest.raises(ImportError):
                main(["--dest", str(tmp_path), "--backend", "sentinelhub",
                      "--bbox", "11.0,44.0,12.0,45.0",
                      "--n-train", "10", "--n-val", "5"])

    def test_bbox_parsed_correctly(self, tmp_path):
        captured: list = []

        def fake_download(cfg: DownloadConfig) -> None:
            captured.append(cfg.bbox)

        with patch("tinygfm.data.download_sentinel.download_sentinelhub", side_effect=fake_download):
            main(["--dest", str(tmp_path), "--backend", "sentinelhub",
                  "--bbox", "11.0,44.5,12.0,45.5",
                  "--n-train", "10", "--n-val", "5"])

        assert captured[0] == (11.0, 44.5, 12.0, 45.5)

    def test_invalid_bbox_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            main(["--dest", str(tmp_path), "--bbox", "11.0,44.0"])

    def test_bands_passed_to_config(self, tmp_path):
        captured: list = []

        def fake_synthetic(cfg: DownloadConfig, seed: int = 0) -> None:
            captured.append(cfg.bands)

        with patch("tinygfm.data.download_sentinel.generate_synthetic", side_effect=fake_synthetic):
            main(["--dest", str(tmp_path), "--backend", "synthetic",
                  "--bands", "B04", "B03", "B02"])

        assert captured[0] == ["B04", "B03", "B02"]
