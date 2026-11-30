"""Tests for tinygfm.utils.seed — deterministic seeding."""

import random

import numpy as np
import pytest

from tinygfm.utils.seed import get_seed_from_run, seed_everything


class TestSeedEverything:
    def test_random_reproducible(self):
        seed_everything(0)
        a = random.random()
        seed_everything(0)
        b = random.random()
        assert a == b

    def test_numpy_reproducible(self):
        seed_everything(123)
        a = np.random.rand(5)
        seed_everything(123)
        b = np.random.rand(5)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_differ(self):
        seed_everything(1)
        a = random.random()
        seed_everything(2)
        b = random.random()
        assert a != b

    def test_torch_reproducible_if_available(self):
        try:
            import torch
        except ImportError:
            pytest.skip("torch not installed")
        seed_everything(7)
        a = torch.rand(3)
        seed_everything(7)
        b = torch.rand(3)
        assert torch.allclose(a, b)

    def test_accepts_zero_seed(self):
        seed_everything(0)  # should not raise

    def test_large_seed(self):
        seed_everything(2**31 - 1)  # max typical int seed
        _ = random.random()  # should not raise


class TestGetSeedFromRun:
    def test_same_inputs_same_output(self):
        assert get_seed_from_run(42, 0) == get_seed_from_run(42, 0)

    def test_different_run_indices_differ(self):
        s0 = get_seed_from_run(42, 0)
        s1 = get_seed_from_run(42, 1)
        s2 = get_seed_from_run(42, 2)
        assert len({s0, s1, s2}) == 3

    def test_returns_non_negative_int(self):
        for i in range(10):
            s = get_seed_from_run(99, i)
            assert isinstance(s, int)
            assert s >= 0

    def test_output_fits_in_32_bits(self):
        for i in range(5):
            s = get_seed_from_run(42, i)
            assert s <= 0xFFFFFFFF

    def test_base_seed_zero(self):
        s = get_seed_from_run(0, 1)
        assert isinstance(s, int)
        assert s >= 0
