import random
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from aegisloop.reproducibility import seed_everything


@pytest.fixture(autouse=True)
def preserve_random_state() -> Iterator[None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _draw() -> tuple[list[float], np.ndarray, torch.Tensor]:
    return [random.random() for _ in range(4)], np.random.rand(4), torch.rand(4, device="cpu")


def test_same_seed_repeats_each_stream() -> None:
    seed_everything(7)
    first_python, first_numpy, first_torch = _draw()
    seed_everything(7)
    second_python, second_numpy, second_torch = _draw()
    assert first_python == second_python
    np.testing.assert_array_equal(first_numpy, second_numpy)
    assert torch.equal(first_torch, second_torch)


def test_different_seeds_change_each_stream() -> None:
    seed_everything(7)
    first_python, first_numpy, first_torch = _draw()
    seed_everything(8)
    second_python, second_numpy, second_torch = _draw()
    assert first_python != second_python
    assert not np.array_equal(first_numpy, second_numpy)
    assert not torch.equal(first_torch, second_torch)


def test_deterministic_mode_can_be_enabled_and_disabled() -> None:
    seed_everything(7)
    assert torch.are_deterministic_algorithms_enabled()
    seed_everything(7, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("seed", [-1, 2**32, True])
def test_invalid_seed_is_rejected(seed: int) -> None:
    with pytest.raises(ValueError, match="seed must be an integer"):
        seed_everything(seed)
