import dataclasses

import pytest

from energy_bench import MeasureConfig


def test_defaults_reproduce_the_bios_protocol():
    c = MeasureConfig()
    assert c.reps == 3
    assert c.warmup == 3
    assert c.idle_seconds == 5.0
    assert c.seed == 42
    assert c.greedy is True
    assert c.max_new_tokens is None
    assert c.limit is None


def test_is_frozen():
    c = MeasureConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.reps = 5  # type: ignore[misc]


def test_equality_is_by_value():
    assert MeasureConfig(reps=2) == MeasureConfig(reps=2)
    assert MeasureConfig(reps=2) != MeasureConfig(reps=3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reps": 0},
        {"reps": -1},
        {"warmup": -1},
        {"idle_seconds": -0.1},
        {"max_new_tokens": 0},
        {"max_new_tokens": -5},
        {"limit": -1},
    ],
)
def test_rejects_out_of_range(kwargs):
    with pytest.raises(ValueError):
        MeasureConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup": 0},
        {"idle_seconds": 0},
        {"limit": 0},
        {"max_new_tokens": None},
        {"max_new_tokens": 1},
    ],
)
def test_accepts_boundary_values(kwargs):
    MeasureConfig(**kwargs)
