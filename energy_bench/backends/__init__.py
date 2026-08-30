"""Inference backends. ``base`` defines the contract; real backends are
optional extras added one module at a time."""

from energy_bench.backends.base import (
    Backend,
    BackendError,
    BackendOOM,
    Generation,
)
from energy_bench.backends.conformance import assert_backend_contract

__all__ = [
    "Backend",
    "BackendError",
    "BackendOOM",
    "Generation",
    "assert_backend_contract",
]
