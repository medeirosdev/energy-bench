"""A reusable check that a :class:`~energy_bench.backends.base.Backend`
implementation honours the contract.

Third parties writing a backend point this at a factory in their test suite::

    from energy_bench.backends.conformance import assert_backend_contract

    def test_my_backend_conforms():
        assert_backend_contract(lambda: MyBackend("some-tiny-model"))

It constructs one instance, exercises every method, closes it, and raises
``AssertionError`` on the first violation.
"""

from __future__ import annotations

from typing import Callable, Sequence

from energy_bench.backends.base import Backend, BackendError, Generation


def assert_backend_contract(
    make_backend: Callable[[], Backend],
    *,
    prompts: Sequence[str] = ("Say hello.", "Name a colour."),
    max_new_tokens: int = 4,
) -> None:
    """Check ``make_backend()`` against :class:`Backend`.

    Args:
        make_backend: zero-argument factory returning a fresh, loaded backend.
        prompts: at least two prompts to generate for.
        max_new_tokens: generation cap used for the checks.

    Raises:
        AssertionError: on the first contract violation.
    """
    if len(prompts) < 2:
        raise ValueError("pass at least two prompts")

    backend = make_backend()
    try:
        assert isinstance(backend, Backend), "must subclass Backend"
        assert isinstance(backend.name, str) and backend.name, (
            "name must be a non-empty str"
        )

        info = backend.info()
        assert isinstance(info, dict), "info() must return a dict"
        assert "backend" in info, "info() must include a 'backend' key"

        vram = backend.vram_bytes()
        assert vram is None or (isinstance(vram, int) and vram >= 0), (
            "vram_bytes() must be None or a non-negative int"
        )

        uuid = backend.device_uuid()
        assert uuid is None or isinstance(uuid, str), (
            "device_uuid() must be None or a str"
        )

        backend.synchronize()  # must not raise

        gens = backend.generate(list(prompts), max_new_tokens=max_new_tokens)
        assert isinstance(gens, list), "generate() must return a list"
        assert len(gens) == len(prompts), (
            f"generate() returned {len(gens)} items for {len(prompts)} prompts"
        )
        for gen in gens:
            assert isinstance(gen, Generation), "items must be Generation"
            assert isinstance(gen.text, str), "Generation.text must be a str"
            assert isinstance(gen.prompt_tokens, int) and gen.prompt_tokens >= 1, (
                "Generation.prompt_tokens must be a positive int"
            )
            assert (
                isinstance(gen.output_tokens, int)
                and 1 <= gen.output_tokens <= max_new_tokens
            ), f"Generation.output_tokens must be in 1..{max_new_tokens}"

        assert (
            backend.generate([], max_new_tokens=max_new_tokens) == []
        ), "generate([]) must return []"

        assert backend.__enter__() is backend, "__enter__ must return self"
        backend.__exit__(None, None, None)  # closes the backend

        try:
            backend.generate(list(prompts), max_new_tokens=max_new_tokens)
        except BackendError:
            pass
        else:
            raise AssertionError(
                "generate() after close must raise BackendError"
            )
    finally:
        backend.close()
