import dataclasses

import pytest

from energy_bench import Backend, BackendError, BackendOOM, Generation
from tests.conftest import FakeBackend


def test_backend_is_abstract():
    with pytest.raises(TypeError):
        Backend()  # type: ignore[abstract]


def test_subclass_missing_a_method_stays_abstract():
    class Half(Backend):
        def generate(self, prompts, *, max_new_tokens):
            return []

        # vram_bytes / device_uuid not implemented

    with pytest.raises(TypeError):
        Half()  # type: ignore[abstract]


def test_error_hierarchy():
    assert issubclass(BackendOOM, BackendError)
    assert issubclass(BackendError, RuntimeError)


def test_generation_is_frozen():
    g = Generation(text="A", prompt_tokens=3, output_tokens=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.text = "B"  # type: ignore[misc]


def test_fake_backend_satisfies_the_contract():
    be = FakeBackend(replies={"q1": "yes"}, default_reply="no")
    out = be.generate(["q1", "q2"], max_new_tokens=16)
    assert [g.text for g in out] == ["yes", "no"]
    assert len(out) == 2
    assert all(isinstance(g, Generation) for g in out)
    assert be.vram_bytes() == 2_000_000_000
    assert be.device_uuid() == "GPU-fake-0000"
    assert be.info()["backend"] == "fake"


def test_context_manager_closes():
    be = FakeBackend()
    with be as ctx:
        assert ctx is be
        assert be.closed is False
    assert be.closed is True


def test_close_is_idempotent():
    be = FakeBackend()
    be.close()
    be.close()
    assert be.closed is True


def test_default_close_is_a_noop_not_an_error():
    class Minimal(Backend):
        def generate(self, prompts, *, max_new_tokens):
            return [Generation("", 0, 0) for _ in prompts]

        def vram_bytes(self):
            return None

        def device_uuid(self):
            return None

    Minimal().close()  # inherited no-op, must not raise


def test_oom_surfaces_as_backend_oom():
    be = FakeBackend(oom_on="boom")
    with pytest.raises(BackendOOM):
        be.generate(["fine", "boom here"], max_new_tokens=8)


def test_output_tokens_respect_the_cap():
    be = FakeBackend(default_reply="one two three four five")
    (g,) = be.generate(["p"], max_new_tokens=2)
    assert g.output_tokens == 2
