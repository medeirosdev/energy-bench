import pytest

from energy_bench.backends import assert_backend_contract
from tests.conftest import FakeBackend

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def test_fake_backend_conforms():
    assert_backend_contract(lambda: FakeBackend(default_reply="ok then"))


def test_conformance_rejects_a_broken_backend():
    class WrongCount(FakeBackend):
        def generate(self, prompts, *, max_new_tokens):
            out = FakeBackend.generate(self, prompts, max_new_tokens=max_new_tokens)
            return out[:-1] if out else out

    with pytest.raises(AssertionError, match="returned"):
        assert_backend_contract(lambda: WrongCount(default_reply="x"))


def test_conformance_needs_two_prompts():
    with pytest.raises(ValueError, match="two prompts"):
        assert_backend_contract(lambda: FakeBackend(), prompts=("only one",))


def test_transformers_backend_conforms():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU available")
    from energy_bench.backends.transformers import TransformersBackend

    assert_backend_contract(
        lambda: TransformersBackend(TINY_MODEL, precision="bf16")
    )
