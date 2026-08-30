import importlib.util

import pytest

from energy_bench.backends import assert_backend_contract
from energy_bench.backends.base import Backend, BackendError
from energy_bench.backends.vllm import _DTYPE, _PRECISIONS, VLLMBackend

_HAS_VLLM = importlib.util.find_spec("vllm") is not None

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def test_is_a_backend():
    assert issubclass(VLLMBackend, Backend)
    assert VLLMBackend.name == "vllm"


def test_rejects_unknown_precision_before_importing_vllm():
    with pytest.raises(ValueError, match="precision"):
        VLLMBackend("some/model", precision="int2")


def test_known_precisions_and_dtype_mapping():
    assert _PRECISIONS == ("bf16", "fp16", "int4")
    assert _DTYPE == {"bf16": "bfloat16", "fp16": "float16", "int4": "bfloat16"}


@pytest.mark.skipif(_HAS_VLLM, reason="vllm present; missing-dep path unreachable")
def test_missing_dependencies_raise_a_clear_backend_error():
    with pytest.raises(BackendError, match=r"energy-bench\[vllm\]"):
        VLLMBackend("some/model", precision="bf16")


# --------------------------------------------------------------------------
# integration -- needs vllm + a CUDA GPU
# --------------------------------------------------------------------------


def _gpu_or_skip():
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU available")


def test_vllm_backend_conforms():
    _gpu_or_skip()
    assert_backend_contract(lambda: VLLMBackend(TINY_MODEL, precision="bf16"))


def test_loads_generates_and_reports():
    _gpu_or_skip()
    with VLLMBackend(TINY_MODEL, precision="bf16") as backend:
        outs = backend.generate(["Hello there", "Another one"], max_new_tokens=4)
        assert len(outs) == 2
        assert all(1 <= o.output_tokens <= 4 for o in outs)
        assert backend.vram_bytes() is None  # vLLM does not expose it
        info = backend.info()
        assert info["backend"] == "vllm"
        assert "vllm" in info
