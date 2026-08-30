import importlib.util

import pytest

from energy_bench.backends.base import Backend, BackendError

# The class imports without torch/transformers -- the heavy imports are lazy,
# inside __init__.
from energy_bench.backends.transformers import _PRECISIONS, TransformersBackend

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_is_a_backend():
    assert issubclass(TransformersBackend, Backend)
    assert TransformersBackend.name == "transformers"


def test_rejects_unknown_precision_before_importing_torch():
    with pytest.raises(ValueError, match="precision"):
        TransformersBackend("some/model", precision="int3")


def test_known_precisions():
    assert _PRECISIONS == ("bf16", "fp16", "int8", "int4")


@pytest.mark.skipif(_HAS_TORCH, reason="torch present; missing-dep path unreachable")
def test_missing_dependencies_raise_a_clear_backend_error():
    with pytest.raises(BackendError, match=r"energy-bench\[transformers\]"):
        TransformersBackend("some/model", precision="bf16")


# --------------------------------------------------------------------------
# integration -- needs transformers + torch + a CUDA GPU
# --------------------------------------------------------------------------

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _gpu_or_skip():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU available")
    return torch


def test_loads_generates_and_reports():
    _gpu_or_skip()
    with TransformersBackend(TINY_MODEL, precision="bf16") as be:
        outs = be.generate(["Hello there", "Another one"], max_new_tokens=4)
        assert len(outs) == 2
        assert all(o.output_tokens >= 1 for o in outs)
        assert all(o.prompt_tokens >= 1 for o in outs)
        assert isinstance(be.vram_bytes(), int) and be.vram_bytes() > 0
        info = be.info()
        assert info["model"] == TINY_MODEL
        assert info["precision"] == "bf16"
        assert "torch" in info


def test_generate_after_close_is_an_error():
    _gpu_or_skip()
    be = TransformersBackend(TINY_MODEL, precision="bf16")
    be.close()
    with pytest.raises(BackendError, match="closed"):
        be.generate(["x"], max_new_tokens=1)


def test_output_tokens_respect_the_cap():
    _gpu_or_skip()
    with TransformersBackend(TINY_MODEL, precision="bf16") as be:
        (g,) = be.generate(["Say many words please"], max_new_tokens=3)
        assert g.output_tokens <= 3
